//! Inference: a WAV file in, a transcript out.
//!
//! Three ONNX graphs run on the CPU, in this order:
//!
//! | graph | inputs | outputs |
//! |---|---|---|
//! | `features.onnx` | `waveform` f32 `[1, samples]` | `input_features` f32 `[1, frames, 128]`, `attention_mask` i64 `[1, frames]` |
//! | `encoder_int8.onnx` | `input_features`, `attention_mask` i64 `[1, frames]` | `encoder_hidden` f32 `[1, enc_frames, 1024]`, `encoder_mask` i32 `[1, enc_frames]` |
//! | `decoder_cached_int8.onnx` | `input_ids` i64 `[1, 1]`, `encoder_hidden`, `encoder_mask`, `past_k{i}` / `past_v{i}` f32 `[1, 4, past, 128]` | `logits` f32 `[1, 1, 16384]`, then `new_k0`, `new_v0`, `new_k1`, `new_v1`, ... |
//!
//! The decoder is greedy and cached: one token per call, with the four layers'
//! keys and values fed back in. Output tensors come out in the order
//! `[logits, new_k0, new_v0, new_k1, new_v1, ...]`; we address them by name, which
//! is the same order and survives a graph re-export.
//!
//! Mask widths are not uniform: the feature extractor and the decoder take i64,
//! but the encoder *emits* i32, so the mask is widened once between encoder and
//! decoder. Getting this wrong fails at session input validation, not silently.

use anyhow::{anyhow, bail, Context, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::{DynValue, Tensor};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::config::Settings;
use crate::prompt;
use crate::vocab::Vocab;
use crate::wav;

/// Where the three graphs live. See [`crate::models`] for resolution and download.
pub use crate::models::MODEL_DIR_ENV;

/// Optional override for the embedded `vocab.txt`. Only needed when the graphs come
/// from a different model than the one this crate embeds a token table for.
pub const VOCAB_ENV: &str = "TRANSCRIBER_VOCAB";

const FEATURES_GRAPH: &str = crate::models::FEATURES_GRAPH;
const ENCODER_GRAPH: &str = "encoder_int8.onnx";
const DECODER_GRAPH: &str = "decoder_cached_int8.onnx";

/// Decoder depth; each layer carries its own key and value cache.
const LAYERS: usize = 4;
/// Cached per-layer shape: `[1, KV_HEADS, past, HEAD_DIM]`.
const KV_HEADS: i64 = 4;
const HEAD_DIM: i64 = 128;

/// Hard stop for the greedy loop. The longest clip we accept is ~30 s, and this
/// model emits well under 10 tokens per second of audio.
const MAX_STEPS: usize = 260;

/// Transcribe `wav` with the settings the GUI would use.
///
/// The text is exactly what the model produced: no trimming beyond `Vocab::decode`,
/// no substitutions (the caller applies replacement rules), and never a
/// placeholder on failure — a missing graph or a bad tensor is an error.
pub fn transcribe_file(wav: &Path, settings: &Settings) -> Result<String> {
    let audio = wav::read_16k_mono(wav)?;
    if audio.is_empty() {
        bail!("{} decoded to no samples", wav.display());
    }
    transcribe_samples(&audio, settings).with_context(|| format!("transcribing {}", wav.display()))
}

/// Transcribe 16 kHz mono samples that did not come from a file.
///
/// Same contract as [`transcribe_file`]: the raw model text, no substitutions.
/// This is the entry point microphone capture uses.
pub fn transcribe_samples(audio: &[f32], settings: &Settings) -> Result<String> {
    if audio.is_empty() {
        bail!("no samples to transcribe");
    }
    let cuts = crate::batch::plan_cuts(audio, crate::batch::CHUNK_SECONDS);
    crate::diag::note(
        "asr",
        format!(
            "samples: {:.2}s in {} chunk(s)",
            audio.len() as f32 / 16_000.0,
            cuts.len()
        ),
    );
    let mut model = Transcriber::new(settings)?;
    if cuts.len() <= 1 {
        return model.transcribe(audio);
    }
    // A long recording is cut into 30 s windows. The model was trained on 30 s
    // clips, and one long encoder pass both mishears it and runs out of memory.
    let mut parts: Vec<String> = Vec::with_capacity(cuts.len());
    for (start, end) in cuts {
        let text = model.transcribe(&audio[start..end])?;
        let text = text.trim();
        if !text.is_empty() {
            parts.push(text.to_string());
        }
    }
    Ok(parts.join(" "))
}

/// Open the graphs in the background, so the first dictation does not wait.
///
/// The work happens on the calling thread. A caller that cannot block, such as a
/// window starting up, runs this on its own thread. Errors are dropped here: the
/// first transcription reports the same failure where it can be shown.
pub fn warm() -> Result<()> {
    engine().map(|_| ())
}

/// A loaded model.
///
/// Opening the three ONNX sessions costs about two seconds, which is longer than a
/// short dictation takes to transcribe. The graphs and the vocab are therefore kept
/// for the life of the process in [`engine`] and [`vocab`], so the cost is paid once
/// at the first transcription instead of on every dictation.
pub struct Transcriber {
    vocab: &'static Vocab,
    prompt_ids: Vec<i32>,
}

impl Transcriber {
    pub fn new(settings: &Settings) -> Result<Self> {
        let prompt_ids = prompt::build(&settings.transcript_mode, &settings.language);
        Ok(Self {
            vocab: vocab()?,
            prompt_ids,
        })
    }

    /// Raw model text for these samples. No substitutions, no placeholder.
    pub fn transcribe(&mut self, audio: &[f32]) -> Result<String> {
        if audio.is_empty() {
            bail!("no samples to transcribe");
        }
        let engine = engine()?;
        // A panic inside a previous run would poison the lock; report it rather than
        // unwrapping, so a broken dictation never takes the process down.
        let mut engine = engine
            .lock()
            .map_err(|_| anyhow!("the model engine was poisoned by an earlier panic"))?;
        let (tokens, timings) = engine.run(audio, &self.prompt_ids)?;
        timings.report(audio);
        Ok(self.vocab.decode(&tokens))
    }
}

/// The three graphs, loaded once and shared by every later transcription.
///
/// A failed load leaves the cell empty on purpose: the next call, for example after
/// the download finishes, gets another try instead of a permanent error.
fn engine() -> Result<&'static Mutex<Engine>> {
    static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();
    if let Some(engine) = ENGINE.get() {
        return Ok(engine);
    }
    // Serialise the load. The startup warmup and a dictation that stops first
    // would otherwise both load the same three graphs, and the second load makes
    // the first transcription wait twice.
    static LOAD: Mutex<()> = Mutex::new(());
    let _guard = LOAD
        .lock()
        .map_err(|_| anyhow!("the model loader was poisoned by an earlier panic"))?;
    if let Some(engine) = ENGINE.get() {
        return Ok(engine);
    }
    let loaded = Engine::load()?;
    let _ = ENGINE.set(Mutex::new(loaded));
    ENGINE
        .get()
        .ok_or_else(|| anyhow!("the model engine was never stored"))
}

/// The token table, read from disk once. Same retry rule as [`engine`].
fn vocab() -> Result<&'static Vocab> {
    static VOCAB: OnceLock<Vocab> = OnceLock::new();
    if let Some(vocab) = VOCAB.get() {
        return Ok(vocab);
    }
    let loaded = Vocab::from_path(&vocab_path()?).context("loading the vocab")?;
    let _ = VOCAB.set(loaded);
    VOCAB
        .get()
        .ok_or_else(|| anyhow!("the vocab was never stored"))
}

/// The three sessions, loaded once per call.
struct Engine {
    features: Session,
    encoder: Session,
    decoder: Session,
}

impl Engine {
    /// Load all three graphs with every core working on a single inference.
    ///
    /// Fetches anything missing first, so a fresh install works without the user
    /// setting a single environment variable.
    fn load() -> Result<Engine> {
        let dir = crate::models::model_dir();
        crate::diag::note("asr", format!("engine load start: {}", dir.display()));
        let load_started = Instant::now();
        crate::models::ensure(&dir, true)?;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let env = environment()?;

        let engine = Engine {
            features: open(env, &graph(&dir, FEATURES_GRAPH)?, threads)?,
            encoder: open(env, &graph(&dir, ENCODER_GRAPH)?, threads)?,
            decoder: open(env, &graph(&dir, DECODER_GRAPH)?, threads)?,
        };
        crate::diag::note(
            "asr",
            format!(
                "engine load done in {:.2}s, threads={threads}",
                load_started.elapsed().as_secs_f32()
            ),
        );
        Ok(engine)
    }

    /// Run the prompt through all three graphs and return the generated token ids.
    ///
    /// The prompt is consumed one token per decoder call, exactly like the Python
    /// reference: the first sample is taken from the logits after the *last* prompt
    /// token. Generated tokens are appended and fed back until EOS or [`MAX_STEPS`].
    fn run(&mut self, audio: &[f32], prompt_ids: &[i32]) -> Result<(Vec<i32>, Timings)> {
        let mut timings = Timings::default();

        // ---- 1. log-mel features: [1, samples] -> [1, frames, 128] ------------
        let started = Instant::now();
        let waveform = Tensor::from_array((vec![1i64, audio.len() as i64], audio.to_vec()))
            .context("building the waveform tensor")?;
        let (frame_dims, frames, mask_dims, mask) = {
            let out = self
                .features
                .run(ort::inputs!["waveform" => waveform])
                .context("running features.onnx")?;

            let (shape, data) = out["input_features"]
                .try_extract_tensor::<f32>()
                .context("reading input_features")?;
            let frame_dims: Vec<i64> = shape.to_vec();
            let frames: Vec<f32> = data.to_vec();

            let (shape, data) = out["attention_mask"]
                .try_extract_tensor::<i64>()
                .context("reading the feature attention mask")?;
            let mask_dims: Vec<i64> = shape.to_vec();
            let mask: Vec<i64> = data.to_vec();

            (frame_dims, frames, mask_dims, mask)
        };
        timings.features = started.elapsed();

        // ---- 2. encoder: [1, frames, 128] -> [1, enc_frames, 1024] -----------
        let started = Instant::now();
        let (hidden_dims, hidden, enc_mask_dims, enc_mask) = {
            let out = self
                .encoder
                .run(ort::inputs![
                    "input_features" => Tensor::from_array((frame_dims, frames))
                        .context("building the input_features tensor")?,
                    "attention_mask" => Tensor::from_array((mask_dims, mask))
                        .context("building the encoder attention mask tensor")?,
                ])
                .context("running encoder_int8.onnx")?;

            let (shape, data) = out["encoder_hidden"]
                .try_extract_tensor::<f32>()
                .context("reading encoder_hidden")?;
            let hidden_dims: Vec<i64> = shape.to_vec();
            let hidden: Vec<f32> = data.to_vec();

            // The encoder emits i32; the decoder declares i64.
            let (shape, data) = out["encoder_mask"]
                .try_extract_tensor::<i32>()
                .context("reading encoder_mask")?;
            let enc_mask_dims: Vec<i64> = shape.to_vec();
            let enc_mask: Vec<i64> = data.iter().map(|v| *v as i64).collect();

            (hidden_dims, hidden, enc_mask_dims, enc_mask)
        };
        timings.encoder = started.elapsed();

        if hidden.is_empty() {
            bail!("encoder_int8.onnx returned an empty encoder_hidden");
        }

        // Built once and borrowed for every decoder step: 260 copies of a
        // [1, enc_frames, 1024] tensor would cost more than the inference.
        let encoder_hidden = Tensor::from_array((hidden_dims, hidden))
            .context("building the encoder_hidden tensor")?;
        let encoder_mask = Tensor::from_array((enc_mask_dims, enc_mask))
            .context("building the encoder_mask tensor")?;

        // ---- 3. cached greedy decode ----------------------------------------
        let started = Instant::now();
        // Empty caches: [1, 4, 0, 128]. Zero past positions is what makes the
        // first call a prefill of one token rather than a full attention pass.
        let mut keys = empty_cache()?;
        let mut values = empty_cache()?;

        let mut sequence = prompt_ids.to_vec();
        let mut generated: Vec<i32> = Vec::new();
        let mut index = 0usize;
        let mut steps = 0usize;

        while steps < MAX_STEPS {
            let token = *sequence
                .get(index)
                .ok_or_else(|| anyhow!("decoder prompt index {index} is out of range"))?;

            let input_ids = Tensor::from_array((vec![1i64, 1i64], vec![token as i64]))
                .context("building the input_ids tensor")?;
            let mut feed = ort::inputs![
                "input_ids" => input_ids,
                "encoder_hidden" => &encoder_hidden,
                "encoder_mask" => &encoder_mask,
            ];
            for layer in 0..LAYERS {
                feed.push((format!("past_k{layer}").into(), (&keys[layer]).into()));
                feed.push((format!("past_v{layer}").into(), (&values[layer]).into()));
            }

            let mut out = self
                .decoder
                .run(feed)
                .with_context(|| format!("running the decoder at step {steps}"))?;

            steps += 1;
            index += 1;

            // Still consuming the prompt: the logits of this position are not
            // the answer, the ones after the final prompt token are.
            if index < sequence.len() {
                keys = take_cache(&mut out, "new_k")?;
                values = take_cache(&mut out, "new_v")?;
                continue;
            }

            let (_, logits) = out["logits"]
                .try_extract_tensor::<f32>()
                .context("reading logits")?;
            let next = argmax(logits).context("the logits held no finite value")?;
            let next = i32::try_from(next).context("a token id did not fit in i32")?;

            keys = take_cache(&mut out, "new_k")?;
            values = take_cache(&mut out, "new_v")?;

            if next == prompt::EOS {
                break;
            }
            generated.push(next);
            sequence.push(next);

            if steps == MAX_STEPS {
                eprintln!("warning: stopped at the {MAX_STEPS}-step cap without an end token");
            }
        }
        timings.decoder = started.elapsed();
        timings.steps = steps;

        Ok((generated, timings))
    }
}

/// Per-stage wall time. Printed only when `TRANSCRIBER_TIMINGS` is set, so the
/// normal CLI output stays a single line of transcript.
#[derive(Default)]
struct Timings {
    features: Duration,
    encoder: Duration,
    decoder: Duration,
    steps: usize,
}

impl Timings {
    fn report(&self, audio: &[f32]) {
        let total = self.features + self.encoder + self.decoder;
        let seconds = audio.len() as f32 / wav::SAMPLE_RATE as f32;
        // The log file always gets the summary: a crash on the next chunk has no
        // console, and these numbers are what say whether the last pass was slow.
        crate::diag::note(
            "asr",
            format!(
                "chunk {:.2}s: features {:.2}s encoder {:.2}s decoder {:.2}s ({} steps), total {:.2}s",
                seconds,
                self.features.as_secs_f32(),
                self.encoder.as_secs_f32(),
                self.decoder.as_secs_f32(),
                self.steps,
                total.as_secs_f32()
            ),
        );
        if std::env::var_os("TRANSCRIBER_TIMINGS").is_none() {
            return;
        }
        eprintln!(
            "features {:5.2}s\nencoder  {:5.2}s\ndecoder  {:5.2}s ({} steps)\ntotal    {:5.2}s  {:.2}x real time, {:.2}s audio",
            self.features.as_secs_f32(),
            self.encoder.as_secs_f32(),
            self.decoder.as_secs_f32(),
            self.steps,
            total.as_secs_f32(),
            total.as_secs_f32() / seconds.max(f32::EPSILON),
            seconds,
        );
    }
}

/// The one ONNX Runtime environment this process is allowed to create.
fn environment() -> Result<&'static ort::environment::Environment> {
    static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    if ENV.get().is_none() {
        let built = ort::init()
            .build()
            .map_err(|e| anyhow!("initialising ONNX Runtime: {e}"))?;
        let _ = ENV.set(built);
    }
    ENV.get()
        .ok_or_else(|| anyhow!("the ONNX Runtime environment was never created"))
}

/// Open one graph: threads capped at the core count, all graph optimizations on.
fn open(env: &ort::environment::Environment, path: &Path, threads: usize) -> Result<Session> {
    // `BuilderError` carries the builder it could hand back, so it is neither
    // `Send` nor `Sync` and cannot go straight into `anyhow`; flatten it here.
    let builder = Session::builder(env).map_err(|e| anyhow!("creating a session builder: {e}"))?;
    let builder = builder
        .with_intra_threads(threads)
        .map_err(|e| anyhow!("setting the intra-op thread count: {e}"))?;
    builder
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| anyhow!("setting the graph optimization level: {e}"))?
        .commit_from_file(path)
        .with_context(|| format!("loading {}", path.display()))
}

/// `[1, 4, 0, 128]` of zeros: an empty KV cache, ready for the first token.
fn empty_cache() -> Result<Vec<DynValue>> {
    (0..LAYERS)
        .map(|_| {
            Tensor::from_array((vec![1i64, KV_HEADS, 0, HEAD_DIM], Vec::<f32>::new()))
                .map(|tensor| tensor.into_dyn())
                .context("building an empty KV cache")
        })
        .collect()
}

/// Lift `new_k0..new_k3` (or `new_v0..`) out of a decoder result.
///
/// `SessionOutputs::remove` hands back a refcounted handle, so the values stay
/// alive after the outputs are dropped at the end of the step.
fn take_cache(out: &mut ort::session::SessionOutputs<'_>, prefix: &str) -> Result<Vec<DynValue>> {
    (0..LAYERS)
        .map(|layer| {
            out.remove(format!("{prefix}{layer}"))
                .ok_or_else(|| anyhow!("the decoder returned no {prefix}{layer}"))
        })
        .collect()
}

/// Index of the largest logit, ignoring NaN/∞ so a broken graph cannot win.
/// Ties go to the lower id, matching `numpy.argmax`.
fn argmax(values: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            continue;
        }
        match best {
            Some((_, current)) if *value <= current => {}
            _ => best = Some((index, *value)),
        }
    }
    best.map(|(index, _)| index)
}

/// Resolve one graph, naming the directory and the remedy when it is missing.
/// A silent fallback here would look like a working transcription.
fn graph(dir: &Path, name: &str) -> Result<PathBuf> {
    let path = dir.join(name);
    if !path.is_file() {
        bail!(
            "missing model graph {}: run `transcriber models` to fetch it into {}",
            path.display(),
            dir.display()
        );
    }
    Ok(path)
}

/// The token table. Embedded in the binary, so a released build needs no file beside
/// it. `TRANSCRIBER_VOCAB` overrides it for a model other than the embedded one.
fn vocab_path() -> Result<PathBuf> {
    if let Some(explicit) = std::env::var_os(VOCAB_ENV) {
        let path = PathBuf::from(explicit);
        if !path.is_file() {
            bail!(
                "{VOCAB_ENV} points at {}, which is not a file",
                path.display()
            );
        }
        return Ok(path);
    }

    // Written next to the graphs on first run so `Vocab::load` has a path to open.
    let cached = crate::models::model_dir().join("vocab.txt");
    if cached.is_file() {
        return Ok(cached);
    }

    if let Some(parent) = cached.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
        std::fs::write(&cached, crate::models::VOCAB)
            .with_context(|| format!("writing {}", cached.display()))?;
    }
    Ok(cached)
}
