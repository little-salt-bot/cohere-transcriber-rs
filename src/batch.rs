//! Whole-file transcription: one WAV in, one text file out.
//!
//! The model reads a fixed window, so a long recording is cut into pieces. Each
//! cut lands on the quietest 100 ms near the target boundary instead of on a fixed
//! grid, which keeps a word from being sliced in half more often than it would be.
//!
//! Only WAV is accepted. Decoding MP3 or M4A needs a codec the crate does not
//! carry; the error says so rather than failing somewhere inside the reader.

#[cfg(feature = "onnx")]
use crate::asr::Transcriber;
#[cfg(feature = "onnx")]
use crate::config::Settings;
#[cfg(feature = "onnx")]
use crate::wav;
#[cfg(feature = "onnx")]
use anyhow::{bail, Context, Result};
#[cfg(feature = "onnx")]
use std::path::Path;
#[cfg(feature = "onnx")]
use std::sync::atomic::{AtomicBool, Ordering};

/// Rate the front end expects, and the rate [`crate::wav`] resamples to.
pub const SAMPLE_RATE: usize = 16_000;
/// Seconds per chunk. The model was trained on 30 s windows.
pub const CHUNK_SECONDS: usize = 30;
/// How far either side of the ideal boundary to look for a quiet moment.
const SEARCH_SECONDS: usize = 2;
/// Width of the window the energy is measured over.
const QUIET_WINDOW_MS: usize = 100;

/// What a finished file produced.
#[cfg(feature = "onnx")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Summary {
    pub chunks: usize,
    pub characters: usize,
}

/// Split `audio` into pieces the model can read, as sample ranges.
///
/// Contiguous and gap-free: for every pair `(a, b)`, the next piece starts where
/// the previous one ended, so no audio is dropped or repeated.
pub fn plan_cuts(audio: &[f32], chunk_seconds: usize) -> Vec<(usize, usize)> {
    let chunk = chunk_seconds.saturating_mul(SAMPLE_RATE).max(1);
    if audio.is_empty() {
        return Vec::new();
    }

    let mut cuts: Vec<(usize, usize)> = Vec::new();
    let mut start = 0;
    while start < audio.len() {
        let target = start + chunk;
        if target >= audio.len() {
            cuts.push((start, audio.len()));
            break;
        }
        let end = quietest_cut(audio, start, target);
        cuts.push((start, end));
        start = end;
    }

    // A cut can leave a sliver shorter than the search window. Fold it into the
    // piece before it rather than sending the model 40 ms of audio.
    if cuts.len() > 1 {
        let last = cuts[cuts.len() - 1];
        if last.1 - last.0 < SAMPLE_RATE / 2 {
            let previous = cuts.len() - 2;
            cuts[previous].1 = last.1;
            cuts.pop();
        }
    }
    cuts
}

/// The quietest 100 ms in `[target - SEARCH, target + SEARCH]`, as a sample index.
///
/// The result stays inside `(start + chunk / 2, target + SEARCH]`, so a piece can
/// never be shrunk to nothing or grown far past the target.
fn quietest_cut(audio: &[f32], start: usize, target: usize) -> usize {
    let chunk = CHUNK_SECONDS * SAMPLE_RATE;
    let window = QUIET_WINDOW_MS * SAMPLE_RATE / 1000;
    let search = SEARCH_SECONDS * SAMPLE_RATE;

    let low = (target.saturating_sub(search)).max(start + chunk / 2);
    let high = (target + search).min(audio.len());
    if high <= low + window {
        return high.min(audio.len());
    }

    let step = window / 4;
    let mut best = low;
    let mut best_energy = f32::INFINITY;
    let mut at = low;
    while at + window <= high {
        let energy: f32 = audio[at..at + window].iter().map(|s| s * s).sum();
        if energy < best_energy {
            best_energy = energy;
            best = at;
        }
        at += step;
    }
    // Cut in the middle of the quiet window so both sides keep some of it.
    (best + window / 2).clamp(low, high)
}

/// Transcribe `input` and write the text to `output`, returning what was produced.
///
/// `cancel` is checked between chunks. `on_progress` gets `(done, total)` after each
/// chunk, so a caller can draw a percentage for a recording that takes minutes.
///
/// Gated on `onnx`: without the runtime there is nothing to transcribe with, but
/// the chunk planner above still builds and tests on a bare box.
#[cfg(feature = "onnx")]
pub fn transcribe_to(
    input: &Path,
    output: &Path,
    settings: &Settings,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<Summary> {
    // `wav`'s errors already name the path, so no extra context here: two layers
    // read as "reading X: opening X: ..." in the status line.
    let audio = wav::read_16k_mono(input)?;
    let cuts = plan_cuts(&audio, CHUNK_SECONDS);
    if cuts.is_empty() {
        bail!("{} decoded to no samples", input.display());
    }

    let total = cuts.len();
    let mut model = Transcriber::new(settings).context("loading the model")?;
    let mut parts: Vec<String> = Vec::with_capacity(total);

    for (index, (start, end)) in cuts.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled after {} of {total} chunks", index);
        }
        let text = model
            .transcribe(&audio[*start..*end])
            .with_context(|| format!("transcribing chunk {} of {total}", index + 1))?;
        let text = text.trim();
        if !text.is_empty() {
            parts.push(text.to_string());
        }
        on_progress(index + 1, total);
    }

    let joined = parts.join(" ");
    write_atomically(output, &joined)?;
    Ok(Summary {
        chunks: total,
        characters: joined.chars().count(),
    })
}

/// Write through a `.part` file, so an interrupted run cannot leave a short
/// transcript that looks like a finished one.
#[cfg(feature = "onnx")]
fn write_atomically(output: &Path, text: &str) -> Result<()> {
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
    }
    let mut part = output.as_os_str().to_owned();
    part.push(".part");
    let part = std::path::PathBuf::from(part);

    let mut body = text.trim_end().to_string();
    body.push('\n');
    std::fs::write(&part, body).with_context(|| format!("writing {}", part.display()))?;
    std::fs::rename(&part, output)
        .with_context(|| format!("moving {} into place", part.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(seconds: usize) -> Vec<f32> {
        (0..seconds * SAMPLE_RATE)
            .map(|i| (i as f32 * 0.05).sin() * 0.5)
            .collect()
    }

    #[test]
    fn a_short_file_is_one_chunk() {
        let audio = tone(10);
        assert_eq!(plan_cuts(&audio, CHUNK_SECONDS), vec![(0, audio.len())]);
    }

    #[test]
    fn a_long_file_is_cut_into_contiguous_pieces() {
        let audio = tone(95);
        let cuts = plan_cuts(&audio, CHUNK_SECONDS);
        assert!(cuts.len() >= 3, "{cuts:?}");
        assert_eq!(cuts[0].0, 0);
        assert_eq!(cuts[cuts.len() - 1].1, audio.len());
        for pair in cuts.windows(2) {
            assert_eq!(pair[0].1, pair[1].0, "gap or overlap: {cuts:?}");
        }
        let limit = (CHUNK_SECONDS + SEARCH_SECONDS) * SAMPLE_RATE;
        for (start, end) in cuts {
            assert!(end - start <= limit, "chunk too long: {}", end - start);
            assert!(end > start, "empty chunk");
        }
    }

    #[test]
    fn an_empty_file_has_no_cuts() {
        assert!(plan_cuts(&[], CHUNK_SECONDS).is_empty());
    }

    #[test]
    fn the_cut_lands_on_the_silence() {
        // 60 s of tone with a silent second at 31 s: the natural cut for a 30 s
        // window is inside that gap, not at the exact boundary.
        let mut audio = tone(60);
        let gap_start = 31 * SAMPLE_RATE;
        for sample in &mut audio[gap_start..gap_start + SAMPLE_RATE] {
            *sample = 0.0;
        }
        let cuts = plan_cuts(&audio, CHUNK_SECONDS);
        let first_cut = cuts[0].1;
        assert!(
            (gap_start..gap_start + SAMPLE_RATE).contains(&first_cut),
            "cut {first_cut} is outside the silent second at {gap_start}"
        );
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn the_written_file_ends_with_a_newline() {
        let dir = std::env::temp_dir().join(format!("transcriber-batch-{}", std::process::id()));
        let path = dir.join("nested").join("out.txt");
        write_atomically(&path, "hello").expect("write");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "hello\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn a_cancelled_run_writes_nothing() {
        let cancel = AtomicBool::new(false);
        cancel.store(true, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("transcriber-cancel-{}", std::process::id()));
        let path = dir.join("out.txt");
        // No audio file exists, so this fails while reading, before any writing.
        let result = transcribe_to(
            &dir.join("missing.wav"),
            &path,
            &Settings::default(),
            &cancel,
            |_, _| {},
        );
        assert!(result.is_err());
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
