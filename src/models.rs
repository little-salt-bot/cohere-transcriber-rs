//! Where the model lives, and how a fresh machine gets one.
//!
//! A released binary has no business pointing at a path on the machine that built
//! it. Resolution order:
//!
//! 1. `TRANSCRIBER_MODEL_DIR`, if set.
//! 2. `<platform config dir>/cohere-transcriber/models`.
//!
//! What lands in that directory:
//!
//! - `features.onnx` is **embedded** in the binary (165 KB) and written out on first
//!   use. It is self-contained, so there is no `.data` sidecar to ship.
//! - The large graphs come from a manifest: embedded by default, so the pinned URL and
//!   checksums ship with the binary, and replaceable so a moved release or a different
//!   model needs no rebuild. See [`Manifest`].
//! - `vocab.txt` is **embedded** and read from memory. Nothing to place on disk.

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Overrides the model directory. Everything in it is still checksum-verified.
pub const MODEL_DIR_ENV: &str = "TRANSCRIBER_MODEL_DIR";

/// Set to any value to forbid network access. A missing graph then fails with an
/// explanation instead of a multi-hundred-megabyte download.
pub const NO_DOWNLOAD_ENV: &str = "TRANSCRIBER_NO_DOWNLOAD";

/// Path to a JSON manifest replacing the embedded one. Use this to point at a
/// different model, not just a different mirror.
pub const MANIFEST_ENV: &str = "TRANSCRIBER_MODEL_MANIFEST";

/// Overrides only `base_url` in the manifest. The cheap knob for a moved release or a
/// mirror, when the file names and checksums are unchanged.
pub const URL_ENV: &str = "TRANSCRIBER_MODEL_URL";

/// The default manifest, compiled in so the binary pins a URL and checksums without
/// any file beside it. Still overridable at runtime -- see [`manifest`].
const DEFAULT_MANIFEST: &str = include_str!("../assets/model-manifest.json");

/// The front end, embedded. Self-contained: no external-data sidecar.
const FEATURES_ONNX: &[u8] = include_bytes!("../assets/features_inline.onnx");

/// The token table, embedded. 178 KB, read straight from memory.
pub const VOCAB: &str = include_str!("../assets/vocab.txt");

pub const FEATURES_GRAPH: &str = "features.onnx";

/// One downloadable graph.
#[derive(Debug, Clone, Deserialize)]
pub struct Graph {
    /// Plain file name inside the model directory. Rejected if it contains a separator.
    pub name: String,
    /// Lowercase hex SHA-256 of the complete file.
    pub sha256: String,
    /// Exact byte length, used as a cheap "is it already here" test.
    pub size: u64,
}

/// What to download and from where.
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    /// Directory part of the URL. `/<name>` is appended per graph.
    pub base_url: String,
    pub graphs: Vec<Graph>,
}

/// The manifest in force: `TRANSCRIBER_MODEL_MANIFEST`, else the embedded default,
/// with `TRANSCRIBER_MODEL_URL` applied on top if present.
pub fn manifest() -> Result<Manifest> {
    let mut manifest: Manifest = match std::env::var_os(MANIFEST_ENV) {
        Some(value) => {
            let path = PathBuf::from(value);
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {MANIFEST_ENV} at {}", path.display()))?;
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?
        }
        None => serde_json::from_str(DEFAULT_MANIFEST)
            .context("the embedded model manifest is malformed")?,
    };

    if let Some(url) = std::env::var_os(URL_ENV) {
        manifest.base_url = url.to_string_lossy().into_owned();
    }
    manifest.base_url = manifest.base_url.trim_end_matches('/').to_string();

    validate(&manifest)?;
    Ok(manifest)
}

/// A manifest is untrusted input once it comes from a file, so check it before it can
/// name a path or a URL. The name check is the security-relevant one: a name like
/// `../../.bashrc` would otherwise be written outside the model directory.
fn validate(manifest: &Manifest) -> Result<()> {
    if manifest.base_url.is_empty() {
        bail!("model manifest has an empty base_url");
    }
    if !manifest.base_url.starts_with("https://") && !manifest.base_url.starts_with("http://") {
        bail!(
            "model manifest base_url must be an http(s) URL, got {:?}",
            manifest.base_url
        );
    }
    if manifest.graphs.is_empty() {
        bail!("model manifest lists no graphs");
    }

    let mut seen = HashSet::new();
    for graph in &manifest.graphs {
        if graph.name.is_empty()
            || graph.name.contains('/')
            || graph.name.contains('\\')
            || graph.name == "."
            || graph.name == ".."
        {
            bail!(
                "model manifest graph name {:?} is not a plain file name",
                graph.name
            );
        }
        if graph.name == FEATURES_GRAPH {
            bail!(
                "{FEATURES_GRAPH} is embedded in the binary and must not be listed as a download"
            );
        }
        if graph.size == 0 {
            bail!("model manifest graph {} has size 0", graph.name);
        }
        if graph.sha256.len() != 64 || !graph.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
            bail!(
                "model manifest graph {} needs a 64-character hex sha256, got {:?}",
                graph.name,
                graph.sha256
            );
        }
        if !seen.insert(graph.name.as_str()) {
            bail!("model manifest lists {} twice", graph.name);
        }
    }
    Ok(())
}

/// Config directory plus `models`, matching where `settings.json` already lives.
pub fn model_dir() -> PathBuf {
    if let Some(explicit) = std::env::var_os(MODEL_DIR_ENV) {
        return PathBuf::from(explicit);
    }
    crate::config::config_dir().join("models")
}

/// Path to one graph inside `dir`.
pub fn graph_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(name)
}

/// One step of a model download, for a caller that draws its own progress.
///
/// `index == 0` is the opening notice: `size` is then the total still to fetch and
/// `name` is empty. Every later step describes one file.
#[derive(Clone, Debug, PartialEq)]
pub struct Progress {
    pub index: usize,
    pub total: usize,
    pub name: String,
    pub done: u64,
    pub size: u64,
    /// Bytes per second, measured on this file so far.
    pub rate: f64,
}

impl Progress {
    pub fn percent(&self) -> f64 {
        if self.size == 0 {
            0.0
        } else {
            100.0 * self.done as f64 / self.size as f64
        }
    }

    /// Whole percent, rounded down so a nearly finished file does not read "100%"
    /// while there are still bytes left.
    fn whole_percent(&self) -> u64 {
        self.percent().floor() as u64
    }

    /// Compact form: the overlay status line is 460 px wide and shares it with a
    /// meter and four buttons, so the file name lives in the hover text instead.
    pub fn short(&self) -> String {
        if self.index == 0 {
            return format!("Downloading {} MB", self.size / 1_000_000);
        }
        format!(
            "Downloading {}/{} • {}%",
            self.index,
            self.total,
            self.whole_percent()
        )
    }

    /// One line, for a terminal or hover text.
    pub fn line(&self) -> String {
        if self.index == 0 {
            return format!("Downloading {} MB of models", self.size / 1_000_000);
        }
        format!(
            "[{}/{}] {} {}% ({:.0}/{:.0} MB, {:.1} MB/s)",
            self.index,
            self.total,
            self.name,
            self.whole_percent(),
            self.done as f64 / 1e6,
            self.size as f64 / 1e6,
            self.rate / 1e6
        )
    }
}

/// Bring `dir` to a usable state, drawing a self-overwriting line per file on stderr.
/// Idempotent, so it is safe to call on every start.
///
/// `progress` is `false` when stdout is being piped into another program. Use
/// [`ensure_with`] to report somewhere other than stderr.
pub fn ensure(dir: &Path, progress: bool) -> Result<()> {
    ensure_with(dir, |step| {
        if !progress {
            return;
        }
        if step.index == 0 {
            eprintln!(
                "model files missing; downloading {} MB into {}",
                step.size / 1_000_000,
                dir.display()
            );
        } else if step.done >= step.size {
            eprintln!("\r{}", step.line());
        } else {
            eprint!("\r{}", step.line());
            let _ = std::io::stderr().flush();
        }
    })
}

/// [`ensure`], with every step handed to `on_progress` instead of drawn on stderr.
///
/// The callback fires only when something is missing, so a complete install reports
/// nothing. It is called from the downloading thread, roughly every 120 ms.
pub fn ensure_with(dir: &Path, mut on_progress: impl FnMut(Progress)) -> Result<()> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating model directory {}", dir.display()))?;

    let features = graph_path(dir, FEATURES_GRAPH);
    if !features.is_file() {
        std::fs::write(&features, FEATURES_ONNX)
            .with_context(|| format!("writing embedded front end to {}", features.display()))?;
    }

    let manifest = manifest()?;
    let missing: Vec<&Graph> = manifest
        .graphs
        .iter()
        .filter(|g| !has_expected_size(&graph_path(dir, &g.name), g.size))
        .collect();

    if missing.is_empty() {
        return Ok(());
    }

    if std::env::var_os(NO_DOWNLOAD_ENV).is_some() {
        bail!(
            "{NO_DOWNLOAD_ENV} is set but {} is incomplete: missing {}.\n\
             Unset it to download from {}, or place the graphs there yourself.",
            dir.display(),
            missing
                .iter()
                .map(|g| g.name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            manifest.base_url
        );
    }

    let total_bytes: u64 = missing.iter().map(|g| g.size).sum();
    on_progress(Progress {
        index: 0,
        total: missing.len(),
        name: String::new(),
        done: 0,
        size: total_bytes,
        rate: 0.0,
    });

    for (index, graph) in missing.iter().enumerate() {
        let dest = graph_path(dir, &graph.name);
        fetch(
            &manifest.base_url,
            graph,
            &dest,
            index + 1,
            missing.len(),
            &mut on_progress,
        )?;

        let actual = sha256_of(&dest)?;
        if !actual.eq_ignore_ascii_case(&graph.sha256) {
            let _ = std::fs::remove_file(&dest);
            bail!(
                "checksum mismatch for {}: expected {}, got {}\n\
                 The file was removed. Retry, or fetch it by hand from {}/{}",
                graph.name,
                graph.sha256,
                actual,
                manifest.base_url,
                graph.name
            );
        }
    }

    Ok(())
}

fn has_expected_size(path: &Path, size: u64) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() == size)
        .unwrap_or(false)
}

/// Download one graph to `dest`, writing through a `.part` file so an interrupted run
/// cannot leave a short file that looks complete.
fn fetch(
    base_url: &str,
    graph: &Graph,
    dest: &Path,
    index: usize,
    total: usize,
    on_progress: &mut impl FnMut(Progress),
) -> Result<()> {
    let url = format!("{base_url}/{}", graph.name);
    let part = dest.with_extension("part");

    let resp = ureq::get(&url)
        .call()
        .with_context(|| format!("requesting {url}"))?;

    let declared: u64 = resp
        .header("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if declared != 0 && declared != graph.size {
        bail!(
            "{} is {} bytes at {url} but the manifest says {}",
            graph.name,
            declared,
            graph.size
        );
    }

    let mut reader = resp.into_reader();
    let mut writer = BufWriter::new(
        File::create(&part).with_context(|| format!("creating {}", part.display()))?,
    );

    let mut buf = vec![0u8; 1 << 20];
    let mut done: u64 = 0;
    let started = Instant::now();
    let mut last_draw = Instant::now();

    loop {
        let n = reader.read(&mut buf).context("reading response body")?;
        if n == 0 {
            break;
        }
        writer
            .write_all(&buf[..n])
            .with_context(|| format!("writing {}", part.display()))?;
        done += n as u64;

        // The last step is emitted below, so skip a duplicate 100% tick.
        if done < graph.size && last_draw.elapsed().as_millis() >= 120 {
            last_draw = Instant::now();
            on_progress(Progress {
                index,
                total,
                name: graph.name.clone(),
                done,
                size: graph.size,
                rate: done as f64 / started.elapsed().as_secs_f64().max(0.001),
            });
        }
    }

    writer.flush().context("flushing download")?;
    drop(writer);

    if done != graph.size {
        let _ = std::fs::remove_file(&part);
        bail!(
            "{} downloaded {} bytes, the manifest says {}",
            graph.name,
            done,
            graph.size
        );
    }

    std::fs::rename(&part, dest)
        .with_context(|| format!("moving {} into place", part.display()))?;

    // A last step at 100%, so a caller watching `done >= size` closes the file.
    on_progress(Progress {
        index,
        total,
        name: graph.name.clone(),
        done: graph.size,
        size: graph.size,
        rate: done as f64 / started.elapsed().as_secs_f64().max(0.001),
    });
    Ok(())
}

/// Hash a file in 1 MB chunks so a 473 MB graph does not need 473 MB of RAM.
pub fn sha256_of(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut reader =
        BufReader::new(File::open(path).with_context(|| format!("opening {}", path.display()))?);
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Report what is present and usable, for `transcriber models`.
pub fn report(dir: &Path) -> Result<String> {
    let manifest = manifest()?;
    let mut out = String::new();
    out.push_str(&format!("model directory: {}\n", dir.display()));
    out.push_str(&format!("source:          {}\n", manifest.base_url));

    let features = graph_path(dir, FEATURES_GRAPH);
    out.push_str(&format!(
        "  {:<26} {}\n",
        FEATURES_GRAPH,
        if features.is_file() {
            "present"
        } else {
            "missing (written on first run)"
        }
    ));

    for graph in &manifest.graphs {
        let path = graph_path(dir, &graph.name);
        let state = match std::fs::metadata(&path) {
            Ok(m) if m.len() == graph.size => format!("present, {} MB", m.len() / 1_000_000),
            Ok(m) => format!("wrong size: {} of {} bytes", m.len(), graph.size),
            Err(_) => format!("missing, {} MB to download", graph.size / 1_000_000),
        };
        out.push_str(&format!("  {:<26} {}\n", graph.name, state));
    }

    out.push_str(&format!("  {:<26} embedded in the binary\n", "vocab.txt"));
    Ok(out)
}

/// Fail early with a useful message when the graphs are absent and downloads are off.
pub fn require_present(dir: &Path) -> Result<()> {
    let features = graph_path(dir, FEATURES_GRAPH);
    if !features.is_file() {
        return Err(anyhow!(
            "no {} in {}\nRun `transcriber models` to fetch what is missing.",
            FEATURES_GRAPH,
            dir.display()
        ));
    }
    for graph in &manifest()?.graphs {
        if !graph_path(dir, &graph.name).is_file() {
            bail!(
                "missing {} in {}\nRun `transcriber models` to fetch what is missing.",
                graph.name,
                dir.display()
            );
        }
    }
    Ok(())
}
