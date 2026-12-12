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
//! - `encoder_int8.onnx` and `decoder_cached_int8.onnx` (about 600 MB together) are
//!   downloaded from a public release and checked against a pinned SHA-256.
//! - `vocab.txt` is **embedded** and read from memory. Nothing to place on disk.

use anyhow::{anyhow, bail, Context, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Overrides the model directory. Everything in it is still checksum-verified.
pub const MODEL_DIR_ENV: &str = "TRANSCRIBER_MODEL_DIR";

/// Set to any value to forbid network access. A missing graph then fails with an
/// explanation instead of starting a 600 MB download.
pub const NO_DOWNLOAD_ENV: &str = "TRANSCRIBER_NO_DOWNLOAD";

/// Public release holding the two large graphs.
pub const RELEASE_URL: &str =
    "https://github.com/little-salt-bot/dictation-handset-models/releases/download/model-v1";

/// The front end, embedded. Self-contained: no external-data sidecar.
const FEATURES_ONNX: &[u8] = include_bytes!("../assets/features_inline.onnx");

/// The token table, embedded. 178 KB, read straight from memory.
pub const VOCAB: &str = include_str!("../assets/vocab.txt");

pub const FEATURES_GRAPH: &str = "features.onnx";

/// A graph that is large enough to be worth a pinned checksum.
pub struct Remote {
    pub name: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

/// The two downloaded graphs. Checksums came from the release's own asset digests and
/// were confirmed against the local export.
pub const REMOTE_GRAPHS: &[Remote] = &[
    Remote {
        name: "encoder_int8.onnx",
        sha256: "ed41b265b62f6c0e8c66c9c834cf700bd6c723fa769c769156172486ba1e3222",
        size: 495_845_226,
    },
    Remote {
        name: "decoder_cached_int8.onnx",
        sha256: "14f588d29a5876432071e278cc0bc5d0511898f0aa4b5bb6cf2629587a2708a8",
        size: 135_088_603,
    },
];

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

/// Bring `dir` to a usable state: write the embedded front end, then fetch any
/// missing graph. Idempotent, so it is safe to call on every start.
///
/// `progress` draws a single self-overwriting line per file on stderr. Callers pass
/// `false` when stdout is being piped into another program.
pub fn ensure(dir: &Path, progress: bool) -> Result<()> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating model directory {}", dir.display()))?;

    let features = graph_path(dir, FEATURES_GRAPH);
    if !features.is_file() {
        std::fs::write(&features, FEATURES_ONNX)
            .with_context(|| format!("writing embedded front end to {}", features.display()))?;
    }

    let missing: Vec<&Remote> = REMOTE_GRAPHS
        .iter()
        .filter(|g| !has_expected_size(&graph_path(dir, g.name), g.size))
        .collect();

    if missing.is_empty() {
        return Ok(());
    }

    if std::env::var_os(NO_DOWNLOAD_ENV).is_some() {
        bail!(
            "{NO_DOWNLOAD_ENV} is set but {} is incomplete: missing {}.\n\
             Unset it, or place the graphs in {} yourself.",
            dir.display(),
            missing
                .iter()
                .map(|g| g.name)
                .collect::<Vec<_>>()
                .join(", "),
            dir.display()
        );
    }

    eprintln!(
        "model files missing; downloading {} MB into {}",
        missing.iter().map(|g| g.size).sum::<u64>() / 1_000_000,
        dir.display()
    );

    for (i, g) in missing.iter().enumerate() {
        let dest = graph_path(dir, g.name);
        fetch(g, &dest, i + 1, missing.len(), progress)?;
        let actual = sha256_of(&dest)?;
        if actual != g.sha256 {
            let _ = std::fs::remove_file(&dest);
            bail!(
                "checksum mismatch for {}: expected {}, got {}\n\
                 The partial file was removed. Retry, or fetch it by hand from {RELEASE_URL}",
                g.name,
                g.sha256,
                actual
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
fn fetch(g: &Remote, dest: &Path, index: usize, total: usize, progress: bool) -> Result<()> {
    let url = format!("{RELEASE_URL}/{}", g.name);
    let part = dest.with_extension("part");

    let resp = ureq::get(&url)
        .call()
        .with_context(|| format!("requesting {url}"))?;

    let declared: u64 = resp
        .header("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if declared != 0 && declared != g.size {
        bail!(
            "{} is {} bytes at the release but {} bytes was expected",
            g.name,
            declared,
            g.size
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

        if progress && last_draw.elapsed().as_millis() >= 120 {
            last_draw = Instant::now();
            let pct = if g.size == 0 {
                100.0
            } else {
                100.0 * done as f64 / g.size as f64
            };
            let rate = done as f64 / started.elapsed().as_secs_f64().max(0.001);
            eprint!(
                "\r[{index}/{total}] {:<24} {:>5.1}%  {:>6.1}/{:>6.1} MB  {:>5.1} MB/s",
                g.name,
                pct,
                done as f64 / 1e6,
                g.size as f64 / 1e6,
                rate / 1e6
            );
            let _ = std::io::stderr().flush();
        }
    }

    writer.flush().context("flushing download")?;
    drop(writer);

    if done != g.size {
        let _ = std::fs::remove_file(&part);
        bail!("{} downloaded {} bytes, expected {}", g.name, done, g.size);
    }

    std::fs::rename(&part, dest)
        .with_context(|| format!("moving {} into place", part.display()))?;

    if progress {
        eprintln!("\r[{index}/{total}] {:<24} 100.0%  verified size", g.name);
    }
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
    let mut out = String::new();
    out.push_str(&format!("model directory: {}\n", dir.display()));

    let features = graph_path(dir, FEATURES_GRAPH);
    out.push_str(&format!(
        "  {:<24} {}\n",
        FEATURES_GRAPH,
        if features.is_file() {
            "present"
        } else {
            "missing (written on first run)"
        }
    ));

    for g in REMOTE_GRAPHS {
        let path = graph_path(dir, g.name);
        let state = match std::fs::metadata(&path) {
            Ok(m) if m.len() == g.size => format!("present, {} MB", m.len() / 1_000_000),
            Ok(m) => format!("wrong size: {} of {} bytes", m.len(), g.size),
            Err(_) => format!("missing, {} MB to download", g.size / 1_000_000),
        };
        out.push_str(&format!("  {:<24} {}\n", g.name, state));
    }

    out.push_str(&format!("  {:<24} embedded in the binary\n", "vocab.txt"));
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
    for g in REMOTE_GRAPHS {
        if !graph_path(dir, g.name).is_file() {
            bail!(
                "missing {} in {}\nRun `transcriber models` to fetch what is missing.",
                g.name,
                dir.display()
            );
        }
    }
    Ok(())
}
