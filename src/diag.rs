//! Diagnostic log and a one-file report the user can send back.
//!
//! A released build has no console, so a crash leaves the user with nothing to
//! share. Every step on the dictation path therefore appends a timestamped line to
//! `<config>/logs/transcriber.log`, and [`report`] packs that log with the machine
//! details and the newest system crash report into one text file.
//!
//! Nothing here needs a dependency: timestamps come from `SystemTime` and a short
//! civil-date conversion, and rotation is a rename once the file passes
//! [`MAX_LOG_BYTES`].

use anyhow::{Context, Result};
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::config::{config_dir, Settings};

/// Rotate once the log passes this size, so a long-lived app cannot fill the disk.
const MAX_LOG_BYTES: u64 = 2 * 1024 * 1024;
/// Lines kept from the end of the log in a report.
const REPORT_LINES: usize = 600;
/// Bytes kept from one crash report.
const CRASH_BYTES: usize = 120 * 1024;

/// `<config>/logs/transcriber.log`.
pub fn log_path() -> PathBuf {
    config_dir().join("logs").join("transcriber.log")
}

/// One writer at a time: two threads appending at once would interleave mid-line.
static WRITE: Mutex<()> = Mutex::new(());

/// Append one timestamped line. Never fails: a log that cannot be written must not
/// take the app down with it.
pub fn note(scope: &str, message: impl AsRef<str>) {
    let line = format!("{} {scope}: {}\n", stamp(), message.as_ref());
    let _guard = WRITE.lock();
    let path = log_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if fs::metadata(&path).is_ok_and(|meta| meta.len() > MAX_LOG_BYTES) {
        let _ = fs::rename(&path, path.with_extension("log.1"));
    }
    if let Ok(mut file) = fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = file.write_all(line.as_bytes());
    }
}

/// UTC timestamp to millisecond precision, e.g. `2026-12-16T18:44:43.752Z`.
pub fn stamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let seconds = now.as_secs();
    let days = (seconds / 86_400) as i64;
    let rest = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        rest / 3600,
        (rest % 3600) / 60,
        rest % 60,
        now.subsec_millis()
    )
}

/// File-name friendly timestamp, e.g. `20261216-184443`.
pub fn compact_stamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let seconds = now.as_secs();
    let days = (seconds / 86_400) as i64;
    let rest = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        rest / 3600,
        (rest % 3600) / 60,
        rest % 60
    )
}

/// Days since 1970-01-01 to `(year, month, day)`. Howard Hinnant's civil-date
/// algorithm, valid for every date this app can see.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (year + i64::from(month <= 2), month, day)
}

/// Default file name for a report: one per save, never overwriting the last.
pub fn default_report_name() -> String {
    format!("transcriber-diagnostics-{}.txt", compact_stamp())
}

/// Default save location: the Desktop when it exists, else the config directory.
pub fn default_report_path() -> PathBuf {
    let name = default_report_name();
    if let Some(home) = dirs::home_dir() {
        let desktop = home.join("Desktop");
        if desktop.is_dir() {
            return desktop.join(name);
        }
    }
    config_dir().join(name)
}

/// Write the report to `path`, creating the parent directory when needed.
pub fn write_report(path: &Path) -> Result<PathBuf> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
    }
    fs::write(path, report()).with_context(|| format!("writing {}", path.display()))?;
    Ok(path.to_path_buf())
}

/// The whole report: environment, settings summary, log tail, crash reports.
///
/// The API key is never included. Everything else is what the app itself reads,
/// so a report can be sent without editing it first.
pub fn report() -> String {
    let mut out = String::new();
    let settings = Settings::load(&crate::config::settings_path()).ok();

    let _ = writeln!(out, "Cohere Transcriber diagnostics");
    let _ = writeln!(out, "generated: {}", stamp());
    let _ = writeln!(out, "version: {}", env!("CARGO_PKG_VERSION"));
    let _ = writeln!(
        out,
        "build: {}{}",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        if cfg!(feature = "tray") { " +tray" } else { "" }
    );
    let _ = writeln!(out, "os: {}", std::env::consts::OS);
    let _ = writeln!(out, "arch: {}", std::env::consts::ARCH);
    let _ = writeln!(
        out,
        "exe: {}",
        std::env::current_exe()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|error| format!("<unknown: {error}>"))
    );
    let _ = writeln!(out, "config dir: {}", config_dir().display());
    let _ = writeln!(out, "log file: {}", log_path().display());

    let _ = writeln!(out, "\n-- model files --");
    out.push_str(&model_files());

    let _ = writeln!(out, "\n-- settings --");
    match &settings {
        Some(settings) => out.push_str(&settings_summary(settings)),
        None => out.push_str("settings.json could not be read\n"),
    }

    let _ = writeln!(out, "\n-- log (last {REPORT_LINES} lines) --");
    out.push_str(&log_tail());

    // The tray writes its own file: menu clicks and the platform events behind
    // them. Kept separate from the main log so a tray loop cannot bury it.
    let tray_log = config_dir().join("tray.log");
    if tray_log.is_file() {
        let _ = writeln!(out, "\n-- tray log --");
        out.push_str(&tail_of(&tray_log));
    }

    let crash_log = config_dir().join("crash.log");
    if crash_log.is_file() {
        let _ = writeln!(out, "\n-- panic log --");
        out.push_str(&tail_of(&crash_log));
    }

    let _ = writeln!(out, "\n-- system crash reports --");
    out.push_str(&crash_reports());

    out
}

/// Settings that explain a failure, with the API key left out on purpose.
fn settings_summary(settings: &Settings) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "model_id: {}", settings.model_id);
    let _ = writeln!(out, "language: {}", settings.language);
    let _ = writeln!(out, "transcript_mode: {}", settings.transcript_mode);
    let _ = writeln!(out, "microphone_name: {:?}", settings.microphone_name);
    let _ = writeln!(out, "injection_method: {}", settings.injection_method);
    let _ = writeln!(
        out,
        "append_trailing_space: {}",
        settings.append_trailing_space
    );
    let _ = writeln!(out, "replacement rules: {}", settings.replacements.len());
    let _ = writeln!(out, "ai cleanup enabled: {}", settings.postprocess.enabled);
    let _ = writeln!(out, "ai cleanup model: {}", settings.postprocess.model);
    let _ = writeln!(
        out,
        "ai cleanup base_url: {}",
        settings.postprocess.base_url
    );
    out
}

/// Every graph in the model directory with its size, or why it is missing.
fn model_files() -> String {
    let dir = crate::models::model_dir();
    let mut out = format!("model dir: {}\n", dir.display());
    let Ok(entries) = fs::read_dir(&dir) else {
        out.push_str("model directory is missing or unreadable\n");
        return out;
    };
    let mut rows: Vec<(String, u64)> = entries
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            let meta = entry.metadata().ok()?;
            if !meta.is_file() {
                return None;
            }
            Some((entry.file_name().to_string_lossy().to_string(), meta.len()))
        })
        .collect();
    rows.sort();
    for (name, bytes) in rows {
        let _ = writeln!(out, "  {name}  {:.1} MB", bytes as f64 / 1_048_576.0);
    }
    out
}

/// The last [`REPORT_LINES`] lines of the log file, or a note that there is none.
fn log_tail() -> String {
    tail_of(&log_path())
}

/// The last lines of one log file, or a note that it does not exist.
fn tail_of(path: &Path) -> String {
    let Ok(text) = fs::read_to_string(path) else {
        return format!("no log at {}\n", path.display());
    };
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(REPORT_LINES);
    let mut out = String::new();
    if start > 0 {
        let _ = writeln!(out, "(skipped {start} earlier lines)");
    }
    for line in &lines[start..] {
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Newest system crash reports for this app, newest first.
///
/// macOS writes one `.ips` file per crash into `~/Library/Logs/DiagnosticReports`.
/// The stack trace names the crashing function only when the binary carries
/// symbols, which is what the debug profile is for.
fn crash_reports() -> String {
    let dirs = crash_report_dirs();
    let mut found: Vec<PathBuf> = Vec::new();
    for dir in &dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.filter_map(|entry| entry.ok()) {
            let path = entry.path();
            let name = path
                .file_name()
                .map(|name| name.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            let is_ours = name.starts_with("transcriber")
                || name.contains("cohere transcriber")
                || name.contains("cohere-transcriber");
            if is_ours && path.is_file() {
                found.push(path);
            }
        }
    }
    if found.is_empty() {
        return format!(
            "none found in {}\n",
            dirs.first()
                .map(|dir| dir.display().to_string())
                .unwrap_or_default()
        );
    }
    found.sort_by_key(|path| {
        fs::metadata(path)
            .and_then(|meta| meta.modified())
            .ok()
            .map(std::cmp::Reverse)
    });
    let mut out = String::new();
    for path in found.iter().take(2) {
        let _ = writeln!(out, "### {}", path.display());
        match fs::read(path) {
            Ok(bytes) => {
                let head = &bytes[..bytes.len().min(CRASH_BYTES)];
                out.push_str(&String::from_utf8_lossy(head));
                if bytes.len() > CRASH_BYTES {
                    let _ = writeln!(out, "\n(truncated: {CRASH_BYTES} of {} bytes)", bytes.len());
                }
                out.push('\n');
            }
            Err(error) => {
                let _ = writeln!(out, "could not read: {error}");
            }
        }
    }
    out
}

fn crash_report_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = dirs::home_dir() {
        dirs.push(home.join("Library").join("Logs").join("DiagnosticReports"));
    }
    dirs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_epoch_is_the_first_of_january_1970() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_723), (2024, 1, 1));
    }

    #[test]
    fn a_stamp_names_a_utc_date_and_time() {
        // 2023-11-14T22:13:20Z
        let (year, month, day) = civil_from_days(19_675);
        assert_eq!((year, month, day), (2023, 11, 14));
        let stamp = stamp();
        assert!(stamp.ends_with('Z'));
        assert_eq!(stamp.len(), "2026-12-16T18:44:43.752Z".len());
    }

    #[test]
    fn a_note_lands_in_the_log_file() {
        let before = fs::read_to_string(log_path()).unwrap_or_default();
        note("test", "a line for the diag test");
        let after = fs::read_to_string(log_path()).expect("the log file should exist");
        assert!(after.len() >= before.len());
        assert!(after.contains("test: a line for the diag test"));
    }

    #[test]
    fn the_report_names_the_version_and_the_platform() {
        let text = report();
        assert!(text.contains(env!("CARGO_PKG_VERSION")));
        assert!(text.contains(std::env::consts::ARCH));
        assert!(text.contains("-- log"));
    }

    #[test]
    fn the_report_never_carries_the_api_key() {
        let mut settings = Settings::default();
        settings.postprocess.api_key = "sk-should-not-appear".to_string();
        assert!(!settings_summary(&settings).contains("sk-should-not-appear"));
    }

    #[test]
    fn a_report_lands_on_disk() {
        let path = std::env::temp_dir()
            .join(format!("transcriber-diag-{}", std::process::id()))
            .join("report.txt");
        let written = write_report(&path).expect("writing the report");
        assert!(written.is_file());
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
