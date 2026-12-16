//! macOS `.app` bundle writer.
//!
//! A bare binary has no Info.plist, so Finder cannot open it from the
//! Applications list and macOS shows it in the Dock. This writes the smallest
//! valid bundle: `Contents/MacOS` plus an Info.plist with `LSUIElement` set,
//! which keeps the app in the menu bar only.
//!
//! The writer is plain file IO, so it builds and tests on every platform.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

/// Display name and the `.app` directory name.
pub const APP_BUNDLE: &str = "Cohere Transcriber.app";
const EXECUTABLE: &str = "transcriber";
const BUNDLE_ID: &str = "com.nacly.cohere-transcriber";
const MINIMUM_MACOS: &str = "13.4";

/// The Info.plist for the bundle. `LSUIElement` hides the Dock icon and keeps
/// the app in the menu bar only.
pub fn info_plist(version: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>Cohere Transcriber</string>
    <key>CFBundleDisplayName</key>
    <string>Cohere Transcriber</string>
    <key>CFBundleIdentifier</key>
    <string>{BUNDLE_ID}</string>
    <key>CFBundleExecutable</key>
    <string>{EXECUTABLE}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleVersion</key>
    <string>{version}</string>
    <key>CFBundleShortVersionString</key>
    <string>{version}</string>
    <key>LSMinimumSystemVersion</key>
    <string>{MINIMUM_MACOS}</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>Cohere Transcriber records your voice for dictation.</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
"#
    )
}

/// Write `dst_app` (normally named `Cohere Transcriber.app`) with a copy of
/// `exe` as `Contents/MacOS/transcriber` and a fresh Info.plist.
pub fn write_app_bundle(exe: &Path, dst_app: &Path, version: &str) -> Result<()> {
    if !exe.is_file() {
        bail!("{} is not a file to bundle", exe.display());
    }
    if dst_app.exists() {
        std::fs::remove_dir_all(dst_app)
            .with_context(|| format!("replacing {}", dst_app.display()))?;
    }
    let macos = dst_app.join("Contents").join("MacOS");
    std::fs::create_dir_all(&macos).with_context(|| format!("creating {}", macos.display()))?;
    let target = macos.join(EXECUTABLE);
    std::fs::copy(exe, &target).with_context(|| format!("copying into {}", target.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755))
            .with_context(|| format!("making {} executable", target.display()))?;
    }
    let plist = dst_app.join("Contents").join("Info.plist");
    std::fs::write(&plist, info_plist(version))
        .with_context(|| format!("writing {}", plist.display()))?;
    Ok(())
}

/// Copy this executable into an `.app` under `/Applications`, so Spotlight and
/// Launchpad can open it. Falls back to `~/Applications` when `/Applications`
/// is not writable.
pub fn install_for_current_exe() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("locating the running executable")?;
    let version = env!("CARGO_PKG_VERSION");
    let mut errors = Vec::new();
    for root in install_roots() {
        let app = root.join(APP_BUNDLE);
        match write_app_bundle(&exe, &app, version) {
            Ok(()) => return Ok(app),
            Err(error) => errors.push(format!("{}: {error:#}", root.display())),
        }
    }
    bail!("could not write the app bundle: {}", errors.join("; "))
}

fn install_roots() -> Vec<PathBuf> {
    let mut roots = vec![PathBuf::from("/Applications")];
    if let Some(home) = dirs::home_dir() {
        roots.push(home.join("Applications"));
    }
    roots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plist_hides_the_dock_icon_and_names_the_binary() {
        let plist = info_plist("1.2.3");
        assert!(plist.contains("<key>LSUIElement</key>\n    <true/>"));
        assert!(plist.contains("<string>transcriber</string>"));
        assert!(plist.contains("<string>1.2.3</string>"));
    }

    #[test]
    fn a_bundle_holds_the_executable_and_the_plist() {
        let root = std::env::temp_dir().join(format!("transcriber-bundle-{}", std::process::id()));
        let exe = root.join("source-exe");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&exe, b"#!/bin/sh\n").unwrap();
        let app = root.join(APP_BUNDLE);
        write_app_bundle(&exe, &app, "0.9.4").unwrap();
        assert!(app.join("Contents/MacOS/transcriber").is_file());
        let plist = std::fs::read_to_string(app.join("Contents/Info.plist")).unwrap();
        assert!(plist.contains("LSUIElement"));
        // A second write replaces the bundle instead of failing on an existing dir.
        write_app_bundle(&exe, &app, "0.9.5").unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
