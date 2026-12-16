//! The desktop app: floating overlay and settings window.
//!
//! Behind the `gui` feature. Nothing here runs on a headless box, but it must
//! still *compile* there, which is why it depends on no audio device at build
//! time.
//!
//! Two windows are two processes, not two viewports. The settings file is already
//! the contract between processes, so a second process is the whole IPC. That
//! keeps the overlay alive when the dialog closes and avoids sharing mutable
//! state across egui viewports.

pub mod download;
pub mod hotkeys;
pub mod overlay;
pub mod settings_window;

pub use overlay::Overlay;
pub use settings_window::SettingsApp;

use cohere_transcriber_rs::config::{settings_path, Settings};

/// winit reports a missing display by naming its own source file. Replace that
/// with something the user can act on.
#[cfg(target_os = "linux")]
fn require_display() -> Result<(), eframe::Error> {
    if std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some() {
        return Ok(());
    }
    Err(eframe::Error::AppCreation(Box::new(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        "no display server found. Set DISPLAY or WAYLAND_DISPLAY, or use the \
         subcommands (`transcriber show`, `transcriber replace`) on a headless machine.",
    ))))
}

#[cfg(not(target_os = "linux"))]
fn require_display() -> Result<(), eframe::Error> {
    Ok(())
}

/// Keep the app in the menu bar only. macOS reads LSUIElement from a bundle's
/// Info.plist; a loose binary has no plist, so set the same policy on the
/// running NSApplication. Call on the main thread before a window opens.
#[cfg(target_os = "macos")]
fn hide_dock_icon() {
    use objc2::MainThreadMarker;
    use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy};
    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
}

#[cfg(not(target_os = "macos"))]
fn hide_dock_icon() {}

/// Open the floating overlay and block until it closes.
pub fn run_overlay() -> eframe::Result<()> {
    require_display()?;
    hide_dock_icon();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([460.0, 104.0])
            .with_min_inner_size([400.0, 64.0])
            .with_max_inner_size([560.0, 600.0])
            .with_decorations(false)
            .with_transparent(true)
            .with_resizable(false)
            .with_always_on_top()
            .with_taskbar(false)
            .with_active(false)
            .with_title("Cohere Transcriber"),
        ..Default::default()
    };
    eframe::run_native(
        "Cohere Transcriber",
        options,
        Box::new(|_cc| Ok(Box::new(Overlay::new()))),
    )
}

/// Open the settings window and block until it closes.
pub fn run_settings(tab: settings_window::Tab) -> eframe::Result<()> {
    require_display()?;
    hide_dock_icon();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 640.0])
            .with_min_inner_size([760.0, 560.0])
            .with_title("Cohere Transcriber — Settings"),
        ..Default::default()
    };
    let path = settings_path();
    let settings = Settings::load(&path).unwrap_or_default();
    eframe::run_native(
        "Cohere Transcriber — Settings",
        options,
        Box::new(move |_cc| Ok(Box::new(SettingsApp::new(settings, path, tab)))),
    )
}
