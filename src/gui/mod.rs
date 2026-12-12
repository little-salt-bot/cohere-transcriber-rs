//! The desktop app: settings window, overlay, and tray.
//!
//! Behind the `gui` feature. Nothing here runs on a headless box, but it must
//! still *compile* there, which is why it depends on no audio device at build
//! time.

mod settings_window;

pub use settings_window::SettingsApp;

use cohere_transcriber_rs::config::{settings_path, Settings};

/// Open the settings window and block until it closes.
pub fn run() -> eframe::Result<()> {
    #[cfg(target_os = "linux")]
    if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
        // winit's own message names its source file and is unreadable. Say what the
        // user can act on instead.
        return Err(eframe::Error::AppCreation(Box::new(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "no display server found. Set DISPLAY or WAYLAND_DISPLAY to open the \
             settings window, or use the subcommands (`transcriber show`, \
             `transcriber replace`) on a headless machine.",
        ))));
    }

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
        Box::new(move |_cc| Ok(Box::new(SettingsApp::new(settings, path)))),
    )
}
