// A released Windows build is a windowed app: double-clicking must not open a
// console. Debug builds keep it, so `transcriber --version` and the CI smoke run
// still have somewhere to write.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use cohere_transcriber_rs::{config::Settings, replace::Replacer};
use std::io::Read;
use std::path::PathBuf;

#[cfg(feature = "gui")]
mod gui;

#[cfg(test)]
mod crash_tests {
    use super::log_panics_to;

    #[test]
    fn a_panic_leaves_a_message_on_disk() {
        let dir = std::env::temp_dir().join(format!("transcriber-crash-{}", std::process::id()));
        let path = dir.join("crash.log");
        log_panics_to(path.clone());
        let _ = std::panic::catch_unwind(|| panic!("boom for the log test"));
        let text = std::fs::read_to_string(&path).expect("log_panics_to should write");
        assert!(text.contains("boom for the log test"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[derive(Parser)]
#[command(
    name = "transcriber",
    version,
    about = "Cohere Transcribe: on-device dictation with text replacement",
    long_about = "Rust rebuild of the Cohere Transcribe desktop app.\n\n\
                  No argument starts the GUI. Subcommands cover the headless paths: \
                  a one-shot file transcription for checking an install, the \
                  replacement engine on its own, and the settings file."
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Open the floating overlay. This is also what no argument does.
    Overlay,
    /// Open the settings window.
    Settings {
        /// Which tab to show first. Accepts a short handle or the tab's name.
        #[arg(long)]
        tab: Option<String>,
    },
    /// Transcribe a WAV file and print the text. No microphone, no injection.
    Transcribe {
        wav: PathBuf,
        /// Override the language for this run.
        #[arg(long)]
        language: Option<String>,
        /// Keep fillers like "uh" (overrides transcript_mode).
        #[arg(long)]
        verbatim: bool,
    },
    /// Apply the configured replacements to stdin and print the result.
    Replace,
    /// Print the settings file path, and create it with defaults when missing.
    SettingsPath,
    /// Print the resolved config as JSON.
    Show,
    /// List the microphone input devices the system reports.
    Mics,
    /// Check microphone and Accessibility permissions without prompting.
    Permissions,
    /// Run the AI cleanup pass over text and print the result. For checking an
    /// endpoint without dictating.
    Cleanup {
        /// The text to clean. Omit it to read stdin.
        text: Option<String>,
        /// Run even when the pass is switched off in settings.
        #[arg(long)]
        force: bool,
    },
    /// Type text into the focused window, the way a dictation would.
    Type {
        /// The text to type. Quote it: spaces are part of the argument.
        text: String,
    },
    /// Start dictation in the running app.
    Toggle,
    /// Start dictation in the running app and leave it recording.
    Start,
    /// Stop dictation and transcribe.
    Stop,
    /// Throw away the current recording.
    Cancel,
    /// Print the running app's state as JSON.
    Status,
    /// Check whether the running app answers on its control channel.
    Ping,
    /// Control commands that clash with a launch command name.
    #[command(subcommand)]
    Ctl(CtlCommand),
    /// Print or save the diagnostic report: environment, settings, log, and the
    /// newest system crash report. Send the saved file with a bug report.
    Logs {
        /// Write the report to a file instead of printing it.
        #[arg(long)]
        save: bool,
        /// Where `--save` writes. Defaults to a timestamped file on the Desktop.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Download the model graphs and report what is present. Run this once after
    /// installing; `transcribe` also does it on demand.
    Models,
    /// (macOS) Write a `Cohere Transcriber.app` bundle into a directory, holding
    /// an executable and an Info.plist that hides the Dock icon.
    #[cfg(target_os = "macos")]
    Bundle {
        /// Directory that will hold the new `.app` bundle.
        dir: PathBuf,
        /// Executable to bundle. Defaults to the running one.
        #[arg(long)]
        exe: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum CtlCommand {
    /// Ask the running app to show the overlay.
    Overlay,
    /// Ask the running app to open its settings window.
    Settings,
    /// Ask the running app to show itself.
    Show,
}

fn control(command: cohere_transcriber_rs::ipc::Command) -> Result<()> {
    let response = cohere_transcriber_rs::ipc::send(command)?;
    println!("{response}");
    Ok(())
}

/// A second double-click must do something visible instead of starting a rival
/// copy that would fight for the microphone, the control port, and the tray.
///
/// Returns the lock, which the caller must keep alive for the life of the process.
#[cfg(feature = "gui")]
fn hand_over_to_running_copy() -> Result<cohere_transcriber_rs::ipc::InstanceLock> {
    match cohere_transcriber_rs::ipc::InstanceLock::acquire_default()? {
        Some(lock) => Ok(lock),
        None => {
            // Another copy owns the lock. Ask it to show itself if it is answering,
            // then leave without touching the port or the tray.
            let _ = cohere_transcriber_rs::ipc::send(cohere_transcriber_rs::ipc::Command::Show);
            println!(
                "Cohere Transcriber is already running. Asked the existing copy to show itself."
            );
            std::process::exit(0);
        }
    }
}

/// A windowed build has no console, so a panic would otherwise be silent: the
/// window never appears and nothing says why. Leave the message on disk instead,
/// with a backtrace and a line in the main log so it lands in a saved report.
fn log_panics_to(path: PathBuf) {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default(info);
        cohere_transcriber_rs::diag::note("panic", format!("{info}"));
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            use std::io::Write;
            let _ = writeln!(
                file,
                "{} panic: {info}",
                cohere_transcriber_rs::diag::stamp()
            );
            let _ = writeln!(file, "{}", std::backtrace::Backtrace::force_capture());
        }
    }));
}

fn log_panics() {
    log_panics_to(cohere_transcriber_rs::config::config_dir().join("crash.log"));
}

fn main() -> Result<()> {
    log_panics();
    let cli = Cli::parse();
    match cli.command {
        None => {
            #[cfg(feature = "gui")]
            {
                // Held until the process ends. Dropping it would release the lock
                // and let a second copy start.
                let _instance = hand_over_to_running_copy()?;
                return gui::run_overlay().map_err(|error| anyhow::anyhow!("{error}"));
            }
            #[cfg(not(feature = "gui"))]
            {
                anyhow::bail!(
                    "this build has no GUI. Use `transcriber transcribe <file.wav>` for \
                     inference, or rebuild with --features gui."
                );
            }
        }
        Some(Command::Overlay) => {
            #[cfg(feature = "gui")]
            {
                // Held until the process ends. Dropping it would release the lock
                // and let a second copy start.
                let _instance = hand_over_to_running_copy()?;
                return gui::run_overlay().map_err(|error| anyhow::anyhow!("{error}"));
            }
            #[cfg(not(feature = "gui"))]
            {
                anyhow::bail!("this build has no GUI. Rebuild with --features gui.");
            }
        }
        Some(Command::Settings { tab }) => {
            #[cfg(feature = "gui")]
            {
                // One settings window per user: each click used to spawn another
                // process and another window. The lock is held until the window
                // closes, so a second launch exits instead of stacking windows.
                let lock_path = cohere_transcriber_rs::config::config_dir().join("settings.lock");
                let _settings_lock =
                    match cohere_transcriber_rs::ipc::InstanceLock::acquire(&lock_path)? {
                        Some(lock) => lock,
                        None => {
                            println!("Settings is already open.");
                            return Ok(());
                        }
                    };
                let tab = match tab {
                    Some(raw) => match gui::settings_window::parse_tab_arg(&raw) {
                        Some(tab) => tab,
                        None => anyhow::bail!(
                            "unknown tab `{raw}`. Valid tabs: {}",
                            gui::settings_window::TAB_NAMES
                        ),
                    },
                    None => gui::settings_window::Tab::AudioModel,
                };
                return gui::run_settings(tab).map_err(|error| anyhow::anyhow!("{error}"));
            }
            #[cfg(not(feature = "gui"))]
            {
                let _ = tab;
                anyhow::bail!("this build has no GUI. Rebuild with --features gui.");
            }
        }
        Some(Command::Transcribe {
            wav,
            language,
            verbatim,
        }) => {
            let mut settings = Settings::load(&cohere_transcriber_rs::config::settings_path())?;
            if let Some(language) = language {
                settings.language = language;
            }
            if verbatim {
                settings.transcript_mode =
                    cohere_transcriber_rs::config::TRANSCRIPT_VERBATIM.to_string();
            }
            let text = cohere_transcriber_rs::asr::transcribe_file(&wav, &settings)
                .context("transcription failed")?;
            let cleaned = Replacer::new(&settings.replacements).apply(&text).text;
            println!("{cleaned}");
        }
        Some(Command::Replace) => {
            let settings = Settings::load(&cohere_transcriber_rs::config::settings_path())?;
            let mut input = String::new();
            std::io::stdin().read_to_string(&mut input)?;
            let replacer = Replacer::new(&settings.replacements);
            print!("{}", replacer.apply(input.trim_end_matches('\n')).text);
        }
        Some(Command::SettingsPath) => {
            let path = cohere_transcriber_rs::config::settings_path();
            if !path.exists() {
                Settings::default().save(&path)?;
            }
            println!("{}", path.display());
        }
        Some(Command::Show) => {
            let settings = Settings::load(&cohere_transcriber_rs::config::settings_path())?;
            println!("{}", serde_json::to_string_pretty(&settings)?);
        }
        Some(Command::Cleanup { text, force }) => {
            use std::io::Read;

            let input = match text {
                Some(text) => text,
                None => {
                    let mut buffer = String::new();
                    std::io::stdin().read_to_string(&mut buffer)?;
                    buffer.trim_end().to_string()
                }
            };
            if input.trim().is_empty() {
                anyhow::bail!("nothing to clean: pass text as an argument or on stdin");
            }

            let settings = Settings::load(&cohere_transcriber_rs::config::settings_path())?;
            let mut config = settings.postprocess.clone();
            if force {
                config.enabled = true;
            }
            if !config.enabled {
                anyhow::bail!(
                    "AI cleanup is switched off in settings. Turn it on, or pass --force to try \
                     the configured endpoint anyway."
                );
            }

            // A cleanup failure is a real failure here, unlike in a dictation, where
            // the raw text is still worth typing.
            let glossary =
                cohere_transcriber_rs::postprocess::rules_as_glossary(&settings.replacements);
            let processor = cohere_transcriber_rs::postprocess::PostProcessor::new(&config);
            let result = processor.process(&input, &glossary);
            if let Some(error) = result.error {
                anyhow::bail!("AI cleanup did not run: {error}");
            }
            // A skip is not a failure, but printing the input back with no explanation
            // would look like the pass did nothing.
            if let Some(reason) = result.skipped {
                anyhow::bail!(
                    "AI cleanup was skipped ({reason}); the input is longer than the pass \
                     accepts, or it was empty."
                );
            }

            // Cleaned text on the first line, a one-line summary on stderr, so the
            // command stays usable in a pipe.
            println!("{}", result.text);
            eprintln!(
                "{} in, {} out, {:.2}s",
                input.chars().count(),
                result.text.chars().count(),
                result.elapsed_s
            );
        }
        Some(Command::Permissions) => {
            // The probe needs the audio stack, so it lives behind the same feature as
            // device enumeration.
            #[cfg(feature = "audio")]
            {
                let report = cohere_transcriber_rs::permissions::check_permissions();
                let payload = serde_json::json!({
                    "platform": report.platform,
                    "microphone": report.microphone.label(),
                    "accessibility": report.accessibility.label(),
                    "ready": report.ready(),
                    "detail": report.detail,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);

                // A non-zero exit is what a script or a CI job can branch on.
                if !report.ready() {
                    std::process::exit(1);
                }
            }
            #[cfg(not(feature = "audio"))]
            {
                anyhow::bail!(
                    "this build has no audio stack, so there is nothing to check. \
                     Rebuild with default features."
                );
            }
        }
        Some(Command::Mics) => {
            #[cfg(feature = "audio")]
            {
                let microphones = cohere_transcriber_rs::audio::list_microphones();
                if microphones.is_empty() {
                    println!("No microphone input devices reported.");
                } else {
                    for device in microphones {
                        println!(
                            "{}{}  {} ch, {} Hz",
                            if device.is_default { "* " } else { "  " },
                            device.name,
                            device.channels,
                            device.default_samplerate
                        );
                    }
                }
            }
            #[cfg(not(feature = "audio"))]
            {
                anyhow::bail!(
                    "this build has no microphone support. Rebuild with --features audio."
                );
            }
        }
        Some(Command::Type { text }) => {
            #[cfg(not(feature = "inject"))]
            let _ = &text;
            #[cfg(feature = "inject")]
            {
                let settings = Settings::load(&cohere_transcriber_rs::config::settings_path())?;
                let mut injector =
                    cohere_transcriber_rs::inject::TextInjector::new(&settings.injection_method);
                injector.inject(&text).context("typing the text")?;
                println!(
                    "Typed {} character(s) using the '{}' method.",
                    text.chars().count(),
                    settings.injection_method
                );
            }
            #[cfg(not(feature = "inject"))]
            {
                anyhow::bail!("this build cannot type. Rebuild with --features inject.");
            }
        }
        Some(Command::Toggle) => control(cohere_transcriber_rs::ipc::Command::Toggle)?,
        Some(Command::Start) => control(cohere_transcriber_rs::ipc::Command::Start)?,
        Some(Command::Stop) => control(cohere_transcriber_rs::ipc::Command::Stop)?,
        Some(Command::Cancel) => control(cohere_transcriber_rs::ipc::Command::Cancel)?,
        Some(Command::Status) => control(cohere_transcriber_rs::ipc::Command::Status)?,
        Some(Command::Ping) => control(cohere_transcriber_rs::ipc::Command::Ping)?,
        Some(Command::Ctl(action)) => {
            let command = match action {
                CtlCommand::Overlay => cohere_transcriber_rs::ipc::Command::Overlay,
                CtlCommand::Settings => cohere_transcriber_rs::ipc::Command::Settings,
                CtlCommand::Show => cohere_transcriber_rs::ipc::Command::Show,
            };
            control(command)?;
        }
        Some(Command::Logs { save, out }) => {
            use cohere_transcriber_rs::diag;
            if !save {
                print!("{}", diag::report());
            } else {
                let path = out.unwrap_or_else(diag::default_report_path);
                let written = diag::write_report(&path)?;
                println!("{}", written.display());
            }
        }
        Some(Command::Models) => {
            let dir = cohere_transcriber_rs::models::model_dir();
            cohere_transcriber_rs::models::ensure(&dir, true)?;
            print!("{}", cohere_transcriber_rs::models::report(&dir)?);
        }
        #[cfg(target_os = "macos")]
        Some(Command::Bundle { dir, exe }) => {
            let exe = match exe {
                Some(path) => path,
                None => std::env::current_exe()?,
            };
            let app = dir.join(cohere_transcriber_rs::bundle::APP_BUNDLE);
            cohere_transcriber_rs::bundle::write_app_bundle(&exe, &app, env!("CARGO_PKG_VERSION"))?;
            println!("{}", app.display());
        }
    }
    Ok(())
}
