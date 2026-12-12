use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use cohere_transcriber_rs::{config::Settings, replace::Replacer};
use std::io::Read;
use std::path::PathBuf;

#[cfg(feature = "gui")]
mod gui;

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
    Settings,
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
    /// Type text into the focused window, the way a dictation would.
    Type {
        /// The text to type. Quote it: spaces are part of the argument.
        text: String,
    },
    /// Download the model graphs and report what is present. Run this once after
    /// installing; `transcribe` also does it on demand.
    Models,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        None => {
            #[cfg(feature = "gui")]
            {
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
                return gui::run_overlay().map_err(|error| anyhow::anyhow!("{error}"));
            }
            #[cfg(not(feature = "gui"))]
            {
                anyhow::bail!("this build has no GUI. Rebuild with --features gui.");
            }
        }
        Some(Command::Settings) => {
            #[cfg(feature = "gui")]
            {
                return gui::run_settings().map_err(|error| anyhow::anyhow!("{error}"));
            }
            #[cfg(not(feature = "gui"))]
            {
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
        Some(Command::Models) => {
            let dir = cohere_transcriber_rs::models::model_dir();
            cohere_transcriber_rs::models::ensure(&dir, true)?;
            print!("{}", cohere_transcriber_rs::models::report(&dir)?);
        }
    }
    Ok(())
}
