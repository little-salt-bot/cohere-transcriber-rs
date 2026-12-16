//! Settings window, ported from `src/transcriber/ui/settings_dialog.py`.
//!
//! Six tabs. Five keep the order and labels of the PySide6 dialog: Audio & Model,
//! Text Replacements, AI Cleanup, Shortcuts, Permissions. The sixth, Files, has no
//! Python counterpart: it transcribes a whole recording to a text file. Every field
//! writes through `Settings`, so this window and the CLI never disagree.
//!
//! Parity is honest about what does not exist yet. Microphone capture, global
//! hotkeys, the AI cleanup pass, and the permission probes are all built now, so
//! what remains disabled is only what still needs a subsystem: the "record a
//! shortcut by pressing it" affordance and the OS file picker for rule import and
//! export. Those render as disabled widgets with a note naming what they need,
//! rather than as buttons that quietly do nothing.

use cohere_transcriber_rs::audio::{list_microphones, MicrophoneDevice};
use cohere_transcriber_rs::batch;
use cohere_transcriber_rs::config::{
    ReplacementRule, Settings, SUPPORTED_LANGUAGES, TRANSCRIPT_CLEAN, TRANSCRIPT_VERBATIM,
};
use cohere_transcriber_rs::replace::Replacer;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    AudioModel,
    Replacements,
    AiCleanup,
    Shortcuts,
    Permissions,
    Files,
}

/// Progress from the whole-file transcription worker.
enum FileEvent {
    Progress {
        done: usize,
        total: usize,
    },
    Done {
        path: PathBuf,
        summary: batch::Summary,
    },
    Failed(String),
    Cancelled,
}

impl Tab {
    const ALL: [Tab; 6] = [
        Tab::AudioModel,
        Tab::Replacements,
        Tab::AiCleanup,
        Tab::Shortcuts,
        Tab::Permissions,
        Tab::Files,
    ];

    fn label(self) -> &'static str {
        match self {
            Tab::AudioModel => "Audio & Model",
            Tab::Replacements => "Text Replacements",
            Tab::AiCleanup => "AI Cleanup",
            Tab::Shortcuts => "Shortcuts",
            Tab::Permissions => "Permissions",
            Tab::Files => "Files",
        }
    }
}

/// Map a `--tab` argument to a tab. Accepts short handles and display names, so
/// `--tab "AI Cleanup"` works as well as `--tab ai`.
pub fn parse_tab_arg(raw: &str) -> Option<Tab> {
    Some(match raw.trim().to_ascii_lowercase().as_str() {
        "audio" | "audio & model" | "audio model" => Tab::AudioModel,
        "replacements" | "text replacements" | "rules" => Tab::Replacements,
        "ai" | "ai cleanup" | "cleanup" => Tab::AiCleanup,
        "shortcuts" | "hotkeys" => Tab::Shortcuts,
        "permissions" | "perms" => Tab::Permissions,
        "files" | "file" | "transcribe" => Tab::Files,
        _ => return None,
    })
}

/// The tab names `--tab` accepts, for the help text and error message.
pub const TAB_NAMES: &str = "audio, replacements, ai, shortcuts, permissions, files";

pub struct SettingsApp {
    tab: Tab,
    settings: Settings,
    path: PathBuf,
    /// Rules as shown in the table: `replacement` is the escaped form (`\n` for a
    /// newline) so a single-line cell can hold it, exactly like the Python dialog.
    rules: Vec<ReplacementRule>,
    selected_rule: Option<usize>,
    test_input: String,
    show_api_key: bool,
    /// Cached: enumerating audio devices every frame would be wasteful.
    microphones: Vec<MicrophoneDevice>,
    status: String,
    /// In-flight endpoint test. `Some` until the worker answers, so the button can
    /// report progress instead of freezing the dialog.
    ai_test_rx: Option<Receiver<Result<String, String>>>,
    ai_test_outcome: Option<Result<String, String>>,
    ai_test_sample: String,
    /// Last permission report. `None` until the Permissions tab has been visited,
    /// because the probe takes about a second and most sessions never look.
    perm_report: Option<cohere_transcriber_rs::permissions::PermissionReport>,
    /// In-flight probe or permission request.
    perm_rx: Option<Receiver<cohere_transcriber_rs::permissions::PermissionReport>>,
    /// Missing-model notice. The settings process never downloads: the overlay owns
    /// the one fetch, so two processes cannot write the same `.part` file.
    models_notice: Option<String>,
    /// Files tab: the two paths the user picked, and the job reading them.
    file_input: String,
    file_output: String,
    file_job: Option<Receiver<FileEvent>>,
    /// Set while a job runs, so Cancel reaches the worker between chunks.
    file_cancel: Option<Arc<AtomicBool>>,
    file_status: String,
    /// Which shortcut row is waiting for a key press. The user presses the
    /// combination instead of typing it, which is what everybody tries first.
    capturing: Option<ShortcutRow>,
}

/// The three shortcut rows on the Shortcuts tab.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ShortcutRow {
    Toggle,
    Cancel,
    Overlay,
}

impl SettingsApp {
    pub fn new(settings: Settings, path: PathBuf, tab: Tab) -> Self {
        let rules = settings
            .replacements
            .iter()
            .map(|rule| {
                let mut rule = rule.clone();
                rule.replacement = encode_escapes(&rule.replacement);
                rule
            })
            .collect();
        Self {
            tab,
            settings,
            path,
            rules,
            selected_rule: None,
            test_input: String::new(),
            show_api_key: false,
            microphones: list_microphones(),
            status: String::new(),
            ai_test_rx: None,
            ai_test_outcome: None,
            ai_test_sample: "so i think we should ship it on friday right".to_string(),
            perm_report: None,
            perm_rx: None,
            models_notice: super::download::missing_notice(),
            file_input: String::new(),
            file_output: String::new(),
            file_job: None,
            file_cancel: None,
            file_status: String::new(),
            capturing: None,
        }
    }

    fn save(&mut self) {
        let mut out = self.settings.clone();
        out.replacements = self
            .rules
            .iter()
            .map(|rule| {
                let mut rule = rule.clone();
                rule.replacement = decode_escapes(&rule.replacement);
                rule
            })
            .collect();
        match out.save(&self.path) {
            Ok(()) => {
                self.settings = out;
                self.status = format!("Saved {}", self.path.display());
            }
            Err(error) => self.status = format!("Could not save: {error}"),
        }
    }

    fn revert(&mut self) {
        self.settings = Settings::load(&self.path).unwrap_or_default();
        self.rules = self
            .settings
            .replacements
            .iter()
            .map(|rule| {
                let mut rule = rule.clone();
                rule.replacement = encode_escapes(&rule.replacement);
                rule
            })
            .collect();
        self.status = "Reverted to the file on disk.".to_string();
    }

    // ---- Tab 6: Files --------------------------------------------------------

    fn tab_files(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        muted(
            ui,
            "Transcribe a recording to a text file. A long recording is read in 30 s \
             chunks and cut on the quietest point near each boundary, so progress is \
             visible and no word gets sliced in half at a fixed grid line.",
        );
        ui.add_space(8.0);

        let running = self.file_job.is_some();
        // Sized explicitly, not with `desired_width`: inside a grid a text edit
        // collapses to the width of its own text and the fields end up 36 px wide.
        let edit_width = (ui.available_width() - 300.0).clamp(220.0, 560.0);

        ui.group(|ui| {
            ui.label(egui::RichText::new("Audio File").strong());
            ui.add_space(4.0);

            ui.add_enabled_ui(!running, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Input (WAV):");
                    ui.add_sized(
                        [edit_width, 22.0],
                        egui::TextEdit::singleline(&mut self.file_input).hint_text("recording.wav"),
                    );
                    if ui.button("Browse…").clicked() {
                        self.pick_audio_file();
                    }
                });
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.label("Save as:");
                    ui.add_sized(
                        [edit_width, 22.0],
                        egui::TextEdit::singleline(&mut self.file_output)
                            .hint_text("transcript.txt"),
                    );
                    if ui.button("Save as…").clicked() {
                        self.pick_output_file();
                    }
                });
            });

            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if running {
                    if ui.button("Cancel").clicked() {
                        if let Some(flag) = &self.file_cancel {
                            flag.store(true, Ordering::Relaxed);
                        }
                        self.file_status = "Cancelling after this chunk…".to_string();
                    }
                } else if ui.button("Transcribe File").clicked() {
                    self.start_file_job();
                }
                if !self.file_status.is_empty() {
                    ui.label(egui::RichText::new(&self.file_status));
                }
            });

            ui.add_space(4.0);
            muted(
                ui,
                "WAV only. Convert other formats first: ffmpeg -i talk.mp3 talk.wav",
            );
        });
    }

    /// Open the native picker on the WAV filter.
    fn pick_audio_file(&mut self) {
        let mut dialog = rfd::FileDialog::new().add_filter("WAV audio", &["wav", "WAV"]);
        if let Some(dir) = existing_parent(&self.file_input) {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.pick_file() {
            self.file_input = path.display().to_string();
            // Offer a transcript path next to the recording unless one is set.
            if self.file_output.trim().is_empty() {
                self.file_output = path.with_extension("txt").display().to_string();
            }
        }
    }

    fn pick_output_file(&mut self) {
        let mut dialog = rfd::FileDialog::new().add_filter("Text", &["txt"]);
        if let Some(dir) = existing_parent(&self.file_output) {
            dialog = dialog.set_directory(dir);
        } else if let Some(path) = PathBuf::from(self.file_input.trim())
            .parent()
            .filter(|dir| dir.is_dir())
        {
            dialog = dialog.set_directory(path);
        }
        let suggested = PathBuf::from(self.file_input.trim())
            .file_stem()
            .map(|stem| format!("{}.txt", stem.to_string_lossy()))
            .unwrap_or_else(|| "transcript.txt".to_string());
        if let Some(path) = dialog.set_file_name(suggested).save_file() {
            self.file_output = path.display().to_string();
        }
    }

    fn start_file_job(&mut self) {
        let input = PathBuf::from(self.file_input.trim());
        let output = PathBuf::from(self.file_output.trim());

        if self.file_input.trim().is_empty() {
            self.file_status = "Choose an audio file first.".to_string();
            return;
        }
        if !input.is_file() {
            self.file_status = format!("No such file: {}", input.display());
            return;
        }
        if output.as_os_str().is_empty() {
            self.file_status = "Choose where to save the transcript.".to_string();
            return;
        }
        if output == input {
            self.file_status = "The transcript would overwrite the audio file.".to_string();
            return;
        }

        let (sender, events) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.file_cancel = Some(cancel.clone());
        self.file_job = Some(events);
        self.file_status = "Loading the model…".to_string();

        let settings = self.settings.clone();
        let progress = sender.clone();
        let stopped = cancel.clone();
        let spawned = std::thread::Builder::new()
            .name("file-transcribe".to_string())
            .spawn(move || {
                let outcome =
                    batch::transcribe_to(&input, &output, &settings, &stopped, |done, total| {
                        let _ = progress.send(FileEvent::Progress { done, total });
                    });
                let event = match outcome {
                    Ok(summary) => FileEvent::Done {
                        path: output,
                        summary,
                    },
                    // A cancel is an ordinary stop, not a failure: say so and leave
                    // the destination untouched.
                    Err(_) if stopped.load(Ordering::Relaxed) => FileEvent::Cancelled,
                    Err(error) => FileEvent::Failed(format!("{error:#}")),
                };
                let _ = sender.send(event);
            });

        if spawned.is_err() {
            self.file_job = None;
            self.file_cancel = None;
            self.file_status = "Could not start the worker thread.".to_string();
        }
    }

    fn poll_file_job(&mut self) {
        let event = match self.file_job.as_ref().map(|rx| rx.try_recv()) {
            Some(Ok(event)) => event,
            Some(Err(std::sync::mpsc::TryRecvError::Empty)) | None => return,
            Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) => {
                self.file_job = None;
                self.file_cancel = None;
                self.file_status = "The worker stopped without a result.".to_string();
                return;
            }
        };

        match event {
            FileEvent::Progress { done, total } => {
                let percent = done.saturating_mul(100).checked_div(total).unwrap_or(0);
                self.file_status = format!("Chunk {done} of {total} · {percent}%");
            }
            FileEvent::Done { path, summary } => {
                self.file_status = format!(
                    "Saved {} characters from {} chunks to {}",
                    summary.characters,
                    summary.chunks,
                    path.display()
                );
                self.file_job = None;
                self.file_cancel = None;
            }
            FileEvent::Failed(message) => {
                self.file_status = format!("Failed: {message}");
                self.file_job = None;
                self.file_cancel = None;
            }
            FileEvent::Cancelled => {
                self.file_status = "Cancelled. No file was written.".to_string();
                self.file_job = None;
                self.file_cancel = None;
            }
        }
    }
}

/// The directory part of a path, when it exists. Used to open a picker where the
/// typed path already points.
fn existing_parent(path: &str) -> Option<PathBuf> {
    let path = path.trim();
    if path.is_empty() {
        return None;
    }
    PathBuf::from(path)
        .parent()
        .filter(|dir| dir.is_dir())
        .map(|dir| dir.to_path_buf())
}

impl SettingsApp {
    /// The current combination for one row.
    fn shortcut(&self, row: ShortcutRow) -> &str {
        match row {
            ShortcutRow::Toggle => &self.settings.shortcut_toggle,
            ShortcutRow::Cancel => &self.settings.shortcut_cancel,
            ShortcutRow::Overlay => &self.settings.shortcut_overlay,
        }
    }

    fn set_shortcut(&mut self, row: ShortcutRow, value: String) {
        match row {
            ShortcutRow::Toggle => self.settings.shortcut_toggle = value,
            ShortcutRow::Cancel => self.settings.shortcut_cancel = value,
            ShortcutRow::Overlay => self.settings.shortcut_overlay = value,
        }
    }

    /// One row: the combination as a button, and a Clear button.
    ///
    /// Clicking the combination arms capture, and the next key press becomes the
    /// shortcut. Typing the portable form by hand was the only way before, which
    /// looked like "the shortcut cannot be set".
    fn shortcut_row(&mut self, ui: &mut egui::Ui, row: ShortcutRow, label: &str) {
        ui.label(label);
        let current = self.shortcut(row).to_string();
        let armed = self.capturing == Some(row);
        let shown = if armed {
            "Press the keys...".to_string()
        } else if current.is_empty() {
            "(none)".to_string()
        } else {
            current.clone()
        };
        let button = ui.add_sized([190.0, 22.0], egui::Button::new(shown));
        if button
            .on_hover_text("Click, then press the keys. Escape cancels.")
            .clicked()
        {
            self.capturing = if armed { None } else { Some(row) };
        }
        if ui
            .add_enabled(!current.is_empty(), egui::Button::new("Clear"))
            .clicked()
        {
            self.set_shortcut(row, String::new());
            self.capturing = None;
        }
        ui.end_row();
    }

    /// Turn the next key press into the shortcut that is waiting for one.
    fn capture_keys(&mut self, ctx: &egui::Context) {
        let Some(row) = self.capturing else {
            return;
        };
        // Keep drawing while armed, so the button says it is waiting.
        ctx.request_repaint_after(std::time::Duration::from_millis(100));

        let picked = ctx.input(|input| {
            input.events.iter().find_map(|event| match event {
                egui::Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    ..
                } => Some((*modifiers, *key)),
                _ => None,
            })
        });
        let Some((modifiers, key)) = picked else {
            return;
        };
        // A bare Escape cancels the capture. With a modifier it is a real shortcut.
        if key == egui::Key::Escape && !modifiers.any() {
            self.capturing = None;
            return;
        }
        if let Some(text) = super::hotkeys::portable(modifiers, key) {
            self.set_shortcut(row, text);
            self.capturing = None;
        }
    }
}

impl eframe::App for SettingsApp {
    // ---- Shortcut capture -----------------------------------------------------

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // An in-flight endpoint test has no other wake-up source, so keep the
        // frame clock running while one is outstanding.
        if self.ai_test_rx.is_some() {
            self.poll_ai_test();
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }

        // Same for a permission probe: it opens the microphone and waits for a block.
        if self.perm_rx.is_some() {
            self.poll_permission_check();
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }

        self.capture_keys(ctx);

        // And for a whole-file job, which reports once per 30 s chunk.
        self.poll_file_job();
        if self.file_job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }

        egui::TopBottomPanel::top("tabs").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                for tab in Tab::ALL {
                    ui.selectable_value(&mut self.tab, tab, tab.label());
                }
            });
            ui.add_space(6.0);
        });

        egui::TopBottomPanel::bottom("footer").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                // A save message outranks the notice; the notice outranks silence.
                let line = if self.status.is_empty() {
                    self.models_notice.clone().unwrap_or_default()
                } else {
                    self.status.clone()
                };
                ui.label(egui::RichText::new(line).weak());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Save Settings").clicked() {
                        self.save();
                    }
                    if ui.button("Reload").clicked() {
                        self.revert();
                    }
                });
            });
            ui.add_space(4.0);
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                Tab::AudioModel => self.tab_audio_model(ui),
                Tab::Replacements => self.tab_replacements(ui),
                Tab::AiCleanup => self.tab_ai_cleanup(ui),
                Tab::Shortcuts => self.tab_shortcuts(ui),
                Tab::Permissions => self.tab_permissions(ui),
                Tab::Files => self.tab_files(ui),
            });
        });
    }
}

/// A dimmed explanatory line. The Python dialog calls this `MutedLabel`.
fn muted(ui: &mut egui::Ui, text: &str) {
    // Explicit gray, not `.weak().small()`. The weak color plus a shrunken size
    // read as noise on the dark panel, and these are the lines that explain what
    // went wrong. Normal size, dimmer than body text but still legible.
    ui.label(egui::RichText::new(text).color(MUTED_TEXT));
}

/// Helper-text gray. About 5.5:1 against the dark panel, so it clears WCAG AA
/// for body text instead of looking like a disabled control.
const MUTED_TEXT: egui::Color32 = egui::Color32::from_rgb(0xA8, 0xB0, 0xBE);

/// Width for a form control in a two-column grid. Qt's `QFormLayout` stretches
/// the field column to the dialog width; four hard-coded 360 px fields left the
/// right half of the window empty. Capped so a short row like "Timeout: 8" does
/// not stretch into a 700 px box.
fn field_width(ui: &egui::Ui) -> f32 {
    (ui.available_width() - 150.0).clamp(240.0, 520.0)
}

/// A widget that exists for layout parity but needs a subsystem that is not built.
fn pending(ui: &mut egui::Ui, label: &str, needs: &str) {
    ui.add_enabled(false, egui::Button::new(label));
    muted(ui, needs);
}

impl SettingsApp {
    // ---- Tab 1: Audio & Model ------------------------------------------------

    fn tab_audio_model(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);

        // Microphone. The combo is populated only once `cpal` device enumeration
        // exists; until then the stored name is shown so the field is not lost.
        ui.group(|ui| {
            ui.label(egui::RichText::new("Microphone Input").strong());
            ui.horizontal(|ui| {
                let current = self
                    .microphones
                    .iter()
                    .find(|device| device.name == self.settings.microphone_name)
                    .map(|device| device.label())
                    .unwrap_or_else(|| {
                        if self.settings.microphone_name.is_empty() {
                            "System default".to_string()
                        } else {
                            // The saved device is gone; say so instead of silently
                            // pretending the default was chosen all along.
                            format!("{} (not connected)", self.settings.microphone_name)
                        }
                    });
                egui::ComboBox::from_id_salt("mic")
                    .selected_text(current)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.settings.microphone_name,
                            String::new(),
                            "System default",
                        );
                        for device in &self.microphones {
                            ui.selectable_value(
                                &mut self.settings.microphone_name,
                                device.name.clone(),
                                device.label(),
                            );
                        }
                    });
                if ui.button("Refresh").clicked() {
                    self.microphones = list_microphones();
                    self.status = match self.microphones.len() {
                        0 => "No input devices found.".to_string(),
                        count => format!("Found {count} input device(s)."),
                    };
                }
            });
            if self.microphones.is_empty() {
                muted(
                    ui,
                    "No microphone detected. Capture falls back to the system default.",
                );
            }
            // The meter needs live capture, which only the overlay runs.
            ui.add(egui::ProgressBar::new(0.0).desired_height(10.0));
            muted(
                ui,
                "Live input level shows in the overlay while it is listening.",
            );
        });

        ui.add_space(8.0);

        ui.group(|ui| {
            ui.label(egui::RichText::new("Speech Model, Language & Text Injection").strong());
            let field_w = field_width(ui);
            egui::Grid::new("model_grid")
                .num_columns(2)
                .spacing([10.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Speech model:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.settings.model_id)
                            .desired_width(field_w),
                    );
                    ui.end_row();

                    ui.label("Language:");
                    let label = SUPPORTED_LANGUAGES
                        .iter()
                        .find(|(code, _)| *code == self.settings.language)
                        .map(|(_, name)| name.to_string())
                        .unwrap_or_else(|| self.settings.language.clone());
                    egui::ComboBox::from_id_salt("language")
                        .selected_text(label)
                        .show_ui(ui, |ui| {
                            for (code, name) in SUPPORTED_LANGUAGES {
                                ui.selectable_value(
                                    &mut self.settings.language,
                                    (*code).to_string(),
                                    *name,
                                );
                            }
                        });
                    ui.end_row();

                    ui.label("Transcript style:");
                    egui::ComboBox::from_id_salt("transcript")
                        .selected_text(match self.settings.transcript_mode.as_str() {
                            TRANSCRIPT_VERBATIM => "Verbatim — keeps fillers",
                            _ => "Clean — strips fillers",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.settings.transcript_mode,
                                TRANSCRIPT_CLEAN.to_string(),
                                "Clean — strips fillers like 'uh' (recommended)",
                            );
                            ui.selectable_value(
                                &mut self.settings.transcript_mode,
                                TRANSCRIPT_VERBATIM.to_string(),
                                "Verbatim — keeps fillers and repetitions",
                            );
                        });
                    ui.end_row();

                    ui.label("Compute device:");
                    egui::ComboBox::from_id_salt("device")
                        .selected_text(match self.settings.device.as_str() {
                            "mps" => "Apple Silicon (MPS)",
                            "cuda" => "NVIDIA GPU (CUDA)",
                            "cpu" => "CPU",
                            _ => "Auto (CUDA / MPS / CPU)",
                        })
                        .show_ui(ui, |ui| {
                            for (value, text) in [
                                ("auto", "Auto (CUDA / Apple MPS / CPU)"),
                                ("mps", "Apple Silicon (MPS)"),
                                ("cuda", "NVIDIA GPU (CUDA)"),
                                ("cpu", "CPU"),
                            ] {
                                ui.selectable_value(
                                    &mut self.settings.device,
                                    value.to_string(),
                                    text,
                                );
                            }
                        });
                    ui.end_row();

                    ui.label("Typing method:");
                    egui::ComboBox::from_id_salt("injection")
                        .selected_text(match self.settings.injection_method.as_str() {
                            "paste" => "Clipboard paste",
                            "keystrokes" => "Direct keystrokes",
                            _ => "Auto",
                        })
                        .show_ui(ui, |ui| {
                            for (value, text) in [
                                ("auto", "Auto (Unicode-safe typing)"),
                                ("paste", "Clipboard paste (best for all 14 languages)"),
                                ("keystrokes", "Direct keystrokes (best for terminals)"),
                            ] {
                                ui.selectable_value(
                                    &mut self.settings.injection_method,
                                    value.to_string(),
                                    text,
                                );
                            }
                        });
                    ui.end_row();

                    ui.label("Behavior:");
                    ui.horizontal(|ui| {
                        ui.checkbox(
                            &mut self.settings.append_trailing_space,
                            "Append trailing space",
                        );
                        ui.checkbox(
                            &mut self.settings.hide_overlay_when_idle,
                            "Hide overlay while idle",
                        );
                    });
                    ui.end_row();

                    ui.label("Overlay opacity:");
                    ui.add(
                        egui::Slider::new(&mut self.settings.overlay_opacity, 0.5..=1.0)
                            .show_value(false),
                    );
                    ui.end_row();

                    ui.label("Clear transcript after:");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut self.settings.overlay_text_timeout_s)
                                .range(0.0..=600.0)
                                .speed(1.0)
                                .suffix(" s"),
                        );
                        muted(ui, "0 keeps it until the next dictation");
                    });
                    ui.end_row();
                });
        });

        ui.add_space(8.0);

        ui.group(|ui| {
            ui.label(egui::RichText::new("Updates").strong());
            ui.horizontal(|ui| {
                muted(
                    ui,
                    &format!("Version {} (Rust build)", env!("CARGO_PKG_VERSION")),
                );
                pending(
                    ui,
                    "Check for Updates",
                    "The Rust build ships release binaries, not a git checkout, so the Python updater does not apply.",
                );
            });
        });

        // macOS has no installer: the button writes an .app bundle under
        // /Applications so the overlay can be opened without a terminal.
        #[cfg(target_os = "macos")]
        {
            ui.add_space(8.0);
            ui.group(|ui| {
                ui.label(egui::RichText::new("Application").strong());
                ui.horizontal(|ui| {
                    if ui.button("Add to Applications").clicked() {
                        match cohere_transcriber_rs::bundle::install_for_current_exe() {
                            Ok(path) => {
                                self.status = format!(
                                    "Added {} — open it from Spotlight or Launchpad",
                                    path.display()
                                );
                            }
                            Err(error) => {
                                self.status = format!("Could not add the app: {error:#}");
                            }
                        }
                    }
                    muted(
                        ui,
                        "Copies a menu-bar launcher into /Applications (or ~/Applications) \
                         so you can open it without the terminal.",
                    );
                });
            });
        }
    }

    // ---- Tab 2: Text Replacements -------------------------------------------

    fn tab_replacements(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        muted(
            ui,
            "Define manual overrides that replace text returned by the speech model. \
             Use \\n in the Replace With column to insert line breaks.",
        );
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            if ui.button("+ Add Rule").clicked() {
                self.rules.push(ReplacementRule::literal("", ""));
                self.selected_rule = Some(self.rules.len() - 1);
            }
            if ui
                .add_enabled(
                    self.selected_rule.is_some(),
                    egui::Button::new("Delete Selected"),
                )
                .clicked()
            {
                if let Some(index) = self.selected_rule.take() {
                    if index < self.rules.len() {
                        self.rules.remove(index);
                    }
                }
            }
            if ui
                .add_enabled(
                    matches!(self.selected_rule, Some(i) if i > 0),
                    egui::Button::new("Move Up"),
                )
                .clicked()
            {
                if let Some(index) = self.selected_rule {
                    self.rules.swap(index, index - 1);
                    self.selected_rule = Some(index - 1);
                }
            }
            if ui
                .add_enabled(
                    matches!(self.selected_rule, Some(i) if i + 1 < self.rules.len()),
                    egui::Button::new("Move Down"),
                )
                .clicked()
            {
                if let Some(index) = self.selected_rule {
                    self.rules.swap(index, index + 1);
                    self.selected_rule = Some(index + 1);
                }
            }
            // Import/Export use a typed path rather than a native file dialog.
            // Ceiling: no OS picker until `rfd` is added. Upgrade path: depend on
            // rfd with the xdg-portal feature and replace these two text fields.
            if ui.button("Import JSON").clicked() {
                self.status = "Import needs a path field; see the note in the toolbar.".to_string();
            }
            if ui.button("Export JSON").clicked() {
                self.status = "Export needs a path field; see the note in the toolbar.".to_string();
            }
        });

        ui.add_space(6.0);

        // Python's header sets the two text columns to Stretch and the rest to
        // ResizeToContents. egui's Grid sizes every column to its content and
        // ignores `desired_width`, so a Grid here can never fill the dialog: the
        // table stopped at x=442 in a 900 px window and long replacements had
        // nowhere to show. Explicit rows with `add_sized` give an exact width.
        const ON_W: f32 = 26.0;
        const CASE_W: f32 = 38.0;
        const WORD_W: f32 = 88.0;
        const REGEX_W: f32 = 58.0;
        const GUTTER: f32 = 8.0 * 5.0;
        let fixed = ON_W + CASE_W + WORD_W + REGEX_W;
        let text_width = ((ui.available_width() - fixed - GUTTER) / 2.0).clamp(160.0, 420.0);
        let row_h = 20.0;

        let header = |ui: &mut egui::Ui| {
            ui.horizontal(|ui| {
                for (width, heading) in [
                    (ON_W, "On"),
                    (text_width, "Spoken Trigger / Pattern"),
                    (text_width, "Replace With"),
                    (CASE_W, "Case"),
                    (WORD_W, "Whole Word"),
                    (REGEX_W, "Regex"),
                ] {
                    ui.add_sized(
                        [width, row_h],
                        egui::Label::new(egui::RichText::new(heading).strong()),
                    );
                }
            });
        };
        header(ui);

        for index in 0..self.rules.len() {
            // Alternate the row fill the way QTableWidget's alternating colours do.
            let fill = if index % 2 == 0 {
                egui::Color32::TRANSPARENT
            } else {
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 10)
            };
            egui::Frame::none().fill(fill).show(ui, |ui| {
                ui.horizontal(|ui| {
                    // The `On` column is a real checkbox on `rule.enabled`, as in
                    // Python. It used to be a row selector wearing the "On" header,
                    // so a rule could not be switched off from the dialog at all.
                    let mut enabled = self.rules[index].enabled;
                    if ui
                        .add_sized([ON_W, row_h], egui::Checkbox::without_text(&mut enabled))
                        .changed()
                    {
                        self.rules[index].enabled = enabled;
                    }
                    let source = ui.add_sized(
                        [text_width, row_h],
                        egui::TextEdit::singleline(&mut self.rules[index].source),
                    );
                    let replacement = ui.add_sized(
                        [text_width, row_h],
                        egui::TextEdit::singleline(&mut self.rules[index].replacement),
                    );
                    ui.add_sized(
                        [CASE_W, row_h],
                        egui::Checkbox::without_text(&mut self.rules[index].case_sensitive),
                    );
                    ui.add_sized(
                        [WORD_W, row_h],
                        egui::Checkbox::without_text(&mut self.rules[index].whole_word),
                    );
                    ui.add_sized(
                        [REGEX_W, row_h],
                        egui::Checkbox::without_text(&mut self.rules[index].is_regex),
                    );
                    // Qt selects the whole row on click; focusing a cell is the
                    // equivalent, and it is what Move Up/Down and Delete act on.
                    if source.has_focus() || replacement.has_focus() {
                        self.selected_rule = Some(index);
                    }
                });
            });
        }

        ui.add_space(10.0);

        ui.group(|ui| {
            ui.label(egui::RichText::new("Override Tester").strong());
            ui.add(
                egui::TextEdit::singleline(&mut self.test_input)
                    .hint_text(
                        "Type sample model output, e.g. 'hello cohere transcribe new line world'",
                    )
                    .desired_width(f32::INFINITY),
            );
            ui.add_space(4.0);

            if self.test_input.is_empty() {
                muted(ui, "Preview output will appear here.");
                return;
            }
            let rules: Vec<ReplacementRule> = self
                .rules
                .iter()
                .map(|rule| {
                    let mut rule = rule.clone();
                    rule.replacement = decode_escapes(&rule.replacement);
                    rule
                })
                .collect();
            let result = Replacer::new(&rules).apply(&self.test_input);
            let display = result.text.replace('\n', "↵\n");
            ui.label(egui::RichText::new(display).monospace());
            ui.add_space(4.0);
            let note = if !result.applied.is_empty() {
                format!("[{} override(s) applied]", result.applied.len())
            } else if result.text != self.test_input {
                // No rule fired, but the engine still normalized whitespace
                // around a line break. Saying "no overrides matched" here
                // reads as a bug when the preview text has already changed.
                "[No override matched. Whitespace around line breaks was normalized.]".to_string()
            } else {
                "[No overrides matched]".to_string()
            };
            muted(ui, &note);
        });
    }

    // ---- Tab 3: AI Cleanup ---------------------------------------------------

    fn tab_ai_cleanup(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        muted(
            ui,
            "Optional second pass that fixes punctuation, casing, and names the speech model \
             misheard. It runs after transcription and before your replacement rules, so a rule \
             still has the last word. If the endpoint fails, the plain transcript is typed.",
        );
        ui.add_space(6.0);

        ui.checkbox(
            &mut self.settings.postprocess.enabled,
            "Clean up each transcript with an AI model before typing",
        );
        ui.add_space(8.0);

        let enabled = self.settings.postprocess.enabled;
        ui.add_enabled_ui(enabled, |ui| {
            ui.group(|ui| {
                ui.label(egui::RichText::new("Endpoint").strong());

                // Picking a preset fills the fields below; every one stays editable,
                // because model ids move and the Test button is what settles it.
                ui.horizontal(|ui| {
                    ui.label("Preset:");
                    let current = cohere_transcriber_rs::postprocess::preset(
                        &self.settings.postprocess.preset,
                    )
                    .map(|p| p.label)
                    .unwrap_or("Custom endpoint");
                    egui::ComboBox::from_id_salt("ai_preset")
                        .selected_text(current)
                        .width(320.0)
                        .show_ui(ui, |ui| {
                            for preset in cohere_transcriber_rs::postprocess::PROVIDER_PRESETS {
                                if ui
                                    .selectable_label(
                                        self.settings.postprocess.preset == preset.key,
                                        preset.label,
                                    )
                                    .clicked()
                                {
                                    let post = &mut self.settings.postprocess;
                                    post.preset = preset.key.to_string();
                                    post.style = preset.style.to_string();
                                    post.base_url = preset.base_url.to_string();
                                    post.model = preset.model.to_string();
                                    post.api_key_env = preset.api_key_env.to_string();
                                    self.ai_test_outcome = None;
                                }
                            }
                        });
                });
                if let Some(preset) =
                    cohere_transcriber_rs::postprocess::preset(&self.settings.postprocess.preset)
                {
                    if !preset.note.is_empty() {
                        muted(ui, preset.note);
                    }
                }

                let field_w = field_width(ui);
                egui::Grid::new("ai_grid")
                    .num_columns(2)
                    .spacing([10.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Request style:");
                        egui::ComboBox::from_id_salt("ai_style")
                            .selected_text(&self.settings.postprocess.style)
                            .width(160.0)
                            .show_ui(ui, |ui| {
                                for style in [
                                    cohere_transcriber_rs::postprocess::STYLE_OPENAI,
                                    cohere_transcriber_rs::postprocess::STYLE_ANTHROPIC,
                                ] {
                                    ui.selectable_value(
                                        &mut self.settings.postprocess.style,
                                        style.to_string(),
                                        style,
                                    );
                                }
                            });
                        ui.end_row();

                        ui.label("Base URL:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.settings.postprocess.base_url)
                                .hint_text("http://127.0.0.1:8080/v1")
                                .desired_width(field_w),
                        );
                        ui.end_row();

                        ui.label("Model:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.settings.postprocess.model)
                                .hint_text("model id, exactly as the endpoint spells it")
                                .desired_width(field_w),
                        );
                        ui.end_row();

                        ui.label("API key:");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.settings.postprocess.api_key)
                                    .password(!self.show_api_key)
                                    .desired_width(field_w),
                            );
                            ui.checkbox(&mut self.show_api_key, "Show");
                        });
                        ui.end_row();

                        ui.label("API key env var:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.settings.postprocess.api_key_env)
                                .hint_text("e.g. OPENAI_API_KEY — wins over the key above")
                                .desired_width(field_w),
                        );
                        ui.end_row();

                        ui.label("Timeout:");
                        ui.add(
                            egui::DragValue::new(&mut self.settings.postprocess.timeout_s)
                                .range(1.0..=60.0)
                                .speed(1.0)
                                .suffix(" s"),
                        );
                        ui.end_row();

                        ui.label("Max output tokens:");
                        ui.add(
                            egui::DragValue::new(&mut self.settings.postprocess.max_output_tokens)
                                .range(0..=4096)
                                .speed(64),
                        );
                        ui.end_row();
                    });

                muted(
                    ui,
                    "The key is stored in settings.json (0600). Set the env var instead if you \
                     sync that file.",
                );

                // Privacy line: the one thing a user must be able to see at a glance.
                if self.settings.postprocess.is_loopback() {
                    ui.label(
                        egui::RichText::new(
                            "Local endpoint: transcripts never leave this machine.",
                        )
                        .color(egui::Color32::from_rgb(0x86, 0xEF, 0xAC)),
                    );
                } else if !self.settings.postprocess.base_url.trim().is_empty() {
                    ui.label(
                        egui::RichText::new(
                            "Remote endpoint: every transcript is sent to the host above.",
                        )
                        .color(egui::Color32::from_rgb(0xFC, 0xE0, 0xA6)),
                    );
                }

                if let Err(reason) = self.settings.postprocess.readiness() {
                    ui.label(
                        egui::RichText::new(format!("Not ready — {reason}"))
                            .color(egui::Color32::from_rgb(0xFC, 0xA5, 0xA5)),
                    );
                } else {
                    muted(ui, "Ready.");
                }
            });

            ui.add_space(8.0);

            ui.group(|ui| {
                ui.label(egui::RichText::new("Prompt").strong());
                ui.horizontal(|ui| {
                    ui.checkbox(
                        &mut self.settings.postprocess.include_rules_as_glossary,
                        "Include my replacement rules as a glossary",
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                !self.settings.postprocess.prompt_is_default(),
                                egui::Button::new("Reset to default"),
                            )
                            .clicked()
                        {
                            self.settings.postprocess.system_prompt =
                                cohere_transcriber_rs::postprocess::DEFAULT_SYSTEM_PROMPT
                                    .to_string();
                        }
                    });
                });
                muted(
                    ui,
                    "A literal rule becomes a spelling hint for the model. Regex rules are left \
                     out: a pattern is not a spelling.",
                );
                ui.add(
                    egui::TextEdit::multiline(&mut self.settings.postprocess.system_prompt)
                        .desired_rows(8)
                        .desired_width(f32::INFINITY)
                        .hint_text("Leave empty for the built-in prompt"),
                );
            });

            ui.add_space(8.0);

            ui.group(|ui| {
                ui.label(egui::RichText::new("Test endpoint").strong());
                muted(
                    ui,
                    "Sends one sample sentence through the cleanup with these settings. It runs \
                     even while the pass is switched off.",
                );
                ui.add(
                    egui::TextEdit::singleline(&mut self.ai_test_sample)
                        .hint_text("sample transcript")
                        .desired_width(f32::INFINITY),
                );
                ui.horizontal(|ui| {
                    let busy = self.ai_test_rx.is_some();
                    if ui
                        .add_enabled(!busy, egui::Button::new("Test Endpoint"))
                        .clicked()
                    {
                        self.start_ai_test();
                    }
                    if busy {
                        ui.spinner();
                        ui.label("Asking the endpoint…");
                    }
                });

                match &self.ai_test_outcome {
                    Some(Ok(text)) => {
                        ui.label(
                            egui::RichText::new("Cleaned sample:")
                                .strong()
                                .color(egui::Color32::from_rgb(0x86, 0xEF, 0xAC)),
                        );
                        ui.label(text);
                    }
                    Some(Err(reason)) => {
                        ui.label(
                            egui::RichText::new(format!("Failed: {reason}"))
                                .color(egui::Color32::from_rgb(0xFC, 0xA5, 0xA5)),
                        );
                        muted(
                            ui,
                            "The plain transcript is still typed when this happens, so a dead \
                             endpoint never loses a dictation.",
                        );
                    }
                    None => {}
                }
            });
        });
    }

    /// Run the endpoint test off the UI thread. The dialog stays live and the
    /// spinner reports progress.
    fn start_ai_test(&mut self) {
        let config = self.settings.postprocess.clone();
        let sample = self.ai_test_sample.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        self.ai_test_outcome = None;
        self.ai_test_rx = Some(rx);

        std::thread::Builder::new()
            .name("ai-endpoint-test".to_string())
            .spawn(move || {
                let processor = cohere_transcriber_rs::postprocess::PostProcessor::new(&config);
                let result = processor.test_connection(&sample);
                let outcome = match result.error {
                    Some(error) => Err(error),
                    None => Ok(result.text),
                };
                let _ = tx.send(outcome);
            })
            .ok();
    }

    /// Collect a finished endpoint test. Called once per frame.
    fn poll_ai_test(&mut self) {
        let Some(rx) = &self.ai_test_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(outcome) => {
                self.ai_test_outcome = Some(outcome);
                self.ai_test_rx = None;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.ai_test_outcome =
                    Some(Err("the test worker stopped without an answer".to_string()));
                self.ai_test_rx = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }

    // ---- Tab 4: Shortcuts ----------------------------------------------------

    fn tab_shortcuts(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);

        ui.group(|ui| {
            ui.label(egui::RichText::new("Overlay Global Keyboard Shortcuts").strong());
            ui.checkbox(
                &mut self.settings.hotkeys_enabled,
                "Handle global keyboard shortcuts in the overlay (works from any app)",
            );
            egui::Grid::new("hotkey_grid")
                .num_columns(3)
                .spacing([10.0, 6.0])
                .show(ui, |ui| {
                    self.shortcut_row(ui, ShortcutRow::Toggle, "Toggle Dictation (Start / Stop):");
                    self.shortcut_row(ui, ShortcutRow::Cancel, "Cancel Dictation:");
                    self.shortcut_row(ui, ShortcutRow::Overlay, "Show / Hide Overlay:");
                });
            if ui.button("Reset Default Shortcuts").clicked() {
                self.settings.shortcut_toggle = "Alt+Space".to_string();
                self.settings.shortcut_cancel = "Alt+Escape".to_string();
                self.settings.shortcut_overlay = "Alt+Shift+H".to_string();
                self.settings.hotkeys_enabled = true;
            }
            muted(
                ui,
                "Click a shortcut, then press the combination. Press Escape to cancel, Clear to \
                 leave it unset, and Save Settings to apply.",
            );
            muted(
                ui,
                "Defaults use three keys, because two-key combinations clash with other apps. \
                 Avoid Ctrl+Alt plus a letter: with an international layout that is AltGr.",
            );
        });

        ui.add_space(8.0);

        ui.group(|ui| {
            ui.label(
                egui::RichText::new("Optional External CLI Control (for Scripting / Wayland)")
                    .strong(),
            );
            for (title, command) in [
                ("Toggle Dictation ON / OFF:", "transcriber toggle"),
                ("Show / Hide Overlay:", "transcriber overlay"),
                ("Check Status (JSON):", "transcriber status"),
            ] {
                ui.label(title);
                ui.horizontal(|ui| {
                    let mut text = command.to_string();
                    ui.add(
                        egui::TextEdit::singleline(&mut text)
                            .desired_width(320.0)
                            .interactive(false),
                    );
                    if ui.button("Copy").clicked() {
                        ui.output_mut(|out| out.copied_text = command.to_string());
                    }
                });
            }
            muted(
                ui,
                &format!(
                    "Local IPC endpoint: {} • the running app serves this while the overlay is open",
                    if self.settings.ipc_port == 0 {
                        "127.0.0.1 (auto)".to_string()
                    } else {
                        format!("127.0.0.1:{}", self.settings.ipc_port)
                    }
                ),
            );
        });
    }

    // ---- Tab 5: Permissions --------------------------------------------------

    fn tab_permissions(&mut self, ui: &mut egui::Ui) {
        use cohere_transcriber_rs::permissions as perms;

        // Probe once, the first time this tab is looked at. The probe opens the
        // microphone and waits for a block, so it runs on a worker and the tab draws
        // immediately.
        if self.perm_report.is_none() && self.perm_rx.is_none() {
            self.start_permission_check(false);
        }

        ui.add_space(6.0);
        muted(
            ui,
            "Checking a permission opens the default microphone and reads one block. That read \
             is what makes macOS and Windows show their consent prompt, and it is the only \
             reliable way to tell a blocked microphone from a quiet one.",
        );
        ui.add_space(6.0);

        let platform = self
            .perm_report
            .as_ref()
            .map(|report| report.platform)
            .unwrap_or_else(|| match std::env::consts::OS {
                "macos" => "macOS",
                "windows" => "Windows",
                other => other,
            })
            .to_string();

        ui.group(|ui| {
            ui.label(egui::RichText::new("Microphone").strong());

            match &self.perm_report {
                Some(report) => {
                    status_line(
                        ui,
                        "Status:",
                        report.microphone.label(),
                        report.microphone.is_granted(),
                    );
                    muted(ui, &report.detail);
                }
                None => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Checking the microphone…");
                    });
                }
            }

            ui.horizontal(|ui| {
                let busy = self.perm_rx.is_some();
                if ui
                    .add_enabled(!busy, egui::Button::new("Request Microphone Access"))
                    .clicked()
                {
                    // The request and the check are the same operation: reading is
                    // what prompts.
                    self.start_permission_check(true);
                }
                if ui.button("Open System Microphone Settings").clicked()
                    && !perms::open_microphone_settings()
                {
                    self.status = "Could not open the system microphone settings.".to_string();
                }
            });
        });

        ui.add_space(8.0);

        ui.group(|ui| {
            ui.label(egui::RichText::new("Accessibility").strong());
            if platform == "macOS" {
                match &self.perm_report {
                    Some(report) => status_line(
                        ui,
                        "Status:",
                        report.accessibility.label(),
                        report.accessibility.is_granted(),
                    ),
                    None => {
                        muted(ui, "Checking…");
                    }
                }
                muted(
                    ui,
                    "macOS gates typing and pasting into other apps behind Accessibility. Without \
                     it the transcript still appears in this window but is never typed for you.",
                );
                ui.horizontal(|ui| {
                    if ui.button("Open Accessibility Settings").clicked()
                        && !perms::open_accessibility_settings()
                    {
                        self.status = "Could not open the Accessibility settings pane.".to_string();
                    }
                    if ui.button("Re-check").clicked() {
                        self.start_permission_check(false);
                    }
                });
                muted(
                    ui,
                    "macOS only lets an app add itself to that list from its own prompt, so the \
                     usual fix is: open the pane, press the + button, and add this binary.",
                );
            } else {
                status_line(ui, "Status:", "Not required", true);
                muted(
                    ui,
                    &format!("{platform} has no separate permission for typing into other apps."),
                );
            }
        });

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let busy = self.perm_rx.is_some();
            if ui
                .add_enabled(!busy, egui::Button::new("Check Again"))
                .clicked()
            {
                self.start_permission_check(false);
            }
            if busy {
                ui.spinner();
            }
        });

        ui.add_space(8.0);
        ui.group(|ui| {
            ui.label(egui::RichText::new("Diagnostics").strong());
            muted(
                ui,
                "Save one text file with the version, the model files, the recent log, \
                 and the newest macOS crash report. Send it with a bug report.",
            );
            if ui.button("Save Diagnostics…").clicked() {
                self.save_diagnostics();
            }
        });
    }

    /// Write the diagnostics report where the user chooses, or the default path.
    fn save_diagnostics(&mut self) {
        let default = cohere_transcriber_rs::diag::default_report_path();
        let mut dialog = rfd::FileDialog::new()
            .add_filter("Text", &["txt"])
            .set_file_name(cohere_transcriber_rs::diag::default_report_name());
        if let Some(dir) = default.parent().filter(|dir| dir.is_dir()) {
            dialog = dialog.set_directory(dir);
        }
        let Some(path) = dialog.save_file() else {
            return;
        };
        match cohere_transcriber_rs::diag::write_report(&path) {
            Ok(written) => {
                self.status = format!("Diagnostics saved to {}", written.display());
            }
            Err(error) => {
                self.status = format!("Could not save the diagnostics: {error:#}");
            }
        }
    }

    /// Run `check_permissions` (or the requesting variant) off the UI thread.
    fn start_permission_check(&mut self, request: bool) {
        let (tx, rx) = std::sync::mpsc::channel();
        self.perm_rx = Some(rx);
        std::thread::Builder::new()
            .name("permission-check".to_string())
            .spawn(move || {
                let report = if request {
                    cohere_transcriber_rs::permissions::request_microphone_permission()
                } else {
                    cohere_transcriber_rs::permissions::check_permissions()
                };
                let _ = tx.send(report);
            })
            .ok();
    }

    /// Collect a finished permission check. Called once per frame.
    fn poll_permission_check(&mut self) {
        let Some(rx) = &self.perm_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(report) => {
                self.perm_report = Some(report);
                self.perm_rx = None;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.perm_rx = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }
}

/// One "Status: Granted" row, green when good and amber when not.
fn status_line(ui: &mut egui::Ui, label: &str, value: &str, ok: bool) {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.label(egui::RichText::new(value).strong().color(if ok {
            egui::Color32::from_rgb(0x86, 0xEF, 0xAC)
        } else {
            egui::Color32::from_rgb(0xFC, 0xE0, 0xA6)
        }));
    });
}

/// Encode newlines and tabs so a single-line cell can hold them, matching
/// `_encode_escapes` in the Python dialog.
fn encode_escapes(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('\n', "\\n")
        .replace('\t', "\\t")
}

/// Reverse of [`encode_escapes`], matching `_decode_escapes`.
fn decode_escapes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.peek() {
            Some('n') => {
                out.push('\n');
                chars.next();
            }
            Some('t') => {
                out.push('\t');
                chars.next();
            }
            Some('\\') => {
                out.push('\\');
                chars.next();
            }
            _ => out.push('\\'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_round_trip() {
        for original in ["plain", "a\nb", "a\tb", "back\\slash", "\\n literal"] {
            assert_eq!(decode_escapes(&encode_escapes(original)), original);
        }
    }
}
