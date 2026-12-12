//! Settings window, ported from `src/transcriber/ui/settings_dialog.py`.
//!
//! Five tabs, same order and same labels as the PySide6 dialog: Audio & Model,
//! Text Replacements, AI Cleanup, Shortcuts, Permissions. Every field writes
//! through `Settings`, so this window and the CLI never disagree.
//!
//! Parity is honest about what does not exist yet. Four actions depend on
//! subsystems that are still owed (microphone capture, global hotkeys, the AI
//! cleanup pass, OS permission prompts). They render as disabled widgets with a
//! note saying what they need, rather than as buttons that quietly do nothing.

use cohere_transcriber_rs::audio::{list_microphones, MicrophoneDevice};
use cohere_transcriber_rs::config::{
    ReplacementRule, Settings, SUPPORTED_LANGUAGES, TRANSCRIPT_CLEAN, TRANSCRIPT_VERBATIM,
};
use cohere_transcriber_rs::replace::Replacer;
use std::path::PathBuf;
use std::sync::mpsc::Receiver;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    AudioModel,
    Replacements,
    AiCleanup,
    Shortcuts,
    Permissions,
}

impl Tab {
    const ALL: [Tab; 5] = [
        Tab::AudioModel,
        Tab::Replacements,
        Tab::AiCleanup,
        Tab::Shortcuts,
        Tab::Permissions,
    ];

    fn label(self) -> &'static str {
        match self {
            Tab::AudioModel => "Audio & Model",
            Tab::Replacements => "Text Replacements",
            Tab::AiCleanup => "AI Cleanup",
            Tab::Shortcuts => "Shortcuts",
            Tab::Permissions => "Permissions",
        }
    }
}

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
}

impl SettingsApp {
    pub fn new(settings: Settings, path: PathBuf) -> Self {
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
            tab: Tab::AudioModel,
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
}

impl eframe::App for SettingsApp {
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
                ui.label(egui::RichText::new(&self.status).weak());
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
            });
        });
    }
}

/// A dimmed explanatory line. The Python dialog calls this `MutedLabel`.
fn muted(ui: &mut egui::Ui, text: &str) {
    ui.label(egui::RichText::new(text).weak().small());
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
            egui::Grid::new("model_grid")
                .num_columns(2)
                .spacing([10.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Speech model:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.settings.model_id)
                            .desired_width(360.0),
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
            ui.label(egui::RichText::new("Application Shortcut").strong());
            pending(
                ui,
                "Create Shortcut",
                "Needs a launcher writer per OS. The Python app has launcher.py; not ported yet.",
            );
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

        egui::Grid::new("rules_grid")
            .num_columns(6)
            .striped(true)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                for heading in [
                    "On",
                    "Spoken Trigger / Pattern",
                    "Replace With",
                    "Case",
                    "Whole Word",
                    "Regex",
                ] {
                    ui.label(egui::RichText::new(heading).strong());
                }
                ui.end_row();

                for index in 0..self.rules.len() {
                    let selected = self.selected_rule == Some(index);
                    if ui.selectable_label(selected, "").clicked() {
                        self.selected_rule = Some(index);
                    }
                    let rule = &mut self.rules[index];
                    ui.add(egui::TextEdit::singleline(&mut rule.source).desired_width(220.0));
                    ui.add(egui::TextEdit::singleline(&mut rule.replacement).desired_width(220.0));
                    ui.checkbox(&mut rule.case_sensitive, "");
                    ui.checkbox(&mut rule.whole_word, "");
                    ui.checkbox(&mut rule.is_regex, "");
                    ui.end_row();
                }
            });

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
            let note = if result.applied.is_empty() {
                "[No overrides matched]".to_string()
            } else {
                format!("[{} override(s) applied]", result.applied.len())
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
                                .desired_width(360.0),
                        );
                        ui.end_row();

                        ui.label("Model:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.settings.postprocess.model)
                                .hint_text("model id, exactly as the endpoint spells it")
                                .desired_width(360.0),
                        );
                        ui.end_row();

                        ui.label("API key:");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.settings.postprocess.api_key)
                                    .password(!self.show_api_key)
                                    .desired_width(360.0),
                            );
                            ui.checkbox(&mut self.show_api_key, "Show");
                        });
                        ui.end_row();

                        ui.label("API key env var:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.settings.postprocess.api_key_env)
                                .hint_text("e.g. OPENAI_API_KEY — wins over the key above")
                                .desired_width(360.0),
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
                .num_columns(2)
                .spacing([10.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Toggle Dictation (Start / Stop):");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.settings.shortcut_toggle)
                            .desired_width(180.0),
                    );
                    ui.end_row();

                    ui.label("Cancel Dictation:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.settings.shortcut_cancel)
                            .desired_width(180.0),
                    );
                    ui.end_row();

                    ui.label("Show / Hide Overlay:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.settings.shortcut_overlay)
                            .desired_width(180.0),
                    );
                    ui.end_row();
                });
            if ui.button("Reset Default Shortcuts").clicked() {
                self.settings.shortcut_toggle = "Alt+Space".to_string();
                self.settings.shortcut_cancel = "Alt+Escape".to_string();
                self.settings.shortcut_overlay = "Alt+Shift+H".to_string();
                self.settings.hotkeys_enabled = true;
            }
            muted(
                ui,
                "Defaults use three keys, because two-key combinations clash with other apps. \
                 Avoid Ctrl+Alt plus a letter: with an international layout that is AltGr.",
            );
            muted(
                ui,
                "Recording a shortcut by pressing it needs `global-hotkey`. The text fields are \
                 the portable form and are what the file stores.",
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
                    "Local IPC endpoint: {} • needs the IPC server (owed)",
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
