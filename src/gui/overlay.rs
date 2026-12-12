//! Floating dictation HUD, ported from `src/transcriber/ui/overlay.py`.
//!
//! Frameless, always-on-top, never takes focus. Shows the session state, a live
//! audio bar meter, the transcript, and badges for the overrides and the AI
//! cleanup pass that touched it.
//!
//! The window is transparent, so the card draws its own background.

use cohere_transcriber_rs::config::{settings_path, Settings};
use cohere_transcriber_rs::ipc;
use cohere_transcriber_rs::session::{DictationSession, SessionEvent, SessionState};
use std::collections::VecDeque;
use std::sync::mpsc::{channel, Receiver};
use std::time::{Duration, Instant};

use super::hotkeys::{Action, Hotkeys};

/// Accent colour per state. Matches the Python `color_map`.
fn accent(state: SessionState) -> egui::Color32 {
    match state {
        SessionState::Idle => egui::Color32::from_rgb(0x64, 0x74, 0x8B),
        SessionState::LoadingModel => egui::Color32::from_rgb(0xF5, 0x9E, 0x0B),
        SessionState::Listening => egui::Color32::from_rgb(0x22, 0xC5, 0x5E),
        SessionState::Transcribing => egui::Color32::from_rgb(0x38, 0xBD, 0xF8),
        SessionState::Error => egui::Color32::from_rgb(0xEF, 0x44, 0x44),
    }
}

/// The label on the right-hand button, matching `_refresh_toggle_button_label`.
fn toggle_label(state: SessionState) -> &'static str {
    match state {
        SessionState::Listening => "Stop",
        SessionState::LoadingModel => "Loading...",
        SessionState::Transcribing => "Working...",
        SessionState::Idle | SessionState::Error => "Start",
    }
}

/// The label for a state, matching the Python enum's values.
fn state_name(state: SessionState) -> &'static str {
    match state {
        SessionState::Idle => "idle",
        SessionState::LoadingModel => "loading_model",
        SessionState::Listening => "listening",
        SessionState::Transcribing => "transcribing",
        SessionState::Error => "error",
    }
}

const BAR_COUNT: usize = 16;
const WAVE_W: f32 = 96.0;
const WAVE_H: f32 = 22.0;

/// The 16-bar meter. Levels arrive as RMS and are square-rooted before they are
/// pushed, matching `AudioWaveformWidget.push_level`.
pub struct Waveform {
    history: VecDeque<f32>,
    active: bool,
}

impl Default for Waveform {
    fn default() -> Self {
        Self {
            history: VecDeque::from(vec![0.06; BAR_COUNT]),
            active: false,
        }
    }
}

impl Waveform {
    /// Called with the RMS of every captured block.
    pub fn push_level(&mut self, rms: f32) {
        let scaled = (rms.max(0.0) * 14.0).sqrt().clamp(0.08, 1.0);
        if self.history.len() == BAR_COUNT {
            self.history.pop_front();
        }
        self.history.push_back(scaled);
    }

    pub fn set_active(&mut self, active: bool) {
        self.active = active;
        if !active {
            self.history = VecDeque::from(vec![0.06; BAR_COUNT]);
        }
    }

    fn draw(&self, ui: &mut egui::Ui, color: egui::Color32) {
        let (rect, _response) =
            ui.allocate_exact_size(egui::vec2(WAVE_W, WAVE_H), egui::Sense::hover());
        let painter = ui.painter();
        let gap = 3.0;
        let bar_w = (rect.width() - gap * (BAR_COUNT as f32 - 1.0)) / BAR_COUNT as f32;
        let color = if self.active {
            color
        } else {
            egui::Color32::from_rgb(0x3D, 0x46, 0x59)
        };

        for (index, amplitude) in self.history.iter().enumerate() {
            let bar_h = (amplitude * (rect.height() - 2.0)).max(3.0);
            let x = rect.left() + index as f32 * (bar_w + gap);
            let y = rect.center().y - bar_h / 2.0;
            painter.rect_filled(
                egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(bar_w, bar_h)),
                1.5,
                color,
            );
        }
    }
}

pub struct Overlay {
    settings: Settings,
    session: DictationSession,
    state: SessionState,
    detail: String,
    waveform: Waveform,
    transcript: String,
    override_badge: String,
    ai_cleaned: bool,
    listening_since: Option<Instant>,
    text_shown_at: Option<Instant>,
    /// Set when the user asked to open settings, so the parent can spawn it once.
    pub open_settings: bool,
    /// The window is placed on the first frame, once the monitor size is known.
    positioned: bool,
    /// Holds the control channel open for the life of the window. `None` when the
    /// port could not be bound; the overlay still works, only the CLI cannot reach it.
    _ipc_server: Option<ipc::Server>,
    ipc_requests: Receiver<ipc::Request>,
    /// Global shortcuts. Holds the registrations alive for the whole run.
    hotkeys: Hotkeys,
}

impl Overlay {
    pub fn new() -> Self {
        let settings = Settings::load(&settings_path()).unwrap_or_default();

        let (request_tx, ipc_requests) = channel();
        let _ipc_server = match ipc::Server::start(settings.ipc_port, request_tx) {
            Ok(server) => Some(server),
            Err(error) => {
                // Not fatal: the window still records and types. Say so on stderr
                // instead of failing to start.
                eprintln!("warning: control channel unavailable: {error:#}");
                None
            }
        };

        // Shortcut problems are reported, never fatal: a key held by another program
        // must not stop dictation.
        let (hotkeys, problems) = Hotkeys::new(&settings);
        for problem in problems {
            eprintln!("warning: {problem}");
        }

        Self {
            session: DictationSession::new(settings.clone()),
            settings,
            state: SessionState::Idle,
            detail: "Ready".to_string(),
            waveform: Waveform::default(),
            transcript: String::new(),
            override_badge: String::new(),
            ai_cleaned: false,
            listening_since: None,
            text_shown_at: None,
            open_settings: false,
            positioned: false,
            _ipc_server,
            ipc_requests,
            hotkeys,
        }
    }

    /// Show a finished transcript with the badges that touched it.
    fn show_transcript(&mut self, text: String, overrides: Vec<(String, String)>, ai: bool) {
        self.transcript = text;
        self.ai_cleaned = ai;
        self.override_badge = if overrides.is_empty() {
            String::new()
        } else {
            let shown: Vec<String> = overrides
                .iter()
                .take(3)
                .map(|(from, to)| format!("\"{from}\" → \"{}\"", to.replace('\n', "↵")))
                .collect();
            let extra = if overrides.len() > 3 {
                format!(" (+{} more)", overrides.len() - 3)
            } else {
                String::new()
            };
            format!("Overrides applied: {}{extra}", shown.join(", "))
        };
        self.text_shown_at = Some(Instant::now());
    }

    fn clear_transcript(&mut self) {
        self.transcript.clear();
        self.override_badge.clear();
        self.ai_cleaned = false;
        self.text_shown_at = None;
    }

    /// Fold everything the session reported since the last frame into the HUD.
    fn pump_session(&mut self) {
        for event in self.session.poll() {
            match event {
                SessionEvent::State(state, detail) => {
                    self.state = state;
                    self.detail = if detail.is_empty() {
                        "Ready".to_string()
                    } else {
                        detail
                    };
                    self.waveform.set_active(state.is_listening());
                    self.listening_since = if state.is_listening() {
                        Some(Instant::now())
                    } else {
                        None
                    };
                }
                SessionEvent::Level(level) => self.waveform.push_level(level),
                SessionEvent::Transcript {
                    text,
                    overrides,
                    ai_cleaned,
                } => self.show_transcript(text, overrides, ai_cleaned),
                SessionEvent::Error(message) => {
                    self.state = SessionState::Error;
                    self.detail = message;
                    self.waveform.set_active(false);
                    self.listening_since = None;
                }
            }
        }
        self.state = self.session.state();
    }

    /// Act on a pressed global shortcut.
    fn handle_hotkeys(&mut self) {
        for action in self.hotkeys.poll() {
            match action {
                Action::Toggle => self.session.toggle(),
                Action::Cancel => self.session.cancel(),
                // There is no tray yet, so the overlay has nowhere to hide to and
                // nothing to restore. The binding stays registered so the settings
                // dialog keeps telling the truth about what is bound.
                Action::Overlay => {}
            }
        }
    }

    /// Act on control-channel requests, so an OS shortcut manager can drive the app.
    fn handle_ipc(&mut self) {
        while let Ok(request) = self.ipc_requests.try_recv() {
            match request.command {
                ipc::Command::Toggle => self.session.toggle(),
                ipc::Command::Start => self.session.start(),
                ipc::Command::Stop => self.session.stop(),
                ipc::Command::Cancel => self.session.cancel(),
                ipc::Command::Settings => self.open_settings = true,
                ipc::Command::Status => {
                    if let Some(reply) = request.reply {
                        let detail = serde_json::to_string(&self.detail)
                            .unwrap_or_else(|_| "\"\"".to_string());
                        let _ = reply.send(format!(
                            r#"{{"state":"{}","detail":{detail},"listening":{}}}"#,
                            state_name(self.state),
                            self.state.is_listening()
                        ));
                    }
                }
                // The window is always visible and always in front, and there is no
                // tray yet to restore it from, so these have nothing to do.
                ipc::Command::Overlay | ipc::Command::Show | ipc::Command::Ping => {
                    if let Some(reply) = request.reply {
                        let _ = reply.send(r#"{"visible":true}"#.to_string());
                    }
                }
            }
        }
    }

    /// Elapsed listening time as `m:ss`, like the Python 1 s tick.
    fn status_text(&self) -> String {
        if self.state.is_listening() {
            let seconds = self
                .listening_since
                .map(|start| start.elapsed().as_secs())
                .unwrap_or(0);
            format!("Listening • {}:{:02}", seconds / 60, seconds % 60)
        } else {
            self.detail.clone()
        }
    }
}

impl Default for Overlay {
    fn default() -> Self {
        Self::new()
    }
}

impl eframe::App for Overlay {
    /// A transparent window: the card draws its own background.
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        egui::Rgba::TRANSPARENT.to_array()
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // The control channel answers on another thread, so the event loop has to
        // look again even when nothing is being clicked. 100 ms is plenty for a key
        // press to feel immediate, and it also keeps the listening clock moving.
        ctx.request_repaint_after(Duration::from_millis(100));

        self.handle_ipc();
        self.handle_hotkeys();
        self.pump_session();

        // While listening the meter needs steady frames; the clock needs one a second.
        if self.state.is_listening() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        let timeout = self.settings.overlay_text_timeout_s;
        if timeout > 0.0 {
            if let Some(shown) = self.text_shown_at {
                if shown.elapsed() >= Duration::from_secs_f32(timeout as f32) {
                    self.clear_transcript();
                } else {
                    let left =
                        Duration::from_secs_f32(timeout as f32).saturating_sub(shown.elapsed());
                    ctx.request_repaint_after(left);
                }
            }
        }

        // Place the window once, when the monitor size becomes known: the saved
        // position if there is one, otherwise bottom-centre.
        if !self.positioned {
            if let Some(monitor) = ctx.input(|input| input.viewport().monitor_size) {
                let position = match (self.settings.overlay_x, self.settings.overlay_y) {
                    (Some(x), Some(y)) => egui::pos2(x as f32, y as f32),
                    _ => default_position(
                        egui::Rect::from_min_size(egui::Pos2::ZERO, monitor),
                        egui::vec2(460.0, 104.0),
                    ),
                };
                ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(position));
                self.positioned = true;
            }
        }

        // Open settings as a second process. The settings file is the contract, so
        // there is nothing else to share.
        if self.open_settings {
            self.open_settings = false;
            if let Ok(exe) = std::env::current_exe() {
                let _ = std::process::Command::new(exe).arg("settings").spawn();
            }
        }

        // The card fills the window. Drag anywhere on it to move the overlay, and
        // remember where it landed, like `position_changed` does in Python.
        let card = egui::Frame::none()
            .fill(egui::Color32::from_rgba_unmultiplied(17, 20, 28, 240))
            .stroke(egui::Stroke::new(
                1.0_f32,
                egui::Color32::from_rgba_unmultiplied(92, 108, 140, 120),
            ))
            .rounding(14.0)
            .inner_margin(egui::Margin::symmetric(14.0, 10.0));

        egui::CentralPanel::default()
            .frame(egui::Frame::none().inner_margin(6.0))
            .show(ctx, |ui| {
                card.show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    self.header(ui);
                    if !self.transcript.is_empty() {
                        ui.add_space(2.0);
                        ui.label(
                            egui::RichText::new(&self.transcript)
                                .size(14.0)
                                .color(egui::Color32::from_rgb(0xF8, 0xFA, 0xFC)),
                        );
                    }
                    if !self.override_badge.is_empty() {
                        badge(
                            ui,
                            &self.override_badge,
                            egui::Color32::from_rgb(0x93, 0xC5, 0xFD),
                            egui::Color32::from_rgba_unmultiplied(37, 99, 235, 38),
                            egui::Color32::from_rgba_unmultiplied(59, 130, 246, 80),
                        );
                    }
                    if self.ai_cleaned {
                        badge(
                            ui,
                            "AI cleanup applied",
                            egui::Color32::from_rgb(0xA7, 0xF3, 0xD0),
                            egui::Color32::from_rgba_unmultiplied(16, 185, 129, 38),
                            egui::Color32::from_rgba_unmultiplied(16, 185, 129, 80),
                        );
                    }
                });
                self.drag(ui, ctx);
            });
    }
}

impl Overlay {
    fn header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("●")
                    .size(13.0)
                    .color(accent(self.state)),
            );
            ui.label(
                egui::RichText::new(self.status_text())
                    .size(12.0)
                    .strong()
                    .color(egui::Color32::from_rgb(0xE2, 0xE8, 0xF0)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                // No hide button yet. Hiding needs somewhere to hide *to*, and the
                // tray icon is still owed, so a hide button would strand the window
                // with no way back. It returns with the tray.
                if ui
                    .small_button("⚙")
                    .on_hover_text("Open Settings")
                    .clicked()
                {
                    self.open_settings = true;
                }
                // The cancel button only exists while listening, so it is both the
                // visibility test and the click test.
                if self.state.is_listening()
                    && ui
                        .small_button("✕")
                        .on_hover_text("Cancel dictation")
                        .clicked()
                {
                    self.session.cancel();
                }
                if ui
                    .small_button(toggle_label(self.state))
                    .on_hover_text("Start / stop dictation")
                    .clicked()
                {
                    self.session.toggle();
                }
                self.waveform.draw(ui, accent(self.state));
            });
        });
    }

    /// Move the window when the card is dragged, and save the new position.
    fn drag(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let response = ui.interact(
            ui.max_rect(),
            ui.id().with("overlay_drag"),
            egui::Sense::click_and_drag(),
        );
        if response.dragged() {
            let delta = ctx.input(|input| input.pointer.delta());
            if let Some(current) = ctx.input(|input| input.viewport().outer_rect) {
                let moved = current.min + delta;
                ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(moved));
            }
        }
        if response.drag_stopped() {
            // Persist the drop position so the next launch lands where the user left it.
            if let Some(rect) = ctx.input(|input| input.viewport().outer_rect) {
                self.settings.overlay_x = Some(rect.min.x as i32);
                self.settings.overlay_y = Some(rect.min.y as i32);
                let _ = self.settings.save(&settings_path());
            }
        }
    }
}

fn badge(
    ui: &mut egui::Ui,
    text: &str,
    fg: egui::Color32,
    fill: egui::Color32,
    stroke: egui::Color32,
) {
    ui.add_space(4.0);
    egui::Frame::none()
        .fill(fill)
        .stroke(egui::Stroke::new(1.0_f32, stroke))
        .rounding(6.0)
        .inner_margin(egui::Margin::symmetric(7.0, 3.0))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).size(11.0).color(fg));
        });
}

/// Where the overlay should appear on first run: centred horizontally, 56 px above
/// the bottom of the screen. Matches `position_on_screen`.
pub fn default_position(screen: egui::Rect, size: egui::Vec2) -> egui::Pos2 {
    let x = screen.left() + (screen.width() - size.x) / 2.0;
    let y = screen.bottom() - size.y - 56.0;
    egui::pos2(x.max(screen.left()), y.max(screen.top()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waveform_clamps_and_keeps_sixteen_bars() {
        let mut wave = Waveform::default();
        for level in [0.0, 0.001, 0.5, 12.0, -3.0] {
            wave.push_level(level);
            assert_eq!(wave.history.len(), BAR_COUNT);
        }
        // Pushed levels live in 0.08..=1.0. The resting bars sit at 0.06, which is
        // deliberately below the floor so a silent mic still draws a visible line.
        for level in &wave.history {
            assert!((0.06..=1.0).contains(level), "level out of range: {level}");
        }
    }

    #[test]
    fn default_position_sits_above_the_bottom_edge() {
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1920.0, 1080.0));
        let size = egui::vec2(460.0, 120.0);
        let pos = default_position(screen, size);
        assert_eq!(pos.y, 1080.0 - 120.0 - 56.0);
        assert_eq!(pos.x, (1920.0 - 460.0) / 2.0);
    }

    #[test]
    fn a_fresh_overlay_starts_idle() {
        let overlay = Overlay::new();
        assert_eq!(overlay.state, SessionState::Idle);
        assert_eq!(overlay.status_text(), "Ready");
    }
}
