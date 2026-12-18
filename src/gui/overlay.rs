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

use super::download::Watcher;
#[cfg(feature = "tray")]
use cohere_transcriber_rs::tray;
use std::collections::VecDeque;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::{Duration, Instant};

// Stand-in types for a build without the tray feature. `start_tray` never opens a
// channel in that build, so nothing ever constructs these and no field is ever read;
// they exist only so the overlay's fields and match arms still name a real type.
#[cfg(not(feature = "tray"))]
#[allow(dead_code)]
mod tray {
    #[derive(Debug)]
    pub enum TrayCommand {
        State {
            state: cohere_transcriber_rs::session::SessionState,
            detail: String,
        },
        OverlayVisible(bool),
        Shortcuts {
            enabled: bool,
            toggle: String,
            overlay: String,
        },
        Shutdown,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum TrayEvent {
        Toggle,
        ToggleOverlay,
        Settings,
        Permissions,
    }
}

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
    /// First launch has no graphs on disk, so the fetch starts with the window
    /// instead of waiting for the first Stop.
    download: Watcher,
    state: SessionState,
    detail: String,
    waveform: Waveform,
    transcript: String,
    override_badge: String,
    ai_cleaned: bool,
    /// Why the cleanup pass did not run, when it was switched on. The transcript
    /// above is still valid, so this reports rather than alarms.
    ai_error: Option<String>,
    listening_since: Option<Instant>,
    text_shown_at: Option<Instant>,
    /// Set when the user asked to open settings, so the parent can spawn it once.
    /// `Some(tab)` opens the settings window on that tab; `None` means closed.
    pub open_settings: Option<String>,
    /// The window is placed on the first frame, once the monitor size is known.
    positioned: bool,
    /// Holds the control channel open for the life of the window. `None` when the
    /// port could not be bound; the overlay still works, only the CLI cannot reach it.
    _ipc_server: Option<ipc::Server>,
    ipc_requests: Receiver<ipc::Request>,
    /// Global shortcuts. Holds the registrations alive for the whole run.
    hotkeys: Hotkeys,
    /// Channel to the tray thread. `None` when the tray is not built in or could not
    /// start; the overlay works either way.
    tray_cmd: Option<Sender<tray::TrayCommand>>,
    tray_events: Option<Receiver<tray::TrayEvent>>,
    /// Values last pushed to the tray, so a frame only sends what changed.
    tray_state: Option<(SessionState, String)>,
    /// Whether the overlay window is currently mapped. Only the tray and the
    /// `overlay` control command can change this.
    window_visible: bool,
    /// Viewport commands last sent to the platform. `send_viewport_cmd` calls
    /// `request_repaint`, so sending one every frame turns the loop into a
    /// continuous 120 fps redraw that never goes idle.
    sent_visible: Option<bool>,
    sent_passthrough: Option<bool>,
    /// Last `OverlayVisible` value pushed to the tray, so a frame only sends a change.
    tray_overlay_sent: Option<bool>,
    overlay_hint: String,
    toggle_hint: String,
    /// Last time a frame logged that the loop is running, so a silent stall shows
    /// up in `tray.log` instead of nowhere.
    last_beat: Instant,
    /// Modification time of `settings.json` when it was last read. The settings
    /// window is a second process, so this is how a saved shortcut reaches us.
    settings_stamp: Option<std::time::SystemTime>,
    /// Whether a background thread has been asked to load the model.
    warming: bool,
    /// Set once the warmup thread has answered, so it runs once per launch.
    warmed: bool,
    /// Answers from the warmup thread. `Some` while that thread runs.
    warm_rx: Option<Receiver<Result<(), String>>>,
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

        // The tray runs on its own thread because the platform tray handle is not
        // `Send`. A missing tray is not fatal: the overlay still records and types.
        let (tray_cmd, tray_events) = Self::start_tray(&settings);

        Self {
            session: DictationSession::new(settings.clone()),
            settings,
            download: Watcher::start(),
            state: SessionState::Idle,
            detail: "Ready".to_string(),
            waveform: Waveform::default(),
            transcript: String::new(),
            override_badge: String::new(),
            ai_cleaned: false,
            ai_error: None,
            listening_since: None,
            text_shown_at: None,
            open_settings: None,
            positioned: false,
            _ipc_server,
            ipc_requests,
            hotkeys,
            tray_cmd,
            tray_events,
            tray_state: None,
            window_visible: true,
            sent_visible: None,
            sent_passthrough: None,
            tray_overlay_sent: None,
            overlay_hint: String::new(),
            toggle_hint: String::new(),
            last_beat: Instant::now(),
            settings_stamp: stamp(&settings_path()),
            warming: false,
            warmed: false,
            warm_rx: None,
        }
    }

    /// Start the tray thread, returning the two channels. Both are `None` when the
    /// crate was built without the `tray` feature or the platform refused to create
    /// the icon.
    fn start_tray(
        settings: &Settings,
    ) -> (
        Option<Sender<tray::TrayCommand>>,
        Option<Receiver<tray::TrayEvent>>,
    ) {
        #[cfg(feature = "tray")]
        {
            let (cmd_tx, cmd_rx) = channel();
            let (evt_tx, evt_rx) = channel();
            match tray::spawn(cmd_rx, evt_tx, |problem| {
                // Say it once on stderr rather than failing to start.
                eprintln!("warning: tray unavailable: {problem}");
            }) {
                Ok(()) => {
                    let _ = cmd_tx.send(tray::TrayCommand::Shortcuts {
                        enabled: settings.hotkeys_enabled,
                        toggle: settings.shortcut_toggle.clone(),
                        overlay: settings.shortcut_overlay.clone(),
                    });
                    (Some(cmd_tx), Some(evt_rx))
                }
                Err(error) => {
                    eprintln!("warning: could not start the tray thread: {error}");
                    (None, None)
                }
            }
        }
        #[cfg(not(feature = "tray"))]
        {
            let _ = settings;
            (None, None)
        }
    }

    /// Show a finished transcript with the badges that touched it.
    fn show_transcript(
        &mut self,
        text: String,
        overrides: Vec<(String, String)>,
        ai: bool,
        ai_error: Option<String>,
    ) {
        self.transcript = text;
        self.ai_cleaned = ai;
        self.ai_error = ai_error;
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
        self.ai_error = None;
        self.text_shown_at = None;
    }

    /// Fold everything the session reported since the last frame into the HUD.
    fn pump_session(&mut self) {
        // Levels arrive once per audio block, far faster than the frame rate. Push
        // only the newest one per frame, or several bars jump at once and the meter
        // reads as a choppy flicker instead of a waveform.
        let mut newest_level: Option<f32> = None;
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
                SessionEvent::Level(level) => newest_level = Some(level),
                SessionEvent::Transcript {
                    text,
                    overrides,
                    ai_cleaned,
                    cleanup_error,
                } => self.show_transcript(text, overrides, ai_cleaned, cleanup_error),
                SessionEvent::Error(message) => {
                    self.state = SessionState::Error;
                    self.detail = message;
                    self.waveform.set_active(false);
                    self.listening_since = None;
                }
            }
        }
        if let Some(level) = newest_level {
            self.waveform.push_level(level);
        }
        self.state = self.session.state();
        // The warmup is not a session state, but the HUD should say why a start
        // has to wait, and the tray should show the amber ring meanwhile.
        if self.warming && self.state == SessionState::Idle && self.download.line.is_none() {
            self.state = SessionState::LoadingModel;
            self.detail = "Loading model...".to_string();
        }
    }

    /// Start or stop dictation, unless the graphs are still arriving. A second
    /// `ensure` would race the download thread for the same `.part` file.
    fn toggle_dictation(&mut self) {
        if self.download.busy() {
            self.detail = "Waiting for the model download".to_string();
            return;
        }
        self.session.toggle();
    }

    fn start_dictation(&mut self) {
        if self.download.busy() {
            self.detail = "Waiting for the model download".to_string();
            return;
        }
        self.session.start();
    }

    /// Act on a pressed global shortcut.
    fn handle_hotkeys(&mut self) {
        for action in self.hotkeys.poll() {
            match action {
                Action::Toggle => self.toggle_dictation(),
                Action::Cancel => self.session.cancel(),
                // Hiding is only meaningful when a tray exists to bring the window
                // back. Without one this is a no-op rather than a trap.
                Action::Overlay => self.toggle_overlay_visibility(),
            }
        }
    }

    /// Act on control-channel requests, so an OS shortcut manager can drive the app.
    fn handle_ipc(&mut self) {
        while let Ok(request) = self.ipc_requests.try_recv() {
            match request.command {
                ipc::Command::Toggle => self.toggle_dictation(),
                ipc::Command::Start => self.start_dictation(),
                ipc::Command::Stop => self.session.stop(),
                ipc::Command::Cancel => self.session.cancel(),
                ipc::Command::Settings => self.open_settings = Some("audio".to_string()),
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
                ipc::Command::Overlay => {
                    self.toggle_overlay_visibility();
                    if let Some(reply) = request.reply {
                        let _ = reply.send(format!(r#"{{"visible":{}}}"#, self.window_visible));
                    }
                }
                ipc::Command::Show => {
                    self.set_overlay_visible(true);
                    if let Some(reply) = request.reply {
                        let _ = reply.send(r#"{"visible":true}"#.to_string());
                    }
                }
                ipc::Command::Ping => {
                    if let Some(reply) = request.reply {
                        let _ = reply.send(format!(r#"{{"visible":{}}}"#, self.window_visible));
                    }
                }
            }
        }
    }

    /// Act on what the user picked in the tray menu.
    fn handle_tray(&mut self) {
        let Some(events) = &self.tray_events else {
            return;
        };
        let mut picked = Vec::new();
        while let Ok(event) = events.try_recv() {
            picked.push(event);
        }
        for event in picked {
            #[cfg(feature = "tray")]
            tray::trace_app(&format!("overlay: acting on {event:?}"));
            match event {
                tray::TrayEvent::Toggle => self.toggle_dictation(),
                tray::TrayEvent::ToggleOverlay => self.toggle_overlay_visibility(),
                tray::TrayEvent::Settings => self.open_settings = Some("audio".to_string()),
                tray::TrayEvent::Permissions => {
                    // Land on the Permissions tab, not the first tab. Otherwise
                    // "Check Permissions..." is the same menu item as "Settings...".
                    self.open_settings = Some("permissions".to_string());
                }
            }
        }
    }

    /// Push the session state, the overlay visibility, and the shortcut hints to the
    /// tray, but only when something actually changed.
    fn sync_tray(&mut self) {
        let Some(cmd) = &self.tray_cmd else {
            return;
        };

        let wanted = (self.state, self.detail.clone());
        if self.tray_state.as_ref() != Some(&wanted) {
            let _ = cmd.send(tray::TrayCommand::State {
                state: wanted.0,
                detail: wanted.1.clone(),
            });
            self.tray_state = Some(wanted);
        }

        // The hints are cheap to recompute and only matter to the menu labels.
        let toggle_hint = if self.settings.hotkeys_enabled {
            self.settings.shortcut_toggle.clone()
        } else {
            String::new()
        };
        let overlay_hint = if self.settings.hotkeys_enabled {
            self.settings.shortcut_overlay.clone()
        } else {
            String::new()
        };
        if toggle_hint != self.toggle_hint || overlay_hint != self.overlay_hint {
            self.toggle_hint = toggle_hint.clone();
            self.overlay_hint = overlay_hint.clone();
            let _ = cmd.send(tray::TrayCommand::Shortcuts {
                enabled: self.settings.hotkeys_enabled,
                toggle: toggle_hint,
                overlay: overlay_hint,
            });
        }

        if self.tray_overlay_sent != Some(self.window_visible) {
            let _ = cmd.send(tray::TrayCommand::OverlayVisible(self.window_visible));
            self.tray_overlay_sent = Some(self.window_visible);
        }
    }

    /// Hide or show the overlay. Only reachable when a tray exists, because the tray
    /// is the way back.
    fn toggle_overlay_visibility(&mut self) {
        if self.tray_cmd.is_none() {
            return;
        }
        self.set_overlay_visible(!self.window_visible);
    }

    fn set_overlay_visible(&mut self, visible: bool) {
        if self.window_visible == visible {
            return;
        }
        self.window_visible = visible;
        if let Some(cmd) = &self.tray_cmd {
            let _ = cmd.send(tray::TrayCommand::OverlayVisible(visible));
        }
    }

    /// Elapsed listening time as `m:ss`, like the Python 1 s tick.
    fn status_text(&self) -> String {
        // A download is the reason nothing else can happen yet, so it owns the line.
        if let Some(line) = &self.download.line {
            return line.clone();
        }
        if self.download.error.is_some() && !self.state.is_listening() {
            return "Model download failed".to_string();
        }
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

impl Drop for Overlay {
    /// Take the tray icon down on a normal window close. `process::exit` skips
    /// destructors, so this is the last chance; without it Windows keeps showing a
    /// ghost icon until Explorer re-reads its cache.
    fn drop(&mut self) {
        if let Some(cmd) = &self.tray_cmd {
            let _ = cmd.send(tray::TrayCommand::Shutdown);
            std::thread::sleep(Duration::from_millis(120));
        }
    }
}

impl Overlay {
    /// A cheap change stamp for the settings file.
    ///
    /// The settings window runs as a separate process, so a saved change only
    /// reaches the overlay through the file. One `stat` per frame costs nothing and
    /// needs no change notifications.
    fn maybe_reload_settings(&mut self, ctx: &egui::Context) {
        if self.settings_stamp.is_none() {
            self.settings_stamp = stamp(&settings_path());
            return;
        }
        let now = stamp(&settings_path());
        if now == self.settings_stamp {
            return;
        }
        self.settings_stamp = now;
        let fresh = Settings::load(&settings_path()).unwrap_or_default();
        let shortcuts_changed = fresh.hotkeys_enabled != self.settings.hotkeys_enabled
            || fresh.shortcut_toggle != self.settings.shortcut_toggle
            || fresh.shortcut_cancel != self.settings.shortcut_cancel
            || fresh.shortcut_overlay != self.settings.shortcut_overlay;

        if shortcuts_changed {
            // Drop the old registrations first: the new manager cannot claim a
            // combination the old one still holds.
            self.hotkeys = super::hotkeys::none();
            let (hotkeys, problems) = Hotkeys::new(&fresh);
            self.hotkeys = hotkeys;
            for problem in problems {
                eprintln!("warning: {problem}");
            }
            #[cfg(feature = "tray")]
            tray::trace_app("settings: shortcuts registered again");
            ctx.request_repaint();
        }

        self.settings = fresh.clone();
        self.session.set_settings(fresh);
        // Force the tray to redraw the shortcut hints it shows in the menu.
        self.toggle_hint.clear();
        self.overlay_hint.clear();
    }

    /// Load the model now, on a worker thread, so the first dictation is not the
    /// one that waits for it.
    ///
    /// Waits for an in-progress download: two threads writing the same graphs
    /// would fight over the files.
    fn warm_model(&mut self) {
        if self.warming || self.warmed || self.download.busy() {
            return;
        }
        self.warming = true;
        let (sender, receiver) = channel();
        self.warm_rx = Some(receiver);
        cohere_transcriber_rs::diag::note("warmup", "started on a worker thread");
        let spawned = std::thread::Builder::new()
            .name("transcriber-warmup".to_string())
            .spawn(move || {
                // A failure is reported by the first transcription, where there is
                // a window to show it in.
                let outcome =
                    cohere_transcriber_rs::asr::warm().map_err(|error| format!("{error:#}"));
                cohere_transcriber_rs::diag::note(
                    "warmup",
                    match &outcome {
                        Ok(()) => "finished: model loaded".to_string(),
                        Err(error) => format!("failed: {error}"),
                    },
                );
                if outcome.is_ok() {
                    #[cfg(feature = "tray")]
                    tray::trace_app("model: loaded in the background");
                }
                let _ = sender.send(outcome);
            });
        if spawned.is_err() {
            self.warming = false;
            self.warmed = true;
            self.warm_rx = None;
        }
    }

    /// Stop reporting the warmup once its thread answers. A failure is left for
    /// the first transcription to report, where a window can show it.
    fn poll_warm(&mut self) {
        let Some(receiver) = &self.warm_rx else {
            return;
        };
        let finished = match receiver.try_recv() {
            Ok(outcome) => {
                if let Err(error) = outcome {
                    eprintln!("warning: model warmup failed: {error}");
                }
                true
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => true,
            Err(std::sync::mpsc::TryRecvError::Empty) => false,
        };
        if finished {
            self.warming = false;
            self.warmed = true;
            self.warm_rx = None;
            if self.detail == "Loading model..." {
                self.detail = "Ready".to_string();
            }
        }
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
        // Let a tray click wake this frame, instead of waiting for the next tick.
        #[cfg(feature = "tray")]
        tray::wake_on_event(ctx.clone());

        self.download.poll();
        self.poll_warm();
        // The gate hint is only true while the fetch is running.
        if !self.download.busy() && self.detail == "Waiting for the model download" {
            self.detail = "Ready".to_string();
        }
        self.warm_model();
        self.maybe_reload_settings(ctx);
        self.handle_ipc();
        self.handle_hotkeys();
        // AppKit allows a status item on the main thread only, so on macOS the
        // tray lives here and this advances it once per frame.
        #[cfg(feature = "tray")]
        tray::pump();
        self.handle_tray();
        self.pump_session();

        // One line every five seconds. If the window ever stops drawing again, the
        // log goes quiet and says so, instead of the app just seeming dead.
        if self.last_beat.elapsed() >= Duration::from_secs(5) {
            #[cfg(feature = "tray")]
            tray::trace_app(&format!(
                "ui: alive, overlay visible={}",
                self.window_visible
            ));
            self.last_beat = Instant::now();
        }

        // Hiding the window is the only visibility change.
        //
        // It is done by making the window see-through and click-through, never by
        // asking the OS to hide it. A hidden window stops receiving paint messages
        // on Windows, this frame is where the tray clicks, the global hotkeys and
        // the control channel are all handled, and the loop then never runs again:
        // the app stayed alive but deaf, the tray could not wake it, and there was
        // no way back. The window is undecorated, transparent and kept out of the
        // taskbar, so an unpainted window looks exactly like a hidden one.
        if self.sent_visible != Some(true) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
            self.sent_visible = Some(true);
        }
        let passthrough = !self.window_visible;
        if self.sent_passthrough != Some(passthrough) {
            ctx.send_viewport_cmd(egui::ViewportCommand::MousePassthrough(passthrough));
            self.sent_passthrough = Some(passthrough);
        }

        // Tell the tray what to show. Cheap when nothing changed.
        self.sync_tray();

        // While listening the meter needs steady frames; the clock needs one a second.
        if self.state.is_listening() {
            // 60 fps for the bar meter. It only runs during a dictation, and the
            // 100 ms tick below made the bars step in visible jumps.
            ctx.request_repaint_after(Duration::from_millis(16));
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
        if let Some(tab) = self.open_settings.take() {
            if let Ok(exe) = std::env::current_exe() {
                let _ = std::process::Command::new(exe)
                    .args(["settings", "--tab", &tab])
                    .spawn();
            }
        }

        // An unpainted transparent window looks exactly like a hidden one.
        if !self.window_visible {
            return;
        }

        // The card fills the window. Drag anywhere on it to move the overlay, and
        // remember where it landed, like `position_changed` does in Python.
        // The slider on the Audio tab scales the card's own alpha. The window is
        // already transparent, so this is the only opacity the card has.
        let alpha = (240.0 * self.settings.overlay_opacity as f32).clamp(0.0, 240.0) as u8;
        let card = egui::Frame::none()
            .fill(egui::Color32::from_rgba_unmultiplied(17, 20, 28, alpha))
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
                    // Register the drag area before the widgets inside it. egui gives
                    // input to the widget registered last, so a drag handler added
                    // afterwards would swallow every click on Start and the gear.
                    self.drag(ui, ctx);
                    self.header(ui);
                    if !self.transcript.is_empty() {
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            // Copy sits on the right, so the words keep the full width.
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                                if ui
                                    .small_button("Copy")
                                    .on_hover_text("Copy the transcript")
                                    .clicked()
                                {
                                    ui.ctx().copy_text(self.transcript.clone());
                                }
                                ui.with_layout(
                                    egui::Layout::left_to_right(egui::Align::TOP),
                                    |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(&self.transcript)
                                                    .size(14.0)
                                                    .color(egui::Color32::from_rgb(
                                                        0xF8, 0xFA, 0xFC,
                                                    )),
                                            )
                                            .wrap(),
                                        );
                                    },
                                );
                            });
                        });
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
                    } else if let Some(reason) = &self.ai_error {
                        // Amber, not red: the words above still went through. This
                        // says the cleanup did not, and why.
                        badge(
                            ui,
                            &format!("Not cleaned — {reason}"),
                            egui::Color32::from_rgb(0xFC, 0xE0, 0xA6),
                            egui::Color32::from_rgba_unmultiplied(217, 119, 6, 38),
                            egui::Color32::from_rgba_unmultiplied(217, 119, 6, 80),
                        );
                    }
                });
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
            let status = ui.label(
                egui::RichText::new(self.status_text())
                    .size(12.0)
                    .strong()
                    .color(egui::Color32::from_rgb(0xE2, 0xE8, 0xF0)),
            );
            // The line is too short for a URL or a checksum; keep the reason on hover.
            if let Some(line) = self
                .download
                .detail
                .clone()
                .or_else(|| self.download.error.clone())
            {
                status.on_hover_text(line);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                // The hide button only exists when a tray icon can bring the window
                // back, because hiding with no tray would strand it.
                if self.tray_cmd.is_some()
                    && ui
                        .small_button("–")
                        .on_hover_text("Hide to the tray")
                        .clicked()
                {
                    self.set_overlay_visible(false);
                }
                if ui
                    .small_button("⚙")
                    .on_hover_text("Open Settings")
                    .clicked()
                {
                    self.open_settings = Some("audio".to_string());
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
                    .small_button(toggle_label(self.session.state()))
                    .on_hover_text("Start / stop dictation")
                    .clicked()
                {
                    self.toggle_dictation();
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
        if response.drag_started() {
            // Let the window manager move the window. The previous code re-applied
            // the pointer delta on every frame, so the window trailed the cursor by
            // a frame, and any dropped frame left it behind for good.
            ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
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

/// Modification time of a file, or `None` when it cannot be read.
fn stamp(path: &std::path::Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(path)
        .and_then(|meta| meta.modified())
        .ok()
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
        // `Overlay::new` starts the model fetch. This test is about the first frame,
        // not the network, so switch the fetch off for it.
        std::env::set_var(cohere_transcriber_rs::models::NO_DOWNLOAD_ENV, "1");
        let overlay = Overlay::new();
        assert_eq!(overlay.state, SessionState::Idle);
        assert_eq!(overlay.status_text(), "Ready");
    }
}
