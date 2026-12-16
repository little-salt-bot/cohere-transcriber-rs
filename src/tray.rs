//! System tray / menu-bar status icon, ported from `ui/tray.py`.
//!
//! The tray gives an always-visible status indicator when the floating overlay is
//! hidden, and a menu to drive the app from anywhere. It draws a microphone badge
//! whose ring and corner dot change colour with the session state, and pulses while
//! the microphone is live.
//!
//! **Threading.** `tray-icon` holds an `Rc<RefCell<..>>` and, on Linux, a GTK widget
//! pointer, so the tray is neither `Send` nor `Sync`. Every tray call therefore
//! happens on one dedicated thread, which owns the icon and the menu. The rest of
//! the app talks to it with two channels: [`TrayCommand`] in, [`TrayEvent`] out.
//! That is also why this module never returns a handle to the tray itself.
//!
//! On Linux the tray needs GTK3 and libayatana-appindicator3 at link time, so the
//! whole module sits behind the `tray` feature.

use crate::session::SessionState;
use std::sync::mpsc::{Receiver, Sender};

/// Handle the UI thread registers so the tray can wake it.
///
/// A tray click is handled on the tray thread. If the window is idle, egui sleeps and
/// never looks at its channel, so the click waits for the next repaint — which may
/// never come. Waking the frame explicitly is what makes a click act at once.
#[cfg(feature = "gui")]
static WAKE: std::sync::Mutex<Option<egui::Context>> = std::sync::Mutex::new(None);

/// Register the UI handle. Called once from the first frame; later calls are ignored.
#[cfg(feature = "gui")]
pub fn wake_on_event(ctx: egui::Context) {
    if let Ok(mut slot) = WAKE.lock() {
        if slot.is_none() {
            *slot = Some(ctx);
        }
    }
}

#[cfg(feature = "gui")]
fn wake_ui() {
    if let Ok(slot) = WAKE.lock() {
        if let Some(ctx) = slot.as_ref() {
            ctx.request_repaint();
        }
    }
}

#[cfg(not(feature = "gui"))]
fn wake_ui() {}

/// Append one line to `tray.log` beside the settings file.
///
/// A released Windows build has no console, so a tray click that goes nowhere leaves
/// no trace. This records what the platform delivered and what the app did with it.
fn trace(message: &str) {
    let path = crate::config::config_dir().join("tray.log");
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        use std::io::Write;
        let _ = writeln!(file, "{message}");
    }
}

/// Record what the app did with a tray event. The UI side of the same log.
pub fn trace_app(message: &str) {
    trace(message);
}

/// What the app asks the tray to show.
#[derive(Debug, Clone)]
pub enum TrayCommand {
    /// New session state, plus the human-readable detail line.
    State { state: SessionState, detail: String },
    /// Whether the overlay window is currently on screen.
    OverlayVisible(bool),
    /// The configured shortcuts, so the menu can name them.
    Shortcuts {
        enabled: bool,
        toggle: String,
        overlay: String,
    },
    /// Leave the loop and drop the icon.
    Shutdown,
}

/// What the user picked in the tray.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayEvent {
    Toggle,
    ToggleOverlay,
    Settings,
    Permissions,
}

// ---------------------------------------------------------------------------
// Colours, taken from `ui/tray.py`
// ---------------------------------------------------------------------------

const IDLE: [u8; 3] = [0xCB, 0xD5, 0xE1];
const LOADING: [u8; 3] = [0xF5, 0x9E, 0x0B];
const LISTENING: [u8; 3] = [0x22, 0xC5, 0x5E];
const TRANSCRIBING: [u8; 3] = [0x38, 0xBD, 0xF8];
const ERROR: [u8; 3] = [0xEF, 0x44, 0x44];

/// Backdrop behind the ring. Listening uses a slightly greener, darker disc so the
/// badge reads as "armed" even in a monochrome tray.
const BACKDROP: [u8; 3] = [0x0B, 0x0E, 0x14];
const BACKDROP_LIVE: [u8; 3] = [0x0D, 0x15, 0x12];

/// Logical icon size. The Python app draws at 64 and lets the platform scale.
const SIZE: u32 = 64;
/// Supersampling factor. Rendering at 3x and averaging down is what gives the
/// circle and the microphone capsule a clean edge at 16 and 22 px tray sizes.
const SS: u32 = 3;

fn accent(state: SessionState) -> [u8; 3] {
    match state {
        SessionState::Idle => IDLE,
        SessionState::LoadingModel => LOADING,
        SessionState::Listening => LISTENING,
        SessionState::Transcribing => TRANSCRIBING,
        SessionState::Error => ERROR,
    }
}

// ---------------------------------------------------------------------------
// Icon raster
// ---------------------------------------------------------------------------

/// A premultiplied-free RGBA canvas at supersampled resolution.
struct Canvas {
    w: u32,
    h: u32,
    px: Vec<[f32; 4]>,
}

impl Canvas {
    fn new(w: u32, h: u32) -> Self {
        Self {
            w,
            h,
            px: vec![[0.0; 4]; (w * h) as usize],
        }
    }

    /// Source-over blend of one coverage-weighted colour sample.
    fn blend(&mut self, x: u32, y: u32, rgb: [u8; 3], coverage: f32) {
        if coverage <= 0.0 || x >= self.w || y >= self.h {
            return;
        }
        let a = coverage.clamp(0.0, 1.0);
        let i = (y * self.w + x) as usize;
        let dst = self.px[i];
        let out_a = a + dst[3] * (1.0 - a);
        if out_a <= 0.0 {
            return;
        }
        for c in 0..3 {
            let src = rgb[c] as f32 / 255.0;
            self.px[i][c] = (src * a + dst[c] * dst[3] * (1.0 - a)) / out_a;
        }
        self.px[i][3] = out_a;
    }

    /// Shade every pixel whose distance to a shape is within `near` inside the
    /// edge, with a one-supersample-width feather.
    fn fill_where(&mut self, rgb: [u8; 3], inside: impl Fn(f32, f32) -> f32) {
        // `inside` returns signed distance: positive inside, negative outside.
        let feather = 1.0f32;
        for y in 0..self.h {
            for x in 0..self.w {
                let d = inside(x as f32 + 0.5, y as f32 + 0.5);
                if d > -feather {
                    self.blend(x, y, rgb, (d / feather + 0.5).clamp(0.0, 1.0));
                }
            }
        }
    }

    /// Average the supersampled canvas down to `SIZE` and return straight RGBA.
    fn downsample(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity((SIZE * SIZE * 4) as usize);
        let n = (SS * SS) as f32;
        for y in 0..SIZE {
            for x in 0..SIZE {
                let mut acc = [0.0f32; 4];
                for sy in 0..SS {
                    for sx in 0..SS {
                        let i = ((y * SS + sy) * self.w + (x * SS + sx)) as usize;
                        for (dst, src) in acc.iter_mut().zip(self.px[i].iter()) {
                            *dst += src;
                        }
                    }
                }
                let a = acc[3] / n;
                // Straight (non-premultiplied) alpha is what the tray APIs want.
                for channel in acc.iter().take(3) {
                    let v = if a > 0.0 { channel / n / a } else { 0.0 };
                    out.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                out.push((a.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        out
    }
}

/// Signed distance to a circle of radius `r` centred at `(cx, cy)`.
fn circle_sdf(x: f32, y: f32, cx: f32, cy: f32, r: f32) -> f32 {
    r - ((x - cx).powi(2) + (y - cy).powi(2)).sqrt()
}

/// Signed distance to an axis-aligned rounded rectangle.
fn round_rect_sdf(x: f32, y: f32, cx: f32, cy: f32, hw: f32, hh: f32, r: f32) -> f32 {
    let dx = (x - cx).abs() - (hw - r);
    let dy = (y - cy).abs() - (hh - r);
    let outside = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt();
    -(outside + dx.max(dy).min(0.0) - r)
}

/// Signed distance to a thick line segment.
fn segment_sdf(x: f32, y: f32, ax: f32, ay: f32, bx: f32, by: f32, half_width: f32) -> f32 {
    let (px, py) = (x - ax, y - ay);
    let (vx, vy) = (bx - ax, by - ay);
    let len2 = vx * vx + vy * vy;
    let t = if len2 <= f32::EPSILON {
        0.0
    } else {
        ((px * vx + py * vy) / len2).clamp(0.0, 1.0)
    };
    let (nx, ny) = (px - vx * t, py - vy * t);
    half_width - (nx * nx + ny * ny).sqrt()
}

/// Signed distance to the bottom half of an ellipse ring, used for the microphone
/// cradle. Points outside the bottom arc count as far outside, so the top half stays
/// clear and the capsule does not look boxed in.
fn cradle_sdf(x: f32, y: f32, cx: f32, cy: f32, rx: f32, ry: f32, half_width: f32) -> f32 {
    let (dx, dy) = (x - cx, y - cy);
    // Screen y grows downward, so the bottom half is 0..pi.
    let angle = dy.atan2(dx);
    if !(-0.05..=std::f32::consts::PI + 0.05).contains(&angle) {
        return -1e6;
    }
    let radial = (dx * dx + dy * dy).sqrt();
    // Normalised ellipse radius: 1.0 sits exactly on the ellipse.
    let norm = ((dx / rx).powi(2) + (dy / ry).powi(2)).sqrt();
    if norm <= 1e-4 {
        return -1e6;
    }
    half_width - (radial - radial / norm).abs()
}

/// Draw the microphone status badge: dark disc, coloured ring, microphone capsule,
/// cradle, stand, and a corner status dot.
///
/// `pulse_on` dims the ring and shrinks the dot on alternate ticks while listening,
/// which is what makes the badge read as a live indicator.
pub fn render_icon(state: SessionState, pulse_on: bool) -> Vec<u8> {
    let mut canvas = Canvas::new(SIZE * SS, SIZE * SS);
    let s = SS as f32;
    let listening = state == SessionState::Listening;
    let accent = accent(state);
    let backdrop = if listening { BACKDROP_LIVE } else { BACKDROP };

    // 1. Dark disc.
    canvas.fill_where(backdrop, |x, y| {
        circle_sdf(x, y, 32.0 * s, 32.0 * s, 28.0 * s)
    });

    // 2. Coloured ring around it. Dimmed while the pulse is off.
    let ring_width = if listening { 6.0 } else { 4.0 } * s;
    let ring_rgb = if listening && !pulse_on {
        // 120/255 alpha over the backdrop, which is what `setAlpha(120)` looks like.
        let a = 120.0 / 255.0;
        [
            (accent[0] as f32 * a + backdrop[0] as f32 * (1.0 - a)) as u8,
            (accent[1] as f32 * a + backdrop[1] as f32 * (1.0 - a)) as u8,
            (accent[2] as f32 * a + backdrop[2] as f32 * (1.0 - a)) as u8,
        ]
    } else {
        accent
    };
    canvas.fill_where(ring_rgb, |x, y| {
        let d = circle_sdf(x, y, 32.0 * s, 32.0 * s, 25.0 * s);
        d + ring_width / 2.0
    });

    // 3. Microphone capsule: rounded rect from (24,15) to (40,37), corner radius 8.
    canvas.fill_where(accent, |x, y| {
        round_rect_sdf(x, y, 32.0 * s, 26.0 * s, 8.0 * s, 11.0 * s, 8.0 * s)
    });

    // 4. Cradle: the bottom half of an ellipse centred on the capsule.
    let stroke = 4.5 * s;
    canvas.fill_where(accent, |x, y| {
        cradle_sdf(x, y, 32.0 * s, 32.0 * s, 14.0 * s, 10.0 * s, stroke / 2.0)
    });

    // 5. Stand: vertical stem and base.
    canvas.fill_where(accent, |x, y| {
        let stem = segment_sdf(x, y, 32.0 * s, 42.0 * s, 32.0 * s, 49.0 * s, stroke / 2.0);
        let base = segment_sdf(x, y, 24.0 * s, 49.0 * s, 40.0 * s, 49.0 * s, stroke / 2.0);
        stem.max(base)
    });

    // 6. Corner status dot, only when there is something to report.
    if matches!(
        state,
        SessionState::Listening
            | SessionState::Transcribing
            | SessionState::LoadingModel
            | SessionState::Error
    ) {
        let (cx, cy) = (52.0 * s, 12.0 * s);
        let radius = if listening && pulse_on { 10.0 } else { 8.0 } * s;
        let dot_rgb = if listening && !pulse_on {
            // `lighter(135)` with alpha 155 over the backdrop.
            let a = 155.0 / 255.0;
            let lift = |c: u8, b: u8| -> u8 {
                let lightened = (c as f32 * 1.35).min(255.0);
                (lightened * a + b as f32 * (1.0 - a)) as u8
            };
            [
                lift(accent[0], backdrop[0]),
                lift(accent[1], backdrop[1]),
                lift(accent[2], backdrop[2]),
            ]
        } else {
            accent
        };
        // A dark rim separates the dot from the ring it overlaps.
        canvas.fill_where(BACKDROP, |x, y| circle_sdf(x, y, cx, cy, radius + 3.0 * s));
        canvas.fill_where(dot_rgb, |x, y| circle_sdf(x, y, cx, cy, radius));
    }

    canvas.downsample()
}

// ---------------------------------------------------------------------------
// Menu labels
// ---------------------------------------------------------------------------

/// "Start Dictation (Alt+Space)" / "Stop Dictation (Alt+Space)".
pub fn toggle_label(listening: bool, hint: &str) -> String {
    let verb = if listening { "Stop" } else { "Start" };
    if hint.is_empty() {
        format!("{verb} Dictation")
    } else {
        format!("{verb} Dictation ({hint})")
    }
}

/// "Hide Overlay (Alt+Shift+H)" / "Show Overlay (Alt+Shift+H)".
pub fn overlay_label(visible: bool, hint: &str) -> String {
    let verb = if visible { "Hide" } else { "Show" };
    if hint.is_empty() {
        format!("{verb} Overlay")
    } else {
        format!("{verb} Overlay ({hint})")
    }
}

/// "Status: Transcribing" — the disabled first row of the menu.
pub fn status_label(detail: &str, state: SessionState) -> String {
    let text = if detail.trim().is_empty() {
        match state {
            SessionState::Idle => "Idle",
            SessionState::LoadingModel => "Loading Model",
            SessionState::Listening => "Listening",
            SessionState::Transcribing => "Transcribing",
            SessionState::Error => "Error",
        }
        .to_string()
    } else {
        detail.trim().to_string()
    };
    format!("Status: {text}")
}

/// "Cohere Transcriber — Idle", the tooltip.
pub fn tooltip(detail: &str, state: SessionState) -> String {
    let status = status_label(detail, state);
    let status = status.strip_prefix("Status: ").unwrap_or(&status);
    format!("Cohere Transcriber — {status}")
}

// ---------------------------------------------------------------------------
// The tray thread
// ---------------------------------------------------------------------------

use tray_icon::menu::{MenuEvent, MenuItem, PredefinedMenuItem, Submenu};
use tray_icon::{Icon, TrayIcon};

/// Start the tray. Linux and Windows own a dedicated thread; AppKit allows a
/// status item on the main thread only, so macOS keeps the tray in a
/// thread-local and [`pump`] advances it from the overlay's frame loop.
pub fn spawn(
    commands: Receiver<TrayCommand>,
    events: Sender<TrayEvent>,
    on_error: impl Fn(String) + Send + 'static,
) -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        // AppKit and muda refuse a menu item off the main thread. The overlay
        // runs its frames on the main thread; a unit test does not. Skip the
        // tray instead of letting muda panic.
        if objc2::MainThreadMarker::new().is_none() {
            on_error("tray is only available on the main thread".to_string());
            return Ok(());
        }
        let state = TrayState::new(commands, events, &on_error);
        MAIN_TRAY.with(|cell| {
            *cell.borrow_mut() = state;
        });
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        std::thread::Builder::new()
            .name("tray".to_string())
            .spawn(move || run(commands, events, on_error))
            .map(|_| ())
    }
}

/// Advance the macOS status item. Linux and Windows run the tray on its own
/// thread, so this does nothing there.
pub fn pump() {
    #[cfg(target_os = "macos")]
    MAIN_TRAY.with(|cell| {
        if let Some(state) = cell.borrow_mut().as_mut() {
            state.step();
        }
    });
}

#[cfg(target_os = "macos")]
thread_local! {
    static MAIN_TRAY: std::cell::RefCell<Option<TrayState>> =
        const { std::cell::RefCell::new(None) };
}

/// Everything the menu needs to keep hold of so labels can change later.
struct MenuHandles {
    status: MenuItem,
    toggle: MenuItem,
    overlay: MenuItem,
    settings: MenuItem,
    permissions: MenuItem,
    quit: MenuItem,
}

/// Stable menu ids. Naming them makes a click map to one action with no guessing, and
/// lets the log report the id the platform actually delivered.
const STATUS_ID: &str = "status";
const TOGGLE_ID: &str = "toggle";
const OVERLAY_ID: &str = "overlay";
const SETTINGS_ID: &str = "settings";
const PERMISSIONS_ID: &str = "permissions";
const QUIT_ID: &str = "quit";

fn build_menu(handles: &MenuHandles) -> Submenu {
    let menu = Submenu::new("Cohere Transcriber", true);
    // The status row is a header, so it stays non-clickable.
    let _ = menu.append(&handles.status);
    let _ = menu.append(&PredefinedMenuItem::separator());
    let _ = menu.append(&handles.toggle);
    let _ = menu.append(&PredefinedMenuItem::separator());
    let _ = menu.append(&handles.overlay);
    let _ = menu.append(&handles.settings);
    let _ = menu.append(&handles.permissions);
    let _ = menu.append(&PredefinedMenuItem::separator());
    let _ = menu.append(&handles.quit);
    menu
}

/// Drain this thread's Win32 message queue.
///
/// `tray-icon` builds the tray on a hidden window owned by the calling thread, and
/// `muda` reports a menu click by posting `WM_COMMAND` to that window. Nothing
/// dispatches those messages unless this thread pumps, which is why the icon
/// appeared but no menu item ever reacted.
#[cfg(target_os = "windows")]
fn pump_windows_messages() {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, PeekMessageW, TranslateMessage, MSG, PM_REMOVE,
    };
    // SAFETY: `msg` is a zeroed, thread-local buffer. PeekMessageW writes into it
    // and only reads it while it holds a message. A null filter means "every window
    // owned by this thread", which is the tray's hidden window.
    unsafe {
        let mut msg: MSG = std::mem::zeroed();
        while PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

/// Take the icon down and leave the process, from the tray thread.
///
/// `process::exit` skips destructors, so the icon is hidden first; otherwise Windows
/// keeps showing a ghost icon until Explorer re-reads its cache.
fn quit_now(tray: &TrayIcon) -> ! {
    trace("menu: quit");
    let _ = tray.set_visible(false);
    std::process::exit(0)
}

/// Owns the icon, the menu, and everything the menu shows. One `step` is one
/// pass of the loop: drain commands and clicks, repaint what changed, pump the
/// platform.
struct TrayState {
    tray: TrayIcon,
    handles: MenuHandles,
    commands: Receiver<TrayCommand>,
    events: Sender<TrayEvent>,
    menu_events: &'static tray_icon::menu::MenuEventReceiver,
    state: SessionState,
    detail: String,
    overlay_visible: bool,
    toggle_hint: String,
    overlay_hint: String,
    pulse_on: bool,
    last_pulse: std::time::Instant,
    /// Every value already pushed to the platform. A quiet tick must touch nothing.
    drawn: Option<(SessionState, bool, String, String, String, String)>,
}

impl TrayState {
    fn new(
        commands: Receiver<TrayCommand>,
        events: Sender<TrayEvent>,
        on_error: &impl Fn(String),
    ) -> Option<Self> {
        let handles = MenuHandles {
            status: MenuItem::with_id(STATUS_ID, "Status: Idle", false, None),
            toggle: MenuItem::with_id(TOGGLE_ID, toggle_label(false, ""), true, None),
            overlay: MenuItem::with_id(OVERLAY_ID, overlay_label(true, ""), true, None),
            settings: MenuItem::with_id(SETTINGS_ID, "Settings && Text Overrides...", true, None),
            permissions: MenuItem::with_id(PERMISSIONS_ID, "Check Permissions...", true, None),
            quit: MenuItem::with_id(QUIT_ID, "Quit", true, None),
        };
        trace("tray: started, ids registered");

        let menu = build_menu(&handles);
        let icon = match Icon::from_rgba(render_icon(SessionState::Idle, true), SIZE, SIZE) {
            Ok(icon) => icon,
            Err(error) => {
                on_error(format!("could not build the tray icon: {error}"));
                return None;
            }
        };

        let tray = match TrayIcon::builder()
            .with_icon(icon)
            .with_tooltip(tooltip("", SessionState::Idle))
            .with_menu(Box::new(menu))
            .build()
        {
            Ok(tray) => tray,
            Err(error) => {
                on_error(format!("could not create the tray icon: {error}"));
                return None;
            }
        };

        Some(Self {
            tray,
            handles,
            commands,
            events,
            menu_events: MenuEvent::receiver(),
            state: SessionState::Idle,
            detail: String::new(),
            overlay_visible: true,
            toggle_hint: String::new(),
            overlay_hint: String::new(),
            pulse_on: true,
            last_pulse: std::time::Instant::now(),
            drawn: None,
        })
    }

    /// Returns false once shutdown was requested.
    fn step(&mut self) -> bool {
        let mut stop = false;
        while let Ok(command) = self.commands.try_recv() {
            match command {
                TrayCommand::Shutdown => stop = true,
                TrayCommand::State {
                    state: next,
                    detail: next_detail,
                } => {
                    self.state = next;
                    self.detail = next_detail;
                }
                TrayCommand::OverlayVisible(visible) => self.overlay_visible = visible,
                TrayCommand::Shortcuts {
                    enabled,
                    toggle,
                    overlay,
                } => {
                    self.toggle_hint = if enabled { toggle } else { String::new() };
                    self.overlay_hint = if enabled { overlay } else { String::new() };
                }
            }
        }
        if stop {
            return false;
        }

        // Menu clicks.
        while let Ok(event) = self.menu_events.try_recv() {
            // `MenuId` wraps a string on Linux and a number on Windows; the log and the
            // match both want text, so normalise once.
            let id = event.id.0.to_string();
            let picked = match id.as_str() {
                TOGGLE_ID => Some(TrayEvent::Toggle),
                OVERLAY_ID => Some(TrayEvent::ToggleOverlay),
                SETTINGS_ID => Some(TrayEvent::Settings),
                PERMISSIONS_ID => Some(TrayEvent::Permissions),
                // Quit runs here, never in the window: closing the app must not
                // depend on a window that may not be repainting.
                QUIT_ID => quit_now(&self.tray),
                // The status row is disabled, so it cannot be picked.
                _ => None,
            };
            trace(&format!("menu: clicked id={id:?} -> {picked:?}"));
            if let Some(picked) = picked {
                let _ = self.events.send(picked);
                // The window may be idle and not looking at its channel. Wake it so
                // the click acts now rather than at some later repaint.
                wake_ui();
                trace(&format!("app: woke the window for {picked:?}"));
            }
        }

        // Pulse while listening: one flip every 550 ms, as the Qt app does. The
        // repaint below is what notices that `pulse_on` moved.
        if self.state.is_listening() {
            if self.last_pulse.elapsed() >= std::time::Duration::from_millis(550) {
                self.pulse_on = !self.pulse_on;
                self.last_pulse = std::time::Instant::now();
            }
        } else {
            // Reset so the next listening session starts on the bright frame.
            self.pulse_on = true;
        }

        // Repaint the icon, the header, the tooltip and the two verbs, but only
        // when something actually changed. Every icon push is a Shell_NotifyIcon
        // round trip on Windows, and repeating it 33 times a second made Explorer
        // accumulate duplicate icons in the notification area.
        let wanted = (
            self.state,
            self.pulse_on,
            status_label(&self.detail, self.state),
            toggle_label(self.state.is_listening(), &self.toggle_hint),
            overlay_label(self.overlay_visible, &self.overlay_hint),
            tooltip(&self.detail, self.state),
        );
        if self.drawn.as_ref() != Some(&wanted) {
            let (_, _, status_text, toggle_text, overlay_text, tip) = &wanted;
            if let Ok(icon) = Icon::from_rgba(render_icon(self.state, self.pulse_on), SIZE, SIZE) {
                let _ = self.tray.set_icon(Some(icon));
            }
            self.handles.status.set_text(status_text);
            self.handles.toggle.set_text(toggle_text);
            self.handles.overlay.set_text(overlay_text);
            #[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
            let _ = self.tray.set_tooltip(Some(tip));
            #[cfg(any(target_os = "linux", target_os = "freebsd"))]
            let _ = tip;
            self.drawn = Some(wanted);
        }

        // GTK dispatches AppIndicator and menu clicks on Linux; Windows needs its
        // own pump, because the tray's menu is a Win32 menu on a hidden window owned
        // by this thread. macOS delivers both through the main run loop.
        #[cfg(any(target_os = "linux", target_os = "freebsd"))]
        while gtk::events_pending() {
            gtk::main_iteration_do(false);
        }
        #[cfg(target_os = "windows")]
        pump_windows_messages();
        true
    }

    /// Take the icon down before dropping it: a visible icon whose window is about
    /// to disappear is what Windows leaves behind as a ghost until Explorer re-reads
    /// its cache.
    fn shutdown(self) {
        let _ = self.tray.set_visible(false);
    }
}

#[cfg(not(target_os = "macos"))]
fn run(commands: Receiver<TrayCommand>, events: Sender<TrayEvent>, on_error: impl Fn(String)) {
    // GTK owns the AppIndicator, so it has to be initialised on this thread before
    // any tray call. Every later GTK touch stays on this thread too.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    if gtk::init().is_err() {
        on_error("could not start GTK for the tray (no display?)".to_string());
        return;
    }

    let Some(mut state) = TrayState::new(commands, events, &on_error) else {
        return;
    };
    while state.step() {
        std::thread::sleep(std::time::Duration::from_millis(30));
    }
    state.shutdown();
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icon_is_a_full_rgba_buffer() {
        let px = render_icon(SessionState::Idle, true);
        assert_eq!(px.len(), (SIZE * SIZE * 4) as usize);
    }

    #[test]
    fn icon_centre_is_opaque_and_the_corners_are_clear() {
        let px = render_icon(SessionState::Idle, true);
        let at = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * SIZE + x) * 4) as usize;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        // Centre of the disc, inside the microphone capsule.
        assert!(
            at(32, 26)[3] > 200,
            "the microphone body should be opaque, got {:?}",
            at(32, 26)
        );
        // The four corners are outside the disc.
        for (x, y) in [(0, 0), (63, 0), (0, 63), (63, 63)] {
            assert_eq!(at(x, y)[3], 0, "corner ({x},{y}) should be transparent");
        }
    }

    #[test]
    fn listening_paints_the_ring_green() {
        let px = render_icon(SessionState::Listening, true);
        // A point on the ring, just inside the disc edge: 32 - 25 = 7 on the x axis.
        let i = ((32 * SIZE + 7) * 4) as usize;
        let (r, g, b) = (px[i], px[i + 1], px[i + 2]);
        assert!(
            g > r && g > b,
            "the listening ring should be green, got ({r},{g},{b})"
        );
    }

    #[test]
    fn error_paints_the_ring_red() {
        let px = render_icon(SessionState::Error, true);
        let i = ((32 * SIZE + 7) * 4) as usize;
        let (r, g, b) = (px[i], px[i + 1], px[i + 2]);
        assert!(
            r > g && r > b,
            "the error ring should be red, got ({r},{g},{b})"
        );
    }

    #[test]
    fn the_pulse_changes_the_icon_while_listening() {
        let on = render_icon(SessionState::Listening, true);
        let off = render_icon(SessionState::Listening, false);
        assert_ne!(on, off, "the pulse must be visible frame to frame");
    }

    #[test]
    fn a_pulse_is_not_drawn_when_idle() {
        // Nothing blinks unless the microphone is live, so the two idle frames
        // must be identical.
        let on = render_icon(SessionState::Idle, true);
        let off = render_icon(SessionState::Idle, false);
        assert_eq!(on, off);
    }

    #[test]
    fn idle_draws_no_corner_dot() {
        // (52,12) sits on the rim of the disc, so it is not fully transparent even
        // when nothing is drawn. The dot is the only thing that makes it *bright*.
        let px = render_icon(SessionState::Idle, true);
        let i = ((12 * SIZE + 52) * 4) as usize;
        let brightness: u32 = px[i..i + 3].iter().map(|c| *c as u32).sum();
        assert!(
            brightness < 120,
            "idle should leave that corner dark, got {brightness} (rgba {:?})",
            &px[i..i + 4]
        );
    }

    #[test]
    fn transcribing_draws_the_corner_dot() {
        let idle = render_icon(SessionState::Idle, true);
        let working = render_icon(SessionState::Transcribing, true);
        let at = |px: &[u8]| -> (u32, u8) {
            let i = ((12 * SIZE + 52) * 4) as usize;
            (px[i..i + 3].iter().map(|c| *c as u32).sum(), px[i + 3])
        };
        let (idle_brightness, _) = at(&idle);
        let (working_brightness, working_alpha) = at(&working);
        assert!(
            working_brightness > idle_brightness + 100,
            "the status dot should light that corner: idle {idle_brightness}, \
             transcribing {working_brightness}"
        );
        assert!(working_alpha > 200, "the dot core should be opaque");
    }

    #[test]
    fn labels_name_the_shortcut_only_when_one_is_set() {
        assert_eq!(
            toggle_label(false, "Alt+Space"),
            "Start Dictation (Alt+Space)"
        );
        assert_eq!(
            toggle_label(true, "Alt+Space"),
            "Stop Dictation (Alt+Space)"
        );
        assert_eq!(toggle_label(false, ""), "Start Dictation");
        assert_eq!(
            overlay_label(true, "Alt+Shift+H"),
            "Hide Overlay (Alt+Shift+H)"
        );
        assert_eq!(overlay_label(false, ""), "Show Overlay");
    }

    #[test]
    fn status_falls_back_to_the_state_name() {
        assert_eq!(status_label("", SessionState::Idle), "Status: Idle");
        assert_eq!(
            status_label("", SessionState::LoadingModel),
            "Status: Loading Model"
        );
        assert_eq!(
            status_label("Transcribing...", SessionState::Transcribing),
            "Status: Transcribing..."
        );
    }

    #[test]
    fn tooltip_reuses_the_status_text() {
        assert_eq!(
            tooltip("", SessionState::Listening),
            "Cohere Transcriber — Listening"
        );
    }
}

#[cfg(all(test, target_os = "windows"))]
mod windows_tests {
    use super::pump_windows_messages;
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        PeekMessageW, PostThreadMessageW, MSG, PM_NOREMOVE, WM_APP,
    };

    /// The tray's menu is a Win32 menu, so a click arrives as a posted message. A
    /// thread that never pumps never sees one, and the failure is silent: the icon
    /// still appears and simply ignores every click. Pin the pump.
    #[test]
    fn the_pump_drains_a_posted_message() {
        // The first call creates this thread's message queue, which
        // PostThreadMessageW requires to exist.
        pump_windows_messages();

        // SAFETY: no window handles are involved. This only touches this thread's
        // own queue, and `msg` is a zeroed local buffer.
        unsafe {
            let thread = GetCurrentThreadId();
            assert_ne!(
                PostThreadMessageW(thread, WM_APP + 1, 0, 0),
                0,
                "PostThreadMessageW should queue a message"
            );

            let mut msg: MSG = std::mem::zeroed();
            assert_ne!(
                PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_NOREMOVE),
                0,
                "the posted message should be waiting"
            );

            pump_windows_messages();

            assert_eq!(
                PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_NOREMOVE),
                0,
                "the pump must drain the whole queue"
            );
        }
    }
}
