//! Text injection into whichever window has focus, ported from `injector.py`.
//!
//! Two mechanisms, same as the Python app:
//!
//! - **keystrokes**: `enigo` types the characters. Fast, but some terminals drop
//!   unicode and some apps treat synthetic keys oddly.
//! - **paste**: put the text on the clipboard, send Ctrl+V (Cmd+V on macOS), then
//!   put the old clipboard back after the target app has read it.
//!
//! `auto` picks between them the way `_choose_method` does: paste when the text is
//! long, non-ASCII, or multi-line, because typing that by hand is slow and lossy.

use anyhow::{Context, Result};
use enigo::{Direction, Enigo, Key, Keyboard, Settings as EnigoSettings};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// How long the target app gets to read the clipboard before it is restored.
const CLIPBOARD_RESTORE_DELAY: Duration = Duration::from_millis(250);

/// Length above which `auto` prefers paste over typing. Not used on macOS, where
/// typing is much cheaper.
#[cfg(not(target_os = "macos"))]
const PASTE_OVER_LENGTH: usize = 24;

/// macOS types much faster than the other platforms through Quartz, so `auto`
/// keeps typing for longer before it reaches for the clipboard.
#[cfg(target_os = "macos")]
const MACOS_PASTE_OVER_LENGTH: usize = 160;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    Paste,
    Keystrokes,
}

/// Which mechanism to use, given the configured setting and the text.
///
/// Pure so it can be tested without a display or a keyboard.
pub fn choose_method(configured: &str, text: &str) -> Method {
    match configured {
        "paste" => return Method::Paste,
        "keystrokes" => return Method::Keystrokes,
        _ => {}
    }
    auto_method(text)
}

/// macOS types arbitrary unicode cheaply through Quartz, so it only reaches for
/// the clipboard on a long burst.
#[cfg(target_os = "macos")]
fn auto_method(text: &str) -> Method {
    if text.chars().count() > MACOS_PASTE_OVER_LENGTH {
        Method::Paste
    } else {
        Method::Keystrokes
    }
}

/// Elsewhere typing is slower and lossier, so longer, multi-line or non-ASCII
/// text goes through the clipboard.
#[cfg(not(target_os = "macos"))]
fn auto_method(text: &str) -> Method {
    if text.contains('\n') || !text.is_ascii() || text.chars().count() > PASTE_OVER_LENGTH {
        Method::Paste
    } else {
        Method::Keystrokes
    }
}

pub struct TextInjector {
    /// One of `auto`, `paste`, `keystrokes`, from `injection_method`.
    method: String,
    /// Bumped on every paste so an older restore thread cannot clobber a newer
    /// clipboard write.
    generation: Arc<AtomicU64>,
}

impl Default for TextInjector {
    fn default() -> Self {
        Self::new("auto")
    }
}

impl TextInjector {
    pub fn new(method: &str) -> Self {
        Self {
            method: method.to_string(),
            generation: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn set_method(&mut self, method: &str) {
        self.method = method.to_string();
    }

    /// Type `text` into the focused window.
    pub fn inject(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        match choose_method(&self.method, text) {
            Method::Paste => self.paste(text),
            Method::Keystrokes => self.type_text(text),
        }
    }

    fn type_text(&mut self, text: &str) -> Result<()> {
        let mut enigo = new_enigo()?;
        // Newlines are sent as Return: many apps ignore a literal line feed.
        for (index, line) in text.split('\n').enumerate() {
            if index > 0 {
                enigo
                    .key(Key::Return, Direction::Click)
                    .map_err(enigo_error)?;
            }
            if !line.is_empty() {
                enigo.text(line).map_err(enigo_error)?;
            }
        }
        Ok(())
    }

    fn paste(&mut self, text: &str) -> Result<()> {
        let mut clipboard =
            arboard::Clipboard::new().context("opening the clipboard to paste the transcript")?;
        // A clipboard we cannot read is not fatal: the paste still works, the old
        // contents are just not restorable.
        let previous = clipboard.get_text().ok();
        clipboard
            .set_text(text)
            .context("writing the transcript to the clipboard")?;
        drop(clipboard);

        // X11 hands selection ownership to this process, so give the paste request
        // a moment to be answered. Wayland and the other platforms need no wait.
        #[cfg(all(unix, not(target_os = "macos")))]
        if std::env::var_os("WAYLAND_DISPLAY").is_none() {
            std::thread::sleep(Duration::from_millis(10));
        }

        self.send_paste_shortcut()?;

        if let Some(previous) = previous {
            let this_generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
            let generation = Arc::clone(&self.generation);
            std::thread::Builder::new()
                .name("clipboard-restore".to_string())
                .spawn(move || {
                    std::thread::sleep(CLIPBOARD_RESTORE_DELAY);
                    if generation.load(Ordering::SeqCst) != this_generation {
                        return; // a newer paste owns the clipboard now
                    }
                    if let Ok(mut clipboard) = arboard::Clipboard::new() {
                        let _ = clipboard.set_text(previous);
                    }
                })
                .ok();
        }
        Ok(())
    }

    fn send_paste_shortcut(&self) -> Result<()> {
        let mut enigo = new_enigo()?;
        let modifier = if cfg!(target_os = "macos") {
            Key::Meta
        } else {
            Key::Control
        };
        // On macOS `Key::Unicode` asks the Text Input Source API for the
        // current layout, which must run on the main queue; enigo calls it
        // from this worker thread and the process dies with SIGTRAP. Keycode 9
        // is the V key on every ANSI and ISO layout, so no lookup is needed.
        let v = if cfg!(target_os = "macos") {
            Key::Other(9)
        } else {
            Key::Unicode('v')
        };
        enigo.key(modifier, Direction::Press).map_err(enigo_error)?;
        enigo.key(v, Direction::Click).map_err(enigo_error)?;
        enigo
            .key(modifier, Direction::Release)
            .map_err(enigo_error)?;
        Ok(())
    }
}

fn new_enigo() -> Result<Enigo> {
    // `Enigo::new` fails with its own error type, not `InputError`.
    Enigo::new(&EnigoSettings::default()).map_err(|error| {
        anyhow::anyhow!("could not open a keyboard connection on this desktop session: {error}")
    })
}

/// Turn a platform input error into something the user can act on.
fn enigo_error(error: enigo::InputError) -> anyhow::Error {
    #[cfg(target_os = "macos")]
    let hint = " On macOS this usually means Accessibility permission is not granted: \
                System Settings -> Privacy & Security -> Accessibility.";
    #[cfg(not(target_os = "macos"))]
    let hint = "";

    anyhow::anyhow!("could not type into the focused window: {error}.{hint}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_explicit_setting_wins() {
        assert_eq!(choose_method("paste", "short"), Method::Paste);
        assert_eq!(
            choose_method("keystrokes", "a much longer piece of text that would paste"),
            Method::Keystrokes
        );
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn auto_keeps_typing_short_ascii() {
        assert_eq!(choose_method("auto", "hello"), Method::Keystrokes);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn auto_pastes_multiline_unicode_or_long_text() {
        assert_eq!(choose_method("auto", "one\ntwo"), Method::Paste);
        assert_eq!(choose_method("auto", "Grüße"), Method::Paste);
        assert_eq!(
            choose_method("auto", "this sentence is longer than the threshold"),
            Method::Paste
        );
    }

    #[test]
    fn an_unknown_setting_falls_through_to_auto() {
        // A hand-edited settings file must not stop dictation.
        assert_eq!(
            choose_method("pasteboard", "hi"),
            choose_method("auto", "hi")
        );
    }
}
