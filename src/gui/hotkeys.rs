//! Global keyboard shortcuts, ported from `hotkeys.py`.
//!
//! The shortcuts are handled in-process rather than by the OS. That is a
//! deliberate departure from the usual "let the desktop own the hotkey" advice:
//! the Python app rebinds them from the settings dialog without a restart helper,
//! and parity needs the same behaviour.
//!
//! Shortcut strings are the portable form the settings file already stores:
//! `Alt+Space`, `Ctrl+Shift+D`, `<ctrl>+<alt>+space`. Both spellings parse, so a
//! file written by the Python app loads here.

use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager};
use std::collections::HashMap;

/// A parsed shortcut: modifiers plus one key.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Shortcut {
    pub modifiers: Modifiers,
    pub code: Code,
}

/// Parse the portable shortcut form.
///
/// Accepts `ctrl`/`control`, `alt`/`option`, `shift`, `super`/`meta`/`cmd`/`win`,
/// in any order and either case. The key itself is the last token. Returns `None`
/// for anything unparseable, so a bad string disables one shortcut instead of
/// taking the app down.
pub fn parse(spec: &str) -> Option<Shortcut> {
    // Both spellings appear in the wild: `Alt+Space` from the Rust defaults and
    // `<ctrl>+<alt>+space` from the Python app. Strip every angle bracket.
    let cleaned = spec.trim().replace(['<', '>'], "");
    if cleaned.is_empty() {
        return None;
    }

    let mut modifiers = Modifiers::empty();
    let mut code = None;

    for token in cleaned.split('+') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        match token.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => modifiers |= Modifiers::CONTROL,
            "alt" | "option" | "opt" => modifiers |= Modifiers::ALT,
            "shift" => modifiers |= Modifiers::SHIFT,
            "super" | "meta" | "cmd" | "command" | "win" | "windows" => {
                modifiers |= Modifiers::META
            }
            other => {
                code = key_code(other);
                code?;
            }
        }
    }

    Some(Shortcut {
        modifiers,
        code: code?,
    })
}

/// Map one key name to a `Code`.
fn key_code(name: &str) -> Option<Code> {
    let lowered = name.to_ascii_lowercase();

    if let Some(letter) = [
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    ]
    .iter()
    .position(|candidate| *candidate == lowered)
    {
        const LETTERS: [Code; 13] = [
            Code::KeyA,
            Code::KeyB,
            Code::KeyC,
            Code::KeyD,
            Code::KeyE,
            Code::KeyF,
            Code::KeyG,
            Code::KeyH,
            Code::KeyI,
            Code::KeyJ,
            Code::KeyK,
            Code::KeyL,
            Code::KeyM,
        ];
        return Some(LETTERS[letter]);
    }
    if let Some(letter) = [
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
    ]
    .iter()
    .position(|candidate| *candidate == lowered)
    {
        const LETTERS: [Code; 13] = [
            Code::KeyN,
            Code::KeyO,
            Code::KeyP,
            Code::KeyQ,
            Code::KeyR,
            Code::KeyS,
            Code::KeyT,
            Code::KeyU,
            Code::KeyV,
            Code::KeyW,
            Code::KeyX,
            Code::KeyY,
            Code::KeyZ,
        ];
        return Some(LETTERS[letter]);
    }
    if let Some(digit) = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
        .iter()
        .position(|candidate| *candidate == lowered)
    {
        const DIGITS: [Code; 10] = [
            Code::Digit0,
            Code::Digit1,
            Code::Digit2,
            Code::Digit3,
            Code::Digit4,
            Code::Digit5,
            Code::Digit6,
            Code::Digit7,
            Code::Digit8,
            Code::Digit9,
        ];
        return Some(DIGITS[digit]);
    }

    Some(match lowered.as_str() {
        "space" => Code::Space,
        "escape" | "esc" => Code::Escape,
        "return" | "enter" => Code::Enter,
        "tab" => Code::Tab,
        "backspace" => Code::Backspace,
        "delete" | "del" => Code::Delete,
        "home" => Code::Home,
        "end" => Code::End,
        "pageup" | "pgup" => Code::PageUp,
        "pagedown" | "pgdn" => Code::PageDown,
        "up" | "arrowup" => Code::ArrowUp,
        "down" | "arrowdown" => Code::ArrowDown,
        "left" | "arrowleft" => Code::ArrowLeft,
        "right" | "arrowright" => Code::ArrowRight,
        "`" | "backquote" => Code::Backquote,
        "-" | "minus" => Code::Minus,
        "=" | "equal" => Code::Equal,
        "," | "comma" => Code::Comma,
        "." | "period" => Code::Period,
        "/" | "slash" => Code::Slash,
        ";" | "semicolon" => Code::Semicolon,
        "'" | "quote" => Code::Quote,
        "[" | "bracketleft" => Code::BracketLeft,
        "]" | "bracketright" => Code::BracketRight,
        "\\" | "backslash" => Code::Backslash,
        "f1" => Code::F1,
        "f2" => Code::F2,
        "f3" => Code::F3,
        "f4" => Code::F4,
        "f5" => Code::F5,
        "f6" => Code::F6,
        "f7" => Code::F7,
        "f8" => Code::F8,
        "f9" => Code::F9,
        "f10" => Code::F10,
        "f11" => Code::F11,
        "f12" => Code::F12,
        _ => return None,
    })
}

/// What a shortcut asks the app to do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    Toggle,
    Cancel,
    Overlay,
}

/// Owns the registrations and maps a fired hotkey id back to an action.
pub struct Hotkeys {
    /// Held only to keep the registrations alive; dropping it unregisters everything.
    _manager: Option<GlobalHotKeyManager>,
    actions: HashMap<u32, Action>,
}

impl Hotkeys {
    /// Register whatever the settings ask for. Registration failures are collected
    /// and returned so the caller can report them, but never stop the app: a
    /// shortcut held by another program must not break dictation.
    pub fn new(settings: &cohere_transcriber_rs::config::Settings) -> (Hotkeys, Vec<String>) {
        let mut problems = Vec::new();
        let mut actions = HashMap::new();

        if !settings.hotkeys_enabled {
            return (
                Hotkeys {
                    _manager: None,
                    actions,
                },
                problems,
            );
        }

        let manager = match GlobalHotKeyManager::new() {
            Ok(manager) => manager,
            Err(error) => {
                problems.push(format!(
                    "could not start the global shortcut listener: {error}"
                ));
                return (
                    Hotkeys {
                        _manager: None,
                        actions,
                    },
                    problems,
                );
            }
        };

        for (spec, action) in [
            (&settings.shortcut_toggle, Action::Toggle),
            (&settings.shortcut_cancel, Action::Cancel),
            (&settings.shortcut_overlay, Action::Overlay),
        ] {
            if spec.trim().is_empty() {
                continue;
            }
            let Some(shortcut) = parse(spec) else {
                problems.push(format!("could not understand the shortcut \"{spec}\""));
                continue;
            };
            let hotkey = HotKey::new(Some(shortcut.modifiers), shortcut.code);
            let id = hotkey.id();
            match manager.register(hotkey) {
                Ok(()) => {
                    actions.insert(id, action);
                }
                Err(error) => {
                    problems.push(format!(
                        "could not register \"{spec}\": it may be taken by another program ({error})"
                    ));
                }
            }
        }

        (
            Hotkeys {
                _manager: Some(manager),
                actions,
            },
            problems,
        )
    }

    /// Drain fired shortcuts. Cheap: an empty channel each frame when idle.
    pub fn poll(&self) -> Vec<Action> {
        let mut fired = Vec::new();
        while let Ok(event) = GlobalHotKeyEvent::receiver().try_recv() {
            if event.state == global_hotkey::HotKeyState::Pressed {
                if let Some(action) = self.actions.get(&event.id()) {
                    fired.push(*action);
                }
            }
        }
        fired
    }
}

/// An empty registration set. Assign this before building a new set, because the
/// new manager cannot claim a combination the old one still holds.
pub fn none() -> Hotkeys {
    Hotkeys {
        _manager: None,
        actions: HashMap::new(),
    }
}

/// The portable form for a key press that the settings window captured.
///
/// Returns `None` for a modifier pressed on its own and for keys the parser does
/// not know, so a capture never writes a shortcut the app cannot read back.
pub fn portable(modifiers: egui::Modifiers, key: egui::Key) -> Option<String> {
    if key == egui::Key::Escape && !modifiers.any() {
        return None;
    }
    let name = key_name(key)?;
    let mut parts: Vec<&str> = Vec::new();
    if modifiers.ctrl {
        parts.push("Ctrl");
    }
    if modifiers.alt {
        parts.push("Alt");
    }
    if modifiers.shift {
        parts.push("Shift");
    }
    // Only the macOS Command key is a real meta key here. On Windows egui reports
    // Command for Ctrl, and Ctrl is already handled above.
    if modifiers.mac_cmd {
        parts.push("Super");
    }
    let mut out = parts.join("+");
    if !out.is_empty() {
        out.push('+');
    }
    out.push_str(name);
    Some(out)
}

/// The name [`parse`] expects for one egui key.
fn key_name(key: egui::Key) -> Option<&'static str> {
    Some(match key {
        egui::Key::A => "A",
        egui::Key::B => "B",
        egui::Key::C => "C",
        egui::Key::D => "D",
        egui::Key::E => "E",
        egui::Key::F => "F",
        egui::Key::G => "G",
        egui::Key::H => "H",
        egui::Key::I => "I",
        egui::Key::J => "J",
        egui::Key::K => "K",
        egui::Key::L => "L",
        egui::Key::M => "M",
        egui::Key::N => "N",
        egui::Key::O => "O",
        egui::Key::P => "P",
        egui::Key::Q => "Q",
        egui::Key::R => "R",
        egui::Key::S => "S",
        egui::Key::T => "T",
        egui::Key::U => "U",
        egui::Key::V => "V",
        egui::Key::W => "W",
        egui::Key::X => "X",
        egui::Key::Y => "Y",
        egui::Key::Z => "Z",
        egui::Key::Num0 => "0",
        egui::Key::Num1 => "1",
        egui::Key::Num2 => "2",
        egui::Key::Num3 => "3",
        egui::Key::Num4 => "4",
        egui::Key::Num5 => "5",
        egui::Key::Num6 => "6",
        egui::Key::Num7 => "7",
        egui::Key::Num8 => "8",
        egui::Key::Num9 => "9",
        egui::Key::Space => "Space",
        egui::Key::Escape => "Escape",
        egui::Key::Enter => "Enter",
        egui::Key::Tab => "Tab",
        egui::Key::Backspace => "Backspace",
        egui::Key::Delete => "Delete",
        egui::Key::Home => "Home",
        egui::Key::End => "End",
        egui::Key::PageUp => "PageUp",
        egui::Key::PageDown => "PageDown",
        egui::Key::ArrowUp => "ArrowUp",
        egui::Key::ArrowDown => "ArrowDown",
        egui::Key::ArrowLeft => "ArrowLeft",
        egui::Key::ArrowRight => "ArrowRight",
        egui::Key::Backtick => "Backquote",
        egui::Key::Minus => "Minus",
        egui::Key::Equals => "Equal",
        egui::Key::Comma => "Comma",
        egui::Key::Period => "Period",
        egui::Key::Slash => "Slash",
        egui::Key::Semicolon => "Semicolon",
        egui::Key::Quote => "Quote",
        egui::Key::OpenBracket => "BracketLeft",
        egui::Key::CloseBracket => "BracketRight",
        egui::Key::Backslash => "Backslash",
        egui::Key::F1 => "F1",
        egui::Key::F2 => "F2",
        egui::Key::F3 => "F3",
        egui::Key::F4 => "F4",
        egui::Key::F5 => "F5",
        egui::Key::F6 => "F6",
        egui::Key::F7 => "F7",
        egui::Key::F8 => "F8",
        egui::Key::F9 => "F9",
        egui::Key::F10 => "F10",
        egui::Key::F11 => "F11",
        egui::Key::F12 => "F12",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_settings_defaults_all_parse() {
        for spec in ["Alt+Space", "Alt+Escape", "Alt+Shift+H"] {
            assert!(parse(spec).is_some(), "{spec} did not parse");
        }
    }

    #[test]
    fn the_python_spelling_parses_too() {
        let parsed = parse("<ctrl>+<alt>+space").expect("the Python default parses");
        assert!(parsed.modifiers.contains(Modifiers::CONTROL));
        assert!(parsed.modifiers.contains(Modifiers::ALT));
        assert_eq!(parsed.code, Code::Space);
    }

    #[test]
    fn modifiers_are_order_independent_and_case_insensitive() {
        let one = parse("Shift+CTRL+d").expect("parses");
        let two = parse("ctrl+shift+D").expect("parses");
        assert_eq!(one, two);
        assert_eq!(one.code, Code::KeyD);
    }

    #[test]
    fn digits_function_keys_and_named_keys_resolve() {
        assert_eq!(parse("Ctrl+1").map(|s| s.code), Some(Code::Digit1));
        assert_eq!(parse("Ctrl+F5").map(|s| s.code), Some(Code::F5));
        assert_eq!(parse("Ctrl+Enter").map(|s| s.code), Some(Code::Enter));
        assert_eq!(parse("Ctrl+Esc").map(|s| s.code), Some(Code::Escape));
    }

    #[test]
    fn nonsense_is_rejected_rather_than_guessed() {
        assert!(parse("").is_none());
        assert!(parse("Ctrl+").is_none());
        assert!(parse("Ctrl+Banana").is_none());
    }

    #[test]
    fn a_key_alone_is_a_valid_shortcut() {
        // No modifier is unusual but legal, and must not panic.
        assert_eq!(parse("space").map(|s| s.code), Some(Code::Space));
    }
}
