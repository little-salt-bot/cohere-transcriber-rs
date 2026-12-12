//! Settings, mirroring `src/transcriber/config.py` field for field.
//!
//! Field names and defaults are identical on purpose: a settings.json written by
//! the Python app loads here unchanged, and a file written here loads there. The
//! GUI edits this struct; the CLI reads it. There is no second source of truth.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const APP_NAME: &str = "cohere-transcriber";
pub const DEFAULT_MODEL_ID: &str = "CohereLabs/cohere-transcribe-2.0-nano";
pub const MAX_RULES: usize = 2000;
pub const MAX_PATTERN_LENGTH: usize = 256;

/// Languages the decoder prompt can name, in the desktop app's order. `auto`
/// resolves to `<|unklang|>` and lets the model detect from the audio.
pub const SUPPORTED_LANGUAGES: &[(&str, &str)] = &[
    ("en", "English"),
    ("auto", "Auto-detect (best for clips >= 4s)"),
    ("ar", "Arabic"),
    ("de", "German"),
    ("el", "Greek"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("vi", "Vietnamese"),
    ("zh", "Chinese (Mandarin)"),
];

pub const TRANSCRIPT_CLEAN: &str = "clean";
pub const TRANSCRIPT_VERBATIM: &str = "verbatim";

/// One real-time text replacement override.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplacementRule {
    pub source: String,
    #[serde(default)]
    pub replacement: String,
    #[serde(default = "yes")]
    pub enabled: bool,
    #[serde(default)]
    pub case_sensitive: bool,
    #[serde(default = "yes")]
    pub whole_word: bool,
    #[serde(default)]
    pub is_regex: bool,
}

fn yes() -> bool {
    true
}

impl ReplacementRule {
    /// A literal rule, the common case.
    pub fn literal(source: &str, replacement: &str) -> Self {
        Self {
            source: source.to_string(),
            replacement: replacement.to_string(),
            enabled: true,
            case_sensitive: false,
            whole_word: true,
            is_regex: false,
        }
    }
}

/// The optional chat-model cleanup pass. Off by default, exactly like the desktop app.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostProcessConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "local_preset")]
    pub preset: String,
    #[serde(default = "openai_style")]
    pub style: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub model: String,
    /// Plain text in a 0600 file. `api_key_env`, when set and non-empty, wins.
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub api_key_env: String,
    #[serde(default = "eight")]
    pub timeout_s: f64,
    #[serde(default = "five_twelve")]
    pub max_output_tokens: u32,
    #[serde(default = "yes")]
    pub include_rules_as_glossary: bool,
    #[serde(default)]
    pub system_prompt: String,
}

fn local_preset() -> String {
    "local".to_string()
}
fn openai_style() -> String {
    "openai".to_string()
}
fn eight() -> f64 {
    8.0
}
fn five_twelve() -> u32 {
    512
}

impl Default for PostProcessConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            preset: local_preset(),
            style: openai_style(),
            base_url: String::new(),
            model: String::new(),
            api_key: String::new(),
            api_key_env: String::new(),
            timeout_s: 8.0,
            max_output_tokens: 512,
            include_rules_as_glossary: true,
            system_prompt: String::new(),
        }
    }
}

/// The whole settings file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    // Model and inference
    #[serde(default = "default_model_id")]
    pub model_id: String,
    #[serde(default = "en")]
    pub language: String,
    #[serde(default = "clean")]
    pub transcript_mode: String,
    #[serde(default = "auto_device")]
    pub device: String,

    // Overlay hotkeys
    #[serde(default = "yes")]
    pub hotkeys_enabled: bool,
    #[serde(default = "toggle_shortcut")]
    pub shortcut_toggle: String,
    #[serde(default = "cancel_shortcut")]
    pub shortcut_cancel: String,
    #[serde(default = "overlay_shortcut")]
    pub shortcut_overlay: String,

    // Audio input
    #[serde(default)]
    pub microphone_name: String,

    // Text injection
    #[serde(default = "auto_injection")]
    pub injection_method: String,
    #[serde(default = "yes")]
    pub append_trailing_space: bool,

    // Overlay geometry
    #[serde(default)]
    pub overlay_x: Option<i32>,
    #[serde(default)]
    pub overlay_y: Option<i32>,
    #[serde(default = "default_opacity")]
    pub overlay_opacity: f64,
    #[serde(default = "default_text_timeout")]
    pub overlay_text_timeout_s: f64,
    #[serde(default)]
    pub hide_overlay_when_idle: bool,
    #[serde(default)]
    pub mic_prompt_dismissed: bool,

    // Local control channel
    #[serde(default)]
    pub ipc_port: u16,

    #[serde(default)]
    pub postprocess: PostProcessConfig,

    #[serde(default = "default_rules")]
    pub replacements: Vec<ReplacementRule>,
}

fn default_model_id() -> String {
    DEFAULT_MODEL_ID.to_string()
}
fn en() -> String {
    "en".to_string()
}
fn clean() -> String {
    TRANSCRIPT_CLEAN.to_string()
}
fn auto_device() -> String {
    "auto".to_string()
}
fn toggle_shortcut() -> String {
    "Alt+Space".to_string()
}
fn cancel_shortcut() -> String {
    "Alt+Escape".to_string()
}
fn overlay_shortcut() -> String {
    "Alt+Shift+H".to_string()
}
fn auto_injection() -> String {
    "auto".to_string()
}
fn default_opacity() -> f64 {
    0.94
}
fn default_text_timeout() -> f64 {
    8.0
}

/// The starter overrides the desktop app ships.
pub fn default_replacement_rules() -> Vec<ReplacementRule> {
    vec![
        ReplacementRule::literal("new line", "\n"),
        ReplacementRule::literal("new paragraph", "\n\n"),
        ReplacementRule::literal("cohere transcribe", "Cohere Transcribe"),
    ]
}
fn default_rules() -> Vec<ReplacementRule> {
    default_replacement_rules()
}

impl Default for Settings {
    fn default() -> Self {
        serde_json::from_str("{}").expect("empty object fills every serde default")
    }
}

impl Settings {
    /// Clamp every field to a value the engine accepts.
    ///
    /// Mirrors `AppSettings.validate()`: an out-of-range value from a stale or
    /// hand-edited file becomes the default instead of crashing inference.
    pub fn validated(&self) -> Settings {
        let mut out = self.clone();
        if !SUPPORTED_LANGUAGES
            .iter()
            .any(|(code, _)| *code == out.language)
        {
            out.language = en();
        }
        if out.transcript_mode != TRANSCRIPT_VERBATIM {
            out.transcript_mode = clean();
        }
        if !matches!(out.device.as_str(), "auto" | "cuda" | "mps" | "cpu") {
            out.device = auto_device();
        }
        if !matches!(
            out.injection_method.as_str(),
            "auto" | "paste" | "keystrokes"
        ) {
            out.injection_method = auto_injection();
        }
        out.overlay_opacity = out.overlay_opacity.clamp(0.4, 1.0);
        if !out.overlay_text_timeout_s.is_finite() {
            out.overlay_text_timeout_s = default_text_timeout();
        }
        out.overlay_text_timeout_s = out.overlay_text_timeout_s.clamp(0.0, 600.0);
        out.replacements.retain(|rule| !rule.source.is_empty());
        out.replacements.truncate(MAX_RULES);
        out
    }

    /// Load from a file, or defaults when it does not exist yet.
    pub fn load(path: &Path) -> Result<Settings> {
        if !path.exists() {
            return Ok(Settings::default());
        }
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let parsed: Settings =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        Ok(parsed.validated())
    }

    /// Write the file 0600, because it can hold a postprocess api_key.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(&self.validated())?;
        std::fs::write(path, text)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }
}

/// Where settings.json lives, matching platformdirs' `user_config_dir`.
pub fn config_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(APP_NAME)
}

pub fn settings_path() -> PathBuf {
    config_dir().join("settings.json")
}

/// Runtime files: pid, token, session state. `XDG_RUNTIME_DIR` on Linux.
pub fn runtime_dir() -> PathBuf {
    #[cfg(target_os = "linux")]
    {
        if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") {
            return PathBuf::from(dir).join(APP_NAME);
        }
    }
    config_dir()
}
