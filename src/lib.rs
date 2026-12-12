//! Cohere Transcribe for the desktop, in Rust.
//!
//! This crate is the Rust rebuild of the PySide6 app in `cohere-transcriber`. The
//! split follows the app: `config` holds the settings struct with the same field
//! names, `replace` mirrors `replacements.py`, `prompt` builds the decoder prompt,
//! `vocab` turns ids into text, and `asr` runs the graphs.
//!
//! See PLAN.md for what is ported and what is still owed.

pub mod config;
pub mod prompt;
pub mod replace;
pub mod vocab;
pub mod wav;

#[cfg(feature = "onnx")]
pub mod asr;

#[cfg(not(feature = "onnx"))]
pub mod asr {
    //! Stub when the crate is built without ONNX Runtime.

    use anyhow::{bail, Result};
    use std::path::Path;

    /// Never returns text. A silent stub would look like a working transcription.
    pub fn transcribe_file(_wav: &Path, _settings: &crate::config::Settings) -> Result<String> {
        bail!(
            "this build has no ONNX inference; rebuild with default features. \
             What is owed is listed in PLAN.md"
        )
    }
}
