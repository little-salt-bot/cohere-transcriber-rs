//! Cohere Transcribe for the desktop, in Rust.
//!
//! This crate is the Rust rebuild of the PySide6 app in `cohere-transcriber`. The
//! split follows the app: `config` holds the settings struct with the same field
//! names, `replace` mirrors `replacements.py`, `prompt` builds the decoder prompt,
//! `vocab` turns ids into text, and `asr` runs the graphs.
//!
//! See PLAN.md for what is ported and what is still owed.

pub mod batch;
pub mod bundle;
pub mod config;
pub mod diag;
pub mod models;
pub mod postprocess;
pub mod prompt;
pub mod replace;
pub mod vocab;
pub mod wav;

#[cfg(feature = "onnx")]
pub mod asr;

#[cfg(feature = "audio")]
pub mod audio;

// The permission check opens the default microphone and reads a block, so it needs
// the same audio stack as capture. Without it there is nothing to probe.
#[cfg(feature = "audio")]
pub mod permissions;

#[cfg(feature = "audio")]
pub mod session;

#[cfg(feature = "inject")]
pub mod inject;

pub mod ipc;

#[cfg(feature = "tray")]
pub mod tray;

// macOS link fix. The prebuilt ONNX Runtime archive for macOS is compiled against a
// newer compiler-rt than the one the Rust toolchain links, so its CoreML objects
// reference `___isPlatformVersionAtLeast` (the Mach-O spelling of the C symbol
// `__isPlatformVersionAtLeast`) and the link fails with an undefined symbol.
//
// Returning 0 reports every version-gated CoreML API as unavailable. That is the
// correct answer here: this crate links the CPU provider and never registers the
// CoreML execution provider, so no CoreML code path should ever run.
//
// `#[no_mangle]` keeps the symbol out of Rust's mangling and the Mach-O leading
// underscore yields the exact `___isPlatformVersionAtLeast` the archive wants.
#[cfg(target_os = "macos")]
#[no_mangle]
pub extern "C" fn __isPlatformVersionAtLeast(
    _platform: u32,
    _major: u32,
    _minor: u32,
    _subminor: u32,
) -> i32 {
    0
}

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

    /// Same stub for the in-memory entry point microphone capture uses.
    pub fn transcribe_samples(
        _audio: &[f32],
        _settings: &crate::config::Settings,
    ) -> Result<String> {
        bail!(
            "this build has no ONNX inference; rebuild with default features. \
             What is owed is listed in PLAN.md"
        )
    }
}
