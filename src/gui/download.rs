//! Model download shared by both windows.
//!
//! A first launch has no graphs on disk. Fetching them on the first Stop means
//! minutes of an unexplained "Transcribing..." with no way to tell a slow machine
//! from a hung one, so the download starts as soon as a window opens.
//!
//! `models::ensure_with` reports on the calling thread, so this module owns that
//! thread and turns its steps into events an `update` can read without blocking.

use cohere_transcriber_rs::models;
use std::sync::mpsc::{channel, Receiver, TryRecvError};

pub enum Event {
    Step(models::Progress),
    Done,
    Failed(String),
}

/// What a window needs to know about the download.
pub struct Watcher {
    events: Receiver<Event>,
    /// Short progress line for a status bar. `None` once the graphs are in place.
    pub line: Option<String>,
    /// The same step in full, for hover text.
    pub detail: Option<String>,
    /// Why the download failed. Dictation still starts, so this reports rather
    /// than blocks: the next transcription retries and shows the same error.
    pub error: Option<String>,
    finished: bool,
}

impl Watcher {
    /// Start fetching whatever is missing. Returns immediately; nothing is blocking.
    pub fn start() -> Self {
        let (sender, events) = channel();
        // A failed spawn is not fatal: `Engine::load` calls `ensure` itself, so the
        // first transcription still works, only without a progress line.
        let _ = std::thread::Builder::new()
            .name("model-download".to_string())
            .spawn(move || {
                let dir = models::model_dir();
                let outcome = models::ensure_with(&dir, |step| {
                    let _ = sender.send(Event::Step(step));
                });
                let event = match outcome {
                    Ok(()) => Event::Done,
                    Err(error) => {
                        let message = format!("{error:#}");
                        eprintln!("model download failed: {message}");
                        Event::Failed(message)
                    }
                };
                let _ = sender.send(event);
            });
        Self {
            events,
            // Nothing to report until the manifest says something is missing, so a
            // complete install never changes the status line.
            line: None,
            detail: None,
            error: None,
            finished: false,
        }
    }

    /// Fold everything the thread reported since the last frame.
    pub fn poll(&mut self) {
        loop {
            match self.events.try_recv() {
                Ok(Event::Step(step)) => {
                    self.line = Some(step.short());
                    self.detail = Some(step.line());
                }
                Ok(Event::Done) => {
                    self.line = None;
                    self.detail = None;
                    self.finished = true;
                }
                Ok(Event::Failed(message)) => {
                    self.line = None;
                    self.detail = None;
                    self.error = Some(message);
                    self.finished = true;
                }
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }
    }

    /// True from `start` until the graphs are in place or the download gave up.
    ///
    /// Dictation waits for this: a second `ensure` would race this one for the same
    /// `.part` file.
    pub fn busy(&self) -> bool {
        !self.finished
    }
}

/// One line for a window that must not download: a second process fetching the
/// same graphs would race the overlay for the same `.part` file.
///
/// Reads the manifest only. No network.
pub fn missing_notice() -> Option<String> {
    let dir = models::model_dir();
    let manifest = models::manifest().ok()?;
    let missing: u64 = manifest
        .graphs
        .iter()
        .filter(|graph| !models::graph_path(&dir, &graph.name).is_file())
        .map(|graph| graph.size)
        .sum();
    (missing > 0).then(|| {
        format!(
            "{:.0} MB of models still to download; launch the app to fetch them",
            missing as f64 / 1e6
        )
    })
}
