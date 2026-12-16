//! Dictation session controller, ported from `session.py`.
//!
//! One toggle starts capture, the next stops it and transcribes. The order matches
//! the Python app and it matters: the optional AI pass runs *before* the
//! replacement rules, so a rule always has the last word and the overlay's
//! override badges stay truthful.
//!
//! The GUI polls [`DictationSession::poll`] each frame. Nothing here touches a
//! window or a UI toolkit, so the state machine is testable on its own.

use crate::audio::{AudioEvent, Recorder, TARGET_SAMPLE_RATE};
use crate::config::Settings;
use crate::diag;
use crate::replace::Replacer;
use std::sync::mpsc::{channel, Receiver, Sender};

/// Shortest recording worth running the model on. Matches the Python guard.
const MIN_SPEECH_SECONDS: f32 = 0.15;

/// What the session is doing. Mirrors `SessionState` in `session.py`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SessionState {
    Idle,
    LoadingModel,
    Listening,
    Transcribing,
    Error,
}

impl SessionState {
    pub fn is_listening(self) -> bool {
        self == SessionState::Listening
    }

    pub fn is_busy(self) -> bool {
        matches!(
            self,
            SessionState::LoadingModel | SessionState::Transcribing
        )
    }
}

/// Something the session reports to whoever is drawing the UI.
#[derive(Clone, Debug)]
pub enum SessionEvent {
    State(SessionState, String),
    Level(f32),
    /// A finished transcript, already through the AI cleanup and replacement rules.
    Transcript {
        text: String,
        overrides: Vec<(String, String)>,
        ai_cleaned: bool,
        /// Set when the cleanup was switched on but could not run. The transcript
        /// is still the ASR text; this only explains why it was not cleaned.
        cleanup_error: Option<String>,
    },
    Error(String),
}

pub struct DictationSession {
    settings: Settings,
    recorder: Option<Recorder>,
    sender: Sender<SessionEvent>,
    receiver: Receiver<SessionEvent>,
    state: SessionState,
}

impl DictationSession {
    pub fn new(settings: Settings) -> Self {
        let (sender, receiver) = channel();
        Self {
            settings,
            recorder: None,
            sender,
            receiver,
            state: SessionState::Idle,
        }
    }

    /// Replace the settings after the file changed on disk.
    ///
    /// A recording in progress keeps its samples; only the next stop uses the new
    /// values, such as the microphone or the replacement rules.
    pub fn set_settings(&mut self, settings: Settings) {
        self.settings = settings;
    }

    pub fn state(&self) -> SessionState {
        self.state
    }

    /// Swap in fresh settings, e.g. after the settings window saved.
    pub fn update_settings(&mut self, settings: Settings) {
        self.settings = settings;
    }

    /// Start listening, or stop and transcribe if already listening.
    pub fn toggle(&mut self) {
        if self.state.is_listening() {
            self.stop();
            return;
        }
        if self.state.is_busy() {
            return;
        }
        self.start();
    }

    pub fn start(&mut self) {
        if self.state.is_listening() || self.state.is_busy() {
            return;
        }

        if self.recorder.is_none() {
            self.recorder = Some(Recorder::spawn());
        }
        let Some(recorder) = self.recorder.as_ref() else {
            return;
        };

        if let Err(error) = recorder.start(&self.settings.microphone_name) {
            diag::note("session", format!("start failed: {error:#}"));
            self.fail(format!("{error:#}"));
            return;
        }
        diag::note(
            "session",
            format!("listening: microphone={:?}", self.settings.microphone_name),
        );
        self.set_state(SessionState::Listening, "Recording");
    }

    /// Stop capture and transcribe on a worker thread.
    pub fn stop(&mut self) {
        if !self.state.is_listening() {
            return;
        }
        let Some(recorder) = self.recorder.take() else {
            self.set_state(SessionState::Idle, "No speech captured");
            return;
        };
        let samples = recorder.take();
        drop(recorder);

        diag::note(
            "session",
            format!(
                "stop: {} samples ({:.2}s)",
                samples.len(),
                samples.len() as f32 / TARGET_SAMPLE_RATE as f32
            ),
        );

        if too_short(&samples) {
            diag::note("session", "clip below the minimum length; skipped");
            self.set_state(SessionState::Idle, "No speech captured");
            return;
        }

        self.set_state(SessionState::Transcribing, "Transcribing...");

        let settings = self.settings.clone();
        let sender = self.sender.clone();
        let rules = settings.replacements.clone();
        std::thread::Builder::new()
            .name("transcriber-finalize".to_string())
            .spawn(move || {
                let started = std::time::Instant::now();
                diag::note("session", "transcribe worker started");
                let outcome = crate::asr::transcribe_samples(&samples, &settings);
                diag::note(
                    "session",
                    format!(
                        "transcribe finished in {:.2}s, ok={}",
                        started.elapsed().as_secs_f32(),
                        outcome.is_ok()
                    ),
                );
                match outcome {
                    Ok(raw) => {
                        // Python's pipeline order is audio -> ASR -> AI cleanup ->
                        // replacements -> typing. The cleanup runs first so a
                        // replacement rule always has the last word.
                        let mut text = raw.clone();
                        let mut ai_cleaned = false;
                        let mut cleanup_error = None;
                        if settings.postprocess.enabled {
                            let glossary = crate::postprocess::rules_as_glossary(&rules);
                            let processor =
                                crate::postprocess::PostProcessor::new(&settings.postprocess);
                            let cleaned = processor.process(&raw, &glossary);
                            if cleaned.changed {
                                text = cleaned.text.clone();
                                ai_cleaned = true;
                            }
                            // A dead endpoint must not look like a broken dictation:
                            // the words still arrive, the badge just reports why
                            // they were not cleaned.
                            cleanup_error = cleaned.error;
                        }

                        let result = Replacer::new(&rules).apply(&text);
                        let overrides: Vec<(String, String)> = result
                            .applied
                            .iter()
                            .map(|applied| {
                                (applied.matched_text.clone(), applied.replacement.clone())
                            })
                            .collect();
                        let typed = result.text.clone();
                        diag::note(
                            "session",
                            format!(
                                "transcript: {} chars, {} overrides, ai_cleaned={}",
                                typed.chars().count(),
                                overrides.len(),
                                ai_cleaned
                            ),
                        );
                        let _ = sender.send(SessionEvent::Transcript {
                            text: result.text,
                            overrides,
                            ai_cleaned,
                            cleanup_error,
                        });

                        // Injection runs last, on this worker, so a slow target app
                        // cannot stall the overlay.
                        #[cfg(feature = "inject")]
                        if let Err(error) = inject_transcript(&settings, &typed) {
                            let _ = sender.send(SessionEvent::Error(format!("{error:#}")));
                            return;
                        }
                        #[cfg(not(feature = "inject"))]
                        let _ = typed;

                        let _ = sender
                            .send(SessionEvent::State(SessionState::Idle, "Done".to_string()));
                    }
                    Err(error) => {
                        diag::note("session", format!("transcription failed: {error:#}"));
                        let _ = sender.send(SessionEvent::Error(format!(
                            "Transcription failed: {error:#}"
                        )));
                    }
                }
            })
            .ok();
    }

    /// Throw away the recording without transcribing.
    pub fn cancel(&mut self) {
        if let Some(recorder) = self.recorder.take() {
            drop(recorder);
        }
        self.set_state(SessionState::Idle, "Cancelled");
    }

    /// Drain everything the audio thread and the transcribe worker have reported.
    pub fn poll(&mut self) -> Vec<SessionEvent> {
        let mut events = Vec::new();

        if let Some(recorder) = self.recorder.as_ref() {
            for event in recorder.drain() {
                match event {
                    AudioEvent::Level(level) => events.push(SessionEvent::Level(level)),
                    AudioEvent::Error(message) => events.push(SessionEvent::Error(message)),
                }
            }
        }
        while let Ok(event) = self.receiver.try_recv() {
            events.push(event);
        }

        for event in &events {
            match event {
                SessionEvent::State(state, _) => self.state = *state,
                SessionEvent::Error(message) => {
                    self.state = SessionState::Error;
                    let _ = message;
                }
                _ => {}
            }
        }
        events
    }

    fn set_state(&mut self, state: SessionState, detail: &str) {
        self.state = state;
        let _ = self
            .sender
            .send(SessionEvent::State(state, detail.to_string()));
    }

    fn fail(&mut self, message: String) {
        self.state = SessionState::Error;
        let _ = self.sender.send(SessionEvent::Error(message));
    }
}

/// Below the minimum the model would be reasoning about silence.
fn too_short(samples: &[f32]) -> bool {
    samples.len() < (TARGET_SAMPLE_RATE as f32 * MIN_SPEECH_SECONDS) as usize
}

/// Apply `append_trailing_space` and type the transcript into the focused window.
///
/// The trailing space is added here rather than before the replacement rules, so a
/// rule can never match across it. Same order as the Python session.
#[cfg(feature = "inject")]
fn inject_transcript(settings: &Settings, text: &str) -> anyhow::Result<()> {
    let mut to_type = text.to_string();
    if settings.append_trailing_space
        && !to_type.is_empty()
        && !to_type.ends_with('\n')
        && !to_type.ends_with(' ')
    {
        to_type.push(' ');
    }
    if to_type.is_empty() {
        return Ok(());
    }
    crate::inject::TextInjector::new(&settings.injection_method).inject(&to_type)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Settings {
        Settings::default()
    }

    #[test]
    fn a_new_session_is_idle() {
        let session = DictationSession::new(settings());
        assert_eq!(session.state(), SessionState::Idle);
    }

    #[test]
    fn stop_without_listening_does_nothing() {
        let mut session = DictationSession::new(settings());
        session.stop();
        assert_eq!(session.state(), SessionState::Idle);
    }

    #[test]
    fn cancel_from_idle_reports_cancelled() {
        let mut session = DictationSession::new(settings());
        session.cancel();
        let events = session.poll();
        assert!(matches!(
            events.first(),
            Some(SessionEvent::State(SessionState::Idle, detail)) if detail == "Cancelled"
        ));
    }

    #[test]
    fn a_clip_shorter_than_the_guard_is_rejected() {
        assert!(too_short(&[]));
        assert!(too_short(&vec![0.0; 2_000]));
        assert!(!too_short(&vec![0.0; 16_000]));
    }
}
