//! Microphone capture, ported from `audio.py`.
//!
//! `cpal::Stream` is not `Send`, so the stream never leaves the thread that builds
//! it. A dedicated worker thread owns the stream for its whole life and talks to
//! the rest of the app over channels:
//!
//! - commands in: start on a named device, stop, shut down
//! - samples out: one shared `Vec<f32>` buffer, plus RMS levels for the meter
//!
//! The buffer is what the session reads on stop. Capture always arrives as 16 kHz
//! mono: either the device gives 16 kHz directly, or the worker resamples.

use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// What the model expects. `wav::SAMPLE_RATE` is the same number.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// One input device, enough to show a name in the settings dialog and reopen it
/// later by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MicrophoneDevice {
    pub index: usize,
    pub name: String,
    pub channels: u16,
    pub default_samplerate: u32,
    pub is_default: bool,
}

impl MicrophoneDevice {
    /// The label the settings dialog shows.
    pub fn label(&self) -> String {
        if self.is_default {
            format!("{} (default)", self.name)
        } else {
            self.name.clone()
        }
    }
}

/// Every input device the host reports, default first.
///
/// A host with no sound server returns an empty list rather than an error: a
/// headless box is not a failure, it just has no microphone.
pub fn list_microphones() -> Vec<MicrophoneDevice> {
    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|device| device.name().ok());

    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };

    devices
        .enumerate()
        .filter_map(|(index, device)| {
            let name = device.name().ok()?;
            let config = device.default_input_config().ok()?;
            Some(MicrophoneDevice {
                index,
                is_default: default_name.as_deref() == Some(name.as_str()),
                name,
                channels: config.channels(),
                default_samplerate: config.sample_rate().0,
            })
        })
        .collect()
}

/// Root mean square of a block. Empty input is silence, not an error.
pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples
        .iter()
        .map(|sample| (*sample as f64) * (*sample as f64))
        .sum();
    (sum / samples.len() as f64).sqrt() as f32
}

/// Linear resample, matching `resample_linear` in the Python app.
///
/// Ceiling: linear interpolation, same as the reference. Good enough to feed a
/// 16 kHz model from a 44.1/48 kHz mic; it is not an anti-aliasing resampler.
/// Upgrade path: `rubato` if the difference ever shows in transcripts.
pub fn resample_linear(samples: &[f32], source_rate: u32, target_rate: u32) -> Vec<f32> {
    if source_rate == target_rate || samples.is_empty() {
        return samples.to_vec();
    }
    let length =
        ((samples.len() as f64 * target_rate as f64 / source_rate as f64).round() as usize).max(1);
    let step = source_rate as f64 / target_rate as f64;
    let mut out = Vec::with_capacity(length);
    for index in 0..length {
        let position = index as f64 * step;
        let left = position.floor() as usize;
        let fraction = position - left as f64;
        let a = samples.get(left).copied().unwrap_or(0.0) as f64;
        let b = samples.get(left + 1).copied().unwrap_or(a as f32) as f64;
        out.push((a + (b - a) * fraction) as f32);
    }
    out
}

/// Something the capture worker reports while it runs.
#[derive(Clone, Debug)]
pub enum AudioEvent {
    /// RMS of the newest block, for the bar meter.
    Level(f32),
    /// A device could not be opened, or the stream died.
    Error(String),
}

enum Command {
    Start { device_name: String },
    Stop,
    Shutdown,
}

/// Handle to the capture worker thread.
pub struct Recorder {
    commands: Sender<Command>,
    buffer: Arc<Mutex<Vec<f32>>>,
    events: Receiver<AudioEvent>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Recorder {
    /// Spawn the worker. It is idle until [`Recorder::start`].
    pub fn spawn() -> Recorder {
        let (command_tx, command_rx) = channel();
        let (event_tx, event_rx) = channel();
        let buffer = Arc::new(Mutex::new(Vec::<f32>::new()));
        let worker_buffer = Arc::clone(&buffer);

        let worker = std::thread::Builder::new()
            .name("transcriber-capture".to_string())
            .spawn(move || run_worker(worker_buffer, event_tx, command_rx))
            .expect("spawning the capture worker");

        Recorder {
            commands: command_tx,
            buffer,
            events: event_rx,
            worker: Some(worker),
        }
    }

    /// Open `device_name` and begin buffering. An empty name means the system
    /// default device.
    pub fn start(&self, device_name: &str) -> Result<()> {
        self.commands
            .send(Command::Start {
                device_name: device_name.to_string(),
            })
            .map_err(|_| anyhow::anyhow!("the capture worker has stopped"))
    }

    /// Stop capture and take every sample recorded since the last start.
    pub fn take(&self) -> Vec<f32> {
        let _ = self.commands.send(Command::Stop);
        // The worker drops the stream on Stop; give it a moment to unwind so the
        // buffer is complete before it is read.
        std::thread::sleep(std::time::Duration::from_millis(20));
        match self.buffer.lock() {
            Ok(mut samples) => std::mem::take(&mut *samples),
            Err(_) => Vec::new(),
        }
    }

    /// Drain levels and errors reported since the last call.
    pub fn drain(&self) -> Vec<AudioEvent> {
        let mut events = Vec::new();
        while let Ok(event) = self.events.try_recv() {
            events.push(event);
        }
        events
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Holding the stream in a local is the whole mechanism: dropping it stops capture.
/// The compiler cannot see that, so the assignments look unused.
#[allow(unused_assignments, unused_variables)]
fn run_worker(
    buffer: Arc<Mutex<Vec<f32>>>,
    events: Sender<AudioEvent>,
    commands: Receiver<Command>,
) {
    // The stream lives here and nowhere else, because it cannot cross threads.
    // A dead stream is kept beside its error flag so the worker can drop it.
    let mut capture: Option<(cpal::Stream, Arc<AtomicBool>)> = None;

    loop {
        // A stream that died (mic unplugged, device gone) reports an error every
        // ~150 ms from the audio callback. Check the flag on every tick and on no
        // command, so a dead stream is dropped once instead of erroring forever.
        match commands.recv_timeout(Duration::from_millis(200)) {
            Ok(Command::Start { device_name }) => {
                if let Ok(mut samples) = buffer.lock() {
                    samples.clear();
                }
                match open_stream(&device_name, Arc::clone(&buffer), events.clone()) {
                    Ok((built, failed)) => match built.play() {
                        Ok(()) => capture = Some((built, failed)),
                        Err(error) => {
                            let _ = events.send(AudioEvent::Error(format!(
                                "could not start the microphone stream: {error}"
                            )));
                        }
                    },
                    Err(error) => {
                        let _ = events.send(AudioEvent::Error(format!(
                            "could not open the microphone: {error:#}"
                        )));
                    }
                }
            }
            Ok(Command::Stop) => {
                // Dropping the stream stops capture.
                capture = None;
            }
            Ok(Command::Shutdown) => {
                capture = None;
                return;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
        if capture
            .as_ref()
            .is_some_and(|(_, failed)| failed.load(Ordering::SeqCst))
        {
            capture = None;
        }
    }
}

/// Build a stream already normalised to 16 kHz mono float.
///
/// The returned flag is set by the first stream error. The callback only reports
/// that once; the worker watches the flag and drops the stream.
fn open_stream(
    device_name: &str,
    buffer: Arc<Mutex<Vec<f32>>>,
    events: Sender<AudioEvent>,
) -> Result<(cpal::Stream, Arc<AtomicBool>)> {
    let host = cpal::default_host();
    let device = find_device(&host, device_name)?;
    let (config, format, native_rate, channels) = pick_config(&device)?;
    crate::diag::note(
        "audio",
        format!("stream open: rate={native_rate} channels={channels} format={format:?}"),
    );

    let error_events = events.clone();
    let failed = Arc::new(AtomicBool::new(false));
    let error_flag = Arc::clone(&failed);
    let on_error = move |error: cpal::StreamError| {
        // Report the first error only. The audio callback keeps firing while the
        // stream is alive; the worker drops the stream once it sees this flag.
        if !error_flag.swap(true, Ordering::SeqCst) {
            crate::diag::note("audio", format!("stream error: {error}"));
            let _ = error_events.send(AudioEvent::Error(format!(
                "microphone stream error: {error}"
            )));
        }
    };

    // One closure per sample format, because cpal hands out a concrete slice type.
    let make = |format: SampleFormat| -> Result<cpal::Stream> {
        let buffer = Arc::clone(&buffer);
        let events = events.clone();
        let stream = match format {
            SampleFormat::F32 => device.build_input_stream(
                &config,
                move |data: &[f32], _: &_| {
                    push_block(data, channels, native_rate, &buffer, &events, |v| *v)
                },
                on_error,
                None,
            )?,
            SampleFormat::I16 => device.build_input_stream(
                &config,
                move |data: &[i16], _: &_| {
                    push_block(data, channels, native_rate, &buffer, &events, |v| {
                        *v as f32 / i16::MAX as f32
                    })
                },
                on_error,
                None,
            )?,
            SampleFormat::U16 => device.build_input_stream(
                &config,
                move |data: &[u16], _: &_| {
                    push_block(data, channels, native_rate, &buffer, &events, |v| {
                        (*v as f32 - 32_768.0) / 32_768.0
                    })
                },
                on_error,
                None,
            )?,
            other => bail!("unsupported microphone sample format: {other:?}"),
        };
        Ok(stream)
    };

    make(format).map(|stream| (stream, failed))
}

/// Take channel 0, normalise, resample if needed, then buffer and report level.
fn push_block<T: Copy>(
    data: &[T],
    channels: u16,
    native_rate: u32,
    buffer: &Arc<Mutex<Vec<f32>>>,
    events: &Sender<AudioEvent>,
    convert: impl Fn(&T) -> f32,
) {
    let channels = channels.max(1) as usize;
    // Interleaved frames: channel 0 is every `channels`-th sample. Matches the
    // Python callback, which keeps `indata[:, 0]`.
    let mono: Vec<f32> = data.iter().step_by(channels).map(convert).collect();
    if mono.is_empty() {
        return;
    }
    let resampled = resample_linear(&mono, native_rate, TARGET_SAMPLE_RATE);
    let level = compute_rms(&resampled);
    if let Ok(mut samples) = buffer.lock() {
        samples.extend_from_slice(&resampled);
    }
    let _ = events.send(AudioEvent::Level(level));
}

/// Resolve a configured name to a device, falling back to the system default when
/// the name is empty or no longer present.
fn find_device(host: &cpal::Host, name: &str) -> Result<cpal::Device> {
    if !name.is_empty() {
        if let Ok(devices) = host.input_devices() {
            for device in devices {
                if device.name().is_ok_and(|found| found == name) {
                    return Ok(device);
                }
            }
        }
    }
    host.default_input_device()
        .context("no microphone found: the system reports no default input device")
}

/// Prefer 16 kHz mono; otherwise take the device's default and resample later.
fn pick_config(device: &cpal::Device) -> Result<(StreamConfig, SampleFormat, u32, u16)> {
    if let Ok(ranges) = device.supported_input_configs() {
        for range in ranges {
            let supports_target = range.min_sample_rate().0 <= TARGET_SAMPLE_RATE
                && TARGET_SAMPLE_RATE <= range.max_sample_rate().0;
            if supports_target && range.channels() == 1 {
                let chosen = range.with_sample_rate(cpal::SampleRate(TARGET_SAMPLE_RATE));
                return Ok((
                    chosen.config(),
                    chosen.sample_format(),
                    TARGET_SAMPLE_RATE,
                    chosen.channels(),
                ));
            }
        }
    }
    let default = device
        .default_input_config()
        .context("reading the default input configuration")?;
    let rate = default.sample_rate().0;
    Ok((
        default.config(),
        default.sample_format(),
        rate,
        default.channels(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_of_silence_is_zero() {
        assert_eq!(compute_rms(&[]), 0.0);
        assert_eq!(compute_rms(&[0.0; 64]), 0.0);
    }

    #[test]
    fn rms_of_a_square_wave_is_its_amplitude() {
        let samples = [0.5, -0.5, 0.5, -0.5];
        assert!((compute_rms(&samples) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn resample_keeps_duration() {
        let samples: Vec<f32> = (0..48_000).map(|i| (i as f32 * 0.01).sin()).collect();
        let out = resample_linear(&samples, 48_000, 16_000);
        assert_eq!(out.len(), 16_000);
    }

    #[test]
    fn resample_is_a_no_op_at_the_same_rate() {
        let samples = vec![0.1, 0.2, 0.3];
        assert_eq!(resample_linear(&samples, 16_000, 16_000), samples);
    }

    #[test]
    fn resample_of_empty_input_stays_empty() {
        assert!(resample_linear(&[], 44_100, 16_000).is_empty());
    }
}
