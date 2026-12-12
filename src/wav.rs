//! WAV input at the model's rate.
//!
//! The Python app records with `sounddevice` and hands 16 kHz mono f32 to the
//! processor. This module is the file path: read a WAV, mix to mono, resample to
//! 16 kHz. Microphone capture lives behind the `audio` feature and is not written
//! yet (see PLAN.md).

use anyhow::{bail, Context, Result};
use std::path::Path;

/// The sample rate every graph expects.
pub const SAMPLE_RATE: u32 = 16_000;

/// Read a WAV file as mono f32 at 16 kHz.
pub fn read_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<_, _>>()?,
        hound::SampleFormat::Int => match spec.bits_per_sample {
            8 => reader
                .samples::<i8>()
                .map(|s| s.map(|v| v as f32 / i8::MAX as f32))
                .collect::<std::result::Result<_, _>>()?,
            16 => reader
                .samples::<i16>()
                .map(|s| s.map(|v| v as f32 / i16::MAX as f32))
                .collect::<std::result::Result<_, _>>()?,
            24 | 32 => reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / i32::MAX as f32))
                .collect::<std::result::Result<_, _>>()?,
            other => bail!("unsupported WAV bit depth: {other}"),
        },
    };

    let mono = if channels == 1 {
        samples
    } else {
        // Average the channels; a dictation mic is mono, but a stereo file is common
        // enough that refusing it would just be annoying.
        samples
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
            .collect()
    };

    if spec.sample_rate == SAMPLE_RATE {
        return Ok(mono);
    }
    Ok(resample_linear(&mono, spec.sample_rate, SAMPLE_RATE))
}

/// Linear interpolation. No anti-alias filter: fine for speech to 16 kHz, and the
/// upgrade path is `rubato` if a 48 kHz capture ever sounds harsh.
fn resample_linear(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == 0 || input.is_empty() {
        return Vec::new();
    }
    let ratio = from as f64 / to as f64;
    let out_len = ((input.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for index in 0..out_len {
        let source = index as f64 * ratio;
        let left = source.floor() as usize;
        let frac = (source - left as f64) as f32;
        let a = input.get(left).copied().unwrap_or(0.0);
        let b = input.get(left + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_keeps_duration() {
        // 1 s of 48 kHz becomes 1 s of 16 kHz, within a sample.
        let input = vec![0.0f32; 48_000];
        let out = resample_linear(&input, 48_000, 16_000);
        assert!((out.len() as i64 - 16_000).abs() <= 1);
    }

    #[test]
    fn resample_passes_a_constant_through() {
        let input = vec![0.5f32; 48_000];
        let out = resample_linear(&input, 48_000, 16_000);
        assert!(out.iter().all(|v| (*v - 0.5).abs() < 1e-6));
    }

    #[test]
    fn empty_input_stays_empty() {
        assert!(resample_linear(&[], 48_000, 16_000).is_empty());
    }
}
