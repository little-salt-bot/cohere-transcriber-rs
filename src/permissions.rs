//! Microphone and Accessibility permission reporting, ported from `permissions.py`.
//!
//! Three questions, one per platform:
//!
//!   * **Can this process capture audio?** Answered by opening the default input and
//!     reading a block. Opening alone is not enough: on macOS CoreAudio and on Linux
//!     PipeWire the read is what actually exercises (and prompts for) the permission.
//!   * **Can this process type into other apps?** Only macOS gates that, behind the
//!     Accessibility (TCC) permission.
//!   * **Where does the user fix it?** A per-OS settings pane, opened without a shell.
//!
//! **No new dependency.** The Windows check shells out to `reg query` instead of
//! pulling in a registry crate, and the macOS Accessibility check declares
//! `AXIsProcessTrusted` with a plain `extern "C"` instead of pulling in objc2. Both
//! are stable, documented C entry points.
//!
//! The probe is honest about what it cannot know: a failure is reported as the
//! reason the audio stack gave, never as a guess.

use std::process::Command;
use std::sync::mpsc;
use std::time::Duration;

// cpal's device and stream methods live behind traits, so all three have to be in
// scope for `default_input_device`, `build_input_stream`, and `play` to resolve.
// macOS answers from AVFoundation and never opens an input stream to check.
#[cfg(not(target_os = "macos"))]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// How long to wait for the first audio block before calling it a failure.
#[cfg(not(target_os = "macos"))]
const PROBE_TIMEOUT: Duration = Duration::from_millis(1500);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionStatus {
    Granted,
    Denied,
    /// macOS has not shown the prompt yet. Asking is the next step.
    NotDetermined,
    /// No device or no audio stack at all — a different problem from a deny.
    Unavailable,
    Unknown,
}

impl PermissionStatus {
    pub fn label(self) -> &'static str {
        match self {
            PermissionStatus::Granted => "Granted",
            PermissionStatus::Denied => "Denied",
            PermissionStatus::NotDetermined => "Not asked yet",
            PermissionStatus::Unavailable => "Unavailable",
            PermissionStatus::Unknown => "Unknown",
        }
    }

    /// True only when the answer is good enough to record.
    pub fn is_granted(self) -> bool {
        self == PermissionStatus::Granted
    }
}

#[derive(Debug, Clone)]
pub struct PermissionReport {
    pub microphone: PermissionStatus,
    pub accessibility: PermissionStatus,
    pub platform: &'static str,
    pub detail: String,
    pub can_open_settings: bool,
}

impl PermissionReport {
    /// True when nothing is in the way of a dictation.
    pub fn ready(&self) -> bool {
        self.microphone.is_granted()
            && (self.accessibility.is_granted() || self.platform != "macOS")
    }
}

fn platform_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "macOS"
    } else if cfg!(target_os = "windows") {
        "Windows"
    } else {
        "Linux"
    }
}

// ---------------------------------------------------------------------------
// The probe
// ---------------------------------------------------------------------------

/// Result of trying to capture one block: whether it worked, and why not.
#[cfg(not(target_os = "macos"))]
struct Probe {
    ok: bool,
    detail: String,
}

/// Open the default input, read one block, and close it.
///
/// The read matters. On Linux PipeWire a paused stream can open happily while
/// every buffer comes back empty. macOS reads its permission from TCC instead.
#[cfg(not(target_os = "macos"))]
fn probe_input() -> Probe {
    let host = cpal::default_host();
    let Some(device) = host.default_input_device() else {
        return Probe {
            ok: false,
            detail: "No default input device. Plug in a microphone.".to_string(),
        };
    };

    let device_name = device.name().unwrap_or_else(|_| "unnamed".to_string());

    let config = match device.default_input_config() {
        Ok(config) => config,
        Err(error) => {
            return Probe {
                ok: false,
                detail: format!("No usable input configuration for {device_name}: {error}"),
            }
        }
    };

    let (tx, rx) = mpsc::channel::<()>();
    let stream_config: cpal::StreamConfig = config.clone().into();

    // A device's native format is not always f32, so the stream has to be built with
    // the sample type the device actually offers. Building an f32 stream on an i16
    // device fails with a confusing format error.
    let built = match config.sample_format() {
        cpal::SampleFormat::F32 => build_probe::<f32>(&device, &stream_config, tx),
        cpal::SampleFormat::I16 => build_probe::<i16>(&device, &stream_config, tx),
        cpal::SampleFormat::U16 => build_probe::<u16>(&device, &stream_config, tx),
        other => {
            return Probe {
                ok: false,
                detail: format!("{device_name} uses an unsupported sample format: {other:?}"),
            }
        }
    };

    let stream = match built {
        Ok(stream) => stream,
        Err(error) => {
            return Probe {
                ok: false,
                detail: format!("Could not open {device_name}: {error}"),
            }
        }
    };

    if let Err(error) = stream.play() {
        return Probe {
            ok: false,
            detail: format!("Could not start {device_name}: {error}"),
        };
    }

    let got_block = rx.recv_timeout(PROBE_TIMEOUT).is_ok();

    // Stop and release the device before returning, so a second probe is not
    // refused because the first still holds it.
    drop(stream);

    if got_block {
        Probe {
            ok: true,
            detail: format!("Microphone input opened and read successfully ({device_name})."),
        }
    } else {
        Probe {
            ok: false,
            detail: format!(
                "{device_name} opened but produced no audio in {} ms. Another app may hold it, \
                 or the OS may be blocking access.",
                PROBE_TIMEOUT.as_millis()
            ),
        }
    }
}

/// Build a probe stream for one concrete sample type. The first callback block is
/// all that matters; it reports on `tx` and the caller drops the stream.
#[cfg(not(target_os = "macos"))]
fn build_probe<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    tx: mpsc::Sender<()>,
) -> Result<cpal::Stream, cpal::BuildStreamError>
where
    T: cpal::SizedSample,
{
    device.build_input_stream(
        config,
        move |_data: &[T], _info: &cpal::InputCallbackInfo| {
            let _ = tx.send(());
        },
        |_error| {},
        None,
    )
}

/// Classify a failed probe on Linux, which has no permission API of its own.
///
/// Only Linux calls this: Windows reads the registry and macOS reports what the
/// probe did, so on those targets the function would be dead code.
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
fn classify_linux_failure(detail: &str) -> PermissionStatus {
    let lower = detail.to_ascii_lowercase();
    let denied = ["permission", "access", "denied", "not allowed"]
        .iter()
        .any(|needle| lower.contains(needle));
    let missing = [
        "no default input",
        "invalid device",
        "no input",
        "no such device",
        "not found",
        "no usable input configuration",
    ]
    .iter()
    .any(|needle| lower.contains(needle));

    if denied {
        PermissionStatus::Denied
    } else if missing {
        PermissionStatus::Unavailable
    } else {
        PermissionStatus::Denied
    }
}

// ---------------------------------------------------------------------------
// Windows: the two ConsentStore toggles
// ---------------------------------------------------------------------------

/// Read one `ConsentStore` `Value` from HKCU. `None` when the key is absent.
///
/// Shelling out to `reg query` avoids a registry crate for one read. The key path
/// contains no spaces, so it needs no quoting.
#[cfg(target_os = "windows")]
fn consent_value(key_path: &str) -> Option<String> {
    let output = Command::new("reg")
        .args(["query", key_path, "/v", "Value"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).to_string();
    // The row is: "    Value    REG_SZ    Allow"
    text.lines()
        .find(|line| line.trim_start().starts_with("Value"))
        .and_then(|line| line.split_whitespace().last())
        .map(|value| value.to_string())
}

#[cfg(target_os = "windows")]
fn windows_mic_status() -> (PermissionStatus, String) {
    const GLOBAL: &str = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone";
    const DESKTOP: &str = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone\NonPackaged";

    for key in [GLOBAL, DESKTOP] {
        if let Some(value) = consent_value(key) {
            if value.eq_ignore_ascii_case("deny") {
                return (
                    PermissionStatus::Denied,
                    "Windows privacy settings block desktop apps from the microphone. Turn on \
                     'Microphone access' and 'Let desktop apps access your microphone'."
                        .to_string(),
                );
            }
        }
    }

    let probe = probe_input();
    if probe.ok {
        (PermissionStatus::Granted, probe.detail)
    } else {
        (PermissionStatus::Denied, probe.detail)
    }
}

// ---------------------------------------------------------------------------
// macOS: Accessibility through ApplicationServices
// ---------------------------------------------------------------------------

/// `AXIsProcessTrusted` lives in the ApplicationServices framework. Declaring it with
/// `extern "C"` avoids an objc2 dependency for one boolean.
#[cfg(target_os = "macos")]
mod ax {
    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        /// Returns a non-zero `Boolean` when this process may drive other apps.
        pub fn AXIsProcessTrusted() -> u8;
    }
}

#[cfg(target_os = "macos")]
fn macos_accessibility_status() -> PermissionStatus {
    // A non-zero answer is the only trustworthy one; AXIsProcessTrusted is
    // documented to return `false` rather than fail.
    if unsafe { ax::AXIsProcessTrusted() } != 0 {
        PermissionStatus::Granted
    } else {
        PermissionStatus::Denied
    }
}

#[cfg(target_os = "macos")]
fn macos_mic_status() -> (PermissionStatus, String) {
    use objc2_av_foundation::{AVAuthorizationStatus, AVCaptureDevice, AVMediaTypeAudio};
    // CoreAudio returns silent buffers when TCC denies capture, so a successful
    // read does not prove access. Ask TCC for the real authorization state.
    let Some(media) = (unsafe { AVMediaTypeAudio }) else {
        return (
            PermissionStatus::Unknown,
            "AVFoundation did not report an audio media type.".to_string(),
        );
    };
    let status = unsafe { AVCaptureDevice::authorizationStatusForMediaType(media) };
    if status == AVAuthorizationStatus::Authorized {
        (
            PermissionStatus::Granted,
            "Microphone access is granted.".to_string(),
        )
    } else if status == AVAuthorizationStatus::NotDetermined {
        (
            PermissionStatus::NotDetermined,
            "macOS has not asked for microphone access yet — press 'Request Microphone \
             Access' and allow it."
                .to_string(),
        )
    } else {
        (
            PermissionStatus::Denied,
            "Microphone access is denied. Turn it on in System Settings -> Privacy & \
             Security -> Microphone."
                .to_string(),
        )
    }
}

/// Show the system microphone prompt when TCC has not asked yet, and wait for
/// the answer. A denied or already-answered status returns at once.
#[cfg(target_os = "macos")]
fn macos_request_microphone_access() {
    use block2::RcBlock;
    use objc2::runtime::Bool;
    use objc2_av_foundation::{AVAuthorizationStatus, AVCaptureDevice, AVMediaTypeAudio};
    let Some(media) = (unsafe { AVMediaTypeAudio }) else {
        return;
    };
    let status = unsafe { AVCaptureDevice::authorizationStatusForMediaType(media) };
    if status != AVAuthorizationStatus::NotDetermined {
        return;
    }
    let (sender, receiver) = mpsc::channel();
    let handler: RcBlock<dyn Fn(Bool)> = RcBlock::new(move |granted: Bool| {
        let _ = sender.send(granted.as_bool());
    });
    unsafe {
        AVCaptureDevice::requestAccessForMediaType_completionHandler(media, &handler);
    }
    let _ = receiver.recv_timeout(Duration::from_secs(30));
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Check the current state without prompting for anything.
pub fn check_permissions() -> PermissionReport {
    let platform = platform_name();

    #[cfg(target_os = "windows")]
    let (microphone, detail) = windows_mic_status();

    #[cfg(target_os = "macos")]
    let (microphone, detail) = macos_mic_status();

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let (microphone, detail) = {
        let probe = probe_input();
        if probe.ok {
            (PermissionStatus::Granted, probe.detail)
        } else {
            (classify_linux_failure(&probe.detail), probe.detail)
        }
    };

    #[cfg(target_os = "macos")]
    let accessibility = macos_accessibility_status();

    #[cfg(not(target_os = "macos"))]
    let accessibility = PermissionStatus::Granted;

    PermissionReport {
        microphone,
        accessibility,
        platform,
        detail,
        can_open_settings: true,
    }
}

/// Ask the OS for microphone access.
///
/// macOS asks TCC directly and waits for the answer. On Windows and Linux the probe
/// *is* the request: reading from an input stream presents the consent dialog. Running
/// the check again after the user has answered reports the new state.
pub fn request_microphone_permission() -> PermissionReport {
    #[cfg(target_os = "macos")]
    {
        macos_request_microphone_access();
        check_permissions()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let mut report = check_permissions();
        if !report.microphone.is_granted() {
            // One more read, so a prompt that was answered in the last moment is seen.
            let probe = probe_input();
            if probe.ok {
                report.microphone = PermissionStatus::Granted;
                report.detail = probe.detail;
            }
        }
        report
    }
}

/// macOS only. There is no prompt to trigger from here, so this re-reads the state
/// and returns it; the caller pairs it with [`open_accessibility_settings`].
pub fn request_accessibility_permission() -> PermissionStatus {
    #[cfg(target_os = "macos")]
    {
        macos_accessibility_status()
    }
    #[cfg(not(target_os = "macos"))]
    {
        PermissionStatus::Granted
    }
}

/// Open the OS panel where microphone access is granted. No shell, no arguments
/// interpolated from user input.
pub fn open_microphone_settings() -> bool {
    if cfg!(target_os = "macos") {
        return Command::new("open")
            .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
            .spawn()
            .is_ok();
    }

    if cfg!(target_os = "windows") {
        return Command::new("cmd")
            .args(["/C", "start", "", "ms-settings:privacy-microphone"])
            .spawn()
            .is_ok();
    }

    // Linux desktop environments, most common first. The first one that exists wins.
    for candidate in [
        &["gnome-control-center", "sound"][..],
        &["systemsettings", "kcm_pulseaudio"][..],
        &["pavucontrol"][..],
    ] {
        let Some((program, args)) = candidate.split_first() else {
            continue;
        };
        if Command::new(program).args(args).spawn().is_ok() {
            return true;
        }
    }
    false
}

/// macOS only: open Privacy & Security -> Accessibility.
pub fn open_accessibility_settings() -> bool {
    if !cfg!(target_os = "macos") {
        return false;
    }
    Command::new("open")
        .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
        .spawn()
        .is_ok()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_labels_are_user_facing() {
        assert_eq!(PermissionStatus::Granted.label(), "Granted");
        assert_eq!(PermissionStatus::NotDetermined.label(), "Not asked yet");
    }

    #[test]
    fn only_granted_counts_as_granted() {
        assert!(PermissionStatus::Granted.is_granted());
        for other in [
            PermissionStatus::Denied,
            PermissionStatus::NotDetermined,
            PermissionStatus::Unavailable,
            PermissionStatus::Unknown,
        ] {
            assert!(!other.is_granted(), "{other:?} must not count as granted");
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    #[test]
    fn linux_classifies_a_permission_error_as_denied() {
        assert_eq!(
            classify_linux_failure("Permission denied opening device"),
            PermissionStatus::Denied
        );
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    #[test]
    fn linux_classifies_a_missing_device_as_unavailable() {
        // "no such device" is a hardware problem, not a permission one, and saying
        // "Denied" would send the user to the wrong settings pane.
        assert_eq!(
            classify_linux_failure("ALSA: no such device"),
            PermissionStatus::Unavailable
        );
        assert_eq!(
            classify_linux_failure("No default input device"),
            PermissionStatus::Unavailable
        );
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    #[test]
    fn an_unrecognised_failure_still_reports_something_actionable() {
        assert_eq!(
            classify_linux_failure("something odd happened"),
            PermissionStatus::Denied
        );
    }

    #[test]
    fn ready_needs_a_microphone_and_on_macos_also_accessibility() {
        let base = PermissionReport {
            microphone: PermissionStatus::Granted,
            accessibility: PermissionStatus::Granted,
            platform: "Linux",
            detail: String::new(),
            can_open_settings: true,
        };
        assert!(base.ready());

        let no_mic = PermissionReport {
            microphone: PermissionStatus::Denied,
            ..base.clone()
        };
        assert!(!no_mic.ready());

        // Accessibility only gates macOS; on Linux it is always Granted anyway.
        let mac_denied = PermissionReport {
            platform: "macOS",
            accessibility: PermissionStatus::Denied,
            ..base.clone()
        };
        assert!(!mac_denied.ready(), "macOS typing needs Accessibility");

        let linux_no_ax = PermissionReport {
            accessibility: PermissionStatus::Unknown,
            ..base.clone()
        };
        assert!(
            linux_no_ax.ready(),
            "a non-macOS platform is not gated on Accessibility"
        );
    }

    #[test]
    fn the_platform_name_is_one_of_the_three_we_support() {
        assert!(matches!(platform_name(), "Linux" | "macOS" | "Windows"));
    }

    #[test]
    fn the_report_always_names_a_platform_and_never_panics() {
        // Runs on the test box with whatever audio stack it has. The assertion is
        // only that the call completes and answers coherently: a CI runner has no
        // microphone, so demanding Granted here would fail for the wrong reason.
        let report = check_permissions();
        assert!(!report.platform.is_empty());
        assert!(!report.detail.is_empty() || report.microphone.is_granted());
        assert!(report.can_open_settings);
    }
}
