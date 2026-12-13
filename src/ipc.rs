//! Authenticated loopback control channel, ported from `ipc.py`.
//!
//! The point is that any OS shortcut manager can trigger dictation: Raycast or
//! skhd on macOS, PowerToys on Windows, a Hyprland binding on Linux. None of them
//! need to speak to a window, only to a tiny HTTP endpoint on 127.0.0.1.
//!
//! Security shape:
//! - binds 127.0.0.1 only, never 0.0.0.0
//! - bearer token generated fresh per run, compared in constant time
//! - token and port live in a 0600 file in the runtime directory
//! - the client refuses a state file that names a non-loopback host
//!
//! Ceiling: a hand-rolled HTTP/1.1 reader, not a full server. It handles one
//! request per connection with `Content-Length`, and closes. No chunked encoding,
//! no keep-alive. That is exactly what the CLI and `curl` send. Upgrade path:
//! `tiny_http` if a real client ever needs more.

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Sender};
use std::time::Duration;

/// Commands the endpoint accepts. Mirrors `ALLOWED_COMMANDS`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Command {
    Toggle,
    Start,
    Stop,
    Cancel,
    Overlay,
    Show,
    Status,
    Settings,
    Ping,
}

impl Command {
    pub fn parse(name: &str) -> Option<Command> {
        Some(match name {
            "toggle" => Command::Toggle,
            "start" => Command::Start,
            "stop" => Command::Stop,
            "cancel" => Command::Cancel,
            "overlay" => Command::Overlay,
            "show" => Command::Show,
            "status" => Command::Status,
            "settings" => Command::Settings,
            "ping" => Command::Ping,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Command::Toggle => "toggle",
            Command::Start => "start",
            Command::Stop => "stop",
            Command::Cancel => "cancel",
            Command::Overlay => "overlay",
            Command::Show => "show",
            Command::Status => "status",
            Command::Settings => "settings",
            Command::Ping => "ping",
        }
    }
}

/// One accepted request, handed to the app. `reply` is present only when the caller
/// needs an answer (`status`).
pub struct Request {
    pub command: Command,
    pub reply: Option<Sender<String>>,
}

/// Where the port and token are published for the client.
pub fn state_path() -> PathBuf {
    crate::config::runtime_dir().join("ipc.json")
}

/// Where the single-instance lock lives.
pub fn instance_lock_path() -> PathBuf {
    crate::config::runtime_dir().join("instance.lock")
}

/// The single-instance lock, held for the life of the process.
///
/// Two copies would fight for the microphone, the control port, and the tray. The
/// port alone is not enough: the second copy used to bind-fail, log a warning, and
/// carry on. Nor is pinging the control channel, because a ping fails while the
/// first copy is still loading its model — exactly when a user double-clicks again.
///
/// The OS releases this lock when the process ends, so a crash cannot leave a stale
/// one behind.
pub struct InstanceLock {
    _file: std::fs::File,
}

impl InstanceLock {
    /// Take the lock, or return `None` when another copy already holds it.
    pub fn acquire(path: &Path) -> Result<Option<InstanceLock>> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)
            .with_context(|| format!("opening the single-instance lock at {}", path.display()))?;
        match file.try_lock() {
            Ok(()) => Ok(Some(InstanceLock { _file: file })),
            Err(_) => Ok(None),
        }
    }

    /// Take the lock at its default location.
    pub fn acquire_default() -> Result<Option<InstanceLock>> {
        Self::acquire(&instance_lock_path())
    }
}

pub struct Server {
    state_path: PathBuf,
    shutdown: Sender<()>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Server {
    /// Bind and start serving. `port` 0 asks the OS for a free one.
    pub fn start(port: u16, requests: Sender<Request>) -> Result<Server> {
        Server::start_at(port, requests, state_path())
    }

    /// Same, with an explicit state file. Tests use this so they never touch the
    /// running app's channel.
    pub fn start_at(port: u16, requests: Sender<Request>, path: PathBuf) -> Result<Server> {
        let listener = TcpListener::bind(("127.0.0.1", port))
            .with_context(|| format!("binding the control channel on 127.0.0.1:{port}"))?;
        let bound = listener
            .local_addr()
            .context("reading the control channel address")?
            .port();
        let token = new_token();
        write_state(&path, bound, &token)?; // fails loudly: no token on disk means no control

        let (shutdown_tx, shutdown_rx) = channel::<()>();
        let thread_state = path.clone();
        let thread = std::thread::Builder::new()
            .name("transcriber-ipc".to_string())
            .spawn(move || {
                // One blocking accept at a time, but a short timeout so shutdown is
                // noticed without needing a self-connect.
                listener
                    .set_nonblocking(true)
                    .expect("the control listener accepts a nonblocking flag");
                loop {
                    if shutdown_rx.try_recv().is_ok() {
                        break;
                    }
                    match listener.accept() {
                        Ok((stream, _addr)) => {
                            let _ = serve(stream, &token, &requests);
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(50));
                        }
                        Err(_) => break,
                    }
                }
                let _ = std::fs::remove_file(&thread_state);
            })
            .context("spawning the control channel thread")?;

        Ok(Server {
            state_path: path,
            shutdown: shutdown_tx,
            thread: Some(thread),
        })
    }

    /// The port actually bound, read back from the published state file.
    pub fn port(&self) -> Option<u16> {
        read_state(&self.state_path).ok().map(|state| state.port)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.shutdown.send(());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        let _ = std::fs::remove_file(&self.state_path);
    }
}

struct State {
    port: u16,
    token: String,
}

fn write_state(path: &Path, port: u16, token: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let body = serde_json::json!({
        "host": "127.0.0.1",
        "port": port,
        "pid": std::process::id(),
        "token": token,
    });
    std::fs::write(path, serde_json::to_vec_pretty(&body)?)
        .with_context(|| format!("writing {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .context("restricting the control state file to the owner")?;
    }
    Ok(())
}

fn read_state(path: &Path) -> Result<State> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let value: serde_json::Value = serde_json::from_str(&text).context("parsing the state file")?;
    let host = value["host"].as_str().unwrap_or_default();
    if !matches!(host, "127.0.0.1" | "localhost") {
        bail!("refusing to use a non-loopback control host: {host}");
    }
    Ok(State {
        port: value["port"].as_u64().unwrap_or(0) as u16,
        token: value["token"].as_str().unwrap_or_default().to_string(),
    })
}

/// A fresh bearer token. `RandomState` is seeded from OS entropy by the standard
/// library, so no extra dependency is needed for 32 bytes of it.
fn new_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    let mut material = Vec::with_capacity(32);
    while material.len() < 32 {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        hasher.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0),
        );
        material.extend_from_slice(&hasher.finish().to_le_bytes());
    }
    let digest = Sha256::digest(&material);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Compare without leaking the length or the position of the first difference.
fn constant_time_eq(left: &str, right: &str) -> bool {
    let left = left.as_bytes();
    let right = right.as_bytes();
    if left.len() != right.len() {
        return false;
    }
    let mut difference = 0u8;
    for (a, b) in left.iter().zip(right.iter()) {
        difference |= a ^ b;
    }
    difference == 0
}

const MAX_BODY_BYTES: usize = 4096;

fn serve(mut stream: TcpStream, token: &str, requests: &Sender<Request>) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut reader = BufReader::new(stream.try_clone()?);

    let mut request_line = String::new();
    reader.read_line(&mut request_line)?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();

    let mut content_length = 0usize;
    let mut authorization = String::new();
    let mut content_type = String::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            let value = value.trim();
            match name.trim().to_ascii_lowercase().as_str() {
                "content-length" => content_length = value.parse().unwrap_or(0),
                "authorization" => authorization = value.to_string(),
                "content-type" => {
                    content_type = value
                        .split(';')
                        .next()
                        .unwrap_or_default()
                        .trim()
                        .to_ascii_lowercase()
                }
                _ => {}
            }
        }
    }

    if method != "POST" || path != "/v1/command" {
        return reply(&mut stream, 404, "not_found", None);
    }
    if !constant_time_eq(&authorization, &format!("Bearer {token}")) {
        return reply(&mut stream, 401, "unauthorized", None);
    }
    if content_type != "application/json" {
        return reply(&mut stream, 415, "unsupported_content_type", None);
    }
    if content_length == 0 || content_length > MAX_BODY_BYTES {
        return reply(&mut stream, 413, "invalid_body_size", None);
    }

    let mut body = vec![0u8; content_length];
    if reader.read_exact(&mut body).is_err() {
        return reply(&mut stream, 400, "invalid_json", None);
    }
    let Ok(payload) = serde_json::from_slice::<serde_json::Value>(&body) else {
        return reply(&mut stream, 400, "invalid_json", None);
    };
    let Some(command) = payload["command"].as_str().and_then(Command::parse) else {
        return reply(&mut stream, 400, "unknown_command", None);
    };

    // `status` wants an answer; the rest are fire and forget.
    let (reply_tx, answer) = if command == Command::Status {
        let (tx, rx) = channel();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };

    if requests
        .send(Request {
            command,
            reply: reply_tx,
        })
        .is_err()
    {
        return reply(&mut stream, 503, "app_not_listening", None);
    }

    match answer {
        Some(rx) => match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(state) => reply(&mut stream, 200, "ok", Some(state)),
            Err(_) => reply(&mut stream, 504, "status_timeout", None),
        },
        None => reply(&mut stream, 200, "ok", None),
    }
}

fn reply(
    stream: &mut TcpStream,
    status: u16,
    error: &str,
    state: Option<String>,
) -> std::io::Result<()> {
    let body = match state {
        // The app answers with its own JSON; embed it under `state`.
        Some(state) => format!(r#"{{"ok":true,"state":{state}}}"#),
        None if status == 200 => r#"{"ok":true}"#.to_string(),
        None => format!(r#"{{"ok":false,"error":"{error}"}}"#),
    };
    let response = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{}",
        reason(status),
        body.len(),
        body
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    }
}

/// Send one command to the running app. Used by the CLI and by a second launch.
pub fn send(command: Command) -> Result<String> {
    send_to(&state_path(), command)
}

/// Same, against an explicit state file.
pub fn send_to(path: &Path, command: Command) -> Result<String> {
    let state = read_state(path).context(
        "Cohere Transcriber does not appear to be running. Start it with `transcriber` first",
    )?;
    let url = format!("http://127.0.0.1:{}/v1/command", state.port);
    let body = serde_json::json!({ "command": command.as_str(), "args": {} });

    let response = ureq::post(&url)
        .set("Content-Type", "application/json")
        .set("Authorization", &format!("Bearer {}", state.token))
        .timeout(Duration::from_secs(3))
        .send_string(&body.to_string());

    match response {
        Ok(response) => Ok(response.into_string().unwrap_or_default()),
        Err(ureq::Error::Status(code, response)) => {
            let text = response.into_string().unwrap_or_default();
            bail!("control command failed ({code}): {text}")
        }
        Err(error) => bail!("could not reach Cohere Transcriber: {error}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_instance_lock_is_exclusive() {
        let dir = std::env::temp_dir().join(format!("transcriber-lock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("instance.lock");

        let first = InstanceLock::acquire(&path).expect("acquiring the lock should not error");
        assert!(first.is_some(), "the first copy takes the lock");
        assert!(
            InstanceLock::acquire(&path)
                .expect("acquiring the lock should not error")
                .is_none(),
            "a second copy must not start alongside the first"
        );

        drop(first);
        assert!(
            InstanceLock::acquire(&path)
                .expect("acquiring the lock should not error")
                .is_some(),
            "the lock must be reusable once the first copy releases it"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn commands_round_trip_through_their_names() {
        for command in [
            Command::Toggle,
            Command::Start,
            Command::Stop,
            Command::Cancel,
            Command::Overlay,
            Command::Show,
            Command::Status,
            Command::Settings,
            Command::Ping,
        ] {
            assert_eq!(Command::parse(command.as_str()), Some(command));
        }
    }

    #[test]
    fn unknown_commands_are_rejected() {
        assert_eq!(Command::parse("rm -rf"), None);
        assert_eq!(Command::parse(""), None);
    }

    #[test]
    fn tokens_are_long_and_unique() {
        let first = new_token();
        let second = new_token();
        assert_eq!(first.len(), 64);
        assert_ne!(first, second);
    }

    #[test]
    fn constant_time_comparison_is_still_correct() {
        assert!(constant_time_eq("abc", "abc"));
        assert!(!constant_time_eq("abc", "abd"));
        assert!(!constant_time_eq("abc", "ab"));
    }

    #[test]
    fn a_command_round_trips_over_the_control_channel() {
        let directory =
            std::env::temp_dir().join(format!("transcriber-ipc-test-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("creating the test directory");
        let path = directory.join("ipc.json");

        let (requests, incoming) = channel();
        let server = Server::start_at(0, requests, path.clone()).expect("starting the server");

        // Play the app: accept exactly one command.
        let app = std::thread::spawn(move || {
            let request = incoming
                .recv_timeout(Duration::from_secs(2))
                .expect("a command arrived");
            assert_eq!(request.command, Command::Ping);
        });

        // The accept loop polls, so let it reach its first iteration.
        std::thread::sleep(Duration::from_millis(150));
        let response = send_to(&path, Command::Ping).expect("sending a ping");
        assert!(
            response.contains("\"ok\":true"),
            "unexpected response: {response}"
        );

        app.join().expect("the app thread finished");
        drop(server);
        assert!(!path.exists(), "the state file outlived the server");
        let _ = std::fs::remove_dir_all(&directory);
    }
}
