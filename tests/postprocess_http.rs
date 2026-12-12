//! End-to-end HTTP test for the AI cleanup pass.
//!
//! The unit tests in `src/postprocess.rs` swap in a mock transport, which is the right
//! way to test the parsing and the failure paths — but a mock also bypasses `ureq`
//! completely. This file drives a real `TcpListener` and a real request, so a
//! regression in the HTTP layer (a header `ureq` dropped, a URL it normalised, a body
//! it refused) fails here instead of in a user's dictation.

use cohere_transcriber_rs::config::PostProcessConfig;
use cohere_transcriber_rs::postprocess::PostProcessor;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::mpsc;

/// One canned reply: status line, JSON body, and the request that arrived.
struct Reply {
    status: u16,
    body: String,
}

/// Serve exactly one request on a loopback port and report what it looked like.
///
/// Returns the base URL to point the pass at, plus a receiver that yields the raw
/// request once the connection has been read.
fn serve_once(reply: Reply) -> (String, mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = mpsc::channel();

    std::thread::spawn(move || {
        let Ok((stream, _)) = listener.accept() else {
            return;
        };
        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));

        // Request line and headers.
        let mut head = String::new();
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    head.push_str(&line);
                    if line == "\r\n" || line == "\n" {
                        break;
                    }
                }
                Err(_) => break,
            }
        }

        // Body, sized by Content-Length so the read does not block.
        let length = head
            .lines()
            .find_map(|line| {
                let lower = line.to_ascii_lowercase();
                lower
                    .strip_prefix("content-length:")
                    .and_then(|rest| rest.trim().parse::<usize>().ok())
            })
            .unwrap_or(0);
        let mut body = vec![0u8; length];
        if length > 0 {
            use std::io::Read;
            let _ = reader.read_exact(&mut body);
        }

        let _ = tx.send(format!("{head}{}", String::from_utf8_lossy(&body)));

        let mut stream = stream;
        let response = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            reply.status,
            if reply.status < 400 { "OK" } else { "Error" },
            reply.body.len(),
            reply.body
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    });

    (format!("http://127.0.0.1:{port}/v1"), rx)
}

fn config_for(base_url: &str) -> PostProcessConfig {
    let mut config = PostProcessConfig {
        enabled: true,
        preset: "custom".to_string(),
        style: "openai".to_string(),
        base_url: base_url.to_string(),
        model: "test-model".to_string(),
        timeout_s: 5.0,
        ..Default::default()
    };
    config.validate();
    config
}

#[test]
fn a_real_request_reaches_the_endpoint_and_the_cleaned_text_comes_back() {
    let (base_url, received) = serve_once(Reply {
        status: 200,
        body: r#"{"choices":[{"message":{"content":"Hello, there."}}]}"#.to_string(),
    });

    let config = config_for(&base_url);
    let processor = PostProcessor::new(&config);
    let result = processor.process("hello there", &[]);

    assert!(
        result.error.is_none(),
        "the pass should not report an error, got {:?}",
        result.error
    );
    assert_eq!(result.text, "Hello, there.");
    assert!(result.changed);

    let request = received
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("the server never saw a request; the pass did not reach the wire");

    // The path and method the OpenAI shape requires.
    assert!(
        request.starts_with("POST /v1/chat/completions"),
        "unexpected request line: {}",
        request.lines().next().unwrap_or("")
    );
    // The model id has to survive into the body, or every hosted endpoint 404s.
    assert!(
        request.contains("\"model\":\"test-model\""),
        "the model id is missing from the body"
    );
    // The dictation is wrapped so the model can tell it apart from instructions.
    assert!(
        request.contains("<dictation>\\nhello there\\n</dictation>"),
        "the dictation was not wrapped in its tag"
    );
}

#[test]
fn a_500_from_a_real_socket_still_returns_the_raw_transcript() {
    let (base_url, _received) = serve_once(Reply {
        status: 500,
        body: r#"{"error":{"message":"model exploded"}}"#.to_string(),
    });

    let config = config_for(&base_url);
    let processor = PostProcessor::new(&config);
    let result = processor.process("hello there", &[]);

    assert_eq!(
        result.text, "hello there",
        "a server error must never cost the words"
    );
    assert!(!result.changed);
    let error = result.error.expect("an error should be reported");
    assert!(error.contains("500"), "got {error}");
    assert!(
        error.contains("model exploded"),
        "the server's own message should reach the user: {error}"
    );
}

#[test]
fn a_refused_connection_is_reported_without_panicking() {
    // Bind then drop, so the port is almost certainly closed by the time we call.
    let port = {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };

    let config = config_for(&format!("http://127.0.0.1:{port}/v1"));
    let processor = PostProcessor::new(&config);
    let result = processor.process("hello there", &[]);

    assert_eq!(result.text, "hello there");
    assert!(result.error.is_some(), "a dead endpoint should be reported");
}
