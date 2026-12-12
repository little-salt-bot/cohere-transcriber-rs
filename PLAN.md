# PLAN

Port of the Python/PySide6 desktop app to Rust, one binary per OS.

Feature parity is the goal, not a redesign. Where the Python app and this one differ,
the difference is listed here with the reason.

## Milestones

| ID | Deliverable | Done when | State |
| --- | --- | --- | --- |
| M0 | Logic surface: settings, replacements, prompt, vocab, WAV | `cargo test --no-default-features` green | **done** |
| M1 | ONNX inference: features, encoder, cached decoder, greedy loop | transcript equals the Python reference on the FLEURS clip | **done** |
| M2 | Microphone capture and the push-to-talk session state machine | a press records, a second press transcribes | owed |
| M3 | Text injection into the focused window | text lands in a terminal on all three OSes | owed |
| M4 | Overlay window, tray icon, settings GUI | the five settings tabs exist with the same fields | owed |
| M5 | Global hotkeys, IPC control, single instance | `transcriber toggle` drives the running GUI | owed |
| M6 | Postprocess chat pass | off by default; same fields as `PostProcessConfig` | owed |
| M7 | Release: signed-off binaries for Linux, Windows, macOS | one press-record-paste cycle per OS | owed |

## Decisions

**ONNX Runtime, not a Candle port.** The Python app runs `transformers` with torch. The
graphs the Android app ships are exported from the same weights and already verified
against the fp32 reference, so `ort` gets parity in one day instead of a hand port of
24 encoder layers. Cost: the runtime is a native library, fetched at build time. The
earlier `~/cohere-v2t` scaffold planned the Candle port and stalled on it.

**The settings file is the API.** `Settings` mirrors `config.py` field for field, so a
file written by either app loads in the other. The GUI edits this struct; there is no
second source of truth.

**Replacement parity is tested differentially, not by eye.** The Python engine
generates the expected output for a case list; the Rust test asserts against it.

## Divergences from the Python app

1. **Regex group syntax.** Python's `match.expand` wants `\1`; Rust's `expand` wants
   `$1`. Both are accepted here, so existing rules keep working.
2. **Nested-quantifier guard.** `replacements.py` refuses a regex like `(a+)+` because
   Python can backtrack catastrophically. Rust's `regex` is linear-time and cannot, so
   the rule is accepted. Behaviour for a portable rule set is unchanged.
3. **Model runtime.** Python runs fp32 through torch; this runs int8 ONNX graphs. The
   int8 output was verified identical to fp32 on the reference clip, and it is what the
   phone already ships.

## Not done, and what it needs

- **Microphone capture** (`cpal`): device enumeration by name for `microphone_name`,
  resample to 16 kHz, and the stop-file handshake the session needs.
- **Injection** (`enigo` for keystrokes, clipboard paste fallback): `injection_method`
  chooses, and `append_trailing_space` is applied here, not before.
- **GUI** (`eframe`/`egui`): overlay window (always-on-top, transparent, draggable,
  opacity), tray menu, and the settings dialog with the same five tabs.
- **Hotkeys** (`global-hotkey`): this is a deliberate departure from the
  `rust-cross-platform-app` skill's OS-owned-hotkey rule. The Python app owns its
  hotkeys in-process and rebinds them from the settings dialog, so parity needs
  `global-hotkey`.
- **IPC**: loopback TCP with the token file, same commands as `transcriber-ctl`
  (`status`, `start`, `stop`, `toggle`, `cancel`, `reload`).
- **Model download**: fetch the four artifacts from the
  `dictation-handset-models` release into the config dir, with a progress line.

## Ceilings worth naming

- Linear resampling has no anti-alias filter. Fine for speech into 16 kHz; `rubato` is
  the upgrade if a 48 kHz capture ever sounds harsh.
- `\b` in the replacement engine is an ASCII word boundary, inherited from the Python
  implementation. Non-Latin triggers need a different guard.
- The decoder loop is greedy with a 260-step cap, matching the Python path. No
  beam search, no timestamps — the Python app does not expose them either.
