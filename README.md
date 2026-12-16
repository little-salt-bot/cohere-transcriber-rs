# cohere-transcriber-rs

The Cohere Transcribe desktop dictation app, rebuilt in Rust.

Press a hotkey, speak, press again. The text is typed into whatever window has focus.
Everything runs on the machine: no account, no API, no network after the model is
downloaded once.

This is a port of [`cohere-transcriber`](https://github.com/Na-Cly/cohere-transcriber),
which is Python and PySide6. The settings file, the replacement rules and the model
are the same, so a config from the Python app loads here unchanged.

**Status: the engine, the text layer and the GUI work.** See [PLAN.md](PLAN.md) for
what each part covers. The first launch downloads the model graphs and shows the
progress in the overlay status line:

```bash
cargo build --release --features tray                  # what the releases ship

./target/release/transcriber                           # floating overlay
./target/release/transcriber settings                  # settings window, 5 tabs
./target/release/transcriber mics                      # list input devices
./target/release/transcriber type "hello there"        # type into the focused window
./target/release/transcriber toggle                    # start / stop the running app
./target/release/transcriber status                    # its state, as JSON
./target/release/transcriber models                    # fetch the graphs, one time
./target/release/transcriber transcribe clip.wav       # print the text
TRANSCRIBER_TIMINGS=1 ./target/release/transcriber transcribe clip.wav   # stage times on stderr
```

Nothing has to be configured. Opening either window starts the download of the two
large graphs (about 630 MB) into the platform config directory and checks each against
a pinned SHA-256. `transcriber models` does the same from a terminal:

- Linux `~/.config/cohere-transcriber/models`
- macOS `~/Library/Application Support/cohere-transcriber/models`
- Windows `%APPDATA%\cohere-transcriber\models`

The 165 KB front-end graph and the token table are **embedded in the binary**, so they
need no download and no file beside the executable. The download is shared: the overlay
runs it once, and `transcribe` runs the same fetch on demand. Until it finishes, the
overlay status line reads `Downloading 1/2 • 42%` and the Start button waits.

`TRANSCRIBER_MODEL_DIR` overrides the directory when the graphs already exist somewhere,
for example another model export. `TRANSCRIBER_NO_DOWNLOAD=1` forbids network access;
a missing graph then fails with an explanation instead of a 630 MB download.
`TRANSCRIBER_VOCAB` overrides the embedded token table, which is only needed if the
graphs come from a different model.

Where the download comes from is data, not code. The URL and checksums live in
`assets/model-manifest.json`, which is compiled in as the default:

| Variable | Effect |
| --- | --- |
| `TRANSCRIBER_MODEL_URL` | Replaces only `base_url`. Use it when a release moves or you add a mirror. File names and checksums stay pinned. |
| `TRANSCRIBER_MODEL_MANIFEST` | Replaces the whole manifest with a JSON file. Use it for a different model, which also needs `TRANSCRIBER_VOCAB`. |

A manifest is validated before use: `https`/`http` base URL, plain file names (no
`..` or separators), unique names, and a 64-character hex SHA-256 plus exact byte size
per graph. A manifest that lists `features.onnx` is rejected, because that graph is
embedded.

## What works today

| Piece | State |
| --- | --- |
| Settings file, same field names and defaults as `config.py` | done, tested |
| Replacement engine, same rules and semantics as `replacements.py` | done, differential-tested against the Python engine |
| Decoder prompt, same ids as `AutoProcessor.apply_transcription_request` | done, tested |
| Token decode from `assets/vocab.txt` | done, tested |
| WAV input, any rate or channel count, to 16 kHz mono | done, tested |
| ONNX inference: features, encoder, cached decoder | done, verified against the Python reference transcript |
| Model fetch on demand, SHA-256 pinned, works with no env vars | done |
| Linux, Windows and macOS binaries from CI | done, on every push and tag. Windows ships an installer plus a portable zip; all three are executed in CI, not just linked |
| macOS binary | done, on every push and tag |
| Microphone capture, 16 kHz mono, device pick by name with fallback to default | done, `cpal` behind the `audio` feature. Device stays on its own thread because `cpal::Stream` is not `Send` |
| Dictation session state machine: toggle records, toggle transcribes, cancel discards | done, `session.rs`. Runs the replacement rules on the transcript and reports levels for the meter |
| Settings GUI, five tabs matching `settings_dialog.py` plus a Files tab | done, eframe/egui behind the `gui` feature. Actions that need an unbuilt subsystem render disabled with a note instead of doing nothing |
| Floating overlay: states, 16-bar meter, transcript, override and AI badges, drag to move, position remembered | done, second process, transparent and always-on-top |
| Tray icon and menu: show, settings, permissions, quit | done, behind the `tray` feature, which is what the releases ship. On macOS it is a menu-bar status item and the app has no Dock icon |
| macOS app bundle: `Cohere Transcriber.app` with `LSUIElement`, plus an **Add to Applications** button in Settings | done, `bundle.rs`; `transcriber bundle <dir>` builds the same bundle |
| Whole-file transcription: WAV in, text file out, 30 s chunks cut on quiet points, progress and cancel | done, Files tab, `batch.rs` |
| Text injection, keystrokes or clipboard paste, chosen by `auto` on length/unicode/newlines | done, `enigo` + `arboard` behind the `inject` feature. Clipboard is restored 250 ms after the paste |
| Global hotkeys, rebound from the settings dialog | done, `global-hotkey`, in-process like the Python app |
| Control channel: loopback HTTP, bearer token in a 0600 file, `toggle`/`start`/`stop`/`cancel`/`status`/`ping` | done, hand-rolled server, no HTTP dependency. Round-trip is unit-tested |
| Single instance: a second launch forwards `show` to the running copy and exits | done, decided by whether the control channel answers |
| Postprocess chat pass | owed |

## Requirements

- Rust 1.80 or newer (`rustup` is the easy path).
- Linux only: `pkg-config` and `libasound2-dev` when building the `audio` feature.
- Linux runtime: glibc 2.38 and GLIBCXX 3.4.31 or newer. That means Ubuntu 24.04+,
  Debian 13+, Fedora 39+. Older distros (Ubuntu 22.04, Debian 12) fail to start or
  fail to link. The floor comes from the prebuilt ONNX Runtime static library, which
  was compiled with GCC 13; it is not something this crate controls. See
  `PLAN.md`, "The Linux floor", for what would be needed to lower it.
- macOS: 13.4 (Ventura) or newer. The prebuilt ONNX Runtime is compiled for that
  deployment target, and the CI sets `MACOSX_DEPLOYMENT_TARGET=13.4` to match.
  The release is `transcriber-macos-arm64.zip`, holding `Cohere Transcriber.app`.
  Unzip it, drag the app to Applications, or open Settings and click **Add to
  Applications**. The app runs in the menu bar only: no Dock icon.
  `./target/release/transcriber bundle <dir>` builds the same bundle locally.
- Windows: 10 version 1903 or newer. The released `transcriber.exe` is a **windowed**
  program: double-clicking it opens the overlay and a tray icon, and no console. It
  therefore has no terminal output, so the subcommands in the block above are Linux
  and macOS tools. A panic is written to `%APPDATA%\cohere-transcriber\crash.log`,
  since there is no console to print it.
- Windows: **use the installer** (`transcriber-setup-<version>.exe`). It installs the
  exe and its runtime DLLs into one directory, adds a Start Menu shortcut, and can
  start the app at sign-in. It needs no admin rights by default. The portable zip
  stays available and holds the same files loose.
- Windows: the runtime is bundled, so no Redistributable install is needed. The exe
  imports seven CRT DLLs (`msvcp140`, `msvcp140_1`, `msvcp140_2`, `concrt140`,
  `vccorlib140`, `vcruntime140`, `vcruntime140_1`). They must sit beside the exe:
  app-local deployment does not search subdirectories. `DirectML.dll` comes from the
  OS, so bare Server SKUs without that component cannot load the model. See
  `PLAN.md`, "The Windows runtime".
- About 700 MB of disk for the model graphs, plus 2 GB for `target/`.

## Inference model

The graphs are the ones the Android app already ships and verifies, exported from
`CohereLabs/cohere-transcribe-2.0-nano`:

| Graph | Input | Output |
| --- | --- | --- |
| `features.onnx` | `waveform[1,N]` | `input_features`, `attention_mask` |
| `encoder_int8.onnx` | features, mask | `encoder_hidden`, `encoder_mask` |
| `decoder_cached_int8.onnx` | one token, encoder state, 8 cache tensors | logits, 8 cache tensors |

The front end (preemphasis, STFT, mel, log, mean/variance) lives inside
`features.onnx`, so no DSP is reimplemented in Rust.

## Verified numbers

10.02 s FLEURS clip, 8-core x86 CPU, int8 graphs, ONNX Runtime through this crate:

| Stage | Time |
| --- | --- |
| features | 0.02 s |
| encoder | 0.82 s |
| decoder | 1.15 s, 41 steps |
| total | 2.00 s |

That is 0.20x real time. The output matches the fp32 `transformers` reference character
for character, and three consecutive runs produced byte-identical text.

The figure above is from an 8-core machine. Measured on a 4-core i5-4570T with no GPU,
using the released v0.2.0 binary and 33.05 s of concatenated LibriSpeech audio:

| Run | Wall | Rate |
| --- | --- | --- |
| first (includes model load) | 16.90 s | 1.96x real time |
| second | 13.96 s | 2.37x real time |

Both runs produced the same text. Core count dominates this number, so quote the machine
with the measurement.

## Text replacement

Rules live in `settings.json` and are the same six fields the Python app uses:
`source`, `replacement`, `enabled`, `case_sensitive`, `whole_word`, `is_regex`.

- Literal rules run as one pass, longest phrase first, so `cohere transcribe nano`
  beats `cohere` and no rule rewrites another rule's output.
- Regex rules then run in the order you listed them. `\1` and `\g<name>` work, and so
  does the native `$1`.
- A rule that fails to compile is skipped, never fatal: a bad rule must not lose a
  dictation.

Check a rule set without touching a microphone:

```bash
echo "open cohere transcribe new line done" | ./target/release/transcriber replace
```

## Whole-file transcription

Settings → **Files** takes a recording and writes the transcript to the file you pick.
It runs in the app, not the console, so it works on Windows where the released exe has
no terminal.

- **Input is WAV**, any sample rate or channel count. MP3, M4A and the rest need a
  decoder this crate does not carry; convert first:
  `ffmpeg -i talk.mp3 talk.wav`
- **Long recordings are chunked.** The model reads about 30 s at a time, so the file
  is cut into 30 s pieces. Each cut lands on the quietest 100 ms within 2 s of the
  boundary, which stops a word being sliced in half at a fixed grid line. The pieces
  are joined with a space, so the text reads as one transcript. Dictation uses the
  same chunker, so a long dictation cannot exhaust memory in one encoder pass.
- **Progress is per chunk**, `Chunk 4 of 29 · 13%`, and Cancel stops after the chunk in
  flight. A cancelled run writes nothing.
- **The model loads once** for the whole file, not per chunk.
- **The output is written atomically**: it lands as `<name>.part` and is renamed when
  the last chunk is done, so an interrupted run cannot leave a short file that looks
  finished.

Measured on this box (8 cores, int8 graphs): 95 s of speech became 4 chunks and 1,336
characters in about 40 s, and a 14.5-minute recording is 29 chunks.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `failed to load ONNX Runtime` | no prebuilt runtime for this platform | build with `--features onnx` on a supported target, or set `ORT_DYLIB_PATH` |
| `Model download failed` in the overlay | network blocked or the checksum did not match | hover the status line for the reason; `transcriber models` retries |
| `cargo build` fails on `alsa-sys` | missing ALSA headers (Linux) | `sudo apt install pkg-config libasound2-dev` |
| `unrecognized subcommand` | old binary | `cargo install --path .` |

When the app crashes or a dictation gives the wrong text, save a diagnostics file
and send it with the report. Settings -> Permissions -> **Save Diagnostics…**, or
from a terminal:

```bash
transcriber logs --save            # writes transcriber-diagnostics-<stamp>.txt to the Desktop
transcriber logs                   # prints the same report to stdout
```

The report holds the version, the model files, the recent log, and the newest
macOS crash report. It never holds the API key. The macOS release named
`transcriber-macos-arm64-debug.zip` carries debug symbols, so its crash reports
name the crashing function.

## Development

```bash
cargo test --no-default-features    # logic only, no ONNX download
cargo test                          # everything
cargo clippy --all-targets
```

The replacement engine is tested differentially: `scripts/gen_replace_fixtures.py`
runs the Python implementation over a case list and writes
`tests/fixtures/replace_cases.json`, which `tests/replace.rs` asserts against. If the
port drifts, that test fails and prints the input, the expected text and the actual
text.
