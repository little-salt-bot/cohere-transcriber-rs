# PLAN

Port of the Python/PySide6 desktop app to Rust, one binary per OS.

Feature parity is the goal, not a redesign. Where the Python app and this one differ,
the difference is listed here with the reason.

## Milestones

| ID | Deliverable | Done when | State |
| --- | --- | --- | --- |
| M0 | Logic surface: settings, replacements, prompt, vocab, WAV | `cargo test --no-default-features` green | **done** |
| M1 | ONNX inference: features, encoder, cached decoder, greedy loop | transcript equals the Python reference on the FLEURS clip | **done** |
| M2 | Microphone capture and the push-to-talk session state machine | a press records, a second press transcribes | **done**; the model is loaded once and warmed at startup. A long recording is cut into 30 s chunks, as whole-file work already is |
| M3 | Text injection into the focused window | text lands in a terminal on all three OSes | **done**; `transcriber type "..."` checks it without the GUI |
| M4 | Overlay window, tray icon, settings GUI | the five settings tabs exist with the same fields | **done**; macOS uses a menu-bar status item and no Dock icon |
| M4.5 | Whole-file transcription: WAV in, text file out | a 14.5-minute recording becomes one transcript, chunked | **done**; sixth tab, `batch.rs`. WAV only: no MP3 decoder |
| M5 | Global hotkeys, IPC control, single instance | `transcriber toggle` drives the running GUI | **done** |
| M6 | Postprocess chat pass | off by default; same fields as `PostProcessConfig` | **done**; the Test button is the only end-to-end check so far |
| M6.5 | Permission reporting and OS settings links | `transcriber permissions` reports the real state and exits non-zero when not ready | **done**; macOS Accessibility path is unverified on this Linux box |
| M7 | Release: signed-off binaries for Linux, Windows, macOS | one press-record-paste cycle per OS | All three build and run in CI; see the floor notes below |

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
  opacity), tray menu, and the settings dialog with the same five tabs plus a
  Files tab that has no Python counterpart (whole-file transcription).
  **Settings dialog and overlay are done.** They run as two processes, not two
  viewports, because the settings file is already the contract between processes;
  that keeps the overlay alive when the dialog closes.
- **Tray** (`tray-icon`, behind the `tray` feature): a status icon whose ring and
  corner dot follow the session state, pulsing every 550 ms while listening, with the
  same menu as the Qt app. The tray handle is not `Send` and on Linux owns a GTK
  widget, so the icon and the menu live on one dedicated thread and the app talks to
  it over two channels. Linux needs `libgtk-3-dev` and `libayatana-appindicator3-dev`
  at link time, so the feature is opt-in: a headless box and the logic tests never
  build GTK, and the release job passes `--features tray`.
- **Permissions** (`permissions.py` -> `src/permissions.rs`): the probe opens the
  default input, builds a stream in the device's own sample format, and reads one
  block. Reading is the point: opening alone does not exercise (or prompt for)
  capture on macOS CoreAudio or Linux PipeWire. **No new dependency** — the Windows
  check shells out to `reg query` for both `ConsentStore` toggles, and the macOS
  Accessibility check declares `AXIsProcessTrusted` with a plain `extern "C"` against
  the ApplicationServices framework instead of pulling in objc2. A failure keeps its
  reason, and a missing device is `Unavailable` rather than `Denied`, because sending
  a user to a privacy pane does not fix an unplugged microphone.
- **Postprocess** (`ureq`, already in the tree): `openai` and `anthropic` request
  shapes, ten provider presets, and a plausibility filter that throws away a model
  that answered the dictation instead of cleaning it. Every failure returns the raw
  transcript, so a dead endpoint costs a cleanup, never a dictation.
- **Hotkeys** (`global-hotkey`): this is a deliberate departure from the
  `rust-cross-platform-app` skill's OS-owned-hotkey rule. The Python app owns its
  hotkeys in-process and rebinds them from the settings dialog, so parity needs
  `global-hotkey`.
- **IPC**: loopback TCP with the token file, same commands as `transcriber-ctl`
  (`status`, `start`, `stop`, `toggle`, `cancel`, `reload`).
- **Remote diagnostics (deferred 2026-12-12).** Goal: a key the user pastes in, plus
  `transcriber upload-logs` that zips a diagnostic bundle and POSTs it to our endpoint;
  a GUI button later, when the GUI exists. Two blockers were identified first: the crate
  has **no file logging at all** (everything is `eprintln!` to stderr), and there is no
  GUI to hang a button on. Security decisions already agreed:
  - A dictation app's logs are private speech. Default bundle excludes transcript text,
    audio, and file paths -- only version, OS/arch, settings with secrets stripped,
    model state, and error lines. The user must be able to inspect the zip first.
  - Ingest endpoint is **write-only**. A leaked key can upload, never read. Keys stored
    as SHA-256 hashes server-side, never plaintext; per-key rate limit and max size.
  - Open questions when this resumes: endpoint name (proposed `logs.nacly.net`) and
    whether transcripts are ever included (proposed: never).

- **Model download**: done. `src/models.rs` embeds the 165 KB front-end graph and the
  token table, then downloads the large graphs named by `assets/model-manifest.json`
  from a public release into the platform config directory. Each download is written
  through a `.part` file and checked against a pinned SHA-256, so a truncated transfer
  cannot masquerade as a complete graph. `TRANSCRIBER_NO_DOWNLOAD=1` forbids network
  access; `TRANSCRIBER_MODEL_URL` swaps the base URL; `TRANSCRIBER_MODEL_MANIFEST` swaps
  the whole manifest for a different model. The manifest is validated before use,
  including rejecting file names that would escape the model directory.

## macOS: was blocked, now links

The link used to fail:

```text
Undefined symbols for architecture arm64:
  "___isPlatformVersionAtLeast", referenced from:
      onnxruntime::coreml::util::CoreMLVersion() in libort_sys-*.rlib(host_utils.mm.o)
```

Cause: ONNX Runtime's prebuilt macOS archive is compiled against a newer compiler-rt
than the one the Rust toolchain links. Its CoreML objects call the version-availability
builtin, which the linked compiler-rt does not define.

`MACOSX_DEPLOYMENT_TARGET` was never the problem. Raising it from 11.0 to 13.4 and 14.0
removed the per-object "built for newer macOS" warnings but not the undefined symbol.

Fix, in `src/lib.rs`: define the symbol.

```rust
#[cfg(target_os = "macos")]
#[no_mangle]
pub extern "C" fn __isPlatformVersionAtLeast(_p: u32, _a: u32, _b: u32, _c: u32) -> i32 { 0 }
```

Mach-O prepends an underscore to C symbols, so `__isPlatformVersionAtLeast` in Rust
becomes the exact `___isPlatformVersionAtLeast` the archive references. Returning 0
reports every version-gated CoreML API as unavailable, which is correct: this crate
links the CPU provider and never registers the CoreML execution provider.

macOS is gated in CI and executed there (`--version`, `show`, `replace`), not just
linked. Deployment target stays 13.4 to match the ONNX Runtime archive.

Caveat worth keeping: the value is not load-bearing today because CoreML is never
requested. If a CoreML execution provider is ever added, this shim must be replaced by
linking a compiler-rt that actually defines the symbol.

## The Linux floor

Measured on the published Linux binary: `GLIBC_2.38`, `GLIBCXX_3.4.31`. Both come
from the prebuilt ONNX Runtime static library, not from this crate.

What was tried, and why each failed:

| Approach | Result |
| --- | --- |
| `x86_64-unknown-linux-musl` | `ort-sys: no prebuilt binaries available for target x86_64-unknown-linux-musl`. ONNX Runtime ships glibc builds only. |
| zigbuild, glibc 2.17, shared libstdc++ | Link fails: `std::filesystem::_M_append(string_view)`, `std::__once_call`, `std::istream::read` |
| zigbuild, glibc 2.17, `-static-libstdc++` | Same undefined C++ symbols; zig links libc++, which is ABI-incompatible with ORT's libstdc++ build |
| Container, `ubuntu:22.04` (GCC 11) | Link fails: `_M_replace_cold` needs GLIBCXX_3.4.31, GCC 11 provides 3.4.29 |

Conclusion: the floor is set by the ONNX Runtime binary. The only way to lower it is
to build ONNX Runtime from source with an older toolchain (`--disable-coreml` is also
the macOS fix). That is roughly an hour of build plumbing and a permanent maintenance
cost on every ORT upgrade. Not done yet.

The CI pins `ubuntu-24.04` instead of `ubuntu-latest` so a runner migration cannot
silently raise the floor of a published binary.

Note: switching `ort` to `tls-rustls` removed OpenSSL from the build graph entirely.
`ort`'s default features enable `tls-native`, which pulls `native-tls` -> `openssl-sys`
for a dependency that only downloads the ONNX Runtime archive at build time.

## The Windows runtime

Measured from the published `.exe` with `dumpbin /dependents`:

| Import | Kind | Shipped? |
| --- | --- | --- |
| `MSVCP140.dll`, `MSVCP140_1.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll` | VC++ runtime | Yes, app-local in the zip |
| `api-ms-win-crt-*.dll` | Universal CRT | OS component, Windows 10+ |
| `DirectML.dll`, `d3d12.dll`, `dxgi.dll` | ONNX Runtime DirectML EP | OS component, Windows 10 1903+ |
| `KERNEL32`, `SHELL32`, `OLE32`, `ADVAPI32`, `SETUPAPI`, `dbghelp`, `bcryptprimitives` | Windows | OS components |

`+crt-static` cannot remove the VC++ runtime imports. Tried it; the link fails:

```text
libort_sys-*.rlib(parser.obj) : error LNK2001: unresolved external symbol __imp_strtol
libort_sys-*.rlib(re2.obj) : error LNK2001: unresolved external symbol __imp_strtol
libort_sys-*.rlib(thread_utils.obj) : error LNK2001: unresolved external symbol __imp_tolower
libort_sys-*.rlib(env.cc.obj) : error LNK2019: unresolved external symbol __imp__wsopen_s
```

The `__imp_` prefix means ONNX Runtime's objects expect those symbols as DLL imports.
Its prebuilt archive is compiled `/MD`, so a static CRT has no import thunk to give
them. The runtime requirement belongs to ONNX Runtime, exactly like the Linux glibc
floor, and the same conclusion applies: only an ORT rebuilt from source would change it.

Instead the Windows artifact ships the redistributable DLLs beside the exe
(`msvcp140`, `msvcp140_1`, `vcruntime140`, `vcruntime140_1`). App-local deployment
needs no admin install. The CI step fails if any of the four is missing.

Minimum target: **Windows 10 1903 or later**, for the Universal CRT and `DirectML.dll`.
Server SKUs without the DirectML component will not load the model.

Windows is now *executed* in CI, not just linked: `--version`, `show` (exercises the
`%APPDATA%` config path) and `replace` (regex engine on stdin) all run.

## macOS: menu bar only, and a real app bundle

A bare binary has no Info.plist. Finder cannot open it from Applications, and
macOS shows it in the Dock. The release is now `Cohere Transcriber.app`:
`bundle.rs` writes `Contents/MacOS/transcriber` and an Info.plist with
`LSUIElement` set. `transcriber bundle <dir>` builds it in CI and locally, and
the Settings window has an **Add to Applications** button that writes the
bundle under `/Applications` (falling back to `~/Applications`).

The activation policy is also set at runtime in `gui::hide_dock_icon`, so a
loose `transcriber` launched from a terminal has no Dock icon either.

The status item needs the macOS main thread: `tray-icon` returns
`Error::NotMainThread` from any other thread, which is why the tray never
appeared on macOS. The tray state now lives in a thread-local on macOS and the
overlay calls `tray::pump()` once per frame. Linux and Windows keep their own
tray thread.

## Startup and long dictations

The startup warmup and a dictation that stops first used to load the same
three graphs at the same time. `engine()` now serialises the load with a mutex,
so the second caller waits instead of loading twice. The overlay shows the
amber **Loading model...** state while the warmup runs.

`transcribe_samples` now cuts audio at 30 s with `batch::plan_cuts` and joins
the pieces. A long dictation previously reached the encoder as one tensor,
which both mishears it and can exhaust memory in encoder attention.

## Ceilings worth naming

- Linear resampling has no anti-alias filter. Fine for speech into 16 kHz; `rubato` is
  the upgrade if a 48 kHz capture ever sounds harsh.
- `\b` in the replacement engine is an ASCII word boundary, inherited from the Python
  implementation. Non-Latin triggers need a different guard.
- The decoder loop is greedy with a 260-step cap, matching the Python path. No
  beam search, no timestamps — the Python app does not expose them either.

## Verifying the GUI without a monitor

The window is checkable on a headless box, and a compile check is not enough. This
found four real defects (a dead tray menu item, an unreachable `rule.enabled`, a
table that only used half the dialog, and a note claiming the IPC server was
unbuilt) that `cargo build` passes happily.

Start a virtual X server, launch the tab you want, grab one frame:

    Xvfb :99 -screen 0 1400x900x24 +extension GLX +render -noreset
    DISPLAY=:99 ./target/debug/transcriber settings --tab replacements
    ffmpeg -f x11grab -video_size 1400x900 -i :99 -frames:v 1 -y /tmp/tab.png

Run the first two in the background. Then read the PNG. `--tab` exists for this
and for the tray's "Check Permissions..." item, which needs to open a specific tab
anyway.

Measure the image, do not only look at it. A vision read of small antialiased text
is unreliable: it reported "Cohere Trar" for a cell that held "Cohere Transcribe".
Counting the rightmost inked pixel per band is what proved the table had not
stretched. `Grid` sizes columns to content and ignores `desired_width`; use
`add_sized` rows when a column must fill.

No window manager runs, so the window maps at the top-left and the whole screen is
safe to grab. The overlay is a second process and sits at the bottom; ignore it, or
crop to `0,0,900,645` for the settings window alone.
