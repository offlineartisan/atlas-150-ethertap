# atlas-150-ethertap

**Tempo bridge** · Audition tempo delays and export mixer commands.

![Atlas 150 Tempo bridge CLAP editor with Tempo, FX slot, Delay type and Return controls](docs/screenshot.png)

[More in Delay and echo](https://github.com/offlineartisan/gedk-atlas#delay-and-echo) · [Browse all 150 plugins](https://github.com/offlineartisan/gedk-atlas)

## Background

Built from [MysteriousWolf/ethertap](https://github.com/MysteriousWolf/ethertap) (Apache-2.0) as a real-time stereo CLAP plugin (Sampler / MIDI / Utility) with an embedded software-rendered Arcade Phosphor UI, ported to pure Rust DSP using [GEDK](https://github.com/offlineartisan/gedk).

Upstream project description — Zero-audio VST3 that locks a Behringer X32 / Midas M32 mixer's internal delay tempo to DAW BPM over OSC

## Download (Linux & macOS CLAP)

Prebuilt CLAP binaries are published on the [Releases](https://github.com/offlineartisan/atlas-150-ethertap/releases) page:

- **Linux (`x86_64`)**: `atlas-150-ethertap-linux-x86_64.clap.tar.gz` — extract `atlas-150-ethertap.clap` to `~/.clap/`
- **macOS (`arm64`)**: `atlas-150-ethertap-macos-arm64.clap.tar.gz` — extract `atlas-150-ethertap.clap` bundle to `~/Library/Audio/Plug-Ins/CLAP/`

## Build from Source

Requires Rust (edition 2024) and [GEDK](https://github.com/offlineartisan/gedk):

```bash
ATLAS_DEVICE_ID=150 cargo build --release --no-default-features --features clap
```

On Linux, copy `target/release/libatlas_150_ethertap.so` to `atlas-150-ethertap.clap`.
On macOS, package `target/release/libatlas_150_ethertap.dylib` into `atlas-150-ethertap.clap/Contents/MacOS/atlas-150-ethertap`.

## Built With

- **[GEDK](https://github.com/offlineartisan/gedk)** — Rust audio DSP and UI toolkit
- Upstream attribution and third-party notices: [NOTICES.md](./NOTICES.md)
