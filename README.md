# atlas-150-ethertap

**Tempo bridge** · Audition tempo delays and export mixer commands.

![Atlas 150 Tempo bridge Field Radio CLAP editor with Tempo, FX slot, Delay type and Return controls](docs/screenshot.png)

[More in Delay and echo](https://github.com/offlineartisan/gedk-atlas#delay-and-echo) · [Browse all 150 plugins](https://github.com/offlineartisan/gedk-atlas)

## Background

Built from [MysteriousWolf/ethertap](https://github.com/MysteriousWolf/ethertap) (Apache-2.0) as a real-time stereo CLAP plugin (Sampler / MIDI / Utility) with an embedded software-rendered Field Radio UI, ported to pure Rust DSP using [GEDK](https://github.com/offlineartisan/gedk).

Upstream project description — Zero-audio VST3 that locks a Behringer X32 / Midas M32 mixer's internal delay tempo to DAW BPM over OSC

## Download (Linux & macOS CLAP)

Prebuilt CLAP binaries are published on the [Releases](https://github.com/offlineartisan/atlas-150-ethertap/releases) page:

- **Linux (`x86_64`)**: `atlas-150-ethertap-linux-x86_64.clap.tar.gz` — extract `atlas-150-ethertap.clap` to `~/.clap/`
- **macOS (`arm64`)**: `atlas-150-ethertap-macos-arm64.clap.tar.gz` — extract `atlas-150-ethertap.clap` bundle to `~/Library/Audio/Plug-Ins/CLAP/`

## Editor

The **Field Radio** panel uses GEDK’s native controls. Drag vertically to adjust a macro, hold Shift for finer changes, scroll to step, or right-click to restore its default.

## Build from Source

Use Rust 1.95+ and the [Atlas build kit](https://github.com/offlineartisan/gedk-atlas/tree/6544bfecb5038a3be0ee7e4e5ea670ba800785c5/build-kit) for the matching GEDK controls, DSP and fonts. From this checkout, run

```bash
git clone --depth 1 https://github.com/offlineartisan/gedk-atlas.git ../gedk-atlas
bash ../gedk-atlas/build-kit/build.sh .
```

The native CLAP file or Apple Silicon bundle is written to `dist/`. Mac builds are ad hoc signed.

## Built With

- **[GEDK](https://github.com/offlineartisan/gedk)** — Rust audio DSP and UI toolkit
- Upstream attribution and third-party notices: [NOTICES.md](./NOTICES.md)
