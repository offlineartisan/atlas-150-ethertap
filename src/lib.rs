//! One DSP implementation for Workbench, CLAP and VST3.
#[path = "../authoring/common.rs"]
pub mod common;
#[path = "../authoring/console.rs"]
pub mod console;
#[path = "../authoring/convolution.rs"]
pub mod convolution;
#[path = "../authoring/extensions.rs"]
pub mod extensions;
#[path = "../authoring/fm_bank.rs"]
pub mod fm_bank;
#[path = "../authoring/fx_live.rs"]
pub mod fx;
#[path = "../authoring/fx_more.rs"]
pub mod fx_more;
#[path = "../authoring/fx_upstream.rs"]
pub mod fx_upstream;
#[path = "../authoring/guitar_ml.rs"]
pub mod guitar_ml;
#[path = "../authoring/history.rs"]
pub mod history;
#[path = "../authoring/klon.rs"]
pub mod klon;
#[path = "../authoring/lab_live.rs"]
pub mod lab;
#[path = "../authoring/lab_acid.rs"]
pub mod lab_acid;
#[path = "../authoring/lab_maps.rs"]
pub mod lab_maps;
#[path = "../authoring/lab_midi.rs"]
pub mod lab_midi;
#[path = "../authoring/lab_patterns.rs"]
pub mod lab_patterns;
#[path = "../authoring/lab_repeat.rs"]
pub mod lab_repeat;
#[path = "../authoring/lab_resonator.rs"]
pub mod lab_resonator;
#[path = "../authoring/lab_spectral.rs"]
pub mod lab_spectral;
#[path = "../authoring/lab_uppercut.rs"]
pub mod lab_uppercut;
#[path = "../authoring/opl.rs"]
pub mod opl;
#[path = "../authoring/scala.rs"]
pub mod scala;
#[path = "../authoring/sf2.rs"]
pub mod sf2;
#[path = "../authoring/sfz.rs"]
pub mod sfz;
#[path = "../authoring/stereo.rs"]
pub mod stereo;
#[path = "../authoring/synth_live.rs"]
pub mod synth;
#[path = "../authoring/synth_models.rs"]
pub mod synth_models;
#[path = "../authoring/transcribe.rs"]
pub mod transcribe;
#[path = "../authoring/wave_file.rs"]
pub mod wave_file;

pub use gedk_fx_audio::atlas::{lorenz, nam, pads, rate_bridge, sideband, sine, telecom, tract};
pub mod assets;
#[path = "../authoring/clip_io.rs"]
mod clip_io;
#[cfg(any(feature = "vst3", feature = "clap"))]
mod editor;
#[cfg(all(target_os = "macos", any(feature = "vst3", feature = "clap")))]
mod cocoa;
#[cfg(feature = "vst3")]
#[cfg_attr(target_os = "macos", path = "embed_macos.rs")]
mod embed;
#[cfg(any(feature = "vst3", feature = "clap"))]
mod face;
mod processor;
#[cfg(feature = "vst3")]
pub mod vst;
#[cfg(feature = "clap")]
pub mod clap;
use common::Patch;
use gedk::{audio_controls::ControlKind, prelude::Wavetable};
use std::sync::OnceLock;
use stereo::{Frame, Rack, Samples, Setting};
pub const COUNT: usize = 150;
pub const N: usize = 13;
pub struct Info {
    pub name: &'static str,
    pub instrument: bool,
    pub musical_out: bool,
    pub labels: [&'static str; N],
    pub defaults: [f32; N],
    pub steps: [i32; N],
}
enum Group {
    Synth,
    Fx,
    Lab,
}
struct Entry {
    name: &'static str,
    group: Group,
    role: &'static str,
    kind: ControlKind,
    key: u8,
    knobs: [f32; 4],
    labels: [&'static str; 4],
}
static ENTRIES: [Entry; COUNT] = include!("catalog.rs");
fn entry(id: usize) -> &'static Entry {
    &ENTRIES[id - 1]
}
fn tables() -> &'static [Wavetable] {
    static TABLES: OnceLock<Vec<Wavetable>> = OnceLock::new();
    TABLES.get_or_init(Wavetable::factory)
}
pub fn info(id: usize) -> &'static Info {
    static SPEC: OnceLock<Vec<Info>> = OnceLock::new();
    &SPEC.get_or_init(|| {
        ENTRIES
            .iter()
            .enumerate()
            .map(|(index, e)| {
                let id = index + 1;
                let m = e.kind.initial();
                let [a, b, c, d] = e.labels;
                let modes = e.kind.modes().len().saturating_sub(1);
                let [x, y, z] = e.kind.params();
                let (banks, bank, depth) = match e.role {
                    "ir" => (2, "Impulse", "IR length"),
                    "wave" => (tables().len() - 1, "Table", "Position"),
                    _ => (0, "Stereo width", "Balance"),
                };
                Info {
                    name: e.name,
                    instrument: matches!(e.role, "synth" | "wave" | "midi" | "sample")
                        && !matches!(id, 3 | 96 | 148),
                    musical_out: e.role == "midi",
                    labels: [
                        a, b, c, d, "Level", "Bypass", x, y, z, "Mode", bank, depth, "Key",
                    ],
                    defaults: [
                        e.knobs[0],
                        e.knobs[1],
                        e.knobs[2],
                        e.knobs[3],
                        0.78,
                        0.,
                        m.value(0),
                        m.value(1),
                        m.value(2),
                        m.mode() as f32 / modes.max(1) as f32,
                        if banks == 0 { 0.5 } else { 0. },
                        match e.role {
                            "wave" => 0.33,
                            "ir" => 0.84,
                            _ => 0.5,
                        },
                        e.key as f32 / 127.,
                    ],
                    steps: [
                        0,
                        0,
                        0,
                        0,
                        0,
                        1,
                        0,
                        0,
                        0,
                        modes as i32,
                        banks as i32,
                        0,
                        127,
                    ],
                }
            })
            .collect()
    })[id - 1]
}
pub mod live {
    use super::*;
    pub enum Live {
        Synth(Box<synth::Live>),
        Fx(Box<fx::Live>),
        Lab(Box<lab::Live>),
    }
    macro_rules! dispatch {
        ($s:expr,$op:ident($($arg:expr),*)) => {match $s{
              Self::Synth(x)=>x.$op($($arg),*),
              Self::Fx(x)=>x.$op($($arg),*),
              Self::Lab(x)=>x.$op($($arg),*),
        }}
    }
    impl Live {
        pub fn new(id: usize, rate: f32, p: &Patch, clip: &Samples, bpm: f32) -> Self {
            match entry(id).group {
                Group::Synth => Self::Synth(Box::new(synth::Live::new(id, rate, p, clip, bpm))),
                Group::Fx => Self::Fx(Box::new(fx::Live::new(id, rate, p, clip, bpm))),
                Group::Lab => Self::Lab(Box::new(lab::Live::new(id, rate, p, clip, bpm))),
            }
        }
        pub fn update(&mut self, p: &Patch, bpm: f32) {
            dispatch!(self, update(p, bpm))
        }
        pub fn midi(&mut self, msg: [u8; 3]) {
            dispatch!(self, midi(msg))
        }
        pub fn spectrum(&self) -> Option<&[f32]> {
            if let Self::Lab(x) = self {
                x.spectrum()
            } else {
                None
            }
        }
        pub fn set_tuning(&mut self, hz: &[f32; 128]) {
            match self {
                Self::Lab(x) => x.set_tuning(hz),
                Self::Synth(x) => x.set_tuning(hz),
                _ => (),
            }
        }
        pub fn pop_midi(&mut self) -> Option<[u8; 3]> {
            dispatch!(self, pop_midi())
        }
        pub fn tick(&mut self, p: &Patch, x: Frame, c: &[Frame]) -> Frame {
            dispatch!(self, tick(p, x, c))
        }
    }
}
pub struct Engine {
    id: usize,
    rack: Rack,
    amp: Option<Box<rate_bridge::StereoAmp>>,
    bypass_delay: Vec<Frame>,
    bypass_pos: usize,
    params: [f32; N],
    playing: bool,
    width: bool,
}
impl Engine {
    /// Device IDs are one-based (1..=COUNT). Prepare outside the audio callback.
    pub fn new(id: usize, rate: f32) -> Self {
        let rate = if rate.is_finite() {
            rate.clamp(8_000., 384_000.)
        } else {
            48_000.
        };
        let e = entry(id);
        let wave = if e.role == "wave" {
            vec![0.; tables()[0].frame(0).len()]
        } else {
            vec![]
        };
        let s = Box::new(Setting {
            patch: Patch {
                model: e.kind.initial(),
                wave,
                note: e.key,
                knobs: e.knobs,
            },
            bpm: 120.,
            bypass: false,
            level: 0.78,
            bank: 0,
            depth: 0.84,
            external: true,
        });
        let src = if e.role == "sample" {
            stereo::signal(0, e.key, rate)
        } else {
            std::sync::Arc::new(vec![[0.; 2]; 2])
        };
        let rack = Rack::new(id, rate, s, src, e.role == "ir");
        let mut engine = Self {
            id,
            rack,
            amp: None,
            bypass_delay: vec![[0.; 2]; stereo::latency(id, rate)],
            bypass_pos: 0,
            params: [f32::NAN; N],
            playing: true,
            width: !matches!(e.role, "ir" | "wave"),
        };
        engine.update(&info(id).defaults, 120., true);
        engine
    }
    fn attach_amp(&mut self, amp: Option<Box<rate_bridge::StereoAmp>>) {
        let latency = stereo::latency(self.id, self.rack.rate)
            + amp.as_ref().map_or(0, |a| a.latency_frames());
        self.bypass_delay.resize(latency, [0.; 2]);
        self.bypass_pos = 0;
        self.amp = amp;
    }
    /// Fixed analysis and rate-conversion delay, in host-rate stereo frames.
    pub fn latency_frames(&self) -> usize {
        self.bypass_delay.len()
    }
    pub fn reset(&mut self) {
        self.bypass_delay.fill([0.; 2]);
        if let Some(p) = &mut self.rack.extra {
            p.reset()
        }
        self.bypass_pos = 0;
        for c in 0..16 {
            self.rack.midi([0xb0 | c, 120, 0]);
        }
        self.rack.midi([0xfc, 0, 0]);
        if let live::Live::Lab(unit) = &mut self.rack.live {
            unit.reset_detector();
        }
        self.playing = false;
        self.rack.pos = 0;
        if let Some(a) = self.amp.as_mut() {
            a.reset();
        }
    }
    pub fn update(&mut self, params: &[f32; N], bpm: f32, playing: bool) {
        let spec = info(self.id);
        let p = std::array::from_fn(|i| {
            if params[i].is_finite() {
                params[i].clamp(0., 1.)
            } else {
                spec.defaults[i]
            }
        });
        let bpm = if bpm.is_finite() {
            bpm.clamp(20., 400.)
        } else {
            120.
        };
        if self.playing != playing {
            self.rack.midi([if playing { 0xfa } else { 0xfc }, 0, 0]);
            self.playing = playing;
        }
        let s = &mut self.rack.settings;
        if self.params == p && bpm == s.bpm {
            return;
        }
        s.level = p[4];
        s.bypass = p[5] >= 0.5;
        s.bpm = bpm;
        s.patch.knobs.copy_from_slice(&p[..4]);
        s.patch.note = (p[12] * 127.).round() as u8;
        let mode = (p[9] * spec.steps[9] as f32).round() as usize;
        if self.params[9] != p[9] {
            s.patch.model.set_mode(mode);
        }
        for i in 0..3 {
            if self.params[6 + i] != p[6 + i] || self.params[9] != p[9] {
                match &mut s.patch.model {
                    gedk::audio_controls::ControlModel::OvertoneRake(m) => {
                        m.set_rt_value(i, p[6 + i])
                    }
                    other => other.set_value(i, p[6 + i]),
                }
            }
        }
        s.bank = (p[10] * spec.steps[10] as f32).round() as usize;
        s.depth = p[11];
        if !s.patch.wave.is_empty() && p[10..12] != self.params[10..12] {
            let w = &tables()[s.bank];
            let pos = (w.frames() - 1) as f32 * p[11];
            let j = pos as usize;
            for ((v, &a), &b) in s
                .patch
                .wave
                .iter_mut()
                .zip(w.frame(j))
                .zip(w.frame((j + 1).min(w.frames() - 1)))
            {
                *v = a + (b - a) * pos.fract()
            }
        }
        self.params = p;
        self.rack.update();
    }
    pub fn midi(&mut self, msg: [u8; 3]) {
        self.rack.midi(msg)
    }
    pub fn pop_midi(&mut self) -> Option<[u8; 3]> {
        self.rack.pop_midi()
    }
    pub fn tick(&mut self, input: Frame) -> Frame {
        let x = input.map(|s| if s.is_finite() { s } else { 0. });
        let pre = if self.id == 96 && !self.rack.settings.external {
            self.rack.frame()
        } else {
            self.amp.as_mut().map_or(x, |amp| amp.tick(x))
        };
        let dry = if self.bypass_delay.is_empty() {
            x
        } else {
            let f = std::mem::replace(&mut self.bypass_delay[self.bypass_pos], x);
            self.bypass_pos += 1;
            if self.bypass_pos == self.bypass_delay.len() {
                self.bypass_pos = 0;
            }
            f
        };
        let mut y = self.rack.tick(dry, pre);
        if self.params[5] >= 0.5 {
            return if info(self.id).instrument {
                [0.; 2]
            } else {
                dry
            };
        }
        if self.width {
            let mid = (y[0] + y[1]) * 0.5;
            let side = (y[0] - y[1]) * self.params[10];
            let pan = self.params[11];
            y = [
                (mid + side) * (2. - 2. * pan).min(1.),
                (mid - side) * (2. * pan).min(1.),
            ];
        }
        y.map(|v| v.clamp(-1., 1.))
    }
}
