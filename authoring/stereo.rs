//! Per-instance stereo DSP shared by the Workbench player, file exporter and DAW.
use crate::{common::Patch, live::Live};
use std::sync::Arc;

pub type Frame = [f32; 2];
pub type Samples = Arc<Vec<Frame>>;
pub const PREVIEW: usize = 48_000;

pub fn signal(variant: usize, key: u8, rate: f32) -> Samples {
    let f = 440. * 2f32.powf((key as f32 - 69.) / 12.);
    let mut seed = 6271u32;
    let mut noise = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as f32 / 2147483648. - 1.
    };
    let tau = std::f32::consts::TAU;
    Arc::new(
        (0..2 * rate as usize)
            .map(|i| {
                let t = i as f32 / rate;
                let s = t % 0.5;
                let a = tau * f * s;
                let edge = (s * 700.).min(1.) * ((0.5 - s) * 300.).min(1.);
                let hit = (tau * (48. * s + 3. * (1. - (-32. * s).exp()))).sin() * (-10. * s).exp();
                let mut frame = [0.; 2];
                for (c, x) in frame.iter_mut().enumerate() {
                    let detune = if c == 0 { 1. } else { 1.003 };
                    *x = edge
                        * match variant {
                            1 => 0.48 * hit + 0.30 * noise() * (-48. * (s % 0.25)).exp(),
                            2 => {
                                (a + 1.8 * (a * 2.01 * detune).sin()).sin() * 0.22 + noise() * 0.11
                            }
                            _ => {
                                (a.sin() * 0.34
                                    + (2.002 * a * detune).sin() * 0.16
                                    + (3.03 * a * detune).sin() * 0.09
                                    + noise() * 0.15 * (-65. * s).exp())
                                    * (-6. * s).exp()
                                    * (1. - (2. * t).floor() * 0.12)
                            }
                        }
                }
                frame
            })
            .collect(),
    )
}
/// A sparse causal impulse, matching the picker. Delays are scaled to host time.
pub fn impulse(id: usize, index: usize) -> Vec<f32> {
    if matches!(id, 34 | 87 | 121) && index == 0 {
        return vec![1.];
    }
    let n = if matches!(id, 4 | 5 | 13 | 27 | 34 | 94) {
        [400, 900, 1500]
    } else {
        [4600, 11200, 30000]
    }[index.min(2)];
    let mut data = vec![0.; n];
    data[0] = 0.8;
    for k in 1..=48 {
        let f = k as f32 / 49.;
        let i = (f.powf(1.4) * (n - 1) as f32) as usize;
        data[i] += 0.20 * (-3.2 * f).exp() * ((k * (index + 3)) as f32 * 2.71).cos();
    }
    data
}
#[derive(Clone)]
pub struct Taps {
    pub taps: [(usize, f32); 49],
    pub count: usize,
    pub span: usize,
}
impl Taps {
    pub fn new(values: &[f32], rate: f32) -> Self {
        let mut v = Self {
            taps: [(0, 0.); 49],
            count: 0,
            span: 0,
        };
        v.span = (values.len() as f32 * rate / 24000.).ceil() as usize;
        for (n, &x) in values
            .iter()
            .enumerate()
            .filter(|(_, x)| **x != 0.)
            .take(49)
        {
            v.taps[v.count] = ((n as f32 * rate / 24000.).round() as usize, x);
            v.count += 1;
        }
        v
    }
}

#[derive(Clone)]
pub struct Setting {
    pub patch: Patch,
    pub bpm: f32,
    pub bypass: bool,
    pub level: f32,
    pub bank: usize,
    pub depth: f32,
    pub external: bool,
}
/// Single-writer display snapshots. Reading a spectrum never stalls the host.
pub struct Spectrum(Option<Box<[std::sync::atomic::AtomicU32; 320]>>);
impl Spectrum {
    pub fn new(id: usize) -> Self {
        Self(matches!(id, 90 | 114).then(|| {
            Box::new(std::array::from_fn(|_| {
                std::sync::atomic::AtomicU32::new(0)
            }))
        }))
    }
    pub fn publish(&self, levels: Option<&[f32]>) {
        if let (Some(dst), Some(src)) = (&self.0, levels) {
            for (d, v) in dst.iter().zip(src) {
                d.store(v.to_bits(), std::sync::atomic::Ordering::Relaxed)
            }
        }
    }
    pub fn read(&self) -> Option<Vec<f32>> {
        self.0.as_ref().map(|a| {
            a.iter()
                .map(|x| f32::from_bits(x.load(std::sync::atomic::Ordering::Relaxed)))
                .collect()
        })
    }
}
pub fn spectrum_y(v: f32) -> f32 {
    (-20. * v.max(0.00001).log10() / 96.).clamp(0., 1.)
}
pub fn latency(id: usize, rate: f32) -> usize {
    match id {
        17 | 55 | 66 | 76 | 82 | 90 | 100 | 111 | 112 | 113 | 114 => 1024,
        118 => (40. * rate / 44100.).round() as usize,
        123 => 8192,
        _ => 0,
    }
}
pub struct Rack {
    pub extra: Option<crate::extensions::Prepared>,
    pub live: Live,
    pub clip: Samples,
    pub pos: usize,
    pub settings: Box<Setting>,
    impulses: Vec<Taps>,
    ring: Vec<Frame>,
    write: usize,
    level: f32,
    wet: f32,
    pub rate: f32,
}
impl Rack {
    pub fn new(id: usize, rate: f32, s: Box<Setting>, clip: Samples, ir: bool) -> Self {
        let live = Live::new(id, rate, &s.patch, &clip, s.bpm);
        let impulses: Vec<_> = if ir {
            (0..3).map(|i| Taps::new(&impulse(id, i), rate)).collect()
        } else {
            vec![]
        };
        let size = impulses.iter().map(|v| v.span + 2).max().unwrap_or(0);
        Self {
            live,
            extra: None,
            clip,
            pos: 0,
            level: s.level,
            wet: if s.bypass { 0. } else { 1. },
            settings: s,
            impulses,
            ring: vec![[0.; 2]; size],
            write: 0,
            rate,
        }
    }
    pub fn attach(&mut self, prepared: Option<crate::extensions::Prepared>) {
        if let Some(p) = &prepared {
            p.engine.install(&mut self.live);
        }
        self.extra = prepared;
    }
    pub fn update(&mut self) {
        if let Some(p) = &mut self.extra {
            p.engine.update(&mut self.settings);
            if matches!(p.kind, 1..=4 | 8) {
                return;
            }
        }
        self.live.update(&self.settings.patch, self.settings.bpm);
    }
    pub fn midi(&mut self, msg: [u8; 3]) {
        if let Some(p) = &mut self.extra
            && matches!(p.kind, 1..=4 | 8)
        {
            return p.engine.midi(msg);
        }
        self.live.midi(msg)
    }
    pub fn pop_midi(&mut self) -> Option<[u8; 3]> {
        if self
            .extra
            .as_ref()
            .is_some_and(|p| matches!(p.kind, 1..=4 | 8))
        {
            return None;
        }
        self.live.pop_midi()
    }
    pub fn frame(&mut self) -> Frame {
        let f = self.clip[self.pos];
        self.pos += 1;
        if self.pos == self.clip.len() {
            self.pos = 0
        }
        f
    }
    #[inline]
    pub fn tick(&mut self, dry: Frame, processed: Frame) -> Frame {
        let s = &self.settings;
        let mut y = match &mut self.extra {
            Some(p) if matches!(p.kind, 1..=4 | 8) => p.engine.tick(processed),
            _ => self.live.tick(&s.patch, processed, &self.clip),
        };
        if let Some(p) = &mut self.extra
            && p.kind == 5
        {
            y = p.engine.tick(y);
        } else if let Some(ir) = self.impulses.get(s.bank) {
            self.ring[self.write] = y;
            y = [0.; 2];
            let end = (s.depth * ir.span as f32).max(1.) as usize;
            for &(lag, gain) in &ir.taps[..ir.count] {
                if lag >= end {
                    break;
                }
                let k = if self.write >= lag {
                    self.write - lag
                } else {
                    self.write + self.ring.len() - lag
                };
                for (o, x) in y.iter_mut().zip(self.ring[k]) {
                    *o += gain * x;
                }
            }
            self.write += 1;
            if self.write == self.ring.len() {
                self.write = 0
            }
        }
        self.level += 0.004 * (s.level - self.level);
        self.wet += 0.008 * ((if s.bypass { 0. } else { 1. }) - self.wet);
        std::array::from_fn(|i| {
            let out = if self.wet <= 0.00001 {
                dry[i]
            } else if self.wet >= 0.99999 {
                y[i]
            } else {
                dry[i] + (y[i] - dry[i]) * self.wet
            };
            if out.is_finite() {
                (out * self.level).clamp(-1., 1.)
            } else {
                0.
            }
        })
    }
}
