//! Continuous stereo effects. Delay taps, filter coefficients, room geometry and
//! transfer curves are rebuilt on edits. Only the constructor allocates storage.
//! Delay storage uses the active DSP rate. Two vintage rack models run at 24 kHz.
use crate::{common::Patch, sideband::Shifter, sine::Shaper, telecom::round_trip as compand};
use gedk::audio_controls::{self as ui, ControlModel};
use std::{
    f32::consts::{PI, TAU},
    sync::Arc,
};
type Knobs = [f32; 4];
fn clean(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-16., 16.)
    } else {
        0.
    }
}
fn lp(f: f32, sr: f32) -> f32 {
    1. - (-TAU * f / sr).exp()
}
fn quant(x: f32, steps: f32) -> f32 {
    (x * steps).round() / steps
}
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn db(x: f32) -> f32 {
    10f32.powf(x / 20.)
}
fn hz(note: f32) -> f32 {
    440. * 2f32.powf((note - 69.) / 12.)
}
fn smooth(y: &mut f32, x: f32, c: f32) -> f32 {
    *y += (x - *y) * c;
    *y
}
fn noise(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state as i32 as f32 / 2147483648.
}

#[derive(Clone, Copy)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    z: [f32; 2],
}
impl Biquad {
    fn make(sr: f32, freq: f32, q: f32, gain: Option<f32>) -> Self {
        let (s, c) = (TAU * freq.clamp(24., 0.47 * sr) / sr).sin_cos();
        let alpha = s / (2. * q.max(0.15));
        let g = db(gain.unwrap_or(0.) * 0.5);
        let norm = 1. / (1. + alpha / g);
        let b = if gain.is_some() {
            [1. + alpha * g, -2. * c, 1. - alpha * g]
        } else {
            [alpha, 0., -alpha]
        };
        Self {
            b: b.map(|v| v * norm),
            a: [-2. * c * norm, (1. - alpha / g) * norm],
            z: [0.; 2],
        }
    }
    fn tick(&mut self, x: f32) -> f32 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }

    fn set(&mut self, mut next: Self) {
        next.z = self.z;
        *self = next;
    }
}
const IDENTITY: Biquad = Biquad {
    a: [0.; 2],
    b: [1., 0., 0.],
    z: [0.; 2],
};

/// Circular history, with zero before stream start. A delay of 1 reads the
/// last committed sample. Time-varying delays use linear interpolation.
struct Ring {
    mem: Vec<f32>,
    pos: usize,
}
impl Ring {
    fn new(n: usize) -> Self {
        Self {
            mem: vec![0.; n + 4],
            pos: 0,
        }
    }
    #[inline]
    fn read(&self, delay: f32) -> f32 {
        let n = self.mem.len();
        let d = delay.clamp(1., (n - 2) as f32);
        let j = self.pos + n - d as usize;
        let j = if j >= n { j - n } else { j };
        mix(
            self.mem[j],
            self.mem[if j == 0 { n - 1 } else { j - 1 }],
            d.fract(),
        )
    }
    #[inline]
    fn write(&mut self, v: f32) {
        self.mem[self.pos] = clean(v);
        self.pos += 1;
        if self.pos == self.mem.len() {
            self.pos = 0;
        }
    }
    /// Two overlapping heads. Each head wraps when its gain is zero.
    fn grain(&self, delay: f32, ratio: f32, length: f32, phase: f32) -> f32 {
        let a = self.read(delay + length * (0.5 - (phase - 0.5) * (ratio - 1.)));
        let b = self.read(delay + length * (0.5 - ((phase + 0.5).fract() - 0.5) * (ratio - 1.)));
        mix(a, b, 0.5 + 0.5 * (TAU * phase).cos())
    }
}
#[derive(Clone, Copy, Default)]
struct Tap {
    time: f32,
    target: f32,
    gain: f32,
    alpha: f32,
    z: f32,
    ratio: f32,
}
const MAX_TAPS: usize = 72;
struct Score {
    taps: [Tap; MAX_TAPS],
    len: usize,
}
fn tap_base(m: &ui::taps::Model, bpm: f32) -> f32 {
    if m.mode == 0 {
        [1. / 8., 1. / 6., 1. / 4., 1. / 3., 0.5, 0.75, 1., 1.5, 2.]
            [(m.time_norm * 8.).round() as usize]
            * (60. / bpm)
    } else {
        0.04 + m.time_norm * 0.76
    }
}

impl Score {
    fn push(&mut self, delay: f32, gain: f32, alpha: f32, ratio: f32) {
        if let Some(t) = self.taps.get_mut(self.len) {
            if t.time == 0. {
                t.time = delay
            }
            t.target = delay;
            t.gain = gain;
            t.alpha = alpha;
            t.ratio = ratio;
            self.len += 1;
        }
    }
    fn update(
        &mut self,
        id: usize,
        ch: u8,
        m: &ui::taps::Model,
        [a, b, _, _]: Knobs,
        sr: f32,
        bpm: f32,
    ) {
        self.len = 0;
        let base = tap_base(m, bpm);
        let mut seed = 418;
        let pitch = 2f32.powf(((a * 24. - 12.).round() + b - 0.5) / 12.);
        for t in m.taps().iter().filter(|t| t.channel == ch) {
            let time = m.effective_tap_time(t);
            let span = match id {
                45 => 0.35 + a * 1.45,
                78 => 1.7 - a * 1.35,
                _ => 1.,
            };
            let offset = match id {
                45 | 78 => b * (ch as f32 - 0.5) * 0.04,
                128 => noise(&mut seed) * a * 0.046,
                _ => 0.,
            };
            let delay = (base * (0.28 + time * 3.8) * span + offset).max(0.005) * sr;
            let level = t.level * (1. - 0.32 * time);
            let bright = lp(8300. * m.tap_brightness(time), sr);
            self.push(
                delay,
                level,
                bright,
                if ch == 0 { pitch } else { 1. / pitch },
            );
            if id == 18 {
                self.push(
                    delay * (1.11 + 0.45 * b),
                    level * a * 0.58,
                    bright * 0.8,
                    1.,
                );
                self.push(
                    delay * (1.45 + 0.85 * b),
                    level * a * 0.34,
                    bright * 0.6,
                    1.,
                );
            }
        }
        if id == 128 {
            for ratio in [0.38, 1.88] {
                self.push(base * ratio * sr, 0.38, 0.45, 1.);
            }
        }
        let norm = self.taps[..self.len]
            .iter()
            .map(|t| t.gain)
            .sum::<f32>()
            .max(1.);
        for t in &mut self.taps[..self.len] {
            t.gain /= norm;
        }
    }
}
/// Delay filters and reverb diffusion use separate bounded state on each side.
struct Room {
    comb: [Ring; 4],
    diff: [Ring; 3],
    reflection: Score,
    delays: [f32; 4],
    gains: [[f32; 3]; 4],
    levels: [f32; 3],
    band: [[f32; 3]; 4],
    motion: f32,
    damping: f32,
    diffusion: f32,
    stages: usize,
}
impl Room {
    fn new(sr: f32, active: bool) -> Self {
        let n = if active { sr } else { 0. };
        Self {
            comb: std::array::from_fn(|_| Ring::new((n * 0.32) as usize)),
            diff: std::array::from_fn(|_| Ring::new((n * 0.022) as usize)),
            reflection: Score {
                taps: [Tap::default(); MAX_TAPS],
                len: 0,
            },
            delays: [0.; 4],
            gains: [[0.; 3]; 4],
            levels: [1.; 3],
            band: [[0.; 3]; 4],
            motion: 0.,
            damping: 0.,
            diffusion: 0.,
            stages: 3,
        }
    }
    fn configure(&mut self, id: usize, sr: f32, ch: u8, m: &ControlModel, [a, b, c, _]: Knobs) {
        self.reflection.len = 0;
        let mut rt = [1.5; 3];
        match m {
            ControlModel::Reflections(r) => {
                let mut buffer = [ui::reflections::Reflection {
                    delay_ms: 0.,
                    gain: 0.,
                    wall: 0,
                    order: 0,
                }; 24];
                let count = r.fill_reflections(&mut buffer);
                for t in &buffer[..count] {
                    if r.solo_wall && t.wall != r.selected_wall {
                        continue;
                    }
                    let pan = match t.wall {
                        1 => -1.,
                        2 => 1.,
                        _ => 0.,
                    } * (if ch == 0 { -1. } else { 1. });
                    self.reflection.push(
                        (t.delay_ms - 0.27 * pan) * sr * 0.001,
                        t.gain * 0.23 * (1. + 0.33 * pan),
                        1.,
                        1.,
                    );
                }
            }
            ControlModel::DecayLandscape(r) => {
                for (i, f) in [115., 420., 2400.].into_iter().enumerate() {
                    rt[i] = r.band_decay_rt60(f);
                    self.levels[i] = db(r.tail_level_db(f));
                }
                self.reflection.push(r.early_ms * sr / 1000., 0.58, 1., 1.);
            }
            _ => {}
        }
        let (scale, decay, motion, diffusion, damping) = match id {
            36 => (1., 0.5 + 12. * a, 0.01, 0.65, 0.16 + c * 0.72),
            41 => (0.5 + a, 1., 0., b, c),
            54 => (0.67 + 0.8 * a, 0.24 + 2. * a, 0., b, 0.45),
            129 => (0.6 + b, 0.8 + c, 0.25, c, 0.29),
            130 => (1., 0.24 + 1.55 * b, 0., c, 0.14),
            131 => (1. + a * 2., 1.5 + 9. * b, c, 0.83, 0.46),
            137 => (1., 0.6 + 4. * c, 0.18, 0.66, 0.28),
            _ => (1., 1., 0., 0.5, 0.5),
        };
        let lengths = match id {
            130 if a < 0.5 => [719, 883, 991, 1049],
            130 => [929, 1031, 1073, 1193],
            131 => [1367, 1777, 2063, 2399],
            _ => [733, 881, 953, 1093],
        };

        for (path, n) in lengths.into_iter().enumerate() {
            let lag =
                (n + if ch == 1 { [17, 29, 31, 23][path] } else { 0 }) as f32 * sr / 24000. * scale;
            self.delays[path] = lag;
            self.gains[path] =
                rt.map(|time| 10f32.powf(-3. * lag / (time * decay * sr)).min(0.992));
        }
        self.motion = motion * sr / 4800.;
        self.damping = lp(9500. - damping * 8700., sr);
        self.diffusion = 0.16 + diffusion * 0.61;
        self.stages = if id == 130 && a < 0.5 { 2 } else { 3 };
    }
    fn process(&mut self, _id: usize, feed: f32, sr: f32, time: f32, ch: u8) -> f32 {
        let mut sum = 0.;
        for path in 0..4 {
            let lag =
                self.delays[path] + self.motion * (TAU * (0.58 + path as f32 * 0.2) * time).sin();
            let line = &mut self.comb[path];
            let wet = line.read(lag);
            let band = &mut self.band[path];
            let bass = smooth(&mut band[0], wet, lp(236., sr));
            let air = wet - smooth(&mut band[1], wet, lp(1765., sr));
            let body = wet - bass - air;
            let [l, m, h] = self.gains[path];
            let write = feed + smooth(&mut band[2], l * bass + m * body + h * air, self.damping);
            line.write(write.tanh());
            sum += (bass * self.levels[0] + body * self.levels[1] + air * self.levels[2]) * 0.37;
        }
        let g = self.diffusion;
        for (line, lag) in self
            .diff
            .iter_mut()
            .take(self.stages)
            .zip([113., 251., 389.])
        {
            let value = line.read(((lag + ch as f32 * 5.) * sr / 24000.).round()) - g * sum;
            line.write(sum + g * value);
            sum = value;
        }
        sum
    }
}
const FFT: usize = 1024;
type Bin = [f32; 2];
fn transform(b: &mut [Bin; FFT], inverse: bool) {
    for i in 0..FFT {
        let j = i.reverse_bits() >> (usize::BITS - FFT.ilog2());
        if j > i {
            b.swap(i, j)
        }
    }
    let mut n = 2;
    while n <= FFT {
        let (s, c) = (if inverse { TAU } else { -TAU } / n as f32).sin_cos();
        for part in b.chunks_exact_mut(n) {
            let (mut co, mut si) = (1., 0.);
            for j in 0..n / 2 {
                let [r, i] = part[j + n / 2];
                let (re, im) = (r * co - i * si, r * si + i * co);
                let [a, b] = part[j];
                part[j] = [a + re, b + im];
                part[j + n / 2] = [a - re, b - im];
                (co, si) = (co * c - si * s, co * s + si * c);
            }
        }
        n *= 2;
    }
}

const HALF: usize = FFT / 2;
/// Rolling, half-overlapped sine windows. The dry branch has the same
/// one-window delay as the wet branch, including in "hear cuts" mode.
struct Spectral {
    input: [f32; FFT],
    output: [f32; FFT],
    window: [f32; FFT],
    pos: usize,
    seed: u32,
    envelope: [f32; HALF],
    limits: [f32; HALF],
    analysis: [Bin; FFT],
    synthesis: [Bin; FFT],
    latched: bool,
}
impl Spectral {
    fn new() -> Self {
        Self {
            input: [0.; FFT],
            output: [0.; FFT],
            window: std::array::from_fn(|i| (PI * i as f32 / FFT as f32).sin()),
            pos: 0,
            seed: 180,
            envelope: [0.; HALF],
            limits: [0.; HALF],
            analysis: [[0.; 2]; FFT],
            synthesis: [[0.; 2]; FFT],
            latched: false,
        }
    }
    /// Hold one complete non-silent spectrum. With hops of half a window,
    /// advancing phase at bin frequency flips the odd bins at each hop.
    fn freeze(&mut self, x: f32, amount: f32) -> f32 {
        let j = self.pos;
        let dry = std::mem::replace(&mut self.input[j], x);
        let wet = std::mem::take(&mut self.output[j]);
        self.pos = (j + 1) % FFT;
        if amount < 0.001 {
            self.latched = false;
        }
        if self.pos % HALF == 0 {
            if !self.latched && amount >= 0.001 {
                let mut power = 0.;
                for (i, bin) in self.synthesis.iter_mut().enumerate() {
                    let y = self.input[(self.pos + i) % FFT] * self.window[i];
                    power += y * y;
                    *bin = [y, 0.];
                }
                if power > 0.00001 {
                    transform(&mut self.synthesis, false);
                    self.latched = true;
                }
            }
            if self.latched {
                self.analysis.copy_from_slice(&self.synthesis);
                for [r, i] in self.synthesis.iter_mut().skip(1).step_by(2) {
                    *r = -*r;
                    *i = -*i;
                }
                transform(&mut self.analysis, true);
                for (i, z) in self.analysis.iter().enumerate() {
                    self.output[(self.pos + i) % FFT] += z[0] * self.window[i] / FFT as f32;
                }
            }
        }
        if self.latched {
            mix(dry, wet, amount)
        } else {
            dry
        }
    }
    fn configure(&mut self, m: &ui::spectral_limits::Model, sr: f32) {
        for (i, v) in self.limits.iter_mut().enumerate() {
            let hz = (i as f32 * sr / FFT as f32).max(20.);
            *v = m.limit_at_u((hz / 20.).log10() / 3.);
        }
    }
    fn tick(
        &mut self,
        id: usize,
        m: &ui::spectral_limits::Model,
        sr: f32,
        note: f32,
        [a, b, c, d]: Knobs,
        x: f32,
    ) -> f32 {
        let j = self.pos;
        let dry = self.input[j];
        self.input[j] = x;
        let wet = self.output[j];
        self.output[j] = 0.;
        self.pos = (j + 1) % FFT;
        if self.pos % HALF == 0 {
            let z = &mut self.analysis;
            let out = &mut self.synthesis;
            out.fill([0.; 2]);
            for (i, bin) in z.iter_mut().enumerate() {
                *bin = [self.input[(self.pos + i) % FFT] * self.window[i], 0.];
            }
            transform(z, false);
            let release = (-1000. * HALF as f32 / (sr * m.release_ms.max(1.))).exp();
            let threshold = 0.005 * 3000f32.powf(b);
            let root = note * FFT as f32 / sr;
            for i in 1..HALF {
                let [r, im] = z[i];
                let amp = (r * r + im * im).sqrt();
                self.envelope[i] = amp.max(self.envelope[i] * release);
                let weight = (self.envelope[i] / (0.4 + m.focus * 15.)).min(1.);
                let mut amount = db(self.limits[i] * weight * if m.expand_mode { 1. } else { -1. });
                let dest = if id == 17 {
                    if amp < threshold {
                        amount *= 0.08;
                    }

                    let f = i as f32 + noise(&mut self.seed) * a * a * 72.;
                    mix(f, (f / root).round().max(1.) * root, c).round()
                } else {
                    let pivot = 4. + b * b * 300.;
                    let radius = 4. + c * 245.;
                    let rel = i as f32 - pivot;
                    if rel.abs() > radius {
                        i as f32
                    } else {
                        (rel + radius + (a - 0.5) * radius * 2.).rem_euclid(2. * radius) - radius
                            + pivot
                    }
                };
                let j = dest.round().abs().clamp(1., (HALF - 1) as f32) as usize;
                out[j][0] += r * amount;
                out[j][1] += im * amount;
            }
            for i in 1..HALF {
                out[FFT - i] = [out[i][0], -out[i][1]];
            }

            transform(out, true);
            for (i, z) in out.iter().enumerate() {
                self.output[(self.pos + i) % FFT] += z[0] * self.window[i] / FFT as f32;
            }
        }
        if m.hear_cuts {
            dry - wet
        } else {
            mix(dry, wet, d)
        }
    }
}
// Regularized autocorrelation LPC. Reflection coefficients stay inside the
// unit circle. Two staggered histories suppress clicks between frames.
fn predict(s: &[f32], order: usize) -> ([f32; 25], f32) {
    let mut r = [0.; 25];
    for k in 0..=order {
        r[k] = s[k..].iter().zip(s).map(|(a, b)| *a * *b).sum::<f32>() / s.len() as f32;
    }
    let mut a = [0.; 25];
    let mut err = r[0] * 1.002;
    a[0] = 1.;
    for k in 1..=order {
        if err < 1e-11 {
            break;
        }
        let corr = (1..k).fold(r[k], |acc, i| acc + a[i] * r[k - i]);
        let reflection = (-corr / err).clamp(-0.975, 0.975);
        let prev = a;
        for i in 1..k {
            a[i] += reflection * prev[k - i];
        }
        a[k] = reflection;
        err *= 1. - reflection * reflection;
    }
    (a, err.max(0.).sqrt())
}

/// Two independent prediction filters alternate every 384 samples. The
/// analysis reads only historical audio and is first active after one hop.
const HOP: usize = 384;
#[derive(Default)]
struct Predictor {
    coeff: [f32; 25],
    history: [f32; 24],
    residual: f32,
}
impl Predictor {
    fn update(&mut self, x: &Ring, ratio: f32, order: usize) {
        let frame: [f32; HOP * 2] =
            std::array::from_fn(|i| x.read(1. + (HOP * 2 - 1 - i) as f32 * ratio));
        (self.coeff, self.residual) = predict(&frame, order);
        self.history.fill(0.);
    }
    fn tick(&mut self, x: f32) -> f32 {
        let y = (x * self.residual
            - self
                .history
                .iter()
                .zip(&self.coeff[1..])
                .map(|(v, c)| v * c)
                .sum::<f32>())
        .clamp(-2., 2.);
        self.history.copy_within(0..23, 1);
        self.history[0] = y;
        y
    }
}

struct Carrier {
    phase: f32,
    frequency: f32,
    filters: [Biquad; 32],
    levels: [f32; 16],
    string: Ring,
    envelope: f32,
    dc: f32,
    pluck: usize,
    lpc: [Predictor; 2],
}
impl Carrier {
    fn new(sr: f32) -> Self {
        Self {
            phase: 0.,
            frequency: 220.,
            filters: [IDENTITY; 32],
            levels: [0.; 16],
            string: Ring::new((sr / 8.) as usize),
            envelope: 0.,
            dc: 0.,
            pluck: 0,
            lpc: std::array::from_fn(|_| Predictor::default()),
        }
    }
    fn configure(&mut self, sr: f32, c: f32) {
        for i in 0..16 {
            let f = 95. * 90f32.powf(i as f32 / 15.);
            self.filters[2 * i].set(Biquad::make(sr, f, 3.6, None));
            self.filters[2 * i + 1].set(Biquad::make(sr, f * 2f32.powf(c - 0.5), 3.6, None));
        }
    }
    fn pluck(&mut self, sr: f32, note: f32) {
        self.pluck = (sr / note).round().max(2.) as usize;
    }
    fn tick(
        &mut self,
        id: usize,
        n: usize,
        sr: f32,
        note: f32,
        [a, b, c, d]: Knobs,
        x: f32,
        input: &Ring,
        external: Option<f32>,
        seed: &mut u32,
    ) -> f32 {
        self.frequency = smooth(&mut self.frequency, note, 0.015);
        let period = (sr / self.frequency).max(2.);
        if id == 134 {
            let index = (n / HOP) % 2;
            if n % HOP == 0 {
                self.lpc[index].update(input, 2f32.powf(c - 0.5), 4 + (20. * a) as usize);
            }
            self.phase = (self.phase + 1. / period).fract();
            let pulse = if self.phase < 1. / period { 2. } else { 0. };
            let exc = mix(2. * self.phase - 1., pulse, b) + noise(seed) * d;
            let w = (PI * (n % HOP) as f32 / (HOP * 2) as f32).sin().powi(2);
            2. * mix(self.lpc[1 - index].tick(exc), self.lpc[index].tick(exc), w)
        } else {
            // Excite on MIDI and on the rising edges of the modulator so long
            // streams remain playable even when the original string has decayed.
            if self.envelope < 0.015 && x.abs() > 0.08 && self.pluck == 0 {
                self.pluck(sr, note)
            }
            smooth(&mut self.envelope, x.abs(), 0.025);
            let v = self.string.read(period);
            let tap = 1. + a * (period - 2.);
            let pickup = v - 0.75 * self.string.read(period - tap);
            let write = if self.pluck > 0 {
                self.pluck -= 1;
                noise(seed)
            } else {
                (v + self.string.read(period - 1.)) * (0.491 + b * 0.0089)
            };
            self.string.write(write);
            let carrier = external.unwrap_or(pickup - smooth(&mut self.dc, pickup, 0.013));
            let mut y = 0.;
            for (pair, env) in self.filters.chunks_exact_mut(2).zip(&mut self.levels) {
                let filtered = pair[0].tick(x);
                y += smooth(env, filtered.abs(), 0.009) * pair[1].tick(carrier) * 11.;
            }
            mix(x, y, d)
        }
    }
}

struct Tone {
    filters: [Biquad; 16],
    count: usize,
}
impl Tone {
    fn set(&mut self, v: Biquad) {
        if let Some(f) = self.filters.get_mut(self.count) {
            f.set(v);
            self.count += 1;
        }
    }
    fn configure(&mut self, id: usize, sr: f32, ch: u8, m: &ControlModel, [a, b, c, _]: Knobs) {
        self.count = 0;
        match m {
            ControlModel::GroupEq(m) => {
                for (i, band) in m.bands().iter().enumerate() {
                    let side = matches!(band.channel, ui::group_eq::BandChannel::Side);
                    if (!m.solo_group || band.selected) && (!m.ms_mode || u8::from(side) == ch) {
                        self.set(Biquad::make(
                            sr,
                            band.freq_hz,
                            band.q,
                            Some(m.effective_gain_db(i)),
                        ));
                    }
                }
                if id != 132 {
                    let gains = if id == 16 {
                        [(a - 0.5) * 22., (b - 0.5) * 22., (c - 0.5) * 22.]
                    } else {
                        [a * 9., -b * 8., c * 14.]
                    };
                    for ((f, q), gain) in [(98., 0.53), (1350., 0.9), (8200., 0.48)]
                        .into_iter()
                        .zip(gains)
                    {
                        self.set(Biquad::make(sr, f, q, Some(gain)));
                    }
                }
            }
            ControlModel::SketchEq(m) => {
                for bnd in m.bands() {
                    self.set(Biquad::make(
                        sr,
                        bnd.freq_hz * 2f32.powf(c * 2. - 1.),
                        bnd.q,
                        Some(bnd.gain_db * a * 2.),
                    ));
                }
                self.set(Biquad::make(sr, 220., 0.43, Some(12. * (0.5 - b))));
                self.set(Biquad::make(sr, 4100., 0.43, Some(12. * (b - 0.5))));
            }
            ControlModel::HarmonicEq(m) => {
                for (i, notch) in m.partials().iter().take(m.partial_count).enumerate() {
                    if !notch.bypassed && m.partial_hz(i) < sr * 0.46 {
                        self.set(Biquad::make(
                            sr,
                            m.partial_hz(i),
                            1731. / m.width_cents.max(1.),
                            Some(-notch.depth_db.abs()),
                        ));
                    }
                }
            }
            ControlModel::Transfer(_) if id == 94 => {
                self.set(Biquad::make(sr, 750., 0.8, Some((c - 0.5) * 16.)))
            }
            _ => (),
        }
    }
    fn tick(&mut self, mut x: f32) -> f32 {
        for filter in &mut self.filters[..self.count] {
            x = filter.tick(x);
        }
        x
    }
}

/// Editor coefficients shared between both channels. The curve evaluator's
/// gain-matching DFT is evaluated just once per edit, never per sample.
struct Settings {
    id: usize,
    sr: f32,
    bpm: f32,
    note: f32,
    bpm_phase: f64,
    k: Knobs,
    sliding: f32,
    transfer: [f32; 1025],
    sine: Shaper,
    program: usize,
    clip: [bool; 2],
    external: bool,
    key_input: f32,
    amp_gain: f32,
    cutoff: f32,
    makeup: f32,
    crossovers: [f32; 2],
    drive: [f32; 3],
    attack: f32,
    release: f32,
    input_gain: f32,
    qsteps: f32,
    clock: usize,
    sample_hold: usize,
    grid: f32,
    gate: usize,
    cut: f32,
    regen: f32,
    comb: f32,
    output_gain: f32,
}
impl Settings {
    fn new(id: usize, rate: f32, p: &Patch) -> Self {
        Self {
            id,
            sr: rate,
            bpm: 120.,
            note: hz(p.note as f32),
            bpm_phase: 0.,
            k: p.knobs,
            sliding: 1. - (-1. / (rate * 0.003)).exp(),
            transfer: [0.; 1025],
            sine: Shaper::from_controls(p.knobs),
            program: 0,
            clip: [false; 2],
            external: false,
            key_input: 0.,
            amp_gain: 1.,
            cutoff: 0.,
            makeup: 1.,
            crossovers: [0.; 2],
            drive: [1.; 3],
            attack: 0.,
            release: 0.,
            input_gain: 1.,
            qsteps: 1.,
            clock: 1,
            sample_hold: 1,
            grid: 1.,
            gate: 1,
            cut: 0.,
            regen: 0.,
            comb: 0.,
            output_gain: 1.,
        }
    }
    fn update_algorithm(&mut self) {
        self.sine = self
            .sine
            .with_algorithm(crate::sine::Algorithm::ALL[self.program])
            .with_clipping(self.clip[0], self.clip[1]);
    }
    fn set(&mut self, p: &Patch, bpm: f32) {
        let [a, b, c, d] = p.knobs;
        let (id, sr) = (self.id, self.sr);
        self.bpm = if bpm.is_finite() {
            bpm.clamp(20., 400.)
        } else {
            120.
        };
        match &p.model {
            ControlModel::Transfer(m) => {
                let grid: [f32; 1025] = std::array::from_fn(|i| (i as f32 - 512.) / 192.);
                m.process_buffer(&grid, &mut self.transfer);
                self.sine = Shaper::from_controls(p.knobs);
                self.update_algorithm();
                self.amp_gain = db(28. * a);
                self.cutoff = lp(
                    match id {
                        4 | 13 => 8200. - d * 6550.,
                        21 | 33 => 600. + 7500. * c,
                        15 => 1800. + 6500. * b,
                        _ => 10500.,
                    },
                    sr,
                );
            }
            ControlModel::Drive(m) => {
                self.crossovers = m.crossovers_hz.map(|f| lp(f, sr));
                self.drive = m.drive_db.map(db);
                self.makeup = if m.match_gain {
                    db(m.output_makeup_db())
                } else {
                    1.
                };
            }
            ControlModel::Knee(m) => {
                self.attack = 1. / (1. + sr * b * b * 0.06);
                self.release = 1. / (sr * (0.016 + if id == 42 { c * 0.45 } else { b * 0.26 }));
                self.input_gain = db(a * 24. - 9.);
                self.makeup = if m.match_gain { m.makeup_gain_db() } else { 0. };
            }
            ControlModel::FilterRouting(m) => {
                let (cut, regen) = match id {
                    51 => (0.35 + 1.5 * c, 0.84 * b),
                    63 => (1., 0.31),
                    67 => (0.12 + 1.8 * a, 0.26),
                    _ => (0.89, 0.68 * c),
                };
                self.cut = lp(m.lowpass_hz() * cut, sr).min(0.86);
                self.regen = regen;
                self.comb = m.comb_ms() * sr * 0.001;
                self.output_gain = db(m.output_db());
                self.qsteps = 2f32.powf(3. + d * 10.);
            }
            ControlModel::Taps(_) => {
                self.sample_hold = ((1. + (a * 7.).floor()) * sr / 24000.).round().max(1.) as usize;
                self.qsteps = 2f32.powf(11. - b * 8.);
            }
            ControlModel::FxSequence(m) => {
                self.grid = [1., 2., 3., 4., 6., 8.][m.grid_index.min(5)];
                self.qsteps = 2f32.powf(3. + d * 11.);
                self.clock = (sr / 24000. * (2. + (b * 6.).floor())).round().max(1.) as usize;
                self.gate = (sr * 0.020).round() as usize;
            }
            ControlModel::Warp(_) => {
                self.qsteps = 2f32.powf(3. + c * 11.);
                self.sample_hold =
                    ((1. + (b * b * 23.).floor()) * sr / 24000.).round().max(1.) as usize;
            }
            _ => (),
        }
    }
    fn shape(&self, x: f32) -> f32 {
        let u = (x * 192. + 512.).clamp(0., 1024.);
        let i = (u as usize).min(1023);
        mix(self.transfer[i], self.transfer[i + 1], u - i as f32) - self.transfer[512]
    }
    fn beat(&self) -> f32 {
        self.bpm_phase.fract() as f32
    }
}

#[derive(Default)]
struct Drive {
    low: f32,
    band: f32,
    env: f32,
    dc: f32,
    speaker: f32,
    previous: f32,
    pedal: Option<Box<crate::fx_more::terror::Pedal>>,
    saturator: Option<Box<crate::fx_more::rustortion::Stage>>,
    crispy_odd_first: bool,
    crispy_offset: bool,
    crispy_raw: bool,
    crispy_factor: u32,
}
impl Drive {
    fn amp(&mut self, t: &Settings, s: f32, tone: &mut Tone) -> f32 {
        let [_, b, c, d] = t.k;
        let id = t.id;
        let bass = smooth(&mut self.low, s, lp(196., t.sr));
        let edge = s - smooth(&mut self.band, s, lp(1587., t.sr));
        let strength = smooth(&mut self.env, s.abs(), 48. / t.sr);
        let gain = t.amp_gain;
        let v = match id {
            4 => (s + edge * c * 3.) * gain / (1. + b * strength * 14.),
            13 => (s - (s - bass) * b * 0.7 + edge * c * 1.8) * gain,
            15 => ((s - bass * 0.72) * gain).tanh() * 0.73 + edge * b,
            21 => {
                let bias = b - 0.5;
                ((s - bass * 0.42) * gain + bias).tanh() - bias.tanh() + bass * d
            }
            33 => {
                let v = (s + edge * b * 5.) * gain;
                mix(v.tanh(), v.sin(), d)
            }
            94 => ((s + bass * (b - 0.5)) * gain).tanh() * 1.6 + edge * d,
            99 => t.sine.process_sample(s),
            124 => {
                let Some(pedal) = &mut self.pedal else {
                    return s;
                };
                let wet = pedal.tick(s);
                if pedal.raw {
                    return s * (1. - d) + wet * d;
                }
                wet
            }
            _ => s,
        };

        let mut wet = t.shape(v);
        wet = (wet - smooth(&mut self.dc, wet, 120. / t.sr)) * 0.72;
        wet = match id {
            15 => mix(wet, s, c) * d * 1.6,
            94 => tone.tick(wet),
            124 => mix(s, wet, d),
            _ => wet,
        };
        smooth(&mut self.speaker, wet, t.cutoff)
    }
    fn drive(&mut self, t: &Settings, m: &ui::drive::Model, s: f32) -> f32 {
        let id = t.id;
        let [a, b, c, d] = t.k;
        let [l, h] = t.crossovers;
        let gains = t.drive;
        let makeup = t.makeup;
        let Self {
            low,
            band: mid,
            env,
            speaker: filtered,
            ..
        } = self;
        let bass = smooth(low, s, l);
        let top = s - smooth(mid, s, h);
        let mut v = 0.;
        for (i, val) in [bass, s - bass - top, top].into_iter().enumerate() {
            let hot = val * gains[i];
            let saturated = match m.band_styles[i] {
                ui::drive::DriveStyle::Clean => hot.clamp(-1., 1.),
                ui::drive::DriveStyle::Tape => hot.tanh(),
                ui::drive::DriveStyle::Tube => (hot + 0.18).tanh() - 0.18f32.tanh(),
                ui::drive::DriveStyle::Warm => hot.atan(),
            };
            v += mix(val, saturated, m.wet_mix[i]);
        }
        v *= makeup;
        let r = match id {
            5 => {
                let bias = smooth(env, v.abs(), 0.005) * b;
                (((v * (1. + a * 7.) - bias).tanh() + bias.tanh()) * 0.55 + top * c) * d * 2.
            }
            7 => {
                let desk = (v * (1. + a * 3.)).atan();
                let tape = (desk * (1. + b * 2.)).tanh();
                let out = smooth(filtered, tape, 0.95 - c * 0.79);
                (out + bass * d * 1.7) * 0.66
            }
            27 => {
                let head_a = (v * (1. + a * 6.)).tanh();
                let head_b = ((v - bass * 0.8) * (1. + b * 11.)).atan();
                smooth(filtered, mix(head_a, head_b, c), 0.12 + 0.86 * d) * 0.7
            }
            34 => {
                let Some(sat) = &mut self.saturator else {
                    return v;
                };
                let y = sat.tick(if sat.raw { s } else { v });
                if sat.raw {
                    y
                } else {
                    smooth(filtered, y, 1. - 0.84 * d)
                }
            }
            58 => {
                let x = if self.crispy_raw { s } else { v + top * b };
                let factor = if self.crispy_raw {
                    1
                } else {
                    self.crispy_factor
                };
                let mut sum = 0.;
                for j in 1..=factor {
                    let sample = if j == factor {
                        x
                    } else {
                        mix(self.previous, x, j as f32 / factor as f32)
                    };
                    sum += crate::fx_more::crispy(
                        sample,
                        a as f64,
                        c as f64,
                        self.crispy_offset,
                        !self.crispy_odd_first,
                    );
                }
                self.previous = x;
                let wet = sum / factor as f32;
                let dc = smooth(&mut self.dc, wet, lp(15., t.sr));
                mix(s, if self.crispy_raw { wet } else { wet - dc }, d)
            }
            _ => v,
        };

        r
    }
}

// Optional system GSM 06.10 codec. The loader and all allocations belong to
// instance construction and destruction. Audio processing uses fixed-size
// workspaces and separate encoder/decoder states per channel.
#[cfg(target_os = "linux")]
mod gsm {
    use std::ffi::{c_char, c_int, c_void};
    type State = *mut c_void;
    type Encode = unsafe extern "C" fn(State, *mut i16, *mut u8);
    type Decode = unsafe extern "C" fn(State, *mut u8, *mut i16) -> c_int;
    type Create = unsafe extern "C" fn() -> State;
    type Destroy = unsafe extern "C" fn(State);
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(file: *const c_char, flags: c_int) -> State;
        fn dlclose(handle: State) -> c_int;
        fn dlsym(handle: State, symbol: *const c_char) -> State;
    }
    struct Library(State);
    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: only a valid dlopen handle can construct this guard.
            unsafe {
                dlclose(self.0);
            }
        }
    }
    pub struct Line {
        _library: Library,
        encoder: State,
        decoder: State,
        encode: Encode,
        decode: Decode,
        destroy: Destroy,
        source: [i16; 160],
        played: [i16; 160],
        pos: usize,
        phase: f32,
        alpha: f32,
        held: f32,
        filtered: f32,
        output: f32,
    }
    // SAFETY: each Line owns two private GSM states. Its only processing
    // method needs exclusive access and no pointer escapes this module.
    unsafe impl Send for Line {}
    impl Drop for Line {
        fn drop(&mut self) {
            // SAFETY: both states were created by this version of libgsm,
            // and _library remains alive through the end of this method.
            unsafe {
                (self.destroy)(self.encoder);
                (self.destroy)(self.decoder);
            }
        }
    }
    impl Line {
        pub fn new(sr: f32) -> Option<Self> {
            // SAFETY: the gsm.h ABI of libgsm.so.1 declares these functions
            // with opaque gsm handles, signed short samples and byte frames.
            // Resolve eagerly (RTLD_NOW) before the first audio callback.
            unsafe {
                let handle = dlopen(c"libgsm.so.1".as_ptr(), 2);
                if handle.is_null() {
                    return None;
                }
                let library = Library(handle);
                macro_rules! function {
                    ($name:literal,$ty:ty) => {{
                        let ptr = dlsym(handle, $name.as_ptr());
                        if ptr.is_null() {
                            return None;
                        }
                        std::mem::transmute::<State, $ty>(ptr)
                    }};
                }
                let create = function!(c"gsm_create", Create);
                let destroy = function!(c"gsm_destroy", Destroy);
                let encode = function!(c"gsm_encode", Encode);
                let decode = function!(c"gsm_decode", Decode);
                let encoder = create();
                if encoder.is_null() {
                    return None;
                }
                let decoder = create();
                if decoder.is_null() {
                    destroy(encoder);
                    return None;
                }
                Some(Self {
                    _library: library,
                    encoder,
                    decoder,
                    encode,
                    decode,
                    destroy,
                    source: [0; 160],
                    played: [0; 160],
                    pos: 0,
                    phase: sr - 8000.,
                    alpha: super::lp(3350., sr),
                    held: 0.,
                    filtered: 0.,
                    output: 0.,
                })
            }
        }
        pub fn tick(&mut self, x: f32, sr: f32) -> f32 {
            super::smooth(&mut self.filtered, x, self.alpha);
            self.phase += 8000.;
            if self.phase >= sr {
                self.phase -= sr;
                self.source[self.pos] = (self.filtered.clamp(-1., 1.) * 32767.).round() as i16;
                self.held = self.played[self.pos] as f32 / 32768.;
                self.pos += 1;
                if self.pos == 160 {
                    self.pos = 0;
                    let mut frame = [0u8; 33];
                    // SAFETY: default GSM frames use 160 i16 samples and
                    // 33 packed bytes. No WAV49 option is enabled.
                    unsafe {
                        (self.encode)(self.encoder, self.source.as_mut_ptr(), frame.as_mut_ptr());
                        if (self.decode)(self.decoder, frame.as_mut_ptr(), self.played.as_mut_ptr())
                            != 0
                        {
                            self.played.fill(0);
                        }
                    }
                }
            }
            super::smooth(&mut self.output, self.held, self.alpha)
        }
    }
}
#[cfg(not(target_os = "linux"))]
mod gsm {
    pub struct Line;
    impl Line {
        pub fn new(_: f32) -> Option<Self> {
            None
        }
        pub fn tick(&mut self, _: f32, _: f32) -> f32 {
            0.
        }
    }
}

struct Channel {
    gsm: Option<Box<gsm::Line>>,
    side: u8,
    seed: u32,
    tone: Tone,
    drive: Drive,
    bank: [Biquad; 9],
    poles: [f32; 6],
    score: Score,
    room: Room,
    spectral: Option<Box<Spectral>>,
    ladder: Option<crate::fx_more::filters::Bank>,
    carrier: Carrier,
    shifter: Shifter,
    input: Ring,
    memory: Ring,
    band: f32,
    dc: f32,
    held: f32,
    dropout: bool,
    last: f32,
    phase: f32,
    grain_phase: f32,
    early: f32,
}
impl Channel {
    fn new(id: usize, sr: f32, ch: u8, p: &Patch) -> Self {
        let room = !matches!(id, 87 | 121)
            && matches!(
                &p.model,
                ControlModel::Reflections(_) | ControlModel::DecayLandscape(_)
            );
        let (source, feedback) = match &p.model {
            ControlModel::FxSequence(_) => (3.1, 6.1),
            ControlModel::Taps(_) => (0.05, if id == 18 { 16. } else { 8. }),
            ControlModel::Warp(_) => (12.1, 0.),
            ControlModel::Drift(_) => (0.2, 0.3),
            ControlModel::FilterRouting(_) => (0., 0.3),
            ControlModel::CurveBrush(_) => (0.08, 0.),
            _ if room => (if id == 54 { 6.2 } else { 0.52 }, 0.),
            _ if id == 134 => (0.25, 0.),
            _ => (0., 0.),
        };
        let mut carrier = Carrier::new(sr);
        carrier.pluck(sr, hz(p.note as f32));
        Self {
            side: ch,
            gsm: if id == 122 {
                gsm::Line::new(sr).map(Box::new)
            } else {
                None
            },
            seed: 0x562931 + ch as u32 * 1009,
            tone: Tone {
                filters: [IDENTITY; 16],
                count: 0,
            },
            drive: Drive {
                pedal: (id == 124).then(|| Box::new(crate::fx_more::terror::Pedal::new(sr))),
                saturator: (id == 34).then(|| Box::new(crate::fx_more::rustortion::Stage::new(sr))),
                crispy_factor: 2,
                ..Drive::default()
            },
            bank: [IDENTITY; 9],
            poles: [0.; 6],
            score: Score {
                taps: [Tap::default(); MAX_TAPS],
                len: 0,
            },
            room: Room::new(sr, room),
            ladder: (id == 67).then(|| crate::fx_more::filters::Bank::new(sr)),
            spectral: if matches!(id, 17 | 55 | 111) {
                Some(Box::new(Spectral::new()))
            } else {
                None
            },
            carrier,
            shifter: Shifter::new(sr),
            input: Ring::new((source * sr) as usize),
            memory: Ring::new((feedback * sr) as usize),
            band: 0.,
            dc: 0.,
            held: 0.,
            dropout: false,
            last: 0.,
            phase: 0.,
            grain_phase: 0.,
            early: 0.,
        }
    }
    fn configure(&mut self, t: &Settings, p: &Patch) {
        let (id, sr) = (t.id, t.sr);
        let [a, b, c, _] = p.knobs;
        self.tone.configure(id, sr, self.side, &p.model, p.knobs);
        if let (Some(sat), ControlModel::Drive(m)) = (&mut self.drive.saturator, &p.model) {
            sat.set([
                0.30 + a - 0.56,
                0.50 + c - 0.56,
                0.40 + a - 0.56,
                1.33 - b,
                1.,
                1.,
                m.crossovers_hz[0],
                m.crossovers_hz[1],
            ]);
        }
        let bp = |hz, q| Biquad::make(sr, hz, q, None);
        match &p.model {
            ControlModel::Transfer(_) => {
                if let Some(pedal) = &mut self.drive.pedal {
                    pedal.params.frequency = a;
                    pedal.params.dry = b;
                    pedal.params.starve = c;
                }
            }
            ControlModel::HarmonicEq(_) => self.carrier.configure(sr, c),
            ControlModel::SpectralLimits(m) => {
                if let Some(s) = &mut self.spectral {
                    s.configure(m, sr)
                }
            }
            ControlModel::Taps(m) => self.score.update(id, self.side, m, p.knobs, sr, t.bpm),
            ControlModel::Reflections(_) | ControlModel::DecayLandscape(_) => {
                if !matches!(id, 87 | 121) {
                    self.room.configure(id, sr, self.side, &p.model, p.knobs)
                }
            }
            ControlModel::Drift(_) => {
                self.bank[0].set(bp(325. + b * 550., 4.));
                self.bank[1].set(bp(930. + b * 1720., 6.));
            }
            ControlModel::FilterRouting(m) => {
                let (cut, q) = match id {
                    51 => (0.35 + 1.5 * c, 0.6 + 6. * a),
                    63 => (1., 2.8),
                    67 => (0.12 + 1.8 * a, 0.3 + 6. * b),
                    _ => (0.89, 2.),
                };
                self.bank[0].set(bp(m.lowpass_hz() * cut, q));
                self.bank[1].set(bp(m.bandpass_hz(), q));
                self.bank[2].set(bp(340. + a * 570., 3.5));
                self.bank[3].set(bp(910. + b * 1750., 4.));
                for (i, r) in [1., 1.427, 2.611, 3.835, 5.232].into_iter().enumerate() {
                    self.bank[i + 4].set(bp(
                        (135. + a * 1100.) * (r + b * r * r * 0.11),
                        4. + c * 40.,
                    ));
                }
            }
            _ => (),
        }
    }

    fn echo(&mut self, t: &Settings, n: usize, x: f32, time: f32) -> f32 {
        let [a, b, c, d] = t.k;
        let id = t.id;
        if id == 128 && n % (t.sr * 0.0625) as usize == 0 {
            self.dropout = noise(&mut self.seed).abs() < b * 0.7;
        }
        let wow = if matches!(id, 61 | 68) {
            let phase = if self.side == 0 { 0. } else { 0.48 };
            let flutter = if id == 68 {
                6. * a * (TAU * 10.3 * time + phase).sin()
            } else {
                0.
            };
            (26. * b * (TAU * 1.75 * time + phase).sin() + flutter) * t.sr / 24000.
        } else {
            0.
        };
        let mut sum = 0.;
        if id == 79 {
            self.grain_phase = (self.grain_phase + 1. / (t.sr * 0.03)).fract();
        }
        for tap in &mut self.score.taps[..self.score.len] {
            let delay = smooth(&mut tap.time, tap.target, t.sliding) + wow;
            let read = if id == 79 {
                self.memory
                    .grain(delay, tap.ratio, 0.030 * t.sr, self.grain_phase)
            } else {
                self.memory.read(delay)
            };
            sum += smooth(&mut tap.z, read, tap.alpha) * tap.gain;
        }
        let wet = match id {
            39 => quant(sum, t.qsteps),
            61 => (sum * (1. + a * 4.)).tanh() * 0.62,
            68 => {
                let tail = smooth(&mut self.band, self.input.read(t.sr * 937. / 24000.), 0.53);
                (sum * 1.8 + tail * 0.24).tanh() * 0.76
            }
            128 if self.dropout => sum * 0.08,
            _ => sum,
        };
        let memory = if id == 39 && n % t.sample_hold != 0 {
            self.memory.read(1.)
        } else {
            (x + c * 0.85 * wet).tanh()
        };
        self.memory.write(memory);
        if id == 61 {
            return wet;
        }
        let out = x * (1. - d * 0.45) + wet * d * 2.;
        if id == 68 {
            self.input.write(out);
        }
        out
    }

    fn reverb(&mut self, t: &Settings, m: &ControlModel, s: f32, time: f32) -> f32 {
        let id = t.id;
        let [a, b, c, d] = t.k;
        let sr = t.sr;
        let phase = t.beat();
        // Reverse only the previous beat. The read head never runs ahead of
        // the write cursor, even on the first beat or after tempo automation.
        let source = if id == 54 {
            self.input.read((phase * 2. * 60. / t.bpm * sr).max(1.))
        } else {
            s
        };
        let mut early = 0.;
        for tap in &mut self.room.reflection.taps[..self.room.reflection.len] {
            early += self
                .input
                .read(smooth(&mut tap.time, tap.target, t.sliding))
                * tap.gain;
        }
        self.early = early;
        let solo = matches!(m,ControlModel::DecayLandscape(r) if r.hear_tail);
        let base = source * 0.48 + early;
        let (delay, ratio, size) = match id {
            36 => (0., 2f32.powf(2. * b - 1.), 0.04),
            129 => (b / 3., 2f32.powf(2. * a - 1.), 0.035),
            137 => (0., 2., (320. + b * 1152.) / 24000.),
            _ => (0., 1., 1.),
        };
        let feed = if matches!(id, 36 | 129 | 137) {
            self.grain_phase = (self.grain_phase + 1. / (size * sr)).fract();
            let shifted = self
                .input
                .grain(1. + delay * sr, ratio, size * sr, self.grain_phase);
            match id {
                36 => mix(base, shifted, 0.58),
                129 => base + shifted * 0.76,
                _ => base + shifted * a,
            }
        } else {
            base
        };
        self.input.write(s);
        let mut y = self.room.process(id, feed, sr, time, self.side);
        if let ControlModel::Reflections(r) = m
            && r.solo_wall
        {
            return early;
        }
        if !solo {
            y += early * 0.48;
        }
        if id == 54 {
            y *= phase.powf(0.2 + 3. * b);
            y += s * c * (-phase * 22.).exp();
        }
        if solo { y } else { mix(s, y, d) }
    }

    fn sequence(&mut self, t: &Settings, m: &ui::fx_sequence::Model, s: f32, n: usize) -> f32 {
        let [a, b, c, d] = t.k;
        let beat = t.bpm_phase * t.grid as f64;
        let step = (beat as usize) % m.length.max(1);
        let [echo, gate, stutter, crush]: [f32; 4] =
            std::array::from_fn(|i| m.effective_mix_at(i, step));
        let y = if t.id == 122 {
            if n % t.clock == 0 {
                self.held = s;
            }
            let filtered = smooth(&mut self.band, self.held, lp(3140., t.sr));
            let filtered = filtered - smooth(&mut self.dc, filtered, lp(240., t.sr));
            if n % t.gate == 0 {
                self.dropout = noise(&mut self.seed).abs() < c * 0.6;
            }
            // Keep codec history warm when switching modes. The coded
            // signal incurs a 160-sample frame at the 8 kHz line rate.
            let gsm = self.gsm.as_mut().map(|line| line.tick(filtered, t.sr));
            let mut wet = if a >= 2. / 3. {
                gsm.unwrap_or_else(|| compand(filtered, true))
            } else {
                compand(filtered, a >= 1. / 3.)
            };
            if self.dropout {
                wet *= 0.08;
            }
            wet += 0.24 * echo * self.memory.read(0.0975 * t.sr);
            wet *= 1. - 0.25 * gate;
            wet = mix(wet, self.memory.read(0.020 * t.sr), stutter * 0.55);
            wet = mix(wet, quant(wet, 32.), crush);
            mix(s, wet, d)
        } else {
            let len = t.sr * 60. / (t.bpm * t.grid);
            let delay = if t.id == 30 { 2. * len } else { 1.5 * len };
            let mut v = s + self.memory.read(delay) * a * echo * 0.84;
            if beat.fract() > 0.5 {
                v *= 1. - b * gate;
            }
            let repeat = (len / (2. + (c * 9.).floor())).max(1.);
            let offset = (beat.fract() as f32 * len / repeat).floor() * repeat;
            let snippet = if offset < 1. {
                s
            } else {
                self.input.read(offset)
            };
            v = mix(v, snippet, stutter * 0.87);
            let rough = quant(v, t.qsteps);
            v = mix(
                v,
                if t.id == 30 {
                    rough
                } else {
                    compand(rough, false)
                },
                crush,
            );
            if t.id == 85 {
                smooth(&mut self.band, (v * 1.6).tanh(), 0.67)
            } else {
                v
            }
        };
        self.input.write(s);
        self.memory.write(y);
        y
    }

    fn warp(&mut self, t: &Settings, m: &ui::warp::Model, s: f32, n: usize, time: f32) -> f32 {
        let [a, _, _, d] = t.k;
        if n % t.sample_hold == 0 {
            let mut pins = m.warped_steps;
            if m.bypass_pin {
                let j = m.selected_marker.clamp(1, 7);
                pins[j] = (pins[j - 1] + pins[j + 1]) * 0.5;
            }
            // Remap the most recent complete slices. The transport wraps in time,
            // but the underlying rolling capture is continually overwritten.
            let size = t.sr * 30. / t.bpm;
            let span = (m.tempo_bpm / t.bpm).clamp(0.25, 4.);
            let phase = (self.phase + d * 0.02 * (TAU * 4.3 * time).sin()).rem_euclid(1.) * 8.;
            let seg = pins
                .partition_point(|x| *x < phase)
                .saturating_sub(1)
                .min(7);
            let u = (phase - pins[seg]) / (pins[seg + 1] - pins[seg]).max(0.001);
            let mapped = mix(m.source_steps[seg], m.source_steps[seg + 1], u);
            let pos = ((t.bpm_phase % 4.) as f32 * 2. - mapped).rem_euclid(8.) * size + 2.;
            // Until there is enough capture for the desired slice, process the
            // live input at the requested bit depth and hold frequency.
            let mut sample = if pos > n as f32 {
                s
            } else {
                self.input.read(pos)
            };
            if m.mode_idx == 1 && pos <= n as f32 {
                sample = (sample + self.input.read(pos - 1.) + self.input.read(pos + 1.)) / 3.;
            }
            self.held = quant(sample, t.qsteps);
            self.phase = (self.phase
                + t.sample_hold as f32 * (0.35 + 1.3 * a) * span * t.bpm / (240. * t.sr))
                .fract();
        }
        self.input.write(s);
        self.held
    }

    fn filter(&mut self, t: &Settings, m: &ui::filter_routing::Model, s: f32) -> f32 {
        let [_, b, c, d] = t.k;
        let id = t.id;
        let comb = self.memory.read(t.comb);
        let lp_in = if m.mode() == 1 && m.paths_swapped() {
            s + comb * 0.64
        } else {
            s
        };
        let low = if let Some(ladder) = &mut self.ladder {
            let cutoff = m.lowpass_hz() * (0.12 + 1.8 * t.k[0]);
            ladder.panel(cutoff, b);
            if ladder.raw {
                return s * (1. - d) + ladder.tick(s) * d;
            }
            ladder.tick((lp_in * (1. + c * 6.)).tanh())
        } else {
            smooth(&mut self.poles[0], lp_in, t.cut) + self.bank[0].tick(lp_in) * 0.49
        };
        let feed = if m.mode() == 1 && !m.paths_swapped() {
            low
        } else {
            s
        };
        self.memory.write(feed + comb * t.regen);
        let v = mix(
            low,
            feed + comb * 0.68,
            if m.paths_swapped() {
                m.split()
            } else {
                1. - m.split()
            },
        );
        let v = (0.53 * v + self.bank[1].tick(v)) * t.output_gain;
        match id {
            63 => quant(
                ((self.bank[2].tick(v) + self.bank[3].tick(v)) * (1. + c * 16.)).tanh(),
                t.qsteps,
            ),
            127 => mix(
                s,
                self.bank[4..].iter_mut().map(|f| f.tick(v)).sum::<f32>() * 2.3,
                d,
            ),
            _ => mix(s, v, d),
        }
    }

    fn modulate(&mut self, t: &Settings, m: &ui::curve_brush::Model, s: f32) -> f32 {
        let [a, b, c, d] = t.k;
        let sr = t.sr;
        let lfo = m.sample(self.phase);
        let rate = if t.id == 133 {
            t.bpm / 120.
        } else {
            0.25 + a * a * 6.
        };
        self.phase = (self.phase + rate / sr).fract();
        match t.id {
            52 => {
                let f = 155. * 2f32.powf(0.4 + 4.9 * b * lfo);
                let k = (PI * (f / sr).min(0.464)).tan();
                let coef = (1. - k) / (1. + k);
                let mut v = s + c * 0.86 * self.last;
                for z in &mut self.poles {
                    let next = *z - coef * v;
                    *z = v + coef * next;
                    v = next;
                }
                self.last = v;
                mix(s, v, d)
            }
            86 => {
                let gain = smooth(&mut self.band, ((lfo - b) * 10. + 0.5).clamp(0., 1.), 0.06);
                self.grain_phase = (self.grain_phase + 1. / (sr * 0.026)).fract();
                let shifted =
                    self.input
                        .grain(sr * 0.0058, 1. - c * 0.65, sr * 0.026, self.grain_phase);
                self.input.write(s);
                mix(d * s + shifted * c * 0.57, s, gain)
            }
            133 => {
                let shift = (2. * a - 1. + c * (lfo - 0.5)) * (8. + b * b * 2000.);
                mix(s, self.shifter.tick(s, shift), d)
            }
            _ => s,
        }
    }

    fn vocal(&mut self, t: &Settings, m: &ui::drift::Model, s: f32) -> f32 {
        let [a, _, c, d] = t.k;
        let original = m.original_pitch();
        let j = ((t.bpm_phase * 0.25).fract() * original.len() as f64) as usize;
        let cents = original.get(j).map_or(0., |v| m.corrected_at_index(j) - v);
        let ratio = 2f32.powf(2. * a - 1. + cents / 1200.).clamp(0.2, 2.5);
        let size = 0.039 * t.sr;
        self.grain_phase = (self.grain_phase + 1. / size).fract();
        let mut v = self
            .input
            .grain(0.012 * t.sr, ratio, size, self.grain_phase);
        self.input.write(s);
        if let Some(fft) = &mut self.spectral {
            v = fft.freeze(v, c) + d * 0.52 * self.memory.read(0.2375 * t.sr);
        }
        let formant = 0.58 * v + 1.15 * self.bank[0].tick(v) + self.bank[1].tick(v);
        let out = if t.id == 49 {
            let breath = smooth(&mut self.band, v.abs(), 0.006) * noise(&mut self.seed) * c;
            mix(s, formant + breath, d)
        } else {
            self.memory.write(formant.tanh());
            formant
        };
        if m.hear_original { s } else { out }
    }
    fn ring(&mut self, t: &Settings, m: &ui::sidechain::Model, s: f32) -> f32 {
        use ui::sidechain::TriggerSource;
        let [a, b, c, d] = t.k;
        let freq = t.note * 2f32.powf(3. * b - 1.5);
        let beat = t.beat();
        self.phase = (self.phase + freq / t.sr).fract();
        let osc = (TAU * self.phase).sin();
        let key = if t.external {
            t.key_input
        } else {
            match m.trigger {
                TriggerSource::Kick => {
                    self.grain_phase =
                        (self.grain_phase + freq / t.sr * (1. + 3. * (-beat * 28.).exp())).fract();
                    (TAU * self.grain_phase).sin() * (-beat * 5.).exp()
                }
                TriggerSource::Snare => noise(&mut self.seed) * (-beat * 8.).exp(),
                TriggerSource::Ghost => osc * (TAU * beat).sin().abs(),
                TriggerSource::Midi => osc,
            }
        };
        if m.listen_key {
            return key * 0.42;
        }
        let bass = smooth(&mut self.band, s, lp(184., t.sr));
        let air = s - smooth(&mut self.dc, s, lp(3050., t.sr));
        let mut wet = 0.;
        for (j, part) in [bass, s - bass - air, air].into_iter().enumerate() {
            wet += part * db(m.gain_reduction_db(j, beat));
        }
        let modulator = if t.external {
            key * (0.25 + 1.75 * a)
        } else {
            mix(key, osc, a)
        };
        mix(s, (wet * modulator * (1. + c * 6.)).tanh(), d)
    }

    fn tick(
        &mut self,
        t: &Settings,
        p: &Patch,
        n: usize,
        s: f32,
        time: f32,
        compression: f32,
    ) -> f32 {
        use ControlModel::*;
        let [_, _, c, d] = t.k;
        let out = match &p.model {
            Transfer(_) => self.drive.amp(t, s, &mut self.tone),
            Drive(m) => self.drive.drive(t, m, s),
            GroupEq(_) | SketchEq(_) => {
                let y = self.tone.tick(s);
                if t.id == 132 { y } else { mix(s, y, d) }
            }
            SpectralLimits(m) => self
                .spectral
                .as_mut()
                .map_or(s, |fft| fft.tick(t.id, m, t.sr, t.note, t.k, s)),
            Knee(_) => {
                let wet = s * compression;
                if t.id == 29 {
                    let edge = wet - smooth(&mut self.band, wet, lp(900., t.sr));
                    mix(s, (wet + edge * c * 1.7).tanh(), d)
                } else {
                    let ceiling = 0.1 + d * 0.89;
                    (wet / ceiling).tanh() * ceiling
                }
            }
            FxSequence(m) => self.sequence(t, m, s, n),
            Taps(_) => self.echo(t, n, s, time),
            Reflections(_) | DecayLandscape(_) => self.reverb(t, &p.model, s, time),
            FilterRouting(m) => self.filter(t, m, s),
            CurveBrush(m) => self.modulate(t, m, s),
            Warp(m) => self.warp(t, m, s, n, time),
            Drift(m) => self.vocal(t, m, s),
            HarmonicEq(_) => {
                let wet = self.carrier.tick(
                    t.id,
                    n,
                    t.sr,
                    t.note,
                    t.k,
                    s,
                    &self.input,
                    t.external.then_some(t.key_input),
                    &mut self.seed,
                );
                self.input.write(s);
                self.tone.tick(wet)
            }
            Sidechain(m) => self.ring(t, m, s),
            _ => s,
        };
        clean(out)
    }
}

// Rust port of the Evermind Faust network in 6171_reverb.dsp.
// https://github.com/unicornsasfuel/6171_reverb/blob/ee1d89af1315e92d2d5673fb09208872466b008c/6171_reverb.dsp
// BSD 3-Clause License
//
// Copyright (c) 2023, Daniel "unicornFurnace" Crowley
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

/// Three cascaded Schroeder allpasses and a pair of Gerzon delays inside a
/// stereo feedback loop. Delay lengths are independent across both channels.
pub struct Reverb6171 {
    lines: [[Ring; 4]; 2],
    sr: f32,
    delay_ms: [[f32; 4]; 2],
    previous: [f32; 2],
    level: f32,
    gain: f32,
}
impl Reverb6171 {
    pub fn new(sr: f32) -> Self {
        Self {
            lines: std::array::from_fn(|_| {
                std::array::from_fn(|_| Ring::new((sr * 0.402) as usize))
            }),
            sr,
            delay_ms: [[100., 68., 19.7, 5.9], [112., 53., 21.7, 7.]],
            previous: [0.; 2],
            level: 0.,
            gain: 1.,
        }
    }
    pub fn tick(&mut self, input: [f32; 2], feedback: f32, cross: f32, wet: f32) -> [f32; 2] {
        let mut y = input;
        for (ch, out) in y.iter_mut().enumerate() {
            let mut delayed = 0.;
            let mut write = 0.;
            for (stage, line) in self.lines[ch].iter_mut().enumerate() {
                let old = line.read((0.001 * self.sr * self.delay_ms[ch][stage]).floor());
                // Combining each stage's feedforward and feedback arms here
                // keeps the roundoff behavior of the original network.
                write = match stage {
                    0 => *out - feedback * old,
                    1 | 2 => delayed - feedback * (old - write),
                    _ => delayed + feedback * (self.previous[ch] + write) - old,
                };
                line.write(write);
                delayed = old;
            }
            *out = delayed + write;
        }
        self.previous = [
            (1. - cross) * y[0] + cross * y[1],
            (1. - cross) * y[1] + cross * y[0],
        ];
        let k = 44.1 / self.sr;
        self.level = k * self.gain + (1. - k) * self.level;
        std::array::from_fn(|i| mix(input[i], self.previous[i], wet) * self.level)
    }
}

// Keep the panel-specific additions outside the two upstream engines. The
// default landscape is measured once during construction, never in update.
struct RackPanel {
    fx: crate::fx_upstream::Rack,
    reference: [[f32; 2]; 5],
    rate: f32,
    tapped: Option<usize>,
    coarse: usize,
}
impl RackPanel {
    fn new(id: usize, rate: f32) -> Self {
        let mut reference = [[0.; 2]; 5];
        if id == 87 {
            reference = Self::landscape(&ui::decay_landscape::Model::default());
        }
        Self {
            fx: crate::fx_upstream::Rack::new(rate, id == 87),
            reference,
            rate,
            tapped: None,
            coarse: 0,
        }
    }
    fn landscape(m: &ui::decay_landscape::Model) -> [[f32; 2]; 5] {
        [115., 310., 960., 2400., 9600.].map(|f| [m.band_decay_rt60(f), m.tail_level_db(f)])
    }
    fn configure(&mut self, p: &Patch) {
        let [a, b, c, _] = p.knobs;
        match &p.model {
            ControlModel::Taps(_) => self.fx.delay((a * 5.).round() as usize),
            ControlModel::DecayLandscape(m) => {
                let current = Self::landscape(m);
                let trims = std::array::from_fn(|i| {
                    [
                        (current[i][0] / self.reference[i][0]).clamp(0.1, 10.),
                        db(current[i][1] - self.reference[i][1]).clamp(0.05, 6.),
                    ]
                });
                self.fx.reverb(
                    (a * 4.).round() as usize,
                    b + 0.5,
                    1.75 - 1.5 * c,
                    m.early_ms - 80.,
                    m.hear_tail,
                    trims,
                );
            }
            _ => (),
        }
    }
    fn delay_cc(&mut self, key: u8, value: u8, sample: usize) {
        match key {
            20 | 52 => {
                if key == 20 {
                    self.coarse = (value as usize) << 7;
                }
                let fine = if key == 52 { value as usize } else { 0 };
                self.fx
                    .tap(Some(100 + ((self.coarse + fine) * 1900 + 8191) / 16383));
            }
            21 if value >= 64 => {
                if let Some(previous) = self.tapped {
                    let ms =
                        (1000. * sample.wrapping_sub(previous) as f32 / self.rate).round() as usize;
                    if (100..=2000).contains(&ms) {
                        self.fx.tap(Some(ms))
                    }
                }
                self.tapped = Some(sample);
            }
            22 if value >= 64 => {
                self.fx.tap(None);
                self.tapped = None;
            }
            _ => (),
        }
    }
    fn tick(&mut self, t: &Settings, p: &Patch, x: [f32; 2], sides: &mut [Channel; 2]) -> [f32; 2] {
        let [_, skew, regen, blend] = t.k;
        let wet = self.fx.tick(x, regen * 0.85, |sample| {
            std::array::from_fn(|i| {
                let ch = &mut sides[i];
                let mut sum = 0.;
                for tap in &mut ch.score.taps[..ch.score.len] {
                    let delay = smooth(&mut tap.time, tap.target, t.sliding);
                    sum += smooth(&mut tap.z, ch.memory.read(delay), tap.alpha) * tap.gain;
                }
                ch.memory.write(sample[i]);
                sum * skew
            })
        });
        let solo = matches!(&p.model,ControlModel::DecayLandscape(m) if m.hear_tail);
        if solo || blend == 1. {
            wet
        } else {
            std::array::from_fn(|i| mix(x[i], wet[i], blend))
        }
    }
}

/// Persistent stereo effect instance, owned by the audio thread. Parameters
/// and transport can change independently of the histories. The input clip
/// is supplied by the host as one frame per tick, including for live routing.
struct Centaur {
    circuit: crate::klon::Pedal,
    reference: [f32; 1025],
}
impl Centaur {
    fn new(rate: f32) -> Self {
        let mut reference = [0.; 1025];
        if let ControlModel::Transfer(m) = ui::ControlKind::Transfer.initial() {
            let grid: [f32; 1025] = std::array::from_fn(|i| (i as f32 - 512.) / 192.);
            m.process_buffer(&grid, &mut reference);
        }
        Self {
            circuit: crate::klon::Pedal::new(rate),
            reference,
        }
    }
    fn tick(&mut self, t: &Settings, x: [f32; 2]) -> [f32; 2] {
        // The initial curve is neutral. Editing the graph applies its deviation
        // from that reference to the signal entering the analogue circuit.
        let input = x.map(|v| {
            let u = (v * 192. + 512.).clamp(0., 1024.);
            let i = (u as usize).min(1023);
            let base =
                mix(self.reference[i], self.reference[i + 1], u - i as f32) - self.reference[512];
            v + (t.shape(v) - base)
        });
        self.circuit.tick(input)
    }
}
pub struct Live {
    centaur: Option<Box<Centaur>>,
    params: Settings,
    classic: Option<Box<Reverb6171>>,
    rack: Option<Box<RackPanel>>,
    reducer: Option<Box<crate::fx_upstream::reducer::Reducer>>,
    roots: Option<Box<crate::fx_upstream::zepola::Cascade>>,
    dynamics: Option<crate::fx_more::mda::Dynamics>,
    borato: Option<Box<crate::fx_more::borato::Hall>>,
    tape: Option<Box<crate::fx_upstream::tape::Tape>>,
    channels: [Channel; 2],
    sample: usize,
    clock: f64,
    detector: f32,
    root: u8,
    key: Option<u8>,
    bend: f32,
}
impl Live {
    pub fn new(id: usize, rate: f32, p: &Patch, _clip: &Arc<Vec<[f32; 2]>>, bpm: f32) -> Self {
        let sr = if rate.is_finite() {
            rate.clamp(8000., 384000.)
        } else {
            48000.
        };
        let host_rate = sr;
        let sr = if matches!(id, 78 | 87) { 24000. } else { sr };
        let mut out = Self {
            params: Settings::new(id, sr, p),
            centaur: (id == 15).then(|| Box::new(Centaur::new(sr))),
            classic: (id == 130).then(|| Box::new(Reverb6171::new(sr))),
            tape: (id == 61).then(|| Box::new(crate::fx_upstream::tape::Tape::new(sr))),
            borato: (id == 121).then(|| Box::new(crate::fx_more::borato::Hall::new(sr))),
            dynamics: (id == 29).then(crate::fx_more::mda::Dynamics::default),
            roots: (id == 132).then(Box::default),
            reducer: (id == 123).then(|| Box::new(crate::fx_upstream::reducer::Reducer::new(sr))),
            rack: matches!(id, 78 | 87).then(|| Box::new(RackPanel::new(id, host_rate))),
            channels: std::array::from_fn(|i| Channel::new(id, sr, i as u8, p)),
            sample: 0,
            clock: 0.,
            detector: 0.,
            root: p.note,
            key: None,
            bend: 0.,
        };
        // If only one codec could be acquired, use G.711 on both sides.
        if id == 122 && out.channels.iter().any(|ch| ch.gsm.is_none()) {
            for ch in &mut out.channels {
                ch.gsm = None;
            }
        }
        out.update(p, bpm);
        out
    }

    pub fn update(&mut self, p: &Patch, bpm: f32) {
        self.params.set(p, bpm);
        if let Some(k) = &mut self.centaur {
            k.circuit.update(p.knobs)
        }
        if let Some(rack) = &mut self.rack {
            rack.configure(p);
        }
        if let Some(roots) = &mut self.roots {
            roots.configure(self.params.sr, p.knobs);
        }
        if let Some(d) = &mut self.dynamics {
            d.panel(p.knobs[1], p.knobs[3]);
        }
        if let (Some(hall), ControlModel::DecayLandscape(m)) = (&mut self.borato, &p.model) {
            let [room, motion, diffusion, _] = p.knobs;
            let decay = m.band_decay_rt60(960.);
            let band = |f| m.tail_level_db(f) + 6. * (m.band_decay_rt60(f) / decay).log2();
            hall.set(
                (room * 7.).round() as usize,
                [
                    decay,
                    m.early_ms,
                    band(115.),
                    band(310.),
                    0.5 * (band(2400.) + band(9600.)),
                    500.,
                    motion * 24. - 12.,
                ],
                diffusion,
                m.hear_tail,
            );
        }
        if let (Some(tape), ControlModel::Taps(m)) = (&mut self.tape, &p.model) {
            // Preserve the Atlas factory positions at the upstream gain defaults.
            let gain = |v: f32, anchor: f32, target: f32| {
                if v <= anchor {
                    target - (100. + target) * (1. - v / anchor).powi(3)
                } else {
                    target + (6. - target) * ((v - anchor) / (1. - anchor))
                }
            };
            tape.set(
                gain(p.knobs[0], 0.48, 0.),
                1000. * tap_base(m, self.params.bpm),
                gain(p.knobs[2], 0.53, -6.),
            );
        }
        if self.root != p.note {
            self.root = p.note;
            if self.key.is_none() {
                self.params.note = hz(self.root as f32 + self.bend);
                for ch in &mut self.channels {
                    ch.carrier.pluck(self.params.sr, self.params.note);
                }
            }
        }
        for ch in &mut self.channels {
            ch.configure(&self.params, p);
        }
    }

    /// Spectral attraction, ring modulation and the two vocoders follow the
    /// most recent keyed pitch. Release falls back to the keyboard root.
    pub fn midi(&mut self, [status, key, velocity]: [u8; 3]) {
        if status == 0xfa {
            self.params.bpm_phase = 0.;
            return;
        }
        let pressed = status & 0xf0 == 0x90 && velocity != 0;
        match status & 0xf0 {
            0xb0 if self.params.id == 121 && (20..=28).contains(&key) => {
                if let Some(hall) = &mut self.borato {
                    hall.cc(key, velocity)
                }
                return;
            }
            0xb0 if self.params.id == 124 && (20..=33).contains(&key) => {
                for ch in &mut self.channels {
                    if let Some(pedal) = &mut ch.drive.pedal {
                        pedal.cc(key, velocity)
                    }
                }
                return;
            }
            0xb0 if self.params.id == 29 && (20..=31).contains(&key) => {
                if let Some(d) = &mut self.dynamics {
                    d.cc(key, velocity)
                }
                return;
            }
            0xb0 if self.params.id == 34 && (20..=29).contains(&key) => {
                for ch in &mut self.channels {
                    if let Some(sat) = &mut ch.drive.saturator {
                        sat.cc(key, velocity)
                    }
                }
                return;
            }
            0xb0 if self.params.id == 58 && (20..=23).contains(&key) => {
                for ch in &mut self.channels {
                    match key {
                        20 => ch.drive.crispy_odd_first = velocity >= 64,
                        21 => ch.drive.crispy_offset = velocity >= 64,
                        22 => {
                            ch.drive.crispy_factor =
                                1 << ((velocity.min(127) as u32 * 4 + 63) / 127)
                        }
                        23 => ch.drive.crispy_raw = velocity >= 64,
                        _ => (),
                    }
                }
                return;
            }
            0xb0 if self.params.id == 67 && matches!(key, 20 | 21) => {
                for ch in &mut self.channels {
                    if let Some(controls) = &mut ch.ladder {
                        controls.cc(key, velocity)
                    }
                }
                return;
            }
            0xb0 if self.params.id == 61 && matches!(key, 20..=22 | 52) => {
                if let Some(tape) = &mut self.tape {
                    tape.cc(key, velocity)
                }
                return;
            }
            0xb0 if self.params.id == 132 && matches!(key,20..=31|57..=59) => {
                if let Some(roots) = &mut self.roots {
                    roots.cc(key, velocity, self.params.sr, self.params.k)
                }
                return;
            }
            0xb0 if self.params.id == 123 && (20..=38).contains(&key) => {
                if let Some(reducer) = &mut self.reducer {
                    reducer.cc(key, velocity)
                }
                return;
            }
            0xb0 if self.params.id == 78 => {
                if let Some(rack) = &mut self.rack {
                    rack.delay_cc(key, velocity.min(127), self.sample)
                }
                return;
            }
            0xc0 if self.params.id == 99 && key < 7 => {
                self.params.program = key as usize;
                self.params.update_algorithm();
                return;
            }
            0xb0 if self.params.id == 99 && (20..=21).contains(&key) => {
                self.params.clip[key as usize - 20] = velocity >= 64;
                self.params.update_algorithm();
                return;
            }
            0xb0 if matches!(self.params.id, 135 | 136) && key == 20 => {
                self.params.external = velocity >= 64;
                return;
            }
            0xb0 if self.params.id == 130 && (20..=28).contains(&key) => {
                if let Some(network) = &mut self.classic {
                    let i = key as usize - 20;
                    if i == 8 {
                        network.gain = db(((velocity as f32 - 64.) * 0.375).clamp(-24., 24.));
                    } else {
                        network.delay_ms[i / 4][i % 4] =
                            1. + 399. * velocity.min(127) as f32 / 127.;
                    }
                }
                return;
            }
            0x90 if pressed => self.key = Some(key.min(127)),
            0x90 | 0x80 if self.key == Some(key) => self.key = None,
            0xb0 if matches!(key, 120 | 123) => {
                if key == 120
                    && let Some(k) = &mut self.centaur
                {
                    k.circuit.reset();
                }
                self.key = None;
                self.bend = 0.;
            }
            0xe0 => {
                self.bend =
                    (((velocity as u16 & 127) << 7 | (key as u16 & 127)) as f32 - 8192.) / 4096.;
            }
            _ => return,
        }
        self.params.note = hz(self.key.unwrap_or(self.root) as f32 + self.bend);
        if pressed {
            for ch in &mut self.channels {
                ch.carrier.pluck(self.params.sr, self.params.note);
                if self.params.id == 136 {
                    ch.phase = 0.;
                }
            }
        }
    }

    pub fn pop_midi(&mut self) -> Option<[u8; 3]> {
        None
    }

    pub fn tick(&mut self, p: &Patch, input: [f32; 2], _clip: &[[f32; 2]]) -> [f32; 2] {
        let t = &mut self.params;
        let mut x = input.map(clean);
        if let Some(k) = &mut self.centaur {
            return k.tick(t, x);
        }
        if t.external {
            t.key_input = x[1];
            x[1] = x[0];
        }
        for (v, goal) in t.k.iter_mut().zip(p.knobs) {
            if (*v - goal).abs() < 1e-5 {
                *v = goal;
            } else {
                smooth(v, goal, t.sliding);
            }
        }
        if let Some(hall) = &mut self.borato {
            let wet = hall.tick(x);
            let blend = if hall.tail { 1. } else { t.k[3] };
            return std::array::from_fn(|i| {
                0.95 * ((x[i] * (1. - blend) + wet[i] * blend) / 0.95).tanh()
            });
        }
        if let Some(rack) = &mut self.rack {
            let y = rack.tick(t, p, x, &mut self.channels);
            self.sample = self.sample.wrapping_add(1);
            return y.map(|s| 0.95 * (s / 0.95).tanh());
        }
        // Stereo peak linking prevents a centered signal wandering when
        // a loud transient occurs on a single input.
        let mut compression = 1.;
        if let ControlModel::Knee(m) = &p.model {
            let peak = x[0].abs().max(x[1].abs()) * t.input_gain;
            let coeff = if peak > self.detector {
                t.attack
            } else {
                t.release
            };
            smooth(&mut self.detector, peak, coeff);
            let level = 20. * self.detector.max(0.003981).log10();
            compression = t.input_gain * db(m.raw_transfer_db(level) + t.makeup - level);
        }
        let ms = matches!(&p.model,ControlModel::GroupEq(m) if m.ms_mode);
        if ms {
            x = [(x[0] + x[1]) * 0.5, (x[0] - x[1]) * 0.5];
        }
        let mut y = std::array::from_fn(|ch| {
            self.channels[ch].tick(t, p, self.sample, x[ch], self.clock as f32, compression)
        });
        if let Some(tape) = &mut self.tape {
            let native = tape.tick(x);
            let [_, wow, _, blend] = t.k;
            y = std::array::from_fn(|i| x[i] * (1. - blend) + (native[i] + wow * y[i]) * blend);
        }
        if let Some(d) = &mut self.dynamics {
            let native = d.tick(if d.raw {
                x
            } else {
                x.map(|s| s * t.input_gain)
            });
            y = if d.raw {
                native
            } else {
                std::array::from_fn(|i| mix(native[i], y[i], t.k[2] * 0.75))
            };
        }
        if let Some(roots) = &mut self.roots {
            y = roots.process(x, y)
        }
        if let Some(reducer) = &mut self.reducer {
            let [replace, square, tracking, blend] = t.k;
            reducer.response(tracking >= 0.5);
            y = reducer.tick(x, y, replace, square, blend);
        }
        if let Some(network) = &mut self.classic {
            let [topology, feedback, cross, wet] = t.k;
            let mut classic = network.tick(x, feedback * 0.9, cross, wet);
            if topology >= 0.5 && !matches!(&p.model,ControlModel::Reflections(r) if r.solo_wall) {
                for (v, ch) in classic.iter_mut().zip(&self.channels) {
                    *v += ch.early * 0.48 * wet;
                }
                y = classic;
            }
        }
        if ms {
            y = [y[0] + y[1], y[0] - y[1]];
        }
        self.sample = self.sample.wrapping_add(1);
        t.bpm_phase += t.bpm as f64 / (60. * t.sr as f64);
        self.clock += 1. / t.sr as f64;
        if self.clock >= 100. {
            self.clock -= 100.;
        }
        y.map(|s| 0.95 * (s / 0.95).tanh())
    }
}
