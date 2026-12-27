//! Offline mono effect studies. All time constants use the same clock as the
//! transport. Each processor is stateless between renders for repeatable A/B.
use crate::common::{LEN, Patch, RATE, Take};
use gedk::audio_controls::{self as ui, ControlModel};
use std::f32::consts::{PI, TAU};
const SR: f32 = RATE as f32;
type Knobs = [f32; 4];

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn db(x: f32) -> f32 {
    10f32.powf(x / 20.)
}
fn hz(note: f32) -> f32 {
    440. * 2f32.powf((note - 69.) / 12.)
}
fn lp(f: f32) -> f32 {
    1. - (-TAU * f / SR).exp()
}
fn smooth(y: &mut f32, x: f32, c: f32) -> f32 {
    *y += (x - *y) * c;
    *y
}
fn read(x: &[f32], pos: f32) -> f32 {
    if pos < 0. || pos >= x.len() as f32 {
        return 0.;
    }
    let i = pos as usize;
    mix(x[i], x.get(i + 1).copied().unwrap_or(0.), pos.fract())
}
fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0f32, |m, y| m.max(y.abs()))
}
fn peaks(x: &[f32]) -> Vec<f32> {
    x.chunks(188).map(peak).collect()
}
fn blend(y: &mut [f32], x: &[f32], wet: f32) {
    for (out, &dry) in y.iter_mut().zip(x) {
        *out = mix(dry, *out, wet);
    }
}
fn noise(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state as i32 as f32 / 2147483648.
}

// Coefficients are normalized to a0=1. Transposed direct form II keeps
// changing source buffers independent of filter history.
#[derive(Clone, Copy)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    z: [f32; 2],
}
impl Biquad {
    fn make(freq: f32, q: f32, gain: Option<f32>) -> Self {
        let (s, c) = (TAU * freq.clamp(24., 0.47 * SR) / SR).sin_cos();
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
    fn apply(&mut self, y: &mut [f32]) {
        for v in y {
            *v = self.tick(*v);
        }
    }
}
fn bell(y: &mut [f32], freq: f32, q: f32, gain: f32) {
    Biquad::make(freq, q, Some(gain)).apply(y)
}

// 1024-point real input, complex radix-2 butterflies. The overlap-add
// processor also uses this transform for the editor's log-frequency display.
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
fn spectrum(x: &[f32]) -> Vec<f32> {
    let mut avg = [0f32; FFT / 2 + 1];
    for frame in x.chunks(FFT).step_by(3) {
        let mut b = [[0.; 2]; FFT];
        for (j, &v) in frame.iter().enumerate() {
            b[j][0] = v * (PI * j as f32 / FFT as f32).sin();
        }
        transform(&mut b, false);
        for (dst, [r, i]) in avg.iter_mut().zip(b) {
            *dst += r * r + i * i;
        }
    }
    let p = peak(&avg).max(1e-10);
    (0..200)
        .map(|i| {
            let freq = 20. * 1000f32.powf(i as f32 / 199.);
            let bin = freq * FFT as f32 / SR;
            let mag = read(&avg, bin);
            (1. + (mag / p).max(1e-8).log10() / 6.).clamp(0., 1.)
        })
        .collect()
}
/// Replace editor example data on source changes, keeping user gestures intact.
pub fn load_signal(model: &mut ControlModel, input: &[f32]) {
    use ControlModel::*;
    match model {
        GroupEq(m) => m.set_spectrum(&spectrum(input)),
        SketchEq(m) => m.set_spectrum(&spectrum(input)),
        Drive(m) => m.set_spectrum(spectrum(input)),
        HarmonicEq(m) => m.set_spectrum(&spectrum(input)),
        SpectralLimits(m) => m.set_spectrum(&spectrum(input)),
        Warp(m) => m.set_waveform(peaks(input)),
        Sidechain(m) => m.set_waveforms(&[], &peaks(input)),
        Knee(m) => {
            let mut bins = [0.; 64];
            for frame in input.chunks(48) {
                let level = 20. * peak(frame).max(1e-6).log10();
                bins[((level + 48.) * 63. / 48.).clamp(0., 63.) as usize] += 1.;
            }
            let top = peak(&bins).max(1.);
            m.set_histogram(&bins.map(|x| x / top));
        }
        Drift(m) => {
            // Local positive-going zero-crossing periods give a coarse
            // pitch curve, expressed as cents relative to its median.
            let mut periods = Vec::new();
            let mut last = None;
            for (i, w) in input.windows(2).enumerate() {
                if w[0] <= 0. && w[1] > 0. {
                    let t = i as f32 - w[0] / (w[1] - w[0]);
                    if let Some(before) = last {
                        periods.push((t, t - before));
                    }
                    last = Some(t);
                }
            }
            let mut raw = Vec::new();
            let mut j = 0;
            for i in 0..200 {
                let end = (i + 1) as f32 * input.len() as f32 / 200.;
                let mut sum = 0.;
                let mut n = 0;
                while j < periods.len() && periods[j].0 < end {
                    sum += periods[j].1;
                    n += 1;
                    j += 1;
                }
                raw.push(if n > 0 {
                    sum / n as f32
                } else {
                    raw.last().copied().unwrap_or(SR / 220.)
                });
            }
            let mut sorted = raw.clone();
            sorted.sort_by(f32::total_cmp);
            m.set_pitch_contour(
                (0usize..raw.len())
                    .map(|i| {
                        let mut tri = [
                            raw[i.saturating_sub(1)],
                            raw[i],
                            raw[(i + 1).min(raw.len() - 1)],
                        ];
                        tri.sort_by(f32::total_cmp);
                        (1200. * (sorted[100] / tri[1].max(1e-6)).log2()).clamp(-200., 200.)
                    })
                    .collect(),
            );
        }
        _ => {}
    }
}
pub fn render(id: usize, p: &Patch, input: &[f32]) -> Take {
    use ControlModel::*;
    let k = p.knobs;
    let note = hz(p.note as f32);
    let mut y = match &p.model {
        Transfer(m) => amp(id, m, k, input),
        Drive(m) => drive(id, m, k, input),
        GroupEq(m) => equalizer(id, m, k, input),
        SketchEq(m) => {
            let [depth, tilt, shift, blend_amount] = k;
            let mut out = input.to_vec();
            for band in m.bands() {
                bell(
                    &mut out,
                    band.freq_hz * 2f32.powf(shift * 2. - 1.),
                    band.q,
                    band.gain_db * depth * 2.,
                );
            }
            bell(&mut out, 220., 0.43, 12. * (0.5 - tilt));
            bell(&mut out, 4100., 0.43, 12. * (tilt - 0.5));
            blend(&mut out, input, blend_amount);
            out
        }
        SpectralLimits(m) => spectral(id, m, k, input, note),
        FxSequence(m) => sequence(id, m, k, input),
        Taps(m) => echo(id, m, k, input),
        Knee(m) => compressor(id, m, k, input),
        Reflections(_) | DecayLandscape(_) => room(id, &p.model, k, input),
        FilterRouting(m) => filters(id, m, k, input),
        CurveBrush(m) => modulate(id, m, k, input),
        Warp(m) => broken(m, k, input),
        Drift(m) => vocal(id, m, k, input),
        HarmonicEq(m) => vocoder(id, m, k, input, note),
        Sidechain(m) => ring(m, k, input, note),
        _ => input.to_vec(),
    };
    // Soft safety ceiling, not peak normalization. Gain controls and
    // level-matching remain audible across settings.
    for v in &mut y {
        *v = 0.95 * (*v / 0.95).tanh();
    }
    let info = if peak(&y) < 1e-6 {
        "Silence".to_string()
    } else {
        "Output".into()
    };
    Take {
        samples: y,
        info,
        ..Default::default()
    }
}

fn amp(id: usize, m: &ui::transfer::Model, [a, b, c, d]: Knobs, x: &[f32]) -> Vec<f32> {
    let mut pre = Vec::with_capacity(LEN);
    let (mut low, mut env, mut band, mut phase, mut last, mut tracking) =
        (0., 0., 0., 0., 0usize, 0.);
    let center = 75. * 20f32.powf(a);
    let mut detector = Biquad::make(center, 1. + 6. * b, None);
    let gain = db(28. * a);
    let sine = crate::sine::Shaper::from_controls([a, b, c, d]);
    for (i, &s) in x.iter().enumerate() {
        let bass = smooth(&mut low, s, 0.05);
        let edge = s - smooth(&mut band, s, 0.34);
        let strength = smooth(&mut env, s.abs(), 0.002);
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
            99 => sine.process_sample(s),
            124 => {
                let y = detector.tick(s);
                if y > 0. && phase <= 0. {
                    let period = i - last;
                    let ratio = period as f32 * center / SR;
                    tracking = if (ratio - 1.).abs() < 0.10 + b * 0.68 {
                        1.
                    } else {
                        tracking * 0.3
                    };
                    last = i;
                }
                phase = y;
                tracking *= 0.999;
                y.signum() * tracking * (22. * y.abs() - c * 0.34).clamp(0., 0.65)
            }
            _ => s,
        };
        pre.push(v);
    }
    let mut y = vec![0.; LEN];
    m.process_buffer(&pre, &mut y);
    let offset = m.eval_transfer(0.);
    let mut dc = 0.;
    for v in &mut y {
        *v -= offset;
        *v = (*v - smooth(&mut dc, *v, 0.005)) * 0.72;
    }
    match id {
        15 => {
            blend(&mut y, x, 1. - c);
            for v in &mut y {
                *v *= d * 1.6;
            }
        }
        94 => bell(&mut y, 750., 0.8, (c - 0.5) * 16.),
        124 => blend(&mut y, x, d),
        _ => {}
    }
    let cutoff = match id {
        4 | 13 => 8200. - d * 6550.,
        21 | 33 => 600. + 7500. * c,
        15 => 1800. + 6500. * b,
        _ => 10500.,
    };
    let coeff = lp(cutoff);
    let mut spk = 0.;
    for v in &mut y {
        *v = smooth(&mut spk, *v, coeff);
    }
    y
}
fn drive(id: usize, m: &ui::drive::Model, [a, b, c, d]: Knobs, x: &[f32]) -> Vec<f32> {
    let [l, h] = m.crossovers_hz.map(lp);
    let gains = m.drive_db.map(db);
    let makeup = if m.match_gain {
        db(m.output_makeup_db())
    } else {
        1.
    };
    let (mut low, mut mid, mut prev, mut env, mut filtered) = (0., 0., 0., 0., 0.);
    let mut poles = [0.; 4];
    let mut levels = [0.; 5];
    let mut phases = [0.; 5];
    let freqs = [95., 330., 1080., 3690.].map(lp);
    let mut y = Vec::with_capacity(LEN);
    for &s in x {
        let bass = smooth(&mut low, s, l);
        let top = s - smooth(&mut mid, s, h);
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
                let bias = smooth(&mut env, v.abs(), 0.005) * b;
                (((v * (1. + a * 7.) - bias).tanh() + bias.tanh()) * 0.55 + top * c) * d * 2.
            }
            7 => {
                let desk = (v * (1. + a * 3.)).atan();
                let tape = (desk * (1. + b * 2.)).tanh();
                let out = smooth(&mut filtered, tape, 0.95 - c * 0.79);
                (out + bass * d * 1.7) * 0.66
            }
            27 => {
                let head_a = (v * (1. + a * 6.)).tanh();
                let head_b = ((v - bass * 0.8) * (1. + b * 11.)).atan();
                smooth(&mut filtered, mix(head_a, head_b, c), 0.12 + 0.86 * d) * 0.7
            }
            34 => {
                let val = (v - bass * b) * (1. + a * 13.);
                let mut sum = 0.;
                for j in 1..=4 {
                    sum += mix(prev, val, j as f32 * 0.25).tanh();
                }
                prev = val;
                smooth(&mut filtered, 0.14 * sum + bass * c, 0.88 - 0.68 * d)
            }
            58 => {
                let hot = v * (1. + a * 4.) + top * b;
                mix(s, mix(hot.clamp(-0.68, 0.68), hot.tanh() * 0.68, c), d)
            }
            123 => {
                let mut rem = v;
                let mut out = 0.;
                for j in 0..5 {
                    let part = if j == 4 {
                        rem
                    } else {
                        smooth(&mut poles[j], v, freqs[j]) - (v - rem)
                    };
                    rem -= part;
                    let level = smooth(&mut levels[j], part.abs(), 0.0004 + c * 0.04);
                    phases[j] = (phases[j] + [56., 180., 625., 2010., 5620.][j] / SR).fract();
                    let tone = (TAU * phases[j]).sin();
                    out += mix(part, level * mix(tone, tone.signum(), b), a);
                }
                mix(s, out, d)
            }
            _ => v,
        };
        y.push(r)
    }
    y
}
fn equalizer(id: usize, m: &ui::group_eq::Model, [a, b, c, d]: Knobs, x: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    for (i, band) in m.bands().iter().enumerate() {
        if !m.solo_group || band.selected {
            bell(&mut y, band.freq_hz, band.q, m.effective_gain_db(i));
        }
    }
    if id == 132 {
        let (pr, zr) = (0.45 + 0.532 * b, 0.45 + 0.55 * d);
        let angle = |v: f32| TAU * 50. * 175f32.powf(v) / SR;
        Biquad {
            b: [1., -2. * zr * angle(c).cos(), zr * zr],
            a: [-2. * pr * angle(a).cos(), pr * pr],
            z: [0.; 2],
        }
        .apply(&mut y);
    } else {
        let gains = if id == 16 {
            [(a - 0.5) * 22., (b - 0.5) * 22., (c - 0.5) * 22.]
        } else {
            [a * 9., -b * 8., c * 14.]
        };
        for ((f, q), g) in [(98., 0.53), (1350., 0.9), (8200., 0.48)]
            .into_iter()
            .zip(gains)
        {
            bell(&mut y, f, q, g);
        }
        blend(&mut y, x, d);
    }
    y
}
fn spectral(
    id: usize,
    m: &ui::spectral_limits::Model,
    [a, b, c, d]: Knobs,
    x: &[f32],
    note: f32,
) -> Vec<f32> {
    let mut y = vec![0.; LEN];
    const HALF: usize = FFT / 2;
    let mut limits = [0.; HALF];
    for (i, v) in limits.iter_mut().enumerate() {
        let hz = (i as f32 * SR / FFT as f32).max(20.);
        *v = m.limit_at_u((hz / 20.).log10() / 3.);
    }
    let window: [f32; FFT] = std::array::from_fn(|i| (PI * i as f32 / FFT as f32).sin());
    let mut envelope = [0f32; HALF];
    let release = (-1000. * HALF as f32 / (SR * m.release_ms)).exp();
    let mut seed = 180;
    for end in (HALF..LEN + FFT).step_by(HALF) {
        let mut z = [[0.; 2]; FFT];
        for i in 0..FFT {
            if let Some(s) = (end + i).checked_sub(FFT).and_then(|k| x.get(k)) {
                z[i][0] = s * window[i];
            }
        }
        transform(&mut z, false);
        let mut out = [[0.; 2]; FFT];
        for i in 1..HALF {
            let [r, im] = z[i];
            let amp = (r * r + im * im).sqrt();
            envelope[i] = amp.max(envelope[i] * release);
            let weight = (envelope[i] / (0.4 + m.focus * 15.)).min(1.);
            let mut amount = db(limits[i] * weight * if m.expand_mode { 1. } else { -1. });
            let dest = if id == 17 {
                if amp < 0.005 * 3000f32.powf(b) {
                    amount *= 0.08;
                }
                let root = note * FFT as f32 / SR;
                let f = i as f32 + noise(&mut seed) * a * a * 72.;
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
        transform(&mut out, true);
        for i in 0..FFT {
            if let Some(v) = (end + i).checked_sub(FFT).and_then(|k| y.get_mut(k)) {
                *v += out[i][0] * window[i] / FFT as f32;
            }
        }
    }
    if m.hear_cuts {
        for (v, &s) in y.iter_mut().zip(x) {
            *v = s - *v;
        }
    } else {
        blend(&mut y, x, d);
    }
    y
}
fn compressor(id: usize, m: &ui::knee::Model, [a, b, c, d]: Knobs, x: &[f32]) -> Vec<f32> {
    let attack = 1. / (1. + SR * b * b * 0.06);
    let release = 1. / (SR * (0.016 + if id == 42 { c * 0.45 } else { b * 0.26 }));
    let makeup = if m.match_gain { m.makeup_gain_db() } else { 0. };
    let input_gain = db(a * 24. - 9.);
    let mut env = 0.;
    let mut bass = 0.;
    x.iter()
        .map(|&dry| {
            let s = dry * input_gain;
            let coeff = if s.abs() > env { attack } else { release };
            smooth(&mut env, s.abs(), coeff);
            let level = 20. * env.max(0.003981).log10();
            let wet = s * db(m.raw_transfer_db(level) + makeup - level);
            if id == 29 {
                let edge = wet - smooth(&mut bass, wet, 0.21);
                mix(dry, (wet + edge * c * 1.7).tanh(), d)
            } else {
                let ceiling = 0.1 + d * 0.89;
                (wet / ceiling).tanh() * ceiling
            }
        })
        .collect()
}
fn quant(s: f32, steps: f32) -> f32 {
    (s * steps).round() / steps
}
use crate::telecom::round_trip as compand;
fn sequence(id: usize, m: &ui::fx_sequence::Model, [a, b, c, d]: Knobs, x: &[f32]) -> Vec<f32> {
    let len = [12000, 6000, 4000, 3000, 2000, 1500][m.grid_index];
    let mut y = vec![0.; LEN];
    let mut seed = 19;
    let mut held = false;
    let mut band = 0.;
    let mut dc = 0.;
    let levels = 2f32.powf(3. + d * 11.);
    let repeat = (len / (2 + (c * 9.) as usize)).max(1);
    for i in 0..LEN {
        let step = i / len % m.length;
        let [echo, gate, stutter, crush]: [f32; 4] =
            std::array::from_fn(|lane| m.effective_mix_at(lane, step));
        let pos = i % len;
        let mut v = x[i];
        if id == 122 {
            let divider = 2 + (b * 6.) as usize;
            let mut s = x[i - i % divider];
            s = smooth(&mut band, s, 0.56);
            s -= smooth(&mut dc, s, 0.061);
            if i % 480 == 0 {
                held = noise(&mut seed).abs() < c * 0.6;
            }
            let mut wet = compand(s, a > 0.5);
            if held {
                wet *= 0.08;
            }
            wet += 0.24 * echo * read(&y, i as f32 - 2340.);
            wet *= 1. - 0.25 * gate;
            wet = mix(wet, read(&y, i as f32 - 480.), stutter * 0.55);
            wet = mix(wet, quant(wet, 32.), crush);
            y[i] = mix(v, wet, d);
        } else {
            let delay = if id == 30 { len * 2 } else { len * 3 / 2 };
            if i >= delay {
                v += y[i - delay] * a * echo * 0.84;
            }
            if pos > len / 2 {
                v *= 1. - b * gate;
            }
            v = mix(v, x[i - pos + pos % repeat], stutter * 0.87);
            let rough = if id == 30 {
                quant(v, levels)
            } else {
                compand(quant(v, levels), false)
            };
            v = mix(v, rough, crush);
            y[i] = if id == 85 {
                smooth(&mut band, (v * 1.6).tanh(), 0.67)
            } else {
                v
            };
        }
    }
    y
}
fn broken(m: &ui::warp::Model, [a, b, c, d]: Knobs, x: &[f32]) -> Vec<f32> {
    let mut pins = m.warped_steps;
    if m.bypass_pin {
        let j = m.selected_marker.clamp(1, 7);
        pins[j] = (pins[j - 1] + pins[j + 1]) * 0.5;
    }
    let period = 1 + (b * b * 23.) as usize;
    let steps = 2f32.powf(3. + c * 11.);
    let mut held = 0.;
    let mut y = vec![0.; LEN];
    for (i, v) in y.iter_mut().enumerate() {
        if i % period == 0 {
            let pos = i as f32 * (0.35 + 1.3 * a) * m.tempo_bpm / 120.
                + d * 120. * (TAU * i as f32 * 4.3 / SR).sin();
            let t = (pos * 8. / LEN as f32).rem_euclid(8.);
            let seg = pins.partition_point(|s| *s < t).saturating_sub(1).min(7);
            let u = (t - pins[seg]) / (pins[seg + 1] - pins[seg]).max(0.001);
            let mapped = mix(m.source_steps[seg], m.source_steps[seg + 1], u) * LEN as f32 / 8.;
            let sample = if m.mode_idx == 1 {
                (read(x, mapped - 1.) + read(x, mapped) + read(x, mapped + 1.)) / 3.
            } else {
                read(x, mapped)
            };
            held = quant(sample, steps);
        }
        *v = held;
    }
    y
}
// Two half-overlapped Hann grains. Source position is anchored at the
// window centre, avoiding a cumulative clock drift when pitch changes.
fn grain(x: &[f32], pos: f32, ratio: f32, window: f32) -> f32 {
    let phase = (pos / window).rem_euclid(1.);
    let a = read(x, pos + (phase - 0.5) * window * (ratio - 1.));
    let b = read(
        x,
        pos + ((phase + 0.5).fract() - 0.5) * window * (ratio - 1.),
    );
    mix(a, b, 0.5 + 0.5 * (TAU * phase).cos())
}
fn echo(id: usize, m: &ui::taps::Model, [a, b, c, d]: Knobs, x: &[f32]) -> Vec<f32> {
    let base = if m.mode == 0 {
        [62.5, 83.333, 125., 166.667, 250., 375., 500., 750., 1000.]
            [(m.time_norm * 8.).round() as usize]
    } else {
        40. + m.time_norm * 760.
    };
    let mut taps = Vec::new();
    let mut seed = 418;
    for t in m.taps() {
        let time = m.effective_tap_time(t);
        let span = match id {
            45 => 0.35 + a * 1.45,
            78 => 1.7 - a * 1.35,
            _ => 1.,
        };
        let offset = match id {
            45 | 78 => b * t.channel as f32 * 40.,
            128 => noise(&mut seed) * a * 46.,
            _ => 0.,
        };
        let dist = (base * (0.28 + time * 3.8) * span + offset).max(5.) * (SR / 1000.);
        let level = t.level * (1. - 0.32 * time);
        let brightness = lp(8300. * m.tap_brightness(time));
        taps.push((dist, level, brightness, t.channel));
        if id == 18 {
            taps.push((
                dist * (1.11 + 0.45 * b),
                level * a * 0.58,
                brightness * 0.8,
                0,
            ));
            taps.push((
                dist * (1.45 + 0.85 * b),
                level * a * 0.34,
                brightness * 0.6,
                1,
            ));
        }
    }
    if id == 128 {
        for ratio in [0.38, 1.88] {
            taps.push((base * ratio * SR / 1000., 0.38, 0.45, 0));
        }
    }
    let norm = taps.iter().map(|t| t.1).sum::<f32>().max(1.);
    let mut out = vec![0.; LEN];
    let mut memory = vec![0.; LEN];
    let mut filtered = vec![0.; taps.len()];
    let mut dropout = false;
    let mut tail = 0.;
    let ratio = 2f32.powf(((a * 24. - 12.).round() + b - 0.5) / 12.);
    let hold = 1 + (a * 7.) as usize;
    let levels = 2f32.powf(11. - b * 8.);
    for i in 0..LEN {
        let t = i as f32 / SR;
        if i % 1500 == 0 {
            dropout = noise(&mut seed).abs() < b * 0.7;
        }
        let wow = match id {
            61 | 68 => {
                26. * b * (TAU * 1.75 * t).sin()
                    + if id == 68 {
                        6. * a * (TAU * 10.3 * t).sin()
                    } else {
                        0.
                    }
            }
            _ => 0.,
        };
        let mut sum = 0.;
        for (j, &(delay, level, alpha, side)) in taps.iter().enumerate() {
            let pos = i as f32 - delay - wow;
            if pos < 0. {
                continue;
            }
            let v = if id == 79 {
                grain(
                    &memory,
                    pos,
                    if side == 0 { ratio } else { 1. / ratio },
                    720.,
                )
            } else {
                read(&memory, pos)
            };
            sum += smooth(&mut filtered[j], v, alpha) * level;
        }
        sum /= norm;
        let wet = match id {
            39 => quant(sum, levels),
            61 => (sum * (1. + a * 4.)).tanh() * 0.62,
            68 => {
                tail = 0.47 * tail + 0.53 * read(&out, i as f32 - 937.);
                (sum * 1.8 + tail * 0.24).tanh() * 0.76
            }
            78 => quant(sum, 2047.),
            128 if dropout => sum * 0.08,
            _ => sum,
        };
        memory[i] = if id == 39 && i % hold != 0 {
            memory[i - 1]
        } else {
            (x[i] + c * 0.85 * wet).tanh()
        };
        out[i] = x[i] * (1. - d * 0.45) + wet * d * 2.;
    }
    out
}
// Parallel recirculating delays followed by serial Schroeder all-pass stages.
// The frequency decay plot determines gain per round trip, not a fixed EQ.
fn room(id: usize, m: &ControlModel, [a, b, c, d]: Knobs, x: &[f32]) -> Vec<f32> {
    let mut source = x.to_vec();
    if id == 54 {
        source.reverse();
    }
    let mut early = vec![0.; LEN];
    let mut solo = false;
    let mut rt = [1.5; 3];
    let mut levels = [1.; 3];
    match m {
        ControlModel::Reflections(r) => {
            for tap in r.compute_reflections() {
                if r.solo_wall && tap.wall != r.selected_wall {
                    continue;
                }
                let lag = (tap.delay_ms * 0.001 * SR) as usize;
                for (v, &s) in early.iter_mut().skip(lag).zip(&source) {
                    *v += s * tap.gain * 0.23;
                }
            }
            if r.solo_wall {
                return early;
            }
        }
        ControlModel::DecayLandscape(r) => {
            solo = r.hear_tail;
            for (i, hz) in [115., 420., 2400.].into_iter().enumerate() {
                rt[i] = r.band_decay_rt60(hz);
                levels[i] = db(r.tail_level_db(hz));
            }
            let lag = (r.early_ms * SR / 1000.) as usize;
            for (v, &s) in early.iter_mut().skip(lag).zip(&source) {
                *v = s * 0.58;
            }
        }
        _ => {}
    }
    let (scale, decay, motion, diffusion, damping) = match id {
        36 => (1., 0.5 + 12. * a, 0.01, 0.65, 0.16 + c * 0.72),
        41 => (0.5 + a, 1., 0., b, c),
        54 => (0.67 + 0.8 * a, 0.24 + 2. * a, 0., b, 0.45),
        87 => (0.45 + b, 0.6 + b, 0., 0.5, c),
        121 => (0.6 + a, 1.2, b, c, 0.50),
        129 => (0.6 + b, 0.8 + c, 0.25, c, 0.29),
        130 => (1., 0.24 + 1.55 * b, 0., c, 0.14),
        131 => (1. + a * 2., 1.5 + 9. * b, c, 0.83, 0.46),
        137 => (1., 0.6 + 4. * c, 0.18, 0.66, 0.28),
        _ => (1., 1., 0., 0.5, 0.5),
    };
    let lengths = match id {
        87 => [
            [403, 479, 521, 607],
            [503, 631, 709, 863],
            [709, 857, 911, 1009],
            [827, 971, 1267, 1283],
            [1073, 1297, 1447, 1553],
        ][(a * 4.99) as usize],
        130 if a < 0.5 => [719, 883, 991, 1049],
        130 => [929, 1031, 1073, 1193],
        131 => [1367, 1777, 2063, 2399],
        _ => [733, 881, 953, 1093],
    };
    let mut feed = Vec::with_capacity(LEN);
    for i in 0..LEN {
        let base = source[i] * 0.48 + early[i];
        let v = match id {
            36 => mix(
                base,
                grain(&source, i as f32, 2f32.powf(2. * b - 1.), 960.),
                0.58,
            ),
            129 => base + grain(&source, i as f32 - b * 8000., 2f32.powf(2. * a - 1.), 840.) * 0.76,
            137 => base + a * grain(&source, i as f32, 2., 320. + b * 1152.),
            _ => base,
        };
        feed.push(v);
    }
    let mut sum = vec![0.; LEN];
    for (path, n) in lengths.into_iter().enumerate() {
        let lag = n as f32 * scale;
        let feedback = rt.map(|time| 10f32.powf(-3. * lag / (time * decay * SR)).min(0.992));
        let (mut low, mut high, mut tone) = (0., 0., 0.);
        let mut memory = vec![0.; LEN];
        let coeff = lp(9500. - damping * 8700.);
        let speed = TAU * (0.58 + path as f32 * 0.2) / SR;
        for i in 0..LEN {
            let delay = lag + motion * 5. * (speed * i as f32).sin();
            let wet = read(&memory, i as f32 - delay);
            let bass = smooth(&mut low, wet, 0.06);
            let air = wet - smooth(&mut high, wet, 0.37);
            let body = wet - bass - air;
            let tail = bass * feedback[0] + body * feedback[1] + air * feedback[2];
            let write = feed[i] + smooth(&mut tone, tail, coeff);
            memory[i] = if id == 87 {
                quant(write.clamp(-1., 1.), 2047.)
            } else {
                write.tanh()
            };
            sum[i] += (bass * levels[0] + body * levels[1] + air * levels[2]) * 0.37;
        }
    }
    let stages = if id == 130 && a < 0.5 { 2 } else { 3 };
    for lag in [113, 251, 389].into_iter().take(stages) {
        let mut state = vec![0.; lag];
        let g = 0.16 + diffusion * 0.61;
        for (i, v) in sum.iter_mut().enumerate() {
            let cell = &mut state[i % lag];
            let value = *cell - g * *v;
            *cell = *v + g * value;
            *v = value;
        }
    }
    if !solo {
        for (v, early) in sum.iter_mut().zip(early) {
            *v += early * 0.48;
        }
    }
    if id == 54 {
        sum.reverse();
        for (i, v) in sum.iter_mut().enumerate() {
            let phase = (i % (RATE / 2)) as f32 / (SR * 0.5);
            *v *= phase.powf(0.2 + 3. * b);
            *v += x[i] * c * (-phase * 22.).exp();
        }
    }
    if !solo {
        blend(&mut sum, x, d);
    }
    sum
}

fn filters(id: usize, m: &ui::filter_routing::Model, [a, b, c, d]: Knobs, x: &[f32]) -> Vec<f32> {
    let (cut, regen, q) = match id {
        51 => (0.35 + 1.5 * c, 0.84 * b, 0.6 + 6. * a),
        63 => (1., 0.31, 2.8),
        67 => (0.12 + 1.8 * a, 0.26, 0.3 + 6. * b),
        _ => (0.89, 0.68 * c, 2.),
    };
    let mut resonator = Biquad::make(m.lowpass_hz() * cut, q, None);
    let mut bp = Biquad::make(m.bandpass_hz(), q, None);
    let coeff = lp(m.lowpass_hz() * cut).min(0.86);
    let mut poles = [0.; 4];
    let mut delay = vec![0.; (m.comb_ms() * SR / 1000.).round() as usize];
    let mut formant_a = Biquad::make(340. + a * 570., 3.5, None);
    let mut formant_b = Biquad::make(910. + b * 1750., 4., None);
    let mut modes = [1., 1.427, 2.611, 3.835, 5.232].map(|r| {
        Biquad::make(
            (135. + a * 1100.) * (r + b * r * r * 0.11),
            4. + c * 40.,
            None,
        )
    });
    let mut out = Vec::with_capacity(LEN);
    let gain = db(m.output_db());
    let steps = 2f32.powf(3. + d * 10.);
    for (i, &s) in x.iter().enumerate() {
        let j = i % delay.len();
        let comb = delay[j];
        let lp_in = if m.mode() == 1 && m.paths_swapped() {
            s + comb * 0.64
        } else {
            s
        };
        let low = if id == 67 {
            let mut v = (lp_in * (1. + c * 6.) - b * 2.75 * poles[3]).tanh();
            for cell in &mut poles {
                v = smooth(cell, v, coeff);
            }
            v
        } else {
            smooth(&mut poles[0], lp_in, coeff) + resonator.tick(lp_in) * 0.49
        };
        let feed = if m.mode() == 1 && !m.paths_swapped() {
            low
        } else {
            s
        };
        delay[j] = feed + comb * regen;
        let mut v = mix(
            low,
            feed + comb * 0.68,
            if m.paths_swapped() {
                m.split()
            } else {
                1. - m.split()
            },
        );
        v = (0.53 * v + bp.tick(v)) * gain;
        v = match id {
            63 => quant(
                ((formant_a.tick(v) + formant_b.tick(v)) * (1. + c * 16.)).tanh(),
                steps,
            ),
            127 => mix(s, modes.iter_mut().map(|f| f.tick(v)).sum::<f32>() * 2.3, d),
            _ => mix(s, v, d),
        };
        out.push(v);
    }
    out
}
fn modulate(id: usize, m: &ui::curve_brush::Model, [a, b, c, d]: Knobs, x: &[f32]) -> Vec<f32> {
    let table: Vec<_> = (0..1024).map(|i| m.sample(i as f32 / 1024.)).collect();
    let mut sideband = crate::sideband::Shifter::new(SR);
    let mut states = [0.; 6];
    let mut last = 0.;
    let mut env = 0.;
    let mut y = vec![0.; LEN];
    for (i, &s) in x.iter().enumerate() {
        let rate = if id == 133 { 1. } else { 0.25 + a * a * 6. };
        let lfo = read(&table, (i as f32 * rate / SR).fract() * 1023.);
        y[i] = match id {
            52 => {
                let f = 155. * 2f32.powf(0.4 + 4.9 * b * lfo);
                let t = (PI * f / SR).tan();
                let coef = (1. - t) / (1. + t);
                let mut v = s + c * 0.86 * last;
                for z in &mut states {
                    let next = *z - coef * v;
                    *z = v + coef * next;
                    v = next;
                }
                last = v;
                mix(s, v, d)
            }
            86 => {
                let gain = smooth(&mut env, ((lfo - b) * 10. + 0.5).clamp(0., 1.), 0.06);
                let shift = grain(x, i as f32 - 140., 1. - c * 0.65, 620.);
                mix(d * s + shift * c * 0.57, s, gain)
            }
            133 => {
                let hz = (2. * a - 1. + c * (lfo - 0.5)) * (8. + b * b * 2000.);
                mix(s, sideband.tick(s, hz), d)
            }
            _ => s,
        }
    }
    y
}

fn vocal(id: usize, m: &ui::drift::Model, [a, b, c, d]: Knobs, x: &[f32]) -> Vec<f32> {
    if m.hear_original {
        return x.to_vec();
    }
    let corrected = m.corrected_pitch();
    let mut f1 = Biquad::make(325. + b * 550., 4., None);
    let mut f2 = Biquad::make(930. + b * 1720., 6., None);
    let mut y = vec![0.; LEN];
    let mut seed = 43;
    let mut level = 0.;
    let anchor = peak_index(x) as f32;
    for i in 0..LEN {
        let j = i * corrected.len() / LEN;
        let cents = corrected[j] - m.original_pitch()[j];
        let ratio = 2f32.powf(2. * a - 1. + cents / 1200.);
        let mut v = grain(x, i as f32, ratio, 940.);
        if id == 111 {
            let frozen = grain(x, anchor - 384. + (i % 768) as f32, ratio, 480.);
            v = mix(v, frozen, c);
            if i >= 5700 {
                v += d * 0.68 * y[i - 5700];
            }
        }
        let formant = 0.58 * v + 1.15 * f1.tick(v) + f2.tick(v);
        y[i] = if id == 49 {
            let breath = smooth(&mut level, v.abs(), 0.006) * noise(&mut seed) * c;
            mix(x[i], formant + breath, d)
        } else {
            formant
        };
    }
    y
}
fn peak_index(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map_or(0, |v| v.0)
}
// Regularized autocorrelation LPC. Reflection coefficients stay inside the
// unit circle. Each frame starts with a quiet state and overlaps its neighbors.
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
fn predictor([a, b, c, d]: Knobs, x: &[f32], note: f32) -> Vec<f32> {
    let mut y = vec![0.; LEN];
    let order = 4 + (20. * a) as usize;
    let mut seed = 1;
    let mut phase = 0f32;
    let exc: Vec<_> = x
        .iter()
        .map(|_| {
            phase = (phase + note / SR).fract();
            let saw = phase * 2. - 1.;
            let pulse = if phase < note / SR { 2. } else { 0. };
            mix(saw, pulse, b) + noise(&mut seed) * d
        })
        .collect();
    const FRAME: usize = 768;
    let ratio = 2f32.powf(c - 0.5);
    for start in (0..LEN).step_by(FRAME / 2) {
        let size = FRAME.min(LEN - start);
        let frame: Vec<_> = (0..size)
            .map(|j| read(x, start as f32 + j as f32 * ratio))
            .collect();
        let (a, residual) = predict(&frame, order);
        let mut hist = [0.; FRAME];
        for i in 0..size {
            let mut out = exc[start + i] * residual;
            for k in 1..=i.min(order) {
                out -= hist[i - k] * a[k];
            }
            hist[i] = out.clamp(-2., 2.);
            y[start + i] += out * (PI * i as f32 / FRAME as f32).sin().powi(2) * 2.;
        }
    }
    y
}
fn vocoder(id: usize, m: &ui::harmonic_eq::Model, k: Knobs, x: &[f32], note: f32) -> Vec<f32> {
    let [pickup, decay, formant, blend_amount] = k;
    let mut y = if id == 134 {
        predictor(k, x, note)
    } else {
        let mut state = 182;
        let mut string: Vec<f32> = (0..(SR / note).round() as usize)
            .map(|_| noise(&mut state))
            .collect();
        let mut y = vec![0.; LEN];
        let mut bank: Vec<_> = (0..16)
            .map(|i| {
                let f = 95. * 90f32.powf(i as f32 / 15.);
                (
                    Biquad::make(f, 3.6, None),
                    Biquad::make(f * 2f32.powf(formant - 0.5), 3.6, None),
                    0.,
                )
            })
            .collect();
        let len = string.len();
        let tap = 1 + (pickup * (len - 2) as f32) as usize;
        let mut dc = 0.;
        for i in 0..LEN {
            let j = i % len;
            let v = string[j];
            let pluck = v - 0.75 * string[(j + tap) % len];
            string[j] = (v + string[(j + 1) % len]) * (0.491 + decay * 0.0089);
            let carrier = pluck - smooth(&mut dc, pluck, 0.013);
            for (analysis, synthesis, env) in &mut bank {
                let band = analysis.tick(x[i]);
                let level = smooth(env, band.abs(), 0.009);
                y[i] += level * synthesis.tick(carrier) * 11.;
            }
        }
        blend(&mut y, x, blend_amount);
        y
    };
    for (i, notch) in m.partials().iter().take(m.partial_count).enumerate() {
        if !notch.bypassed && m.partial_hz(i) < SR * 0.46 {
            bell(
                &mut y,
                m.partial_hz(i),
                1731. / m.width_cents.max(1.),
                -notch.depth_db.abs(),
            );
        }
    }
    y
}
fn ring(m: &ui::sidechain::Model, [a, b, c, d]: Knobs, x: &[f32], note: f32) -> Vec<f32> {
    use ui::sidechain::TriggerSource;
    let freq = note * 2f32.powf(3. * b - 1.5);
    let mut low = 0.;
    let mut high = 0.;
    let mut phase = 0.;
    let mut seed = 837;
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let beat = (i as f32 * 2. / SR).fract();
            let osc = (i as f32 * TAU * freq / SR).sin();
            let key = match m.trigger {
                TriggerSource::Kick => {
                    phase += TAU * freq / SR * (1. + 3. * (-beat * 28.).exp());
                    phase.sin() * (-beat * 5.).exp()
                }
                TriggerSource::Snare => noise(&mut seed) * (-beat * 8.).exp(),
                TriggerSource::Ghost => osc * (TAU * beat).sin().abs(),
                TriggerSource::Midi => osc,
            };
            if m.listen_key {
                return key * 0.42;
            }
            let bass = smooth(&mut low, v, 0.047);
            let air = v - smooth(&mut high, v, 0.55);
            let mut wet = 0.;
            for (j, s) in [bass, v - bass - air, air].into_iter().enumerate() {
                wet += s * db(m.gain_reduction_db(j, beat));
            }
            mix(v, (wet * mix(key, osc, a) * (1. + c * 6.)).tanh(), d)
        })
        .collect()
}
