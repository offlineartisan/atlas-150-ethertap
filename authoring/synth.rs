//! Independent, finite-duration instrument studies for Atlas. All modulation, oscillators
//! and acoustic models run locally. No vendor firmware, samples or model files are read.
use crate::common::{LEN, Patch, RATE, Take};
use gedk::audio_controls::{ControlModel, filter_routing, grains, keyframes, partials};
use std::f32::consts::{PI, TAU};

const FS: f32 = RATE as f32;
fn lerp(x: f32, y: f32, t: f32) -> f32 {
    x + (y - x) * t
}
fn sin(cycles: f32) -> f32 {
    (TAU * cycles).sin()
}
fn wrap(x: f32) -> f32 {
    x - x.floor()
}
fn hz(note: u8) -> f32 {
    440. * ((note as f32 - 69.) / 12.).exp2()
}
fn decay(t: f32, seconds: f32) -> f32 {
    (-t / seconds).exp()
}
fn noise(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    (*seed as i32) as f32 / 2147483648.
}
fn osc(phase: &mut f32, f: f32) -> f32 {
    *phase = wrap(*phase + f / FS);
    *phase
}
fn blep(x: f32, step: f32) -> f32 {
    let d = step.clamp(0.00001, 0.49);
    if x < d {
        -(x / d - 1.).powi(2)
    } else if x > 1. - d {
        ((x - 1.) / d + 1.).powi(2)
    } else {
        0.
    }
}
fn ramp(x: f32, f: f32) -> f32 {
    2. * x - 1. - blep(x, f / FS)
}
fn pulse(x: f32, f: f32, width: f32) -> f32 {
    let w = width.clamp(0.05, 0.95);
    (if x < w { 1. } else { -1. }) + blep(x, f / FS) - blep(wrap(x - w), f / FS)
}
fn tri(x: f32) -> f32 {
    1. - 4. * (x - 0.5).abs()
}
fn cycle(data: &[f32], phase: f32) -> f32 {
    if data.is_empty() {
        return sin(phase);
    }
    let pos = wrap(phase) * data.len() as f32;
    let j = pos as usize % data.len();
    lerp(data[j], data[(j + 1) % data.len()], pos.fract())
}
fn delay(buf: &[f32], n: usize, delta: f32) -> f32 {
    let d = delta.clamp(1., (buf.len() - 2) as f32);
    let k = (n + buf.len() - d as usize) % buf.len();
    lerp(buf[k], buf[(k + buf.len() - 1) % buf.len()], d.fract())
}
fn lp(y: &mut f32, x: f32, k: f32) -> f32 {
    *y += k.clamp(0., 1.) * (x - *y);
    *y
}

/// Topology-preserving state-variable filter. Returns low, band and high.
#[derive(Default, Clone, Copy)]
struct Filter(f32, f32);
impl Filter {
    fn tick(&mut self, input: f32, hz: f32, q: f32) -> [f32; 3] {
        let g = (PI / FS * hz.clamp(15., 0.44 * FS)).tan();
        let r = 1. / q;
        let b = (self.0 + g * (input - self.1)) / (1. + g * (g + r));
        let l = self.1 + g * b;
        self.0 = 2. * b - self.0;
        self.1 = 2. * l - self.1;
        [l, b * r, input - l - r * b]
    }
}
/// Fractional-length string delay, including one-pole bridge loss.
struct StringLine {
    data: [f32; 2048],
    bridge: f32,
}
impl Default for StringLine {
    fn default() -> Self {
        Self {
            data: [0.; 2048],
            bridge: 0.,
        }
    }
}
impl StringLine {
    fn tick(&mut self, n: usize, freq: f32, excite: f32, damping: f32, feedback: f32) -> f32 {
        let k = 0.98 - 0.55 * damping;
        let d = FS / freq - (1. - k) / k;
        let tap = delay(&self.data, n, d);
        let filtered = lp(&mut self.bridge, tap, k);
        self.data[n % 2048] = (excite + feedback * filtered).clamp(-2., 2.);
        tap
    }
}

#[derive(Clone, Copy)]
struct Mod {
    amp: f32,
    tone: f32,
    pitch: f32,
    drive: f32,
    echo: f32,
    mix: f32,
    pan: f32,
}
impl Default for Mod {
    fn default() -> Self {
        Self {
            amp: 1.,
            tone: 0.5,
            pitch: 1.,
            drive: 0.,
            echo: 0.,
            mix: 0.,
            pan: 0.5,
        }
    }
}
/// Sample the editor at 2 kHz and interpolate. The wheel source for the offline
/// take is a rising ramp. The mono monitoring tap follows the left pan law.
fn lanes(p: &Patch) -> Vec<Mod> {
    let mut path = p.model.clone();
    let mut seed = 123u32;
    let mut rnd = 0.;
    let mut smooth = 0.;
    let mut table = Vec::with_capacity(LEN);
    let mut prev = Mod::default();
    for i in 0..=LEN / 12 {
        let t = i as f32 * 12. / FS;
        let u = t * 0.5;
        let mut a = Mod::default();
        match &mut path {
            ControlModel::Mpe(m) => {
                let v = m.selected_voice;
                let (pressure, slide, bend) = m.sample_expression(v, u);
                let glide = (1000. * t / (1. + m.voices[v].glide_ms)).min(1.);
                a.amp = (0.13 + 0.87 * pressure) * (0.5 + 0.5 * glide);
                a.tone = slide;
                a.pitch = (bend * glide / 6.).exp2();
            }
            ControlModel::LinkedLanes(m) => {
                let z = wrap(t * 1000. / m.span_ms());
                a.amp = m.sample_lane(0, z);
                a.tone = m.sample_lane(1, z);
                a.pitch = ((m.sample_lane(2, z) - 0.14) * 0.18).exp2();
            }
            ControlModel::LoopEnvelope(m) => {
                // The first handle's x coordinate is logarithmic in ms. Time the
                // attack from its readout, then play the sustain in beats at 120 bpm.
                let peak = m.points[1].time;
                let attack = m.attack_ms * 0.001;
                let start = m.points[m.loop_start].time;
                let end = m.points[m.loop_end].time;
                let tail = if m.loop_mode {
                    end
                } else {
                    m.points[m.points.len() - 2].time
                };
                let duration = LEN as f32 / FS;
                let release_at = (duration - 0.001 * m.release_ms).max(attack);
                let held = |time: f32| {
                    if time <= attack {
                        return m.sample(peak * time / attack);
                    }
                    if !m.loop_mode {
                        let span = (release_at - attack).max(0.0001);
                        return m.sample(lerp(peak, tail, (time - attack) / span));
                    }
                    let beat = peak + (time - attack) * 2.;
                    if beat < end {
                        m.sample(beat)
                    } else {
                        m.sample(start + (beat - start) % m.loop_beats())
                    }
                };
                a.amp = if t <= release_at {
                    held(t)
                } else {
                    // Enter the drawn release from the current loop level, even
                    // if note-off occurs halfway through a sustain cycle.
                    let z = (t - release_at) / (duration - release_at).max(0.0001);
                    let initial = m.sample(tail);
                    let shape = if initial > 0.01 {
                        (m.sample(lerp(tail, 4., z)) / initial).min(1.)
                    } else {
                        1. - z
                    };
                    held(release_at) * shape
                };
                a.tone = a.amp;
            }
            ControlModel::CurveBrush(m) => {
                // The brush spans two beats, exactly one second at 120 bpm.
                a.tone = m.sample(wrap(t));
                a.amp = 0.12 + 0.88 * a.tone;
            }
            ControlModel::VelocityFan(m) => {
                a.amp = m.eval_contour(m.focus_vel, t * 1000.);
                a.tone = m.focus_vel as f32 / 127.;
            }
            ControlModel::Matrix(m) => {
                if i % 240 == 0 {
                    rnd = noise(&mut seed);
                }
                let src = [decay(t, 0.4), sin(t * 1.65), u, lp(&mut smooth, rnd, 0.05)];
                let mut out = m.base_values;
                for (k, val) in out.iter_mut().enumerate() {
                    for (s, v) in src.iter().enumerate() {
                        *val += 0.46 * v * m.effective_depth(s, k);
                    }
                    *val = val.clamp(0., 1.);
                }
                a.pitch = ((out[0] - 0.5) * 0.15).exp2();
                a.tone = out[1];
                a.drive = out[2];
                a.echo = out[3];
                a.pan = out[4];
                a.mix = out[5];
            }
            ControlModel::Scenes(m) => {
                if m.mode == 1 && !m.path.is_empty() {
                    (m.horiz, m.vert) = m.eval_path(wrap(u / m.time_bars()));
                }
                let [tone, space, drive, pitch] = m.morphed_params();
                a.tone = tone;
                a.echo = 0.45;
                a.mix = space;
                a.drive = drive;
                a.pitch = ((pitch - 0.5) * 0.5).exp2();
            }
            _ => {}
        }
        if i > 0 {
            for j in 0..12 {
                let w = j as f32 / 12.;
                table.push(Mod {
                    amp: lerp(prev.amp, a.amp, w),
                    tone: lerp(prev.tone, a.tone, w),
                    pitch: lerp(prev.pitch, a.pitch, w),
                    drive: lerp(prev.drive, a.drive, w),
                    echo: lerp(prev.echo, a.echo, w),
                    mix: lerp(prev.mix, a.mix, w),
                    pan: lerp(prev.pan, a.pan, w),
                });
            }
        }
        prev = a;
    }
    table
}

fn vowel(bank: &mut [Filter; 3], x: f32, pos: f32, size: f32) -> f32 {
    let shapes = [
        [325., 2360., 3070.],
        [520., 1840., 2480.],
        [810., 1220., 2590.],
        [530., 900., 2400.],
        [305., 745., 2230.],
    ];
    let s = pos.clamp(0., 1.) * 3.999;
    let i = s as usize;
    let mut sum = 0.;
    for k in 0..3 {
        let f = lerp(shapes[i][k], shapes[i + 1][k], s.fract()) * size;
        sum += bank[k].tick(x, f, [6., 10., 14.][k])[1] * [1., 0.76, 0.43][k];
    }
    sum
}

fn voices(id: usize, p: &Patch, mods: &[Mod], out: &mut [f32]) {
    let [a, b, c, d] = p.knobs;
    let mut seed = 2542;
    let mut phases = [0.; 4];
    let mut banks = [[Filter::default(); 3]; 4];
    let mut bass = 0.;
    let mut tract = crate::tract::Tract::new(FS);
    let mut last = 0.;
    for (n, m) in mods.iter().enumerate() {
        let t = n as f32 / FS;
        let f = hz(p.note) * m.pitch;
        let rnd = noise(&mut seed);
        let x = osc(&mut phases[0], f);
        let glottis = sin(x) * 0.35 - ramp(x, f) * 0.65;
        let raw = match id {
            1 => {
                tract.shape(0.67 * a + 0.33 * m.tone, 0.06 + 0.94 * c, d);
                tract.tick(glottis + b * rnd * 0.34)
            }
            2 => {
                let mouth = (a + d * (m.tone - 0.45)).clamp(0., 1.);
                let folds = glottis * (1. + b * 0.42 * sin(39. * t)) + rnd * c * 0.47;
                tract.shape(mouth, 0.5, c * 0.3);
                tract.tick(folds)
            }
            9 => {
                let phi = osc(&mut phases[1], f * (1. + b * 0.019 * sin(t * 5.7)));
                let pulse = if phi < f / FS { 1. } else { 0. };
                let throat = vowel(&mut banks[0], pulse, a, 0.9);
                throat
                    + 0.12 * c * sin(phi)
                    + if n >= 3955 {
                        d * out[n - 3955] * 0.55
                    } else {
                        0.
                    }
            }
            59 => {
                let carrier = osc(&mut phases[1], f * (1. + c * 0.03 * sin(t * 5.3)));
                let y = vowel(
                    &mut banks[0],
                    ramp(carrier, f),
                    a * 0.7 + 0.3 * m.tone,
                    0.73 + 0.51 * b,
                );
                y * (1. + d * sin(2. * carrier))
            }
            69 => {
                let source = (sin(x) * (1. + 14. * c)).tanh();
                let y = vowel(
                    &mut banks[0],
                    source,
                    0.18 + a * 0.55 + 0.27 * m.tone,
                    0.68 + d * 0.42,
                );
                y * (0.2 + decay(wrap(4. * t), 0.05 + b * 0.65))
            }
            93 => {
                let trill = sin((4. + 22. * a) * t);
                let y = osc(
                    &mut phases[1],
                    f * (1. + 1.2 * c * m.tone + 0.12 * b * last),
                );
                let z = osc(&mut phases[2], f * (1.63 + 0.07 * trill));
                last = sin(z + 0.2 * b * sin(y));
                (sin(y) + last * (1. - d) * 0.58 + 0.03 * rnd) * (0.58 + 0.4 * trill)
            }
            101 => {
                let click = decay(wrap(t * 3.5), 0.017) * rnd * c;
                tract.shape(0.68 * a + 0.32 * m.tone, b, d);
                tract.tick(glottis * 0.38 + click * 1.3)
            }
            102 => {
                let mut sum = 0.;
                for j in 0..4 {
                    let ratio = [0.5, 1., 1.5, 2.][j];
                    let ph = if j == 0 {
                        osc(&mut bass, f * 0.5)
                    } else {
                        osc(
                            &mut phases[j],
                            f * ratio * (1. + c * 0.016 * sin((3.4 + j as f32 * 0.7) * t)),
                        )
                    };
                    let level = if j == 1 { 1. } else { 0.12 + b };
                    sum += level
                        * vowel(
                            &mut banks[j],
                            ramp(ph, ratio * f),
                            a,
                            0.82 + 0.12 * j as f32,
                        );
                }
                sum + if n >= 5101 {
                    d * 0.57 * out[n - 5101]
                } else {
                    0.
                }
            }
            107 => {
                let syll = wrap(t * (1.2 + 5. * c));
                let mask = decay(syll, 0.12);
                let v = 0.48 * a + 0.29 * m.tone + 0.23 * syll;
                let excite = glottis * (1. - mask) * (1. + 0.58 * d * sin(8. * t)) + b * rnd * mask;
                vowel(&mut banks[0], excite, v, 1.08) + b * mask * 0.14 * rnd
            }
            _ => unreachable!(),
        };
        out[n] = raw * m.amp;
    }
}

/// Single-frequency Hann projection for the harmonic-imprint voice.
fn projection(input: &[f32], f: f32) -> f32 {
    let k = input.len().min(4096);
    let mut z = [0.; 2];
    for (n, &x) in input.iter().take(k).enumerate() {
        let x = x * (0.5 - 0.5 * (TAU * n as f32 / k as f32).cos());
        let (s, c) = (TAU * n as f32 * f / FS).sin_cos();
        z[0] += x * s;
        z[1] += x * c;
    }
    4. * z[0].hypot(z[1]) / k.max(1) as f32
}
fn additive(id: usize, p: &Patch, m: &partials::Model, input: &[f32], out: &mut [f32]) {
    let [a, b, c, d] = p.knobs;
    let f = hz(p.note);
    let mut seed = 752;
    let mut wind = 0.;
    let mut levels = m.partials().to_vec();
    for (i, level) in levels.iter_mut().enumerate() {
        let mask = if m.is_partial_active(i) { 1. } else { 0.28 };
        *level = lerp(*level, mask * m.contour()[i], m.blend() * 0.65);
        if id == 96 {
            *level = lerp(*level, projection(input, f * (i + 1) as f32) * 3., a);
        }
    }
    let mut rank = vec![0.; out.len()];
    for (i, &level) in levels.iter().enumerate() {
        let h = i as f32 + 1.;
        let pos = i as f32 / levels.len() as f32;
        let freq = match id {
            38 => {
                let x = (i % 6 + 1) as f32;
                let y = (i / 6 + 1) as f32;
                let ratio = 0.27 + 2. * a;
                f * ((x * x + y * y * ratio) / (1. + ratio)).powf(0.55 + 0.45 * b)
            }
            96 => f * (h + 0.045 * c * sin(0.36 * h)),
            109 => f * h * (1. + b * 0.0008 * h * h),
            _ => f * h,
        };
        if freq > 0.46 * FS {
            continue;
        }
        let tilt = match id {
            6 => a,
            96 => b,
            117 => d,
            _ => 0.44,
        };
        let gain = level * h.powf(-0.1 - 1.1 * tilt);
        let start = if id == 109 {
            (a * pos.sqrt() * 1.74 * FS) as usize
        } else {
            0
        };
        let duration = match id {
            38 => (0.2 + 1.4 * (1. - c)) / (1. + pos * 3.),
            96 => 0.1 + 2.4 * d,
            109 => (0.09 + c * 1.3) / (1. + 0.06 * h),
            _ => f32::INFINITY,
        };
        let mut amp = gain
            * match id {
                38 => 0.12 + 0.88 * (PI * (0.02 + d * 0.88) * h).sin().abs(),
                109 => 0.2 + 0.8 * (PI * (0.015 + d * 0.48) * h).sin().abs(),
                _ => 1.,
            };
        let damping = decay(1. / FS, duration);
        // A unit-circle recurrence avoids an expensive sine call per partial.
        let (ds, dc) = (TAU * freq / FS).sin_cos();
        let (mut si, mut co) = (0.77 * h * h).sin_cos();
        let mut weight = 1.;
        for (j, s) in rank.iter_mut().enumerate().skip(start) {
            if j % 24 == 0 {
                let t = j as f32 / FS;
                weight = match id {
                    6 => 1. + 0.62 * c * sin(0.19 * h + t * (0.7 + 0.2 * h)),
                    117 => {
                        let center = 340. + a * 2900. + b * 1100. * sin((0.2 + 2.2 * c) * t);
                        0.12 + 1.6 * (-((freq - center) / 535.).powi(2)).exp()
                    }
                    _ => 1.,
                }
            }
            let attack = if id == 109 {
                ((j - start) as f32 / 50.).min(1.)
            } else {
                1.
            };
            *s += si * amp * weight * attack;
            (si, co) = (si * dc + co * ds, co * dc - si * ds);
            amp *= damping;
        }
    }
    for (j, s) in out.iter_mut().enumerate() {
        let t = j as f32 / FS;
        let rnd = noise(&mut seed);
        *s = match id {
            6 => rank[j] + b * lp(&mut wind, rnd, 0.03 + 0.93 * d) * 0.9,
            105 => {
                let pressure = 1. + 0.24 * d * sin(5.7 * t) + 0.08 * lp(&mut wind, rnd, 0.04);
                let foot = (if j % 2 == 0 {
                    rank[j / 2]
                } else {
                    lerp(rank[j / 2], rank[(j / 2 + 1) % LEN], 0.5)
                }) * a;
                let flute = rank[j] * (0.13 + b) * (1. + 0.05 * sin(t * 2.1));
                pressure * (foot + flute + 0.64 * c * rank[2 * j % LEN])
            }
            _ => rank[j],
        };
    }
}

fn waves(id: usize, p: &Patch, m: &keyframes::Model, out: &mut [f32]) {
    let [a, b, c, d] = p.knobs;
    let f = hz(p.note);
    let shape = m.current_wave();
    let bank = if matches!(id, 71 | 118) {
        (0..=16)
            .map(|j| m.sample_frame((1 + j * 16).min(256)))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let (mut x, mut y, mut z) = (0., 0., 0.);
    let mut lp_state = 0.;
    for j in 0..LEN {
        let t = j as f32 / FS;
        let pitch = if id == 142 {
            ((a - 0.5) * 0.33).exp2() * (1. + b * 0.027 * sin(1.73 * t) + c * 0.013 * sin(13.3 * t))
        } else {
            1.
        };
        let ph = osc(&mut x, f * pitch);
        let table = cycle(&p.wave, ph);
        let drawn = cycle(&shape, ph);
        out[j] = match id {
            26 => {
                let det = osc(&mut y, f * (1. + 0.032 * b));
                let other = cycle(&shape, det + c * 0.15 * sin(det));
                lp(&mut lp_state, lerp(table, other, a), 0.04 + d * 0.96)
            }
            71 | 118 => {
                let speed = if id == 71 { d * 1.65 } else { 0.21 + b * 3. };
                let extent = if id == 71 { 0.34 } else { a * 0.5 };
                let scan =
                    (m.frame() as f32 / 256. + sin(t * speed) * extent).clamp(0., 0.9999) * 16.;
                let k = scan as usize;
                let morph = lerp(cycle(&bank[k], ph), cycle(&bank[k + 1], ph), scan.fract());
                if id == 71 {
                    let lum = 0.46 * table + 0.54 * morph;
                    let edge = lum - lp_state;
                    lp(
                        &mut lp_state,
                        ((lum + 1.6 * c * edge) * (1. + 5. * a)).tanh(),
                        1. - 0.93 * b,
                    )
                } else {
                    0.64 * morph
                        + 0.42 * cycle(&p.wave, ph + c * 0.43)
                        + if j >= 4320 {
                            d * out[j - 4320] * 0.57
                        } else {
                            0.
                        }
                }
            }
            116 => {
                let upper = osc(&mut y, f * (1. + c * 0.022));
                let lower = osc(&mut z, f * (1. - c * 0.018));
                let pair = cycle(&shape, upper) + cycle(&p.wave, lower);
                ((lerp(table, drawn, a) + pair * b * 0.55) * (1. + 4.1 * d)).sin()
            }
            142 => lerp(table, drawn, d),
            _ => unreachable!(),
        };
    }
}

fn hammer(id: usize, p: &Patch, mods: &[Mod], out: &mut [f32]) {
    let [a, b, c, d] = p.knobs;
    let mut strings: [StringLine; 3] = Default::default();
    let mut seed = 442;
    let f = hz(p.note);
    let period = FS / f;
    let mut body = Filter::default();
    let mut dc_filter = Filter::default();
    let mut jet_phase = 0.;
    let mut tone = 0.;
    let mut bridge = 0.;
    let mut pick = [0.; 2048];
    for (i, m) in mods.iter().enumerate() {
        let t = i as f32 / FS;
        let rnd = noise(&mut seed);
        let y = match id {
            37 => {
                let mut sum = 0.;
                for j in 1..=12 {
                    let h = j as f32;
                    let freq = f * h * (1. + 0.00017 * b * h * h).sqrt();
                    if freq < 10600. {
                        let env = decay(t * (1. + 0.31 * h), 0.4 + 3.2 * d);
                        sum += env * sin(t * freq) * (0.7 + 0.3 * sin(t * freq * c * 0.002 + 0.25))
                            / h.powf(0.55 + a);
                    }
                }
                sum + 0.7 * (1. - a) * decay(t, 0.04) * rnd
            }
            64 => {
                let force = lp(&mut tone, rnd, 0.1 + 0.78 * a) * decay(t, 0.004 + a * 0.009);
                let mut sum = 0.;
                for (k, string) in strings.iter_mut().enumerate() {
                    let string_freq = f * (1. + (k as f32 - 1.) * 0.0034);
                    sum += string.tick(
                        i,
                        string_freq,
                        force + bridge * 0.004 * b,
                        0.12 + b * 0.53,
                        0.953 + 0.039 * c,
                    );
                }
                bridge = sum / 3.;
                bridge + d * body.tick(bridge, 3.04 * f, 15.)[1]
            }
            80 | 106 => {
                let freq = if id == 80 {
                    f * m.pitch * (1. + b * 0.065 * sin(4.4 * t) * m.tone)
                } else {
                    f
                };
                let excite = if t * f < 1. { rnd } else { 0. };
                pick[i % 2048] = excite;
                let input = excite - delay(&pick, i, period * (0.05 + a * 0.43));
                if id == 80 {
                    let main = strings[0].tick(i, freq, input, 0.06 + 0.85 * c, 0.998 - 0.028 * c);
                    let mut sympathetics = 0.;
                    for k in 1..3 {
                        sympathetics += strings[k].tick(
                            i,
                            f * (1. + 0.5 * k as f32),
                            main * d * 0.034,
                            0.22,
                            0.989,
                        );
                    }
                    main + sympathetics
                } else {
                    let line = &mut strings[0];
                    let y = line.tick(i, freq, input, 0.28, 0.993);
                    let pick_pos = (0.04 + 0.32 * b) * period;
                    let coil = delay(&line.data, i, pick_pos);
                    let pair = delay(&line.data, i, pick_pos + period * 0.068);
                    lp(&mut tone, y - lerp(coil, pair, c * 0.5), 0.05 + d * 0.94)
                }
            }
            104 | 145 => {
                let freq = f * m.pitch * (1. + 0.016 * (a - 0.5) + 0.018 * m.tone);
                let tap = delay(&strings[0].data, i, FS / freq - 0.3);
                let hiss = if id == 104 { c } else { c * 0.65 };
                let energy = (0.1 + m.amp) * (0.45 + 0.42 * d);
                let jet =
                    energy * (0.02 + 0.2 * hiss * rnd + 0.07 * sin(osc(&mut jet_phase, freq)));
                let reed = if id == 104 {
                    let film = body.tick(tap, 2600. + m.tone * 800., 8.)[1];
                    (tap * (1.03 + 0.07 * a) + 0.3 * b * (film * 4.).tanh() + jet).tanh()
                } else {
                    let pressure = energy - 0.45 * tap;
                    let valve = (0.8 - b * 0.65 * pressure).clamp(0., 1.);
                    (tap * (0.99 + 0.18 * valve) + jet - 0.035 * pressure).tanh()
                };
                let filtered = lp(&mut tone, reed, 0.49 + 0.43 * m.tone);
                strings[0].data[i % 2048] = filtered - 0.16 * dc_filter.tick(filtered, 48., 0.7)[0];
                tap
            }
            _ => unreachable!(),
        };
        out[i] = y * m.amp;
    }
}

fn modulation(id: usize, p: &Patch, mods: &[Mod], out: &mut [f32]) {
    let [a, b, c, d] = p.knobs;
    let mut previous = 0.;
    let mut phases = [0.; 8];
    let mut coupled = [0.; 8];
    let mut tone = Filter::default();
    let mut field = [0.21_f32, 0.03, 0.12];
    let mut buffer = [0.; 2048];
    let mut seed = 144;
    for (n, m) in mods.iter().enumerate() {
        let t = n as f32 / FS;
        let f = hz(p.note) * m.pitch;
        let ph = osc(&mut phases[0], f);
        let v = match id {
            10 => {
                let modulator = osc(&mut phases[1], f * (1. + (a * 6.).round()));
                let brass = sin(modulator + 0.26 * c * previous);
                previous = lerp(brass, brass.max(0.), d);
                let carrier = sin(ph + previous * b * m.tone);
                carrier + 0.51 * d * sin(2. * ph + b * brass * 0.18)
            }
            11 => {
                let phase = osc(&mut phases[1], f * (0.5 + 6. * a));
                let ping = sin(phase + previous * d * 0.45);
                previous = ping;
                let overtone = sin(phase * 2. + c * ping) * decay(t, 0.18 + b * 0.54);
                sin(ph + (0.05 + b) * overtone * m.tone) + 0.38 * c * ping * decay(t, 0.6)
            }
            19 => {
                let y = osc(&mut phases[1], f * (1. + (4. * d).round()));
                let z = osc(&mut phases[2], f * (1.001 + 0.013 * d));
                let op6 = sin(3. * y + c * 0.25 * previous);
                let op5 = sin(y + a * op6);
                let op4 = sin(z + a * 0.51 * op5 + b * previous * 0.31);
                let op3 = sin(2. * ph + b * op4);
                let op2 = sin(ph + a * op3);
                let op1 = sin(ph + 0.42 * a * op2 + b * 0.3 * op5);
                previous = op1;
                lerp(op1, op4, 0.2 + 0.5 * m.mix)
            }
            20 => {
                let mut sum = 0.;
                let old = coupled;
                for j in 0..8 {
                    let k = j as f32;
                    let phase = if j == 0 {
                        ph
                    } else {
                        let ratio = if j > 4 { 2. } else { 1. };
                        osc(&mut phases[j], f * ratio * (1. + 0.011 * a * (k - 3.5)))
                    };
                    coupled[j] = sin(phase + b * 0.32 * old[(j + 7) % 8]);
                    let weight = if j > 3 { c } else { 1. };
                    sum += weight * coupled[j] * (1. + d * 0.51 * sin((0.23 + k * 0.071) * t));
                }
                sum * 0.24
            }
            22 => {
                let y = osc(&mut phases[1], f * (1. + a * 3.));
                let wave = sin(ph + 0.43 * sin(y + 0.32 * previous));
                let echo = delay(&buffer, n, FS / f * (0.75 + d * 1.32));
                previous = (wave * (1. + b * 5.) + echo * 0.55).sin();
                buffer[n % 2048] = (previous + c * 0.86 * echo).tanh();
                previous + c * echo
            }
            31 => {
                let angle = osc(&mut phases[1], f * (1.5 + c * 3.1));
                let transient = sin(angle + c * sin(3. * ph)) * decay(t, 0.032 + a * 0.138);
                let bed = sin(ph + 0.33 * transient) + b * 0.47 * sin(2. * ph);
                let chime = sin(5. * ph + 0.16 * sin(angle));
                (bed + 0.41 * d * chime * decay(t, 0.34) + 0.33 * a * transient)
                    * decay(t, 0.57 + b)
            }
            62 => {
                let divisions = (5. + a * 43.).round();
                let step = (b * divisions).round();
                let y = osc(&mut phases[1], f * (step / divisions).exp2());
                lerp(
                    sin(ph + 0.39 * c * sin(y)),
                    pulse(ph, f, 0.1 + 0.76 * m.tone),
                    d,
                ) + 0.52 * sin(y)
            }
            72 => {
                let lfo = sin(t * (0.3 + c * 6.1));
                let y = osc(&mut phases[1], f * 1.008);
                let src = 0.67 * pulse(ph, f, 0.09 + a * 0.66 + 0.1 * lfo) + 0.44 * ramp(y, f);
                let v = tone.tick(
                    src,
                    180. + 4300. * (0.54 * b + 0.46 * m.tone) + 300. * lfo,
                    1.2,
                )[0];
                v + if n >= 4429 {
                    d * out[n - 4429] * 0.52
                } else {
                    0.
                }
            }
            77 => {
                let mod1 = osc(&mut phases[1], f * (2. + c * 4.1));
                let tine =
                    sin(ph + 0.19 * (a + 0.11) * sin(mod1 + 0.19 * sin(3. * ph)) * decay(t, 0.37));
                let tap = sin(2. * ph + 0.21 * sin(3. * ph + 0.26 * sin(mod1)))
                    * decay(t, 0.04 + b * 0.36);
                let wood = sin(ph + 0.011 * noise(&mut seed)) * decay(t, 0.19);
                tine + 0.56 * b * tap + d * wood
            }
            91 => {
                let [x, y, z] = field;
                let h = (3. + 18. * b) / FS;
                field = [
                    x - h * (y + z),
                    y + h * (x + 0.2 * y),
                    z + h * (0.2 + z * (x - 4.5 - 2. * a)),
                ];
                let detune = 1. + c * 0.034 * y;
                if ph < f / FS {
                    phases[1] *= 1. - d;
                }
                let y = osc(&mut phases[1], f * detune);
                sin(ph + 0.061 * x * sin(y)) + 0.38 * tri(y)
            }
            _ => unreachable!(),
        };
        out[n] = v * m.amp;
    }
}

fn subtractive(id: usize, p: &Patch, mods: &[Mod], out: &mut [f32]) {
    let [a, b, c, d] = p.knobs;
    let mut phases = [0.; 6];
    let mut vcf = Filter::default();
    let mut ladder = [0.; 4];
    let mut taps = [0.; 2048];
    let mut feedback = 0.;
    let mut shift = 0x5a23u16;
    let mut state = 0.;
    for (n, m) in mods.iter().enumerate() {
        let t = n as f32 / FS;
        let mut f = hz(p.note) * m.pitch;
        if id == 12 {
            f *= 1. + 0.42 * d * decay(t, 0.035 + 0.3 * d);
        }
        let x = osc(&mut phases[0], f);
        let y = osc(&mut phases[1], f * (1. + 0.033 * b));
        let sub = osc(&mut phases[2], 0.5 * f);
        let value = match id {
            12 => pulse(x, f, 0.13 + 0.64 * a) + b * ramp(y, f) + c * tri(sub),
            14 | 119 => {
                if n % 5 == 0 {
                    let bit = (shift ^ (shift >> 1)) & 1;
                    shift = (shift >> 1) | (bit << 14);
                }
                let hiss = (shift & 1) as f32 * 2. - 1.;
                let sq = pulse(x, f, 0.08 + a * 0.47);
                let triangle = (15. * tri(sub)).round() / 15.;
                if id == 14 {
                    let mix = lerp(sq, triangle, b) + d * hiss * 0.56;
                    let steps = 2_f32.powf(8. - 6. * c);
                    (mix * steps).round() / steps
                } else {
                    let alt = pulse(y, f, 0.15 + 0.17 * m.tone);
                    sq + 0.44 * alt
                        + b * triangle
                        + 0.68 * c * (7. * ramp(x, f)).round() / 7.
                        + 0.45 * d * hiss
                }
            }
            23 => {
                let k = 0.064 + 0.39 * d * decay(t, 0.42);
                let mut v = (lerp(pulse(x, f, 0.34), ramp(x, f), a) + 0.63 * ramp(y, f)
                    - 3.81 * c * feedback)
                    .tanh();
                for stage in &mut ladder {
                    v = lp(stage, v, k).tanh();
                }
                feedback = v;
                v
            }
            32 => {
                let w = wrap(x * (1. + 3. * b));
                let raw = lerp(pulse(x, f, 0.1 + a * 0.62), ramp(w, f * (1. + 3. * b)), c);
                let chorus = delay(&taps, n, 278. + 61. * sin(t * 1.71));
                taps[n % 2048] = raw;
                raw + 0.74 * d * chorus
            }
            46 => {
                let sync = wrap(x * (1. + 4. * c));
                let sig = pulse(x, f, 0.11 + 0.74 * a);
                let raw = lerp(sig, sig * tri(sync), b) + 0.28 * tri(sync);
                let steps = (76. - 71. * d).round();
                (raw * steps).round() / steps
            }
            50 => {
                let mut mix = 0.;
                for (j, phase) in phases[2..].iter_mut().enumerate() {
                    let freq = f * (1. + (j as f32 - 1.5) * c * 0.019);
                    mix += ramp(osc(phase, freq), freq) * 0.31;
                }
                let raw = lerp(pulse(x, f, 0.07 + b * 0.7), mix, a);
                vcf.tick(raw, 170. + 6500. * d * m.tone, 1.45)[0]
            }
            95 => {
                let tone =
                    lerp(ramp(x, f), tri(y), a) + 0.45 * pulse(y, f, 0.28 + 0.2 * sin(t * 0.71));
                vcf.tick(tone, 180. + 6200. * c * c, 0.57 + 3.1 * d)[0]
            }
            143 => {
                let src = pulse(x, f, 0.12 + a * 0.65) + 0.62 * ramp(y, f);
                let [lo, _, hi] =
                    vcf.tick(src, 130. + 3900. * decay(t, 0.18 + 1.3 * b), 0.59 + 3.4 * d);
                if c < 0.5 {
                    lo + 2. * c * hi
                } else {
                    (2. - 2. * c) * lo + hi
                }
            }
            _ => unreachable!(),
        };
        out[n] = value * lp(&mut state, m.amp, 0.12);
    }
}

fn route(out: &mut [f32], m: &filter_routing::Model) {
    let mut low = Filter::default();
    let mut band = Filter::default();
    let mut taps = [0.; 4096];
    let gain = 10_f32.powf(m.output_db() / 20.);
    for (n, x) in out.iter_mut().enumerate() {
        let old = delay(&taps, n, FS * m.comb_ms() * 0.001);
        let (top, bottom) = if m.paths_swapped() {
            taps[n % 4096] = *x;
            let top = lerp(*x, old, 0.5);
            let after = if m.mode() == 0 { *x } else { top };
            (top, low.tick(after, m.lowpass_hz(), 0.707)[0])
        } else {
            let top = low.tick(*x, m.lowpass_hz(), 0.707)[0];
            let after = if m.mode() == 0 { *x } else { top };
            taps[n % 4096] = after;
            (top, lerp(after, old, 0.5))
        };
        let mix = lerp(bottom, top, m.split());
        *x = gain * band.tick(mix, m.bandpass_hz(), 1.4)[1];
    }
}

fn scene_bus(mods: &[Mod], out: &mut [f32]) {
    let mut filter = Filter::default();
    let mut delay_buf = [0.; 8192];
    for (i, (m, x)) in mods.iter().zip(out.iter_mut()).enumerate() {
        let dry = filter.tick(
            (*x * (1. + m.drive * 4.)).tanh(),
            180. + m.tone * 8200.,
            0.85,
        )[0];
        let wet = delay(&delay_buf, i, 1200. + m.echo * 6500.);
        delay_buf[i % 8192] = dry + 0.45 * wet;
        *x = (dry + 0.7 * m.mix * wet) * (1. - 0.43 * m.pan).sqrt();
    }
}

fn patches(id: usize, p: &Patch, mods: &[Mod], out: &mut [f32]) {
    let [a, b, c, d] = p.knobs;
    // Four petals maps Swirl to LFO A and Chaos to LFO B.
    let mut pollinator = crate::lorenz::Pollinator::new(FS, c, a);
    let mut seed = 481_u32;
    let mut filters = [Filter::default(); 4];
    let mut bank = [Filter::default(); 3];
    let mut string = StringLine::default();
    let mut phases = [0.; 5];
    let mut droplet = 0.;
    let mut drip_pitch = 1.;
    let mut pitch = 0.;
    let mut time = 0.;
    let mut air = 0.;
    let variant = if let ControlModel::Variations(m) = &p.model {
        seed = m.selected_node().seed;
        m.selected_node().params
    } else {
        [0.5; 4]
    };
    let [env, tuning, color, wobble] = variant;
    for (n, m) in mods.iter().enumerate() {
        let t = n as f32 / FS;
        let rnd = noise(&mut seed);
        let f = hz(p.note) * m.pitch * ((tuning - 0.5) * 1.6).exp2();
        out[n] = match id {
            28 => {
                let ControlModel::TransientWindow(ed) = &p.model else {
                    unreachable!()
                };
                let w = ed.region_weights(t * 1000.);
                let mut speed = 0.;
                let mut gain = 0.;
                for k in 0..3 {
                    speed += w[k] * 100. / ed.length_pct[k];
                    if !ed.solo_body || k == 1 {
                        gain += w[k] * 10_f32.powf(ed.gain_db[k] / 20.);
                    }
                }
                let bend = 1. + 5.2 * a * decay(time, 0.007 + b * 0.064);
                let x = osc(&mut pitch, f * bend);
                let punch = sin(x) * decay(time, 0.06 + c * 0.58) + a * rnd * decay(time, 0.004);
                time += speed / FS;
                gain * (punch * (1. + d * 4.5)).tanh()
            }
            35 | 56 => {
                let speed = 0.51 + 2.76 * wobble;
                let flutter = sin(t * speed);
                let density = if id == 35 { d } else { a };
                if n == 0 || rnd > 1. - (0.0002 + density * 0.0025) {
                    droplet = 1.;
                    drip_pitch = 0.85 + 3.1 * noise(&mut seed).abs();
                }
                droplet *= decay(1. / FS, 0.01 + 0.13 * env);
                let drop = osc(&mut pitch, drip_pitch * f * (1. + droplet * 0.23));
                if id == 35 {
                    let wind =
                        filters[0].tick(rnd, 90. + (color + 0.1) * f * (2. + flutter * c), 6.)[1];
                    let rain = rnd - lp(&mut air, rnd, 0.56);
                    rain * a * 0.21
                        + wind * b * (1. + 0.73 * c * flutter)
                        + 0.23 * d * droplet * sin(drop)
                } else {
                    let mut cloud = 0.;
                    for k in 0..4 {
                        let r = [1., 1.47, 2.82, 4.13][k];
                        let freq =
                            f * r * (1. + b * 0.09 * sin((0.12 + speed * 0.21) * t + k as f32));
                        cloud += filters[k].tick(
                            rnd * 0.56 * c + droplet * sin(drop) * a,
                            freq,
                            10. + 36. * color,
                        )[1];
                    }
                    (cloud + 0.16 * a * droplet * sin(drop)) * (1. + 0.68 * d * sin(t * 4.1))
                }
            }
            108 => {
                let [x, y, z] = pollinator.step();
                let mut mix = 0.;
                // Atlas uses the three bipolar routes and a difference signal
                // for the fourth oscillator. This mix is local to the patch.
                for (j, lfo) in [x, y, z, (x - y) * 0.5].into_iter().enumerate() {
                    let det = 1. + b * (j as f32 - 1.5) * 0.018 + 0.016 * a * lfo;
                    let phase = osc(&mut phases[j], f * det);
                    mix += sin(phase + d * 0.21 * sin(phase * 2.)) * (0.6 + 0.24 * lfo);
                }
                mix * 0.33
            }
            140 => {
                let x = osc(&mut phases[0], f);
                let strike = if t * f < 1. { rnd } else { 0. };
                let pluck = string.tick(n, f, strike, 0.23, 0.996);
                let mut plate = 0.;
                for (k, q) in [1., 1.52, 2.36, 4.9].iter().enumerate() {
                    plate += filters[k].tick(strike, f * q, 93.)[1];
                }
                let throat = vowel(&mut bank, ramp(x, f), m.tone, 1.);
                let pm = sin(x + d * 0.67 * sin(3. * x));
                a * pluck * 0.52 + plate * b * 6. + c * throat + 0.34 * pm
            }
            _ => unreachable!(),
        };
    }
}

fn cloud(p: &Patch, m: &grains::Model, out: &mut [f32]) {
    let [a, b, c, d] = p.knobs;
    let f = hz(p.note);
    let mut seed = 892;
    let mut bore = Filter::default();
    let mut reed = Filter::default();
    let mut source = vec![0.; LEN];
    for (j, v) in source.iter_mut().enumerate() {
        let t = j as f32 / FS;
        let jet = ramp(wrap(t * f), f) * (0.12 + b) + noise(&mut seed) * 0.7 * a;
        *v = bore.tick(jet, 1.03 * f, 2.1)[1]
            + reed.tick(jet, (2.1 + 0.84 * sin(t * 1.64)) * f, 7.)[1];
        out[j] = *v * (0.08 + c * 0.48);
    }
    for g in m.grains() {
        let count = (g.duration_ms * FS * 0.001).round() as usize;
        let start = (g.time_norm * LEN as f32) as usize;
        let rate = (g.pitch_st * (0.12 + d * 0.88) / 12.).exp2();
        for j in 0..count {
            let window = sin(0.5 * j as f32 / count as f32).powi(2);
            let z = cycle(&source, (start as f32 + j as f32 * rate) / LEN as f32);
            out[(start + j) % LEN] += g.gain * window * z;
        }
    }
}

pub fn render(id: usize, p: &Patch, input: &[f32]) -> Take {
    let mut samples = vec![0.; LEN];
    let mods = lanes(p);
    match id {
        1 | 2 | 9 | 59 | 69 | 93 | 101 | 102 | 107 => voices(id, p, &mods, &mut samples),
        6 | 38 | 96 | 105 | 109 | 117 => {
            if let ControlModel::Partials(m) = &p.model {
                additive(id, p, m, input, &mut samples);
            }
        }
        26 | 71 | 116 | 118 | 142 => {
            if let ControlModel::Keyframes(m) = &p.model {
                waves(id, p, m, &mut samples);
            }
        }
        37 | 64 | 80 | 104 | 106 | 145 => hammer(id, p, &mods, &mut samples),
        10 | 11 | 19 | 20 | 22 | 31 | 62 | 72 | 77 | 91 => modulation(id, p, &mods, &mut samples),
        12 | 14 | 23 | 32 | 46 | 50 | 95 | 119 | 143 => subtractive(id, p, &mods, &mut samples),
        28 | 35 | 56 | 108 | 140 => patches(id, p, &mods, &mut samples),
        103 => {
            if let ControlModel::Grains(m) = &p.model {
                cloud(p, m, &mut samples);
            }
        }
        _ => {
            return Take {
                samples,
                info: "Unknown voice".into(),
                ..Default::default()
            };
        }
    }
    match &p.model {
        ControlModel::Scenes(_) | ControlModel::Matrix(_) => scene_bus(&mods, &mut samples),
        ControlModel::FilterRouting(m) => route(&mut samples, m),
        _ => {}
    }
    // DC rejection and click-free note boundaries. Bound peak and RMS separately
    // for consistent previews, with a gain cap so silence stays silent.
    let mut dc = 0.;
    let mut peak = 0_f32;
    let mut energy = 0.;
    for (i, x) in samples.iter_mut().enumerate() {
        *x -= lp(&mut dc, *x, 0.0023);
        let edge = (i as f32 / 32.).min((LEN - i - 1) as f32 / 480.).min(1.);
        *x *= edge;
        peak = peak.max(x.abs());
        energy += *x * *x;
    }
    let rms = (energy / samples.len() as f32).sqrt();
    let scale = (0.51 / peak.max(0.08)).min(0.16 / rms.max(0.02));
    for v in &mut samples {
        *v *= scale;
    }
    let info = match id {
        62 => {
            let n = (5. + p.knobs[0] * 43.).round();
            format!("{:.0} EDO / step {:.0}", n, (n * p.knobs[1]).round())
        }
        1 | 2 | 101 => "Branched airway".into(),
        91 => "Rossler orbit".into(),
        108 => "Lorenz orbit".into(),
        19 => "6 PM operators".into(),
        20 => "8 coupled voices".into(),
        _ => format!("{:.1} Hz", hz(p.note)),
    };
    Take {
        samples,
        info,
        ..Take::default()
    }
}
