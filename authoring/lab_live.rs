//! Stereo engines for Atlas lab panels. All heap storage is allocated by Live::new.
//! MIDI offsets are relative to individual calls to tick, including the outgoing queue.
//! The transport uses a continuous four-beat cycle in the native audio clock.
use crate::common::Patch;
use crate::lab_acid::{Acid, Midi};
use crate::lab_maps::convert;
use crate::lab_midi::{Clock, Improviser, Orbit, Pedals, Press};
use crate::lab_patterns::{Drum, Fm, Performance};
use crate::lab_repeat::Repeat;
use crate::lab_resonator::StereoResonator;
use crate::lab_spectral::{Hpr, Shimmer, Spectrum};
use crate::lab_uppercut::Uppercut;
use crate::pads::{PadSettings, Pads, Sample};
use gedk::audio_controls::{self as ac, ControlModel as M};
use std::{
    f32::consts::{PI, TAU},
    sync::Arc,
};

type Stereo = [f32; 2];
const N: usize = 1024;
const HOP: usize = N / 2;
const MAX_EVENTS: usize = 3 * 24 * 4;

fn mix(a: f32, b: f32, x: f32) -> f32 {
    a + (b - a) * x
}
fn ratio(st: f32) -> f32 {
    (st / 12.).exp2()
}
fn hz(key: f32) -> f32 {
    440. * ratio(key - 69.)
}
fn db(v: f32) -> f32 {
    10f32.powf(v / 20.)
}
fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0f32, |a, b| a.max(b.abs()))
}
fn at(x: &[f32], pos: f32) -> f32 {
    let t = pos.rem_euclid(x.len() as f32);
    let i = t as usize % x.len();
    mix(x[i], x[(i + 1) % x.len()], t.fract())
}
fn random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    (*state >> 8) as f32 / 16777216.
}
/// In-place, radix-two transform. The inverse includes 1/n scaling.
fn fft(x: &mut [(f32, f32)], inverse: bool) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - n.trailing_zeros());
        if j > i {
            x.swap(i, j)
        }
    }
    let mut size = 2;
    while size <= n {
        let angle = if inverse { TAU } else { -TAU } / size as f32;
        let (s, c) = angle.sin_cos();
        for pair in x.chunks_exact_mut(size) {
            let (left, right) = pair.split_at_mut(size / 2);
            let (mut re, mut im) = (1., 0.);
            for (a, b) in left.iter_mut().zip(right) {
                let u = b.0 * re - b.1 * im;
                let v = b.1 * re + b.0 * im;
                *b = (a.0 - u, a.1 - v);
                a.0 += u;
                a.1 += v;
                (re, im) = (re * c - im * s, re * s + im * c);
            }
        }
        size *= 2;
    }
    if inverse {
        for a in x {
            a.0 /= n as f32;
            a.1 /= n as f32;
        }
    }
}
fn window(i: usize, n: usize) -> f32 {
    (PI * (i as f32 + 0.5) / n as f32).sin()
}
fn stem_weights(f: f32, attack: f32) -> [f32; 4] {
    let sustained = 1. - attack;
    let bass = 1. / (1. + (f / 175.).powi(4));
    let voice = (1. - bass) / (1. + (f / 3850.).powi(4));
    [
        sustained * voice,
        attack,
        sustained * bass,
        sustained * (1. - voice - bass).max(0.),
    ]
}

fn rake(m: &ac::overtone_rake::Model, u: f32, f: f32) -> f32 {
    let track = m.fundamental_track();
    let root = at(track, u * (track.len() - 1) as f32).max(1.);
    let n = (f / root).round() as usize;
    let selected = n >= 1 && n <= m.harmonic_count && !m.is_harmonic_excluded(n);
    if selected {
        let delta = (f / root - n as f32) / 0.15;
        let weight = (-delta * delta).exp();
        if m.solo_mask {
            weight
        } else {
            0.63 + 0.37 * weight
        }
    } else if m.solo_mask {
        0.
    } else {
        0.47
    }
}
/// Domain events preserve fractional pitches until MIDI serialization.
#[derive(Clone, Copy)]
struct Event {
    start: usize,
    length: usize,
    key: f32,
    velocity: f32,
    voice: usize,
}
fn event(
    score: &mut Vec<Event>,
    start: usize,
    length: usize,
    key: f32,
    velocity: f32,
    voice: usize,
) {
    if score.len() < MAX_EVENTS && length > 0 && velocity > 0. {
        score.push(Event {
            start,
            length,
            key: key.clamp(0., 127.),
            velocity: velocity.min(1.),
            voice,
        });
    }
}
fn perform(
    perf: Performance,
    euclidean: bool,
    id: usize,
    p: &Patch,
    mut score: &mut Vec<Event>,
    bar: usize,
    sr: f32,
    cycle: u32,
) {
    let [a, b, c, d] = p.knobs;
    let root = p.note as f32;
    score.clear();
    let step = if id == 97 && perf.triplet {
        bar / 12
    } else {
        bar / 16
    };
    match &p.model {
        M::MacroRanges(m) => {
            let mut model = ac::macro_ranges::Model::clone(m); // Inline fixed arrays only.
            for j in 0..8 {
                model.position = (m.position * 0.5 + j as f32 / 14.).clamp(0., 1.);
                model.step_slew(1000. * (step * 2) as f32 / sr);
                model.position = model.smoothed_position;
                let v = model.evaluated_outputs();
                let pitch = root + 24. * (b - 0.5) + (3. + 21. * a) * v[0] + 7. * v[3];
                let gate = (0.06 + 0.91 * c) * (0.5 + 0.5 * v[2]);
                let vel = (0.28 + 0.71 * d) * (0.25 + 0.55 * v[1] + 0.2 * v[4]);
                event(
                    &mut score,
                    j * 2 * step,
                    (gate * 2. * step as f32) as usize,
                    pitch,
                    vel,
                    0,
                );
            }
        }
        M::Conditions(m) => {
            let mut seed = ((if id == 97 {
                d
            } else if id == 84 {
                c
            } else {
                a
            }) * 65535.) as u32
                + 1;
            seed ^= cycle.wrapping_mul(234573);
            let mut state = 2;
            let passes = m.preview_passes();
            let pass = if id == 60 {
                (3. * d).round() as usize
            } else {
                0
            };
            for (i, &on) in passes[(pass + cycle as usize) % 4].iter().enumerate() {
                if !on || id == 97 && perf.triplet && i >= 12 {
                    continue;
                }
                let start = i * step;
                let swung = start
                    + if i % 2 == 1 {
                        (c * step as f32 * 0.5) as usize
                    } else {
                        0
                    };
                let amp = 0.36 + 0.54 * m.chances[i];
                match id {
                    60 => {
                        let intervals = [
                            [0., 4., 7.],
                            [0., 3., 7.],
                            [0., 5., 9.],
                            [0., 7., 12.],
                            [7., 10., 14.],
                        ][(a * 4.).round() as usize];
                        for (v, n) in intervals.iter().enumerate() {
                            event(
                                &mut score,
                                swung,
                                ((0.15 + 0.84 * b) * step as f32) as usize,
                                root + n,
                                amp,
                                v,
                            );
                        }
                    }
                    84 => {
                        // Each row gives possible successors for the previous scale degree.
                        let choices = [
                            [1, 2, 4],
                            [0, 2, 5],
                            [0, 3, 4],
                            [2, 4, 6],
                            [0, 3, 5],
                            [2, 4, 6],
                            [0, 1, 4],
                        ];
                        let r = (random(&mut seed) * 3.) as usize;
                        state = if random(&mut seed) < a {
                            choices[state][r]
                        } else {
                            (random(&mut seed) * 7.) as usize
                        };
                        let degree = [0., 2., 3., 5., 7., 9., 10.][state];
                        event(
                            &mut score,
                            start,
                            ((0.17 + 0.83 * d) * step as f32) as usize,
                            root + degree * (0.5 + 1.5 * b),
                            amp,
                            0,
                        );
                    }
                    97 => {
                        let lane = if i % 8 == 4 {
                            1
                        } else if i % 4 == 0 {
                            0
                        } else {
                            2
                        };
                        if (random(&mut seed) < 0.25 + a * 0.75 || i == 0)
                            && random(&mut seed) >= perf.estimate(lane, i)
                            && random(&mut seed) < perf.probability[lane]
                        {
                            let (start, len) = perf.timing(swung, step, lane);
                            let velocity = ((amp * (0.55 + 0.45 * a)
                                + (2. * random(&mut seed) - 1.) * perf.human)
                                .clamp(0.15, 1.)
                                * 127.)
                                .floor()
                                / 127.;
                            event(
                                &mut score,
                                start,
                                len,
                                root + perf.notes[lane] as f32 - 36.,
                                velocity,
                                lane,
                            );
                        }
                        if b > 0.01 {
                            event(
                                &mut score,
                                swung + step / 2,
                                step / 3,
                                root + perf.notes[2] as f32 - 36.,
                                b * (0.16 + 0.48 * random(&mut seed)),
                                2,
                            );
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        M::StepRings(m) => {
            let cycles = if id == 147 {
                1 + (a * 3.).round() as usize
            } else {
                1
            };
            let mut chaos = 0.17 + 0.62 * d;
            for _ in 0..cycle % 32 {
                chaos = (3.51 + 0.48 * b) * chaos * (1. - chaos);
            }
            for (r, ring) in m.rings.iter().enumerate() {
                for j in 0..ring.steps {
                    let enabled = if euclidean {
                        let n = (a * ring.steps as f32).round() as usize;
                        (j * n) % ring.steps < n
                    } else {
                        m.step_active(r, j)
                    };
                    if !enabled {
                        continue;
                    }
                    let angle = m.effective_angle(r, j) / TAU;
                    for repeat in 0..cycles {
                        let pos = if id == 147 {
                            (angle + b * (r + 1) as f32 * 0.125).fract()
                        } else {
                            angle
                        };
                        let start = ((pos + repeat as f32) * bar as f32 / cycles as f32) as usize;
                        match id {
                            74 | 139 => {
                                let duration = if id == 74 {
                                    (sr * (0.09 + b * 0.45)) as usize
                                } else {
                                    step * 3
                                };
                                event(
                                    &mut score,
                                    start,
                                    duration,
                                    root + [0., 2., 6.][r],
                                    if j % 3 == 0 { 0.96 } else { 0.68 },
                                    r,
                                );
                            }
                            144 => {
                                chaos = (3.51 + 0.48 * b) * chaos * (1. - chaos);
                                let n = (1. + a * (ring.steps - 1) as f32).round() as usize;
                                let accent = (j * n) % ring.steps < n;
                                let key = root + (chaos * (5. + 24. * c)).floor() + r as f32 * 5.;
                                event(
                                    &mut score,
                                    start,
                                    step * 2 / 3,
                                    key,
                                    if euclidean {
                                        0.8
                                    } else if accent {
                                        0.89
                                    } else {
                                        0.28
                                    },
                                    r,
                                );
                            }
                            147 => {
                                let duration = (bar as f32 * (0.03 + 0.95 * c)
                                    / (ring.steps * cycles) as f32)
                                    as usize;
                                event(
                                    &mut score,
                                    start,
                                    duration,
                                    root + r as f32 * 7.,
                                    if j == 0 { 0.42 + 0.58 * d } else { 0.43 },
                                    r,
                                );
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
        }
        M::Ratchets(m) => {
            let velocities = m.step_velocities();
            for (i, count) in m.step_counts().into_iter().enumerate() {
                let size = 2 * step / count as usize;
                for j in 0..count as usize {
                    let key = if id == 120 {
                        root + (a - 0.5) * 24. + (i % 4) as f32 * 3.
                    } else {
                        root + 12. * (a - 0.5) + (i % 5) as f32 * b * 6.
                    };
                    let length =
                        (size as f32 * if id == 120 { 0.86 } else { 0.08 + c * 0.9 }) as usize;
                    let v = if id == 65 {
                        mix(0.5, velocities[i], d)
                    } else {
                        velocities[i]
                    };
                    event(&mut score, i * 2 * step + j * size, length, key, v, 0);
                }
            }
        }
        M::Mpe(m) => {
            for (j, v) in m.voices.iter().enumerate() {
                // The panel's reference voices are E4, D4, C4, B3 and A3.
                let steps = [4., 2., 0., -1., -3.][j];
                let pitch = if id == 73 {
                    steps * 12. / (5. + (a * 25.).round()) * (0.33 + 1.5 * b)
                } else {
                    steps * (0.96 + b * 0.08) + a - 0.5
                };
                let vel = v.peak_pressure() * (0.18 + 0.82 * if id == 73 { c } else { d });
                event(
                    &mut score,
                    (v.start * bar as f32) as usize,
                    ((v.end - v.start) * bar as f32) as usize,
                    root + pitch,
                    vel,
                    j,
                );
            }
        }
        M::Remap(m) => {
            for i in 0..8 {
                let u = m.eval(i as f32 / 7.);
                let time = 2 * i * step;
                match id {
                    70 => {
                        let degrees = 5. + (a * 26.).round();
                        let steps = (u * degrees * (0.25 + b * 1.75)).round();
                        let equal = 12. * steps / degrees;
                        let just = 12. * (1. + steps.rem_euclid(degrees) / degrees).log2()
                            + 12. * (steps / degrees).floor();
                        let key = root + mix(equal, just, c) * (0.94 + 0.12 * d);
                        event(&mut score, time, step * 3 / 2, key, 0.76, 0);
                    }
                    92 => {
                        let src = p.note.saturating_add([0, 6, 2, 6, 0, 6, 2, 10][i]).min(127);
                        let (mapped, gm) = convert(p.knobs, src);
                        let lane = match gm {
                            35 | 36 => 0,
                            38 | 40 => 1,
                            _ => 2,
                        };
                        event(&mut score, time, step, mapped as f32, 0.3 + 0.7 * u, lane);
                    }
                    149 => {
                        if i % 2 != 0 {
                            continue;
                        }
                        let inversion = (b * 2.).round() as usize;
                        for j in 0..3 {
                            let key = root
                                + u * 7.
                                + [0., 3. + 5. * a, 7. + 5. * a][j]
                                + if j < inversion { 12. } else { 0. };
                            event(
                                &mut score,
                                time + (step as f32 * j as f32 * c) as usize,
                                ((0.15 + 0.85 * d) * step as f32 * 2.) as usize,
                                key,
                                0.74,
                                j,
                            );
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        _ => return,
    }
    score.sort_unstable_by_key(|n| n.start);
    // A standard MIDI file uses one channel. Truncate an earlier note
    // when its key retriggers, so stale note-offs cannot mute the next hit.
    let mut latest = [None::<usize>; 128];
    for i in 0..score.len() {
        let key = score[i].key.round() as usize;
        if let Some(j) = latest[key] {
            score[j].length = score[j].length.min(score[i].start - score[j].start);
        }
        latest[key] = Some(i);
    }
    score.retain(|e| e.length > 0);
}

fn tone(
    id: usize,
    p: &Patch,
    v: &mut Voice,
    sr: f32,
    bend: f32,
    pressure: f32,
    bar: usize,
) -> Stereo {
    let [a, b, c, d] = p.knobs;
    let e = v.event;
    let prev = v.prev;
    let f = hz(e.key + bend);
    let glide = if id == 148 { c } else { d };
    let sec = v.age as f32 / sr;
    let u = (v.age as f32 / e.length.min(bar).max(1) as f32).min(1.);
    let mut phase = v.phase;
    let mut lp = v.lp[0];
    let x = match id {
        74 => {
            let note = if v.source == 255 {
                [36, 38, 42][e.voice % 3]
            } else {
                v.source
            };
            (v.drum.render(note, sr, a, b, c) * (1. + 4. * d)).tanh()
        }
        139 => {
            let tone = if v.fm.solo {
                f
            } else {
                [54., 188., 334.][e.voice % 3] * ratio((a - 0.5) * 18.)
            };
            let fm =
                v.fm.run(tone, sr, if v.fm.solo { 1. } else { b * 2. }, v.releasing);
            if v.fm.solo {
                fm
            } else {
                let noise = 2. * random(&mut v.seed) - 1.;
                ((fm + noise * c * (-sec * [120., 20., 32.][e.voice % 3]).exp()) * (1. + d * 4.))
                    .tanh()
            }
        }
        92 | 97 => {
            let tune = ratio(e.key - 42.);
            let noise = 2. * random(&mut v.seed) - 1.;
            let tone = [54., 188., 3340.][e.voice % 3] * tune;
            phase += TAU * tone * (1. + 2.8 * (-sec * 59.).exp()) / sr;
            let pitched = phase.sin();
            let hiss = 1.;
            let v = match e.voice % 3 {
                0 => pitched + noise * hiss * 0.36 * (-sec * 340.).exp(),
                1 => pitched * 0.6 + noise * hiss * 0.7,
                _ => {
                    let metal = 0.25;
                    mix(noise * hiss, (phase * 1.41).sin().signum() * pitched, metal)
                }
            };
            let amp = (-sec * [8., 16., 39.][e.voice % 3]).exp();
            if id == 92 {
                // The drum monitor has its own velocity curve. Outgoing MIDI is unchanged.
                let gain = match &p.model {
                    M::Remap(m) => m.eval(e.velocity) / e.velocity.max(0.001),
                    _ => 1.,
                };
                v * amp * gain * (0.1 + 0.9 * d)
            } else {
                v * amp
            }
        }
        73 | 146 => {
            let M::Mpe(m) = &p.model else { unreachable!() };
            let lane = &m.voices[e.voice];
            let (press, slide, bend) = m.sample_expression(e.voice, u);
            let amount = if id == 73 { 2. } else { 0.5 + 6. * c };
            let start = if id == 73 {
                d * (-sec * 1000. / lane.glide_ms.max(1.)).exp()
            } else {
                0.
            };
            phase += TAU * mix(f, hz(prev), start) * ratio(bend * amount) / sr;
            (phase.sin() + 0.5 * slide * (phase * 2.).sin()) * (0.2 + press)
        }
        120 | 148 => {
            let slope = if glide < 0.001 {
                0.
            } else {
                (-sec / (glide * 0.075)).exp()
            };
            phase += TAU * mix(f, hz(prev), slope) / sr;
            let pulse = if phase.rem_euclid(TAU) < TAU * (0.12 + b * 0.72) {
                1.
            } else {
                -1.
            };
            if id == 120 {
                let quant = 2f32.powf(2. + 8. * (1. - c));
                let wave = 0.58 * pulse + 0.4 * phase.sin();
                (quant * wave).round() / quant
            } else {
                let ramp = phase.rem_euclid(TAU) / PI - 1.;
                let cutoff = 0.028 + (0.46 + 0.47 * e.velocity) * (-sec * 20.).exp();
                lp += (ramp - lp) * cutoff;
                (lp * 2.4).tanh()
            }
        }
        48 => {
            let M::MacroRanges(m) = &p.model else {
                unreachable!()
            };
            let [cut, drive, spread, _, amp] = m.evaluated_outputs();
            let count = 1 + (a * 6.).round() as usize;
            let mut sum = 0.;
            for j in 0..count {
                let detune = (j as f32 - (count - 1) as f32 * 0.5) * (b + 0.25 * spread) * 0.19;
                let step = (f * ratio(detune) / sr).min(0.45);
                v.unison[j] = (v.unison[j] + step).fract();
                let t = v.unison[j];
                let correction = if t < step {
                    -(1. - t / step).powi(2)
                } else if t > 1. - step {
                    (1. - (1. - t) / step).powi(2)
                } else {
                    0.
                };
                sum += 2. * t - 1. - correction;
            }
            let env = (-sec / (0.2 + 1.6 * cut)).exp();
            let coefficient = ((0.006 + 0.67 * c * c) * (0.3 + 0.7 * env) * 48000. / sr).min(0.65);
            lp += v.band * coefficient;
            let signal = (sum * (1. + drive) / count as f32).tanh();
            v.band += (signal - lp - (1.1 - 0.94 * d) * v.band) * coefficient;
            lp.tanh() * (0.45 + 0.55 * amp)
        }
        _ => {
            phase += TAU * f / sr;
            let tone = phase.sin() + 0.22 * (2. * phase).sin();
            tone * if id == 147 {
                (-sec * 42.).exp()
            } else {
                (-u * 1.3).exp()
            }
        }
    };

    v.phase = phase.rem_euclid(TAU);
    v.lp[0] = lp;
    let attack = match &p.model {
        M::MacroRanges(m) if id == 48 => sr * 0.001 * (2. + m.slew_ms),
        _ if matches!(id, 74 | 92 | 97 | 139) => sr * 0.00015,
        _ => sr * 0.0015,
    };
    let amp = x * e.velocity * 0.42 * (v.age as f32 / attack).min(1.) * pressure;
    [amp * (1. - v.pan).sqrt(), amp * (1. + v.pan).sqrt()]
}

fn read(input: &[Stereo], pos: f64, ch: usize) -> f32 {
    if input.is_empty() {
        return 0.;
    }
    let x = pos.rem_euclid(input.len() as f64);
    let i = (x as usize).min(input.len() - 1);
    mix(
        input[i][ch],
        input[(i + 1) % input.len()][ch],
        x.fract() as f32,
    )
}

#[derive(Clone, Copy)]
struct Voice {
    drum: Drum,
    fm: Fm,
    event: Event,
    prev: f32,
    source: u8,
    channel: u8,
    input: u8,
    partials: [[f32; 2]; 16],
    active: bool,
    pending: usize,
    age: usize,
    release: f32,
    releasing: bool,
    pan: f32,
    pos: f64,
    start: f64,
    other: f64,
    blend: f32,
    speed: f32,
    phase: f32,
    band: f32,
    unison: [f32; 7],
    lp: Stereo,
    seed: u32,
}
impl Voice {
    fn blank() -> Self {
        Self {
            event: Event {
                start: 0,
                length: 0,
                key: 0.,
                velocity: 0.,
                voice: 0,
            },
            drum: Drum::default(),
            fm: Fm::default(),
            prev: 60.,
            source: 0,
            channel: 0,
            input: 0,
            partials: [[0.; 2]; 16],
            active: false,
            pending: 0,
            age: 0,
            release: 1.,
            releasing: false,
            pan: 0.,
            pos: 0.,
            start: 0.,
            other: 0.,
            blend: 0.,
            speed: 1.,
            phase: 0.,
            band: 0.,
            unison: [0.; 7],
            lp: [0.; 2],
            seed: 0,
        }
    }
    fn configure_sample(&mut self, id: usize, p: &Patch, len: usize, sr: f32, seed: &mut u32) {
        let [a, b, c, _] = p.knobs;
        let root = self.event.key - 60.;
        let j = self.event.voice;
        match &p.model {
            M::Slices(m) => {
                let slot = (j + (a * 7.).round() as usize) % 8;
                let (start, end) = m.slice_range(m.slots[slot]);
                self.start = (start * len as f32) as f64;
                self.other = (end * len as f32) as f64 - 1.;
                self.speed = ratio(root + (b - 0.5) * 24.);
                let frames = (((end - start) * len as f32 / self.speed) as usize).max(2);
                self.event.length = self
                    .event
                    .length
                    .min(frames)
                    .min((sr * (0.02 + 0.98 * c)) as usize);
            }
            M::VelocityZones(m) => {
                let mut note = self.event.key as u8;
                let mut velocity = (self.event.velocity * 127.).round() as u8;
                if m.play_overlap && m.mode_idx == 0 {
                    velocity = m.vel_splits[m.active_vel_border]
                } else if m.play_overlap {
                    note = m.key_splits[m.active_key_split.min(1)];
                }
                let col = m.key_splits.iter().filter(|&&x| note >= x).count();
                let layer = m.vel_splits.iter().filter(|&&x| velocity >= x).count();
                let offset = match id {
                    47 => b * 0.32,
                    83 => random(seed) * c * 0.045,
                    _ => 0.,
                };
                let source = |layer: usize, col: usize| {
                    (len as f64)
                        * (offset as f64
                            + (layer + col * m.num_layers) as f64 / (m.num_layers * 3) as f64)
                };
                (self.start, self.other, self.blend) =
                    if let Some((_, w)) = m.overlap_weights(note, velocity) {
                        if m.mode_idx == 0 {
                            (
                                source(m.active_vel_border, col),
                                source(m.active_vel_border + 1, col),
                                w,
                            )
                        } else {
                            (
                                source(layer, m.active_key_split),
                                source(layer, m.active_key_split + 1),
                                w,
                            )
                        }
                    } else {
                        (source(layer, col), 0., 0.)
                    };
                let pitch = if id == 47 { c } else { b };
                let jitter = if id == 83 {
                    (random(seed) - 0.5) * c
                } else {
                    0.
                };
                self.speed = ratio(root + (pitch - 0.5) * 24. + jitter);
                self.event.velocity = (velocity as f32 / 127.).sqrt();
                self.event.length = self
                    .event
                    .length
                    .min((sr * 3.) as usize)
                    .min((len as f32 / self.speed) as usize);
            }
            _ => {}
        }
    }
    fn sample(&mut self, id: usize, p: &Patch, clip: &[Stereo], sr: f32, bend: f32) -> Stereo {
        let [a, b, c, d] = p.knobs;
        let pos = self.pos;
        let age = self.age as f32;
        let mut y = [0.; 2];
        let mut attack = 0.001;
        let mut speed = self.speed;
        match &p.model {
            M::Slices(_) => {
                for (ch, x) in y.iter_mut().enumerate() {
                    *x = mix(
                        read(clip, self.start + pos, ch),
                        read(clip, self.other - pos, ch),
                        if self.event.voice % 2 == 1 { d } else { 0. },
                    );
                }
            }
            M::LoopSeam(m) => {
                let mul = clip.len() as f64 / m.duration_ms.max(1.) as f64;
                let start = m.start_ms as f64 * mul;
                let len = (((m.end_ms - m.start_ms) as f64) * mul).max(2.);
                let fade = (m.fade_ms as f64 * mul).min(0.4 * len);
                speed = ratio(self.event.key - 60. + 24. * (a - 0.5));
                if id == 25 {
                    speed *= 1. + b * 0.06 * (TAU * 2.3 * age / sr).sin();
                    attack = 0.001 + c * 0.75;
                }
                for ch in 0..2 {
                    let sample = |pos: f64| {
                        if m.mode_idx == 1 {
                            let phase = (pos.rem_euclid(2. * len) - len).abs();
                            let edge = (len - phase).min(phase);
                            read(clip, start + len - phase, ch)
                                * mix(0.55, 1., (edge / fade.max(1.)).min(1.) as f32)
                        } else {
                            let phase = pos.rem_euclid(len - fade);
                            if phase < fade {
                                mix(
                                    read(clip, start + len - fade + phase, ch),
                                    read(clip, start + phase, ch),
                                    (phase / fade) as f32,
                                )
                            } else {
                                read(clip, start + phase, ch)
                            }
                        }
                    };
                    y[ch] = sample(pos);
                    if id == 81 {
                        y[ch] += 0.55 * b * sample(pos * 2.) + 0.75 * c * sample(pos * 0.5);
                        self.lp[ch] += (y[ch] - self.lp[ch]) * (1. - 0.97 * d);
                        y[ch] = self.lp[ch];
                    }
                }
            }
            M::VelocityZones(_) => {
                for (ch, x) in y.iter_mut().enumerate() {
                    *x = mix(
                        read(clip, self.start + pos, ch),
                        read(clip, self.other + pos, ch),
                        self.blend,
                    );
                    if id == 24 {
                        *x += 0.65
                            * c
                            * read(
                                clip,
                                self.start + pos * if ch == 0 { 1.011 } else { 0.989 } + 31.,
                                ch,
                            );
                    }
                    *x *= (-age / (sr * (0.016 + 0.6 * d))).exp();
                }
            }
            _ => {}
        }
        self.pos += (speed * ratio(bend)) as f64;
        for (j, x) in y.iter_mut().enumerate() {
            *x *= self.event.velocity
                * (age / (sr * attack)).min(1.)
                * (1. + if j == 0 { -self.pan } else { self.pan }).sqrt();
        }
        y
    }
}

#[derive(Default, Clone, Copy)]
struct Grain {
    start: f64,
    age: usize,
    len: usize,
    speed: f32,
    level: Stereo,
    power: f32,
}

struct Ring {
    frames: Vec<Stereo>,
    at: usize,
}
impl Ring {
    fn new(rate: f32, seconds: f32) -> Self {
        Self {
            frames: vec![[0.; 2]; (seconds * rate) as usize + 4],
            at: 0,
        }
    }
    fn push(&mut self, x: Stereo) {
        self.frames[self.at] = x;
        self.at = (self.at + 1) % self.frames.len();
    }
    fn get(&self, delay: f32, ch: usize) -> f32 {
        read(
            &self.frames,
            self.at as f64 - delay.clamp(1., (self.frames.len() - 2) as f32) as f64,
            ch,
        )
    }
}

struct Queue {
    data: [[u8; 3]; 512],
    start: usize,
    len: usize,
}
impl Queue {
    fn new() -> Self {
        Self {
            data: [[0; 3]; 512],
            start: 0,
            len: 0,
        }
    }
    fn push(&mut self, msg: [u8; 3]) {
        if self.len == self.data.len() {
            self.start = 0;
            self.len = 0;
            for ch in 0..16 {
                self.push([0xb0 | ch, 123, 0]);
            }
        }
        self.data[(self.start + self.len) % self.data.len()] = msg;
        self.len += 1;
    }
    fn pop(&mut self) -> Option<[u8; 3]> {
        if self.len == 0 {
            return None;
        }
        let m = self.data[self.start];
        self.start = (self.start + 1) % self.data.len();
        self.len -= 1;
        Some(m)
    }
}

/// Frame analysis for note detection and peak resynthesis. Uses maximum
/// channel magnitudes to avoid rejecting antiphase notes.
struct Probe {
    input: Vec<Stereo>,
    head: usize,
    win: Vec<f32>,
    bin: Vec<(f32, f32)>,
    mag: Vec<f32>,
    peaks: Vec<(f32, f32)>,
    norm: f32,
}
impl Probe {
    fn new(n: usize) -> Self {
        Self {
            input: vec![[0.; 2]; n],
            head: 0,
            win: (0..n).map(|i| window(i, n)).collect(),
            bin: vec![(0., 0.); n],
            mag: vec![0.; n / 2 + 1],
            peaks: Vec::with_capacity(n / 2),
            norm: 1.,
        }
    }
    fn push(&mut self, x: Stereo) -> bool {
        self.input[self.head] = x;
        self.head = (self.head + 1) % self.input.len();
        self.head % (self.input.len() / 2) == 0
    }
    fn frame(&mut self, sr: f32, mask: Option<(&ac::overtone_rake::Model, f32)>) -> Stereo {
        let n = self.input.len();
        let df = sr / n as f32;
        self.mag.fill(0.);
        for ch in 0..2 {
            for (j, bin) in self.bin.iter_mut().enumerate() {
                *bin = (self.input[(self.head + j) % n][ch] * self.win[j], 0.);
            }
            fft(&mut self.bin, false);
            for (k, amp) in self.mag.iter_mut().enumerate() {
                let (re, im) = self.bin[k];
                *amp = amp.max((re * re + im * im).sqrt());
            }
        }
        self.peaks.clear();
        for k in 1..n / 2 {
            let amp = self.mag[k];
            if amp <= self.mag[k - 1] || amp <= self.mag[k + 1] || amp < 0.004 {
                continue;
            }
            let f = freq(&self.mag, k, df);
            if (37.0..=9000.0).contains(&f) {
                let weight = if let Some((m, t)) = mask {
                    rake(m, t, f)
                } else {
                    1.
                };
                if weight * amp > 0.004 {
                    self.peaks.push((f, amp * weight));
                }
            }
        }
        self.peaks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        self.norm = self.peaks.iter().take(16).map(|t| t.1).sum::<f32>().max(1.);
        dominant(&self.mag, df)
    }
    fn prism(
        &self,
        phases: &mut [[f32; 2]; 16],
        p: &Patch,
        sr: f32,
        time: f32,
        key: f32,
    ) -> Stereo {
        let [_, tune, spread, motion] = p.knobs;
        let mut y = [0.; 2];
        let shift = ratio(key - 60. + 24. * (tune - 0.5));
        for (i, &(f, amp)) in self.peaks.iter().take(16).enumerate() {
            let step = f * shift / sr;
            if step > 0.47 {
                continue;
            }
            let wobble = motion * (TAU * time * (0.3 + 0.07 * i as f32)).sin();
            for (ch, x) in y.iter_mut().enumerate() {
                let offset = if ch == 0 { -0.01 } else { 0.01 };
                let phase = &mut phases[i][ch];
                *phase = (*phase + step * (1. + 0.005 * wobble + offset * spread)).fract();
                *x += (*phase * TAU).sin() * 0.68 * amp / self.norm * (0.8 + 0.2 * wobble);
            }
        }
        y
    }
}

/// Sine-windowed overlap-add. The read head is exactly N frames behind
/// the input. Ring positions are shared by analysis and synthesis.
struct Band {
    data: Vec<f32>,
    out: Vec<f32>,
    bin: Vec<(f32, f32)>,
    amps: Vec<f32>,
    smooth: Vec<f32>,
    floor: Vec<f32>,
    history: Vec<f32>,
    gain: Vec<f32>,
    snap: Vec<f32>,
    saved: Vec<(f32, f32)>,
    loud: f32,
    frozen_at: usize,
    hpr: Option<Hpr>,
    shimmer: Option<Shimmer>,
    measured: Vec<f32>,
}
impl Band {
    fn new(id: usize) -> Self {
        let zeros = || vec![0.; HOP + 1];
        Self {
            data: vec![0.; N],
            out: vec![0.; N],
            bin: vec![(0., 0.); N],
            amps: zeros(),
            smooth: zeros(),
            floor: vec![f32::MAX; HOP + 1],
            history: zeros(),
            gain: zeros(),
            snap: zeros(),
            saved: vec![(0., 0.); HOP + 1],
            loud: 0.,
            frozen_at: 0,
            hpr: (id == 113).then(|| Hpr::new(HOP + 1)),
            shimmer: (id == 100).then(|| Shimmer::new(HOP + 1)),
            measured: zeros(),
        }
    }
    fn configure(&mut self, p: &Patch, sr: f32, ch: usize) {
        let [a, b, _, d] = p.knobs;
        let df = sr / N as f32;
        let response = &mut self.gain;
        for (k, out) in response.iter_mut().enumerate() {
            let f = (k as f32 * df).max(20.);
            *out = match &p.model {
                M::GroupEq(m) => {
                    if m.ms_mode {
                        db(m.channel_response_db(
                            f,
                            if ch == 0 {
                                ac::group_eq::BandChannel::Mid
                            } else {
                                ac::group_eq::BandChannel::Side
                            },
                        ))
                    } else {
                        db(m.response_db(f))
                    }
                }
                M::SketchEq(m) => {
                    let shift = ratio((a - 0.5) * 24. + p.note as f32 - 60.);
                    let mapped = 1000. * (f / (1000. * shift)).powf(0.4 + 1.25 * b);
                    db(m.response_db(mapped) * d * 1.5)
                }
                M::StemEq(m) => db(m.shelf_response_db(f)),
                M::SpectralLimits(m) => m.limit_at_u((f / 20.).log10() / 3.),
                _ => unreachable!(),
            };
        }
    }
    fn frame(&mut self, id: usize, p: &Patch, sr: f32, pos: usize, index: usize, win: &[f32]) {
        let [a, b, c, d] = p.knobs;
        let x = &mut self.bin;
        for i in 0..N {
            x[i] = (self.data[(pos + i) % N] * win[i], 0.);
        }
        fft(x, false);
        let amps = &mut self.amps;
        for k in 0..=HOP {
            let v = (x[k].0 * x[k].0 + x[k].1 * x[k].1).sqrt();
            amps[k] = v;
            self.floor[k] = v.min((self.floor[k] * 1.008 + 0.00005).min(8192.));
        }
        let top = peak(amps);
        if id == 82 && top > self.loud.max(0.0001) {
            self.snap.copy_from_slice(amps);
            self.saved.copy_from_slice(&x[..=HOP]);
            self.frozen_at = index;
            self.loud = top;
        }
        if id == 82 {
            self.loud *= 1. - 0.09 * (1. - b);
        }
        if let Some(hpr) = &mut self.hpr {
            hpr.push(amps);
        }
        if let Some(shimmer) = &mut self.shimmer {
            let lo = 300. + 7500. * a;
            let hi = (lo + 900. + 9000. * c).min(sr * 0.5);
            shimmer.frame(amps, sr / N as f32, lo, hi, 2 + (c * 13.) as usize);
        }
        let snapshot = &self.snap;
        let held_frame = &self.saved;
        let history = &mut self.history;
        let response = &self.gain;
        let floor = &self.floor;
        let smooth = &mut self.smooth;
        for k in 0..=HOP {
            let frequency = k as f32 * sr / N as f32;
            let amp = amps[k];
            self.measured[k] = amp;
            let mut gain = match &p.model {
                M::StemEq(m) => {
                    let gains = if id == 66 { [b, c, a, d] } else { [a, b, a, c] };
                    let masks = if id == 66 {
                        let attack = (1. - history[k] / (amp + 0.00001)).clamp(0., 1.);
                        history[k] = mix(history[k], amp, 0.48);
                        stem_weights(frequency, attack)
                    } else {
                        let [harmonic, transient, residual] =
                            self.hpr.as_ref().unwrap().masks(amps, k, d);
                        let bass = (1. - frequency / 250.).clamp(0., 1.);
                        [harmonic * (1. - bass), transient, bass * harmonic, residual]
                    };
                    let mut total = 0.;
                    for j in 0..4 {
                        let selected = m.mode_idx == 1 || j == m.selected_stem();
                        let weight = if m.hear_rest {
                            if j == m.selected_stem() { 0. } else { 1. }
                        } else if selected {
                            response[k]
                        } else {
                            1.
                        };
                        total += weight * gains[j] * masks[j];
                    }
                    1.35 * total
                }
                M::GroupEq(_) => {
                    let low = 20. * 100f32.powf(a);
                    let high = low + (12000. - low) * (0.03 + 0.97 * b);
                    let roll = low / 80. + 7. + 200. * c;
                    let band = 1.
                        / (1.
                            + ((low - frequency).max(0.) / roll).powi(2)
                            + ((frequency - high).max(0.) / roll).powi(2));
                    self.measured[k] = amp * response[k] * band;
                    mix(1., band, d) * response[k]
                }
                M::SketchEq(_) => response[k],
                M::SpectralLimits(m) => {
                    let nearby = |n: usize| {
                        let lo = k.saturating_sub(n);
                        let hi = (k + n).min(HOP);
                        amps[lo..=hi].iter().sum::<f32>() / (hi - lo + 1) as f32
                    };
                    let focus = m.focus;
                    let release = (-1000. * HOP as f32 / (m.release_ms.max(1.) * sr)).exp();
                    let mut color = 1.;
                    let strength = match id {
                        76 => {
                            let threshold = (floor[k] + 0.004 * db(a * 46.)) * (1. + focus * 1.5);
                            let ratio = amp / (amp + threshold);
                            history[k] = ratio.max(history[k] * c);
                            let detail = amp / (amp + nearby(4) + 0.0001);
                            (1. - history[k]) * (1. - d * detail) * b * 3.
                        }
                        82 => {
                            let blur = nearby(1 + (a * 12.) as usize);
                            let held = mix(mix(amp, blur, a), snapshot[k], b);
                            history[k] = mix(held, history[k], c * 0.99);
                            if amp < 0.00001 && snapshot[k] > 0.00001 {
                                let sign = if (index.abs_diff(self.frozen_at) * k) % 2 == 0 {
                                    1.
                                } else {
                                    -1.
                                };
                                x[k] = (held_frame[k].0 * sign, held_frame[k].1 * sign);
                                color = history[k] / snapshot[k];
                            } else {
                                color = history[k] / amp.max(0.00001);
                            }
                            d * (amp / nearby(6).max(0.001)).min(4.) * (0.35 + 0.65 * focus)
                        }
                        100 => {
                            let start = 300. + 7500. * a;
                            let high = (frequency / start).powi(4);
                            let ridge =
                                ((amp / nearby(2 + (c * 13.) as usize).max(0.00001)) - 1.).max(0.);
                            let repair = self.shimmer.as_ref().unwrap().gains[k];
                            let repair_db = -20. * repair.max(0.001).log10();
                            let depth =
                                b * (repair_db + high / (1. + high) * ridge * (0.5 + focus));
                            history[k] = mix(depth, history[k], d * 0.96);
                            history[k]
                        }
                        114 => {
                            let low = 20. * 150f32.powf(a);
                            let high = low + (12000. - low) * (0.05 + 0.95 * b);
                            let weight = 1.
                                / (1.
                                    + ((low - frequency).max(0.) / 100.).powi(2)
                                    + ((frequency - high).max(0.) / 100.).powi(2));
                            if (low..=high).contains(&frequency) {
                                self.measured[k] = amp.powf(0.6 + c * 1.4);
                            }
                            color = mix(1., weight, d);
                            c * (0.2 + focus)
                        }
                        _ => unreachable!(),
                    };
                    smooth[k] = strength.max(smooth[k] * release);
                    let amount = (smooth[k] * response[k]).clamp(0., 32.);
                    let processed = color
                        * db(if m.expand_mode {
                            amount.min(10.)
                        } else {
                            -amount
                        });
                    if m.hear_cuts {
                        1. - processed
                    } else {
                        processed
                    }
                }
                _ => unreachable!(),
            };
            if !gain.is_finite() {
                gain = 0.
            }

            x[k].0 *= gain;
            x[k].1 *= gain;
            if k > 0 && k < HOP {
                x[N - k] = (x[k].0, -x[k].1);
            }
        }
        fft(x, true);
        for i in 0..N {
            self.out[(pos + i) % N] += x[i].0 * win[i];
        }
    }
}
/// Analyze both channels independently, then combine powers so an anti-phase
/// stereo tone remains visible. Rising plateaus use the same sub-bin parabolic
/// interpolation as the offline analyzer.
struct Spectral {
    band: [Band; 2],
    win: Vec<f32>,
    head: usize,
    index: usize,
    ms: bool,
    combined: Vec<f32>,
}
impl Spectral {
    fn new(id: usize) -> Self {
        Self {
            band: [Band::new(id), Band::new(id)],
            win: (0..N).map(|i| window(i, N)).collect(),
            head: 0,
            index: 0,
            ms: false,
            combined: vec![0.; HOP + 1],
        }
    }
    fn configure(&mut self, p: &Patch, sr: f32) {
        self.ms = matches!(&p.model,M::GroupEq(m) if m.ms_mode);
        for (j, b) in self.band.iter_mut().enumerate() {
            b.configure(p, sr, j);
        }
    }
    fn tick(&mut self, id: usize, p: &Patch, sr: f32, x: Stereo, reading: &mut Stereo) -> Stereo {
        let x = if self.ms {
            [(x[0] + x[1]) * 0.5, (x[0] - x[1]) * 0.5]
        } else {
            x
        };
        let mut y = [0.; 2];
        for j in 0..2 {
            let b = &mut self.band[j];
            y[j] = b.out[self.head];
            b.out[self.head] = 0.;
            b.data[self.head] = x[j];
        }
        self.head = (self.head + 1) % N;
        if self.head % HOP == 0 {
            self.index = self.index.wrapping_add(1);
            for b in &mut self.band {
                b.frame(id, p, sr, self.head, self.index, &self.win);
            }
            if matches!(id, 90 | 114) {
                for k in 0..=HOP {
                    self.combined[k] = self.band[0].measured[k].max(self.band[1].measured[k]);
                }
                *reading = dominant(&self.combined, sr / N as f32);
            }
        }
        if self.ms {
            [y[0] + y[1], y[0] - y[1]]
        } else {
            y
        }
    }
}
fn freq(amps: &[f32], k: usize, df: f32) -> f32 {
    let (a, b, c) = (amps[k - 1], amps[k], amps[k + 1]);
    let offset = (0.5 * (c - a) / (2. * b - a - c).max(0.00001)).clamp(-0.5, 0.5);
    (k as f32 + offset) * df
}
fn dominant(amps: &[f32], df: f32) -> Stereo {
    let mut sum = 0.;
    let mut best = 1;
    for i in 1..amps.len() - 1 {
        sum += amps[i] * amps[i];
        if amps[i] > amps[best] {
            best = i;
        }
    }
    if sum < 1e-7 {
        [0., 0.]
    } else {
        [freq(amps, best, df), (amps[best] / sum.sqrt()).min(1.)]
    }
}

/// Persistent stereo laboratory. Construct off the audio thread; subsequent
/// patch, transport and MIDI changes preserve tails and oscillator phases.
pub struct Live {
    id: usize,
    rate: f32,
    elapsed: u64,
    bar: usize,
    pos: usize,
    cycle: u32,
    auto: bool,
    running: bool,
    root: u8,
    keyboard: Option<u8>,
    expression: [f32; 16],
    pressure: [f32; 16],
    bends: [f32; 16],
    hold: [bool; 16],
    previous: f32,
    pedal: [u8; 16],
    pedals: Option<Box<Pedals>>,
    learn: Option<Box<Improviser>>,
    acid: Option<Box<Acid>>,
    clock: Option<Box<Clock>>,
    orbit: Option<Box<Orbit>>,
    drum_channel: u8,
    drum_held: Option<Box<[[u8; 128]; 16]>>,
    repeat: Option<Box<Repeat>>,
    resonator: Option<Box<StereoResonator>>,
    performance: Performance,
    fm_presets: [usize; 3],
    fm_alg: Option<usize>,
    fm_solo: bool,
    incoming: Queue,
    outbound: Queue,
    score: Vec<Event>,
    next: usize,
    voices: Vec<Voice>,
    pads: Option<Box<Pads>>,
    grains: Vec<Grain>,
    grain_clock: f32,
    serial: u32,
    raw: Ring,
    returns: Ring,
    lp: Stereo,
    env: f32,
    phase: f32,
    drift: f32,
    state: [Stereo; 32],
    seed: u32,
    jumps: [f32; 8],
    spectral: Option<Spectral>,
    analyzer: Option<Box<Spectrum>>,
    uppercut: Option<Box<Uppercut>>,
    tuning: Option<[f32; 128]>,
    bend_span: u8,
    zone: u8,
    channel_pick: u8,
    disabled: u16,
    configure_receiver: bool,
    configured: u16,
    probe: Option<Probe>,
    detector: Option<Box<crate::transcribe::Detector>>,
    meter: Stereo,
    gate: f32,
    gate_to: f32,
    key: f32,
    prism_dirty: bool,
}
fn notes(id: usize) -> bool {
    matches!(
        id,
        3 | 43 | 60 | 65 | 70 | 73 | 74 | 84 | 92 | 97 | 120 | 139 | 144 | 146 | 147 | 148 | 149
    )
}
fn sampler(id: usize) -> bool {
    matches!(id, 8 | 24 | 25 | 47 | 81 | 83 | 110 | 138)
}
fn generator(id: usize) -> bool {
    matches!(
        id,
        43 | 60 | 65 | 74 | 84 | 97 | 120 | 139 | 144 | 147 | 148
    )
}
fn automatic(id: usize) -> bool {
    notes(id) && id != 3 || sampler(id)
}
fn key(e: Event) -> u8 {
    e.key.round().clamp(0., 127.) as u8
}
fn pitch(channel: u8, value: f32, span: u8) -> [u8; 3] {
    let n = (8192. + value as f64 / span as f64 * 16384.)
        .round()
        .clamp(0., 16383.) as u16;
    [0xe0 | channel, (n & 127) as u8, (n >> 7) as u8]
}
impl Live {
    pub fn new(id: usize, rate: f32, p: &Patch, clip: &Arc<Vec<Stereo>>, bpm: f32) -> Self {
        let sr = if rate.is_finite() {
            rate.clamp(8000., 384000.)
        } else {
            48000.
        };
        let mut seed = 7;
        let pads = if id == 138 {
            let mut player = Box::new(Pads::new(sr as f64));
            let planes = |j: usize| -> Arc<[f32]> { clip.iter().map(|x| x[j]).collect() };
            let sample = Sample::stereo(sr as u32, planes(0), planes(1));
            for i in 0..8 {
                player.load(i, sample.clone(), PadSettings::default());
            }
            Some(player)
        } else {
            None
        };
        let mut live = Self {
            id,
            rate: sr,
            elapsed: 0,
            bar: 1,
            pos: 0,
            cycle: 0,
            auto: automatic(id),
            running: true,
            root: p.note,
            keyboard: None,
            expression: [1.; 16],
            pressure: [1.; 16],
            bends: [0.; 16],
            hold: [false; 16],
            pedal: [255; 16],
            pedals: (id == 149).then(Box::default),
            learn: (id == 84).then(Box::default),
            acid: (id == 148).then(Box::default),
            clock: (id == 147).then(Box::default),
            orbit: (id == 144).then(Box::default),
            drum_channel: 0,
            drum_held: (id == 92).then(|| Box::new([[255; 128]; 16])),
            repeat: (id == 126).then(|| Box::new(Repeat::new(sr))),
            resonator: (id == 141).then(|| Box::new(StereoResonator::new(sr, clip))),
            performance: Performance::default(),
            fm_presets: [3, 0, 2],
            fm_alg: None,
            fm_solo: false,
            previous: p.note as f32,
            incoming: Queue::new(),
            outbound: Queue::new(),
            score: Vec::with_capacity(MAX_EVENTS),
            next: 0,
            voices: Vec::with_capacity(32),
            pads,
            grains: Vec::with_capacity(40),
            grain_clock: 0.,
            serial: 0,
            raw: Ring::new(
                sr,
                match id {
                    150 => 8.,
                    89 | 141 | 75 => 4.,
                    98 | 112 => 0.1,
                    _ => 0.,
                },
            ),
            returns: Ring::new(
                sr,
                match id {
                    150 => 8.,
                    75 => 3.,
                    43 | 48 | 115 | 141 => 0.6,
                    _ => 0.,
                },
            ),
            lp: [0.; 2],
            env: 0.,
            phase: 0.,
            drift: 0.,
            state: [[0.; 2]; 32],
            jumps: std::array::from_fn(|_| random(&mut seed) - 0.5),
            seed,
            spectral: matches!(id, 66 | 76 | 82 | 90 | 100 | 112 | 113 | 114)
                .then(|| Spectral::new(id)),
            analyzer: matches!(id, 90 | 114).then(|| Box::new(Spectrum::new(sr, fft))),
            tuning: None,
            bend_span: 4,
            zone: 0,
            channel_pick: 0,
            disabled: 0,
            configure_receiver: false,
            configured: 0,
            uppercut: (id == 125).then(|| Box::new(Uppercut::new(sr))),
            detector: (id == 3).then(|| Box::new(crate::transcribe::Detector::new(sr))),
            probe: matches!(id, 3 | 53 | 98 | 110)
                .then(|| Probe::new(if id == 3 || id == 110 { 4096 } else { 1024 })),
            meter: [0.; 2],
            gate: 0.,
            gate_to: 1.,
            key: p.note as f32,
            prism_dirty: id == 110,
        };
        live.update(p, bpm);
        if id == 110 {
            live.freeze(p, clip);
        }
        live
    }
    fn freeze(&mut self, p: &Patch, clip: &[Stereo]) {
        if let (Some(q), M::OvertoneRake(m)) = (&mut self.probe, &p.model) {
            let t = p.knobs[0];
            let center = ((clip.len().saturating_sub(1)) as f32 * t) as usize;
            let n = q.input.len();
            for (i, x) in q.input.iter_mut().enumerate() {
                *x = clip
                    .get((center + i).wrapping_sub(n / 2))
                    .copied()
                    .unwrap_or_default();
            }
            self.meter = q.frame(self.rate, Some((m, t)));
        }
        self.prism_dirty = false;
    }
    pub fn update(&mut self, p: &Patch, bpm: f32) {
        if let Some(detector) = &mut self.detector {
            let mut knobs = p.knobs;
            knobs[3] = (knobs[3] + (p.note as f32 - 60.) / 24.).clamp(0., 1.);
            detector.update(knobs)
        }
        let bpm = if bpm.is_finite() {
            bpm.clamp(10., 600.)
        } else {
            120.
        };
        let new_bar = (self.rate as f64 * 240. / bpm as f64).round() as usize;
        self.pos = ((self.pos as u64 * new_bar as u64) / self.bar as u64) as usize;
        self.bar = new_bar;
        if let Some(fx) = &mut self.repeat {
            fx.update(bpm);
        }
        if let Some(fx) = &mut self.resonator {
            fx.update(p);
        }
        if let Some(fx) = &mut self.uppercut {
            fx.update(bpm);
        }
        if let Some(clock) = &mut self.clock {
            clock.update(self.rate, bpm);
        }
        if let Some(acid) = &mut self.acid {
            acid.update(p, self.keyboard);
        }
        if self.root != p.note {
            self.root = p.note;
            self.key = p.note as f32;
            if matches!(self.id, 25 | 81 | 110) {
                for v in &mut self.voices {
                    if v.source == 255 {
                        v.event.key = self.key;
                    }
                }
            }
        }
        if let Some(s) = &mut self.spectral {
            s.configure(p, self.rate);
        }
        if self.id == 110 {
            self.prism_dirty = true;
        }
        if let (Some(pads), M::Slices(m)) = (&mut self.pads, &p.model) {
            let [bank, _, choke, _] = p.knobs;
            for i in 0..8 {
                let slot = (i + (bank * 7.).round() as usize) % 8;
                let (a, b) = m.slice_range(m.slots[slot]);
                let note = 36 + i as u8;
                pads.configure(
                    i,
                    PadSettings {
                        keys: [note, note],
                        root: note,
                        trim: [a, b],
                        gain: 1.,
                        pan: (i as f32 - 3.5) * 0.08,
                        attack_ms: 1.5,
                        decay_ms: 12. + (1. - choke) * 178.,
                        sustain: 1. - 0.8 * choke,
                        release_ms: 5. + 25. * (1. - choke),
                        ..Default::default()
                    },
                );
            }
        }
        self.rebuild(p);
    }
    fn rebuild(&mut self, p: &Patch) {
        if notes(self.id) && !matches!(self.id, 3 | 148) {
            let euclidean = self.orbit.as_ref().is_some_and(|o| o.mode == 5);
            perform(
                self.performance,
                euclidean,
                self.id,
                p,
                &mut self.score,
                self.bar,
                self.rate,
                self.cycle,
            );
        }
        self.next = self.score.partition_point(|e| e.start < self.pos);
    }
    pub fn set_tuning(&mut self, hz: &[f32; 128]) {
        if matches!(self.id, 70 | 73 | 146) {
            self.tuning = Some(hz.map(|f| {
                if f.is_finite() && f > 0. {
                    (69. + 12. * (f / 440.).log2()).clamp(0., 127.)
                } else {
                    -1.
                }
            }));
        }
    }
    pub fn reset_detector(&mut self) {
        if let Some(detector) = &mut self.detector {
            detector.reset();
        }
    }
    pub fn spectrum(&self) -> Option<&[f32]> {
        self.analyzer.as_deref().map(Spectrum::levels)
    }
    pub fn reading(&self) -> [f32; 2] {
        self.detector.as_ref().map_or(self.meter, |d| d.reading())
    }
    pub fn midi(&mut self, msg: [u8; 3]) {
        if let Some(detector) = &mut self.detector {
            detector.midi(msg);
        }
        self.incoming.push(msg);
    }
    pub fn pop_midi(&mut self) -> Option<[u8; 3]> {
        if let Some(d) = &mut self.detector
            && let Some(msg) = d.pop_midi()
        {
            return Some(msg);
        }
        self.outbound.pop()
    }

    fn off(&mut self, index: usize) {
        let v = &mut self.voices[index];
        if !v.active || v.releasing {
            return;
        }
        v.releasing = true;
        if notes(self.id)
            && !(self.id == 92 && v.source != 255)
            && !(self.id == 3 && v.source == 255)
        {
            self.outbound.push([0x80 | v.channel, key(v.event), 0]);
            if matches!(self.id, 70 | 73 | 146) {
                self.outbound.push(pitch(v.channel, 0., self.bend_span));
            }
        }
    }
    fn stop(&mut self, immediate: bool) {
        for j in 0..self.voices.len() {
            self.off(j);
        }
        if immediate {
            self.voices.clear();
            self.grains.clear();
            self.gate = 0.;
        }
        if let Some(p) = &mut self.pads {
            p.reset();
        }
        if let Some(held) = &mut self.drum_held {
            for (ch, keys) in held.iter_mut().enumerate() {
                for k in keys.iter_mut().filter(|k| **k != 255) {
                    self.outbound.push([0x80 | ch as u8, *k, 0]);
                    *k = 255;
                }
            }
        }
        if let Some(m) = &mut self.pedals {
            m.reset();
        }
        if let Some(m) = &mut self.learn {
            m.reset_clock();
        }
        if let Some(m) = &mut self.acid {
            m.reset();
        }
        if let Some(fx) = &mut self.uppercut {
            fx.release();
        }
        if let Some(fx) = &mut self.repeat {
            fx.release();
        }
        if let Some(fx) = &mut self.resonator {
            fx.stop();
        }
        self.hold.fill(false);
        self.configured = 0;
        self.pedal.fill(255);
        self.gate_to = 0.;
        self.keyboard = None;
    }
    fn trigger(
        &mut self,
        p: &Patch,
        clip_len: usize,
        event: Event,
        channel: u8,
        source: u8,
        delay: usize,
    ) {
        if self.id == 138 {
            if let Some(pads) = &mut self.pads {
                let key = 36 + (event.voice % 8) as u8;
                let tune = 100.
                    * (p.note as f32 - 60.
                        + (p.knobs[1] - 0.5) * 24.
                        + self.bends[channel as usize]);
                pads.note_on(channel, key, event.velocity, tune, -1);
            }
            return;
        }
        // An independent member channel carries each live bend. With custom
        // routing, the automatic demonstration respects the same exclusions.
        let input = channel;
        let channel = if matches!(self.id, 70 | 73 | 146)
            && (source != 255 || self.disabled != 0 || self.zone != 0 || self.tuning.is_some())
        {
            let excluded = self.disabled
                | match self.zone {
                    0 => 1,
                    1 => 1 << 15,
                    _ => 0,
                };
            if excluded == u16::MAX {
                return;
            }
            let mut busy = excluded;
            for v in &self.voices {
                if !v.releasing {
                    busy |= 1u16 << v.channel;
                }
            }
            if busy == u16::MAX {
                let Some(j) = self
                    .voices
                    .iter()
                    .position(|v| !v.releasing && excluded & (1 << v.channel) == 0)
                else {
                    return;
                };
                let ch = self.voices[j].channel;
                self.off(j);
                self.voices.remove(j);
                ch
            } else {
                busy.trailing_ones() as u8
            }
        } else {
            channel
        };
        if self.voices.len() == if self.id == 110 { 8 } else { 32 } {
            let j = self.voices.iter().position(|v| v.releasing).unwrap_or(0);
            self.off(j);
            self.voices.remove(j);
        }
        let mut v = Voice {
            event,
            channel,
            input,
            source,
            prev: self.previous,
            seed: self.seed,
            pending: delay,
            ..Voice::blank()
        };
        if self.id == 139 {
            v.fm.preset = self.fm_presets[event.voice % 3];
            v.fm.algorithm = self.fm_alg;
            v.fm.solo = self.fm_solo;
        }
        v.pan = if matches!(self.id, 74 | 92 | 97 | 139) {
            [0., -0.21, 0.32][v.event.voice % 3]
        } else {
            ((key(event) as f32 * 0.618 + event.voice as f32 * 0.27).fract() - 0.5) * 0.6
        };
        if self.id == 92 {
            v.pan *= 0.1 + 2. * p.knobs[2];
        }
        if sampler(self.id) {
            v.configure_sample(self.id, p, clip_len, self.rate, &mut self.seed);
        }
        self.previous = event.key;
        self.voices.push(v);
    }
    fn silence_chord(&mut self, velocity: u8) {
        for v in &mut self.voices {
            if !v.releasing && v.active {
                self.outbound
                    .push([0x80 | v.channel, key(v.event), velocity]);
            }
            v.releasing = true;
            if !v.active {
                v.release = 0.;
            }
        }
    }
    fn play_chord(&mut self, p: &Patch, len: usize) {
        let Some(m) = &self.pedals else { return };
        let Some(press) = m.current() else { return };
        if m.arp != 0 {
            return;
        }
        let notes = m.chord(press.key, p);
        let native = m.native;
        for (j, &k) in notes.keys[..notes.count].iter().enumerate() {
            let length = if native {
                usize::MAX
            } else {
                ((0.15 + 0.85 * p.knobs[3]) * self.bar as f32 / 8.) as usize
            };
            let delay = if native {
                0
            } else {
                (j as f32 * p.knobs[2] * self.bar as f32 / 16.) as usize
            };
            self.trigger(
                p,
                len,
                Event {
                    key: k as f32,
                    velocity: press.vel as f32 / 127.,
                    length,
                    start: 0,
                    voice: j,
                },
                press.ch,
                press.key,
                delay,
            );
        }
    }
    fn process_midi(&mut self, msg: [u8; 3], p: &Patch, len: usize) {
        let [status, raw, value] = msg;
        let ch = status & 15;
        let k = raw & 127;
        let vel = value & 127;
        let idx = ch as usize;
        let id = self.id;
        let [a, b, c, d] = p.knobs;
        match status {
            0xfa => {
                self.stop(true);
                if let Some(fx) = &mut self.resonator {
                    fx.restart();
                }
                self.pos = 0;
                self.cycle = 0;
                if let Some(m) = &mut self.clock {
                    m.reset();
                }
                if let Some(m) = &mut self.orbit {
                    m.reset(p);
                }
                if let Some(m) = &mut self.acid {
                    m.update(p, None);
                }
                self.auto = automatic(id);
                self.running = true;
                self.gate_to = 1.;
                self.rebuild(p);
                return;
            }
            0xfb => {
                if let Some(fx) = &mut self.resonator {
                    fx.restart();
                }
                self.auto = automatic(id);
                self.running = true;
                self.gate_to = 1.;
                return;
            }
            0xfc => {
                self.stop(true);
                self.running = false;
                self.auto = false;
                return;
            }
            _ => {}
        }
        if let Some(fx) = &mut self.uppercut
            && fx.midi([status, k, vel])
        {
            return;
        }
        if let Some(m) = &mut self.resonator
            && m.midi([status, k, vel])
        {
            return;
        }
        if status & 0xf0 == 0xb0 {
            if let Some(m) = &mut self.repeat
                && m.control(k, vel)
            {
                return;
            }
            if id == 97 && self.performance.control(k, vel) {
                self.rebuild(p);
                return;
            }
            if id == 139 {
                match k {
                    16..=18 => self.fm_presets[(k - 16) as usize] = vel.min(14) as usize,
                    19 => self.fm_alg = (vel < 8).then_some(vel as usize),
                    20 => self.fm_solo = vel >= 64,
                    _ => {}
                }
            }
        }
        let kind = status & 0xf0;
        if kind == 0xb0 && matches!(id, 70 | 73 | 146) {
            match k {
                16 => {
                    self.bend_span = vel.max(1);
                    self.configured = 0;
                    return;
                }
                17 => {
                    self.zone = vel.min(2);
                    return;
                }
                18 => {
                    self.channel_pick = vel.clamp(1, 16) - 1;
                    return;
                }
                19 => {
                    if vel >= 64 {
                        self.disabled &= !(1 << self.channel_pick);
                    } else {
                        self.disabled |= 1 << self.channel_pick;
                    }
                    return;
                }
                20 => {
                    self.configure_receiver = vel >= 64;
                    self.configured = 0;
                    return;
                }
                _ => {}
            }
        }
        if kind == 0xb0 {
            match id {
                84 if self.learn.as_mut().unwrap().control(k, vel) => {
                    if (k == 17 && vel < 64) || (k == 22 && vel >= 64) {
                        self.silence_chord(0);
                    }
                    if k == 22 && vel >= 64 {
                        self.rebuild(p);
                    }
                    return;
                }
                92 if k == 16 => {
                    self.drum_channel = vel.min(16);
                    return;
                }
                144 if self.orbit.as_mut().unwrap().control(k, vel, p) => {
                    self.rebuild(p);
                    return;
                }
                147 if self.clock.as_mut().unwrap().control(k, vel) => {
                    return;
                }
                148 if self.acid.as_mut().unwrap().control(k, vel) => {
                    return;
                }
                149 if self.pedals.as_mut().unwrap().control(k, vel) => {
                    if !self.auto && k != 19 {
                        self.silence_chord(0);
                        self.play_chord(p, len);
                    }
                    return;
                }
                _ => {}
            }
        }
        if id == 84 && matches!(kind, 0x80 | 0x90) {
            let m = self.learn.as_mut().unwrap();
            let first = !m.active;
            m.observe([status, k, vel], self.elapsed, self.rate, self.bar, p);
            if self.running && self.auto {
                if first && m.active {
                    self.silence_chord(0);
                }
                return;
            }
        }
        if id == 92 {
            // Mapped note events stay independent of audition voice stealing and
            // preserve release velocities. Latch the destination through automation.
            if matches!(kind, 0x80 | 0x90) {
                let on = kind == 0x90 && vel > 0;
                if on && self.auto {
                    self.stop(true);
                    self.auto = false;
                }
                let mut note = if self.drum_channel == 0 || self.drum_channel == ch + 1 {
                    convert(p.knobs, k).0
                } else {
                    k
                };
                let held = &mut self.drum_held.as_mut().unwrap()[idx][k as usize];
                if on {
                    if *held != 255 && *held != note {
                        self.outbound.push([0x80 | ch, *held, 0]);
                    }
                    *held = note;
                } else if *held != 255 {
                    note = *held;
                    *held = 255;
                }
                self.outbound.push([status, note, vel]);
            } else {
                self.outbound.push(msg);
                if kind != 0xb0 || !matches!(k, 11 | 64 | 120 | 123) {
                    return;
                }
            }
        }
        if id == 149 && kind == 0x90 && vel != 0 && !self.pedals.as_ref().unwrap().accepts(ch) {
            return;
        }
        match kind {
            0x90 if vel != 0 => {
                self.key = k as f32;
                self.gate_to = vel as f32 / 127.;
                if let Some(acid) = &mut self.acid {
                    if acid.note(k) {
                        return;
                    }
                    if self.auto && self.running {
                        acid.update(p, Some(k));
                    }
                }
                if generator(id) && self.auto && self.running && !(id == 139 && self.fm_solo) {
                    self.keyboard = Some(k);
                    return;
                }
                if self.auto {
                    self.stop(true);
                    self.auto = false;
                    self.gate_to = vel as f32 / 127.;
                }
                if !sampler(id) && !notes(id) && id != 48 {
                    return;
                }
                let mut key = k as f32;
                let mut amp = vel as f32 / 127.;
                let mut lane = (k as usize + 4) % 8;
                let mut duration = usize::MAX;
                match id {
                    8 | 138 => {
                        key = p.note as f32;
                        lane = (k.wrapping_sub(36) % 8) as usize;
                        if id == 138 {
                            amp *= 0.15 + 0.85 * d;
                        }
                    }
                    24 | 47 | 83 => {
                        amp *= 0.12 + 0.88 * a;
                    }
                    70 => {
                        let M::Remap(m) = &p.model else { return };
                        let divisions = 5. + (a * 26.).round();
                        let delta = key - p.note as f32;
                        let steps =
                            (m.eval(delta.rem_euclid(12.) / 12.) * divisions * (0.25 + b * 1.75))
                                .round();
                        let just = 12. * (1. + steps.rem_euclid(divisions) / divisions).log2()
                            + 12. * (steps / divisions).floor();
                        key = p.note as f32
                            + 12. * (delta / 12.).floor()
                            + mix(12. * steps / divisions, just, c) * (0.94 + 0.12 * d);
                    }
                    73 | 146 => {
                        lane = idx % 5;
                        let delta = key - p.note as f32;
                        key = if id == 73 {
                            p.note as f32
                                + delta * 12. / (5. + (a * 25.).round()) * (0.33 + 1.5 * b)
                        } else {
                            p.note as f32 + delta * (0.96 + b * 0.08) + a - 0.5
                        };
                        amp *= 0.18 + 0.82 * if id == 73 { c } else { d };
                    }
                    92 => {
                        let gm = if self.drum_channel == 0 || self.drum_channel == ch + 1 {
                            convert(p.knobs, k).1
                        } else {
                            k
                        };
                        key = self.drum_held.as_ref().unwrap()[idx][k as usize] as f32;
                        lane = match gm {
                            35 | 36 => 0,
                            38 | 40 => 1,
                            _ => 2,
                        };
                    }
                    149 => {
                        self.silence_chord(vel);
                        self.pedals
                            .as_mut()
                            .unwrap()
                            .press(Press { ch, key: k, vel });
                        self.play_chord(p, len);
                        return;
                    }
                    139 if self.fm_solo => lane = 0,
                    74 | 97 | 139 => {
                        lane = match k {
                            35 | 36 => 0,
                            38 | 40 => 1,
                            _ => 2,
                        };
                        duration = (self.rate * 0.55) as usize;
                    }
                    _ => {}
                }
                if let Some(map) = &self.tuning {
                    key = map[k as usize];
                    if key < 0. {
                        return;
                    }
                }
                self.trigger(
                    p,
                    len,
                    Event {
                        start: 0,
                        length: duration,
                        key: key.clamp(0., 127.),
                        velocity: amp.max(0.001),
                        voice: lane,
                    },
                    ch,
                    k,
                    0,
                );
            }
            0x80 | 0x90 => {
                if self.keyboard == Some(k) {
                    self.keyboard = None;
                    if let Some(acid) = &mut self.acid {
                        acid.update(p, None);
                    }
                }
                if id == 149 {
                    if self.hold[idx] {
                        self.pedals.as_mut().unwrap().hold(ch, k);
                    } else if self.pedals.as_mut().unwrap().release(ch, k) {
                        self.silence_chord(vel);
                        self.play_chord(p, len);
                    }
                    return;
                }
                if self.key == k as f32 && matches!(id, 88 | 110) {
                    self.gate_to = 0.;
                }
                if let Some(pads) = &mut self.pads {
                    pads.note_off(ch, 36 + k.wrapping_sub(36) % 8, -1);
                }
                for j in 0..self.voices.len() {
                    let v = &mut self.voices[j];
                    if v.input == ch && v.source == k {
                        if !v.active {
                            v.releasing = true;
                            v.release = 0.;
                        } else if self.hold[idx] {
                            v.event.length = v.age;
                        } else {
                            self.off(j);
                        }
                    }
                }
            }
            0xb0 if k == 120 || k == 123 => {
                self.stop(true);
                self.auto = false;
                self.running = false;
            }

            0xb0 if k == 4 && id == 149 => {
                if vel >= 64 && self.pedal[idx] == 255 {
                    self.process_midi([0x90 | ch, p.note, vel], p, len);
                    self.pedal[idx] = p.note;
                } else if vel < 64 && self.pedal[idx] != 255 {
                    self.process_midi([0x80 | ch, self.pedal[idx], 0], p, len);
                    self.pedal[idx] = 255;
                }
            }
            0xb0 if k == 64 => {
                self.hold[idx] = vel >= 64;
                if id == 149 && vel < 64 && self.pedals.as_mut().unwrap().lift(ch) {
                    self.silence_chord(0);
                    self.play_chord(p, len);
                }
            }
            0xb0 if k == 11 => self.expression[idx] = vel as f32 / 127.,
            0xe0 => {
                self.bends[idx] =
                    ((k as f32 + 128. * vel as f32) - 8192.) * self.bend_span as f32 / 16384.;
                if matches!(id, 70 | 73 | 146) {
                    for v in &self.voices {
                        if v.active && !v.releasing && v.input == ch {
                            self.outbound.push(pitch(
                                v.channel,
                                v.event.key - key(v.event) as f32 + self.bends[idx],
                                self.bend_span,
                            ));
                        }
                    }
                } else if notes(id) {
                    self.outbound.push(msg);
                }
            }
            0xd0 => {
                self.pressure[idx] = 0.5 + k as f32 / 127.;
                if notes(id) {
                    self.outbound.push(msg);
                }
            }
            0xb0 | 0xa0 if notes(id) => self.outbound.push(msg),
            _ => {}
        }
    }
    fn schedule(&mut self, p: &Patch, clip_len: usize) {
        let id = self.id;
        if let Some(m) = &mut self.pedals {
            if let Some(hit) = m.next(self.elapsed, self.pos, self.rate, self.bar, p) {
                self.silence_chord(0);
                self.trigger(
                    p,
                    clip_len,
                    Event {
                        start: 0,
                        length: usize::MAX,
                        key: hit.key as f32,
                        velocity: hit.vel as f32 / 127.,
                        voice: 0,
                    },
                    hit.ch,
                    hit.key,
                    0,
                );
            }
        }
        if !self.auto || !self.running {
            return;
        }
        if let Some(m) = &mut self.learn
            && m.active
        {
            if let Some(hit) = m.tick(self.elapsed, self.rate, self.bar, p) {
                for (j, &k) in hit.chord.keys[..hit.chord.count].iter().enumerate() {
                    self.trigger(
                        p,
                        clip_len,
                        Event {
                            start: 0,
                            length: hit.duration,
                            key: k as f32,
                            velocity: hit.velocity as f32 / 127.,
                            voice: j,
                        },
                        0,
                        255,
                        0,
                    );
                }
            }
            return;
        }
        if let Some(acid) = &mut self.acid {
            for msg in acid
                .tick(self.bar, self.pos, self.cycle, self.rate)
                .into_iter()
                .flatten()
            {
                match msg {
                    Midi::On(k, v) => self.trigger(
                        p,
                        clip_len,
                        Event {
                            start: 0,
                            length: usize::MAX,
                            key: k as f32,
                            velocity: v as f32 / 127.,
                            voice: 0,
                        },
                        0,
                        255,
                        0,
                    ),
                    Midi::Off(k) => {
                        for i in 0..self.voices.len() {
                            if key(self.voices[i].event) == k {
                                self.off(i);
                            }
                        }
                    }
                }
            }
            return;
        }
        // Send one system realtime byte at 24 PPQN independently of the note rings.
        if id == 147 && self.pos * 96 % self.bar < 96 {
            self.outbound.push([0xf8, 0, 0]);
        }
        if let Some(clock) = &mut self.clock {
            let events = clock.tick();
            if clock.custom {
                for (voice, event) in events.into_iter().enumerate() {
                    if let Some((key, vel, length)) = event {
                        self.trigger(
                            p,
                            clip_len,
                            Event {
                                start: 0,
                                length,
                                key: key as f32,
                                velocity: vel as f32 / 127.,
                                voice,
                            },
                            0,
                            255,
                            0,
                        );
                    }
                }
                return;
            }
        }
        if sampler(id) {
            let [a, _, c, d] = p.knobs;
            let hits = match id {
                25 | 81 | 110 => 1,
                24 | 47 => 4,
                _ => 8,
            };
            let j = self.pos * hits / self.bar;
            if self.pos != (j * self.bar).div_ceil(hits) {
                return;
            }
            let mut length = self.bar / hits;
            let mut pitch = p.note as f32;
            let mut velocity = 0.94;
            match id {
                8 => {
                    length = (length as f32 * (0.1 + 0.9 * c)) as usize;
                }
                138 => {
                    velocity = (0.15 + 0.85 * d) * (1. - 0.11 * (j % 3) as f32);
                }
                24 | 47 | 83 => {
                    velocity = (1. + 126. * a * (1. - 0.13 * (j % 3) as f32)) / 127.;
                    if id != 83 {
                        pitch += 3. * j as f32;
                    }
                }
                25 | 81 | 110 => {
                    if self.cycle != 0 {
                        return;
                    }
                    length = usize::MAX;
                }
                _ => {}
            }
            self.trigger(
                p,
                clip_len,
                Event {
                    key: pitch,
                    velocity,
                    start: 0,
                    length,
                    voice: j,
                },
                0,
                255,
                0,
            );
            return;
        }
        while self.next < self.score.len() && self.score[self.next].start <= self.pos {
            let mut e = self.score[self.next];
            self.next += 1;
            if let Some(m) = &mut self.orbit
                && (1..=4).contains(&m.mode)
            {
                let Some(k) = m.next(p) else { continue };
                e.key = k as f32;
            }
            if let Some(k) = self.keyboard {
                e.key = (e.key + k as f32 - p.note as f32).clamp(0., 127.);
            }
            if let Some(map) = &self.tuning {
                e.key = map[key(e) as usize];
                if e.key < 0. {
                    continue;
                }
            }
            let channel = if id == 97 {
                9
            } else if matches!(id, 73 | 146) {
                (e.voice + 1) as u8
            } else {
                0
            };
            self.trigger(p, clip_len, e, channel, 255, 0);
        }
    }
    fn voices(&mut self, p: &Patch, clip: &[Stereo]) -> Stereo {
        let mut y = [0.; 2];
        let id = self.id;
        let sr = self.rate;
        for j in 0..self.voices.len() {
            if self.voices[j].releasing && self.voices[j].release <= 0. {
                continue;
            }
            if self.voices[j].pending > 0 {
                self.voices[j].pending -= 1;
                continue;
            }
            let event = self.voices[j].event;
            let channel = self.voices[j].channel;
            let idx = self.voices[j].input as usize;
            if !self.voices[j].active {
                if notes(id)
                    && !(id == 92 && self.voices[j].source != 255)
                    && !(id == 3 && self.voices[j].source == 255)
                {
                    for prev in 0..j {
                        let old = &self.voices[prev];
                        if old.channel == channel && key(old.event) == key(event) {
                            self.off(prev);
                        }
                    }
                    if matches!(id, 70 | 73 | 146) {
                        if self.configure_receiver && self.configured & (1 << channel) == 0 {
                            let cents = 50 * (self.bend_span % 2);
                            for (cc, value) in [
                                (101, 0),
                                (100, 0),
                                (6, self.bend_span / 2),
                                (38, cents),
                                (101, 127),
                                (100, 127),
                            ] {
                                self.outbound.push([0xb0 | channel, cc, value]);
                            }
                            self.configured |= 1 << channel;
                        }
                        self.outbound.push(pitch(
                            channel,
                            event.key - key(event) as f32 + self.bends[idx],
                            self.bend_span,
                        ));
                    }
                    self.outbound.push([
                        0x90 | channel,
                        key(event),
                        (event.velocity * 127.).round().clamp(1., 127.) as u8,
                    ]);
                }
                self.voices[j].active = true;
            }
            if self.voices[j].age >= event.length && !self.hold[idx] {
                self.off(j);
            }
            let v = &mut self.voices[j];
            if v.releasing {
                let duration = match id {
                    25 => 0.005 + p.knobs[3],
                    48 | 81 => 0.115,
                    110 => 0.040,
                    _ => 0.004,
                };
                v.release = (v.release - 1. / (sr * duration)).max(0.);
            }
            let bend = self.bends[idx];
            if matches!(id, 73 | 146) && !v.releasing && v.age % 128 == 0 {
                if let M::Mpe(m) = &p.model {
                    let u = (v.age as f32 / event.length.min(self.bar).max(1) as f32).min(1.);
                    let (pressure, slide, curve) = m.sample_expression(event.voice, u);
                    let amount = if id == 73 { 2. } else { 0.5 + 6. * p.knobs[2] };
                    self.outbound.push(pitch(
                        channel,
                        event.key - key(event) as f32 + amount * curve + bend,
                        self.bend_span,
                    ));
                    self.outbound
                        .push([0xb0 | channel, 74, (127. * slide) as u8]);
                    self.outbound
                        .push([0xd0 | channel, (127. * pressure) as u8, 0]);
                }
            }
            let out = if id == 110 {
                let time = (v.age % (sr as usize * 100)) as f32 / sr;
                let attack = (v.age as f32 / (sr * 0.005)).min(1.);
                self.probe
                    .as_ref()
                    .unwrap()
                    .prism(&mut v.partials, p, sr, time, event.key + bend)
                    .map(|x| x * attack * event.velocity * self.pressure[idx])
            } else if sampler(id) {
                v.sample(id, p, clip, sr, bend)
            } else {
                tone(id, p, v, sr, bend, self.pressure[idx], self.bar)
            };
            for ch in 0..2 {
                y[ch] += out[ch] * v.release * self.expression[idx];
            }
            v.age += 1;
        }
        self.voices.retain(|v| v.release > 0.);
        y
    }
    fn detect(&mut self, p: &Patch, x: Stereo) {
        let Some(probe) = &mut self.probe else { return };
        if !probe.push(x) {
            return;
        }
        let M::OvertoneRake(m) = &p.model else {
            self.meter = probe.frame(self.rate, None);
            return;
        };
        let t = self.pos as f32 / self.bar as f32;
        self.meter = probe.frame(self.rate, Some((m, t)));
        let [threshold, poly, gate, transpose] = p.knobs;
        let floor = (peak(&probe.mag) * (0.035 + threshold * 0.65)).max(0.35 + threshold * 1.7);
        let mut found = [0.; 6];
        let mut count = 0;
        let mut events = [None; 6];
        for &(f, amp) in &probe.peaks {
            if f > 2400. || amp < floor {
                continue;
            }
            if found[..count].iter().any(|&g| {
                let n: f32 = f / g;
                n >= 1. && n <= m.harmonic_count as f32 && (n - n.round()).abs() < 0.036
            }) {
                continue;
            }
            let key = (69. + 12. * (f / 440.).log2() + (transpose - 0.5) * 24. + p.note as f32
                - 60.)
                .round()
                .clamp(0., 127.);
            let length = ((probe.input.len() / 2) as f32 * (1. + gate * 1.8)) as usize;
            events[count] = Some(Event {
                key,
                velocity: (amp / 220.).sqrt().clamp(0.22, 1.),
                length,
                start: 0,
                voice: count,
            });
            found[count] = f;
            count += 1;
            if count >= 1 + (poly * 5.).round() as usize {
                break;
            }
        }
        for e in events.into_iter().flatten() {
            if let Some(v) = self
                .voices
                .iter_mut()
                .find(|v| v.event.key == e.key && !v.releasing && v.source == 255)
            {
                v.event.length = v.age + e.length;
                v.event.velocity = mix(v.event.velocity, e.velocity, 0.4);
            } else {
                self.trigger(p, 0, e, 0, 255, 0);
            }
        }
    }
    fn macro_bus(&mut self, p: &Patch, x: Stereo) -> Stereo {
        let M::MacroRanges(m) = &p.model else {
            return x;
        };
        let [cut, drive, width, delay, wet] = m.evaluated_outputs();
        let time = self.elapsed as f32 / self.rate;
        let mut y = x;
        for j in 0..2 {
            let offset = self.rate * (0.009 + 0.002 * (TAU * 0.54 * time + PI * j as f32).sin());
            let body = x[j]
                + self.returns.get(offset, 1 - j) * width * 0.32
                + self.returns.get(self.rate * (0.09 + 0.28 * delay), 1 - j) * delay * 0.42;
            self.lp[j] += (body - self.lp[j]) * (0.07 + 0.84 * cut);
            y[j] = mix(
                x[j],
                (self.lp[j] * (1. + 2. * drive)).tanh(),
                0.25 + 0.75 * wet,
            );
        }
        self.returns.push(y);
        y
    }
    fn grain_bus(&mut self, p: &Patch, x: Stereo, clip: &[Stereo]) -> Stereo {
        let M::Grains(m) = &p.model else { return x };
        let [a, b, c, d] = p.knobs;
        let fx = self.id == 141;
        let n = (self.rate * m.size_ms() * 0.001).round().max(1.) as usize;
        let feedback = if fx {
            let period = self.rate / hz(p.note as f32) * ratio((d - 0.5) * 24.);
            let mut feed = x;
            for j in 0..2 {
                self.lp[j] += (self.returns.get(n as f32 * 0.5, j) - self.lp[j]) * (1. - 0.97 * c);
                feed[j] += (b * (0.7 * self.lp[j] + 0.28 * self.returns.get(period, j))).tanh();
            }
            self.raw.push(feed);
            feed
        } else {
            [0.; 2]
        };
        self.grain_clock -= 1.;
        if self.grain_clock <= 0. {
            self.grain_clock += self.rate / m.rate_hz().max(1.);
            let (l, h) = m.lens_time_range();
            let scatter = if m.active() {
                0.
            } else if m.mode() == 1 {
                0.08
            } else {
                0.87
            };
            let t = (l + h) * 0.25 + (random(&mut self.seed) - 0.5) * (h - l) * 0.5 * scatter;
            let jitter = if fx {
                0.
            } else {
                (random(&mut self.seed) - 0.5) * c * 0.12
            };
            let pitch = (random(&mut self.seed) - 0.5) * 1.72 * m.spread_semitones();
            let speed = ratio(
                self.key - 60.
                    + 24. * (a - 0.5)
                    + pitch
                    + if fx {
                        0.
                    } else {
                        b * 6. * (self.serial as f32 * 0.44).sin()
                    },
            );
            let start = if fx {
                // Reserve interpolation lookahead for high-speed grains.
                self.raw.at as f64
                    - (t as f64 * 1.6 * self.rate as f64
                        + 2.
                        + (n as f64 * (speed as f64 - 1.).max(0.)))
                    .max(2.)
            } else {
                (t + jitter) as f64 * clip.len() as f64
            };
            let gain = (0.38 + 0.62 * random(&mut self.seed))
                / (m.rate_hz() * n as f32 / self.rate).max(1.).sqrt();
            let pan = (random(&mut self.seed) - 0.5) * if fx { 0.64 } else { 1.5 * c };
            if self.grains.len() < 40 {
                self.grains.push(Grain {
                    start,
                    age: 0,
                    len: n,
                    speed,
                    level: [gain * (1. - pan).sqrt(), gain * (1. + pan).sqrt()],
                    power: if fx { 2. } else { 0.4 + 4. * d },
                });
            }
            self.serial = self.serial.wrapping_add(1);
        }
        let source = if fx { &self.raw.frames[..] } else { clip };
        let mut y = [0.; 2];
        for g in &mut self.grains {
            let pos = g.start + g.age as f64 * g.speed as f64;
            let env = window(g.age, g.len).max(0.).powf(g.power);
            for j in 0..2 {
                y[j] += g.level[j] * env * read(source, pos, j);
            }
            g.age += 1;
        }
        self.grains.retain(|g| g.age < g.len);
        if fx {
            for j in 0..2 {
                y[j] = (0.46 * feedback[j] + 0.9 * y[j]).tanh();
            }
            self.returns.push(y);
        } else {
            for v in &mut y {
                *v *= self.gate;
            }
        }
        y
    }
    fn effect(&mut self, p: &Patch, x: Stereo) -> Stereo {
        let [a, b, c, d] = p.knobs;
        let sr = self.rate;
        let u = self.pos as f32 / self.bar as f32;
        let mut y = [0.; 2];
        self.raw.push(x);
        match &p.model {
            M::CurveBrush(m) => {
                self.phase = (self.phase + (0.5 + 3. * b) / sr).fract();
                let phase = m.sample(self.phase);
                for j in 0..2 {
                    let pixel = x[j] * (1. + a * 9.) * (0.1 + phase);
                    let color = mix(pixel.sin(), (3. * pixel).sin(), c);
                    y[j] = ((0.6 + 3.2 * d) * color).tanh() * 0.53;
                }
            }
            M::Orbit(m) => {
                let amp = x[0].abs().max(x[1].abs());
                self.env = amp.max(
                    self.env + (amp - self.env) * (2800. / (sr * m.return_ms.max(15.))).min(1.),
                );
                let db = 20. * self.env.max(0.0001).log10();
                let progress = if m.mode == 0 {
                    ((db - m.start_db) / (m.end_db - m.start_db).max(3.)).clamp(0., 1.)
                } else {
                    1. - (2. * u - 1.).abs()
                };
                self.drift += (progress - self.drift) * (220. / sr);
                let (lat, depth) = m.eval_path(self.drift);
                let distance = ((a * lat).powi(2) + (b * depth).powi(2)).sqrt();
                for j in 0..2 {
                    let pan = lat * a * if j == 0 { -1. } else { 1. };
                    let delay = (distance * c * 0.01333 + (1. - pan) * 0.00032) * sr;
                    let signal = self.raw.get(1. + delay, j);
                    self.lp[j] += (signal - self.lp[j]) / (1. + distance * d * 15.);
                    y[j] = self.lp[j] * (1. + pan).sqrt() / (1. + 1.8 * distance);
                }
            }
            M::FxSequence(m) => {
                let size = self.bar / [4, 8, 12, 16, 24, 32][m.grid_index];
                let step = (self.pos / size) % m.length;
                let lane = |k| m.effective_mix_at(k, step);
                let j = self.pos % size;
                let fraction = j as f32 / size as f32;
                let repeats = 1 + (a * 7.).round() as usize;
                self.phase = (self.phase + (34. + 1800. * b) / sr).fract();
                for ch in 0..2 {
                    let delay = self.returns.get(size as f32, ch);
                    let roll = self.raw.get(1. + (j - j % (size / repeats)) as f32, ch);
                    let mut v = x[ch] + 0.47 * delay * lane(0);
                    v *= 1. - lane(1) * fraction * c;
                    v = mix(v, roll, lane(2) * a);
                    let bits = 2f32.powf(3. + 8. * (1. - c));
                    self.lp[ch] = mix(self.lp[ch], (v * bits).round() / bits, 1. - 0.78 * b);
                    v = mix(v, self.lp[ch] * (self.phase * TAU).sin(), lane(3));
                    y[ch] = mix(x[ch], v, d);
                }
            }
            M::Variations(m) => {
                let mut params = m.selected_node().params;
                if m.mode == 1 {
                    if let Some(reference) = m.compare_ref_id.and_then(|id| m.node_by_id(id)) {
                        for (j, v) in params.iter_mut().enumerate() {
                            *v = mix(*v, reference.params[j], m.change);
                        }
                    }
                }
                let delay = 1. + (b + 0.4 * params[1]) * sr * 0.37;
                for j in 0..2 {
                    let echo = self.returns.get(delay, j);
                    let input = x[j] + echo * c * (0.35 + params[2] * 0.58);
                    let shaped = (input * (1. + a * (3. + 12. * params[0]))).sin();
                    self.lp[j] +=
                        (shaped - self.lp[j]) * (0.04 + 0.91 * d * (0.4 + 0.6 * params[3]));
                    y[j] = 0.58 * self.lp[j];
                }
            }
            M::Taps(m) => {
                let bpm = 60. + 120. * a;
                let fraction = [0.125, 1. / 6., 0.25, 1. / 3., 0.5, 0.75, 1., 1.5, 2.]
                    [(m.time_norm * 8.).round() as usize];
                let span = if m.mode == 0 {
                    60. / bpm * fraction
                } else {
                    0.04 + 0.76 * m.time_norm
                };
                let mut norm = [0f32; 2];
                for (i, tap) in m.taps().iter().take(self.state.len()).enumerate() {
                    let ch = tap.channel.min(1) as usize;
                    let delay = (sr * span * m.effective_tap_time(tap) * 4.).max(1.);
                    let tone = m.tap_brightness(tap.time_norm);
                    let history = self.raw.get(delay + 1., ch)
                        + self.returns.get(delay, if c < 0.5 { ch } else { 1 - ch })
                            * if c < 0.5 { 0.29 } else { 0.41 };
                    self.state[i][ch] += (history - self.state[i][ch]) * tone;
                    y[ch] += tap.level * self.state[i][ch];
                    norm[ch] += tap.level;
                }
                for ch in 0..2 {
                    y[ch] /= norm[ch].max(1.);
                }
                self.returns.push(y);
                return [x[0] * 0.65 + d * y[0] * 1.6, x[1] * 0.65 + d * y[1] * 1.6];
            }
            M::Warp(m) => {
                let mut dest = m.warped_steps;
                if m.bypass_pin {
                    dest[m.selected_marker] = m.source_steps[m.selected_marker];
                }
                let step = m.step_ms() * sr / 1000.;
                self.phase = (self.phase
                    + ratio(p.note as f32 - 60. + 24. * (a - 0.5)) / step.max(1.))
                .rem_euclid(8.);
                let j = dest
                    .partition_point(|&v| v < self.phase)
                    .saturating_sub(1)
                    .min(7);
                let phase =
                    ((self.phase - dest[j]) / (dest[j + 1] - dest[j]).max(0.001)).clamp(0., 1.);
                let speed = if j % 2 == 0 { 1. + b } else { 1. - b * 0.8 };
                let offset = phase * speed;
                let gain =
                    (phase.min(1. - phase) * if m.mode_idx == 0 { 100. } else { 8. }).min(1.);
                let width = (m.source_steps[j + 1] - m.source_steps[j]).max(0.001);
                let lookback = 1.
                    + step
                        * (phase
                            + width * speed
                            + 0.55
                            + d * self.jumps[j]
                            + (m.source_steps[j] - dest[j]).abs());
                for ch in 0..2 {
                    let f = self.raw.get(lookback - offset * step * width, ch);
                    let r = self.raw.get(lookback - (1. - offset) * step * width, ch);
                    y[ch] = mix(f, r, c) * gain;
                }
            }
            _ => return x,
        }
        self.returns.push(y);
        y
    }
    pub fn tick(&mut self, p: &Patch, input: [f32; 2], clip: &[[f32; 2]]) -> [f32; 2] {
        let input = input.map(|x| if x.is_finite() { x.clamp(-8., 8.) } else { 0. });
        while let Some(m) = self.incoming.pop() {
            self.process_midi(m, p, clip.len());
        }
        if let Some(analyzer) = &mut self.analyzer {
            analyzer.tick(input, self.elapsed);
        }
        if self.prism_dirty {
            self.freeze(p, clip);
        }
        // Keep the mask-driven audition signal, but send the tracked notes
        // only once, with their independent bend and expression events.
        if let Some(d) = &mut self.detector {
            d.tick(input)
        }
        if self.probe.is_some() && self.id != 110 {
            self.detect(p, input);
        }
        if let Some(acid) = &mut self.acid {
            acid.listen(input, self.rate);
        }
        self.schedule(p, clip.len());
        self.gate += (self.gate_to - self.gate) * (120. / self.rate);
        let y = if let Some(r) = &mut self.repeat {
            r.tick(input, p, self.pos, self.bar, self.cycle, self.running)
        } else if self.id == 141 {
            let grains = self.grain_bus(p, input, clip);
            self.resonator.as_mut().unwrap().tick(grains)
        } else if let Some(fx) = &mut self.uppercut {
            fx.tick(input, p, self.pos, self.bar, self.running)
        } else if let Some(s) = &mut self.spectral {
            let out = s.tick(self.id, p, self.rate, input, &mut self.meter);
            if self.id == 112 {
                self.raw.push(out);
                self.phase = (self.phase + 1.43 / self.rate).fract();
                std::array::from_fn(|ch| {
                    self.raw.get(
                        1. + p.knobs[2]
                            * self.rate
                            * 0.00225
                            * (1. + (TAU * self.phase + ch as f32 * 0.25).sin()),
                        ch,
                    )
                })
            } else {
                out
            }
        } else if let Some(pads) = &mut self.pads {
            if self.auto {
                let j = self.pos * 8 / self.bar;
                let step = self.bar / 8;
                let choke = p.knobs[2];
                if self.pos % step == ((1. - 0.96 * choke) * step as f32).max(1.) as usize - 1 {
                    pads.note_off(0, 36 + j as u8, -1);
                }
            }
            pads.next_frame(1.)
        } else if self.id == 88 {
            self.grain_bus(p, input, clip)
        } else if notes(self.id) || self.id == 48 || sampler(self.id) {
            let out = self.voices(p, clip);
            if matches!(self.id, 43 | 48) {
                self.macro_bus(p, out)
            } else {
                out
            }
        } else {
            self.effect(p, input)
        };
        self.elapsed = self.elapsed.wrapping_add(1);
        if self.running {
            self.pos += 1;
            if self.pos >= self.bar {
                self.cycle = self.cycle.wrapping_add(1);
                self.pos = 0;
                self.rebuild(p);
            }
        }
        y.map(|v| if v.is_finite() { v.clamp(-4., 4.) } else { 0. })
    }
}

#[cfg(test)]
mod midi_tests {
    use super::*;
    fn remap() -> Patch {
        Patch {
            knobs: [0.5; 4],
            note: 48,
            model: ac::ControlKind::Remap.initial(),
            wave: vec![],
        }
    }
    #[test]
    fn midi_transposer_note_stack_and_arp() {
        let p = remap();
        let clip = Arc::new(vec![[0.; 2]; 2]);
        let mut live = Live::new(149, 12680., &p, &clip, 120.);
        for (cc, v) in [
            (25, 127),
            (18, 2),
            (19, 0),
            (20, 66),
            (80, 68),
            (81, 71),
            (82, 68),
        ] {
            live.midi([0xb0, cc, v]);
        }
        let mut h = 0xcbf29ce484222325u64;
        let mut count = 0;
        for i in 0u32..1300 {
            match i {
                0 => live.midi([0x90, 60, 90]),
                100 => live.midi([0x91, 65, 82]),
                200 => live.midi([0x81, 65, 36]),
                300 => live.midi([0x80, 60, 54]),
                400 => {
                    live.midi([0xb0, 22, 1]);
                    live.midi([0xb0, 24, 127]);
                    live.midi([0x90, 60, 74]);
                }
                1240 => live.midi([0x80, 60, 22]),
                _ => {}
            }
            live.tick(&p, [0.; 2], &clip);
            while let Some(msg) = live.pop_midi() {
                count += 1;
                for b in i.to_le_bytes().into_iter().chain(msg) {
                    h = (h ^ b as u64).wrapping_mul(1099511628211);
                }
            }
        }
        assert_eq!(count, 32);
        assert_eq!(h, 0x6def12771d527064);
    }
    #[test]
    fn kit_maps_filter_channels_and_latch_release_destinations() {
        let mut p = remap();
        p.knobs[0] = 0.;
        p.knobs[1] = 1. / 9.;
        let clip = Arc::new(vec![[0.; 2]; 2]);
        let mut live = Live::new(92, 48000., &p, &clip, 120.);
        live.midi([0xb0, 16, 2]);
        live.midi([0x91, 48, 85]);
        live.midi([0x90, 48, 82]);
        live.tick(&p, [0.; 2], &clip);
        assert_eq!(live.pop_midi(), Some([0x91, 69, 85]));
        assert_eq!(live.pop_midi(), Some([0x90, 48, 82]));
        p.knobs[1] = 0.;
        live.update(&p, 120.);
        live.midi([0x81, 48, 39]);
        live.midi([0xb0, 64, 127]);
        live.midi([0x80, 48, 12]);
        live.tick(&p, [0.; 2], &clip);
        for m in [[0x81, 69, 39], [0xb0, 64, 127], [0x80, 48, 12]] {
            assert_eq!(live.pop_midi(), Some(m));
        }
        assert_eq!(live.pop_midi(), None);
    }
}
#[cfg(test)]
mod tests_analyzers_and_tuning {
    use super::*;
    #[test]
    fn anti_phase_spectrum_is_calibrated() {
        let mut analyzer = Spectrum::new(48000., fft);
        for i in 0..48000 {
            let sample = (TAU * 1000. * i as f32 / 48000.).sin() * 0.5;
            analyzer.tick([sample, -sample], i);
        }
        let (peak, level) = analyzer
            .levels()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let f = 15. * 2000f32.powf((peak as f32 + 0.5) / 320.);
        assert!((f - 1000.).abs() < 24. && (level - 0.5).abs() < 0.012);
    }
    #[test]
    fn custom_tuning_maps_and_mutes_keys() {
        let clip = Arc::new(vec![[0.; 2]; 2]);
        for id in [70, 73, 146] {
            let model = if id == 70 {
                ac::ControlKind::Remap.initial()
            } else {
                ac::ControlKind::Mpe.initial()
            };
            let p = Patch {
                model,
                note: 60,
                knobs: [0.5; 4],
                wave: vec![],
            };
            let mut live = Live::new(id, 48000., &p, &clip, 120.);
            let mut table = [0.; 128];
            table[52] = 440. * ratio(0.25);
            live.set_tuning(&table);
            live.midi([0x90, 53, 120]);
            live.tick(&p, [0.; 2], &clip);
            assert!(live.pop_midi().is_none());
            live.midi([0x90, 52, 120]);
            live.tick(&p, [0.; 2], &clip);
            assert_eq!(live.pop_midi(), Some(pitch(1, 0.25, 4)));
            assert_eq!(live.pop_midi().unwrap()[1], 69);
            while live.pop_midi().is_some() {}
            live.midi([0x80, 52, 0]);
            live.tick(&p, [0.; 2], &clip);
            assert_eq!(live.pop_midi(), Some([0x81, 69, 0]));
        }
    }
}

#[cfg(test)]
mod tests_routing {
    use super::*;
    #[test]
    fn everytone_bipolar_bend_matches_reference() {
        let mut hash = 0xcbf29ce484222325u64;
        for span in 1..=127 {
            for i in -256..=256 {
                let [_, lsb, msb] = pitch(1, i as f32 / 32., span);
                for b in [lsb, msb] {
                    hash = (hash ^ b as u64).wrapping_mul(1099511628211);
                }
            }
        }
        assert_eq!(hash, 0x708cb14ed255ad04);
    }
    #[test]
    fn upper_zone_exclusions_and_rpn() {
        let p = Patch {
            note: 60,
            model: ac::ControlKind::Mpe.initial(),
            knobs: [0.5; 4],
            wave: vec![],
        };
        let clip = Arc::new(vec![[0.; 2]; 2]);
        let mut live = Live::new(146, 48000., &p, &clip, 120.);
        for (cc, val) in [(16, 25), (17, 1), (18, 1), (19, 0), (20, 127)] {
            live.midi([0xb0, cc, val]);
        }
        live.midi([0x90, 48, 120]);
        live.tick(&p, [0.; 2], &clip);
        for (cc, val) in [
            (101, 0),
            (100, 0),
            (6, 12),
            (38, 50),
            (101, 127),
            (100, 127),
        ] {
            assert_eq!(live.pop_midi(), Some([0xb1, cc, val]));
        }
        assert_eq!(live.pop_midi().unwrap()[0], 0xe1);
        while live.pop_midi().is_some() {}
        for ch in 2..=15 {
            live.midi([0xb0, 18, ch]);
            live.midi([0xb0, 19, 0]);
        }
        live.midi([0x90, 50, 110]);
        live.tick(&p, [0.; 2], &clip);
        assert!(live.pop_midi().is_none());
    }
    #[test]
    fn pedal_sustain_restores_earlier_held_key() {
        let p = Patch {
            note: 48,
            model: ac::ControlKind::Remap.initial(),
            knobs: [0.5; 4],
            wave: vec![],
        };
        let clip = Arc::new(vec![[0.; 2]; 2]);
        let mut live = Live::new(149, 48000., &p, &clip, 120.);
        live.midi([0xb0, 25, 127]);
        live.midi([0x90, 52, 123]);
        live.tick(&p, [0.; 2], &clip);
        assert_eq!(live.pop_midi(), Some([0x90, 52, 123]));
        live.midi([0xb0, 64, 127]);
        live.midi([0xb0, 4, 82]);
        live.tick(&p, [0.; 2], &clip);
        assert_eq!(live.pop_midi(), Some([0x80, 52, 82]));
        assert_eq!(live.pop_midi(), Some([0x90, 48, 82]));
        live.midi([0xb0, 4, 0]);
        live.tick(&p, [0.; 2], &clip);
        assert!(live.pop_midi().is_none());
        live.midi([0xb0, 64, 0]);
        live.tick(&p, [0.; 2], &clip);
        assert_eq!(live.pop_midi(), Some([0x80, 48, 0]));
        assert_eq!(live.pop_midi(), Some([0x90, 52, 123]));
    }
}
