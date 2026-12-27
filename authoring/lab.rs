//! Native two-second lab instruments. All sample indices, including event timing,
//! are in the host clip's sample clock. Each render starts from a clean state.
use crate::common::{LEN, Patch, RATE, Take};
use gedk::audio_controls::{self as ac, ControlModel as M};
use std::f32::consts::{PI, TAU};
const SR: f32 = RATE as f32;
const N: usize = 1024;
const HOP: usize = N / 2;
const DF: f32 = SR / N as f32;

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
fn envelope(i: usize, n: usize, attack: usize, release: usize) -> f32 {
    (i as f32 / attack.max(1) as f32)
        .min((n - i - 1) as f32 / release.max(1) as f32)
        .min(1.)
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
fn frame(input: &[f32], center: usize, n: usize) -> Vec<(f32, f32)> {
    let mut x: Vec<_> = (0..n)
        .map(|i| {
            let j = (center + i).wrapping_sub(n / 2);
            (input.get(j).copied().unwrap_or(0.) * window(i, n), 0.)
        })
        .collect();
    fft(&mut x, false);
    x
}
fn magnitudes(x: &[(f32, f32)]) -> Vec<f32> {
    x[..=x.len() / 2]
        .iter()
        .map(|&(a, b)| (a * a + b * b).sqrt())
        .collect()
}
fn log_spectrum(x: &[f32]) -> Vec<f32> {
    let mut bins = vec![0f32; 192];
    let limit = peak(x).max(0.0001);
    for (i, bin) in bins.iter_mut().enumerate() {
        let f = 20. * 1000f32.powf(i as f32 / 191.);
        let k = f / DF;
        if k < HOP as f32 {
            let hi = ((k * 1.025).ceil() as usize).min(HOP);
            let lo = ((k * 0.975).floor() as usize).min(hi);
            *bin = (1. + (peak(&x[lo..=hi]) / limit).max(0.0001).log10() / 3.).clamp(0., 1.);
        }
    }
    bins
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

/// Feed actual clip content to the host editors. No audio-device access here.
pub fn load_signal(model: &mut M, input: &[f32]) {
    if input.len() < N {
        return;
    }
    let peaks = || input.chunks(160).map(peak).collect::<Vec<_>>();
    match model {
        M::LoopSeam(m) => {
            m.set_samples(input.to_vec(), input.len() as f32 * 1000. / SR);
            m.sample_rate = SR;
        }
        M::Slices(m) => m.set_recording(peaks()),
        M::VelocityZones(m) => m.clear_notes(),
        M::Grains(m) => m.set_waveform(&peaks()),
        M::Orbit(m) => m.set_input_signal(peaks()),
        M::Warp(m) => m.set_waveform(peaks()),
        M::OvertoneRake(m) => {
            m.set_duration_secs(input.len() as f32 / SR);
            const COLS: usize = 64;
            const ROWS: usize = 48;
            let mut spec = vec![0.; COLS * ROWS];
            let mut track = vec![m.root_hz; COLS];
            for i in 0..COLS {
                let mag = magnitudes(&frame(input, (2 * i + 1) * input.len() / (2 * COLS), N));
                let k = (2..27).max_by(|&a, &b| mag[a].total_cmp(&mag[b])).unwrap();
                if mag[k] > 0.05 {
                    track[i] = k as f32 * DF;
                }
                for j in 0..ROWS {
                    let v = peak(&mag[j * 2..j * 2 + 2]);
                    spec[(ROWS - 1 - j) * COLS + i] = (v * 0.7).ln_1p() / 4.;
                }
            }
            m.set_spectrogram(COLS, ROWS, 96. * DF, spec);
            m.set_fundamental_track(track);
        }
        M::GroupEq(_) | M::SketchEq(_) | M::SpectralLimits(_) | M::StemEq(_) => {
            let stems = matches!(model, M::StemEq(_));
            let mut summed = vec![0f32; HOP + 1];
            let mut bands = [[0f32; HOP + 1]; 4];
            let mut levels = [[0f32; 58]; 4];
            let mut prev = vec![0f32; HOP + 1];
            for t in 0..58 {
                let amps = magnitudes(&frame(input, (2 * t + 1) * input.len() / 116, N));
                for (k, &a) in amps.iter().enumerate() {
                    summed[k] += a;
                    if stems {
                        let w = stem_weights(
                            k as f32 * DF,
                            (1. - prev[k] / (a + 0.0001)).clamp(0., 1.),
                        );
                        for j in 0..4 {
                            bands[j][k] += w[j] * a;
                            levels[j][t] += (w[j] * a).powi(2);
                        }
                    }
                }
                prev = amps;
            }
            match model {
                M::GroupEq(m) => m.set_spectrum(&log_spectrum(&summed)),
                M::SketchEq(m) => m.set_spectrum(&log_spectrum(&summed)),
                M::SpectralLimits(m) => m.set_spectrum(&log_spectrum(&summed)),
                M::StemEq(m) => {
                    for j in 0..4 {
                        let top = peak(&levels[j]).max(0.00001);
                        m.set_stem_data(
                            j,
                            levels[j].iter().map(|x| (x / top).sqrt()).collect(),
                            log_spectrum(&bands[j]),
                        );
                    }
                }
                _ => unreachable!(),
            }
        }
        _ => {}
    }
}

pub fn render(id: usize, p: &Patch, input: &[f32]) -> Take {
    assert_eq!(input.len(), LEN);
    let mut t = Take {
        samples: vec![0.; LEN],
        ..Default::default()
    };
    match id {
        3 | 43 | 60 | 65 | 70 | 73 | 74 | 84 | 92 | 97 | 120 | 139 | 144 | 146 | 147 | 148
        | 149 => perform(id, p, input, &mut t),
        8 | 24 | 25 | 47 | 81 | 83 | 88 | 89 | 138 | 141 => sample(id, p, input, &mut t),
        66 | 76 | 82 | 90 | 100 | 112 | 113 | 114 => spectral(id, p, input, &mut t),
        110 => prism(p, input, &mut t),
        48 | 53 | 75 | 98 | 115 | 125 | 126 | 150 => process(id, p, input, &mut t),
        _ => unreachable!("unknown lab device"),
    }
    let gain = (0.75 / peak(&t.samples).max(0.001)).min(1.);
    for (i, x) in t.samples.iter_mut().enumerate() {
        *x *= gain * envelope(i, LEN, 24, 96);
    }
    t
}

// Atlas uses a shared mono recording, one editable trim range per pad and
// a rotating eight-step preview. Tails are allowed to overlap following hits.
fn eight_pads(m: &ac::slices::Model, p: &Patch, input: &[f32], t: &mut Take) {
    use crate::pads::{PAD_COUNT, PadSettings, Pads, Sample};
    let [bank, tune, choke, velocity] = p.knobs;
    let mut player = Pads::new(RATE as f64);
    let source = Sample::mono(RATE as u32, input.into());
    let semitones = p.note as f32 - 60. + 24. * (tune - 0.5);
    let stride = ratio(semitones);
    let max_frames = SR * (0.04 + 0.96 * (1. - choke).powi(2));
    let release_ms = 5. + 25. * (1. - choke);
    let mut releases = [0; PAD_COUNT];
    for (step, off) in releases.iter_mut().enumerate() {
        let slot = (step + (bank * 7.).round() as usize) % PAD_COUNT;
        let (start, end) = m.slice_range(m.slots[slot]);
        let key = 36 + step as u8;
        let settings = PadSettings {
            keys: [key, key],
            root: key,
            trim: [start, end],
            gain: 1.,
            attack_ms: 1.5,
            decay_ms: 12. + 178. * (1. - choke),
            sustain: 1. - 0.8 * choke,
            release_ms,
            ..Default::default()
        };
        player.load(step, source.clone(), settings);
        let frames = ((end - start) * LEN as f32 / stride).min(max_frames);
        let fade = (release_ms * SR / 1000.).min(0.4 * frames);
        *off = step * LEN / PAD_COUNT + (frames - fade).max(1.) as usize;
    }
    let mut peak_voices = 0;
    for (i, x) in t.samples.iter_mut().enumerate() {
        for (step, &off) in releases.iter().enumerate() {
            if i == off {
                player.note_off(0, 36 + step as u8, step as i32);
            }
        }
        if i % (LEN / PAD_COUNT) == 0 {
            let step = i / (LEN / PAD_COUNT);
            let strength = (0.15 + 0.85 * velocity) * (1. - 0.11 * (step % 3) as f32);
            player.note_on(0, 36 + step as u8, strength, semitones * 100., step as i32);
            peak_voices = peak_voices.max(player.active_voices());
        }
        let [left, right] = player.next_frame(1.);
        *x = left + right;
    }
    t.info = format!("8 pads · peak {peak_voices}v");
}

fn sample(id: usize, p: &Patch, input: &[f32], t: &mut Take) {
    let [a, b, c, d] = p.knobs;
    let y = &mut t.samples;
    let root = p.note as f32 - 60.;
    match &p.model {
        M::Slices(m) if id == 138 => eight_pads(m, p, input, t),
        M::Slices(m) => {
            for j in 0..8 {
                let slot = (j + (a * 7.).round() as usize) % 8;
                let (start, end) = m.slice_range(m.slots[slot]);
                let stride = ratio(root + 24. * (b - 0.5));
                let size = ((end - start) * LEN as f32 / stride) as usize;
                let max = (LEN as f32 / 8. * (0.1 + 0.9 * c)) as usize;
                let offset = j * LEN / 8;
                let n = size.min(max).min(LEN - offset);
                let reverse = j % 2 == 1;
                for i in 0..n {
                    let pos = i as f32 * stride;
                    let main = at(input, start * LEN as f32 + pos);
                    let s = if reverse {
                        mix(main, at(input, end * LEN as f32 - pos - 1.), d)
                    } else {
                        main
                    };
                    y[offset + i] += s * envelope(i, n, 32, 120);
                }
            }
            t.info = format!("{} slices · 8 slots", m.slice_count());
        }
        M::LoopSeam(m) => {
            let start = m.start_ms * SR / 1000.;
            let len = ((m.end_ms - m.start_ms) * SR / 1000.).max(2.);
            let fade = (m.fade_ms * SR / 1000.).min(len * 0.4);
            let read = |pos: f32| {
                if m.mode_idx == 1 {
                    let u = (pos.rem_euclid(2. * len) - len).abs();
                    let edge = (len - u).min(u);
                    return at(input, start + len - u)
                        * mix(0.55, 1., (edge / fade.max(1.)).min(1.));
                }
                let x = pos.rem_euclid(len - fade);
                if x < fade {
                    mix(
                        at(input, start + len - fade + x),
                        at(input, start + x),
                        x / fade,
                    )
                } else {
                    at(input, start + x)
                }
            };
            let pitch = ratio(root + 24. * (a - 0.5));
            let mut pos = 0.;
            let mut low = 0.;
            for (i, s) in y.iter_mut().enumerate() {
                if id == 25 {
                    pos += pitch * (1. + b * 0.06 * (TAU * 2.3 * i as f32 / SR).sin());
                    *s = read(pos) * envelope(i, LEN, (SR * c * 0.75) as usize, (SR * d) as usize);
                } else {
                    pos += pitch;
                    let wave = read(pos) + 0.55 * b * read(pos * 2.) + 0.75 * c * read(pos * 0.5);
                    low += (wave - low) * (1. - 0.97 * d);
                    *s = low;
                }
            }
            t.info = format!("{:.0} ms loop", len * 1000. / SR);
        }
        M::VelocityZones(m) => {
            let hits = if id == 83 { 8 } else { 4 };
            let mut seed = 89;
            for j in 0..hits {
                let mut note = p
                    .note
                    .saturating_add(if id == 83 { 0 } else { (j * 3) as u8 });
                let mut velocity = (1. + 126. * a * (1. - 0.13 * (j % 3) as f32)) as u8;
                if m.play_overlap && m.mode_idx == 0 {
                    velocity = m.vel_splits[m.active_vel_border]
                } else if m.play_overlap {
                    note = m.key_splits[m.active_key_split.min(1)];
                }
                let col = m.key_splits.iter().filter(|&&s| note >= s).count();
                let layer = m.vel_splits.iter().filter(|&&s| velocity >= s).count();
                let start = if id == 47 {
                    b * 0.32
                } else if id == 83 {
                    random(&mut seed) * c * 0.045
                } else {
                    0.
                };
                let pitch = ratio(
                    root + 24. * (if id == 47 { c } else { b } - 0.5)
                        + if id == 83 {
                            (random(&mut seed) - 0.5) * c
                        } else {
                            j as f32 * 3.
                        },
                );
                let source = |layer: usize, col: usize| {
                    (start + (layer + col * m.num_layers) as f32 / (m.num_layers * 3) as f32)
                        * LEN as f32
                };
                let (s1, s2, blend) = if let Some((_, weight)) = m.overlap_weights(note, velocity) {
                    if m.mode_idx == 0 {
                        (
                            source(m.active_vel_border, col),
                            source(m.active_vel_border + 1, col),
                            weight,
                        )
                    } else {
                        (
                            source(layer, m.active_key_split),
                            source(layer, m.active_key_split + 1),
                            weight,
                        )
                    }
                } else {
                    (source(layer, col), 0., 0.)
                };
                let len = LEN / hits;
                for i in 0..len {
                    let x = i as f32 * pitch;
                    let mut v = mix(at(input, s1 + x), at(input, s2 + x), blend);
                    if id == 24 {
                        v += c * 0.65 * at(input, s1 + x * 1.011 + 31.);
                    }
                    let gain = (velocity as f32 / 127.).sqrt()
                        * (-(i as f32) / (SR * (0.016 + 0.6 * d))).exp();
                    y[j * len + i] = v * envelope(i, len, 16, 192) * gain;
                }
            }
            t.info = format!("3 zones · {} layers", m.num_layers);
        }
        M::Grains(m) => {
            let grains = m.grains();
            let count = (2. * m.rate_hz()) as usize;
            let len = (SR * m.size_ms() / 1000.) as usize;
            let norm = (count as f32 * len as f32 / LEN as f32).max(1.).sqrt();
            let mut seed = 314;
            for j in 0..count {
                let g = &grains[j % grains.len()];
                let pos = if m.active() {
                    grains[0].time_norm
                } else {
                    g.time_norm
                };
                let jitter = if id == 88 {
                    (random(&mut seed) - 0.5) * c * 0.12
                } else {
                    0.
                };
                let time = (pos + jitter) * LEN as f32;
                let speed = ratio(
                    root + 24. * (a - 0.5)
                        + g.pitch_st
                        + if id == 88 {
                            b * 6. * (j as f32 * 0.44).sin()
                        } else {
                            0.
                        },
                );
                let offset = j * LEN / count;
                for i in 0..len.min(LEN - offset) {
                    let w = window(i, len).powf(if id == 88 { 0.4 + d * 4. } else { 2. });
                    let v = at(input, time + i as f32 * speed);
                    y[offset + i] += g.gain * w * v / norm;
                }
            }
            if id == 141 {
                let delay = (len / 2).max(1);
                let comb = (SR / hz(p.note as f32) * ratio((d - 0.5) * 24.)).max(1.) as usize;
                let mut lp = 0.;
                for i in delay.max(comb)..LEN {
                    lp += (y[i - delay] - lp) * (1. - 0.97 * c);
                    let old = y[i - comb];
                    y[i] += ((lp * 0.7 + 0.28 * old) * b).tanh();
                }
            }
            t.info = format!("{count} grains · {len} smp");
        }
        M::Warp(m) => {
            let mut seed = 7;
            let mut jumps = [0.; 8];
            for j in &mut jumps {
                *j = (random(&mut seed) - 0.5) * d;
            }
            let mut dest = m.warped_steps;
            if m.bypass_pin {
                dest[m.selected_marker] = m.source_steps[m.selected_marker];
            }
            for (i, s) in y.iter_mut().enumerate() {
                let x = (i as f32 / (m.step_ms() * SR / 1000.) * ratio(root + 24. * (a - 0.5)))
                    .rem_euclid(8.);
                let j = dest.partition_point(|&v| v < x).saturating_sub(1).min(7);
                let phase = ((x - dest[j]) / (dest[j + 1] - dest[j]).max(0.001)).clamp(0., 1.);
                let u = phase * if j % 2 == 0 { 1. + b } else { 1. - b * 0.8 };
                let read = |v: f32| {
                    at(
                        input,
                        (mix(m.source_steps[j], m.source_steps[j + 1], v) + jumps[j]) * LEN as f32
                            / 8.,
                    )
                };
                let edge = phase.min(1. - phase);
                *s = mix(read(u), read(1. - u), c)
                    * (edge * if m.mode_idx == 0 { 100. } else { 8. }).min(1.);
            }
            t.info = format!("{:.1} BPM warp", m.tempo_bpm);
        }
        _ => unreachable!(),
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
    if start < LEN && length > 0 && velocity > 0. {
        score.push(Event {
            start,
            length: length.min(LEN - start),
            key: key.clamp(0., 127.),
            velocity: velocity.min(1.),
            voice,
        });
    }
}
fn perform(id: usize, p: &Patch, input: &[f32], t: &mut Take) {
    let [a, b, c, d] = p.knobs;
    let root = p.note as f32;
    let mut score = vec![];
    let step = LEN / 16;
    match &p.model {
        M::OvertoneRake(m) => transcribe(p, m, input, &mut score),
        M::MacroRanges(m) => {
            let mut model = m.clone();
            for j in 0..8 {
                model.position = (m.position * 0.5 + j as f32 / 14.).clamp(0., 1.);
                model.step_slew(250.);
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
            let mut state = 2;
            let passes = m.preview_passes();
            let pass = if id == 60 {
                (3. * d).round() as usize
            } else {
                0
            };
            for (i, &on) in passes[pass].iter().enumerate() {
                if !on {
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
                        let pitch = [0., 2., 6.][lane];
                        if random(&mut seed) < 0.25 + a * 0.75 || i == 0 {
                            event(
                                &mut score,
                                swung,
                                step,
                                root + pitch,
                                amp * (0.55 + 0.45 * a),
                                lane,
                            );
                        }
                        if b > 0.01 {
                            event(
                                &mut score,
                                swung + step / 2,
                                step / 3,
                                root + 6.,
                                b * (0.16 + 0.48 * random(&mut seed)),
                                2,
                            );
                        }
                    }
                    148 => {
                        let octave = (random(&mut seed) * b * 3.).floor();
                        let degree = [0., 3., 5., 7., 10.][(random(&mut seed) * 5.) as usize];
                        let vel = if i % 4 == 0 { 0.48 + d * 0.5 } else { 0.44 };
                        event(
                            &mut score,
                            start,
                            ((0.4 + 0.6 * c) * step as f32) as usize,
                            root + degree + octave * 12.,
                            vel,
                            0,
                        );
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
            for (r, ring) in m.rings.iter().enumerate() {
                for j in 0..ring.steps {
                    if !m.step_active(r, j) {
                        continue;
                    }
                    let angle = m.effective_angle(r, j) / TAU;
                    for repeat in 0..cycles {
                        let pos = if id == 147 {
                            (angle + b * (r + 1) as f32 * 0.125).fract()
                        } else {
                            angle
                        };
                        let start = ((pos + repeat as f32) * LEN as f32 / cycles as f32) as usize;
                        match id {
                            74 | 139 => {
                                let duration = if id == 74 {
                                    (SR * (0.09 + b * 0.45)) as usize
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
                                    if accent { 0.89 } else { 0.28 },
                                    r,
                                );
                            }
                            147 => {
                                let duration = (LEN as f32 * (0.03 + 0.95 * c)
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
                    (v.start * LEN as f32) as usize,
                    ((v.end - v.start) * LEN as f32) as usize,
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
                        let src = [0., 6., 2., 6., 0., 6., 2., 10.][i] + (a * 16.).round();
                        let mapped = root + (b * 16.).round() + src * (0.1 + 1.7 * c);
                        let lane = if src % 6. > 3. { 2 } else { i % 3 };
                        event(
                            &mut score,
                            time,
                            step,
                            mapped,
                            (0.1 + 0.9 * d) * (0.3 + 0.7 * u),
                            lane,
                        );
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
        _ => unreachable!(),
    }
    score.sort_by_key(|n| n.start);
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
    let mut previous = root;
    for e in score {
        t.midi.push((
            e.start as u32,
            e.key.round() as u8,
            (127. * e.velocity).round().max(1.) as u8,
            e.length as u32,
        ));
        monitor(
            id,
            p,
            e,
            previous,
            &mut t.samples[e.start..e.start + e.length],
        );
        previous = e.key;
    }
    if let M::MacroRanges(m) = &p.model {
        macro_monitor(&mut t.samples, m);
    }
    t.info = format!("{} events · 120 BPM", t.midi.len());
}

fn monitor(id: usize, p: &Patch, e: Event, prev: f32, out: &mut [f32]) {
    let [a, b, c, d] = p.knobs;
    let mut phase = 0f32;
    let mut lp = 0.;
    let f = hz(e.key);
    let glide = if id == 148 { c } else { d };
    let mut seed = 1729 + e.start as u32;
    let len = out.len();
    for (i, s) in out.iter_mut().enumerate() {
        let sec = i as f32 / SR;
        let u = i as f32 / len as f32;
        let x = match id {
            74 | 92 | 97 | 139 => {
                let tune = if id == 74 || id == 139 {
                    ratio((a - 0.5) * 18.)
                } else {
                    ratio(e.key - 42.)
                };
                let decay = if id == 74 { 0.3 + 1.6 * b } else { 1. };
                let noise = 2. * random(&mut seed) - 1.;
                let tone = [54., 188., 3340.][e.voice] * tune;
                phase += TAU * tone * (1. + 2.8 * (-sec * 59.).exp()) / SR;
                let pitched = if id == 139 {
                    let fm = (phase + b * 4. * (phase * 1.71).sin() * (-sec * 28.).exp()).sin();
                    mix(fm, (fm * 5.).tanh(), d)
                } else {
                    phase.sin()
                };
                let hiss = if id == 139 { 0.12 + 0.88 * c } else { 1. };
                let v = match e.voice {
                    0 => pitched + noise * hiss * 0.36 * (-sec * 340.).exp(),
                    1 => pitched * 0.6 + noise * hiss * 0.7,
                    _ => {
                        let metal = if id == 74 { c } else { 0.25 };
                        mix(noise * hiss, (phase * 1.41).sin().signum() * pitched, metal)
                    }
                };
                let amp = (-sec * [8., 16., 39.][e.voice] / decay).exp();
                if id == 74 {
                    (v * (1. + 4. * d)).tanh() * amp
                } else {
                    v * amp
                }
            }
            73 | 146 => {
                let M::Mpe(m) = &p.model else { unreachable!() };
                let v = &m.voices[e.voice];
                let (press, slide, bend) = m.sample_expression(e.voice, u);
                let amount = if id == 73 { 2. } else { 0.5 + 6. * c };
                let start = if id == 73 {
                    d * (-sec * 1000. / v.glide_ms.max(1.)).exp()
                } else {
                    0.
                };
                phase += TAU * mix(f, hz(prev), start) * ratio(bend * amount) / SR;
                (phase.sin() + 0.5 * slide * (phase * 2.).sin()) * (0.2 + press)
            }
            120 | 148 => {
                let slope = if glide < 0.001 {
                    0.
                } else {
                    (-sec / (glide * 0.075)).exp()
                };
                phase += TAU * mix(f, hz(prev), slope) / SR;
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
            _ => {
                phase += TAU * f / SR;
                let tone = phase.sin() + 0.22 * (2. * phase).sin();
                tone * if id == 147 {
                    (-sec * 42.).exp()
                } else {
                    (-u * 1.3).exp()
                }
            }
        };
        *s += x
            * e.velocity
            * 0.36
            * envelope(
                i,
                len,
                if matches!(id, 74 | 92 | 97 | 139) {
                    4
                } else {
                    36
                },
                80,
            );
    }
}

// Sub-bin interpolation corrects pitch quantization at the FFT bin boundaries.
fn peaks(s: &[f32], df: f32) -> Vec<(f32, f32)> {
    let mut out = vec![];
    for i in 1..s.len() - 1 {
        let (a, b, c) = (s[i - 1], s[i], s[i + 1]);
        if b <= a || b <= c || b < 0.004 {
            continue;
        }
        let delta = (0.5 * (c - a) / (2. * b - a - c).max(0.00001)).clamp(-0.5, 0.5);
        let f = (i as f32 + delta) * df;
        if (37.0..=9000.0).contains(&f) {
            out.push((f, b))
        }
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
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
fn transcribe(p: &Patch, m: &ac::overtone_rake::Model, input: &[f32], score: &mut Vec<Event>) {
    let [threshold, voices, gate, transpose] = p.knobs;
    let mut live = [None::<usize>; 128];
    let hop = 1024;
    for offset in (0..LEN).step_by(hop) {
        let amps = magnitudes(&frame(input, offset + hop / 2, 4096));
        let floor = (peak(&amps) * (0.035 + threshold * 0.65)).max(0.35 + threshold * 1.7);
        let mut found = vec![];
        let mut new = [None; 128];
        for (f, amp) in peaks(&amps, SR / 4096.) {
            if f > 2400. || amp * rake(m, offset as f32 / LEN as f32, f) < floor {
                continue;
            }
            if found.iter().any(|&prev: &f32| {
                let n = f / prev;
                n >= 1. && n <= m.harmonic_count as f32 && (n - n.round()).abs() < 0.036
            }) {
                continue;
            }
            let note =
                69. + 12. * (f / 440.).log2() + (transpose - 0.5) * 24. + p.note as f32 - 60.;
            let key = note.round().clamp(0., 127.) as usize;
            if new[key].is_some() {
                continue;
            }
            let end = (offset + ((0.15 + 0.85 * gate) * hop as f32) as usize).min(LEN);
            let index = if let Some(i) = live[key] {
                score[i].length = end - score[i].start;
                i
            } else {
                event(
                    score,
                    offset,
                    end - offset,
                    key as f32,
                    (amp / 220.).sqrt().clamp(0.22, 1.),
                    0,
                );
                score.len() - 1
            };
            new[key] = Some(index);
            found.push(f);
            if found.len() >= 1 + (voices * 5.).round() as usize {
                break;
            }
        }
        live = new;
    }
}
fn prism(p: &Patch, input: &[f32], t: &mut Take) {
    let M::OvertoneRake(m) = &p.model else {
        unreachable!()
    };
    let [position, tune, spread, motion] = p.knobs;
    let amps = magnitudes(&frame(input, (position * LEN as f32) as usize, 4096));
    let mut bins = peaks(&amps, SR / 4096.);
    for (f, v) in &mut bins {
        *v *= rake(m, position, *f);
    }
    bins.sort_by(|a, b| b.1.total_cmp(&a.1));
    bins.retain(|x| x.1 > 0.01);
    bins.truncate(16);
    let total = bins.iter().map(|x| x.1).sum::<f32>().max(1.);
    let shift = ratio(p.note as f32 - 60. + 24. * (tune - 0.5));
    for (j, (f, amp)) in bins.iter().enumerate() {
        let fc = f * shift;
        if fc >= 11000. {
            continue;
        }
        let mut phase = 0.;
        let mut second = 0.;
        for (i, y) in t.samples.iter_mut().enumerate() {
            let wobble = motion * (TAU * i as f32 / SR * (0.3 + 0.07 * j as f32)).sin();
            phase += TAU * fc / SR * (1. + 0.005 * wobble);
            second += TAU * fc / SR * (1. + 0.021 * spread);
            *y += (phase.sin() + second.sin()) * 0.34 * amp / total
                * (0.8 + 0.2 * wobble)
                * envelope(i, LEN, 1200, 4500);
        }
    }
    t.info = format!("{} frozen peaks", bins.len());
}
/// Short-time analysis with a sine window and 50% overlap. The squared
/// analysis/synthesis windows sum to one, including the zero-padded edges.
fn spectral(id: usize, p: &Patch, input: &[f32], t: &mut Take) {
    let [a, b, c, d] = p.knobs;
    let frames: Vec<_> = (0..LEN + HOP)
        .step_by(HOP)
        .map(|pos| frame(input, pos, N))
        .collect();
    let mag: Vec<_> = frames.iter().map(|x| magnitudes(x)).collect();
    let mut history = vec![0f32; HOP + 1];
    let mut smooth = vec![0f32; HOP + 1];
    let mut readings = vec![0f32; HOP + 1];
    let mut floor = vec![f32::MAX; HOP + 1];
    for frame in &mag {
        for (k, &amp) in frame.iter().enumerate() {
            floor[k] = floor[k].min(amp);
        }
    }
    let mut response = vec![0f32; HOP + 1];
    for (k, out) in response.iter_mut().enumerate() {
        let f = (k as f32 * DF).max(20.);
        *out = match &p.model {
            M::GroupEq(m) => {
                if m.ms_mode {
                    db(m.channel_response_db(f, ac::group_eq::BandChannel::Mid))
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
    let snapshot_index = mag
        .iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| peak(x).total_cmp(&peak(y)))
        .unwrap()
        .0;
    let snapshot = &mag[snapshot_index];
    // Keep the strongest frame's complex phase. Bin k advances k * pi
    // every half-window, so a held tone persists through silent frames.
    let held_frame = frames[snapshot_index][..=HOP].to_vec();
    for (index, mut x) in frames.into_iter().enumerate() {
        let amps = &mag[index];
        for k in 0..=HOP {
            let frequency = k as f32 * DF;
            let amp = amps[k];
            let mut gain = match &p.model {
                M::StemEq(m) => {
                    let gains = if id == 66 { [b, c, a, d] } else { [a, b, a, c] };
                    let masks = if id == 66 {
                        let attack = (1. - history[k] / (amp + 0.00001)).clamp(0., 1.);
                        history[k] = mix(history[k], amp, 0.48);
                        stem_weights(frequency, attack)
                    } else {
                        let mut time = [0f32; 7];
                        let mut freq = [0f32; 7];
                        for j in 0..7 {
                            time[j] = mag[(index + j).saturating_sub(3).min(mag.len() - 1)][k];
                            freq[j] = amps[(k + j).saturating_sub(3).min(HOP)];
                        }
                        time.sort_unstable_by(f32::total_cmp);
                        freq.sort_unstable_by(f32::total_cmp);
                        let delta = (time[3] - freq[3]) / (time[3] + freq[3] + 0.00001);
                        let harmonic = (delta * (1. + d * 3.)).clamp(0., 1.);
                        let transient = (-delta * (1. + d * 3.)).clamp(0., 1.);
                        let bass = (1. - frequency / 250.).clamp(0., 1.);
                        [
                            harmonic * (1. - bass),
                            transient,
                            bass * harmonic,
                            1. - harmonic - transient,
                        ]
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
                    readings[k] += amp * response[k] * band;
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
                    let release = (-1000. * HOP as f32 / (m.release_ms.max(1.) * SR)).exp();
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
                                let sign = if (index.abs_diff(snapshot_index) * k) % 2 == 0 {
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
                            let depth = b * high / (1. + high) * ridge * (0.5 + focus);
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
                                readings[k] += amp.powf(0.6 + c * 1.4);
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
        fft(&mut x, true);
        for (i, (v, _)) in x.into_iter().enumerate() {
            if let Some(out) = t.samples.get_mut((index * HOP + i).wrapping_sub(HOP)) {
                *out += v * window(i, N);
            }
        }
    }
    let sum = readings.iter().sum::<f32>();
    t.info = match id {
        90 | 114 if sum < 0.00001 => "No band energy".into(),
        90 => {
            let k = readings
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .unwrap()
                .0;
            let center = readings
                .iter()
                .enumerate()
                .map(|(i, v)| i as f32 * DF * v)
                .sum::<f32>()
                / sum;
            let bin = if k > 0 && k < HOP {
                let (a, b, c) = (readings[k - 1], readings[k], readings[k + 1]);
                k as f32 + (0.5 * (c - a) / (2. * b - a - c).max(0.00001)).clamp(-0.5, 0.5)
            } else {
                k as f32
            };
            format!("Pk {:.0} · C {:.0} Hz", bin * DF, center)
        }
        114 => {
            let bins = readings.iter().filter(|&&v| v > 0.).count().max(1) as f32;
            let flat = (readings
                .iter()
                .filter(|&&v| v > 0.)
                .map(|v| v.ln())
                .sum::<f32>()
                / bins)
                .exp()
                * bins
                / sum;
            format!(
                "Peak {:.0}% · Flat {:.0}%",
                100. * peak(&readings) / sum,
                flat * 100.
            )
        }
        112 => {
            let dry = t.samples.clone();
            for (i, y) in t.samples.iter_mut().enumerate() {
                *y = at(
                    &dry,
                    i as f32 + c * 54. * (TAU * 1.43 * i as f32 / SR).sin(),
                );
            }
            "Sketched response".into()
        }
        113 => "Median separation".into(),
        66 => "Four spectral masks".into(),
        76 => "Adaptive noise floor".into(),
        82 => "Held spectrum".into(),
        _ => "Peak reduction".into(),
    };
}

// Preserve the five printed lane assignments in the audition path. On this
// mono monitor the width route controls a short, modulated doubling delay.
fn macro_monitor(y: &mut [f32], model: &ac::macro_ranges::Model) {
    let [filter, drive, width, delay, wet] = model.evaluated_outputs();
    let mut low = 0.;
    let depth = 0.25 + 0.75 * wet;
    let echo = (SR * (0.09 + 0.28 * delay)) as usize;
    for i in 0..y.len() {
        let width_samples = (SR * (0.009 + 0.002 * (TAU * 0.54 * i as f32 / SR).sin())) as usize;
        let double = if i >= width_samples {
            y[i - width_samples] * width * 0.32
        } else {
            0.
        };
        let tail = if i >= echo {
            y[i - echo] * delay * 0.42
        } else {
            0.
        };
        low += (y[i] + double + tail - low) * (0.07 + 0.84 * filter);
        let processed = (low * (1. + 2. * drive)).tanh();
        y[i] = mix(y[i], processed, depth);
    }
}

fn process(id: usize, p: &Patch, input: &[f32], t: &mut Take) {
    let [a, b, c, d] = p.knobs;
    let y = &mut t.samples;
    match &p.model {
        M::MacroRanges(m) => {
            let [cut, drive, spread, _, amp] = m.evaluated_outputs();
            let mut low = 0.;
            let mut band = 0.;
            let voices = 1 + (a * 6.).round() as usize;
            let base = hz(p.note as f32);
            let cutoff = 0.006 + 0.67 * c * c;
            let res = 1.1 - 0.94 * d;
            for (i, out) in y.iter_mut().enumerate() {
                let time = i as f32 / SR;
                let mut sum = 0.;
                for j in 0..voices {
                    let detune =
                        (j as f32 - (voices - 1) as f32 * 0.5) * (b + 0.25 * spread) * 0.19;
                    let ph = (time * base * ratio(detune)).fract();
                    sum += 2. * ph - 1.;
                }
                let env = (-time / (0.2 + 1.6 * cut)).exp();
                let coefficient = cutoff * (0.3 + 0.7 * env);
                low += band * coefficient;
                let signal = (sum * (1. + drive) / voices as f32).tanh();
                band += (signal - low - res * band) * coefficient;
                *out = low.tanh()
                    * (0.25 + 0.4 * amp)
                    * envelope(i, LEN, (SR * 0.001 * m.slew_ms) as usize + 48, 8200);
            }
            macro_monitor(y, m);
            t.info = format!("{} voices · {:.1} Hz", voices, base);
        }
        M::CurveBrush(m) => {
            let mut energy = 0.;
            for (i, out) in y.iter_mut().enumerate() {
                let phase = m.sample((i as f32 / SR * (0.5 + 3. * b)).fract());
                let pixel = input[i] * (1. + a * 9.) * (0.1 + phase);
                let color = mix(pixel.sin(), (3. * pixel).sin(), c);
                *out = ((0.6 + 3.2 * d) * color).tanh() * 0.53;
                energy += out.abs();
            }
            t.info = format!("Luminance {:.1}%", energy * 100. / (LEN as f32 * 0.53));
        }
        M::Orbit(m) => {
            let curve = m.compute_progress_curve();
            let mut lp = 0.;
            let mut travel = 0.;
            let mut previous = m.eval_path(curve[0]);
            for (i, out) in y.iter_mut().enumerate() {
                let u = i as f32 / LEN as f32 * (curve.len() - 1) as f32;
                let (x, z) = m.eval_path(at(&curve, u));
                let r = ((a * x).powi(2) + (b * z).powi(2)).sqrt();
                travel += ((a * (previous.0 - x)).powi(2) + (b * (previous.1 - z)).powi(2)).sqrt();
                previous = (x, z);
                let pos = i as f32 - r * c * 320.;
                let signal = if pos < 0. { 0. } else { at(input, pos) };
                lp += (signal - lp) / (1. + r * d * 15.);
                *out = lp / (1. + 1.8 * r);
            }
            t.info = format!("Path {:.2} radii", travel);
        }
        M::FxSequence(m) => {
            let size = LEN / [4, 8, 12, 16, 24, 32][m.grid_index];
            let mut previous = 0.;
            for i in 0..LEN {
                let step = (i / size) % m.length;
                let lane = |k| m.effective_mix_at(k, step);
                let j = i % size;
                let base = i - j;
                let u = j as f32 / size as f32;
                let delay = if i >= size { y[i - size] } else { 0. };
                let repeats = 1 + (a * 7.).round() as usize;
                let roll = input[base + j % (size / repeats)];
                if id == 75 {
                    let mut v = input[i] + 0.47 * delay * lane(0);
                    v *= 1. - lane(1) * u * c;
                    v = mix(v, roll, lane(2) * a);
                    let bits = 2f32.powf(3. + 8. * (1. - c));
                    let ring = (TAU * (34. + 1800. * b) * i as f32 / SR).sin();
                    previous = mix(previous, (v * bits).round() / bits, 1. - 0.78 * b);
                    v = mix(v, previous * ring, lane(3));
                    y[i] = mix(input[i], v, d);
                } else {
                    let mut v = input[i] + 0.33 * delay * lane(0);
                    let reverse = input[(base + size - 1 - j).min(LEN - 1)];
                    v = mix(v, reverse, lane(1) * b);
                    let brake = at(input, base as f32 + j as f32 * (1. - 0.5 * u * c));
                    v = mix(v, mix(roll, brake, c), lane(2) * a);
                    let levels = 2f32.powf(3. + 9. * (1. - d));
                    y[i] = mix(v, (v * levels).round() / levels, lane(3) * d);
                }
            }
            t.info = format!("{} steps · 4 lanes", m.length);
        }
        M::Ratchets(m) => {
            let counts = m.step_counts();
            let velocities = m.step_velocities();
            let size = LEN / 8;
            for (i, out) in y.iter_mut().enumerate() {
                let j = i / size;
                let period = size / counts[j] as usize;
                let pos = i % size % period;
                let u = pos as f32 / period as f32;
                let r = pos as f32 * ratio(24. * (c - 0.5)) * (1. - b * 0.5 * u);
                let gate = ((0.08 + 0.92 * d - u) * 16.).clamp(0., 1.);
                let effect =
                    at(input, (j * size) as f32 + r) * gate * envelope(pos, period, 20, 32);
                *out = mix(input[i], effect, velocities[j] * a);
            }
            t.info = format!(
                "{} retriggers",
                counts.iter().map(|&x| x as usize).sum::<usize>()
            );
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
            let delay = 1 + ((b + 0.4 * params[1]) * SR * 0.37) as usize;
            let mut smooth = 0.;
            for i in 0..LEN {
                let echo = if i >= delay { y[i - delay] } else { 0. };
                let z = input[i] + echo * c * (0.35 + params[2] * 0.58);
                let shaped = (z * (1. + a * (3. + 12. * params[0]))).sin();
                smooth += (shaped - smooth) * (0.04 + 0.91 * d * (0.4 + 0.6 * params[3]));
                y[i] = 0.58 * smooth;
            }
            t.info = format!("{} · {} locks", m.selected_node().label, m.lock_count());
        }
        M::Taps(m) => {
            let bpm = 60. + 120. * a;
            let fraction = [0.125, 1. / 6., 0.25, 1. / 3., 0.5, 0.75, 1., 1.5, 2.]
                [(m.time_norm * 8.).round() as usize];
            let millis = if m.mode == 0 {
                60000. / bpm * fraction
            } else {
                40. + 760. * m.time_norm
            };
            let slot = 1 + (b * 3.).round() as u8;
            let param = if c < 0.5 { 2 } else { 1 };
            let span = millis;
            let mut wet = vec![0.; LEN];
            let mut taps = Vec::new();
            for tap in m.taps() {
                let delay = (SR * 0.001 * span * m.effective_tap_time(tap) * 4.)
                    .round()
                    .max(1.) as usize;
                taps.push((delay, tap.level, m.tap_brightness(tap.time_norm), 0f32));
            }
            let norm = taps.iter().map(|r| r.1).sum::<f32>().max(1.);
            for i in 0..LEN {
                let mut echo = 0.;
                for (delay, level, tone, state) in &mut taps {
                    if i >= *delay {
                        let j = i - *delay;
                        *state += (input[j] + wet[j] * if param == 2 { 0.29 } else { 0.41 }
                            - *state)
                            * *tone;
                        echo += *level * *state;
                    }
                }
                wet[i] = echo / norm;
                y[i] = input[i] * 0.65 + d * wet[i] * 1.6;
            }
            t.info = format!("{bpm:.0} BPM · /fx/{slot}/par/{param:02}");
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod lab_tests {
    use super::*;
    use ac::ControlKind;

    fn test_patch(kind: ControlKind, knobs: [f32; 4]) -> Patch {
        Patch {
            model: kind.initial(),
            knobs,
            note: 60,
            wave: vec![],
        }
    }
    fn tone(hz: f32, i: usize) -> f32 {
        (TAU * hz * i as f32 / SR).sin()
    }
    #[test]
    fn fft_inverse_preserves_complex_signal() {
        let x: Vec<_> = (0..N).map(|i| (tone(100., i), tone(203., i))).collect();
        let mut y = x.clone();
        fft(&mut y, false);
        fft(&mut y, true);
        for ((a, b), (c, d)) in x.into_iter().zip(y) {
            assert!((a - c).abs() < 0.0001 && (b - d).abs() < 0.0001);
        }
    }
    #[test]
    fn tone_pair_obeys_threshold_and_polyphony() {
        let input: Vec<_> = (0..LEN)
            .map(|i| 0.42 * tone(220., i) + 0.17 * tone(329.63, i))
            .collect();
        let mut patch = test_patch(ControlKind::OvertoneRake, [0.05, 0.8, 0.5, 0.5]);
        load_signal(&mut patch.model, &input);
        let all = render(3, &patch, &input);
        assert!(all.midi.iter().any(|n| n.1 == 57));
        assert!(all.midi.iter().any(|n| n.1 == 64));
        patch.knobs[1] = 0.;
        let single = render(3, &patch, &input);
        assert!(!single.midi.iter().any(|n| n.1 == 64));
        patch.knobs = [0.94, 0.8, 0.5, 0.5];
        let threshold = render(3, &patch, &input);
        assert!(!threshold.midi.iter().any(|n| n.1 == 64));
        assert!(render(3, &patch, &vec![0.; LEN]).midi.is_empty());
    }
    #[test]
    fn freeze_holds_source_through_silence() {
        let mut x = vec![0.; LEN];
        for (i, v) in x.iter_mut().take(RATE / 2).enumerate() {
            *v = 0.25 * tone(330., i);
        }
        let mut patch = test_patch(ControlKind::SpectralLimits, [0., 1., 0., 0.]);
        let wet = render(82, &patch, &x);
        assert!(peak(&wet.samples[RATE..]) > 0.02);
        patch.knobs[1] = 0.;
        let dry = render(82, &patch, &x);
        assert_eq!(peak(&dry.samples[RATE..]), 0.);
        assert!(
            dry.samples[100..RATE / 2]
                .iter()
                .zip(&x[100..])
                .all(|(a, b)| (a - b).abs() < 0.0001)
        );
    }
    #[test]
    fn clock_releases_and_respects_muted_steps() {
        let mut patch = test_patch(ControlKind::StepRings, [0.1, 0., 0.75, 0.66]);
        let silent = vec![0.; LEN];
        let notes = render(147, &patch, &silent);
        assert!(!notes.midi.is_empty());
        assert_eq!(notes.samples[0], 0.);
        assert_eq!(notes.samples[LEN - 1], 0.);
        let M::StepRings(rings) = &mut patch.model else {
            unreachable!()
        };
        for i in 0..3 {
            rings.apply_euclidean(i, 0);
        }
        let muted = render(147, &patch, &silent);
        assert!(muted.midi.is_empty());
        assert_eq!(peak(&muted.samples), 0.);
    }
}
