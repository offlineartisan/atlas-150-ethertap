//! Polyphonic Atlas instruments. One voice owns one causal signal path.
//! Allocate with Live::new off the audio thread. A note cycle never rewinds the
//! transport, note-off schedules a release, and patch changes retain phase.
use crate::synth_models::{
    chip, dizi, gizmo, guitar, hex, kick, lili, lumen, monk, peak, ranks, sid, silk, spiro, syrinx,
    vane,
};
use crate::{common::Patch, lorenz::Pollinator, tract::Tract};
use gedk::audio_controls::{ControlModel, keyframes, partials};
use std::{
    f32::consts::{PI, TAU},
    sync::Arc,
};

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
fn lp(y: &mut f32, x: f32, k: f32) -> f32 {
    *y += k.clamp(0., 1.) * (x - *y);
    *y
}

/// Topology-preserving state-variable filter. Returns low, band and high.
#[derive(Default, Clone, Copy)]
struct Filter(f32, f32);
impl Filter {
    fn tick(&mut self, input: f32, hz: f32, q: f32, fs: f32) -> [f32; 3] {
        let g = (PI / fs * hz.clamp(15., 0.44 * fs)).tan();
        let r = 1. / q;
        let b = (self.0 + g * (input - self.1)) / (1. + g * (g + r));
        let l = self.1 + g * b;
        self.0 = 2. * b - self.0;
        self.1 = 2. * l - self.1;
        [l, b * r, input - l - r * b]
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
fn vowel(bank: &mut [Filter; 3], x: f32, pos: f32, size: f32, fs: f32) -> f32 {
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
        sum += bank[k].tick(x, f, [6., 10., 14.][k], fs)[1] * [1., 0.76, 0.43][k];
    }
    sum
}

/// Delay storage is cleared logically on note-on. Even a voice steal on the
/// audio thread does not clear a sample-rate-sized array.
struct Line {
    data: Vec<f32>,
    bridge: f32,
}
impl Line {
    fn new(n: usize) -> Self {
        Self {
            data: vec![0.; n],
            bridge: 0.,
        }
    }
    fn tap(&self, n: usize, d: f32) -> f32 {
        let d = d.clamp(1., (self.data.len() - 2) as f32);
        let k = d as usize;
        if n < k {
            return 0.;
        }
        let l = self.data.len();
        let i = (n - k) % l;
        let a = self.data[i];
        let b = if n == k {
            0.
        } else {
            self.data[(i + l - 1) % l]
        };
        lerp(a, b, d.fract())
    }
    fn push(&mut self, n: usize, x: f32) {
        let i = n % self.data.len();
        self.data[i] = x;
    }
    fn string(
        &mut self,
        n: usize,
        fs: f32,
        freq: f32,
        excite: f32,
        damping: f32,
        feedback: f32,
    ) -> f32 {
        let k = 0.98 - 0.55 * damping;
        let tap = self.tap(n, fs / freq - (1. - k) / k);
        let filtered = lp(&mut self.bridge, tap, k);
        self.push(n, (excite + feedback * filtered).clamp(-2., 2.));
        tap
    }
}

#[derive(Clone, Copy)]
struct Channel {
    bend: f32,
    bend_range: f32,
    rpn: [u8; 2],
    pressure: f32,
    wheel: f32,
    slide: f32,
    volume: f32,
    expression: f32,
    pan: f32,
    sustain: bool,
    sostenuto: bool,
    soft: bool,
    routes: hex::Routes,
    controls: [u8; 8],
}
impl Default for Channel {
    fn default() -> Self {
        Self {
            bend: 0.,
            bend_range: 2.,
            rpn: [127, 127],
            pressure: 0.,
            wheel: 0.,
            slide: 0.5,
            volume: 1.,
            expression: 1.,
            pan: 0.,
            sustain: false,
            sostenuto: false,
            soft: false,
            routes: hex::Routes::default(),
            controls: [255; 8],
        }
    }
}
#[derive(Default, Clone, Copy)]
struct Partial {
    sin: f32,
    cos: f32,
    ds: f32,
    dc: f32,
    gain: f32,
    target: f32,
    analysis: [f32; 2],
}
#[derive(Default, Clone, Copy)]
struct Grain {
    age: usize,
    length: usize,
    step: f32,
    lag: f32,
    gain: f32,
    pan: f32,
}

#[derive(Default)]
struct State {
    n: usize,
    beats: f64,
    channel: usize,
    key: u8,
    velocity: u8,
    hz: f32,
    pressure: f32,
    held: bool,
    sostenuto: bool,
    active: bool,
    released: bool,
    release: f32,
    release_step: f32,
    pan: f32,
    gain: f32,
    dc: f32,
    motion: Mod,
    target: Mod,
    random: f32,
    slew: f32,
    seed: u32,
    phases: [f32; 16],
    banks: [[Filter; 3]; 4],
    filters: [Filter; 4],
    ladder: [f32; 4],
    shift: u16,
    coupled: [f32; 8],
    sid: sid::Filter,
    lfo: lumen::Lfo,
    svf: lumen::Svf,
    silk: silk::StringLoop,
    bird: syrinx::Pair,
    peak: peak::Stage,
    breath: vane::Breath,
    operators: hex::Operators,
    chaos: spiro::Cso,
    film: dizi::Film,
    bass: f32,
    last: f32,
    tone: f32,
    bridge: f32,
    pitch: f32,
    time: f32,
    air: f32,
    droplet: f32,
    drip_pitch: f32,
    side: f32,
    region_seed: u32,
    previous_pan: f32,
    previous_sample: [f32; 2],
    stolen: [f32; 2],
    pulse: kick::Shaper,
    resonator: kick::Resonator,
    osc_bank: lili::OscBank,
    apu: chip::Apu,
    particles: [Grain; 24],
    until_grain: f32,
}
struct Voice {
    s: State,
    history: Line,
    bus: Line,
    spatial: Line,
    strings: [Line; 3],
    pick: Line,
    tube: Option<Box<Tract>>,
    monk: Option<Box<monk::Voice>>,
    pickups: Option<Box<guitar::Pickups>>,
    jet: Option<Box<dizi::JetReturn>>,
    silk_body: Option<Box<silk::Body>>,
    comb: Option<vane::Comb>,
    ranks: Option<Box<ranks::Voice>>,
    pollinator: Pollinator,
    partials: Vec<Partial>,
    channel_index: usize,
}

impl Voice {
    fn new(id: usize, fs: f32, k: [f32; 4], channel_index: usize) -> Self {
        let bore = if matches!(id, 64 | 80 | 104 | 106 | 140 | 145) {
            (fs / 8.) as usize + 8
        } else {
            4
        };
        let history = match id {
            9 | 12 | 19 | 20 | 22 | 72 | 91 | 102 | 108 | 118 | 140 => 0.34,
            103 => 0.65,
            23 | 32 | 46 | 95 | 143 => 0.13,
            _ => 0.001,
        };
        Self {
            s: State::default(),
            bus: Line::new(if matches!(id, 12 | 19 | 20 | 22 | 72 | 91 | 108 | 140) {
                (fs * 0.34) as usize + 8
            } else {
                4
            }),
            history: Line::new((fs * history) as usize + 8),
            spatial: Line::new((fs * 0.018) as usize + 8),
            strings: std::array::from_fn(|_| Line::new(bore)),
            pick: Line::new(bore),
            tube: matches!(id, 1 | 2 | 101).then(|| Box::new(Tract::new(fs))),
            monk: (id == 9).then(|| Box::new(monk::Voice::new(fs))),
            pickups: (id == 106).then(|| Box::new(guitar::Pickups::new(fs))),
            jet: (id == 104).then(Box::default),
            silk_body: (id == 80).then(|| Box::new(silk::Body::new(fs))),
            comb: (id == 145).then(|| vane::Comb::new(fs)),
            ranks: (id == 117).then(|| Box::new(ranks::Voice::new(fs))),
            pollinator: Pollinator::new(fs, k[2], k[0]),
            partials: vec![
                Partial::default();
                if matches!(id, 6 | 38 | 96 | 105 | 109) {
                    64
                } else {
                    0
                }
            ],
            channel_index,
        }
    }
    fn start(
        &mut self,
        channel: usize,
        key: u8,
        velocity: u8,
        serial: u32,
        knobs: [f32; 4],
        tuned: f32,
    ) {
        let side = if self.channel_index % 2 == 0 {
            -1.0
        } else {
            1.0
        };
        let stolen = if self.s.active {
            self.s.previous_sample
        } else {
            [0.; 2]
        };
        self.s = State {
            stolen,
            channel,
            key,
            velocity,
            hz: tuned,
            active: true,
            held: true,
            release: 1.,
            shift: 0x5a23,
            seed: serial.wrapping_mul(32839).wrapping_add(2347),
            pan: (key as f32 - 60.).clamp(-34., 34.) * 0.009 + side * 0.078,
            ..State::default()
        };
        self.s.lfo.reset(self.s.seed);
        if let Some(body) = &mut self.silk_body {
            body.reset();
        }
        if let Some(comb) = &mut self.comb {
            comb.reset();
            self.s.breath.on(velocity as f32 / 127., false, 0.);
        }
        for q in &mut self.strings {
            q.bridge = 0.
        }
        if let Some(tract) = self.tube.as_mut() {
            tract.reset();
        }
        if let Some(v) = self.monk.as_mut() {
            v.reset();
        }
        if let Some(p) = self.pickups.as_mut() {
            p.reset();
        }
        self.s.osc_bank.reset(0.25 + 0.5 * knobs[3]);
        if let Some(jet) = self.jet.as_deref_mut() {
            *jet = dizi::JetReturn::default();
        }
        self.pollinator.reset();
        self.pollinator.set_controls(knobs[2], knobs[0]);
        self.partials.fill(Partial::default());
    }
    fn release_if_free(&mut self, ch: Channel, frames: f32) {
        if !self.s.held && !self.s.sostenuto && !ch.sustain && !self.s.released {
            self.s.released = true;
            self.s.breath.off();
            self.s.release_step = 1. / frames.max(1.);
        }
    }
}

/// Four expression lanes run on the MIDI channel, with independent key pressure.
fn modulation(
    s: &mut State,
    ch: Channel,
    model: &ControlModel,
    t: f32,
    beats: f32,
    fs: f32,
) -> Mod {
    let mut a = Mod::default();
    let velocity = s.velocity;
    match model {
        ControlModel::Mpe(m) => {
            let v = m.selected_voice;
            let (pressure, slide, bend) = m.sample_expression(v, wrap(beats * 0.25));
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
            let peak = m.points[1].time;
            let attack = (m.attack_ms * 0.001).max(1. / fs);
            let start = m.points[m.loop_start].time;
            let end = m.points[m.loop_end].time;
            let tail = m.points[m.points.len() - 2].time;
            // After note-off the amplitude contour is continued from this value
            // by the release stage. The loop only repeats while the key is down.
            let beat = peak + (t - attack) * beats / t.max(1. / fs);
            a.amp = if t <= attack {
                m.sample(peak * t / attack)
            } else if !m.loop_mode {
                m.sample(beat.min(tail))
            } else if beat < end {
                m.sample(beat)
            } else {
                m.sample(start + (beat - start) % m.loop_beats().max(0.001))
            };
            a.tone = a.amp;
        }
        ControlModel::CurveBrush(m) => {
            a.tone = m.sample(wrap(beats * 0.5));
            a.amp = 0.12 + 0.88 * a.tone;
        }
        ControlModel::VelocityFan(m) => {
            let v = (velocity as i32 + m.focus_vel as i32 - 86).clamp(1, 127) as u8;
            a.amp = m.eval_contour(v, t * 1000.);
            a.tone = v as f32 / 127.;
        }
        ControlModel::Matrix(m) => {
            if s.n % ((fs * 0.12 / 32.).round().max(1.) as usize * 32) == 0 {
                s.random = noise(&mut s.seed);
            }
            let src = [
                decay(t, 0.4),
                sin(t * 1.65),
                ch.wheel,
                lp(&mut s.slew, s.random, 0.07),
            ];
            let mut out = m.base_values;
            for (k, val) in out.iter_mut().enumerate() {
                for (i, v) in src.iter().enumerate() {
                    *val += 0.46 * v * m.effective_depth(i, k);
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
            let [tone, space, drive, pitch] = if m.mode == 1 && !m.path.is_empty() {
                let (x, y) = m.eval_path(wrap(beats * 0.25 / m.time_bars()));
                let mut params = std::array::from_fn(|i| {
                    lerp(
                        lerp(m.corners[0][i], m.corners[1][i], x),
                        lerp(m.corners[2][i], m.corners[3][i], x),
                        y,
                    )
                });
                if m.lock_pitch {
                    params[3] = m.locked_pitch;
                }
                params
            } else {
                m.morphed_params()
            };
            a.tone = tone;
            a.echo = 0.45;
            a.mix = space;
            a.drive = drive;
            a.pitch = ((pitch - 0.5) * 0.5).exp2();
        }
        _ => {}
    }
    a.pitch *= (ch.bend * ch.bend_range / 12. + ch.wheel * 0.046 * sin(t * 5.3)).exp2();
    a.amp *= 1. + ch.pressure * 0.32 + s.pressure * 0.47;
    a.tone = (a.tone + ch.slide - 0.5 + 0.22 * s.pressure).clamp(0., 1.);
    a
}
impl Mod {
    fn follow(&mut self, other: Self) {
        lp(&mut self.amp, other.amp, 0.12);
        lp(&mut self.pitch, other.pitch, 0.12);
        lp(&mut self.tone, other.tone, 0.12);
        lp(&mut self.mix, other.mix, 0.12);
        lp(&mut self.pan, other.pan, 0.12);
        lp(&mut self.drive, other.drive, 0.12);
        lp(&mut self.echo, other.echo, 0.12);
    }
}

struct Frame<'a> {
    id: usize,
    p: &'a Patch,
    fs: f32,
    k: [f32; 4],
    input: [f32; 2],
    bank: &'a WaveBank,
    beat_step: f64,
}
impl Voice {
    fn sample(&mut self, frame: &Frame<'_>, m: Mod, channel: &Channel) -> f32 {
        let s = &mut self.s;
        let Frame {
            id,
            p,
            fs,
            k: [a, b, c, d],
            ..
        } = *frame;
        let controls = channel.controls;
        let cc = |i: usize, fallback: f32| {
            if controls[i] == 255 {
                fallback
            } else {
                controls[i] as f32 / 127.
            }
        };
        let select = |i: usize, choices: u8| {
            if controls[i] == 255 {
                0
            } else {
                (controls[i] as u16 * choices as u16 / 128) as u8
            }
        };
        let n = s.n;
        let t = n as f32 / fs;
        let f = (s.hz * m.pitch).clamp(8., 0.45 * fs);
        let osc = |phase: &mut f32, f: f32| {
            *phase = wrap(*phase + f / fs);
            *phase
        };
        let ramp = |x: f32, f: f32| 2. * x - 1. - blep(x, f / fs);
        let pulse = |x: f32, f: f32, width: f32| {
            let w = width.clamp(0.05, 0.95);
            (if x < w { 1. } else { -1. }) + blep(x, f / fs) - blep(wrap(x - w), f / fs)
        };
        let vowel =
            |bank: &mut [Filter; 3], x: f32, pos: f32, size: f32| vowel(bank, x, pos, size, fs);
        match id {
            1 | 2 | 9 | 59 | 69 | 93 | 101 | 102 | 107 => {
                let rnd = noise(&mut s.seed);
                let x = osc(&mut s.phases[0], f);
                let glottis = sin(x) * 0.35 - ramp(x, f) * 0.65;
                let tract = self.tube.as_mut();
                let raw = match id {
                    1 => {
                        let tract = tract.expect("initialized airway");
                        tract.shape(0.67 * a + 0.33 * m.tone, 0.06 + 0.94 * c, d);
                        tract.tick(glottis + b * rnd * 0.34)
                    }
                    2 => {
                        let mouth = (a + d * (m.tone - 0.45)).clamp(0., 1.);
                        let folds = glottis * (1. + b * 0.42 * sin(39. * t)) + rnd * c * 0.47;
                        let tract = tract.expect("initialized airway");
                        tract.shape(mouth, 0.5, c * 0.3);
                        tract.tick(folds)
                    }
                    9 => {
                        let voice = self.monk.as_mut().expect("initialized FOF voice");
                        voice.tick(f, a, b, c)
                            + d * 0.55 * self.history.tap(n, fs * (3955. / 24000.))
                    }
                    59 => {
                        let carrier = osc(&mut s.phases[1], f * (1. + c * 0.03 * sin(t * 5.3)));
                        let y = vowel(
                            &mut s.banks[0],
                            ramp(carrier, f),
                            a * 0.7 + 0.3 * m.tone,
                            0.73 + 0.51 * b,
                        );
                        y * (1. + d * sin(2. * carrier))
                    }
                    69 => {
                        let source = (sin(x) * (1. + 14. * c)).tanh();
                        let y = vowel(
                            &mut s.banks[0],
                            source,
                            0.18 + a * 0.55 + 0.27 * m.tone,
                            0.68 + d * 0.42,
                        );
                        y * (0.2 + decay(wrap(4. * t), 0.05 + b * 0.65))
                    }
                    93 => {
                        let trill = sin((4. + 22. * a) * t);
                        let hz = f * (1. + 1.2 * c * m.tone + 0.06 * b * trill);
                        let pressure = (0.28 + 0.50 * m.amp + 0.12 * trill).clamp(0., 1.4);
                        let coupling = cc(0, b * 0.62);
                        let offset = 0.02 + 0.14 * cc(1, c);
                        let delay = (fs * 0.00032 * cc(2, 0.49)).min(62.99);
                        let source =
                            s.bird
                                .tick(fs, hz, pressure, coupling, offset, 0.74 + 0.47 * d, delay);
                        let tract = s.filters[0].tick(source, hz, 3. + 6. * d, fs)[1];
                        (0.35 * source + 0.71 * tract + 0.02 * rnd) * (0.58 + 0.4 * trill)
                    }
                    101 => {
                        let click = decay(wrap(t * 3.5), 0.017) * rnd * c;
                        let tract = tract.expect("initialized airway");
                        tract.shape(0.68 * a + 0.32 * m.tone, b, d);
                        tract.tick(glottis * 0.38 + click * 1.3)
                    }
                    102 => {
                        let mut sum = 0.;
                        for j in 0..4 {
                            let ratio = [0.5, 1., 1.5, 2.][j];
                            let ph = if j == 0 {
                                osc(&mut s.bass, f * 0.5)
                            } else {
                                osc(
                                    &mut s.phases[j],
                                    f * ratio * (1. + c * 0.016 * sin((3.4 + j as f32 * 0.7) * t)),
                                )
                            };
                            let level = if j == 1 { 1. } else { 0.12 + b };
                            sum += level
                                * vowel(
                                    &mut s.banks[j],
                                    ramp(ph, ratio * f),
                                    a,
                                    0.82 + 0.12 * j as f32,
                                );
                        }
                        sum + d * 0.57 * self.history.tap(n, fs * (5101. / 24000.))
                    }
                    107 => {
                        let syll = wrap(t * (1.2 + 5. * c));
                        let mask = decay(syll, 0.12);
                        let v = 0.48 * a + 0.29 * m.tone + 0.23 * syll;
                        let excite =
                            glottis * (1. - mask) * (1. + 0.58 * d * sin(8. * t)) + b * rnd * mask;
                        vowel(&mut s.banks[0], excite, v, 1.08) + b * mask * 0.14 * rnd
                    }
                    _ => unreachable!(),
                };

                if matches!(id, 9 | 102) {
                    self.history.push(n, raw);
                }
                raw
            }
            10 | 11 | 19 | 20 | 22 | 31 | 62 | 72 | 77 | 91 => {
                let ph = osc(&mut s.phases[0], f);
                let v = match id {
                    10 => {
                        let modulator = osc(&mut s.phases[1], f * (1. + (a * 6.).round()));
                        let brass = sin(modulator + 0.26 * c * s.last);
                        s.last = lerp(brass, brass.max(0.), d);
                        let carrier = sin(ph + s.last * b * m.tone);
                        carrier + 0.51 * d * sin(2. * ph + b * brass * 0.18)
                    }
                    11 => {
                        let phase = osc(&mut s.phases[1], f * (0.5 + 6. * a));
                        let ping = sin(phase + s.last * d * 0.45);
                        s.last = ping;
                        let overtone = sin(phase * 2. + c * ping) * decay(t, 0.18 + b * 0.54);
                        sin(ph + (0.05 + b) * overtone * m.tone) + 0.38 * c * ping * decay(t, 0.6)
                    }
                    19 => {
                        let op = s.operators.tick(fs, f, [a, b, c, d], &channel.routes);
                        let blend = 0.2 + 0.5 * m.mix;
                        s.side += 0.1 * blend * (op[2] - op[5]);
                        lerp(op[5], op[2], blend)
                    }
                    20 => {
                        let mut sum = 0.;
                        let old = s.coupled;
                        for j in 0..8 {
                            let k = j as f32;
                            let phase = if j == 0 {
                                ph
                            } else {
                                let ratio = if j > 4 { 2. } else { 1. };
                                osc(&mut s.phases[j], f * ratio * (1. + 0.011 * a * (k - 3.5)))
                            };
                            s.coupled[j] = sin(phase + b * 0.32 * old[(j + 7) % 8]);
                            let weight = if j > 3 { c } else { 1. };
                            s.side += if j % 2 == 0 { 0.04 } else { -0.04 } * s.coupled[j] * weight;
                            sum += weight
                                * s.coupled[j]
                                * (1. + d * 0.51 * sin((0.23 + k * 0.071) * t));
                        }
                        sum * 0.24
                    }
                    22 => {
                        let y = osc(&mut s.phases[1], f * (1. + a * 3.));
                        let wave = sin(ph + 0.43 * sin(y + 0.32 * s.last));
                        let echo = self.history.tap(n, fs / f * (0.75 + d * 1.32));
                        s.last = (wave * (1. + b * 5.) + echo * 0.55).sin();
                        self.history.push(n, (s.last + c * 0.86 * echo).tanh());
                        s.last + c * echo
                    }
                    31 => {
                        let angle = osc(&mut s.phases[1], f * (1.5 + c * 3.1));
                        let transient = sin(angle + c * sin(3. * ph)) * decay(t, 0.032 + a * 0.138);
                        let bed = sin(ph + 0.33 * transient) + b * 0.47 * sin(2. * ph);
                        let chime = sin(5. * ph + 0.16 * sin(angle));
                        (bed + 0.41 * d * chime * decay(t, 0.34) + 0.33 * a * transient)
                            * decay(t, 0.57 + b)
                    }
                    62 => {
                        let divisions = (5. + a * 43.).round();
                        let step = (b * divisions).round();
                        let y = osc(&mut s.phases[1], f * (step / divisions).exp2());
                        lerp(
                            sin(ph + 0.39 * c * sin(y)),
                            pulse(ph, f, 0.1 + 0.76 * m.tone),
                            d,
                        ) + 0.52 * sin(y)
                    }
                    72 => {
                        let lfo = sin(t * (0.3 + c * 6.1));
                        let y = osc(&mut s.phases[1], f * 1.008);
                        let src =
                            0.67 * pulse(ph, f, 0.09 + a * 0.66 + 0.1 * lfo) + 0.44 * ramp(y, f);
                        let v = s.filters[0].tick(
                            src,
                            180. + 4300. * (0.54 * b + 0.46 * m.tone) + 300. * lfo,
                            1.2,
                            fs,
                        )[0];
                        v + d * 0.52 * self.history.tap(n, fs * (4429. / 24000.))
                    }
                    77 => {
                        let mod1 = osc(&mut s.phases[1], f * (2. + c * 4.1));
                        let tine = sin(ph
                            + 0.19 * (a + 0.11) * sin(mod1 + 0.19 * sin(3. * ph)) * decay(t, 0.37));
                        let tap = sin(2. * ph + 0.21 * sin(3. * ph + 0.26 * sin(mod1)))
                            * decay(t, 0.04 + b * 0.36);
                        let wood = sin(ph + 0.011 * noise(&mut s.seed)) * decay(t, 0.19);
                        tine + 0.56 * b * tap + d * wood
                    }
                    91 => {
                        let form = ((a * 4.) as u8).min(3);
                        let [x, y, z] = s
                            .chaos
                            .tick(form, 0.01 + 0.11 * b, a, fs)
                            .map(|x| x.clamp(-5., 5.));
                        let detune = 1. + c * 0.034 * y;
                        s.side += 0.07 * c * z * sin(ph);
                        if ph < f / fs {
                            s.phases[1] *= 1. - d;
                        }
                        let y = osc(&mut s.phases[1], f * detune);
                        sin(ph + 0.061 * x * sin(y)) + 0.38 * tri(y)
                    }
                    _ => unreachable!(),
                };

                if id == 72 {
                    self.history.push(n, v);
                }
                v
            }
            119 => s.apu.tick(fs, f, [a, b, c, d], m.tone),
            12 | 14 | 23 | 32 | 46 | 50 | 95 | 143 => {
                let mut f = f;
                if id == 12 {
                    f *= 1. + 0.42 * d * decay(t, 0.035 + 0.3 * d);
                }
                let x = osc(&mut s.phases[0], f);
                let y = osc(&mut s.phases[1], f * (1. + 0.033 * b));
                let sub = osc(&mut s.phases[2], 0.5 * f);
                match id {
                    12 => pulse(x, f, 0.13 + 0.64 * a) + b * ramp(y, f) + c * tri(sub),
                    14 => {
                        if n == 0 || (n as f64 * 4800. / fs as f64).fract() < 4800. / fs as f64 {
                            let bit = (s.shift ^ (s.shift >> 1)) & 1;
                            s.shift = (s.shift >> 1) | (bit << 14);
                        }
                        let hiss = (s.shift & 1) as f32 * 2. - 1.;
                        let sq = pulse(x, f, 0.08 + a * 0.47);
                        let triangle = (15. * tri(sub)).round() / 15.;
                        let mix = lerp(sq, triangle, b) + d * hiss * 0.56;
                        let steps = 2_f32.powf(8. - 6. * c);
                        (mix * steps).round() / steps
                    }
                    23 => {
                        let k = 0.064 + 0.39 * d * decay(t, 0.42);
                        let mut v = (lerp(pulse(x, f, 0.34), ramp(x, f), a) + 0.63 * ramp(y, f)
                            - 3.81 * c * s.last)
                            .tanh();
                        for stage in &mut s.ladder {
                            v = lp(stage, v, k).tanh();
                        }
                        s.last = v;
                        v
                    }
                    32 => {
                        let w = wrap(x * (1. + 3. * b));
                        let raw = lerp(pulse(x, f, 0.1 + a * 0.62), ramp(w, f * (1. + 3. * b)), c);
                        let chorus = self
                            .history
                            .tap(n, (278. + 61. * sin(t * 1.71)) * fs / 24000.);
                        s.side += 0.22 * d * chorus;
                        self.history.push(n, raw);
                        raw + 0.74 * d * chorus
                    }
                    46 => {
                        let sync = wrap(x * (1. + 4. * c));
                        let sig = pulse(x, f, 0.11 + 0.74 * a);
                        let rate = cc(0, (f * (1. + 4. * c) / 10000.).min(1.));
                        let ring = s.sid.ring(fs, sig, rate);
                        let raw = lerp(sig, ring, b) + 0.28 * tri(sync);
                        let steps = (76. - 71. * d).round();
                        let crushed = (raw * steps).round() / steps;
                        s.sid
                            .low(fs, crushed, 200. + cc(1, 0.64) * 11800., 0.42 + cc(2, 0.38))
                    }
                    50 => {
                        let mut mix = 0.;
                        for (j, phase) in s.phases[3..7].iter_mut().enumerate() {
                            let freq = f * (1. + (j as f32 - 1.5) * c * 0.019);
                            let component = ramp(osc(phase, freq), freq) * 0.31;
                            mix += component;
                            s.side += component * a * (j as f32 - 1.5) * 0.18;
                        }
                        let raw = lerp(pulse(x, f, 0.07 + b * 0.7), mix, a);
                        s.filters[0].tick(raw, 170. + 6500. * d * m.tone, 1.45, fs)[0]
                    }
                    95 => {
                        let tone = lerp(ramp(x, f), tri(y), a)
                            + 0.45 * pulse(y, f, 0.28 + 0.2 * sin(t * 0.71));
                        s.filters[0].tick(tone, 180. + 6200. * c * c, 0.57 + 3.1 * d, fs)[0]
                    }
                    143 => {
                        let src = pulse(x, f, 0.12 + a * 0.65) + 0.62 * ramp(y, f);
                        let [lo, _, hi] = s.filters[0].tick(
                            src,
                            130. + 3900. * decay(t, 0.18 + 1.3 * b),
                            0.59 + 3.4 * d,
                            fs,
                        );
                        if c < 0.5 {
                            lo + 2. * c * hi
                        } else {
                            (2. - 2. * c) * lo + hi
                        }
                    }
                    _ => unreachable!(),
                }
            }
            37 | 64 | 80 | 104 | 106 | 145 => {
                let i = n;
                let period = fs / f;
                let rnd = noise(&mut s.seed);
                match id {
                    37 => {
                        let mut sum = 0.;
                        for j in 1..=12 {
                            let h = j as f32;
                            let freq = f * h * (1. + 0.00017 * b * h * h).sqrt();
                            if freq < 0.46 * fs {
                                let env = decay(t * (1. + 0.31 * h), 0.4 + 3.2 * d);
                                sum += env
                                    * sin(osc(&mut s.phases[j], freq))
                                    * (0.7 + 0.3 * sin(t * freq * c * 0.002 + 0.25))
                                    / h.powf(0.55 + a);
                            }
                        }
                        sum + 0.7 * (1. - a) * decay(t, 0.04) * rnd
                    }
                    64 => {
                        let force =
                            lp(&mut s.tone, rnd, 0.1 + 0.78 * a) * decay(t, 0.004 + a * 0.009);
                        let mut sum = 0.;
                        for (k, string) in self.strings.iter_mut().enumerate() {
                            let string_freq = f * (1. + (k as f32 - 1.) * 0.0034);
                            sum += string.string(
                                i,
                                fs,
                                string_freq,
                                force + s.bridge * 0.004 * b,
                                0.12 + b * 0.53,
                                0.953 + 0.039 * c,
                            );
                        }
                        s.bridge = sum / 3.;
                        s.bridge + d * s.filters[0].tick(s.bridge, 3.04 * f, 15., fs)[1]
                    }
                    80 | 106 => {
                        let freq = if id == 80 {
                            f * (1. + b * 0.065 * sin(4.4 * t) * m.tone)
                        } else {
                            f
                        };
                        let excite = if id == 80 {
                            silk::StringLoop::excite(n, fs / freq, rnd, cc(0, a))
                        } else if t * f < 1. {
                            rnd
                        } else {
                            0.
                        };
                        self.pick.push(i, excite);
                        let input = excite - self.pick.tap(i, period * (0.05 + a * 0.43));
                        if id == 80 {
                            let line = &mut self.strings[0];
                            let main =
                                s.silk
                                    .tick(|j| line.tap(i, j as f32), fs / freq, freq, 1. - c);
                            line.push(i, input + main * 0.9995);
                            let mut sympathetics = 0.;
                            for k in 1..3 {
                                sympathetics += self.strings[k].string(
                                    i,
                                    fs,
                                    f * (1. + 0.5 * k as f32),
                                    main * d * 0.034,
                                    0.22,
                                    0.989,
                                );
                            }
                            self.silk_body
                                .as_mut()
                                .expect("initialized body")
                                .tick(main + sympathetics, cc(1, d))
                        } else {
                            let line = &mut self.strings[0];
                            line.string(i, fs, freq, input, 0.28, 0.993);
                            let pickups = self.pickups.as_mut().expect("initialized pickup");
                            let coils = guitar::coils(period, b, |delay| line.tap(i, delay));
                            // At the leftmost Double setting the neck-only
                            // rhythm switch engages. CC7 loads the cable.
                            pickups.configure(channel.volume, d, d, c < 0.05);
                            pickups.tick(coils, ((c - 0.05) / 0.95).clamp(0., 1.))
                        }
                    }
                    104 | 145 => {
                        let freq = f * (1. + 0.016 * (a - 0.5) + 0.018 * m.tone);
                        let tap = self.strings[0].tap(i, fs / freq - 0.3);
                        let wind = if let Some(return_path) = &mut self.jet {
                            if n % 8 == 0 {
                                return_path.set(
                                    freq as f64,
                                    fs as f64,
                                    8. / fs as f64,
                                    0.30 * d as f64,
                                );
                            }
                            c * return_path.process(rnd as f64) as f32
                        } else {
                            c * 0.65 * rnd
                        };
                        let mut energy = (0.1 + m.amp) * (0.45 + 0.42 * d);
                        if let Some(comb) = &mut self.comb {
                            let breath = s.breath.tick(
                                fs,
                                [
                                    1. + 199. * cc(0, 34. / 199.),
                                    1. + 499. * cc(1, 119. / 499.),
                                    cc(2, 0.8),
                                    1. + 299. * cc(3, 179. / 299.),
                                    cc(4, 0.6),
                                ],
                            );
                            let burst = rnd * decay(t, 0.006 + 0.022 * c);
                            let ring =
                                comb.tick(fs, freq, burst, 0.68 + 0.27 * cc(5, a), 0.23 + 0.62 * d);
                            energy *= breath * (1. + 0.16 * ring);
                        }
                        let jet =
                            energy * (0.02 + 0.2 * wind + 0.07 * sin(osc(&mut s.phases[0], freq)));
                        let reed = if id == 104 {
                            let film = s.film.tick(fs, tap, wind, b, m.tone, d);
                            (tap * (1.03 + 0.07 * a) + 0.30 * b * film.tanh() + jet).tanh()
                        } else {
                            let pressure = energy - 0.45 * tap;
                            let valve = (0.8 - b * 0.65 * pressure).clamp(0., 1.);
                            (tap * (0.99 + 0.18 * valve) + jet - 0.035 * pressure).tanh()
                        };
                        let filtered = lp(&mut s.tone, reed, 0.49 + 0.43 * m.tone);
                        self.strings[0].push(
                            i,
                            filtered - 0.16 * s.filters[1].tick(filtered, 48., 0.7, fs)[0],
                        );
                        tap
                    }
                    _ => unreachable!(),
                }
            }
            28 | 35 | 56 | 108 | 140 => {
                let variant = if let ControlModel::Variations(m) = &p.model {
                    if s.region_seed != m.selected_node().seed {
                        s.region_seed = m.selected_node().seed;
                        s.seed = s.region_seed;
                    }
                    m.selected_node().params
                } else {
                    [0.5; 4]
                };
                let [env, tuning, color, wobble] = variant;
                let rnd = noise(&mut s.seed);
                let f = f * ((tuning - 0.5) * 1.6).exp2();
                match id {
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
                        let width = (0.025 + 2.475 * b) * 0.001;
                        let pulse = if s.time < width {
                            (0.1 + 1.8 * s.velocity as f32 / 127.) * (0.15 + 0.85 * a)
                        } else {
                            0.
                        };
                        s.pulse.configure(fs, a, b);
                        let shaped = s.pulse.tick(pulse);
                        // Three regions of Clip select the native resonator.
                        let mode = if d < 0.15 {
                            kick::Mode::Linear
                        } else if d < 0.65 {
                            kick::Mode::Basic
                        } else {
                            kick::Mode::Bouncy
                        };
                        let frequency = (f * speed).clamp(30., 500.);
                        let damping = 0.0001 * 5000_f32.powf(1. - c);
                        s.resonator.set_filter(fs, frequency, 0.5, damping);
                        s.resonator.set_drive(mode, 0.2 + 0.6 * d, d);
                        let body = s.resonator.tick(shaped);
                        let noise = s.filters[0].tick(rnd, 1800. + a * 3400., 0.707, fs)[0];
                        let x = body
                            + noise * body.abs().powf((1. - b).powf(2.5) * 2. + 1.) * a * a * 0.14;
                        let tone = (300. + 2000. * a * a).min(0.45 * fs);
                        let c = 1. / (PI * tone / fs).tan();
                        let makeup = 10_f32.powf((3.5 + 14. * d.powf(2.5)) / 20.);
                        let feed = makeup * x / (1. + c);
                        let y = s.tone + feed;
                        s.tone = feed - y * (1. - c) / (1. + c);
                        s.time += speed / fs;
                        gain * y
                    }
                    35 | 56 => {
                        let speed = 0.51 + 2.76 * wobble;
                        let flutter = sin(t * speed);
                        let density = if id == 35 { d } else { a };
                        if n == 0 || rnd > 1. - ((0.0002 + density * 0.0025) * 24000. / fs) {
                            s.droplet = 1.;
                            s.drip_pitch = 0.85 + 3.1 * noise(&mut s.seed).abs();
                        }
                        s.droplet *= decay(1. / fs, 0.01 + 0.13 * env);
                        let drop = osc(&mut s.pitch, s.drip_pitch * f * (1. + s.droplet * 0.23));
                        if id == 35 {
                            let wind = s.filters[0].tick(
                                rnd,
                                90. + (color + 0.1) * f * (2. + flutter * c),
                                6.,
                                fs,
                            )[1];
                            let rain = rnd - lp(&mut s.air, rnd, 0.56);
                            rain * a * 0.21
                                + wind * b * (1. + 0.73 * c * flutter)
                                + 0.23 * d * s.droplet * sin(drop)
                        } else {
                            let mut cloud = 0.;
                            for k in 0..4 {
                                let r = [1., 1.47, 2.82, 4.13][k];
                                let freq = f
                                    * r
                                    * (1. + b * 0.09 * sin((0.12 + speed * 0.21) * t + k as f32));
                                cloud += s.filters[k].tick(
                                    rnd * 0.56 * c + s.droplet * sin(drop) * a,
                                    freq,
                                    10. + 36. * color,
                                    fs,
                                )[1];
                            }
                            (cloud + 0.16 * a * s.droplet * sin(drop))
                                * (1. + 0.68 * d * sin(t * 4.1))
                        }
                    }
                    108 => {
                        let [x, y, z] = self.pollinator.step();
                        let route = [x, y, z, (x - y) * 0.5];
                        let hz = std::array::from_fn(|j| {
                            f * (1. + b * (j as f32 - 1.5) * 0.018 + 0.016 * a * route[j])
                        });
                        let pw = route.map(|m| (0.25 + 0.5 * d + 0.22 * a * m).clamp(0.04, 0.96));
                        let (square, triangle) = s.osc_bank.tick(fs, hz, pw);
                        let mut mix = 0.;
                        for j in 0..4 {
                            let oscillator =
                                lerp(square[j], triangle[j], d) * (0.6 + 0.24 * route[j]);
                            mix += oscillator;
                            s.side += oscillator * (j as f32 - 1.5) * 0.075;
                        }
                        mix * 0.33
                    }
                    140 => {
                        let x = osc(&mut s.phases[0], f);
                        let strike = if t * f < 1. { rnd } else { 0. };
                        let pluck = self.strings[0].string(n, fs, f, strike, 0.23, 0.996);
                        let mut plate = 0.;
                        for (k, q) in [1., 1.52, 2.36, 4.9].iter().enumerate() {
                            plate += s.filters[k].tick(strike, f * q, 93., fs)[1];
                        }
                        let throat = vowel(&mut s.banks[0], ramp(x, f), m.tone, 1.);
                        let pm = sin(x + d * 0.67 * sin(3. * x));
                        a * pluck * 0.52 + plate * b * 6. + c * throat + 0.34 * pm
                    }
                    _ => unreachable!(),
                }
            }
            117 => {
                let ControlModel::Partials(model) = &p.model else {
                    return 0.;
                };
                let phase = osc(&mut s.phases[0], f);
                self.ranks.as_mut().expect("initialized IFFT").tick(
                    fs,
                    n,
                    f,
                    phase,
                    [a, b, c, d],
                    |i| {
                        if i >= model.partials().len() {
                            return 0.;
                        }
                        let mask = if model.is_partial_active(i) { 1. } else { 0.28 };
                        lerp(
                            model.partials()[i],
                            mask * model.contour()[i],
                            model.blend() * 0.65,
                        )
                    },
                )
            }
            6 | 38 | 96 | 105 | 109 => {
                if let ControlModel::Partials(partials) = &p.model {
                    additive(partials, &mut self.partials, s, frame, f, t)
                } else {
                    0.
                }
            }
            26 | 71 | 116 | 118 | 142 => {
                let pitch = if id == 142 {
                    ((a - 0.5) * 0.33).exp2()
                        * (1. + b * 0.027 * sin(1.73 * t) + c * 0.013 * sin(13.3 * t))
                } else {
                    1.
                };
                let ph = osc(&mut s.phases[0], f * pitch);
                let table = cycle(&p.wave, ph);
                let drawn = cycle(&frame.bank.shape, ph);
                let v = match id {
                    26 => {
                        let det = osc(&mut s.phases[1], f * (1. + 0.032 * b));
                        let other = cycle(&frame.bank.shape, det + c * 0.15 * sin(det));
                        s.side += 0.25 * a * (1. - a) * (table - other);
                        lp(&mut s.tone, lerp(table, other, a), 0.04 + d * 0.96)
                    }
                    71 | 118 => {
                        let offset = if id == 71 {
                            let div = if controls[1] == 255 || controls[1] == 0 {
                                None
                            } else {
                                Some((controls[1] - 1).min(23))
                            };
                            let lfo = s.lfo.tick(
                                fs,
                                d * 1.65,
                                frame.beat_step,
                                div,
                                select(0, 6),
                                5. * cc(4, 0.),
                            );
                            0.34 * lfo
                        } else {
                            sin(t * (0.21 + b * 3.)) * a * 0.5
                        };
                        let scan = (frame.bank.position + offset).clamp(0., 0.9999) * 16.;
                        let k = scan as usize;
                        let morph = lerp(
                            cycle(&frame.bank.cycles[k], ph),
                            cycle(&frame.bank.cycles[k + 1], ph),
                            scan.fract(),
                        );
                        if id == 71 {
                            let lum = 0.46 * table + 0.54 * morph;
                            let edge = lum - s.tone;
                            s.tone = lum;
                            let signal = ((lum + 1.6 * c * edge) * (1. + 5. * a)).tanh();
                            let cutoff = 80. + cc(5, (1. - b).powi(2)) * 14920.;
                            s.svf
                                .tick(fs, signal, cutoff, cc(3, 0.13 + 0.41 * c), select(2, 5))
                        } else {
                            0.64 * morph
                                + 0.42 * cycle(&p.wave, ph + c * 0.43)
                                + d * self.history.tap(n, 0.18 * fs) * 0.57
                        }
                    }
                    116 => {
                        let upper = osc(&mut s.phases[1], f * (1. + c * 0.022));
                        let lower = osc(&mut s.phases[2], f * (1. - c * 0.018));
                        let l = cycle(&frame.bank.shape, upper);
                        let r = cycle(&p.wave, lower);
                        let pair = l + r;
                        s.side += 0.18 * b * (l - r);
                        let folded =
                            ((lerp(table, drawn, a) + pair * b * 0.55) * (1. + 4.1 * d)).sin();
                        let cutoff = 120. + cc(0, 0.32 + 0.21 * a) * 11880.;
                        s.peak.tick(
                            fs,
                            folded,
                            cutoff,
                            cc(1, 0.32),
                            select(3, 3),
                            1 + select(2, 2),
                            1. + cc(4, d) * 3.,
                        )
                    }
                    142 => lerp(table, drawn, d),
                    _ => unreachable!(),
                };

                if id == 118 {
                    self.history.push(n, v);
                }
                v
            }
            103 => cloud(s, frame, f, t, &mut self.history),
            _ => 0.,
        }
    }
}
/// Fixed phase accumulators advance at audio rate. Changes of frequency and
/// partial contour are evaluated every 32 frames and gain is slewed per sample.
fn additive(
    m: &partials::Model,
    partials: &mut [Partial],
    s: &mut State,
    frame: &Frame<'_>,
    f: f32,
    t: f32,
) -> f32 {
    let Frame {
        id,
        k: [a, b, c, d],
        fs,
        input,
        ..
    } = *frame;
    let count = m.partials().len().min(partials.len());
    let mut sum = 0.;
    for (i, q) in partials[..count].iter_mut().enumerate() {
        let h = (i + 1) as f32;
        if s.n % 32 == 0 {
            let pos = i as f32 / count as f32;
            let mask = if m.is_partial_active(i) { 1. } else { 0.28 };
            let mut level = lerp(m.partials()[i], mask * m.contour()[i], m.blend() * 0.65);
            let freq = match id {
                38 => {
                    let x = (i % 6 + 1) as f32;
                    let y = (i / 6 + 1) as f32;
                    let ratio = 0.27 + 2. * a;
                    f * ((x * x + y * y * ratio) / (1. + ratio)).powf(0.55 + 0.45 * b)
                }
                96 => {
                    // Causal complex resonator at each note harmonic. Its
                    // magnitude follows the live input rather than a frozen FFT.
                    let projection = 2. * q.analysis[0].hypot(q.analysis[1]);
                    level = lerp(level, projection * 3., a);
                    f * (h + 0.045 * c * sin(0.36 * h))
                }
                105 => 0.5 * f * h,
                109 => f * h * (1. + b * 0.0008 * h * h),
                _ => f * h,
            };
            let tilt = match id {
                6 => a,
                96 => b,
                _ => 0.44,
            };
            let amp = level * h.powf(-0.1 - 1.1 * tilt);
            let weight = match id {
                6 => 1. + 0.62 * c * sin(0.19 * h + t * (0.7 + 0.2 * h)),
                38 => {
                    (0.12 + 0.88 * (PI * (0.02 + d * 0.88) * h).sin().abs())
                        * decay(t, (0.2 + 1.4 * (1. - c)) / (1. + pos * 3.))
                }
                96 => decay(t, 0.1 + 2.4 * d),
                109 => {
                    let held = t - a * pos.sqrt() * 1.74;
                    if held < 0. {
                        0.
                    } else {
                        (0.2 + 0.8 * (PI * (0.015 + d * 0.48) * h).sin().abs())
                            * decay(held, (0.09 + c * 1.3) / (1. + 0.06 * h))
                    }
                }
                _ => 1.,
            };
            q.target = if freq > fs * 0.46 { 0. } else { weight * amp };
            (q.ds, q.dc) = (TAU * freq / fs).sin_cos();
            let norm = q.sin * q.sin + q.cos * q.cos;
            if norm < 0.5 {
                (q.sin, q.cos) = (0.77 * h * h).sin_cos();
            } else {
                let scale = 1. / norm.sqrt();
                q.sin *= scale;
                q.cos *= scale;
            }
        }
        if id == 96 {
            let x = 0.5 * (input[0] + input[1]);
            lp(&mut q.analysis[0], q.sin * x, 65. / fs);
            lp(&mut q.analysis[1], q.cos * x, 65. / fs);
        }
        let mut sample = q.sin * lp(&mut q.gain, q.target, 0.038);
        if id == 105 {
            let octave = 2. * q.sin * q.cos;
            let upper = 2. * octave * (q.cos * q.cos - q.sin * q.sin);
            sample = sample * a;
            if f * h < fs * 0.46 {
                sample += octave * q.gain * (0.13 + b) * (1. + 0.05 * sin(t * 2.1));
            }
            if 2. * f * h < fs * 0.46 {
                sample += upper * q.gain * 0.64 * c;
            }
        }
        sum += sample;
        s.side += if i % 2 == 0 {
            sample * 0.19
        } else {
            -sample * 0.19
        };
        (q.sin, q.cos) = (q.sin * q.dc + q.cos * q.ds, q.cos * q.dc - q.sin * q.ds);
    }
    match id {
        6 => sum + b * lp(&mut s.air, noise(&mut s.seed), 0.03 + 0.93 * d) * 0.9,
        105 => {
            sum * (1. + 0.24 * d * sin(5.7 * t) + 0.08 * lp(&mut s.air, noise(&mut s.seed), 0.04))
        }
        _ => sum,
    }
}

/// Rolling reed grains with separate pan, pitch and read cursors. For upward
/// transposition reserve enough past audio to stay strictly causal.
fn cloud(s: &mut State, frame: &Frame<'_>, f: f32, t: f32, history: &mut Line) -> f32 {
    let Frame {
        fs,
        k: [a, b, c, d],
        p,
        ..
    } = *frame;
    let ControlModel::Grains(m) = &p.model else {
        return 0.;
    };
    let phase = wrap(s.phases[0] + f / fs);
    s.phases[0] = phase;
    let jet = (2. * phase - 1. - blep(phase, f / fs)) * (0.12 + b) + noise(&mut s.seed) * 0.7 * a;
    let source = s.filters[0].tick(jet, 1.03 * f, 2.1, fs)[1]
        + s.filters[1].tick(jet, (2.1 + 0.84 * sin(t * 1.64)) * f, 7., fs)[1];
    history.push(s.n, source);
    s.until_grain -= 1.;
    if s.until_grain <= 0. {
        let (start, end) = m.lens_time_range();
        s.until_grain += fs / m.rate_hz();
        let u = if m.mode() == 1 {
            0.5
        } else {
            0.5 + 0.45 * noise(&mut s.seed)
        };
        let interval = noise(&mut s.seed) * m.spread_semitones() * (0.12 + 0.88 * d);
        let step = (interval / 12.).exp2();
        let length = (fs * m.size_ms() * 0.001).round() as usize;
        if let Some(g) = s.particles.iter_mut().find(|g| g.age >= g.length) {
            let lag = (step - 1.).max(0.) * length as f32 + lerp(start, end, u) * 0.15 * fs + 2.;
            *g = Grain {
                age: 0,
                length,
                lag,
                step,
                gain: 0.2 + 0.25 * noise(&mut s.seed).abs(),
                pan: 0.73 * noise(&mut s.seed),
            };
        }
        if m.active() {
            s.seed = 1489;
        }
    }
    let mut y = source * (0.08 + c * 0.48);
    for g in &mut s.particles {
        if g.age >= g.length {
            continue;
        }
        let w = sin(0.5 * g.age as f32 / g.length as f32).powi(2);
        let grain = history.tap(s.n, g.lag) * g.gain * w;
        y += grain;
        s.side += g.pan * grain;
        g.age += 1;
        g.lag += 1. - g.step;
    }
    y
}

struct WaveBank {
    position: f32,
    shape: [f32; keyframes::WAVE_LEN],
    cycles: [[f32; keyframes::WAVE_LEN]; 17],
}
impl WaveBank {
    fn update(&mut self, id: usize, p: &Patch) {
        if let ControlModel::Keyframes(m) = &p.model {
            m.sample_frame_into(m.frame(), &mut self.shape);
            self.position = (m.frame() - 1) as f32 / 255.;
            if matches!(id, 71 | 118) {
                for (i, cycle) in self.cycles.iter_mut().enumerate() {
                    m.sample_frame_into(1 + 16 * i, cycle);
                }
            }
        }
    }
}

impl Voice {
    fn process(&mut self, frame: &Frame<'_>, ch: Channel, beat_step: f64) -> [f32; 2] {
        let fs = frame.fs;
        let model = &frame.p.model;
        let n = self.s.n;
        let t = (n as f64 / fs as f64) as f32;
        if n % 32 == 0 && !self.s.released {
            let beats = self.s.beats as f32;
            self.s.target = modulation(&mut self.s, ch, model, t, beats, fs);
            if n == 0 {
                self.s.motion = self.s.target;
            }
        }
        self.s.motion.follow(self.s.target);
        self.s.side = 0.;
        let m = self.s.motion;
        let mut x = self.sample(frame, m, &ch);
        let s = &mut self.s;
        match model {
            ControlModel::FilterRouting(route) => {
                let tap = self.history.tap(n, fs * route.comb_ms() * 0.001);
                let (top, bottom) = if route.paths_swapped() {
                    self.history.push(n, x);
                    let comb = lerp(x, tap, 0.5);
                    let after = if route.mode() == 0 { x } else { comb };
                    (
                        comb,
                        s.filters[1].tick(after, route.lowpass_hz(), 0.707, fs)[0],
                    )
                } else {
                    let top = s.filters[1].tick(x, route.lowpass_hz(), 0.707, fs)[0];
                    let after = if route.mode() == 0 { x } else { top };
                    self.history.push(n, after);
                    (top, lerp(after, tap, 0.5))
                };
                let mix = lerp(bottom, top, route.split());
                let gain = 10_f32.powf(route.output_db() / 20.);
                x = gain * s.filters[2].tick(mix, route.bandpass_hz(), 1.4, fs)[1];
            }
            ControlModel::Scenes(_) | ControlModel::Matrix(_) => {
                let dry = s.filters[3].tick(
                    (x * (1. + m.drive * 4.)).tanh(),
                    180. + m.tone * 8200.,
                    0.85,
                    fs,
                )[0];
                let d = fs * (0.05 + 0.27 * m.echo);
                let wet = self.bus.tap(n, d);
                let other = self.bus.tap(n, 0.78 * d);
                self.bus.push(n, dry + 0.45 * wet);
                x = dry + 0.35 * m.mix * (wet + other);
                s.side += 0.35 * m.mix * (wet - other);
            }
            _ => {}
        }
        // Reject DC before the stereo early reflections so the stereo field
        // remains stable when the pressure or oscillator duty cycle changes.
        x -= lp(&mut s.dc, x, 56. / fs);
        self.spatial.push(n, x);
        let width = 0.12 * (self.spatial.tap(n, 0.0067 * fs) - self.spatial.tap(n, 0.0121 * fs));
        let side = width + s.side;
        let pan = ch.pan + (1. - ch.pan.abs()) * (s.pan + 1.45 * (m.pan - 0.5));
        let pan = lp(&mut s.previous_pan, pan.clamp(-1., 1.), 0.03);
        let expression = ch.volume * ch.expression * if ch.soft { 0.55 } else { 1. };
        let attack = (t * 750.).min(1.);
        let level = lp(&mut s.gain, expression, 0.085);
        let mut release = 1.;
        if s.released {
            s.release = (s.release - s.release_step).max(0.);
            release = s.release * s.release;
            if let ControlModel::LoopEnvelope(ed) = model {
                let tail = if ed.loop_mode {
                    ed.points[ed.loop_end].time
                } else {
                    ed.points[ed.points.len() - 2].time
                };
                let base = ed.sample(tail);
                if base > 0.01 {
                    release = (ed.sample(lerp(4., tail, s.release)) / base).clamp(0., 1.)
                        * (s.release * 20.).min(1.);
                }
            }
            if s.release <= 0. {
                s.active = false;
            }
        }
        let gain = attack * release * level * (s.velocity as f32 / 127.).sqrt() * m.amp;
        s.n = s.n.wrapping_add(1);
        s.beats += beat_step;
        let pair = [
            (x + side) * gain * (1. - pan).sqrt(),
            (x - side) * gain * (1. + pan).sqrt(),
        ];
        // Hand over the old voice's final frame during the new attack.
        s.previous_sample = std::array::from_fn(|i| pair[i] + (1. - attack) * s.stolen[i]);
        s.previous_sample
    }
}

/// Prepared state for a single instrument. Voice assignment is oldest-release
/// first, then oldest held key. No audio history is shared across MIDI keys.
pub struct Live {
    id: usize,
    converter: Option<Box<gizmo::Stereo>>,
    tuning: [f32; 128],
    fs: f32,
    voices: Vec<Voice>,
    channels: [Channel; 16],
    beat_step: f64,
    target: [f32; 4],
    smooth: [f32; 4],
    serial: u32,
    bank: WaveBank,
    release_frames: f32,
    level: f32,
}
impl Live {
    pub fn new(id: usize, rate: f32, p: &Patch, _clip: &Arc<Vec<[f32; 2]>>, bpm: f32) -> Self {
        let fs = if rate.is_finite() {
            rate.clamp(8000., 384000.)
        } else {
            48000.
        };
        let converter = (id == 118).then(|| Box::new(gizmo::Stereo::new(fs)));
        let fs = if id == 118 {
            gizmo::SAMPLE_RATE as f32
        } else {
            fs
        };
        let count = match id {
            1 | 2 | 101 => 4,
            6 | 38 | 96 | 103 | 105 | 109 | 117 => 8,
            _ => 12,
        };
        // Fixed instrument trims leave the envelopes and velocity dynamics
        // intact. The filters and pickup models lose considerably more level
        // than oscillators at their factory settings.
        let level = match id {
            1 | 2 | 101 => 0.73,
            46 => 2.8,
            9 => 0.27,
            106 => 0.79,
            28 => 0.95,
            69 | 95 | 143 | 107 => 1.25,
            23 => 4.5,
            80 | 64 => 1.4,
            103 | 35 | 56 => 0.95,
            6 | 105 | 12 | 72 | 91 => 0.18,
            38 | 96 | 109 | 117 => 0.42,
            59 | 102 | 104 | 145 => 0.52,
            71 | 116 => 0.22,
            _ => 0.3,
        };
        let mut result = Self {
            id,
            converter,
            tuning: std::array::from_fn(|i| hz(i as u8)),
            fs,
            voices: (0..count).map(|i| Voice::new(id, fs, p.knobs, i)).collect(),
            channels: [Channel::default(); 16],
            beat_step: 0.,
            target: p.knobs,
            smooth: p.knobs,
            serial: 0,
            bank: WaveBank {
                position: 0.,
                shape: [0.; keyframes::WAVE_LEN],
                cycles: [[0.; keyframes::WAVE_LEN]; 17],
            },
            release_frames: 0.,
            level,
        };
        result.update(p, bpm);
        result
    }
    pub fn update(&mut self, p: &Patch, bpm: f32) {
        self.target = p
            .knobs
            .map(|x| if x.is_finite() { x.clamp(0., 1.) } else { 0. });
        self.beat_step = (if bpm.is_finite() {
            bpm.clamp(1., 960.)
        } else {
            120.
        }) as f64
            / (60. * self.fs as f64);
        self.release_frames = self.fs
            * match &p.model {
                ControlModel::LoopEnvelope(m) => (m.release_ms * 0.001).clamp(0.002, 5.),
                _ if matches!(self.id, 28 | 31 | 37 | 38 | 64 | 80 | 106 | 109 | 145) => 0.32,
                _ => 0.086,
            };
        self.bank.update(self.id, p);
        if self.id == 108 {
            for v in &mut self.voices {
                v.pollinator.set_controls(self.target[2], self.target[0]);
            }
        }
    }
    /// Imported frequencies affect subsequent notes. Zero marks an unmapped
    /// key. Invalid frequencies fall back to the standard MIDI tuning.
    pub fn set_tuning(&mut self, hz_table: &[f32; 128]) {
        self.tuning = std::array::from_fn(|i| {
            let f = hz_table[i];
            if f.is_finite() && f >= 0. {
                f
            } else {
                hz(i as u8)
            }
        });
    }
    pub fn midi(&mut self, msg: [u8; 3]) {
        let [status, key, value] = msg;
        let channel = (status & 15) as usize;
        let (key, value) = (key & 127, value & 127);
        let ch = &mut self.channels[channel];
        match status & 0xf0 {
            0x90 if value != 0 => {
                let tuned = self.tuning[key as usize];
                if tuned == 0. {
                    return;
                }
                let mut selected = 0;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.s.active {
                        selected = i;
                        break;
                    }
                    let a = &self.voices[selected].s;
                    if (v.s.released, v.s.n) > (a.released, a.n) {
                        selected = i;
                    }
                }
                self.serial = self.serial.wrapping_add(1);
                self.voices[selected].start(channel, key, value, self.serial, self.target, tuned);
            }
            0x80 | 0x90 => {
                // Repeated notes on a channel are released FIFO.
                if let Some(v) = self
                    .voices
                    .iter_mut()
                    .filter(|v| v.s.active && v.s.held && v.s.key == key && v.s.channel == channel)
                    .max_by_key(|v| v.s.n)
                {
                    v.s.held = false;
                    v.release_if_free(*ch, self.release_frames);
                }
            }
            0xa0 => {
                for v in &mut self.voices {
                    if v.s.key == key && v.s.channel == channel {
                        v.s.pressure = value as f32 / 127.;
                    }
                }
            }
            0xb0 => {
                let unit = value as f32 / 127.;
                match key {
                    1 => ch.wheel = unit,
                    6 if ch.rpn == [0, 0] => ch.bend_range = (value as f32).min(96.),
                    7 => ch.volume = unit,
                    10 => ch.pan = ((value as f32 - 64.) / 63.).clamp(-1., 1.),
                    11 => ch.expression = unit,
                    16..=30 | 80..=94 | 102..=107 if self.id == 19 => ch.routes.set(key, value),
                    16..=23 if matches!(self.id, 46 | 71 | 80 | 93 | 116 | 145) => {
                        ch.controls[(key - 16) as usize] = value
                    }
                    64 => ch.sustain = value >= 64,
                    66 => {
                        if ch.sostenuto != (value >= 64) {
                            ch.sostenuto = value >= 64;
                            for v in &mut self.voices {
                                if v.s.channel == channel {
                                    v.s.sostenuto = ch.sostenuto && v.s.held;
                                }
                            }
                        }
                    }
                    67 => ch.soft = value >= 64,
                    74 => ch.slide = unit,
                    100 => ch.rpn[1] = value,
                    101 => ch.rpn[0] = value,
                    120 | 123 => {
                        for v in &mut self.voices {
                            if v.s.channel == channel {
                                v.s.active = false;
                            }
                        }
                    }
                    121 => {
                        *ch = Channel::default();
                        for v in &mut self.voices {
                            if v.s.channel == channel {
                                v.s.sostenuto = false;
                                v.s.pressure = 0.;
                            }
                        }
                    }
                    _ => {}
                }
                for v in &mut self.voices {
                    if v.s.channel == channel {
                        v.release_if_free(*ch, self.release_frames);
                    }
                }
            }
            0xd0 => ch.pressure = key as f32 / 127.,
            0xe0 => ch.bend = ((key as f32 + 128. * value as f32) - 8192.) / 8192.,
            _ => {}
        }
    }
    pub fn tick(&mut self, p: &Patch, input: [f32; 2], _clip: &[[f32; 2]]) -> [f32; 2] {
        // Gizmo clocks its voice mixer at 44.1 kHz and reconstructs the
        // output at the host rate. Taking a prepared box moves one pointer.
        if let Some(mut dac) = self.converter.take() {
            let out = if self.voices.iter().any(|v| v.s.active) {
                dac.tick(|| self.render(p, input)).map(|x| x.clamp(-1., 1.))
            } else {
                dac.silence();
                [0.; 2]
            };
            self.converter = Some(dac);
            out
        } else {
            self.render(p, input)
        }
    }
    fn render(&mut self, p: &Patch, input: [f32; 2]) -> [f32; 2] {
        for (k, target) in self.smooth.iter_mut().zip(self.target) {
            lp(k, target, 240. / self.fs);
        }
        let frame = Frame {
            id: self.id,
            p,
            fs: self.fs,
            k: self.smooth,
            bank: &self.bank,
            beat_step: self.beat_step,
            input: input.map(|v| if v.is_finite() { v.clamp(-4., 4.) } else { 0. }),
        };
        let mut sum = [0.; 2];
        for voice in &mut self.voices {
            if voice.s.active {
                let pair = voice.process(&frame, self.channels[voice.s.channel], self.beat_step);
                if pair[0].is_finite() && pair[1].is_finite() {
                    sum[0] += pair[0];
                    sum[1] += pair[1];
                } else {
                    voice.s.active = false;
                }
            }
        }
        sum.map(|x| (x * self.level).tanh())
    }
    pub fn pop_midi(&mut self) -> Option<[u8; 3]> {
        None
    }
}
