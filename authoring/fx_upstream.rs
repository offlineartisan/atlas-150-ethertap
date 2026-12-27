//! Standalone stereo DSP for Atlas 078 and 087.
//!
//! Adapted from WetDelay and WetReverb, Copyright (c) 2026 Ronald Klarenbeek
//! (Yonie), MIT. See evidence/parity/fx-notices.md for license text and
//! evidence/parity/fx.md for pinned references and differential tests.

use std::array::from_fn;
use std::f64::consts::TAU;
type Pair = [f32; 2];

// Equivalent to a seeded std::mt19937 plus libstdc++'s uniform_real_distribution<float>.
// Twist one word at a time to bound the work at a sample boundary.
struct Dither {
    words: [u32; 624],
    at: usize,
}
impl Dither {
    fn new() -> Self {
        let mut words = [5498u32; 624];
        for i in 1..624 {
            let p = words[i - 1];
            words[i] = 1812433253u32
                .wrapping_mul(p ^ (p >> 30))
                .wrapping_add(i as u32);
        }
        Self { words, at: 0 }
    }
    fn unit(&mut self) -> f32 {
        let i = self.at;
        self.at = (i + 1) % 624;
        let joined = (self.words[i] & 0x80000000) | (self.words[self.at] & 0x7fffffff);
        let mut y = self.words[(i + 397) % 624]
            ^ (joined >> 1)
            ^ ((0u32.wrapping_sub(joined & 1)) & 0x9908b0df);
        self.words[i] = y;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        2. * ((y as f32 / 4294967296.).min(1f32.next_down())) - 1.
    }
    fn convert(&mut self, x: f32, bias: f32) -> f32 {
        let noise = (self.unit() + self.unit()) * (0.5 / 4096.);
        ((2. * x + noise) * 4096. + bias).floor() / 8192.
    }
}

fn coefficient(freq: f64, sr: f64, room: bool) -> Pair {
    let a = (-TAU * freq / sr).exp();
    if room {
        let k = (1. - a) as f32;
        [k, 1. - k]
    } else {
        let k = a as f32;
        [1. - k, k]
    }
}
fn lp(z: &mut f32, x: f32, [a, b]: Pair) -> f32 {
    *z = a * x + b * *z;
    *z
}

// A continuous two-phase converter. Unlike the reference's block-local
// resamplers this carries fractional samples across arbitrary host boundaries.
struct Converter {
    anti_alias: Pair,
    reconstruct: Pair,
    last: Pair,
    ratio: f64,
    down: f64,
    up: f64,
    previous: Pair,
    queue: [Pair; 8],
    head: usize,
    len: usize,
    coeff: Pair,
}
impl Converter {
    fn new(rate: f32, room: bool) -> Self {
        Self {
            anti_alias: [0.; 2],
            reconstruct: [0.; 2],
            last: [0.; 2],
            ratio: 24000. / rate.clamp(8000., 384000.) as f64,
            down: 0.,
            up: 0.,
            previous: [0.; 2],
            queue: [[0.; 2]; 8],
            head: 0,
            len: 0,
            coeff: coefficient(10000., rate as f64, room),
        }
    }
    fn tick(&mut self, x: Pair, mut process: impl FnMut(Pair) -> Pair) -> Pair {
        let filtered: Pair = from_fn(|i| lp(&mut self.anti_alias[i], x[i], self.coeff));
        // 8 kHz is the lowest supported host rate, hence <= 3 steps.
        while self.down < 1. {
            let s = from_fn(|i| self.last[i] + self.down as f32 * (filtered[i] - self.last[i]));
            let sample = process(s);
            if self.len < self.queue.len() {
                self.queue[(self.head + self.len) & 7] = sample;
                self.len += 1;
            }
            self.down += 1. / self.ratio;
        }
        self.down -= 1.;
        self.last = filtered;
        let current = if self.len == 0 {
            self.previous
        } else {
            self.queue[self.head]
        };
        let out = from_fn(|i| {
            let s = self.previous[i] + self.up as f32 * (current[i] - self.previous[i]);
            lp(&mut self.reconstruct[i], s, self.coeff)
        });
        self.up += self.ratio;
        while self.up >= 1. {
            if self.len > 0 {
                self.previous = self.queue[self.head];
                self.head = (self.head + 1) & 7;
                self.len -= 1;
            }
            self.up -= 1.;
        }
        out
    }
}

struct Delay {
    memory: Vec<Pair>,
    at: usize,
    hp: Pair,
    last: Pair,
    lp: Pair,
    high: f32,
    low: Pair,
    time: usize,
    tapped: Option<usize>,
    feedback: Pair,
}
impl Delay {
    fn new() -> Self {
        Self {
            memory: vec![[0.; 2]; 48000],
            at: 0,
            hp: [0.; 2],
            last: [0.; 2],
            lp: [0.; 2],
            high: coefficient(80., 24000., false)[1],
            low: coefficient(9000., 24000., false),
            time: 480,
            tapped: None,
            feedback: [0.; 2],
        }
    }
    fn tick(&mut self, x: Pair, extra: Pair, regen: f32, dither: &mut Dither) -> Pair {
        let lag = self.tapped.unwrap_or(self.time);
        let raw = self.memory[(self.at + 48000 - lag) % 48000];
        self.memory[self.at] = from_fn(|i| (x[i] + regen * self.feedback[i]).clamp(-16., 16.));
        self.at = (self.at + 1) % 48000;
        self.feedback = from_fn(|i| {
            let s = raw[i] + 0.01 * raw[1 - i] + extra[i];
            self.hp[i] = self.high * (self.hp[i] + s - self.last[i]);
            self.last[i] = s;
            dither.convert(lp(&mut self.lp[i], self.hp[i], self.low), 0.5)
        });
        self.feedback
    }
}

struct Line {
    ring: Vec<f32>,
    at: usize,
    lag: usize,
    z: f32,
}
impl Line {
    fn new(n: usize) -> Self {
        Self {
            ring: vec![0.; n],
            at: 0,
            lag: 1,
            z: 0.,
        }
    }
    fn read(&self, lag: usize) -> f32 {
        let n = self.ring.len();
        let i = self.at + n - lag;
        self.ring[if i >= n { i - n } else { i }]
    }
    fn write(&mut self, s: f32) {
        self.ring[self.at] = s;
        self.at += 1;
        if self.at == self.ring.len() {
            self.at = 0;
        }
    }
    fn comb(&mut self, x: f32, feedback: f32, damp: f32) -> f32 {
        let y = self.read(self.lag);
        self.z = damp * y + (1. - damp) * self.z;
        let v = x + self.z * feedback;
        self.write(if v.abs() < 4. { v } else { 0. });
        y
    }
    fn allpass(&mut self, x: f32, feedback: f32) -> f32 {
        let y = -feedback * x + self.read(self.lag);
        self.write(x + feedback * y);
        y
    }
}

const PRIMES: [u32; 30] = [
    31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131,
    137, 139, 149, 151, 157, 163, 167, 173,
];
// Predelay, damping, comb count, feedback, diffusion, early/late gain, base delay.
const ROOMS: [(f32, f32, usize, f32, f32, f32, f32, f32); 5] = [
    (17., 7500., 4, 0.62, 0.64, 0.26, 0.33, 7.),
    (0., 7100., 8, 0.77, 0.75, 0.10, 0.55, 8.5),
    (25., 7500., 10, 0.82, 0.72, 0.22, 0.39, 18.),
    (36.5, 7000., 10, 0.91, 0.75, 0.15, 0.66, 25.),
    (65., 9500., 12, 0.91, 0.78, 0.20, 0.60, 32.),
];
const EARLY: [&[(f32, Pair)]; 5] = [
    &[
        (3.1, [0.40, 0.34]),
        (7.3, [0.33, 0.38]),
        (11.7, [0.28, 0.25]),
        (16.1, [0.21, 0.24]),
        (19.8, [0.15, 0.13]),
        (24.3, [0.09, 0.11]),
    ],
    &[
        (1.7, [0.36, 0.33]),
        (4.3, [0.34, 0.36]),
        (7.9, [0.31, 0.29]),
        (11.3, [0.28, 0.31]),
        (16.7, [0.24, 0.22]),
    ],
    &[
        (8.3, [0.36, 0.30]),
        (15.7, [0.30, 0.34]),
        (22.1, [0.25, 0.22]),
        (29.9, [0.20, 0.24]),
        (37.3, [0.16, 0.14]),
        (44.7, [0.11, 0.13]),
        (53.1, [0.07, 0.06]),
    ],
    &[
        (12.1, [0.32, 0.26]),
        (21.7, [0.28, 0.31]),
        (31.3, [0.23, 0.20]),
        (41.9, [0.19, 0.22]),
        (52.7, [0.15, 0.13]),
        (61.3, [0.11, 0.13]),
        (71.9, [0.07, 0.06]),
        (79.3, [0.04, 0.05]),
    ],
    &[
        (15.3, [0.28, 0.22]),
        (31.7, [0.24, 0.27]),
        (49.1, [0.19, 0.16]),
        (63.9, [0.14, 0.17]),
        (78.3, [0.09, 0.07]),
        (91.7, [0.05, 0.06]),
    ],
];
struct RoomSide {
    pre: Line,
    combs: [Line; 12],
    all: [Line; 4],
    lp: f32,
    hp: f32,
}
impl RoomSide {
    fn new(ch: usize) -> Self {
        Self {
            pre: Line::new(3000),
            combs: from_fn(|_| Line::new(15000)),
            all: from_fn(|i| {
                let mut line = Line::new(256);
                let ms = PRIMES[(i * 11 + 7) % 30] as f32 * 0.05 + 0.3;
                line.lag = (ms as f64 * 24.) as usize + ch;
                line
            }),
            lp: 0.,
            hp: 0.,
        }
    }
}
struct Room {
    sides: [RoomSide; 2],
    early: Line,
    taps: [f32; 8],
    pattern: usize,
    count: usize,
    damping: f32,
    diffuse: f32,
    gains: [f32; 12],
    levels: [f32; 12],
    blend: Pair,
    high: Pair,
    low: Pair,
}
impl Room {
    fn new() -> Self {
        Self {
            sides: from_fn(RoomSide::new),
            early: Line::new(2400),
            taps: [0.; 8],
            pattern: 0,
            count: 0,
            damping: 0.,
            diffuse: 0.,
            gains: [0.; 12],
            levels: [1.; 12],
            blend: [0.; 2],
            high: coefficient(80., 24000., true),
            low: coefficient(6000., 24000., true),
        }
    }
    fn setup(
        &mut self,
        program: usize,
        size: f32,
        damping: f32,
        offset_ms: f32,
        tail: bool,
        trims: [[f32; 2]; 5],
    ) {
        let (pre, hf, count, feedback, diffuse, early, late, base) = ROOMS[program];
        self.pattern = program;
        self.count = count;
        self.diffuse = diffuse;
        self.blend = [if tail { 0. } else { early }, late];
        self.damping =
            coefficient((hf * damping).min(10000.) as f64, 24000., true)[0].clamp(0.02, 0.98);
        for (ch, state) in self.sides.iter_mut().enumerate() {
            state.pre.lag = (((pre + offset_ms) as f64 * 24.) as usize).clamp(1, 2880) + ch;
            for (i, line) in state.combs[..count].iter_mut().enumerate() {
                let ms = base * size + PRIMES[(i * 7 + 3) % 30] as f32 * 0.25 * (i + 1) as f32;
                let f = if ch == 1 { ms * 1.01 } else { ms };
                line.lag = ((f as f64 * 24.) as usize).clamp(10, 14999);
                let pos = i as f32 * 4. / (count - 1) as f32;
                let [time, level] = from_fn(|k| {
                    let left = trims[pos.floor() as usize][k];
                    let right = trims[pos.ceil() as usize][k];
                    left + pos.fract() * (right - left)
                });
                self.gains[i] = if time == 1. && size == 1. {
                    feedback
                } else {
                    feedback.powf(1. / (time * size)).min(0.98)
                };
                self.levels[i] = level;
            }
        }
    }
    fn tick(&mut self, x: Pair, dither: &mut Dither) -> Pair {
        let pre: Pair = from_fn(|i| {
            let line = &mut self.sides[i].pre;
            line.write(x[i]);
            line.read(line.lag)
        });
        let mono = (pre[0] + pre[1]) * 0.5;
        self.early.write(mono);
        let mut er = [0.; 2];
        for (i, &(ms, gain)) in EARLY[self.pattern].iter().enumerate() {
            let s = self.early.read((ms as f64 * 24.) as usize);
            let coeff = 0.95 - 0.05 * i as f32;
            let v = lp(&mut self.taps[i], s, [coeff, 1. - coeff]);
            er[0] += v * gain[0];
            er[1] += v * gain[1];
        }
        from_fn(|i| {
            let state = &mut self.sides[i];
            let mut late = 0.;
            for (j, line) in state.combs[..self.count].iter_mut().enumerate() {
                late += line.comb(mono, self.gains[j], self.damping) * self.levels[j];
            }
            late /= self.count as f32 * 1.5;
            for line in &mut state.all {
                late = line.allpass(late, self.diffuse);
            }
            late = lp(&mut state.lp, late.clamp(-4., 4.), self.low);
            let v = self.blend[0] * er[i] + self.blend[1] * late;
            // WetReverb deliberately stores the difference here. WetDelay
            // uses the conventional high-pass with separate input history.
            state.hp = v - (self.high[0] * v + self.high[1] * state.hp);
            dither.convert((5. * state.hp).clamp(-2., 2.), 0.)
        })
    }
}

enum Device {
    Delay(Delay),
    Reverb(Box<Room>),
}

pub struct Rack {
    converter: Converter,
    engine: Device,
    dither: Dither,
}
impl Rack {
    pub fn new(rate: f32, room: bool) -> Self {
        let engine = if room {
            Device::Reverb(Box::new(Room::new()))
        } else {
            Device::Delay(Delay::new())
        };
        Self {
            converter: Converter::new(rate, room),
            engine,
            dither: Dither::new(),
        }
    }
    pub fn delay(&mut self, program: usize) {
        if let Device::Delay(d) = &mut self.engine {
            d.time = [480, 960, 1920, 2880, 5280, 9599][program.min(5)];
        }
    }
    pub fn tap(&mut self, ms: Option<usize>) {
        if let Device::Delay(d) = &mut self.engine {
            d.tapped = ms.map(|v| (v.clamp(100, 2000) * 24).min(47999));
        }
    }
    pub fn reverb(
        &mut self,
        program: usize,
        size: f32,
        damping: f32,
        offset_ms: f32,
        tail: bool,
        trims: [[f32; 2]; 5],
    ) {
        if let Device::Reverb(r) = &mut self.engine {
            r.setup(program.min(4), size, damping, offset_ms, tail, trims);
        }
    }
    pub fn tick(&mut self, x: Pair, regen: f32, mut taps: impl FnMut(Pair) -> Pair) -> Pair {
        self.converter.tick(x, |s| match &mut self.engine {
            Device::Delay(d) => d.tick(s, taps(s), regen, &mut self.dither),
            Device::Reverb(r) => r.tick(s, &mut self.dither),
        })
    }
}
/// WetReducer native kernel. Copyright (c) 2026 Ronald Klarenbeek (Yonie), MIT.
/// The tracker follows the mid signal. Delayed side information and the audio
/// outside the selected bands always pass through the two separate dry paths.
pub mod reducer {
    use std::array::from_fn;
    use std::f64::consts::{SQRT_2, TAU};
    type Stereo = [f32; 2];
    type Complex = [f64; 2];
    pub const LATENCY: usize = 8192;
    const MAX_WINDOW: usize = 2 * LATENCY;
    const NOTES: usize = 256;
    const HISTORY: usize = 751; // 500ms at 384k / 256 samples, rounded up to odd.
    const BANDS: usize = 5;
    const VOICES: usize = 8;
    const ROOTS: [f64; 4] = [110., 493.8833, 2093.0045, 6271.927];

    fn hz(note: i32) -> f64 {
        440. * 2f64.powf((note as f64 - 69.) / 12.)
    }
    fn blep(t: f64, dt: f64) -> f64 {
        if t < dt {
            let u = t / dt;
            u + u - u * u - 1.
        } else if t > 1. - dt {
            let u = (t - 1.) / dt;
            u * u + u + u + 1.
        } else {
            0.
        }
    }

    #[derive(Default, Clone, Copy)]
    struct LR4 {
        coeff: [f64; 4],
        z: [[f64; 2]; 2],
    }
    impl LR4 {
        fn set(&mut self, f: f64, sr: f64, high: bool) {
            let (s, c) = (TAU * f / sr).sin_cos();
            let alpha = s / SQRT_2;
            let a0 = 1. + alpha;
            let v = if high { 1. + c } else { 1. - c };
            self.coeff = [
                v / 2. / a0,
                if high { -v / a0 } else { v / a0 },
                -2. * c / a0,
                (1. - alpha) / a0,
            ];
        }
        fn tick(&mut self, mut x: f64) -> f64 {
            let [b0, b1, a1, a2] = self.coeff;
            for z in &mut self.z {
                let y = b0 * x + z[0];
                z[0] = b1 * x - a1 * y + z[1];
                z[1] = b0 * x - a2 * y;
                x = y;
            }
            x
        }
    }
    #[derive(Default)]
    struct Splitter {
        filters: [[LR4; 2]; 6],
        low: bool,
        high: bool,
    }
    impl Splitter {
        fn set(&mut self, sr: f64, f: [f64; 6], low: bool, high: bool) {
            self.low = low;
            self.high = high;
            for (pair, edge) in self.filters.iter_mut().zip(f) {
                pair[0].set(edge, sr, false);
                pair[1].set(edge, sr, true);
            }
        }
        fn split(&mut self, mut x: f64) -> ([f64; BANDS], f64) {
            let mut out = [0.; BANDS];
            let mut pass = 0.;
            for i in 0..4 {
                out[i] = self.filters[i + 1][0].tick(x);
                x = self.filters[i + 1][1].tick(x);
            }
            out[4] = x;
            if self.low {
                pass += self.filters[0][0].tick(out[0]);
                out[0] = self.filters[0][1].tick(out[0]);
            }
            if self.high {
                pass += self.filters[5][1].tick(out[4]);
                out[4] = self.filters[5][0].tick(out[4]);
            }
            (out, pass)
        }
    }

    // Hann windows, bit reversal and the stage roots for every supported FFT
    // size are built once. Moving an edge selects an existing plan immediately.
    struct Plan {
        hann: Vec<f64>,
        indices: Vec<usize>,
        roots: Vec<Complex>,
    }
    fn product([x, y]: Complex, [a, b]: Complex) -> Complex {
        [x * a - y * b, x * b + y * a]
    }
    impl Plan {
        fn new(n: usize) -> Self {
            let mut roots = vec![[0.; 2]; n];
            let mut half = 1;
            while half < n {
                let (s, c) = (-TAU / (2 * half) as f64).sin_cos();
                let mut w = [1., 0.];
                for root in &mut roots[half..2 * half] {
                    *root = w;
                    w = product(w, [c, s]);
                }
                half *= 2;
            }
            Self {
                hann: (0..n)
                    .map(|i| 0.5 - 0.5 * (TAU * i as f64 / (n - 1) as f64).cos())
                    .collect(),
                indices: (0..n)
                    .map(|i| i.reverse_bits() >> (usize::BITS - n.ilog2()))
                    .collect(),
                roots,
            }
        }
        fn fft(&self, buf: &mut [Complex], input: &[f64], start: usize) {
            let n = self.hann.len();
            for (i, &index) in self.indices.iter().enumerate() {
                buf[index] = [input[(start + i) & (input.len() - 1)] * self.hann[i], 0.];
            }
            let mut half = 1;
            while half < n {
                let roots = &self.roots[half..half * 2];
                for block in buf[..n].chunks_exact_mut(half * 2) {
                    let (left, right) = block.split_at_mut(half);
                    for ((u, v), w) in left.iter_mut().zip(right).zip(roots) {
                        let [a, b] = product(*v, *w);
                        *v = [u[0] - a, u[1] - b];
                        *u = [u[0] + a, u[1] + b];
                    }
                }
                half *= 2;
            }
        }
    }

    struct Voice {
        notes: Vec<u8>,
        histogram: [u16; NOTES],
        head: usize,
        len: usize,
        held: i32,
        phase: f64,
        freq: f64,
        aim: f64,
        weight: f64,
        target: f64,
    }
    impl Voice {
        fn new() -> Self {
            Self {
                notes: vec![0; HISTORY],
                histogram: [0; NOTES],
                head: 0,
                len: 0,
                held: -1,
                phase: 0.,
                freq: 0.,
                aim: 0.,
                weight: 0.,
                target: 0.,
            }
        }
        fn follow(&mut self, note: usize, weight: f64, hold: usize) {
            while self.len >= hold {
                self.histogram[self.notes[self.head] as usize] -= 1;
                self.head = (self.head + 1) % HISTORY;
                self.len -= 1;
            }
            self.notes[(self.head + self.len) % HISTORY] = note as u8;
            self.histogram[note] += 1;
            self.len += 1;
            let mut rank = (self.len / 2) as u16;
            for (i, &n) in self.histogram.iter().enumerate() {
                if rank < n {
                    self.held = i as i32 - 64;
                    break;
                }
                rank -= n;
            }
            self.aim = hz(self.held);
            if self.freq <= 0. || self.weight < 0.01 {
                self.freq = self.aim
            }
            self.target = weight;
        }
        fn tick(&mut self, sr: f64, shape: f64, glide: f64, fade: f64) -> f64 {
            self.weight += (self.target - self.weight) * fade;
            if self.weight < 1e-5 || self.freq <= 0. {
                return 0.;
            }
            self.freq += (self.aim - self.freq) * glide;
            let dt = self.freq / sr;
            self.phase = (self.phase + dt).fract();
            let sine = (TAU * self.phase).sin() * SQRT_2;
            let square = if self.phase < 0.5 { 1. } else { -1. };
            let square = square + blep(self.phase, dt) - blep((self.phase + 0.5).fract(), dt);
            self.weight * ((1. - shape) * sine + shape * square)
        }
    }

    struct Tracker {
        samples: Vec<f64>,
        write: usize,
        age: usize,
        low: f64,
        high: f64,
        index: usize,
        voices: [Voice; VOICES],
        level: f64,
        target: f64,
        step: f64,
    }
    struct Tracking {
        rate: f64,
        fast: bool,
        voices: usize,
        fade: f64,
    }
    impl Tracker {
        fn new() -> Self {
            Self {
                samples: vec![0.; 4 * MAX_WINDOW],
                write: 0,
                age: 0,
                low: 0.,
                high: 0.,
                index: 0,
                voices: from_fn(|_| Voice::new()),
                level: 0.,
                target: 0.,
                step: 0.,
            }
        }
        fn edges(&mut self, sr: f64, low: f64, high: f64) {
            self.low = low;
            self.high = high;
            let n = ((8. * sr / low.max(20.)) as usize)
                .next_power_of_two()
                .clamp(2048, MAX_WINDOW);
            let index = (n / 2048).ilog2() as usize;
            if self.index != index {
                self.index = index;
                self.age = 0;
            }
        }
        fn analyse(&mut self, c: &Tracking, plan: &Plan, buf: &mut [Complex], hop: usize) {
            let window = plan.hann.len();
            let centre = self.write + self.samples.len() - LATENCY;
            plan.fft(buf, &self.samples, centre - window / 2);
            let k0 = ((self.low * window as f64 / c.rate) as usize).max(1);
            let k1 = ((self.high * window as f64 / c.rate) as usize + 1).min(window / 2 - 2);
            let mut notes = [0f64; NOTES];
            let mag = |k: usize| buf[k][0].hypot(buf[k][1]);
            for k in k0..=k1 {
                let m = mag(k);
                if m <= 0. || m <= mag(k - 1) || m < mag(k + 1) {
                    continue;
                }
                let [a, b, d] = [mag(k - 1), m, mag(k + 1)].map(|x| (x + 1e-12).ln());
                let denom = a - 2. * b + d;
                let delta = if denom.abs() > 1e-12 {
                    0.5 * (a - d) / denom
                } else {
                    0.
                };
                let f = ((k as f64 + delta) * c.rate / window as f64).max(1.);
                let note = (69. + 12. * (f / 440.).log2()).round() as i32;
                let key = (note + 64).clamp(0, NOTES as i32 - 1) as usize;
                notes[key] = notes[key].max(m);
            }
            // Keep only the strongest eight peaks. Within 12 dB of the leader
            // the lowest notes win, then each takes the nearest unused voice.
            let mut peaks = [(0usize, 0f64); VOICES];
            for (key, m) in notes.into_iter().enumerate() {
                if m <= peaks[7].1 {
                    continue;
                }
                let mut pos = 7;
                while pos > 0 && m > peaks[pos - 1].1 {
                    peaks[pos] = peaks[pos - 1];
                    pos -= 1
                }
                peaks[pos] = (key, m);
            }
            let threshold = peaks[0].1 * 0.25;
            let n = peaks
                .iter()
                .take_while(|p| p.1 > 0. && p.1 >= threshold)
                .count();
            peaks[..n].sort_unstable_by_key(|p| p.0);
            let selected = &peaks[..n.min(c.voices)];
            let power = selected.iter().fold(0., |sum, p| sum + p.1 * p.1);
            let norm = if power > 0. { 1. / power.sqrt() } else { 0. };
            let mut used = [false; VOICES];
            let duration = if c.fast { 0.05 } else { 0.5 };
            let hold = ((duration * c.rate / hop as f64) as usize | 1).min(HISTORY);
            for &(key, mag) in selected {
                let mut best = 0;
                let mut cost = i32::MAX;
                for (i, v) in self.voices[..c.voices].iter().enumerate() {
                    if used[i] {
                        continue;
                    }
                    let distance = if v.held < 0 || v.target <= 0. {
                        48
                    } else {
                        (v.held - (key as i32 - 64)).abs()
                    };
                    if distance < cost {
                        best = i;
                        cost = distance
                    }
                }
                used[best] = true;
                self.voices[best].follow(key, mag * norm, hold);
            }
            for (v, assigned) in self.voices.iter_mut().zip(used) {
                if !assigned {
                    v.target = 0.
                }
            }
            let span = if c.fast { hop } else { 8 * hop };
            let mut sum = 0.;
            for i in centre - span / 2..centre + span / 2 {
                let v = self.samples[i & (self.samples.len() - 1)];
                sum += v * v;
            }
            self.target = (sum / span as f64).sqrt();
            self.step = (self.target - self.level) / hop as f64;
        }
        fn tick(
            &mut self,
            c: &Tracking,
            plan: &Plan,
            buf: &mut [Complex],
            x: f64,
            shape: f64,
        ) -> f64 {
            self.samples[self.write] = x;
            self.write = (self.write + 1) & (self.samples.len() - 1);
            self.age += 1;
            let hop = if plan.hann.len() >= 8192 { 1024 } else { 256 };
            if self.age >= hop {
                self.age = 0;
                self.analyse(c, plan, buf, hop);
            }
            self.level += self.step;
            if self.step > 0. && self.level > self.target
                || self.step < 0. && self.level < self.target
            {
                self.level = self.target
            }
            let glide = if c.fast { 0.02 } else { 0.0008 };
            let mut sum = 0.;
            for v in &mut self.voices {
                sum += v.tick(c.rate, shape, glide, c.fade)
            }
            sum * self.level
        }
    }

    pub struct Reducer {
        track: Tracking,
        fft: Vec<Complex>,
        plans: [Plan; 4],
        trackers: [Tracker; BANDS],
        delays: Vec<[Stereo; 2]>,
        at: usize,
        split: [Splitter; 3],
        overrides: [Option<f64>; BANDS],
        solo: [bool; BANDS],
        edges: [f64; 6],
        raw: bool,
    }
    impl Reducer {
        pub fn new(rate: f32) -> Self {
            let rate = rate.clamp(8000., 384000.) as f64;
            let mut this = Self {
                track: Tracking {
                    rate,
                    fast: false,
                    voices: 3,
                    fade: 1. - (-1. / (0.01 * rate)).exp(),
                },
                fft: vec![[0.; 2]; MAX_WINDOW],
                plans: from_fn(|i| Plan::new(2048 << i)),
                trackers: from_fn(|_| Tracker::new()),
                delays: vec![[[0.; 2]; 2]; LATENCY],
                at: 0,
                split: from_fn(|_| Splitter::default()),
                overrides: [None; BANDS],
                solo: [false; BANDS],
                edges: Self::defaults(),
                raw: false,
            };
            this.resplit();
            this
        }
        fn defaults() -> [f64; 6] {
            [hz(27), ROOTS[0], ROOTS[1], ROOTS[2], ROOTS[3], hz(124)]
        }
        fn resplit(&mut self) {
            let mut edges = self.edges;
            let sr = self.track.rate;
            let gap = 2f64.powf(4. / 12.);
            let top = (sr * 0.45).min(20000.);
            let low = edges[0] > hz(23) * 1.01;
            let high = edges[5] < hz(131) * 0.99 && edges[5] < top;
            for i in 1..=4 {
                edges[i] = edges[i].clamp(30., 16000.);
                if i > 1 {
                    edges[i] = edges[i].max(edges[i - 1] * gap * 0.999)
                }
            }
            edges[4] = edges[4].min(top / 1.25);
            // Fold any impossible high crossovers downward, including on 8 kHz hosts.
            // This prevents inverted splits during an out-of-order MIDI gesture.
            for i in (1..4).rev() {
                edges[i] = edges[i].min(edges[i + 1] / (gap * 0.999));
            }
            edges[0] = if low {
                edges[0].min(edges[1] / gap)
            } else {
                20.
            };
            edges[5] = if high {
                edges[5].max(edges[4] * gap).min(top)
            } else {
                top
            };
            for split in &mut self.split {
                split.set(sr, edges, low, high)
            }
            for (i, t) in self.trackers.iter_mut().enumerate() {
                t.edges(sr, edges[i], edges[i + 1]);
            }
        }
        pub fn response(&mut self, fast: bool) {
            self.track.fast = fast
        }
        pub fn amount(&mut self, i: usize, value: f64) {
            if let Some(v) = self.overrides.get_mut(i) {
                *v = Some(value.clamp(0., 1.));
            }
        }
        pub fn cc(&mut self, key: u8, value: u8) {
            let x = value.min(127) as f64 / 127.;
            match key {
                20..=24 => self.amount((key - 20) as usize, x),
                25..=29 => self.solo[(key - 25) as usize] = value >= 64,
                30 => self.track.voices = 1 + (x * 7.).round() as usize,
                31..=36 => {
                    self.edges[(key - 31) as usize] = hz(23 + (x * 108.).round() as i32);
                    self.resplit();
                }
                37 => self.raw = value >= 64,
                38 if value >= 64 => {
                    self.overrides = [None; BANDS];
                    self.solo = [false; BANDS];
                    self.track.voices = 3;
                    self.raw = false;
                    self.edges = Self::defaults();
                    self.resplit();
                }
                _ => (),
            }
        }
        pub fn tick(
            &mut self,
            original: Stereo,
            driven: Stereo,
            replace: f32,
            square: f32,
            mix: f32,
        ) -> Stereo {
            let input = if self.raw { original } else { driven };
            let (mono, _) = self.split[0].split((input[0] as f64 + input[1] as f64) * 0.5);
            let mut tones = [0.; BANDS];
            let mut wet = [0.; BANDS];
            for i in 0..BANDS {
                let t = &mut self.trackers[i];
                let shape;
                if let Some(knob) = self.overrides[i] {
                    wet[i] = (2. * knob).min(1.);
                    shape = (2. * knob - 1.).max(0.);
                } else {
                    wet[i] = replace as f64;
                    shape = square as f64;
                }
                tones[i] = t.tick(
                    &self.track,
                    &self.plans[t.index],
                    &mut self.fft,
                    mono[i],
                    shape,
                );
            }
            let [delayed, dry] = self.delays[self.at];
            self.delays[self.at] = [input, original];
            self.at = (self.at + 1) & (LATENCY - 1);
            let solo = self.solo.contains(&true);
            from_fn(|ch| {
                let (bands, pass) = self.split[ch + 1].split(delayed[ch] as f64);
                let mut out = if solo { 0. } else { pass };
                for i in 0..BANDS {
                    if !solo || self.solo[i] {
                        out += (1. - wet[i]) * bands[i] + wet[i] * tones[i]
                    }
                }
                if mix == 1. {
                    out as f32
                } else {
                    dry[ch] * (1. - mix) + out as f32 * mix
                }
            })
        }
    }
}
/// MIT, Copyright (c) 2025 Laboratorio di Informatica Musicale. Adaptation
/// of ZePolA FilterElement and FilterElementCascade, default settings.
/// Zero sections store input history, poles store output history. Combining
/// them into a transposed biquad would change the state on live edits.
pub mod zepola {
    use std::f64::consts::PI;

    #[derive(Clone, Copy)]
    pub struct Parameters {
        pub phase: f64,
        pub radius: f64,
        pub gain: f64,
        pub active: bool,
        pub pole: bool,
        pub inverted: bool,
        pub single: bool,
    }
    impl Default for Parameters {
        fn default() -> Self {
            Self {
                phase: 0.,
                radius: 0.,
                gain: 1.,
                active: false,
                pole: false,
                inverted: false,
                single: false,
            }
        }
    }
    #[derive(Default, Clone, Copy)]
    struct Element {
        p: Parameters,
        coeff: [f64; 2],
        state: [[f64; 2]; 2],
    }
    impl Element {
        fn update(&mut self, mut p: Parameters) {
            if p.pole {
                p.inverted = false;
            }
            if p.pole != self.p.pole
                || p.inverted != self.p.inverted
                || (p.active && !self.p.active)
                || (p.single && !self.p.single)
            {
                self.state = [[0.; 2]; 2];
            }
            p.phase = p.phase.rem_euclid(2.);
            if p.phase > 1. {
                p.phase = 2. - p.phase
            }
            p.radius = p.radius.clamp(
                if p.inverted { 1e-6 } else { 0. },
                if p.pole { 0.99999 } else { 1. },
            );
            let m = if p.inverted { 1. / p.radius } else { p.radius };
            self.coeff = if p.single {
                [if p.phase > 0.5 { m } else { -m }, 0.]
            } else {
                [-2. * m * (PI * p.phase).cos(), m * m]
            };
            self.p = p;
        }
        fn tick(&mut self, x: [f64; 2]) -> [f64; 2] {
            let [a, b] = self.coeff;
            std::array::from_fn(|i| {
                let v = x[i] * self.p.gain;
                let [last, prev] = self.state[i];
                let y = if self.p.pole {
                    v - a * last - b * prev
                } else {
                    v + a * last + b * prev
                };
                self.state[i] = [if self.p.pole { y } else { v }, last];
                y
            })
        }
    }
    pub struct Cascade {
        elements: [Element; 10],
        slot: usize,
        control: [[u16; 3]; 10],
        macros: [f32; 4],
        gain: f32,
        noise: bool,
        source: u32,
        pub raw: bool,
        muted: bool,
    }
    impl Default for Cascade {
        fn default() -> Self {
            let mut elements = [Element::default(); 10];
            elements[0].p.active = true;
            elements[1].p.active = true;
            elements[1].p.pole = true;
            Self {
                elements,
                slot: 0,
                control: [[0; 3]; 10],
                macros: [-1.; 4],
                gain: 1.,
                noise: false,
                source: 1234,
                raw: false,
                muted: false,
            }
        }
    }
    impl Cascade {
        pub fn configure(&mut self, sr: f32, k: [f32; 4]) {
            for (j, slot) in [1, 0].into_iter().enumerate() {
                let mut p = self.elements[slot].p;
                let i = j * 2;
                if k[i] != self.macros[i] {
                    p.phase =
                        2. * (50. * 175f64.powf(k[i] as f64)).min(sr as f64 * 0.48) / sr as f64;
                }
                if k[i + 1] != self.macros[i + 1] {
                    p.radius = 0.45 + (if j == 0 { 0.532 } else { 0.55 }) * k[i + 1] as f64;
                }
                self.elements[slot].update(p);
            }
            self.macros = k;
            self.muted = false;
        }
        pub fn set(&mut self, index: usize, p: Parameters) {
            if let Some(e) = self.elements.get_mut(index) {
                e.update(p);
            }
            self.muted = false;
        }
        pub fn cc(&mut self, key: u8, v: u8, sr: f32, macros: [f32; 4]) {
            let mut p = self.elements[self.slot].p;
            let on = v >= 64;
            let v = v.min(127);
            match key {
                20 => {
                    self.slot = (v as usize).min(9);
                    return;
                }
                21 => p.active = on,
                22 => {
                    p.pole = on;
                    if on {
                        p.inverted = false;
                    }
                }
                23 => p.single = on,
                24 => {
                    p.inverted = on;
                    if on {
                        p.pole = false;
                    }
                }
                25..=27 | 57..=59 => {
                    let i = ((key - 25) % 32) as usize;
                    let word = &mut self.control[self.slot][i];
                    *word = if key < 57 {
                        (v as u16) << 7
                    } else {
                        (*word & 0x3f80) | v as u16
                    };
                    let val = *word as f64 / 16383.;
                    match i {
                        0 => p.phase = val,
                        1 => p.radius = val,
                        _ => {
                            p.gain = if *word == 0 {
                                0.
                            } else {
                                10f64.powf((-128. + 152. * val) / 20.)
                            }
                        }
                    }
                }
                28 => self.raw = on,
                29 if on => {
                    *self = Self::default();
                    self.configure(sr, macros);
                    return;
                }
                30 => self.gain = 10f32.powf(((v as f32 - 64.) * 0.75) / 20.),
                31 => self.noise = on,
                _ => return,
            }
            self.set(self.slot, p)
        }
        pub fn tick(&mut self, input: [f32; 2]) -> [f32; 2] {
            let mut y = input.map(f64::from);
            for e in &mut self.elements {
                if e.p.active {
                    y = e.tick(y)
                }
            }
            y.map(|x| x as f32 * self.gain)
        }
        pub fn process(&mut self, raw: [f32; 2], eq: [f32; 2]) -> [f32; 2] {
            if self.muted {
                return [0.; 2];
            }
            let x = if self.noise {
                std::array::from_fn(|_| {
                    self.source = self.source.wrapping_mul(1664525).wrapping_add(1013904223);
                    (self.source as f32 / 4294967296. - 1.) * 0.02
                })
            } else if self.raw {
                raw
            } else {
                eq
            };
            let y = self.tick(x);
            // In the streaming host, silence from the first unsafe sample
            // instead of invalidating the already-delivered part of a block.
            if y.iter().any(|s| !s.is_finite() || s.abs() >= 4.) {
                self.muted = true;
                for e in &mut self.elements {
                    e.state = [[0.; 2]; 2];
                }
                return [0.; 2];
            }
            y
        }
    }
}
/// ffTapeDelay, copyright (c) 2016 Daniel Walz, BSD 3-Clause.
/// Adapted from TapeDelayProcessor.cpp. Internal ramp windows remain 64
/// samples even when host callbacks vary. No block of input is held back.
pub mod tape {
    const BLOCK: usize = 64;
    type Pair = [f32; 2];
    #[derive(Default, Clone, Copy)]
    struct Ramp {
        value: f32,
        delta: f32,
    }
    impl Ramp {
        fn new(a: f32, b: f32, n: usize) -> Self {
            Self {
                value: a,
                delta: (b - a) / n as f32,
            }
        }
        fn tick(&mut self) -> f32 {
            let v = self.value;
            self.value += self.delta;
            v
        }
    }
    fn linear(db: f32) -> f32 {
        if db <= -100. {
            0.
        } else {
            10f32.powf(db.min(6.) * 0.05)
        }
    }
    pub struct Tape {
        memory: Vec<Pair>,
        // Raw samples from this window must be visible to sub-block taps
        // before their feedback is committed, including a zero-time tap.
        raw: [Pair; BLOCK],
        rate: f64,
        position: usize,
        cursor: usize,
        time: f64,
        old_lag: Option<usize>,
        lag: usize,
        started: bool,
        gain: f32,
        feedback: f32,
        previous: [f32; 2],
        dry: Ramp,
        write: Ramp,
        wrap: usize,
        second: Ramp,
        override_ms: Option<u16>,
        coarse: u16,
    }
    impl Tape {
        pub fn new(rate: f32) -> Self {
            Self {
                memory: vec![[0.; 2]; 2 * (rate as usize + BLOCK)],
                raw: [[0.; 2]; BLOCK],
                rate: rate as f64,
                position: 0,
                cursor: 0,
                time: 200.,
                old_lag: None,
                lag: 0,
                started: false,
                gain: 1.,
                feedback: linear(-6.),
                previous: [0.; 2],
                dry: Ramp::default(),
                write: Ramp::default(),
                wrap: BLOCK,
                second: Ramp::default(),
                override_ms: None,
                coarse: 0,
            }
        }
        pub fn set(&mut self, gain_db: f32, time_ms: f32, feedback_db: f32) {
            self.time = time_ms.clamp(0., 2000.).round() as f64;
            self.gain = linear(gain_db);
            self.feedback = linear(feedback_db);
        }
        pub fn cc(&mut self, key: u8, value: u8) {
            match key {
                20 | 52 => {
                    if key == 20 {
                        self.coarse = (value.min(127) as u16) << 7;
                    }
                    let fine = if key == 52 { value.min(127) as u16 } else { 0 };
                    self.override_ms =
                        Some(((u32::from(self.coarse + fine) * 2000 + 8191) / 16383) as u16);
                }
                21 if value >= 64 => self.override_ms = Some(200),
                22 if value >= 64 => self.override_ms = None,
                _ => (),
            }
        }
        fn start(&mut self) {
            let time = self.override_ms.map_or(self.time, f64::from);
            self.old_lag = self.started.then_some(self.lag);
            self.started = true;
            self.lag = (self.rate * time / 1000.).round_ties_even() as usize;
            self.dry = Ramp::new(self.previous[0], self.gain, BLOCK);
            self.wrap = (self.memory.len() - self.position).min(BLOCK);
            if self.wrap < BLOCK {
                let mid = self.previous[1]
                    + (self.feedback - self.previous[1]) * (self.wrap as f32 / BLOCK as f32);
                // The wrapped branch upstream actually starts at the new
                // input gain and ramps to the feedback midpoint.
                self.write = Ramp::new(self.gain, mid, self.wrap);
                self.second = Ramp::new(mid, self.feedback, BLOCK - self.wrap);
            } else {
                self.write = Ramp::new(self.previous[1], self.feedback, BLOCK);
            }
            self.previous = [self.gain, self.feedback];
        }
        fn read(&self, lag: usize) -> Pair {
            if lag <= self.cursor {
                self.raw[self.cursor - lag]
            } else {
                let n = self.memory.len();
                self.memory[(self.position + n - lag) % n]
            }
        }
        pub fn tick(&mut self, x: Pair) -> Pair {
            if self.cursor == 0 {
                self.start()
            }
            self.raw[self.cursor] = x;
            let mut out = x.map(|v| v * self.dry.value);
            self.dry.tick();
            let fade = self.cursor as f32 / BLOCK as f32;
            if let Some(old) = self.old_lag {
                let a = if old == self.lag { 1. } else { 1. - fade };
                for (y, s) in out.iter_mut().zip(self.read(old)) {
                    *y += s * a
                }
            }
            if self.old_lag != Some(self.lag) {
                for (y, s) in out.iter_mut().zip(self.read(self.lag)) {
                    *y += s * fade
                }
            }
            if self.cursor == self.wrap {
                self.write = self.second;
            }
            let feedback = self.write.tick();
            self.memory[self.position] =
                std::array::from_fn(|ch| (x[ch] + feedback * out[ch]).clamp(-16., 16.));
            self.position = (self.position + 1) % self.memory.len();
            self.cursor = (self.cursor + 1) % BLOCK;
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resampler_keeps_both_clocks_bounded() {
        for rate in [
            8000., 11025., 22050., 24000., 44100., 48000., 96000., 192000., 384000.,
        ] {
            let mut converter = Converter::new(rate, false);
            let mut count = 0;
            for _ in 0..rate as usize {
                let y = converter.tick([0.5, -0.5], |s| {
                    count += 1;
                    s
                });
                assert!(converter.len <= 1 && y.iter().all(|x| x.is_finite()));
            }
            assert!((24000..=24001).contains(&count), "{rate} -> {count}");
        }
    }
    #[test]
    fn rack_time_cap_and_tap_override() {
        let mut rack = Rack::new(48000., false);
        rack.delay(5);
        rack.tap(Some(2000));
        let Device::Delay(delay) = &rack.engine else {
            unreachable!()
        };
        assert_eq!((delay.time, delay.tapped), (9599, Some(47999)));
        rack.tap(None);
        let mut first = None;
        for i in 0..21000 {
            let input = if i == 2 { [1., 0.] } else { [0.; 2] };
            let y = rack.tick(input, 0., |_| [0.; 2]);
            if y[0].abs() > 0.001 && first.is_none() {
                first = Some(i);
            }
        }
        assert_eq!(first, Some(19203));
    }
    #[test]
    fn room_programs_have_distinct_stereo_tails() {
        let mut last = 0.;
        for p in 0..5 {
            let mut room = Rack::new(44100., true);
            room.reverb(p, 1., 1., 0., false, [[1.; 2]; 5]);
            let mut energy = 0.;
            for i in 0..44100 {
                let x = if i == 20 { [1., 0.] } else { [0.; 2] };
                let y = room.tick(x, 0., |_| [0.; 2]);
                if i > 6000 {
                    energy += (y[0] - y[1]).powi(2)
                }
            }
            assert!(energy > 0.001 && energy != last);
            last = energy;
        }
    }
    #[test]
    fn reducer_aligns_dry_and_bounds_controller_edits() {
        for sr in [8000., 44100., 96000., 384000.] {
            let mut fx = reducer::Reducer::new(sr);
            let impulse = [-0.5, 0.25];
            for i in 0..=reducer::LATENCY + 2048 {
                if i % 401 == 0 {
                    for key in 20..=38 {
                        fx.cc(key, if key % 2 == 0 { 0 } else { 127 })
                    }
                }
                let x = if i == 0 { impulse } else { [0.; 2] };
                let y = fx.tick(x, x, 0.45, 0.5, if i > reducer::LATENCY { 1. } else { 0. });
                assert!(y.iter().all(|v| v.is_finite()));
                if i < reducer::LATENCY {
                    assert_eq!(y, [0.; 2])
                }
                if i == reducer::LATENCY {
                    assert_eq!(y, impulse)
                }
            }
        }
    }
    #[test]
    fn zepola_cancellation_and_mute_release() {
        use zepola::{Cascade, Parameters};
        let mut filter = Cascade::default();
        for i in 0..2 {
            filter.set(
                i,
                Parameters {
                    phase: 0.31,
                    radius: 0.89,
                    pole: i == 1,
                    active: true,
                    ..Parameters::default()
                },
            );
        }
        for i in 0..1000 {
            let x = if i == 0 { [1., -0.8] } else { [0.; 2] };
            let y = filter.tick(x);
            assert!((y[0] - x[0]).abs() < 1e-6 && (y[1] - x[1]).abs() < 1e-6);
        }
        assert_eq!(filter.process([0.; 2], [8.; 2]), [0.; 2]);
        assert_eq!(filter.process([0.; 2], [1.; 2]), [0.; 2]);
        filter.cc(29, 127, 48000., [0.4; 4]);
        assert_eq!(filter.process([0.; 2], [1.; 2]), [1.; 2]);
    }
    #[test]
    fn tape_zero_delay_reads_current_input_before_feedback() {
        let mut fx = tape::Tape::new(48000.);
        fx.set(0., 0., 0.);
        for i in 0..130 {
            let x = [0.25, -0.125];
            let k = (i as f32 / 64.).min(1.);
            assert_eq!(fx.tick(x), [0.5 * k, -0.25 * k]);
        }
    }
}
