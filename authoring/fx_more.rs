//! Streaming effect components. Source terms are in evidence/parity/fx-notices.md.
//! See evidence/parity/fx.md for the precise extent of each comparison.

/// Dynamics from mda-plugins-juce. Copyright (c) 2008 Paul Kellett and
/// (c) 2021–2025 M.I. Hollemans (JUCE version), MIT.
pub mod mda {
    const FACTORY: [f32; 10] = [-16., 0.4, 4., 0.18, 0.55, 1., 0., 0.10, 0.50, 100.];
    pub struct Dynamics {
        values: [f32; 10],
        extension: [Option<f32>; 10],
        pub raw: bool,
        fast_path: bool,
        level: f32,
        peak: f32,
        gate: f32,
        threshold: f32,
        ratio: f32,
        trim: f32,
        attack: f32,
        release: f32,
        limit: f32,
        floor: f32,
        gate_attack: f32,
        gate_release: f32,
        dry: f32,
    }
    impl Default for Dynamics {
        fn default() -> Self {
            let mut d = Self {
                values: FACTORY,
                extension: [None; 10],
                raw: false,
                fast_path: true,
                level: 0.,
                peak: 0.,
                gate: 0.,
                threshold: 0.,
                ratio: 0.,
                trim: 0.,
                attack: 0.,
                release: 0.,
                limit: 0.,
                floor: 0.,
                gate_attack: 0.,
                gate_release: 0.,
                dry: 0.,
            };
            d.set(FACTORY);
            d
        }
    }
    impl Dynamics {
        pub fn set(&mut self, v: [f32; 10]) {
            self.values = v;
            let [
                threshold,
                r,
                trim,
                attack,
                release,
                limit,
                gate,
                ga,
                gr,
                mix,
            ] = std::array::from_fn(|i| self.extension[i].unwrap_or(v[i]));
            self.threshold = 10f32.powf(threshold * 0.05);
            self.ratio = 2.5 * r - 0.5;
            self.fast_path = (0.0..=1.).contains(&self.ratio) && limit > 0.98 && gate < 0.02;
            if self.ratio > 1. {
                self.ratio = 1. + 16. * (self.ratio - 1.) * (self.ratio - 1.);
            } else if self.ratio < 0. {
                self.ratio *= 0.6;
                if self.threshold < 0.1 {
                    self.ratio *= self.threshold * 15.;
                }
            }
            self.attack = 10f32.powf(-0.002 - 2. * attack);
            self.release = 1. - 10f32.powf(-2. - 3. * release);
            self.limit = if limit > 0.98 {
                1000.
            } else {
                (0.99 * 10f64.powf((30. * limit as f64 - 20.).floor() / 20.)) as f32
            };
            self.floor = if gate < 0.02 {
                0.
            } else {
                10f32.powf(3. * gate - 3.)
            };
            self.gate_attack = 10f32.powf(-0.002 - 3. * ga);
            self.gate_release = 1. - 10f32.powf(-2. - 3.3 * gr);
            self.dry = 1. - mix * 0.01;
            self.trim = 10f32.powf(trim * 0.05) * (mix * 0.01);
        }
        pub fn panel(&mut self, speed: f32, blend: f32) {
            let mut v = FACTORY;
            v[3] = (0.18 + 0.6 * (speed - 0.37)).clamp(0., 1.);
            v[4] = (0.55 + 0.6 * (speed - 0.37)).clamp(0., 1.);
            v[9] = 100. * blend;
            self.set(v);
        }
        pub fn cc(&mut self, key: u8, value: u8) {
            let x = value.min(127) as f32 / 127.;
            match key {
                20..=29 => {
                    self.extension[key as usize - 20] = Some(match key {
                        20 => x * 40. - 40.,
                        22 => x * 40.,
                        29 => x * 100.,
                        _ => x,
                    })
                }
                30 => self.raw = value >= 64,
                31 if value >= 64 => {
                    self.raw = false;
                    self.extension = [None; 10];
                }
                _ => return,
            }
            self.set(self.values);
        }
        pub fn tick(&mut self, x: [f32; 2]) -> [f32; 2] {
            let peak = x[0].abs().max(x[1].abs());
            self.level = if peak > self.level {
                self.level + self.attack * (peak - self.level)
            } else {
                self.level * self.release
            };
            let mut g = if self.level > self.threshold {
                self.trim / (1. + self.ratio * (self.level / self.threshold - 1.))
            } else {
                self.trim
            };
            if !self.fast_path {
                self.peak = if peak > self.level {
                    peak
                } else {
                    self.peak * self.release
                };
                if g < 0. || !g.is_finite() {
                    g = 0.
                }
                if g * self.peak > self.limit {
                    g = self.limit / self.peak;
                }
                self.gate = if self.level > self.floor {
                    self.gate + self.gate_attack * (1. - self.gate)
                } else {
                    self.gate * self.gate_release
                };
                g *= self.gate;
            }
            x.map(|v| v * (g + self.dry))
        }
    }
}

/// Original Crispy numerical study in Python/oddEvenEval.py.
/// Copyright (c) 2020 Spenser Saling, MIT. This is the public research
/// transfer, not the separately referenced stm_dsp dependency.
pub fn crispy(input: f32, saturation: f64, mix: f64, offset: bool, even_first: bool) -> f32 {
    let even = (mix * 2.).min(1.) * saturation;
    let v = (1. - mix) * saturation * 2. + 1.;
    let power = v * v * v * v;
    let even_shape = |x: f64| {
        let dry = x.clamp(-1., 1.);
        let square = dry * dry;
        let wet = if offset { (square - 0.5) * 2. } else { square };
        wet * even + dry * (1. - even)
    };
    let odd_shape = |x: f64| {
        if x > 0. {
            1. - (1. - x).powf(power)
        } else {
            -(1. - (1. + x).powf(power))
        }
    };
    let x = input.clamp(-1., 1.) as f64;
    (if even_first {
        odd_shape(even_shape(x))
    } else {
        even_shape(odd_shape(x))
    }) as f32
}

/// OpenSauce rustortion MultibandSaturatorStage. Copyright (c) 2025
/// OpenSauce, MIT. Three compensated LR4 bands per side.
pub mod rustortion {
    use std::f32::consts::TAU;
    #[inline(always)]
    fn madd(x: f32, a: f32, b: f32) -> f32 {
        #[cfg(target_arch = "aarch64")]
        {
            x.mul_add(a, b)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            x * a + b
        }
    }
    #[derive(Default, Clone, Copy)]
    struct Split {
        b: [f32; 2],
        a: [f32; 2],
        z: [[f32; 4]; 2],
    }
    impl Split {
        fn set(&mut self, fc: f32, sr: f32, high: bool) {
            let w = TAU * fc.min(0.45 * sr) / sr;
            let (s, c) = w.sin_cos();
            let alpha = s / (2. * std::f32::consts::FRAC_1_SQRT_2);
            let a0 = 1. + alpha;
            self.b = if high {
                [f32::midpoint(1., c) / a0, -(1. + c) / a0]
            } else {
                [(1. - c) / 2. / a0, (1. - c) / a0]
            };
            self.a = [-2. * c / a0, (1. - alpha) / a0];
        }
        fn tick(&mut self, mut x: f32) -> f32 {
            for z in &mut self.z {
                let [x1, x2, y1, y2] = *z;
                let feed = madd(self.b[0], x2, madd(self.b[0], x, self.b[1] * x1));
                let y = madd(self.a[1], -y2, madd(self.a[0], -y1, feed));
                *z = [x, x1, y, y1];
                x = y;
            }
            x
        }
    }
    pub struct Stage {
        sr: f32,
        filters: [Split; 6],
        env: [f32; 3],
        dc: [[f32; 2]; 3],
        attack: f32,
        release: f32,
        dc_coeff: f32,
        drive: [f32; 3],
        gain: [f32; 3],
        params: [f32; 8],
        overrides: [Option<f32>; 8],
        pub raw: bool,
    }
    impl Stage {
        pub fn new(sr: f32) -> Self {
            let mut stage = Self {
                sr,
                filters: [Split::default(); 6],
                env: [0.; 3],
                dc: [[0.; 2]; 3],
                attack: (-1. / (sr * 0.001)).exp(),
                release: (-1. / (sr * 0.001 * 50.)).exp(),
                dc_coeff: (-TAU * 15. / sr).exp(),
                drive: [0.; 3],
                gain: [1.; 3],
                params: [0.; 8],
                overrides: [None; 8],
                raw: false,
            };
            stage.set([0.3, 0.5, 0.4, 1., 1., 1., 200., 2500.]);
            stage
        }
        pub fn set(&mut self, v: [f32; 8]) {
            self.params = v;
            let p: [f32; 8] = std::array::from_fn(|i| self.overrides[i].unwrap_or(v[i]));
            self.drive = std::array::from_fn(|i| p[i].clamp(0., 1.));
            self.gain = std::array::from_fn(|i| p[i + 3].clamp(0., 2.));
            for (i, filter) in self.filters.iter_mut().enumerate() {
                filter.set(
                    if i < 2 {
                        p[6].clamp(50., 500.)
                    } else {
                        p[7].clamp(1000., 6000.)
                    },
                    self.sr,
                    i % 2 == 1,
                );
            }
        }
        pub fn cc(&mut self, key: u8, v: u8) {
            let x = v.min(127) as f32 / 127.;
            match key {
                20..=27 => {
                    self.overrides[key as usize - 20] = Some(match key {
                        20..=22 => x,
                        23..=25 => 2. * x,
                        26 => 50. + 450. * x,
                        _ => 1000. + 5000. * x,
                    })
                }
                28 => self.raw = v >= 64,
                29 if v >= 64 => {
                    self.raw = false;
                    self.overrides = [None; 8];
                }
                _ => return,
            }
            self.set(self.params);
        }
        pub fn tick(&mut self, x: f32) -> f32 {
            let [a, b, c, d, e, f] = &mut self.filters;
            let bass = a.tick(x);
            let high = b.tick(x);
            let bands = [e.tick(bass) + f.tick(bass), c.tick(high), d.tick(high)];
            let mut out = [0.; 3];
            for (i, s) in bands.into_iter().enumerate() {
                let k = if s.abs() > self.env[i] {
                    self.attack
                } else {
                    self.release
                };
                let env = madd(k, self.env[i], (1. - k) * s.abs());
                self.env[i] = env;
                let v = if env > 0.0001 { s / (1. + env) } else { s };
                let hot = v * madd(self.drive[i], 9., 1.);
                let mut sat = hot / (1. + hot.abs());
                if env > 0.0001 {
                    sat *= madd(env, 0.5, 1.)
                }
                let [x1, y1] = self.dc[i];
                let y = madd(self.dc_coeff, y1, sat - x1);
                self.dc[i] = [sat, y];
                out[i] = y * self.gain[i];
            }
            out[0] + out[1] + out[2]
        }
    }
}
/// Borato 224 stereo tank. Copyright (c) 2026 Filipe Borato, MIT.
/// This ports ReverbEngine.cpp, including its ordered Hadamard sums.
pub mod borato {
    use std::{array::from_fn, f32::consts::TAU};
    type Pair = [f32; 2];
    const TIMES: [f32; 8] = [71., 83., 97., 113., 127., 149., 167., 191.];
    const OFFSETS: [f32; 8] = [0., 0.37, 0.71, 1.13, 1.67, 2.11, 2.73, 3.19];
    const TAPS: [f32; 6] = [7., 13., 19., 29., 41., 53.];
    const GAINS: [f32; 6] = [0.45, -0.34, 0.26, -0.22, 0.18, -0.15];
    const SCALE: [[f32; 6]; 8] = [
        [1.30, 1.42, 1.58, 1.74, 1.92, 2.12],
        [0.62, 0.76, 0.90, 1.04, 1.16, 1.28],
        [0.86, 1.04, 1.22, 1.46, 1.70, 1.96],
        [0.92, 1.12, 1.34, 1.58, 1.82, 2.08],
        [0.42, 0.54, 0.68, 0.82, 0.96, 1.10],
        [1.55, 1.78, 2.04, 2.34, 2.68, 3.04],
        [0.82, 1.19, 1.37, 1.83, 2.16, 2.71],
        [1.00, 1.16, 1.32, 1.54, 1.78, 2.02],
    ];
    const TRIM: [[f32; 6]; 8] = [
        [0.78, 0.84, 0.90, 0.96, 1.00, 1.06],
        [1.25, 1.18, 1.10, 1.02, 0.94, 0.86],
        [0.82, 0.78, 0.74, 0.70, 0.66, 0.62],
        [1.06, 1.02, 0.98, 0.94, 0.90, 0.86],
        [1.45, 1.28, 1.12, 0.96, 0.82, 0.70],
        [0.64, 0.70, 0.78, 0.88, 1.00, 1.14],
        [1.04, 0.82, 1.18, 0.74, 1.08, 0.92],
        [1.00, 0.96, 0.92, 0.88, 0.84, 0.80],
    ];
    // Diffusion, density, LFO rate and depth, size, early and direct levels, width and darkness.
    const PROGRAMS: [[f32; 9]; 8] = [
        [0.66, 0.92, 0.18, 0.42, 1.18, 0.22, 0.11, 1.08, 0.36], // HALL
        [0.52, 0.78, 0.11, 0.18, 0.74, 0.62, 0.23, 0.82, 0.50], // ROOM
        [0.72, 0.86, 0.15, 0.25, 0.92, 0.18, 0.10, 0.96, 0.18], // PLATE
        [0.60, 0.84, 0.13, 0.22, 0.95, 0.42, 0.17, 0.88, 0.42], // CHMBR
        [0.45, 0.66, 0.08, 0.10, 0.54, 0.82, 0.28, 0.72, 0.62], // AMBI
        [0.74, 0.95, 0.21, 0.62, 1.42, 0.18, 0.08, 1.20, 0.34], // SPACE
        [0.69, 0.90, 0.27, 0.86, 1.05, 0.26, 0.14, 1.02, 0.44], // RANDOM
        [0.63, 0.86, 0.16, 0.35, 1.00, 0.34, 0.15, 1.00, 0.38], // USER
    ];
    fn limit(x: f32) -> f32 {
        x * (1. / (1. + 0.18 * x.abs()))
    }
    struct Line {
        mem: Vec<f32>,
        at: usize,
        lag: f32,
    }
    impl Line {
        fn new(len: usize, lag: f32) -> Self {
            Self {
                mem: vec![0.; len],
                at: 0,
                lag,
            }
        }
        fn read(&self, lag: f32) -> f32 {
            let n = self.mem.len();
            let mut pos = self.at as f32 - lag.clamp(1., n as f32 - 2.);
            if pos < 0. {
                pos += n as f32
            }
            if pos >= n as f32 {
                pos -= n as f32
            }
            let i = pos as usize;
            let j = if i + 1 == n { 0 } else { i + 1 };
            self.mem[i] + (pos - i as f32) * (self.mem[j] - self.mem[i])
        }
        fn write(&mut self, x: f32) {
            self.mem[self.at] = x.clamp(-8., 8.);
            self.at += 1;
            if self.at == self.mem.len() {
                self.at = 0
            }
        }
        fn diffuse(&mut self, x: f32, g: f32) -> f32 {
            let d = self.read(self.lag);
            let v = x + d * g;
            self.write(v);
            d - v * g
        }
    }
    pub struct Hall {
        sr: f32,
        pre: Vec<Pair>,
        at: usize,
        delay: usize,
        taps: [usize; 6],
        diffuse: [[Line; 4]; 2],
        tank: [Line; 8],
        index: usize,
        shape: [f32; 9],
        gain: [f32; 8],
        drift: [f32; 8],
        target: [f32; 8],
        random: u32,
        count: i32,
        phase: f32,
        step: f32,
        depth: f32,
        tone: [f32; 3],
        damp: f32,
        state: [f32; 8],
        dc: [Pair; 2],
        panel: [f32; 7],
        override_values: [Option<f32>; 7],
        diffusion: f32,
        pub tail: bool,
    }
    impl Hall {
        const DEFAULT: [f32; 7] = [2.24, 0., 0., 0., 0., 500., 0.];
        pub fn new(sr: f32) -> Self {
            let len = (sr as f64 * 0.55).ceil() as usize + 16;
            let mut fx = Self {
                sr,
                pre: vec![[0.; 2]; (sr as f64 * 0.26).ceil() as usize + 264],
                at: 0,
                delay: 0,
                taps: [0; 6],
                diffuse: from_fn(|ch| {
                    from_fn(|i| {
                        let ms = [1.6, 3.7, 7.9, 13.4][i] * if ch == 0 { 1. } else { 1.17 };
                        let lag = sr * ms * 0.001;
                        Line::new(lag.ceil() as usize + 8, lag)
                    })
                }),
                tank: from_fn(|i| Line::new(len, TIMES[i] * sr * 0.001)),
                index: 0,
                shape: PROGRAMS[0],
                gain: [0.; 8],
                drift: [0.; 8],
                target: [0.; 8],
                random: 0x2241978,
                count: 0,
                phase: 0.,
                step: 0.,
                depth: 0.,
                tone: [0.; 3],
                damp: 0.,
                state: [0.; 8],
                dc: [[0.; 2]; 2],
                panel: Self::DEFAULT,
                override_values: [None; 7],
                diffusion: 0.5,
                tail: false,
            };
            fx.set(0, Self::DEFAULT, 0.5, false);
            fx
        }
        pub fn set(&mut self, program: usize, values: [f32; 7], diffusion: f32, tail: bool) {
            self.tail = tail;
            self.panel = values;
            self.diffusion = diffusion;
            let program = program.min(7);
            if self.index != program {
                self.count = 0;
            }
            self.index = program;
            let [decay, pre, bass, mid, treble, cross, depth] =
                from_fn(|i| self.override_values[i].unwrap_or(values[i]));
            self.shape = PROGRAMS[program];
            self.shape[0] = (self.shape[0] + (diffusion - 0.5) * 0.36).clamp(0.1, 0.92);
            self.delay = ((pre * 0.001 * self.sr).round() as usize).min(self.pre.len() - 1);
            let size = self.shape[4];
            self.taps = from_fn(|i| {
                (TAPS[i] * SCALE[program][i] * 0.001 * self.sr * size).round() as usize
                    % self.pre.len()
            });
            let curve = ((depth + 12.) / 24.).clamp(0., 1.).sqrt();
            self.depth = (0.55 + self.shape[3] * 11.) * (0.08 + curve * 2.25);
            let rate = self.shape[2] * (1. - 0.35 * 0.5 + curve * 0.35);
            self.step = TAU * rate / self.sr;
            self.damp = 1. - (-TAU * cross.clamp(125., 2000.).min(0.45 * self.sr) / self.sr).exp();
            self.tone = from_fn(|i| {
                let level = [bass, mid, treble][i].clamp(-12., 12.) * [0.24, 0.18, 0.30][i];
                10f32.powf(level * 0.05)
            });
            self.gain = from_fn(|i| {
                let sec = self.tank[i].lag * size / self.sr;
                10f32.powf(-3. * sec / decay.clamp(0.25, 12.))
            });
        }
        pub fn cc(&mut self, key: u8, value: u8) {
            let x = value.min(127) as f32 / 127.;
            match key {
                20..=26 => {
                    self.override_values[(key - 20) as usize] = Some(match key {
                        20 => 0.25 + 11.75 * x,
                        21 => 250. * x,
                        25 => 125. + 1875. * x,
                        _ => 24. * x - 12.,
                    })
                }
                27 if value >= 64 => self.override_values = Self::DEFAULT.map(Some),
                28 if value >= 64 => self.override_values = [None; 7],
                _ => return,
            }
            self.set(self.index, self.panel, self.diffusion, self.tail);
        }
        fn early(&mut self, x: Pair) -> Pair {
            let n = self.pre.len();
            self.pre[self.at] = x.map(|s| s.clamp(-8., 8.));
            let read = |lag: usize| {
                self.pre[if self.at >= lag {
                    self.at - lag
                } else {
                    self.at + n - lag
                }]
            };
            let mut er = [0.; 2];
            for (i, lag) in self.taps.iter().enumerate() {
                let sample = read(*lag);
                let trim = TRIM[self.index][i];
                er[0] += sample[0] * GAINS[i] * trim;
                er[1] += sample[1] * GAINS[i] * trim * if i % 2 == 0 { 1. } else { -1. };
            }
            let pre = read(self.delay);
            self.at = (self.at + 1) % n;
            from_fn(|ch| pre[ch] * 0.82 + er[ch] * self.shape[5])
        }
        pub fn tick(&mut self, x: Pair) -> Pair {
            let er = self.early(x);
            let mut tank = er;
            for (ch, diffusers) in self.diffuse.iter_mut().enumerate() {
                for line in diffusers {
                    tank[ch] = line.diffuse(tank[ch], self.shape[0]);
                }
            }
            if self.index == 6 {
                self.count -= 1;
                if self.count <= 0 {
                    self.count = ((self.sr as f64 * 0.045) as i32).max(32);
                    for v in &mut self.target {
                        self.random ^= self.random << 13;
                        self.random ^= self.random >> 17;
                        self.random ^= self.random << 5;
                        let unit = (self.random & 0xffffff) as f32 / 16777215.;
                        *v = (unit * 2. - 1.) * (0.35 + self.depth * 0.32);
                    }
                }
            }
            let s: [f32; 8] = from_fn(|i| {
                self.drift[i] += (self.target[i] - self.drift[i]) * 0.0015;
                let scale = self.shape[4] * (0.92 + 0.025 * i as f32);
                let variation = if self.index == 6 { self.drift[i] } else { 0. };
                let modulation = (self.phase * (1. + 0.071 * i as f32) + OFFSETS[i]).sin()
                    * self.depth
                    + variation;
                let read = self.tank[i].read(self.tank[i].lag * scale + modulation);
                self.state[i] += self.damp * (read - self.state[i]);
                let low = self.state[i] * self.tone[0];
                let high = (read - self.state[i]) * self.tone[2];
                limit((low + high) * self.tone[1])
            });
            let mid = (tank[0] + tank[1]) * 0.5;
            let side = (tank[0] - tank[1]) * 0.5;
            let drive = 0.72 + self.shape[1] * 0.34;
            let scale = 0.35355339;
            for i in 0usize..8 {
                let mut value = s[0];
                for (j, &v) in s.iter().enumerate().skip(1) {
                    if (i & j).count_ones() % 2 == 0 {
                        value += v
                    } else {
                        value -= v
                    }
                }
                let input = (mid * 0.30 + if i < 4 { side * 0.10 } else { -side * 0.10 }) * drive;
                let sign = if i % 2 == 0 { 1. } else { -1. };
                self.tank[i].write(limit(value * scale * self.gain[i] + input * sign));
            }
            self.phase += self.step;
            if self.phase > TAU {
                self.phase -= TAU
            }
            let left = (s[0] + s[2] - s[5] + s[7]) * scale;
            let right = (s[1] + s[3] - s[4] + s[6]) * scale;
            let mid = (left + right) * 0.5;
            let side = (left - right) * 0.5 * self.shape[7];
            from_fn(|ch| {
                let v = if ch == 0 { mid + side } else { mid - side };
                let y = v - self.dc[ch][0] + 0.995 * self.dc[ch][1];
                self.dc[ch] = [v, y];
                let attack = if self.tail {
                    0.
                } else {
                    (er[ch] * (1. - 0.18) + er[1 - ch] * 0.18) * self.shape[6]
                };
                limit(y * (1.10 - self.shape[8] * 0.10) + attack).clamp(-2., 2.)
            })
        }
    }
}
/// 567Terror Wtf567 pedal. Copyright (c) 2026 Jason, MIT.
/// Duplicate this mono circuit per channel. Pot and supply changes are
/// smoothed at audio rate, with derived coefficients updated every 16 samples.
pub mod terror {
    use std::f32::consts::TAU;
    // Keep powf for all knob laws. Replacing 32^q with 2^(5*q) changes the
    // rounded Q enough to change the state of the swept biquad.
    #[inline(never)]
    fn taper(base: f32, x: f32) -> f32 {
        base.powf(x)
    }
    fn clip(v: f32, rail: f32) -> f32 {
        let x = v / rail;
        let x2 = x * x;
        let x4 = x2 * x2;
        rail * x / (1. + x4 * x4).powf(0.125)
    }
    #[derive(Clone, Copy, Default)]
    struct HP {
        a: f32,
        x: f32,
        y: f32,
    }
    impl HP {
        fn new(hz: f32, sr: f32) -> Self {
            Self {
                a: (-TAU * hz / sr).exp(),
                x: 0.,
                y: 0.,
            }
        }
        fn tick(&mut self, v: f32) -> f32 {
            self.y = self.a * (self.y + v - self.x);
            self.x = v;
            self.y
        }
    }
    #[derive(Clone, Copy, Default)]
    struct LP {
        a: f32,
        y: f32,
    }
    impl LP {
        fn set(&mut self, hz: f32, sr: f32) {
            self.a = 1. - (-TAU * hz.min(sr * 0.45) / sr).exp();
        }
        fn tick(&mut self, x: f32) -> f32 {
            self.y += self.a * (x - self.y);
            self.y
        }
    }
    #[derive(Clone, Copy, Default)]
    struct Biquad {
        a: [f32; 2],
        b: [f32; 3],
        z: [f32; 2],
    }
    impl Biquad {
        fn set(&mut self, mode: u8, f: f32, q: f32, sr: f32) {
            let (s, c) = (TAU * f.clamp(10., 0.45 * sr) / sr).sin_cos();
            let a = s / (2. * q);
            let gain = if mode == 4 { 10f32.powf(3. / 40.) } else { 1. };
            let inv = 1. / (1. + a / gain);
            self.a = [-2. * c * inv, (1. - a / gain) * inv];
            self.b = match mode {
                1 => [a * inv, 0., -a * inv],
                2 => [0.5 * (1. + c) * inv, -(1. + c) * inv, 0.5 * (1. + c) * inv],
                3 => [inv, -2. * c * inv, inv],
                4 => [(1. + a * gain) * inv, -2. * c * inv, (1. - a * gain) * inv],
                _ => [0.5 * (1. - c) * inv, (1. - c) * inv, 0.5 * (1. - c) * inv],
            };
        }
        fn tick(&mut self, x: f32) -> f32 {
            let y = self.b[0] * x + self.z[0];
            self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
            self.z[1] = self.b[2] * x - self.a[1] * y;
            y
        }
    }
    #[derive(Clone, Copy)]
    pub struct Parameters {
        pub frequency: f32,
        pub fizz: f32,
        pub q: f32,
        pub dry: f32,
        pub volume: f32,
        pub starve: f32,
        pub gain: f32,
        pub mode: u8,
        pub high: bool,
        pub dirt: u8,
        pub supply: f32,
        pub jfet: bool,
        pub c41: bool,
        pub c42: bool,
        pub fuzz: bool,
        pub decoder: bool,
    }
    impl Default for Parameters {
        fn default() -> Self {
            Self {
                frequency: 0.5,
                fizz: 0.65,
                q: 0.4,
                dry: 0.5,
                volume: 0.5,
                starve: 0.,
                gain: 0.150515,
                mode: 1,
                high: false,
                dirt: 0,
                supply: 9.,
                jfet: false,
                c41: false,
                c42: false,
                fuzz: true,
                decoder: true,
            }
        }
    }
    impl Parameters {
        fn values(self) -> [f32; 7] {
            [
                self.frequency,
                self.fizz,
                self.q,
                self.dry,
                self.volume,
                self.starve,
                self.gain,
            ]
        }
    }

    pub struct Pedal {
        pub params: Parameters,
        pub raw: bool,
        sr: f32,
        pots: [f32; 7],
        smooth: f32,
        update: u8,
        hp: [HP; 8],
        lp: [LP; 3],
        filters: [Biquad; 5],
        drive: f32,
        sag: f32,
        sag_rate: f32,
        previous: f32,
        rail: f32,
        op: f32,
        reference: f32,
        regulator: f32,
        noise: u32,
        phase: f64,
        sign: f32,
        detected: bool,
        frequency: f32,
        node: f32,
        high: f32,
        low: f32,
        rise: f32,
        fall: f32,
        wet: f32,
        dry: f32,
    }
    impl Pedal {
        pub fn new(sr: f32) -> Self {
            let params = Parameters::default();
            let mut filters = [Biquad::default(); 5];
            filters[0].set(2, 40., 0.5412, sr);
            filters[1].set(2, 40., 1.3066, sr);
            filters[2].set(2, 60., 0.7071, sr);
            filters[3].set(4, 800., 0.5, sr);
            let tau = (100000f32 * 500000. / (100000. + 500000.)) * 220e-12;
            Self {
                params,
                raw: false,
                sr,
                pots: params.values(),
                smooth: 1. - (-1. / (0.005 * sr)).exp(),
                update: 0,
                hp: [0.33, 15.4, 36., 7.23, 15., 250., 30., 10.].map(|hz| HP::new(hz, sr)),
                lp: [LP::default(); 3],
                filters,
                drive: 2.,
                sag: 0.,
                sag_rate: 1. - (-1. / (0.03 * sr)).exp(),
                previous: 0.,
                rail: 1.,
                op: 3.1,
                reference: 4.5,
                regulator: 7.5,
                noise: 0x9e3779b9,
                phase: 0.,
                sign: 1.,
                detected: false,
                frequency: 700.,
                node: 0.,
                high: 1.5,
                low: -4.35,
                rise: 1. - (-1. / (tau * sr)).exp(),
                fall: 1. - (-1. / (2e-6 * sr)).exp(),
                wet: 0.05,
                dry: 0.5,
            }
        }
        fn refresh(&mut self) {
            let [freq, fizz, q, dry, volume, _, gain] = self.pots;
            self.frequency = (0.2 * taper(30000., freq)).min(self.sr * 0.4);
            let p = self.params;
            self.lp[0].set(
                if p.c41 {
                    1. / (TAU * 4700. * 1e-6)
                } else {
                    400000.
                },
                self.sr,
            );
            self.lp[1].set(
                if p.c42 {
                    1. / (TAU * 4700. * 220e-9)
                } else {
                    400000.
                },
                self.sr,
            );
            self.drive = 0.5 * taper(100., gain);
            self.lp[2].set(
                match p.dirt {
                    1 => 3500.,
                    3 => 6000.,
                    _ => 9000.,
                },
                self.sr,
            );
            if p.mode > 0 {
                let hz = if p.high { 44.2 } else { 20. } * taper(200., fizz);
                self.filters[4].set(p.mode - 1, hz, 0.25 * taper(32., q), self.sr);
            }
            let a = 1. / 100000.;
            let b = 1. / 500000.;
            self.high = (self.regulator * a + self.reference * b) / (a + b) - self.reference;
            self.low = 0.15 - self.reference;
            let dry_mix = if dry <= 0.5 { 1. } else { 2. * (1. - dry) };
            let wet_mix = if dry >= 0.5 { 1. } else { 2. * dry };
            let v = ((volume * 6.33985).exp2() - 1.) * (1. / 80.);
            let rw = v * (1. - v) * 100000.;
            self.wet = wet_mix * v * 100000. / (1000000. + rw);
            self.dry = dry_mix * v * 100000. / (100000. + rw);
        }
        fn dirt(&mut self, mut x: f32) -> f32 {
            if self.params.jfet {
                let k = self.rail.max(0.05);
                let vp = 0.4 * k;
                let u = x / vp;
                let y = if u >= 1. {
                    0.5
                } else if u <= -1. {
                    -1.5
                } else {
                    u - 0.5 * u * u
                };
                x = self.hp[7].tick(y * vp * (6. * k));
            }
            let starve = self.pots[5];
            let y = match self.params.dirt {
                1 => {
                    self.sag += self.sag_rate * (self.previous.abs() - self.sag);
                    let u = self.drive * x - 0.6 * self.sag;
                    let amount = if u > 0. { 0.42 } else { 0.27 };
                    amount * (u / amount).tanh()
                }
                2 => {
                    let u = self.drive * x + 0.15 * starve;
                    let dz = 0.08 + 0.32 * starve * starve;
                    let u = if u > dz {
                        u - dz
                    } else if u < -dz {
                        u + dz
                    } else {
                        0.
                    };
                    let mut y = if u > 0. {
                        (u * 1.2).min(0.5 * self.rail)
                    } else {
                        (u * 1.6).max(-0.32 * self.rail)
                    };
                    let gap = 0.15 * starve * starve;
                    if y.abs() < gap {
                        let t = y.abs() / gap;
                        y *= t * t * t;
                    }
                    y
                }
                3 => 0.5 * (self.hp[5].tick(x) * self.drive * 0.6 / 0.5).tanh(),
                4 => {
                    let u = self.drive * x;
                    let oct = self.hp[6].tick(u.abs());
                    clip(0.45 * u + 1.1 * oct, 0.5)
                }
                _ => clip(self.drive * x, 0.55),
            };
            self.previous = y;
            self.lp[2].tick(self.hp[4].tick(y))
        }
        pub fn cc(&mut self, key: u8, value: u8) {
            let on = value >= 64;
            let x = value.min(127) as f32 / 127.;
            let p = &mut self.params;
            match key {
                20 => p.dirt = value.min(4),
                21 => p.fizz = x,
                22 => p.q = x,
                23 => p.mode = value.min(4),
                24 => p.high = on,
                25 => p.volume = x,
                26 => p.gain = x,
                27 => p.supply = 6. + 6. * x,
                28 => p.jfet = on,
                29 => p.c41 = on,
                30 => p.c42 = on,
                31 => p.fuzz = on,
                32 => p.decoder = on,
                33 => self.raw = on,
                _ => (),
            }
        }
        pub fn tick(&mut self, x: f32) -> f32 {
            let p = self.params;
            for (state, target) in self.pots.iter_mut().zip(p.values()) {
                *state += self.smooth * (target - *state);
            }
            let v = p.supply - self.pots[5] * (p.supply - 1.);
            self.rail = v / 9.;
            self.op = (v * 0.5 - 1.4).max(0.02);
            self.reference = v * 0.5;
            self.regulator = (v - 0.15).clamp(0., 8.);
            if self.update == 0 {
                self.refresh();
            }
            self.update = (self.update + 1) & 15;
            let v = self.hp[0].tick(x * 2.);
            let v = self.filters[0].tick(v);
            let dry = clip(self.filters[1].tick(v), self.op);
            let src = dry * (15f32 * 0.166096).exp2();
            let gain = clip(src + 213.6 * self.hp[1].tick(src), self.op);
            self.noise ^= self.noise << 13;
            self.noise ^= self.noise >> 17;
            self.noise ^= self.noise << 5;
            let input =
                self.hp[2].tick(gain) + 1.5e-4 * (self.noise as i32 as f32 * (1. / 2147483648.));
            if self.sign > 0. {
                if input < -0.005 {
                    self.sign = -1.
                }
            } else if input > 0.005 {
                self.sign = 1.
            }
            let hz = self.frequency * (1. - 0.07 * self.lp[0].y.clamp(-1., 1.));
            self.phase += (hz / self.sr) as f64;
            if self.phase >= 1. {
                self.phase -= 1.;
            }
            let phase = if self.phase < 0.5 { 1. } else { -1. };
            let quadrature = if self.phase < 0.25 || self.phase >= 0.75 {
                1.
            } else {
                -1.
            };
            self.lp[0].tick(self.sign * phase);
            let detector = self.lp[1].tick(self.sign * quadrature);
            let deaf = ((4.75 - self.regulator) / 2.25).clamp(0., 1.);
            let on = 0.35 + deaf * (1.05 - 0.35);
            if deaf >= 1. {
                self.detected = false
            }
            if !self.detected {
                if detector > on {
                    self.detected = true
                }
            } else if detector < 0.15 {
                self.detected = false
            }
            let (level, rate) = if self.detected {
                (self.low, self.fall)
            } else {
                (self.high, self.rise)
            };
            self.node += rate * (level - self.node);
            let dirt = if p.fuzz { self.dirt(dry) } else { dry };
            let wet = if p.decoder { self.wet } else { 0. };
            let mut out = clip(-(wet * self.node + self.dry * dirt), self.op);
            if p.mode > 0 {
                out = clip(self.filters[4].tick(out), self.op)
            }
            let v = self.hp[3].tick(out);
            let v = self.filters[2].tick(v);
            (self.filters[3].tick(v) * 0.5).clamp(-self.rail, self.rail)
        }
    }
}
/// FaustFilters components by Christopher Arndt, Eric Tarr and Dario
/// Sanfilippo. MIT-style STK-4.3 terms in evidence/parity/fx-notices.md.
/// A mono instance owns the cutoff smoother and four TPT integrator states.
pub mod filters {
    use std::f32::consts::PI;
    fn fourth(x: f32) -> f32 {
        x * x * x * x
    }
    pub struct Bank {
        rate: f32,
        frequency: f32,
        cutoff: f32,
        resonance: f32,
        mode: usize,
        state: [f32; 4],
        pub raw: bool,
    }
    impl Bank {
        pub fn new(rate: f32) -> Self {
            Self {
                rate,
                frequency: 0.,
                cutoff: 1000.,
                resonance: 1.,
                mode: 0,
                state: [0.; 4],
                raw: false,
            }
        }
        pub fn set(&mut self, cutoff: f32, q: f32) {
            self.cutoff = cutoff.clamp(20., 20000f32.min(self.rate * 0.45));
            self.resonance = q;
        }
        pub fn mode(&mut self, mode: usize) {
            if self.mode != mode {
                if self.mode < 5 || mode < 5 {
                    self.state = [0.; 4];
                }
                self.mode = mode.min(8);
            }
        }
        pub fn panel(&mut self, hz: f32, resonance: f32) {
            let q = match self.mode {
                0 | 1 | 4 => 0.7072 + 24.2928 * resonance,
                _ => 0.5 + 9.5 * resonance,
            };
            self.set(hz, q);
        }
        pub fn cc(&mut self, key: u8, v: u8) {
            match key {
                20 => self.mode(v as usize),
                21 => self.raw = v >= 64,
                _ => (),
            }
        }
        pub fn tick(&mut self, x: f32) -> f32 {
            let increment = 44.1 / self.rate;
            self.frequency = increment * self.cutoff + (1. - increment) * self.frequency;
            let g = (PI / self.rate * self.frequency).tan();
            let q = match self.mode {
                0 | 1 | 4 => self.resonance.clamp(0.7072, 25.),
                _ => self.resonance.clamp(0.5, 10.),
            };
            let y = match self.mode {
                0 => self.ladder(x, g, q),
                1 => self.half(x, g, q),
                2 | 3 => self.korg(x, g, q),
                4 => self.diode(x, g, q),
                _ => self.oberheim(x, g, q),
            };
            if !y.is_finite() || y.abs() > 64. {
                self.state = [0.; 4];
                return 0.;
            }
            y
        }
        fn ladder(&mut self, x: f32, g: f32, q: f32) -> f32 {
            let k = 0.1646572 * (q - std::f32::consts::FRAC_1_SQRT_2);
            let d = 1. + g;
            let [a, b, c, e] = self.state;
            let sum = e + g * (c + g * (b + g * a / d) / d) / d;
            let mut y = (x - k * (1. - g / d) * sum) / (1. + k * (fourth(g) / fourth(d)));
            for s in &mut self.state {
                let v = g * (y - *s) / d;
                y = *s + v;
                *s += 2. * v;
            }
            y
        }
        fn half(&mut self, x: f32, g: f32, q: f32) -> f32 {
            let q = q - 0.707;
            let k = 0.082328245;
            let d = 1. + g;
            let all = 2. * (g / d) - 1.;
            let [a, b, c, _] = self.state;
            let sum = (2. * k * c + k * b * all + k * (g * all * a / d)) / d;
            let u = (x - q * sum) / (1. + k * q * (g * g * all / (d * d)));
            let mut v = u;
            let mut tap = 0.;
            for (i, s) in self.state[..3].iter_mut().enumerate() {
                let delta = g * (v - *s) / d;
                v = *s + delta;
                *s += 2. * delta;
                if i == 1 {
                    tap = v;
                }
            }
            2. * v - tap
        }
        fn korg(&mut self, x: f32, g: f32, q: f32) -> f32 {
            let k = 0.21521576 * (q - 0.707);
            let d = 1. + g;
            let [a, b, c, _] = self.state;
            let geom = 1. - g / d;
            let inv = 1. - k * (g * geom / d);
            let input = (x - c) * g;
            self.state[2] = c + 2. * (input / d);
            if self.mode == 2 {
                let first = c + (input + k * a * geom - b) / d;
                let delta = g * (first / inv - a) / d;
                self.state[0] = a + 2. * delta;
                let low = a + delta;
                self.state[1] = b + 2. * (g * (k * low - b) / d);
                low
            } else {
                let high = (x - (c + (input - a + g * b / d) / d)) / inv;
                let delta = g * (k * high - b) / d;
                self.state[0] = a + 2. * (g * (k * high - (delta + a + b)) / d);
                self.state[1] = b + 2. * delta;
                high
            }
        }
        fn oberheim(&mut self, x: f32, g: f32, q: f32) -> f32 {
            let [low, band, _, _] = self.state;
            let fb = 1. / q + g;
            let d = 1. + g * fb;
            let u = x - (low + band * fb);
            let delta = g * u / d;
            let v = (band + delta).clamp(-1., 1.);
            let cubic = 1. - (1. / 3.) * (v * v);
            let step = g * v * cubic;
            self.state[0] = low + 2. * step;
            self.state[1] = delta + v * cubic;
            [step + low + u / d, v * cubic, u / d, low + step][self.mode - 5]
        }
        fn diode(&mut self, x: f32, g: f32, q: f32) -> f32 {
            let [a, b, c, e] = self.state;
            let d4 = 1. + g;
            let d3 = 1. + g * (1. - 0.25 * (g / d4));
            let d2 = 1. + g * (1. - 0.25 * (g / d3));
            let d1 = 1. + g * (1. - 0.5 * (g / d2));
            let tap3 = c + 0.5 * (e * g / d4);
            let back3 = g * tap3 / d3;
            let tap2 = b + 0.5 * back3;
            let back2 = g * tap2 / d2;
            let tap1 = a + back2;
            let resonance = q - 0.707;
            let norm = -((1. / 3.) * (1. - (-std::f32::consts::LOG10_2 + self.frequency.log10())));
            let roll = 17. - 9.7 * norm.powf(10.);
            let source = (100. * x).clamp(-1., 1.);
            let hot = 1.5 * source * (1. - (1. / 3.) * (source * source));
            let k = 0.0051455153;
            let sum = 8. * k * e
                + 4. * k * back3
                + 4. * k * back2
                + k * (g * g * g * tap1 / (d3 * d2 * d1));
            let drive = hot - resonance * (roll * sum / d4);
            let closed = 1. + k * resonance * (fourth(g) * roll / (d4 * d3 * d2 * d1));
            let u = drive * (1. + 0.5 * (g * g / (d2 * d1))) / closed;
            let v1 = g * (u + (tap2 + 0.5 * (g * tap1 / d1)) / d2 - a) / d4;
            let v2 = g
                * (0.5
                    * ((a + v1) * (1. + 0.25 * (g * g / (d3 * d2))) + (tap3 + 0.5 * back2) / d3)
                    - b)
                / d4;
            let v3 = g
                * (0.5 * ((b + v2) * (1. + 0.25 * (g * g / (d4 * d3))) + (e + 0.5 * back3) / d4)
                    - c)
                / d4;
            let v4 = g * (0.5 * (c + v3) - e) / d4;
            for (s, v) in self.state.iter_mut().zip([v1, v2, v3, v4]) {
                *s += 2. * v;
            }
            e + v4
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mda_links_the_peak_and_opens_the_gate() {
        let mut fx = mda::Dynamics::default();
        fx.cc(26, 83);
        for _ in 0..2000 {
            assert_eq!(fx.tick([0.; 2]), [0.; 2]);
        }
        let mut peak = 0f32;
        for _ in 0..4096 {
            let [a, b] = fx.tick([0.5, -0.125]);
            assert_eq!(a, -4. * b);
            peak = peak.max(a);
        }
        assert!(peak > 0.05 && peak < 0.65);
    }
    #[test]
    fn crispy_mixes_the_odd_and_even_studies() {
        for n in -100..=100 {
            let x = n as f32 * 0.01;
            assert!((crispy(x, 0., 0., false, false) - x).abs() < 1e-6);
            assert!((crispy(x, 1., 1., false, true) - x * x).abs() < 1e-6);
            assert!((crispy(x, 1., 1., true, false) - (2. * x * x - 1.)).abs() < 1e-6);
        }
    }
    #[test]
    fn multiband_dc_filters_drain_an_offset() {
        let mut fx = rustortion::Stage::new(48000.);
        let mut peak = 0f32;
        for _ in 0..48000 {
            peak = peak.max(fx.tick(0.125).abs());
        }
        assert!(peak > 0.05);
        assert!(fx.tick(0.125).abs() < 0.001);
    }
    #[test]
    fn every_filter_output_responds() {
        for i in 0..9 {
            let mut fx = filters::Bank::new(48000.);
            fx.mode(i);
            fx.set(1900., 1.);
            let mut energy = 0.;
            for n in 0..9600 {
                let v = fx.tick(if n == 4800 { 0.5 } else { 0. });
                energy += v * v;
            }
            assert!(energy.is_finite() && energy > 0.00001);
        }
    }
    #[test]
    fn borato_program_changes_keep_finite_stereo_tails() {
        let mut fx = borato::Hall::new(48000.);
        for i in 0..8 {
            fx.set(i, [2.24, 0., 0., 0., 0., 500., 0.], 0.5, false);
            let mut energy = 0.;
            for n in 0..16000 {
                let [l, r] = fx.tick(if n == 0 { [0.75, 0.] } else { [0.; 2] });
                if n > 4000 {
                    energy += (l - r).powi(2)
                }
            }
            assert!(energy.is_finite() && energy > 1e-6);
        }
    }
    #[test]
    fn pedal_extremes_do_not_exceed_the_supply() {
        for rate in [8000., 44100., 96000., 384000.] {
            let mut fx = terror::Pedal::new(rate);
            for circuit in 0..5 {
                fx.cc(20, circuit);
                fx.cc(23, circuit);
                for key in 24..=32 {
                    fx.cc(key, 127)
                }
                fx.params.starve = if circuit % 2 == 0 { 1. } else { 0. };
                for n in 0..10000 {
                    let y = fx.tick((n as f32 * 0.034).sin());
                    assert!(y.is_finite() && y.abs() <= 12. / 9.);
                }
            }
        }
    }
}
