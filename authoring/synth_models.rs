//! Scalar, per-voice DSP ports for Atlas. Source revisions, license texts,
//! upstream drivers and measured comparisons are in evidence/parity/synth*.
//! All storage is prepared before playback. Retriggers retain allocated buffers.

/// JonET/monksynth, dsp/voice.c, MIT. One cached formant-wave function and
/// overlap-add queue per note. Atlas provides gating, dynamics and portamento.
pub mod monk {
    use std::f32::consts::{PI, TAU};

    const FORMANTS: [[f32; 5]; 3] = [
        [280., 450., 800., 350., 270.],
        [600., 800., 1150., 2000., 2140.],
        [2240., 2830., 2900., 2800., 2950.],
    ];
    fn spline(row: [f32; 5], index: usize) -> f32 {
        let seg = index / 320;
        let t = (index % 320) as f32 / 320.;
        let t2 = t * t;
        let t3 = t2 * t;
        let [a, b, c, d] = [
            row[seg.saturating_sub(1)],
            row[seg],
            row[seg + 1],
            row[(seg + 2).min(4)],
        ];
        0.5 * (2. * b
            + (-a + c) * t
            + (2. * a - 5. * b + 4. * c - d) * t2
            + (-a + 3. * b - 3. * c + d) * t3)
    }
    fn frequencies(vowel: f32, voice: f32) -> [f32; 3] {
        let pos = vowel.clamp(0., 1.) * 1279.;
        let i = (pos as usize).min(1278);
        let x = pos - i as f32;
        FORMANTS.map(|r| (spline(r, i) * (1. - x) + spline(r, i + 1) * x) * (voice * 0.5 + 0.75))
    }
    struct Window {
        t: f32,
        weight: f32,
        aspiration: f32,
        damping: [f32; 3],
    }
    pub struct Voice {
        fs: f32,
        sine: [f32; 1024],
        window: Vec<Window>,
        burst: Vec<f32>,
        overlap: Vec<f32>,
        pos: usize,
        elapsed: usize,
        cached: [f32; 2],
        lfo: f32,
        jitter: f32,
        counter: usize,
        seed: u32,
        pitch_idx: i32,
        period: usize,
    }
    impl Voice {
        pub fn new(fs: f32) -> Self {
            let len = ((fs * 0.02) as usize).min(3840);
            let attack = (fs * 0.0018) as usize;
            let release_start = (fs * 0.013) as usize;
            let release = (fs * 0.007) as usize;
            let window = (0..len)
                .map(|i| {
                    let weight = if i < attack {
                        0.5 * (1. - (PI * i as f32 / attack as f32).cos())
                    } else if i >= release_start {
                        0.5 * (1. - (PI * (release + i) as f32 / release as f32).cos())
                    } else {
                        1.
                    };
                    let n = i as f32;
                    let decay = |index: f32| (-50. * PI * (index as u32) as f32 / fs).exp();
                    let aspiration = (TAU * n / (fs * 0.000202)).sin() * decay(n * 3.)
                        + (TAU * n / (fs * 0.000263)).sin() * decay(n * 3.5);
                    Window {
                        t: n / fs,
                        weight,
                        aspiration,
                        damping: [32.5, 47.5, 62.5].map(|bw| decay(bw * n / 50.)),
                    }
                })
                .collect();
            Self {
                fs,
                sine: std::array::from_fn(|i| (TAU * i as f32 / 1024.).sin()),
                window,
                burst: vec![0.; len],
                overlap: vec![0.; len],
                pos: 0,
                elapsed: usize::MAX,
                cached: [-1.; 2],
                lfo: 0.,
                jitter: 4.,
                counter: 0,
                seed: 12345,
                pitch_idx: i32::MIN,
                period: 1,
            }
        }
        pub fn reset(&mut self) {
            self.pos = 0;
            self.elapsed = usize::MAX;
            self.overlap.fill(0.);
            self.lfo = 0.;
            self.jitter = 4.;
            self.counter = 0;
            self.seed = 12345;
        }
        fn add(&mut self, vowel: f32, voice: f32) {
            if self.cached != [vowel, voice] {
                self.cached = [vowel, voice];
                let freq = frequencies(vowel, voice);
                for (out, w) in self.burst.iter_mut().zip(&self.window) {
                    let mut sample = 0.;
                    for (hz, decay) in freq.iter().zip(w.damping) {
                        let phase = TAU * hz * w.t;
                        let index = (phase / TAU * 1024.) as usize & 1023;
                        sample += self.sine[index] * decay;
                    }
                    *out = (sample + w.aspiration * 0.5) * w.weight;
                }
            }
            let (past, future) = self.overlap.split_at_mut(self.pos);
            for (dst, x) in future.iter_mut().chain(past).zip(&self.burst) {
                *dst += x;
            }
        }
        pub fn tick(&mut self, hz: f32, vowel: f32, flutter: f32, voice: f32) -> f32 {
            self.lfo += ((flutter * 0.2 + 1.) * self.jitter) / (self.fs / 1024.);
            if self.lfo >= 1024. {
                self.lfo -= 1024.;
            }
            self.counter += 1;
            if self.counter >= 4586 {
                self.counter = 0;
                self.seed = self.seed.wrapping_mul(1103515245).wrapping_add(12345);
                self.jitter = ((self.seed >> 16) & 0x7fff) as f32 / 32768. * 2. + 5.;
            }
            let midi = 12. * (hz.clamp(8., 20000.) / 440.).log2() + 69.;
            let vib = (flutter + 0.2) * self.sine[self.lfo as usize];
            let idx = (((midi + vib).clamp(0., 150.) - 12.) * 32.) as i32;
            if self.pitch_idx != idx {
                self.pitch_idx = idx;
                let f = 2_f32.powf(idx as f32 / 384.) * 8.175799;
                // Bound overlap work for extreme transpositions and ultrasonic notes.
                self.period = ((self.fs / f) as usize).max(self.burst.len().div_ceil(64));
            }
            if self.elapsed >= self.period {
                self.add(vowel, voice);
                self.elapsed = 0;
            }
            self.elapsed += 1;
            let y = std::mem::take(&mut self.overlap[self.pos]);
            self.pos = (self.pos + 1) % self.overlap.len();
            y
        }
    }
}

/// LILI-4 OscBank<4>, BSD-3-Clause. Width latches at a phase wrap. The
/// triangle path follows the filtered pulse including its original DC trim.
pub mod lili {
    use std::f32::consts::{LN_2, LOG2_E, TAU};
    fn saw(t: f32, dt: f32) -> f32 {
        let inv = 1. / dt;
        let x = t * inv;
        let y = (t - 1.) * inv;
        let lo = if t < dt { x + x - x * x - 1. } else { 0. };
        let hi = if t > 1. - dt { y * y + y + y + 1. } else { 0. };
        2. * t - 1. - lo - hi
    }
    fn fast_exp2(x: f32) -> f32 {
        let i = x.round_ties_even();
        let f = x - i;
        let p = 1.
            + f * (LN_2
                + f * (0.24022651
                    + f * (0.05550411 + f * (0.00961813 + f * (0.00133336 + f * 0.00015404)))));
        p * f32::from_bits(((i as i32 + 127) as u32) << 23)
    }
    #[derive(Default)]
    pub struct OscBank {
        phase: [f32; 4],
        held: [f32; 4],
        low: [f32; 4],
    }
    impl OscBank {
        pub fn reset(&mut self, pw: f32) {
            *self = Self {
                held: [pw.clamp(0., 1.); 4],
                ..Self::default()
            };
        }
        pub fn tick(&mut self, fs: f32, hz: [f32; 4], pw: [f32; 4]) -> ([f32; 4], [f32; 4]) {
            let inv = 1. / fs;
            let scale = -TAU * inv * LOG2_E;
            let mut square = [0.; 4];
            let mut triangle = [0.; 4];
            for i in 0..4 {
                let freq = hz[i].abs();
                let step = freq * inv;
                let dt = step.clamp(1e-9, 0.5);
                let p = self.phase[i];
                let h = self.held[i];
                let q = p + h;
                let pulse = saw(p, dt) - saw(if q >= 1. { q - 1. } else { q }, dt) + 2. * h - 1.;
                let a = fast_exp2((freq * 0.25).clamp(100., fs * 0.5) * scale);
                self.low[i] = (1. - a) * pulse + a * self.low[i];
                let next = p + step;
                self.phase[i] = next.fract();
                if next >= 1. {
                    self.held[i] = pw[i].clamp(0., 1.);
                }
                square[i] = 0.59 * pulse;
                triangle[i] = 2.65 * self.low[i] - 0.145;
            }
            (square, triangle)
        }
    }
}

/// HanaGuitar pickup apertures and switchable circuits (MIT).
pub mod guitar {
    use std::f32::consts::{SQRT_2, TAU};
    #[derive(Default)]
    struct Biquad {
        b: [f32; 3],
        a: [f32; 2],
        z: [f32; 2],
    }
    #[derive(Clone, Copy)]
    enum Shape {
        Low,
        High,
        Peak(f32),
        Shelf(f32),
    }
    impl Biquad {
        fn set(&mut self, fs: f32, hz: f32, q: f32, kind: Shape) {
            let (s, c) = (TAU * hz.clamp(10., fs * 0.49) / fs).sin_cos();
            let alpha = s / (2. * q);
            let [b0, b1, b2, a0, a1, a2] = match kind {
                Shape::Low | Shape::High => {
                    let sign = if matches!(kind, Shape::High) { -1. } else { 1. };
                    let k = 1. - sign * c;
                    [0.5 * k, sign * k, 0.5 * k, 1. + alpha, -2. * c, 1. - alpha]
                }
                Shape::Peak(db) => {
                    let a = 10_f32.powf(db / 40.);
                    [
                        1. + alpha * a,
                        -2. * c,
                        1. - alpha * a,
                        1. + alpha / a,
                        -2. * c,
                        1. - alpha / a,
                    ]
                }
                Shape::Shelf(db) => {
                    let a = 10_f32.powf(db / 40.);
                    let k = 2. * a.sqrt() * (s * 0.5 * SQRT_2);
                    let lo = a - 1.;
                    let hi = a + 1.;
                    [
                        a * (hi - lo * c + k),
                        2. * a * (lo - hi * c),
                        a * (hi - lo * c - k),
                        hi + lo * c + k,
                        -2. * (lo + hi * c),
                        hi + lo * c - k,
                    ]
                }
            };
            self.b = [b0 / a0, b1 / a0, b2 / a0];
            self.a = [a1 / a0, a2 / a0];
        }
        fn tick(&mut self, x: f32) -> f32 {
            let y = self.b[0] * x + self.z[0];
            self.z = [
                self.b[1] * x - self.a[0] * y + self.z[1],
                self.b[2] * x - self.a[1] * y,
            ]
            .map(|z| if z.abs() < 1e-25 { 0. } else { z });
            y
        }
    }

    /// Sample a displacement difference on the two halves of the string.
    /// The caller owns the delay line. 'read' takes delay in samples.
    pub fn coils(period: f32, position: f32, read: impl Fn(f32) -> f32) -> [f32; 2] {
        let sample = |p: f32| {
            let a = p.clamp(0., 0.995) * 0.5 * period;
            read(a) - read(period - a)
        };
        let coil = |p: f32, ap: f32| {
            let p = p.clamp(0., 0.995);
            0.5 * (sample(p - ap) + sample(p + ap))
        };
        let offset = (position - 0.5) * 0.18;
        let neck = 0.275 + offset;
        let bridge = 0.115 + offset;
        [
            coil(neck, 0.021),
            coil(bridge - 0.007, 0.019) + coil(bridge + 0.007, 0.019),
        ]
    }
    #[derive(Default)]
    pub struct Pickups {
        p90: Biquad,
        hb: Biquad,
        hb_low: Biquad,
        hp: Biquad,
        body: Biquad,
        tone: Biquad,
        load: Biquad,
        params: [f32; 3],
        rhythm: bool,
        gain: f32,
        fs: f32,
    }
    impl Pickups {
        pub fn new(fs: f32) -> Self {
            let mut p = Self {
                fs,
                params: [-1.; 3],
                ..Self::default()
            };
            p.p90.set(fs, 4600., 1.9, Shape::Peak(6.));
            p.hb.set(fs, 3250., 1.15, Shape::Peak(5.));
            p.hb_low.set(fs, 4300., 0.7, Shape::Low);
            p.hp.set(fs, 75., 0.7, Shape::High);
            p
        }
        pub fn reset(&mut self) {
            for q in [
                &mut self.p90,
                &mut self.hb,
                &mut self.hb_low,
                &mut self.hp,
                &mut self.body,
                &mut self.tone,
                &mut self.load,
            ] {
                q.z = [0.; 2];
            }
        }
        pub fn configure(&mut self, volume: f32, tone: f32, rhythm_tone: f32, rhythm: bool) {
            let controls = [volume, tone, rhythm_tone].map(|v| v.clamp(0., 1.));
            if rhythm == self.rhythm
                && controls
                    .iter()
                    .zip(self.params)
                    .all(|(x, y)| (x - y).abs() <= 2e-4)
            {
                return;
            }
            self.params = controls;
            self.rhythm = rhythm;
            let [v, t, r] = controls;
            if rhythm {
                self.gain = 0.42 * v.powf(1.2);
                self.tone.set(self.fs, 900. + 1700. * r, 0.85, Shape::Low);
                self.load.set(self.fs, 9000., 0.7, Shape::Low);
                self.body.set(self.fs, 190., 1., Shape::Shelf(3.5));
            } else {
                self.gain = 0.95 * v.powf(1.35);
                self.tone
                    .set(self.fs, 550. + 5400. * t.powf(1.5), 0.75, Shape::Low);
                self.load
                    .set(self.fs, 800. + 16000. * v * v, 0.7, Shape::Low);
                self.body.b = [1., 0., 0.];
                self.body.a = [0.; 2];
            }
        }
        pub fn tick(&mut self, [neck, bridge]: [f32; 2], blend: f32) -> f32 {
            let a = self.p90.tick(neck) * 0.66;
            let b = self.hb_low.tick(self.hb.tick(bridge)) * 0.58;
            let x = self
                .hp
                .tick(if self.rhythm { a } else { a + (b - a) * blend });
            self.load.tick(self.tone.tick(self.body.tick(x))) * self.gain
        }
    }
}

/// ChowKick pulse shaper and resonant filter, BSD-3-Clause. Scalar WDF
/// adaptor chain specialised to the original topology. Wright Omega after
/// Stefano D'Angelo (MIT) and ChowDSP (BSD-3-Clause).
pub mod kick {
    use std::f32::consts::{LN_2, LOG2_E, TAU};
    fn cubic(x: f32, [a, b, c, d]: [f32; 4]) -> f32 {
        (d + c * x) + (b + a * x) * (x * x)
    }
    fn omega4(x: f32) -> f32 {
        let y = if x < -3.3414595 {
            0.
        } else if x < 8. {
            cubic(
                x,
                [-0.00131429315, 0.04775931365, 0.36319526638, 0.63131834643],
            )
        } else {
            let bits = x.to_bits();
            let frac = f32::from_bits((bits & 0x7fffff) | 0x3f800000);
            let exponent = (bits >> 23) as i32 - 127;
            let log2 = cubic(
                frac,
                [0.16404256133, -1.0988652862, 3.14829792933, -2.21347520444],
            );
            x - LN_2 * (exponent as f32 + log2)
        };
        let u = (LOG2_E * (x - y)).clamp(-126., 126.);
        let i = u as i32 - i32::from(u < 0.);
        let exp = f32::from_bits(((i + 127) as u32) << 23)
            * cubic(u - i as f32, [0.07944154168, 0.22741127776, LN_2, 1.]);
        y - (y - exp) / (y + 1.)
    }
    #[derive(Default)]
    pub struct Shaper {
        controls: [f32; 3],
        p1: f32,
        p2: f32,
        series: f32,
        r_is: f32,
        ratio: f32,
        log_ratio: f32,
        cap_in: f32,
        cap_reflected: f32,
        resistor: f32,
    }
    impl Shaper {
        const VT: f32 = 25.85e-3;
        const ALPHA: f32 = 0.029;
        pub fn configure(&mut self, fs: f32, sustain: f32, decay: f32) {
            if self.controls == [fs, sustain, decay] {
                return;
            }
            self.controls = [fs, sustain, decay];
            let g163 = 1. / (5000. + (1. - sustain.powf(0.05)) * 495000.);
            let g162 = 1. / (500. + decay * decay * 99500.);
            let cap = 1. / ((1. + Self::ALPHA) * 0.015e-6 * fs);
            let gc = 1. / cap;
            self.p1 = gc / (gc + g163);
            let rs = 1e-9 + 1. / (gc + g163);
            self.series = 1e-9 / rs;
            let g = g162 + 1. / rs;
            self.p2 = g162 / g;
            self.r_is = (1. / g) * 2.52e-9;
            self.ratio = self.r_is * (1. / Self::VT);
            self.log_ratio = self.ratio.ln();
        }
        pub fn tick(&mut self, x: f32) -> f32 {
            let y = self.resistor * 0.5;
            // Outgoing C40 wave through parallel C40/R163, source in
            // series, then the inverted R162 branch parallel to the diode.
            self.cap_reflected = (1. - Self::ALPHA) * 0.5 * self.cap_reflected
                + (1. + Self::ALPHA) * 0.5 * self.cap_in;
            let p1 = self.p1 * self.cap_reflected;
            let series = -(x + p1);
            let tmp = -self.p2 * series;
            let incident = series + tmp;
            let reflected = incident + 2. * self.r_is
                - 2. * Self::VT * omega4(self.log_ratio + incident * (1. / Self::VT) + self.ratio);
            let returning = reflected + tmp;
            self.resistor = -(series + returning);
            let b1 = x - self.series * (returning + x + p1);
            self.cap_in = -self.cap_reflected + (-(returning + b1) + p1);
            y
        }
    }
    #[derive(Clone, Copy, Default, PartialEq, Eq)]
    pub enum Mode {
        Linear,
        #[default]
        Basic,
        Bouncy,
    }
    #[derive(Default)]
    pub struct Resonator {
        coefs: [f32; 4],
        control: [f32; 2],
        mode: Mode,
        drive: [f32; 3],
        b: [f32; 3],
        a: [f32; 2],
        z: [f32; 2],
    }
    impl Resonator {
        pub fn set_filter(&mut self, fs: f32, hz: f32, q: f32, g: f32) {
            if self.coefs == [fs, hz, q, g] {
                return;
            }
            self.coefs = [fs, hz, q, g];
            let (s, c) = (hz * TAU / fs).sin_cos();
            let alpha = s / (2. * q);
            let a0 = (g + 1.) + alpha * g;
            self.b = [(alpha + 1.) / a0, c * (-2.) / a0, (1. - alpha) / a0];
            self.a = [c * (-2.) * (g + 1.) / a0, ((g + 1.) - alpha * g) / a0];
        }
        pub fn set_drive(&mut self, mode: Mode, tight: f32, bounce: f32) {
            if self.mode == mode && self.control == [tight, bounce] && self.drive[0] != 0. {
                return;
            }
            self.mode = mode;
            self.control = [tight, bounce];
            let d1 = 4.9 * tight.powf(4.) + 0.1;
            self.drive = match mode {
                Mode::Linear => [1.; 3],
                Mode::Basic => [
                    d1,
                    4.9 * tight.powf(6.) + 0.1,
                    4.75 * bounce.powf(3.) + 0.25,
                ],
                Mode::Bouncy => [
                    d1,
                    0.4 * tight.powf(0.8) + 0.4 * (1. - bounce).powf(0.8) + 0.1,
                    ((0.7 * tight + 0.3) * bounce).powi(2) + 0.1,
                ],
            };
        }
        pub fn tick(&mut self, x: f32) -> f32 {
            let y = self.z[0] + x * self.b[0];
            let [u, v] = [self.z[1] + x * self.b[1], x * self.b[2]];
            if self.mode == Mode::Linear {
                let out = y * 0.999999;
                self.z = [u - out * self.a[0], v - out * self.a[1]];
                return out * 0.15;
            }
            let [d1, d2, d3] = self.drive;
            let drive = |x: f32, k: f32| (x * k).tanh() / k;
            let sat = drive(y, d3);
            self.z[0] = drive(u - sat * self.a[0], d1);
            if self.mode == Mode::Bouncy {
                self.z[1] = drive(v - y * self.a[1], d1);
                y * d2
            } else {
                self.z[1] = drive(v - sat * self.a[1], d2);
                y
            }
        }
    }
}

/// RP2A03 held-note channels, adapted from RP2A03_synth and TetaNES
/// (WTFPL v2 and MIT). Skip runs of identical CPU cycles, integrating the
/// held level over the host frame. The seven-step saw is local to Atlas.
pub mod chip {
    const CPU: f64 = 1_789_773.;
    const NOISE_PERIOD: [u16; 16] = [
        4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068,
    ];
    const DUTY: [u8; 4] = [0x80, 0xc0, 0xf0, 0x3f];
    #[derive(Default)]
    struct Timer {
        remaining: u16,
        value: u16,
    }
    impl Timer {
        fn integrate(
            &mut self,
            mut clocks: u16,
            period: u16,
            advance: impl Fn(u16) -> u16,
            level: impl Fn(u16) -> u16,
        ) -> u16 {
            let mut sum = 0;
            while clocks > 0 {
                if self.remaining == 0 {
                    self.remaining = period;
                    self.value = advance(self.value);
                }
                let run = clocks.min(self.remaining);
                sum += run * level(self.value);
                clocks -= run;
                self.remaining -= run;
            }
            sum
        }
    }
    pub struct Apu {
        fraction: f64,
        pulse: [Timer; 2],
        triangle: Timer,
        noise: Timer,
        short: bool,
        saw: Timer,
    }
    impl Default for Apu {
        fn default() -> Self {
            Self {
                fraction: 0.,
                pulse: Default::default(),
                triangle: Default::default(),
                noise: Timer {
                    value: 4141,
                    remaining: 0,
                },
                short: false,
                saw: Default::default(),
            }
        }
    }
    impl Apu {
        /// Constant volume (15), length halt, negative sweep with sweep
        /// disabled, triangle linear counter held. Soft pitch writes do
        /// not reload the current divider or restart either sequencer.
        pub fn clock(
            &mut self,
            cycles: u16,
            period: [u16; 3],
            duty: [u8; 2],
            noise_ctrl: u8,
        ) -> [u16; 4] {
            let mut out = [0; 4];
            for i in 0..2 {
                let duty_mask = DUTY[(duty[i] & 3) as usize];
                let value = self.pulse[i].integrate(
                    cycles,
                    2 * (period[i] + 1),
                    |step| step.wrapping_sub(1) & 7,
                    |step| 15 * ((duty_mask as u16 >> step) & 1),
                );
                if period[i] >= 8 {
                    out[i] = value;
                }
            }
            let triangle = self.triangle.integrate(
                cycles,
                period[2] + 1,
                |step| (step + 1) & 31,
                |step| if step < 16 { 15 - step } else { step - 16 },
            );
            if period[2] >= 2 {
                out[2] = triangle;
            }
            let short = noise_ctrl & 0x80 != 0;
            if short && !self.short {
                self.noise.value = 4141;
            }
            self.short = short;
            let tap = if short { 6 } else { 1 };
            out[3] = self.noise.integrate(
                cycles,
                NOISE_PERIOD[(noise_ctrl & 15) as usize],
                |v| (v >> 1) | (((v ^ (v >> tap)) & 1) << 14),
                |v| 15 * (1 - (v & 1)),
            );
            out
        }
        pub fn tick(
            &mut self,
            fs: f32,
            hz: f32,
            [duty, sub, saw, hiss]: [f32; 4],
            tone: f32,
        ) -> f32 {
            self.fraction += CPU / fs as f64;
            let cycles = self.fraction as u16;
            self.fraction -= cycles as f64;
            let divider =
                |freq: f32| ((CPU as f32 / (16. * freq)).round() - 1.).clamp(0., 2047.) as u16;
            let p = divider(hz);
            let q = divider(hz * (1. + 0.033 * sub));
            let second = (tone * 3.).round() as u8;
            let noise = (4. + 9. * tone).round() as u8 | if hiss > 0.75 { 0x80 } else { 0 };
            let levels = self.clock(
                cycles,
                [p, q, p],
                [(duty * 3.).round() as u8, second],
                noise,
            );
            let den = 15. * cycles as f32;
            let [a, b, t, n] = levels.map(|v| 2. * v as f32 / den - 1.);
            let saw_period = (CPU as f32 / (14. * hz)).round().clamp(1., 4096.) as u16;
            let ramp = self
                .saw
                .integrate(cycles, 2 * saw_period, |v| (v + 1) % 7, |v| v)
                as f32
                / (3. * cycles as f32)
                - 1.;
            a + 0.44 * b + sub * t + 0.68 * saw * ramp + 0.45 * hiss * n
        }
    }
}

/// Six Sines matrix ordering and the scalar modulation operations, MIT.
/// This has no dependence on the original plugin or its library stack.
pub mod hex {
    use std::f32::consts::TAU;
    const PHASE: u32 = 1 << 26;
    const MASK: u32 = PHASE - 1;
    pub const fn index(source: usize, target: usize) -> usize {
        target * (target - 1) / 2 + source
    }
    pub struct Input {
        pub ring: f32,
        pub freq: f32,
        pub phase: i32,
    }
    impl Default for Input {
        fn default() -> Self {
            Self {
                ring: 1.,
                freq: 0.,
                phase: 0,
            }
        }
    }
    impl Input {
        pub fn add(&mut self, x: f32, depth: f32, mode: u8, drive: f32) {
            match mode {
                1 => self.ring += depth * (x - 1.),
                2 => self.ring += depth * (x.abs() - 1.),
                3 => self.ring += depth * (0.5 * (x + 1.) - 1.),
                4 => self.freq += drive * (depth * x),
                5 => self.freq += (drive * (depth * x)).exp2() - 1.,
                _ => {
                    self.phase = self
                        .phase
                        .wrapping_add(((1 << 27) as f32 * (drive * (depth * x))) as i32)
                }
            }
        }
    }
    #[derive(Clone, Copy)]
    pub struct Routes {
        depth: [u8; 15],
        mode: [u8; 15],
        feedback: [u8; 6],
    }
    impl Default for Routes {
        fn default() -> Self {
            Self {
                depth: [255; 15],
                mode: [0; 15],
                feedback: [255; 6],
            }
        }
    }
    impl Routes {
        pub fn set(&mut self, cc: u8, value: u8) {
            match cc {
                16..=30 => self.depth[(cc - 16) as usize] = value,
                80..=94 => self.mode[(cc - 80) as usize] = (value as u16 * 6 / 128) as u8,
                102..=107 => self.feedback[(cc - 102) as usize] = value,
                _ => {}
            }
        }
    }
    #[derive(Default)]
    pub struct Operators {
        phase: [u32; 6],
        recent: [f32; 6],
        prior: [f32; 6],
    }
    impl Operators {
        pub fn tick(
            &mut self,
            fs: f32,
            f: f32,
            [a, b, c, d]: [f32; 4],
            routes: &Routes,
        ) -> [f32; 6] {
            let ratio = 1. + (4. * d).round();
            let ratios = [3. * ratio, ratio, 1.001 + 0.013 * d, 2., 1., 1.];
            for (t, ratio) in ratios.into_iter().enumerate() {
                let mut input = Input::default();
                for s in 0..t {
                    let k = index(s, t);
                    let depth = if routes.depth[k] != 255 {
                        routes.depth[k] as f32 / 127.
                    } else if s + 1 == t {
                        0.45 * a
                    } else {
                        0.11 * b / (t - s) as f32
                    };
                    input.add(self.recent[s], depth, routes.mode[k], 1.);
                }
                let fm = (f * (1. + input.freq) * ratio).clamp(-0.475 * fs, 0.475 * fs);
                let step = (fm as f64 * (PHASE as f64 / fs as f64)) as i32;
                let feedback = if routes.feedback[t] == 255 {
                    c * 0.25
                } else {
                    (routes.feedback[t] as f32 - 64.) / 128.
                };
                let prev = 0.5 * (self.recent[t] + self.prior[t]);
                let feedback = feedback * if feedback < 0. { prev * prev } else { prev };
                let angle = self.phase[t]
                    .wrapping_add(input.phase as u32)
                    .wrapping_add((PHASE as f32 * feedback) as i32 as u32)
                    & MASK;
                self.prior[t] = self.recent[t];
                self.recent[t] =
                    (TAU * (angle as f32 / PHASE as f32)).sin() * input.ring.clamp(-2., 2.);
                self.phase[t] = self.phase[t].wrapping_add(step as u32) & MASK;
            }
            self.recent
        }
    }
}

/// Spiro's four chaotic system oscillators, MIT. Preserve axis update order.
/// Reset diverged attractors before they can poison the rest of the voice.
pub mod spiro {
    #[derive(Default)]
    pub struct Cso {
        state: [f32; 3],
        form: Option<u8>,
    }
    impl Cso {
        pub fn tick(&mut self, form: u8, tune: f32, warp: f32, fs: f32) -> [f32; 3] {
            if self.form != Some(form) {
                self.state = match form {
                    0 | 1 => [0.1; 3],
                    2 => [0.1, 0., 0.],
                    _ => [1.; 3],
                };
                self.form = Some(form);
            }
            let [mut x, mut y, mut z] = self.state;
            let output = match form {
                0 => {
                    let h = tune * 1000. / fs + 1. / fs;
                    x += h * y * 0.8;
                    y += h * (-y * z - x);
                    z += h * (0.5 * y * y - (0.1 + warp) * x - 1.);
                    [x * 0.4, y * 0.4, z * 0.4]
                }
                1 => {
                    let h = tune * 1000. / fs + 10. / fs;
                    let d = (warp - 0.5) * 0.03 + 0.55;
                    x += h * y;
                    y += h * 5.11 * z;
                    z += h * (-z - d * y - x - x * x);
                    [x * 1.5, y * 1.5, z * 1.5]
                }
                2 => {
                    let h = tune * 200. / fs + 10. / fs;
                    let a = 1.4 + warp;
                    x += h * (-a * x - 4. * y - 4. * z - y * y);
                    y += h * (-a * y - 4. * z - 4. * x - z * z);
                    z += h * (-a * z - 4. * x - 4. * y - x * x);
                    [x * 0.2, y * 0.2, z * 0.2]
                }
                _ => {
                    let st = 1. / fs as f64;
                    let h = (tune as f64 * st * 40. + st) as f32;
                    x += h * (40. * (y - x) + 0.5 * x * z);
                    y += h * (20. * y - x * z);
                    z += h * (0.833 * z + x * y - (warp / 8. + 0.55) * x * x);
                    [x * 0.05, y * 0.05, (z - 45.) * 0.05]
                }
            };
            self.state = [x, y, z];
            if self.state.iter().all(|v| v.abs() < 1000.) {
                output
            } else {
                self.form = None;
                [0.; 3]
            }
        }
    }
}

/// JadeDizi's implicit midpoint membrane and turbulent air return (MIT).
pub mod dizi {
    use std::f64::consts::TAU;
    #[derive(Default)]
    pub struct Membrane {
        x: f64,
        v: f64,
    }
    impl Membrane {
        pub fn tick(&mut self, pressure: f64, w: f64, d: f64, b: f64) -> f64 {
            let h = w * 0.5;
            let den = 1. + h * d + h * h;
            let rhs = self.x * (1. + h * d) + h * self.v + h * h * pressure;
            let mut a = rhs / den;
            for _ in 0..2 {
                let stiff = h * h * b * a * a;
                a -= (a * (den + stiff) - rhs) / (den + 3. * stiff);
            }
            let vm = (a - self.x) / h;
            self.x = 2. * a - self.x;
            self.v = 2. * vm - self.v;
            vm
        }
    }
    pub struct JetReturn {
        delay: f64,
        slope: f64,
        coupling: f64,
        pos: usize,
        line: [f64; 2048],
    }
    impl Default for JetReturn {
        fn default() -> Self {
            Self {
                delay: 0.,
                slope: 0.,
                coupling: 0.,
                pos: 0,
                line: [0.; 2048],
            }
        }
    }
    impl JetReturn {
        pub fn set(&mut self, hz: f64, fs: f64, step: f64, mix: f64) {
            let goal = (fs / hz).clamp(8., 2044.);
            if self.delay == 0. {
                self.delay = goal;
            }
            let diff = goal - self.delay;
            self.slope = diff * (step / 0.00085).min(0.82) / (step * fs);
            let a = ((diff.abs() / goal - 0.006) / 0.126).clamp(0., 1.);
            let strength = mix * (1. - a * a * (3. - 2. * a));
            self.coupling += step / 0.0024 * (strength - self.coupling);
        }
        pub fn process(&mut self, x: f64) -> f64 {
            self.delay += self.slope;
            let i = (self.pos + 2048 - self.delay as usize) & 2047;
            let back =
                self.line[i] + (self.line[(i + 2047) & 2047] - self.line[i]) * self.delay.fract();
            self.line[self.pos] = x;
            self.pos = (self.pos + 1) & 2047;
            x + self.coupling * (x - back)
        }
    }
    #[derive(Default)]
    pub struct Film {
        main: Membrane,
        crease: Membrane,
        ridge: Membrane,
        last: f64,
    }
    impl Film {
        pub fn tick(
            &mut self,
            fs: f32,
            pressure: f32,
            air: f32,
            buzz: f32,
            bright: f32,
            tension: f32,
        ) -> f32 {
            let [p, air, buzz, bright, tension] =
                [pressure, air, buzz, bright, tension].map(f64::from);
            let angle = TAU / fs as f64;
            let load = p * (0.56 + 0.64 * buzz);
            let fold = (6.2 * load).tanh();
            let stress = load + (0.31 - 0.16 * bright) * fold + 0.14 * fold * fold;
            let mv = self.main.tick(
                stress + 0.031 * air,
                angle * (2960. + 1820. * tension + 230. * bright),
                0.181 + 0.06 * (1. - buzz),
                0.19 + (0.98 - 0.71 * tension) * buzz,
            );
            let contact = ((6.5 + 1.7 * bright) * p).tanh();
            let cv = self.crease.tick(
                contact * contact,
                angle * (5900. + 1810. * tension - 55. * bright),
                0.215 - 0.056 * bright,
                0.12,
            );
            let kink = (10.8 * (p + 0.083 * p + 0.016 * self.main.v)).tanh();
            let slip = (1. - kink * kink) * (self.last - p + 0.15 * mv).max(0.);
            self.last = p;
            let wrinkle = self.ridge.tick(
                1.53 * slip + 0.072 * air,
                angle * (4220. + 1950. * tension + bright * (1550. + 1020. * tension)),
                0.145 + 0.038 * (1. - buzz),
                0.18 + 0.29 * (1. - tension),
            );
            (0.42 * mv + 0.22 * cv + 0.14 * wrinkle) as f32
        }
    }
}

/// k5000rs K018 real-packed 512-sample IFFT and interpolation, MIT.
/// Atlas maps painted partials and a moving 128-band formant to the bins.
/// No firmware, PCM samples or register images are used.
pub mod ranks {
    use std::f32::consts::TAU;
    pub struct Transform {
        pack: [[f32; 2]; 256],
        twiddle: [[f32; 2]; 128],
    }
    impl Default for Transform {
        fn default() -> Self {
            let angle = |i: usize, n: f32| {
                let (s, c) = (TAU * i as f32 / n).sin_cos();
                [c, s]
            };
            Self {
                pack: std::array::from_fn(|i| angle(i, 512.)),
                twiddle: std::array::from_fn(|i| angle(i, 256.)),
            }
        }
    }
    impl Transform {
        pub fn synthesize(&self, amps: &[f32; 64], max_h: usize, out: &mut [f32; 512]) {
            let mut v = [[0.; 2]; 256];
            for (i, &level) in amps.iter().take(max_h).enumerate() {
                if level <= 1e-6 {
                    continue;
                }
                let half = level * 0.5;
                let k = i + 1;
                for (bin, sign) in [(k, -1.), (256 - k, 1.)] {
                    let [c, s] = self.pack[bin];
                    let offset = (bin as u8).reverse_bits() as usize;
                    v[offset] = [half * c, sign * half + half * s];
                }
            }
            for stage in 0..8 {
                let width = 1 << stage;
                for block in v.chunks_exact_mut(2 * width) {
                    let (left, right) = block.split_at_mut(width);
                    for (j, (lo, hi)) in left.iter_mut().zip(right).enumerate() {
                        let [wr, wi] = self.twiddle[j * (128 / width)];
                        let [xr, xi] = *hi;
                        let tr = xr * wr - xi * wi;
                        let ti = xr * wi + xi * wr;
                        *hi = [lo[0] - tr, lo[1] - ti];
                        lo[0] += tr;
                        lo[1] += ti;
                    }
                }
            }
            for (pair, dst) in v.into_iter().zip(out.chunks_exact_mut(2)) {
                dst.copy_from_slice(&pair);
            }
        }
    }
    fn interpolate(wave: &[f32; 512], phase: f32) -> f32 {
        let x = phase * 512.;
        let base = x as usize;
        let t = x.fract();
        let (t2, t3) = (t * t, t * t * t);
        let coeff = [
            0.5 * (2. * t2 - t3 - t),
            0.5 * (3. * t3 - 5. * t2 + 2.),
            0.5 * (4. * t2 - 3. * t3 + t),
            0.5 * (t3 - t2),
        ];
        (0..4)
            .map(|i| wave[(base + 511 + i) & 511] * coeff[i])
            .sum()
    }
    fn band_gain(raw: u8) -> f32 {
        let code = (raw >> 1) as u32;
        let mant = code & 15;
        let val = match code >> 4 {
            0 => mant,
            e => (mant | 16) << (e - 1),
        };
        val as f32 * (1. / 1984.)
    }
    pub struct Voice {
        fft: Transform,
        hop: usize,
        waves: [[f32; 512]; 2],
        current: usize,
    }
    impl Voice {
        pub fn new(fs: f32) -> Self {
            Self {
                fft: Transform::default(),
                hop: ((512. / 44_100. * fs).round() as usize).max(1),
                waves: [[0.; 512]; 2],
                current: 0,
            }
        }
        pub fn tick(
            &mut self,
            fs: f32,
            n: usize,
            hz: f32,
            phase: f32,
            [center, sweep, rate, tilt]: [f32; 4],
            level: impl Fn(usize) -> f32,
        ) -> f32 {
            let age = n % self.hop;
            if age == 0 {
                let max_h = (fs * 0.44 / hz).min(64.) as usize;
                let center = 22.
                    + center * 65.
                    + sweep * 26. * (TAU * (0.2 + 2.2 * rate) * n as f32 / fs).sin();
                let bands: [f32; 128] = std::array::from_fn(|i| {
                    let offset = (i as f32 - center) / 13.;
                    band_gain((154. + 100. * (-offset * offset).exp()).round() as u8)
                });
                let bias = 12. * (hz / 27.5).log2();
                let mut bins = [0.; 64];
                for (i, bin) in bins[..max_h].iter_mut().enumerate() {
                    let h = (i + 1) as f32;
                    let band = (bias + 12. * h.log2()).clamp(0., 127.);
                    let j = band as usize;
                    let gain = bands[j] + (bands[(j + 1).min(127)] - bands[j]) * band.fract();
                    *bin = level(i) * h.powf(-0.1 - 1.1 * tilt) * gain;
                }
                self.current ^= 1;
                self.fft
                    .synthesize(&bins, max_h, &mut self.waves[self.current]);
                if n == 0 {
                    self.waves[self.current ^ 1] = self.waves[self.current];
                }
            }
            let old = interpolate(&self.waves[self.current ^ 1], phase);
            let next = interpolate(&self.waves[self.current], phase);
            old + (next - old) * (age as f32 / self.hop as f32)
        }
    }
}

/// Gizmo 20-bit converter and stereo reconstruction, adapted from
/// zerosize-audio/gizmo, crates/gizmo-core/src/dac.rs (MIT).
pub mod gizmo {
    use std::f64::consts::{PI, TAU};

    pub const SAMPLE_RATE: u32 = 44_100;

    /// Samples after a moment that the output there depends on.
    pub const AHEAD: usize = TAPS / 2;
    /// Samples that [`Dac::output`] looks at.
    pub const TAPS: usize = 80;
    /// Steps between two samples in the table; what lies between them is interpolated.
    const PHASES: usize = 512;
    const LINE: usize = 128;

    /// Largest value of the 20-bit words that the chip takes.
    const FULL_SCALE: f32 = 524_288.0;
    /// Dynamic range, A-weighted, in dB below a sine at full scale.
    pub const DYNAMIC_RANGE: f64 = 100.0;
    /// What A-weighting takes off white noise up to half the sample rate, in dB.
    const A_WEIGHTING: f64 = 2.5;
    /// Distortion of a sine at full scale, in dB. With the noise it makes the 90 dB
    /// of S/(N+D).
    pub const DISTORTION: f64 = -90.8;
    /// Lowest frequency that Ensoniq gives for the instrument, in Hz.
    pub const LOW_END: f64 = 2.0;

    /// Every second tap of the 47-tap half-band filter that doubles the sample rate,
    /// from the centre out; the others are 0, and 0.5 in the centre. It is the
    /// equiripple filter for the datasheet's figures: 0.06 dB of ripple up to 20 kHz,
    /// 6 dB down at 22.05 kHz and at least 43 dB from 24.1 kHz.
    const HALF_BAND: [f64; 12] = [
        0.317_566_17,
        -0.103_886_13,
        0.060_021_24,
        -0.040_478_07,
        0.029_128_14,
        -0.021_571_28,
        0.016_135_85,
        -0.012_049_25,
        0.008_894_01,
        -0.006_430_68,
        0.004_508_09,
        -0.005_191_26,
    ];

    /// Zeroth-order modified Bessel function, for the Kaiser window.
    fn bessel(x: f64) -> f64 {
        let (mut sum, mut term) = (1.0, 1.0);
        for k in 1..40 {
            term *= (x / 2.0 / f64::from(k)).powi(2);
            sum += term;
        }
        sum
    }

    /// The filter's answer to one sample, `PHASES` values a sample, `TAPS` samples long.
    ///
    /// Behind the doubled rate comes a plain low-pass at half the host's rate, or at
    /// 44.1 kHz, where the filter's own range ends. It keeps what the host cannot carry
    /// from folding back.
    fn answer(rate: f64) -> Vec<f64> {
        let native = f64::from(SAMPLE_RATE);
        let edge = rate.min(2.0 * native) / native;
        // What the half-band filter leaves of the length.
        let half = AHEAD as f64 - 11.5;
        let window =
            |t: f64| bessel(8.3 * (1.0 - (t / half).powi(2)).max(0.0).sqrt()) / bessel(8.3);
        let low_pass = |i: isize| {
            let t = i as f64 / PHASES as f64;
            if t.abs() >= half {
                0.0
            } else if i == 0 {
                edge
            } else {
                (PI * edge * t).sin() / (PI * t) * window(t)
            }
        };
        let length = TAPS * PHASES;
        let plain: Vec<f64> = (0..=length)
            .map(|i| low_pass(i as isize - length as isize / 2))
            .collect();
        let at = |i: isize| usize::try_from(i).ok().and_then(|i| plain.get(i));
        (0..=length as isize)
            .map(|i| {
                let sides = HALF_BAND.iter().enumerate().map(|(k, tap)| {
                    // These lie at odd halves of a sample.
                    let away = (2 * k as isize + 1) * PHASES as isize / 2;
                    tap * (at(i - away).unwrap_or(&0.0) + at(i + away).unwrap_or(&0.0))
                });
                0.5 * plain[i as usize] + sides.sum::<f64>()
            })
            .collect()
    }

    pub struct Dac {
        /// Weights of the samples, oldest first, for every phase and one more.
        table: Box<[[f32; TAPS]]>,
        /// The last samples as converted, twice, so that any stretch is in one piece.
        line: [[f32; 2 * LINE]; 2],
        at: usize,
        noise: f32,
        seed: u64,
        cubic: f32,
        /// Charge of the output capacitors, and how fast they follow.
        charge: [f32; 2],
        leak: f32,
    }

    impl Dac {
        /// A converter whose output is read `rate` times a second.
        #[must_use]
        pub fn new(rate: f64) -> Self {
            let answer = answer(rate);
            let table = (0..=PHASES)
                .map(|p| std::array::from_fn(|k| answer[(TAPS - 1 - k) * PHASES + p] as f32))
                .collect();
            let sine = 0.5_f64.sqrt();
            let floor = sine * 10_f64.powf((A_WEIGHTING - DYNAMIC_RANGE) / 20.0);
            Self {
                table,
                line: [[0.0; 2 * LINE]; 2],
                at: 0,
                // Four even random numbers of width 1 add up to a third in power.
                noise: (floor * 3_f64.sqrt()) as f32,
                seed: 0x9E37_79B9_7F4A_7C15,
                // A sine cubed has a quarter of its height in the third harmonic.
                cubic: (4.0 * 10_f64.powf(DISTORTION / 20.0)) as f32,
                charge: [0.0; 2],
                leak: (1.0 - (-TAU * LOW_END / rate).exp()) as f32,
            }
        }

        /// Forgets everything that was converted.
        pub fn reset(&mut self) {
            self.line = [[0.0; 2 * LINE]; 2];
            self.charge = [0.0; 2];
        }

        fn hiss(&mut self) -> f32 {
            // Xorshift; its four words of 16 bits are close to a normal distribution.
            self.seed ^= self.seed << 13;
            self.seed ^= self.seed >> 7;
            self.seed ^= self.seed << 17;
            let sum: u32 = (0..4)
                .map(|n| (self.seed >> (16 * n)) as u32 & 0xFFFF)
                .sum();
            (sum as f32 / 65_536.0 - 2.0) * self.noise
        }

        /// Takes the next sample.
        #[inline]
        pub fn push(&mut self, x: [f32; 2]) {
            self.at = (self.at + 1) % LINE;
            for (c, x) in x.into_iter().enumerate() {
                // The chip leaves out the last 4 bits of the ESP2's 24.
                let word = (x * FULL_SCALE).floor() / FULL_SCALE;
                let y = word + self.hiss();
                self.line[c][self.at] = y;
                self.line[c][self.at + LINE] = y;
            }
        }

        /// The output `t` (0 to 1) after the sample that was pushed `AHEAD + back`
        /// samples before the last one. `back` is at most `LINE - TAPS`.
        #[inline]
        pub fn output(&mut self, back: usize, t: f32) -> [f32; 2] {
            let place = t * PHASES as f32;
            let phase = (place as usize).min(PHASES - 1);
            let part = place - phase as f32;
            let (a, b) = (&self.table[phase], &self.table[phase + 1]);
            let mut weights = [0.0; TAPS];
            for (w, (a, b)) in weights.iter_mut().zip(a.iter().zip(b)) {
                *w = a + (b - a) * part;
            }
            let from = self.at + LINE + 1 - TAPS - back;
            std::array::from_fn(|c| {
                let x: &[f32; TAPS] = self.line[c][from..from + TAPS]
                    .try_into()
                    .expect("length matches");
                // In eight lanes, which the compiler turns into vectors.
                let mut sums = [0.0_f32; 8];
                for (x, w) in x.as_chunks::<8>().0.iter().zip(weights.as_chunks::<8>().0) {
                    for (sum, (x, w)) in sums.iter_mut().zip(x.iter().zip(w)) {
                        *sum += x * w;
                    }
                }
                let y: f32 = sums.iter().sum();
                let y = y + self.cubic * y * y * y;
                let out = y - self.charge[c];
                self.charge[c] += self.leak * out;
                out
            })
        }
    }

    /// Convert causally by delaying output by AHEAD native samples.
    pub struct Stereo {
        dac: Dac,
        cursor: f64,
        step: f64,
        active: bool,
    }
    impl Stereo {
        pub fn new(host_rate: f32) -> Self {
            Self {
                dac: Dac::new(host_rate as f64),
                cursor: 1.,
                step: SAMPLE_RATE as f64 / host_rate as f64,
                active: false,
            }
        }
        pub fn silence(&mut self) {
            if self.active {
                self.dac.reset();
                self.active = false;
                self.cursor = 1.;
            }
        }
        pub fn tick(&mut self, mut generate: impl FnMut() -> [f32; 2]) -> [f32; 2] {
            self.active = true;
            while self.cursor >= 1. {
                self.dac.push(generate());
                self.cursor -= 1.;
            }
            let out = self.dac.output(0, self.cursor as f32);
            self.cursor += self.step;
            out
        }
    }
}

/// VSTSID square ring modulator (Paul Kellett / Igor Zinken, MIT)
/// and the original low-pass section at a fixed modulation point.
pub mod sid {
    use std::f32::consts::{PI, TAU};
    #[derive(Default)]
    pub struct Filter {
        phase: f32,
        x: [f32; 2],
        y: [f32; 2],
    }
    impl Filter {
        pub fn ring(&mut self, fs: f32, x: f32, rate: f32) -> f32 {
            if rate == 0. {
                return x;
            }
            let rate = (0.0625 / 1000.) * (rate * 10000.);
            let step = TAU * 100. * (160. * rate) / fs;
            let gain = if self.phase.sin() >= 0. { 0.5 } else { -0.5 };
            self.phase = (self.phase + step) % TAU;
            x * gain
        }
        pub fn low(&mut self, fs: f32, x: f32, cutoff: f32, res: f32) -> f32 {
            let angle = PI * cutoff.clamp(15., 0.46 * fs) / fs;
            let c = 1. / angle.tan();
            let a1 = 1. / (1. + res * c + c * c);
            let b1 = 2. * (1. - c * c) * a1;
            let b2 = (1. - res * c + c * c) * a1;
            let y = a1 * x + 2. * a1 * self.x[0] + a1 * self.x[1] - b1 * self.y[0] - b2 * self.y[1];
            self.x = [x, self.x[0]];
            self.y = [y, self.y[0]];
            y
        }
    }
}

/// Lumen polyphonic LFO and state variable filter, MIT.
pub mod lumen {
    use std::f32::consts::{PI, SQRT_2, TAU};
    #[derive(Default)]
    pub struct Lfo {
        phase: f64,
        age: f64,
        rng: u32,
        sample: f32,
    }
    impl Lfo {
        pub fn reset(&mut self, seed: u32) {
            self.phase = 0.;
            self.age = 0.;
            self.rng = seed.max(1);
            self.draw();
        }
        fn draw(&mut self) {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 17;
            self.rng ^= self.rng << 5;
            self.sample = self.rng as i32 as f32 * (1. / 2147483648.);
        }
        pub fn tick(
            &mut self,
            fs: f32,
            rate: f32,
            beat_step: f64,
            div: Option<u8>,
            shape: u8,
            fade: f32,
        ) -> f32 {
            let x = self.phase as f32;
            let mut out = match shape {
                0 => (TAU * x).sin(),
                1 => {
                    if self.phase < 0.25 {
                        4. * x
                    } else if self.phase < 0.75 {
                        2. - 4. * x
                    } else {
                        4. * x - 4.
                    }
                }
                2 => 2. * x - 1.,
                3 => 1. - 2. * x,
                4 => {
                    if self.phase < 0.5 {
                        1.
                    } else {
                        -1.
                    }
                }
                _ => self.sample,
            };
            if fade > 0.001 {
                out *= (self.age / fade as f64).min(1.) as f32;
            }
            self.phase += if let Some(div) = div {
                let beats = 16. / ((1_u32 << (div.min(23) / 3)) as f64);
                beat_step / (beats * [1., 1.5, 2. / 3.][(div % 3) as usize])
            } else {
                rate as f64 / fs as f64
            };
            if self.phase >= 1. {
                self.phase = self.phase.fract();
                self.draw();
            }
            self.age += 1. / fs as f64;
            out
        }
    }
    #[derive(Default)]
    pub struct Svf {
        stage: [[f32; 2]; 2],
    }
    impl Svf {
        fn update(z: &mut [f32; 2], x: f32, g: f32, k: f32, mode: u8) -> f32 {
            let a = 1. / (1. + g * (g + k));
            let b = g * a;
            let c = g * b;
            let high = x - z[1];
            let band = a * z[0] + b * high;
            let low = z[1] + b * z[0] + c * high;
            *z = [2. * band - z[0], 2. * low - z[1]];
            match mode {
                2 => x - k * band - low,
                3 => k * band,
                4 => x - k * band,
                _ => low,
            }
        }
        pub fn tick(&mut self, fs: f32, x: f32, hz: f32, res: f32, mode: u8) -> f32 {
            let g = (PI * hz.clamp(20., (0.49 * fs).min(20000.)) / fs).tan();
            let q = 0.5 * (4.585 * res.clamp(0., 1.)).exp2();
            let y = Self::update(&mut self.stage[0], x, g, (1. / q).max(1. / 12.), mode);
            if mode == 1 {
                Self::update(&mut self.stage[1], y, g, SQRT_2, mode)
            } else {
                y
            }
        }
    }
}

/// GayageumSynth string and five body modes, MIT. The Atlas voice
/// supplies the existing preallocated string delay and a seeded exciter.
pub mod silk {
    use std::f32::consts::TAU;
    #[derive(Default)]
    pub struct StringLoop {
        last: f32,
    }
    impl StringLoop {
        pub fn tick(
            &mut self,
            read: impl Fn(usize) -> f32,
            period: f32,
            hz: f32,
            damping: f32,
        ) -> f32 {
            let period = period.max(2.);
            let i = period as usize;
            let d = period.fract();
            let h0 = -d * (d - 1.) * (d - 2.) / 6.;
            let h1 = (d + 1.) * (d - 1.) * (d - 2.) / 2.;
            let h2 = -(d + 1.) * d * (d - 2.) / 2.;
            let h3 = (d + 1.) * d * (d - 1.) / 6.;
            let x = h0 * read(i - 1) + h1 * read(i) + h2 * read(i + 1) + h3 * read(i + 2);
            let coeff = (damping * 0.95 + 0.05).clamp(0.05, 0.95);
            let base = 0.93 + damping * 0.0699;
            let gain = base.powf(165. / hz.max(1.) * 0.5).clamp(0.93, 0.99999);
            let y = gain * (x + coeff * self.last) / (1. + coeff);
            self.last = x;
            y
        }
        pub fn excite(n: usize, period: f32, noise: f32, blend: f32) -> f32 {
            let len = ((period * 1.5) as usize).clamp(10, 128);
            if n >= len {
                return 0.;
            }
            let p = n as f32 / len as f32;
            let triangle = if p < 0.5 { 2. * p } else { 2. - 2. * p };
            triangle * (1. - blend) + noise * (1. - p) * 2. * blend
        }
    }
    #[derive(Default)]
    struct Resonance {
        a: [f32; 2],
        b: [f32; 3],
        z: [f32; 2],
    }
    impl Resonance {
        fn tick(&mut self, x: f32) -> f32 {
            let y = self.b[0] * x + self.z[0];
            self.z = [
                self.b[1] * x - self.a[0] * y + self.z[1],
                self.b[2] * x - self.a[1] * y,
            ];
            y
        }
    }
    pub struct Body {
        modes: [Resonance; 5],
    }
    impl Body {
        pub fn new(fs: f32) -> Self {
            let modes = [
                [180., 15., 4.5_f32],
                [380., 18., 3.5],
                [720., 12., 2.8],
                [1200., 10., 2.2],
                [2400., 8., 1.5],
            ]
            .map(|[hz, q, gain]| {
                let (s, c) = (TAU * hz / fs).sin_cos();
                let alpha = s / (2. * q);
                let a = gain.sqrt();
                let den = 1. + alpha / a;
                Resonance {
                    a: [-2. * c / den, (1. - alpha / a) / den],
                    b: [
                        (1. + alpha * a) / den,
                        -2. * c / den,
                        (1. - alpha * a) / den,
                    ],
                    z: [0.; 2],
                }
            });
            Self { modes }
        }
        pub fn reset(&mut self) {
            for r in &mut self.modes {
                r.z = [0.; 2];
            }
        }
        pub fn tick(&mut self, x: f32, amount: f32) -> f32 {
            let mut wet = 0.;
            for r in &mut self.modes {
                wet += r.tick(x);
            }
            x * (1. - amount * 0.6) + wet * amount * 0.35
        }
    }
}

/// Syrinx's two oversampled nonlinear sources and stepped trachea return.
pub mod syrinx {
    struct Source {
        x: f32,
        y: f32,
        initial: f32,
    }
    impl Source {
        fn new(initial: f32) -> Self {
            Self {
                x: initial,
                y: 0.,
                initial,
            }
        }
        fn tick(&mut self, fs: f32, g: f32, alpha: f32, beta: f32) -> f32 {
            let steps = ((g / (0.06 * fs)).ceil() as usize).clamp(16, 64);
            let dt = 1. / (fs * steps as f32);
            let g2 = g * g;
            let (mut x, mut y) = (self.x, self.y);
            for _ in 0..steps {
                let dy = -alpha * g2 - beta * g2 * x - g2 * x * x * x - g * x * x * y + g2 * x * x
                    - g * x * y;
                x += y * dt;
                y += dy * dt;
            }
            if !(x.abs() < 1e6 && y.abs() < 1e12) {
                x = self.initial;
                y = 0.;
            }
            self.x = x;
            self.y = y;
            y / g
        }
    }
    pub struct Pair {
        a: Source,
        b: Source,
        delay: [f32; 64],
        pos: usize,
    }
    impl Default for Pair {
        fn default() -> Self {
            Self {
                a: Source::new(1e-4),
                b: Source::new(1.5e-4),
                delay: [0.; 64],
                pos: 0,
            }
        }
    }
    impl Pair {
        pub fn tick(
            &mut self,
            fs: f32,
            hz: f32,
            pressure: f32,
            coupling: f32,
            offset: f32,
            beta: f32,
            delay: f32,
        ) -> f32 {
            let g = (hz / 0.17061).clamp(800., 200000.);
            let g2 = g * (1. + offset) * (1. + coupling * 0.02);
            let alpha = 0.05 + 0.4 * pressure;
            let mut drive = alpha;
            if coupling > 0. && delay > 0. {
                let whole = delay as usize;
                let a = self.pos.wrapping_sub(whole) & 63;
                let prev = self.delay[a] * (1. - delay.fract())
                    + self.delay[(a + 63) & 63] * delay.fract();
                let push = pressure.max(0.).sqrt();
                let inj = push * (self.a.y / g) + push * (self.b.y / g2);
                let next = coupling * 0.5 * inj - 0.9 * prev;
                self.delay[self.pos] = next;
                self.pos = (self.pos + 1) & 63;
                drive -= 0.40 * next;
            }
            let amp = 0.5 + 3.4 * alpha + 0.62 * beta;
            let x = self.a.tick(fs, g, drive, beta) * 5. / amp;
            if coupling <= 0. {
                return x;
            }
            let y = self.b.tick(fs, g2, drive, beta) * 5. / amp;
            x * (1. - coupling * 0.4) + y * coupling * 0.4
        }
    }
}

/// ReplicantPeak's two- and four-pole filters, diode and 2x decimator, MIT.
pub mod peak {
    const DENORMAL_GUARD: f32 = 1.0e-20;

    #[inline]
    fn flush(x: f32) -> f32 {
        if !x.is_finite() || x.abs() < DENORMAL_GUARD {
            0.0
        } else {
            x
        }
    }
    #[inline]
    pub fn ota_sat(x: f32) -> f32 {
        x / (1.0 + 0.33 * x.abs())
    }

    #[inline]
    pub fn analog_diode_sat(x: f32, drive: f32) -> f32 {
        let xin = x * drive;
        // Monotonic asymmetric transfer curve generating even harmonics (2nd and 4th)
        // with different positive/negative diode saturation thresholds without rectification.
        if xin >= 0.0 {
            xin / (1.0 + 0.75 * xin)
        } else {
            xin / (1.0 - 1.25 * xin)
        }
    }
    #[derive(Clone, Copy, Default)]
    pub struct HalfBand2x {
        a1: f32,
        a2: f32,
        b1: f32,
        b2: f32,
        xa1: f32,
        xa2: f32,
        xb1: f32,
        xb2: f32,
    }

    impl HalfBand2x {
        const CA1: f32 = 0.077_115_08;
        const CA2: f32 = 0.506_064_7;
        const CB1: f32 = 0.265_968_53;
        const CB2: f32 = 0.779_658_46;

        pub fn reset(&mut self) {
            *self = Self::default();
        }

        #[inline]
        pub fn downsample(&mut self, s0: f32, s1: f32) -> f32 {
            // Even branch (2 cascaded 1st-order allpass sections on s0)
            let ya1 = Self::CA1 * (s0 - self.a1) + self.xa1;
            self.xa1 = s0;
            self.a1 = flush(ya1);
            let ya2 = Self::CA2 * (ya1 - self.a2) + self.xa2;
            self.xa2 = ya1;
            self.a2 = flush(ya2);

            // Odd branch (2 cascaded 1st-order allpass sections on s1)
            let yb1 = Self::CB1 * (s1 - self.b1) + self.xb1;
            self.xb1 = s1;
            self.b1 = flush(yb1);
            let yb2 = Self::CB2 * (yb1 - self.b2) + self.xb2;
            self.xb2 = yb1;
            self.b2 = flush(yb2);

            0.5 * (ya2 + yb2)
        }
    }

    #[derive(Clone, Copy, Default)]
    pub struct OtaFilter {
        // 2-pole OTA SVF states
        ic1: f32,
        ic2: f32,
        // 4-pole cascaded OTA ladder states
        s0: f32,
        s1: f32,
        s2: f32,
        s3: f32,
    }

    impl OtaFilter {
        pub fn reset(&mut self) {
            self.ic1 = 0.0;
            self.ic2 = 0.0;
            self.s0 = 0.0;
            self.s1 = 0.0;
            self.s2 = 0.0;
            self.s3 = 0.0;
        }

        #[inline]
        pub fn tick(
            &mut self,
            input: f32,
            cutoff_hz: f32,
            q: f32,
            mode: u8,
            poles: u8,
            sample_rate: f32,
        ) -> f32 {
            let nyquist = sample_rate * 0.49;
            let fc = cutoff_hz.clamp(12.0, nyquist);

            if poles == 1 {
                // 12 dB/oct: 2-pole OTA State Variable Filter
                let g = (std::f32::consts::PI * fc / sample_rate).tan();
                let damping = 2.0 - 1.95 * q.clamp(0.0, 0.999);
                let k = damping.max(0.02);
                let a1 = 1.0 / (1.0 + g * (g + k));
                let a2 = g * a1;
                let a3 = g * a2;

                let v3 = input - self.ic2;
                let v1 = a1 * self.ic1 + a2 * v3;
                let v1_sat = ota_sat(v1 * 1.2) / 1.2;
                let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
                self.ic1 = 2.0 * v1_sat - self.ic1;
                self.ic2 = 2.0 * v2 - self.ic2;
                self.ic1 = flush(self.ic1);
                self.ic2 = flush(self.ic2);

                let low = v2;
                let band = v1;
                let high = input - k * v1 - v2;
                match mode {
                    0 => low,
                    1 => band,
                    _ => high,
                }
            } else {
                // 24 dB/oct: 4-pole cascaded OTA ladder with gentle per-stage OTA
                // saturation, bass-drop compensation, and calibrated self-oscillation.
                let w = (std::f32::consts::PI * fc / sample_rate).min(1.48);
                let g = w.tan();
                let big_g = g / (1.0 + g);

                let q_clamped = q.clamp(0.0, 1.0);
                // Bass-drop compensation keeps low-end punch when resonance is raised.
                let input_comp = input * (1.0 + 0.55 * q_clamped);
                // Feedback reaches clean musical self-oscillation at q >= 0.95.
                let k = 4.45 * q_clamped;
                let fb = k * ota_sat(self.s3 * 1.4);
                let u = ota_sat(input_comp - fb);

                #[inline]
                fn stage_sat(x: f32) -> f32 {
                    x / (1.0 + 0.08 * x.abs())
                }

                // Stage 0 (with gentle per-stage OTA saturation)
                let v0 = big_g * (u - self.s0);
                let y0 = stage_sat(v0 + self.s0);
                self.s0 = flush(y0 + v0);

                // Stage 1
                let v1 = big_g * (y0 - self.s1);
                let y1 = stage_sat(v1 + self.s1);
                self.s1 = flush(y1 + v1);

                // Stage 2
                let v2 = big_g * (y1 - self.s2);
                let y2 = stage_sat(v2 + self.s2);
                self.s2 = flush(y2 + v2);

                // Stage 3
                let v3 = big_g * (y2 - self.s3);
                let y3 = stage_sat(v3 + self.s3);
                self.s3 = flush(y3 + v3);

                match mode {
                    0 => y3,
                    1 => 3.0 * (y1 - y3),
                    _ => u - 4.0 * y0 + 6.0 * y1 - 4.0 * y2 + y3,
                }
            }
        }
    }
    #[derive(Default)]
    pub struct Stage {
        filter: OtaFilter,
        decimator: HalfBand2x,
        last: f32,
    }
    impl Stage {
        pub fn tick(
            &mut self,
            fs: f32,
            x: f32,
            hz: f32,
            res: f32,
            mode: u8,
            poles: u8,
            drive: f32,
        ) -> f32 {
            let mid = 0.5 * (x + self.last);
            self.last = x;
            let mut step =
                |v| analog_diode_sat(self.filter.tick(v, hz, res, mode, poles, 2. * fs), drive);
            self.decimator.downsample(step(mid), step(x))
        }
    }
}

/// Vane's synthetic breath envelope and damped resonator, Unlicense.
pub mod vane {
    #[derive(Default, PartialEq, Eq)]
    enum Stage {
        #[default]
        Idle,
        Attack,
        Decay,
        Sustain,
        Release,
    }
    #[derive(Default)]
    pub struct Breath {
        stage: Stage,
        level: f32,
        peak: f32,
        phase: f32,
        release_from: f32,
    }
    impl Breath {
        pub fn on(&mut self, velocity: f32, legato: bool, resume: f32) {
            self.peak = velocity.clamp(0., 1.);
            if legato && self.stage == Stage::Idle && resume > 0. {
                self.level = resume.clamp(0., 1.);
            }
            if legato && (self.stage != Stage::Idle || self.level > 0.) {
                self.stage = Stage::Sustain;
                return;
            }
            self.stage = Stage::Attack;
            self.phase = 0.;
        }
        pub fn off(&mut self) {
            if self.stage != Stage::Idle && self.stage != Stage::Release {
                self.release_from = self.level;
                self.phase = 0.;
                self.stage = Stage::Release;
            }
        }
        pub fn tick(
            &mut self,
            fs: f32,
            [attack, decay, sustain, release, velocity]: [f32; 5],
        ) -> f32 {
            let dt = (1. / fs as f64) as f32 * 1000.;
            match self.stage {
                Stage::Idle => return 0.,
                Stage::Attack => {
                    let ms = (attack * (1. - 0.85 * (velocity * self.peak))).max(1.);
                    self.phase += dt;
                    if self.phase >= ms {
                        self.stage = Stage::Decay;
                        self.phase = 0.;
                        self.level = self.peak;
                    } else {
                        self.level = self.peak * (self.phase / ms);
                    }
                }
                Stage::Decay => {
                    let ms = decay.max(1.);
                    self.phase += dt;
                    let target = self.peak * sustain;
                    if self.phase >= ms {
                        self.stage = Stage::Sustain;
                        self.level = target;
                    } else {
                        self.level = self.peak + (target - self.peak) * (self.phase / ms);
                    }
                }
                Stage::Sustain => self.level += (self.peak * sustain - self.level) * 0.05,
                Stage::Release => {
                    self.phase += dt;
                    let ms = release.max(1.);
                    if self.phase >= ms {
                        *self = Self::default();
                    } else {
                        self.level = self.release_from * (1. - self.phase / ms);
                    }
                }
            }
            self.level = self.level.clamp(0., 1.);
            self.level
        }
    }
    pub struct Comb {
        line: Vec<f32>,
        pos: usize,
        lp: f32,
    }
    impl Comb {
        pub fn new(fs: f32) -> Self {
            Self {
                line: vec![0.; (fs as f64 / 20.) as usize + 8],
                pos: 0,
                lp: 0.,
            }
        }
        pub fn reset(&mut self) {
            self.line.fill(0.);
            self.pos = 0;
            self.lp = 0.;
        }
        pub fn tick(&mut self, fs: f32, hz: f32, x: f32, feedback: f32, damping: f32) -> f32 {
            let len = self.line.len();
            let delay = ((fs as f64 / (hz.max(20.) as f64)) as f32).clamp(2., len as f32 - 2.);
            let mut read = self.pos as f32 - delay;
            if read < 0. {
                read += len as f32;
            }
            let i = (read as usize).min(len - 1);
            let y = self.line[i] + read.fract() * (self.line[(i + 1) % len] - self.line[i]);
            self.lp += damping * (y - self.lp);
            let out = x + feedback * self.lp;
            self.line[self.pos] = out;
            self.pos = (self.pos + 1) % len;
            out
        }
    }
}
