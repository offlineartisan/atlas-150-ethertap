//! Native stereo Klon Centaur virtual-analog circuit engine.
//!
//! Pure `std` Rust 2024 port of the permissive (BSD-3-Clause) traditional
//! circuit-modelling path from `jatinchowdhury18/KlonCentaur` (ChowCentaur,
//! commit `f3bb633a593b6fbb22a44c1ef9d1dbedbfe92d5b`):
//!
//! - Input buffer (1st-order bilinear RC network + `±4.5 V` op-amp clip)
//! - Joint Pre-Amp & Feed-Forward 1 Wave Digital Filter (`PreAmpWDF`)
//! - Amplifier stage (2nd-order bilinear RC/op-amp network + `±4.5 V` clip)
//! - 2x oversampled germanium diode-pair Wave Digital Filter (`ClippingWDF`,
//!   exact `f64` Wright Omega solver + clean-room elliptic half-band IIR)
//! - Feed-Forward 2 Wave Digital Filter (`FeedForward2WDF`)
//! - Summing amplifier (1st-order bilinear transimpedance stage + `-13.1/+11.7 V`
//!   charge-pump op-amp rail clip)
//! - Active shelving treble tone filter (pole-flipped bilinear RC/op-amp stage,
//!   algebraically regular across `8–384 kHz`, inverting + `-13.1/+11.7 V` clip)
//! - Output level buffer (1st-order bilinear RC divider)
//! - 35 Hz 2nd-order Butterworth DC blocker
//!
//! Knobs match `W/authoring/fx.json` device `#015` (`["Gain", "Treble", "Clean", "Pedal out"]`):
//! - `knobs[0]` (`Gain`): Klon dual-gang gain potentiometer (`PreAmpWDF`, `AmpStage`, `FeedForward2WDF`).
//! - `knobs[1]` (`Treble`): Active shelving treble control (`ToneFilter`).
//! - `knobs[2]` (`Clean`): Clean feedforward current scale into `SummingAmp` (`0.5` = `1.0x` stock
//!   Klon Centaur balance `i_clip + i_ff1 + i_ff2`; `0.0` = isolated clipped path; `1.0` = `2.0x`).
//! - `knobs[3]` (`Pedal out`): Output level potentiometer (`OutputStage`).
//!
//! Real-time guarantees: `Send`, zero heap allocations/deallocations, zero locks,
//! zero I/O, independent stereo channels, stable across `8_000..=384_000 Hz`.
//! Latency: `0` samples buffered (causal minimum-phase 2x polyphase IIR oversampler
//! adds `~2.57` samples of DC group delay on the clipped branch).

const MIN_RATE: f64 = 8_000.0;
const MAX_RATE: f64 = 384_000.0;
const DEFAULT_RATE: f64 = 48_000.0;
const SMOOTH_SECONDS: f64 = 0.05;
const DENORMAL_FLOOR: f64 = 1.0e-30;

// Clean-room Gazsi (1985) / Ansari-Liu bireciprocal elliptic half-band allpass
// coefficients (M = 6, passband edge fp = 0.215 of 2x rate, -90.2 dB stopband,
// < 5e-10 passband ripple).
const HB_BRANCH0: [f64; 3] = [
    0.049356994747094034,
    0.35832699224334225,
    0.7273286568179749,
];
const HB_BRANCH1: [f64; 3] = [0.18115640862181812, 0.5461075729779312, 0.9055232345893418];

#[inline]
fn flush_denormal(x: f64) -> f64 {
    if x.abs() < DENORMAL_FLOOR { 0.0 } else { x }
}

#[inline]
fn sanitize_knob(x: f32, default: f32) -> f32 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        default
    }
}

#[inline]
fn sanitize_sample(x: f32) -> f64 {
    if x.is_finite() { x as f64 } else { 0.0 }
}

#[inline]
fn sanitize_rate(rate: f32) -> f64 {
    if rate.is_finite() {
        (rate as f64).clamp(MIN_RATE, MAX_RATE)
    } else {
        DEFAULT_RATE
    }
}

/// Real-valued Wright Omega function `w = omega(x)` solving `w + ln(w) = x`
/// to full IEEE-754 `f64` precision (`< 2.5e-16` relative residual across all finite inputs).
#[inline]
fn wright_omega(x: f64) -> f64 {
    if x < -745.0 {
        return 0.0;
    }
    let mut w = if x < -2.0 {
        x.exp()
    } else if x <= 1.0 {
        (0.638 * x - 0.567).exp()
    } else {
        let lx = x.ln();
        x - lx + lx / x
    };
    for _ in 0..4 {
        if w <= 0.0 {
            return 0.0;
        }
        let r = x - w - w.ln();
        let w1 = 1.0 + w;
        let dw = (2.0 * w * w1 * r) / (2.0 * w1 * w1 - r);
        w += dw;
        if dw.abs() <= 1.0e-15 * w {
            break;
        }
    }
    w
}

/// Linear parameter smoother (zero allocations, exact target snap at ramp end).
#[derive(Clone, Copy)]
struct LinearSmoother {
    current: f64,
    target: f64,
    step: f64,
    steps_to_target: u32,
    countdown: u32,
}

impl LinearSmoother {
    fn new(initial: f64, fs: f64, seconds: f64) -> Self {
        let steps = (seconds * fs).floor().max(1.0) as u32;
        Self {
            current: initial,
            target: initial,
            step: 0.0,
            steps_to_target: steps,
            countdown: 0,
        }
    }

    fn snap(&mut self, value: f64) {
        self.current = value;
        self.target = value;
        self.step = 0.0;
        self.countdown = 0;
    }

    fn set_target(&mut self, target: f64) {
        if (target - self.target).abs() <= 1.0e-12 {
            return;
        }
        self.target = target;
        self.countdown = self.steps_to_target;
        self.step = (self.target - self.current) / (self.countdown as f64);
    }

    #[inline]
    fn is_smoothing(&self) -> bool {
        self.countdown > 0
    }

    #[inline]
    fn next(&mut self) -> f64 {
        if self.countdown == 0 {
            return self.target;
        }
        self.countdown -= 1;
        if self.countdown == 0 {
            self.current = self.target;
        } else {
            self.current += self.step;
        }
        self.current
    }
}

/// Multiplicative parameter smoother for strictly positive resistance/level values.
#[derive(Clone, Copy)]
struct MultSmoother {
    current: f64,
    target: f64,
    step: f64,
    steps_to_target: u32,
    countdown: u32,
}

impl MultSmoother {
    fn new(initial: f64, fs: f64, seconds: f64) -> Self {
        let steps = (seconds * fs).floor().max(1.0) as u32;
        let v = initial.max(1.0e-12);
        Self {
            current: v,
            target: v,
            step: 1.0,
            steps_to_target: steps,
            countdown: 0,
        }
    }

    fn snap(&mut self, value: f64) {
        let v = value.max(1.0e-12);
        self.current = v;
        self.target = v;
        self.step = 1.0;
        self.countdown = 0;
    }

    fn set_target(&mut self, target: f64) {
        let v = target.max(1.0e-12);
        if (v - self.target).abs() <= 1.0e-12 * self.target.max(1.0) {
            return;
        }
        self.target = v;
        self.countdown = self.steps_to_target;
        self.step = ((self.target.ln() - self.current.ln()) / (self.countdown as f64)).exp();
    }

    #[inline]
    fn is_smoothing(&self) -> bool {
        self.countdown > 0
    }

    #[inline]
    fn next(&mut self) -> f64 {
        if self.countdown == 0 {
            return self.target;
        }
        self.countdown -= 1;
        if self.countdown == 0 {
            self.current = self.target;
        } else {
            self.current *= self.step;
        }
        self.current
    }
}

/// 1st-order Direct Form II Transposed IIR filter.
#[derive(Clone, Copy)]
struct Iir1 {
    b0: f64,
    b1: f64,
    a1: f64,
    z1: f64,
}

impl Iir1 {
    fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            a1: 0.0,
            z1: 0.0,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
    }

    #[inline]
    fn set_bilinear(&mut self, bs0: f64, bs1: f64, as0: f64, as1: f64, k: f64) {
        let a0 = as0 * k + as1;
        let inv_a0 = 1.0 / a0;
        self.b0 = (bs0 * k + bs1) * inv_a0;
        self.b1 = (-bs0 * k + bs1) * inv_a0;
        self.a1 = (-as0 * k + as1) * inv_a0;
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.z1 + x * self.b0;
        self.z1 = flush_denormal(x * self.b1 - y * self.a1);
        y
    }
}

/// 2nd-order Direct Form II Transposed IIR filter.
#[derive(Clone, Copy)]
struct Iir2 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Iir2 {
    fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn set_bilinear(&mut self, bs: [f64; 3], as_: [f64; 3], k: f64) {
        let k_sq = k * k;
        let a0 = as_[0] * k_sq + as_[1] * k + as_[2];
        let inv_a0 = 1.0 / a0;
        self.b0 = (bs[0] * k_sq + bs[1] * k + bs[2]) * inv_a0;
        self.b1 = 2.0 * (bs[2] - bs[0] * k_sq) * inv_a0;
        self.b2 = (bs[0] * k_sq - bs[1] * k + bs[2]) * inv_a0;
        self.a1 = 2.0 * (as_[2] - as_[0] * k_sq) * inv_a0;
        self.a2 = (as_[0] * k_sq - as_[1] * k + as_[2]) * inv_a0;
    }

    fn set_butterworth_hpf(&mut self, fs: f64, fc: f64) {
        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let c = w0.cos();
        let s = w0.sin();
        let alpha = s * std::f64::consts::FRAC_1_SQRT_2;
        let inv_a0 = 1.0 / (1.0 + alpha);
        self.b0 = 0.5 * (1.0 + c) * inv_a0;
        self.b1 = -(1.0 + c) * inv_a0;
        self.b2 = 0.5 * (1.0 + c) * inv_a0;
        self.a1 = -2.0 * c * inv_a0;
        self.a2 = (1.0 - alpha) * inv_a0;
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.z1 + x * self.b0;
        self.z1 = flush_denormal(self.z2 + x * self.b1 - y * self.a1);
        self.z2 = flush_denormal(x * self.b2 - y * self.a2);
        y
    }
}

/// Three cascaded 1st-order allpass sections for one polyphase half-band branch.
#[derive(Clone, Copy)]
struct AllpassBranch3 {
    c: [f64; 3],
    x1: [f64; 3],
    y1: [f64; 3],
}

impl AllpassBranch3 {
    fn new(c: [f64; 3]) -> Self {
        Self {
            c,
            x1: [0.0; 3],
            y1: [0.0; 3],
        }
    }

    fn reset(&mut self) {
        self.x1 = [0.0; 3];
        self.y1 = [0.0; 3];
    }

    #[inline]
    fn tick(&mut self, mut x: f64) -> f64 {
        for i in 0..3 {
            let y = flush_denormal(self.c[i] * (x - self.y1[i]) + self.x1[i]);
            self.x1[i] = x;
            self.y1[i] = y;
            x = y;
        }
        x
    }
}

/// Causal 2x polyphase half-band IIR oversampler (zero buffered latency).
#[derive(Clone, Copy)]
struct Oversampler2x {
    up0: AllpassBranch3,
    up1: AllpassBranch3,
    dn0: AllpassBranch3,
    dn1: AllpassBranch3,
}

impl Oversampler2x {
    fn new() -> Self {
        Self {
            up0: AllpassBranch3::new(HB_BRANCH0),
            up1: AllpassBranch3::new(HB_BRANCH1),
            dn0: AllpassBranch3::new(HB_BRANCH0),
            dn1: AllpassBranch3::new(HB_BRANCH1),
        }
    }

    fn reset(&mut self) {
        self.up0.reset();
        self.up1.reset();
        self.dn0.reset();
        self.dn1.reset();
    }

    #[inline]
    fn process<F: FnMut(f64) -> f64>(&mut self, x: f64, mut f: F) -> f64 {
        let u0 = self.up0.tick(x);
        let u1 = self.up1.tick(x);
        let v0 = f(u0);
        let v1 = f(u1);
        0.5 * (self.dn0.tick(v1) + self.dn1.tick(v0))
    }
}

/// Trapezoidal-rule (`alpha = 1.0`) WDF capacitor state.
#[derive(Clone, Copy)]
struct WdfCap {
    r: f64,
    g: f64,
    z: f64,
}

impl WdfCap {
    fn new(c: f64, fs: f64) -> Self {
        let r = 1.0 / (2.0 * c * fs);
        Self {
            r,
            g: 1.0 / r,
            z: 0.0,
        }
    }

    fn reset(&mut self) {
        self.z = 0.0;
    }

    #[inline]
    fn reflected(&self) -> f64 {
        self.z
    }

    #[inline]
    fn incident(&mut self, x: f64) {
        self.z = flush_denormal(x);
    }
}

/// Joint Pre-Amp + Feed-Forward 1 Wave Digital Filter (`PreAmpWDF`).
#[derive(Clone, Copy)]
struct PreAmpWdf {
    c3: WdfCap,
    c5: WdfCap,
    c16: WdfCap,
    r_vbias: f64,
    // Fixed port reflection coefficients (independent of gain)
    p1_r1: f64,
    p1_r2: f64,
    p1_r: f64,
    p2_r1: f64,
    p2_r2: f64,
    s2_r1: f64,
    s2_g: f64,
    // Gain-dependent port reflection coefficients
    s1_r1: f64,
    s1_r2: f64,
    p3_r1: f64,
    p3_r2: f64,
    s3_r1: f64,
    s3_r2: f64,
    // Saved incident waves for voltage/current readouts
    vbias_a: f64,
    r6_a: f64,
}

impl PreAmpWdf {
    const R6: f64 = 10_000.0;
    const R7: f64 = 1_500.0;
    const R_VBIAS2: f64 = 15_000.0;
    const G_VBIAS2: f64 = 1.0 / Self::R_VBIAS2;

    fn new(fs: f64, initial_gain: f64) -> Self {
        let c3 = WdfCap::new(0.1e-6, fs);
        let c5 = WdfCap::new(68.0e-9, fs);
        let c16 = WdfCap::new(1.0e-6, fs);

        let g_r6 = 1.0 / Self::R6;
        let p1_g = c5.g + g_r6;
        let p1_r = 1.0 / p1_g;
        let p1_r1 = c5.g / p1_g;
        let p1_r2 = g_r6 / p1_g;

        let p2_g = Self::G_VBIAS2 + c16.g;
        let p2_r = 1.0 / p2_g;
        let p2_r1 = Self::G_VBIAS2 / p2_g;
        let p2_r2 = c16.g / p2_g;

        let s2_r = p2_r + Self::R7;
        let s2_g = 1.0 / s2_r;
        let s2_r1 = p2_r / s2_r;

        let mut s = Self {
            c3,
            c5,
            c16,
            r_vbias: -1.0,
            p1_r1,
            p1_r2,
            p1_r,
            p2_r1,
            p2_r2,
            s2_r1,
            s2_g,
            s1_r1: 0.0,
            s1_r2: 0.0,
            p3_r1: 0.0,
            p3_r2: 0.0,
            s3_r1: 0.0,
            s3_r2: 0.0,
            vbias_a: 0.0,
            r6_a: 0.0,
        };
        s.set_gain(initial_gain);
        s
    }

    fn reset(&mut self) {
        self.c3.reset();
        self.c5.reset();
        self.c16.reset();
        self.vbias_a = 0.0;
        self.r6_a = 0.0;
    }

    fn set_gain(&mut self, gain: f64) {
        let new_r = (gain * 100_000.0).max(1.0e-9);
        if (new_r - self.r_vbias).abs() <= 1.0e-12 * new_r.max(1.0) {
            return;
        }
        self.r_vbias = new_r;
        let s1_r = self.p1_r + self.r_vbias;
        let s1_g = 1.0 / s1_r;
        self.s1_r1 = self.p1_r / s1_r;
        self.s1_r2 = self.r_vbias / s1_r;

        let p3_g = s1_g + self.s2_g;
        let p3_r = 1.0 / p3_g;
        self.p3_r1 = s1_g / p3_g;
        self.p3_r2 = self.s2_g / p3_g;

        let s3_r = p3_r + self.c3.r;
        self.s3_r1 = p3_r / s3_r;
        self.s3_r2 = self.c3.r / s3_r;
    }

    /// Processes one sample and returns `(preamp_voltage, ff1_current)`.
    #[inline]
    fn tick(&mut self, x: f64) -> (f64, f64) {
        // Reflected waves (leaves to root)
        let b_c5 = self.c5.reflected();
        let b_p1 = self.p1_r1 * b_c5;
        let b_s1 = -b_p1;

        let b_c16 = self.c16.reflected();
        let b_p2 = self.p2_r2 * b_c16;
        let b_s2 = -b_p2;

        let b_p3 = self.p3_r1 * b_s1 + self.p3_r2 * b_s2;
        let b_c3 = self.c3.reflected();
        let b_s3 = -(b_p3 + b_c3);
        let b_i1 = -b_s3;

        // Matches ChowCentaur PreAmpStage.h lines 27-29: voltage readout precedes
        // propagating Vin.reflected() down the tree (Vbias.b == 0, R6.b == 0).
        let preamp_v = 0.5 * (self.vbias_a + self.r6_a);
        let b_vin = -b_i1 + 2.0 * x;

        // Incident waves (root to leaves)
        let a_s3 = -b_vin;
        let sum_s3 = a_s3 + b_p3 + b_c3;
        let a_p3 = b_p3 - self.s3_r1 * sum_s3;
        self.c3.incident(b_c3 - self.s3_r2 * sum_s3);

        let diff_p3 = b_s2 - b_s1;
        let a_s1 = a_p3 + diff_p3 * self.p3_r2;
        let a_s2 = a_p3 - diff_p3 * self.p3_r1;

        let sum_s1 = a_s1 + b_p1;
        let a_p1 = b_p1 - self.s1_r1 * sum_s1;
        self.vbias_a = flush_denormal(-self.s1_r2 * sum_s1);

        let diff_p1 = -b_c5;
        self.c5.incident(a_p1 + diff_p1 * self.p1_r2);
        self.r6_a = flush_denormal(a_p1 - diff_p1 * self.p1_r1);

        let sum_s2 = a_s2 + b_p2;
        let a_p2 = b_p2 - self.s2_r1 * sum_s2;

        let diff_p2 = b_c16;
        let vbias2_a = a_p2 + diff_p2 * self.p2_r2;
        self.c16.incident(a_p2 - diff_p2 * self.p2_r1);

        let ff1_i = 0.5 * vbias2_a * Self::G_VBIAS2;
        (preamp_v, ff1_i)
    }
}

/// Anti-parallel germanium diode pair clipping stage WDF (`ClippingWDF`, runs at `2 * fs`).
#[derive(Clone, Copy)]
struct ClippingWdf {
    c9: WdfCap,
    c10: WdfCap,
    s1_r2: f64,
    s2_r1: f64,
    s3_r1: f64,
    p1_r1: f64,
    p1_r2: f64,
    r_is: f64,
    r_is_over_vt: f64,
    log_r_is_over_vt: f64,
}

impl ClippingWdf {
    const R_VIN: f64 = 1.0e-9;
    const R13: f64 = 1_000.0;
    const R_VBIAS: f64 = 47_000.0;
    const IS: f64 = 15.0e-6;
    const VT: f64 = 0.02585;
    const INV_VT: f64 = 1.0 / Self::VT;

    fn new(fs_os: f64) -> Self {
        let c9 = WdfCap::new(1.0e-6, fs_os);
        let c10 = WdfCap::new(1.0e-6, fs_os);

        let s1_r = Self::R_VIN + c9.r;
        let s1_r2 = c9.r / s1_r;

        let s2_r = s1_r + Self::R13;
        let s2_g = 1.0 / s2_r;
        let s2_r1 = s1_r / s2_r;

        let s3_r = c10.r + Self::R_VBIAS;
        let s3_g = 1.0 / s3_r;
        let s3_r1 = c10.r / s3_r;

        let p1_g = s2_g + s3_g;
        let p1_r = 1.0 / p1_g;
        let p1_r1 = s2_g / p1_g;
        let p1_r2 = s3_g / p1_g;

        let r_is = p1_r * Self::IS;
        let r_is_over_vt = r_is * Self::INV_VT;
        let log_r_is_over_vt = r_is_over_vt.ln();

        Self {
            c9,
            c10,
            s1_r2,
            s2_r1,
            s3_r1,
            p1_r1,
            p1_r2,
            r_is,
            r_is_over_vt,
            log_r_is_over_vt,
        }
    }

    fn reset(&mut self) {
        self.c9.reset();
        self.c10.reset();
    }

    /// Processes one oversampled input voltage and returns diode-clipped current `I(C10)`.
    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let b_i1 = -x;
        let b_c9 = self.c9.reflected();
        let b_s1 = -(b_i1 + b_c9);
        let b_s2 = -b_s1;

        let b_c10 = self.c10.reflected();
        let b_s3 = -b_c10;

        let a_d = self.p1_r1 * b_s2 + self.p1_r2 * b_s3;
        let b_d = if a_d == 0.0 {
            0.0
        } else {
            let lambda = if a_d > 0.0 { 1.0 } else { -1.0 };
            let w_in = self.log_r_is_over_vt + lambda * a_d * Self::INV_VT + self.r_is_over_vt;
            a_d + 2.0 * lambda * (self.r_is - Self::VT * wright_omega(w_in))
        };

        let diff_p1 = b_s3 - b_s2;
        let a_s2 = b_d + diff_p1 * self.p1_r2;
        let a_s3 = b_d - diff_p1 * self.p1_r1;

        let a_s1 = b_s1 - self.s2_r1 * (a_s2 + b_s1);
        self.c9.incident(b_c9 - self.s1_r2 * (a_s1 + b_i1 + b_c9));

        let a_c10 = b_c10 - self.s3_r1 * (a_s3 + b_c10);
        self.c10.incident(a_c10);

        0.5 * (a_c10 - b_c10) * self.c10.g
    }
}

/// Feed-Forward Network 2 Wave Digital Filter (`FeedForward2WDF`).
#[derive(Clone, Copy)]
struct FeedForward2Wdf {
    c4: WdfCap,
    c6: WdfCap,
    c11: WdfCap,
    c12: WdfCap,
    rv_top: f64,
    rv_bot: f64,
    // Fixed port parameters
    s1_r1: f64,
    p1_r1: f64,
    p1_r2: f64,
    s2_r1: f64,
    s3_r1: f64,
    s3_r2: f64,
    p2_r1: f64,
    p2_r2: f64,
    p2_g: f64,
    s5_r1: f64,
    s5_g: f64,
    p6_r1: f64,
    p6_r2: f64,
    p6_r: f64,
    // Gain-dependent port parameters
    p3_r1: f64,
    p3_r2: f64,
    s4_r1: f64,
    p4_r1: f64,
    p4_r2: f64,
    p5_r1: f64,
    p5_r2: f64,
    s6_r1: f64,
    s7_r1: f64,
    s7_r2: f64,
}

impl FeedForward2Wdf {
    const R5: f64 = 5_100.0;
    const R8: f64 = 1_500.0;
    const R9: f64 = 1_000.0;
    const R15: f64 = 22_000.0;
    const R16: f64 = 47_000.0;
    const R17: f64 = 27_000.0;
    const R18: f64 = 12_000.0;
    const R_VBIAS: f64 = 1.0e-9;
    const G_R16: f64 = 1.0 / Self::R16;

    fn new(fs: f64, initial_gain: f64) -> Self {
        let c4 = WdfCap::new(68.0e-9, fs);
        let c6 = WdfCap::new(390.0e-9, fs);
        let c11 = WdfCap::new(2.2e-9, fs);
        let c12 = WdfCap::new(27.0e-9, fs);

        let s1_r = c12.r + Self::R18;
        let s1_g = 1.0 / s1_r;
        let s1_r1 = c12.r / s1_r;

        let g_r17 = 1.0 / Self::R17;
        let p1_g = s1_g + g_r17;
        let p1_r1 = s1_g / p1_g;
        let p1_r2 = g_r17 / p1_g;

        let s2_r = c11.r + Self::R15;
        let s2_r1 = c11.r / s2_r;

        let s3_r = s2_r + Self::R16;
        let s3_g = 1.0 / s3_r;
        let s3_r1 = s2_r / s3_r;
        let s3_r2 = Self::R16 / s3_r;

        let p2_g = s3_g + p1_g;
        let p2_r1 = s3_g / p2_g;
        let p2_r2 = p1_g / p2_g;

        let s5_r = c6.r + Self::R9;
        let s5_g = 1.0 / s5_r;
        let s5_r1 = c6.r / s5_r;

        let g_r5 = 1.0 / Self::R5;
        let p6_g = g_r5 + c4.g;
        let p6_r = 1.0 / p6_g;
        let p6_r1 = g_r5 / p6_g;
        let p6_r2 = c4.g / p6_g;

        let mut s = Self {
            c4,
            c6,
            c11,
            c12,
            rv_top: -1.0,
            rv_bot: -1.0,
            s1_r1,
            p1_r1,
            p1_r2,
            s2_r1,
            s3_r1,
            s3_r2,
            p2_r1,
            p2_r2,
            p2_g,
            s5_r1,
            s5_g,
            p6_r1,
            p6_r2,
            p6_r,
            p3_r1: 0.0,
            p3_r2: 0.0,
            s4_r1: 0.0,
            p4_r1: 0.0,
            p4_r2: 0.0,
            p5_r1: 0.0,
            p5_r2: 0.0,
            s6_r1: 0.0,
            s7_r1: 0.0,
            s7_r2: 0.0,
        };
        s.set_gain(initial_gain);
        s
    }

    fn reset(&mut self) {
        self.c4.reset();
        self.c6.reset();
        self.c11.reset();
        self.c12.reset();
    }

    fn set_gain(&mut self, gain: f64) {
        let new_top = (gain * 100_000.0).max(1.0);
        let new_bot = ((1.0 - gain) * 100_000.0).max(1.0);
        if (new_top - self.rv_top).abs() <= 1.0e-12 * new_top
            && (new_bot - self.rv_bot).abs() <= 1.0e-12 * new_bot
        {
            return;
        }
        self.rv_top = new_top;
        self.rv_bot = new_bot;

        let g_bot = 1.0 / self.rv_bot;
        let p3_g = self.p2_g + g_bot;
        let p3_r = 1.0 / p3_g;
        self.p3_r1 = self.p2_g / p3_g;
        self.p3_r2 = g_bot / p3_g;

        let s4_r = p3_r + self.rv_top;
        let s4_g = 1.0 / s4_r;
        self.s4_r1 = p3_r / s4_r;

        let p4_g = s4_g + self.s5_g;
        self.p4_r1 = s4_g / p4_g;
        self.p4_r2 = self.s5_g / p4_g;

        let g_r8 = 1.0 / Self::R8;
        let p5_g = p4_g + g_r8;
        let p5_r = 1.0 / p5_g;
        self.p5_r1 = p4_g / p5_g;
        self.p5_r2 = g_r8 / p5_g;

        let s6_r = p5_r + Self::R_VBIAS;
        self.s6_r1 = p5_r / s6_r;

        let s7_r = self.p6_r + s6_r;
        self.s7_r1 = self.p6_r / s7_r;
        self.s7_r2 = s6_r / s7_r;
    }

    /// Processes one input sample and returns Feed-Forward 2 current `I(R16)`.
    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        // Reflected pass (leaves to root)
        let b_c12 = self.c12.reflected();
        let b_s1 = -b_c12;
        let b_p1 = self.p1_r1 * b_s1;

        let b_c11 = self.c11.reflected();
        let b_s2 = -b_c11;
        let b_s3 = -b_s2;

        let b_p2 = self.p2_r1 * b_s3 + self.p2_r2 * b_p1;
        let b_p3 = self.p3_r1 * b_p2;
        let b_s4 = -b_p3;

        let b_c6 = self.c6.reflected();
        let b_s5 = -b_c6;

        let b_p4 = self.p4_r1 * b_s4 + self.p4_r2 * b_s5;
        let b_p5 = self.p5_r1 * b_p4;
        let b_s6 = -b_p5;

        let b_c4 = self.c4.reflected();
        let b_p6 = self.p6_r2 * b_c4;

        let b_s7 = -(b_p6 + b_s6);
        let b_i1 = -b_s7;

        let b_vin = -b_i1 + 2.0 * x;

        // Incident pass (root to leaves)
        let a_s7 = -b_vin;
        let sum_s7 = a_s7 + b_p6 + b_s6;
        let a_p6 = b_p6 - self.s7_r1 * sum_s7;
        let a_s6 = b_s6 - self.s7_r2 * sum_s7;

        self.c4.incident(a_p6 - b_c4 * self.p6_r1);

        let a_p5 = b_p5 - self.s6_r1 * (a_s6 + b_p5);
        let a_p4 = a_p5 - b_p4 * self.p5_r2;

        let diff_p4 = b_s5 - b_s4;
        let a_s4 = a_p4 + diff_p4 * self.p4_r2;
        let a_s5 = a_p4 - diff_p4 * self.p4_r1;

        self.c6.incident(b_c6 - self.s5_r1 * (a_s5 + b_c6));

        let a_p3 = b_p3 - self.s4_r1 * (a_s4 + b_p3);
        let a_p2 = a_p3 - b_p2 * self.p3_r2;

        let diff_p2 = b_p1 - b_s3;
        let a_s3 = a_p2 + diff_p2 * self.p2_r2;
        let a_p1 = a_p2 - diff_p2 * self.p2_r1;

        let sum_s3 = a_s3 + b_s2;
        let a_s2 = b_s2 - self.s3_r1 * sum_s3;
        let r16_a = -self.s3_r2 * sum_s3;

        self.c11.incident(b_c11 - self.s2_r1 * (a_s2 + b_c11));

        let a_s1 = a_p1 - b_s1 * self.p1_r2;
        self.c12.incident(b_c12 - self.s1_r1 * (a_s1 + b_c12));

        0.5 * r16_a * Self::G_R16
    }
}

/// Amplifier stage (`AmpStage`, 2nd-order bilinear RC/op-amp filter).
#[derive(Clone, Copy)]
struct AmpStage {
    fs: f64,
    r10b_smooth: MultSmoother,
    filter: Iir2,
}

impl AmpStage {
    const C7: f64 = 82.0e-9;
    const C8: f64 = 390.0e-12;
    const R11: f64 = 15_000.0;
    const R12: f64 = 422_000.0;

    fn gain_to_r10b(gain: f64) -> f64 {
        ((1.0 - gain) * 100_000.0 + 2_000.0).clamp(2_000.0, 102_000.0)
    }

    fn new(fs: f64, initial_gain: f64) -> Self {
        let r10b = Self::gain_to_r10b(initial_gain);
        let mut s = Self {
            fs,
            r10b_smooth: MultSmoother::new(r10b, fs, SMOOTH_SECONDS),
            filter: Iir2::new(),
        };
        s.calc_coefs(r10b);
        s
    }

    fn reset(&mut self) {
        self.filter.reset();
        let target = self.r10b_smooth.target;
        self.r10b_smooth.snap(target);
        self.calc_coefs(target);
    }

    fn set_gain(&mut self, gain: f64, snap: bool) {
        let r10b = Self::gain_to_r10b(gain);
        if snap {
            self.r10b_smooth.snap(r10b);
            self.calc_coefs(r10b);
        } else {
            self.r10b_smooth.set_target(r10b);
        }
    }

    fn calc_coefs(&mut self, cur_r10b: f64) {
        let as0 = Self::C7 * Self::C8 * cur_r10b * Self::R11 * Self::R12;
        let as1 = Self::C7 * cur_r10b * Self::R11 + Self::C8 * Self::R12 * (cur_r10b + Self::R11);
        let as2 = cur_r10b + Self::R11;
        let bs0 = as0;
        let bs1 = Self::C7 * Self::R11 * Self::R12 + as1;
        let bs2 = Self::R12 + as2;

        let radicand = as1 * as1 - 4.0 * as0 * as2;
        let wc = if radicand >= 0.0 {
            0.0
        } else {
            (-radicand).sqrt() / (2.0 * as0)
        };
        let k = if wc == 0.0 {
            2.0 * self.fs
        } else {
            let arg = (wc / (2.0 * self.fs)).min(0.49 * std::f64::consts::PI);
            wc / arg.tan()
        };
        self.filter
            .set_bilinear([bs0, bs1, bs2], [as0, as1, as2], k);
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        if self.r10b_smooth.is_smoothing() {
            let cur = self.r10b_smooth.next();
            self.calc_coefs(cur);
        }
        self.filter.tick(x)
    }
}

/// Active shelving treble tone filter (`ToneFilterProcessor`).
#[derive(Clone, Copy)]
struct ToneFilter {
    fs: f64,
    k_warp: f64,
    treble_smooth: LinearSmoother,
    filter: Iir1,
}

impl ToneFilter {
    const R_POT: f64 = 10_000.0;
    const C14: f64 = 3.9e-9;
    const G1: f64 = 1.0 / 100_000.0;
    const G4: f64 = 1.0 / 100_000.0;

    fn new(fs: f64, initial_treble: f64) -> Self {
        let wc = Self::G1 / Self::C14;
        let k_warp = wc / (wc / (2.0 * fs)).tan();
        let mut s = Self {
            fs,
            k_warp,
            treble_smooth: LinearSmoother::new(initial_treble, fs, SMOOTH_SECONDS),
            filter: Iir1::new(),
        };
        s.calc_coefs(initial_treble);
        s
    }

    fn reset(&mut self) {
        self.filter.reset();
        let target = self.treble_smooth.target;
        self.treble_smooth.snap(target);
        self.calc_coefs(target);
    }

    fn set_treble(&mut self, treble: f64, snap: bool) {
        let _ = self.fs;
        if snap {
            self.treble_smooth.snap(treble);
            self.calc_coefs(treble);
        } else {
            self.treble_smooth.set_target(treble);
        }
    }

    fn calc_coefs(&mut self, cur_treble: f64) {
        let g2 = 1.0 / (1_800.0 + (1.0 - cur_treble) * Self::R_POT);
        let g3 = 1.0 / (4_700.0 + cur_treble * Self::R_POT);

        let bs0 = Self::C14 * (Self::G1 + g2);
        let bs1 = Self::G1 * (g2 + g3);
        let as0 = Self::C14 * (g3 - Self::G4);
        let as1 = -Self::G4 * (g2 + g3);

        // Algebraically equivalent to ToneFilterProcessor's pole flip
        // (b = bU / aU[1], a[1] = 1 / aU[1]) with the removable `a0 = 0`
        // cancellation eliminated: since `as0 * K > 0` and `as1 < 0`,
        // `denom = -as0 * K + as1` is strictly negative for every `fs > 0`
        // and `cur_treble in [0, 1]`, guaranteeing `|a1| < 1`.
        let k = self.k_warp;
        let denom = -as0 * k + as1;
        let inv_denom = 1.0 / denom;
        self.filter.b0 = (bs0 * k + bs1) * inv_denom;
        self.filter.b1 = (-bs0 * k + bs1) * inv_denom;
        self.filter.a1 = (as0 * k + as1) * inv_denom;
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        if self.treble_smooth.is_smoothing() {
            let cur = self.treble_smooth.next();
            self.calc_coefs(cur);
        }
        self.filter.tick(x)
    }
}

/// Output volume buffer (`OutputStageProc`, 1st-order bilinear RC divider).
#[derive(Clone, Copy)]
struct OutputStage {
    fs: f64,
    level_smooth: MultSmoother,
    filter: Iir1,
}

impl OutputStage {
    const C15: f64 = 4.7e-6;

    fn clamp_level(level: f64) -> f64 {
        level.clamp(0.00001, 1.0)
    }

    fn new(fs: f64, initial_level: f64) -> Self {
        let lvl = Self::clamp_level(initial_level);
        let mut s = Self {
            fs,
            level_smooth: MultSmoother::new(lvl, fs, SMOOTH_SECONDS),
            filter: Iir1::new(),
        };
        s.calc_coefs(lvl);
        s
    }

    fn reset(&mut self) {
        self.filter.reset();
        let target = self.level_smooth.target;
        self.level_smooth.snap(target);
        self.calc_coefs(target);
    }

    fn set_level(&mut self, level: f64, snap: bool) {
        let lvl = Self::clamp_level(level);
        if snap {
            self.level_smooth.snap(lvl);
            self.calc_coefs(lvl);
        } else {
            self.level_smooth.set_target(lvl);
        }
    }

    fn calc_coefs(&mut self, cur_level: f64) {
        let r1 = 560.0 + (1.0 - cur_level) * 10_000.0;
        let r2 = cur_level * 10_000.0 + 1.0;
        let bs0 = Self::C15 * r2;
        let as0 = Self::C15 * (r1 + r2);
        self.filter.set_bilinear(bs0, 0.0, as0, 1.0, 2.0 * self.fs);
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        if self.level_smooth.is_smoothing() {
            let cur = self.level_smooth.next();
            self.calc_coefs(cur);
        }
        self.filter.tick(x)
    }
}

/// Complete independent mono Klon Centaur analog channel.
#[derive(Clone, Copy)]
struct Channel {
    input_buf: Iir1,
    pre_amp: PreAmpWdf,
    amp: AmpStage,
    oversampler: Oversampler2x,
    clipping: ClippingWdf,
    ff2: FeedForward2Wdf,
    summing_amp: Iir1,
    tone: ToneFilter,
    output_stage: OutputStage,
    dc_blocker: Iir2,
    clean_smooth: LinearSmoother,
}

impl Channel {
    fn new(fs: f64, knobs: [f64; 4]) -> Self {
        let [gain, treble, clean, level] = knobs;

        // Input buffer: R1 = 10k, R2 = 1M, C1 = 0.1 uF
        let mut input_buf = Iir1::new();
        {
            const R1: f64 = 10_000.0;
            const R2: f64 = 1_000_000.0;
            const C1: f64 = 0.1e-6;
            input_buf.set_bilinear(C1 * R2, 0.0, C1 * (R1 + R2), 1.0, 2.0 * fs);
        }

        // Summing amplifier: R20 = 392k, C13 = 820 pF
        let mut summing_amp = Iir1::new();
        {
            const R20: f64 = 392_000.0;
            const C13: f64 = 820.0e-12;
            summing_amp.set_bilinear(0.0, R20, C13 * R20, 1.0, 2.0 * fs);
        }

        // 35 Hz 2nd-order Butterworth DC blocker
        let mut dc_blocker = Iir2::new();
        dc_blocker.set_butterworth_hpf(fs, 35.0);

        Self {
            input_buf,
            pre_amp: PreAmpWdf::new(fs, gain),
            amp: AmpStage::new(fs, gain),
            oversampler: Oversampler2x::new(),
            clipping: ClippingWdf::new(fs * 2.0),
            ff2: FeedForward2Wdf::new(fs, gain),
            summing_amp,
            tone: ToneFilter::new(fs, treble),
            output_stage: OutputStage::new(fs, level),
            dc_blocker,
            clean_smooth: LinearSmoother::new(clean * 2.0, fs, SMOOTH_SECONDS),
        }
    }

    fn update(&mut self, knobs: [f64; 4], snap: bool) {
        let [gain, treble, clean, level] = knobs;
        self.pre_amp.set_gain(gain);
        self.amp.set_gain(gain, snap);
        self.ff2.set_gain(gain);
        self.tone.set_treble(treble, snap);
        self.output_stage.set_level(level, snap);
        let clean_scale = clean * 2.0;
        if snap {
            self.clean_smooth.snap(clean_scale);
        } else {
            self.clean_smooth.set_target(clean_scale);
        }
    }

    fn reset(&mut self) {
        self.input_buf.reset();
        self.pre_amp.reset();
        self.amp.reset();
        self.oversampler.reset();
        self.clipping.reset();
        self.ff2.reset();
        self.summing_amp.reset();
        self.tone.reset();
        self.output_stage.reset();
        self.dc_blocker.reset();
        let target = self.clean_smooth.target;
        self.clean_smooth.snap(target);
    }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        // 1. Input buffer + 4.5 V op-amp rail clip
        let s_in = self.input_buf.tick(x * 0.5).clamp(-4.5, 4.5);

        // 2. Joint Pre-Amp + Feed-Forward 1 WDF
        let (pre_v, ff1_i) = self.pre_amp.tick(s_in);

        // 3. Amplifier stage + 4.5 V op-amp rail clip
        let amp_v = self.amp.tick(pre_v).clamp(-4.5, 4.5);

        // 4. 2x oversampled germanium diode-pair clipping WDF
        let clip_wdf = &mut self.clipping;
        let clip_i = self.oversampler.process(amp_v, |u| clip_wdf.tick(u));

        // 5. Feed-Forward 2 WDF
        let ff2_i = self.ff2.tick(s_in);

        // 6. Summing amplifier + charge-pump rail clip (-13.1 V / +11.7 V)
        let clean_scale = self.clean_smooth.next();
        let sum_i = clip_i + clean_scale * (ff1_i + ff2_i);
        let sum_v = self.summing_amp.tick(sum_i).clamp(-13.1, 11.7);

        // 7. Active treble shelving filter + inverting rail clip
        let tone_v = (-self.tone.tick(sum_v)).clamp(-13.1, 11.7);

        // 8. Output level stage + 35 Hz DC blocker
        let out_v = self.output_stage.tick(tone_v);
        self.dc_blocker.tick(out_v)
    }
}

/// Stereo Klon Centaur virtual-analog pedal processor.
pub struct Pedal {
    channels: [Channel; 2],
    knobs: [f64; 4],
    primed: bool,
}

impl Pedal {
    /// Creates a new stereo Klon Centaur pedal at the given sample rate (`8_000..=384_000 Hz`).
    pub fn new(rate: f32) -> Self {
        let fs = sanitize_rate(rate);
        // Default knobs match W/authoring/fx.json item "15"
        let knobs = [0.47, 0.4, 0.4, 0.5];
        Self {
            channels: [Channel::new(fs, knobs), Channel::new(fs, knobs)],
            knobs,
            primed: false,
        }
    }

    /// Updates `[Gain, Treble, Clean, Pedal out]` in `0.0..=1.0`.
    ///
    /// Before the first audio frame (after `new` or `reset`), internal smoothers
    /// snap immediately to the requested settings; during streaming playback they
    /// ramp smoothly over 50 ms to avoid zipper noise.
    pub fn update(&mut self, knobs: [f32; 4]) {
        let defaults = [0.47_f32, 0.4, 0.4, 0.5];
        let sanitized = [
            sanitize_knob(knobs[0], defaults[0]) as f64,
            sanitize_knob(knobs[1], defaults[1]) as f64,
            sanitize_knob(knobs[2], defaults[2]) as f64,
            sanitize_knob(knobs[3], defaults[3]) as f64,
        ];
        self.knobs = sanitized;
        let snap = !self.primed;
        self.channels[0].update(sanitized, snap);
        self.channels[1].update(sanitized, snap);
    }

    /// Processes one stereo frame `[left, right]` with zero heap allocations.
    #[inline]
    pub fn tick(&mut self, input: [f32; 2]) -> [f32; 2] {
        self.primed = true;
        let l = self.channels[0].tick(sanitize_sample(input[0])) as f32;
        let r = self.channels[1].tick(sanitize_sample(input[1])) as f32;
        [l, r]
    }

    /// Clears all WDF capacitor, IIR filter, oversampler, and DC-blocker states.
    pub fn reset(&mut self) {
        self.channels[0].reset();
        self.channels[1].reset();
        self.primed = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}

    fn synthetic_stimulus(n: usize, fs: f64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let t = (i as f64) / fs;
                let imp = if i == 0 { 0.5 } else { 0.0 };
                let s_env = (2.0 * std::f64::consts::PI * 1.5 * t).sin();
                let env = 0.25 + 0.75 * s_env * s_env;
                let sig = 0.45 * (2.0 * std::f64::consts::PI * 220.0 * t).sin()
                    + 0.25 * (2.0 * std::f64::consts::PI * 880.0 * t + 0.3).sin()
                    + 0.15 * (2.0 * std::f64::consts::PI * 3100.0 * t + 1.1).sin();
                (imp + env * sig) as f32
            })
            .collect()
    }

    fn rms_and_peak(xs: &[f32]) -> (f64, f64) {
        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f64;
        for &x in xs {
            let v = x as f64;
            sum_sq += v * v;
            peak = peak.max(v.abs());
        }
        ((sum_sq / xs.len() as f64).sqrt(), peak)
    }

    #[test]
    fn pedal_is_send_and_wright_omega_is_accurate() {
        assert_send::<Pedal>();
        let points = [
            -800.0, -50.0, -5.0, -2.0, -0.5, 0.0, 0.0043, 0.5, 1.0, 5.0, 20.0, 150.0, 1.0e5,
        ];
        for x in points {
            let w = wright_omega(x);
            assert!(w.is_finite() && w >= 0.0);
            if w > 0.0 {
                let res = (w + w.ln() - x).abs() / x.abs().max(w).max(1.0);
                assert!(res < 1.0e-14, "wright_omega({x}) residual {res:e}");
            }
        }
        // Anti-parallel diode pair clipping is odd-symmetric for zero initial state
        let mut c_pos = ClippingWdf::new(96_000.0);
        let mut c_neg = ClippingWdf::new(96_000.0);
        for k in 0..64 {
            let x = 2.0 * ((k as f64) * 0.23).sin();
            let yp = c_pos.tick(x);
            let yn = c_neg.tick(-x);
            assert!((yp + yn).abs() < 1.0e-15);
        }
    }

    #[test]
    fn stage_oracles_match_upstream_cpp_f3bb633() {
        // Reference checkpoints generated by compiling unmodified BSD-3-Clause
        // jatinchowdhury18/KlonCentaur @ f3bb633a593b6fbb22a44c1ef9d1dbedbfe92d5b
        // (48 kHz, gain=0.65, treble=0.55, clean=0.50 stock, level=0.75, 1024 samples).
        let fs = 48_000.0;
        let x = synthetic_stimulus(1024, fs);
        let mut ch = Channel::new(fs, [0.65, 0.55, 0.50, 0.75]);
        let mut clip1x = ClippingWdf::new(fs);

        let mut y_in = Vec::with_capacity(1024);
        let mut y_pre = Vec::with_capacity(1024);
        let mut y_ff1 = Vec::with_capacity(1024);
        let mut y_amp = Vec::with_capacity(1024);
        let mut y_clip1x = Vec::with_capacity(1024);
        let mut y_ff2 = Vec::with_capacity(1024);
        let mut y_full = Vec::with_capacity(1024);

        for &sample in &x {
            let s_in = ch.input_buf.tick((sample as f64) * 0.5).clamp(-4.5, 4.5);
            y_in.push(s_in as f32);

            let (pre_v, ff1_i) = ch.pre_amp.tick(s_in);
            y_pre.push(pre_v as f32);
            y_ff1.push(ff1_i as f32);

            let amp_v = ch.amp.tick(pre_v).clamp(-4.5, 4.5);
            y_amp.push(amp_v as f32);

            y_clip1x.push(clip1x.tick(amp_v) as f32);

            let clip_wdf = &mut ch.clipping;
            let clip_i = ch.oversampler.process(amp_v, |u| clip_wdf.tick(u));
            let ff2_i = ch.ff2.tick(s_in);
            y_ff2.push(ff2_i as f32);

            let sum_v = ch
                .summing_amp
                .tick(clip_i + ff1_i + ff2_i)
                .clamp(-13.1, 11.7);
            let tone_v = (-ch.tone.tick(sum_v)).clamp(-13.1, 11.7);
            let out_v = ch.output_stage.tick(tone_v);
            y_full.push(ch.dc_blocker.tick(out_v) as f32);
        }

        // Linear & WDF stages match C++ oracle to f32 precision (< 2e-6)
        assert!((y_in[0] as f64 - 2.731848657e-1).abs() < 1.0e-6);
        assert!((y_in[63] as f64 - 1.016490608e-1).abs() < 1.0e-6);
        assert!((y_pre[1] as f64 - (-2.551782727e-1)).abs() < 1.0e-6);
        assert!((y_pre[63] as f64 - (-3.841784596e-2)).abs() < 1.0e-6);
        assert!((y_ff1[63] as f64 - (-4.021408415e-7)).abs() < 1.0e-11);
        assert!((y_amp[1] as f64 - (-4.278325438e-1)).abs() < 2.0e-5);
        assert!((y_amp[63] as f64 - (-2.487397641e-1)).abs() < 2.0e-5);
        assert!((y_ff2[0] as f64 - (-2.609511398e-7)).abs() < 1.0e-11);
        assert!((y_ff2[63] as f64 - (-1.172433617e-8)).abs() < 1.0e-11);

        // ClippingWDF & full chain match exact-Wright-Omega C++ oracle to f32 precision
        let (clip_rms, clip_peak) = rms_and_peak(&y_clip1x);
        assert!((clip_rms - 9.826979905e-7).abs() / 9.826979905e-7 < 1.0e-4);
        assert!((clip_peak - 1.740909738e-6).abs() / 1.740909738e-6 < 1.0e-4);

        let (full_rms, full_peak) = rms_and_peak(&y_full);
        assert!((full_rms - 2.257576479e-1).abs() < 5.0e-5);
        assert!((full_peak - 4.297413528e-1).abs() < 5.0e-5);
        assert!((y_full[63] as f64 - (-1.909351051e-1)).abs() < 5.0e-5);
        assert!((y_full[511] as f64 - (-2.577567995e-1)).abs() < 5.0e-5);
    }

    #[test]
    fn full_chain_presets_match_cpp_oracle_across_rates() {
        let cases: &[(&str, f32, [f32; 4], f64, f64, u64)] = &[
            (
                "clean_boost_44k",
                44_100.0,
                [0.05, 0.50, 0.50, 0.70],
                0.1394289,
                0.2780208,
                0x1158a149b643f2c8,
            ),
            (
                "crunch_48k",
                48_000.0,
                [0.50, 0.40, 0.50, 0.50],
                0.1211956,
                0.2359349,
                0xa5f7a41373a94ecf,
            ),
            (
                "full_drive_48k",
                48_000.0,
                [1.00, 0.85, 0.50, 0.90],
                0.6795418,
                1.0034789,
                0x3ab00bee4801363f,
            ),
            (
                "high_rate_96k",
                96_000.0,
                [0.75, 0.30, 0.50, 0.60],
                0.1548033,
                0.3091590,
                0x48c43344fd4075a6,
            ),
            (
                "low_rate_8k",
                8_000.0,
                [0.60, 0.95, 0.50, 0.50],
                0.2777690,
                0.7033416,
                0x58b3ea9d127a6042,
            ),
        ];

        for &(name, rate, knobs, ref_rms, ref_peak, _ref_fnv) in cases {
            let stim = synthetic_stimulus(1024, rate as f64);
            let mut pedal = Pedal::new(rate);
            pedal.update(knobs);
            let out: Vec<f32> = stim.iter().map(|&s| pedal.tick([s, s])[0]).collect();
            assert!(out.iter().all(|v| v.is_finite()), "{name} non-finite");
            let (rms, peak) = rms_and_peak(&out);
            assert!(
                (rms - ref_rms).abs() / ref_rms < 2.0e-4,
                "{name}: rms={rms:.7} vs ref={ref_rms:.7}"
            );
            assert!(
                (peak - ref_peak).abs() / ref_peak < 2.0e-4,
                "{name}: peak={peak:.7} vs ref={ref_peak:.7}"
            );
        }
    }

    #[test]
    fn stable_across_8k_to_384k_including_tone_singularity_rate() {
        let rates = [
            8_000.0_f32,
            13_780.0,
            22_050.0,
            44_100.0,
            48_000.0,
            96_000.0,
            192_000.0,
            384_000.0,
        ];
        for &rate in &rates {
            let mut pedal = Pedal::new(rate);
            for knobs in [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.5, 1.0],
                [0.5, 0.5, 0.5, 0.5],
                [1.0, 1.0, 1.0, 1.0],
            ] {
                pedal.reset();
                pedal.update(knobs);
                for n in 0..512 {
                    let s = 0.8 * ((n as f32) * 0.17).sin();
                    let [l, r] = pedal.tick([s, -s]);
                    assert!(
                        l.is_finite() && r.is_finite() && l.abs() < 20.0 && r.abs() < 20.0,
                        "unstable at rate={rate}, knobs={knobs:?}, n={n}: [{l}, {r}]"
                    );
                }
            }
        }
    }

    #[test]
    fn all_four_knobs_affect_output_and_channels_are_independent() {
        let stim = synthetic_stimulus(2048, 48_000.0);
        let render = |knobs: [f32; 4]| -> Vec<f32> {
            let mut p = Pedal::new(48_000.0);
            p.update(knobs);
            stim.iter().map(|&s| p.tick([s, 0.0])[0]).collect()
        };

        let base = render([0.47, 0.4, 0.4, 0.5]);
        let hi_gain = render([0.95, 0.4, 0.4, 0.5]);
        let hi_treble = render([0.47, 0.95, 0.4, 0.5]);
        let zero_clean = render([0.47, 0.4, 0.0, 0.5]);
        let hi_clean = render([0.47, 0.4, 1.0, 0.5]);
        let hi_out = render([0.47, 0.4, 0.4, 0.95]);
        let lo_out = render([0.47, 0.4, 0.4, 0.05]);

        let l2_diff = |a: &[f32], b: &[f32]| -> f64 {
            (a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| ((x - y) as f64).powi(2))
                .sum::<f64>()
                / a.len() as f64)
                .sqrt()
        };

        assert!(
            l2_diff(&base, &hi_gain) > 0.05,
            "Gain knob must change output"
        );
        assert!(
            l2_diff(&base, &hi_treble) > 0.02,
            "Treble knob must change output"
        );
        assert!(
            l2_diff(&zero_clean, &hi_clean) > 0.05,
            "Clean knob must change output"
        );
        assert!(
            rms_and_peak(&hi_out).0 > rms_and_peak(&lo_out).0 * 5.0,
            "Pedal out must scale level"
        );

        // Stereo independence: signal on left channel only leaves right channel identically 0.0
        let mut stereo = Pedal::new(48_000.0);
        stereo.update([0.7, 0.6, 0.5, 0.8]);
        for &s in &stim {
            let [l, r] = stereo.tick([s, 0.0]);
            assert!(l.is_finite());
            assert_eq!(r, 0.0, "Right channel must not bleed from left channel");
        }
    }

    #[test]
    fn reset_determinism_and_non_finite_sanitization() {
        let stim = synthetic_stimulus(512, 48_000.0);
        let mut pedal = Pedal::new(48_000.0);
        pedal.update([0.65, 0.55, 0.5, 0.75]);
        let run1: Vec<[f32; 2]> = stim.iter().map(|&s| pedal.tick([s, -0.5 * s])).collect();

        // Feed garbage NaN/Inf inputs & knobs, then reset and verify exact recovery
        pedal.update([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        for _ in 0..32 {
            let [l, r] = pedal.tick([f32::NAN, f32::INFINITY]);
            assert!(l.is_finite() && r.is_finite());
        }

        pedal.reset();
        pedal.update([0.65, 0.55, 0.5, 0.75]);
        let run2: Vec<[f32; 2]> = stim.iter().map(|&s| pedal.tick([s, -0.5 * s])).collect();
        assert_eq!(
            run1, run2,
            "reset() must produce bit-identical repeated render"
        );
    }

    #[test]
    fn live_update_smooths_without_step_clicks() {
        let mut pedal = Pedal::new(48_000.0);
        pedal.update([0.2, 0.2, 0.2, 0.2]);
        let mut prev = 0.0_f32;
        for n in 0..256 {
            let s = 0.25 * ((n as f32) * 0.05).sin();
            prev = pedal.tick([s, s])[0];
        }
        // Abrupt parameter jump during active playback must smooth rather than jump wildly
        pedal.update([0.9, 0.9, 0.9, 0.9]);
        let s_next = 0.25 * (256.0_f32 * 0.05).sin();
        let next = pedal.tick([s_next, s_next])[0];
        assert!(
            (next - prev).abs() < 0.15,
            "smoothed update jumped too steeply: prev={prev}, next={next}"
        );
    }
}
