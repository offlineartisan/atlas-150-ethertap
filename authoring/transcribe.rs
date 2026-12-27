//! Native real-time stereo polyphonic audio-to-MIDI detector for Atlas #003 (`DamRsn/NeuralNote`).
//!
//! Pure `std` Rust (edition 2024), zero external crate dependencies, zero heap allocations or
//! blocking after [`Detector::new`]. Combines a dual-resolution anti-phase-safe stereo spectral
//! front-end with iterative harmonic matching pursuit on the 88-key / 264-contour-bin BasicPitch
//! pitch grid (`A0 = 27.5 Hz .. C8 = 4186.01 Hz`, 3 contour bins per semitone, 8 harmonics) and
//! Apache-2.0 NeuralNote-aligned polyphonic note lifecycle, velocity, pitch-bend, expression,
//! scale/range post-processing, and MIDI clock/release handling.
//!
//! No neural weights, ML runtime dependencies, or copyrighted audio fixtures are embedded.

use std::f32::consts::{PI, TAU};

// ---------------------------------------------------------------------------
// BasicPitch / NeuralNote canonical constants (Apache-2.0 reference aligned)
// ---------------------------------------------------------------------------

const BASIC_PITCH_SAMPLE_RATE: f32 = 22_050.0;
const MIDI_OFFSET: usize = 21; // A0
const NUM_NOTES: usize = 88; // A0 (21) .. C8 (108)
const MAX_NOTE_IDX: usize = NUM_NOTES - 1;
const CONTOURS_BINS_PER_SEMITONE: usize = 3;
const NUM_CONTOUR_BINS: usize = NUM_NOTES * CONTOURS_BINS_PER_SEMITONE; // 264
const ANNOTATIONS_BASE_FREQ: f32 = 27.5; // Hz (A0)
const NUM_HARMONICS: usize = 8;

const MAX_VOICES: usize = 12;
const MIDI_QUEUE_CAP: usize = 256;
const PENDING_QUANT_CAP: usize = 16;

// NeuralNote TimeQuantizeUtils divisions (in whole notes):
// 1/1, 1/2, 1/3, 1/4, 1/6, 1/8, 1/12, 1/16, 1/24, 1/32, 1/48, 1/64
// Converted to 24-PPQN MIDI clock ticks (1 whole note = 96 ticks):
const QUANT_DIV_TICKS: [u32; 12] = [96, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1];

// Harmonic weights for salience scoring (8 harmonics)
const HARM_WEIGHTS: [f32; NUM_HARMONICS] = [1.0, 0.72, 0.54, 0.42, 0.34, 0.28, 0.23, 0.19];

// NeuralNote NoteOptions 14 scale pitch-class masks (bit `pc` = 1 if pitch class `pc` in scale).
const SCALE_MASKS: [u16; 14] = [
    0b1111_1111_1111, // 0: Chromatic
    0b1010_1011_0101, // 1: Major {0,2,4,5,7,9,11}
    0b0101_1010_1101, // 2: Minor {0,2,3,5,7,8,10}
    0b0110_1010_1101, // 3: Dorian {0,2,3,5,7,9,10}
    0b0110_1011_0101, // 4: Mixolydian {0,2,4,5,7,9,10}
    0b1010_1101_0101, // 5: Lydian {0,2,4,6,7,9,11}
    0b0101_1010_1011, // 6: Phrygian {0,1,3,5,7,8,10}
    0b0101_0110_1011, // 7: Locrian {0,1,3,5,6,8,10}
    0b0100_1110_1001, // 8: MinorBlues {0,3,5,6,7,10}
    0b0100_1010_1001, // 9: MinorPentatonic {0,3,5,7,10}
    0b0010_1001_0101, // 10: MajorPentatonic {0,2,4,7,9}
    0b0101_1010_1101, // 11: MelodicMinor (upstream NoteOptions.h line 66)
    0b1001_1010_1101, // 12: HarmonicMinor {0,2,3,5,7,8,11}
    0b1001_1011_0101, // 13: HarmonicMajor {0,2,4,5,7,8,11}
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PitchBendMode {
    None = 0,
    Single = 1,
    Multi = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ExprMode {
    Off = 0,
    PolyPressure = 1,
    ChannelCc = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SnapMode {
    Adjust = 0,
    Remove = 1,
}

// ---------------------------------------------------------------------------
// Stereo biquad & rate-normalization primitives (f64 state for 384 kHz stability)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BiquadStereo {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: [f64; 2],
    z2: [f64; 2],
}

impl BiquadStereo {
    fn lowpass(sample_rate: f64, cutoff_hz: f64, q: f64) -> Self {
        let sr = sample_rate.max(1000.0);
        let fc = cutoff_hz.clamp(20.0, sr * 0.48);
        let w0 = std::f64::consts::TAU * fc / sr;
        let (s, c) = w0.sin_cos();
        let alpha = s / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        let b1 = (1.0 - c) * inv_a0;
        let b0 = 0.5 * b1;
        let a1 = (-2.0 * c) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;
        Self {
            b0,
            b1,
            b2: b0,
            a1,
            a2,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    #[inline]
    fn tick(&mut self, x: [f32; 2]) -> [f32; 2] {
        let mut y = [0.0f32; 2];
        for ch in 0..2 {
            let inp = x[ch] as f64;
            let out = self.b0 * inp + self.z1[ch];
            self.z1[ch] = self.b1 * inp - self.a1 * out + self.z2[ch];
            self.z2[ch] = self.b2 * inp - self.a2 * out;
            y[ch] = out as f32;
        }
        y
    }

    fn reset(&mut self) {
        self.z1 = [0.0; 2];
        self.z2 = [0.0; 2];
    }
}

/// 4th-order Butterworth stereo anti-aliasing filter + 4-point Hermite decimator.
struct StereoDecimator {
    bypass: bool,
    step: f64,
    phase: f64,
    lp1: BiquadStereo,
    lp2: BiquadStereo,
    hist: [[f32; 2]; 4],
}

impl StereoDecimator {
    fn new(src_rate: f64, dst_rate: f64) -> Self {
        let bypass = src_rate <= dst_rate * 1.0005;
        let cutoff = 0.43 * dst_rate;
        Self {
            bypass,
            step: if bypass { 1.0 } else { src_rate / dst_rate },
            phase: 0.0,
            lp1: BiquadStereo::lowpass(src_rate, cutoff, 0.541_196_100_146_197),
            lp2: BiquadStereo::lowpass(src_rate, cutoff, 1.306_562_964_876_376_6),
            hist: [[0.0; 2]; 4],
        }
    }

    #[inline]
    fn push(&mut self, x: [f32; 2]) -> Option<[f32; 2]> {
        if self.bypass {
            return Some(x);
        }
        let f = self.lp2.tick(self.lp1.tick(x));
        self.hist[0] = self.hist[1];
        self.hist[1] = self.hist[2];
        self.hist[2] = self.hist[3];
        self.hist[3] = f;
        self.phase += 1.0;
        if self.phase >= self.step {
            self.phase -= self.step;
            let t = (1.0 - self.phase).clamp(0.0, 1.0) as f32;
            let mut out = [0.0f32; 2];
            for ch in 0..2 {
                out[ch] = hermite4(
                    self.hist[0][ch],
                    self.hist[1][ch],
                    self.hist[2][ch],
                    self.hist[3][ch],
                    t,
                );
            }
            Some(out)
        } else {
            None
        }
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.lp1.reset();
        self.lp2.reset();
        self.hist = [[0.0; 2]; 4];
    }
}

#[inline]
fn hermite4(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}

// ---------------------------------------------------------------------------
// Precomputed radix-2 complex FFT (zero trig calls on callback)
// ---------------------------------------------------------------------------

struct Radix2Fft {
    n: usize,
    bitrev: Vec<u16>,
    twiddles: Vec<(f32, f32)>,
}

impl Radix2Fft {
    fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two() && n <= 4096);
        let bits = n.trailing_zeros();
        let bitrev = (0..n)
            .map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16)
            .collect();
        let mut twiddles = Vec::with_capacity(n);
        let mut size = 2;
        while size <= n {
            let half = size / 2;
            let step = -TAU / size as f32;
            for k in 0..half {
                let (s, c) = (step * k as f32).sin_cos();
                twiddles.push((c, s));
            }
            size <<= 1;
        }
        Self {
            n,
            bitrev,
            twiddles,
        }
    }

    fn forward(&self, buf: &mut [(f32, f32)]) {
        let n = self.n;
        for i in 0..n {
            let j = self.bitrev[i] as usize;
            if j > i {
                buf.swap(i, j);
            }
        }
        let mut size = 2;
        let mut tw_base = 0;
        while size <= n {
            let half = size >> 1;
            let tw = &self.twiddles[tw_base..tw_base + half];
            for chunk in buf.chunks_exact_mut(size) {
                let (left, right) = chunk.split_at_mut(half);
                for k in 0..half {
                    let (wr, wi) = tw[k];
                    let (br, bi) = right[k];
                    let ur = br * wr - bi * wi;
                    let ui = br * wi + bi * wr;
                    let (ar, ai) = left[k];
                    right[k] = (ar - ur, ai - ui);
                    left[k] = (ar + ur, ai + ui);
                }
            }
            tw_base += half;
            size <<= 1;
        }
    }
}

/// Unpack a stereo-packed FFT (`z[n] = (L[n], R[n])`) into RMS stereo magnitudes
/// `sqrt(0.5 * (|X_L|^2 + |X_R|^2)) * scale`, immune to anti-phase cancellation.
fn unpack_stereo_mag(fft_buf: &[(f32, f32)], out_mag: &mut [f32]) {
    let n = fft_buf.len();
    let half = n / 2;
    let scale = 4.0 / n as f32;
    let scale_dc = 2.0 / n as f32;

    let (z0r, z0i) = fft_buf[0];
    out_mag[0] = (0.5 * (z0r * z0r + z0i * z0i)).sqrt() * scale_dc;

    for k in 1..half {
        let (ar, ai) = fft_buf[k];
        let (br, bi) = fft_buf[n - k];
        let lr = 0.5 * (ar + br);
        let li = 0.5 * (ai - bi);
        let rr = 0.5 * (ai + bi);
        let ri = 0.5 * (br - ar);
        let p_l = lr * lr + li * li;
        let p_r = rr * rr + ri * ri;
        out_mag[k] = (0.5 * (p_l + p_r)).sqrt() * scale;
    }

    let (znr, zni) = fft_buf[half];
    out_mag[half] = (0.5 * (znr * znr + zni * zni)).sqrt() * scale_dc;
}

// ---------------------------------------------------------------------------
// Fixed-size real-time MIDI queue & voice structures
// ---------------------------------------------------------------------------

struct MidiQueue {
    buf: [[u8; 3]; MIDI_QUEUE_CAP],
    head: usize,
    tail: usize,
    len: usize,
}

impl MidiQueue {
    fn new() -> Self {
        Self {
            buf: [[0; 3]; MIDI_QUEUE_CAP],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, msg: [u8; 3]) {
        if self.len == MIDI_QUEUE_CAP {
            self.head = (self.head + 1) % MIDI_QUEUE_CAP;
            self.len -= 1;
        }
        self.buf[self.tail] = msg;
        self.tail = (self.tail + 1) % MIDI_QUEUE_CAP;
        self.len += 1;
    }

    #[inline]
    fn pop(&mut self) -> Option<[u8; 3]> {
        if self.len == 0 {
            return None;
        }
        let msg = self.buf[self.head];
        self.head = (self.head + 1) % MIDI_QUEUE_CAP;
        self.len -= 1;
        Some(msg)
    }

    fn clear(&mut self) {
        self.head = 0;
        self.tail = 0;
        self.len = 0;
    }
}

#[derive(Clone, Copy)]
struct TrackedVoice {
    active: bool,
    raw_note: u8,         // 0..88 index into A0..C8
    midi_note: u8,        // exact emitted MIDI key (0..=127)
    channel: u8,          // exact emitted MIDI channel (0..=15)
    age_frames: u32,      // frames since Note On
    below_frames: u32,    // consecutive frames below release threshold
    pedal_held: bool,     // sustained only by CC64 damper pedal
    tracked_semis: f32,   // continuous pitch position in MIDI semitones (e.g. 69.3)
    anchor_semis: f32,    // base MIDI pitch in semitones (untransposed raw_note + 21)
    bend_semis: f32,      // smoothed pitch bend relative to anchor
    last_bend_raw: u16,   // last emitted 14-bit pitch wheel (0..=16383)
    last_expr: u8,        // last emitted expression / poly pressure (0..=127)
    energy_ema: f32,      // smoothed linear amplitude
    min_energy_seen: f32, // minimum energy after attack (for re-onset detection)
    retrigger_arm: bool,  // true once note dipped enough to allow same-pitch re-onset
}

impl TrackedVoice {
    const fn blank() -> Self {
        Self {
            active: false,
            raw_note: 0,
            midi_note: 60,
            channel: 0,
            age_frames: 0,
            below_frames: 0,
            pedal_held: false,
            tracked_semis: 60.0,
            anchor_semis: 60.0,
            bend_semis: 0.0,
            last_bend_raw: 8192,
            last_expr: 0,
            energy_ema: 0.0,
            min_energy_seen: 0.0,
            retrigger_arm: false,
        }
    }
}

#[derive(Clone, Copy)]
struct PendingQuantNote {
    valid: bool,
    raw_note: u8,
    amp: f32,
    init_bend: f32,
}

impl PendingQuantNote {
    const fn blank() -> Self {
        Self {
            valid: false,
            raw_note: 0,
            amp: 0.0,
            init_bend: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
struct CandidatePeak {
    note_idx: u8,
    freq_hz: f32,
    amp: f32,
    score: f32,
}

// ---------------------------------------------------------------------------
// Public Detector API
// ---------------------------------------------------------------------------

/// Native real-time stereo polyphonic audio-to-MIDI detector (`DamRsn/NeuralNote` port).
///
/// All buffers are allocated once in [`Detector::new`]; every callback method (`update`,
/// `tick`, `midi`, `pop_midi`, `reading`, `reset`) performs zero heap allocations and runs
/// in strictly bounded time across host sample rates `8 kHz .. 384 kHz`.
pub struct Detector {
    host_rate: f32,
    fs_int: f32,
    fs_lo: f32,
    n_hi: usize,
    n_lo: usize,
    lo_decim: usize,
    hop: usize,

    // Stereo input conditioning & rate normalization
    decim_main: StereoDecimator,
    dc_prev_x: [f32; 2],
    dc_prev_y: [f32; 2],
    dc_coeff: f32,

    // Band A (main resolution: 2048 @ 22.05 kHz or 1024 @ <14 kHz, ~11.6 ms hop)
    ring_hi: Vec<[f32; 2]>,
    head_hi: usize,
    hop_count: usize,
    win_hi: Vec<f32>,
    fft_hi_plan: Radix2Fft,
    fft_hi_buf: Vec<(f32, f32)>,
    mag_hi: Vec<f32>,
    res_hi: Vec<f32>,
    peak_hi: Vec<u8>,

    // Band B (decimated low-frequency high-resolution: 1024 @ <=5.5125 kHz, df <= 5.38 Hz)
    lo_lp1: BiquadStereo,
    lo_lp2: BiquadStereo,
    lo_decim_cnt: usize,
    ring_lo: Vec<[f32; 2]>,
    head_lo: usize,
    win_lo: Vec<f32>,
    fft_lo_plan: Radix2Fft,
    fft_lo_buf: Vec<(f32, f32)>,
    mag_lo: Vec<f32>,
    res_lo: Vec<f32>,
    peak_lo: Vec<u8>,
    hop_parity: u8,

    // Precomputed 264-bin contour frequency grid & harmonic bin offsets
    contour_freqs: [f32; NUM_CONTOUR_BINS],
    gauss_weights: [f32; 51], // Gaussian sigma = 5.0 over [-25..=+25]

    // Posteriorgrams (current + 2-frame causal history for BasicPitch inferred-onset diff)
    contour_pg: [f32; NUM_CONTOUR_BINS],
    note_pg: [f32; NUM_NOTES],
    note_pg_prev1: [f32; NUM_NOTES],
    note_pg_prev2: [f32; NUM_NOTES],
    note_amp: [f32; NUM_NOTES],
    note_freq: [f32; NUM_NOTES],
    onset_pg: [f32; NUM_NOTES],

    // Onset confirmation & active polyphonic voices
    pending_frames: [u8; NUM_NOTES],
    pending_amp: [f32; NUM_NOTES],
    pending_prev_amp: [f32; NUM_NOTES],
    voices: [TrackedVoice; MAX_VOICES],
    mpe_channel_mask: u16, // bits 1..=15 for MPE member channels (MIDI ch 2..=16)
    single_bend_raw: u16,  // last emitted single-channel pitch wheel
    last_cc11: u8,

    // Parameters (4 Atlas macros + NeuralNote MIDI CC controls)
    knobs: [f32; 4], // [Threshold, Voices, Gate, Transpose]
    frame_threshold: f32,
    onset_threshold: f32,
    noise_floor: f32,
    max_voices: usize,
    energy_hold_frames: u32,
    confirm_frames: u8,
    transpose_semis: i32,

    // NeuralNote MIDI-controlled post-processing options
    bend_mode: PitchBendMode,
    bend_range: f32, // semitones (default 4.0, matching NeuralNote MidiFileWriter)
    expr_mode: ExprMode,
    scale_type: u8, // 0..=13 (NoteUtils::ScaleType)
    root_pc: u8,    // 0..=11 (C=0..B=11)
    snap_mode: SnapMode,
    min_midi: u8, // 21..=108
    max_midi: u8, // 21..=108
    base_channel: u8,
    onset_cc_override: Option<u8>,
    min_len_cc_override: Option<u8>,

    // Sustain pedal & MIDI clock / transport state
    sustain_pedal: bool,
    transport_paused: bool,
    clock_running: bool,
    clock_ticks: u64,
    samples_since_clock: u64,
    samples_per_clock: f32,
    quant_div: u8, // 0 = off, 1..=12 -> QUANT_DIV_TICKS[div - 1]
    pending_quant: [PendingQuantNote; PENDING_QUANT_CAP],

    // Outbound MIDI FIFO and meter reading
    midi_out: MidiQueue,
    meter: [f32; 2],
    meter_hold: u8,
}

impl Detector {
    /// Construct a detector for `rate` Hz (clamped safely to `8_000 ..= 384_000` Hz).
    pub fn new(rate: f32) -> Self {
        let host_rate = if rate.is_finite() {
            rate.clamp(8_000.0, 384_000.0)
        } else {
            48_000.0
        };
        let fs_int = if host_rate >= BASIC_PITCH_SAMPLE_RATE {
            BASIC_PITCH_SAMPLE_RATE
        } else {
            host_rate
        };
        let (n_hi, n_lo, lo_decim, hop) = if fs_int < 14_000.0 {
            (1024usize, 1024usize, 2usize, 96usize)
        } else {
            (2048usize, 1024usize, 4usize, 256usize)
        };
        let fs_lo = fs_int / lo_decim as f32;

        let win_hi: Vec<f32> = (0..n_hi)
            .map(|i| 0.5 * (1.0 - (TAU * i as f32 / n_hi as f32).cos()))
            .collect();
        // Band B uses `n_lo / 2` active Hann-windowed samples zero-padded to `n_lo`:
        // this makes Band B's time support (92.9 ms @ 22.05 kHz, 128 ms @ 8 kHz) match Band A
        // identically so bass fundamentals never lag behind their upper harmonics on attack.
        let win_lo_active = n_lo / 2;
        let win_lo: Vec<f32> = (0..win_lo_active)
            .map(|i| 0.5 * (1.0 - (TAU * i as f32 / win_lo_active as f32).cos()))
            .collect();

        let mut contour_freqs = [0.0f32; NUM_CONTOUR_BINS];
        for (c, slot) in contour_freqs.iter_mut().enumerate() {
            *slot = ANNOTATIONS_BASE_FREQ * (c as f32 / 36.0).exp2();
        }

        let mut gauss_weights = [0.0f32; 51];
        for (i, slot) in gauss_weights.iter_mut().enumerate() {
            let n = i as f32 - 25.0;
            *slot = (-(n * n) / (2.0 * 5.0 * 5.0)).exp();
        }

        let dc_coeff = (-TAU * 10.0 / fs_int).exp();
        let lo_cut = 0.42 * fs_lo as f64;

        let mut det = Self {
            host_rate,
            fs_int,
            fs_lo,
            n_hi,
            n_lo,
            lo_decim,
            hop,
            decim_main: StereoDecimator::new(host_rate as f64, fs_int as f64),
            dc_prev_x: [0.0; 2],
            dc_prev_y: [0.0; 2],
            dc_coeff,
            ring_hi: vec![[0.0; 2]; n_hi],
            head_hi: 0,
            hop_count: 0,
            win_hi,
            fft_hi_plan: Radix2Fft::new(n_hi),
            fft_hi_buf: vec![(0.0, 0.0); n_hi],
            mag_hi: vec![0.0; n_hi / 2 + 1],
            res_hi: vec![0.0; n_hi / 2 + 1],
            peak_hi: vec![0; n_hi / 2 + 1],
            lo_lp1: BiquadStereo::lowpass(fs_int as f64, lo_cut, 0.541_196_100_146_197),
            lo_lp2: BiquadStereo::lowpass(fs_int as f64, lo_cut, 1.306_562_964_876_376_6),
            lo_decim_cnt: 0,
            ring_lo: vec![[0.0; 2]; n_lo],
            head_lo: 0,
            win_lo,
            fft_lo_plan: Radix2Fft::new(n_lo),
            fft_lo_buf: vec![(0.0, 0.0); n_lo],
            mag_lo: vec![0.0; n_lo / 2 + 1],
            res_lo: vec![0.0; n_lo / 2 + 1],
            peak_lo: vec![0; n_lo / 2 + 1],
            hop_parity: 0,
            contour_freqs,
            gauss_weights,
            contour_pg: [0.0; NUM_CONTOUR_BINS],
            note_pg: [0.0; NUM_NOTES],
            note_pg_prev1: [0.0; NUM_NOTES],
            note_pg_prev2: [0.0; NUM_NOTES],
            note_amp: [0.0; NUM_NOTES],
            note_freq: [0.0; NUM_NOTES],
            onset_pg: [0.0; NUM_NOTES],
            pending_frames: [0; NUM_NOTES],
            pending_amp: [0.0; NUM_NOTES],
            pending_prev_amp: [0.0; NUM_NOTES],
            voices: [TrackedVoice::blank(); MAX_VOICES],
            mpe_channel_mask: 0,
            single_bend_raw: 8192,
            last_cc11: 0,
            knobs: [0.32, 0.36, 0.75, 0.5],
            frame_threshold: 0.28,
            onset_threshold: 0.22,
            noise_floor: 0.008,
            max_voices: 5,
            energy_hold_frames: 11,
            confirm_frames: 2,
            transpose_semis: 0,
            bend_mode: PitchBendMode::Single,
            bend_range: 4.0,
            expr_mode: ExprMode::PolyPressure,
            scale_type: 0,
            root_pc: 0,
            snap_mode: SnapMode::Adjust,
            min_midi: MIDI_OFFSET as u8,
            max_midi: (MIDI_OFFSET + MAX_NOTE_IDX) as u8,
            base_channel: 0,
            onset_cc_override: None,
            min_len_cc_override: None,
            sustain_pedal: false,
            transport_paused: false,
            clock_running: false,
            clock_ticks: 0,
            samples_since_clock: 0,
            samples_per_clock: host_rate / 48.0, // default 120 BPM (24 PPQN = 48 ticks/s)
            quant_div: 0,
            pending_quant: [PendingQuantNote::blank(); PENDING_QUANT_CAP],
            midi_out: MidiQueue::new(),
            meter: [0.0, 0.0],
            meter_hold: 0,
        };
        det.update(det.knobs);
        det
    }

    /// Update the four Atlas macros: `[Threshold, Voices, Gate, Transpose]`, each normalized `0..=1`.
    pub fn update(&mut self, knobs: [f32; 4]) {
        for i in 0..4 {
            self.knobs[i] = if knobs[i].is_finite() {
                knobs[i].clamp(0.0, 1.0)
            } else {
                0.5
            };
        }
        self.apply_derived_params();
    }

    /// Process one stereo input sample `[L, R]` (allocation-free, no audio output).
    pub fn tick(&mut self, input: [f32; 2]) {
        self.samples_since_clock = self.samples_since_clock.saturating_add(1);

        let x = [
            if input[0].is_finite() {
                input[0].clamp(-8.0, 8.0)
            } else {
                0.0
            },
            if input[1].is_finite() {
                input[1].clamp(-8.0, 8.0)
            } else {
                0.0
            },
        ];

        let Some(s_raw) = self.decim_main.push(x) else {
            return;
        };

        // 1-pole stereo DC blocker (~18 Hz)
        let mut s = [0.0f32; 2];
        for ch in 0..2 {
            let y = s_raw[ch] - self.dc_prev_x[ch] + self.dc_coeff * self.dc_prev_y[ch];
            self.dc_prev_x[ch] = s_raw[ch];
            self.dc_prev_y[ch] = y;
            s[ch] = y;
        }

        // Push into Band A (main resolution)
        self.ring_hi[self.head_hi] = s;
        self.head_hi = (self.head_hi + 1) % self.n_hi;

        // Anti-aliased decimation into Band B (low-frequency high resolution)
        let lo_f = self.lo_lp2.tick(self.lo_lp1.tick(s));
        self.lo_decim_cnt += 1;
        if self.lo_decim_cnt >= self.lo_decim {
            self.lo_decim_cnt = 0;
            self.ring_lo[self.head_lo] = lo_f;
            self.head_lo = (self.head_lo + 1) % self.n_lo;
        }

        self.hop_count += 1;
        if self.hop_count >= self.hop {
            self.hop_count = 0;
            self.analyze_hop();
        }
    }

    /// Handle incoming MIDI clock, transport, sustain pedal, panic, and NeuralNote control CCs.
    pub fn midi(&mut self, msg: [u8; 3]) {
        let [status, d1, d2] = msg;
        match status {
            0xF8 => {
                // MIDI Timing Clock (24 PPQN)
                if self.clock_running && self.samples_since_clock > 0 {
                    let spc = self.samples_since_clock as f32;
                    let min_spc = self.host_rate / 240.0; // ~600 BPM
                    let max_spc = self.host_rate / 4.0; // ~10 BPM
                    if spc >= min_spc && spc <= max_spc {
                        self.samples_per_clock = 0.7 * self.samples_per_clock + 0.3 * spc;
                    }
                }
                self.samples_since_clock = 0;
                self.clock_running = true;
                self.clock_ticks = self.clock_ticks.wrapping_add(1);
                self.on_clock_tick();
            }
            0xFA => {
                // MIDI Start: release any held notes and reset clock phase
                self.release_all_active_notes();
                self.clear_pending_quant();
                self.clock_ticks = 0;
                self.samples_since_clock = 0;
                self.clock_running = true;
                self.transport_paused = false;
            }
            0xFB => {
                // MIDI Continue: resume without resetting clock tick phase
                self.clock_running = true;
                self.transport_paused = false;
            }
            0xFC => {
                // MIDI Stop: immediately release all sounding notes and pause tracking
                self.release_all_active_notes();
                self.clear_pending_quant();
                self.clock_running = false;
                self.transport_paused = true;
            }
            _ => {
                let kind = status & 0xF0;
                let cc = d1 & 0x7F;
                let val = d2 & 0x7F;
                if kind == 0xB0 {
                    self.handle_cc(cc, val);
                }
            }
        }
    }

    /// Pop the next generated MIDI message (`Note On`, `Note Off`, `Pitch Bend`, `Poly Pressure`,
    /// `Channel Pressure`, `CC11`), or `None` if empty.
    pub fn pop_midi(&mut self) -> Option<[u8; 3]> {
        self.midi_out.pop()
    }

    /// Current dominant fundamental reading `[frequency_hz, confidence_0_to_1]`.
    pub fn reading(&self) -> [f32; 2] {
        self.meter
    }

    /// Reset all signal, spectral, voice, clock, and queue state without heap allocations.
    pub fn reset(&mut self) {
        self.decim_main.reset();
        self.dc_prev_x = [0.0; 2];
        self.dc_prev_y = [0.0; 2];
        self.ring_hi.fill([0.0; 2]);
        self.head_hi = 0;
        self.hop_count = 0;
        self.mag_hi.fill(0.0);
        self.res_hi.fill(0.0);
        self.peak_hi.fill(0);
        self.lo_lp1.reset();
        self.lo_lp2.reset();
        self.lo_decim_cnt = 0;
        self.ring_lo.fill([0.0; 2]);
        self.head_lo = 0;
        self.mag_lo.fill(0.0);
        self.res_lo.fill(0.0);
        self.peak_lo.fill(0);
        self.hop_parity = 0;

        self.contour_pg.fill(0.0);
        self.note_pg.fill(0.0);
        self.note_pg_prev1.fill(0.0);
        self.note_pg_prev2.fill(0.0);
        self.note_amp.fill(0.0);
        self.note_freq.fill(0.0);
        self.onset_pg.fill(0.0);
        self.pending_frames.fill(0);
        self.pending_amp.fill(0.0);
        self.pending_prev_amp.fill(0.0);
        self.voices = [TrackedVoice::blank(); MAX_VOICES];
        self.mpe_channel_mask = 0;
        self.single_bend_raw = 8192;
        self.last_cc11 = 0;

        self.sustain_pedal = false;
        self.transport_paused = false;
        self.clock_running = false;
        self.clock_ticks = 0;
        self.samples_since_clock = 0;
        self.samples_per_clock = self.host_rate / 48.0;
        self.clear_pending_quant();
        self.midi_out.clear();
        self.meter = [0.0, 0.0];
        self.meter_hold = 0;
    }

    // -----------------------------------------------------------------------
    // Parameter & MIDI CC management
    // -----------------------------------------------------------------------

    fn apply_derived_params(&mut self) {
        let [threshold, voices, gate, transpose] = self.knobs;

        // Threshold macro (0..1, default 0.32):
        // maps to salience threshold [0.14..0.72] and RMS noise gate [-58 dBFS .. -24 dBFS]
        self.frame_threshold = 0.14 + 0.58 * threshold;
        self.onset_threshold = if let Some(cc) = self.onset_cc_override {
            0.05 + 0.85 * (cc as f32 / 127.0)
        } else {
            (self.frame_threshold * 0.72).clamp(0.08, 0.85)
        };
        let floor_db = -56.0 + 30.0 * threshold;
        self.noise_floor = 10.0f32.powf(floor_db / 20.0);

        // Voices macro (0..1, default 0.36 -> 5 voices): 1 ..= 12 polyphonic voices
        self.max_voices =
            (1 + (voices * (MAX_VOICES - 1) as f32).round() as usize).clamp(1, MAX_VOICES);

        // Gate macro (0..1, default 0.75 -> ~128 ms hold, matching BasicPitch energyThreshold=11 @ 86.13 fps)
        let hop_sec = self.hop as f32 / self.fs_int;
        let hold_sec = 0.023 + 0.14 * gate + 0.11 * gate * gate;
        self.energy_hold_frames = (hold_sec / hop_sec).round().clamp(2.0, 48.0) as u32;
        self.confirm_frames = if let Some(cc) = self.min_len_cc_override {
            cc.clamp(1, 32)
        } else if gate < 0.25 {
            1
        } else if gate < 0.85 {
            2
        } else {
            3
        };

        // Transpose macro (0..1, default 0.50 -> 0): -12..=+12 semitones
        self.transpose_semis = ((transpose - 0.5) * 24.0).round() as i32;
    }

    fn handle_cc(&mut self, cc: u8, val: u8) {
        match cc {
            16 => {
                let new_mode = match val {
                    0 => PitchBendMode::None,
                    1 => PitchBendMode::Single,
                    _ => PitchBendMode::Multi,
                };
                if new_mode != self.bend_mode {
                    // Release sounding notes cleanly before changing channel allocation mode
                    self.release_all_active_notes();
                    self.bend_mode = new_mode;
                }
            }
            17 => {
                self.bend_range = (val as f32).clamp(1.0, 48.0);
            }
            18 => {
                self.expr_mode = match val {
                    0 => ExprMode::Off,
                    1 => ExprMode::PolyPressure,
                    _ => ExprMode::ChannelCc,
                };
            }
            19 => {
                self.scale_type = val.min((SCALE_MASKS.len() - 1) as u8);
            }
            20 => {
                self.root_pc = val % 12;
            }
            21 => {
                self.snap_mode = if val == 0 {
                    SnapMode::Adjust
                } else {
                    SnapMode::Remove
                };
            }
            22 => {
                self.min_midi = val.clamp(MIDI_OFFSET as u8, (MIDI_OFFSET + MAX_NOTE_IDX) as u8);
                if self.min_midi > self.max_midi {
                    self.max_midi = self.min_midi;
                }
            }
            23 => {
                self.max_midi = val.clamp(MIDI_OFFSET as u8, (MIDI_OFFSET + MAX_NOTE_IDX) as u8);
                if self.max_midi < self.min_midi {
                    self.min_midi = self.max_midi;
                }
            }
            24 => {
                self.quant_div = val.min(QUANT_DIV_TICKS.len() as u8);
                if self.quant_div == 0 {
                    self.flush_pending_quant();
                }
            }
            25 => {
                let new_ch = val.min(15);
                if new_ch != self.base_channel {
                    self.release_all_active_notes();
                    self.base_channel = new_ch;
                }
            }
            26 => {
                self.onset_cc_override = Some(val);
                self.apply_derived_params();
            }
            27 => {
                self.min_len_cc_override = if val == 0 { None } else { Some(val.min(32)) };
                self.apply_derived_params();
            }
            64 => {
                let down = val >= 64;
                if self.sustain_pedal && !down {
                    self.sustain_pedal = false;
                    self.release_pedal_held_voices();
                } else {
                    self.sustain_pedal = down;
                }
            }
            120 | 123 => {
                // All Sound Off / All Notes Off
                self.sustain_pedal = false;
                self.release_all_active_notes();
                self.clear_pending_quant();
            }
            121 => {
                // Reset All Controllers
                self.sustain_pedal = false;
                self.release_pedal_held_voices();
                self.bend_mode = PitchBendMode::Single;
                self.bend_range = 4.0;
                self.expr_mode = ExprMode::PolyPressure;
                self.scale_type = 0;
                self.root_pc = 0;
                self.snap_mode = SnapMode::Adjust;
                self.min_midi = MIDI_OFFSET as u8;
                self.max_midi = (MIDI_OFFSET + MAX_NOTE_IDX) as u8;
                self.quant_div = 0;
                self.onset_cc_override = None;
                self.min_len_cc_override = None;
                self.transport_paused = false;
                self.apply_derived_params();
            }
            _ => {}
        }
    }

    fn on_clock_tick(&mut self) {
        if self.quant_div == 0 || self.transport_paused {
            return;
        }
        let div_ticks = QUANT_DIV_TICKS[(self.quant_div - 1) as usize] as u64;
        if self.clock_ticks % div_ticks == 0 {
            self.flush_pending_quant();
        }
    }

    fn clear_pending_quant(&mut self) {
        for slot in &mut self.pending_quant {
            slot.valid = false;
        }
    }

    fn queue_pending_quant(&mut self, raw_note: u8, amp: f32, init_bend: f32) {
        for slot in &mut self.pending_quant {
            if slot.valid && slot.raw_note == raw_note {
                slot.amp = slot.amp.max(amp);
                slot.init_bend = init_bend;
                return;
            }
        }
        for slot in &mut self.pending_quant {
            if !slot.valid {
                *slot = PendingQuantNote {
                    valid: true,
                    raw_note,
                    amp,
                    init_bend,
                };
                return;
            }
        }
    }

    fn flush_pending_quant(&mut self) {
        for i in 0..PENDING_QUANT_CAP {
            let item = self.pending_quant[i];
            if item.valid {
                self.pending_quant[i].valid = false;
                self.start_voice(item.raw_note, item.amp, item.init_bend);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Dual-resolution spectral analysis & polyphonic harmonic extraction
    // -----------------------------------------------------------------------

    fn analyze_hop(&mut self) {
        let n_hi = self.n_hi;
        let n_lo = self.n_lo;

        // 1. Compute Band A stereo FFT (packed L in real, R in imag)
        let mut energy_sum = 0.0f32;
        for i in 0..n_hi {
            let s = self.ring_hi[(self.head_hi + i) % n_hi];
            let w = self.win_hi[i];
            self.fft_hi_buf[i] = (s[0] * w, s[1] * w);
            energy_sum += 0.5 * (s[0] * s[0] + s[1] * s[1]);
        }
        let frame_rms = (energy_sum / n_hi as f32).sqrt();
        self.fft_hi_plan.forward(&mut self.fft_hi_buf);
        unpack_stereo_mag(&self.fft_hi_buf, &mut self.mag_hi);

        // 2. Compute Band B stereo FFT every hop (time-aligned with Band A, 2x zero-padded)
        let active_lo = self.win_lo.len();
        let start_lo = (self.head_lo + n_lo - active_lo) % n_lo;
        for i in 0..active_lo {
            let s = self.ring_lo[(start_lo + i) % n_lo];
            let w = self.win_lo[i] * 2.0; // compensate 2x zero-padding for identical gain to Band A
            self.fft_lo_buf[i] = (s[0] * w, s[1] * w);
        }
        for slot in &mut self.fft_lo_buf[active_lo..n_lo] {
            *slot = (0.0, 0.0);
        }
        self.fft_lo_plan.forward(&mut self.fft_lo_buf);
        unpack_stereo_mag(&self.fft_lo_buf, &mut self.mag_lo);
        self.hop_parity ^= 1;

        // Shift 2-frame causal posteriorgram history (for BasicPitch inferred-onset diff)
        self.note_pg_prev2 = self.note_pg_prev1;
        self.note_pg_prev1 = self.note_pg;
        self.note_pg.fill(0.0);
        self.note_amp.fill(0.0);
        self.note_freq.fill(0.0);
        self.contour_pg.fill(0.0);
        self.onset_pg.fill(0.0);

        if frame_rms < self.noise_floor {
            if self.meter_hold > 0 {
                self.meter_hold -= 1;
                self.meter[1] *= 0.65;
            } else {
                self.meter = [0.0, 0.0];
            }
            self.update_voices_after_frame(frame_rms);
            return;
        }

        // 3. Populate 264-bin log-frequency contour spectrum from dual-resolution FFTs
        let df_hi = self.fs_int / n_hi as f32;
        let df_lo = self.fs_lo / n_lo as f32;
        let nyquist_cap = self.fs_int * 0.47;

        let mut contour_peak = 0.0f32;
        for c in 0..NUM_CONTOUR_BINS {
            let f = self.contour_freqs[c];
            if f >= nyquist_cap {
                break;
            }
            let amp = sample_dual_band_peak(&self.mag_lo, df_lo, &self.mag_hi, df_hi, f);
            self.contour_pg[c] = amp;
            if amp > contour_peak {
                contour_peak = amp;
            }
        }

        if contour_peak < self.noise_floor {
            self.meter = [0.0, 0.0];
            self.update_voices_after_frame(frame_rms);
            return;
        }

        // Mark genuine local spectral maxima above Hann sidelobes (-28 dB relative to frame peak)
        let peak_floor = (self.noise_floor * 0.5).max(contour_peak * 0.045);
        mark_spectral_peaks(&self.mag_hi, &mut self.peak_hi, peak_floor);
        mark_spectral_peaks(&self.mag_lo, &mut self.peak_lo, peak_floor);

        // 4. Iterative Polyphonic Harmonic Matching Pursuit (Klapuri-style spectral subtraction)
        self.res_hi.copy_from_slice(&self.mag_hi);
        self.res_lo.copy_from_slice(&self.mag_lo);

        let min_bin =
            ((self.min_midi as usize).saturating_sub(MIDI_OFFSET)) * CONTOURS_BINS_PER_SEMITONE;
        let max_bin = (((self.max_midi as usize).saturating_sub(MIDI_OFFSET))
            * CONTOURS_BINS_PER_SEMITONE)
            .min(NUM_CONTOUR_BINS - 1);

        let max_candidates = (self.max_voices + 2).min(MAX_VOICES);
        let mut found: [Option<CandidatePeak>; MAX_VOICES] = [None; MAX_VOICES];
        let mut found_count = 0usize;
        let mut top_score = 0.0f32;
        let mut total_score_norm = 0.0f32;

        // Dynamic absolute floor scaled by Threshold macro & current signal level
        let abs_amp_floor = self.noise_floor * (1.15 + 1.8 * self.knobs[0]);

        for _iter in 0..max_candidates {
            let mut best_bin = 0usize;
            let mut best_score = 0.0f32;
            let mut best_a1 = 0.0f32;

            for c in min_bin..=max_bin {
                let f0 = self.contour_freqs[c];
                if f0 >= nyquist_cap {
                    break;
                }
                let (score, a1) = score_harmonic_candidate(
                    &self.res_lo,
                    &self.peak_lo,
                    df_lo,
                    &self.res_hi,
                    &self.peak_hi,
                    df_hi,
                    f0,
                    nyquist_cap,
                );
                if score > best_score {
                    best_score = score;
                    best_bin = c;
                    best_a1 = a1;
                }
            }

            if best_score < abs_amp_floor {
                break;
            }
            if found_count == 0 {
                top_score = best_score;
            } else {
                // Relative floor against strongest simultaneous voice (prevents residual leakage ghosts)
                let rel_floor = top_score * (0.12 + 0.30 * self.knobs[0]);
                if best_score < rel_floor {
                    break;
                }
            }

            // Refine exact fundamental Hz with log-magnitude parabolic interpolation
            let f_coarse = self.contour_freqs[best_bin];
            let (f_refined, a_refined) =
                refine_peak_hz(&self.res_lo, df_lo, &self.res_hi, df_hi, f_coarse, best_a1);
            let midi_exact = hz_to_midi_f32(f_refined);
            let note_round = midi_exact.round() as i32;

            // Estimate harmonic richness from odd harmonics (h = 3, 5) to protect true octave dyads
            let a1 = a_refined.max(best_a1);
            let a3 =
                sample_dual_band_peak(&self.res_lo, df_lo, &self.res_hi, df_hi, f_refined * 3.0);
            let a4 =
                sample_dual_band_peak(&self.res_lo, df_lo, &self.res_hi, df_hi, f_refined * 4.0);
            let a5 =
                sample_dual_band_peak(&self.res_lo, df_lo, &self.res_hi, df_hi, f_refined * 5.0);
            let harm_ratio = if a3 < 0.04 * a1 && a4 < 0.04 * a1 && a5 < 0.04 * a1 {
                0.0
            } else {
                (((a3 * 3.0).min(a1) + (a5 * 5.0).min(a1)) * 0.5 / (a1 + 1e-9)).clamp(0.15, 1.0)
            };

            // Subtract fundamental + smooth harmonic envelope from BOTH residual spectra and clear peak mask
            subtract_harmonic_template(
                &mut self.res_lo,
                &mut self.peak_lo,
                df_lo,
                &mut self.res_hi,
                &mut self.peak_hi,
                df_hi,
                f_refined,
                a1,
                harm_ratio,
                nyquist_cap,
            );

            // Guard against out-of-range or duplicate MIDI note in same frame
            if note_round < MIDI_OFFSET as i32 || note_round > (MIDI_OFFSET + MAX_NOTE_IDX) as i32 {
                continue;
            }
            let note_idx = (note_round - MIDI_OFFSET as i32) as u8;
            let already = found[..found_count]
                .iter()
                .flatten()
                .any(|p| p.note_idx == note_idx);
            if already {
                continue;
            }

            found[found_count] = Some(CandidatePeak {
                note_idx,
                freq_hz: f_refined,
                amp: best_score.max(a1),
                score: best_score,
            });
            found_count += 1;
            total_score_norm += best_score * best_score;
        }

        // 5. Normalize contour_pg to [0..1] (for Gaussian pitch-bend window) & populate 88-key posteriorgram
        let inv_c_peak = 1.0 / contour_peak.max(1e-9);
        for c in 0..NUM_CONTOUR_BINS {
            self.contour_pg[c] = (self.contour_pg[c] * inv_c_peak).clamp(0.0, 1.0);
        }

        let norm_ref = (top_score.max(abs_amp_floor * 2.0)).max(1e-6);
        for item in found[..found_count].iter().flatten() {
            let idx = item.note_idx as usize;
            // Posterior combines absolute audibility and relative salience
            let snr = (item.score / (abs_amp_floor * 1.6)).min(1.0);
            let rel = (item.score / norm_ref).powf(0.55);
            let prob = (0.35 * snr + 0.65 * rel * snr).clamp(0.0, 1.0);
            self.note_pg[idx] = prob;
            self.note_amp[idx] = item.amp;
            self.note_freq[idx] = item.freq_hz;
        }

        // 6. Causal BasicPitch-style inferred onset flux (min of positive 1- and 2-frame diffs)
        for n in 0..NUM_NOTES {
            let d1 = (self.note_pg[n] - self.note_pg_prev1[n]).max(0.0);
            let d2 = (self.note_pg[n] - self.note_pg_prev2[n]).max(0.0);
            self.onset_pg[n] = d1.min(d2);
        }

        // 7. Update dominant reading [Hz, confidence]
        if let Some(best) = found[0] {
            let energy_ratio = if total_score_norm > 1e-12 {
                (best.score / total_score_norm.sqrt()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let snr_conf = ((best.score / (self.noise_floor * 4.0)).min(1.0)).sqrt();
            let conf = (energy_ratio * snr_conf).clamp(0.0, 1.0);
            self.meter = [best.freq_hz, conf];
            self.meter_hold = 3;
        } else if self.meter_hold > 0 {
            self.meter_hold -= 1;
            self.meter[1] *= 0.6;
        } else {
            self.meter = [0.0, 0.0];
        }

        // 8. Advance polyphonic voice tracker and emit MIDI events
        self.update_voices_after_frame(frame_rms);
    }

    // -----------------------------------------------------------------------
    // Polyphonic voice lifecycle, pitch bend, expression & MIDI emission
    // -----------------------------------------------------------------------

    fn update_voices_after_frame(&mut self, _frame_rms: f32) {
        if self.transport_paused {
            return;
        }

        let mut claimed_note = [false; NUM_NOTES];

        // A. Update existing active voices (sustain, pitch-bend continuity, re-onset, release)
        for vi in 0..MAX_VOICES {
            if !self.voices[vi].active {
                continue;
            }
            let raw = self.voices[vi].raw_note as usize;
            let anchor = self.voices[vi].anchor_semis;

            // Look for energy at this voice's anchor note OR along its continuous pitch bend ridge
            let mut best_prob = self.note_pg[raw];
            let mut best_amp = self.note_amp[raw];
            let mut best_freq = self.note_freq[raw];
            let mut matched_idx = raw;

            if self.bend_mode != PitchBendMode::None {
                // Follow smooth pitch glides within +-2 semitones of current tracked pitch
                let tracked_note = (self.voices[vi].tracked_semis.round() as i32
                    - MIDI_OFFSET as i32)
                    .clamp(0, MAX_NOTE_IDX as i32) as usize;
                let lo = tracked_note.saturating_sub(1);
                let hi = (tracked_note + 1).min(MAX_NOTE_IDX);
                for cand in lo..=hi {
                    if cand == raw {
                        continue;
                    }
                    let dist_from_anchor = ((cand + MIDI_OFFSET) as f32 - anchor).abs();
                    if dist_from_anchor <= self.bend_range.min(2.5)
                        && self.note_pg[cand] > best_prob * 1.15
                        && self.note_pg[raw] < self.frame_threshold
                        && !self.is_other_voice_anchor(vi, cand as u8)
                    {
                        // Continuous glide away from anchor without a simultaneous anchor tone
                        best_prob = self.note_pg[cand];
                        best_amp = self.note_amp[cand];
                        best_freq = self.note_freq[cand];
                        matched_idx = cand;
                    }
                }
            }

            // Release-hysteresis threshold (slightly lower than attack threshold to prevent chatter)
            let sustain_thresh = self.frame_threshold * 0.72;
            self.voices[vi].age_frames = self.voices[vi].age_frames.saturating_add(1);

            if best_prob >= sustain_thresh {
                claimed_note[raw] = true;
                claimed_note[matched_idx] = true;
                self.voices[vi].below_frames = 0;
                self.voices[vi].pedal_held = false;

                // Track energy envelope for expression & same-pitch re-onset detection
                let prev_ema = self.voices[vi].energy_ema;
                self.voices[vi].energy_ema = 0.6 * prev_ema + 0.4 * best_amp;
                if self.voices[vi].age_frames > 3 {
                    if best_amp < self.voices[vi].min_energy_seen {
                        self.voices[vi].min_energy_seen = best_amp;
                    }
                    if self.voices[vi].min_energy_seen < prev_ema * 0.55 {
                        self.voices[vi].retrigger_arm = true;
                    }
                } else {
                    self.voices[vi].min_energy_seen = best_amp;
                }

                // Re-onset on the same held pitch (sharp attack after dip)
                let sharp_reattack = self.voices[vi].retrigger_arm
                    && self.voices[vi].age_frames >= (self.confirm_frames as u32 + 3)
                    && best_amp > self.voices[vi].min_energy_seen * 2.1
                    && (self.onset_pg[matched_idx] >= self.onset_threshold * 0.65
                        || best_amp > prev_ema * 1.55);

                if sharp_reattack {
                    let midi_note = self.voices[vi].midi_note;
                    let ch = self.voices[vi].channel;
                    let vel = amp_to_velocity(best_amp);
                    // NoteScheduler contract: Note Off before Note On on retrigger
                    self.midi_out.push([0x80 | ch, midi_note, 0]);
                    self.midi_out.push([0x90 | ch, midi_note, vel]);
                    self.voices[vi].age_frames = 0;
                    self.voices[vi].energy_ema = best_amp;
                    self.voices[vi].min_energy_seen = best_amp;
                    self.voices[vi].retrigger_arm = false;
                }

                // Compute Gaussian-weighted contour pitch bend (NeuralNote _addPitchBends)
                let contour_bend = self.estimate_contour_bend(raw, best_freq);
                self.voices[vi].bend_semis =
                    0.55 * self.voices[vi].bend_semis + 0.45 * contour_bend;
                self.voices[vi].tracked_semis = anchor + self.voices[vi].bend_semis;
            } else {
                self.voices[vi].below_frames = self.voices[vi].below_frames.saturating_add(1);
                self.voices[vi].energy_ema *= 0.82;
                if self.voices[vi].below_frames >= self.energy_hold_frames {
                    if self.sustain_pedal {
                        self.voices[vi].pedal_held = true;
                    } else {
                        self.stop_voice(vi);
                    }
                }
            }
        }

        // B. Check for new note onsets (sorted strongest-first so voice cap keeps primary notes)
        let mut new_cands: [(u8, f32, f32); NUM_NOTES] = [(0, 0.0, 0.0); NUM_NOTES];
        let mut new_count = 0usize;

        for n in 0..NUM_NOTES {
            if claimed_note[n] {
                self.pending_frames[n] = 0;
                self.pending_amp[n] = 0.0;
                self.pending_prev_amp[n] = 0.0;
                continue;
            }
            if self.note_pg[n] >= self.frame_threshold {
                let cur_amp = self.note_amp[n];
                self.pending_frames[n] = self.pending_frames[n].saturating_add(1);
                let rising_fast =
                    cur_amp > self.pending_prev_amp[n] * 1.18 && self.pending_frames[n] < 4;
                self.pending_prev_amp[n] = cur_amp;
                self.pending_amp[n] = self.pending_amp[n].max(cur_amp);

                let min_confirm = self.confirm_frames.max(2);
                let confirmed = (self.pending_frames[n] >= min_confirm && !rising_fast)
                    || self.pending_frames[n] >= 4;
                if confirmed {
                    new_cands[new_count] = (n as u8, self.pending_amp[n], self.note_freq[n]);
                    new_count += 1;
                }
            } else {
                self.pending_frames[n] = 0;
                self.pending_amp[n] = 0.0;
                self.pending_prev_amp[n] = 0.0;
            }
        }

        // Insertion sort small candidate slice descending by amplitude (no alloc)
        for i in 1..new_count {
            let key = new_cands[i];
            let mut j = i;
            while j > 0 && new_cands[j - 1].1 < key.1 {
                new_cands[j] = new_cands[j - 1];
                j -= 1;
            }
            new_cands[j] = key;
        }

        for &(raw_note, amp, freq_hz) in &new_cands[..new_count] {
            let init_bend = if freq_hz > 0.0 {
                (hz_to_midi_f32(freq_hz) - (raw_note as f32 + MIDI_OFFSET as f32))
                    .clamp(-self.bend_range, self.bend_range)
            } else {
                0.0
            };
            self.pending_frames[raw_note as usize] = 0;
            self.pending_amp[raw_note as usize] = 0.0;
            self.pending_prev_amp[raw_note as usize] = 0.0;

            if self.quant_div > 0 && self.clock_running {
                self.queue_pending_quant(raw_note, amp, init_bend);
            } else {
                self.start_voice(raw_note, amp, init_bend);
            }
        }

        // C. Emit Pitch Bends & Per-Note Expression for currently sounding voices
        self.emit_bends_and_expression();
    }

    fn is_other_voice_anchor(&self, exclude_vi: usize, raw_note: u8) -> bool {
        self.voices
            .iter()
            .enumerate()
            .any(|(i, v)| i != exclude_vi && v.active && v.raw_note == raw_note)
    }

    /// Map a raw 88-key index through NeuralNote `NoteOptions` (range + 14 scales) + Transpose.
    fn map_pitch(&self, raw_note: u8, init_bend: f32) -> Option<u8> {
        let base_midi = raw_note as i32 + MIDI_OFFSET as i32;
        if base_midi < self.min_midi as i32 || base_midi > self.max_midi as i32 {
            return None;
        }
        let mut pitched = base_midi;
        if self.scale_type != 0 {
            let mask = SCALE_MASKS[self.scale_type as usize];
            let in_scale = |m: i32| -> bool {
                let pc = ((m - self.root_pc as i32).rem_euclid(12)) as u16;
                (mask & (1u16 << pc)) != 0
            };
            if !in_scale(pitched) {
                match self.snap_mode {
                    SnapMode::Remove => return None,
                    SnapMode::Adjust => {
                        let adjust_up = init_bend >= 0.0;
                        let mut found_snap = None;
                        for d in 1..=6 {
                            let first = if adjust_up { pitched + d } else { pitched - d };
                            let second = if adjust_up { pitched - d } else { pitched + d };
                            if first >= self.min_midi as i32
                                && first <= self.max_midi as i32
                                && in_scale(first)
                            {
                                found_snap = Some(first);
                                break;
                            }
                            if second >= self.min_midi as i32
                                && second <= self.max_midi as i32
                                && in_scale(second)
                            {
                                found_snap = Some(second);
                                break;
                            }
                        }
                        pitched = found_snap?;
                    }
                }
            }
        }
        let transposed = pitched + self.transpose_semis;
        if !(0..=127).contains(&transposed) {
            return None;
        }
        Some(transposed as u8)
    }

    fn start_voice(&mut self, raw_note: u8, amp: f32, init_bend: f32) {
        let Some(midi_note) = self.map_pitch(raw_note, init_bend) else {
            return;
        };

        // If the exact same mapped MIDI note is already sounding on single channel, retrigger cleanly
        if self.bend_mode != PitchBendMode::Multi {
            if let Some(existing) = self
                .voices
                .iter()
                .position(|v| v.active && v.midi_note == midi_note)
            {
                self.stop_voice(existing);
            }
        } else if let Some(existing) = self
            .voices
            .iter()
            .position(|v| v.active && v.raw_note == raw_note)
        {
            self.stop_voice(existing);
        }

        // Enforce polyphony limit (`Voices` macro: 1..=12)
        let active_count = self.voices.iter().filter(|v| v.active).count();
        let slot = if active_count < self.max_voices {
            self.voices.iter().position(|v| !v.active)
        } else {
            // Steal weakest / releasing voice only if new note is stronger (or releasing)
            let mut victim: Option<usize> = None;
            let mut worst_score = f32::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if !v.active {
                    continue;
                }
                let s = if v.below_frames > 0 || v.pedal_held {
                    v.energy_ema * 0.25
                } else {
                    v.energy_ema
                };
                if s < worst_score {
                    worst_score = s;
                    victim = Some(i);
                }
            }
            if let Some(vi) = victim {
                if amp > worst_score * 0.85 || self.voices[vi].below_frames > 0 {
                    self.stop_voice(vi);
                    Some(vi)
                } else {
                    None
                }
            } else {
                None
            }
        };

        let Some(vi) = slot else {
            return;
        };

        let ch = match self.bend_mode {
            PitchBendMode::Multi => self.alloc_mpe_channel(),
            PitchBendMode::None | PitchBendMode::Single => self.base_channel,
        };

        // Center pitch bend on new MPE member channel before Note On
        let init_bend_raw = if self.bend_mode == PitchBendMode::Multi {
            let raw = encode_pitch_bend(init_bend, self.bend_range);
            self.midi_out
                .push([0xE0 | ch, (raw & 0x7F) as u8, ((raw >> 7) & 0x7F) as u8]);
            raw
        } else {
            8192
        };

        let vel = amp_to_velocity(amp);
        self.midi_out.push([0x90 | ch, midi_note, vel]);

        let anchor = raw_note as f32 + MIDI_OFFSET as f32;
        self.voices[vi] = TrackedVoice {
            active: true,
            raw_note,
            midi_note,
            channel: ch,
            age_frames: 0,
            below_frames: 0,
            pedal_held: false,
            tracked_semis: anchor + init_bend,
            anchor_semis: anchor,
            bend_semis: init_bend,
            last_bend_raw: init_bend_raw,
            last_expr: vel,
            energy_ema: amp,
            min_energy_seen: amp,
            retrigger_arm: false,
        };
    }

    fn stop_voice(&mut self, vi: usize) {
        if !self.voices[vi].active {
            return;
        }
        let v = self.voices[vi];
        self.midi_out.push([0x80 | v.channel, v.midi_note, 0]);
        if self.bend_mode == PitchBendMode::Multi && v.channel >= 1 {
            if v.last_bend_raw != 8192 {
                self.midi_out.push([0xE0 | v.channel, 0x00, 0x40]);
            }
            self.mpe_channel_mask &= !(1u16 << v.channel);
        }
        self.voices[vi] = TrackedVoice::blank();
    }

    fn release_pedal_held_voices(&mut self) {
        for vi in 0..MAX_VOICES {
            if self.voices[vi].active && self.voices[vi].pedal_held {
                self.stop_voice(vi);
            }
        }
    }

    fn release_all_active_notes(&mut self) {
        for vi in 0..MAX_VOICES {
            if self.voices[vi].active {
                self.stop_voice(vi);
            }
        }
        if self.single_bend_raw != 8192 {
            self.single_bend_raw = 8192;
            self.midi_out.push([0xE0 | self.base_channel, 0x00, 0x40]);
        }
        self.mpe_channel_mask = 0;
        self.pending_frames.fill(0);
        self.pending_amp.fill(0.0);
        self.pending_prev_amp.fill(0.0);
    }

    fn alloc_mpe_channel(&mut self) -> u8 {
        // Member channels 1..=15 (MIDI channels 2..=16)
        for ch in 1u8..=15 {
            if (self.mpe_channel_mask & (1u16 << ch)) == 0 {
                self.mpe_channel_mask |= 1u16 << ch;
                return ch;
            }
        }
        1
    }

    /// Estimate fine pitch bend in semitones using NeuralNote's Gaussian-weighted 264-bin
    /// contour window (`sigma = 5.0` bins) refined with sub-bin parabolic/FFT frequency.
    fn estimate_contour_bend(&self, raw_note: usize, detected_hz: f32) -> f32 {
        let center_bin = raw_note * CONTOURS_BINS_PER_SEMITONE;
        let tol = ((self.bend_range * CONTOURS_BINS_PER_SEMITONE as f32).round() as usize).min(25);
        let start = center_bin.saturating_sub(tol);
        let end = (center_bin + tol + 1).min(NUM_CONTOUR_BINS);

        let mut best_bin = center_bin;
        let mut best_w = 0.0f32;
        for j in start..end {
            let diff = j as i32 - center_bin as i32;
            let gw = self.gauss_weights[(diff + 25).clamp(0, 50) as usize];
            let w = gw * self.contour_pg[j];
            if w > best_w {
                best_w = w;
                best_bin = j;
            }
        }

        // Sub-bin parabolic refinement on the 264-bin contour
        let mut contour_semis =
            (best_bin as f32 - center_bin as f32) / CONTOURS_BINS_PER_SEMITONE as f32;
        if best_w > 0.0 && best_bin > 0 && best_bin + 1 < NUM_CONTOUR_BINS {
            let a = self.contour_pg[best_bin - 1];
            let b = self.contour_pg[best_bin];
            let c = self.contour_pg[best_bin + 1];
            let denom = 2.0 * b - a - c;
            if denom > 1e-6 && b >= a && b >= c {
                let frac = (0.5 * (c - a) / denom).clamp(-0.5, 0.5);
                contour_semis += frac / CONTOURS_BINS_PER_SEMITONE as f32;
            }
        }

        // If FFT fundamental refinement is available and consistent, prefer its higher resolution
        if detected_hz > 0.0 {
            let fft_semis = hz_to_midi_f32(detected_hz) - (raw_note as f32 + MIDI_OFFSET as f32);
            if fft_semis.abs() <= self.bend_range {
                return fft_semis;
            }
        }
        contour_semis.clamp(-self.bend_range, self.bend_range)
    }

    fn emit_bends_and_expression(&mut self) {
        let active_count = self.voices.iter().filter(|v| v.active).count();
        if active_count == 0 {
            if self.bend_mode == PitchBendMode::Single && self.single_bend_raw != 8192 {
                self.single_bend_raw = 8192;
                self.midi_out.push([0xE0 | self.base_channel, 0x00, 0x40]);
            }
            return;
        }

        // Pitch bends
        match self.bend_mode {
            PitchBendMode::None => {}
            PitchBendMode::Single => {
                if active_count == 1 {
                    if let Some(v) = self.voices.iter_mut().find(|v| v.active) {
                        let b = if v.bend_semis.abs() < 0.035 {
                            0.0
                        } else {
                            v.bend_semis
                        };
                        let raw = encode_pitch_bend(b, self.bend_range);
                        if raw.abs_diff(self.single_bend_raw) >= 16 {
                            self.single_bend_raw = raw;
                            v.last_bend_raw = raw;
                            self.midi_out.push([
                                0xE0 | self.base_channel,
                                (raw & 0x7F) as u8,
                                ((raw >> 7) & 0x7F) as u8,
                            ]);
                        }
                    }
                } else if self.single_bend_raw != 8192 {
                    // NeuralNote dropOverlappingPitchBends rule: center pitch wheel on overlap
                    self.single_bend_raw = 8192;
                    self.midi_out.push([0xE0 | self.base_channel, 0x00, 0x40]);
                }
            }
            PitchBendMode::Multi => {
                for v in &mut self.voices {
                    if !v.active {
                        continue;
                    }
                    let b = if v.bend_semis.abs() < 0.035 {
                        0.0
                    } else {
                        v.bend_semis
                    };
                    let raw = encode_pitch_bend(b, self.bend_range);
                    if raw.abs_diff(v.last_bend_raw) >= 16 {
                        v.last_bend_raw = raw;
                        self.midi_out.push([
                            0xE0 | v.channel,
                            (raw & 0x7F) as u8,
                            ((raw >> 7) & 0x7F) as u8,
                        ]);
                    }
                }
            }
        }

        // Expression (Polyphonic Key Pressure or Channel CC11 + Aftertouch)
        match self.expr_mode {
            ExprMode::Off => {}
            ExprMode::PolyPressure => {
                for v in &mut self.voices {
                    if !v.active || v.age_frames == 0 {
                        continue;
                    }
                    let expr = amp_to_velocity(v.energy_ema);
                    if expr.abs_diff(v.last_expr) >= 3 {
                        v.last_expr = expr;
                        if self.bend_mode == PitchBendMode::Multi {
                            // MPE uses Channel Pressure per member channel
                            self.midi_out.push([0xD0 | v.channel, expr, 0]);
                        } else {
                            // Single-channel polyphony uses Polyphonic Key Pressure (0xA0)
                            self.midi_out.push([0xA0 | v.channel, v.midi_note, expr]);
                        }
                    }
                }
            }
            ExprMode::ChannelCc => {
                let mut max_e = 0.0f32;
                for v in &self.voices {
                    if v.active && v.energy_ema > max_e {
                        max_e = v.energy_ema;
                    }
                }
                let expr = amp_to_velocity(max_e);
                if expr.abs_diff(self.last_cc11) >= 3 {
                    self.last_cc11 = expr;
                    self.midi_out.push([0xB0 | self.base_channel, 11, expr]);
                    self.midi_out.push([0xD0 | self.base_channel, expr, 0]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dual-band spectral query, harmonic salience & subtraction helpers
// ---------------------------------------------------------------------------

#[inline]
fn hz_to_midi_f32(hz: f32) -> f32 {
    69.0 + 12.0 * (hz.max(1.0) / 440.0).log2()
}

#[inline]
fn encode_pitch_bend(semitones: f32, range: f32) -> u16 {
    let norm = (semitones / range.max(0.5)).clamp(-1.0, 1.0);
    (8192.0 + norm * 8191.0).round().clamp(0.0, 16383.0) as u16
}

#[inline]
fn amp_to_velocity(amp: f32) -> u8 {
    let db = 20.0 * amp.max(1e-5).log10();
    // Map -48 dBFS .. -2 dBFS -> velocity 16 .. 127
    let norm = ((db + 48.0) / 46.0).clamp(0.0, 1.0);
    (16.0 + norm * 111.0).round().clamp(1.0, 127.0) as u8
}

/// Sample peak magnitude near frequency `f` from one FFT spectrum (within ±1.8% bandwidth).
#[inline]
fn sample_band_peak(mag: &[f32], df: f32, f: f32) -> f32 {
    let max_k = mag.len().saturating_sub(2);
    let kf = f / df;
    if kf < 1.0 || kf >= max_k as f32 {
        return 0.0;
    }
    let tol = (kf * 0.018).max(0.75);
    let lo = ((kf - tol).floor() as usize).clamp(1, max_k);
    let hi = ((kf + tol).ceil() as usize).clamp(lo, max_k);
    let mut best = 0.0f32;
    for &v in &mag[lo..=hi] {
        if v > best {
            best = v;
        }
    }
    best
}

/// Mark genuine local spectral maxima (`mag[k] >= mag[k-1] && mag[k] >= mag[k+1]`).
fn mark_spectral_peaks(mag: &[f32], mask: &mut [u8], min_amp: f32) {
    mask.fill(0);
    let max_k = mag.len().saturating_sub(2);
    for k in 1..=max_k {
        let v = mag[k];
        if v >= min_amp && v >= mag[k - 1] && v >= mag[k + 1] {
            mask[k] = 1;
        }
    }
}

/// Check if an unclaimed genuine spectral peak exists near frequency `f` in one band.
#[inline]
fn has_band_peak(mask: &[u8], df: f32, f: f32) -> bool {
    let max_k = mask.len().saturating_sub(2);
    let kf = f / df;
    if kf < 1.0 || kf >= max_k as f32 {
        return false;
    }
    let tol = (kf * 0.022).max(1.0);
    let lo = ((kf - tol).floor() as usize).clamp(1, max_k);
    let hi = ((kf + tol).ceil() as usize).clamp(lo, max_k);
    mask[lo..=hi].iter().any(|&p| p != 0)
}

#[inline]
fn has_dual_band_peak(mask_lo: &[u8], df_lo: f32, mask_hi: &[u8], df_hi: f32, f: f32) -> bool {
    if f < 85.0 {
        has_band_peak(mask_lo, df_lo, f)
    } else if f > 125.0 {
        has_band_peak(mask_hi, df_hi, f)
    } else {
        has_band_peak(mask_lo, df_lo, f) || has_band_peak(mask_hi, df_hi, f)
    }
}

/// Blend Band B (low-frequency high resolution) and Band A (main resolution) smoothly across 85..125 Hz.
#[inline]
fn sample_dual_band_peak(mag_lo: &[f32], df_lo: f32, mag_hi: &[f32], df_hi: f32, f: f32) -> f32 {
    if f < 85.0 {
        sample_band_peak(mag_lo, df_lo, f)
    } else if f > 125.0 {
        sample_band_peak(mag_hi, df_hi, f)
    } else {
        let t = (f - 85.0) / 40.0;
        let a = sample_band_peak(mag_lo, df_lo, f);
        let b = sample_band_peak(mag_hi, df_hi, f);
        a * (1.0 - t) + b * t
    }
}

/// Score a candidate fundamental `f0` over up to 8 harmonics with true-peak & subharmonic guards.
#[allow(clippy::too_many_arguments)]
#[inline]
fn score_harmonic_candidate(
    res_lo: &[f32],
    peak_lo: &[u8],
    df_lo: f32,
    res_hi: &[f32],
    peak_hi: &[u8],
    df_hi: f32,
    f0: f32,
    nyquist_cap: f32,
) -> (f32, f32) {
    if !has_dual_band_peak(peak_lo, df_lo, peak_hi, df_hi, f0) {
        return (0.0, 0.0);
    }

    let a1 = sample_dual_band_peak(res_lo, df_lo, res_hi, df_hi, f0);
    if a1 <= 1e-6 {
        return (0.0, 0.0);
    }
    let mut a = [0.0f32; NUM_HARMONICS];
    a[0] = a1;
    let mut max_h = a1;

    for h in 2..=NUM_HARMONICS {
        let fh = f0 * h as f32;
        if fh >= nyquist_cap {
            break;
        }
        let v = sample_dual_band_peak(res_lo, df_lo, res_hi, df_hi, fh);
        a[h - 1] = v;
        if v > max_h {
            max_h = v;
        }
    }

    // Subharmonic guard: reject phantom f/2, f/3, f/4 candidates whose fundamental is weak
    if a1 < 0.14 * max_h {
        return (0.0, a1);
    }

    let odd_sum = a[0] + 0.72 * a[2] + 0.50 * a[4] + 0.32 * a[6];
    let even_sum = 0.72 * a[1] + 0.52 * a[3] + 0.36 * a[5] + 0.24 * a[7];

    // If almost all energy sits on even harmonics (classic f/2 subharmonic of 2*f0), penalize heavily
    let mut sub_factor = 1.0f32;
    if even_sum > 0.0 && odd_sum < 0.35 * even_sum {
        sub_factor *= (odd_sum / (0.35 * even_sum)).powi(2);
    }
    // If energy sits solely on h = 3, 6 (classic f/3 subharmonic of 3*f0), penalize
    let non_tri = a[0] + a[1] + a[3] + a[4];
    let tri = a[2] + a[5];
    if tri > 0.0 && non_tri < 0.28 * tri {
        sub_factor *= (non_tri / (0.28 * tri)).powi(2);
    }

    // Harmonic salience sum with mild cap on individual upper partials so a loud
    // independent octave note at 2*f0 cannot drag a weak lower bin ahead of true fundamentals.
    let mut score = a[0] * HARM_WEIGHTS[0];
    let upper_cap = if a1 > 1e-5 { a1 * 1.15 } else { max_h };
    for h in 1..NUM_HARMONICS {
        score += a[h].min(upper_cap) * HARM_WEIGHTS[h];
    }
    (score * sub_factor, a1)
}

/// Log-magnitude parabolic peak refinement around coarse fundamental `f_coarse`.
fn refine_peak_hz(
    res_lo: &[f32],
    df_lo: f32,
    res_hi: &[f32],
    df_hi: f32,
    f_coarse: f32,
    fallback_amp: f32,
) -> (f32, f32) {
    let (mag, df) = if f_coarse < 105.0 {
        (res_lo, df_lo)
    } else {
        (res_hi, df_hi)
    };
    let max_k = mag.len().saturating_sub(2);
    let kf = f_coarse / df;
    let tol = (kf * 0.025).max(1.0);
    let lo = ((kf - tol).floor() as usize).clamp(1, max_k);
    let hi = ((kf + tol).ceil() as usize).clamp(lo, max_k);

    let mut best_k = lo;
    let mut best_v = mag[lo];
    for k in (lo + 1)..=hi {
        if mag[k] > best_v {
            best_v = mag[k];
            best_k = k;
        }
    }

    if best_v <= 1e-7 {
        return (f_coarse, fallback_amp);
    }

    let la = (mag[best_k - 1] + 1e-12).ln();
    let lb = (mag[best_k] + 1e-12).ln();
    let lc = (mag[best_k + 1] + 1e-12).ln();
    let denom = 2.0 * lb - la - lc;
    let delta = if denom > 1e-7 && mag[best_k] >= mag[best_k - 1] && mag[best_k] >= mag[best_k + 1]
    {
        (0.5 * (lc - la) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let f_ref = (best_k as f32 + delta) * df;
    let a_ref = (lb + 0.25 * (lc - la) * delta).exp().min(best_v * 1.25);
    (f_ref.max(20.0), a_ref)
}

/// Subtract one detected note's fundamental and capped smooth harmonic partials from a single band.
fn subtract_lobe(mag: &mut [f32], df: f32, f_hz: f32, sub_amp: f32, full_erase: bool) {
    let max_k = mag.len().saturating_sub(2);
    let kf = f_hz / df;
    if kf < 1.0 || kf >= max_k as f32 {
        return;
    }
    let center = kf.round() as isize;
    // Hann window mainlobe profile across +-2 bins
    for d in -2isize..=2isize {
        let ki = center + d;
        if ki < 1 || ki > max_k as isize {
            continue;
        }
        let dist = (ki as f32 - kf).abs();
        if dist >= 2.25 {
            continue;
        }
        let lobe = (0.5 * (1.0 + (PI * dist / 2.25).cos())).powf(0.85);
        let k = ki as usize;
        if full_erase {
            mag[k] = (mag[k] - sub_amp * lobe * 1.15).max(0.0);
        } else {
            mag[k] = (mag[k] - sub_amp * lobe).max(0.0);
        }
    }
}

fn clear_peak_near(mask: &mut [u8], df: f32, f_hz: f32) {
    let max_k = mask.len().saturating_sub(2);
    let kf = f_hz / df;
    if kf < 1.0 || kf >= max_k as f32 {
        return;
    }
    let center = kf.round() as isize;
    for d in -1isize..=1isize {
        let ki = center + d;
        if ki >= 1 && ki <= max_k as isize {
            mask[ki as usize] = 0;
        }
    }
}

/// Subtract fundamental + harmonic template from both bands while preserving genuine octave/fifth notes.
#[allow(clippy::too_many_arguments)]
fn subtract_harmonic_template(
    res_lo: &mut [f32],
    peak_lo: &mut [u8],
    df_lo: f32,
    res_hi: &mut [f32],
    peak_hi: &mut [u8],
    df_hi: f32,
    f0: f32,
    a1: f32,
    harm_ratio: f32,
    nyquist_cap: f32,
) {
    // Fundamental: full lobe removal and peak mask clearance
    let p1 = sample_dual_band_peak(res_lo, df_lo, res_hi, df_hi, f0).max(a1);
    subtract_lobe(res_lo, df_lo, f0, p1, true);
    subtract_lobe(res_hi, df_hi, f0, p1, true);
    clear_peak_near(peak_lo, df_lo, f0);
    clear_peak_near(peak_hi, df_hi, f0);

    // Upper harmonics h = 2..=8: cap subtraction by expected smooth overtone envelope
    // so simultaneous octave/fifth notes stand out cleanly in the residual.
    for h in 2..=NUM_HARMONICS {
        let fh = f0 * h as f32;
        if fh >= nyquist_cap {
            break;
        }
        let measured = sample_dual_band_peak(res_lo, df_lo, res_hi, df_hi, fh);
        if measured <= 1e-6 {
            continue;
        }
        let cap = if h == 2 {
            a1 * (0.28 + 0.40 * harm_ratio)
        } else {
            a1 * (0.95 / (h as f32).powf(0.65)) * (0.35 + 0.65 * harm_ratio)
        };
        let sub = measured.min(cap);
        if sub > 0.0 {
            subtract_lobe(res_lo, df_lo, fh, sub, false);
            subtract_lobe(res_hi, df_hi, fh, sub, false);
            // If this harmonic was fully accounted for by f0, clear its peak mask too
            if measured <= cap * 1.05 {
                clear_peak_near(peak_lo, df_lo, fh);
                clear_peak_near(peak_hi, df_hi, fh);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Apache-2.0 NeuralNote v1.1.0 reference post-processor (oracle-locked kernel)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod neuralnote_ref {
    //! Clean Rust port of NeuralNote v1.1.0 `Lib/Model/Notes.cpp` and
    //! `Lib/MidiPostProcessing/NoteOptions.cpp` (Apache License 2.0, Copyright Damien Ronssin /
    //! Tibor Vass, BasicPitch-derived) used for cross-language C++ oracle verification.

    use super::{
        ANNOTATIONS_BASE_FREQ, BASIC_PITCH_SAMPLE_RATE, CONTOURS_BINS_PER_SEMITONE, MAX_NOTE_IDX,
        MIDI_OFFSET, NUM_CONTOUR_BINS, NUM_NOTES, PitchBendMode, SCALE_MASKS, SnapMode,
    };

    const FFT_HOP: i32 = 256;

    #[derive(Clone, Debug, PartialEq)]
    pub struct NoteEvent {
        pub start_time: f64,
        pub end_time: f64,
        pub start_frame: i32,
        pub end_frame: i32,
        pub pitch: i32,
        pub amplitude: f64,
        pub bends: Vec<i32>,
    }

    #[derive(Clone, Copy)]
    pub struct ConvertParams {
        pub onset_threshold: f32,
        pub frame_threshold: f32,
        pub min_note_length_frames: i32,
        pub infer_onsets: bool,
        pub max_frequency: f32,
        pub min_frequency: f32,
        pub melodia_trick: bool,
        pub pitch_bend: PitchBendMode,
        pub energy_threshold: i32,
    }

    fn model_frame_to_time(frame: i32) -> f64 {
        (frame * FFT_HOP) as f64 / BASIC_PITCH_SAMPLE_RATE as f64
    }

    fn hz_to_midi(hz: f32) -> i32 {
        (12.0 * (hz / 440.0).log2() + 69.0).round() as i32
    }

    fn inferred_onsets(
        onsets_pg: &[Vec<f32>],
        notes_pg: &[Vec<f32>],
        num_diffs: usize,
    ) -> Vec<Vec<f32>> {
        let n_frames = notes_pg.len();
        let n_notes = notes_pg[0].len();
        let mut notes_diff = vec![vec![1.0f32; n_notes]; n_frames];
        let mut max_min_diff = 0.0f32;
        let mut max_onset = 0.0f32;

        for n in 0..num_diffs {
            let offset = n + 1;
            for i in 0..n_frames {
                for j in 0..n_notes {
                    let behind = if i >= offset {
                        notes_pg[i - offset][j]
                    } else {
                        0.0
                    };
                    let mut diff = notes_pg[i][j] - behind;
                    let slot = &mut notes_diff[i][j];
                    if diff < *slot {
                        if diff < 0.0 {
                            diff = 0.0;
                        }
                        *slot = if i >= num_diffs { diff } else { 0.0 };
                    }
                    if offset == num_diffs {
                        if onsets_pg[i][j] > max_onset {
                            max_onset = onsets_pg[i][j];
                        }
                        if *slot > max_min_diff {
                            max_min_diff = *slot;
                        }
                    }
                }
            }
        }

        for i in 0..n_frames {
            for j in 0..n_notes {
                let mut inf = max_onset * notes_diff[i][j] / max_min_diff;
                let orig = onsets_pg[i][j];
                if orig > inf {
                    inf = orig;
                }
                notes_diff[i][j] = inf;
            }
        }
        notes_diff
    }

    fn sort_events(events: &mut [NoteEvent]) {
        events.sort_by(|a, b| {
            a.start_frame
                .cmp(&b.start_frame)
                .then(a.end_frame.cmp(&b.end_frame))
        });
    }

    fn drop_overlapping_pitch_bends(events: &mut [NoteEvent]) {
        for i in 0..events.len().saturating_sub(1) {
            let end_i = events[i].end_frame;
            for j in (i + 1)..events.len() {
                if events[j].start_frame >= end_i {
                    break;
                }
                events[i].bends.clear();
                events[j].bends.clear();
            }
        }
    }

    fn add_pitch_bends(events: &mut [NoteEvent], contours_pg: &[Vec<f32>], num_bins_tol: i32) {
        for ev in events.iter_mut() {
            let oct = (440.0f32 / ANNOTATIONS_BASE_FREQ).log2().round() as i32;
            let note_idx = CONTOURS_BINS_PER_SEMITONE as i32 * (ev.pitch - 69 + 12 * oct);
            let note_start = (note_idx - num_bins_tol).max(0);
            let note_end = (NUM_CONTOUR_BINS as i32).min(note_idx + num_bins_tol + 1);
            let gauss_start = (num_bins_tol - note_idx).max(0) as f32;
            let pb_shift = num_bins_tol - (num_bins_tol - note_idx).max(0);

            for i in ev.start_frame..ev.end_frame {
                let mut bend = 0i32;
                let mut max_w = 0.0f32;
                for j in note_start..note_end {
                    let k = j - note_start;
                    let x = gauss_start + k as f32;
                    let n = x - num_bins_tol as f32;
                    let w =
                        (-(n * n) / (2.0 * 5.0 * 5.0)).exp() * contours_pg[i as usize][j as usize];
                    if w > max_w {
                        bend = k;
                        max_w = w;
                    }
                }
                ev.bends.push(bend - pb_shift);
            }
        }
    }

    pub fn convert(
        notes_pg: &[Vec<f32>],
        onsets_pg: &[Vec<f32>],
        contours_pg: &[Vec<f32>],
        params: ConvertParams,
    ) -> Vec<NoteEvent> {
        let mut events = Vec::new();
        let n_frames = notes_pg.len() as i32;
        if n_frames == 0 {
            return events;
        }
        let inf_buf;
        let onsets = if params.infer_onsets {
            inf_buf = inferred_onsets(onsets_pg, notes_pg, 2);
            &inf_buf[..]
        } else {
            onsets_pg
        };

        let mut remaining = notes_pg.to_vec();
        let frame_threshold = params.frame_threshold;
        let max_note_idx = if params.max_frequency < 0.0 {
            MAX_NOTE_IDX as i32
        } else {
            hz_to_midi(params.max_frequency) - MIDI_OFFSET as i32
        };
        let min_note_idx = if params.min_frequency < 0.0 {
            0
        } else {
            hz_to_midi(params.min_frequency) - MIDI_OFFSET as i32
        };
        let last_frame = n_frames - 1;

        for frame_idx in (0..last_frame).rev() {
            for note_idx in (min_note_idx..=max_note_idx).rev() {
                let f = frame_idx as usize;
                let n = note_idx as usize;
                let onset = onsets[f][n];
                let prev = if frame_idx <= 0 {
                    onset
                } else {
                    onsets[f - 1][n]
                };
                let next = if frame_idx >= last_frame {
                    onset
                } else {
                    onsets[f + 1][n]
                };
                if onset < params.onset_threshold || onset < prev || onset < next {
                    continue;
                }

                let mut i = frame_idx + 1;
                let mut k = 0;
                while i < last_frame && k < params.energy_threshold {
                    if remaining[i as usize][n] < frame_threshold {
                        k += 1;
                    } else {
                        k = 0;
                    }
                    i += 1;
                }
                i -= k;
                if i - frame_idx <= params.min_note_length_frames {
                    continue;
                }

                let mut amplitude = 0.0f64;
                for ff in frame_idx..i {
                    let fu = ff as usize;
                    amplitude += remaining[fu][n] as f64;
                    remaining[fu][n] = 0.0;
                    if n < MAX_NOTE_IDX {
                        remaining[fu][n + 1] = 0.0;
                    }
                    if n > 0 {
                        remaining[fu][n - 1] = 0.0;
                    }
                }
                amplitude /= (i - frame_idx) as f64;
                events.push(NoteEvent {
                    start_time: model_frame_to_time(frame_idx),
                    end_time: model_frame_to_time(i),
                    start_frame: frame_idx,
                    end_frame: i,
                    pitch: note_idx + MIDI_OFFSET as i32,
                    amplitude,
                    bends: Vec::new(),
                });
            }
        }

        if params.melodia_trick {
            let mut indices: Vec<(usize, usize)> = Vec::with_capacity(notes_pg.len() * NUM_NOTES);
            for f in 0..notes_pg.len() {
                for n in 0..NUM_NOTES {
                    indices.push((f, n));
                }
            }
            indices.sort_by(|&(fa, na), &(fb, nb)| remaining[fb][nb].total_cmp(&remaining[fa][na]));

            for (frame_idx_u, note_idx_u) in indices {
                let energy = remaining[frame_idx_u][note_idx_u];
                if energy == 0.0 {
                    continue;
                }
                if energy <= frame_threshold {
                    break;
                }
                remaining[frame_idx_u][note_idx_u] = 0.0;

                let inhibit = |pg: &mut [Vec<f32>], fi: usize, ni: usize, k: i32| -> i32 {
                    let nk = if pg[fi][ni] < frame_threshold {
                        k + 1
                    } else {
                        0
                    };
                    pg[fi][ni] = 0.0;
                    if ni < MAX_NOTE_IDX {
                        pg[fi][ni + 1] = 0.0;
                    }
                    if ni > 0 {
                        pg[fi][ni - 1] = 0.0;
                    }
                    nk
                };

                let frame_idx = frame_idx_u as i32;
                let mut i = frame_idx + 1;
                let mut k = 0;
                while i < last_frame && k < params.energy_threshold {
                    k = inhibit(&mut remaining, i as usize, note_idx_u, k);
                    i += 1;
                }
                let i_end = i - 1 - k;

                i = frame_idx - 1;
                k = 0;
                while i > 0 && k < params.energy_threshold {
                    k = inhibit(&mut remaining, i as usize, note_idx_u, k);
                    i -= 1;
                }
                let i_start = i + 1 + k;

                if i_end - i_start <= params.min_note_length_frames {
                    continue;
                }

                let mut amplitude = 0.0f64;
                for ff in i_start..i_end {
                    amplitude += notes_pg[ff as usize][note_idx_u] as f64;
                }
                amplitude /= (i_end - i_start) as f64;
                events.push(NoteEvent {
                    start_time: model_frame_to_time(i_start),
                    end_time: model_frame_to_time(i_end),
                    start_frame: i_start,
                    end_frame: i_end,
                    pitch: note_idx_u as i32 + MIDI_OFFSET as i32,
                    amplitude,
                    bends: Vec::new(),
                });
            }
        }

        sort_events(&mut events);
        if params.pitch_bend != PitchBendMode::None {
            add_pitch_bends(&mut events, contours_pg, 25);
            if params.pitch_bend == PitchBendMode::Single {
                drop_overlapping_pitch_bends(&mut events);
            }
        }
        events
    }

    pub fn note_options_process(
        events: &[NoteEvent],
        root_pc: i32,
        scale_type: usize,
        snap_mode: SnapMode,
        min_midi: i32,
        max_midi: i32,
    ) -> Vec<NoteEvent> {
        let mask = SCALE_MASKS[scale_type];
        let is_in_key = |midi: i32| -> bool {
            let note_idx = midi % 12;
            let rel = (note_idx - root_pc).rem_euclid(12);
            // Match upstream NoteOptions::_isInKey (unwrapped root+interval when root_pc == 0)
            (mask & (1u16 << rel)) != 0
        };
        let mut out = Vec::with_capacity(events.len());
        for ev in events {
            if ev.pitch < min_midi || ev.pitch > max_midi {
                continue;
            }
            if scale_type == 0 {
                out.push(ev.clone());
            } else if snap_mode == SnapMode::Remove {
                if is_in_key(ev.pitch) {
                    out.push(ev.clone());
                }
            } else {
                let mut copy = ev.clone();
                if !is_in_key(copy.pitch) {
                    let adjust_up = copy.bends.iter().sum::<i32>() >= 0;
                    copy.pitch = if adjust_up {
                        if copy.pitch < (MIDI_OFFSET + MAX_NOTE_IDX) as i32 - 1 {
                            copy.pitch + 1
                        } else {
                            copy.pitch - 1
                        }
                    } else if copy.pitch > MIDI_OFFSET as i32 {
                        copy.pitch - 1
                    } else {
                        copy.pitch + 1
                    };
                }
                out.push(copy);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Focused std-only unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn fnv_u64(mut h: u64, v: u64) -> u64 {
        for i in 0..8 {
            h ^= (v >> (i * 8)) & 0xFF;
            h = h.wrapping_mul(1_099_511_628_211);
        }
        h
    }

    fn hash_ref_events(mut h: u64, evs: &[neuralnote_ref::NoteEvent]) -> u64 {
        h = fnv_u64(h, evs.len() as u64);
        for e in evs {
            h = fnv_u64(h, e.start_frame as u64);
            h = fnv_u64(h, e.end_frame as u64);
            h = fnv_u64(h, e.pitch as u64);
            let amp_q = (e.amplitude * 1_000_000.0).round() as i64;
            h = fnv_u64(h, amp_q as u64);
            h = fnv_u64(h, e.bends.len() as u64);
            for &b in &e.bends {
                h = fnv_u64(h, (b as i64) as u64);
            }
        }
        h
    }

    fn midi_to_hz(note: f32) -> f32 {
        440.0 * ((note - 69.0) / 12.0).exp2()
    }

    fn synth_saw(phase: f32) -> f32 {
        // Bandlimited 8-harmonic sawtooth
        let mut s = 0.0f32;
        for h in 1..=8 {
            s += (phase * h as f32).sin() / h as f32;
        }
        s * 0.62
    }

    fn collect_midi(det: &mut Detector, out: &mut Vec<(usize, [u8; 3])>, frame: usize) {
        while let Some(m) = det.pop_midi() {
            out.push((frame, m));
        }
    }

    #[test]
    fn detector_is_send_and_handles_edge_inputs() {
        fn assert_send<T: Send>() {}
        assert_send::<Detector>();

        let mut det = Detector::new(f32::NAN);
        det.update([f32::NAN, f32::INFINITY, -1.0, 2.0]);
        for _ in 0..4096 {
            det.tick([f32::NAN, f32::NEG_INFINITY]);
        }
        let r = det.reading();
        assert!(r[0].is_finite() && r[1].is_finite() && r[0] == 0.0 && r[1] == 0.0);
        assert!(det.pop_midi().is_none());
    }

    #[test]
    fn neuralnote_apache2_notes_and_options_match_cpp_oracle() {
        const T: usize = 64;
        let mut notes = vec![vec![0.0f32; NUM_NOTES]; T];
        let mut onsets = vec![vec![0.0f32; NUM_NOTES]; T];
        let mut contours = vec![vec![0.0f32; NUM_CONTOUR_BINS]; T];

        for t in 4..20 {
            notes[t][48] = 0.85;
            notes[t][49] = 0.55;
            let cbin = 48 * 3
                + if t < 10 {
                    0
                } else if t < 15 {
                    2
                } else {
                    1
                };
            contours[t][cbin] = 0.9;
        }
        onsets[4][48] = 0.92;

        for t in 10..14 {
            notes[t][45] = 0.75;
        }
        onsets[10][45] = 0.80;

        for t in 24..44 {
            notes[t][39] = 0.80;
            contours[t][39 * 3 + 1] = 0.85;
        }
        onsets[24][39] = 0.88;

        for t in 28..46 {
            notes[t][43] = 0.72;
            contours[t][43 * 3 - 1] = 0.82;
        }
        onsets[28][43] = 0.84;

        for t in 32..48 {
            notes[t][46] = 0.68;
            contours[t][46 * 3] = 0.78;
        }
        onsets[32][46] = 0.79;

        for t in 30..52 {
            notes[t][53] = 0.70;
            contours[t][53 * 3 + 2] = 0.75;
        }

        let p1 = neuralnote_ref::ConvertParams {
            onset_threshold: 0.3,
            frame_threshold: 0.5,
            min_note_length_frames: 11,
            infer_onsets: true,
            max_frequency: -1.0,
            min_frequency: -1.0,
            melodia_trick: true,
            pitch_bend: PitchBendMode::Multi,
            energy_threshold: 11,
        };
        let ev_multi = neuralnote_ref::convert(&notes, &onsets, &contours, p1);

        let mut p2 = p1;
        p2.pitch_bend = PitchBendMode::Single;
        p2.infer_onsets = false;
        let ev_single = neuralnote_ref::convert(&notes, &onsets, &contours, p2);

        let mut h_notes = 14_695_981_039_346_656_037u64;
        h_notes = hash_ref_events(h_notes, &ev_multi);
        h_notes = hash_ref_events(h_notes, &ev_single);
        assert_eq!(
            h_notes, 0x390b_142e_cdf5_994f,
            "Notes.cpp oracle digest mismatch"
        );

        let mut h_opts = 14_695_981_039_346_656_037u64;
        for scale in 0..SCALE_MASKS.len() {
            for snap in [SnapMode::Adjust, SnapMode::Remove] {
                let out = neuralnote_ref::note_options_process(&ev_multi, 0, scale, snap, 36, 96);
                h_opts = hash_ref_events(h_opts, &out);
            }
        }
        assert_eq!(
            h_opts, 0x2be0_6e5e_5056_5cd9,
            "NoteOptions.cpp oracle digest mismatch"
        );
    }

    #[test]
    fn polyphonic_staggered_chord_overlap_velocity_and_release_across_rates() {
        for &rate in &[
            8_000.0f32, 22_050.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0, 384_000.0,
        ] {
            let mut det = Detector::new(rate);
            det.update([0.30, 0.45, 0.55, 0.5]); // 6 voices, balanced gate

            let total = (rate * 1.45) as usize;
            let mut events = Vec::new();

            // Staggered overlapping C4 (60), E4 (64), G4 (67) triad using harmonic tones,
            // followed by silence so every active note must release cleanly.
            let notes: [(u8, f32, f32, f32, f32); 3] = [
                (60, 0.05, 0.85, 0.42, -0.5), // C4 left-tilted, loud
                (64, 0.25, 0.95, 0.30, 0.5),  // E4 right-tilted, medium
                (67, 0.45, 1.05, 0.24, 0.0),  // G4 center, softer
            ];
            let mut phases = [0.0f32; 3];

            for n in 0..total {
                let t = n as f32 / rate;
                let mut frame = [0.0f32; 2];
                for (i, &(midi, t0, t1, amp, pan)) in notes.iter().enumerate() {
                    if t >= t0 && t < t1 {
                        let env = ((t - t0) / 0.01).min(1.0) * ((t1 - t) / 0.015).min(1.0);
                        let f = midi_to_hz(midi as f32);
                        phases[i] = (phases[i] + TAU * f / rate).rem_euclid(TAU);
                        let sig = synth_saw(phases[i]) * amp * env;
                        frame[0] += sig * (0.7 - 0.3 * pan);
                        frame[1] += sig * (0.7 + 0.3 * pan);
                    }
                }
                det.tick(frame);
                collect_midi(&mut det, &mut events, n);
            }

            let note_ons: Vec<(usize, u8, u8)> = events
                .iter()
                .filter(|(_, m)| (m[0] & 0xF0) == 0x90 && m[2] > 0)
                .map(|&(t, m)| (t, m[1], m[2]))
                .collect();
            let note_offs: Vec<(usize, u8)> = events
                .iter()
                .filter(|(_, m)| (m[0] & 0xF0) == 0x80)
                .map(|&(t, m)| (t, m[1]))
                .collect();

            let detected_keys: BTreeSet<u8> = note_ons.iter().map(|&(_, k, _)| k).collect();
            for expected in [60u8, 64, 67] {
                assert!(
                    detected_keys.contains(&expected),
                    "rate={rate}: missing note {expected}, got {detected_keys:?}"
                );
            }

            // Verify staggered start ordering (C4 < E4 < G4) and simultaneous overlap
            let t60 = note_ons.iter().find(|x| x.1 == 60).unwrap().0;
            let t64 = note_ons.iter().find(|x| x.1 == 64).unwrap().0;
            let t67 = note_ons.iter().find(|x| x.1 == 67).unwrap().0;
            let off60 = note_offs.iter().find(|x| x.1 == 60).unwrap().0;
            assert!(
                t60 < t64 && t64 < t67,
                "rate={rate}: expected staggered starts t60={t60} < t64={t64} < t67={t67}"
            );
            assert!(
                t67 < off60,
                "rate={rate}: expected polyphonic overlap (t67={t67} < off60={off60})"
            );

            // Verify balanced Note On / Note Off (zero stuck notes after silence)
            assert_eq!(
                note_ons.len(),
                note_offs.len(),
                "rate={rate}: unbalanced note on/off ({} vs {})",
                note_ons.len(),
                note_offs.len()
            );

            // Verify dynamic velocity ordering (C4 loud > G4 soft)
            let v60 = note_ons.iter().find(|x| x.1 == 60).unwrap().2;
            let v67 = note_ons.iter().find(|x| x.1 == 67).unwrap().2;
            assert!(
                v60 > v67,
                "rate={rate}: expected velocity v60={v60} > v67={v67}"
            );
        }
    }

    #[test]
    fn octave_dyad_and_antiphase_stereo_and_bass_detection() {
        let rate = 48_000.0f32;
        let mut det = Detector::new(rate);
        det.update([0.28, 0.45, 0.55, 0.5]);

        // Part 1: Anti-phase bass A1 (MIDI 33, 55 Hz) + C4 (60) + C5 (72) octave dyad
        let mut events = Vec::new();
        let mut p1 = 0.0f32;
        let mut p2 = 0.0f32;
        let mut p3 = 0.0f32;
        for n in 0..(rate * 0.9) as usize {
            let t = n as f32 / rate;
            let mut frame = [0.0f32; 2];
            if t < 0.65 {
                p1 = (p1 + TAU * 55.0 / rate).rem_euclid(TAU);
                p2 = (p2 + TAU * midi_to_hz(60.0) / rate).rem_euclid(TAU);
                p3 = (p3 + TAU * midi_to_hz(72.0) / rate).rem_euclid(TAU);
                let bass = (p1.sin() + 0.35 * (2.0 * p1).sin()) * 0.35;
                let c4 = p2.sin() * 0.35;
                let c5 = p3.sin() * 0.35;
                // Put bass strictly anti-phase (L = +bass, R = -bass)!
                frame[0] = bass + c4 + c5;
                frame[1] = -bass + c4 + c5;
            }
            det.tick(frame);
            collect_midi(&mut det, &mut events, n);
        }
        let keys: BTreeSet<u8> = events
            .iter()
            .filter(|(_, m)| (m[0] & 0xF0) == 0x90 && m[2] > 0)
            .map(|&(_, m)| m[1])
            .collect();
        assert!(
            keys.contains(&33),
            "missing anti-phase bass A1(33): {keys:?}"
        );
        assert!(
            keys.contains(&60),
            "missing C4(60) in octave dyad: {keys:?}"
        );
        assert!(
            keys.contains(&72),
            "missing C5(72) in octave dyad: {keys:?}"
        );
    }

    #[test]
    fn pitch_bend_single_vs_multi_and_expression() {
        let rate = 48_000.0f32;
        let mut det = Detector::new(rate);
        det.update([0.25, 0.45, 0.60, 0.5]);

        // Monophonic A4 (440 Hz) bending smoothly up by +1.5 semitones and swelling in amplitude
        let mut events = Vec::new();
        let mut phase = 0.0f32;
        let mut max_hz = 0.0f32;
        let mut max_conf = 0.0f32;
        for n in 0..(rate * 0.75) as usize {
            let t = n as f32 / rate;
            let frame = if t < 0.55 {
                let bend = if t < 0.15 {
                    0.0
                } else {
                    ((t - 0.15) / 0.35).min(1.0) * 1.5
                };
                let amp = 0.18 + 0.35 * ((t / 0.45).min(1.0));
                let f = midi_to_hz(69.0 + bend);
                phase = (phase + TAU * f / rate).rem_euclid(TAU);
                let s = phase.sin() * amp;
                [s, s]
            } else {
                [0.0, 0.0]
            };
            det.tick(frame);
            let r = det.reading();
            if r[0] > max_hz {
                max_hz = r[0];
            }
            if r[1] > max_conf {
                max_conf = r[1];
            }
            collect_midi(&mut det, &mut events, n);
        }

        let bends: Vec<u16> = events
            .iter()
            .filter(|(_, m)| (m[0] & 0xF0) == 0xE0)
            .map(|&(_, m)| (m[1] as u16) | ((m[2] as u16) << 7))
            .collect();
        let poly_expr: Vec<u8> = events
            .iter()
            .filter(|(_, m)| (m[0] & 0xF0) == 0xA0)
            .map(|&(_, m)| m[2])
            .collect();
        assert!(
            bends.iter().any(|&b| b > 9000),
            "expected upward pitch bend in SinglePitchBend mode, got {bends:?}"
        );
        assert!(
            !poly_expr.is_empty(),
            "expected polyphonic expression updates on swelling tone"
        );
        assert!(
            max_hz > 460.0 && max_conf > 0.7,
            "reading={max_hz} Hz, conf={max_conf}"
        );

        // Now test MultiPitchBend (MPE per-note channels) with 2 overlapping voices
        det.reset();
        det.midi([0xB0, 16, 2]); // MultiPitchBend
        let mut mpe_events = Vec::new();
        let mut p_a = 0.0f32;
        let mut p_b = 0.0f32;
        for n in 0..(rate * 0.65) as usize {
            let t = n as f32 / rate;
            let frame = if t < 0.45 {
                let bend_b = if t > 0.15 {
                    ((t - 0.15) / 0.25).min(1.0) * 1.2
                } else {
                    0.0
                };
                p_a = (p_a + TAU * midi_to_hz(60.0) / rate).rem_euclid(TAU);
                p_b = (p_b + TAU * midi_to_hz(67.0 + bend_b) / rate).rem_euclid(TAU);
                let s = 0.32 * p_a.sin() + 0.32 * p_b.sin();
                [s, s]
            } else {
                [0.0, 0.0]
            };
            det.tick(frame);
            collect_midi(&mut det, &mut mpe_events, n);
        }
        let mpe_channels: BTreeSet<u8> = mpe_events
            .iter()
            .filter(|(_, m)| (m[0] & 0xF0) == 0x90)
            .map(|&(_, m)| m[0] & 0x0F)
            .collect();
        assert!(
            mpe_channels.len() >= 2 && mpe_channels.iter().all(|&c| c >= 1),
            "expected distinct MPE member channels >= 1, got {mpe_channels:?}"
        );
    }

    #[test]
    fn clock_quantize_sustain_stop_and_all_four_macros() {
        let rate = 48_000.0f32;

        // 1. Sustain pedal holds note during silence; MIDI Stop (0xFC) forces clean release
        let mut det = Detector::new(rate);
        det.update([0.30, 0.36, 0.40, 0.5]);
        det.midi([0xB0, 64, 127]); // sustain down
        let mut evs = Vec::new();
        let mut ph = 0.0f32;
        for n in 0..(rate * 0.5) as usize {
            let s = if n < (rate * 0.20) as usize {
                ph = (ph + TAU * 440.0 / rate).rem_euclid(TAU);
                ph.sin() * 0.45
            } else {
                0.0
            };
            det.tick([s, s]);
            collect_midi(&mut det, &mut evs, n);
        }
        assert!(
            evs.iter().any(|(_, m)| (m[0] & 0xF0) == 0x90 && m[1] == 69),
            "expected A4 note on"
        );
        assert!(
            evs.iter().all(|(_, m)| (m[0] & 0xF0) != 0x80),
            "sustain pedal should prevent Note Off during silence: {evs:?}"
        );
        det.midi([0xFC, 0, 0]); // MIDI Stop forces immediate release
        collect_midi(&mut det, &mut evs, (rate * 0.5) as usize);
        assert!(
            evs.iter().any(|(_, m)| (m[0] & 0xF0) == 0x80 && m[1] == 69),
            "MIDI Stop must emit Note Off for held notes"
        );

        // 2. Clock quantization (CC24 = 4 -> quarter note = 24 ticks of 0xF8)
        det.reset();
        det.midi([0xFA, 0, 0]); // Start
        det.midi([0xB0, 24, 4]); // 1/4 note quantization
        let mut q_evs = Vec::new();
        let mut clock_on_tick = None;
        ph = 0.0;
        let ticks_per_sec = 48usize; // 120 BPM * 24 / 60
        let spc = (rate as usize) / ticks_per_sec;
        let mut clock_count = 0usize;
        for n in 0..(rate * 0.7) as usize {
            if n > 0 && n % spc == 0 {
                clock_count += 1;
                det.midi([0xF8, 0, 0]);
                while let Some(m) = det.pop_midi() {
                    if (m[0] & 0xF0) == 0x90 && clock_on_tick.is_none() {
                        clock_on_tick = Some(clock_count);
                    }
                    q_evs.push((n, m));
                }
            }
            ph = (ph + TAU * 440.0 / rate).rem_euclid(TAU);
            det.tick([ph.sin() * 0.45, ph.sin() * 0.45]);
            collect_midi(&mut det, &mut q_evs, n);
        }
        assert_eq!(
            clock_on_tick.map(|t| t % 24),
            Some(0),
            "quantized Note On must align to 1/4-note (24-clock) grid, got {clock_on_tick:?}"
        );

        // 3. All four macros produce distinct, deterministic output changes
        let run_chord = |knobs: [f32; 4]| -> Vec<(usize, [u8; 3])> {
            let mut d = Detector::new(rate);
            d.update(knobs);
            let mut out = Vec::new();
            let mut ps = [0.0f32; 3];
            let fs = [midi_to_hz(60.0), midi_to_hz(64.0), midi_to_hz(67.0)];
            for n in 0..(rate * 0.65) as usize {
                let frame = if n < (rate * 0.25) as usize {
                    let mut s = 0.0;
                    for i in 0..3 {
                        ps[i] = (ps[i] + TAU * fs[i] / rate).rem_euclid(TAU);
                        s += ps[i].sin() * [0.35, 0.22, 0.12][i];
                    }
                    [s, s]
                } else {
                    [0.0, 0.0]
                };
                d.tick(frame);
                collect_midi(&mut d, &mut out, n);
            }
            out
        };

        let base = run_chord([0.22, 0.45, 0.35, 0.50]);
        let high_thresh = run_chord([0.85, 0.45, 0.35, 0.50]);
        let mono_voices = run_chord([0.22, 0.00, 0.35, 0.50]);
        let long_gate = run_chord([0.22, 0.45, 0.95, 0.50]);
        let transposed = run_chord([0.22, 0.45, 0.35, 0.75]); // +6 semitones

        assert_ne!(base, high_thresh, "Threshold macro had no effect");
        assert_ne!(base, mono_voices, "Voices macro had no effect");
        assert_ne!(base, long_gate, "Gate macro had no effect");
        assert_ne!(base, transposed, "Transpose macro had no effect");

        // Verify reset determinism
        let mut d = Detector::new(rate);
        d.update([0.25, 0.45, 0.50, 0.50]);
        let mut pass1 = Vec::new();
        let mut pass2 = Vec::new();
        for pass in 0..2 {
            let mut p = 0.0f32;
            let dst = if pass == 0 { &mut pass1 } else { &mut pass2 };
            for n in 0..(rate * 0.35) as usize {
                p = (p + TAU * 440.0 / rate).rem_euclid(TAU);
                d.tick([p.sin() * 0.4, p.sin() * 0.4]);
                collect_midi(&mut d, dst, n);
            }
            if pass == 0 {
                d.reset();
            }
        }
        assert_eq!(
            pass1, pass2,
            "reset() must produce deterministic repeat output"
        );
    }
}
