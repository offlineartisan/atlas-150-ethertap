//! Buffer Uppercut DSP, MIT © 2026 piducancore, revision 2f23f37b.
//! Adapted for Atlas' sample clock, with prepared storage and a cached chain.
//! See evidence/parity/lab-notices.md for terms and lab.md for correspondence.
use crate::common::Patch;
use gedk::audio_controls::ControlModel;
mod pitch {
    use super::{PadConfig, clamp_macro, denormalize_linear};

    const MAX_GRAIN_SECONDS: f64 = 0.14;

    pub(crate) struct GrainPitch {
        delay_l: Vec<f64>,
        delay_r: Vec<f64>,
        write_pos: usize,
        valid_samples: usize,
        phase: f64,
        smoothed_semitones: f64,
        feedback: [f64; 2],
        texture_phase: f64,
        seed_phase: f64,
    }

    impl GrainPitch {
        pub(crate) fn new(slot: usize) -> Self {
            Self {
                delay_l: Vec::new(),
                delay_r: Vec::new(),
                write_pos: 0,
                valid_samples: 0,
                phase: 0.0,
                smoothed_semitones: 0.0,
                feedback: [0.0; 2],
                texture_phase: 0.0,
                seed_phase: (slot as f64 * 0.173).fract(),
            }
        }

        pub(crate) fn prepare(&mut self, sample_rate: f64) {
            let length = (sample_rate.max(1.0) * MAX_GRAIN_SECONDS).ceil() as usize + 4;
            self.delay_l.clear();
            self.delay_l.resize(length.max(8), 0.0);
            self.delay_r.clear();
            self.delay_r.resize(length.max(8), 0.0);
            self.reset();
        }

        pub(crate) fn reset(&mut self) {
            self.write_pos = 0;
            self.valid_samples = 0;
            self.phase = 0.0;
            self.smoothed_semitones = 0.0;
            self.feedback = [0.0; 2];
            self.texture_phase = self.seed_phase;
        }

        pub(crate) fn process(
            &mut self,
            input: [f64; 2],
            semitones: f64,
            config: &PadConfig,
            sample_rate: f64,
        ) -> [f64; 2] {
            let grain_seconds = denormalize_linear(config.macros[2], 0.012, 0.120);
            let grain_samples = (grain_seconds * sample_rate)
                .clamp(4.0, self.delay_l.len().saturating_sub(4) as f64);
            let texture = clamp_macro(config.macros[3]);
            let smooth_ms = denormalize_linear(config.macros[4], 2.0, 120.0);
            let smoothing = 1.0 - (-1.0 / (sample_rate * smooth_ms * 0.001)).exp();
            let target = if semitones.is_finite() {
                semitones.clamp(-24.0, 24.0)
            } else {
                0.0
            };
            self.smoothed_semitones += smoothing * (target - self.smoothed_semitones);
            let ratio = 2.0_f64.powf(self.smoothed_semitones / 12.0);
            self.phase = (self.phase + (1.0 - ratio) / grain_samples).rem_euclid(1.0);
            self.texture_phase = (self.texture_phase + 0.37 / sample_rate).fract();

            let feedback_gain = 0.72 * clamp_macro(config.macros[5]);
            self.delay_l[self.write_pos] = (input[0] + self.feedback[0] * feedback_gain).tanh();
            self.delay_r[self.write_pos] = (input[1] + self.feedback[1] * feedback_gain).tanh();
            self.valid_samples = (self.valid_samples + 1).min(self.delay_l.len());

            let mut shifted = [0.0; 2];
            for tap in 0..2 {
                let phase = (self.phase + tap as f64 * 0.5).fract();
                let weight = 1.0 - (2.0 * phase - 1.0).abs();
                let scatter = (std::f64::consts::TAU
                    * (self.texture_phase + tap as f64 * 0.41 + self.seed_phase))
                    .sin()
                    * texture
                    * grain_samples
                    * 0.12;
                let maximum_delay =
                    self.delay_l
                        .len()
                        .saturating_sub(3)
                        .min(self.valid_samples.saturating_sub(1)) as f64;
                let delay =
                    (2.0 + phase * grain_samples + scatter).clamp(1.0, maximum_delay.max(1.0));
                shifted[0] += weight * read_linear(&self.delay_l, self.write_pos, delay);
                shifted[1] += weight * read_linear(&self.delay_r, self.write_pos, delay);
            }
            self.write_pos = (self.write_pos + 1) % self.delay_l.len();

            if self.valid_samples < 3
                || (self.smoothed_semitones.abs() < 1.0e-5 && feedback_gain == 0.0)
            {
                shifted = input;
            }
            self.feedback = shifted.map(|sample| sample.clamp(-4.0, 4.0));
            let wet = clamp_macro(config.macros[6]);
            [
                finite(input[0] * (1.0 - wet) + shifted[0] * wet),
                finite(input[1] * (1.0 - wet) + shifted[1] * wet),
            ]
        }
    }

    fn read_linear(buffer: &[f64], write_pos: usize, delay: f64) -> f64 {
        let position = (write_pos as f64 - delay).rem_euclid(buffer.len() as f64);
        let first = position.floor() as usize;
        let second = (first + 1) % buffer.len();
        let fraction = position - first as f64;
        buffer[first] + (buffer[second] - buffer[first]) * fraction
    }

    fn finite(value: f64) -> f64 {
        if value.is_finite() { value } else { 0.0 }
    }
}
mod vinyl {
    //! Original record-wear effect. Storage is prepared at activation; resets only
    //! invalidate the short delay, so release and type changes do bounded work.

    use super::{NUM_MACROS, clamp_macro};
    use std::f64::consts::TAU;

    pub(crate) struct Vinyl {
        delay: Vec<[f64; 2]>,
        write: usize,
        valid: usize,
        phase: [f64; 3],
        tone: [f64; 2],
        surface: [f64; 2],
        dust: [f64; 2],
        rng: u32,
        seed: u32,
        current: [f64; NUM_MACROS],
        target: [f64; NUM_MACROS],
        initialized: bool,
        smoothing: f64,
        phase_step: [f64; 3],
        sample_rate: f64,
        dust_decay: f64,
        visual_dust: f64,
        visual_decay: f64,
        surface_coefficient: f64,
    }

    impl Vinyl {
        pub(crate) fn new(slot: usize) -> Self {
            let seed = 0xa341_316c_u32.wrapping_add((slot as u32).wrapping_mul(0x9e37_79b9));
            Self {
                delay: Vec::new(),
                write: 0,
                valid: 0,
                phase: [0.0; 3],
                tone: [0.0; 2],
                surface: [0.0; 2],
                dust: [0.0; 2],
                rng: seed,
                seed,
                current: [0.0; NUM_MACROS],
                target: [0.0; NUM_MACROS],
                initialized: false,
                smoothing: 1.0,
                phase_step: [0.0; 3],
                sample_rate: 44_100.0,
                dust_decay: 0.0,
                visual_dust: 0.0,
                visual_decay: 0.0,
                surface_coefficient: 1.0,
            }
        }

        pub(crate) fn prepare(&mut self, sample_rate: f64) {
            self.sample_rate = sample_rate;
            self.delay
                .resize((sample_rate * 0.014).ceil() as usize + 4, [0.0; 2]);
            self.smoothing = 1.0 - (-1.0 / (sample_rate * 0.020)).exp();
            self.phase_step = [0.55, 0.83, 8.7].map(|hz| TAU * hz / sample_rate);
            self.visual_decay = (-1.0 / (sample_rate * 0.080)).exp();
            self.dust_decay = (-1.0 / (sample_rate * 0.0007)).exp();
            self.surface_coefficient = 1.0 - (-TAU * 700.0 / sample_rate).exp();
            self.reset();
        }

        pub(crate) fn reset(&mut self) {
            self.write = 0;
            self.valid = 0;
            self.phase = [0.0; 3];
            self.tone = [0.0; 2];
            self.surface = [0.0; 2];
            self.dust = [0.0; 2];
            self.visual_dust = 0.0;
            self.rng = self.seed;
            self.initialized = false;
        }

        pub(crate) fn configure(&mut self, macros: [f64; NUM_MACROS]) {
            self.target = macros.map(clamp_macro);
            if !self.initialized {
                self.current = self.target;
                self.initialized = true;
            }
        }

        fn random(&mut self) -> f64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 17;
            self.rng ^= self.rng << 5;
            f64::from(self.rng) / 4_294_967_296.0
        }

        pub(crate) fn process(&mut self, dry: [f64; 2]) -> [f64; 2] {
            for (current, target) in self.current.iter_mut().zip(self.target) {
                *current += self.smoothing * (target - *current);
                if (target - *current).abs() < 1e-9 {
                    *current = target;
                }
            }
            let [wow, flutter, wear, drive, dust, noise, wet] = self.current;
            self.visual_dust *= self.visual_decay;
            if self.target[4] == 0.0 {
                self.visual_dust = 0.0;
            }
            // A shared read position preserves stereo timing. Unequal slow rates
            // avoid a single obvious periodic vibrato; the delay is always causal.
            let slow = 0.72 * self.phase[0].sin() + 0.28 * self.phase[1].sin();
            let fast = self.phase[2].sin();
            let delay = self.sample_rate
                * (0.006 * wow * wow * (1.0 + slow) + 0.00035 * flutter * flutter * (1.0 + fast));
            for (phase, step) in self.phase.iter_mut().zip(self.phase_step) {
                *phase = (*phase + step).rem_euclid(TAU);
            }
            self.delay[self.write] = dry.map(|sample| sample.clamp(-16.0, 16.0));
            self.valid = (self.valid + 1).min(self.delay.len());
            let delay = delay.min((self.valid - 1) as f64);
            let whole = delay.floor() as usize;
            let fraction = delay - whole as f64;
            let first = (self.write + self.delay.len() - whole) % self.delay.len();
            let second = (first + self.delay.len() - 1) % self.delay.len();
            let delayed: [f64; 2] = std::array::from_fn(|channel| {
                self.delay[first][channel] * (1.0 - fraction)
                    + self.delay[second][channel] * fraction
            });
            self.write = (self.write + 1) % self.delay.len();

            let cutoff = (20_000.0 * (0.09_f64).powf(wear)).min(self.sample_rate * 0.45);
            let tone_coefficient = 1.0 - (-TAU * cutoff / self.sample_rate).exp();
            let gain = 10.0_f64.powf(drive * 18.0 / 20.0);
            let compensation = gain.sqrt();
            let dust_probability = (30.0 * dust * dust / self.sample_rate).min(1.0);
            let mut output = dry;
            for channel in 0..2 {
                let sample = delayed[channel];
                let saturated = (sample * gain).tanh() / compensation;
                let driven = sample * (1.0 - drive) + saturated * drive;
                self.tone[channel] += tone_coefficient * (driven - self.tone[channel]);
                let worn = driven * (1.0 - wear) + self.tone[channel] * wear;
                let random = self.random() * 2.0 - 1.0;
                self.surface[channel] +=
                    self.surface_coefficient * (random - self.surface[channel]);
                let surface =
                    0.025 * noise * noise * (0.25 * random + 0.75 * self.surface[channel]);
                let impulse = if self.random() < dust_probability {
                    (self.random() * 2.0 - 1.0) * 0.25 * dust
                } else {
                    0.0
                };
                if self.target[4] > 0.0 {
                    self.visual_dust = self.visual_dust.max(impulse.abs() * 4.0);
                }
                // Bipolar, zero-DC pulse: sharp onset and a short opposing tail.
                let click = impulse - (1.0 - self.dust_decay) * self.dust[channel];
                self.dust[channel] = self.dust_decay * self.dust[channel] + impulse;
                let textured = worn
                    + if self.target[4] == 0.0 { 0.0 } else { click }
                    + if self.target[5] == 0.0 { 0.0 } else { surface };
                output[channel] = dry[channel] * (1.0 - wet) + textured * wet;
            }
            // Exact clean endpoints, including input outside the bounded wet path.
            if wet == 0.0 || self.current[..6].iter().all(|value| *value == 0.0) {
                dry
            } else {
                output
            }
        }
    }
}
pub const NUM_PADS: usize = 16;
pub const NUM_MACROS: usize = 7;
pub const MAX_ACTIVE_PROCESSORS: usize = 6;
const HISTORY_SECONDS: f64 = 8.0;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum EffectType {
    #[default]
    Off = 0,
    BeatRepeat = 1,
    Reverse = 2,
    TapeStop = 3,
    Gate = 4,
    Pitch = 5,
    Filter = 6,
    LoFi = 7,
    Vinyl = 8,
}

impl EffectType {
    #[must_use]
    pub const fn from_index(index: i32) -> Self {
        match index {
            1 => Self::BeatRepeat,
            2 => Self::Reverse,
            3 => Self::TapeStop,
            4 => Self::Gate,
            5 => Self::Pitch,
            6 => Self::Filter,
            7 => Self::LoFi,
            8 => Self::Vinyl,
            _ => Self::Off,
        }
    }

    #[must_use]
    pub const fn is_buffer(self) -> bool {
        matches!(self, Self::BeatRepeat | Self::Reverse | Self::TapeStop)
    }
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FilterMode {
    LowPass,
    #[default]
    BandPass,
    HighPass,
}

impl FilterMode {
    #[must_use]
    pub fn from_normalized(value: f64) -> Self {
        match (clamp_macro(value) * 2.0).round() as i32 {
            0 => Self::LowPass,
            1 => Self::BandPass,
            _ => Self::HighPass,
        }
    }

    #[must_use]
    pub const fn normalized(self) -> f64 {
        match self {
            Self::LowPass => 0.0,
            Self::BandPass => 0.5,
            Self::HighPass => 1.0,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PitchRole {
    Down,
    #[default]
    Trigger,
    Up,
}

impl PitchRole {
    #[must_use]
    pub fn from_normalized(value: f64) -> Self {
        match (clamp_macro(value) * 2.0).round() as i32 {
            0 => Self::Down,
            1 => Self::Trigger,
            _ => Self::Up,
        }
    }

    #[must_use]
    pub const fn normalized(self) -> f64 {
        match self {
            Self::Down => 0.0,
            Self::Trigger => 0.5,
            Self::Up => 1.0,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct PadConfig {
    pub effect_type: EffectType,
    pub macros: [f64; NUM_MACROS],
}

impl Default for PadConfig {
    fn default() -> Self {
        Self {
            effect_type: EffectType::Off,
            macros: [0.0; NUM_MACROS],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PerformanceState {
    pub pads: [PadConfig; NUM_PADS],
    pub held: [bool; NUM_PADS],
    pub active_pitch_shift: f64,
}

impl Default for PerformanceState {
    fn default() -> Self {
        Self {
            pads: [PadConfig::default(); NUM_PADS],
            held: [false; NUM_PADS],
            active_pitch_shift: 0.0,
        }
    }
}
#[must_use]
pub fn clamp_macro(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[must_use]
pub fn normalize_linear(value: f64, minimum: f64, maximum: f64) -> f64 {
    if maximum <= minimum {
        0.0
    } else {
        clamp_macro((value - minimum) / (maximum - minimum))
    }
}

#[must_use]
pub fn denormalize_linear(normalized: f64, minimum: f64, maximum: f64) -> f64 {
    minimum + clamp_macro(normalized) * (maximum - minimum)
}

#[must_use]
pub fn repeat_cell_normalized(index: i32) -> f64 {
    f64::from(index.clamp(0, 14)) / 14.0
}

fn repeat_cell_index(value: f64) -> usize {
    (clamp_macro(value) * 14.0).round() as usize
}

const REPEAT_CELLS: [(&str, f64); 15] = [
    ("1/64", 1.0 / 16.0),
    ("1/32", 1.0 / 8.0),
    ("1/24", 1.0 / 6.0),
    ("1/16", 1.0 / 4.0),
    ("1/12", 1.0 / 3.0),
    ("1/8", 1.0 / 2.0),
    ("1/6", 2.0 / 3.0),
    ("3/16", 3.0 / 4.0),
    ("1/5", 4.0 / 5.0),
    ("1/4", 1.0),
    ("1/3", 4.0 / 3.0),
    ("1/2", 2.0),
    ("1 BAR", 4.0),
    ("2 BAR", 8.0),
    ("4 BAR", 16.0),
];

#[must_use]
pub fn repeat_cell_beats(value: f64) -> f64 {
    REPEAT_CELLS[repeat_cell_index(value)].1
}

#[must_use]
pub fn grid_normalized(index: i32) -> f64 {
    clamp_macro(f64::from(index.clamp(0, 8)) / 8.0)
}

#[must_use]
pub fn grid_index(normalized: f64) -> usize {
    (clamp_macro(normalized) * 8.0).round().clamp(0.0, 8.0) as usize
}

#[must_use]
pub fn grid_beats(normalized: f64) -> f64 {
    const VALUES: [f64; 9] = [
        1.0 / 16.0,
        1.0 / 8.0,
        1.0 / 4.0,
        1.0 / 2.0,
        1.0,
        2.0,
        4.0,
        8.0,
        16.0,
    ];
    VALUES[grid_index(normalized)]
}

#[must_use]
pub fn lookback_normalized(index: i32) -> f64 {
    clamp_macro(f64::from(index.clamp(0, 9)) / 9.0)
}

#[must_use]
pub fn lookback_index(normalized: f64) -> usize {
    (clamp_macro(normalized) * 9.0).round().clamp(0.0, 9.0) as usize
}

#[must_use]
pub fn lookback_beats(normalized: f64, cell_beats: f64) -> f64 {
    const VALUES: [f64; 10] = [
        0.0,
        1.0 / 16.0,
        1.0 / 8.0,
        1.0 / 4.0,
        1.0 / 2.0,
        1.0,
        2.0,
        4.0,
        8.0,
        16.0,
    ];
    let index = lookback_index(normalized);
    if index == 0 {
        cell_beats
    } else {
        VALUES[index]
    }
}

#[must_use]
pub fn filter_frequency(normalized: f64) -> f64 {
    20.0 * (1000.0_f64).powf(clamp_macro(normalized))
}

#[must_use]
pub fn pitch_step(config: &PadConfig) -> f64 {
    denormalize_linear(config.macros[1], 1.0, 24.0).round()
}

#[must_use]
pub fn apply_pitch_action(current: f64, config: &PadConfig) -> f64 {
    let current = if current.is_finite() { current } else { 0.0 }.clamp(-24.0, 24.0);
    if config.effect_type != EffectType::Pitch {
        return current;
    }
    match PitchRole::from_normalized(config.macros[0]) {
        PitchRole::Down => (current - pitch_step(config)).clamp(-24.0, 24.0),
        PitchRole::Up => (current + pitch_step(config)).clamp(-24.0, 24.0),
        PitchRole::Trigger => current,
    }
}

#[must_use]
pub fn default_pad_config(effect_type: EffectType) -> PadConfig {
    let mut config = PadConfig {
        effect_type,
        ..PadConfig::default()
    };
    let grid_16 = grid_normalized(2);
    match effect_type {
        EffectType::BeatRepeat => {
            config.macros = [
                repeat_cell_normalized(3),
                lookback_normalized(0),
                1.0,
                1.0,
                0.5,
                0.0,
                0.0,
            ];
        }
        EffectType::Reverse => {
            config.macros = [grid_normalized(6), 1.0, 1.0, 0.5, 0.0, 0.0, 0.0];
        }
        EffectType::TapeStop => {
            config.macros = [
                grid_normalized(6),
                0.5,
                normalize_linear(1.0, 0.5, 2.0),
                1.0,
                1.0,
                0.0,
                1.0,
            ];
        }
        EffectType::Gate => {
            config.macros = [
                grid_16,
                normalize_linear(50.0, 5.0, 95.0),
                1.0,
                normalize_linear(1.0, 0.0, 20.0),
                normalize_linear(1.0, 0.0, 100.0),
                0.0,
                0.0,
            ];
        }
        EffectType::Pitch => return pitch_config(PitchRole::Trigger, 1.0),
        EffectType::Filter => return filter_config(FilterMode::BandPass, 1200.0),
        EffectType::LoFi => {
            config.macros = [
                normalize_linear(11025.0, 1000.0, 44100.0),
                normalize_linear(8.0, 2.0, 16.0),
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
        }
        EffectType::Vinyl => {
            config.macros = [0.2, 0.15, 0.3, 0.15, 0.08, 0.08, 1.0];
        }
        EffectType::Off => {}
    }
    config
}

#[must_use]
pub fn pitch_config(role: PitchRole, step: f64) -> PadConfig {
    PadConfig {
        effect_type: EffectType::Pitch,
        macros: [
            role.normalized(),
            normalize_linear(step.round().clamp(1.0, 24.0), 1.0, 24.0),
            normalize_linear(48.0, 12.0, 120.0),
            0.2,
            normalize_linear(18.0, 2.0, 120.0),
            0.0,
            1.0,
        ],
    }
}

#[must_use]
pub fn filter_config(mode: FilterMode, frequency: f64) -> PadConfig {
    PadConfig {
        effect_type: EffectType::Filter,
        macros: [
            mode.normalized(),
            normalize_linear(
                frequency.clamp(20.0, 20_000.0).ln(),
                20.0_f64.ln(),
                20_000.0_f64.ln(),
            ),
            0.35,
            0.2,
            0.0,
            0.0,
            1.0,
        ],
    }
}

#[must_use]
pub fn classic_state() -> PerformanceState {
    const TYPES: [EffectType; NUM_PADS] = [
        EffectType::BeatRepeat,
        EffectType::BeatRepeat,
        EffectType::BeatRepeat,
        EffectType::BeatRepeat,
        EffectType::BeatRepeat,
        EffectType::BeatRepeat,
        EffectType::Reverse,
        EffectType::TapeStop,
        EffectType::Gate,
        EffectType::Pitch,
        EffectType::Pitch,
        EffectType::Pitch,
        EffectType::Filter,
        EffectType::Filter,
        EffectType::Filter,
        EffectType::LoFi,
    ];
    let mut state = PerformanceState::default();
    for (pad, effect) in TYPES.into_iter().enumerate() {
        state.pads[pad] = default_pad_config(effect);
    }
    for (pad, grid) in [3, 5, 9, 1].into_iter().enumerate() {
        state.pads[pad].macros[0] = repeat_cell_normalized(grid);
    }
    state.pads[4].macros[0] = repeat_cell_normalized(3);
    state.pads[4].macros[1] = lookback_normalized(6);
    state.pads[5].macros[0] = repeat_cell_normalized(3);
    state.pads[5].macros[1] = lookback_normalized(7);
    state.pads[9] = pitch_config(PitchRole::Down, 1.0);
    state.pads[10] = pitch_config(PitchRole::Trigger, 1.0);
    state.pads[11] = pitch_config(PitchRole::Up, 1.0);
    state.pads[12] = filter_config(FilterMode::LowPass, 260.0);
    state.pads[13] = filter_config(FilterMode::BandPass, 1200.0);
    state.pads[14] = filter_config(FilterMode::HighPass, 3600.0);
    state
}

struct BufferState {
    valid: usize,
    history_l: Vec<f32>,
    history_r: Vec<f32>,
    write_pos: usize,
    repeat_active: bool,
    repeat_phase: f64,
    repeat_count: i32,
    capture_start: usize,
    lookback_samples: i32,
    slice_samples: i32,
    repeat_reverse: bool,
    play_rate: f64,
    stop_elapsed: i32,
    stop_total_samples: i32,
    stop_curve: f64,
    stop_start_rate: f64,
    stop_fade: f64,
    stop_amp: f64,
    rng: u32,
    seed: u32,
}

impl BufferState {
    fn new(slot: usize) -> Self {
        let seed = 0x1234_5678 ^ (slot as u32).wrapping_mul(0x9e37_79b9);
        Self {
            valid: 0,
            history_l: Vec::new(),
            history_r: Vec::new(),
            write_pos: 0,
            repeat_active: false,
            repeat_phase: 0.0,
            repeat_count: 0,
            capture_start: 0,
            lookback_samples: 1,
            slice_samples: 1,
            repeat_reverse: false,
            play_rate: 1.0,
            stop_elapsed: 0,
            stop_total_samples: 1,
            stop_curve: 1.0,
            stop_start_rate: 1.0,
            stop_fade: 1.0,
            stop_amp: 1.0,
            rng: seed,
            seed,
        }
    }

    fn prepare(&mut self, length: usize) {
        self.history_l.clear();
        self.history_l.resize(length, 0.0);
        self.history_r.clear();
        self.history_r.resize(length, 0.0);
        self.clear_history();
    }

    fn clear_history(&mut self) {
        self.valid = 0;
        self.write_pos = 0;
        self.reset_capture();
    }
    fn get(&self, index: usize, ch: usize) -> f64 {
        if index >= self.valid {
            0.
        } else if ch == 0 {
            self.history_l[index] as f64
        } else {
            self.history_r[index] as f64
        }
    }
    fn reset_capture(&mut self) {
        self.repeat_active = false;
        self.repeat_phase = 0.0;
        self.repeat_count = 0;
        self.capture_start = self.write_pos;
        self.lookback_samples = 1;
        self.slice_samples = 1;
        self.repeat_reverse = false;
        self.play_rate = 1.0;
        self.stop_elapsed = 0;
        self.stop_total_samples = 1;
        self.stop_curve = 1.0;
        self.stop_start_rate = 1.0;
        self.stop_fade = 1.0;
        self.stop_amp = 1.0;
        self.rng = self.seed;
    }

    fn wrap(&self, position: i64) -> usize {
        position.rem_euclid(self.history_l.len() as i64) as usize
    }

    fn record(&mut self, sample: [f64; 2]) {
        self.valid = (self.valid + 1).min(self.history_l.len());
        self.history_l[self.write_pos] = sample[0] as f32;
        self.history_r[self.write_pos] = sample[1] as f32;
    }

    fn advance(&mut self) {
        self.write_pos = self.wrap(self.write_pos as i64 + 1);
    }

    fn rand_01(&mut self) -> f64 {
        self.rng = self.rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from((self.rng >> 8) & 0x00ff_ffff) / 16_777_216.0
    }
}

struct SlotRuntime {
    configured_type: EffectType,
    configured_continuous: bool,
    held: bool,
    active: bool,
    suspended: bool,
    request_order: u64,
    admission_order: u64,
    processor_ready: bool,
    buffer: BufferState,
    vinyl: vinyl::Vinyl,
    pitch: pitch::GrainPitch,
    filter_a: [f64; 2],
    filter_b: [f64; 2],
    filter_envelope: f64,
    filter_phase: f64,
    filter_feedback: [f64; 2],
    lofi_held: [f64; 2],
    lofi_counter: i32,
    gate_phase: f64,
    gate_gain: f64,
}

impl SlotRuntime {
    fn new(slot: usize) -> Self {
        Self {
            configured_type: EffectType::Off,
            configured_continuous: false,
            held: false,
            active: false,
            suspended: false,
            request_order: 0,
            admission_order: 0,
            processor_ready: false,
            buffer: BufferState::new(slot),
            vinyl: vinyl::Vinyl::new(slot),
            pitch: pitch::GrainPitch::new(slot),
            filter_a: [0.0; 2],
            filter_b: [0.0; 2],
            filter_envelope: 0.0,
            filter_phase: 0.0,
            filter_feedback: [0.0; 2],
            lofi_held: [0.0; 2],
            lofi_counter: 0,
            gate_phase: 0.0,
            gate_gain: 1.0,
        }
    }

    fn reset_processor(&mut self) {
        self.buffer.reset_capture();
        self.vinyl.reset();
        self.pitch.reset();
        self.filter_a = [0.0; 2];
        self.filter_b = [0.0; 2];
        self.filter_envelope = 0.0;
        self.filter_phase = 0.0;
        self.filter_feedback = [0.0; 2];
        self.lofi_held = [0.0; 2];
        self.lofi_counter = 0;
        self.gate_phase = 0.0;
        self.gate_gain = 1.0;
        self.processor_ready = false;
    }
}

struct Engine {
    sample_rate: f64,
    slots: [SlotRuntime; NUM_PADS],
    request_counter: u64,
    admission_counter: u64,
    order: [usize; NUM_PADS],
}
impl Engine {
    fn new(rate: f64) -> Self {
        let size = ((rate * HISTORY_SECONDS).ceil() as usize)
            .max(16)
            .next_power_of_two();
        let slots = std::array::from_fn(|i| {
            let mut slot = SlotRuntime::new(i);
            slot.buffer.prepare(size);
            slot.pitch.prepare(rate);
            slot.vinyl.prepare(rate);
            slot
        });
        Self {
            sample_rate: rate,
            slots,
            request_counter: 0,
            admission_counter: 0,
            order: std::array::from_fn(|i| i),
        }
    }
    fn configure(&mut self, state: &PerformanceState, samples_per_beat: f64) {
        self.resolve_slots(state, samples_per_beat);
        for (slot, config) in self.slots.iter_mut().zip(state.pads) {
            if slot.active && config.effect_type == EffectType::Vinyl {
                slot.vinyl.configure(config.macros);
            }
        }
        self.order = self.chain_order();
    }
    fn tick(
        &mut self,
        input: [f32; 2],
        state: &PerformanceState,
        samples_per_beat: f64,
    ) -> [f32; 2] {
        let mut signal = input.map(f64::from);
        for slot_index in self.order {
            let config = &state.pads[slot_index];
            let slot = &mut self.slots[slot_index];
            if config.effect_type.is_buffer() {
                slot.buffer.record(signal);
            }
            if slot.active {
                signal = Self::process_slot(
                    slot,
                    signal,
                    config,
                    self.sample_rate,
                    samples_per_beat,
                    state.active_pitch_shift,
                );
            }
            if config.effect_type.is_buffer() {
                slot.buffer.advance();
            }
        }
        signal.map(|x| if x.is_finite() { x as f32 } else { 0. })
    }
    /// Held stages keep their original press position; unheld histories record
    /// the final chain output, ready for a new stage appended at the end.
    fn chain_order(&self) -> [usize; NUM_PADS] {
        let mut order = std::array::from_fn(|i| i);
        order.sort_unstable_by_key(|&i| {
            let request = self.slots[i].request_order;
            (request == 0, request, i)
        });
        order
    }

    fn resolve_slots(&mut self, state: &PerformanceState, samples_per_beat: f64) {
        let mut new_continuous_request = [false; NUM_PADS];

        for (slot_index, request) in new_continuous_request.iter_mut().enumerate() {
            let old_type = self.slots[slot_index].configured_type;
            let new_type = state.pads[slot_index].effect_type;
            let old_continuous = self.slots[slot_index].configured_continuous;
            let new_continuous = Self::is_continuous(&state.pads[slot_index]);
            if old_type == new_type && old_continuous == new_continuous {
                continue;
            }

            if !old_type.is_buffer() && new_type.is_buffer() {
                self.slots[slot_index].buffer.clear_history();
            } else {
                self.slots[slot_index].buffer.reset_capture();
            }
            self.slots[slot_index].vinyl.reset();
            self.slots[slot_index].pitch.reset();
            self.slots[slot_index].filter_a = [0.0; 2];
            self.slots[slot_index].filter_b = [0.0; 2];
            self.slots[slot_index].filter_envelope = 0.0;
            self.slots[slot_index].filter_phase = 0.0;
            self.slots[slot_index].filter_feedback = [0.0; 2];
            self.slots[slot_index].lofi_held = [0.0; 2];
            self.slots[slot_index].lofi_counter = 0;
            self.slots[slot_index].gate_phase = 0.0;
            self.slots[slot_index].gate_gain = 1.0;
            self.slots[slot_index].processor_ready = false;
            self.slots[slot_index].configured_type = new_type;
            self.slots[slot_index].configured_continuous = new_continuous;

            if old_continuous && !new_continuous {
                self.remove_from_admission(slot_index);
            } else if !old_continuous && new_continuous && state.held[slot_index] {
                *request = true;
            } else if old_continuous && new_continuous && self.slots[slot_index].active {
                self.start_processor(slot_index, &state.pads[slot_index], samples_per_beat);
            }
        }

        for slot_index in 0..NUM_PADS {
            if self.slots[slot_index].held && !state.held[slot_index] {
                self.remove_from_admission(slot_index);
                self.slots[slot_index].reset_processor();
            }
        }

        self.restore_suspended(state, samples_per_beat);

        for (slot_index, new_request) in new_continuous_request.into_iter().enumerate() {
            let rising = state.held[slot_index] && !self.slots[slot_index].held;
            if (rising || new_request) && Self::is_continuous(&state.pads[slot_index]) {
                self.admit_new_request(slot_index, &state.pads[slot_index], samples_per_beat);
            }
            self.slots[slot_index].held = state.held[slot_index];
        }
    }

    fn admit_new_request(&mut self, slot_index: usize, config: &PadConfig, samples_per_beat: f64) {
        self.remove_from_admission(slot_index);
        self.slots[slot_index].reset_processor();
        self.request_counter = self.request_counter.wrapping_add(1);
        self.slots[slot_index].request_order = self.request_counter;
        if self.active_count() >= MAX_ACTIVE_PROCESSORS
            && let Some(oldest) = self.oldest_active_slot()
        {
            self.slots[oldest].active = false;
            self.slots[oldest].suspended = true;
            self.slots[oldest].admission_order = 0;
        }
        self.activate_slot(slot_index, config, samples_per_beat);
    }

    fn restore_suspended(&mut self, state: &PerformanceState, samples_per_beat: f64) {
        while self.active_count() < MAX_ACTIVE_PROCESSORS {
            let mut candidate = None;
            let mut newest_request = 0;
            for slot_index in 0..NUM_PADS {
                let slot = &self.slots[slot_index];
                if slot.suspended
                    && state.held[slot_index]
                    && Self::is_continuous(&state.pads[slot_index])
                    && slot.request_order >= newest_request
                {
                    candidate = Some(slot_index);
                    newest_request = slot.request_order;
                }
            }
            let Some(slot_index) = candidate else {
                break;
            };
            self.activate_slot(slot_index, &state.pads[slot_index], samples_per_beat);
        }
    }

    fn activate_slot(&mut self, slot_index: usize, config: &PadConfig, samples_per_beat: f64) {
        self.admission_counter = self.admission_counter.wrapping_add(1);
        let slot = &mut self.slots[slot_index];
        slot.active = true;
        slot.suspended = false;
        slot.admission_order = self.admission_counter;
        if !slot.processor_ready {
            self.start_processor(slot_index, config, samples_per_beat);
        }
    }

    fn start_processor(&mut self, slot_index: usize, config: &PadConfig, samples_per_beat: f64) {
        let slot = &mut self.slots[slot_index];
        match config.effect_type {
            EffectType::BeatRepeat | EffectType::Reverse | EffectType::TapeStop => {
                Self::start_buffer_effect(&mut slot.buffer, config, samples_per_beat);
            }
            EffectType::Gate => {
                let period = (grid_beats(config.macros[0]) * samples_per_beat).max(2.0);
                slot.gate_phase = clamp_macro(config.macros[5]) * period;
            }
            _ => {}
        }
        slot.processor_ready = true;
    }

    fn remove_from_admission(&mut self, slot_index: usize) {
        let slot = &mut self.slots[slot_index];
        slot.active = false;
        slot.suspended = false;
        slot.request_order = 0;
        slot.admission_order = 0;
    }

    fn active_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.active).count()
    }

    fn oldest_active_slot(&self) -> Option<usize> {
        let mut oldest = None;
        let mut oldest_order = u64::MAX;
        for (slot_index, slot) in self.slots.iter().enumerate() {
            if slot.active && slot.admission_order < oldest_order {
                oldest = Some(slot_index);
                oldest_order = slot.admission_order;
            }
        }
        oldest
    }

    fn is_continuous(config: &PadConfig) -> bool {
        match config.effect_type {
            EffectType::Off => false,
            EffectType::Pitch => PitchRole::from_normalized(config.macros[0]) == PitchRole::Trigger,
            _ => true,
        }
    }

    fn process_slot(
        slot: &mut SlotRuntime,
        stage_input: [f64; 2],
        config: &PadConfig,
        sample_rate: f64,
        samples_per_beat: f64,
        active_pitch_shift: f64,
    ) -> [f64; 2] {
        match config.effect_type {
            EffectType::BeatRepeat | EffectType::Reverse | EffectType::TapeStop => {
                Self::process_buffer_sample(&mut slot.buffer, stage_input, config)
            }
            EffectType::Gate => {
                Self::apply_gate(slot, stage_input, config, sample_rate, samples_per_beat)
            }
            EffectType::Pitch => {
                slot.pitch
                    .process(stage_input, active_pitch_shift, config, sample_rate)
            }
            EffectType::Filter => Self::apply_filter(slot, stage_input, config, sample_rate),
            EffectType::LoFi => Self::apply_lofi(slot, stage_input, config, sample_rate),
            EffectType::Vinyl => slot.vinyl.process(stage_input),
            _ => stage_input,
        }
    }
    fn common_wet(config: &PadConfig) -> f64 {
        match config.effect_type {
            EffectType::BeatRepeat => clamp_macro(config.macros[2]),
            EffectType::TapeStop => clamp_macro(config.macros[3]),
            _ => clamp_macro(config.macros[1]),
        }
    }

    fn common_insert(config: &PadConfig) -> bool {
        match config.effect_type {
            EffectType::BeatRepeat => config.macros[3] >= 0.5,
            EffectType::TapeStop => config.macros[4] >= 0.5,
            _ => config.macros[2] >= 0.5,
        }
    }

    fn common_pitch(config: &PadConfig) -> f64 {
        match config.effect_type {
            EffectType::BeatRepeat => denormalize_linear(config.macros[4], -24.0, 24.0),
            EffectType::TapeStop => 0.0,
            _ => denormalize_linear(config.macros[3], -24.0, 24.0),
        }
    }

    fn common_decay(config: &PadConfig) -> f64 {
        match config.effect_type {
            EffectType::BeatRepeat => denormalize_linear(config.macros[5], 0.0, 12.0),
            EffectType::TapeStop => 0.0,
            _ => denormalize_linear(config.macros[4], 0.0, 12.0),
        }
    }

    fn common_offset(config: &PadConfig) -> f64 {
        match config.effect_type {
            EffectType::TapeStop | EffectType::Reverse => clamp_macro(config.macros[5]),
            _ => 0.0,
        }
    }

    fn common_jitter(config: &PadConfig) -> f64 {
        if config.effect_type == EffectType::TapeStop {
            0.0
        } else {
            clamp_macro(config.macros[6])
        }
    }

    fn start_buffer_effect(buffer: &mut BufferState, config: &PadConfig, samples_per_beat: f64) {
        let slice_beats = if config.effect_type == EffectType::BeatRepeat {
            repeat_cell_beats(config.macros[0])
        } else {
            grid_beats(config.macros[0])
        };
        let jitter = Self::common_jitter(config);
        let jitter_scale = 1.0 + (buffer.rand_01() * 2.0 - 1.0) * jitter * 0.25;
        let maximum_slice = buffer.history_l.len().saturating_sub(2).max(8);
        buffer.slice_samples = (slice_beats * samples_per_beat * jitter_scale)
            .round()
            .clamp(8.0, maximum_slice as f64) as i32;
        buffer.repeat_active = true;
        buffer.repeat_phase = 0.0;
        buffer.repeat_count = 0;
        buffer.repeat_reverse = config.effect_type == EffectType::Reverse;

        let mut lookback = buffer.slice_samples
            + (Self::common_offset(config) * f64::from(buffer.slice_samples)) as i32;
        if config.effect_type == EffectType::BeatRepeat {
            let configured = if lookback_index(config.macros[1]) == 0 {
                buffer.slice_samples
            } else {
                (lookback_beats(config.macros[1], slice_beats) * samples_per_beat).round() as i32
            };
            lookback = buffer.slice_samples.max(configured);
        } else if config.effect_type == EffectType::TapeStop {
            lookback = (samples_per_beat / 16.0).max(1.0) as i32
                + (Self::common_offset(config) * f64::from(buffer.slice_samples)) as i32;
        }
        let jitter_offset =
            ((buffer.rand_01() * 2.0 - 1.0) * jitter * f64::from(buffer.slice_samples)) as i32;
        buffer.lookback_samples = lookback.clamp(1, maximum_slice as i32);
        buffer.capture_start = buffer.wrap(
            buffer.write_pos as i64 - i64::from(buffer.lookback_samples) - i64::from(jitter_offset),
        );

        if config.effect_type == EffectType::TapeStop {
            buffer.stop_elapsed = 0;
            buffer.stop_total_samples = buffer.slice_samples.max(1);
            buffer.stop_curve = denormalize_linear(config.macros[1], 0.25, 4.0);
            buffer.stop_start_rate = denormalize_linear(config.macros[2], 0.5, 2.0);
            buffer.stop_fade = clamp_macro(config.macros[6]);
            buffer.play_rate = buffer.stop_start_rate;
            buffer.stop_amp = 1.0;
        }
    }

    fn process_buffer_sample(
        buffer: &mut BufferState,
        dry: [f64; 2],
        config: &PadConfig,
    ) -> [f64; 2] {
        let max_phase = f64::from((buffer.slice_samples - 1).max(0));
        let phase = buffer.repeat_phase.clamp(0.0, max_phase);
        let read_phase = if buffer.repeat_reverse {
            max_phase - phase
        } else {
            phase
        };
        let read_a = buffer.wrap(buffer.capture_start as i64 + read_phase as i64);
        let read_b = buffer.wrap(read_a as i64 + 1);
        let fraction = read_phase - read_phase.floor();
        let mut repeat = [
            buffer.get(read_a, 0) * (1.0 - fraction) + buffer.get(read_b, 0) * fraction,
            buffer.get(read_a, 1) * (1.0 - fraction) + buffer.get(read_b, 1) * fraction,
        ];
        let mut amplitude =
            10.0_f64.powf(-Self::common_decay(config) * f64::from(buffer.repeat_count) / 20.0);
        if config.effect_type == EffectType::TapeStop {
            let progress = (f64::from(buffer.stop_elapsed) / f64::from(buffer.stop_total_samples))
                .clamp(0.0, 1.0);
            buffer.play_rate =
                buffer.stop_start_rate * (1.0 - progress).max(0.0).powf(buffer.stop_curve);
            amplitude = 1.0 - buffer.stop_fade * progress;
            buffer.stop_amp = amplitude;
            buffer.stop_elapsed = buffer.stop_elapsed.saturating_add(1);
        } else {
            let pitch = Self::common_pitch(config).clamp(-24.0, 24.0);
            buffer.play_rate = 2.0_f64.powf(pitch / 12.0);
        }
        repeat[0] *= amplitude;
        repeat[1] *= amplitude;
        let wet = Self::common_wet(config);
        let mut output = dry;
        for channel in 0..2 {
            output[channel] = if Self::common_insert(config) {
                dry[channel] * (1.0 - wet) + repeat[channel] * wet
            } else {
                dry[channel] + repeat[channel] * wet
            };
        }
        buffer.repeat_phase += buffer.play_rate;
        while buffer.repeat_phase >= f64::from(buffer.slice_samples) && buffer.slice_samples > 0 {
            buffer.repeat_phase -= f64::from(buffer.slice_samples);
            buffer.repeat_count = buffer.repeat_count.saturating_add(1);
        }
        output
    }

    fn apply_filter(
        slot: &mut SlotRuntime,
        dry: [f64; 2],
        config: &PadConfig,
        sample_rate: f64,
    ) -> [f64; 2] {
        let input_level = dry[0].abs().max(dry[1].abs()).min(4.0);
        let env_coefficient = 1.0
            - (-1.0
                / (sample_rate
                    * if input_level > slot.filter_envelope {
                        0.003
                    } else {
                        0.080
                    }))
            .exp();
        slot.filter_envelope += env_coefficient * (input_level - slot.filter_envelope);

        let mode = FilterMode::from_normalized(config.macros[0]);
        let base = filter_frequency(config.macros[1]);
        let resonance = config.macros[2];
        let drive = config.macros[3];
        let envelope = config.macros[4];
        let motion = config.macros[5];
        let wet = config.macros[6];
        let lfo = slot.filter_phase.sin();
        slot.filter_phase = (slot.filter_phase
            + std::f64::consts::TAU * (0.08 + 7.92 * motion * motion) / sample_rate)
            .rem_euclid(std::f64::consts::TAU);
        let octave_shift = envelope * slot.filter_envelope * 5.0 + motion * lfo * 2.0;
        let maximum_cutoff = (sample_rate * 0.45).max(0.001);
        let cutoff = (base * 2.0_f64.powf(octave_shift)).clamp(0.001, maximum_cutoff);
        let g = (std::f64::consts::PI * cutoff / sample_rate)
            .tan()
            .min(12.0);
        let q = 0.5 + 19.5 * clamp_macro(resonance).powi(2);
        let k = 1.0 / q;
        let gain = 10.0_f64.powf(denormalize_linear(drive, 0.0, 30.0) / 20.0);
        let feedback_gain = 0.18 * clamp_macro(resonance);
        let wet = clamp_macro(wet);
        let mut output = dry;
        for channel in 0..2 {
            let driven =
                ((dry[channel] + slot.filter_feedback[channel] * feedback_gain) * gain).tanh();
            let denominator = 1.0 + g * (g + k);
            let v1 = (slot.filter_a[channel] + g * (driven - slot.filter_b[channel])) / denominator;
            let v2 = slot.filter_b[channel] + g * v1;
            slot.filter_a[channel] = 2.0 * v1 - slot.filter_a[channel];
            slot.filter_b[channel] = 2.0 * v2 - slot.filter_b[channel];
            let low = v2;
            let band = v1;
            let high = driven - k * v1 - v2;
            let filtered = match mode {
                FilterMode::LowPass => low,
                FilterMode::BandPass => band,
                FilterMode::HighPass => high,
            };
            let saturated = filtered.tanh();
            slot.filter_feedback[channel] = saturated;
            output[channel] = dry[channel] * (1.0 - wet) + saturated * wet;
            if !slot.filter_a[channel].is_finite() || !slot.filter_b[channel].is_finite() {
                slot.filter_a[channel] = 0.0;
                slot.filter_b[channel] = 0.0;
                slot.filter_feedback[channel] = 0.0;
                output[channel] = dry[channel] * (1.0 - wet);
            }
        }
        output
    }

    fn quantize(sample: f64, bits: i32) -> f64 {
        let safe_bits = bits.clamp(2, 16);
        let steps = f64::from((1_u32 << (safe_bits - 1)) - 1);
        (sample.clamp(-1.0, 1.0) * steps).round() / steps
    }

    fn apply_lofi(
        slot: &mut SlotRuntime,
        dry: [f64; 2],
        config: &PadConfig,
        sample_rate: f64,
    ) -> [f64; 2] {
        let target_rate = denormalize_linear(config.macros[0], 1000.0, 44100.0);
        let bits = denormalize_linear(config.macros[1], 2.0, 16.0).round() as i32;
        let wet = clamp_macro(config.macros[2]);
        let hold_samples = (sample_rate / target_rate).round().max(1.0) as i32;
        if slot.lofi_counter <= 0 {
            slot.lofi_held = [Self::quantize(dry[0], bits), Self::quantize(dry[1], bits)];
            slot.lofi_counter = hold_samples;
        }
        let mut output = dry;
        for channel in 0..2 {
            output[channel] = dry[channel] * (1.0 - wet) + slot.lofi_held[channel] * wet;
        }
        slot.lofi_counter -= 1;
        output
    }

    fn apply_gate(
        slot: &mut SlotRuntime,
        sample: [f64; 2],
        config: &PadConfig,
        sample_rate: f64,
        samples_per_beat: f64,
    ) -> [f64; 2] {
        let period = (grid_beats(config.macros[0]) * samples_per_beat).max(2.0);
        let duty = denormalize_linear(config.macros[1], 5.0, 95.0) * 0.01;
        let depth = clamp_macro(config.macros[2]);
        let attack_ms = denormalize_linear(config.macros[3], 0.0, 20.0);
        let release_ms = denormalize_linear(config.macros[4], 0.0, 100.0);
        let target = if slot.gate_phase < period * duty {
            1.0
        } else {
            1.0 - depth
        };
        slot.gate_phase += 1.0;
        if slot.gate_phase >= period {
            slot.gate_phase %= period;
        }
        let time_ms = if target > slot.gate_gain {
            attack_ms
        } else {
            release_ms
        };
        let slew = if time_ms <= 0.0 {
            1.0
        } else {
            1.0 / (sample_rate * time_ms * 0.001).max(1.0)
        };
        if slot.gate_gain < target {
            slot.gate_gain = (slot.gate_gain + slew).min(target);
        } else if slot.gate_gain > target {
            slot.gate_gain = (slot.gate_gain - slew).max(target);
        }
        [sample[0] * slot.gate_gain, sample[1] * slot.gate_gain]
    }
}

#[must_use]
pub const fn pad_for_note(note: u8) -> Option<usize> {
    match note {
        60..=75 => Some((note - 60) as usize),
        57..=59 => Some((note - 48) as usize),
        81..=83 => Some((note - 72) as usize),
        _ => None,
    }
}

/// The panel sequence and MIDI holds share one processor graph. Presses from
/// different channels are reference-counted by independent note bits.
pub(crate) struct Uppercut {
    engine: Engine,
    params: PerformanceState,
    active: PerformanceState,
    fingers: [u128; 16],
    buttons: u16,
    grid: bool,
    selected: usize,
    step: usize,
    dirty: bool,
    samples_per_beat: f64,
}
impl Uppercut {
    pub(crate) fn new(rate: f32) -> Self {
        Self {
            engine: Engine::new(rate as f64),
            params: classic_state(),
            active: classic_state(),
            fingers: [0; 16],
            buttons: 0,
            grid: true,
            selected: 0,
            step: usize::MAX,
            dirty: true,
            samples_per_beat: rate as f64 * 0.5,
        }
    }
    pub(crate) fn update(&mut self, bpm: f32) {
        self.samples_per_beat = self.engine.sample_rate * 60. / bpm as f64;
        self.dirty = true;
    }
    pub(crate) fn release(&mut self) {
        self.fingers.fill(0);
        self.buttons = 0;
        self.params.active_pitch_shift = 0.;
        self.dirty = true;
    }
    fn holds(&self) -> u16 {
        let mask = self.fingers.iter().fold(0u128, |a, b| a | b);
        let main = (mask >> 60) as u16;
        let aliases = (((mask >> 57) | (mask >> 81)) as u16 & 7) << 9;
        main | aliases | self.buttons
    }
    pub(crate) fn midi(&mut self, [status, k, v]: [u8; 3]) -> bool {
        let ch = (status & 15) as usize;
        let old = self.holds();
        match status & 0xf0 {
            0x80 | 0x90 => {
                let Some(i) = pad_for_note(k) else {
                    return false;
                };
                if status & 0xf0 == 0x90 && v > 0 {
                    self.fingers[ch] |= 1u128 << k;
                    self.selected = i;
                } else {
                    self.fingers[ch] &= !(1u128 << k);
                }
            }
            0xb0 => match k {
                16 => self.selected = v.min(15) as usize,
                17 => {
                    self.params.pads[self.selected] =
                        default_pad_config(EffectType::from_index(v as i32))
                }
                18..=24 => {
                    self.params.pads[self.selected].macros[(k - 18) as usize] = v as f64 / 127.
                }
                25 => {
                    if v >= 64 {
                        self.buttons |= 1 << self.selected;
                    } else {
                        self.buttons &= !(1 << self.selected);
                    }
                }
                26 => self.grid = v >= 64,
                27 if v >= 64 => {
                    self.params = classic_state();
                    self.release();
                }
                _ => return false,
            },
            _ => return false,
        }
        let held = self.holds();
        let pitch_on = self.params.pads.iter().enumerate().any(|(i, pad)| {
            held & (1 << i) != 0
                && pad.effect_type == EffectType::Pitch
                && PitchRole::from_normalized(pad.macros[0]) == PitchRole::Trigger
        });
        if !pitch_on {
            self.params.active_pitch_shift = 0.;
        } else if held & !old != 0 {
            self.params.active_pitch_shift = apply_pitch_action(
                self.params.active_pitch_shift,
                &self.params.pads[self.selected],
            );
        }
        self.dirty = true;
        true
    }
    pub(crate) fn tick(
        &mut self,
        x: [f32; 2],
        p: &Patch,
        pos: usize,
        bar: usize,
        running: bool,
    ) -> [f32; 2] {
        let ControlModel::FxSequence(m) = &p.model else {
            return x;
        };
        let step = if self.grid && running {
            (pos * [4, 8, 12, 16, 24, 32][m.grid_index] / bar) % m.length
        } else {
            usize::MAX
        };
        if self.dirty || step != self.step {
            self.active = self.params;
            let mask = self.holds();
            for i in 0..NUM_PADS {
                self.active.held[i] = mask & (1 << i) != 0;
            }
            if step != usize::MAX {
                for (j, i) in [0, 6, 7, 15].into_iter().enumerate() {
                    let mix = if self.active.held[i] {
                        1.
                    } else {
                        m.effective_mix_at(j, step)
                    };
                    self.active.held[i] = mix > 0.;
                    let pad = &mut self.active.pads[i];
                    let wet = match pad.effect_type {
                        EffectType::BeatRepeat | EffectType::LoFi | EffectType::Gate => 2,
                        EffectType::TapeStop => 3,
                        EffectType::Reverse => 1,
                        EffectType::Pitch | EffectType::Filter | EffectType::Vinyl => 6,
                        EffectType::Off => continue,
                    };
                    pad.macros[wet] *= f64::from(mix * p.knobs[j]);
                }
            }
            self.engine.configure(&self.active, self.samples_per_beat);
            self.dirty = false;
            self.step = step;
        }
        self.engine.tick(x, &self.active, self.samples_per_beat)
    }
}

#[test]
fn uppercut_matches_280_stereo_blocks() {
    let mut h = 0xcbf29ce484222325u64;
    let mut state = classic_state();
    let mut engine = Engine::new(16000.);
    let mut l = [0f64; 128];
    let mut r = l;
    let mut a = l;
    let mut b = l;
    for block in 0..280 {
        match block {
            64..=79 => state.held[block - 64] = true,
            80 => state.active_pitch_shift = 5.,
            100..=115 => state.held[block - 100] = false,
            134..=149 => {
                let i = block - 134;
                state.pads[i] = default_pad_config(EffectType::from_index(1 + (i % 8) as i32));
                state.held[i] = true;
            }
            166..=181 => state.held[181 - block] = false,
            199..=214 => state.held[(block - 199) * 7 % 16] = true,
            235..=250 => state.held[250 - block] = false,
            _ => {}
        }
        for i in 0..128 {
            let x = (i + block * 128) as f32;
            l[i] = (x * 0.088).sin() as f64 * 0.25;
            r[i] = (x * 0.165).cos() as f64 * 0.25;
        }
        let spb = 16000. * 60. / 123.;
        engine.configure(&state, spb);
        for i in 0..128 {
            let out = engine.tick([l[i] as f32, r[i] as f32], &state, spb);
            a[i] = out[0] as f64;
            b[i] = out[1] as f64;
        }
        for i in 0..128 {
            for sample in [a[i] as f32, b[i] as f32] {
                for byte in sample.to_le_bytes() {
                    h = (h ^ byte as u64).wrapping_mul(1099511628211);
                }
            }
        }
    }
    assert_eq!(h, 0x9ceb8e57c71f71d4);
}

#[test]
fn midi_releases_aliases_and_suspended_order() {
    let mut pads = Uppercut::new(8000.);
    let p = Patch {
        model: gedk::audio_controls::ControlKind::FxSequence.initial(),
        note: 60,
        knobs: [0.5; 4],
        wave: vec![],
    };
    pads.midi([0xb0, 26, 0]);
    for note in [65, 60, 64, 61, 63, 62, 66] {
        pads.midi([0x90, note, 118]);
        pads.tick([0.; 2], &p, 0, 16000, true);
    }
    assert!(pads.engine.slots[5].suspended);
    assert_eq!(pads.engine.active_count(), 6);
    pads.midi([0x80, 64, 0]);
    pads.tick([0.; 2], &p, 0, 16000, true);
    assert!(pads.engine.slots[5].active);
    assert_eq!(pads.engine.order[0], 5);
    pads.midi([0x90, 58, 127]);
    pads.midi([0x91, 82, 127]);
    pads.midi([0x90, 59, 127]);
    assert_eq!(pads.params.active_pitch_shift, 1.);
    pads.midi([0x80, 58, 0]);
    assert_eq!(pads.params.active_pitch_shift, 1.);
    pads.midi([0x81, 82, 0]);
    assert_eq!(pads.params.active_pitch_shift, 0.);
}
