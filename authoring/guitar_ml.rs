//! Real offline model loading and stereo real-time neural inference for
//! GuitarML/SmartGuitarAmp (#005), GuitarML/SmartGuitarPedal (#021), and
//! compatible neural models (optionally usable on #094).
//!
//! Supported model JSON layouts (pure `std` Rust, zero external crates,
//! zero bundled third-party weights):
//! - **WaveNetVA / SmartGuitarAmp / SmartGuitarPedal JSON** (`input_channels`,
//!   `output_channels`, `residual_channels`, `filter_width`, `activation`,
//!   `dilations`, optional `level_adjust` / `sample_rate`, `variables`),
//!   including both unconditioned (`input_channels == 1`) and conditioned
//!   (`input_channels == 2..=4`) models and all seven activations (`gated`,
//!   `softgated`, `tanh`, `sigmoid`, `relu`, `softsign`, `linear`).
//! - **RTNeural / Keras sequential JSON** (`in_shape`, `layers`: `dense`,
//!   `time-distributed-dense`, `conv1d` with dilation & groups, `lstm`, `gru`,
//!   `batchnorm`, `prelu`, `activation`).
//! - **GuitarML / PyTorch `state_dict` RNN JSON** (either `model_data` +
//!   `state_dict` or flat PyTorch `state_dict` with `rec.`/`lstm.`/`gru.`
//!   recurrent layers and `lin.`/`dense.`/`fc.` linear head, optional skip
//!   connection and multi-input conditioning).
//!
//! Real-time `Player` methods (`midi`, `update`, `tick`, `reset`) perform zero
//! heap allocations or deallocations, zero locks, zero I/O, and never panic.
//! Left and right channels maintain completely independent neural, resampler,
//! DC-blocker, and tone-stack state.

use std::f32::consts::{PI, SQRT_2, TAU};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

/// Maximum serialized payload and disk file size (128 MiB).
const MAX_PAYLOAD_BYTES: usize = 128 * 1024 * 1024;
const ENVELOPE_MAGIC: &[u8; 4] = b"GML1";
const MAX_TITLE_BYTES: usize = 128;
const MAX_JSON_DEPTH: usize = 64;

const MIN_HOST_RATE: f32 = 8_000.0;
const MAX_HOST_RATE: f32 = 384_000.0;
const MIN_MODEL_RATE: f32 = 8_000.0;
const MAX_MODEL_RATE: f32 = 192_000.0;
const DEFAULT_MODEL_RATE: f32 = 44_100.0;

const MAX_INPUT_CHANNELS: usize = 4;
const MAX_OUTPUT_CHANNELS: usize = 2;
const MAX_WAVENET_RES_CH: usize = 128;
const MAX_WAVENET_FILTER_WIDTH: usize = 32;
const MAX_WAVENET_LAYERS: usize = 64;
const MAX_WAVENET_DILATION: usize = 8_192;
const MAX_WAVENET_FIFO_FLOATS: usize = 4_000_000;

const MAX_SEQ_LAYERS: usize = 64;
const MAX_SEQ_WIDTH: usize = 512;
const MAX_CONV1D_KERNEL: usize = 64;
const MAX_CONV1D_DILATION: usize = 4_096;
const MAX_TOTAL_PARAMS: usize = 8_000_000;

/// Immutable, cheaply cloneable loaded neural model (`Send + Sync`).
#[derive(Clone)]
pub struct File {
    inner: Arc<FileInner>,
}

struct FileInner {
    title: String,
    raw_json: Vec<u8>,
    spec: ModelSpec,
}

impl File {
    /// Open and validate a GuitarML / RTNeural JSON model file selected by the user.
    /// Rejects non-regular files and files larger than 128 MiB.
    pub fn open(id: usize, path: &Path) -> Result<Self, String> {
        let _ = DeviceProfile::for_id(id)?;
        let meta = path
            .metadata()
            .map_err(|e| format!("Cannot inspect model file: {e}"))?;
        if !meta.is_file() {
            return Err("Select a regular JSON model file".into());
        }
        let meta_len = meta.len();
        if meta_len == 0 {
            return Err("Model file is empty".into());
        }
        if meta_len > MAX_PAYLOAD_BYTES as u64 {
            return Err("Model file exceeds 128 MiB limit".into());
        }
        let file = std::fs::File::open(path).map_err(|e| format!("Cannot open model file: {e}"))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(meta_len as usize + 1)
            .map_err(|e| format!("Out of memory reading model: {e}"))?;
        file.take(MAX_PAYLOAD_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("Failed reading model file: {e}"))?;
        if bytes.is_empty() {
            return Err("Model file is empty".into());
        }
        if bytes.len() > MAX_PAYLOAD_BYTES {
            return Err("Model file exceeds 128 MiB limit".into());
        }
        let fallback_title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("GuitarML model");
        Self::from_json_bytes(bytes, fallback_title)
    }

    /// Encode the loaded model into a self-contained binary payload (never paths).
    pub fn encode(&self) -> Vec<u8> {
        let title_bytes = self.inner.title.as_bytes();
        let json_bytes = &self.inner.raw_json;
        let total = 4 + 4 + title_bytes.len() + 4 + json_bytes.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(ENVELOPE_MAGIC);
        out.extend_from_slice(&(title_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(title_bytes);
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(json_bytes);
        out
    }

    /// Decode and validate a previously encoded payload or raw UTF-8 model JSON.
    /// Performs zero filesystem I/O.
    pub fn decode(id: usize, bytes: &[u8]) -> Result<Self, String> {
        let _ = DeviceProfile::for_id(id)?;
        if bytes.is_empty() {
            return Err("Empty model payload".into());
        }
        if bytes.len() > MAX_PAYLOAD_BYTES {
            return Err("Model payload exceeds 128 MiB limit".into());
        }
        if bytes.len() >= 12 && &bytes[..4] == ENVELOPE_MAGIC {
            let title_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
            if title_len > MAX_TITLE_BYTES {
                return Err("Encoded model title exceeds limit".into());
            }
            let title_end = 8usize
                .checked_add(title_len)
                .filter(|&e| e + 4 <= bytes.len())
                .ok_or_else(|| "Truncated encoded model title".to_string())?;
            let title_str = std::str::from_utf8(&bytes[8..title_end])
                .map_err(|_| "Invalid UTF-8 in encoded model title".to_string())?;
            let json_len_pos = title_end;
            let json_len = u32::from_le_bytes([
                bytes[json_len_pos],
                bytes[json_len_pos + 1],
                bytes[json_len_pos + 2],
                bytes[json_len_pos + 3],
            ]) as usize;
            let json_start = json_len_pos + 4;
            let json_end = json_start
                .checked_add(json_len)
                .filter(|&e| e == bytes.len())
                .ok_or_else(|| "Invalid encoded model length".to_string())?;
            if json_len == 0 {
                return Err("Encoded model JSON is empty".into());
            }
            let mut raw = Vec::new();
            raw.try_reserve_exact(json_len)
                .map_err(|e| format!("Out of memory decoding model: {e}"))?;
            raw.extend_from_slice(&bytes[json_start..json_end]);
            Self::from_json_bytes(raw, title_str)
        } else {
            let mut raw = Vec::new();
            raw.try_reserve_exact(bytes.len())
                .map_err(|e| format!("Out of memory decoding model: {e}"))?;
            raw.extend_from_slice(bytes);
            Self::from_json_bytes(raw, "GuitarML model")
        }
    }

    /// Construct a live, fixed-state true-stereo `Player` at `rate` Hz (8k–384k).
    pub fn prepare(&self, id: usize, rate: f32) -> Result<Player, String> {
        let profile = DeviceProfile::for_id(id)?;
        if !rate.is_finite() || !(MIN_HOST_RATE..=MAX_HOST_RATE).contains(&rate) {
            return Err("Host sample rate must be 8–384 kHz".into());
        }
        let encoded_len = 4 + 4 + self.inner.title.len() + 4 + self.inner.raw_json.len();
        if encoded_len > MAX_PAYLOAD_BYTES {
            return Err("Encoded model payload exceeds 128 MiB limit".into());
        }
        Player::new(Arc::clone(&self.inner), profile, rate)
    }

    /// Human-readable display title for the loaded model.
    pub fn title(&self) -> String {
        self.inner.title.clone()
    }

    fn from_json_bytes(raw_json: Vec<u8>, fallback_title: &str) -> Result<Self, String> {
        // Reserve envelope header overhead inside the 128 MiB limit.
        if raw_json.len() + 12 + MAX_TITLE_BYTES > MAX_PAYLOAD_BYTES {
            return Err("Model JSON exceeds 128 MiB payload limit".into());
        }
        let text = std::str::from_utf8(&raw_json)
            .map_err(|_| "Model file must be valid UTF-8 JSON".to_string())?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let root = json::parse(text)?;
        let (spec, meta_title) = parse_model_spec(&root)?;
        let chosen = meta_title.as_deref().unwrap_or(fallback_title);
        let title = sanitize_title(chosen);
        Ok(Self {
            inner: Arc::new(FileInner {
                title,
                raw_json,
                spec,
            }),
        })
    }
}

fn sanitize_title(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.trim().chars() {
        if ch.is_control() {
            continue;
        }
        if out.len() + ch.len_utf8() > MAX_TITLE_BYTES {
            break;
        }
        out.push(ch);
    }
    if out.is_empty() {
        "GuitarML model".to_string()
    } else {
        out
    }
}

// ============================================================================
// Device macro profiles matching W/authoring/fx.json
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeviceProfile {
    /// #005 Heated glass (GuitarML/SmartGuitarAmp): [Heat, Cathode, Air, Output]
    SmartAmp,
    /// #021 Pedal imprint (GuitarML/SmartGuitarPedal): [Grind, Symmetry, Tone, Body]
    SmartPedal,
    /// #094 Hot stack (optional compatible neural target): [Gain, Low, Mid, Air]
    HotStack,
}

impl DeviceProfile {
    fn for_id(id: usize) -> Result<Self, String> {
        match id {
            5 => Ok(Self::SmartAmp),
            21 => Ok(Self::SmartPedal),
            94 => Ok(Self::HotStack),
            _ => Err(format!(
                "Atlas device #{id:03} does not support GuitarML model files"
            )),
        }
    }

    fn default_knobs(self) -> [f32; 4] {
        match self {
            Self::SmartAmp => [0.49, 0.36, 0.44, 0.51],
            Self::SmartPedal => [0.56, 0.36, 0.52, 0.62],
            Self::HotStack => [0.50, 0.54, 0.46, 0.49],
        }
    }
}

// ============================================================================
// Real-time stereo Player (Send, zero heap alloc/free in all public methods)
// ============================================================================

/// Fixed-state true-stereo real-time neural inference player (`Send`).
pub struct Player {
    model: Arc<FileInner>,
    profile: DeviceProfile,
    host_rate: f32,
    smooth_coeff: f32,
    target_knobs: [f32; 4],
    smooth_knobs: [f32; 4],
    key: u8,
    bpm: f32,
    midi: MidiState,
    channels: [ChannelState; 2],
    last_eq_sig: [f32; 4],
    eq_coeffs: ToneStackCoeffs,
}

#[derive(Clone, Copy)]
struct MidiState {
    cond_override: [Option<f32>; 3],
    volume_trim: f32,
    expr_drive: f32,
    brightness_db: f32,
    boost_on: bool,
    dc_bypass: bool,
    program: u8,
}

impl MidiState {
    fn neutral() -> Self {
        Self {
            cond_override: [None; 3],
            volume_trim: 1.0,
            expr_drive: 1.0,
            brightness_db: 0.0,
            boost_on: false,
            dc_bypass: false,
            program: 0,
        }
    }
}

impl Player {
    fn new(model: Arc<FileInner>, profile: DeviceProfile, host_rate: f32) -> Result<Self, String> {
        let model_rate = model.spec.sample_rate();
        let defaults = profile.default_knobs();
        let ch0 = ChannelState::new(&model.spec, host_rate, model_rate)?;
        let ch1 = ChannelState::new(&model.spec, host_rate, model_rate)?;
        // ~10 ms smoothing time constant across 8k..384k host rates.
        let smooth_coeff = 1.0 - (-1.0 / (0.010 * host_rate)).exp();
        let mut player = Self {
            model,
            profile,
            host_rate,
            smooth_coeff,
            target_knobs: defaults,
            smooth_knobs: defaults,
            key: 57,
            bpm: 120.0,
            midi: MidiState::neutral(),
            channels: [ch0, ch1],
            last_eq_sig: [f32::NAN; 4],
            eq_coeffs: ToneStackCoeffs::bypass(),
        };
        player.refresh_eq_coeffs();
        Ok(player)
    }

    /// Handle incoming 3-byte MIDI messages (CCs & Program Change).
    /// Allocation-free and panic-free.
    pub fn midi(&mut self, msg: [u8; 3]) {
        let status = msg[0] & 0xF0;
        let data1 = msg[1] & 0x7F;
        let data2 = msg[2] & 0x7F;
        match status {
            0xB0 => {
                let norm = data2 as f32 / 127.0;
                match data1 {
                    1 | 16 => self.midi.cond_override[0] = Some(norm),
                    17 => self.midi.cond_override[1] = Some(norm),
                    18 => self.midi.cond_override[2] = Some(norm),
                    7 => self.midi.volume_trim = norm * 1.5,
                    11 => self.midi.expr_drive = 0.25 * 8.0_f32.powf(norm),
                    64 => self.midi.boost_on = data2 >= 64,
                    65 => self.midi.dc_bypass = data2 >= 64,
                    74 => self.midi.brightness_db = (norm - 0.5) * 12.0,
                    120 | 123 => self.reset_dsp_state(),
                    121 => self.midi = MidiState::neutral(),
                    _ => {}
                }
            }
            0xC0 => {
                self.midi.program = data1 & 0x03;
            }
            _ => {}
        }
    }

    /// Update normalized macros (`[0, 1]`), musical key, and host tempo.
    /// Allocation-free and panic-free.
    pub fn update(&mut self, knobs: [f32; 4], key: u8, bpm: f32) {
        for (dst, &src) in self.target_knobs.iter_mut().zip(&knobs) {
            *dst = if src.is_finite() {
                src.clamp(0.0, 1.0)
            } else {
                0.5
            };
        }
        self.key = key.min(127);
        self.bpm = if bpm.is_finite() {
            bpm.clamp(20.0, 300.0)
        } else {
            120.0
        };
    }

    /// Process one stereo frame `[L, R] -> [L, R]`.
    /// Strictly zero heap allocations, zero locks, finite output guaranteed.
    #[inline]
    pub fn tick(&mut self, input: [f32; 2]) -> [f32; 2] {
        let c = self.smooth_coeff;
        for i in 0..4 {
            self.smooth_knobs[i] += c * (self.target_knobs[i] - self.smooth_knobs[i]);
        }
        self.refresh_eq_coeffs();

        let in_dim = self.model.spec.in_channels();
        let conditioned = in_dim >= 2;
        let k = self.smooth_knobs;

        // Program Change voicing trims (0 = neutral, 1 = clean headroom, 2 = lead boost, 3 = tight).
        let (prog_pre, prog_post) = match self.midi.program {
            1 => (0.5, 1.414_213_5),
            2 => (2.0, 0.85),
            3 => (1.25, 0.95),
            _ => (1.0, 1.0),
        };
        let boost_mul = if self.midi.boost_on { 2.0 } else { 1.0 };

        // Compute pre-gain, asymmetric bias, conditioning vector, and master gain per profile.
        let (base_pre_gain, pre_bias, base_post_gain) = match self.profile {
            DeviceProfile::SmartAmp => {
                // [Heat, Cathode, Air, Output]
                let pre = if conditioned {
                    1.0
                } else {
                    0.25 * 16.0_f32.powf(k[0])
                };
                let bias = (k[1] - 0.5) * 0.12;
                let post = k[3] * 2.0;
                (pre, bias, post)
            }
            DeviceProfile::SmartPedal => {
                // [Grind, Symmetry, Tone, Body]
                let pre = if conditioned {
                    1.0
                } else {
                    0.25 * 16.0_f32.powf(k[0])
                };
                let bias = (k[1] - 0.5) * 0.24;
                let post = 0.5 + k[3];
                (pre, bias, post)
            }
            DeviceProfile::HotStack => {
                // [Gain, Low, Mid, Air]
                let pre = if conditioned {
                    1.0
                } else {
                    0.25 * 16.0_f32.powf(k[0])
                };
                (pre, 0.0, 1.0)
            }
        };

        let pre_gain = base_pre_gain * self.midi.expr_drive * boost_mul * prog_pre;
        let post_gain = base_post_gain * self.midi.volume_trim * prog_post;

        let cond = [
            self.midi.cond_override[0].unwrap_or(k[0]).clamp(0.0, 1.0),
            self.midi.cond_override[1].unwrap_or(k[1]).clamp(0.0, 1.0),
            self.midi.cond_override[2].unwrap_or(k[2]).clamp(0.0, 1.0),
        ];

        let dc_bypass = self.midi.dc_bypass;
        let eq_coeffs = self.eq_coeffs;
        let spec = &self.model.spec;

        let mut out = [0.0f32; 2];
        for ch in 0..2 {
            let raw_in = if input[ch].is_finite() {
                input[ch].clamp(-100.0, 100.0)
            } else {
                0.0
            };
            let driven = raw_in * pre_gain + pre_bias;
            let mut y = self.channels[ch].process_neural(spec, driven, cond);
            if !dc_bypass {
                y = self.channels[ch].dc.tick(y);
            }
            y = self.channels[ch].tone.tick(y, &eq_coeffs);
            y *= post_gain;
            out[ch] = if y.is_finite() {
                if y.abs() < 1e-30 {
                    0.0
                } else {
                    y.clamp(-100.0, 100.0)
                }
            } else {
                0.0
            };
        }
        out
    }

    /// Clear all neural, resampler, filter, and MIDI states and snap smoothed
    /// parameters to the current targets. Allocation-free and deterministic.
    pub fn reset(&mut self) {
        self.smooth_knobs = self.target_knobs;
        self.midi = MidiState::neutral();
        self.reset_dsp_state();
        self.last_eq_sig = [f32::NAN; 4];
        self.refresh_eq_coeffs();
    }

    fn reset_dsp_state(&mut self) {
        for ch in &mut self.channels {
            ch.reset();
        }
    }

    fn refresh_eq_coeffs(&mut self) {
        let k = self.smooth_knobs;
        let prog_low_db = match self.midi.program {
            2 => -2.5,
            3 => -4.0,
            _ => 0.0,
        };
        let prog_high_db = match self.midi.program {
            3 => 3.0,
            _ => 0.0,
        };
        let (low_db, mid_db, high_db, mid_freq) = match self.profile {
            DeviceProfile::SmartAmp => (
                (k[1] - 0.5) * 12.0 + prog_low_db,
                0.0,
                (k[2] - 0.5) * 12.0 + self.midi.brightness_db + prog_high_db,
                900.0,
            ),
            DeviceProfile::SmartPedal => (
                (k[3] - 0.5) * 12.0 + prog_low_db,
                (k[1] - 0.5) * 6.0,
                (k[2] - 0.5) * 16.0 + self.midi.brightness_db + prog_high_db,
                550.0,
            ),
            DeviceProfile::HotStack => (
                (k[1] - 0.5) * 16.0 + prog_low_db,
                (k[2] - 0.5) * 16.0,
                (k[3] - 0.5) * 16.0 + self.midi.brightness_db + prog_high_db,
                1_000.0,
            ),
        };
        let sig = [low_db, mid_db, high_db, mid_freq];
        if (sig[0] - self.last_eq_sig[0]).abs() < 1e-4
            && (sig[1] - self.last_eq_sig[1]).abs() < 1e-4
            && (sig[2] - self.last_eq_sig[2]).abs() < 1e-4
            && (sig[3] - self.last_eq_sig[3]).abs() < 1e-4
        {
            return;
        }
        self.last_eq_sig = sig;
        let high_freq = match self.profile {
            DeviceProfile::SmartAmp => 3_500.0,
            DeviceProfile::SmartPedal => 2_200.0,
            DeviceProfile::HotStack => 4_000.0,
        };
        let low_freq = match self.profile {
            DeviceProfile::SmartPedal => 240.0,
            _ => 200.0,
        };
        self.eq_coeffs = ToneStackCoeffs {
            low: BiquadCoeffs::low_shelf(self.host_rate, low_freq, low_db),
            mid: BiquadCoeffs::peaking(self.host_rate, mid_freq, 0.8, mid_db),
            high: BiquadCoeffs::high_shelf(self.host_rate, high_freq, high_db),
        };
    }
}

// ============================================================================
// Per-channel fixed-state DSP (neural core + resampler + DC blocker + EQ)
// ============================================================================

struct ChannelState {
    core: CoreState,
    resampler: StreamingResampler,
    dc: DcBlocker,
    tone: ToneStackState,
}

impl ChannelState {
    fn new(spec: &ModelSpec, host_rate: f32, model_rate: f32) -> Result<Self, String> {
        Ok(Self {
            core: CoreState::new(spec)?,
            resampler: StreamingResampler::new(host_rate, model_rate),
            dc: DcBlocker::new(host_rate),
            tone: ToneStackState::default(),
        })
    }

    fn reset(&mut self) {
        self.core.reset();
        self.resampler.reset();
        self.dc.reset();
        self.tone.reset();
    }

    #[inline]
    fn process_neural(&mut self, spec: &ModelSpec, x: f32, cond: [f32; 3]) -> f32 {
        let core = &mut self.core;
        self.resampler
            .process(x, |sample| core.process_sample(spec, sample, cond))
    }
}

// ============================================================================
// Textbook biquad filters, DC blocker, and cubic Hermite streaming resampler
// ============================================================================

#[derive(Clone, Copy)]
struct BiquadCoeffs {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    active: bool,
}

impl BiquadCoeffs {
    const fn bypass() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            active: false,
        }
    }

    fn lowpass(rate: f32, cutoff_hz: f32) -> Self {
        let fc = cutoff_hz.clamp(20.0, rate * 0.45);
        let w0 = TAU * fc / rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / SQRT_2;
        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        let b1 = (1.0 - cos_w0) * inv_a0;
        let b0 = 0.5 * b1;
        Self {
            b0,
            b1,
            b2: b0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha) * inv_a0,
            active: true,
        }
    }

    fn low_shelf(rate: f32, freq_hz: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 1e-4 {
            return Self::bypass();
        }
        let fc = freq_hz.clamp(20.0, rate * 0.42);
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = TAU * fc / rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * (sin_w0 / SQRT_2);
        let ap1 = a + 1.0;
        let am1 = a - 1.0;
        let a0 = ap1 + am1 * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (a * (ap1 - am1 * cos_w0 + two_sqrt_a_alpha)) * inv_a0,
            b1: (2.0 * a * (am1 - ap1 * cos_w0)) * inv_a0,
            b2: (a * (ap1 - am1 * cos_w0 - two_sqrt_a_alpha)) * inv_a0,
            a1: (-2.0 * (am1 + ap1 * cos_w0)) * inv_a0,
            a2: (ap1 + am1 * cos_w0 - two_sqrt_a_alpha) * inv_a0,
            active: true,
        }
    }

    fn high_shelf(rate: f32, freq_hz: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 1e-4 {
            return Self::bypass();
        }
        let fc = freq_hz.clamp(20.0, rate * 0.42);
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = TAU * fc / rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * (sin_w0 / SQRT_2);
        let ap1 = a + 1.0;
        let am1 = a - 1.0;
        let a0 = ap1 - am1 * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (a * (ap1 + am1 * cos_w0 + two_sqrt_a_alpha)) * inv_a0,
            b1: (-2.0 * a * (am1 + ap1 * cos_w0)) * inv_a0,
            b2: (a * (ap1 + am1 * cos_w0 - two_sqrt_a_alpha)) * inv_a0,
            a1: (2.0 * (am1 - ap1 * cos_w0)) * inv_a0,
            a2: (ap1 - am1 * cos_w0 - two_sqrt_a_alpha) * inv_a0,
            active: true,
        }
    }

    fn peaking(rate: f32, freq_hz: f32, q: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 1e-4 {
            return Self::bypass();
        }
        let fc = freq_hz.clamp(20.0, rate * 0.42);
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = TAU * fc / rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let a0 = 1.0 + alpha / a;
        let inv_a0 = 1.0 / a0;
        Self {
            b0: (1.0 + alpha * a) * inv_a0,
            b1: (-2.0 * cos_w0) * inv_a0,
            b2: (1.0 - alpha * a) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha / a) * inv_a0,
            active: true,
        }
    }
}

#[derive(Default, Clone, Copy)]
struct BiquadState {
    z1: f32,
    z2: f32,
}

impl BiquadState {
    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn tick(&mut self, x: f32, c: &BiquadCoeffs) -> f32 {
        if !c.active {
            return x;
        }
        let y = c.b0 * x + self.z1;
        let z1 = c.b1 * x - c.a1 * y + self.z2;
        let z2 = c.b2 * x - c.a2 * y;
        self.z1 = if z1.abs() < 1e-30 { 0.0 } else { z1 };
        self.z2 = if z2.abs() < 1e-30 { 0.0 } else { z2 };
        y
    }
}

#[derive(Clone, Copy)]
struct ToneStackCoeffs {
    low: BiquadCoeffs,
    mid: BiquadCoeffs,
    high: BiquadCoeffs,
}

impl ToneStackCoeffs {
    const fn bypass() -> Self {
        Self {
            low: BiquadCoeffs::bypass(),
            mid: BiquadCoeffs::bypass(),
            high: BiquadCoeffs::bypass(),
        }
    }
}

#[derive(Default, Clone, Copy)]
struct ToneStackState {
    low: BiquadState,
    mid: BiquadState,
    high: BiquadState,
}

impl ToneStackState {
    fn reset(&mut self) {
        self.low.reset();
        self.mid.reset();
        self.high.reset();
    }

    #[inline]
    fn tick(&mut self, x: f32, c: &ToneStackCoeffs) -> f32 {
        let y = self.low.tick(x, &c.low);
        let y = self.mid.tick(y, &c.mid);
        self.high.tick(y, &c.high)
    }
}

/// First-order ~10 Hz DC blocker (`y[n] = x[n] - x[n-1] + R * y[n-1]`).
struct DcBlocker {
    r: f32,
    x1: f32,
    y1: f32,
}

impl DcBlocker {
    fn new(rate: f32) -> Self {
        let r = (-2.0 * PI * 10.0 / rate).exp().clamp(0.9, 0.9999);
        Self {
            r,
            x1: 0.0,
            y1: 0.0,
        }
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = if y.abs() < 1e-30 { 0.0 } else { y };
        self.y1
    }
}

/// Fixed-state cubic Hermite streaming sample-rate bridge.
/// Direct bypass when `|host_rate - model_rate| <= 1.0 Hz`.
struct StreamingResampler {
    direct: bool,
    host_higher: bool,
    ratio: f64,
    inv_ratio: f64,
    next_model_offset: f64,
    in_hist: [f32; 4],
    out_hist: [f32; 4],
    pre_lpf_c: BiquadCoeffs,
    pre_lpf_s: BiquadState,
    post_lpf_c: BiquadCoeffs,
    post_lpf_s: BiquadState,
}

impl StreamingResampler {
    fn new(host_rate: f32, model_rate: f32) -> Self {
        let direct = (host_rate - model_rate).abs() <= 1.0;
        let host_higher = host_rate > model_rate;
        let ratio = model_rate as f64 / host_rate as f64;
        let inv_ratio = host_rate as f64 / model_rate as f64;
        let (pre_lpf_c, post_lpf_c) = if direct {
            (BiquadCoeffs::bypass(), BiquadCoeffs::bypass())
        } else if host_higher {
            let fc = 0.44 * model_rate;
            (
                BiquadCoeffs::lowpass(host_rate, fc),
                BiquadCoeffs::lowpass(host_rate, fc),
            )
        } else {
            let fc = 0.44 * host_rate;
            (
                BiquadCoeffs::bypass(),
                BiquadCoeffs::lowpass(model_rate, fc),
            )
        };
        Self {
            direct,
            host_higher,
            ratio,
            inv_ratio,
            next_model_offset: 0.0,
            in_hist: [0.0; 4],
            out_hist: [0.0; 4],
            pre_lpf_c,
            pre_lpf_s: BiquadState::default(),
            post_lpf_c,
            post_lpf_s: BiquadState::default(),
        }
    }

    fn reset(&mut self) {
        self.next_model_offset = 0.0;
        self.in_hist = [0.0; 4];
        self.out_hist = [0.0; 4];
        self.pre_lpf_s.reset();
        self.post_lpf_s.reset();
    }

    #[inline]
    fn process<F: FnMut(f32) -> f32>(&mut self, x: f32, mut run_model: F) -> f32 {
        if self.direct {
            return run_model(x);
        }
        let x_filt = if self.host_higher {
            self.pre_lpf_s.tick(x, &self.pre_lpf_c)
        } else {
            x
        };
        self.in_hist[0] = self.in_hist[1];
        self.in_hist[1] = self.in_hist[2];
        self.in_hist[2] = self.in_hist[3];
        self.in_hist[3] = x_filt;

        // Bound iterations defensively (max ratio 192k / 8k = 24).
        let mut steps = 0usize;
        while self.next_model_offset < 1.0 && steps < 32 {
            let u = self.next_model_offset as f32;
            let m_in = hermite4(
                self.in_hist[0],
                self.in_hist[1],
                self.in_hist[2],
                self.in_hist[3],
                u,
            );
            let mut m_out = run_model(m_in);
            if !self.host_higher {
                m_out = self.post_lpf_s.tick(m_out, &self.post_lpf_c);
            }
            self.out_hist[0] = self.out_hist[1];
            self.out_hist[1] = self.out_hist[2];
            self.out_hist[2] = self.out_hist[3];
            self.out_hist[3] = m_out;
            self.next_model_offset += self.inv_ratio;
            steps += 1;
        }
        self.next_model_offset -= 1.0;

        let frac = (1.0 - self.next_model_offset * self.ratio).clamp(0.0, 1.0) as f32;
        let y = hermite4(
            self.out_hist[0],
            self.out_hist[1],
            self.out_hist[2],
            self.out_hist[3],
            frac,
        );
        if self.host_higher {
            self.post_lpf_s.tick(y, &self.post_lpf_c)
        } else {
            y
        }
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

// ============================================================================
// Neural Architectures (WaveNetVA/SmartGuitarAmp + RTNeural/PyTorch Sequential)
// ============================================================================

enum ModelSpec {
    WaveNet(WaveNetSpec),
    Sequential(SeqSpec),
}

impl ModelSpec {
    fn sample_rate(&self) -> f32 {
        match self {
            Self::WaveNet(w) => w.sample_rate,
            Self::Sequential(s) => s.sample_rate,
        }
    }

    fn in_channels(&self) -> usize {
        match self {
            Self::WaveNet(w) => w.input_channels,
            Self::Sequential(s) => s.in_size,
        }
    }
}

enum CoreState {
    WaveNet(WaveNetState),
    Sequential(SeqState),
}

impl CoreState {
    fn new(spec: &ModelSpec) -> Result<Self, String> {
        match spec {
            ModelSpec::WaveNet(w) => Ok(Self::WaveNet(WaveNetState::new(w)?)),
            ModelSpec::Sequential(s) => Ok(Self::Sequential(SeqState::new(s)?)),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::WaveNet(w) => w.reset(),
            Self::Sequential(s) => s.reset(),
        }
    }

    #[inline]
    fn process_sample(&mut self, spec: &ModelSpec, x_audio: f32, cond: [f32; 3]) -> f32 {
        match (self, spec) {
            (Self::WaveNet(st), ModelSpec::WaveNet(sp)) => st.process_sample(sp, x_audio, cond),
            (Self::Sequential(st), ModelSpec::Sequential(sp)) => {
                st.process_sample(sp, x_audio, cond)
            }
            _ => 0.0,
        }
    }
}

// ---------- WaveNetVA / SmartGuitarAmp / SmartGuitarPedal ----------

#[derive(Clone, Copy, PartialEq, Eq)]
enum WaveNetAct {
    Gated,
    SoftGated,
    Tanh,
    Sigmoid,
    Relu,
    Softsign,
    Linear,
}

impl WaveNetAct {
    fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "gated" => Ok(Self::Gated),
            "softgated" => Ok(Self::SoftGated),
            "tanh" => Ok(Self::Tanh),
            "sigmoid" => Ok(Self::Sigmoid),
            "relu" => Ok(Self::Relu),
            "softsign" => Ok(Self::Softsign),
            "linear" => Ok(Self::Linear),
            other => Err(format!("Unsupported WaveNet activation '{other}'")),
        }
    }

    #[inline]
    fn is_gated(self) -> bool {
        matches!(self, Self::Gated | Self::SoftGated)
    }
}

struct Dense1x1 {
    in_ch: usize,
    out_ch: usize,
    /// Row-major `[out_ch][in_ch]`.
    weights: Vec<f32>,
    bias: Vec<f32>,
}

struct WaveNetLayerSpec {
    dilation: usize,
    order: usize,
    /// Layout: `[tap = 0..filter_width][out = 0..internal_ch][in = 0..res_ch]`.
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    /// Layout: `[out = 0..res_ch][in = 0..res_ch]`.
    out_w: Vec<f32>,
    out_b: Vec<f32>,
}

struct WaveNetSpec {
    input_channels: usize,
    residual_channels: usize,
    internal_channels: usize,
    filter_width: usize,
    activation: WaveNetAct,
    output_scale: f32,
    sample_rate: f32,
    input_layer: Dense1x1,
    layers: Vec<WaveNetLayerSpec>,
    output_layer: Dense1x1,
}

struct WaveNetLayerState {
    /// Circular FIFO `[order][res_ch]`.
    fifo: Vec<f32>,
    pos: usize,
}

struct WaveNetState {
    layers: Vec<WaveNetLayerState>,
    cur: Vec<f32>,
    residual: Vec<f32>,
    act_buf: Vec<f32>,
    skip: Vec<f32>,
}

impl WaveNetState {
    fn new(spec: &WaveNetSpec) -> Result<Self, String> {
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(spec.layers.len())
            .map_err(|e| format!("Out of memory allocating WaveNet layers: {e}"))?;
        for l in &spec.layers {
            let fifo_len = l
                .order
                .checked_mul(spec.residual_channels)
                .ok_or_else(|| "WaveNet FIFO size overflow".to_string())?;
            let mut fifo = Vec::new();
            fifo.try_reserve_exact(fifo_len)
                .map_err(|e| format!("Out of memory allocating WaveNet FIFO: {e}"))?;
            fifo.resize(fifo_len, 0.0);
            layers.push(WaveNetLayerState { fifo, pos: 0 });
        }
        let skip_len = spec.residual_channels * spec.layers.len();
        Ok(Self {
            layers,
            cur: vec![0.0; spec.residual_channels],
            residual: vec![0.0; spec.residual_channels],
            act_buf: vec![0.0; spec.internal_channels],
            skip: vec![0.0; skip_len],
        })
    }

    fn reset(&mut self) {
        for l in &mut self.layers {
            l.fifo.fill(0.0);
            l.pos = 0;
        }
        self.cur.fill(0.0);
        self.residual.fill(0.0);
        self.act_buf.fill(0.0);
        self.skip.fill(0.0);
    }

    #[inline]
    fn process_sample(&mut self, spec: &WaveNetSpec, x_audio: f32, cond: [f32; 3]) -> f32 {
        let in_vec = [x_audio, cond[0], cond[1], cond[2]];
        let in_ch = spec.input_channels;
        let res_ch = spec.residual_channels;
        let int_ch = spec.internal_channels;
        let fw = spec.filter_width;

        // 1. Input 1x1 convolution (linear activation).
        for o in 0..res_ch {
            let mut acc = spec.input_layer.bias[o];
            let row = &spec.input_layer.weights[o * in_ch..(o + 1) * in_ch];
            for i in 0..in_ch {
                acc += row[i] * in_vec[i];
            }
            self.cur[o] = acc;
        }

        // 2. Dilated residual convolution stack.
        for (l_idx, (l_spec, l_st)) in spec.layers.iter().zip(self.layers.iter_mut()).enumerate() {
            self.residual.copy_from_slice(&self.cur);

            let order = l_spec.order;
            let write_off = l_st.pos * res_ch;
            l_st.fifo[write_off..write_off + res_ch].copy_from_slice(&self.cur);

            self.act_buf.copy_from_slice(&l_spec.conv_b);
            let tap_stride = int_ch * res_ch;
            for j in 0..fw {
                let lag = j * l_spec.dilation;
                let read_pos = if l_st.pos >= lag {
                    l_st.pos - lag
                } else {
                    l_st.pos + order - (lag % order)
                } % order;
                let x_tap = &l_st.fifo[read_pos * res_ch..(read_pos + 1) * res_ch];
                let w_tap = &l_spec.conv_w[j * tap_stride..(j + 1) * tap_stride];
                for o in 0..int_ch {
                    let w_row = &w_tap[o * res_ch..(o + 1) * res_ch];
                    let mut sum = 0.0f32;
                    for i in 0..res_ch {
                        sum += x_tap[i] * w_row[i];
                    }
                    self.act_buf[o] += sum;
                }
            }
            l_st.pos += 1;
            if l_st.pos == order {
                l_st.pos = 0;
            }

            // Activation.
            match spec.activation {
                WaveNetAct::Gated => {
                    for c in 0..res_ch {
                        let a = self.act_buf[c];
                        let b = self.act_buf[c + res_ch];
                        self.act_buf[c] = a.tanh() * sigmoid(b);
                    }
                }
                WaveNetAct::SoftGated => {
                    for c in 0..res_ch {
                        let a = self.act_buf[c];
                        let b = self.act_buf[c + res_ch];
                        self.act_buf[c] = softsign(a) * softsign(b);
                    }
                }
                WaveNetAct::Tanh => {
                    for v in &mut self.act_buf[..res_ch] {
                        *v = v.tanh();
                    }
                }
                WaveNetAct::Sigmoid => {
                    for v in &mut self.act_buf[..res_ch] {
                        *v = sigmoid(*v);
                    }
                }
                WaveNetAct::Relu => {
                    for v in &mut self.act_buf[..res_ch] {
                        if *v < 0.0 {
                            *v = 0.0;
                        }
                    }
                }
                WaveNetAct::Softsign => {
                    for v in &mut self.act_buf[..res_ch] {
                        *v = softsign(*v);
                    }
                }
                WaveNetAct::Linear => {}
            }

            // Skip tap copy.
            let skip_off = l_idx * res_ch;
            self.skip[skip_off..skip_off + res_ch].copy_from_slice(&self.act_buf[..res_ch]);

            // Residual 1x1 projection + residual add.
            for o in 0..res_ch {
                let mut acc = l_spec.out_b[o];
                let w_row = &l_spec.out_w[o * res_ch..(o + 1) * res_ch];
                for i in 0..res_ch {
                    acc += self.act_buf[i] * w_row[i];
                }
                self.cur[o] = acc + self.residual[o];
            }
        }

        // 3. Output 1x1 convolution (channel 0).
        let skip_len = spec.output_layer.in_ch;
        let mut y = spec.output_layer.bias[0];
        let out_row = &spec.output_layer.weights[..skip_len];
        for i in 0..skip_len {
            y += self.skip[i] * out_row[i];
        }
        y * spec.output_scale
    }
}

// ---------- RTNeural / PyTorch Sequential (LSTM, GRU, Conv1D, Dense, BN, PReLU, Act) ----------

#[derive(Clone, Copy)]
enum SeqAct {
    Tanh,
    Relu,
    Sigmoid,
    Softmax,
    Elu(f32),
    Softsign,
}

enum SeqLayerSpec {
    Dense {
        in_size: usize,
        out_size: usize,
        /// Row-major `[out_size][in_size]`.
        weights: Vec<f32>,
        bias: Vec<f32>,
    },
    Conv1D {
        in_size: usize,
        out_size: usize,
        kernel_size: usize,
        dilation: usize,
        groups: usize,
        filters_per_group: usize,
        channels_per_group: usize,
        state_size: usize,
        /// Layout `[out_size][tap = 0..kernel_size][filters_per_group]`.
        weights: Vec<f32>,
        bias: Vec<f32>,
    },
    Lstm {
        in_size: usize,
        out_size: usize,
        /// Gate order: `[i, f, c, o]`, each block `[out_size][in_size]`.
        w: Vec<f32>,
        /// Gate order: `[i, f, c, o]`, each block `[out_size][out_size]`.
        u: Vec<f32>,
        /// Gate order: `[i, f, c, o]`, length `4 * out_size`.
        b: Vec<f32>,
    },
    Gru {
        in_size: usize,
        out_size: usize,
        /// Gate order: `[z, r, c]`, each block `[out_size][in_size]`.
        w: Vec<f32>,
        /// Gate order: `[z, r, c]`, each block `[out_size][out_size]`.
        u: Vec<f32>,
        /// Input bias `[z, r, c]`, length `3 * out_size`.
        b0: Vec<f32>,
        /// Recurrent bias `[z, r, c]`, length `3 * out_size`.
        b1: Vec<f32>,
    },
    BatchNorm1D {
        size: usize,
        multiplier: Vec<f32>,
        running_mean: Vec<f32>,
        beta: Vec<f32>,
    },
    PReLU {
        size: usize,
        alpha: Vec<f32>,
    },
    Activation {
        size: usize,
        kind: SeqAct,
    },
}

impl SeqLayerSpec {
    fn out_size(&self) -> usize {
        match self {
            Self::Dense { out_size, .. }
            | Self::Conv1D { out_size, .. }
            | Self::Lstm { out_size, .. }
            | Self::Gru { out_size, .. } => *out_size,
            Self::BatchNorm1D { size, .. }
            | Self::PReLU { size, .. }
            | Self::Activation { size, .. } => *size,
        }
    }
}

struct SeqSpec {
    in_size: usize,
    out_size: usize,
    max_width: usize,
    skip_input: bool,
    output_scale: f32,
    sample_rate: f32,
    layers: Vec<SeqLayerSpec>,
}

enum SeqLayerState {
    Stateless,
    Conv1D { ring: Vec<f32>, pos: usize },
    Lstm { h: Vec<f32>, c: Vec<f32> },
    Gru { h: Vec<f32> },
}

struct SeqState {
    layers: Vec<SeqLayerState>,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
}

impl SeqState {
    fn new(spec: &SeqSpec) -> Result<Self, String> {
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(spec.layers.len())
            .map_err(|e| format!("Out of memory allocating sequential layers: {e}"))?;
        for l in &spec.layers {
            let st = match l {
                SeqLayerSpec::Conv1D {
                    in_size,
                    state_size,
                    ..
                } => {
                    let len = in_size
                        .checked_mul(*state_size)
                        .ok_or_else(|| "Conv1D ring size overflow".to_string())?;
                    let mut ring = Vec::new();
                    ring.try_reserve_exact(len)
                        .map_err(|e| format!("Out of memory allocating Conv1D ring: {e}"))?;
                    ring.resize(len, 0.0);
                    SeqLayerState::Conv1D { ring, pos: 0 }
                }
                SeqLayerSpec::Lstm { out_size, .. } => SeqLayerState::Lstm {
                    h: vec![0.0; *out_size],
                    c: vec![0.0; *out_size],
                },
                SeqLayerSpec::Gru { out_size, .. } => SeqLayerState::Gru {
                    h: vec![0.0; *out_size],
                },
                SeqLayerSpec::Dense { .. }
                | SeqLayerSpec::BatchNorm1D { .. }
                | SeqLayerSpec::PReLU { .. }
                | SeqLayerSpec::Activation { .. } => SeqLayerState::Stateless,
            };
            layers.push(st);
        }
        Ok(Self {
            layers,
            buf_a: vec![0.0; spec.max_width],
            buf_b: vec![0.0; spec.max_width],
        })
    }

    fn reset(&mut self) {
        for l in &mut self.layers {
            match l {
                SeqLayerState::Stateless => {}
                SeqLayerState::Conv1D { ring, pos } => {
                    ring.fill(0.0);
                    *pos = 0;
                }
                SeqLayerState::Lstm { h, c } => {
                    h.fill(0.0);
                    c.fill(0.0);
                }
                SeqLayerState::Gru { h } => {
                    h.fill(0.0);
                }
            }
        }
        self.buf_a.fill(0.0);
        self.buf_b.fill(0.0);
    }

    #[inline]
    fn process_sample(&mut self, spec: &SeqSpec, x_audio: f32, cond: [f32; 3]) -> f32 {
        let in_vec = [x_audio, cond[0], cond[1], cond[2]];
        self.buf_a[..spec.in_size].copy_from_slice(&in_vec[..spec.in_size]);

        let mut use_a_as_input = true;
        for (l_spec, l_st) in spec.layers.iter().zip(self.layers.iter_mut()) {
            let (src, dst) = if use_a_as_input {
                (&self.buf_a[..], &mut self.buf_b[..])
            } else {
                (&self.buf_b[..], &mut self.buf_a[..])
            };
            match (l_spec, l_st) {
                (
                    SeqLayerSpec::Dense {
                        in_size,
                        out_size,
                        weights,
                        bias,
                    },
                    _,
                ) => {
                    let ins = *in_size;
                    for o in 0..*out_size {
                        let w_row = &weights[o * ins..(o + 1) * ins];
                        let mut acc = 0.0f32;
                        for i in 0..ins {
                            acc += w_row[i] * src[i];
                        }
                        dst[o] = acc + bias[o];
                    }
                }
                (
                    SeqLayerSpec::Conv1D {
                        in_size,
                        out_size,
                        kernel_size,
                        dilation,
                        groups,
                        filters_per_group,
                        channels_per_group,
                        state_size,
                        weights,
                        bias,
                    },
                    SeqLayerState::Conv1D { ring, pos },
                ) => {
                    let ins = *in_size;
                    let fpg = *filters_per_group;
                    let ks = *kernel_size;
                    let ss = *state_size;
                    let dil = *dilation;
                    let w_off = *pos * ins;
                    ring[w_off..w_off + ins].copy_from_slice(&src[..ins]);

                    let out_stride = ks * fpg;
                    for o in 0..*out_size {
                        let mut acc = bias[o];
                        let group_in_off = if *groups == 1 {
                            0
                        } else {
                            (o / *channels_per_group) * fpg
                        };
                        let w_out = &weights[o * out_stride..(o + 1) * out_stride];
                        for k in 0..ks {
                            let lag = k * dil;
                            let rpos = if *pos >= lag {
                                *pos - lag
                            } else {
                                *pos + ss - (lag % ss)
                            } % ss;
                            let col =
                                &ring[rpos * ins + group_in_off..rpos * ins + group_in_off + fpg];
                            let wk = &w_out[k * fpg..(k + 1) * fpg];
                            for j in 0..fpg {
                                acc += wk[j] * col[j];
                            }
                        }
                        dst[o] = acc;
                    }
                    *pos += 1;
                    if *pos == ss {
                        *pos = 0;
                    }
                }
                (
                    SeqLayerSpec::Lstm {
                        in_size,
                        out_size,
                        w,
                        u,
                        b,
                    },
                    SeqLayerState::Lstm { h, c },
                ) => {
                    let ins = *in_size;
                    let hs = *out_size;
                    let w_gate = hs * ins;
                    let u_gate = hs * hs;
                    for i in 0..hs {
                        let row_w = i * ins;
                        let row_u = i * hs;

                        let mut gi = b[i];
                        let mut gf = b[hs + i];
                        let mut gc = b[2 * hs + i];
                        let mut go = b[3 * hs + i];

                        for j in 0..ins {
                            let xj = src[j];
                            gi += w[row_w + j] * xj;
                            gf += w[w_gate + row_w + j] * xj;
                            gc += w[2 * w_gate + row_w + j] * xj;
                            go += w[3 * w_gate + row_w + j] * xj;
                        }
                        for j in 0..hs {
                            let hj = h[j];
                            gi += u[row_u + j] * hj;
                            gf += u[u_gate + row_u + j] * hj;
                            gc += u[2 * u_gate + row_u + j] * hj;
                            go += u[3 * u_gate + row_u + j] * hj;
                        }

                        let it = sigmoid(gi);
                        let ft = sigmoid(gf);
                        let ct_cand = gc.tanh();
                        let ot = sigmoid(go);
                        let ct = ft * c[i] + it * ct_cand;
                        c[i] = ct;
                        dst[i] = ot * ct.tanh();
                    }
                    h.copy_from_slice(&dst[..hs]);
                }
                (
                    SeqLayerSpec::Gru {
                        in_size,
                        out_size,
                        w,
                        u,
                        b0,
                        b1,
                    },
                    SeqLayerState::Gru { h },
                ) => {
                    let ins = *in_size;
                    let hs = *out_size;
                    let w_gate = hs * ins;
                    let u_gate = hs * hs;
                    for i in 0..hs {
                        let row_w = i * ins;
                        let row_u = i * hs;

                        let mut gz = b0[i] + b1[i];
                        let mut gr = b0[hs + i] + b1[hs + i];
                        let mut gc_in = b0[2 * hs + i];
                        let mut gc_rec = b1[2 * hs + i];

                        for j in 0..ins {
                            let xj = src[j];
                            gz += w[row_w + j] * xj;
                            gr += w[w_gate + row_w + j] * xj;
                            gc_in += w[2 * w_gate + row_w + j] * xj;
                        }
                        for j in 0..hs {
                            let hj = h[j];
                            gz += u[row_u + j] * hj;
                            gr += u[u_gate + row_u + j] * hj;
                            gc_rec += u[2 * u_gate + row_u + j] * hj;
                        }

                        let zt = sigmoid(gz);
                        let rt = sigmoid(gr);
                        let ct = (gc_in + rt * gc_rec).tanh();
                        dst[i] = (1.0 - zt) * ct + zt * h[i];
                    }
                    h.copy_from_slice(&dst[..hs]);
                }
                (
                    SeqLayerSpec::BatchNorm1D {
                        size,
                        multiplier,
                        running_mean,
                        beta,
                    },
                    _,
                ) => {
                    for i in 0..*size {
                        dst[i] = multiplier[i] * (src[i] - running_mean[i]) + beta[i];
                    }
                }
                (SeqLayerSpec::PReLU { size, alpha }, _) => {
                    for i in 0..*size {
                        let v = src[i];
                        dst[i] = if v >= 0.0 { v } else { v * alpha[i] };
                    }
                }
                (SeqLayerSpec::Activation { size, kind }, _) => match *kind {
                    SeqAct::Tanh => {
                        for i in 0..*size {
                            dst[i] = src[i].tanh();
                        }
                    }
                    SeqAct::Relu => {
                        for i in 0..*size {
                            dst[i] = src[i].max(0.0);
                        }
                    }
                    SeqAct::Sigmoid => {
                        for i in 0..*size {
                            dst[i] = sigmoid(src[i]);
                        }
                    }
                    SeqAct::Softmax => {
                        let mut sum = 0.0f32;
                        for i in 0..*size {
                            let e = src[i].clamp(-80.0, 80.0).exp();
                            dst[i] = e;
                            sum += e;
                        }
                        let inv = if sum > 0.0 && sum.is_finite() {
                            1.0 / sum
                        } else {
                            0.0
                        };
                        for i in 0..*size {
                            dst[i] *= inv;
                        }
                    }
                    SeqAct::Elu(alpha) => {
                        for i in 0..*size {
                            let v = src[i];
                            dst[i] = if v > 0.0 { v } else { alpha * (v.exp() - 1.0) };
                        }
                    }
                    SeqAct::Softsign => {
                        for i in 0..*size {
                            dst[i] = softsign(src[i]);
                        }
                    }
                },
                _ => {}
            }
            use_a_as_input = !use_a_as_input;
        }

        let out_slice = if use_a_as_input {
            &self.buf_a
        } else {
            &self.buf_b
        };
        let mut y = out_slice[0];
        if spec.skip_input {
            y += x_audio;
        }
        let _ = spec.out_size;
        y * spec.output_scale
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softsign(x: f32) -> f32 {
    x / (1.0 + x.abs())
}

// ============================================================================
// Model JSON Deserialization & Strict Validation
// ============================================================================

fn parse_model_spec(root: &json::Value) -> Result<(ModelSpec, Option<String>), String> {
    let obj = root
        .as_object()
        .ok_or_else(|| "Model JSON root must be an object".to_string())?;

    let meta_title = extract_title_meta(obj);

    if obj.get("residual_channels").is_some()
        && obj.get("dilations").is_some()
        && obj.get("variables").is_some()
    {
        let wn = parse_wavenet(obj)?;
        return Ok((ModelSpec::WaveNet(wn), meta_title));
    }

    if obj.get("in_shape").is_some() && obj.get("layers").is_some() {
        let seq = parse_rtneural_sequential(obj)?;
        return Ok((ModelSpec::Sequential(seq), meta_title));
    }

    if obj.get("state_dict").is_some() || has_torch_rnn_keys(obj) {
        let seq = parse_torch_rnn(obj)?;
        return Ok((ModelSpec::Sequential(seq), meta_title));
    }

    Err("Unrecognized GuitarML/RTNeural model JSON format".into())
}

fn extract_title_meta(obj: &json::Object) -> Option<String> {
    for key in ["name", "title", "model_name"] {
        if let Some(s) = obj.get(key).and_then(json::Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    if let Some(md) = obj.get("model_data").and_then(json::Value::as_object) {
        for key in ["name", "title", "model"] {
            if let Some(s) = md.get(key).and_then(json::Value::as_str) {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    None
}

fn parse_optional_sample_rate(obj: &json::Object) -> Result<f32, String> {
    if let Some(v) = obj.get("sample_rate") {
        let sr = v
            .as_f32()
            .ok_or_else(|| "sample_rate must be a finite number".to_string())?;
        if !(MIN_MODEL_RATE..=MAX_MODEL_RATE).contains(&sr) {
            return Err(format!(
                "Model sample_rate {sr} outside supported 8–192 kHz range"
            ));
        }
        Ok(sr)
    } else {
        Ok(DEFAULT_MODEL_RATE)
    }
}

fn parse_optional_level_adjust(obj: &json::Object) -> Result<f32, String> {
    if let Some(v) = obj.get("level_adjust") {
        let adj = v
            .as_f32()
            .ok_or_else(|| "level_adjust must be a finite number".to_string())?;
        if adj.abs() > 1_000.0 {
            return Err("level_adjust magnitude exceeds safe bound".into());
        }
        Ok(if adj == 0.0 { 1.0 } else { adj })
    } else {
        Ok(1.0)
    }
}

fn parse_usize_range(
    obj: &json::Object,
    key: &str,
    min: usize,
    max: usize,
) -> Result<usize, String> {
    let val = obj
        .get(key)
        .and_then(json::Value::as_usize)
        .ok_or_else(|| format!("Missing or invalid integer field '{key}'"))?;
    if val < min || val > max {
        return Err(format!("Field '{key}'={val} outside [{min}, {max}]"));
    }
    Ok(val)
}

fn parse_wavenet(obj: &json::Object) -> Result<WaveNetSpec, String> {
    let input_channels = parse_usize_range(obj, "input_channels", 1, MAX_INPUT_CHANNELS)?;
    let output_channels = parse_usize_range(obj, "output_channels", 1, MAX_OUTPUT_CHANNELS)?;
    let residual_channels = parse_usize_range(obj, "residual_channels", 1, MAX_WAVENET_RES_CH)?;
    let filter_width = parse_usize_range(obj, "filter_width", 1, MAX_WAVENET_FILTER_WIDTH)?;
    let act_name = obj
        .get("activation")
        .and_then(json::Value::as_str)
        .ok_or_else(|| "Missing string field 'activation'".to_string())?;
    let activation = WaveNetAct::from_name(act_name)?;
    let internal_channels = if activation.is_gated() {
        residual_channels * 2
    } else {
        residual_channels
    };
    let output_scale = parse_optional_level_adjust(obj)?;
    let sample_rate = parse_optional_sample_rate(obj)?;

    let dil_arr = obj
        .get("dilations")
        .and_then(json::Value::as_array)
        .ok_or_else(|| "Missing array field 'dilations'".to_string())?;
    if dil_arr.is_empty() || dil_arr.len() > MAX_WAVENET_LAYERS {
        return Err(format!(
            "WaveNet dilations length {} outside [1, {MAX_WAVENET_LAYERS}]",
            dil_arr.len()
        ));
    }
    let mut dilations = Vec::with_capacity(dil_arr.len());
    let mut total_fifo = 0usize;
    for item in dil_arr {
        let d = item
            .as_usize()
            .ok_or_else(|| "WaveNet dilation must be a positive integer".to_string())?;
        if d == 0 || d > MAX_WAVENET_DILATION {
            return Err(format!(
                "WaveNet dilation {d} outside [1, {MAX_WAVENET_DILATION}]"
            ));
        }
        let order = (filter_width - 1)
            .checked_mul(d)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| "WaveNet filter order overflow".to_string())?;
        total_fifo = total_fifo
            .checked_add(
                order
                    .checked_mul(residual_channels)
                    .ok_or_else(|| "WaveNet FIFO size overflow".to_string())?,
            )
            .ok_or_else(|| "WaveNet FIFO size overflow".to_string())?;
        if total_fifo > MAX_WAVENET_FIFO_FLOATS {
            return Err("WaveNet receptive-field FIFO exceeds memory bound".into());
        }
        dilations.push(d);
    }

    let n_layers = dilations.len();
    let skip_channels = residual_channels * n_layers;

    // Parameter budget check.
    let per_layer_params = filter_width * residual_channels * internal_channels
        + internal_channels
        + residual_channels * residual_channels
        + residual_channels;
    let total_params = input_channels * residual_channels
        + residual_channels
        + n_layers * per_layer_params
        + skip_channels * output_channels
        + output_channels;
    if total_params > MAX_TOTAL_PARAMS {
        return Err("WaveNet parameter count exceeds limit".into());
    }

    let mut input_layer = Dense1x1 {
        in_ch: input_channels,
        out_ch: residual_channels,
        weights: vec![0.0; input_channels * residual_channels],
        bias: vec![0.0; residual_channels],
    };
    let mut output_layer = Dense1x1 {
        in_ch: skip_channels,
        out_ch: output_channels,
        weights: vec![0.0; skip_channels * output_channels],
        bias: vec![0.0; output_channels],
    };
    let mut layers: Vec<WaveNetLayerSpec> = dilations
        .iter()
        .map(|&d| WaveNetLayerSpec {
            dilation: d,
            order: (filter_width - 1) * d + 1,
            conv_w: vec![0.0; filter_width * internal_channels * residual_channels],
            conv_b: vec![0.0; internal_channels],
            out_w: vec![0.0; residual_channels * residual_channels],
            out_b: vec![0.0; residual_channels],
        })
        .collect();

    let vars = obj
        .get("variables")
        .and_then(json::Value::as_array)
        .ok_or_else(|| "Missing array field 'variables'".to_string())?;
    if vars.is_empty() {
        return Err("WaveNet variables list is empty".into());
    }

    let mut has_input_w = false;
    let mut has_output_w = false;
    let mut layer_w_seen = vec![false; n_layers];

    for var in vars {
        let vobj = var
            .as_object()
            .ok_or_else(|| "WaveNet variable entry must be an object".to_string())?;
        let layer_idx = vobj
            .get("layer_idx")
            .and_then(json::Value::as_i64)
            .ok_or_else(|| "WaveNet variable missing integer 'layer_idx'".to_string())?;
        let name = vobj
            .get("name")
            .and_then(json::Value::as_str)
            .ok_or_else(|| "WaveNet variable missing string 'name'".to_string())?;
        let data = vobj
            .get("data")
            .and_then(json::Value::as_array)
            .ok_or_else(|| "WaveNet variable missing array 'data'".to_string())?;
        let flat = parse_f32_vec(data)?;

        if layer_idx < 0 {
            match name {
                "W" | "W_conv" => {
                    load_wavenet_1x1_w(&mut input_layer, &flat)?;
                    has_input_w = true;
                }
                "b" | "b_conv" => load_vec_exact(&mut input_layer.bias, &flat, "input bias")?,
                _ => {}
            }
        } else if (layer_idx as usize) >= n_layers {
            match name {
                "W" | "W_conv" => {
                    load_wavenet_1x1_w(&mut output_layer, &flat)?;
                    has_output_w = true;
                }
                "b" | "b_conv" => load_vec_exact(&mut output_layer.bias, &flat, "output bias")?,
                _ => {}
            }
        } else {
            let l = &mut layers[layer_idx as usize];
            match name {
                "W_conv" | "W" => {
                    // Exact WaveNetVA / SmartGuitarAmp Convolution::setKernel indexing:
                    // flat order is (k in 0..fw, row in 0..res_ch, col in 0..int_ch)
                    // stored time-reversed at tap = fw - 1 - k.
                    let expected = filter_width * residual_channels * internal_channels;
                    if flat.len() != expected {
                        return Err(format!(
                            "WaveNet layer {layer_idx} W_conv length {} != expected {expected}",
                            flat.len()
                        ));
                    }
                    let mut idx = 0usize;
                    let tap_stride = internal_channels * residual_channels;
                    for k in 0..filter_width {
                        let tap = filter_width - 1 - k;
                        for row in 0..residual_channels {
                            for col in 0..internal_channels {
                                l.conv_w[tap * tap_stride + col * residual_channels + row] =
                                    flat[idx];
                                idx += 1;
                            }
                        }
                    }
                    layer_w_seen[layer_idx as usize] = true;
                }
                "b_conv" | "b" => load_vec_exact(&mut l.conv_b, &flat, "layer b_conv")?,
                "W_out" => {
                    let expected = residual_channels * residual_channels;
                    if flat.len() != expected {
                        return Err(format!(
                            "WaveNet layer {layer_idx} W_out length {} != expected {expected}",
                            flat.len()
                        ));
                    }
                    // Flat order (row = in_ch, col = out_ch) -> row-major [out_ch][in_ch].
                    let mut idx = 0usize;
                    for row in 0..residual_channels {
                        for col in 0..residual_channels {
                            l.out_w[col * residual_channels + row] = flat[idx];
                            idx += 1;
                        }
                    }
                }
                "b_out" => load_vec_exact(&mut l.out_b, &flat, "layer b_out")?,
                _ => {}
            }
        }
    }

    if !has_input_w || !has_output_w || layer_w_seen.iter().any(|&seen| !seen) {
        return Err("WaveNet model is missing required layer weights".into());
    }

    Ok(WaveNetSpec {
        input_channels,
        residual_channels,
        internal_channels,
        filter_width,
        activation,
        output_scale,
        sample_rate,
        input_layer,
        layers,
        output_layer,
    })
}

fn load_wavenet_1x1_w(dst: &mut Dense1x1, flat: &[f32]) -> Result<(), String> {
    let expected = dst.in_ch * dst.out_ch;
    if flat.len() != expected {
        return Err(format!(
            "WaveNet 1x1 weight length {} != expected {expected}",
            flat.len()
        ));
    }
    let mut idx = 0usize;
    for row in 0..dst.in_ch {
        for col in 0..dst.out_ch {
            dst.weights[col * dst.in_ch + row] = flat[idx];
            idx += 1;
        }
    }
    Ok(())
}

fn load_vec_exact(dst: &mut [f32], src: &[f32], label: &str) -> Result<(), String> {
    if dst.len() != src.len() {
        return Err(format!(
            "{label} length {} != expected {}",
            src.len(),
            dst.len()
        ));
    }
    dst.copy_from_slice(src);
    Ok(())
}

fn parse_rtneural_sequential(obj: &json::Object) -> Result<SeqSpec, String> {
    let in_shape = obj
        .get("in_shape")
        .and_then(json::Value::as_array)
        .ok_or_else(|| "Missing array 'in_shape'".to_string())?;
    let in_size = in_shape
        .last()
        .and_then(json::Value::as_usize)
        .ok_or_else(|| "Invalid 'in_shape' channel dimension".to_string())?;
    if in_size == 0 || in_size > MAX_INPUT_CHANNELS {
        return Err(format!(
            "Model input channels {in_size} outside [1, {MAX_INPUT_CHANNELS}]"
        ));
    }

    let layers_json = obj
        .get("layers")
        .and_then(json::Value::as_array)
        .ok_or_else(|| "Missing array 'layers'".to_string())?;
    if layers_json.is_empty() || layers_json.len() > MAX_SEQ_LAYERS {
        return Err(format!(
            "Sequential layer count {} outside [1, {MAX_SEQ_LAYERS}]",
            layers_json.len()
        ));
    }

    let sample_rate = parse_optional_sample_rate(obj)?;
    let output_scale = parse_optional_level_adjust(obj)?;
    let skip_input = parse_optional_bool(obj, "skip").unwrap_or(false)
        || parse_optional_bool(obj, "residual").unwrap_or(false);

    let mut layers = Vec::new();
    let mut cur_dim = in_size;
    let mut max_width = in_size;
    let mut total_params = 0usize;

    for (idx, lval) in layers_json.iter().enumerate() {
        let lobj = lval
            .as_object()
            .ok_or_else(|| format!("Layer {idx} must be an object"))?;
        let ltype = lobj
            .get("type")
            .and_then(json::Value::as_str)
            .ok_or_else(|| format!("Layer {idx} missing string 'type'"))?;
        let shape = lobj
            .get("shape")
            .and_then(json::Value::as_array)
            .ok_or_else(|| format!("Layer {idx} missing array 'shape'"))?;
        let out_dim = shape
            .last()
            .and_then(json::Value::as_usize)
            .ok_or_else(|| format!("Layer {idx} invalid 'shape'"))?;
        if out_dim == 0 || out_dim > MAX_SEQ_WIDTH {
            return Err(format!(
                "Layer {idx} width {out_dim} outside [1, {MAX_SEQ_WIDTH}]"
            ));
        }
        let weights = lobj
            .get("weights")
            .and_then(json::Value::as_array)
            .ok_or_else(|| format!("Layer {idx} missing array 'weights'"))?;

        match ltype {
            "dense" | "time-distributed-dense" => {
                if weights.is_empty() {
                    return Err(format!("Dense layer {idx} missing kernel weights"));
                }
                let mat = parse_f32_2d(&weights[0], cur_dim, out_dim)?;
                let mut w = vec![0.0f32; out_dim * cur_dim];
                for i in 0..cur_dim {
                    for o in 0..out_dim {
                        w[o * cur_dim + i] = mat[i][o];
                    }
                }
                let bias = if weights.len() >= 2 {
                    parse_f32_1d(&weights[1], out_dim)?
                } else {
                    vec![0.0f32; out_dim]
                };
                total_params = add_params(total_params, w.len() + bias.len())?;
                layers.push(SeqLayerSpec::Dense {
                    in_size: cur_dim,
                    out_size: out_dim,
                    weights: w,
                    bias,
                });
                cur_dim = out_dim;
                push_optional_activation(&mut layers, lobj, cur_dim)?;
            }
            "conv1d" => {
                let kernel_size = lobj
                    .get("kernel_size")
                    .and_then(json::Value::as_array)
                    .and_then(|a| a.last())
                    .and_then(json::Value::as_usize)
                    .ok_or_else(|| format!("Conv1D layer {idx} missing kernel_size"))?;
                let dilation = lobj
                    .get("dilation")
                    .and_then(json::Value::as_array)
                    .and_then(|a| a.last())
                    .and_then(json::Value::as_usize)
                    .unwrap_or(1);
                let groups = lobj
                    .get("groups")
                    .and_then(json::Value::as_usize)
                    .unwrap_or(1);
                if kernel_size == 0 || kernel_size > MAX_CONV1D_KERNEL {
                    return Err(format!("Conv1D kernel_size {kernel_size} out of bounds"));
                }
                if dilation == 0 || dilation > MAX_CONV1D_DILATION {
                    return Err(format!("Conv1D dilation {dilation} out of bounds"));
                }
                if groups == 0 || !cur_dim.is_multiple_of(groups) || !out_dim.is_multiple_of(groups)
                {
                    return Err(format!(
                        "Conv1D groups {groups} must divide in={cur_dim} and out={out_dim}"
                    ));
                }
                let fpg = cur_dim / groups;
                let cpg = out_dim / groups;
                let state_size = (kernel_size - 1) * dilation + 1;
                if weights.len() < 2 {
                    return Err(format!("Conv1D layer {idx} requires kernel and bias"));
                }
                let w3d = parse_f32_3d(&weights[0], kernel_size, fpg, out_dim)?;
                let mut flat_w = vec![0.0f32; out_dim * kernel_size * fpg];
                // Exact RTNeural/model_loader.h:116 reversal: tap = kernel_size - 1 - i.
                for i in 0..kernel_size {
                    let tap = kernel_size - 1 - i;
                    for j in 0..fpg {
                        for k in 0..out_dim {
                            flat_w[k * kernel_size * fpg + tap * fpg + j] = w3d[i][j][k];
                        }
                    }
                }
                let bias = parse_f32_1d(&weights[1], out_dim)?;
                total_params = add_params(total_params, flat_w.len() + bias.len())?;
                layers.push(SeqLayerSpec::Conv1D {
                    in_size: cur_dim,
                    out_size: out_dim,
                    kernel_size,
                    dilation,
                    groups,
                    filters_per_group: fpg,
                    channels_per_group: cpg,
                    state_size,
                    weights: flat_w,
                    bias,
                });
                cur_dim = out_dim;
                push_optional_activation(&mut layers, lobj, cur_dim)?;
            }
            "lstm" => {
                if weights.len() < 3 {
                    return Err(format!("LSTM layer {idx} requires W, U, b weights"));
                }
                let w_mat = parse_f32_2d(&weights[0], cur_dim, 4 * out_dim)?;
                let u_mat = parse_f32_2d(&weights[1], out_dim, 4 * out_dim)?;
                let b_vec = parse_f32_1d(&weights[2], 4 * out_dim)?;
                let mut w = vec![0.0f32; 4 * out_dim * cur_dim];
                let mut u = vec![0.0f32; 4 * out_dim * out_dim];
                for g in 0..4 {
                    for k in 0..out_dim {
                        for i in 0..cur_dim {
                            w[(g * out_dim + k) * cur_dim + i] = w_mat[i][g * out_dim + k];
                        }
                        for i in 0..out_dim {
                            u[(g * out_dim + k) * out_dim + i] = u_mat[i][g * out_dim + k];
                        }
                    }
                }
                total_params = add_params(total_params, w.len() + u.len() + b_vec.len())?;
                layers.push(SeqLayerSpec::Lstm {
                    in_size: cur_dim,
                    out_size: out_dim,
                    w,
                    u,
                    b: b_vec,
                });
                cur_dim = out_dim;
            }
            "gru" => {
                if weights.len() < 3 {
                    return Err(format!("GRU layer {idx} requires W, U, b weights"));
                }
                let w_mat = parse_f32_2d(&weights[0], cur_dim, 3 * out_dim)?;
                let u_mat = parse_f32_2d(&weights[1], out_dim, 3 * out_dim)?;
                let (b0, b1) = if weights[2]
                    .as_array()
                    .and_then(|a| a.first())
                    .is_some_and(|v| v.as_array().is_some())
                {
                    let b_mat = parse_f32_2d(&weights[2], 2, 3 * out_dim)?;
                    (b_mat[0].clone(), b_mat[1].clone())
                } else {
                    (
                        parse_f32_1d(&weights[2], 3 * out_dim)?,
                        vec![0.0; 3 * out_dim],
                    )
                };
                let mut w = vec![0.0f32; 3 * out_dim * cur_dim];
                let mut u = vec![0.0f32; 3 * out_dim * out_dim];
                for g in 0..3 {
                    for k in 0..out_dim {
                        for i in 0..cur_dim {
                            w[(g * out_dim + k) * cur_dim + i] = w_mat[i][g * out_dim + k];
                        }
                        for i in 0..out_dim {
                            u[(g * out_dim + k) * out_dim + i] = u_mat[i][g * out_dim + k];
                        }
                    }
                }
                total_params = add_params(total_params, w.len() + u.len() + b0.len() + b1.len())?;
                layers.push(SeqLayerSpec::Gru {
                    in_size: cur_dim,
                    out_size: out_dim,
                    w,
                    u,
                    b0,
                    b1,
                });
                cur_dim = out_dim;
            }
            "batchnorm" => {
                if out_dim != cur_dim {
                    return Err(format!("BatchNorm layer {idx} dimension mismatch"));
                }
                let eps = lobj
                    .get("epsilon")
                    .and_then(json::Value::as_f32)
                    .ok_or_else(|| format!("BatchNorm layer {idx} missing epsilon"))?;
                if eps < 0.0 {
                    return Err(format!("BatchNorm layer {idx} negative epsilon"));
                }
                let (gamma, beta, mean, var) = match weights.len() {
                    4 => (
                        parse_f32_1d(&weights[0], cur_dim)?,
                        parse_f32_1d(&weights[1], cur_dim)?,
                        parse_f32_1d(&weights[2], cur_dim)?,
                        parse_f32_1d(&weights[3], cur_dim)?,
                    ),
                    2 => (
                        vec![1.0; cur_dim],
                        vec![0.0; cur_dim],
                        parse_f32_1d(&weights[0], cur_dim)?,
                        parse_f32_1d(&weights[1], cur_dim)?,
                    ),
                    n => {
                        return Err(format!(
                            "BatchNorm layer {idx} expected 2 or 4 weight arrays, got {n}"
                        ));
                    }
                };
                let mut multiplier = Vec::with_capacity(cur_dim);
                for i in 0..cur_dim {
                    let denom = (var[i] + eps).sqrt();
                    if !denom.is_finite() || denom == 0.0 {
                        return Err(format!("BatchNorm layer {idx} invalid variance/epsilon"));
                    }
                    multiplier.push(gamma[i] / denom);
                }
                total_params = add_params(total_params, 3 * cur_dim)?;
                layers.push(SeqLayerSpec::BatchNorm1D {
                    size: cur_dim,
                    multiplier,
                    running_mean: mean,
                    beta,
                });
            }
            "prelu" => {
                if out_dim != cur_dim {
                    return Err(format!("PReLU layer {idx} dimension mismatch"));
                }
                let outer = weights
                    .first()
                    .and_then(json::Value::as_array)
                    .and_then(|a| a.first())
                    .and_then(json::Value::as_array)
                    .ok_or_else(|| format!("PReLU layer {idx} invalid alpha weights"))?;
                let raw = parse_f32_vec(outer)?;
                let alpha = if raw.len() == 1 {
                    vec![raw[0]; cur_dim]
                } else if raw.len() == cur_dim {
                    raw
                } else {
                    return Err(format!(
                        "PReLU layer {idx} alpha len {} != 1 or {cur_dim}",
                        raw.len()
                    ));
                };
                total_params = add_params(total_params, alpha.len())?;
                layers.push(SeqLayerSpec::PReLU {
                    size: cur_dim,
                    alpha,
                });
            }
            "activation" => {
                if out_dim != cur_dim {
                    return Err(format!("Activation layer {idx} dimension mismatch"));
                }
                push_optional_activation(&mut layers, lobj, cur_dim)?;
            }
            other => return Err(format!("Unsupported RTNeural layer type '{other}'")),
        }

        max_width = max_width.max(cur_dim);
    }

    if layers.is_empty() {
        return Err("Sequential model contains no active layers".into());
    }
    let out_size = layers.last().map_or(cur_dim, SeqLayerSpec::out_size);
    if out_size == 0 || out_size > MAX_OUTPUT_CHANNELS {
        return Err(format!(
            "Model output channels {out_size} outside [1, {MAX_OUTPUT_CHANNELS}]"
        ));
    }

    Ok(SeqSpec {
        in_size,
        out_size,
        max_width,
        skip_input,
        output_scale,
        sample_rate,
        layers,
    })
}

fn push_optional_activation(
    layers: &mut Vec<SeqLayerSpec>,
    lobj: &json::Object,
    size: usize,
) -> Result<(), String> {
    if let Some(act_name) = lobj.get("activation").and_then(json::Value::as_str) {
        if act_name.is_empty() || act_name == "linear" {
            return Ok(());
        }
        let kind = match act_name {
            "tanh" => SeqAct::Tanh,
            "relu" => SeqAct::Relu,
            "sigmoid" => SeqAct::Sigmoid,
            "softmax" => SeqAct::Softmax,
            "elu" => {
                let alpha = lobj
                    .get("alpha")
                    .and_then(json::Value::as_f32)
                    .unwrap_or(1.0);
                SeqAct::Elu(alpha)
            }
            "softsign" => SeqAct::Softsign,
            other => return Err(format!("Unsupported activation '{other}'")),
        };
        layers.push(SeqLayerSpec::Activation { size, kind });
    }
    Ok(())
}

fn has_torch_rnn_keys(obj: &json::Object) -> bool {
    for prefix in ["rec.", "lstm.", "gru."] {
        if obj.get(&format!("{prefix}weight_ih_l0")).is_some() {
            return true;
        }
    }
    false
}

fn parse_torch_rnn(root_obj: &json::Object) -> Result<SeqSpec, String> {
    let md = root_obj.get("model_data").and_then(json::Value::as_object);
    let sd = root_obj
        .get("state_dict")
        .and_then(json::Value::as_object)
        .unwrap_or(root_obj);

    let sample_rate = if let Some(m) = md {
        parse_optional_sample_rate(m)?
    } else {
        parse_optional_sample_rate(root_obj)?
    };
    let output_scale = if let Some(m) = md {
        parse_optional_level_adjust(m)?
    } else {
        parse_optional_level_adjust(root_obj)?
    };
    let skip_input = md
        .and_then(|m| parse_optional_bool(m, "skip"))
        .or_else(|| parse_optional_bool(root_obj, "skip"))
        .unwrap_or(false);

    // Detect recurrent prefix.
    let rec_prefix = ["rec.", "lstm.", "gru."]
        .into_iter()
        .find(|p| sd.get(&format!("{p}weight_ih_l0")).is_some())
        .ok_or_else(|| "PyTorch state_dict missing recurrent layer weight_ih_l0".to_string())?;

    // Determine unit type (LSTM vs GRU) from model_data or tensor dimensions.
    let w_ih_0 = sd
        .get(&format!("{rec_prefix}weight_ih_l0"))
        .ok_or_else(|| "Missing weight_ih_l0".to_string())?;
    let w_hh_0 = sd
        .get(&format!("{rec_prefix}weight_hh_l0"))
        .ok_or_else(|| "Missing weight_hh_l0".to_string())?;
    let (ih_rows, in_size) = f32_2d_shape(w_ih_0)?;
    let (hh_rows, hidden_size) = f32_2d_shape(w_hh_0)?;
    if ih_rows != hh_rows || hidden_size == 0 || hidden_size > MAX_SEQ_WIDTH {
        return Err("Invalid PyTorch RNN hidden dimensions".into());
    }
    if in_size == 0 || in_size > MAX_INPUT_CHANNELS {
        return Err(format!(
            "PyTorch RNN input_size {in_size} outside [1, {MAX_INPUT_CHANNELS}]"
        ));
    }

    let is_gru = if let Some(ut) = md
        .and_then(|m| m.get("unit_type"))
        .and_then(json::Value::as_str)
    {
        match ut.to_ascii_lowercase().as_str() {
            "lstm" => false,
            "gru" => true,
            other => return Err(format!("Unsupported PyTorch unit_type '{other}'")),
        }
    } else if ih_rows == 4 * hidden_size {
        false
    } else if ih_rows == 3 * hidden_size {
        true
    } else {
        return Err("Cannot infer LSTM/GRU gate multiplier from weight_ih_l0 shape".into());
    };

    let gate_mult = if is_gru { 3 } else { 4 };
    if ih_rows != gate_mult * hidden_size {
        return Err(format!(
            "PyTorch weight_ih_l0 rows {ih_rows} != {gate_mult} * hidden_size ({hidden_size})"
        ));
    }

    if let Some(m) = md {
        if let Some(exp_in) = m.get("input_size").and_then(json::Value::as_usize)
            && exp_in != in_size
        {
            return Err("model_data.input_size does not match state_dict".into());
        }
        if let Some(exp_h) = m.get("hidden_size").and_then(json::Value::as_usize)
            && exp_h != hidden_size
        {
            return Err("model_data.hidden_size does not match state_dict".into());
        }
    }

    // Count stacked recurrent layers l0, l1, ...
    let mut num_rec_layers = 0usize;
    while sd
        .get(&format!("{rec_prefix}weight_ih_l{num_rec_layers}"))
        .is_some()
    {
        num_rec_layers += 1;
        if num_rec_layers >= MAX_SEQ_LAYERS {
            return Err("PyTorch RNN layer count exceeds limit".into());
        }
    }

    let mut layers = Vec::with_capacity(num_rec_layers + 1);
    let mut cur_dim = in_size;
    let mut max_width = in_size.max(hidden_size);
    let mut total_params = 0usize;

    for l in 0..num_rec_layers {
        let w_ih_val = sd
            .get(&format!("{rec_prefix}weight_ih_l{l}"))
            .ok_or_else(|| format!("Missing {rec_prefix}weight_ih_l{l}"))?;
        let w_hh_val = sd
            .get(&format!("{rec_prefix}weight_hh_l{l}"))
            .ok_or_else(|| format!("Missing {rec_prefix}weight_hh_l{l}"))?;
        let w_ih = parse_f32_2d(w_ih_val, gate_mult * hidden_size, cur_dim)?;
        let w_hh = parse_f32_2d(w_hh_val, gate_mult * hidden_size, hidden_size)?;

        let b_ih = match sd.get(&format!("{rec_prefix}bias_ih_l{l}")) {
            Some(v) => parse_f32_1d(v, gate_mult * hidden_size)?,
            None => vec![0.0; gate_mult * hidden_size],
        };
        let b_hh = match sd.get(&format!("{rec_prefix}bias_hh_l{l}")) {
            Some(v) => parse_f32_1d(v, gate_mult * hidden_size)?,
            None => vec![0.0; gate_mult * hidden_size],
        };

        if !is_gru {
            // PyTorch LSTM gate order is [i, f, g, o], matching our internal [i, f, c, o].
            let mut w = vec![0.0f32; 4 * hidden_size * cur_dim];
            let mut u = vec![0.0f32; 4 * hidden_size * hidden_size];
            let mut b = vec![0.0f32; 4 * hidden_size];
            for row in 0..4 * hidden_size {
                w[row * cur_dim..(row + 1) * cur_dim].copy_from_slice(&w_ih[row]);
                u[row * hidden_size..(row + 1) * hidden_size].copy_from_slice(&w_hh[row]);
                b[row] = b_ih[row] + b_hh[row];
            }
            total_params = add_params(total_params, w.len() + u.len() + b.len())?;
            layers.push(SeqLayerSpec::Lstm {
                in_size: cur_dim,
                out_size: hidden_size,
                w,
                u,
                b,
            });
        } else {
            // PyTorch GRU gate order is [r, z, n]; swap r <-> z to match internal [z, r, n].
            let mut w = vec![0.0f32; 3 * hidden_size * cur_dim];
            let mut u = vec![0.0f32; 3 * hidden_size * hidden_size];
            let mut b0 = vec![0.0f32; 3 * hidden_size];
            let mut b1 = vec![0.0f32; 3 * hidden_size];
            // Map PyTorch gate g_pt -> internal gate g_int: 0(r)->1(r), 1(z)->0(z), 2(n)->2(n).
            let map_gate = [1usize, 0usize, 2usize];
            for (g_pt, &g_int) in map_gate.iter().enumerate() {
                for k in 0..hidden_size {
                    let src_row = g_pt * hidden_size + k;
                    let dst_row = g_int * hidden_size + k;
                    w[dst_row * cur_dim..(dst_row + 1) * cur_dim].copy_from_slice(&w_ih[src_row]);
                    u[dst_row * hidden_size..(dst_row + 1) * hidden_size]
                        .copy_from_slice(&w_hh[src_row]);
                    b0[dst_row] = b_ih[src_row];
                    b1[dst_row] = b_hh[src_row];
                }
            }
            total_params = add_params(total_params, w.len() + u.len() + b0.len() + b1.len())?;
            layers.push(SeqLayerSpec::Gru {
                in_size: cur_dim,
                out_size: hidden_size,
                w,
                u,
                b0,
                b1,
            });
        }
        cur_dim = hidden_size;
    }

    // Linear output head (`lin.`, `dense.`, or `fc.`).
    let lin_prefix = ["lin.", "dense.", "fc."]
        .into_iter()
        .find(|p| sd.get(&format!("{p}weight")).is_some())
        .ok_or_else(|| "PyTorch state_dict missing output linear weight".to_string())?;
    let lin_w_val = sd
        .get(&format!("{lin_prefix}weight"))
        .ok_or_else(|| "Missing linear output weight".to_string())?;
    let (out_size, lin_w_flat) = if lin_w_val
        .as_array()
        .and_then(|a| a.first())
        .is_some_and(|v| v.as_array().is_some())
    {
        let (rows, cols) = f32_2d_shape(lin_w_val)?;
        if cols != cur_dim || rows == 0 || rows > MAX_OUTPUT_CHANNELS {
            return Err(format!(
                "Linear weight shape [{rows}, {cols}] incompatible with hidden_size={cur_dim}"
            ));
        }
        let mat = parse_f32_2d(lin_w_val, rows, cols)?;
        let mut flat = Vec::with_capacity(rows * cols);
        for row in mat {
            flat.extend_from_slice(&row);
        }
        (rows, flat)
    } else {
        let vec1 = parse_f32_1d(lin_w_val, cur_dim)?;
        (1, vec1)
    };
    let lin_b = match sd.get(&format!("{lin_prefix}bias")) {
        Some(v) => parse_f32_1d(v, out_size)?,
        None => vec![0.0; out_size],
    };
    total_params = add_params(total_params, lin_w_flat.len() + lin_b.len())?;
    let _ = total_params;
    layers.push(SeqLayerSpec::Dense {
        in_size: cur_dim,
        out_size,
        weights: lin_w_flat,
        bias: lin_b,
    });
    max_width = max_width.max(out_size);

    Ok(SeqSpec {
        in_size,
        out_size,
        max_width,
        skip_input,
        output_scale,
        sample_rate,
        layers,
    })
}

fn add_params(cur: usize, add: usize) -> Result<usize, String> {
    let next = cur
        .checked_add(add)
        .ok_or_else(|| "Model parameter count overflow".to_string())?;
    if next > MAX_TOTAL_PARAMS {
        return Err("Model parameter count exceeds limit".into());
    }
    Ok(next)
}

fn parse_optional_bool(obj: &json::Object, key: &str) -> Option<bool> {
    match obj.get(key)? {
        json::Value::Bool(b) => Some(*b),
        json::Value::Number(n) if n.is_finite() => Some(*n != 0.0),
        _ => None,
    }
}

fn parse_f32_vec(arr: &[json::Value]) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(arr.len())
        .map_err(|e| format!("Out of memory parsing weights: {e}"))?;
    for v in arr {
        let f = v
            .as_f32()
            .ok_or_else(|| "Weight entry must be a finite number".to_string())?;
        out.push(f);
    }
    Ok(out)
}

fn parse_f32_1d(val: &json::Value, expected: usize) -> Result<Vec<f32>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| "Expected 1D numeric array".to_string())?;
    if arr.len() != expected {
        return Err(format!(
            "1D weight length {} != expected {expected}",
            arr.len()
        ));
    }
    parse_f32_vec(arr)
}

fn f32_2d_shape(val: &json::Value) -> Result<(usize, usize), String> {
    let outer = val
        .as_array()
        .ok_or_else(|| "Expected 2D numeric array".to_string())?;
    if outer.is_empty() {
        return Err("Empty 2D weight array".into());
    }
    let cols = outer[0]
        .as_array()
        .ok_or_else(|| "Expected 2D weight row array".to_string())?
        .len();
    if cols == 0 {
        return Err("Empty 2D weight row".into());
    }
    Ok((outer.len(), cols))
}

fn parse_f32_2d(val: &json::Value, rows: usize, cols: usize) -> Result<Vec<Vec<f32>>, String> {
    let outer = val
        .as_array()
        .ok_or_else(|| "Expected 2D numeric array".to_string())?;
    if outer.len() != rows {
        return Err(format!("2D weight rows {} != expected {rows}", outer.len()));
    }
    let mut out = Vec::with_capacity(rows);
    for row in outer {
        out.push(parse_f32_1d(row, cols)?);
    }
    Ok(out)
}

fn parse_f32_3d(
    val: &json::Value,
    d0: usize,
    d1: usize,
    d2: usize,
) -> Result<Vec<Vec<Vec<f32>>>, String> {
    let a0 = val
        .as_array()
        .ok_or_else(|| "Expected 3D numeric array".to_string())?;
    if a0.len() != d0 {
        return Err(format!("3D weight dim0 {} != expected {d0}", a0.len()));
    }
    let mut out = Vec::with_capacity(d0);
    for item in a0 {
        out.push(parse_f32_2d(item, d1, d2)?);
    }
    Ok(out)
}

// ============================================================================
// Pure-std RFC 8259 JSON parser (bounded nesting, zero external dependencies)
// ============================================================================

mod json {
    use super::MAX_JSON_DEPTH;
    use std::collections::HashMap;

    pub type Object = HashMap<String, Value>;

    pub enum Value {
        Null,
        Bool(bool),
        Number(f64),
        String(String),
        Array(Vec<Value>),
        Object(Object),
    }

    impl Value {
        pub fn as_object(&self) -> Option<&Object> {
            match self {
                Self::Object(m) => Some(m),
                _ => None,
            }
        }

        pub fn as_array(&self) -> Option<&[Value]> {
            match self {
                Self::Array(v) => Some(v),
                _ => None,
            }
        }

        pub fn as_str(&self) -> Option<&str> {
            match self {
                Self::String(s) => Some(s),
                _ => None,
            }
        }

        pub fn as_f32(&self) -> Option<f32> {
            match self {
                Self::Number(n) if n.is_finite() => {
                    let f = *n as f32;
                    f.is_finite().then_some(f)
                }
                // Real-world PedalNetRT / SmartGuitarAmp / SmartGuitarPedal models
                // often serialize float weights as decimal strings (JUCE var coerces them).
                Self::String(s) => {
                    let t = s.trim();
                    if t.is_empty() {
                        return None;
                    }
                    let n: f64 = t.parse().ok()?;
                    if !n.is_finite() {
                        return None;
                    }
                    let f = n as f32;
                    f.is_finite().then_some(f)
                }
                _ => None,
            }
        }

        pub fn as_i64(&self) -> Option<i64> {
            match self {
                Self::Number(n) if n.is_finite() && n.fract() == 0.0 => {
                    if *n >= i64::MIN as f64 && *n <= i64::MAX as f64 {
                        Some(*n as i64)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }

        pub fn as_usize(&self) -> Option<usize> {
            let v = self.as_i64()?;
            usize::try_from(v).ok()
        }
    }

    pub fn parse(input: &str) -> Result<Value, String> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        };
        p.skip_ws();
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("Unexpected trailing JSON byte at {}", p.pos));
        }
        Ok(val)
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
        depth: usize,
    }

    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn skip_ws(&mut self) {
            while let Some(b) = self.peek() {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn parse_value(&mut self) -> Result<Value, String> {
            self.skip_ws();
            let b = self
                .peek()
                .ok_or_else(|| "Unexpected end of JSON".to_string())?;
            match b {
                b'{' => self.parse_object(),
                b'[' => self.parse_array(),
                b'"' => self.parse_string().map(Value::String),
                b't' => self.expect_literal(b"true", Value::Bool(true)),
                b'f' => self.expect_literal(b"false", Value::Bool(false)),
                b'n' => self.expect_literal(b"null", Value::Null),
                b'-' | b'0'..=b'9' => self.parse_number(),
                _ => Err(format!("Invalid JSON token at byte {}", self.pos)),
            }
        }

        fn expect_literal(&mut self, lit: &[u8], val: Value) -> Result<Value, String> {
            if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
                self.pos += lit.len();
                Ok(val)
            } else {
                Err(format!("Invalid JSON literal at byte {}", self.pos))
            }
        }

        fn parse_object(&mut self) -> Result<Value, String> {
            self.depth += 1;
            if self.depth > MAX_JSON_DEPTH {
                return Err("JSON nesting exceeds depth limit".into());
            }
            self.pos += 1; // '{'
            self.skip_ws();
            let mut map = HashMap::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                self.depth -= 1;
                return Ok(Value::Object(map));
            }
            loop {
                self.skip_ws();
                if self.peek() != Some(b'"') {
                    return Err(format!("Expected object key string at byte {}", self.pos));
                }
                let key = self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(format!("Expected ':' at byte {}", self.pos));
                }
                self.pos += 1;
                let val = self.parse_value()?;
                map.insert(key, val);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        self.depth -= 1;
                        return Ok(Value::Object(map));
                    }
                    _ => return Err(format!("Expected ',' or '}}' at byte {}", self.pos)),
                }
            }
        }

        fn parse_array(&mut self) -> Result<Value, String> {
            self.depth += 1;
            if self.depth > MAX_JSON_DEPTH {
                return Err("JSON nesting exceeds depth limit".into());
            }
            self.pos += 1; // '['
            self.skip_ws();
            let mut out = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                self.depth -= 1;
                return Ok(Value::Array(out));
            }
            loop {
                let val = self.parse_value()?;
                out.push(val);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        self.depth -= 1;
                        return Ok(Value::Array(out));
                    }
                    _ => return Err(format!("Expected ',' or ']' at byte {}", self.pos)),
                }
            }
        }

        fn parse_string(&mut self) -> Result<String, String> {
            self.pos += 1; // '"'
            let start = self.pos;
            // Fast path: scan for closing quote without escapes.
            let mut has_escape = false;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b == b'"' {
                    if !has_escape {
                        let s = std::str::from_utf8(&self.bytes[start..self.pos])
                            .map_err(|_| "Invalid UTF-8 in JSON string".to_string())?
                            .to_string();
                        self.pos += 1;
                        return Ok(s);
                    }
                    break;
                }
                if b == b'\\' {
                    has_escape = true;
                    break;
                }
                if b < 0x20 {
                    return Err(format!("Unescaped control char at byte {}", self.pos));
                }
                self.pos += 1;
            }
            if !has_escape {
                return Err("Unterminated JSON string".into());
            }
            // Slow path with escape decoding.
            self.pos = start;
            let mut out = String::new();
            while let Some(&b) = self.bytes.get(self.pos) {
                if b == b'"' {
                    self.pos += 1;
                    return Ok(out);
                }
                if b == b'\\' {
                    self.pos += 1;
                    let esc = self
                        .peek()
                        .ok_or_else(|| "Unterminated escape in JSON string".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err("Missing low surrogate in JSON string".into());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("Invalid low surrogate in JSON string".into());
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| "Invalid Unicode code point".to_string())?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err("Unexpected low surrogate in JSON string".into());
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| "Invalid Unicode code point".to_string())?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(format!("Invalid escape at byte {}", self.pos - 1)),
                    }
                } else if b < 0x20 {
                    return Err(format!("Unescaped control char at byte {}", self.pos));
                } else {
                    let s = std::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|_| "Invalid UTF-8 in JSON string".to_string())?;
                    let ch = s
                        .chars()
                        .next()
                        .ok_or_else(|| "Unterminated JSON string".to_string())?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
            Err("Unterminated JSON string".into())
        }

        fn parse_hex4(&mut self) -> Result<u16, String> {
            let slice = self
                .bytes
                .get(self.pos..self.pos + 4)
                .ok_or_else(|| "Truncated \\uXXXX escape".to_string())?;
            self.pos += 4;
            let mut acc = 0u16;
            for &b in slice {
                let d = match b {
                    b'0'..=b'9' => (b - b'0') as u16,
                    b'a'..=b'f' => (b - b'a' + 10) as u16,
                    b'A'..=b'F' => (b - b'A' + 10) as u16,
                    _ => return Err("Invalid hex digit in \\uXXXX escape".into()),
                };
                acc = (acc << 4) | d;
            }
            Ok(acc)
        }

        fn parse_number(&mut self) -> Result<Value, String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            match self.peek() {
                Some(b'0') => self.pos += 1,
                Some(b'1'..=b'9') => {
                    self.pos += 1;
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return Err(format!("Invalid JSON number at byte {start}")),
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("Invalid JSON fraction at byte {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("Invalid JSON exponent at byte {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            let text = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "Invalid UTF-8 in number".to_string())?;
            let n: f64 = text
                .parse()
                .map_err(|_| format!("Cannot parse number '{text}'"))?;
            if !n.is_finite() {
                return Err(format!("Non-finite number '{text}'"));
            }
            Ok(Value::Number(n))
        }
    }
}

// ============================================================================
// Comprehensive Unit Tests (pure synthetic fixtures, zero third-party weights)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}

    fn synth_wavenet_json(input_ch: usize, activation: &str, level_adjust: f32) -> String {
        let res_ch = 2usize;
        let fw = 3usize;
        let dilations = [1usize, 2usize];
        let int_ch = if matches!(activation, "gated" | "softgated") {
            res_ch * 2
        } else {
            res_ch
        };
        let mut seed = 0x1234_5678u32;
        let mut next_w = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((seed >> 8) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.7
        };
        let fmt_arr = |v: &[f32]| -> String {
            let parts: Vec<String> = v.iter().map(|x| format!("{x:.7}")).collect();
            format!("[{}]", parts.join(","))
        };
        let mut vars = Vec::new();
        let w_in: Vec<f32> = (0..input_ch * res_ch).map(|_| next_w()).collect();
        let b_in: Vec<f32> = (0..res_ch).map(|_| next_w() * 0.1).collect();
        vars.push(format!(
            r#"{{"layer_idx":-1,"name":"W","data":{}}}"#,
            fmt_arr(&w_in)
        ));
        vars.push(format!(
            r#"{{"layer_idx":-1,"name":"b","data":{}}}"#,
            fmt_arr(&b_in)
        ));
        for l in 0..dilations.len() {
            let w_conv: Vec<f32> = (0..fw * res_ch * int_ch).map(|_| next_w()).collect();
            let b_conv: Vec<f32> = (0..int_ch).map(|_| next_w() * 0.1).collect();
            let w_out: Vec<f32> = (0..res_ch * res_ch).map(|_| next_w()).collect();
            let b_out: Vec<f32> = (0..res_ch).map(|_| next_w() * 0.1).collect();
            vars.push(format!(
                r#"{{"layer_idx":{l},"name":"W_conv","data":{}}}"#,
                fmt_arr(&w_conv)
            ));
            vars.push(format!(
                r#"{{"layer_idx":{l},"name":"b_conv","data":{}}}"#,
                fmt_arr(&b_conv)
            ));
            vars.push(format!(
                r#"{{"layer_idx":{l},"name":"W_out","data":{}}}"#,
                fmt_arr(&w_out)
            ));
            vars.push(format!(
                r#"{{"layer_idx":{l},"name":"b_out","data":{}}}"#,
                fmt_arr(&b_out)
            ));
        }
        let w_fin: Vec<f32> = (0..res_ch * dilations.len()).map(|_| next_w()).collect();
        let b_fin = vec![0.02f32];
        vars.push(format!(
            r#"{{"layer_idx":{},"name":"W","data":{}}}"#,
            dilations.len(),
            fmt_arr(&w_fin)
        ));
        vars.push(format!(
            r#"{{"layer_idx":{},"name":"b","data":{}}}"#,
            dilations.len(),
            fmt_arr(&b_fin)
        ));
        format!(
            r#"{{"name":"SynthWaveNet-{activation}","input_channels":{input_ch},"output_channels":1,"residual_channels":{res_ch},"filter_width":{fw},"activation":"{activation}","level_adjust":{level_adjust},"sample_rate":44100,"dilations":[1,2],"variables":[{}]}}"#,
            vars.join(",")
        )
    }

    fn synth_torch_rnn_json(unit_type: &str, in_size: usize, hidden: usize, skip: i32) -> String {
        let gate_mult = if unit_type == "GRU" { 3 } else { 4 };
        let mut seed = 0xCAFE_BABEu32;
        let mut next_w = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((seed >> 8) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.6
        };
        let fmt_1d = |v: &[f32]| -> String {
            format!(
                "[{}]",
                v.iter()
                    .map(|x| format!("{x:.7}"))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        };
        let fmt_2d = |rows: usize, cols: usize, next_val: &mut dyn FnMut() -> f32| -> String {
            let mut rs = Vec::with_capacity(rows);
            for _ in 0..rows {
                let row: Vec<f32> = (0..cols).map(|_| next_val()).collect();
                rs.push(fmt_1d(&row));
            }
            format!("[{}]", rs.join(","))
        };
        let w_ih = fmt_2d(gate_mult * hidden, in_size, &mut next_w);
        let w_hh = fmt_2d(gate_mult * hidden, hidden, &mut next_w);
        let b_ih: Vec<f32> = (0..gate_mult * hidden).map(|_| next_w() * 0.1).collect();
        let b_hh: Vec<f32> = (0..gate_mult * hidden).map(|_| next_w() * 0.1).collect();
        let lin_w = fmt_2d(1, hidden, &mut next_w);
        let lin_b = vec![0.03f32];
        format!(
            r#"{{"model_data":{{"name":"Synth{unit_type}","unit_type":"{unit_type}","input_size":{in_size},"hidden_size":{hidden},"output_size":1,"skip":{skip},"sample_rate":44100}},"state_dict":{{"rec.weight_ih_l0":{w_ih},"rec.weight_hh_l0":{w_hh},"rec.bias_ih_l0":{},"rec.bias_hh_l0":{},"lin.weight":{lin_w},"lin.bias":{}}}}}"#,
            fmt_1d(&b_ih),
            fmt_1d(&b_hh),
            fmt_1d(&lin_b)
        )
    }

    fn synth_rtneural_seq_json() -> String {
        r#"{
            "name": "SynthRTSeq",
            "sample_rate": 48000,
            "in_shape": [null, null, 1],
            "layers": [
                {"type": "dense", "activation": "tanh", "shape": [null, null, 2], "weights": [[[0.8, -0.6]], [0.05, -0.04]]},
                {"type": "conv1d", "activation": "relu", "shape": [null, null, 2], "kernel_size": [2], "dilation": [2], "groups": 1, "weights": [[[[0.4, -0.2], [0.1, 0.5]], [[0.3, 0.2], [-0.3, 0.6]]], [0.01, -0.02]]},
                {"type": "batchnorm", "activation": "", "shape": [null, null, 2], "epsilon": 0.001, "weights": [[1.1, 0.9], [0.02, -0.01], [0.1, -0.1], [0.5, 0.7]]},
                {"type": "prelu", "activation": "", "shape": [null, null, 2], "weights": [[[0.2, 0.3]]]},
                {"type": "gru", "activation": "tanh", "shape": [null, null, 2], "weights": [
                    [[0.2, -0.1, 0.3, 0.1, -0.2, 0.4], [-0.3, 0.2, 0.1, -0.2, 0.3, -0.1]],
                    [[0.1, 0.2, -0.1, 0.15, 0.2, -0.2], [-0.15, 0.1, 0.2, -0.1, 0.1, 0.25]],
                    [[0.01, -0.02, 0.03, 0.01, -0.01, 0.02], [-0.01, 0.02, -0.01, 0.02, 0.01, -0.02]]
                ]},
                {"type": "dense", "activation": "", "shape": [null, null, 1], "weights": [[[0.7], [-0.5]], [0.0]]}
            ]
        }"#.to_string()
    }

    #[test]
    fn traits_and_encode_decode_roundtrip() {
        assert_send_sync::<File>();
        assert_send::<Player>();

        let json = synth_wavenet_json(1, "gated", 1.5);
        let file = File::decode(5, json.as_bytes()).unwrap();
        assert_eq!(file.title(), "SynthWaveNet-gated");
        let cloned = file.clone();
        assert_eq!(cloned.title(), file.title());

        let encoded = file.encode();
        assert_eq!(&encoded[..4], b"GML1");
        let restored = File::decode(5, &encoded).unwrap();
        assert_eq!(restored.title(), "SynthWaveNet-gated");

        let mut p1 = file.prepare(5, 44_100.0).unwrap();
        let mut p2 = restored.prepare(5, 44_100.0).unwrap();
        for i in 0..64 {
            let x = [
                (i as f32 * 0.13).sin() * 0.4,
                (i as f32 * 0.19).cos() * 0.35,
            ];
            assert_eq!(p1.tick(x), p2.tick(x));
        }
    }

    #[test]
    fn open_from_disk_and_reject_hostile_inputs() {
        let dir = std::env::temp_dir().join(format!(
            "guitar_ml_unit_{}_{}",
            std::process::id(),
            0x9E37_79B9u32
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("blue_glass_capture.json");
        let raw = r#"{"input_channels":1,"output_channels":1,"residual_channels":1,"filter_width":1,"activation":"linear","dilations":[1],"variables":[{"layer_idx":-1,"name":"W","data":[1.0]},{"layer_idx":0,"name":"W_conv","data":[0.5]},{"layer_idx":1,"name":"W","data":[1.0]}]}"#;
        std::fs::write(&path, raw).unwrap();

        let file = File::open(5, &path).unwrap();
        assert_eq!(file.title(), "blue_glass_capture");
        let encoded = file.encode();
        // Encoded state must never embed the filesystem path.
        assert!(
            !String::from_utf8_lossy(&encoded).contains(dir.to_string_lossy().as_ref()),
            "encoded payload leaked directory path"
        );
        // Removing disk file must not affect decode or prepare.
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();

        let restored = File::decode(21, &encoded).unwrap();
        assert_eq!(restored.title(), "blue_glass_capture");
        let mut p = restored.prepare(21, 44_100.0).unwrap();
        p.update([0.5, 0.5, 0.5, 0.5], 57, 120.0);
        p.reset();
        p.midi([0xB0, 65, 127]); // DC blocker off for exact analytic gain check
        assert!((p.tick([0.4, -0.8])[0] - 0.2).abs() < 1e-6);
        assert!((p.tick([0.0, -0.8])[1] - (-0.4)).abs() < 1e-6);

        // Hostile / invalid inputs must fail cleanly.
        assert!(File::decode(5, b"").is_err());
        assert!(File::decode(5, b"not json").is_err());
        assert!(File::decode(999, raw.as_bytes()).is_err());
        assert!(File::decode(5, b"GML1\xff\xff\xff\xff").is_err());
        let deep = "[".repeat(100) + &"]".repeat(100);
        assert!(File::decode(5, deep.as_bytes()).is_err());
        let bad_rate = r#"{"input_channels":1,"output_channels":1,"residual_channels":1,"filter_width":1,"activation":"linear","sample_rate":999999,"dilations":[1],"variables":[{"layer_idx":-1,"name":"W","data":[1.0]},{"layer_idx":0,"name":"W_conv","data":[1.0]},{"layer_idx":1,"name":"W","data":[1.0]}]}"#;
        assert!(File::decode(5, bad_rate.as_bytes()).is_err());
        assert!(file.prepare(5, 4_000.0).is_err());
        assert!(file.prepare(5, 500_000.0).is_err());
        assert!(file.prepare(5, f32::NAN).is_err());
    }

    #[test]
    fn all_architectures_stereo_independence_reset_and_rates() {
        let models = [
            synth_wavenet_json(1, "gated", 0.0),
            synth_wavenet_json(2, "softgated", 1.25),
            synth_wavenet_json(1, "tanh", 0.0),
            synth_wavenet_json(1, "relu", 0.0),
            synth_torch_rnn_json("LSTM", 1, 6, 1),
            synth_torch_rnn_json("GRU", 2, 6, 0),
            synth_rtneural_seq_json(),
        ];

        for json in &models {
            let file = File::decode(21, json.as_bytes()).unwrap();
            for &rate in &[
                8_000.0f32, 22_050.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0, 384_000.0,
            ] {
                let mut p = file.prepare(21, rate).unwrap();
                let mut run1 = Vec::with_capacity(128);
                for i in 0..128 {
                    let l = (i as f32 * 0.17).sin() * 0.5;
                    let r = (i as f32 * 0.29 + 0.7).cos() * 0.4;
                    let y = p.tick([l, r]);
                    assert!(y[0].is_finite() && y[1].is_finite());
                    run1.push(y);
                }
                // True stereo: distinct inputs produce distinct L and R.
                assert!(run1.iter().any(|y| (y[0] - y[1]).abs() > 1e-5));

                // Deterministic bit-exact reset replay.
                p.reset();
                for i in 0..128 {
                    let l = (i as f32 * 0.17).sin() * 0.5;
                    let r = (i as f32 * 0.29 + 0.7).cos() * 0.4;
                    assert_eq!(p.tick([l, r]), run1[i]);
                }

                // Zero cross-bleed: silence on right while driving left.
                p.reset();
                let mut left_only = Vec::with_capacity(64);
                for i in 0..64 {
                    left_only.push(p.tick([(i as f32 * 0.21).sin() * 0.6, 0.0]));
                }
                p.reset();
                for i in 0..64 {
                    let y_zero = p.tick([0.0, 0.0]);
                    assert_eq!(left_only[i][1], y_zero[1]);
                }
            }
        }
    }

    #[test]
    fn all_four_macros_responsive_across_ids() {
        let uncond = synth_wavenet_json(1, "gated", 0.0);
        let cond = synth_torch_rnn_json("LSTM", 2, 6, 1);

        for (id, defaults) in [
            (5usize, [0.49f32, 0.36, 0.44, 0.51]),
            (21usize, [0.56f32, 0.36, 0.52, 0.62]),
            (94usize, [0.50f32, 0.54, 0.46, 0.49]),
        ] {
            for raw in [&uncond, &cond] {
                let file = File::decode(id, raw.as_bytes()).unwrap();
                let run = |knobs: [f32; 4]| -> Vec<[f32; 2]> {
                    let mut p = file.prepare(id, 48_000.0).unwrap();
                    p.update(knobs, 57, 120.0);
                    p.reset();
                    (0..256)
                        .map(|i| {
                            let t = i as f32 / 48_000.0;
                            let l =
                                (TAU * 180.0 * t).sin() * 0.35 + (TAU * 2_400.0 * t).sin() * 0.2;
                            let r =
                                (TAU * 220.0 * t).sin() * 0.3 + (TAU * 3_100.0 * t).sin() * 0.18;
                            p.tick([l, r])
                        })
                        .collect()
                };
                let base = run(defaults);
                for m in 0..4 {
                    let mut tweaked = defaults;
                    tweaked[m] = if defaults[m] < 0.5 { 0.95 } else { 0.05 };
                    let alt = run(tweaked);
                    let max_diff = base
                        .iter()
                        .zip(&alt)
                        .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff > 1e-4,
                        "Macro {m} unresponsive on id={id} (max_diff={max_diff})"
                    );
                }
            }
        }
    }

    #[test]
    fn dc_blocker_and_resampler_preserve_unity_signal() {
        // Identity linear WaveNet with DC bias = 0.35 at 44.1 kHz.
        let biased = r#"{"input_channels":1,"output_channels":1,"residual_channels":1,"filter_width":1,"activation":"linear","sample_rate":44100,"dilations":[1],"variables":[{"layer_idx":-1,"name":"W","data":[1.0]},{"layer_idx":0,"name":"W_conv","data":[1.0]},{"layer_idx":1,"name":"W","data":[1.0]},{"layer_idx":1,"name":"b","data":[0.35]}]}"#;
        let file = File::decode(5, biased.as_bytes()).unwrap();
        let mut p = file.prepare(5, 48_000.0).unwrap();
        p.update([0.5, 0.5, 0.5, 0.5], 57, 120.0);
        p.reset();
        let mut last = [0.0f32; 2];
        for _ in 0..8_000 {
            last = p.tick([0.0, 0.0]);
        }
        assert!(
            last[0].abs() < 1e-3 && last[1].abs() < 1e-3,
            "DC blocker failed to remove bias: {last:?}"
        );

        // Verify 440 Hz sine passes through 44.1k->48k and 44.1k->96k resamplers cleanly.
        let unity = r#"{"input_channels":1,"output_channels":1,"residual_channels":1,"filter_width":1,"activation":"linear","sample_rate":44100,"dilations":[1],"variables":[{"layer_idx":-1,"name":"W","data":[1.0]},{"layer_idx":0,"name":"W_conv","data":[1.0]},{"layer_idx":1,"name":"W","data":[1.0]}]}"#;
        let ufile = File::decode(5, unity.as_bytes()).unwrap();
        for &rate in &[48_000.0f32, 96_000.0, 22_050.0] {
            let mut up = ufile.prepare(5, rate).unwrap();
            up.update([0.5, 0.5, 0.5, 0.5], 57, 120.0);
            up.reset();
            let n = (rate * 0.05) as usize;
            let mut rms_in = 0.0f64;
            let mut rms_out = 0.0f64;
            for i in 0..n {
                let x = (TAU * 440.0 * i as f32 / rate).sin() * 0.5;
                let y = up.tick([x, x])[0];
                if i >= n / 2 {
                    rms_in += (x as f64) * (x as f64);
                    rms_out += (y as f64) * (y as f64);
                }
            }
            let ratio = (rms_out / rms_in).sqrt();
            assert!(
                (0.95..=1.05).contains(&ratio),
                "Resampler gain drift at {rate} Hz: ratio={ratio}"
            );
        }
    }

    #[test]
    fn stringified_wavenet_weights_and_stacked_torch_rnn() {
        // Real-world PedalNetRT / SmartGuitarAmp models often serialize weights as quoted strings.
        let quoted_wn = r#"{
            "input_channels": 1,
            "output_channels": 1,
            "residual_channels": 2,
            "filter_width": 2,
            "activation": "gated",
            "level_adjust": "2.0",
            "dilations": [1],
            "variables": [
                {"layer_idx": -1, "name": "W", "data": ["0.5", "-0.25"]},
                {"layer_idx": -1, "name": "b", "data": ["0.01", "-0.02"]},
                {"layer_idx": 0, "name": "W_conv", "data": ["0.1","0.2","-0.1","0.3","0.2","-0.2","0.15","-0.05","0.25","-0.1","0.05","0.2","-0.15","0.1","0.2","-0.25"]},
                {"layer_idx": 0, "name": "b_conv", "data": ["0.0","0.0","0.0","0.0"]},
                {"layer_idx": 0, "name": "W_out", "data": ["0.3","-0.1","0.2","0.4"]},
                {"layer_idx": 0, "name": "b_out", "data": ["0.0","0.0"]},
                {"layer_idx": 1, "name": "W", "data": ["0.6","-0.4"]},
                {"layer_idx": 1, "name": "b", "data": ["0.0"]}
            ]
        }"#;
        let file = File::decode(5, quoted_wn.as_bytes()).unwrap();
        let mut p = file.prepare(5, 44_100.0).unwrap();
        let y = p.tick([0.4, -0.3]);
        assert!(y[0].is_finite() && y[1].is_finite() && (y[0] - y[1]).abs() > 1e-4);

        // Stringified non-finite values must still be rejected.
        let bad_quoted = quoted_wn.replace("\"0.5\"", "\"NaN\"");
        assert!(File::decode(5, bad_quoted.as_bytes()).is_err());

        // Multi-layer (2-layer) PyTorch state_dict LSTM.
        let stacked_lstm = r#"{
            "model_data": {"unit_type": "LSTM", "input_size": 1, "hidden_size": 1, "output_size": 1, "skip": 1},
            "state_dict": {
                "rec.weight_ih_l0": [[0.4], [-0.3], [0.5], [0.2]],
                "rec.weight_hh_l0": [[0.1], [0.2], [-0.1], [0.15]],
                "rec.bias_ih_l0": [0.0, 0.0, 0.0, 0.0],
                "rec.bias_hh_l0": [0.0, 0.0, 0.0, 0.0],
                "rec.weight_ih_l1": [[0.3], [0.2], [-0.4], [0.5]],
                "rec.weight_hh_l1": [[-0.1], [0.1], [0.2], [-0.15]],
                "rec.bias_ih_l1": [0.0, 0.0, 0.0, 0.0],
                "rec.bias_hh_l1": [0.0, 0.0, 0.0, 0.0],
                "lin.weight": [[0.7]],
                "lin.bias": [0.0]
            }
        }"#;
        let lf = File::decode(21, stacked_lstm.as_bytes()).unwrap();
        let mut lp = lf.prepare(21, 48_000.0).unwrap();
        let mut max_stereo_diff = 0.0f32;
        for i in 0..16 {
            let out = lp.tick([
                0.35 * (i as f32 * 0.25).cos(),
                -0.2 * (i as f32 * 0.3).sin(),
            ]);
            assert!(out[0].is_finite() && out[1].is_finite());
            max_stereo_diff = max_stereo_diff.max((out[0] - out[1]).abs());
        }
        assert!(max_stereo_diff > 1e-4);
    }

    #[test]
    fn extreme_inputs_and_midi_stay_finite() {
        let file = File::decode(5, synth_wavenet_json(2, "gated", 2.0).as_bytes()).unwrap();
        let mut p = file.prepare(5, 48_000.0).unwrap();
        p.update([f32::NAN, f32::INFINITY, -5.0, 9.0], 255, f32::NAN);
        p.midi([0xB0, 1, 127]);
        p.midi([0xB0, 64, 127]);
        p.midi([0xB0, 74, 100]);
        p.midi([0xC0, 2, 0]);
        for &sample in &[
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e30,
            -1e30,
            1e-38,
            0.0,
        ] {
            let y = p.tick([sample, -sample]);
            assert!(
                y[0].is_finite() && y[1].is_finite(),
                "Non-finite output: {y:?}"
            );
        }
        p.midi([0xB0, 121, 0]);
        p.midi([0xB0, 123, 0]);
        assert!(p.tick([0.2, -0.2]).iter().all(|v| v.is_finite()));
    }
}
