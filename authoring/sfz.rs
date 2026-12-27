//! Independent clean-room SFZ 1.0/2.0 parser, self-contained bundle codec,
//! and real-time stereo polyphonic sampler for VST3 Atlas.
//!
//! Reference: SFZ Format Specification v1.0 & v2.0 (<https://sfzformat.com/>).
//! Dependencies: Rust `std` and `crate::clip_io::read_clip` only.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f32::consts::PI;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

const BUNDLE_MAGIC: &[u8; 8] = b"ASZF0001";
const BUNDLE_VERSION: u32 = 1;
const MAX_BUNDLE_BYTES: usize = 128 * 1024 * 1024;
const MAX_SFZ_TEXT_BYTES: usize = 4 * 1024 * 1024;
const MAX_TITLE_BYTES: usize = 256;
const MAX_INCLUDE_DEPTH: usize = 8;
const MAX_TOTAL_INCLUDES: usize = 64;
const MAX_DEFINES: usize = 512;
const MAX_REGIONS: usize = 4096;
const MAX_SAMPLES: usize = 2048;
const MAX_VOICES: usize = 64;
const MIN_HOST_RATE: f32 = 8_000.0;
const MAX_HOST_RATE: f32 = 384_000.0;
const DEFAULT_RELEASE_SECS: f32 = 0.015;
const DEFAULT_OFF_TIME_SECS: f32 = 0.006;
const ENV_FLOOR: f32 = 1e-5;

/// Immutable, cheaply cloneable SFZ instrument with embedded validated audio media.
#[derive(Clone)]
pub struct File {
    inner: Arc<Instrument>,
}

struct Instrument {
    title: String,
    normalized_sfz: String,
    raw_samples: Vec<Vec<u8>>,
    samples: Vec<SampleAsset>,
    regions: Vec<Region>,
    initial_cc: [u8; 128],
    sw_default: Option<u8>,
    polyphony: usize,
}

struct SampleAsset {
    frames: Arc<Vec<[f32; 2]>>,
    rate: f32,
    smpl_loop: Option<(usize, usize)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LoopMode {
    NoLoop,
    OneShot,
    LoopContinuous,
    LoopSustain,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LoopType {
    Forward,
    Backward,
    Alternate,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TriggerMode {
    Attack,
    Release,
    ReleaseKey,
    First,
    Legato,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OffMode {
    Fast,
    Normal,
    Time,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum XfCurve {
    Power,
    Gain,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FilterType {
    None,
    Lpf1p,
    Lpf2p,
    Lpf4p,
    Hpf1p,
    Hpf2p,
    Hpf4p,
    Bpf2p,
    Brf2p,
}

#[derive(Clone, Copy, Debug)]
struct CcXfade {
    cc: u8,
    in_lo: u8,
    in_hi: u8,
    out_lo: u8,
    out_hi: u8,
}

#[derive(Clone, Debug)]
struct Region {
    sample_idx: usize,
    offset: usize,
    offset_random: usize,
    offset_cc: Vec<(u8, f32)>,
    end: Option<usize>,
    reverse: bool,
    delay: f32,
    delay_random: f32,
    delay_samples: usize,
    loop_mode: LoopMode,
    loop_type: LoopType,
    loop_start: Option<usize>,
    loop_end: Option<usize>,
    loop_crossfade: f32,
    loop_count: Option<u32>,

    lokey: u8,
    hikey: u8,
    lovel: u8,
    hivel: u8,
    lochan: u8,
    hichan: u8,
    loprog: u8,
    hiprog: u8,
    lobend: i16,
    hibend: i16,
    lorand: f32,
    hirand: f32,
    seq_length: u16,
    seq_position: u16,
    cc_ranges: Vec<(u8, u8, u8)>,
    sw_lokey: Option<u8>,
    sw_hikey: Option<u8>,
    sw_last: Option<u8>,
    sw_down: Option<u8>,
    sw_up: Option<u8>,
    sw_previous: Option<u8>,
    trigger: TriggerMode,
    rt_decay: f32,

    xfin_lokey: u8,
    xfin_hikey: u8,
    xfout_lokey: u8,
    xfout_hikey: u8,
    xf_keycurve: XfCurve,
    xfin_lovel: u8,
    xfin_hivel: u8,
    xfout_lovel: u8,
    xfout_hivel: u8,
    xf_velcurve: XfCurve,
    xf_cc: Vec<CcXfade>,
    xf_cccurve: XfCurve,

    pitch_keycenter: i16,
    pitch_keytrack: f32,
    pitch_veltrack: f32,
    pitch_random: f32,
    transpose: f32,
    tune: f32,
    bend_up: f32,
    bend_down: f32,
    pitch_cc: Vec<(u8, f32)>,

    volume_db: f32,
    amplitude_pct: f32,
    amp_veltrack: f32,
    amp_keycenter: i16,
    amp_keytrack: f32,
    amp_random: f32,
    pan: f32,
    width: f32,
    position: f32,
    gain_cc: Vec<(u8, f32)>,
    amp_cc: Vec<(u8, f32)>,
    pan_cc: Vec<(u8, f32)>,
    gain_chanaft: f32,

    ampeg_delay: f32,
    ampeg_start: f32,
    ampeg_attack: f32,
    ampeg_hold: f32,
    ampeg_decay: f32,
    ampeg_sustain: f32,
    ampeg_release: f32,
    ampeg_vel2delay: f32,
    ampeg_vel2attack: f32,
    ampeg_vel2hold: f32,
    ampeg_vel2decay: f32,
    ampeg_vel2sustain: f32,
    ampeg_vel2release: f32,
    ampeg_attack_cc: Vec<(u8, f32)>,
    ampeg_decay_cc: Vec<(u8, f32)>,
    ampeg_sustain_cc: Vec<(u8, f32)>,
    ampeg_release_cc: Vec<(u8, f32)>,

    fil_type: FilterType,
    cutoff: Option<f32>,
    resonance_db: f32,
    fil_keycenter: i16,
    fil_keytrack: f32,
    fil_veltrack: f32,
    cutoff_cc: Vec<(u8, f32)>,
    resonance_cc: Vec<(u8, f32)>,
    cutoff_chanaft: f32,
    fileg_attack: f32,
    fileg_decay: f32,
    fileg_sustain: f32,
    fileg_release: f32,
    fileg_depth: f32,

    pitchlfo_freq: f32,
    pitchlfo_depth: f32,
    pitchlfo_depth_cc1: f32,
    pitchlfo_depth_chanaft: f32,
    pitchlfo_delay: f32,
    pitchlfo_fade: f32,
    amplfo_freq: f32,
    amplfo_depth: f32,
    amplfo_depth_cc1: f32,
    amplfo_delay: f32,
    amplfo_fade: f32,
    fillfo_freq: f32,
    fillfo_depth: f32,
    fillfo_depth_cc1: f32,
    fillfo_delay: f32,
    fillfo_fade: f32,

    group: u32,
    off_by: u32,
    off_mode: OffMode,
    off_time: f32,
    polyphony: u16,
    note_polyphony: u16,
}

impl File {
    /// Open an external `.sfz` instrument file and load all referenced relative WAV/AIFF
    /// samples strictly inside the instrument's canonicalized directory tree.
    pub fn open(_id: usize, path: &Path) -> Result<Self, String> {
        let sfz_canon = fs::canonicalize(path)
            .map_err(|_| "Could not resolve SFZ instrument path".to_string())?;
        let meta = fs::metadata(&sfz_canon)
            .map_err(|_| "Could not inspect SFZ instrument file".to_string())?;
        if !meta.is_file() {
            return Err("SFZ path must be a regular file".into());
        }
        let ext = sfz_canon
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if ext != "sfz" {
            return Err("Select an .sfz instrument file".into());
        }
        let root_canon = sfz_canon
            .parent()
            .ok_or_else(|| "SFZ instrument has no parent directory".to_string())?
            .canonicalize()
            .map_err(|_| "Could not resolve SFZ instrument directory".to_string())?;

        let title = sanitize_title(
            sfz_canon
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("SFZ Instrument"),
        );

        let mut include_count = 0usize;
        let mut active_stack = HashSet::new();
        let expanded = load_and_expand_sfz(
            &sfz_canon,
            &root_canon,
            0,
            &mut include_count,
            &mut active_stack,
        )?;
        let expanded = expand_defines(&expanded)?;

        let events = tokenize_sfz(&expanded)?;
        let mut default_path = String::new();
        let mut canonical_to_id: HashMap<PathBuf, usize> = HashMap::new();
        let mut raw_samples: Vec<Vec<u8>> = Vec::new();
        let mut samples: Vec<SampleAsset> = Vec::new();
        let mut normalized = String::new();
        let mut total_audio_bytes = 0usize;
        let mut in_control = false;

        for event in events {
            match event {
                Token::Header(h) => {
                    in_control = h == "control";
                    normalized.push('<');
                    normalized.push_str(&h);
                    normalized.push_str(">\n");
                }
                Token::Opcode(key, val) => {
                    if in_control && key == "default_path" {
                        default_path = validate_relative_subpath(&val)?;
                        continue;
                    }
                    if key == "sample" {
                        let resolved = resolve_sample_path(&root_canon, &default_path, &val)?;
                        let idx = if let Some(&existing) = canonical_to_id.get(&resolved) {
                            existing
                        } else {
                            if samples.len() >= MAX_SAMPLES {
                                return Err("SFZ exceeds maximum sample count".into());
                            }
                            let remaining = MAX_BUNDLE_BYTES
                                .saturating_sub(total_audio_bytes)
                                .saturating_sub(normalized.len())
                                .saturating_sub(4096);
                            let raw = read_bounded_file(&resolved, remaining)?;
                            let (frames, rate) = crate::clip_io::read_clip(&raw)
                                .map_err(|e| format!("Invalid SFZ sample audio: {e}"))?;
                            let smpl_loop = parse_wav_smpl_loop(&raw, frames.len());
                            total_audio_bytes = total_audio_bytes
                                .checked_add(raw.len())
                                .ok_or_else(|| "Bundle size overflow".to_string())?;
                            if total_audio_bytes > MAX_BUNDLE_BYTES {
                                return Err("SFZ instrument exceeds 128 MiB limit".into());
                            }
                            let id_idx = samples.len();
                            canonical_to_id.insert(resolved, id_idx);
                            raw_samples.push(raw);
                            samples.push(SampleAsset {
                                frames,
                                rate,
                                smpl_loop,
                            });
                            id_idx
                        };
                        normalized.push_str("sample=@");
                        normalized.push_str(&idx.to_string());
                        normalized.push('\n');
                    } else {
                        normalized.push_str(&key);
                        normalized.push('=');
                        normalized.push_str(&val);
                        normalized.push('\n');
                    }
                }
            }
            if normalized.len() > MAX_SFZ_TEXT_BYTES {
                return Err("Normalized SFZ exceeds 4 MiB limit".into());
            }
        }

        let instrument = build_instrument(title, normalized, raw_samples, samples)?;
        let encoded_len = estimate_bundle_size(&instrument)?;
        if encoded_len > MAX_BUNDLE_BYTES {
            return Err("Encoded SFZ bundle exceeds 128 MiB limit".into());
        }
        Ok(Self {
            inner: Arc::new(instrument),
        })
    }

    /// Encode this SFZ instrument and all embedded audio media into a self-contained,
    /// checksummed binary bundle containing no host filesystem paths.
    pub fn encode(&self) -> Vec<u8> {
        let inst = &self.inner;
        let title_bytes = inst.title.as_bytes();
        let sfz_bytes = inst.normalized_sfz.as_bytes();
        let total = estimate_bundle_size(inst).unwrap_or(0);
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(BUNDLE_MAGIC);
        out.extend_from_slice(&0u32.to_le_bytes()); // CRC32 placeholder
        out.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
        out.extend_from_slice(&(title_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(title_bytes);
        out.extend_from_slice(&(sfz_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(sfz_bytes);
        out.extend_from_slice(&(inst.raw_samples.len() as u32).to_le_bytes());
        for raw in &inst.raw_samples {
            out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            out.extend_from_slice(raw);
        }
        let crc = crc32(&out[12..]);
        out[8..12].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decode a previously encoded SFZ bundle without performing any filesystem I/O.
    pub fn decode(_id: usize, bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_BUNDLE_BYTES {
            return Err("SFZ bundle exceeds 128 MiB limit".into());
        }
        if bytes.len() < 28 {
            return Err("Truncated SFZ bundle".into());
        }
        if &bytes[0..8] != BUNDLE_MAGIC {
            return Err("Invalid SFZ bundle header".into());
        }
        let expected_crc = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let actual_crc = crc32(&bytes[12..]);
        if expected_crc != actual_crc {
            return Err("SFZ bundle checksum mismatch".into());
        }
        let mut cur = 12usize;
        let version = read_u32_le(bytes, &mut cur)?;
        if version != BUNDLE_VERSION {
            return Err("Unsupported SFZ bundle version".into());
        }
        let title_len = read_u32_le(bytes, &mut cur)? as usize;
        if title_len > MAX_TITLE_BYTES {
            return Err("SFZ bundle title too long".into());
        }
        let title_slice = read_slice(bytes, &mut cur, title_len)?;
        let title_raw = std::str::from_utf8(title_slice)
            .map_err(|_| "Invalid UTF-8 in SFZ bundle title".to_string())?;
        let title = sanitize_title(title_raw);

        let sfz_len = read_u32_le(bytes, &mut cur)? as usize;
        if sfz_len > MAX_SFZ_TEXT_BYTES {
            return Err("Embedded SFZ text too large".into());
        }
        let sfz_slice = read_slice(bytes, &mut cur, sfz_len)?;
        let sfz_text = std::str::from_utf8(sfz_slice)
            .map_err(|_| "Invalid UTF-8 in embedded SFZ text".to_string())?
            .to_string();

        // Embedded SFZ text must never contain directives (zero I/O guarantee).
        for line in sfz_text.lines() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("#include") || trimmed.starts_with("#define") {
                return Err("Directives are not allowed in embedded SFZ bundle".into());
            }
        }

        let sample_count = read_u32_le(bytes, &mut cur)? as usize;
        if sample_count == 0 || sample_count > MAX_SAMPLES {
            return Err("Invalid SFZ bundle sample count".into());
        }
        let mut raw_samples = Vec::with_capacity(sample_count);
        let mut samples = Vec::with_capacity(sample_count);
        for _ in 0..sample_count {
            let len = read_u32_le(bytes, &mut cur)? as usize;
            let raw = read_slice(bytes, &mut cur, len)?;
            let (frames, rate) = crate::clip_io::read_clip(raw)
                .map_err(|e| format!("Invalid embedded SFZ sample: {e}"))?;
            let smpl_loop = parse_wav_smpl_loop(raw, frames.len());
            raw_samples.push(raw.to_vec());
            samples.push(SampleAsset {
                frames,
                rate,
                smpl_loop,
            });
        }
        if cur != bytes.len() {
            return Err("Unexpected trailing data in SFZ bundle".into());
        }

        let instrument = build_instrument(title, sfz_text, raw_samples, samples)?;
        Ok(Self {
            inner: Arc::new(instrument),
        })
    }

    /// Prepare a live, real-time-safe stereo polyphonic sampler for the given Atlas device ID
    /// and host sample rate (8 kHz – 384 kHz).
    pub fn prepare(&self, id: usize, rate: f32) -> Result<Player, String> {
        let host_rate = if rate.is_finite() {
            rate.clamp(MIN_HOST_RATE, MAX_HOST_RATE)
        } else {
            48_000.0
        };
        let mut player = Player {
            id,
            host_rate,
            instrument: Arc::clone(&self.inner),
            voices: Box::new([Voice::inactive(); MAX_VOICES]),
            knobs: default_knobs_for_id(id),
            panel_key: 60,
            bpm: 120.0,
            cc: self.inner.initial_cc,
            program: [0; 16],
            pitch_bend: [0.0; 16],
            channel_pressure: [0; 16],
            sustain: [false; 16],
            sostenuto: [false; 16],
            soft_pedal: [false; 16],
            key_down: [false; 128],
            key_vel: [0; 128],
            key_held_secs: [0.0; 128],
            held_count: 0,
            rr_counters: [0; 128],
            sw_last: self.inner.sw_default,
            last_note: None,
            trigger_counter: 0,
            age_counter: 0,
            rng_state: 0x5EED_CAFE_u32 ^ (id as u32).wrapping_mul(0x9E37_79B9),
        };
        player.reset();
        Ok(player)
    }

    /// Human-readable instrument title (derived from the `.sfz` filename stem).
    pub fn title(&self) -> String {
        self.inner.title.clone()
    }
}

/// Real-time polyphonic stereo SFZ playback engine (`Send`, zero heap alloc/free in audio methods).
pub struct Player {
    id: usize,
    host_rate: f32,
    instrument: Arc<Instrument>,
    voices: Box<[Voice; MAX_VOICES]>,
    knobs: [f32; 4],
    panel_key: u8,
    bpm: f32,
    cc: [u8; 128],
    program: [u8; 16],
    pitch_bend: [f32; 16],
    channel_pressure: [u8; 16],
    sustain: [bool; 16],
    sostenuto: [bool; 16],
    soft_pedal: [bool; 16],
    key_down: [bool; 128],
    key_vel: [u8; 128],
    key_held_secs: [f32; 128],
    held_count: u16,
    rr_counters: [u16; 128],
    sw_last: Option<u8>,
    last_note: Option<u8>,
    trigger_counter: u64,
    age_counter: u64,
    rng_state: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EnvStage {
    Delay,
    Attack,
    Hold,
    Decay,
    Sustain,
    Release,
    Choke,
    Done,
}

#[derive(Clone, Copy)]
struct SvfState {
    ic1: [f32; 2],
    ic2: [f32; 2],
    ic1_b: [f32; 2],
    ic2_b: [f32; 2],
}

impl SvfState {
    const fn zero() -> Self {
        Self {
            ic1: [0.0; 2],
            ic2: [0.0; 2],
            ic1_b: [0.0; 2],
            ic2_b: [0.0; 2],
        }
    }
}

#[derive(Clone, Copy)]
struct Voice {
    active: bool,
    region_idx: usize,
    sample_idx: usize,
    channel: u8,
    note: u8,
    velocity: u8,
    trigger_id: u64,
    age: u64,
    group: u32,
    off_by: u32,
    off_mode: OffMode,
    off_time: f32,

    delay_frames: u32,
    pos: f64,
    start_frame: usize,
    end_frame: usize,
    loop_start: usize,
    loop_end: usize,
    loop_mode: LoopMode,
    loop_type: LoopType,
    loop_xfade_frames: f64,
    loop_count_left: u32,
    has_loop_count: bool,
    reverse: bool,
    ping_dir: f64,
    looping_active: bool,

    base_cents: f32,
    sample_rate_ratio: f64,
    base_gain: f32,
    pan: f32,
    width: f32,
    drift_phase: f32,
    drift_rate: f32,

    released: bool,
    sustain_held: bool,
    sostenuto_held: bool,

    env_stage: EnvStage,
    env_level: f32,
    env_timer: f32,
    env_delay: f32,
    env_start: f32,
    env_attack: f32,
    env_hold: f32,
    env_decay: f32,
    env_sustain: f32,
    env_release: f32,

    fileg_stage: EnvStage,
    fileg_level: f32,
    fileg_attack: f32,
    fileg_decay: f32,
    fileg_sustain: f32,
    fileg_release: f32,

    lfo_age: f32,
    pitch_lfo_phase: f32,
    amp_lfo_phase: f32,
    fil_lfo_phase: f32,

    svf: SvfState,
    damp_lp: [f32; 2],
}

impl Voice {
    const fn inactive() -> Self {
        Self {
            active: false,
            region_idx: 0,
            sample_idx: 0,
            channel: 0,
            note: 0,
            velocity: 0,
            trigger_id: 0,
            age: 0,
            group: 0,
            off_by: 0,
            off_mode: OffMode::Fast,
            off_time: DEFAULT_OFF_TIME_SECS,
            delay_frames: 0,
            pos: 0.0,
            start_frame: 0,
            end_frame: 0,
            loop_start: 0,
            loop_end: 0,
            loop_mode: LoopMode::NoLoop,
            loop_type: LoopType::Forward,
            loop_xfade_frames: 0.0,
            loop_count_left: 0,
            has_loop_count: false,
            reverse: false,
            ping_dir: 1.0,
            looping_active: false,
            base_cents: 0.0,
            sample_rate_ratio: 1.0,
            base_gain: 1.0,
            pan: 0.0,
            width: 1.0,
            drift_phase: 0.0,
            drift_rate: 1.7,
            released: false,
            sustain_held: false,
            sostenuto_held: false,
            env_stage: EnvStage::Done,
            env_level: 0.0,
            env_timer: 0.0,
            env_delay: 0.0,
            env_start: 0.0,
            env_attack: 0.0,
            env_hold: 0.0,
            env_decay: 0.0,
            env_sustain: 1.0,
            env_release: DEFAULT_RELEASE_SECS,
            fileg_stage: EnvStage::Done,
            fileg_level: 0.0,
            fileg_attack: 0.0,
            fileg_decay: 0.0,
            fileg_sustain: 1.0,
            fileg_release: DEFAULT_RELEASE_SECS,
            lfo_age: 0.0,
            pitch_lfo_phase: 0.0,
            amp_lfo_phase: 0.0,
            fil_lfo_phase: 0.0,
            svf: SvfState::zero(),
            damp_lp: [0.0; 2],
        }
    }
}

#[derive(Clone, Copy)]
struct MacroControls {
    vel_sensitivity: f32,   // 0.0 = flat/fixed, 1.0 = full dynamic, >1.0 = accented
    start_offset_frac: f32, // 0.0..0.75 additional start offset
    tune_semitones: f32,    // -12.0..+12.0
    decay_scale: f32,       // multiplier on decay/release
    attack_add_secs: f32,   // additional attack time
    release_scale: f32,     // multiplier on release
    reverse_mix: f32,       // 0.0 = forward, 1.0 = reverse
    stack_amount: f32,      // 0.0..1.0 detuned stereo double
    drift_cents: f32,       // 0.0..35.0 LFO pitch drift
    humanize: f32,          // 0.0..1.0 per-hit micro-variation
    bank_shift: i8,         // key shift for pad banks (ID 138)
    choke_tightness: f32,   // 0.0..1.0 choke release tightening
    choke_all: bool,        // true when pad choke knob >= 0.85
    upper_rank: f32,        // 0.0..1.0 octave-up harmonic layer (ID 81)
    body_warmth: f32,       // 0.0..1.0 octave-down / sustain body (ID 81)
    damp_amount: f32,       // 0.0..1.0 lowpass damping (ID 81)
    stereo_width: f32,      // 0.0..2.0 stereo width multiplier (ID 88, 110)
    motion_depth: f32,      // 0.0..1.0 filter/pitch motion (ID 110)
}

impl Player {
    /// Handle one 3-byte MIDI channel/system message (allocation-free, panic-free).
    pub fn midi(&mut self, msg: [u8; 3]) {
        let status = msg[0];
        let d1 = msg[1] & 0x7F;
        let d2 = msg[2] & 0x7F;

        if status == 0xFC {
            // MIDI Stop: silence voices cleanly without reallocating.
            self.all_notes_off_all_channels(true);
            return;
        }
        if status >= 0xF0 {
            return;
        }

        let kind = status & 0xF0;
        let ch = (status & 0x0F) as usize;
        match kind {
            0x90 => {
                if d2 == 0 {
                    self.handle_note_off(ch, d1);
                } else {
                    self.handle_note_on(ch, d1, d2);
                }
            }
            0x80 => {
                self.handle_note_off(ch, d1);
            }
            0xB0 => {
                self.handle_cc(ch, d1, d2);
            }
            0xC0 => {
                self.program[ch] = d1;
            }
            0xD0 => {
                self.channel_pressure[ch] = d1;
            }
            0xE0 => {
                let raw = ((d2 as i32) << 7) | (d1 as i32);
                self.pitch_bend[ch] = ((raw - 8192) as f32 / 8192.0).clamp(-1.0, 1.0);
            }
            _ => {}
        }
    }

    /// Update the 4 normalized macro knobs, panel key, and host BPM (allocation-free).
    pub fn update(&mut self, knobs: [f32; 4], key: u8, bpm: f32) {
        let defaults = default_knobs_for_id(self.id);
        for i in 0..4 {
            self.knobs[i] = if knobs[i].is_finite() {
                knobs[i].clamp(0.0, 1.0)
            } else {
                defaults[i]
            };
        }
        self.panel_key = key.min(127);
        self.bpm = if bpm.is_finite() {
            bpm.clamp(20.0, 400.0)
        } else {
            120.0
        };
    }

    /// Render one stereo output frame at the prepared host sample rate (allocation-free).
    pub fn tick(&mut self, _input: [f32; 2]) -> [f32; 2] {
        let dt = 1.0 / self.host_rate;
        // Track held note durations for rt_decay release triggers.
        if self.held_count > 0 {
            for k in 0..128 {
                if self.key_down[k] {
                    self.key_held_secs[k] = (self.key_held_secs[k] + dt).min(60.0);
                }
            }
        }

        let macros = self.macros();
        let cc7_gain = (self.cc[7] as f32 / 127.0).powi(2);
        let cc11_gain = (self.cc[11] as f32 / 127.0).powi(2);
        let cc10_pan = (self.cc[10] as f32 - 64.0) / 64.0;
        let global_vol = cc7_gain * cc11_gain;

        let mut sum = [0.0f32; 2];

        for v_idx in 0..MAX_VOICES {
            if !self.voices[v_idx].active {
                continue;
            }
            let frame = self.render_voice(v_idx, dt, &macros, global_vol, cc10_pan);
            sum[0] += frame[0];
            sum[1] += frame[1];
        }

        [
            if sum[0].is_finite() {
                sum[0].clamp(-1.0, 1.0)
            } else {
                0.0
            },
            if sum[1].is_finite() {
                sum[1].clamp(-1.0, 1.0)
            } else {
                0.0
            },
        ]
    }

    /// Silence all voices and reset controller/keyswitch/RR state (allocation-free).
    pub fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            *v = Voice::inactive();
        }
        self.cc = self.instrument.initial_cc;
        self.program = [0; 16];
        self.pitch_bend = [0.0; 16];
        self.channel_pressure = [0; 16];
        self.sustain = [false; 16];
        self.sostenuto = [false; 16];
        self.soft_pedal = [false; 16];
        self.key_down = [false; 128];
        self.key_vel = [0; 128];
        self.key_held_secs = [0.0; 128];
        self.held_count = 0;
        self.rr_counters = [0; 128];
        self.sw_last = self.instrument.sw_default;
        self.last_note = None;
        self.trigger_counter = 0;
        self.age_counter = 0;
    }

    fn macros(&self) -> MacroControls {
        let [a, b, c, d] = self.knobs;
        let mut m = MacroControls {
            vel_sensitivity: 1.0,
            start_offset_frac: 0.0,
            tune_semitones: 0.0,
            decay_scale: 1.0,
            attack_add_secs: 0.0,
            release_scale: 1.0,
            reverse_mix: 0.0,
            stack_amount: 0.0,
            drift_cents: 0.0,
            humanize: 0.0,
            bank_shift: 0,
            choke_tightness: 0.5,
            choke_all: false,
            upper_rank: 0.0,
            body_warmth: 0.0,
            damp_amount: 0.0,
            stereo_width: 1.0,
            motion_depth: 0.0,
        };
        match self.id {
            // ID 8: Splice deck (shortcircuit-xt) — Offset, Speed, Gate, Reverse
            8 => {
                m.start_offset_frac = a * 0.75;
                m.tune_semitones = (b - 0.5) * 24.0;
                m.decay_scale = 0.15 + c * 1.5;
                m.release_scale = 0.15 + c * 1.5;
                m.reverse_mix = d;
            }
            // ID 24: Layer bank (KONTRA) — Velocity, Tune, Stack, Decay
            24 => {
                m.vel_sensitivity = 0.25 + a * 1.15;
                m.tune_semitones = (b - 0.5) * 24.0;
                m.stack_amount = c;
                let ds = exp_scale(d, 0.15, 4.0);
                m.decay_scale = ds;
                m.release_scale = ds;
            }
            // ID 25: Turning point (Just-a-Sample) — Tune, Drift, Attack, Release
            25 => {
                m.tune_semitones = (a - 0.5) * 24.0;
                m.drift_cents = b * 35.0;
                m.attack_add_secs = c * c * 1.2;
                m.release_scale = exp_scale(d, 0.12, 6.0);
            }
            // ID 81: Rank sampler (FluidSynthPlugin) — Tune, Upper, Body, Damp
            81 => {
                m.tune_semitones = (a - 0.5) * 24.0;
                m.upper_rank = b;
                m.body_warmth = c;
                m.damp_amount = d;
            }
            // ID 83: Strike layers (DrumCraker) — Velocity, Pitch, Humanize, Decay
            83 => {
                m.vel_sensitivity = 0.2 + a * 1.2;
                m.tune_semitones = (b - 0.5) * 24.0;
                m.humanize = c;
                let ds = exp_scale(d, 0.15, 3.5);
                m.decay_scale = ds;
                m.release_scale = ds;
            }
            // ID 88: Cloud window (HISSTools_Granular) — Tune, Drift, Width, Shape
            88 => {
                m.tune_semitones = (a - 0.5) * 24.0;
                m.drift_cents = b * 30.0;
                m.humanize = b * 0.5;
                m.stereo_width = 0.2 + c * 1.8;
                let swell = (d - 0.5).max(0.0);
                m.attack_add_secs = swell * swell * 0.8;
                m.release_scale = exp_scale(d, 0.25, 4.0);
            }
            // ID 110: Prism hold (SpectralPrism) — Position, Tune, Spread, Motion
            110 => {
                m.start_offset_frac = a * a * 0.75;
                m.tune_semitones = (b - 0.5) * 24.0;
                m.stereo_width = 0.5 + c * 1.5;
                m.stack_amount = c * 0.5;
                m.motion_depth = d;
            }
            // ID 138: Eight pads (basic-sampler-vst) — Bank, Tune, Choke, Velocity
            138 => {
                m.bank_shift = ((a * 3.0).floor() as i8) * 8;
                m.tune_semitones = (b - 0.5) * 24.0;
                m.choke_tightness = c;
                m.choke_all = c >= 0.85;
                m.vel_sensitivity = d * 1.25;
            }
            // ID 47 (Zone player / sfizz-ui) and default — Velocity, Start, Tune, Decay
            _ => {
                m.vel_sensitivity = 0.2 + a * 1.15;
                m.start_offset_frac = b * b * 0.5;
                m.tune_semitones = (c - 0.5) * 24.0;
                let ds = exp_scale(d, 0.15, 4.0);
                m.decay_scale = ds;
                m.release_scale = ds;
            }
        }
        m
    }

    fn next_rand(&mut self) -> f32 {
        next_rand_state(&mut self.rng_state)
    }

    fn handle_cc(&mut self, ch: usize, cc: u8, val: u8) {
        self.cc[cc as usize] = val;
        match cc {
            64 => {
                let down = val >= 64;
                if self.sustain[ch] && !down {
                    self.sustain[ch] = false;
                    self.release_sustain_voices(ch);
                } else {
                    self.sustain[ch] = down;
                }
            }
            66 => {
                let down = val >= 64;
                if !self.sostenuto[ch] && down {
                    self.sostenuto[ch] = true;
                    for v in self.voices.iter_mut() {
                        if v.active && v.channel as usize == ch && !v.released {
                            v.sostenuto_held = true;
                        }
                    }
                } else if self.sostenuto[ch] && !down {
                    self.sostenuto[ch] = false;
                    for v in self.voices.iter_mut() {
                        if v.active && v.channel as usize == ch && v.sostenuto_held {
                            v.sostenuto_held = false;
                            if !self.key_down[v.note as usize] && !self.sustain[ch] {
                                begin_voice_release(v);
                            }
                        }
                    }
                }
            }
            67 => {
                self.soft_pedal[ch] = val >= 64;
            }
            120 => {
                // All Sound Off
                self.all_notes_off_channel(ch, true);
            }
            121 => {
                // Reset All Controllers
                self.cc = self.instrument.initial_cc;
                self.pitch_bend[ch] = 0.0;
                self.channel_pressure[ch] = 0;
                if self.sustain[ch] {
                    self.sustain[ch] = false;
                    self.release_sustain_voices(ch);
                }
                self.sostenuto[ch] = false;
                self.soft_pedal[ch] = false;
            }
            123 => {
                // All Notes Off
                self.all_notes_off_channel(ch, false);
            }
            _ => {}
        }
    }

    fn all_notes_off_channel(&mut self, ch: usize, immediate: bool) {
        self.sustain[ch] = false;
        self.sostenuto[ch] = false;
        for v in self.voices.iter_mut() {
            if v.active && v.channel as usize == ch {
                if immediate {
                    v.active = false;
                    v.env_stage = EnvStage::Done;
                } else {
                    v.sustain_held = false;
                    v.sostenuto_held = false;
                    begin_voice_release(v);
                }
            }
        }
    }

    fn all_notes_off_all_channels(&mut self, immediate: bool) {
        for ch in 0..16 {
            self.all_notes_off_channel(ch, immediate);
        }
        self.key_down = [false; 128];
        self.held_count = 0;
    }

    fn release_sustain_voices(&mut self, ch: usize) {
        // First collect notes that were waiting on sustain to trigger release regions.
        let mut released_notes = [false; 128];
        let mut released_vels = [0u8; 128];
        let mut released_held = [0.0f32; 128];

        for v in self.voices.iter_mut() {
            if v.active && v.channel as usize == ch && v.sustain_held {
                v.sustain_held = false;
                if !v.sostenuto_held {
                    let n = v.note as usize;
                    released_notes[n] = true;
                    released_vels[n] = v.velocity;
                    released_held[n] = self.key_held_secs[n];
                    begin_voice_release(v);
                }
            }
        }
        for n in 0..128 {
            if released_notes[n] {
                self.trigger_release_regions(
                    ch,
                    n as u8,
                    released_vels[n],
                    released_held[n],
                    false,
                );
            }
        }
    }

    fn handle_note_on(&mut self, ch: usize, raw_note: u8, vel: u8) {
        let macros = self.macros();
        let note = (raw_note as i16 + macros.bank_shift as i16).clamp(0, 127) as u8;

        // Check if this key updates any region's keyswitch range.
        for r in &self.instrument.regions {
            if let (Some(lo), Some(hi)) = (r.sw_lokey, r.sw_hikey) {
                if note >= lo && note <= hi {
                    self.sw_last = Some(note);
                    break;
                }
            }
        }

        let was_any_held = self.held_count > 0;
        let prev_note = self.last_note;

        if !self.key_down[note as usize] {
            self.key_down[note as usize] = true;
            self.held_count = self.held_count.saturating_add(1);
        }
        self.key_vel[note as usize] = vel;
        self.key_held_secs[note as usize] = 0.0;

        // Single random draw per note-on so mutually exclusive lorand/hirand layers match cleanly.
        let rand_draw = self.next_rand();
        let rr_step = self.rr_counters[note as usize];
        self.rr_counters[note as usize] = rr_step.wrapping_add(1);

        let bend_i16 = (self.pitch_bend[ch] * 8191.0).round() as i16;
        let prog = self.program[ch];
        let region_count = self.instrument.regions.len();

        self.trigger_counter = self.trigger_counter.wrapping_add(1);
        let trig_id = self.trigger_counter;
        let mut triggered_any = false;
        for r_idx in 0..region_count {
            let matches = {
                let r = &self.instrument.regions[r_idx];
                let trig_ok = match r.trigger {
                    TriggerMode::Attack => true,
                    TriggerMode::First => !was_any_held,
                    TriggerMode::Legato => was_any_held,
                    TriggerMode::Release | TriggerMode::ReleaseKey => false,
                };
                trig_ok
                    && self.region_matches(
                        r, ch, note, vel, prog, bend_i16, rand_draw, rr_step, prev_note,
                    )
            };
            if matches {
                self.spawn_voice(r_idx, ch, note, vel, 0.0, trig_id, &macros);
                triggered_any = true;
            }
        }

        if triggered_any {
            self.last_note = Some(note);
        }
    }

    fn handle_note_off(&mut self, ch: usize, raw_note: u8) {
        let macros = self.macros();
        let note = (raw_note as i16 + macros.bank_shift as i16).clamp(0, 127) as u8;
        let vel = self.key_vel[note as usize].max(1);
        let held_secs = self.key_held_secs[note as usize];

        if self.key_down[note as usize] {
            self.key_down[note as usize] = false;
            self.held_count = self.held_count.saturating_sub(1);
        }

        let sustain_down = self.sustain[ch];
        for v in self.voices.iter_mut() {
            if v.active && v.channel as usize == ch && v.note == note && !v.released {
                if v.loop_mode == LoopMode::OneShot {
                    continue;
                }
                if sustain_down {
                    v.sustain_held = true;
                } else if !v.sostenuto_held {
                    begin_voice_release(v);
                }
            }
        }

        // Trigger release_key immediately; trigger release when sustain is not held.
        self.trigger_release_regions(ch, note, vel, held_secs, true);
        if !sustain_down {
            self.trigger_release_regions(ch, note, vel, held_secs, false);
        }
    }

    fn trigger_release_regions(
        &mut self,
        ch: usize,
        note: u8,
        vel: u8,
        held_secs: f32,
        key_only: bool,
    ) {
        let macros = self.macros();
        let rand_draw = self.next_rand();
        let rr_step = self.rr_counters[note as usize];
        let bend_i16 = (self.pitch_bend[ch] * 8191.0).round() as i16;
        let prog = self.program[ch];
        let prev_note = self.last_note;
        let region_count = self.instrument.regions.len();

        self.trigger_counter = self.trigger_counter.wrapping_add(1);
        let trig_id = self.trigger_counter;
        for r_idx in 0..region_count {
            let matches = {
                let r = &self.instrument.regions[r_idx];
                let trig_ok = if key_only {
                    r.trigger == TriggerMode::ReleaseKey
                } else {
                    r.trigger == TriggerMode::Release
                };
                trig_ok
                    && self.region_matches(
                        r, ch, note, vel, prog, bend_i16, rand_draw, rr_step, prev_note,
                    )
            };
            if matches {
                self.spawn_voice(r_idx, ch, note, vel, held_secs, trig_id, &macros);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn region_matches(
        &self,
        r: &Region,
        ch: usize,
        note: u8,
        vel: u8,
        prog: u8,
        bend: i16,
        rand_draw: f32,
        rr_step: u16,
        prev_note: Option<u8>,
    ) -> bool {
        if note < r.lokey || note > r.hikey {
            return false;
        }
        if vel < r.lovel || vel > r.hivel {
            return false;
        }
        if (ch as u8) < r.lochan || (ch as u8) > r.hichan {
            return false;
        }
        if prog < r.loprog || prog > r.hiprog {
            return false;
        }
        if bend < r.lobend || bend > r.hibend {
            return false;
        }
        if rand_draw < r.lorand || rand_draw >= r.hirand {
            // Allow exact 1.0 edge when hirand == 1.0 and draw somehow rounds to 1.0
            if !(r.hirand >= 1.0 && rand_draw == 1.0) {
                return false;
            }
        }
        if r.seq_length > 1 {
            let pos = (rr_step % r.seq_length) + 1;
            if pos != r.seq_position {
                return false;
            }
        }
        if let Some(sw) = r.sw_last {
            if self.sw_last != Some(sw) {
                return false;
            }
        }
        if let Some(down_k) = r.sw_down {
            if !self.key_down[down_k as usize] {
                return false;
            }
        }
        if let Some(up_k) = r.sw_up {
            if self.key_down[up_k as usize] {
                return false;
            }
        }
        if let Some(prev) = r.sw_previous {
            if prev_note != Some(prev) {
                return false;
            }
        }
        for &(cc, lo, hi) in &r.cc_ranges {
            let v = self.cc[cc as usize];
            if v < lo || v > hi {
                return false;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_voice(
        &mut self,
        r_idx: usize,
        ch: usize,
        note: u8,
        vel: u8,
        rt_held_secs: f32,
        trigger_id: u64,
        macros: &MacroControls,
    ) {
        let Some(r) = self.instrument.regions.get(r_idx) else {
            return;
        };
        let Some(sample) = self.instrument.samples.get(r.sample_idx) else {
            return;
        };
        let total_frames = sample.frames.len();
        if total_frames == 0 {
            return;
        }

        // Choke handling: never choke sibling layers fired by the exact same note-on trigger_id.
        let region_group = r.group;
        let choke_scale = (1.5 - macros.choke_tightness * 1.2).clamp(0.15, 1.5);
        for v in self.voices.iter_mut() {
            if !v.active || v.trigger_id == trigger_id {
                continue;
            }
            let should_choke = macros.choke_all || (region_group != 0 && v.off_by == region_group);
            if should_choke {
                match v.off_mode {
                    OffMode::Normal => begin_voice_release(v),
                    OffMode::Fast | OffMode::Time => {
                        v.released = true;
                        v.sustain_held = false;
                        v.sostenuto_held = false;
                        v.env_stage = EnvStage::Choke;
                        v.env_release = (v.off_time * choke_scale).max(0.001);
                    }
                }
            }
        }

        // Enforce note_polyphony if set.
        if r.note_polyphony > 0 {
            let mut matching = 0usize;
            let mut oldest_idx = None;
            let mut oldest_age = u64::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if v.active && v.note == note && v.region_idx == r_idx {
                    matching += 1;
                    if v.age < oldest_age {
                        oldest_age = v.age;
                        oldest_idx = Some(i);
                    }
                }
            }
            if matching >= r.note_polyphony as usize {
                if let Some(idx) = oldest_idx {
                    self.voices[idx].env_stage = EnvStage::Choke;
                    self.voices[idx].env_release = DEFAULT_OFF_TIME_SECS;
                    self.voices[idx].released = true;
                }
            }
        }

        // Enforce per-group / per-region polyphony cap if specified below MAX_VOICES.
        if (r.polyphony as usize) < MAX_VOICES {
            let limit = (r.polyphony as usize).max(1);
            let mut count = 0usize;
            let mut oldest_idx = None;
            let mut oldest_age = u64::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if !v.active {
                    continue;
                }
                let same_bucket = if r.group != 0 {
                    v.group == r.group
                } else {
                    v.region_idx == r_idx
                };
                if same_bucket {
                    count += 1;
                    if v.age < oldest_age {
                        oldest_age = v.age;
                        oldest_idx = Some(i);
                    }
                }
            }
            if count >= limit {
                if let Some(idx) = oldest_idx {
                    self.voices[idx].env_stage = EnvStage::Choke;
                    self.voices[idx].env_release = DEFAULT_OFF_TIME_SECS;
                    self.voices[idx].released = true;
                }
            }
        }

        // Enforce instrument polyphony cap.
        let max_poly = self.instrument.polyphony.min(MAX_VOICES).max(1);
        let slot = self.allocate_voice_slot(max_poly);

        // Random draws for humanize / random opcodes (deterministic PRNG, zero alloc).
        let rand_offset = next_rand_state(&mut self.rng_state);
        let rand_pitch = next_rand_state(&mut self.rng_state) * 2.0 - 1.0;
        let rand_amp = next_rand_state(&mut self.rng_state) * 2.0 - 1.0;
        let rand_delay = next_rand_state(&mut self.rng_state);
        let rand_drift = next_rand_state(&mut self.rng_state);

        let end_frame = r
            .end
            .map(|e| e.min(total_frames - 1))
            .unwrap_or(total_frames - 1);

        let mut offset_cc_add = 0.0f32;
        for &(cc, amt) in &r.offset_cc {
            offset_cc_add += amt * (self.cc[cc as usize] as f32 / 127.0);
        }
        let base_start = r
            .offset
            .saturating_add((r.offset_random as f32 * rand_offset).round() as usize)
            .saturating_add(offset_cc_add.max(0.0) as usize);
        let playable_len = end_frame.saturating_sub(base_start);
        let macro_start_add = (playable_len as f32 * macros.start_offset_frac) as usize;
        let humanize_offset = (macros.humanize * 0.008 * sample.rate * rand_offset) as usize;
        let start_frame = base_start
            .saturating_add(macro_start_add)
            .saturating_add(humanize_offset)
            .min(end_frame);

        let (loop_start, loop_end) = resolve_loop_bounds(r, sample, start_frame, end_frame);
        let has_loop = matches!(
            r.loop_mode,
            LoopMode::LoopContinuous | LoopMode::LoopSustain
        ) && loop_end > loop_start;

        let vel_norm = (vel as f32 / 127.0).clamp(0.0, 1.0);
        // Apply macro velocity sensitivity cleanly around unity.
        let shaped_vel = if (macros.vel_sensitivity - 1.0).abs() < 1e-3 {
            vel_norm
        } else if macros.vel_sensitivity <= 1.0 {
            let mix = macros.vel_sensitivity.clamp(0.0, 1.0);
            (1.0 - mix) * 0.85 + mix * vel_norm
        } else {
            let boost = macros.vel_sensitivity - 1.0;
            vel_norm.powf(1.0 + boost * 0.8) * (1.0 + boost * 0.35)
        };

        let vel_track_gain = compute_veltrack_gain(shaped_vel.clamp(0.0, 1.5), r.amp_veltrack);
        let key_db = (note as f32 - r.amp_keycenter as f32) * r.amp_keytrack;
        let rand_db = rand_amp * (r.amp_random + macros.humanize * 2.0);
        let rt_db = if rt_held_secs > 0.0 && r.rt_decay > 0.0 {
            -r.rt_decay * rt_held_secs
        } else {
            0.0
        };
        let soft_db = if self.soft_pedal[ch] { -3.0 } else { 0.0 };
        let total_db = r.volume_db + key_db + rand_db + rt_db + soft_db;
        let amp_pct = (r.amplitude_pct / 100.0).max(0.0);

        // Key and velocity crossfades
        let xf_key = compute_xfade(
            note as f32,
            r.xfin_lokey as f32,
            r.xfin_hikey as f32,
            r.xfout_lokey as f32,
            r.xfout_hikey as f32,
            r.xf_keycurve,
        );
        let xf_vel = compute_xfade(
            vel as f32,
            r.xfin_lovel as f32,
            r.xfin_hivel as f32,
            r.xfout_lovel as f32,
            r.xfout_hivel as f32,
            r.xf_velcurve,
        );

        let base_gain = db_to_lin(total_db) * amp_pct * vel_track_gain * xf_key * xf_vel;

        // Pitch in cents relative to sample's native pitch.
        let key_cents = (note as f32 - r.pitch_keycenter as f32) * r.pitch_keytrack;
        let vel_cents = vel_norm * r.pitch_veltrack;
        let pitch_rand_cents = rand_pitch * (r.pitch_random + macros.humanize * 12.0);
        let base_cents = key_cents + vel_cents + r.transpose * 100.0 + r.tune + pitch_rand_cents;

        // Amplitude envelope parameters (incorporating vel2* and CC modulation)
        let mut att_cc = 0.0f32;
        for &(cc, amt) in &r.ampeg_attack_cc {
            att_cc += amt * (self.cc[cc as usize] as f32 / 127.0);
        }
        let mut dec_cc = 0.0f32;
        for &(cc, amt) in &r.ampeg_decay_cc {
            dec_cc += amt * (self.cc[cc as usize] as f32 / 127.0);
        }
        let mut sus_cc = 0.0f32;
        for &(cc, amt) in &r.ampeg_sustain_cc {
            sus_cc += amt * (self.cc[cc as usize] as f32 / 127.0);
        }
        let mut rel_cc = 0.0f32;
        for &(cc, amt) in &r.ampeg_release_cc {
            rel_cc += amt * (self.cc[cc as usize] as f32 / 127.0);
        }

        let env_delay = (r.ampeg_delay + r.ampeg_vel2delay * vel_norm).max(0.0);
        let env_attack =
            (r.ampeg_attack + r.ampeg_vel2attack * vel_norm + att_cc + macros.attack_add_secs)
                .max(0.0);
        let env_hold = (r.ampeg_hold + r.ampeg_vel2hold * vel_norm).max(0.0);
        let env_decay =
            ((r.ampeg_decay + r.ampeg_vel2decay * vel_norm + dec_cc).max(0.0)) * macros.decay_scale;
        let env_sustain =
            (r.ampeg_sustain + (r.ampeg_vel2sustain + sus_cc) * 0.01 * vel_norm).clamp(0.0, 1.0);
        let env_release = ((r.ampeg_release + r.ampeg_vel2release * vel_norm + rel_cc).max(0.001))
            * macros.release_scale;

        let delay_secs = (r.delay + r.delay_random * rand_delay).max(0.0);
        let delay_frames = (delay_secs * self.host_rate).round() as u32 + r.delay_samples as u32;

        let initial_stage = if env_delay > 0.0 {
            EnvStage::Delay
        } else if env_attack > 0.0 {
            EnvStage::Attack
        } else if env_hold > 0.0 {
            EnvStage::Hold
        } else if env_decay > 0.0 {
            EnvStage::Decay
        } else {
            EnvStage::Sustain
        };
        let initial_level = match initial_stage {
            EnvStage::Delay => 0.0,
            EnvStage::Attack => r.ampeg_start.clamp(0.0, 1.0),
            EnvStage::Hold | EnvStage::Decay => 1.0,
            EnvStage::Sustain => env_sustain,
            _ => 0.0,
        };

        let fileg_stage = if r.fileg_attack > 0.0 {
            EnvStage::Attack
        } else if r.fileg_decay > 0.0 {
            EnvStage::Decay
        } else {
            EnvStage::Sustain
        };
        let fileg_level = match fileg_stage {
            EnvStage::Attack => 0.0,
            EnvStage::Decay => 1.0,
            _ => r.fileg_sustain.clamp(0.0, 1.0),
        };

        let init_pos = if r.reverse {
            end_frame as f64
        } else if has_loop && r.loop_type == LoopType::Backward && start_frame <= loop_start {
            loop_end as f64
        } else {
            start_frame as f64
        };
        let ping_dir = if r.reverse || (has_loop && r.loop_type == LoopType::Backward) {
            -1.0
        } else {
            1.0
        };

        self.age_counter = self.age_counter.wrapping_add(1);
        let loop_xfade_frames = (r.loop_crossfade.max(0.0) * sample.rate) as f64;
        let max_xfade = ((loop_end.saturating_sub(loop_start)) as f64) * 0.45;

        self.voices[slot] = Voice {
            active: true,
            region_idx: r_idx,
            sample_idx: r.sample_idx,
            channel: ch as u8,
            note,
            velocity: vel,
            trigger_id,
            age: self.age_counter,
            group: r.group,
            off_by: r.off_by,
            off_mode: r.off_mode,
            off_time: r.off_time,
            delay_frames,
            pos: init_pos,
            start_frame,
            end_frame,
            loop_start,
            loop_end,
            loop_mode: r.loop_mode,
            loop_type: r.loop_type,
            loop_xfade_frames: loop_xfade_frames.min(max_xfade),
            loop_count_left: r.loop_count.unwrap_or(0),
            has_loop_count: r.loop_count.is_some(),
            reverse: r.reverse,
            ping_dir,
            looping_active: has_loop,
            base_cents,
            sample_rate_ratio: sample.rate as f64 / self.host_rate as f64,
            base_gain,
            pan: (r.pan + r.position).clamp(-100.0, 100.0) / 100.0,
            width: (r.width / 100.0).clamp(-1.0, 1.0),
            drift_phase: rand_drift * std::f32::consts::TAU,
            drift_rate: 1.4 + rand_drift * 1.1,
            released: false,
            sustain_held: false,
            sostenuto_held: false,
            env_stage: initial_stage,
            env_level: initial_level,
            env_timer: 0.0,
            env_delay,
            env_start: r.ampeg_start.clamp(0.0, 1.0),
            env_attack,
            env_hold,
            env_decay,
            env_sustain,
            env_release,
            fileg_stage,
            fileg_level,
            fileg_attack: r.fileg_attack,
            fileg_decay: r.fileg_decay,
            fileg_sustain: r.fileg_sustain.clamp(0.0, 1.0),
            fileg_release: r.fileg_release.max(0.001),
            lfo_age: 0.0,
            pitch_lfo_phase: 0.0,
            amp_lfo_phase: 0.0,
            fil_lfo_phase: 0.0,
            svf: SvfState::zero(),
            damp_lp: [0.0; 2],
        };
    }

    fn allocate_voice_slot(&self, max_poly: usize) -> usize {
        let mut active_count = 0usize;
        let mut first_free = None;
        for (i, v) in self.voices.iter().enumerate() {
            if v.active {
                active_count += 1;
            } else if first_free.is_none() {
                first_free = Some(i);
            }
        }
        if active_count < max_poly {
            if let Some(free) = first_free {
                return free;
            }
        }
        // Steal oldest releasing/choking voice with lowest amplitude, else oldest active voice.
        let mut best_rel: Option<(usize, f32, u64)> = None;
        let mut best_any: Option<(usize, u64)> = None;
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                continue;
            }
            if v.released || matches!(v.env_stage, EnvStage::Release | EnvStage::Choke) {
                let better = match best_rel {
                    None => true,
                    Some((_, lvl, age)) => {
                        v.env_level < lvl - 0.05
                            || ((v.env_level - lvl).abs() <= 0.05 && v.age < age)
                    }
                };
                if better {
                    best_rel = Some((i, v.env_level, v.age));
                }
            }
            let older = match best_any {
                None => true,
                Some((_, age)) => v.age < age,
            };
            if older {
                best_any = Some((i, v.age));
            }
        }
        if let Some((idx, _, _)) = best_rel {
            idx
        } else if let Some((idx, _)) = best_any {
            idx
        } else {
            0
        }
    }

    fn render_voice(
        &mut self,
        v_idx: usize,
        dt: f32,
        macros: &MacroControls,
        global_vol: f32,
        cc10_pan: f32,
    ) -> [f32; 2] {
        let v = &mut self.voices[v_idx];
        if v.delay_frames > 0 {
            v.delay_frames -= 1;
            return [0.0; 2];
        }

        let Some(r) = self.instrument.regions.get(v.region_idx) else {
            v.active = false;
            return [0.0; 2];
        };
        let Some(sample) = self.instrument.samples.get(v.sample_idx) else {
            v.active = false;
            return [0.0; 2];
        };
        let frames = &sample.frames;
        if frames.is_empty() {
            v.active = false;
            return [0.0; 2];
        }

        // Advance amplitude envelope.
        let env = step_amp_env(v, dt);
        if v.env_stage == EnvStage::Done {
            v.active = false;
            return [0.0; 2];
        }

        // Advance filter envelope.
        let fil_env = step_fil_env(v, dt);

        // Advance LFOs.
        v.lfo_age += dt;
        let cc1_norm = self.cc[1] as f32 / 127.0;
        let aft_norm = self.channel_pressure[v.channel as usize] as f32 / 127.0;

        let pitch_lfo_cents = {
            let depth = r.pitchlfo_depth
                + r.pitchlfo_depth_cc1 * cc1_norm
                + r.pitchlfo_depth_chanaft * aft_norm;
            if depth.abs() > 1e-4 && r.pitchlfo_freq > 0.0 {
                let fade = lfo_fade_factor(v.lfo_age, r.pitchlfo_delay, r.pitchlfo_fade);
                v.pitch_lfo_phase = (v.pitch_lfo_phase + dt * r.pitchlfo_freq).fract();
                (v.pitch_lfo_phase * std::f32::consts::TAU).sin() * depth * fade
            } else {
                0.0
            }
        };

        let amp_lfo_db = {
            let depth = r.amplfo_depth + r.amplfo_depth_cc1 * cc1_norm;
            if depth.abs() > 1e-4 && r.amplfo_freq > 0.0 {
                let fade = lfo_fade_factor(v.lfo_age, r.amplfo_delay, r.amplfo_fade);
                v.amp_lfo_phase = (v.amp_lfo_phase + dt * r.amplfo_freq).fract();
                (v.amp_lfo_phase * std::f32::consts::TAU).sin() * depth * fade
            } else {
                0.0
            }
        };

        let fil_lfo_cents = {
            let depth = r.fillfo_depth + r.fillfo_depth_cc1 * cc1_norm;
            if depth.abs() > 1e-4 && r.fillfo_freq > 0.0 {
                let fade = lfo_fade_factor(v.lfo_age, r.fillfo_delay, r.fillfo_fade);
                v.fil_lfo_phase = (v.fil_lfo_phase + dt * r.fillfo_freq).fract();
                (v.fil_lfo_phase * std::f32::consts::TAU).sin() * depth * fade
            } else {
                0.0
            }
        };

        // Macro drift / motion vibrato
        let drift_cents = if macros.drift_cents > 0.0 || macros.motion_depth > 0.0 {
            let rate = v.drift_rate * (self.bpm / 120.0).clamp(0.5, 2.0);
            v.drift_phase += std::f32::consts::TAU * rate * dt;
            if v.drift_phase >= std::f32::consts::TAU {
                v.drift_phase -= std::f32::consts::TAU;
            }
            v.drift_phase.sin() * (macros.drift_cents + macros.motion_depth * 14.0)
        } else {
            0.0
        };

        // Pitch bend + CC pitch mod + global tune knob
        let bend = self.pitch_bend[v.channel as usize];
        let bend_cents = if bend >= 0.0 {
            bend * r.bend_up
        } else {
            -bend * r.bend_down
        };
        let mut cc_pitch_cents = 0.0f32;
        for &(cc, amt) in &r.pitch_cc {
            cc_pitch_cents += amt * (self.cc[cc as usize] as f32 / 127.0);
        }

        let total_cents = v.base_cents
            + bend_cents
            + cc_pitch_cents
            + pitch_lfo_cents
            + drift_cents
            + macros.tune_semitones * 100.0;
        let pitch_ratio = 2.0f64.powf(total_cents as f64 / 1200.0);
        let step = (v.sample_rate_ratio * pitch_ratio).clamp(1e-4, 64.0);

        // Read interpolated stereo sample frame (with optional loop crossfade).
        let mut sig = read_voice_sample(frames, v);

        // ID 8 reverse blend (continuous forward<->reverse head crossfade)
        if macros.reverse_mix > 0.001 && v.end_frame > v.start_frame {
            let span = (v.end_frame - v.start_frame) as f64;
            let rel = (v.pos - v.start_frame as f64).clamp(0.0, span);
            let rev_pos =
                (v.end_frame as f64 - rel).clamp(v.start_frame as f64, v.end_frame as f64);
            let rev_sig = read_cubic_clamped(frames, rev_pos, v.start_frame, v.end_frame);
            let rm = macros.reverse_mix;
            sig[0] = sig[0] * (1.0 - rm) + rev_sig[0] * rm;
            sig[1] = sig[1] * (1.0 - rm) + rev_sig[1] * rm;
        }

        // ID 24 / ID 110 stereo stack layer (detuned stereo double read head, zero extra voices)
        if macros.stack_amount > 0.001 && v.end_frame > v.start_frame {
            let span = (v.end_frame - v.start_frame) as f64;
            let rel = (v.pos - v.start_frame as f64).max(0.0);
            let pos_l = v.start_frame as f64 + (rel * 1.008).rem_euclid(span.max(1.0));
            let pos_r = v.start_frame as f64 + (rel * 0.992 + 19.0).rem_euclid(span.max(1.0));
            let dl = read_cubic_clamped(frames, pos_l, v.start_frame, v.end_frame)[0];
            let dr = read_cubic_clamped(frames, pos_r, v.start_frame, v.end_frame)[1];
            let st = macros.stack_amount * 0.5;
            sig[0] = (sig[0] + dl * st) / (1.0 + st * 0.5);
            sig[1] = (sig[1] + dr * st) / (1.0 + st * 0.5);
        }

        // ID 81 upper/body rank harmonic layers
        if (macros.upper_rank > 0.001 || macros.body_warmth > 0.001) && v.end_frame > v.start_frame
        {
            let span = (v.end_frame - v.start_frame) as f64;
            let rel = (v.pos - v.start_frame as f64).max(0.0);
            if macros.upper_rank > 0.001 {
                let p_up = v.start_frame as f64 + (rel * 2.0).rem_euclid(span.max(1.0));
                let up = read_cubic_clamped(frames, p_up, v.start_frame, v.end_frame);
                sig[0] += up[0] * macros.upper_rank * 0.45;
                sig[1] += up[1] * macros.upper_rank * 0.45;
            }
            if macros.body_warmth > 0.001 {
                let p_dn = v.start_frame as f64 + (rel * 0.5).rem_euclid(span.max(1.0));
                let dn = read_cubic_clamped(frames, p_dn, v.start_frame, v.end_frame);
                sig[0] += dn[0] * macros.body_warmth * 0.45;
                sig[1] += dn[1] * macros.body_warmth * 0.45;
            }
        }

        // Advance sample playhead & handle loop / end boundaries.
        advance_playhead(v, step);

        // Apply per-voice SFZ SVF filter if configured (or ID 110 motion filter).
        if r.fil_type != FilterType::None {
            if let Some(base_cut) = r.cutoff {
                let mut cut_cents = (v.note as f32 - r.fil_keycenter as f32) * r.fil_keytrack
                    + (v.velocity as f32 / 127.0) * r.fil_veltrack
                    + fil_env * r.fileg_depth
                    + fil_lfo_cents
                    + aft_norm * r.cutoff_chanaft
                    + macros.motion_depth * v.drift_phase.cos() * 600.0;
                for &(cc, amt) in &r.cutoff_cc {
                    cut_cents += amt * (self.cc[cc as usize] as f32 / 127.0);
                }
                let mut res_db = r.resonance_db;
                for &(cc, amt) in &r.resonance_cc {
                    res_db += amt * (self.cc[cc as usize] as f32 / 127.0);
                }
                let fc =
                    (base_cut * 2.0f32.powf(cut_cents / 1200.0)).clamp(20.0, self.host_rate * 0.45);
                sig = apply_svf(&mut v.svf, r.fil_type, sig, fc, res_db, self.host_rate);
            }
        }

        // ID 81 damping lowpass
        if macros.damp_amount > 0.001 {
            let cut_hz = 18_000.0 * (0.04f32).powf(macros.damp_amount);
            let coeff =
                (1.0 - (-std::f32::consts::TAU * cut_hz / self.host_rate).exp()).clamp(0.002, 1.0);
            v.damp_lp[0] += (sig[0] - v.damp_lp[0]) * coeff;
            v.damp_lp[1] += (sig[1] - v.damp_lp[1]) * coeff;
            sig = v.damp_lp;
        }

        // Dynamic CC gain / amplitude / CC crossfade / aftertouch
        let mut cc_gain_db = amp_lfo_db + aft_norm * r.gain_chanaft;
        for &(cc, db) in &r.gain_cc {
            cc_gain_db += db * (self.cc[cc as usize] as f32 / 127.0);
        }
        let mut cc_amp_mul = 1.0f32;
        if !r.amp_cc.is_empty() {
            let mut sum_pct = 0.0f32;
            for &(cc, pct) in &r.amp_cc {
                sum_pct += (pct / 100.0) * (self.cc[cc as usize] as f32 / 127.0);
            }
            cc_amp_mul = sum_pct.max(0.0);
        }
        let mut xf_cc_gain = 1.0f32;
        for x in &r.xf_cc {
            let val = self.cc[x.cc as usize] as f32;
            xf_cc_gain *= compute_xfade(
                val,
                x.in_lo as f32,
                x.in_hi as f32,
                x.out_lo as f32,
                x.out_hi as f32,
                r.xf_cccurve,
            );
        }

        let gain = v.base_gain * db_to_lin(cc_gain_db) * cc_amp_mul * xf_cc_gain * env * global_vol;

        // Stereo width
        let eff_width = (v.width * macros.stereo_width).clamp(-2.0, 2.0);
        let mid = 0.5 * (sig[0] + sig[1]);
        let side = 0.5 * (sig[0] - sig[1]) * eff_width;
        let l_w = mid + side;
        let r_w = mid - side;

        // Constant-power stereo balance pan (unity at center, never boosts above 1.0 at hard pan)
        let mut cc_pan = 0.0f32;
        for &(cc, amt) in &r.pan_cc {
            cc_pan += (amt / 100.0) * (self.cc[cc as usize] as f32 / 127.0);
        }
        let pan = (v.pan + cc_pan + cc10_pan).clamp(-1.0, 1.0);
        let pan_l = (1.0 - pan.max(0.0)).sqrt();
        let pan_r = (1.0 + pan.min(0.0)).sqrt();

        [l_w * gain * pan_l, r_w * gain * pan_r]
    }
}

#[inline]
fn next_rand_state(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*state >> 8) as f32) / 16_777_216.0
}

fn begin_voice_release(v: &mut Voice) {
    if v.released {
        return;
    }
    v.released = true;
    if v.loop_mode == LoopMode::LoopSustain {
        // Exit loop so playback continues past loop_end to sample end during release.
        v.looping_active = false;
    }
    v.env_stage = EnvStage::Release;
    v.fileg_stage = EnvStage::Release;
}

fn step_amp_env(v: &mut Voice, dt: f32) -> f32 {
    match v.env_stage {
        EnvStage::Delay => {
            v.env_timer += dt;
            if v.env_timer >= v.env_delay {
                v.env_timer = 0.0;
                if v.env_attack > 0.0 {
                    v.env_level = v.env_start;
                    v.env_stage = EnvStage::Attack;
                } else if v.env_hold > 0.0 {
                    v.env_level = 1.0;
                    v.env_stage = EnvStage::Hold;
                } else if v.env_decay > 0.0 {
                    v.env_level = 1.0;
                    v.env_stage = EnvStage::Decay;
                } else {
                    v.env_level = v.env_sustain;
                    v.env_stage = EnvStage::Sustain;
                }
            }
            v.env_level
        }
        EnvStage::Attack => {
            let out = v.env_level;
            let inc = dt / v.env_attack.max(1e-5);
            v.env_level += inc;
            if v.env_level >= 1.0 {
                v.env_level = 1.0;
                v.env_timer = 0.0;
                if v.env_hold > 0.0 {
                    v.env_stage = EnvStage::Hold;
                } else if v.env_decay > 0.0 {
                    v.env_stage = EnvStage::Decay;
                } else {
                    v.env_level = v.env_sustain;
                    v.env_stage = EnvStage::Sustain;
                }
            }
            out
        }
        EnvStage::Hold => {
            v.env_timer += dt;
            if v.env_timer >= v.env_hold {
                v.env_timer = 0.0;
                if v.env_decay > 0.0 {
                    v.env_stage = EnvStage::Decay;
                } else {
                    v.env_level = v.env_sustain;
                    v.env_stage = EnvStage::Sustain;
                }
            }
            1.0
        }
        EnvStage::Decay => {
            let out = v.env_level;
            let coeff = (-6.907755 * dt / v.env_decay.max(1e-4)).exp();
            v.env_level = v.env_sustain + (v.env_level - v.env_sustain) * coeff;
            if (v.env_level - v.env_sustain).abs() <= 1e-4 {
                v.env_level = v.env_sustain;
                v.env_stage = EnvStage::Sustain;
            }
            out
        }
        EnvStage::Sustain => {
            if v.env_sustain <= ENV_FLOOR && v.env_decay > 0.0 {
                v.env_stage = EnvStage::Done;
                0.0
            } else {
                v.env_level
            }
        }
        EnvStage::Release | EnvStage::Choke => {
            let out = v.env_level;
            let tau = v.env_release.max(0.0005);
            let coeff = (-6.907755 * dt / tau).exp();
            v.env_level *= coeff;
            if v.env_level <= ENV_FLOOR {
                v.env_level = 0.0;
                v.env_stage = EnvStage::Done;
            }
            out
        }
        EnvStage::Done => 0.0,
    }
}

fn step_fil_env(v: &mut Voice, dt: f32) -> f32 {
    match v.fileg_stage {
        EnvStage::Attack => {
            let out = v.fileg_level;
            v.fileg_level += dt / v.fileg_attack.max(1e-5);
            if v.fileg_level >= 1.0 {
                v.fileg_level = 1.0;
                v.fileg_stage = if v.fileg_decay > 0.0 {
                    EnvStage::Decay
                } else {
                    v.fileg_level = v.fileg_sustain;
                    EnvStage::Sustain
                };
            }
            out
        }
        EnvStage::Decay => {
            let out = v.fileg_level;
            let coeff = (-6.907755 * dt / v.fileg_decay.max(1e-4)).exp();
            v.fileg_level = v.fileg_sustain + (v.fileg_level - v.fileg_sustain) * coeff;
            if (v.fileg_level - v.fileg_sustain).abs() <= 1e-4 {
                v.fileg_level = v.fileg_sustain;
                v.fileg_stage = EnvStage::Sustain;
            }
            out
        }
        EnvStage::Sustain => v.fileg_level,
        EnvStage::Release => {
            let out = v.fileg_level;
            let coeff = (-6.907755 * dt / v.fileg_release.max(1e-4)).exp();
            v.fileg_level *= coeff;
            if v.fileg_level <= ENV_FLOOR {
                v.fileg_level = 0.0;
                v.fileg_stage = EnvStage::Done;
            }
            out
        }
        _ => 0.0,
    }
}

fn lfo_fade_factor(age: f32, delay: f32, fade: f32) -> f32 {
    if age < delay {
        return 0.0;
    }
    if fade <= 1e-5 {
        return 1.0;
    }
    ((age - delay) / fade).clamp(0.0, 1.0)
}

fn read_voice_sample(frames: &[[f32; 2]], v: &Voice) -> [f32; 2] {
    let base = read_cubic_clamped(frames, v.pos, 0, frames.len() - 1);
    if v.looping_active && v.loop_xfade_frames > 1.0 && v.loop_type == LoopType::Forward {
        let loop_end_f = v.loop_end as f64;
        let loop_start_f = v.loop_start as f64;
        let xfade_start = loop_end_f - v.loop_xfade_frames;
        if v.pos >= xfade_start && v.pos <= loop_end_f {
            let t = ((v.pos - xfade_start) / v.loop_xfade_frames).clamp(0.0, 1.0) as f32;
            let alt_pos = (loop_start_f - v.loop_xfade_frames + (v.pos - xfade_start))
                .max(0.0)
                .min((frames.len() - 1) as f64);
            let alt = read_cubic_clamped(frames, alt_pos, 0, frames.len() - 1);
            // Equal-power crossfade
            let g_a = (1.0 - t).sqrt();
            let g_b = t.sqrt();
            return [base[0] * g_a + alt[0] * g_b, base[1] * g_a + alt[1] * g_b];
        }
    }
    base
}

fn read_cubic_clamped(frames: &[[f32; 2]], pos: f64, lo: usize, hi: usize) -> [f32; 2] {
    let clamped = pos.clamp(lo as f64, hi as f64);
    let idx = clamped.floor() as usize;
    let t = (clamped - idx as f64) as f32;
    let i0 = idx.saturating_sub(1).max(lo);
    let i1 = idx.min(hi);
    let i2 = (idx + 1).min(hi);
    let i3 = (idx + 2).min(hi);
    let y0 = frames[i0];
    let y1 = frames[i1];
    let y2 = frames[i2];
    let y3 = frames[i3];
    [
        catmull_rom(y0[0], y1[0], y2[0], y3[0], t),
        catmull_rom(y0[1], y1[1], y2[1], y3[1], t),
    ]
}

#[inline]
fn catmull_rom(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}

fn advance_playhead(v: &mut Voice, step: f64) {
    if v.looping_active && v.loop_end > v.loop_start {
        let loop_len = (v.loop_end - v.loop_start + 1) as f64;
        match v.loop_type {
            LoopType::Forward => {
                v.pos += step;
                if v.pos > v.loop_end as f64 {
                    if v.has_loop_count {
                        if v.loop_count_left == 0 {
                            v.looping_active = false;
                        } else {
                            v.loop_count_left -= 1;
                            v.pos = v.loop_start as f64
                                + (v.pos - v.loop_start as f64).rem_euclid(loop_len);
                        }
                    } else {
                        v.pos = v.loop_start as f64
                            + (v.pos - v.loop_start as f64).rem_euclid(loop_len);
                    }
                }
            }
            LoopType::Backward => {
                v.pos -= step;
                if v.pos < v.loop_start as f64 {
                    if v.has_loop_count && v.loop_count_left == 0 {
                        v.looping_active = false;
                    } else {
                        if v.has_loop_count {
                            v.loop_count_left -= 1;
                        }
                        v.pos =
                            v.loop_end as f64 - (v.loop_start as f64 - v.pos).rem_euclid(loop_len);
                    }
                }
            }
            LoopType::Alternate => {
                v.pos += step * v.ping_dir;
                if v.ping_dir > 0.0 && v.pos >= v.loop_end as f64 {
                    let over = v.pos - v.loop_end as f64;
                    v.pos = (v.loop_end as f64 - over).max(v.loop_start as f64);
                    v.ping_dir = -1.0;
                    if v.has_loop_count {
                        if v.loop_count_left == 0 {
                            v.looping_active = false;
                        } else {
                            v.loop_count_left -= 1;
                        }
                    }
                } else if v.ping_dir < 0.0 && v.pos <= v.loop_start as f64 {
                    let under = v.loop_start as f64 - v.pos;
                    v.pos = (v.loop_start as f64 + under).min(v.loop_end as f64);
                    v.ping_dir = 1.0;
                }
            }
        }
        return;
    }

    if v.reverse {
        v.pos -= step;
        if v.pos < v.start_frame as f64 {
            v.active = false;
            v.env_stage = EnvStage::Done;
        }
    } else {
        v.pos += step;
        if v.pos > v.end_frame as f64 {
            v.active = false;
            v.env_stage = EnvStage::Done;
        }
    }
}

fn apply_svf(
    st: &mut SvfState,
    kind: FilterType,
    input: [f32; 2],
    cutoff_hz: f32,
    res_db: f32,
    host_rate: f32,
) -> [f32; 2] {
    let g = (PI * cutoff_hz / host_rate).tan().clamp(1e-4, 20.0);
    let q = (0.7071 * db_to_lin(res_db.clamp(0.0, 36.0) * 0.5)).clamp(0.5, 20.0);
    let k = (1.0 / q).clamp(0.05, 2.0);
    let a1 = 1.0 / (1.0 + g * (g + k));
    let a2 = g * a1;
    let a3 = g * a2;

    let mut out = [0.0f32; 2];
    for c in 0..2 {
        let x = input[c];
        let v3 = x - st.ic2[c];
        let v1 = a1 * st.ic1[c] + a2 * v3;
        let v2 = st.ic2[c] + a2 * st.ic1[c] + a3 * v3;
        st.ic1[c] = 2.0 * v1 - st.ic1[c];
        st.ic2[c] = 2.0 * v2 - st.ic2[c];
        let lp = v2;
        let bp = v1;
        let hp = x - k * v1 - v2;

        out[c] = match kind {
            FilterType::Lpf1p => {
                // 1-pole TPT lowpass via g/(1+g)
                let g1 = g / (1.0 + g);
                let v = (x - st.ic1_b[c]) * g1;
                let y = v + st.ic1_b[c];
                st.ic1_b[c] = y + v;
                y
            }
            FilterType::Hpf1p => {
                let g1 = g / (1.0 + g);
                let v = (x - st.ic1_b[c]) * g1;
                let y = v + st.ic1_b[c];
                st.ic1_b[c] = y + v;
                x - y
            }
            FilterType::Lpf2p => lp,
            FilterType::Hpf2p => hp,
            FilterType::Bpf2p => bp,
            FilterType::Brf2p => hp + lp,
            FilterType::Lpf4p => {
                let v3b = lp - st.ic2_b[c];
                let v1b = a1 * st.ic1_b[c] + a2 * v3b;
                let v2b = st.ic2_b[c] + a2 * st.ic1_b[c] + a3 * v3b;
                st.ic1_b[c] = 2.0 * v1b - st.ic1_b[c];
                st.ic2_b[c] = 2.0 * v2b - st.ic2_b[c];
                v2b
            }
            FilterType::Hpf4p => {
                let v3b = hp - st.ic2_b[c];
                let v1b = a1 * st.ic1_b[c] + a2 * v3b;
                let v2b = st.ic2_b[c] + a2 * st.ic1_b[c] + a3 * v3b;
                st.ic1_b[c] = 2.0 * v1b - st.ic1_b[c];
                st.ic2_b[c] = 2.0 * v2b - st.ic2_b[c];
                hp - k * v1b - v2b
            }
            FilterType::None => x,
        };
    }
    out
}

fn resolve_loop_bounds(
    r: &Region,
    sample: &SampleAsset,
    start_frame: usize,
    end_frame: usize,
) -> (usize, usize) {
    let (ls, le) = match (r.loop_start, r.loop_end) {
        (Some(s), Some(e)) => (s, e),
        (Some(s), None) => (s, end_frame),
        (None, Some(e)) => (start_frame, e),
        (None, None) => sample.smpl_loop.unwrap_or((start_frame, end_frame)),
    };
    let ls = ls.min(end_frame);
    let le = le.min(end_frame).max(ls);
    (ls, le)
}

fn compute_veltrack_gain(vel_norm: f32, veltrack_pct: f32) -> f32 {
    let t = (veltrack_pct / 100.0).clamp(-1.0, 1.0);
    if t >= 0.0 {
        ((1.0 - t) + t * vel_norm * vel_norm).max(0.0)
    } else {
        let inv = (1.0 - vel_norm).clamp(0.0, 1.0);
        let at = -t;
        ((1.0 - at) + at * inv * inv).max(0.0)
    }
}

fn compute_xfade(
    val: f32,
    in_lo: f32,
    in_hi: f32,
    out_lo: f32,
    out_hi: f32,
    curve: XfCurve,
) -> f32 {
    let mut gain = 1.0f32;
    if in_hi > in_lo {
        if val <= in_lo {
            return 0.0;
        }
        if val < in_hi {
            let t = (val - in_lo) / (in_hi - in_lo);
            gain *= match curve {
                XfCurve::Power => t.sqrt(),
                XfCurve::Gain => t,
            };
        }
    }
    if out_hi > out_lo {
        if val >= out_hi {
            return 0.0;
        }
        if val > out_lo {
            let t = (out_hi - val) / (out_hi - out_lo);
            gain *= match curve {
                XfCurve::Power => t.sqrt(),
                XfCurve::Gain => t,
            };
        }
    }
    gain
}

#[inline]
fn db_to_lin(db: f32) -> f32 {
    if db <= -144.0 {
        0.0
    } else {
        10.0f32.powf(db.clamp(-144.0, 36.0) / 20.0)
    }
}

#[inline]
fn exp_scale(x: f32, lo: f32, hi: f32) -> f32 {
    lo * (hi / lo).powf(x.clamp(0.0, 1.0))
}

fn default_knobs_for_id(id: usize) -> [f32; 4] {
    match id {
        8 => [0.0, 0.5, 0.85, 0.15],
        24 => [0.66, 0.5, 0.47, 0.61],
        25 => [0.5, 0.14, 0.1, 0.23],
        47 => [0.72, 0.1, 0.5, 0.66],
        81 => [0.5, 0.21, 0.56, 0.32],
        83 => [0.72, 0.5, 0.25, 0.54],
        88 => [0.5, 0.3, 0.43, 0.57],
        110 => [0.22, 0.5, 0.31, 0.3],
        138 => [0.0, 0.5, 0.58, 0.68],
        _ => [0.72, 0.1, 0.5, 0.66],
    }
}

// ---------------------------------------------------------------------------
// Path Validation, Preprocessor, and SFZ Parser
// ---------------------------------------------------------------------------

fn sanitize_title(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| !c.is_control() && *c != '/' && *c != '\\')
        .take(MAX_TITLE_BYTES)
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        "SFZ Instrument".to_string()
    } else {
        trimmed.to_string()
    }
}

fn reject_unsafe_path_syntax(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_matches('"').trim();
    if trimmed.is_empty() {
        return Err("Empty path in SFZ".into());
    }
    if trimmed.contains('\0') {
        return Err("NUL byte in SFZ path".into());
    }
    if trimmed.starts_with('*') {
        return Err("Non-audio built-in sample reference is not allowed".into());
    }
    if trimmed.contains("://") || trimmed.starts_with("\\\\") {
        return Err("Network or UNC path is not allowed in SFZ".into());
    }
    let lower = trimmed.to_ascii_lowercase();
    for scheme in [
        "http:", "https:", "ftp:", "file:", "smb:", "ssh:", "data:", "ws:", "wss:",
    ] {
        if lower.starts_with(scheme) {
            return Err("Network or URI path is not allowed in SFZ".into());
        }
    }
    // Reject Windows drive prefixes like C:\ or C:foo
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err("Absolute drive path is not allowed in SFZ".into());
    }
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        return Err("Absolute path is not allowed in SFZ".into());
    }
    let normalized = trimmed.replace('\\', "/");
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::RootDir | Component::Prefix(_) => {
                return Err("Absolute path component is not allowed in SFZ".into());
            }
            Component::Normal(_) | Component::CurDir | Component::ParentDir => {}
        }
    }
    Ok(normalized)
}

fn validate_relative_subpath(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_matches('"').trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    reject_unsafe_path_syntax(trimmed)
}

fn resolve_inside_root(root_canon: &Path, base_dir: &Path, rel: &str) -> Result<PathBuf, String> {
    let clean = reject_unsafe_path_syntax(rel)?;
    let candidate = base_dir.join(&clean);
    let canon =
        fs::canonicalize(&candidate).map_err(|_| format!("Referenced file not found: {clean}"))?;
    if !canon.starts_with(root_canon) {
        return Err("Referenced path escapes instrument directory".into());
    }
    let meta = fs::metadata(&canon).map_err(|_| "Could not inspect referenced file".to_string())?;
    if !meta.is_file() {
        return Err("Referenced path is not a regular file".into());
    }
    Ok(canon)
}

fn resolve_sample_path(
    root_canon: &Path,
    default_path: &str,
    sample_raw: &str,
) -> Result<PathBuf, String> {
    let sample_clean = reject_unsafe_path_syntax(sample_raw)?;
    let combined = if default_path.is_empty() {
        sample_clean
    } else {
        format!("{}/{}", default_path.trim_end_matches('/'), sample_clean)
    };
    let canon = resolve_inside_root(root_canon, root_canon, &combined)?;
    let ext = canon
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !matches!(ext.as_str(), "wav" | "wave" | "aif" | "aiff" | "aifc") {
        return Err("Sample file must be WAV or AIFF audio".into());
    }
    Ok(canon)
}

fn read_bounded_file(path: &Path, max_bytes: usize) -> Result<Vec<u8>, String> {
    let f = fs::File::open(path).map_err(|_| "Failed to open file".to_string())?;
    let mut buf = Vec::new();
    f.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|_| "Failed to read file".to_string())?;
    if buf.len() > max_bytes {
        return Err("File exceeds size limit".into());
    }
    Ok(buf)
}

fn load_and_expand_sfz(
    file_canon: &Path,
    root_canon: &Path,
    depth: usize,
    include_count: &mut usize,
    active_stack: &mut HashSet<PathBuf>,
) -> Result<String, String> {
    if depth > MAX_INCLUDE_DEPTH {
        return Err("SFZ #include depth limit exceeded".into());
    }
    if !active_stack.insert(file_canon.to_path_buf()) {
        return Err("Cyclic SFZ #include detected".into());
    }

    let raw = read_bounded_file(file_canon, MAX_SFZ_TEXT_BYTES)?;
    let text = String::from_utf8(raw).map_err(|_| "SFZ file must be valid UTF-8".to_string())?;
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(&text);
    let stripped = strip_block_comments(text)?;

    let parent_dir = file_canon.parent().unwrap_or(root_canon);
    let mut out = String::with_capacity(stripped.len());

    for line in stripped.lines() {
        let code_line = strip_line_comment(line);
        let trimmed = code_line.trim();
        if let Some(rest) = strip_directive_prefix(trimmed, "#include") {
            *include_count += 1;
            if *include_count > MAX_TOTAL_INCLUDES {
                active_stack.remove(file_canon);
                return Err("SFZ #include count limit exceeded".into());
            }
            let inc_path_str = rest.trim().trim_matches('"').trim();
            // Reject any external, network, or absolute include strictly.
            let inc_canon = resolve_inside_root(root_canon, parent_dir, inc_path_str)?;
            let ext = inc_canon
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if !matches!(ext.as_str(), "sfz" | "sfzh" | "txt") {
                active_stack.remove(file_canon);
                return Err("SFZ #include target must be an .sfz/.sfzh/.txt file".into());
            }
            let child = load_and_expand_sfz(
                &inc_canon,
                root_canon,
                depth + 1,
                include_count,
                active_stack,
            )?;
            if out.len() + child.len() > MAX_SFZ_TEXT_BYTES {
                active_stack.remove(file_canon);
                return Err("Expanded SFZ exceeds 4 MiB limit".into());
            }
            out.push_str(&child);
            out.push('\n');
        } else {
            out.push_str(code_line);
            out.push('\n');
        }
        if out.len() > MAX_SFZ_TEXT_BYTES {
            active_stack.remove(file_canon);
            return Err("Expanded SFZ exceeds 4 MiB limit".into());
        }
    }

    active_stack.remove(file_canon);
    Ok(out)
}

fn strip_directive_prefix<'a>(line: &'a str, directive: &str) -> Option<&'a str> {
    if line.len() < directive.len() {
        return None;
    }
    if line[..directive.len()].eq_ignore_ascii_case(directive) {
        let rest = &line[directive.len()..];
        if rest.is_empty() || rest.starts_with(char::is_whitespace) || rest.starts_with('"') {
            return Some(rest);
        }
    }
    None
}

fn strip_block_comments(text: &str) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if !closed {
                return Err("Unterminated block comment in SFZ".into());
            }
        } else {
            let ch = text[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

fn strip_line_comment(line: &str) -> &str {
    // Preserve URI schemes like http:// so path validation explicitly rejects them!
    let bytes = line.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'/' && bytes[i + 1] == b'/' {
            if i > 0 && bytes[i - 1] == b':' {
                i += 2;
                continue;
            }
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn expand_defines(text: &str) -> Result<String, String> {
    let mut defines: Vec<(String, String)> = Vec::new();
    let mut out = String::with_capacity(text.len());

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = strip_directive_prefix(trimmed, "#define") {
            let rest = rest.trim();
            let mut parts = rest.splitn(2, char::is_whitespace);
            let name = parts.next().unwrap_or("").trim();
            let value = parts.next().unwrap_or("").trim();
            if !name.starts_with('$') || name.len() < 2 {
                return Err("Invalid #define macro name in SFZ".into());
            }
            if let Some(existing) = defines.iter_mut().find(|(k, _)| k == name) {
                existing.1 = value.to_string();
            } else {
                if defines.len() >= MAX_DEFINES {
                    return Err("Too many #define macros in SFZ".into());
                }
                defines.push((name.to_string(), value.to_string()));
                // Keep longest names first so $FOOBAR expands before $FOO.
                defines.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
            }
            continue;
        }
        let mut expanded_line = line.to_string();
        if !defines.is_empty() && expanded_line.contains('$') {
            for (k, v) in &defines {
                if expanded_line.contains(k.as_str()) {
                    expanded_line = expanded_line.replace(k.as_str(), v.as_str());
                    if expanded_line.len() > MAX_SFZ_TEXT_BYTES {
                        return Err("SFZ macro expansion exceeds size limit".into());
                    }
                }
            }
        }
        out.push_str(&expanded_line);
        out.push('\n');
        if out.len() > MAX_SFZ_TEXT_BYTES {
            return Err("Expanded SFZ exceeds 4 MiB limit".into());
        }
    }
    Ok(out)
}

#[derive(Debug)]
enum Token {
    Header(String),
    Opcode(String, String),
}

/// Tokenize SFZ headers (`<...>`) and `opcode=value` pairs while preserving spaces
/// inside `sample=`, `default_path=`, and label opcode values.
fn tokenize_sfz(text: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    for raw_line in text.lines() {
        let line = strip_line_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            if bytes[i] == b'<' {
                let start = i + 1;
                if let Some(rel_end) = line[start..].find('>') {
                    let header = line[start..start + rel_end].trim().to_ascii_lowercase();
                    if !header.is_empty() {
                        tokens.push(Token::Header(header));
                    }
                    i = start + rel_end + 1;
                    continue;
                } else {
                    return Err("Unterminated SFZ header tag".into());
                }
            }

            // Parse opcode name up to '='
            let key_start = i;
            while i < bytes.len() && is_opcode_char(bytes[i]) {
                i += 1;
            }
            if i == key_start || i >= bytes.len() || bytes[i] != b'=' {
                // Skip unrecognized stray token safely.
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'<' {
                    i += 1;
                }
                continue;
            }
            let key = line[key_start..i].to_ascii_lowercase();
            i += 1; // skip '='

            // Determine value span.
            let val_start = i;
            let allow_spaces = key == "sample"
                || key == "default_path"
                || key.ends_with("_label")
                || key.starts_with("label_");
            if allow_spaces {
                // Consume until next '<header>' or whitespace followed by 'opcode='
                while i < bytes.len() {
                    if bytes[i] == b'<' {
                        break;
                    }
                    if bytes[i].is_ascii_whitespace() {
                        let mut look = i;
                        while look < bytes.len() && bytes[look].is_ascii_whitespace() {
                            look += 1;
                        }
                        if look < bytes.len()
                            && (bytes[look] == b'<' || looks_like_opcode(&line[look..]))
                        {
                            break;
                        }
                    }
                    i += 1;
                }
            } else {
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'<' {
                    i += 1;
                }
            }
            let val = line[val_start..i].trim().to_string();
            tokens.push(Token::Opcode(key, val));
        }
    }
    Ok(tokens)
}

#[inline]
fn is_opcode_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn looks_like_opcode(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    let mut j = 0;
    while j < bytes.len() && is_opcode_char(bytes[j]) {
        j += 1;
    }
    j > 0 && j < bytes.len() && bytes[j] == b'='
}

#[derive(Clone, Default)]
struct ScopeMap {
    opcodes: BTreeMap<String, String>,
}

fn build_instrument(
    title: String,
    normalized_sfz: String,
    raw_samples: Vec<Vec<u8>>,
    samples: Vec<SampleAsset>,
) -> Result<Instrument, String> {
    let tokens = tokenize_sfz(&normalized_sfz)?;
    let mut initial_cc = [0u8; 128];
    initial_cc[7] = 127; // Channel volume unity
    initial_cc[10] = 64; // Pan center
    initial_cc[11] = 127; // Expression unity

    let mut note_offset: i32 = 0;
    let mut octave_offset: i32 = 0;
    let mut global_polyphony: usize = MAX_VOICES;
    let mut sw_default_global: Option<u8> = None;

    let mut global = ScopeMap::default();
    let mut master = ScopeMap::default();
    let mut group = ScopeMap::default();
    let mut region = ScopeMap::default();
    let mut active_header = String::new();
    let mut regions: Vec<Region> = Vec::new();

    let flush_region = |global: &ScopeMap,
                        master: &ScopeMap,
                        group: &ScopeMap,
                        region: &ScopeMap,
                        note_shift: i32,
                        samples: &[SampleAsset],
                        sw_default_global: &mut Option<u8>,
                        regions: &mut Vec<Region>|
     -> Result<(), String> {
        if region.opcodes.is_empty() && group.opcodes.is_empty() {
            return Ok(());
        }
        let mut merged = global.opcodes.clone();
        for (k, v) in &master.opcodes {
            merged.insert(k.clone(), v.clone());
        }
        for (k, v) in &group.opcodes {
            merged.insert(k.clone(), v.clone());
        }
        for (k, v) in &region.opcodes {
            merged.insert(k.clone(), v.clone());
        }
        if !merged.contains_key("sample") {
            return Ok(());
        }
        if let Some(built) = compile_region(&merged, note_shift, samples, sw_default_global)? {
            if regions.len() >= MAX_REGIONS {
                return Err("SFZ exceeds maximum region count".into());
            }
            regions.push(built);
        }
        Ok(())
    };

    for tok in tokens {
        match tok {
            Token::Header(h) => {
                if active_header == "region" {
                    flush_region(
                        &global,
                        &master,
                        &group,
                        &region,
                        note_offset + octave_offset * 12,
                        &samples,
                        &mut sw_default_global,
                        &mut regions,
                    )?;
                    region.opcodes.clear();
                }
                match h.as_str() {
                    "global" => {
                        global.opcodes.clear();
                        master.opcodes.clear();
                        group.opcodes.clear();
                        region.opcodes.clear();
                    }
                    "master" => {
                        master.opcodes.clear();
                        group.opcodes.clear();
                        region.opcodes.clear();
                    }
                    "group" => {
                        group.opcodes.clear();
                        region.opcodes.clear();
                    }
                    "region" => {
                        region.opcodes.clear();
                    }
                    _ => {}
                }
                active_header = h;
            }
            Token::Opcode(k, v) => match active_header.as_str() {
                "control" => {
                    if k == "note_offset" {
                        if let Ok(n) = v.parse::<i32>() {
                            note_offset = n.clamp(-127, 127);
                        }
                    } else if k == "octave_offset" {
                        if let Ok(o) = v.parse::<i32>() {
                            octave_offset = o.clamp(-10, 10);
                        }
                    } else if let Some(cc) = parse_cc_suffix(&k, "set_cc") {
                        if let Ok(val) = v.parse::<i32>() {
                            initial_cc[cc as usize] = val.clamp(0, 127) as u8;
                        }
                    } else if let Some(cc) = parse_cc_suffix(&k, "set_hdcc") {
                        if let Ok(val) = v.parse::<f32>() {
                            if val.is_finite() {
                                initial_cc[cc as usize] =
                                    (val.clamp(0.0, 1.0) * 127.0).round() as u8;
                            }
                        }
                    }
                }
                "global" => {
                    if k == "polyphony" {
                        if let Ok(p) = v.parse::<usize>() {
                            global_polyphony = p.clamp(1, MAX_VOICES);
                        }
                    }
                    insert_scope_opcode(&mut global.opcodes, k, v);
                }
                "master" => {
                    insert_scope_opcode(&mut master.opcodes, k, v);
                }
                "group" => {
                    insert_scope_opcode(&mut group.opcodes, k, v);
                }
                "region" => {
                    insert_scope_opcode(&mut region.opcodes, k, v);
                }
                _ => {
                    // Ignore <curve>, <effect>, <midi> or pre-header opcodes cleanly.
                }
            },
        }
    }

    if active_header == "region" {
        flush_region(
            &global,
            &master,
            &group,
            &region,
            note_offset + octave_offset * 12,
            &samples,
            &mut sw_default_global,
            &mut regions,
        )?;
    }

    if regions.is_empty() {
        return Err("SFZ contains no playable regions".into());
    }

    Ok(Instrument {
        title,
        normalized_sfz,
        raw_samples,
        samples,
        regions,
        initial_cc,
        sw_default: sw_default_global,
        polyphony: global_polyphony,
    })
}

fn insert_scope_opcode(map: &mut BTreeMap<String, String>, k: String, v: String) {
    if k == "key" {
        map.insert("lokey".to_string(), v.clone());
        map.insert("hikey".to_string(), v.clone());
        map.insert("pitch_keycenter".to_string(), v);
    } else {
        map.insert(k, v);
    }
}

fn compile_region(
    map: &BTreeMap<String, String>,
    note_shift: i32,
    samples: &[SampleAsset],
    sw_default_global: &mut Option<u8>,
) -> Result<Option<Region>, String> {
    let sample_ref = map
        .get("sample")
        .ok_or_else(|| "Region missing sample".to_string())?;
    let idx_str = sample_ref
        .strip_prefix('@')
        .ok_or_else(|| "Unresolved sample reference in SFZ bundle".to_string())?;
    let sample_idx = idx_str
        .parse::<usize>()
        .map_err(|_| "Invalid sample index in SFZ bundle".to_string())?;
    if sample_idx >= samples.len() {
        return Err("Out-of-range sample index in SFZ bundle".into());
    }

    // Check end=-1 (disabled region per SFZ spec).
    if let Some(end_str) = map.get("end") {
        if let Ok(e) = end_str.parse::<i64>() {
            if e < 0 {
                return Ok(None);
            }
        }
    }

    let shift_note = |n: i32| (n + note_shift).clamp(0, 127) as u8;

    let mut lokey: u8 = 0;
    let mut hikey: u8 = 127;
    let mut pitch_keycenter: i16 = 60;
    if let Some(v) = map.get("key") {
        if let Some(k) = parse_note(v) {
            let sk = shift_note(k);
            lokey = sk;
            hikey = sk;
            pitch_keycenter = sk as i16;
        }
    }
    if let Some(v) = map.get("lokey") {
        if let Some(k) = parse_note(v) {
            lokey = shift_note(k);
        }
    }
    if let Some(v) = map.get("hikey") {
        if let Some(k) = parse_note(v) {
            hikey = shift_note(k);
        }
    }
    if let Some(v) = map.get("pitch_keycenter") {
        if let Some(k) = parse_note(v) {
            pitch_keycenter = shift_note(k) as i16;
        }
    }
    if lokey > hikey {
        return Ok(None);
    }

    let lovel = get_u8(map, "lovel", 0).min(127);
    let hivel = get_u8(map, "hivel", 127).min(127);
    if lovel > hivel {
        return Ok(None);
    }

    let lochan = get_u8(map, "lochan", 1).clamp(1, 16) - 1;
    let hichan = get_u8(map, "hichan", 16).clamp(1, 16) - 1;
    let loprog = get_u8(map, "loprog", 0).min(127);
    let hiprog = get_u8(map, "hiprog", 127).min(127);
    let lobend = get_i32(map, "lobend", -8192).clamp(-8192, 8191) as i16;
    let hibend = get_i32(map, "hibend", 8191).clamp(-8192, 8191) as i16;

    let lorand = get_f32(map, "lorand", 0.0).clamp(0.0, 1.0);
    let hirand = get_f32(map, "hirand", 1.0).clamp(0.0, 1.0);
    let seq_length = get_u32(map, "seq_length", 1).clamp(1, 1024) as u16;
    let seq_position = get_u32(map, "seq_position", 1).clamp(1, seq_length as u32) as u16;

    let sw_lokey = map
        .get("sw_lokey")
        .and_then(|v| parse_note(v))
        .map(shift_note);
    let sw_hikey = map
        .get("sw_hikey")
        .and_then(|v| parse_note(v))
        .map(shift_note);
    let sw_last = map
        .get("sw_last")
        .and_then(|v| parse_note(v))
        .map(shift_note);
    let sw_down = map
        .get("sw_down")
        .and_then(|v| parse_note(v))
        .map(shift_note);
    let sw_up = map.get("sw_up").and_then(|v| parse_note(v)).map(shift_note);
    let sw_previous = map
        .get("sw_previous")
        .and_then(|v| parse_note(v))
        .map(shift_note);
    if let Some(sw_def) = map
        .get("sw_default")
        .and_then(|v| parse_note(v))
        .map(shift_note)
    {
        if sw_default_global.is_none() {
            *sw_default_global = Some(sw_def);
        }
    }

    let trigger = match map.get("trigger").map(String::as_str) {
        Some("release") => TriggerMode::Release,
        Some("release_key") => TriggerMode::ReleaseKey,
        Some("first") => TriggerMode::First,
        Some("legato") => TriggerMode::Legato,
        _ => TriggerMode::Attack,
    };

    let loop_mode_raw = map.get("loop_mode").or_else(|| map.get("loopmode"));
    let loop_mode = match loop_mode_raw.map(String::as_str) {
        Some("one_shot") => LoopMode::OneShot,
        Some("loop_continuous") => LoopMode::LoopContinuous,
        Some("loop_sustain") => LoopMode::LoopSustain,
        Some("no_loop") => LoopMode::NoLoop,
        _ => {
            if map.contains_key("loop_start") || map.contains_key("loopstart") {
                LoopMode::LoopContinuous
            } else {
                LoopMode::NoLoop
            }
        }
    };
    let loop_type = match map.get("loop_type").map(String::as_str) {
        Some("backward") => LoopType::Backward,
        Some("alternate") => LoopType::Alternate,
        _ => LoopType::Forward,
    };
    let loop_start = map
        .get("loop_start")
        .or_else(|| map.get("loopstart"))
        .and_then(|v| v.parse::<usize>().ok());
    let loop_end = map
        .get("loop_end")
        .or_else(|| map.get("loopend"))
        .and_then(|v| v.parse::<usize>().ok());
    let loop_crossfade = get_f32(map, "loop_crossfade", 0.0).clamp(0.0, 10.0);
    let loop_count = map.get("count").and_then(|v| v.parse::<u32>().ok());

    let off_mode = match map.get("off_mode").map(String::as_str) {
        Some("normal") => OffMode::Normal,
        Some("time") => OffMode::Time,
        _ => OffMode::Fast,
    };
    let off_time = get_f32(map, "off_time", DEFAULT_OFF_TIME_SECS).clamp(0.001, 10.0);

    let cutoff = map
        .get("cutoff")
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);
    let fil_type = if cutoff.is_some() {
        match map
            .get("fil_type")
            .or_else(|| map.get("filter_type"))
            .map(String::as_str)
        {
            Some("lpf_1p") => FilterType::Lpf1p,
            Some("lpf_4p") => FilterType::Lpf4p,
            Some("hpf_1p") => FilterType::Hpf1p,
            Some("hpf_2p") => FilterType::Hpf2p,
            Some("hpf_4p") => FilterType::Hpf4p,
            Some("bpf_2p") => FilterType::Bpf2p,
            Some("brf_2p") => FilterType::Brf2p,
            _ => FilterType::Lpf2p,
        }
    } else {
        FilterType::None
    };

    // Collect CC-indexed opcodes cleanly.
    let mut cc_lo: BTreeMap<u8, u8> = BTreeMap::new();
    let mut cc_hi: BTreeMap<u8, u8> = BTreeMap::new();
    let mut xfin_cc_lo: BTreeMap<u8, u8> = BTreeMap::new();
    let mut xfin_cc_hi: BTreeMap<u8, u8> = BTreeMap::new();
    let mut xfout_cc_lo: BTreeMap<u8, u8> = BTreeMap::new();
    let mut xfout_cc_hi: BTreeMap<u8, u8> = BTreeMap::new();

    let mut offset_cc = Vec::new();
    let mut pitch_cc = Vec::new();
    let mut gain_cc = Vec::new();
    let mut amp_cc = Vec::new();
    let mut pan_cc = Vec::new();
    let mut cutoff_cc = Vec::new();
    let mut resonance_cc = Vec::new();
    let mut ampeg_attack_cc = Vec::new();
    let mut ampeg_decay_cc = Vec::new();
    let mut ampeg_sustain_cc = Vec::new();
    let mut ampeg_release_cc = Vec::new();

    for (k, v) in map {
        if let Some(cc) = parse_cc_suffix(k, "locc") {
            if let Ok(n) = v.parse::<i32>() {
                cc_lo.insert(cc, n.clamp(0, 127) as u8);
            }
        } else if let Some(cc) = parse_cc_suffix(k, "hicc") {
            if let Ok(n) = v.parse::<i32>() {
                cc_hi.insert(cc, n.clamp(0, 127) as u8);
            }
        } else if let Some(cc) = parse_cc_suffix(k, "xfin_locc") {
            if let Ok(n) = v.parse::<i32>() {
                xfin_cc_lo.insert(cc, n.clamp(0, 127) as u8);
            }
        } else if let Some(cc) = parse_cc_suffix(k, "xfin_hicc") {
            if let Ok(n) = v.parse::<i32>() {
                xfin_cc_hi.insert(cc, n.clamp(0, 127) as u8);
            }
        } else if let Some(cc) = parse_cc_suffix(k, "xfout_locc") {
            if let Ok(n) = v.parse::<i32>() {
                xfout_cc_lo.insert(cc, n.clamp(0, 127) as u8);
            }
        } else if let Some(cc) = parse_cc_suffix(k, "xfout_hicc") {
            if let Ok(n) = v.parse::<i32>() {
                xfout_cc_hi.insert(cc, n.clamp(0, 127) as u8);
            }
        } else if let Some(cc) =
            parse_cc_suffix(k, "offset_cc").or_else(|| parse_cc_suffix(k, "offset_oncc"))
        {
            if let Ok(val) = v.parse::<f32>() {
                if val.is_finite() {
                    offset_cc.push((cc, val));
                }
            }
        } else if let Some(cc) = parse_cc_suffix(k, "pitch_oncc")
            .or_else(|| parse_cc_suffix(k, "tune_oncc"))
            .or_else(|| parse_cc_suffix(k, "pitch_cc"))
        {
            if let Ok(val) = v.parse::<f32>() {
                if val.is_finite() {
                    pitch_cc.push((cc, val));
                }
            }
        } else if let Some(cc) = parse_cc_suffix(k, "gain_cc")
            .or_else(|| parse_cc_suffix(k, "gain_oncc"))
            .or_else(|| parse_cc_suffix(k, "volume_oncc"))
        {
            if let Ok(val) = v.parse::<f32>() {
                if val.is_finite() {
                    gain_cc.push((cc, val));
                }
            }
        } else if let Some(cc) =
            parse_cc_suffix(k, "amplitude_oncc").or_else(|| parse_cc_suffix(k, "amplitude_cc"))
        {
            if let Ok(val) = v.parse::<f32>() {
                if val.is_finite() {
                    amp_cc.push((cc, val));
                }
            }
        } else if let Some(cc) =
            parse_cc_suffix(k, "pan_oncc").or_else(|| parse_cc_suffix(k, "pan_cc"))
        {
            if let Ok(val) = v.parse::<f32>() {
                if val.is_finite() {
                    pan_cc.push((cc, val));
                }
            }
        } else if let Some(cc) =
            parse_cc_suffix(k, "cutoff_oncc").or_else(|| parse_cc_suffix(k, "cutoff_cc"))
        {
            if let Ok(val) = v.parse::<f32>() {
                if val.is_finite() {
                    cutoff_cc.push((cc, val));
                }
            }
        } else if let Some(cc) =
            parse_cc_suffix(k, "resonance_oncc").or_else(|| parse_cc_suffix(k, "resonance_cc"))
        {
            if let Ok(val) = v.parse::<f32>() {
                if val.is_finite() {
                    resonance_cc.push((cc, val));
                }
            }
        } else if let Some(cc) = parse_cc_suffix(k, "ampeg_attack_oncc") {
            if let Ok(val) = v.parse::<f32>() {
                if val.is_finite() {
                    ampeg_attack_cc.push((cc, val));
                }
            }
        } else if let Some(cc) = parse_cc_suffix(k, "ampeg_decay_oncc") {
            if let Ok(val) = v.parse::<f32>() {
                if val.is_finite() {
                    ampeg_decay_cc.push((cc, val));
                }
            }
        } else if let Some(cc) = parse_cc_suffix(k, "ampeg_sustain_oncc") {
            if let Ok(val) = v.parse::<f32>() {
                if val.is_finite() {
                    ampeg_sustain_cc.push((cc, val));
                }
            }
        } else if let Some(cc) = parse_cc_suffix(k, "ampeg_release_oncc") {
            if let Ok(val) = v.parse::<f32>() {
                if val.is_finite() {
                    ampeg_release_cc.push((cc, val));
                }
            }
        }
    }

    let mut all_cc_range_keys: HashSet<u8> = HashSet::new();
    all_cc_range_keys.extend(cc_lo.keys().copied());
    all_cc_range_keys.extend(cc_hi.keys().copied());
    let mut cc_ranges: Vec<(u8, u8, u8)> = all_cc_range_keys
        .into_iter()
        .map(|cc| {
            let lo = cc_lo.get(&cc).copied().unwrap_or(0);
            let hi = cc_hi.get(&cc).copied().unwrap_or(127);
            (cc, lo, hi)
        })
        .collect();
    cc_ranges.sort_by_key(|x| x.0);

    let mut all_xf_cc_keys: HashSet<u8> = HashSet::new();
    all_xf_cc_keys.extend(xfin_cc_lo.keys().copied());
    all_xf_cc_keys.extend(xfin_cc_hi.keys().copied());
    all_xf_cc_keys.extend(xfout_cc_lo.keys().copied());
    all_xf_cc_keys.extend(xfout_cc_hi.keys().copied());
    let mut xf_cc: Vec<CcXfade> = all_xf_cc_keys
        .into_iter()
        .map(|cc| CcXfade {
            cc,
            in_lo: xfin_cc_lo.get(&cc).copied().unwrap_or(0),
            in_hi: xfin_cc_hi.get(&cc).copied().unwrap_or(0),
            out_lo: xfout_cc_lo.get(&cc).copied().unwrap_or(127),
            out_hi: xfout_cc_hi.get(&cc).copied().unwrap_or(127),
        })
        .collect();
    xf_cc.sort_by_key(|x| x.cc);

    let parse_curve = |k: &str| match map.get(k).map(String::as_str) {
        Some("gain") => XfCurve::Gain,
        _ => XfCurve::Power,
    };

    let parse_note_u8 = |k: &str, default: u8| {
        map.get(k)
            .and_then(|v| parse_note(v))
            .map(shift_note)
            .unwrap_or(default)
    };

    Ok(Some(Region {
        sample_idx,
        offset: get_u32(map, "offset", 0) as usize,
        offset_random: get_u32(map, "offset_random", 0) as usize,
        offset_cc,
        end: map.get("end").and_then(|v| v.parse::<usize>().ok()),
        reverse: map.get("direction").map(String::as_str) == Some("reverse"),
        delay: get_f32(map, "delay", 0.0).clamp(0.0, 30.0),
        delay_random: get_f32(map, "delay_random", 0.0).clamp(0.0, 30.0),
        delay_samples: get_u32(map, "delay_samples", 0) as usize,
        loop_mode,
        loop_type,
        loop_start,
        loop_end,
        loop_crossfade,
        loop_count,

        lokey,
        hikey,
        lovel,
        hivel,
        lochan,
        hichan,
        loprog,
        hiprog,
        lobend,
        hibend,
        lorand,
        hirand,
        seq_length,
        seq_position,
        cc_ranges,
        sw_lokey,
        sw_hikey,
        sw_last,
        sw_down,
        sw_up,
        sw_previous,
        trigger,
        rt_decay: get_f32(map, "rt_decay", 0.0).clamp(0.0, 200.0),

        xfin_lokey: parse_note_u8("xfin_lokey", 0),
        xfin_hikey: parse_note_u8("xfin_hikey", 0),
        xfout_lokey: parse_note_u8("xfout_lokey", 127),
        xfout_hikey: parse_note_u8("xfout_hikey", 127),
        xf_keycurve: parse_curve("xf_keycurve"),
        xfin_lovel: get_u8(map, "xfin_lovel", 0).min(127),
        xfin_hivel: get_u8(map, "xfin_hivel", 0).min(127),
        xfout_lovel: get_u8(map, "xfout_lovel", 127).min(127),
        xfout_hivel: get_u8(map, "xfout_hivel", 127).min(127),
        xf_velcurve: parse_curve("xf_velcurve"),
        xf_cc,
        xf_cccurve: parse_curve("xf_cccurve"),

        pitch_keycenter,
        pitch_keytrack: get_f32(map, "pitch_keytrack", 100.0).clamp(-1200.0, 1200.0),
        pitch_veltrack: get_f32(map, "pitch_veltrack", 0.0).clamp(-9600.0, 9600.0),
        pitch_random: get_f32(map, "pitch_random", 0.0).clamp(0.0, 9600.0),
        transpose: get_f32(map, "transpose", 0.0).clamp(-127.0, 127.0),
        tune: get_f32(map, "tune", 0.0).clamp(-9600.0, 9600.0),
        bend_up: get_f32(map, "bend_up", 200.0).clamp(-9600.0, 9600.0),
        bend_down: get_f32(map, "bend_down", -200.0).clamp(-9600.0, 9600.0),
        pitch_cc,

        volume_db: get_f32(map, "volume", 0.0).clamp(-144.0, 24.0),
        amplitude_pct: get_f32(map, "amplitude", 100.0).clamp(0.0, 1000.0),
        amp_veltrack: get_f32(map, "amp_veltrack", 100.0).clamp(-100.0, 100.0),
        amp_keycenter: parse_note_u8("amp_keycenter", 60) as i16,
        amp_keytrack: get_f32(map, "amp_keytrack", 0.0).clamp(-96.0, 12.0),
        amp_random: get_f32(map, "amp_random", 0.0).clamp(0.0, 24.0),
        pan: get_f32(map, "pan", 0.0).clamp(-100.0, 100.0),
        width: get_f32(map, "width", 100.0).clamp(-100.0, 100.0),
        position: get_f32(map, "position", 0.0).clamp(-100.0, 100.0),
        gain_cc,
        amp_cc,
        pan_cc,
        gain_chanaft: get_f32(map, "gain_chanaft", 0.0).clamp(-96.0, 24.0),

        ampeg_delay: get_f32(map, "ampeg_delay", 0.0).clamp(0.0, 100.0),
        ampeg_start: (get_f32(map, "ampeg_start", 0.0) / 100.0).clamp(0.0, 1.0),
        ampeg_attack: get_f32(map, "ampeg_attack", 0.0).clamp(0.0, 100.0),
        ampeg_hold: get_f32(map, "ampeg_hold", 0.0).clamp(0.0, 100.0),
        ampeg_decay: get_f32(map, "ampeg_decay", 0.0).clamp(0.0, 100.0),
        ampeg_sustain: (get_f32(map, "ampeg_sustain", 100.0) / 100.0).clamp(0.0, 1.0),
        ampeg_release: get_f32(map, "ampeg_release", DEFAULT_RELEASE_SECS).clamp(0.001, 100.0),
        ampeg_vel2delay: get_f32(map, "ampeg_vel2delay", 0.0).clamp(-100.0, 100.0),
        ampeg_vel2attack: get_f32(map, "ampeg_vel2attack", 0.0).clamp(-100.0, 100.0),
        ampeg_vel2hold: get_f32(map, "ampeg_vel2hold", 0.0).clamp(-100.0, 100.0),
        ampeg_vel2decay: get_f32(map, "ampeg_vel2decay", 0.0).clamp(-100.0, 100.0),
        ampeg_vel2sustain: get_f32(map, "ampeg_vel2sustain", 0.0).clamp(-100.0, 100.0),
        ampeg_vel2release: get_f32(map, "ampeg_vel2release", 0.0).clamp(-100.0, 100.0),
        ampeg_attack_cc,
        ampeg_decay_cc,
        ampeg_sustain_cc,
        ampeg_release_cc,

        fil_type,
        cutoff,
        resonance_db: get_f32(map, "resonance", 0.0).clamp(0.0, 40.0),
        fil_keycenter: parse_note_u8("fil_keycenter", 60) as i16,
        fil_keytrack: get_f32(map, "fil_keytrack", 0.0).clamp(0.0, 1200.0),
        fil_veltrack: get_f32(map, "fil_veltrack", 0.0).clamp(-9600.0, 9600.0),
        cutoff_cc,
        resonance_cc,
        cutoff_chanaft: get_f32(map, "cutoff_chanaft", 0.0).clamp(-9600.0, 9600.0),
        fileg_attack: get_f32(map, "fileg_attack", 0.0).clamp(0.0, 100.0),
        fileg_decay: get_f32(map, "fileg_decay", 0.0).clamp(0.0, 100.0),
        fileg_sustain: (get_f32(map, "fileg_sustain", 100.0) / 100.0).clamp(0.0, 1.0),
        fileg_release: get_f32(map, "fileg_release", DEFAULT_RELEASE_SECS).clamp(0.001, 100.0),
        fileg_depth: get_f32(map, "fileg_depth", 0.0).clamp(-12000.0, 12000.0),

        pitchlfo_freq: get_f32(map, "pitchlfo_freq", 0.0).clamp(0.0, 20.0),
        pitchlfo_depth: get_f32(map, "pitchlfo_depth", 0.0).clamp(-1200.0, 1200.0),
        pitchlfo_depth_cc1: get_f32(map, "pitchlfo_depthcc1", 0.0)
            + get_f32(map, "pitchlfo_depth_oncc1", 0.0),
        pitchlfo_depth_chanaft: get_f32(map, "pitchlfo_depthchanaft", 0.0),
        pitchlfo_delay: get_f32(map, "pitchlfo_delay", 0.0).clamp(0.0, 30.0),
        pitchlfo_fade: get_f32(map, "pitchlfo_fade", 0.0).clamp(0.0, 30.0),
        amplfo_freq: get_f32(map, "amplfo_freq", 0.0).clamp(0.0, 20.0),
        amplfo_depth: get_f32(map, "amplfo_depth", 0.0).clamp(-24.0, 24.0),
        amplfo_depth_cc1: get_f32(map, "amplfo_depthcc1", 0.0)
            + get_f32(map, "amplfo_depth_oncc1", 0.0),
        amplfo_delay: get_f32(map, "amplfo_delay", 0.0).clamp(0.0, 30.0),
        amplfo_fade: get_f32(map, "amplfo_fade", 0.0).clamp(0.0, 30.0),
        fillfo_freq: get_f32(map, "fillfo_freq", 0.0).clamp(0.0, 20.0),
        fillfo_depth: get_f32(map, "fillfo_depth", 0.0).clamp(-12000.0, 12000.0),
        fillfo_depth_cc1: get_f32(map, "fillfo_depthcc1", 0.0)
            + get_f32(map, "fillfo_depth_oncc1", 0.0),
        fillfo_delay: get_f32(map, "fillfo_delay", 0.0).clamp(0.0, 30.0),
        fillfo_fade: get_f32(map, "fillfo_fade", 0.0).clamp(0.0, 30.0),

        group: get_u32(map, "group", 0),
        off_by: get_u32(map, "off_by", 0),
        off_mode,
        off_time,
        polyphony: get_u32(map, "polyphony", MAX_VOICES as u32).clamp(1, MAX_VOICES as u32) as u16,
        note_polyphony: get_u32(map, "note_polyphony", 0).min(MAX_VOICES as u32) as u16,
    }))
}

fn parse_cc_suffix(opcode: &str, prefix: &str) -> Option<u8> {
    let rest = opcode.strip_prefix(prefix)?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let cc = rest.parse::<u16>().ok()?;
    if cc <= 127 { Some(cc as u8) } else { None }
}

/// Parse MIDI note number (`0..=127`) or SFZ note name (`c-1` = 0, `c4` = 60, `g9` = 127).
fn parse_note(raw: &str) -> Option<i32> {
    let s = raw.trim();
    if let Ok(n) = s.parse::<i32>() {
        return Some(n.clamp(0, 127));
    }
    let bytes = s.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let base = match bytes[0].to_ascii_lowercase() {
        b'c' => 0,
        b'd' => 2,
        b'e' => 4,
        b'f' => 5,
        b'g' => 7,
        b'a' => 9,
        b'b' => 11,
        _ => return None,
    };
    let (acc, oct_idx) = match bytes[1] {
        b'#' => (1, 2),
        b'b' | b'B' => (-1, 2),
        _ => (0, 1),
    };
    let oct = s.get(oct_idx..)?.parse::<i32>().ok()?;
    let midi = (oct + 1) * 12 + base + acc;
    if (0..=127).contains(&midi) {
        Some(midi)
    } else {
        None
    }
}

fn get_u8(map: &BTreeMap<String, String>, key: &str, default: u8) -> u8 {
    map.get(key)
        .and_then(|v| v.parse::<i32>().ok())
        .map(|n| n.clamp(0, 255) as u8)
        .unwrap_or(default)
}

fn get_i32(map: &BTreeMap<String, String>, key: &str, default: i32) -> i32 {
    map.get(key)
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(default)
}

fn get_u32(map: &BTreeMap<String, String>, key: &str, default: u32) -> u32 {
    map.get(key)
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(default)
}

fn get_f32(map: &BTreeMap<String, String>, key: &str, default: f32) -> f32 {
    map.get(key)
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

// ---------------------------------------------------------------------------
// WAV `smpl` Loop Metadata Helper & Bundle Serialization Helpers
// ---------------------------------------------------------------------------

fn parse_wav_smpl_loop(bytes: &[u8], total_frames: usize) -> Option<(usize, usize)> {
    if total_frames < 2 || bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let end = (u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize)
        .checked_add(8)?
        .min(bytes.len());
    let mut pos = 12usize;
    while pos + 8 <= end {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.checked_add(size)?;
        if body_end > end {
            return None;
        }
        if id == b"smpl" && size >= 60 {
            let body = &bytes[body_start..body_end];
            let num_loops = u32::from_le_bytes([body[28], body[29], body[30], body[31]]);
            if num_loops >= 1 && body.len() >= 36 + 24 {
                let start = u32::from_le_bytes([body[44], body[45], body[46], body[47]]) as usize;
                let stop = u32::from_le_bytes([body[48], body[49], body[50], body[51]]) as usize;
                if stop > start && stop < total_frames {
                    return Some((start, stop));
                }
            }
        }
        pos = body_end + (size & 1);
    }
    None
}

fn estimate_bundle_size(inst: &Instrument) -> Result<usize, String> {
    let mut total = 8usize + 4 + 4 + 4 + inst.title.len() + 4 + inst.normalized_sfz.len() + 4;
    for raw in &inst.raw_samples {
        total = total
            .checked_add(4)
            .and_then(|t| t.checked_add(raw.len()))
            .ok_or_else(|| "Bundle size overflow".to_string())?;
    }
    Ok(total)
}

fn read_u32_le(bytes: &[u8], cur: &mut usize) -> Result<u32, String> {
    let s = read_slice(bytes, cur, 4)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_slice<'a>(bytes: &'a [u8], cur: &mut usize, len: usize) -> Result<&'a [u8], String> {
    let end = cur
        .checked_add(len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| "Truncated SFZ bundle".to_string())?;
    let out = &bytes[*cur..end];
    *cur = end;
    Ok(out)
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

// ---------------------------------------------------------------------------
// Comprehensive Synthetic Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "atlas-sfz-test-{}-{}-{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_wav_pcm16(frames: &[[f32; 2]], rate: u32, smpl_loop: Option<(u32, u32)>) -> Vec<u8> {
        let data_bytes = frames.len() * 4;
        let smpl_chunk_bytes = if smpl_loop.is_some() { 8 + 60 } else { 0 };
        let riff_size = 4 + (8 + 16) + (8 + data_bytes) + smpl_chunk_bytes;
        let mut out = Vec::with_capacity(8 + riff_size);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(riff_size as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&2u16.to_le_bytes()); // stereo
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 4).to_le_bytes());
        out.extend_from_slice(&4u16.to_le_bytes()); // block align
        out.extend_from_slice(&16u16.to_le_bytes()); // bits
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
        for &[l, r] in frames {
            let li = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            let ri = (r.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            out.extend_from_slice(&li.to_le_bytes());
            out.extend_from_slice(&ri.to_le_bytes());
        }
        if let Some((ls, le)) = smpl_loop {
            out.extend_from_slice(b"smpl");
            out.extend_from_slice(&60u32.to_le_bytes());
            let mut body = [0u8; 60];
            body[28..32].copy_from_slice(&1u32.to_le_bytes()); // 1 loop
            body[44..48].copy_from_slice(&ls.to_le_bytes());
            body[48..52].copy_from_slice(&le.to_le_bytes());
            out.extend_from_slice(&body);
        }
        out
    }

    fn make_aiff_pcm16(frames: &[[f32; 2]], rate: u32) -> Vec<u8> {
        let ssnd_data = frames.len() * 4;
        let ssnd_size = 8 + ssnd_data;
        let form_size = 4 + (8 + 18) + (8 + ssnd_size);
        let mut out = Vec::with_capacity(8 + form_size);
        out.extend_from_slice(b"FORM");
        out.extend_from_slice(&(form_size as u32).to_be_bytes());
        out.extend_from_slice(b"AIFF");
        out.extend_from_slice(b"COMM");
        out.extend_from_slice(&18u32.to_be_bytes());
        out.extend_from_slice(&2u16.to_be_bytes()); // stereo
        out.extend_from_slice(&(frames.len() as u32).to_be_bytes());
        out.extend_from_slice(&16u16.to_be_bytes());
        out.extend_from_slice(&encode_ieee80(rate as f64));
        out.extend_from_slice(b"SSND");
        out.extend_from_slice(&(ssnd_size as u32).to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes()); // offset
        out.extend_from_slice(&0u32.to_be_bytes()); // blockSize
        for &[l, r] in frames {
            let li = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            let ri = (r.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            out.extend_from_slice(&li.to_be_bytes());
            out.extend_from_slice(&ri.to_be_bytes());
        }
        out
    }

    fn encode_ieee80(val: f64) -> [u8; 10] {
        let mut out = [0u8; 10];
        if val <= 0.0 {
            return out;
        }
        let exp = val.log2().floor() as i32;
        let mant = (val / 2.0f64.powi(exp) * (1u64 << 63) as f64).round() as u64;
        let biased = (exp + 16383) as u16;
        out[0..2].copy_from_slice(&biased.to_be_bytes());
        out[2..10].copy_from_slice(&mant.to_be_bytes());
        out
    }

    fn sine_clip(freq_l: f32, freq_r: f32, rate: u32, len: usize, amp: f32) -> Vec<[f32; 2]> {
        (0..len)
            .map(|i| {
                let t = i as f32 / rate as f32;
                [
                    amp * (TAU * freq_l * t).sin(),
                    amp * (TAU * freq_r * t).sin(),
                ]
            })
            .collect()
    }

    fn const_clip(l: f32, r: f32, len: usize) -> Vec<[f32; 2]> {
        vec![[l, r]; len]
    }

    fn rms(buf: &[[f32; 2]]) -> (f32, f32) {
        let n = buf.len().max(1) as f32;
        let l = (buf.iter().map(|f| f[0] * f[0]).sum::<f32>() / n).sqrt();
        let r = (buf.iter().map(|f| f[1] * f[1]).sum::<f32>() / n).sqrt();
        (l, r)
    }

    #[test]
    fn api_send_sync_traits() {
        fn assert_file<T: Clone + Send + Sync>() {}
        fn assert_player<T: Send>() {}
        assert_file::<File>();
        assert_player::<Player>();
    }

    #[test]
    fn parse_note_names_and_numbers() {
        assert_eq!(parse_note("0"), Some(0));
        assert_eq!(parse_note("60"), Some(60));
        assert_eq!(parse_note("c-1"), Some(0));
        assert_eq!(parse_note("C4"), Some(60));
        assert_eq!(parse_note("f#2"), Some(42));
        assert_eq!(parse_note("Bb3"), Some(58));
        assert_eq!(parse_note("g9"), Some(127));
        assert_eq!(parse_note("z4"), None);
    }

    #[test]
    fn multi_region_wav_aiff_velocity_pan_and_bundle_roundtrip() {
        let dir = temp_dir("multi");
        let sub = dir.join("Samples");
        fs::create_dir_all(&sub).unwrap();
        let wav_low = make_wav_pcm16(&const_clip(0.5, 0.25, 2400), 48_000, None);
        let aiff_hi = make_aiff_pcm16(&const_clip(0.2, 0.8, 2400), 48_000);
        fs::write(sub.join("soft layer.wav"), &wav_low).unwrap();
        fs::write(sub.join("hard layer.aiff"), &aiff_hi).unwrap();

        let sfz = r#"
// Multi-region WAV + AIFF test with spaces in sample filenames
<control>
default_path=Samples\

<global>
ampeg_attack=0
ampeg_release=0.02

<master>
volume=0

<group>
lokey=c4 hikey=c5 pitch_keycenter=c4
<region> sample=soft layer.wav lovel=1 hivel=64 pan=-50
<region> sample=hard layer.aiff lovel=65 hivel=127 pan=50
"#;
        let sfz_path = dir.join("My Test Piano.sfz");
        fs::write(&sfz_path, sfz).unwrap();

        let file = File::open(47, &sfz_path).unwrap();
        assert_eq!(file.title(), "My Test Piano");

        let encoded = file.encode();
        assert!(encoded.len() < MAX_BUNDLE_BYTES);
        // Verify host directory path is NOT leaked into encoded bundle.
        let dir_str = dir.to_string_lossy();
        assert!(
            !encoded
                .windows(dir_str.len())
                .any(|w| w == dir_str.as_bytes()),
            "Bundle leaked host path"
        );

        // Delete original files to prove decode performs ZERO filesystem I/O.
        fs::remove_dir_all(&dir).unwrap();

        let decoded = File::decode(47, &encoded).unwrap();
        assert_eq!(decoded.title(), "My Test Piano");
        assert_eq!(decoded.encode(), encoded);

        let mut p_orig = file.prepare(47, 48_000.0).unwrap();
        let mut p_dec = decoded.prepare(47, 48_000.0).unwrap();
        // Neutral knobs for ID 47: vel=0.72, start=0.0, tune=0.5, decay=0.5
        p_orig.update([0.72, 0.0, 0.5, 0.5], 60, 120.0);
        p_dec.update([0.72, 0.0, 0.5, 0.5], 60, 120.0);

        // Soft velocity hits soft layer (pan -50 -> L > R)
        p_orig.midi([0x90, 60, 40]);
        p_dec.midi([0x90, 60, 40]);
        let mut buf_orig = Vec::new();
        let mut buf_dec = Vec::new();
        for _ in 0..512 {
            buf_orig.push(p_orig.tick([0.0; 2]));
            buf_dec.push(p_dec.tick([0.0; 2]));
        }
        assert_eq!(buf_orig, buf_dec);
        let (sl, sr) = rms(&buf_orig);
        assert!(
            sl > sr && sl > 0.01,
            "expected left-panned soft layer: {sl} vs {sr}"
        );

        // Hard velocity hits hard AIFF layer (pan +50 -> R > L) and louder than soft velocity
        p_dec.reset();
        p_dec.midi([0x90, 60, 120]);
        let hard_buf: Vec<_> = (0..512).map(|_| p_dec.tick([0.0; 2])).collect();
        let (hl, hr) = rms(&hard_buf);
        assert!(
            hr > hl && hr > sl * 2.0,
            "expected right-panned louder hard layer: {hl}, {hr} vs {sl}"
        );
    }

    #[test]
    fn round_robin_and_choke_groups() {
        let dir = temp_dir("rr-choke");
        let rr1 = make_wav_pcm16(&const_clip(0.8, 0.0, 4800), 48_000, None);
        let rr2 = make_wav_pcm16(&const_clip(0.0, 0.8, 4800), 48_000, None);
        let hat_closed = make_wav_pcm16(&const_clip(0.4, 0.4, 1200), 48_000, None);
        fs::write(dir.join("rr1.wav"), &rr1).unwrap();
        fs::write(dir.join("rr2.wav"), &rr2).unwrap();
        fs::write(dir.join("closed.wav"), &hat_closed).unwrap();

        let sfz = r#"
<group> loop_mode=one_shot ampeg_attack=0
<region> key=46 sample=rr1.wav seq_length=2 seq_position=1 group=1 off_by=1 off_mode=fast
<region> key=46 sample=rr2.wav seq_length=2 seq_position=2 group=1 off_by=1 off_mode=fast
<region> key=42 sample=closed.wav group=1 off_by=1
"#;
        let path = dir.join("kit.sfz");
        fs::write(&path, sfz).unwrap();
        let file = File::open(83, &path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        let mut p = file.prepare(83, 48_000.0).unwrap();
        p.update([0.7, 0.5, 0.0, 0.5], 46, 120.0); // humanize = 0

        // Hit 1 -> RR1 (Left only)
        p.midi([0x90, 46, 127]);
        let hit1 = p.tick([0.0; 2]);
        assert!(hit1[0] > 0.3 && hit1[1].abs() < 1e-4, "hit1={hit1:?}");

        // Choke hit 1 with closed hat (key 42, group=1)
        p.midi([0x90, 42, 127]);
        for _ in 0..2000 {
            p.tick([0.0; 2]);
        }
        // Closed hat (1200 frames) finished and open hat (4800 frames) was choked silent!
        let after_choke = p.tick([0.0; 2]);
        assert!(
            after_choke[0].abs() < 1e-4 && after_choke[1].abs() < 1e-4,
            "choked voice should be silent, got {after_choke:?}"
        );

        // Hit 2 on key 46 -> RR2 (Right only)
        p.midi([0x90, 46, 127]);
        let hit2 = p.tick([0.0; 2]);
        assert!(hit2[1] > 0.3 && hit2[0].abs() < 1e-4, "hit2={hit2:?}");
    }

    #[test]
    fn loop_modes_sustain_pedal_pitch_bend_and_adsr() {
        let dir = temp_dir("loop-sustain-bend");
        let tone = sine_clip(440.0, 440.0, 48_000, 1000, 0.6);
        let wav = make_wav_pcm16(&tone, 48_000, Some((200, 800)));
        fs::write(dir.join("pad.wav"), &wav).unwrap();

        let sfz = r#"
<region>
sample=pad.wav
key=60 lokey=48 hikey=72
loop_mode=loop_continuous
bend_up=1200 bend_down=-1200
ampeg_attack=0.01 ampeg_decay=0.02 ampeg_sustain=60 ampeg_release=0.02
"#;
        let path = dir.join("pad.sfz");
        fs::write(&path, sfz).unwrap();
        let file = File::open(25, &path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        // Test at 96 kHz host rate to verify resampling & rate independence!
        let mut p = file.prepare(25, 96_000.0).unwrap();
        p.update([0.5, 0.0, 0.0, 0.23], 60, 120.0);

        // Press sustain pedal, play note, release key — note MUST keep looping!
        p.midi([0xB0, 64, 127]);
        p.midi([0x90, 60, 110]);
        for _ in 0..4000 {
            p.tick([0.0; 2]);
        }
        p.midi([0x80, 60, 0]);
        let sustained: Vec<_> = (0..4000).map(|_| p.tick([0.0; 2])).collect();
        let (sl, sr) = rms(&sustained);
        assert!(
            sl > 0.05 && sr > 0.05,
            "sustain pedal must hold loop: {sl}, {sr}"
        );

        // Pitch bend up by +12 semitones doubles zero-crossing rate!
        let zc_before = sustained
            .windows(2)
            .filter(|w| w[0][0] <= 0.0 && w[1][0] > 0.0)
            .count();
        p.midi([0xE0, 0x7F, 0x7F]); // full pitch bend up
        let bent: Vec<_> = (0..4000).map(|_| p.tick([0.0; 2])).collect();
        let zc_after = bent
            .windows(2)
            .filter(|w| w[0][0] <= 0.0 && w[1][0] > 0.0)
            .count();
        assert!(
            zc_after as f32 > zc_before as f32 * 1.7,
            "pitch bend should raise frequency: before={zc_before} after={zc_after}"
        );

        // Release sustain pedal -> envelope decays cleanly to silence.
        p.midi([0xB0, 64, 0]);
        for _ in 0..20_000 {
            p.tick([0.0; 2]);
        }
        let tail = p.tick([0.0; 2]);
        assert!(
            tail[0].abs() < 1e-4 && tail[1].abs() < 1e-4,
            "tail={tail:?}"
        );
    }

    #[test]
    fn offset_transpose_tune_filter_and_loop_sustain() {
        let dir = temp_dir("offset-filter");
        // First 200 samples silent, next 800 samples loud impulse/tone.
        let mut frames = vec![[0.0, 0.0]; 200];
        frames.extend(sine_clip(2000.0, 2000.0, 48_000, 800, 0.8));
        let wav = make_wav_pcm16(&frames, 48_000, None);
        fs::write(dir.join("tone.wav"), &wav).unwrap();

        let sfz = r#"
#define $CUT 400
<region>
sample=tone.wav
key=60
offset=200
transpose=2
tune=50
loop_mode=loop_sustain
loop_start=250 loop_end=600
fil_type=lpf_2p cutoff=$CUT resonance=3
ampeg_attack=0 ampeg_release=0.05
"#;
        let path = dir.join("filt.sfz");
        fs::write(&path, sfz).unwrap();
        let file = File::open(47, &path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        let mut p = file.prepare(47, 48_000.0).unwrap();
        p.update([0.72, 0.0, 0.5, 0.5], 60, 120.0);
        p.midi([0x90, 60, 127]);
        let block: Vec<_> = (0..512).map(|_| p.tick([0.0; 2])).collect();
        let (l, _) = rms(&block);
        // Offset skipped silence so signal is immediate, and LPF at 400 Hz attenuated 2+ kHz tone.
        assert!(
            l > 0.005 && l < 0.25,
            "expected filtered non-silent audio, rms={l}"
        );
    }

    #[test]
    fn security_rejects_escape_absolute_network_external_include_and_non_audio() {
        let root = temp_dir("sec-parent");
        let inst_dir = root.join("instrument");
        let outside_dir = root.join("outside");
        fs::create_dir_all(&inst_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();

        let wav = make_wav_pcm16(&const_clip(0.5, 0.5, 512), 48_000, None);
        fs::write(outside_dir.join("secret.wav"), &wav).unwrap();
        fs::write(outside_dir.join("ext.sfz"), "<region> sample=secret.wav\n").unwrap();
        fs::write(inst_dir.join("not_audio.txt"), b"hello world").unwrap();
        fs::write(inst_dir.join("fake.wav"), b"NOT_A_WAV_FILE").unwrap();

        // 1. Parent traversal escape
        let p_escape = inst_dir.join("escape.sfz");
        fs::write(&p_escape, "<region> sample=../outside/secret.wav\n").unwrap();
        assert!(File::open(47, &p_escape).is_err());

        // 2. Absolute path
        let p_abs = inst_dir.join("abs.sfz");
        fs::write(
            &p_abs,
            format!(
                "<region> sample={}\n",
                outside_dir.join("secret.wav").display()
            ),
        )
        .unwrap();
        assert!(File::open(47, &p_abs).is_err());

        // 3. Network URL
        let p_net = inst_dir.join("net.sfz");
        fs::write(&p_net, "<region> sample=https://example.com/a.wav\n").unwrap();
        assert!(File::open(47, &p_net).is_err());

        // 4. External #include
        let p_inc = inst_dir.join("ext_inc.sfz");
        fs::write(&p_inc, "#include \"../outside/ext.sfz\"\n").unwrap();
        assert!(File::open(47, &p_inc).is_err());

        // 5. Non-audio file extension
        let p_txt = inst_dir.join("txt.sfz");
        fs::write(&p_txt, "<region> sample=not_audio.txt\n").unwrap();
        assert!(File::open(47, &p_txt).is_err());

        // 6. Corrupted WAV bytes
        let p_badwav = inst_dir.join("badwav.sfz");
        fs::write(&p_badwav, "<region> sample=fake.wav\n").unwrap();
        assert!(File::open(47, &p_badwav).is_err());

        // 7. Symlink escape (Unix)
        #[cfg(unix)]
        {
            let link = inst_dir.join("sneaky.wav");
            std::os::unix::fs::symlink(outside_dir.join("secret.wav"), &link).unwrap();
            let p_sym = inst_dir.join("sym.sfz");
            fs::write(&p_sym, "<region> sample=sneaky.wav\n").unwrap();
            assert!(File::open(47, &p_sym).is_err());
        }

        // 8. Local in-tree #include succeeds cleanly!
        fs::write(inst_dir.join("ok.wav"), &wav).unwrap();
        fs::write(
            inst_dir.join("local_part.sfzh"),
            "<region> key=60 sample=ok.wav\n",
        )
        .unwrap();
        let p_local = inst_dir.join("local.sfz");
        fs::write(&p_local, "#include \"local_part.sfzh\"\n").unwrap();
        assert!(File::open(47, &p_local).is_ok());

        // 9. Corrupted bundle CRC / directive injection rejected by decode()
        let good = File::open(47, &p_local).unwrap();
        let mut tampered = good.encode();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x55;
        assert!(File::decode(47, &tampered).is_err());

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn all_target_ids_knobs_and_sample_rates_remain_finite() {
        let dir = temp_dir("ids");
        let wav = make_wav_pcm16(
            &sine_clip(330.0, 440.0, 48_000, 2048, 0.5),
            48_000,
            Some((256, 1536)),
        );
        fs::write(dir.join("v.wav"), &wav).unwrap();
        let path = dir.join("all.sfz");
        fs::write(
            &path,
            "<region> sample=v.wav lokey=0 hikey=127 pitch_keycenter=60 loop_mode=loop_continuous\n",
        )
        .unwrap();
        let file = File::open(47, &path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        let ids = [8usize, 24, 25, 47, 81, 83, 88, 110, 138];
        let rates = [8_000.0f32, 44_100.0, 48_000.0, 96_000.0, 384_000.0];
        for &id in &ids {
            for &rate in &rates {
                let mut p = file.prepare(id, rate).unwrap();
                p.update([f32::NAN, 1.5, -0.5, f32::INFINITY], 200, f32::NAN);
                p.midi([0x90, 60, 100]);
                let frames_10ms = ((rate * 0.025) as usize).max(256);
                let mut peak = 0.0f32;
                for _ in 0..frames_10ms {
                    let y = p.tick([0.0; 2]);
                    assert!(y[0].is_finite() && y[1].is_finite());
                    assert!(y[0].abs() <= 1.0 && y[1].abs() <= 1.0);
                    peak = peak.max(y[0].abs().max(y[1].abs()));
                }
                assert!(peak > 0.01, "silent output for id={id} rate={rate}");
            }
        }
    }

    #[test]
    fn keyswitches_program_change_cc_crossfade_and_triggers() {
        let dir = temp_dir("ks-prog-trig");
        let left = make_wav_pcm16(&const_clip(0.7, 0.0, 2000), 48_000, None);
        let right = make_wav_pcm16(&const_clip(0.0, 0.7, 2000), 48_000, None);
        let rel = make_wav_pcm16(&const_clip(0.5, 0.5, 1000), 48_000, None);
        fs::write(dir.join("l.wav"), &left).unwrap();
        fs::write(dir.join("r.wav"), &right).unwrap();
        fs::write(dir.join("rel.wav"), &rel).unwrap();

        let sfz = r#"
<group> sw_lokey=24 sw_hikey=25 sw_default=24 ampeg_attack=0 ampeg_release=0.01
<region> key=60 sw_last=24 loprog=0 hiprog=0 sample=l.wav
<region> key=60 sw_last=25 loprog=0 hiprog=0 sample=r.wav
<region> key=60 loprog=1 hiprog=1 sample=r.wav
<region> key=60 trigger=release rt_decay=10 sample=rel.wav
"#;
        let path = dir.join("ks.sfz");
        fs::write(&path, sfz).unwrap();
        let file = File::open(47, &path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        let mut p = file.prepare(47, 48_000.0).unwrap();
        p.update([0.72, 0.0, 0.5, 0.5], 60, 120.0);

        // Default keyswitch 24 -> plays left sample
        p.midi([0x90, 60, 127]);
        let f1 = p.tick([0.0; 2]);
        assert!(f1[0] > 0.3 && f1[1].abs() < 1e-4, "default ks24={f1:?}");

        // Note off triggers release sample (both L and R non-zero!)
        p.midi([0x80, 60, 0]);
        let mut rel_r_peak = 0.0f32;
        for _ in 0..200 {
            let y = p.tick([0.0; 2]);
            rel_r_peak = rel_r_peak.max(y[1].abs());
        }
        assert!(
            rel_r_peak > 0.1,
            "release trigger should produce right channel audio: {rel_r_peak}"
        );

        // Wait until silent, then press keyswitch 25 (silent itself) -> next C4 plays right sample!
        p.reset();
        p.midi([0x90, 25, 100]);
        let ks_frame = p.tick([0.0; 2]);
        assert_eq!(ks_frame, [0.0, 0.0]);
        p.midi([0x90, 60, 127]);
        let f2 = p.tick([0.0; 2]);
        assert!(f2[1] > 0.3 && f2[0].abs() < 1e-4, "switched ks25={f2:?}");

        // Program Change 1 switches to program 1 region regardless of keyswitch 24!
        p.reset();
        p.midi([0xC0, 1, 0]);
        p.midi([0x90, 60, 127]);
        let f3 = p.tick([0.0; 2]);
        assert!(f3[1] > 0.3 && f3[0].abs() < 1e-4, "prog 1={f3:?}");
    }

    #[test]
    fn loop_sustain_exits_loop_on_release_and_ping_pong_loops() {
        let dir = temp_dir("loop-sustain-pingpong");
        // Ramp from 0.1 to 0.9 across 1000 samples:
        // loop [100..200] stays near ~0.2; tail [500..999] is near ~0.8!
        let frames: Vec<[f32; 2]> = (0..1000)
            .map(|i| {
                let v = 0.1 + 0.8 * (i as f32 / 999.0);
                [v, v]
            })
            .collect();
        fs::write(dir.join("ramp.wav"), make_wav_pcm16(&frames, 48_000, None)).unwrap();

        let sfz = r#"
<region> key=60 sample=ramp.wav loop_mode=loop_sustain loop_start=100 loop_end=200 ampeg_attack=0 ampeg_release=0.5
<region> key=62 sample=ramp.wav loop_mode=loop_continuous loop_type=alternate loop_start=100 loop_end=200 ampeg_attack=0
"#;
        let path = dir.join("ls.sfz");
        fs::write(&path, sfz).unwrap();
        let file = File::open(47, &path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        let mut p = file.prepare(47, 48_000.0).unwrap();
        p.update([0.72, 0.0, 0.5, 0.5], 60, 120.0);

        // Hold key 60 for 600 frames -> stays trapped in loop [100..200], value <= 0.35
        p.midi([0x90, 60, 127]);
        let mut held_last = 0.0f32;
        for _ in 0..600 {
            held_last = p.tick([0.0; 2])[0];
        }
        assert!(
            held_last < 0.35,
            "loop_sustain should stay inside [100..200], got {held_last}"
        );

        // Release key 60 -> exits loop and plays into high-amplitude tail!
        p.midi([0x80, 60, 0]);
        let mut tail_peak = 0.0f32;
        for _ in 0..700 {
            tail_peak = tail_peak.max(p.tick([0.0; 2])[0]);
        }
        assert!(
            tail_peak > 0.45,
            "loop_sustain release should play past loop_end, peak={tail_peak}"
        );

        // Ping-pong loop on key 62 stays bounded and runs past 2000 frames without ending!
        p.reset();
        p.midi([0x90, 62, 127]);
        let mut last = 0.0f32;
        for _ in 0..2000 {
            last = p.tick([0.0; 2])[0];
        }
        assert!(
            last > 0.1 && last < 0.35,
            "ping-pong should keep looping smoothly, last={last}"
        );
    }

    #[test]
    fn panel_knobs_audibly_affect_each_device_id() {
        let dir = temp_dir("knob-fx");
        // Asymmetric stereo chirp so reverse, stack, damp, width, offset, bank, tune all show clear diffs.
        let frames: Vec<[f32; 2]> = (0..4800)
            .map(|i| {
                let t = i as f32 / 48_000.0;
                let env = (1.0 - t * 8.0).max(0.1);
                let l = env * (TAU * (300.0 + 1800.0 * t) * t).sin() * 0.6;
                let r = env * (TAU * (500.0 + 900.0 * t) * t).sin() * 0.4;
                [l, r]
            })
            .collect();
        fs::write(dir.join("chirp.wav"), make_wav_pcm16(&frames, 48_000, None)).unwrap();
        let path = dir.join("knobs.sfz");
        fs::write(
            &path,
            "<region> lokey=0 hikey=127 pitch_keycenter=60 sample=chirp.wav ampeg_attack=0 ampeg_decay=0.08 ampeg_sustain=30 ampeg_release=0.08\n",
        )
        .unwrap();
        let file = File::open(47, &path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        let render = |id: usize, knobs: [f32; 4]| -> Vec<[f32; 2]> {
            let mut p = file.prepare(id, 48_000.0).unwrap();
            p.update(knobs, 60, 120.0);
            p.midi([0x90, 60, 80]);
            let mut out = Vec::with_capacity(600);
            for i in 0..600 {
                if i == 300 {
                    p.midi([0x80, 60, 0]);
                }
                out.push(p.tick([0.0; 2]));
            }
            out
        };

        let diff_rms = |a: &[[f32; 2]], b: &[[f32; 2]]| -> f32 {
            let sum: f32 = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2))
                .sum();
            (sum / (a.len() * 2) as f32).sqrt()
        };

        for &id in &[8usize, 24, 25, 47, 81, 83, 88, 110, 138] {
            let base = [0.2, 0.2, 0.2, 0.2];
            let base_out = render(id, base);
            for k in 0..4 {
                let mut alt = base;
                alt[k] = 0.85;
                let alt_out = render(id, alt);
                let d = diff_rms(&base_out, &alt_out);
                // Note: ID 138 knob 2 (Choke) only acts when multiple notes overlap; skip single-note check for (138, 2).
                if !(id == 138 && k == 2) {
                    assert!(
                        d > 1e-4,
                        "id={id} knob={k} had no audible effect (diff_rms={d})"
                    );
                }
            }
        }
    }

    #[test]
    fn malformed_bundles_and_directive_injection_rejected_by_decode() {
        assert!(File::decode(47, b"").is_err());
        assert!(File::decode(47, b"NOT_ASZF_HEADER_BYTES_1234567890").is_err());

        // Craft a syntactically CRC-valid bundle containing an injected #include directive!
        let mut fake = Vec::new();
        fake.extend_from_slice(BUNDLE_MAGIC);
        fake.extend_from_slice(&0u32.to_le_bytes());
        fake.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
        let title = b"Evil";
        fake.extend_from_slice(&(title.len() as u32).to_le_bytes());
        fake.extend_from_slice(title);
        let sfz = b"#include \"/etc/passwd\"\n<region> sample=@0\n";
        fake.extend_from_slice(&(sfz.len() as u32).to_le_bytes());
        fake.extend_from_slice(sfz);
        let wav = make_wav_pcm16(&const_clip(0.5, 0.5, 64), 48_000, None);
        fake.extend_from_slice(&1u32.to_le_bytes());
        fake.extend_from_slice(&(wav.len() as u32).to_le_bytes());
        fake.extend_from_slice(&wav);
        let crc = crc32(&fake[12..]);
        fake[8..12].copy_from_slice(&crc.to_le_bytes());
        assert!(File::decode(47, &fake).is_err());

        // Craft a CRC-valid bundle with raw filesystem path instead of @0
        let mut fake2 = Vec::new();
        fake2.extend_from_slice(BUNDLE_MAGIC);
        fake2.extend_from_slice(&0u32.to_le_bytes());
        fake2.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
        fake2.extend_from_slice(&(title.len() as u32).to_le_bytes());
        fake2.extend_from_slice(title);
        let sfz2 = b"<region> sample=/etc/passwd\n";
        fake2.extend_from_slice(&(sfz2.len() as u32).to_le_bytes());
        fake2.extend_from_slice(sfz2);
        fake2.extend_from_slice(&1u32.to_le_bytes());
        fake2.extend_from_slice(&(wav.len() as u32).to_le_bytes());
        fake2.extend_from_slice(&wav);
        let crc2 = crc32(&fake2[12..]);
        fake2[8..12].copy_from_slice(&crc2.to_le_bytes());
        assert!(File::decode(47, &fake2).is_err());
    }

    #[test]
    fn sostenuto_cc_gating_xfade_legato_polyphony_and_pad_choke() {
        let dir = temp_dir("advanced-sfz");
        let a = make_wav_pcm16(&const_clip(0.8, 0.0, 4800), 48_000, None);
        let b = make_wav_pcm16(&const_clip(0.0, 0.8, 4800), 48_000, None);
        fs::write(dir.join("a.wav"), &a).unwrap();
        fs::write(dir.join("b.wav"), &b).unwrap();

        let sfz = r#"
<global> ampeg_attack=0 ampeg_release=0.01
<group> polyphony=1 group=5
<region> key=60 trigger=first sample=a.wav
<region> key=62 trigger=legato sample=b.wav
<region> key=64 locc4=64 hicc4=127 sample=a.wav
<region> key=65 xfin_locc1=0 xfin_hicc1=127 sample=b.wav
<group>
<region> key=67 sample=a.wav
<region> key=68 sample=b.wav
"#;
        let path = dir.join("adv.sfz");
        fs::write(&path, sfz).unwrap();
        let file = File::open(138, &path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        let mut p = file.prepare(47, 48_000.0).unwrap();
        p.update([0.72, 0.0, 0.5, 0.5], 60, 120.0);

        // trigger=legato does not fire when no note is held.
        p.midi([0x90, 62, 127]);
        assert_eq!(p.tick([0.0; 2]), [0.0, 0.0]);
        p.midi([0x80, 62, 0]);

        // Hold key 60 (trigger=first fires L), then key 62 (trigger=legato fires R and polyphony=1 chokes key 60!).
        p.midi([0x90, 60, 127]);
        let y1 = p.tick([0.0; 2]);
        assert!(y1[0] > 0.3 && y1[1].abs() < 1e-4);
        p.midi([0x90, 62, 127]);
        for _ in 0..1000 {
            p.tick([0.0; 2]);
        }
        let y2 = p.tick([0.0; 2]);
        assert!(
            y2[0].abs() < 1e-4 && y2[1] > 0.3,
            "legato + polyphony=1 should choke key 60 and sound key 62: {y2:?}"
        );

        // locc4=64..127 gating
        p.reset();
        p.midi([0xB0, 4, 20]);
        p.midi([0x90, 64, 127]);
        assert_eq!(p.tick([0.0; 2]), [0.0, 0.0]);
        p.midi([0xB0, 4, 100]);
        p.midi([0x90, 64, 127]);
        assert!(p.tick([0.0; 2])[0] > 0.3);

        // CC1 xfin crossfade: louder at CC1=127 than CC1=16
        p.reset();
        p.midi([0xB0, 1, 16]);
        p.midi([0x90, 65, 127]);
        let quiet = p.tick([0.0; 2])[1];
        p.midi([0xB0, 1, 127]);
        let loud = p.tick([0.0; 2])[1];
        assert!(loud > quiet * 2.0, "cc1 xfade quiet={quiet} loud={loud}");

        // Sostenuto (CC66): holds key 67 already pressed, does NOT hold key 68 pressed after CC66 on.
        p.reset();
        p.midi([0x90, 67, 127]);
        p.midi([0xB0, 66, 127]); // sostenuto captures key 67
        p.midi([0x90, 68, 127]); // pressed after sostenuto -> not held
        p.midi([0x80, 67, 0]);
        p.midi([0x80, 68, 0]);
        for _ in 0..2000 {
            p.tick([0.0; 2]);
        }
        let held = p.tick([0.0; 2]);
        assert!(
            held[0] > 0.2 && held[1].abs() < 1e-4,
            "sostenuto state={held:?}"
        );

        // ID 138 choke-all knob (>= 0.85) chokes previous pad cleanly.
        let mut pad = file.prepare(138, 48_000.0).unwrap();
        pad.update([0.0, 0.5, 0.95, 0.8], 60, 120.0);
        pad.midi([0x90, 67, 127]);
        assert!(pad.tick([0.0; 2])[0] > 0.3);
        pad.midi([0x90, 68, 127]); // chokes 67
        for _ in 0..1000 {
            pad.tick([0.0; 2]);
        }
        let after = pad.tick([0.0; 2]);
        assert!(
            after[0].abs() < 1e-4 && after[1] > 0.3,
            "pad choke-all={after:?}"
        );
    }
}
