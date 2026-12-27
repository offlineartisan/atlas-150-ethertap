//! Native SoundFont 2 (.sf2) bank loader and real-time stereo synthesizer.
//!
//! Clean-room Rust (edition 2024, `std`-only) implementation following the
//! SoundFont 2.01 and SoundFont 2.04 technical specifications (RIFF `sfbk`,
//! `INFO`, `sdta` 16-bit `smpl` + optional 24-bit `sm24`, `pdta` hydra
//! `phdr`/`pbag`/`pmod`/`pgen`/`inst`/`ibag`/`imod`/`igen`/`shdr`).
//!
//! Off-thread entry points (`File::open`, `File::decode`, `File::encode`,
//! `File::prepare`, `File::title`) handle all I/O, validation, hydra flattening
//! and buffer allocation. Real-time entry points (`Player::midi`,
//! `Player::update`, `Player::tick`, `Player::reset`) perform zero heap
//! allocations, frees, locks, I/O, string formatting or panics.

use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};
use std::fs::File as OsFile;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

/// Maximum accepted SoundFont 2 payload size (128 MiB).
const MAX_PAYLOAD_BYTES: usize = 128 * 1024 * 1024;
/// Minimum supported host sample rate (Hz).
const MIN_SAMPLE_RATE: f32 = 8_000.0;
/// Maximum supported host sample rate (Hz).
const MAX_SAMPLE_RATE: f32 = 384_000.0;
/// Maximum SoundFont sample rate accepted in `shdr`.
const MAX_SF2_SAMPLE_RATE: u32 = 384_000;
/// Fixed polyphony cap per `Player` instance (zero runtime allocation).
const MAX_VOICES: usize = 64;
/// Safety caps against pathological hydra expansion in untrusted files.
const MAX_PRESETS: usize = 16_384;
const MAX_COMPILED_ZONES: usize = 262_144;
const MAX_COMPILED_MODULATORS: usize = 262_144;

/// Absolute-cents reference frequency for MIDI note 0 (C-1 = 440 * 2^(-69/12) Hz).
const CENTS_REF_HZ: f64 = 8.175_798_915_643_707;
/// Attenuation floor at which a releasing volume envelope terminates a voice.
const ENV_FLOOR_CB: f32 = 960.0;

/// Supported Atlas sampler device IDs (`#081` Rank sampler plus compatible
/// sample-player slots in `W/authoring/lab.json`).
fn is_supported_id(id: usize) -> bool {
    matches!(id, 8 | 24 | 25 | 47 | 81 | 83 | 138)
}

fn check_id(id: usize) -> Result<(), String> {
    if is_supported_id(id) {
        Ok(())
    } else {
        Err("This Atlas device does not accept SoundFont 2 banks".into())
    }
}

/// Default macro knob values per supported device ID (matching `lab.json`).
fn default_knobs(id: usize) -> [f32; 4] {
    match id {
        8 => [0.0, 0.5, 0.85, 0.15],   // Offset, Speed, Gate, Reverse
        24 => [0.66, 0.5, 0.47, 0.61], // Velocity, Tune, Stack, Decay
        25 => [0.5, 0.14, 0.1, 0.23],  // Tune, Drift, Attack, Release
        47 => [0.72, 0.1, 0.5, 0.66],  // Velocity, Start, Tune, Decay
        81 => [0.5, 0.21, 0.56, 0.32], // Tune, Upper, Body, Damp
        83 => [0.72, 0.5, 0.25, 0.54], // Velocity, Pitch, Humanize, Decay
        138 => [0.0, 0.5, 0.58, 0.68], // Bank, Tune, Choke, Velocity
        _ => [0.5, 0.5, 0.5, 0.5],
    }
}

/// Immutable, validated SoundFont 2 bank ready for cheap sharing across threads
/// and DAW state serialization.
#[derive(Clone)]
pub struct File {
    bytes: Arc<[u8]>,
    bank: Arc<Bank>,
}

impl File {
    /// Load and validate a SoundFont 2 (`.sf2`) file from disk on explicit user
    /// selection. Rejects non-regular files, empty files, files exceeding
    /// 128 MiB, and malformed or unplayable SF2 banks.
    pub fn open(id: usize, path: &Path) -> Result<Self, String> {
        check_id(id)?;
        let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
        if !meta.is_file() {
            return Err("Select a regular SoundFont 2 file".into());
        }
        let len = meta.len();
        check_payload_len(len)?;
        let file = OsFile::open(path).map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len as usize + 1)
            .map_err(|e| e.to_string())?;
        file.take(MAX_PAYLOAD_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        check_payload_len(bytes.len() as u64)?;
        let bank = parse_sf2(&bytes)?;
        Ok(Self {
            bytes: Arc::from(bytes),
            bank: Arc::new(bank),
        })
    }

    /// Return the embedded `.sf2` bytes for DAW/project state persistence.
    /// Never stores or consults filesystem paths.
    pub fn encode(&self) -> Vec<u8> {
        self.bytes.to_vec()
    }

    /// Re-validate and construct a `File` from previously encoded `.sf2` bytes.
    /// Performs no filesystem I/O.
    pub fn decode(id: usize, bytes: &[u8]) -> Result<Self, String> {
        check_id(id)?;
        check_payload_len(bytes.len() as u64)?;
        let bank = parse_sf2(bytes)?;
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(bytes.len())
            .map_err(|e| e.to_string())?;
        owned.extend_from_slice(bytes);
        Ok(Self {
            bytes: Arc::from(owned),
            bank: Arc::new(bank),
        })
    }

    /// Construct a real-time stereo `Player` for device `id` at host `rate`
    /// (8–384 kHz). Preallocates all fixed internal buffers off the audio thread.
    pub fn prepare(&self, id: usize, rate: f32) -> Result<Player, String> {
        check_id(id)?;
        if !rate.is_finite() || !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&rate) {
            return Err("Host sample rate must be finite and within 8–384 kHz".into());
        }
        Ok(Player::new(Arc::clone(&self.bank), id, rate))
    }

    /// Bank display title from `INFO/INAM`, falling back to the first preset
    /// name or `"SoundFont 2"`.
    pub fn program_count(&self) -> usize {
        self.bank.presets.len()
    }
    pub fn program_name(&self, i: usize) -> String {
        let p = &self.bank.presets[i];
        format!("{} · {} / {}", clean_sf2_string(&p.name), p.bank, p.program)
    }
    pub fn initial_program(&self) -> usize {
        self.bank.default_preset
    }
    pub fn title(&self) -> String {
        self.bank.title.clone()
    }
}

fn check_payload_len(len: u64) -> Result<(), String> {
    if len == 0 {
        return Err("Empty SoundFont 2 payload".into());
    }
    if len > MAX_PAYLOAD_BYTES as u64 {
        return Err(format!(
            "SoundFont 2 payload exceeds {} MiB",
            MAX_PAYLOAD_BYTES >> 20
        ));
    }
    Ok(())
}

// ============================================================================
// Immutable Parsed SoundFont 2 Bank
// ============================================================================

struct SampleStore {
    hi: Box<[i16]>,
    lo: Option<Box<[u8]>>,
}

impl SampleStore {
    #[inline]
    fn sample_at(&self, index: usize) -> f32 {
        let i = index.min(self.hi.len().saturating_sub(1));
        if let Some(lo) = self.lo.as_deref() {
            let v = ((self.hi[i] as i32) << 8) | (lo[i] as i32);
            v as f32 * (1.0 / 8_388_608.0)
        } else {
            self.hi[i] as f32 * (1.0 / 32_768.0)
        }
    }

    /// 4-point Catmull-Rom cubic Hermite interpolation with exact loop-seam
    /// wrapping when `looping` is active and safe endpoint clamping otherwise.
    #[inline]
    fn read_cubic(
        &self,
        pos: f64,
        start: usize,
        end: usize,
        loop_start: usize,
        loop_end: usize,
        looping: bool,
    ) -> f32 {
        if end <= start {
            return 0.0;
        }
        let last = end - 1;
        let idx = pos.floor() as isize;
        let frac = (pos - idx as f64) as f32;

        let map_idx = |k: isize| -> usize {
            if looping && loop_end > loop_start {
                let ls = loop_start as isize;
                let le = loop_end as isize;
                let llen = le - ls;
                if k >= le {
                    (ls + (k - ls).rem_euclid(llen)) as usize
                } else if k < ls && idx >= ls {
                    (ls + (k - ls).rem_euclid(llen)) as usize
                } else {
                    k.clamp(start as isize, last as isize) as usize
                }
            } else {
                k.clamp(start as isize, last as isize) as usize
            }
        };

        let y0 = self.sample_at(map_idx(idx - 1));
        let y1 = self.sample_at(map_idx(idx));
        let y2 = self.sample_at(map_idx(idx + 1));
        let y3 = self.sample_at(map_idx(idx + 2));

        let c0 = y1;
        let c1 = 0.5 * (y2 - y0);
        let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
        ((c3 * frac + c2) * frac + c1) * frac + c0
    }
}

#[derive(Clone, Copy)]
struct SampleHeader {
    start: u32,
    end: u32,
    loop_start: u32,
    loop_end: u32,
    sample_rate: u32,
    original_pitch: u8,
    pitch_correction: i8,
    sample_link: u16,
    sample_type: u16,
}

impl SampleHeader {
    #[inline]
    fn is_rom(&self) -> bool {
        (self.sample_type & 0x8000) != 0
    }

    #[inline]
    fn kind(&self) -> u16 {
        self.sample_type & 0x7fff
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Modulator {
    src_oper: u16,
    dest_oper: u16,
    amount: i16,
    amt_src_oper: u16,
    trans_oper: u16,
}

impl Modulator {
    #[inline]
    fn key(self) -> (u16, u16, u16) {
        (self.src_oper, self.dest_oper, self.amt_src_oper)
    }
}

/// Flattened, validated combination of a preset zone and an instrument zone.
#[derive(Clone, Copy)]
struct CompiledZone {
    key_lo: u8,
    key_hi: u8,
    vel_lo: u8,
    vel_hi: u8,
    start: u32,
    end: u32,
    loop_start: u32,
    loop_end: u32,
    sample_rate: u32,
    root_key: u8,
    pitch_correction: i8,
    sample_mode: u8, // 0 = no loop, 1 = continuous, 3 = loop until release
    exclusive_class: u8,
    override_key: i8, // -1 if none
    override_vel: i8, // -1 if none
    scale_tuning: i16,
    coarse_tune: i16,
    fine_tune: i16,
    initial_attenuation: i16, // cB (0..=1440)
    pan: i16,                 // 0.1% (-500..=500)
    chorus_send: i16,         // 0.1% (0..=1000)
    reverb_send: i16,         // 0.1% (0..=1000)
    initial_filter_fc: i16,   // abs cents (1500..=13500)
    initial_filter_q: i16,    // cB (0..=960)
    mod_lfo_to_pitch: i16,    // cents
    vib_lfo_to_pitch: i16,    // cents
    mod_env_to_pitch: i16,    // cents
    mod_lfo_to_filter_fc: i16,
    mod_env_to_filter_fc: i16,
    mod_lfo_to_volume: i16, // cB
    delay_mod_lfo: i16,     // timecents
    freq_mod_lfo: i16,      // abs cents
    delay_vib_lfo: i16,     // timecents
    freq_vib_lfo: i16,      // abs cents
    delay_mod_env: i16,     // timecents
    attack_mod_env: i16,    // timecents
    hold_mod_env: i16,      // timecents
    decay_mod_env: i16,     // timecents
    sustain_mod_env: i16,   // 0.1% decrease (0..=1000)
    release_mod_env: i16,   // timecents
    key_to_mod_hold: i16,   // timecents/key
    key_to_mod_decay: i16,  // timecents/key
    delay_vol_env: i16,     // timecents
    attack_vol_env: i16,    // timecents
    hold_vol_env: i16,      // timecents
    decay_vol_env: i16,     // timecents
    sustain_vol_env: i16,   // cB attenuation (0..=1440)
    release_vol_env: i16,   // timecents
    key_to_vol_hold: i16,   // timecents/key
    key_to_vol_decay: i16,  // timecents/key
    mod_start: u32,
    mod_len: u16,
}

struct Preset {
    name: [u8; 20],
    bank: u16,
    program: u16,
    zone_start: u32,
    zone_len: u32,
}

struct Bank {
    title: String,
    samples: SampleStore,
    presets: Box<[Preset]>,
    zones: Box<[CompiledZone]>,
    modulators: Box<[Modulator]>,
    default_preset: usize,
    percussion_preset: Option<usize>,
}

impl Bank {
    #[inline]
    fn find_preset(&self, bank_msb: u8, bank_lsb: u8, program: u8, is_perc_ch: bool) -> usize {
        if self.presets.is_empty() {
            return 0;
        }
        let prog = u16::from(program);
        let msb = u16::from(bank_msb);
        let lsb = u16::from(bank_lsb);

        if is_perc_ch && msb == 0 && lsb == 0 {
            if let Some(idx) = self.lookup_exact(128, prog) {
                return idx;
            }
            if let Some(idx) = self.percussion_preset {
                return idx;
            }
        }
        if let Some(idx) = self.lookup_exact(msb, prog) {
            return idx;
        }
        if msb == 0
            && lsb > 0
            && let Some(idx) = self.lookup_exact(lsb, prog)
        {
            return idx;
        }
        if msb != 0
            && let Some(idx) = self.lookup_exact(0, prog)
        {
            return idx;
        }
        if let Some(idx) = self.presets.iter().position(|p| p.bank == msb) {
            return idx;
        }
        self.default_preset
    }

    #[inline]
    fn lookup_exact(&self, bank: u16, program: u16) -> Option<usize> {
        self.presets
            .iter()
            .position(|p| p.bank == bank && p.program == program)
    }
}

// ============================================================================
// SF2 Generator IDs (SF2.01 Specification §8.1.2)
// ============================================================================

const GEN_START_ADDRS_OFFSET: u16 = 0;
const GEN_END_ADDRS_OFFSET: u16 = 1;
const GEN_STARTLOOP_ADDRS_OFFSET: u16 = 2;
const GEN_ENDLOOP_ADDRS_OFFSET: u16 = 3;
const GEN_START_ADDRS_COARSE_OFFSET: u16 = 4;
const GEN_MOD_LFO_TO_PITCH: u16 = 5;
const GEN_VIB_LFO_TO_PITCH: u16 = 6;
const GEN_MOD_ENV_TO_PITCH: u16 = 7;
const GEN_INITIAL_FILTER_FC: u16 = 8;
const GEN_INITIAL_FILTER_Q: u16 = 9;
const GEN_MOD_LFO_TO_FILTER_FC: u16 = 10;
const GEN_MOD_ENV_TO_FILTER_FC: u16 = 11;
const GEN_END_ADDRS_COARSE_OFFSET: u16 = 12;
const GEN_MOD_LFO_TO_VOLUME: u16 = 13;
const GEN_CHORUS_EFFECTS_SEND: u16 = 15;
const GEN_REVERB_EFFECTS_SEND: u16 = 16;
const GEN_PAN: u16 = 17;
const GEN_DELAY_MOD_LFO: u16 = 21;
const GEN_FREQ_MOD_LFO: u16 = 22;
const GEN_DELAY_VIB_LFO: u16 = 23;
const GEN_FREQ_VIB_LFO: u16 = 24;
const GEN_DELAY_MOD_ENV: u16 = 25;
const GEN_ATTACK_MOD_ENV: u16 = 26;
const GEN_HOLD_MOD_ENV: u16 = 27;
const GEN_DECAY_MOD_ENV: u16 = 28;
const GEN_SUSTAIN_MOD_ENV: u16 = 29;
const GEN_RELEASE_MOD_ENV: u16 = 30;
const GEN_KEYNUM_TO_MOD_ENV_HOLD: u16 = 31;
const GEN_KEYNUM_TO_MOD_ENV_DECAY: u16 = 32;
const GEN_DELAY_VOL_ENV: u16 = 33;
const GEN_ATTACK_VOL_ENV: u16 = 34;
const GEN_HOLD_VOL_ENV: u16 = 35;
const GEN_DECAY_VOL_ENV: u16 = 36;
const GEN_SUSTAIN_VOL_ENV: u16 = 37;
const GEN_RELEASE_VOL_ENV: u16 = 38;
const GEN_KEYNUM_TO_VOL_ENV_HOLD: u16 = 39;
const GEN_KEYNUM_TO_VOL_ENV_DECAY: u16 = 40;
const GEN_INSTRUMENT: u16 = 41;
const GEN_KEY_RANGE: u16 = 43;
const GEN_VEL_RANGE: u16 = 44;
const GEN_STARTLOOP_ADDRS_COARSE_OFFSET: u16 = 45;
const GEN_KEYNUM: u16 = 46;
const GEN_VELOCITY: u16 = 47;
const GEN_INITIAL_ATTENUATION: u16 = 48;
const GEN_ENDLOOP_ADDRS_COARSE_OFFSET: u16 = 50;
const GEN_COARSE_TUNE: u16 = 51;
const GEN_FINE_TUNE: u16 = 52;
const GEN_SAMPLE_ID: u16 = 53;
const GEN_SAMPLE_MODES: u16 = 54;
const GEN_SCALE_TUNING: u16 = 56;
const GEN_EXCLUSIVE_CLASS: u16 = 57;
const GEN_OVERRIDING_ROOT_KEY: u16 = 58;
const GEN_COUNT: usize = 60;

/// SF2.01 §8.4 Default Modulators.
const DEFAULT_MODULATORS: [Modulator; 10] = [
    // 8.4.1 MIDI Note-On Velocity -> Initial Attenuation (960 cB, concave negative unipolar)
    Modulator {
        src_oper: 0x0502,
        dest_oper: GEN_INITIAL_ATTENUATION,
        amount: 960,
        amt_src_oper: 0x0000,
        trans_oper: 0,
    },
    // 8.4.2 MIDI Note-On Velocity -> Filter Cutoff (-2400 cents, linear negative unipolar)
    Modulator {
        src_oper: 0x0102,
        dest_oper: GEN_INITIAL_FILTER_FC,
        amount: -2400,
        amt_src_oper: 0x0000,
        trans_oper: 0,
    },
    // 8.4.3 MIDI Channel Pressure -> Vibrato LFO Pitch Depth (+50 cents)
    Modulator {
        src_oper: 0x000d,
        dest_oper: GEN_VIB_LFO_TO_PITCH,
        amount: 50,
        amt_src_oper: 0x0000,
        trans_oper: 0,
    },
    // 8.4.4 MIDI CC 1 (Mod Wheel) -> Vibrato LFO Pitch Depth (+50 cents)
    Modulator {
        src_oper: 0x0081,
        dest_oper: GEN_VIB_LFO_TO_PITCH,
        amount: 50,
        amt_src_oper: 0x0000,
        trans_oper: 0,
    },
    // 8.4.5 MIDI CC 7 (Volume) -> Initial Attenuation (960 cB, concave negative unipolar)
    Modulator {
        src_oper: 0x0587,
        dest_oper: GEN_INITIAL_ATTENUATION,
        amount: 960,
        amt_src_oper: 0x0000,
        trans_oper: 0,
    },
    // 8.4.6 MIDI CC 10 (Pan) -> Pan (+500, linear bipolar)
    Modulator {
        src_oper: 0x028a,
        dest_oper: GEN_PAN,
        amount: 500,
        amt_src_oper: 0x0000,
        trans_oper: 0,
    },
    // 8.4.7 MIDI CC 11 (Expression) -> Initial Attenuation (960 cB, concave negative unipolar)
    Modulator {
        src_oper: 0x058b,
        dest_oper: GEN_INITIAL_ATTENUATION,
        amount: 960,
        amt_src_oper: 0x0000,
        trans_oper: 0,
    },
    // 8.4.8 MIDI CC 91 (Reverb) -> Reverb Send (+200 tenths of %)
    Modulator {
        src_oper: 0x00db,
        dest_oper: GEN_REVERB_EFFECTS_SEND,
        amount: 200,
        amt_src_oper: 0x0000,
        trans_oper: 0,
    },
    // 8.4.9 MIDI CC 93 (Chorus) -> Chorus Send (+200 tenths of %)
    Modulator {
        src_oper: 0x00dd,
        dest_oper: GEN_CHORUS_EFFECTS_SEND,
        amount: 200,
        amt_src_oper: 0x0000,
        trans_oper: 0,
    },
    // 8.4.10 MIDI Pitch Wheel -> Initial Pitch (12700 cents * Pitch Wheel Sensitivity)
    Modulator {
        src_oper: 0x020e,
        dest_oper: GEN_FINE_TUNE,
        amount: 12700,
        amt_src_oper: 0x0010,
        trans_oper: 0,
    },
];

// ============================================================================
// RIFF & Hydra Parser (Off-Thread Only)
// ============================================================================

#[inline]
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_i16(b: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn clean_sf2_string(raw: &[u8]) -> String {
    let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    let mut s = String::new();
    for &b in &raw[..end] {
        if (0x20..=0x7e).contains(&b) {
            s.push(b as char);
        } else if b >= 0xa0 {
            s.push(b as char);
        }
    }
    s.trim().to_string()
}

struct ChunkIter<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ChunkIter<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn next_chunk(&mut self) -> Result<Option<([u8; 4], &'a [u8])>, String> {
        if self.pos >= self.data.len() {
            return Ok(None);
        }
        let hdr = self
            .data
            .get(self.pos..self.pos + 8)
            .ok_or("Truncated RIFF chunk header")?;
        let id = [hdr[0], hdr[1], hdr[2], hdr[3]];
        let size = read_u32(hdr, 4) as usize;
        let start = self.pos + 8;
        let stop = start
            .checked_add(size)
            .filter(|&e| e <= self.data.len())
            .ok_or("Truncated RIFF chunk payload")?;
        let body = &self.data[start..stop];
        let padded = stop + (size & 1);
        self.pos = padded.min(self.data.len());
        Ok(Some((id, body)))
    }
}

#[derive(Clone, Copy)]
struct RawPresetHeader {
    name: [u8; 20],
    program: u16,
    bank: u16,
    bag_ndx: u16,
}

#[derive(Clone, Copy)]
struct RawInstHeader {
    bag_ndx: u16,
}

#[derive(Clone, Copy)]
struct RawBag {
    gen_ndx: u16,
    mod_ndx: u16,
}

#[derive(Clone, Copy)]
struct RawGen {
    oper: u16,
    amount: [u8; 2],
}

impl RawGen {
    #[inline]
    fn as_u16(self) -> u16 {
        u16::from_le_bytes(self.amount)
    }
}

#[derive(Clone)]
struct GenMap {
    present: [bool; GEN_COUNT],
    values: [[u8; 2]; GEN_COUNT],
}

impl GenMap {
    fn new() -> Self {
        Self {
            present: [false; GEN_COUNT],
            values: [[0; 2]; GEN_COUNT],
        }
    }

    fn set(&mut self, oper: u16, amount: [u8; 2]) {
        let idx = usize::from(oper);
        if idx < GEN_COUNT {
            self.present[idx] = true;
            self.values[idx] = amount;
        }
    }

    fn get_i16(&self, oper: u16, default: i16) -> i16 {
        let idx = usize::from(oper);
        if idx < GEN_COUNT && self.present[idx] {
            i16::from_le_bytes(self.values[idx])
        } else {
            default
        }
    }

    fn get_range(&self, oper: u16) -> (u8, u8) {
        let idx = usize::from(oper);
        if idx < GEN_COUNT && self.present[idx] {
            let lo = self.values[idx][0];
            let hi = self.values[idx][1].min(127);
            (lo, hi)
        } else {
            (0, 127)
        }
    }

    fn has(&self, oper: u16) -> bool {
        let idx = usize::from(oper);
        idx < GEN_COUNT && self.present[idx]
    }
}

struct InstZone {
    sample_id: usize,
    gens: GenMap,
    mods: Vec<Modulator>,
    key_lo: u8,
    key_hi: u8,
    vel_lo: u8,
    vel_hi: u8,
    pan_explicit: bool,
}

fn parse_sf2(bytes: &[u8]) -> Result<Bank, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"sfbk" {
        return Err("Not a SoundFont 2 RIFF/sfbk file".into());
    }
    let riff_size = read_u32(bytes, 4) as usize;
    let riff_end = riff_size
        .checked_add(8)
        .filter(|&end| end <= bytes.len() && bytes.len() - end <= 1)
        .ok_or("Invalid RIFF sfbk declared size")?;

    let mut info_body = None;
    let mut sdta_body = None;
    let mut pdta_body = None;

    let mut top = ChunkIter::new(&bytes[12..riff_end]);
    while let Some((id, body)) = top.next_chunk()? {
        if &id == b"LIST" {
            let list_type = body.get(0..4).ok_or("Truncated LIST chunk")?;
            let sub = &body[4..];
            match list_type {
                b"INFO" => {
                    if info_body.replace(sub).is_some() {
                        return Err("Duplicate INFO list in SoundFont 2".into());
                    }
                }
                b"sdta" => {
                    if sdta_body.replace(sub).is_some() {
                        return Err("Duplicate sdta list in SoundFont 2".into());
                    }
                }
                b"pdta" => {
                    if pdta_body.replace(sub).is_some() {
                        return Err("Duplicate pdta list in SoundFont 2".into());
                    }
                }
                _ => {}
            }
        }
    }

    let info_body = info_body.ok_or("Missing INFO list in SoundFont 2")?;
    let sdta_body = sdta_body.ok_or("Missing sdta list in SoundFont 2")?;
    let pdta_body = pdta_body.ok_or("Missing pdta list in SoundFont 2")?;

    // ---- Parse INFO ----
    let mut version: Option<(u16, u16)> = None;
    let mut bank_name = String::new();
    let mut info_iter = ChunkIter::new(info_body);
    while let Some((id, body)) = info_iter.next_chunk()? {
        match &id {
            b"ifil" => {
                if body.len() != 4 {
                    return Err("Invalid SF2 ifil version chunk".into());
                }
                version = Some((read_u16(body, 0), read_u16(body, 2)));
            }
            b"INAM" => {
                bank_name = clean_sf2_string(body);
            }
            _ => {}
        }
    }
    let (ver_major, ver_minor) = version.ok_or("Missing SF2 ifil version chunk")?;
    if ver_major != 2 {
        return Err(format!(
            "Unsupported SoundFont major version {ver_major}.{ver_minor:02} (expected 2.x)"
        ));
    }

    // ---- Parse sdta ----
    let mut smpl_raw: Option<&[u8]> = None;
    let mut sm24_raw: Option<&[u8]> = None;
    let mut sdta_iter = ChunkIter::new(sdta_body);
    while let Some((id, body)) = sdta_iter.next_chunk()? {
        match &id {
            b"smpl" => {
                if smpl_raw.replace(body).is_some() {
                    return Err("Duplicate smpl chunk in SoundFont 2".into());
                }
            }
            b"sm24" => {
                if sm24_raw.replace(body).is_some() {
                    return Err("Duplicate sm24 chunk in SoundFont 2".into());
                }
            }
            _ => {}
        }
    }
    let smpl_raw = smpl_raw.ok_or("Missing smpl audio chunk in SoundFont 2")?;
    if smpl_raw.is_empty() || !smpl_raw.len().is_multiple_of(2) {
        return Err("Empty or misaligned SF2 smpl chunk".into());
    }
    let sample_count = smpl_raw.len() / 2;
    let mut hi = Vec::new();
    hi.try_reserve_exact(sample_count)
        .map_err(|e| e.to_string())?;
    for pair in smpl_raw.chunks_exact(2) {
        hi.push(i16::from_le_bytes([pair[0], pair[1]]));
    }
    // SF2.04 §6.2: honor sm24 only if version >= 2.04 and byte length matches
    // sample_count (with optional 1-byte RIFF even pad).
    let lo = if (ver_major > 2 || ver_minor >= 4)
        && let Some(raw24) = sm24_raw
        && (raw24.len() == sample_count || raw24.len() == sample_count + (sample_count & 1))
    {
        let mut v = Vec::new();
        v.try_reserve_exact(sample_count)
            .map_err(|e| e.to_string())?;
        v.extend_from_slice(&raw24[..sample_count]);
        Some(v.into_boxed_slice())
    } else {
        None
    };
    let samples = SampleStore {
        hi: hi.into_boxed_slice(),
        lo,
    };

    // ---- Parse pdta hydra ----
    let mut phdr_b = None;
    let mut pbag_b = None;
    let mut pmod_b = None;
    let mut pgen_b = None;
    let mut inst_b = None;
    let mut ibag_b = None;
    let mut imod_b = None;
    let mut igen_b = None;
    let mut shdr_b = None;

    let mut pdta_iter = ChunkIter::new(pdta_body);
    while let Some((id, body)) = pdta_iter.next_chunk()? {
        let slot = match &id {
            b"phdr" => &mut phdr_b,
            b"pbag" => &mut pbag_b,
            b"pmod" => &mut pmod_b,
            b"pgen" => &mut pgen_b,
            b"inst" => &mut inst_b,
            b"ibag" => &mut ibag_b,
            b"imod" => &mut imod_b,
            b"igen" => &mut igen_b,
            b"shdr" => &mut shdr_b,
            _ => continue,
        };
        if slot.replace(body).is_some() {
            return Err("Duplicate pdta sub-chunk in SoundFont 2".into());
        }
    }

    let phdr_b = phdr_b.ok_or("Missing phdr chunk")?;
    let pbag_b = pbag_b.ok_or("Missing pbag chunk")?;
    let pmod_b = pmod_b.ok_or("Missing pmod chunk")?;
    let pgen_b = pgen_b.ok_or("Missing pgen chunk")?;
    let inst_b = inst_b.ok_or("Missing inst chunk")?;
    let ibag_b = ibag_b.ok_or("Missing ibag chunk")?;
    let imod_b = imod_b.ok_or("Missing imod chunk")?;
    let igen_b = igen_b.ok_or("Missing igen chunk")?;
    let shdr_b = shdr_b.ok_or("Missing shdr chunk")?;

    let phdrs = parse_phdr(phdr_b)?;
    let pbags = parse_bags(pbag_b, "pbag")?;
    let pmods = parse_mods(pmod_b, "pmod")?;
    let pgens = parse_gens(pgen_b, "pgen")?;
    let insts = parse_inst(inst_b)?;
    let ibags = parse_bags(ibag_b, "ibag")?;
    let imods = parse_mods(imod_b, "imod")?;
    let igens = parse_gens(igen_b, "igen")?;
    let shdrs = parse_shdr(shdr_b, sample_count)?;

    validate_bag_indices(&pbags, pgens.len(), pmods.len(), "pbag")?;
    validate_bag_indices(&ibags, igens.len(), imods.len(), "ibag")?;

    // ---- Build Instrument Zones ----
    let inst_count = insts.len() - 1;
    let mut inst_zones: Vec<Vec<InstZone>> = Vec::with_capacity(inst_count);
    for i in 0..inst_count {
        let b0 = usize::from(insts[i].bag_ndx);
        let b1 = usize::from(insts[i + 1].bag_ndx);
        if b0 > b1 || b1 >= ibags.len() {
            return Err("Invalid inst bag index range".into());
        }
        let mut global_gens = GenMap::new();
        let mut global_mods: Vec<Modulator> = Vec::new();
        let mut zones: Vec<InstZone> = Vec::new();

        for (local_idx, bag_i) in (b0..b1).enumerate() {
            let g0 = usize::from(ibags[bag_i].gen_ndx);
            let g1 = usize::from(ibags[bag_i + 1].gen_ndx);
            let m0 = usize::from(ibags[bag_i].mod_ndx);
            let m1 = usize::from(ibags[bag_i + 1].mod_ndx);

            let mut local_gens = GenMap::new();
            let mut sample_id: Option<usize> = None;
            for &g in &igens[g0..g1] {
                if g.oper == GEN_SAMPLE_ID {
                    sample_id = Some(usize::from(g.as_u16()));
                    break; // SF2.01 §7.7: sampleID terminates instrument zone generators
                }
                local_gens.set(g.oper, g.amount);
            }
            let local_mods = &imods[m0..m1];

            if local_idx == 0 && sample_id.is_none() {
                global_gens = local_gens;
                global_mods = local_mods.to_vec();
                continue;
            }
            let Some(sid) = sample_id else {
                continue;
            };
            if sid >= shdrs.len() {
                return Err("Instrument zone references out-of-range sampleID".into());
            }
            if shdrs[sid].is_rom() {
                continue;
            }

            let mut merged = global_gens.clone();
            for op in 0..GEN_COUNT {
                if local_gens.present[op] {
                    merged.present[op] = true;
                    merged.values[op] = local_gens.values[op];
                }
            }
            let (key_lo, key_hi) = merged.get_range(GEN_KEY_RANGE);
            let (vel_lo, vel_hi) = merged.get_range(GEN_VEL_RANGE);
            if key_lo > key_hi || vel_lo > vel_hi {
                continue;
            }

            let mut mods = global_mods.clone();
            for &m in local_mods {
                if let Some(existing) = mods.iter_mut().find(|e| e.key() == m.key()) {
                    *existing = m;
                } else {
                    mods.push(m);
                }
            }
            let pan_explicit = merged.has(GEN_PAN);
            zones.push(InstZone {
                sample_id: sid,
                gens: merged,
                mods,
                key_lo,
                key_hi,
                vel_lo,
                vel_hi,
                pan_explicit,
            });
        }

        // Auto-pair orphaned stereo-linked samples if the instrument only lists
        // one side of a Left(4)/Right(2) sample link pair.
        let orig_len = zones.len();
        let mut companions: Vec<InstZone> = Vec::new();
        for z_idx in 0..orig_len {
            let sid = zones[z_idx].sample_id;
            let sh = shdrs[sid];
            let kind = sh.kind();
            if kind != 2 && kind != 4 {
                continue;
            }
            let link = usize::from(sh.sample_link);
            if link >= shdrs.len() || link == sid || shdrs[link].is_rom() {
                continue;
            }
            let expected_partner = if kind == 4 { 2 } else { 4 };
            if shdrs[link].kind() != expected_partner {
                continue;
            }
            let already_paired = zones[..orig_len].iter().any(|other| {
                other.sample_id == link
                    && other.key_lo <= zones[z_idx].key_hi
                    && other.key_hi >= zones[z_idx].key_lo
                    && other.vel_lo <= zones[z_idx].vel_hi
                    && other.vel_hi >= zones[z_idx].vel_lo
            });
            if !already_paired {
                if !zones[z_idx].pan_explicit {
                    let pan: i16 = if kind == 4 { -500 } else { 500 };
                    zones[z_idx].gens.set(GEN_PAN, pan.to_le_bytes());
                }
                let mut partner = InstZone {
                    sample_id: link,
                    gens: zones[z_idx].gens.clone(),
                    mods: zones[z_idx].mods.clone(),
                    key_lo: zones[z_idx].key_lo,
                    key_hi: zones[z_idx].key_hi,
                    vel_lo: zones[z_idx].vel_lo,
                    vel_hi: zones[z_idx].vel_hi,
                    pan_explicit: true,
                };
                let partner_pan: i16 = if expected_partner == 4 { -500 } else { 500 };
                partner.gens.set(GEN_PAN, partner_pan.to_le_bytes());
                companions.push(partner);
            }
        }
        zones.extend(companions);
        inst_zones.push(zones);
    }

    // ---- Build Presets & Flattened CompiledZones ----
    let preset_count = (phdrs.len() - 1).min(MAX_PRESETS);
    let mut presets: Vec<Preset> = Vec::new();
    let mut compiled_zones: Vec<CompiledZone> = Vec::new();
    let mut compiled_mods: Vec<Modulator> = Vec::new();
    let mut first_preset_name = String::new();

    for p_idx in 0..preset_count {
        let ph = phdrs[p_idx];
        let b0 = usize::from(ph.bag_ndx);
        let b1 = usize::from(phdrs[p_idx + 1].bag_ndx);
        if b0 > b1 || b1 >= pbags.len() {
            return Err("Invalid preset bag index range".into());
        }
        let mut global_gens = GenMap::new();
        let mut global_mods: Vec<Modulator> = Vec::new();
        let zone_start = compiled_zones.len();

        for (local_idx, bag_i) in (b0..b1).enumerate() {
            let g0 = usize::from(pbags[bag_i].gen_ndx);
            let g1 = usize::from(pbags[bag_i + 1].gen_ndx);
            let m0 = usize::from(pbags[bag_i].mod_ndx);
            let m1 = usize::from(pbags[bag_i + 1].mod_ndx);

            let mut local_gens = GenMap::new();
            let mut inst_id: Option<usize> = None;
            for &g in &pgens[g0..g1] {
                if g.oper == GEN_INSTRUMENT {
                    inst_id = Some(usize::from(g.as_u16()));
                    break; // SF2.01 §7.3: instrument terminates preset zone generators
                }
                local_gens.set(g.oper, g.amount);
            }
            let local_mods = &pmods[m0..m1];

            if local_idx == 0 && inst_id.is_none() {
                global_gens = local_gens;
                global_mods = local_mods.to_vec();
                continue;
            }
            let Some(iid) = inst_id else {
                continue;
            };
            if iid >= inst_zones.len() {
                return Err("Preset zone references out-of-range instrument".into());
            }

            let mut p_gens = global_gens.clone();
            for op in 0..GEN_COUNT {
                if local_gens.present[op] {
                    p_gens.present[op] = true;
                    p_gens.values[op] = local_gens.values[op];
                }
            }
            let (pk_lo, pk_hi) = p_gens.get_range(GEN_KEY_RANGE);
            let (pv_lo, pv_hi) = p_gens.get_range(GEN_VEL_RANGE);
            if pk_lo > pk_hi || pv_lo > pv_hi {
                continue;
            }

            let mut p_mods = global_mods.clone();
            for &m in local_mods {
                if let Some(existing) = p_mods.iter_mut().find(|e| e.key() == m.key()) {
                    *existing = m;
                } else {
                    p_mods.push(m);
                }
            }

            for iz in &inst_zones[iid] {
                let key_lo = pk_lo.max(iz.key_lo);
                let key_hi = pk_hi.min(iz.key_hi);
                let vel_lo = pv_lo.max(iz.vel_lo);
                let vel_hi = pv_hi.min(iz.vel_hi);
                if key_lo > key_hi || vel_lo > vel_hi {
                    continue;
                }

                if compiled_zones.len() >= MAX_COMPILED_ZONES {
                    return Err("SoundFont 2 exceeds maximum compiled zone count".into());
                }

                let sh = shdrs[iz.sample_id];
                let Some(zone) = compile_zone(
                    sh,
                    sample_count,
                    key_lo,
                    key_hi,
                    vel_lo,
                    vel_hi,
                    &iz.gens,
                    &p_gens,
                    &iz.mods,
                    &p_mods,
                    &mut compiled_mods,
                )?
                else {
                    continue;
                };
                compiled_zones.push(zone);
            }
        }

        let zone_len = compiled_zones.len() - zone_start;
        if zone_len > 0 {
            if first_preset_name.is_empty() {
                first_preset_name = clean_sf2_string(&ph.name);
            }
            presets.push(Preset {
                name: ph.name,
                bank: ph.bank,
                program: ph.program,
                zone_start: zone_start as u32,
                zone_len: zone_len as u32,
            });
        }
    }

    if presets.is_empty() || compiled_zones.is_empty() {
        return Err("SoundFont 2 contains no playable presets or RAM samples".into());
    }

    let default_preset = presets
        .iter()
        .position(|p| p.bank == 0 && p.program == 0)
        .unwrap_or(0);
    let percussion_preset = presets
        .iter()
        .position(|p| p.bank == 128 && p.program == 0)
        .or_else(|| presets.iter().position(|p| p.bank == 128));

    let title = if !bank_name.is_empty() {
        bank_name
    } else if !first_preset_name.is_empty() {
        first_preset_name
    } else {
        "SoundFont 2".into()
    };

    Ok(Bank {
        title,
        samples,
        presets: presets.into_boxed_slice(),
        zones: compiled_zones.into_boxed_slice(),
        modulators: compiled_mods.into_boxed_slice(),
        default_preset,
        percussion_preset,
    })
}

#[allow(clippy::too_many_arguments)]
fn compile_zone(
    sh: SampleHeader,
    sample_count: usize,
    key_lo: u8,
    key_hi: u8,
    vel_lo: u8,
    vel_hi: u8,
    ig: &GenMap,
    pg: &GenMap,
    imods: &[Modulator],
    pmods: &[Modulator],
    mod_out: &mut Vec<Modulator>,
) -> Result<Option<CompiledZone>, String> {
    // Sample address offsets (instrument level only, SF2.01 §8.5).
    let start_off = i64::from(ig.get_i16(GEN_START_ADDRS_OFFSET, 0))
        + 32_768 * i64::from(ig.get_i16(GEN_START_ADDRS_COARSE_OFFSET, 0));
    let end_off = i64::from(ig.get_i16(GEN_END_ADDRS_OFFSET, 0))
        + 32_768 * i64::from(ig.get_i16(GEN_END_ADDRS_COARSE_OFFSET, 0));
    let lstart_off = i64::from(ig.get_i16(GEN_STARTLOOP_ADDRS_OFFSET, 0))
        + 32_768 * i64::from(ig.get_i16(GEN_STARTLOOP_ADDRS_COARSE_OFFSET, 0));
    let lend_off = i64::from(ig.get_i16(GEN_ENDLOOP_ADDRS_OFFSET, 0))
        + 32_768 * i64::from(ig.get_i16(GEN_ENDLOOP_ADDRS_COARSE_OFFSET, 0));

    let sc = sample_count as i64;
    let start = (i64::from(sh.start) + start_off).clamp(0, sc);
    let end = (i64::from(sh.end) + end_off).clamp(0, sc);
    if start >= end {
        return Ok(None);
    }

    let raw_mode = (ig.get_i16(GEN_SAMPLE_MODES, 0) & 3) as u8;
    let mut loop_start = (i64::from(sh.loop_start) + lstart_off).clamp(start, end);
    let mut loop_end = (i64::from(sh.loop_end) + lend_off).clamp(start, end);
    let sample_mode = match raw_mode {
        1 | 3 if loop_end > loop_start => raw_mode,
        _ => {
            loop_start = start;
            loop_end = end;
            0
        }
    };

    // Helper: instrument value + additive preset offset (SF2.01 §8.5).
    let add_clamped = |oper: u16, def: i16, lo: i32, hi: i32| -> i16 {
        let iv = i32::from(ig.get_i16(oper, def));
        let pv = if pg.has(oper) {
            i32::from(pg.get_i16(oper, 0))
        } else {
            0
        };
        (iv + pv).clamp(lo, hi) as i16
    };

    let root_override = ig.get_i16(GEN_OVERRIDING_ROOT_KEY, -1);
    let root_key = if (0..=127).contains(&root_override) {
        root_override as u8
    } else if sh.original_pitch <= 127 {
        sh.original_pitch
    } else {
        60
    };

    let override_key_raw = ig.get_i16(GEN_KEYNUM, -1);
    let override_key = if (0..=127).contains(&override_key_raw) {
        override_key_raw as i8
    } else {
        -1
    };
    let override_vel_raw = ig.get_i16(GEN_VELOCITY, -1);
    let override_vel = if (0..=127).contains(&override_vel_raw) {
        override_vel_raw as i8
    } else {
        -1
    };

    let exclusive_class = ig.get_i16(GEN_EXCLUSIVE_CLASS, 0).clamp(0, 127) as u8;

    // Compile modulators: start with SF2.01 default modulators, instrument
    // replaces matching default key, preset adds to matching key (SF2.01 §8.2.4).
    let mut mods: Vec<Modulator> = DEFAULT_MODULATORS.to_vec();
    for &m in imods {
        if let Some(slot) = mods.iter_mut().find(|e| e.key() == m.key()) {
            *slot = m;
        } else {
            mods.push(m);
        }
    }
    for &m in pmods {
        if let Some(slot) = mods.iter_mut().find(|e| e.key() == m.key()) {
            slot.amount = slot.amount.saturating_add(m.amount);
        } else {
            mods.push(m);
        }
    }
    // Drop zero-amount modulators so hot-path evaluation skips disabled defaults.
    mods.retain(|m| m.amount != 0);

    if mod_out.len() + mods.len() > MAX_COMPILED_MODULATORS {
        return Err("SoundFont 2 exceeds maximum compiled modulator count".into());
    }
    let mod_start = mod_out.len() as u32;
    let mod_len = mods.len().min(u16::MAX as usize) as u16;
    mod_out.extend_from_slice(&mods[..usize::from(mod_len)]);

    Ok(Some(CompiledZone {
        key_lo,
        key_hi,
        vel_lo,
        vel_hi,
        start: start as u32,
        end: end as u32,
        loop_start: loop_start as u32,
        loop_end: loop_end as u32,
        sample_rate: sh.sample_rate,
        root_key,
        pitch_correction: sh.pitch_correction,
        sample_mode,
        exclusive_class,
        override_key,
        override_vel,
        scale_tuning: add_clamped(GEN_SCALE_TUNING, 100, 0, 1200),
        coarse_tune: add_clamped(GEN_COARSE_TUNE, 0, -120, 120),
        fine_tune: add_clamped(GEN_FINE_TUNE, 0, -99, 99),
        initial_attenuation: add_clamped(GEN_INITIAL_ATTENUATION, 0, 0, 1440),
        pan: add_clamped(GEN_PAN, 0, -500, 500),
        chorus_send: add_clamped(GEN_CHORUS_EFFECTS_SEND, 0, 0, 1000),
        reverb_send: add_clamped(GEN_REVERB_EFFECTS_SEND, 0, 0, 1000),
        initial_filter_fc: add_clamped(GEN_INITIAL_FILTER_FC, 13500, 1500, 13500),
        initial_filter_q: add_clamped(GEN_INITIAL_FILTER_Q, 0, 0, 960),
        mod_lfo_to_pitch: add_clamped(GEN_MOD_LFO_TO_PITCH, 0, -12000, 12000),
        vib_lfo_to_pitch: add_clamped(GEN_VIB_LFO_TO_PITCH, 0, -12000, 12000),
        mod_env_to_pitch: add_clamped(GEN_MOD_ENV_TO_PITCH, 0, -12000, 12000),
        mod_lfo_to_filter_fc: add_clamped(GEN_MOD_LFO_TO_FILTER_FC, 0, -12000, 12000),
        mod_env_to_filter_fc: add_clamped(GEN_MOD_ENV_TO_FILTER_FC, 0, -12000, 12000),
        mod_lfo_to_volume: add_clamped(GEN_MOD_LFO_TO_VOLUME, 0, -960, 960),
        delay_mod_lfo: add_clamped(GEN_DELAY_MOD_LFO, -12000, -12000, 5000),
        freq_mod_lfo: add_clamped(GEN_FREQ_MOD_LFO, 0, -16000, 4500),
        delay_vib_lfo: add_clamped(GEN_DELAY_VIB_LFO, -12000, -12000, 5000),
        freq_vib_lfo: add_clamped(GEN_FREQ_VIB_LFO, 0, -16000, 4500),
        delay_mod_env: add_clamped(GEN_DELAY_MOD_ENV, -12000, -12000, 5000),
        attack_mod_env: add_clamped(GEN_ATTACK_MOD_ENV, -12000, -12000, 8000),
        hold_mod_env: add_clamped(GEN_HOLD_MOD_ENV, -12000, -12000, 5000),
        decay_mod_env: add_clamped(GEN_DECAY_MOD_ENV, -12000, -12000, 8000),
        sustain_mod_env: add_clamped(GEN_SUSTAIN_MOD_ENV, 0, 0, 1000),
        release_mod_env: add_clamped(GEN_RELEASE_MOD_ENV, -12000, -12000, 8000),
        key_to_mod_hold: add_clamped(GEN_KEYNUM_TO_MOD_ENV_HOLD, 0, -1200, 1200),
        key_to_mod_decay: add_clamped(GEN_KEYNUM_TO_MOD_ENV_DECAY, 0, -1200, 1200),
        delay_vol_env: add_clamped(GEN_DELAY_VOL_ENV, -12000, -12000, 5000),
        attack_vol_env: add_clamped(GEN_ATTACK_VOL_ENV, -12000, -12000, 8000),
        hold_vol_env: add_clamped(GEN_HOLD_VOL_ENV, -12000, -12000, 5000),
        decay_vol_env: add_clamped(GEN_DECAY_VOL_ENV, -12000, -12000, 8000),
        sustain_vol_env: add_clamped(GEN_SUSTAIN_VOL_ENV, 0, 0, 1440),
        release_vol_env: add_clamped(GEN_RELEASE_VOL_ENV, -12000, -12000, 8000),
        key_to_vol_hold: add_clamped(GEN_KEYNUM_TO_VOL_ENV_HOLD, 0, -1200, 1200),
        key_to_vol_decay: add_clamped(GEN_KEYNUM_TO_VOL_ENV_DECAY, 0, -1200, 1200),
        mod_start,
        mod_len,
    }))
}

fn parse_phdr(data: &[u8]) -> Result<Vec<RawPresetHeader>, String> {
    if data.len() < 76 || !data.len().is_multiple_of(38) {
        return Err("Invalid phdr chunk size".into());
    }
    let count = data.len() / 38;
    let mut out = Vec::with_capacity(count);
    for rec in data.chunks_exact(38) {
        let mut name = [0u8; 20];
        name.copy_from_slice(&rec[0..20]);
        out.push(RawPresetHeader {
            name,
            program: read_u16(rec, 20),
            bank: read_u16(rec, 22),
            bag_ndx: read_u16(rec, 24),
        });
    }
    Ok(out)
}

fn parse_inst(data: &[u8]) -> Result<Vec<RawInstHeader>, String> {
    if data.len() < 44 || !data.len().is_multiple_of(22) {
        return Err("Invalid inst chunk size".into());
    }
    let count = data.len() / 22;
    let mut out = Vec::with_capacity(count);
    for rec in data.chunks_exact(22) {
        out.push(RawInstHeader {
            bag_ndx: read_u16(rec, 20),
        });
    }
    Ok(out)
}

fn parse_bags(data: &[u8], name: &str) -> Result<Vec<RawBag>, String> {
    if data.len() < 4 || !data.len().is_multiple_of(4) {
        return Err(format!("Invalid {name} chunk size"));
    }
    let mut out = Vec::with_capacity(data.len() / 4);
    for rec in data.chunks_exact(4) {
        out.push(RawBag {
            gen_ndx: read_u16(rec, 0),
            mod_ndx: read_u16(rec, 2),
        });
    }
    Ok(out)
}

fn parse_mods(data: &[u8], name: &str) -> Result<Vec<Modulator>, String> {
    if data.len() < 10 || !data.len().is_multiple_of(10) {
        return Err(format!("Invalid {name} chunk size"));
    }
    let mut out = Vec::with_capacity(data.len() / 10);
    for rec in data.chunks_exact(10) {
        out.push(Modulator {
            src_oper: read_u16(rec, 0),
            dest_oper: read_u16(rec, 2),
            amount: read_i16(rec, 4),
            amt_src_oper: read_u16(rec, 6),
            trans_oper: read_u16(rec, 8),
        });
    }
    Ok(out)
}

fn parse_gens(data: &[u8], name: &str) -> Result<Vec<RawGen>, String> {
    if data.len() < 4 || !data.len().is_multiple_of(4) {
        return Err(format!("Invalid {name} chunk size"));
    }
    let mut out = Vec::with_capacity(data.len() / 4);
    for rec in data.chunks_exact(4) {
        out.push(RawGen {
            oper: read_u16(rec, 0),
            amount: [rec[2], rec[3]],
        });
    }
    Ok(out)
}

fn parse_shdr(data: &[u8], sample_count: usize) -> Result<Vec<SampleHeader>, String> {
    if data.len() < 92 || !data.len().is_multiple_of(46) {
        return Err("Invalid shdr chunk size".into());
    }
    let total = data.len() / 46;
    let count = total - 1; // Exclude terminal EOS record
    let mut out = Vec::with_capacity(count);
    for rec in data.chunks_exact(46).take(count) {
        let start = read_u32(rec, 20);
        let end = read_u32(rec, 24);
        let loop_start = read_u32(rec, 28);
        let loop_end = read_u32(rec, 32);
        let sample_rate = read_u32(rec, 36);
        let original_pitch = rec[40];
        let pitch_correction = rec[41] as i8;
        let sample_link = read_u16(rec, 42);
        let sample_type = read_u16(rec, 44);
        let sh = SampleHeader {
            start,
            end,
            loop_start,
            loop_end,
            sample_rate,
            original_pitch,
            pitch_correction,
            sample_link,
            sample_type,
        };
        if !sh.is_rom() {
            if start > end || end as usize > sample_count {
                return Err("Sample header start/end exceeds smpl bounds".into());
            }
            if sample_rate == 0 || sample_rate > MAX_SF2_SAMPLE_RATE {
                return Err("Invalid sample header sample rate".into());
            }
        }
        out.push(sh);
    }
    Ok(out)
}

fn validate_bag_indices(
    bags: &[RawBag],
    gen_len: usize,
    mod_len: usize,
    name: &str,
) -> Result<(), String> {
    for pair in bags.windows(2) {
        if pair[0].gen_ndx > pair[1].gen_ndx || pair[0].mod_ndx > pair[1].mod_ndx {
            return Err(format!("Non-monotonic {name} generator/modulator indices"));
        }
    }
    if let Some(last) = bags.last()
        && (usize::from(last.gen_ndx) > gen_len || usize::from(last.mod_ndx) > mod_len)
    {
        return Err(format!("{name} indices exceed generator/modulator table"));
    }
    Ok(())
}

// ============================================================================
// Real-Time Allocation-Free Stereo Synthesizer
// ============================================================================

#[inline]
fn timecents_to_secs(tc: f32) -> f32 {
    if tc <= -12_000.0 {
        0.0
    } else {
        2.0_f32.powf(tc / 1200.0)
    }
}

#[inline]
fn abs_cents_to_hz(cents: f32) -> f32 {
    (CENTS_REF_HZ * 2.0_f64.powf(f64::from(cents) / 1200.0)) as f32
}

#[inline]
fn cb_to_gain(cb: f32) -> f32 {
    if cb >= 1440.0 {
        0.0
    } else {
        10.0_f32.powf(-cb / 200.0)
    }
}

#[inline]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1e-24 { 0.0 } else { x }
}

/// SF2.01 §9.5.3 concave mapping for unipolar `x` in `0.0..=1.0`.
#[inline]
fn sf2_concave(x: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        let d = (1.0 - x).max(1e-6);
        ((-20.0 / 96.0) * (d * d).log10()).clamp(0.0, 1.0)
    }
}

/// Apply SF2.01 §9.5 source curve (direction, polarity, curve type) to raw
/// normalized `0.0..=1.0` controller value.
#[inline]
fn map_mod_curve(oper: u16, raw: f32) -> f32 {
    let dir_neg = (oper & 0x0100) != 0;
    let bipolar = (oper & 0x0200) != 0;
    let curve = (oper >> 10) & 0x003f;

    let x = if dir_neg { 1.0 - raw } else { raw }.clamp(0.0, 1.0);
    let shape = |u: f32| -> f32 {
        match curve {
            0 => u,
            1 => sf2_concave(u),
            2 => 1.0 - sf2_concave(1.0 - u),
            3 => {
                if u >= 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            _ => u,
        }
    };

    if bipolar {
        if x >= 0.5 {
            shape((x - 0.5) * 2.0)
        } else {
            -shape((0.5 - x) * 2.0)
        }
    } else {
        shape(x)
    }
}

#[derive(Clone, Copy)]
struct ChannelState {
    cc: [u8; 128],
    bank_msb: u8,
    bank_lsb: u8,
    program: u8,
    preset_index: usize,
    pitch_bend: f32, // normalized 0.0..=1.0 (0.5 center)
    bend_range_semitones: f32,
    rpn_fine_tune_cents: f32,
    rpn_coarse_tune_cents: f32,
    rpn_msb: u8,
    rpn_lsb: u8,
    rpn_active: bool,
    pressure: u8,
    sustain: bool,
    sostenuto: bool,
}

impl ChannelState {
    fn new(preset_index: usize) -> Self {
        let mut cc = [0u8; 128];
        cc[7] = 127; // Channel volume
        cc[10] = 64; // Center pan
        cc[11] = 127; // Expression
        cc[71] = 64; // Resonance neutral
        cc[72] = 64; // Release neutral
        cc[73] = 64; // Attack neutral
        cc[74] = 64; // Cutoff neutral
        Self {
            cc,
            bank_msb: 0,
            bank_lsb: 0,
            program: 0,
            preset_index,
            pitch_bend: 0.5,
            bend_range_semitones: 2.0,
            rpn_fine_tune_cents: 0.0,
            rpn_coarse_tune_cents: 0.0,
            rpn_msb: 127,
            rpn_lsb: 127,
            rpn_active: false,
            pressure: 0,
            sustain: false,
            sostenuto: false,
        }
    }

    fn reset_controllers(&mut self) {
        self.cc[1] = 0;
        self.cc[11] = 127;
        self.cc[64] = 0;
        self.cc[66] = 0;
        self.cc[71] = 64;
        self.cc[72] = 64;
        self.cc[73] = 64;
        self.cc[74] = 64;
        self.pitch_bend = 0.5;
        self.pressure = 0;
        self.sustain = false;
        self.sostenuto = false;
        self.rpn_msb = 127;
        self.rpn_lsb = 127;
        self.rpn_active = false;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EnvStage {
    Delay,
    Attack,
    Hold,
    Decay,
    Sustain,
    Release,
    Finished,
}

#[derive(Clone, Copy)]
struct VolEnv {
    stage: EnvStage,
    delay_left: u32,
    hold_left: u32,
    attack_pos: f32,
    attack_step: f32,
    atten_cb: f32,
    sustain_cb: f32,
    decay_step_cb: f32,
    release_step_cb: f32,
}

impl Default for VolEnv {
    fn default() -> Self {
        Self {
            stage: EnvStage::Finished,
            delay_left: 0,
            hold_left: 0,
            attack_pos: 0.0,
            attack_step: 1.0,
            atten_cb: ENV_FLOOR_CB,
            sustain_cb: 0.0,
            decay_step_cb: 1.0,
            release_step_cb: 1.0,
        }
    }
}

impl VolEnv {
    #[allow(clippy::too_many_arguments)]
    fn start(
        &mut self,
        sr: f32,
        delay_s: f32,
        attack_s: f32,
        hold_s: f32,
        decay_s: f32,
        sustain_cb: f32,
        release_s: f32,
    ) {
        self.delay_left = (delay_s * sr).round().max(0.0) as u32;
        self.hold_left = (hold_s * sr).round().max(0.0) as u32;
        self.attack_pos = 0.0;
        self.attack_step = if attack_s * sr <= 1.0 {
            1.0
        } else {
            1.0 / (attack_s * sr)
        };
        self.atten_cb = 0.0;
        self.sustain_cb = sustain_cb.clamp(0.0, ENV_FLOOR_CB);
        self.decay_step_cb = if decay_s * sr <= 1.0 {
            ENV_FLOOR_CB
        } else {
            ENV_FLOOR_CB / (decay_s * sr)
        };
        self.release_step_cb = if release_s * sr <= 1.0 {
            ENV_FLOOR_CB
        } else {
            ENV_FLOOR_CB / (release_s * sr)
        };
        self.stage = if self.delay_left > 0 {
            EnvStage::Delay
        } else if self.attack_step < 1.0 {
            EnvStage::Attack
        } else if self.hold_left > 0 {
            self.attack_pos = 1.0;
            EnvStage::Hold
        } else {
            self.attack_pos = 1.0;
            EnvStage::Decay
        };
    }

    fn note_off(&mut self) {
        if self.stage == EnvStage::Finished || self.stage == EnvStage::Release {
            return;
        }
        if self.stage == EnvStage::Delay {
            self.stage = EnvStage::Finished;
            self.atten_cb = ENV_FLOOR_CB;
            return;
        }
        if self.stage == EnvStage::Attack {
            let amp = self.attack_pos.max(1e-5);
            self.atten_cb = (-200.0 * amp.log10()).clamp(0.0, ENV_FLOOR_CB);
            self.attack_pos = 1.0;
        }
        self.stage = EnvStage::Release;
    }

    fn choke(&mut self, sr: f32) {
        self.release_step_cb = ENV_FLOOR_CB / (0.005 * sr).max(1.0);
        self.note_off();
    }

    /// Returns `(linear_attack_gain, attenuation_cb)`.
    #[inline]
    fn tick(&mut self, decay_scale: f32, release_scale: f32) -> (f32, f32) {
        match self.stage {
            EnvStage::Delay => {
                if self.delay_left > 1 {
                    self.delay_left -= 1;
                } else {
                    self.delay_left = 0;
                    self.stage = if self.attack_step < 1.0 {
                        EnvStage::Attack
                    } else if self.hold_left > 0 {
                        self.attack_pos = 1.0;
                        EnvStage::Hold
                    } else {
                        self.attack_pos = 1.0;
                        EnvStage::Decay
                    };
                }
                (0.0, 0.0)
            }
            EnvStage::Attack => {
                self.attack_pos += self.attack_step;
                if self.attack_pos >= 1.0 {
                    self.attack_pos = 1.0;
                    self.stage = if self.hold_left > 0 {
                        EnvStage::Hold
                    } else {
                        EnvStage::Decay
                    };
                }
                (self.attack_pos, 0.0)
            }
            EnvStage::Hold => {
                if self.hold_left > 1 {
                    self.hold_left -= 1;
                } else {
                    self.hold_left = 0;
                    self.stage = EnvStage::Decay;
                }
                (1.0, 0.0)
            }
            EnvStage::Decay => {
                self.atten_cb += self.decay_step_cb / decay_scale;
                if self.atten_cb >= self.sustain_cb {
                    self.atten_cb = self.sustain_cb;
                    self.stage = if self.sustain_cb >= ENV_FLOOR_CB {
                        EnvStage::Finished
                    } else {
                        EnvStage::Sustain
                    };
                }
                (1.0, self.atten_cb)
            }
            EnvStage::Sustain => (1.0, self.atten_cb),
            EnvStage::Release => {
                self.atten_cb += self.release_step_cb / release_scale;
                if self.atten_cb >= ENV_FLOOR_CB {
                    self.atten_cb = ENV_FLOOR_CB;
                    self.stage = EnvStage::Finished;
                }
                (1.0, self.atten_cb)
            }
            EnvStage::Finished => (0.0, ENV_FLOOR_CB),
        }
    }
}

#[derive(Clone, Copy)]
struct ModEnv {
    stage: EnvStage,
    delay_left: u32,
    hold_left: u32,
    level: f32,
    attack_step: f32,
    decay_step: f32,
    sustain_level: f32,
    release_step: f32,
}

impl Default for ModEnv {
    fn default() -> Self {
        Self {
            stage: EnvStage::Finished,
            delay_left: 0,
            hold_left: 0,
            level: 0.0,
            attack_step: 1.0,
            decay_step: 1.0,
            sustain_level: 1.0,
            release_step: 1.0,
        }
    }
}

impl ModEnv {
    #[allow(clippy::too_many_arguments)]
    fn start(
        &mut self,
        sr: f32,
        delay_s: f32,
        attack_s: f32,
        hold_s: f32,
        decay_s: f32,
        sustain_level: f32,
        release_s: f32,
    ) {
        self.delay_left = (delay_s * sr).round().max(0.0) as u32;
        self.hold_left = (hold_s * sr).round().max(0.0) as u32;
        self.level = 0.0;
        self.attack_step = if attack_s * sr <= 1.0 {
            1.0
        } else {
            1.0 / (attack_s * sr)
        };
        self.decay_step = if decay_s * sr <= 1.0 {
            1.0
        } else {
            1.0 / (decay_s * sr)
        };
        self.sustain_level = sustain_level.clamp(0.0, 1.0);
        self.release_step = if release_s * sr <= 1.0 {
            1.0
        } else {
            1.0 / (release_s * sr)
        };
        self.stage = if self.delay_left > 0 {
            EnvStage::Delay
        } else if self.attack_step < 1.0 {
            EnvStage::Attack
        } else if self.hold_left > 0 {
            self.level = 1.0;
            EnvStage::Hold
        } else {
            self.level = 1.0;
            EnvStage::Decay
        };
    }

    fn note_off(&mut self) {
        if self.stage != EnvStage::Finished {
            self.stage = EnvStage::Release;
        }
    }

    #[inline]
    fn tick(&mut self) -> f32 {
        match self.stage {
            EnvStage::Delay => {
                if self.delay_left > 1 {
                    self.delay_left -= 1;
                } else {
                    self.delay_left = 0;
                    self.stage = if self.attack_step < 1.0 {
                        EnvStage::Attack
                    } else if self.hold_left > 0 {
                        self.level = 1.0;
                        EnvStage::Hold
                    } else {
                        self.level = 1.0;
                        EnvStage::Decay
                    };
                }
                0.0
            }
            EnvStage::Attack => {
                self.level += self.attack_step;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = if self.hold_left > 0 {
                        EnvStage::Hold
                    } else {
                        EnvStage::Decay
                    };
                }
                self.level
            }
            EnvStage::Hold => {
                if self.hold_left > 1 {
                    self.hold_left -= 1;
                } else {
                    self.hold_left = 0;
                    self.stage = EnvStage::Decay;
                }
                1.0
            }
            EnvStage::Decay => {
                self.level -= self.decay_step;
                if self.level <= self.sustain_level {
                    self.level = self.sustain_level;
                    self.stage = EnvStage::Sustain;
                }
                self.level
            }
            EnvStage::Sustain => self.level,
            EnvStage::Release => {
                self.level -= self.release_step;
                if self.level <= 0.0 {
                    self.level = 0.0;
                    self.stage = EnvStage::Finished;
                }
                self.level
            }
            EnvStage::Finished => 0.0,
        }
    }
}

/// SF2.01 §9.1.3 triangle-wave LFO with delay countdown.
#[derive(Clone, Copy, Default)]
struct TriangleLfo {
    delay_left: u32,
    phase: f32,
    step: f32,
}

impl TriangleLfo {
    fn start(&mut self, sr: f32, delay_s: f32, freq_hz: f32) {
        self.delay_left = (delay_s * sr).round().max(0.0) as u32;
        self.phase = 0.0;
        self.step = (freq_hz.clamp(0.01, 100.0) / sr).min(0.25);
    }

    #[inline]
    fn tick(&mut self) -> f32 {
        if self.delay_left > 0 {
            self.delay_left -= 1;
            return 0.0;
        }
        let p = self.phase;
        self.phase += self.step;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        // Triangle wave starting at 0, rising to +1 at 0.25, -1 at 0.75.
        if p < 0.25 {
            p * 4.0
        } else if p < 0.75 {
            2.0 - p * 4.0
        } else {
            p * 4.0 - 4.0
        }
    }
}

/// Unconditionally stable 2-pole zero-delay-feedback SVF lowpass filter.
#[derive(Clone, Copy, Default)]
struct SvfLowpass {
    ic1eq: f32,
    ic2eq: f32,
    g: f32,
    k: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    dc_comp: f32,
    active: bool,
}

impl SvfLowpass {
    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
        self.active = false;
    }

    #[inline]
    fn set_params(&mut self, sr: f32, fc_cents: f32, q_cb: f32) {
        if fc_cents >= 13_499.0 && q_cb <= 0.5 {
            self.active = false;
            return;
        }
        self.active = true;
        let fc_hz = abs_cents_to_hz(fc_cents).clamp(20.0, (sr * 0.45).min(20_000.0));
        let q_db = (q_cb * 0.1).clamp(0.0, 28.0);
        let q = (10.0_f32.powf(q_db / 20.0) * FRAC_1_SQRT_2).clamp(0.5, 18.0);
        self.g = (PI * fc_hz / sr).tan().clamp(1e-4, 20.0);
        self.k = 1.0 / q;
        self.a1 = 1.0 / (1.0 + self.g * (self.g + self.k));
        self.a2 = self.g * self.a1;
        self.a3 = self.g * self.a2;
        // SF2.01 §8.1.3 resonance DC gain compensation (-Q_dB / 2).
        self.dc_comp = 10.0_f32.powf(-q_db / 40.0);
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        if !self.active {
            return x;
        }
        let v3 = x - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        v2 * self.dc_comp
    }
}

#[derive(Clone, Copy)]
struct Voice {
    active: bool,
    releasing: bool,
    sustained: bool,
    sostenuto_held: bool,
    channel: u8,
    note_key: u8,
    effective_key: u8,
    effective_vel: u8,
    poly_pressure: u8,
    exclusive_class: u8,
    zone_index: u32,
    age: u64,
    note_on_batch: u64,
    pos: f64,
    upper_pos: f64,
    body_pos: f64,
    rev_pos: f64,
    stack_pos: f64,
    drift_phase: f32,
    humanize_cents: f32,
    vol_env: VolEnv,
    mod_env: ModEnv,
    mod_lfo: TriangleLfo,
    vib_lfo: TriangleLfo,
    filter: SvfLowpass,
    // Control-rate cached values
    ctrl_countdown: u16,
    ratio: f64,
    base_atten_cb: f32,
    pan_l: f32,
    pan_r: f32,
    chorus_send: f32,
    reverb_send: f32,
    mod_lfo_to_pitch: f32,
    vib_lfo_to_pitch: f32,
    mod_env_to_pitch: f32,
    mod_lfo_to_fc: f32,
    mod_env_to_fc: f32,
    mod_lfo_to_vol: f32,
    base_fc_cents: f32,
    base_q_cb: f32,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            active: false,
            releasing: false,
            sustained: false,
            sostenuto_held: false,
            channel: 0,
            note_key: 60,
            effective_key: 60,
            effective_vel: 100,
            poly_pressure: 0,
            exclusive_class: 0,
            zone_index: 0,
            age: 0,
            note_on_batch: 0,
            pos: 0.0,
            upper_pos: 0.0,
            body_pos: 0.0,
            rev_pos: 0.0,
            stack_pos: 0.0,
            drift_phase: 0.0,
            humanize_cents: 0.0,
            vol_env: VolEnv::default(),
            mod_env: ModEnv::default(),
            mod_lfo: TriangleLfo::default(),
            vib_lfo: TriangleLfo::default(),
            filter: SvfLowpass::default(),
            ctrl_countdown: 0,
            ratio: 1.0,
            base_atten_cb: 0.0,
            pan_l: FRAC_1_SQRT_2,
            pan_r: FRAC_1_SQRT_2,
            chorus_send: 0.0,
            reverb_send: 0.0,
            mod_lfo_to_pitch: 0.0,
            vib_lfo_to_pitch: 0.0,
            mod_env_to_pitch: 0.0,
            mod_lfo_to_fc: 0.0,
            mod_env_to_fc: 0.0,
            mod_lfo_to_vol: 0.0,
            base_fc_cents: 13500.0,
            base_q_cb: 0.0,
        }
    }
}

/// Preallocated stereo chorus send bus (zero runtime allocations).
struct StereoChorus {
    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    write: usize,
    phase: f32,
    phase_step: f32,
    base_delay: f32,
    depth_delay: f32,
}

impl StereoChorus {
    fn new(sr: f32) -> Self {
        let len = ((sr * 0.045).ceil() as usize).max(64);
        Self {
            buf_l: vec![0.0; len].into_boxed_slice(),
            buf_r: vec![0.0; len].into_boxed_slice(),
            write: 0,
            phase: 0.0,
            phase_step: 0.72 / sr,
            base_delay: sr * 0.015,
            depth_delay: sr * 0.0045,
        }
    }

    fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write = 0;
        self.phase = 0.0;
    }

    #[inline]
    fn read_linear(buf: &[f32], write: usize, delay: f32) -> f32 {
        let len = buf.len();
        let d = delay.clamp(1.0, (len - 2) as f32);
        let d_int = d as usize;
        let frac = d - d_int as f32;
        let i0 = (write + len - d_int) % len;
        let i1 = (write + len - d_int - 1) % len;
        buf[i0] + (buf[i1] - buf[i0]) * frac
    }

    #[inline]
    fn tick(&mut self, input: [f32; 2]) -> [f32; 2] {
        let w = self.write;
        self.buf_l[w] = flush_denormal(input[0]);
        self.buf_r[w] = flush_denormal(input[1]);

        let angle = self.phase * std::f32::consts::TAU;
        self.phase += self.phase_step;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        let d_l = self.base_delay + self.depth_delay * angle.sin();
        let d_r = self.base_delay + self.depth_delay * angle.cos();
        let out_l = Self::read_linear(&self.buf_l, w, d_l);
        let out_r = Self::read_linear(&self.buf_r, w, d_r);

        self.write += 1;
        if self.write >= self.buf_l.len() {
            self.write = 0;
        }
        [out_l, out_r]
    }
}

/// Preallocated stereo Schroeder-style reverb send bus (4 damped combs + 2
/// allpasses per channel with decorrelated L/R delay lengths).
struct Comb {
    buf: Box<[f32]>,
    pos: usize,
    lp: f32,
}

impl Comb {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(8)].into_boxed_slice(),
            pos: 0,
            lp: 0.0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
        self.lp = 0.0;
    }

    #[inline]
    fn tick(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let out = self.buf[self.pos];
        self.lp = flush_denormal(out * (1.0 - damp) + self.lp * damp);
        self.buf[self.pos] = flush_denormal(input + self.lp * feedback);
        self.pos += 1;
        if self.pos >= self.buf.len() {
            self.pos = 0;
        }
        out
    }
}

struct Allpass {
    buf: Box<[f32]>,
    pos: usize,
}

impl Allpass {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(4)].into_boxed_slice(),
            pos: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    #[inline]
    fn tick(&mut self, input: f32) -> f32 {
        let delayed = self.buf[self.pos];
        let out = delayed - input;
        self.buf[self.pos] = flush_denormal(input + delayed * 0.5);
        self.pos += 1;
        if self.pos >= self.buf.len() {
            self.pos = 0;
        }
        out
    }
}

struct StereoReverb {
    combs_l: [Comb; 4],
    combs_r: [Comb; 4],
    ap_l: [Allpass; 2],
    ap_r: [Allpass; 2],
}

impl StereoReverb {
    fn new(sr: f32) -> Self {
        let scale = sr / 44_100.0;
        let s = |n: usize| ((n as f32 * scale).round() as usize).max(8);
        Self {
            combs_l: [
                Comb::new(s(1116)),
                Comb::new(s(1188)),
                Comb::new(s(1277)),
                Comb::new(s(1356)),
            ],
            combs_r: [
                Comb::new(s(1139)),
                Comb::new(s(1211)),
                Comb::new(s(1300)),
                Comb::new(s(1379)),
            ],
            ap_l: [Allpass::new(s(556)), Allpass::new(s(441))],
            ap_r: [Allpass::new(s(579)), Allpass::new(s(464))],
        }
    }

    fn reset(&mut self) {
        for c in &mut self.combs_l {
            c.reset();
        }
        for c in &mut self.combs_r {
            c.reset();
        }
        for a in &mut self.ap_l {
            a.reset();
        }
        for a in &mut self.ap_r {
            a.reset();
        }
    }

    #[inline]
    fn tick(&mut self, input: [f32; 2], damp: f32) -> [f32; 2] {
        let fb = 0.78;
        let d = damp.clamp(0.15, 0.85);
        let in_l = input[0] * 0.25;
        let in_r = input[1] * 0.25;
        let mut l = 0.0;
        let mut r = 0.0;
        for c in &mut self.combs_l {
            l += c.tick(in_l, fb, d);
        }
        for c in &mut self.combs_r {
            r += c.tick(in_r, fb, d);
        }
        for a in &mut self.ap_l {
            l = a.tick(l);
        }
        for a in &mut self.ap_r {
            r = a.tick(r);
        }
        [l * 0.45, r * 0.45]
    }
}

/// Real-time, allocation-free, true-stereo SoundFont 2 synthesizer player.
pub struct Player {
    bank: Arc<Bank>,
    id: usize,
    sample_rate: f32,
    ctrl_interval: u16,
    knob_slew: f32,
    knobs: [f32; 4],
    smooth_knobs: [f32; 4],
    first_update: bool,
    panel_key: u8,
    bpm: f32,
    channels: [ChannelState; 16],
    voices: [Voice; MAX_VOICES],
    voice_counter: u64,
    note_batch: u64,
    rng_state: u32,
    chorus: StereoChorus,
    reverb: StereoReverb,
    master_damp_l: SvfLowpass,
    master_damp_r: SvfLowpass,
    last_damp_knob: f32,
}

impl Player {
    fn new(bank: Arc<Bank>, id: usize, sample_rate: f32) -> Self {
        let defaults = default_knobs(id);
        let default_preset = bank.default_preset;
        let perc_preset = bank.percussion_preset.unwrap_or(default_preset);
        let channels = std::array::from_fn(|ch| {
            ChannelState::new(if ch == 9 { perc_preset } else { default_preset })
        });
        let ctrl_interval = (sample_rate / 3000.0).round().clamp(1.0, 64.0) as u16;
        let knob_slew = 1.0 - (-1.0 / (0.004 * sample_rate)).exp();
        let mut player = Self {
            bank,
            id,
            sample_rate,
            ctrl_interval,
            knob_slew,
            knobs: defaults,
            smooth_knobs: defaults,
            first_update: true,
            panel_key: 60,
            bpm: 120.0,
            channels,
            voices: [Voice::default(); MAX_VOICES],
            voice_counter: 0,
            note_batch: 0,
            rng_state: Self::initial_seed(id),
            chorus: StereoChorus::new(sample_rate),
            reverb: StereoReverb::new(sample_rate),
            master_damp_l: SvfLowpass::default(),
            master_damp_r: SvfLowpass::default(),
            last_damp_knob: -1.0,
        };
        player.update_master_damp(defaults[3]);
        player
    }

    #[inline]
    fn initial_seed(id: usize) -> u32 {
        0x5F20_0081_u32 ^ ((id as u32).wrapping_mul(2654435761))
    }

    #[inline]
    fn next_rand_unit(&mut self) -> f32 {
        self.rng_state = self
            .rng_state
            .wrapping_mul(1664525)
            .wrapping_add(1013904223);
        (self.rng_state >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    fn update_master_damp(&mut self, damp: f32) {
        if self.id != 81 {
            self.master_damp_l.active = false;
            self.master_damp_r.active = false;
            return;
        }
        if (damp - self.last_damp_knob).abs() < 1e-5 {
            return;
        }
        self.last_damp_knob = damp;
        if damp <= 0.001 {
            self.master_damp_l.active = false;
            self.master_damp_r.active = false;
        } else {
            // Smoothly damp from 19.9 kHz (13500 cents) down to ~700 Hz (7700 cents).
            let fc_cents = 13_500.0 - damp * 5800.0;
            self.master_damp_l
                .set_params(self.sample_rate, fc_cents, 0.0);
            self.master_damp_r
                .set_params(self.sample_rate, fc_cents, 0.0);
        }
    }

    /// Process a 3-byte MIDI message in real time (zero allocations).
    pub fn midi(&mut self, msg: [u8; 3]) {
        let status = msg[0];
        if status >= 0xf0 {
            match status {
                0xfc => {
                    // MIDI Stop: release active notes smoothly.
                    for v in &mut self.voices {
                        if v.active {
                            v.sustained = false;
                            v.sostenuto_held = false;
                            v.releasing = true;
                            v.vol_env.note_off();
                            v.mod_env.note_off();
                        }
                    }
                }
                0xff => self.reset(),
                _ => {}
            }
            return;
        }

        let cmd = status & 0xf0;
        let ch = usize::from(status & 0x0f);
        let d1 = msg[1] & 0x7f;
        let d2 = msg[2] & 0x7f;

        match cmd {
            0x80 => self.note_off(ch, d1),
            0x90 => {
                if d2 == 0 {
                    self.note_off(ch, d1);
                } else {
                    self.note_on(ch, d1, d2);
                }
            }
            0xa0 => {
                for v in &mut self.voices {
                    if v.active && usize::from(v.channel) == ch && v.note_key == d1 {
                        v.poly_pressure = d2;
                        v.ctrl_countdown = 0;
                    }
                }
            }
            0xb0 => self.control_change(ch, d1, d2),
            0xc0 => {
                let c = &mut self.channels[ch];
                c.program = d1;
                c.preset_index = self.bank.find_preset(c.bank_msb, c.bank_lsb, d1, ch == 9);
            }
            0xd0 => {
                self.channels[ch].pressure = d1;
                self.mark_channel_dirty(ch);
            }
            0xe0 => {
                let raw14 = (u16::from(d2) << 7) | u16::from(d1);
                self.channels[ch].pitch_bend = f32::from(raw14) / 16_384.0;
                self.mark_channel_dirty(ch);
            }
            _ => {}
        }
    }

    /// Update the four normalized device macros, root key and host BPM.
    pub fn update(&mut self, knobs: [f32; 4], key: u8, bpm: f32) {
        let defs = default_knobs(self.id);
        for i in 0..4 {
            self.knobs[i] = if knobs[i].is_finite() {
                knobs[i].clamp(0.0, 1.0)
            } else {
                defs[i]
            };
        }
        if self.first_update {
            self.smooth_knobs = self.knobs;
            self.first_update = false;
        }
        self.panel_key = key.min(127);
        self.bpm = if bpm.is_finite() {
            bpm.clamp(20.0, 400.0)
        } else {
            120.0
        };
        for v in &mut self.voices {
            if v.active {
                v.ctrl_countdown = 0;
            }
        }
    }

    /// Render one stereo frame in real time (zero allocations).
    pub fn tick(&mut self, _input: [f32; 2]) -> [f32; 2] {
        for i in 0..4 {
            self.smooth_knobs[i] += (self.knobs[i] - self.smooth_knobs[i]) * self.knob_slew;
        }
        let k = self.smooth_knobs;
        if self.id == 81 {
            self.update_master_damp(k[3]);
        }

        let (decay_scale, release_scale) = self.envelope_time_scales(k);

        let mut dry_l = 0.0_f32;
        let mut dry_r = 0.0_f32;
        let mut chor_l = 0.0_f32;
        let mut chor_r = 0.0_f32;
        let mut rev_l = 0.0_f32;
        let mut rev_r = 0.0_f32;

        let bank = &*self.bank;
        let sr = self.sample_rate;
        let id = self.id;

        for idx in 0..MAX_VOICES {
            if !self.voices[idx].active {
                continue;
            }
            let zone = bank.zones[self.voices[idx].zone_index as usize];
            if self.voices[idx].ctrl_countdown == 0 {
                let ch = usize::from(self.voices[idx].channel);
                let chan = &self.channels[ch];
                update_voice_control(&mut self.voices[idx], &zone, bank, chan, sr, id, k);
                self.voices[idx].ctrl_countdown = self.ctrl_interval;
            }
            self.voices[idx].ctrl_countdown -= 1;

            let v = &mut self.voices[idx];
            let (att_lin, env_atten_cb) = v.vol_env.tick(decay_scale, release_scale);
            if v.vol_env.stage == EnvStage::Finished {
                v.active = false;
                continue;
            }
            let mod_env = v.mod_env.tick();
            let mod_lfo = v.mod_lfo.tick();
            let vib_lfo = v.vib_lfo.tick();

            let start = zone.start as usize;
            let end = zone.end as usize;
            let lstart = zone.loop_start as usize;
            let lend = zone.loop_end as usize;
            let looping = zone.sample_mode == 1 || (zone.sample_mode == 3 && !v.releasing);

            let mut sig = bank
                .samples
                .read_cubic(v.pos, start, end, lstart, lend, looping);

            // Dynamic pitch ratio including audio-rate LFO / ModEnv pitch mods.
            let mut dyn_cents = mod_lfo * v.mod_lfo_to_pitch
                + vib_lfo * v.vib_lfo_to_pitch
                + mod_env * v.mod_env_to_pitch;
            if id == 25 && k[1] > 0.001 {
                v.drift_phase += 1.9 / sr;
                if v.drift_phase >= 1.0 {
                    v.drift_phase -= 1.0;
                }
                dyn_cents += (v.drift_phase * std::f32::consts::TAU).sin() * k[1] * 55.0;
            }
            let step = if dyn_cents.abs() > 0.01 {
                (v.ratio * 2.0_f64.powf(f64::from(dyn_cents) / 1200.0)).clamp(1e-4, 64.0)
            } else {
                v.ratio
            };

            // Device-specific companion sample taps (all loop-aware, alloc-free).
            let mut extra_l = 0.0_f32;
            let mut extra_r = 0.0_f32;
            let end_f = end as f64;
            let start_f = start as f64;
            match id {
                81 => {
                    // #081 Rank sampler: Upper (+1 octave) and Body (-1 octave) rank layers.
                    if k[1] > 0.001 && (looping || v.upper_pos < end_f) {
                        let up =
                            bank.samples
                                .read_cubic(v.upper_pos, start, end, lstart, lend, looping);
                        sig += up * (0.55 * k[1]);
                    }
                    if k[2] > 0.001 && (looping || v.body_pos < end_f) {
                        let lo = bank
                            .samples
                            .read_cubic(v.body_pos, start, end, lstart, lend, looping);
                        sig += lo * (0.65 * k[2]);
                    }
                    v.upper_pos = advance_pos(v.upper_pos + step * 2.0, lstart, lend, looping);
                    v.body_pos = advance_pos(v.body_pos + step * 0.5, lstart, lend, looping);
                }
                8 => {
                    // #008 Splice deck: Reverse playback blend.
                    if k[3] > 0.001 && (looping || v.rev_pos >= start_f) {
                        let rev = bank
                            .samples
                            .read_cubic(v.rev_pos, start, end, lstart, lend, looping);
                        sig = sig * (1.0 - k[3]) + rev * k[3];
                    } else if k[3] > 0.001 {
                        sig *= 1.0 - k[3];
                    }
                    v.rev_pos = if looping {
                        retreat_pos(v.rev_pos - step, start, end, lstart, lend, true)
                    } else {
                        v.rev_pos - step
                    };
                }
                24 => {
                    // #024 Layer bank: Stereo detuned unison Stack tap.
                    if k[2] > 0.001 && (looping || v.stack_pos < end_f) {
                        let st =
                            bank.samples
                                .read_cubic(v.stack_pos, start, end, lstart, lend, looping);
                        let amt = 0.55 * k[2];
                        extra_l = st * amt * v.pan_r;
                        extra_r = st * amt * v.pan_l;
                    }
                    v.stack_pos = advance_pos(v.stack_pos + step * 1.007, lstart, lend, looping);
                }
                _ => {}
            }

            // Advance primary sample cursor.
            v.pos += step;
            if looping && lend > lstart {
                let le = lend as f64;
                let llen = (lend - lstart) as f64;
                if v.pos >= le {
                    v.pos = lstart as f64 + (v.pos - lstart as f64).rem_euclid(llen);
                }
            } else if v.pos >= end as f64 {
                v.active = false;
                continue;
            }

            // Modulated 2-pole ZDF SVF lowpass filter.
            if v.mod_lfo_to_fc.abs() > 0.5 || v.mod_env_to_fc.abs() > 0.5 {
                let dyn_fc = mod_lfo * v.mod_lfo_to_fc + mod_env * v.mod_env_to_fc;
                let fc = (v.base_fc_cents + dyn_fc).clamp(1500.0, 13_500.0);
                v.filter.set_params(sr, fc, v.base_q_cb);
            }
            let filtered = v.filter.tick(sig);

            let total_atten =
                (v.base_atten_cb + env_atten_cb - mod_lfo * v.mod_lfo_to_vol).clamp(-60.0, 1440.0);
            let gain = att_lin * cb_to_gain(total_atten) * 0.5;

            let vl = filtered * gain * v.pan_l + extra_l * gain;
            let vr = filtered * gain * v.pan_r + extra_r * gain;
            dry_l += vl;
            dry_r += vr;

            if v.chorus_send > 0.0005 {
                chor_l += vl * v.chorus_send;
                chor_r += vr * v.chorus_send;
            }
            if v.reverb_send > 0.0005 {
                rev_l += vl * v.reverb_send;
                rev_r += vr * v.reverb_send;
            }
        }

        let chor_out = self.chorus.tick([chor_l, chor_r]);
        let rev_damp = if self.id == 81 {
            0.2 + 0.6 * k[3]
        } else {
            0.35
        };
        let rev_out = self.reverb.tick([rev_l, rev_r], rev_damp);

        let mut out_l = dry_l + chor_out[0] * 0.45 + rev_out[0] * 0.55;
        let mut out_r = dry_r + chor_out[1] * 0.45 + rev_out[1] * 0.55;

        if self.id == 81 {
            out_l = self.master_damp_l.tick(out_l);
            out_r = self.master_damp_r.tick(out_r);
        }

        [sanitize_sample(out_l), sanitize_sample(out_r)]
    }

    /// Silence all voices, clear send buses and restore deterministic channel
    /// state without reallocating memory.
    pub fn reset(&mut self) {
        for v in &mut self.voices {
            *v = Voice::default();
        }
        let default_preset = self.bank.default_preset;
        let perc_preset = self.bank.percussion_preset.unwrap_or(default_preset);
        for (ch, c) in self.channels.iter_mut().enumerate() {
            *c = ChannelState::new(if ch == 9 { perc_preset } else { default_preset });
        }
        self.voice_counter = 0;
        self.note_batch = 0;
        self.rng_state = Self::initial_seed(self.id);
        self.smooth_knobs = self.knobs;
        self.chorus.reset();
        self.reverb.reset();
        self.master_damp_l.reset();
        self.master_damp_r.reset();
        self.last_damp_knob = -1.0;
        self.update_master_damp(self.knobs[3]);
    }

    pub fn select_program(&mut self, n: usize) {
        if n < self.bank.presets.len() {
            for c in &mut self.channels {
                c.preset_index = n
            }
        }
    }
    fn mark_channel_dirty(&mut self, ch: usize) {
        for v in &mut self.voices {
            if v.active && usize::from(v.channel) == ch {
                v.ctrl_countdown = 0;
            }
        }
    }

    fn envelope_time_scales(&self, k: [f32; 4]) -> (f32, f32) {
        match self.id {
            8 => {
                // Gate knob scales decay and release tightness.
                let s = 0.15 + 1.85 * k[2];
                (s, s)
            }
            24 | 47 | 83 => {
                // Decay knob scales decay and release.
                let s = 0.15 + 2.35 * k[3];
                (s, s)
            }
            25 => {
                // Release knob scales release time.
                (1.0, 0.2 + 2.8 * k[3])
            }
            138 => {
                // Choke knob: higher choke shortens decay/release tail.
                let s = 1.8 - 1.65 * k[2];
                (s.max(0.1), s.max(0.1))
            }
            _ => (1.0, 1.0),
        }
    }

    fn effective_preset_index(&self, ch: usize) -> usize {
        let base = self.channels[ch].preset_index;
        let n = self.bank.presets.len();
        if n <= 1 {
            return 0;
        }
        if self.id == 138 {
            let offset = (self.knobs[0] * (n - 1) as f32).round() as usize;
            (base + offset) % n
        } else {
            base.min(n - 1)
        }
    }

    fn apply_velocity_knob(&self, vel: u8) -> u8 {
        let knob = match self.id {
            24 | 47 | 83 => Some(self.knobs[0]),
            138 => Some(self.knobs[3]),
            _ => None,
        };
        if let Some(kv) = knob {
            // Scale smoothly around unity (0.5 -> 1.0x) while preserving MIDI
            // note velocity order and staying within 1..=127.
            let scale = 0.35 + 1.3 * kv;
            (f32::from(vel) * scale).round().clamp(1.0, 127.0) as u8
        } else {
            vel.max(1)
        }
    }

    fn start_offset_fraction(&mut self) -> f64 {
        match self.id {
            8 => f64::from(self.knobs[0]) * 0.48,
            47 => f64::from(self.knobs[1]) * 0.45,
            83 => f64::from(self.next_rand_unit() * self.knobs[2] * 0.04),
            138 if self.bank.presets.len() <= 1 => f64::from(self.knobs[0]) * 0.35,
            _ => 0.0,
        }
    }

    fn note_on(&mut self, ch: usize, key: u8, raw_vel: u8) {
        let preset_idx = self.effective_preset_index(ch);
        let preset = &self.bank.presets[preset_idx];
        let z_start = preset.zone_start as usize;
        let z_end = z_start + preset.zone_len as usize;
        let vel = self.apply_velocity_knob(raw_vel);

        self.note_batch = self.note_batch.wrapping_add(1);
        let batch = self.note_batch;

        // #138 Choke > 0.85 chokes prior sounding notes on the same pad/key.
        if self.id == 138 && self.knobs[2] > 0.85 {
            for v in &mut self.voices {
                if v.active && usize::from(v.channel) == ch && v.note_key == key {
                    v.vol_env.choke(self.sample_rate);
                    v.mod_env.note_off();
                    v.releasing = true;
                }
            }
        }

        for z_idx in z_start..z_end {
            let zone = self.bank.zones[z_idx];
            if key < zone.key_lo || key > zone.key_hi || vel < zone.vel_lo || vel > zone.vel_hi {
                continue;
            }

            // SF2.01 §8.1.2 gen 57: exclusiveClass chokes prior voices on the
            // same channel in the same choke group (never siblings in this batch).
            if zone.exclusive_class != 0 {
                for v in &mut self.voices {
                    if v.active
                        && usize::from(v.channel) == ch
                        && v.exclusive_class == zone.exclusive_class
                        && v.note_on_batch != batch
                    {
                        v.vol_env.choke(self.sample_rate);
                        v.mod_env.note_off();
                        v.releasing = true;
                    }
                }
            }

            let slot = self.allocate_voice();
            self.voice_counter = self.voice_counter.wrapping_add(1);
            let age = self.voice_counter;

            let eff_key = if zone.override_key >= 0 {
                zone.override_key as u8
            } else {
                key
            };
            let eff_vel = if zone.override_vel >= 0 {
                zone.override_vel as u8
            } else {
                vel
            };

            let span = zone.end.saturating_sub(zone.start) as f64;
            let start_frac = self.start_offset_fraction();
            let start_pos = (zone.start as f64 + span * start_frac)
                .clamp(zone.start as f64, (zone.end.saturating_sub(1)) as f64);

            let humanize_cents = if self.id == 83 {
                (self.next_rand_unit() - 0.5) * 70.0 * self.knobs[2]
            } else {
                0.0
            };

            let chan = &self.channels[ch];
            let cc73_tc = (f32::from(chan.cc[73]) - 64.0) * 32.0;
            let cc72_tc = (f32::from(chan.cc[72]) - 64.0) * 32.0;
            let key_delta = 60.0 - f32::from(eff_key);

            let extra_attack_s = if self.id == 25 {
                self.knobs[2] * 0.65
            } else {
                0.0
            };
            let vol_delay = timecents_to_secs(f32::from(zone.delay_vol_env));
            let vol_attack =
                timecents_to_secs(f32::from(zone.attack_vol_env) + cc73_tc) + extra_attack_s;
            let vol_hold = timecents_to_secs(
                f32::from(zone.hold_vol_env) + key_delta * f32::from(zone.key_to_vol_hold),
            );
            let vol_decay = timecents_to_secs(
                f32::from(zone.decay_vol_env) + key_delta * f32::from(zone.key_to_vol_decay),
            );
            let vol_release =
                timecents_to_secs(f32::from(zone.release_vol_env) + cc72_tc).max(0.002);

            let mod_delay = timecents_to_secs(f32::from(zone.delay_mod_env));
            let mod_attack = timecents_to_secs(f32::from(zone.attack_mod_env));
            let mod_hold = timecents_to_secs(
                f32::from(zone.hold_mod_env) + key_delta * f32::from(zone.key_to_mod_hold),
            );
            let mod_decay = timecents_to_secs(
                f32::from(zone.decay_mod_env) + key_delta * f32::from(zone.key_to_mod_decay),
            );
            let mod_sustain = 1.0 - (f32::from(zone.sustain_mod_env) / 1000.0).clamp(0.0, 1.0);
            let mod_release = timecents_to_secs(f32::from(zone.release_mod_env)).max(0.002);

            let v = &mut self.voices[slot];
            *v = Voice {
                active: true,
                releasing: false,
                sustained: false,
                sostenuto_held: false,
                channel: ch as u8,
                note_key: key,
                effective_key: eff_key,
                effective_vel: eff_vel,
                poly_pressure: 0,
                exclusive_class: zone.exclusive_class,
                zone_index: z_idx as u32,
                age,
                note_on_batch: batch,
                pos: start_pos,
                upper_pos: start_pos,
                body_pos: start_pos,
                rev_pos: zone.end.saturating_sub(1) as f64,
                stack_pos: start_pos,
                drift_phase: ((age as f32) * 0.17).fract(),
                humanize_cents,
                vol_env: VolEnv::default(),
                mod_env: ModEnv::default(),
                mod_lfo: TriangleLfo::default(),
                vib_lfo: TriangleLfo::default(),
                filter: SvfLowpass::default(),
                ctrl_countdown: 0,
                ..Voice::default()
            };

            v.vol_env.start(
                self.sample_rate,
                vol_delay,
                vol_attack,
                vol_hold,
                vol_decay,
                f32::from(zone.sustain_vol_env),
                vol_release,
            );
            v.mod_env.start(
                self.sample_rate,
                mod_delay,
                mod_attack,
                mod_hold,
                mod_decay,
                mod_sustain,
                mod_release,
            );
            v.mod_lfo.start(
                self.sample_rate,
                timecents_to_secs(f32::from(zone.delay_mod_lfo)),
                abs_cents_to_hz(f32::from(zone.freq_mod_lfo)),
            );
            v.vib_lfo.start(
                self.sample_rate,
                timecents_to_secs(f32::from(zone.delay_vib_lfo)),
                abs_cents_to_hz(f32::from(zone.freq_vib_lfo)),
            );
        }
    }

    fn note_off(&mut self, ch: usize, key: u8) {
        let sustain = self.channels[ch].sustain;
        for v in &mut self.voices {
            if v.active && usize::from(v.channel) == ch && v.note_key == key && !v.releasing {
                if sustain || v.sostenuto_held {
                    v.sustained = true;
                } else {
                    v.releasing = true;
                    v.vol_env.note_off();
                    v.mod_env.note_off();
                }
            }
        }
    }

    fn control_change(&mut self, ch: usize, cc: u8, val: u8) {
        self.channels[ch].cc[usize::from(cc)] = val;
        match cc {
            0 => self.channels[ch].bank_msb = val,
            32 => self.channels[ch].bank_lsb = val,
            6 => self.apply_rpn_data(ch, true),
            38 => self.apply_rpn_data(ch, false),
            64 => {
                let on = val >= 64;
                self.channels[ch].sustain = on;
                if !on {
                    for v in &mut self.voices {
                        if v.active
                            && usize::from(v.channel) == ch
                            && v.sustained
                            && !v.sostenuto_held
                        {
                            v.sustained = false;
                            v.releasing = true;
                            v.vol_env.note_off();
                            v.mod_env.note_off();
                        }
                    }
                }
            }
            66 => {
                let on = val >= 64;
                let was_on = self.channels[ch].sostenuto;
                self.channels[ch].sostenuto = on;
                if on && !was_on {
                    for v in &mut self.voices {
                        if v.active && usize::from(v.channel) == ch && !v.releasing {
                            v.sostenuto_held = true;
                        }
                    }
                } else if !on {
                    let sustain = self.channels[ch].sustain;
                    for v in &mut self.voices {
                        if v.active && usize::from(v.channel) == ch && v.sostenuto_held {
                            v.sostenuto_held = false;
                            if v.sustained && !sustain {
                                v.sustained = false;
                                v.releasing = true;
                                v.vol_env.note_off();
                                v.mod_env.note_off();
                            }
                        }
                    }
                }
            }
            98 | 99 => {
                self.channels[ch].rpn_active = false;
            }
            100 => {
                self.channels[ch].rpn_lsb = val;
                self.channels[ch].rpn_active =
                    !(self.channels[ch].rpn_msb == 127 && self.channels[ch].rpn_lsb == 127);
            }
            101 => {
                self.channels[ch].rpn_msb = val;
                self.channels[ch].rpn_active =
                    !(self.channels[ch].rpn_msb == 127 && self.channels[ch].rpn_lsb == 127);
            }
            120 => {
                // All Sound Off
                for v in &mut self.voices {
                    if v.active && usize::from(v.channel) == ch {
                        v.active = false;
                    }
                }
            }
            121 => {
                // Reset All Controllers
                self.channels[ch].reset_controllers();
                self.mark_channel_dirty(ch);
            }
            123 => {
                // All Notes Off
                for v in &mut self.voices {
                    if v.active && usize::from(v.channel) == ch {
                        v.sustained = false;
                        v.sostenuto_held = false;
                        v.releasing = true;
                        v.vol_env.note_off();
                        v.mod_env.note_off();
                    }
                }
            }
            _ => self.mark_channel_dirty(ch),
        }
    }

    fn apply_rpn_data(&mut self, ch: usize, is_msb: bool) {
        let c = &mut self.channels[ch];
        if !c.rpn_active {
            return;
        }
        match (c.rpn_msb, c.rpn_lsb) {
            (0, 0) => {
                let semi = f32::from(c.cc[6]);
                let cents = f32::from(c.cc[38]) / 100.0;
                c.bend_range_semitones = (semi + cents).clamp(0.0, 24.0);
            }
            (0, 1) => {
                let v14 = ((u16::from(c.cc[6]) << 7) | u16::from(c.cc[38])) as f32;
                c.rpn_fine_tune_cents = ((v14 - 8192.0) / 8192.0) * 100.0;
            }
            (0, 2) if is_msb => {
                c.rpn_coarse_tune_cents = (f32::from(c.cc[6]) - 64.0) * 100.0;
            }
            _ => {}
        }
        self.mark_channel_dirty(ch);
    }

    fn allocate_voice(&self) -> usize {
        if let Some(idx) = self.voices.iter().position(|v| !v.active) {
            return idx;
        }
        // Prefer stealing the oldest releasing voice; otherwise steal the oldest active voice.
        let mut best_rel: Option<(usize, u64)> = None;
        let mut best_any = (0usize, u64::MAX);
        for (i, v) in self.voices.iter().enumerate() {
            if v.releasing && best_rel.is_none_or(|(_, age)| v.age < age) {
                best_rel = Some((i, v.age));
            }
            if v.age < best_any.1 {
                best_any = (i, v.age);
            }
        }
        best_rel.map_or(best_any.0, |(i, _)| i)
    }
}

#[inline]
fn advance_pos(pos: f64, lstart: usize, lend: usize, looping: bool) -> f64 {
    if looping && lend > lstart {
        let le = lend as f64;
        let llen = (lend - lstart) as f64;
        if pos >= le {
            return lstart as f64 + (pos - lstart as f64).rem_euclid(llen);
        }
    }
    pos
}

#[inline]
fn retreat_pos(
    pos: f64,
    start: usize,
    end: usize,
    lstart: usize,
    lend: usize,
    looping: bool,
) -> f64 {
    if looping && lend > lstart {
        let ls = lstart as f64;
        let llen = (lend - lstart) as f64;
        if pos < ls {
            return ls + (pos - ls).rem_euclid(llen);
        }
        pos
    } else {
        let s = start as f64;
        let len = (end.saturating_sub(start)).max(1) as f64;
        if pos < s {
            s + (pos - s).rem_euclid(len)
        } else {
            pos
        }
    }
}

#[inline]
fn sanitize_sample(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    // Gentle soft-clipping above ±0.92 with hard ceiling at ±1.0 for clean chords.
    let ax = x.abs();
    if ax <= 0.92 {
        x
    } else {
        x.signum() * (0.92 + 0.08 * ((ax - 0.92) / 0.08).tanh()).min(1.0)
    }
}

#[inline]
fn mod_source_raw(oper: u16, voice: &Voice, chan: &ChannelState) -> f32 {
    let idx = oper & 0x007f;
    let is_cc = (oper & 0x0080) != 0;
    if is_cc {
        f32::from(chan.cc[usize::from(idx)]) / 127.0
    } else {
        match idx {
            0 => 1.0, // No controller -> unity
            2 => f32::from(voice.effective_vel) / 127.0,
            3 => f32::from(voice.effective_key) / 127.0,
            10 => f32::from(voice.poly_pressure) / 127.0,
            13 => f32::from(chan.pressure) / 127.0,
            14 => chan.pitch_bend,
            16 => (chan.bend_range_semitones / 127.0).clamp(0.0, 1.0),
            _ => 0.0,
        }
    }
}

fn update_voice_control(
    v: &mut Voice,
    zone: &CompiledZone,
    bank: &Bank,
    chan: &ChannelState,
    sr: f32,
    id: usize,
    knobs: [f32; 4],
) {
    let mut mod_pitch = 0.0_f32;
    let mut mod_atten = 0.0_f32;
    let mut mod_pan = 0.0_f32;
    let mut mod_fc = 0.0_f32;
    let mut mod_q = 0.0_f32;
    let mut mod_chorus = 0.0_f32;
    let mut mod_reverb = 0.0_f32;
    let mut mod_mod_lfo_pitch = 0.0_f32;
    let mut mod_vib_lfo_pitch = 0.0_f32;
    let mut mod_mod_env_pitch = 0.0_f32;
    let mut mod_mod_lfo_fc = 0.0_f32;
    let mut mod_mod_env_fc = 0.0_f32;
    let mut mod_mod_lfo_vol = 0.0_f32;

    let m0 = zone.mod_start as usize;
    let m1 = m0 + usize::from(zone.mod_len);
    for m in &bank.modulators[m0..m1] {
        let primary = if (m.src_oper & 0x00ff) == 0 {
            1.0
        } else {
            map_mod_curve(m.src_oper, mod_source_raw(m.src_oper, v, chan))
        };
        let secondary = if (m.amt_src_oper & 0x00ff) == 0 {
            1.0
        } else {
            map_mod_curve(m.amt_src_oper, mod_source_raw(m.amt_src_oper, v, chan))
        };
        let mut val = primary * secondary * f32::from(m.amount);
        if m.trans_oper == 2 {
            val = val.abs();
        }
        match m.dest_oper {
            GEN_FINE_TUNE => mod_pitch += val,
            GEN_COARSE_TUNE => mod_pitch += val * 100.0,
            GEN_INITIAL_ATTENUATION => mod_atten += val,
            GEN_PAN => mod_pan += val,
            GEN_INITIAL_FILTER_FC => mod_fc += val,
            GEN_INITIAL_FILTER_Q => mod_q += val,
            GEN_CHORUS_EFFECTS_SEND => mod_chorus += val,
            GEN_REVERB_EFFECTS_SEND => mod_reverb += val,
            GEN_MOD_LFO_TO_PITCH => mod_mod_lfo_pitch += val,
            GEN_VIB_LFO_TO_PITCH => mod_vib_lfo_pitch += val,
            GEN_MOD_ENV_TO_PITCH => mod_mod_env_pitch += val,
            GEN_MOD_LFO_TO_FILTER_FC => mod_mod_lfo_fc += val,
            GEN_MOD_ENV_TO_FILTER_FC => mod_mod_env_fc += val,
            GEN_MOD_LFO_TO_VOLUME => mod_mod_lfo_vol += val,
            _ => {}
        }
    }

    // Standard MIDI Tone controllers CC 74 (Brightness) and CC 71 (Resonance).
    let cc74_fc = (f32::from(chan.cc[74]) - 64.0) * 75.0;
    let cc71_q = (f32::from(chan.cc[71]) - 64.0) * 3.0;

    // Device-specific Tune/Pitch macro (±12 semitones centered at 0.5).
    let tune_knob = match id {
        8 | 24 | 83 | 138 => knobs[1],
        25 | 81 => knobs[0],
        47 => knobs[2],
        _ => 0.5,
    };
    let knob_tune_cents = (tune_knob - 0.5) * 2400.0;

    let key_cents =
        (f32::from(v.effective_key) - f32::from(zone.root_key)) * f32::from(zone.scale_tuning);
    let total_cents = key_cents
        + f32::from(zone.coarse_tune) * 100.0
        + f32::from(zone.fine_tune)
        + f32::from(zone.pitch_correction)
        + mod_pitch
        + chan.rpn_fine_tune_cents
        + chan.rpn_coarse_tune_cents
        + knob_tune_cents
        + v.humanize_cents;

    v.ratio = ((f64::from(zone.sample_rate) / f64::from(sr))
        * 2.0_f64.powf(f64::from(total_cents) / 1200.0))
    .clamp(1e-4, 64.0);

    v.base_atten_cb = (f32::from(zone.initial_attenuation) + mod_atten).clamp(0.0, 1440.0);

    let pan = (f32::from(zone.pan) + mod_pan).clamp(-500.0, 500.0);
    let p_norm = (pan + 500.0) * 0.001;
    let angle = p_norm * FRAC_PI_2;
    v.pan_l = angle.cos();
    v.pan_r = angle.sin();

    let extra_chorus = if id == 24 { knobs[2] * 300.0 } else { 0.0 };
    let extra_reverb = if id == 81 { knobs[2] * 280.0 } else { 0.0 };
    v.chorus_send =
        ((f32::from(zone.chorus_send) + mod_chorus + extra_chorus) / 1000.0).clamp(0.0, 1.0);
    v.reverb_send =
        ((f32::from(zone.reverb_send) + mod_reverb + extra_reverb) / 1000.0).clamp(0.0, 1.0);

    let damp_fc_offset = if id == 81 { -knobs[3] * 2400.0 } else { 0.0 };
    v.base_fc_cents = (f32::from(zone.initial_filter_fc) + mod_fc + cc74_fc + damp_fc_offset)
        .clamp(1500.0, 13_500.0);
    v.base_q_cb = (f32::from(zone.initial_filter_q) + mod_q + cc71_q).clamp(0.0, 960.0);
    v.filter.set_params(sr, v.base_fc_cents, v.base_q_cb);

    v.mod_lfo_to_pitch = f32::from(zone.mod_lfo_to_pitch) + mod_mod_lfo_pitch;
    v.vib_lfo_to_pitch = f32::from(zone.vib_lfo_to_pitch) + mod_vib_lfo_pitch;
    v.mod_env_to_pitch = f32::from(zone.mod_env_to_pitch) + mod_mod_env_pitch;
    v.mod_lfo_to_fc = f32::from(zone.mod_lfo_to_filter_fc) + mod_mod_lfo_fc;
    v.mod_env_to_fc = f32::from(zone.mod_env_to_filter_fc) + mod_mod_env_fc;
    v.mod_lfo_to_vol = f32::from(zone.mod_lfo_to_volume) + mod_mod_lfo_vol;
}

// ============================================================================
// Synthetic Multi-Preset SF2 Builder & Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    struct TestSample {
        name: &'static str,
        pcm: Vec<i16>,
        sm24: Option<Vec<u8>>,
        loop_start: u32,
        loop_end: u32,
        rate: u32,
        pitch: u8,
        corr: i8,
        link: u16,
        kind: u16,
    }

    struct TestBag {
        gens: Vec<(u16, [u8; 2])>,
        mods: Vec<Modulator>,
    }

    struct TestInst {
        name: &'static str,
        bags: Vec<TestBag>,
    }

    struct TestPreset {
        name: &'static str,
        bank: u16,
        program: u16,
        bags: Vec<TestBag>,
    }

    fn gen_i16(op: u16, v: i16) -> (u16, [u8; 2]) {
        (op, v.to_le_bytes())
    }
    fn gen_u16(op: u16, v: u16) -> (u16, [u8; 2]) {
        (op, v.to_le_bytes())
    }
    fn gen_rng(op: u16, lo: u8, hi: u8) -> (u16, [u8; 2]) {
        (op, [lo, hi])
    }

    fn pad_name(s: &str) -> [u8; 20] {
        let mut out = [0u8; 20];
        let bytes = s.as_bytes();
        let n = bytes.len().min(20);
        out[..n].copy_from_slice(&bytes[..n]);
        out
    }

    fn chunk(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len() + 1);
        out.extend_from_slice(tag);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    fn list_chunk(list_type: &[u8; 4], children: &[Vec<u8>]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(list_type);
        for c in children {
            body.extend_from_slice(c);
        }
        chunk(b"LIST", &body)
    }

    fn build_sf2(
        title: &str,
        ver_minor: u16,
        samples: &[TestSample],
        insts: &[TestInst],
        presets: &[TestPreset],
    ) -> Vec<u8> {
        // INFO
        let mut ifil = Vec::new();
        ifil.extend_from_slice(&2u16.to_le_bytes());
        ifil.extend_from_slice(&ver_minor.to_le_bytes());
        let mut inam = title.as_bytes().to_vec();
        inam.push(0);
        let mut isng = b"EMU8000\0".to_vec();
        if isng.len() % 2 == 1 {
            isng.push(0);
        }
        let info = list_chunk(
            b"INFO",
            &[
                chunk(b"ifil", &ifil),
                chunk(b"isng", &isng),
                chunk(b"INAM", &inam),
            ],
        );

        // sdta + shdr
        let mut smpl_bytes = Vec::new();
        let mut sm24_bytes = Vec::new();
        let has_sm24 = samples.iter().any(|s| s.sm24.is_some());
        let mut shdr = Vec::new();
        let mut cursor = 0u32;

        for s in samples {
            let start = cursor;
            let len = s.pcm.len() as u32;
            let end = start + len;
            for &v in &s.pcm {
                smpl_bytes.extend_from_slice(&v.to_le_bytes());
            }
            if has_sm24 {
                if let Some(lo) = &s.sm24 {
                    sm24_bytes.extend_from_slice(lo);
                } else {
                    sm24_bytes.resize(sm24_bytes.len() + s.pcm.len(), 0);
                }
            }
            // 46 trailing zero padding samples per SF2 spec §6.1
            for _ in 0..46 {
                smpl_bytes.extend_from_slice(&0i16.to_le_bytes());
                if has_sm24 {
                    sm24_bytes.push(0);
                }
            }
            cursor = end + 46;

            shdr.extend_from_slice(&pad_name(s.name));
            shdr.extend_from_slice(&start.to_le_bytes());
            shdr.extend_from_slice(&end.to_le_bytes());
            shdr.extend_from_slice(&(start + s.loop_start).to_le_bytes());
            shdr.extend_from_slice(&(start + s.loop_end).to_le_bytes());
            shdr.extend_from_slice(&s.rate.to_le_bytes());
            shdr.push(s.pitch);
            shdr.push(s.corr as u8);
            shdr.extend_from_slice(&s.link.to_le_bytes());
            shdr.extend_from_slice(&s.kind.to_le_bytes());
        }
        // Terminal EOS
        shdr.extend_from_slice(&pad_name("EOS"));
        shdr.resize(shdr.len() + 26, 0);

        let mut sdta_children = vec![chunk(b"smpl", &smpl_bytes)];
        if has_sm24 {
            sdta_children.push(chunk(b"sm24", &sm24_bytes));
        }
        let sdta = list_chunk(b"sdta", &sdta_children);

        // pdta: inst/ibag/imod/igen
        let mut inst_b = Vec::new();
        let mut ibag_b = Vec::new();
        let mut imod_b = Vec::new();
        let mut igen_b = Vec::new();
        let mut ibag_ndx = 0u16;
        let mut igen_ndx = 0u16;
        let mut imod_ndx = 0u16;

        for inst in insts {
            inst_b.extend_from_slice(&pad_name(inst.name));
            inst_b.extend_from_slice(&ibag_ndx.to_le_bytes());
            for bag in &inst.bags {
                ibag_b.extend_from_slice(&igen_ndx.to_le_bytes());
                ibag_b.extend_from_slice(&imod_ndx.to_le_bytes());
                for &(op, amt) in &bag.gens {
                    igen_b.extend_from_slice(&op.to_le_bytes());
                    igen_b.extend_from_slice(&amt);
                    igen_ndx += 1;
                }
                for m in &bag.mods {
                    imod_b.extend_from_slice(&m.src_oper.to_le_bytes());
                    imod_b.extend_from_slice(&m.dest_oper.to_le_bytes());
                    imod_b.extend_from_slice(&m.amount.to_le_bytes());
                    imod_b.extend_from_slice(&m.amt_src_oper.to_le_bytes());
                    imod_b.extend_from_slice(&m.trans_oper.to_le_bytes());
                    imod_ndx += 1;
                }
                ibag_ndx += 1;
            }
        }
        // EOI + terminals
        inst_b.extend_from_slice(&pad_name("EOI"));
        inst_b.extend_from_slice(&ibag_ndx.to_le_bytes());
        ibag_b.extend_from_slice(&igen_ndx.to_le_bytes());
        ibag_b.extend_from_slice(&imod_ndx.to_le_bytes());
        igen_b.extend_from_slice(&[0u8; 4]);
        imod_b.extend_from_slice(&[0u8; 10]);

        // pdta: phdr/pbag/pmod/pgen
        let mut phdr_b = Vec::new();
        let mut pbag_b = Vec::new();
        let mut pmod_b = Vec::new();
        let mut pgen_b = Vec::new();
        let mut pbag_ndx = 0u16;
        let mut pgen_ndx = 0u16;
        let mut pmod_ndx = 0u16;

        for p in presets {
            phdr_b.extend_from_slice(&pad_name(p.name));
            phdr_b.extend_from_slice(&p.program.to_le_bytes());
            phdr_b.extend_from_slice(&p.bank.to_le_bytes());
            phdr_b.extend_from_slice(&pbag_ndx.to_le_bytes());
            phdr_b.extend_from_slice(&[0u8; 12]);
            for bag in &p.bags {
                pbag_b.extend_from_slice(&pgen_ndx.to_le_bytes());
                pbag_b.extend_from_slice(&pmod_ndx.to_le_bytes());
                for &(op, amt) in &bag.gens {
                    pgen_b.extend_from_slice(&op.to_le_bytes());
                    pgen_b.extend_from_slice(&amt);
                    pgen_ndx += 1;
                }
                for m in &bag.mods {
                    pmod_b.extend_from_slice(&m.src_oper.to_le_bytes());
                    pmod_b.extend_from_slice(&m.dest_oper.to_le_bytes());
                    pmod_b.extend_from_slice(&m.amount.to_le_bytes());
                    pmod_b.extend_from_slice(&m.amt_src_oper.to_le_bytes());
                    pmod_b.extend_from_slice(&m.trans_oper.to_le_bytes());
                    pmod_ndx += 1;
                }
                pbag_ndx += 1;
            }
        }
        // EOP + terminals
        phdr_b.extend_from_slice(&pad_name("EOP"));
        phdr_b.extend_from_slice(&0u16.to_le_bytes());
        phdr_b.extend_from_slice(&0u16.to_le_bytes());
        phdr_b.extend_from_slice(&pbag_ndx.to_le_bytes());
        phdr_b.extend_from_slice(&[0u8; 12]);
        pbag_b.extend_from_slice(&pgen_ndx.to_le_bytes());
        pbag_b.extend_from_slice(&pmod_ndx.to_le_bytes());
        pgen_b.extend_from_slice(&[0u8; 4]);
        pmod_b.extend_from_slice(&[0u8; 10]);

        let pdta = list_chunk(
            b"pdta",
            &[
                chunk(b"phdr", &phdr_b),
                chunk(b"pbag", &pbag_b),
                chunk(b"pmod", &pmod_b),
                chunk(b"pgen", &pgen_b),
                chunk(b"inst", &inst_b),
                chunk(b"ibag", &ibag_b),
                chunk(b"imod", &imod_b),
                chunk(b"igen", &igen_b),
                chunk(b"shdr", &shdr),
            ],
        );

        let mut riff_body = Vec::new();
        riff_body.extend_from_slice(b"sfbk");
        riff_body.extend_from_slice(&info);
        riff_body.extend_from_slice(&sdta);
        riff_body.extend_from_slice(&pdta);
        chunk(b"RIFF", &riff_body)
    }

    fn synth_wave(len: usize, rate: f32, freq: f32, harmonics: &[f32], phase_off: f32) -> Vec<i16> {
        (0..len)
            .map(|i| {
                let t = i as f32 / rate;
                let mut v = 0.0_f32;
                for (h, &amp) in harmonics.iter().enumerate() {
                    v += amp * (TAU * freq * (h + 1) as f32 * t + phase_off).sin();
                }
                (v.clamp(-0.98, 0.98) * 30_000.0) as i16
            })
            .collect()
    }

    /// Synthetic multi-preset SoundFont 2.04 bank covering:
    /// - Preset (0, 0) "Rank Stereo": linked L/R stereo looped samples, velocity layers,
    ///   global instrument zone, resonant filter, mod envelope, vibrato LFO, chorus/reverb sends.
    /// - Preset (0, 1) "Layered Split": two instruments layered/split by key & velocity,
    ///   loop-until-release (mode 3), preset-level additive detune & pan.
    /// - Preset (1, 0) "Choke Kit": exclusiveClass choke group (hi-hat open vs closed),
    ///   one-shot (mode 0), custom CC16 -> filter cutoff modulator.
    fn synthetic_bank() -> Vec<u8> {
        let rate = 48_000u32;
        let len = 4800usize; // 100 ms
        // Sample 0: Left stereo rich tone (C4 = 261.6256 Hz)
        let s_left = synth_wave(len, rate as f32, 261.6256, &[0.55, 0.25, 0.12, 0.06], 0.0);
        // Sample 1: Right stereo rich tone (distinct harmonic balance & phase)
        let s_right = synth_wave(len, rate as f32, 261.6256, &[0.42, 0.34, 0.16, 0.08], 1.1);
        // Sample 2: Bright velocity layer (higher harmonics)
        let s_bright = synth_wave(
            len,
            rate as f32,
            261.6256,
            &[0.35, 0.28, 0.20, 0.14, 0.10, 0.06],
            0.4,
        );
        // Sample 3: High-register tone (C5 = 523.2511 Hz) with 24-bit sm24 tail
        let s_high = synth_wave(len, rate as f32, 523.2511, &[0.60, 0.22, 0.10], 0.2);
        let s_high_24: Vec<u8> = (0..len).map(|i| ((i * 37) & 0xff) as u8).collect();
        // Sample 4: Percussive noise burst for choke kit
        let mut seed = 12345u32;
        let s_perc: Vec<i16> = (0..len)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let n = ((seed >> 16) as i16) as f32 / 32768.0;
                let env = (-6.0 * i as f32 / len as f32).exp();
                (n * env * 28_000.0) as i16
            })
            .collect();

        let samples = vec![
            TestSample {
                name: "RankL",
                pcm: s_left,
                sm24: None,
                loop_start: 480,
                loop_end: 4320,
                rate,
                pitch: 60,
                corr: 0,
                link: 1,
                kind: 4, // leftSample
            },
            TestSample {
                name: "RankR",
                pcm: s_right,
                sm24: None,
                loop_start: 480,
                loop_end: 4320,
                rate,
                pitch: 60,
                corr: 0,
                link: 0,
                kind: 2, // rightSample
            },
            TestSample {
                name: "BrightMono",
                pcm: s_bright,
                sm24: None,
                loop_start: 480,
                loop_end: 4320,
                rate,
                pitch: 60,
                corr: 0,
                link: 0,
                kind: 1, // monoSample
            },
            TestSample {
                name: "High24",
                pcm: s_high,
                sm24: Some(s_high_24),
                loop_start: 240,
                loop_end: 2400,
                rate,
                pitch: 72,
                corr: 5,
                link: 0,
                kind: 1,
            },
            TestSample {
                name: "PercHat",
                pcm: s_perc,
                sm24: None,
                loop_start: 0,
                loop_end: 0,
                rate,
                pitch: 60,
                corr: 0,
                link: 0,
                kind: 1,
            },
        ];

        let insts = vec![
            // Instrument 0: Stereo rank with global envelope/filter + velocity split
            TestInst {
                name: "StereoRank",
                bags: vec![
                    // Global zone (no sampleID)
                    TestBag {
                        gens: vec![
                            gen_i16(GEN_ATTACK_VOL_ENV, -7000),
                            gen_i16(GEN_DECAY_VOL_ENV, -1200),
                            gen_i16(GEN_SUSTAIN_VOL_ENV, 120),
                            gen_i16(GEN_RELEASE_VOL_ENV, -2400),
                            gen_i16(GEN_INITIAL_FILTER_FC, 11_200),
                            gen_i16(GEN_INITIAL_FILTER_Q, 35),
                            gen_i16(GEN_MOD_ENV_TO_FILTER_FC, 1200),
                            gen_i16(GEN_DECAY_MOD_ENV, -1800),
                            gen_i16(GEN_SUSTAIN_MOD_ENV, 600),
                            gen_i16(GEN_CHORUS_EFFECTS_SEND, 120),
                            gen_i16(GEN_REVERB_EFFECTS_SEND, 150),
                        ],
                        mods: vec![],
                    },
                    // Left channel zone (vel 1..=127)
                    TestBag {
                        gens: vec![
                            gen_rng(GEN_KEY_RANGE, 0, 127),
                            gen_rng(GEN_VEL_RANGE, 1, 127),
                            gen_i16(GEN_PAN, -500),
                            gen_i16(GEN_SAMPLE_MODES, 1),
                            gen_u16(GEN_SAMPLE_ID, 0),
                        ],
                        mods: vec![],
                    },
                    // Right channel zone (vel 1..=127)
                    TestBag {
                        gens: vec![
                            gen_rng(GEN_KEY_RANGE, 0, 127),
                            gen_rng(GEN_VEL_RANGE, 1, 127),
                            gen_i16(GEN_PAN, 500),
                            gen_i16(GEN_SAMPLE_MODES, 1),
                            gen_u16(GEN_SAMPLE_ID, 1),
                        ],
                        mods: vec![],
                    },
                    // High-velocity bright layer (vel 96..=127)
                    TestBag {
                        gens: vec![
                            gen_rng(GEN_KEY_RANGE, 0, 127),
                            gen_rng(GEN_VEL_RANGE, 96, 127),
                            gen_i16(GEN_INITIAL_ATTENUATION, 60),
                            gen_i16(GEN_SAMPLE_MODES, 1),
                            gen_u16(GEN_SAMPLE_ID, 2),
                        ],
                        mods: vec![],
                    },
                ],
            },
            // Instrument 1: High register with loop-until-release (mode 3)
            TestInst {
                name: "HighTail",
                bags: vec![TestBag {
                    gens: vec![
                        gen_rng(GEN_KEY_RANGE, 60, 127),
                        gen_i16(GEN_SAMPLE_MODES, 3),
                        gen_i16(GEN_RELEASE_VOL_ENV, 0), // 1.0 s release so remainder plays
                        gen_u16(GEN_SAMPLE_ID, 3),
                    ],
                    mods: vec![],
                }],
            },
            // Instrument 2: Choke percussion kit with custom CC16 -> Filter Cutoff modulator
            TestInst {
                name: "ChokeKit",
                bags: vec![
                    // Key 42 = Closed hat (exclusiveClass 1, short release)
                    TestBag {
                        gens: vec![
                            gen_rng(GEN_KEY_RANGE, 42, 42),
                            gen_i16(GEN_SCALE_TUNING, 0),
                            gen_i16(GEN_EXCLUSIVE_CLASS, 1),
                            gen_i16(GEN_DECAY_VOL_ENV, -3600),
                            gen_i16(GEN_SUSTAIN_VOL_ENV, 960),
                            gen_i16(GEN_SAMPLE_MODES, 0),
                            gen_u16(GEN_SAMPLE_ID, 4),
                        ],
                        mods: vec![],
                    },
                    // Key 46 = Open hat (exclusiveClass 1, long sustained loop)
                    TestBag {
                        gens: vec![
                            gen_rng(GEN_KEY_RANGE, 46, 46),
                            gen_i16(GEN_SCALE_TUNING, 0),
                            gen_i16(GEN_EXCLUSIVE_CLASS, 1),
                            gen_i16(GEN_RELEASE_VOL_ENV, 600),
                            gen_i16(GEN_SAMPLE_MODES, 1),
                            gen_u16(GEN_SAMPLE_ID, 2),
                        ],
                        mods: vec![Modulator {
                            src_oper: 0x0090, // CC 16 unipolar linear
                            dest_oper: GEN_INITIAL_FILTER_FC,
                            amount: -4800,
                            amt_src_oper: 0x0000,
                            trans_oper: 0,
                        }],
                    },
                ],
            },
        ];

        let presets = vec![
            TestPreset {
                name: "Rank Stereo",
                bank: 0,
                program: 0,
                bags: vec![TestBag {
                    gens: vec![gen_u16(GEN_INSTRUMENT, 0)],
                    mods: vec![],
                }],
            },
            TestPreset {
                name: "Layered Split",
                bank: 0,
                program: 1,
                bags: vec![
                    // Global preset zone adding gentle detune & filter brightness
                    TestBag {
                        gens: vec![gen_i16(GEN_FINE_TUNE, 7)],
                        mods: vec![],
                    },
                    TestBag {
                        gens: vec![gen_rng(GEN_KEY_RANGE, 0, 71), gen_u16(GEN_INSTRUMENT, 0)],
                        mods: vec![],
                    },
                    TestBag {
                        gens: vec![
                            gen_rng(GEN_KEY_RANGE, 60, 127),
                            gen_i16(GEN_PAN, 250),
                            gen_u16(GEN_INSTRUMENT, 1),
                        ],
                        mods: vec![],
                    },
                ],
            },
            TestPreset {
                name: "Choke Kit",
                bank: 1,
                program: 0,
                bags: vec![TestBag {
                    gens: vec![gen_u16(GEN_INSTRUMENT, 2)],
                    mods: vec![],
                }],
            },
        ];

        build_sf2("Atlas Test SF2", 4, &samples, &insts, &presets)
    }

    fn rms(frames: &[[f32; 2]]) -> [f32; 2] {
        let n = frames.len().max(1) as f32;
        let mut s = [0.0_f32; 2];
        for f in frames {
            s[0] += f[0] * f[0];
            s[1] += f[1] * f[1];
        }
        [(s[0] / n).sqrt(), (s[1] / n).sqrt()]
    }

    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}

    #[test]
    fn trait_bounds_and_id_routing() {
        assert_send_sync::<File>();
        assert_send::<Player>();
        let bytes = synthetic_bank();
        for id in [8, 24, 25, 47, 81, 83, 138] {
            let f = File::decode(id, &bytes).expect("supported sampler ID");
            assert_eq!(f.title(), "Atlas Test SF2");
            assert_eq!(f.encode(), bytes);
            let _ = f.prepare(id, 48_000.0).expect("valid host rate");
        }
        for bad_id in [0, 1, 4, 80, 88, 96, 110, 150, 999] {
            assert!(File::decode(bad_id, &bytes).is_err(), "reject id {bad_id}");
        }
    }

    #[test]
    fn open_encode_decode_roundtrip_without_path_dependency() {
        let bytes = synthetic_bank();
        let tmp = std::env::temp_dir().join(format!("atlas_sf2_test_{}.sf2", std::process::id()));
        std::fs::write(&tmp, &bytes).unwrap();
        let loaded = File::open(81, &tmp).expect("open valid sf2");
        let encoded = loaded.encode();
        std::fs::remove_file(&tmp).unwrap();

        // Restore strictly from bytes after original file is deleted.
        let restored = File::decode(81, &encoded).expect("decode without disk file");
        assert_eq!(restored.title(), "Atlas Test SF2");

        let mut p1 = loaded.prepare(81, 48_000.0).unwrap();
        let mut p2 = restored.prepare(81, 48_000.0).unwrap();
        p1.midi([0x90, 60, 100]);
        p2.midi([0x90, 60, 100]);
        for _ in 0..512 {
            assert_eq!(p1.tick([0.0; 2]), p2.tick([0.0; 2]));
        }
    }

    #[test]
    fn validation_rejects_malformed_inputs_and_bad_rates() {
        let valid = synthetic_bank();
        assert!(File::decode(81, &[]).is_err());
        assert!(File::decode(81, b"RIFF\x04\0\0\0WAVE").is_err());
        // Truncated payload
        assert!(File::decode(81, &valid[..valid.len() - 16]).is_err());
        // Corrupt RIFF size
        let mut bad_size = valid.clone();
        bad_size[4..8].copy_from_slice(&999_999_999u32.to_le_bytes());
        assert!(File::decode(81, &bad_size).is_err());
        // Reject directory path in File::open
        assert!(File::open(81, &std::env::temp_dir()).is_err());

        // Invalid sample rates
        let f = File::decode(81, &valid).unwrap();
        for bad_rate in [0.0, -48_000.0, 7_999.0, 384_001.0, f32::NAN, f32::INFINITY] {
            assert!(f.prepare(81, bad_rate).is_err(), "reject rate {bad_rate}");
        }
        for ok_rate in [8_000.0, 44_100.0, 48_000.0, 96_000.0, 192_000.0, 384_000.0] {
            let mut p = f.prepare(81, ok_rate).unwrap();
            p.midi([0x90, 60, 100]);
            for _ in 0..256 {
                let y = p.tick([0.0; 2]);
                assert!(y[0].is_finite() && y[1].is_finite());
            }
        }
    }

    #[test]
    fn stereo_separation_velocity_dynamics_and_reset_determinism() {
        let f = File::decode(81, &synthetic_bank()).unwrap();
        let mut p = f.prepare(81, 48_000.0).unwrap();

        // Soft note
        p.midi([0x90, 60, 40]);
        let soft: Vec<[f32; 2]> = (0..2400).map(|_| p.tick([0.0; 2])).collect();
        let soft_rms = rms(&soft);
        assert!(soft_rms[0] > 1e-4 && soft_rms[1] > 1e-4);

        // Distinct L/R stereo channels
        let lr_diff: f32 = soft.iter().map(|x| (x[0] - x[1]).abs()).sum();
        assert!(
            lr_diff > 1.0,
            "expected distinct stereo L/R, diff={lr_diff}"
        );

        // Loud note (also triggers high-velocity bright layer!)
        p.reset();
        p.midi([0x90, 60, 120]);
        let loud: Vec<[f32; 2]> = (0..2400).map(|_| p.tick([0.0; 2])).collect();
        let loud_rms = rms(&loud);
        assert!(
            loud_rms[0] > soft_rms[0] * 2.0 && loud_rms[1] > soft_rms[1] * 2.0,
            "velocity dynamics must scale audibly: soft={soft_rms:?}, loud={loud_rms:?}"
        );

        // Deterministic replay after reset()
        p.reset();
        p.midi([0x90, 60, 120]);
        let replay: Vec<[f32; 2]> = (0..2400).map(|_| p.tick([0.0; 2])).collect();
        assert_eq!(loud, replay);
    }

    #[test]
    fn midi_bank_program_sustain_bend_choke_and_custom_modulator() {
        let f = File::decode(81, &synthetic_bank()).unwrap();
        let mut p = f.prepare(81, 48_000.0).unwrap();

        // Sustain pedal holds note after Note-Off until CC 64 < 64
        p.midi([0xb0, 64, 127]);
        p.midi([0x90, 60, 100]);
        for _ in 0..1000 {
            p.tick([0.0; 2]);
        }
        p.midi([0x80, 60, 0]);
        let held: Vec<[f32; 2]> = (0..4000).map(|_| p.tick([0.0; 2])).collect();
        assert!(rms(&held)[0] > 0.02, "sustain pedal must hold note");
        p.midi([0xb0, 64, 0]);
        for _ in 0..24_000 {
            p.tick([0.0; 2]);
        }
        let after: Vec<[f32; 2]> = (0..1000).map(|_| p.tick([0.0; 2])).collect();
        assert!(
            rms(&after)[0] < 0.005,
            "note must release after sustain off"
        );

        // Pitch bend shifts output waveform
        p.reset();
        p.midi([0x90, 60, 100]);
        let unbent: Vec<[f32; 2]> = (0..1024).map(|_| p.tick([0.0; 2])).collect();
        p.reset();
        p.midi([0xe0, 0, 127]); // Max bend up
        p.midi([0x90, 60, 100]);
        let bent: Vec<[f32; 2]> = (0..1024).map(|_| p.tick([0.0; 2])).collect();
        assert_ne!(unbent, bent);

        // Bank Select CC0=1 + Program 0 -> Choke Kit (key 46 open hat choked by key 42)
        p.reset();
        p.midi([0xb0, 0, 1]);
        p.midi([0xb0, 32, 0]);
        p.midi([0xc0, 0, 0]);
        p.midi([0x90, 46, 110]); // Open hat (looping)
        for _ in 0..2000 {
            p.tick([0.0; 2]);
        }
        let open_rms = rms(&(0..1000).map(|_| p.tick([0.0; 2])).collect::<Vec<_>>())[0];
        assert!(open_rms > 0.02);

        // Custom CC16 -> Filter Cutoff modulator darkens open hat
        p.midi([0xb0, 16, 127]);
        let mod_frames: Vec<[f32; 2]> = (0..1000).map(|_| p.tick([0.0; 2])).collect();
        p.midi([0xb0, 16, 0]);
        let unmod_frames: Vec<[f32; 2]> = (0..1000).map(|_| p.tick([0.0; 2])).collect();
        assert_ne!(mod_frames, unmod_frames);

        // Trigger closed hat (key 42, same exclusiveClass 1) -> chokes open hat
        p.midi([0x90, 42, 100]);
        for _ in 0..16_000 {
            p.tick([0.0; 2]);
        }
        let choked_rms = rms(&(0..1000).map(|_| p.tick([0.0; 2])).collect::<Vec<_>>())[0];
        assert!(
            choked_rms < open_rms * 0.1,
            "exclusiveClass must choke open hat: open={open_rms}, choked={choked_rms}"
        );

        // Program 1 (Bank 0) exercises layered split + mode 3 loop-until-release
        p.reset();
        p.midi([0xb0, 0, 0]);
        p.midi([0xc0, 1, 0]);
        p.midi([0x90, 64, 100]);
        let split_frames: Vec<[f32; 2]> = (0..2000).map(|_| p.tick([0.0; 2])).collect();
        assert!(rms(&split_frames)[0] > 0.01 && rms(&split_frames)[1] > 0.01);
        p.midi([0x80, 64, 0]);
        for _ in 0..2000 {
            let y = p.tick([0.0; 2]);
            assert!(y[0].is_finite() && y[1].is_finite());
        }
    }

    #[test]
    fn all_supported_device_knobs_respond_and_stay_finite() {
        let f = File::decode(81, &synthetic_bank()).unwrap();
        for id in [8, 24, 25, 47, 81, 83, 138] {
            let defs = default_knobs(id);
            let render = |knobs: [f32; 4]| -> Vec<[f32; 2]> {
                let mut p = f.prepare(id, 48_000.0).unwrap();
                p.update(knobs, 60, 120.0);
                let mut out = Vec::with_capacity(6000);
                for i in 0..6000 {
                    match i {
                        0 => p.midi([0x90, 60, 100]),
                        2200 => p.midi([0x80, 60, 0]),
                        3200 => p.midi([0x90, 64, 90]),
                        4600 => p.midi([0x80, 64, 0]),
                        _ => {}
                    }
                    let y = p.tick([0.0; 2]);
                    assert!(y[0].is_finite() && y[1].is_finite());
                    out.push(y);
                }
                out
            };

            let base = render(defs);
            assert!(rms(&base)[0] > 1e-3, "id {id} produced silence");
            for k_idx in 0..4 {
                let mut alt = defs;
                alt[k_idx] = if defs[k_idx] < 0.5 { 0.95 } else { 0.05 };
                let perturbed = render(alt);
                assert_ne!(
                    base, perturbed,
                    "device {id} knob {k_idx} must audibly affect output"
                );
            }

            // Extreme / non-finite knob safety
            let mut p = f.prepare(id, 48_000.0).unwrap();
            p.update([f32::NAN, f32::INFINITY, -5.0, 9.0], 255, f32::NAN);
            p.midi([0x90, 60, 127]);
            for _ in 0..512 {
                let y = p.tick([f32::NAN, f32::INFINITY]);
                assert!(y[0].is_finite() && y[1].is_finite());
            }
        }
    }

    #[test]
    fn orphan_stereo_link_auto_pairs_both_channels() {
        // Instrument references only leftSample(0), which links to rightSample(1).
        let rate = 48_000u32;
        let len = 2400usize;
        let samples = vec![
            TestSample {
                name: "OnlyL",
                pcm: synth_wave(len, rate as f32, 261.6256, &[0.7], 0.0),
                sm24: None,
                loop_start: 200,
                loop_end: 2000,
                rate,
                pitch: 60,
                corr: 0,
                link: 1,
                kind: 4,
            },
            TestSample {
                name: "OnlyR",
                pcm: synth_wave(len, rate as f32, 392.0, &[0.7], 0.5),
                sm24: None,
                loop_start: 200,
                loop_end: 2000,
                rate,
                pitch: 60,
                corr: 0,
                link: 0,
                kind: 2,
            },
        ];
        let insts = vec![TestInst {
            name: "SingleZoneStereo",
            bags: vec![TestBag {
                gens: vec![gen_i16(GEN_SAMPLE_MODES, 1), gen_u16(GEN_SAMPLE_ID, 0)],
                mods: vec![],
            }],
        }];
        let presets = vec![TestPreset {
            name: "AutoPair",
            bank: 0,
            program: 0,
            bags: vec![TestBag {
                gens: vec![gen_u16(GEN_INSTRUMENT, 0)],
                mods: vec![],
            }],
        }];
        let bytes = build_sf2("LinkTest", 1, &samples, &insts, &presets);
        let f = File::decode(81, &bytes).unwrap();
        let mut p = f.prepare(81, 48_000.0).unwrap();
        p.midi([0x90, 60, 100]);
        let frames: Vec<[f32; 2]> = (0..1200).map(|_| p.tick([0.0; 2])).collect();
        let r = rms(&frames);
        let diff: f32 = frames.iter().map(|x| (x[0] - x[1]).abs()).sum();
        assert!(r[0] > 0.01 && r[1] > 0.01 && diff > 1.0);
    }

    #[test]
    fn controllers_sostenuto_mod_wheel_pan_volume_and_all_sound_off() {
        let f = File::decode(81, &synthetic_bank()).unwrap();
        let mut p = f.prepare(81, 48_000.0).unwrap();

        // CC 10 Pan hard left vs hard right shifts L/R energy balance.
        p.midi([0xb0, 10, 0]);
        p.midi([0x90, 60, 100]);
        let left_bias = rms(&(0..2000).map(|_| p.tick([0.0; 2])).collect::<Vec<_>>());
        p.reset();
        p.midi([0xb0, 10, 127]);
        p.midi([0x90, 60, 100]);
        let right_bias = rms(&(0..2000).map(|_| p.tick([0.0; 2])).collect::<Vec<_>>());
        assert!(left_bias[0] > left_bias[1] * 2.0);
        assert!(right_bias[1] > right_bias[0] * 2.0);

        // CC 7 Volume & CC 11 Expression attenuate smoothly.
        p.reset();
        p.midi([0x90, 60, 100]);
        let full = rms(&(0..1500).map(|_| p.tick([0.0; 2])).collect::<Vec<_>>())[0];
        p.reset();
        p.midi([0xb0, 7, 64]);
        p.midi([0xb0, 11, 64]);
        p.midi([0x90, 60, 100]);
        let quiet = rms(&(0..1500).map(|_| p.tick([0.0; 2])).collect::<Vec<_>>())[0];
        assert!(quiet < full * 0.2);

        // CC 1 Mod Wheel introduces vibrato modulation.
        p.reset();
        p.midi([0x90, 60, 100]);
        let dry: Vec<[f32; 2]> = (0..4000).map(|_| p.tick([0.0; 2])).collect();
        p.reset();
        p.midi([0xb0, 1, 127]);
        p.midi([0x90, 60, 100]);
        let vib: Vec<[f32; 2]> = (0..4000).map(|_| p.tick([0.0; 2])).collect();
        assert_ne!(dry, vib);

        // Sostenuto (CC 66) holds notes active when pressed, not notes triggered later.
        p.reset();
        p.midi([0x90, 60, 100]);
        for _ in 0..400 {
            p.tick([0.0; 2]);
        }
        p.midi([0xb0, 66, 127]); // Latch C4
        p.midi([0x80, 60, 0]); // Released C4 stays held
        p.midi([0x90, 72, 100]); // C5 pressed after sostenuto
        for _ in 0..400 {
            p.tick([0.0; 2]);
        }
        p.midi([0x80, 72, 0]); // C5 should release normally
        let still_held = rms(&(0..4000).map(|_| p.tick([0.0; 2])).collect::<Vec<_>>())[0];
        assert!(still_held > 0.02);

        // CC 120 All Sound Off kills dry voices immediately; send tail decays cleanly.
        p.midi([0xb0, 120, 0]);
        assert!(p.voices.iter().all(|v| !v.active));
        for _ in 0..96_000 {
            p.tick([0.0; 2]);
        }
        let silent = rms(&(0..512).map(|_| p.tick([0.0; 2])).collect::<Vec<_>>())[0];
        assert!(silent < 1e-4, "expected silent tail, got {silent}");
    }

    #[test]
    fn preset_disallowed_generators_ignored_and_percussion_channel_routing() {
        let rate = 48_000u32;
        let len = 2400usize;
        let samples = vec![
            TestSample {
                name: "ToneA",
                pcm: synth_wave(len, rate as f32, 261.6256, &[0.7], 0.0),
                sm24: None,
                loop_start: 100,
                loop_end: 2000,
                rate,
                pitch: 60,
                corr: 0,
                link: 0,
                kind: 1,
            },
            TestSample {
                name: "DrumB",
                pcm: synth_wave(len, rate as f32, 110.0, &[0.8, 0.3], 0.0),
                sm24: None,
                loop_start: 100,
                loop_end: 2000,
                rate,
                pitch: 60,
                corr: 0,
                link: 0,
                kind: 1,
            },
        ];
        let insts = vec![
            TestInst {
                name: "ToneInst",
                bags: vec![TestBag {
                    gens: vec![gen_i16(GEN_SAMPLE_MODES, 1), gen_u16(GEN_SAMPLE_ID, 0)],
                    mods: vec![],
                }],
            },
            TestInst {
                name: "DrumInst",
                bags: vec![TestBag {
                    gens: vec![gen_i16(GEN_SAMPLE_MODES, 1), gen_u16(GEN_SAMPLE_ID, 1)],
                    mods: vec![],
                }],
            },
        ];
        // Preset (0,0) clean; Preset (0,1) has disallowed overridingRootKey=36 in pgen (must be ignored!);
        // Preset (128,0) GM percussion bank for channel 9.
        let presets = vec![
            TestPreset {
                name: "Clean",
                bank: 0,
                program: 0,
                bags: vec![TestBag {
                    gens: vec![gen_u16(GEN_INSTRUMENT, 0)],
                    mods: vec![],
                }],
            },
            TestPreset {
                name: "DisallowedGen",
                bank: 0,
                program: 1,
                bags: vec![TestBag {
                    gens: vec![
                        gen_i16(GEN_OVERRIDING_ROOT_KEY, 36),
                        gen_u16(GEN_INSTRUMENT, 0),
                    ],
                    mods: vec![],
                }],
            },
            TestPreset {
                name: "GMPerc",
                bank: 128,
                program: 0,
                bags: vec![TestBag {
                    gens: vec![gen_u16(GEN_INSTRUMENT, 1)],
                    mods: vec![],
                }],
            },
        ];
        let bytes = build_sf2("SpecRules", 1, &samples, &insts, &presets);
        let f = File::decode(81, &bytes).unwrap();
        let mut p = f.prepare(81, 48_000.0).unwrap();
        p.update([0.5, 0.0, 0.0, 0.0], 60, 120.0);

        // Compare preset (0,0) and (0,1): must be identical because pgen overridingRootKey is ignored.
        p.midi([0x90, 60, 100]);
        let a: Vec<[f32; 2]> = (0..1024).map(|_| p.tick([0.0; 2])).collect();
        p.reset();
        p.midi([0xc0, 1, 0]);
        p.midi([0x90, 60, 100]);
        let b: Vec<[f32; 2]> = (0..1024).map(|_| p.tick([0.0; 2])).collect();
        assert_eq!(a, b);

        // Channel 9 defaults to bank 128 percussion preset (distinct from channel 0).
        p.reset();
        p.midi([0x99, 60, 100]);
        let perc: Vec<[f32; 2]> = (0..1024).map(|_| p.tick([0.0; 2])).collect();
        assert_ne!(a, perc);
    }
}
