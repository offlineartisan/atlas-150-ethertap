//! Native pure-Rust Yamaha YMF262 (OPL3) `.wopl` bank and `.opli` single-patch importer
//! and polyphonic stereo OPL3 FM synthesizer.
//!
//! Clean-room implementation based on the public WOPL/OPLI binary format specification
//! (versions 1–3) and the public Yamaha YMF262 (OPL3) register map and synthesis equations.
//! Zero external crate dependencies (`std`-only, Rust edition 2024), zero copyleft code,
//! and zero bundled factory banks or audio samples.
//!
//! Real-time playback (`Player::midi`, `Player::update`, `Player::tick`, `Player::reset`) uses
//! fixed-size voice and channel arrays with zero heap allocation, zero locks, zero I/O, zero
//! panics, and sample-rate-independent DSP across 8 kHz to 384 kHz.

use std::{
    f32::consts::{FRAC_PI_2, TAU},
    fs,
    io::Read,
    path::Path,
    sync::Arc,
};

const MAX_PAYLOAD_BYTES: usize = 128 * 1024 * 1024;
const MAX_BANKS_PER_KIND: usize = 512;
const INSTRUMENTS_PER_BANK: usize = 128;
const MAX_VOICES: usize = 24;
const MAX_TITLE_BYTES: usize = 128;

const WOPL_BANK_MAGIC: &[u8; 11] = b"WOPL3-BANK\0";
const WOPL_INST_MAGIC: &[u8; 11] = b"WOPL3-INST\0";
const WOPL_BANK_HEADER_LEN: usize = 19;
const WOPL_INST_HEADER_LEN: usize = 14;
const WOPL_BANK_META_LEN: usize = 34;
const WOPL_ENTRY_V1_LEN: usize = 62;
const WOPL_ENTRY_V3_LEN: usize = 66;
const OPLI_FILE_LEN: usize = WOPL_INST_HEADER_LEN + WOPL_ENTRY_V1_LEN; // 76 bytes

const ENCODE_MAGIC: &[u8; 4] = b"OPLB";
const ENCODE_VERSION: u8 = 1;

/// Official Yamaha YMF262 native sample clock: 14.31818 MHz / 288 ≈ 49,715.90 Hz.
const OPL3_NATIVE_RATE: f32 = 14_318_180.0 / 288.0;
/// YMF262 tremolo LFO rate: f_opl3 / (210 * 64) ≈ 3.699 Hz.
const OPL3_AM_LFO_HZ: f32 = OPL3_NATIVE_RATE / (210.0 * 64.0);
/// YMF262 vibrato LFO rate: f_opl3 / 8192 ≈ 6.069 Hz.
const OPL3_VIB_LFO_HZ: f32 = OPL3_NATIVE_RATE / 8192.0;

/// YMF262 operator frequency multiplier table (register `0x20` bits 3..0).
const MULT_TABLE: [f32; 16] = [
    0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.0, 12.0, 12.0, 15.0, 15.0,
];

/// YMF262 Key Scale Level attenuation table in 0.75 dB steps indexed by F-Number bits [9:6].
const KSL_TABLE_STEPS: [i32; 16] = [
    0, 32, 40, 45, 48, 51, 53, 55, 56, 58, 59, 60, 61, 62, 63, 64,
];

/// YMF262 feedback depth table in full cycles (`FB = 0..=7`: `0, pi/16 .. 4*pi` rad).
const FB_CYCLES_TABLE: [f32; 8] = [
    0.0,
    1.0 / 32.0,
    1.0 / 16.0,
    1.0 / 8.0,
    1.0 / 4.0,
    0.5,
    1.0,
    2.0,
];

/// YMF262 envelope sub-step multipliers for `effective_rate & 3`.
const EG_SUB_MULT: [f32; 4] = [1.0, 1.25, 1.5, 1.75];

/// Device #010 (`ADLplug` / "Brass registers") defaults from `W/authoring/synth.json`.
const DEVICE_10_DEFAULT_KNOBS: [f32; 4] = [0.34, 0.48, 0.26, 0.55];
const DEVICE_10_DEFAULT_KEY: u8 = 59;

/// Instrument bitwise flag constants from the WOPL/OPLI specification.
const FLAG_IS_4OP: u8 = 0x01;
const FLAG_IS_PSEUDO_4OP: u8 = 0x02;
const FLAG_IS_BLANK: u8 = 0x04;
const FLAG_RHYTHM_MASK: u8 = 0x38;
const FLAG_RHYTHM_SHIFT: u8 = 3;
const FLAG_FIXED_NOTE: u8 = 0x40;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Immutable, cheaply cloneable (`Arc`-backed) OPL3 bank or single instrument loaded from
/// `.wopl` / `.opli` or restored from a self-contained encoded payload.
#[derive(Clone)]
pub struct File {
    inner: Arc<BankData>,
    programs: Arc<[(usize, u8)]>,
}

struct BankData {
    title: String,
    source_version: u16,
    is_opli: bool,
    opli_is_percussion: bool,
    deep_tremolo: bool,
    deep_vibrato: bool,
    volume_model: u8,
    melodic_banks: Vec<OplBank>,
    percussion_banks: Vec<OplBank>,
}

struct OplBank {
    name: String,
    lsb: u8,
    msb: u8,
    patches: Vec<InstrumentPatch>,
    names: Vec<String>,
}

/// Compact `Copy` representation of one WOPL/OPLI instrument entry (zero heap data).
///
/// Operator slot order matches the WOPL/OPLI specification:
/// - `ops[0]`: Operator 1 = Carrier 1 (YMF262 4-op Operator 2)
/// - `ops[1]`: Operator 2 = Modulator 1 (YMF262 4-op Operator 1, carries FB1)
/// - `ops[2]`: Operator 3 = Carrier 2 (YMF262 4-op Operator 4)
/// - `ops[3]`: Operator 4 = Modulator 2 (YMF262 4-op Operator 3)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InstrumentPatch {
    note_offset1: i16,
    note_offset2: i16,
    velocity_offset: i8,
    second_voice_detune: i8,
    percussion_key_number: u8,
    inst_flags: u8,
    fb_conn1: u8,
    fb_conn2: u8,
    ops: [OpParams; 4],
    delay_on_ms: u16,
    delay_off_ms: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OpParams {
    avekm: u8,
    ksl_tl: u8,
    atdec: u8,
    susrel: u8,
    waveform: u8,
}

impl OpParams {
    const SILENT: Self = Self {
        avekm: 0x01,
        ksl_tl: 0x3F,
        atdec: 0xF0,
        susrel: 0xFF,
        waveform: 0x00,
    };

    #[inline]
    fn am(self) -> bool {
        (self.avekm & 0x80) != 0
    }

    #[inline]
    fn vib(self) -> bool {
        (self.avekm & 0x40) != 0
    }

    #[inline]
    fn sustaining(self) -> bool {
        (self.avekm & 0x20) != 0
    }

    #[inline]
    fn ksr(self) -> bool {
        (self.avekm & 0x10) != 0
    }

    #[inline]
    fn mult(self) -> f32 {
        MULT_TABLE[(self.avekm & 0x0F) as usize]
    }

    #[inline]
    fn ksl(self) -> u8 {
        (self.ksl_tl >> 6) & 0x03
    }

    #[inline]
    fn tl(self) -> u8 {
        self.ksl_tl & 0x3F
    }

    #[inline]
    fn ar(self) -> u8 {
        (self.atdec >> 4) & 0x0F
    }

    #[inline]
    fn dr(self) -> u8 {
        self.atdec & 0x0F
    }

    #[inline]
    fn sl(self) -> u8 {
        (self.susrel >> 4) & 0x0F
    }

    #[inline]
    fn rr(self) -> u8 {
        self.susrel & 0x0F
    }

    #[inline]
    fn ws(self) -> u8 {
        self.waveform & 0x07
    }
}

impl InstrumentPatch {
    const BLANK: Self = Self {
        note_offset1: 0,
        note_offset2: 0,
        velocity_offset: 0,
        second_voice_detune: 0,
        percussion_key_number: 0,
        inst_flags: FLAG_IS_BLANK,
        fb_conn1: 0,
        fb_conn2: 0,
        ops: [OpParams::SILENT; 4],
        delay_on_ms: 0,
        delay_off_ms: 0,
    };

    #[inline]
    fn is_blank(self) -> bool {
        (self.inst_flags & FLAG_IS_BLANK) != 0
    }

    #[inline]
    fn is_pseudo_4op(self) -> bool {
        (self.inst_flags & FLAG_IS_PSEUDO_4OP) != 0
    }

    #[inline]
    fn is_true_4op(self) -> bool {
        (self.inst_flags & FLAG_IS_4OP) != 0 && !self.is_pseudo_4op()
    }

    #[inline]
    fn is_fixed_note(self) -> bool {
        (self.inst_flags & FLAG_FIXED_NOTE) != 0
    }

    #[inline]
    fn rhythm_type(self) -> u8 {
        (self.inst_flags & FLAG_RHYTHM_MASK) >> FLAG_RHYTHM_SHIFT
    }

    #[inline]
    fn fb1(self) -> u8 {
        (self.fb_conn1 >> 1) & 0x07
    }

    #[inline]
    fn cnt1(self) -> u8 {
        self.fb_conn1 & 0x01
    }

    #[inline]
    fn fb2(self) -> u8 {
        (self.fb_conn2 >> 1) & 0x07
    }

    #[inline]
    fn cnt2(self) -> u8 {
        self.fb_conn2 & 0x01
    }

    /// Second-voice detune in semitones per WOPL specification:
    /// `(((x as i32 + 128) >> 1) - 64) / 32.0` (1/64 semitone resolution).
    #[inline]
    fn second_voice_detune_semitones(self) -> f32 {
        let half = ((self.second_voice_detune as i32 + 128) >> 1) - 64;
        half as f32 / 32.0
    }

    /// Optional OPL3 `0xC0` stereo output channel mask (`0x10` = L, `0x20` = R).
    /// Standard WOPL files leave bits 4..5 zero, meaning both channels active.
    #[inline]
    fn stereo_mask(fb_conn: u8) -> (f32, f32) {
        let bits = (fb_conn >> 4) & 0x03;
        match bits {
            0x01 => (1.0, 0.0), // Left only
            0x02 => (0.0, 1.0), // Right only
            _ => (1.0, 1.0),    // Both (0x00 default or 0x03 L+R)
        }
    }
}

impl File {
    // Resolve sparse program lists once, off the audio thread. Drum kits stay
    // key-mapped on channel ten when a melodic patch is selected.
    fn index(inner: BankData) -> Self {
        let mut programs = Vec::new();
        if !inner.is_opli {
            for (b, bank) in inner.melodic_banks.iter().enumerate() {
                for (i, p) in bank.patches.iter().enumerate() {
                    if !p.is_blank() {
                        programs.push((b, i as u8));
                    }
                }
            }
        }
        Self {
            inner: Arc::new(inner),
            programs: programs.into(),
        }
    }
    pub fn program_count(&self) -> usize {
        self.programs.len()
    }
    pub fn initial_program(&self) -> usize {
        0
    }
    pub fn program_name(&self, index: usize) -> String {
        let Some(&(b, p)) = self.programs.get(index) else {
            return self.title();
        };
        let bank = &self.inner.melodic_banks[b];
        let name = &bank.names[p as usize];
        if name.is_empty() {
            format!("Bank {}.{} · {}", bank.msb, bank.lsb, p + 1)
        } else {
            name.clone()
        }
    }
    /// Load and validate a `.wopl` bank, `.opli` single instrument, or encoded `OPLB` payload
    /// from disk. Reads only on explicit user selection and never stores the file path.
    pub fn open(_id: usize, path: &Path) -> Result<Self, String> {
        let mut raw = Vec::new();
        fs::File::open(path)
            .map_err(|e| format!("Failed to open OPL file: {e}"))?
            .take((MAX_PAYLOAD_BYTES + 1) as u64)
            .read_to_end(&mut raw)
            .map_err(|e| format!("Failed to read OPL file: {e}"))?;
        if raw.len() > MAX_PAYLOAD_BYTES {
            return Err("OPL file exceeds 128 MiB limit".into());
        }
        let fallback_title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(sanitize_title)
            .filter(|s| !s.is_empty());
        decode_inner(&raw, fallback_title.as_deref())
    }

    /// Serialize the loaded bank or patch into a self-contained `OPLB` binary payload with
    /// IEEE CRC-32 integrity. Never embeds filesystem paths.
    pub fn encode(&self) -> Vec<u8> {
        let b = &self.inner;
        let title_bytes = b.title.as_bytes();
        let title_len = title_bytes.len().min(MAX_TITLE_BYTES);
        let melodic_count = b.melodic_banks.len().min(MAX_BANKS_PER_KIND);
        let perc_count = b.percussion_banks.len().min(MAX_BANKS_PER_KIND);

        let flags_byte = (if b.is_opli { 0x01 } else { 0 })
            | (if b.opli_is_percussion { 0x02 } else { 0 })
            | (if b.deep_tremolo { 0x04 } else { 0 })
            | (if b.deep_vibrato { 0x08 } else { 0 });

        let mut out = Vec::with_capacity(64 + title_len + (melodic_count + perc_count) * 8500);
        out.extend_from_slice(ENCODE_MAGIC);
        out.push(ENCODE_VERSION);
        out.push(flags_byte);
        out.push(b.volume_model);
        out.push(0u8);
        out.extend_from_slice(&b.source_version.to_le_bytes());
        out.extend_from_slice(&(title_len as u16).to_le_bytes());
        out.extend_from_slice(&title_bytes[..title_len]);
        out.extend_from_slice(&(melodic_count as u16).to_le_bytes());
        out.extend_from_slice(&(perc_count as u16).to_le_bytes());

        for bank in &b.melodic_banks[..melodic_count] {
            write_encoded_bank(&mut out, bank);
        }
        for bank in &b.percussion_banks[..perc_count] {
            write_encoded_bank(&mut out, bank);
        }

        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decode a previously encoded `OPLB` payload or raw `.wopl` / `.opli` byte slice without I/O.
    pub fn decode(_id: usize, bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_PAYLOAD_BYTES {
            return Err("OPL payload exceeds 128 MiB limit".into());
        }
        decode_inner(bytes, None)
    }

    /// Construct a live, allocation-free, fixed-state polyphonic stereo OPL3 player for `rate`.
    pub fn prepare(&self, id: usize, rate: f32) -> Result<Player, String> {
        if !rate.is_finite() || !(8_000.0..=384_000.0).contains(&rate) {
            return Err(format!("Unsupported host sample rate: {rate}"));
        }
        Ok(Player::new(
            Arc::clone(&self.inner),
            Arc::clone(&self.programs),
            id,
            rate,
        ))
    }

    /// Sanitized human-readable bank or instrument title.
    pub fn title(&self) -> String {
        self.inner.title.clone()
    }
}

fn write_encoded_bank(out: &mut Vec<u8>, bank: &OplBank) {
    let mut name_buf = [0u8; 32];
    let nb = bank.name.as_bytes();
    let copy_len = nb.len().min(31);
    name_buf[..copy_len].copy_from_slice(&nb[..copy_len]);
    out.extend_from_slice(&name_buf);
    out.push(bank.lsb);
    out.push(bank.msb);
    let count = bank.patches.len().min(INSTRUMENTS_PER_BANK);
    out.extend_from_slice(&(count as u16).to_le_bytes());
    for i in 0..count {
        let mut entry = [0u8; WOPL_ENTRY_V3_LEN];
        let iname = bank.names.get(i).map(|s| s.as_str()).unwrap_or("");
        encode_wopl_entry(&bank.patches[i], iname, true, &mut entry);
        out.extend_from_slice(&entry);
    }
}

fn decode_inner(bytes: &[u8], fallback_title: Option<&str>) -> Result<File, String> {
    if bytes.is_empty() {
        return Err("Empty OPL file".into());
    }
    if bytes.starts_with(ENCODE_MAGIC) {
        decode_oplb_container(bytes)
    } else if bytes.starts_with(WOPL_BANK_MAGIC) {
        parse_wopl_bank(bytes, fallback_title)
    } else if bytes.starts_with(WOPL_INST_MAGIC) {
        parse_opli_instrument(bytes, fallback_title)
    } else {
        Err("Unrecognized OPL format (expected WOPL3-BANK, WOPL3-INST, or OPLB)".into())
    }
}

// ---------------------------------------------------------------------------
// Self-Contained OPLB Container Decoder & CRC-32
// ---------------------------------------------------------------------------

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

fn decode_oplb_container(bytes: &[u8]) -> Result<File, String> {
    // Fixed header (16 bytes) + CRC32 (4 bytes) = 20 bytes minimum
    if bytes.len() < 20 {
        return Err("Truncated OPLB payload".into());
    }
    let body_len = bytes.len() - 4;
    let stored_crc = u32::from_le_bytes([
        bytes[body_len],
        bytes[body_len + 1],
        bytes[body_len + 2],
        bytes[body_len + 3],
    ]);
    let calc_crc = crc32_ieee(&bytes[..body_len]);
    if stored_crc != calc_crc {
        return Err(format!(
            "OPLB CRC-32 mismatch (stored 0x{stored_crc:08X}, computed 0x{calc_crc:08X})"
        ));
    }
    if bytes[4] != ENCODE_VERSION {
        return Err(format!("Unsupported OPLB version {}", bytes[4]));
    }
    let flags_byte = bytes[5];
    let is_opli = (flags_byte & 0x01) != 0;
    let opli_is_percussion = (flags_byte & 0x02) != 0;
    let deep_tremolo = (flags_byte & 0x04) != 0;
    let deep_vibrato = (flags_byte & 0x08) != 0;
    let volume_model = bytes[6];
    let source_version = u16::from_le_bytes([bytes[8], bytes[9]]);
    let title_len = u16::from_le_bytes([bytes[10], bytes[11]]) as usize;
    if title_len > MAX_TITLE_BYTES || 12 + title_len + 4 > body_len {
        return Err("Invalid OPLB title length".into());
    }
    let title_raw = std::str::from_utf8(&bytes[12..12 + title_len])
        .map_err(|_| "Invalid UTF-8 in OPLB title".to_string())?;
    let mut off = 12 + title_len;
    let melodic_count = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as usize;
    let perc_count = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]) as usize;
    off += 4;
    if melodic_count > MAX_BANKS_PER_KIND || perc_count > MAX_BANKS_PER_KIND {
        return Err("OPLB bank count exceeds limit".into());
    }
    if melodic_count == 0 && perc_count == 0 {
        return Err("OPLB contains no melodic or percussion banks".into());
    }

    let mut melodic_banks = Vec::with_capacity(melodic_count);
    for _ in 0..melodic_count {
        melodic_banks.push(read_encoded_bank(&bytes[..body_len], &mut off)?);
    }
    let mut percussion_banks = Vec::with_capacity(perc_count);
    for _ in 0..perc_count {
        percussion_banks.push(read_encoded_bank(&bytes[..body_len], &mut off)?);
    }
    if off != body_len {
        return Err("OPLB payload length mismatch".into());
    }

    let title = {
        let clean = sanitize_title(title_raw);
        if clean.is_empty() {
            derive_title(&melodic_banks, &percussion_banks, None)
        } else {
            clean
        }
    };

    Ok(File::index(BankData {
        title,
        source_version,
        is_opli,
        opli_is_percussion,
        deep_tremolo,
        deep_vibrato,
        volume_model,
        melodic_banks,
        percussion_banks,
    }))
}

fn read_encoded_bank(body: &[u8], off: &mut usize) -> Result<OplBank, String> {
    if *off + 36 > body.len() {
        return Err("Truncated OPLB bank header".into());
    }
    let name = decode_c_utf8(&body[*off..*off + 32]);
    let lsb = body[*off + 32];
    let msb = body[*off + 33];
    let count = u16::from_le_bytes([body[*off + 34], body[*off + 35]]) as usize;
    *off += 36;
    if count == 0 || count > INSTRUMENTS_PER_BANK {
        return Err(format!("Invalid OPLB bank instrument count: {count}"));
    }
    let byte_len = count
        .checked_mul(WOPL_ENTRY_V3_LEN)
        .ok_or_else(|| "OPLB size overflow".to_string())?;
    if *off + byte_len > body.len() {
        return Err("Truncated OPLB instrument entries".into());
    }
    let mut patches = Vec::with_capacity(count);
    let mut names = Vec::with_capacity(count);
    for _ in 0..count {
        let (patch, iname) = parse_wopl_entry(&body[*off..*off + WOPL_ENTRY_V3_LEN], true);
        patches.push(patch);
        names.push(iname);
        *off += WOPL_ENTRY_V3_LEN;
    }
    Ok(OplBank {
        name,
        lsb,
        msb,
        patches,
        names,
    })
}

// ---------------------------------------------------------------------------
// WOPL Bank & OPLI Single-Instrument Specification Parsers
// ---------------------------------------------------------------------------

fn parse_opli_instrument(bytes: &[u8], fallback_title: Option<&str>) -> Result<File, String> {
    if bytes.len() != OPLI_FILE_LEN {
        return Err(format!(
            "Invalid OPLI file length {} (expected exactly {OPLI_FILE_LEN} bytes)",
            bytes.len()
        ));
    }
    if &bytes[..11] != WOPL_INST_MAGIC {
        return Err("Invalid OPLI magic header".into());
    }
    let version = u16::from_le_bytes([bytes[11], bytes[12]]);
    if !(1..=3).contains(&version) {
        return Err(format!(
            "Unsupported OPLI version {version} (expected 1..=3)"
        ));
    }
    let perc_flag = bytes[13];
    if perc_flag > 1 {
        return Err(format!(
            "Invalid OPLI percussion flag {perc_flag} (expected 0 or 1)"
        ));
    }
    let is_perc = perc_flag != 0;
    let (patch, name) = parse_wopl_entry(&bytes[WOPL_INST_HEADER_LEN..], false);

    let bank = OplBank {
        name: name.clone(),
        lsb: 0,
        msb: 0,
        patches: vec![patch],
        names: vec![name.clone()],
    };
    let (melodic_banks, percussion_banks) = if is_perc {
        (Vec::new(), vec![bank])
    } else {
        (vec![bank], Vec::new())
    };

    let title = if !name.is_empty() {
        name
    } else if let Some(fb) = fallback_title {
        fb.to_string()
    } else if is_perc {
        "OPL3 Percussion Patch".to_string()
    } else {
        "OPL3 Patch".to_string()
    };

    Ok(File::index(BankData {
        title,
        source_version: version,
        is_opli: true,
        opli_is_percussion: is_perc,
        deep_tremolo: false,
        deep_vibrato: false,
        volume_model: 0,
        melodic_banks,
        percussion_banks,
    }))
}

fn parse_wopl_bank(bytes: &[u8], fallback_title: Option<&str>) -> Result<File, String> {
    if bytes.len() < WOPL_BANK_HEADER_LEN {
        return Err(format!(
            "Truncated WOPL bank header ({} bytes, need at least {WOPL_BANK_HEADER_LEN})",
            bytes.len()
        ));
    }
    if &bytes[..11] != WOPL_BANK_MAGIC {
        return Err("Invalid WOPL magic header".into());
    }
    let version = u16::from_le_bytes([bytes[11], bytes[12]]);
    if !(1..=3).contains(&version) {
        return Err(format!(
            "Unsupported WOPL version {version} (expected 1..=3)"
        ));
    }
    let mbanks = u16::from_be_bytes([bytes[13], bytes[14]]) as usize;
    let pbanks = u16::from_be_bytes([bytes[15], bytes[16]]) as usize;
    if mbanks == 0 && pbanks == 0 {
        return Err("WOPL bank declares zero melodic and zero percussion banks".into());
    }
    if mbanks > MAX_BANKS_PER_KIND || pbanks > MAX_BANKS_PER_KIND {
        return Err(format!(
            "WOPL bank count ({mbanks} melodic, {pbanks} percussion) exceeds {MAX_BANKS_PER_KIND} limit"
        ));
    }
    let global_flags = bytes[17];
    let deep_tremolo = (global_flags & 0x01) != 0;
    let deep_vibrato = (global_flags & 0x02) != 0;
    let volume_model = bytes[18];

    let has_meta = version >= 2;
    let has_v3_delays = version >= 3;
    let entry_size = if has_v3_delays {
        WOPL_ENTRY_V3_LEN
    } else {
        WOPL_ENTRY_V1_LEN
    };

    let total_banks = mbanks + pbanks;
    let meta_bytes = if has_meta {
        total_banks
            .checked_mul(WOPL_BANK_META_LEN)
            .ok_or_else(|| "WOPL metadata size overflow".to_string())?
    } else {
        0
    };
    let inst_bytes = total_banks
        .checked_mul(INSTRUMENTS_PER_BANK)
        .and_then(|n| n.checked_mul(entry_size))
        .ok_or_else(|| "WOPL instrument table size overflow".to_string())?;
    let expected_len = WOPL_BANK_HEADER_LEN
        .checked_add(meta_bytes)
        .and_then(|n| n.checked_add(inst_bytes))
        .ok_or_else(|| "WOPL total size overflow".to_string())?;

    if bytes.len() != expected_len {
        return Err(format!(
            "WOPL v{version} length mismatch: got {} bytes, expected {expected_len} ({mbanks} melodic, {pbanks} percussion)",
            bytes.len()
        ));
    }

    let mut off = WOPL_BANK_HEADER_LEN;
    let mut melodic_meta: Vec<(String, u8, u8)> = Vec::with_capacity(mbanks);
    let mut perc_meta: Vec<(String, u8, u8)> = Vec::with_capacity(pbanks);

    if has_meta {
        for _ in 0..mbanks {
            let name = decode_c_utf8(&bytes[off..off + 32]);
            let lsb = bytes[off + 32] & 0x7F;
            let msb = bytes[off + 33] & 0x7F;
            melodic_meta.push((name, lsb, msb));
            off += WOPL_BANK_META_LEN;
        }
        for _ in 0..pbanks {
            let name = decode_c_utf8(&bytes[off..off + 32]);
            let lsb = bytes[off + 32] & 0x7F;
            let msb = bytes[off + 33] & 0x7F;
            perc_meta.push((name, lsb, msb));
            off += WOPL_BANK_META_LEN;
        }
    } else {
        for i in 0..mbanks {
            melodic_meta.push((String::new(), 0, (i as u8) & 0x7F));
        }
        for i in 0..pbanks {
            perc_meta.push((String::new(), 0, (i as u8) & 0x7F));
        }
    }

    let mut melodic_banks = Vec::with_capacity(mbanks);
    for (name, lsb, msb) in melodic_meta {
        let mut patches = Vec::with_capacity(INSTRUMENTS_PER_BANK);
        let mut names = Vec::with_capacity(INSTRUMENTS_PER_BANK);
        for _ in 0..INSTRUMENTS_PER_BANK {
            let (patch, iname) = parse_wopl_entry(&bytes[off..off + entry_size], has_v3_delays);
            patches.push(patch);
            names.push(iname);
            off += entry_size;
        }
        melodic_banks.push(OplBank {
            name,
            lsb,
            msb,
            patches,
            names,
        });
    }

    let mut percussion_banks = Vec::with_capacity(pbanks);
    for (name, lsb, msb) in perc_meta {
        let mut patches = Vec::with_capacity(INSTRUMENTS_PER_BANK);
        let mut names = Vec::with_capacity(INSTRUMENTS_PER_BANK);
        for _ in 0..INSTRUMENTS_PER_BANK {
            let (patch, iname) = parse_wopl_entry(&bytes[off..off + entry_size], has_v3_delays);
            patches.push(patch);
            names.push(iname);
            off += entry_size;
        }
        percussion_banks.push(OplBank {
            name,
            lsb,
            msb,
            patches,
            names,
        });
    }

    let title = derive_title(&melodic_banks, &percussion_banks, fallback_title);

    Ok(File::index(BankData {
        title,
        source_version: version,
        is_opli: false,
        opli_is_percussion: false,
        deep_tremolo,
        deep_vibrato,
        volume_model,
        melodic_banks,
        percussion_banks,
    }))
}

fn parse_wopl_entry(entry: &[u8], has_v3_delays: bool) -> (InstrumentPatch, String) {
    let name = decode_c_utf8(&entry[0..32]);
    let note_offset1 = i16::from_be_bytes([entry[32], entry[33]]);
    let note_offset2 = i16::from_be_bytes([entry[34], entry[35]]);
    let velocity_offset = entry[36] as i8;
    let second_voice_detune = entry[37] as i8;
    let percussion_key_number = entry[38];
    let inst_flags = entry[39];
    let fb_conn1 = entry[40];
    let fb_conn2 = entry[41];

    let mut ops = [OpParams::SILENT; 4];
    for (i, op) in ops.iter_mut().enumerate() {
        let base = 42 + i * 5;
        *op = OpParams {
            avekm: entry[base],
            ksl_tl: entry[base + 1],
            atdec: entry[base + 2],
            susrel: entry[base + 3],
            waveform: entry[base + 4] & 0x07,
        };
    }

    let (delay_on_ms, delay_off_ms) = if has_v3_delays {
        (
            u16::from_be_bytes([entry[62], entry[63]]),
            u16::from_be_bytes([entry[64], entry[65]]),
        )
    } else {
        (0, 0)
    };

    (
        InstrumentPatch {
            note_offset1,
            note_offset2,
            velocity_offset,
            second_voice_detune,
            percussion_key_number,
            inst_flags,
            fb_conn1,
            fb_conn2,
            ops,
            delay_on_ms,
            delay_off_ms,
        },
        name,
    )
}

fn encode_wopl_entry(patch: &InstrumentPatch, name: &str, include_v3_delays: bool, out: &mut [u8]) {
    out.fill(0);
    let nb = name.as_bytes();
    let copy_len = nb.len().min(31);
    out[..copy_len].copy_from_slice(&nb[..copy_len]);
    out[32..34].copy_from_slice(&patch.note_offset1.to_be_bytes());
    out[34..36].copy_from_slice(&patch.note_offset2.to_be_bytes());
    out[36] = patch.velocity_offset as u8;
    out[37] = patch.second_voice_detune as u8;
    out[38] = patch.percussion_key_number;
    out[39] = patch.inst_flags;
    out[40] = patch.fb_conn1;
    out[41] = patch.fb_conn2;
    for (i, op) in patch.ops.iter().enumerate() {
        let base = 42 + i * 5;
        out[base] = op.avekm;
        out[base + 1] = op.ksl_tl;
        out[base + 2] = op.atdec;
        out[base + 3] = op.susrel;
        out[base + 4] = op.waveform & 0x07;
    }
    if include_v3_delays && out.len() >= WOPL_ENTRY_V3_LEN {
        out[62..64].copy_from_slice(&patch.delay_on_ms.to_be_bytes());
        out[64..66].copy_from_slice(&patch.delay_off_ms.to_be_bytes());
    }
}

fn decode_c_utf8(raw: &[u8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let lossy = String::from_utf8_lossy(&raw[..end]);
    sanitize_title(&lossy)
}

fn sanitize_title(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        if !ch.is_control() && out.len() + ch.len_utf8() <= MAX_TITLE_BYTES {
            out.push(ch);
        }
    }
    out.trim().to_string()
}

fn derive_title(melodic: &[OplBank], percussion: &[OplBank], fallback: Option<&str>) -> String {
    if let Some(fb) = fallback
        && !fb.is_empty()
    {
        return fb.to_string();
    }
    for b in melodic.iter().chain(percussion.iter()) {
        if !b.name.is_empty() {
            return b.name.clone();
        }
    }
    for b in melodic.iter().chain(percussion.iter()) {
        for (p, n) in b.patches.iter().zip(b.names.iter()) {
            if !p.is_blank() && !n.is_empty() {
                return n.clone();
            }
        }
    }
    "OPL3 Bank".to_string()
}

// ---------------------------------------------------------------------------
// YMF262 (OPL3) Pure Mathematical Equations
// ---------------------------------------------------------------------------

/// Evaluate all 8 YMF262 (OPL3) waveforms for normalized phase `p` (wrapped into `[0, 1)`).
#[inline]
fn opl3_waveform(ws: u8, phase: f32) -> f32 {
    let p = phase - phase.floor();
    match ws & 0x07 {
        // 0: Standard Sine
        0 => (p * TAU).sin(),
        // 1: Half-Sine (positive half only)
        1 => {
            if p < 0.5 {
                (p * TAU).sin()
            } else {
                0.0
            }
        }
        // 2: Abs-Sine (full-wave rectified sine)
        2 => (p * TAU).sin().abs(),
        // 3: Quarter/Pulse-Sine (first and third quarter-cycles only)
        3 => {
            if p < 0.25 || (0.5..0.75).contains(&p) {
                (p * TAU).sin().abs()
            } else {
                0.0
            }
        }
        // 4: Alternating / Even-Period Sine (OPL3: full sine in first half, zero in second)
        4 => {
            if p < 0.5 {
                (p * 2.0 * TAU).sin()
            } else {
                0.0
            }
        }
        // 5: Abs Alternating / Camel Sine (OPL3: |sin(2*theta)| in first half, zero in second)
        5 => {
            if p < 0.5 {
                (p * 2.0 * TAU).sin().abs()
            } else {
                0.0
            }
        }
        // 6: Square (OPL3)
        6 => {
            if p < 0.5 {
                1.0
            } else {
                -1.0
            }
        }
        // 7: Derived Square / Logarithmic Sawtooth (OPL3)
        _ => {
            if p < 0.5 {
                (-32.0 * p).exp2()
            } else {
                -(-32.0 * (1.0 - p)).exp2()
            }
        }
    }
}

/// Convert a frequency in Hz into YMF262 `(block: 0..=7, fnum: 0..=1023)` coordinates.
#[inline]
fn hz_to_opl3_block_fnum(freq_hz: f32) -> (u8, u16) {
    let f = freq_hz.clamp(1.0, 24_000.0);
    // f_out = fnum * f_opl3 / 2^(20 - block) => fnum = f * 2^(20 - block) / f_opl3
    let base = f * (1_048_576.0 / OPL3_NATIVE_RATE);
    let mut block = 0u8;
    let mut scaled = base;
    while scaled >= 1024.0 && block < 7 {
        scaled *= 0.5;
        block += 1;
    }
    let fnum = (scaled.round() as i32).clamp(0, 1023) as u16;
    (block, fnum)
}

/// Compute YMF262 Key Scale Level attenuation in dB for `(ksl, block, fnum)`.
///
/// YMF262 bit mapping: `00 = 0 dB/oct`, `01 = 3.0 dB/oct`, `10 = 1.5 dB/oct`, `11 = 6.0 dB/oct`.
#[inline]
fn opl3_ksl_atten_db(ksl: u8, block: u8, fnum: u16) -> f32 {
    if ksl == 0 {
        return 0.0;
    }
    let fnum_hi = ((fnum >> 6) & 0x0F) as usize;
    let steps = (KSL_TABLE_STEPS[fnum_hi] - 8 * (7 - block.min(7) as i32)).max(0);
    let base_6db_oct = steps as f32 * 0.75;
    match ksl & 0x03 {
        1 => base_6db_oct * 0.5,  // 3.0 dB/oct (01b)
        2 => base_6db_oct * 0.25, // 1.5 dB/oct (10b)
        3 => base_6db_oct,        // 6.0 dB/oct (11b)
        _ => 0.0,
    }
}

/// Compute YMF262 Key Scale Rate offset (`rof`: `0..=15`).
#[inline]
fn opl3_ksr_rof(ksr: bool, block: u8, fnum: u16) -> u8 {
    let key_scale_num = ((block.min(7)) << 1) | (((fnum >> 9) & 0x01) as u8);
    if ksr {
        key_scale_num
    } else {
        key_scale_num >> 2
    }
}

/// Convert YMF262 Sustain Level register (`0..=15`) to attenuation in dB (`0..=93 dB`).
/// Matches the YMF262 hardware rule where `SL = 15` maps to `31 * 3 dB = 93 dB`.
#[inline]
fn opl3_sl_to_db(sl: u8) -> f32 {
    let s = sl & 0x0F;
    if s == 15 { 93.0 } else { (s as f32) * 3.0 }
}

/// Convert attenuation in dB (`0.0` = unity, `>= 96.0` = silence) to linear amplitude.
#[inline]
fn atten_db_to_lin(atten_db: f32) -> f32 {
    if atten_db >= 95.5 {
        0.0
    } else if atten_db <= 0.0 {
        1.0
    } else {
        // 10^(-dB / 20) == 2^(-dB / 6.0205999)
        (-atten_db * 0.166_096_4).exp2()
    }
}

/// Compute YMF262 rate scale factor (`1.0` at `eff_rate = 4`, doubling every `+4`).
#[inline]
fn opl3_eg_rate_scale(eff_rate: f32) -> f32 {
    let r = eff_rate.clamp(0.0, 63.0);
    let idx = r as u32;
    let frac = r - idx as f32;
    let shift = (idx >> 2) as i32;
    let sub = (idx & 3) as usize;
    let sub_next = ((idx + 1) & 3) as usize;
    let base_a = EG_SUB_MULT[sub] * ((shift - 1) as f32).exp2();
    let shift_next = ((idx + 1) >> 2) as i32;
    let base_b = EG_SUB_MULT[sub_next] * ((shift_next - 1) as f32).exp2();
    base_a + (base_b - base_a) * frac
}

/// Convert MIDI velocity * channel volume * expression (`0..=1`) to carrier attenuation in dB
/// following the WOPL bank's selected volume scaling model (`0..=13`).
#[inline]
fn volume_model_atten_db(model: u8, vol_norm: f32) -> f32 {
    let v = vol_norm.clamp(0.0, 1.0);
    if v <= 1e-4 {
        return 60.0;
    }
    match model {
        // 0: Generic linearized (smooth GM squared-gain curve)
        0 => (-20.0 * (v * v).log10()).clamp(0.0, 48.0),
        // 1: Native OPL3 logarithmic TL scaling (linear in dB across 0..47.25 dB)
        1 => (1.0 - v) * 47.25,
        // 2 / 5: DMX volume model (steeper mid-range taper)
        2 | 5 => (1.0 - v.powf(0.75)) * 45.0,
        // 3 / 6: Apogee Sound System model
        3 | 6 => (-18.0 * v.log10()).clamp(0.0, 47.25),
        // 4 / 8: Windows 9x SB16 / Generic FM model
        4 | 8 => (-24.0 * v.log10()).clamp(0.0, 47.25),
        // 7: Audio Interfaces Library (AIL) model
        7 => (1.0 - v.powf(0.85)) * 42.0,
        // 9 / 10: HMI Sound Operating System models
        9 | 10 => (1.0 - v.powf(0.68)) * 46.5,
        // 11..=13: MS AdLib / IMF Creator / O'Connell FM Synth models
        11..=13 => (-16.0 * v.log10()).clamp(0.0, 45.0),
        // Fallback for unknown future model IDs: Generic linearized
        _ => (-20.0 * (v * v).log10()).clamp(0.0, 48.0),
    }
}

/// Continuous feedback depth in cycles for fractional `fb` (`0.0..=7.0`), matching exact
/// YMF262 `FB_CYCLES_TABLE` at integer values.
#[inline]
fn feedback_cycles(fb: f32) -> f32 {
    let f = fb.clamp(0.0, 7.0);
    let lo = f.floor() as usize;
    let hi = (lo + 1).min(7);
    let t = f - lo as f32;
    FB_CYCLES_TABLE[lo] + (FB_CYCLES_TABLE[hi] - FB_CYCLES_TABLE[lo]) * t
}

/// Advance the documented Yamaha OPL2/OPL3 23-bit LFSR (`x^23 + x^9 + x^8 + x + 1`).
#[inline]
fn step_opl3_lfsr(state: &mut u32) -> bool {
    let s = if *state == 0 { 1 } else { *state };
    let bit = (s & 1) != 0;
    let feedback = ((s >> 0) ^ (s >> 14) ^ (s >> 15) ^ (s >> 22)) & 1;
    *state = (s >> 1) | (feedback << 22);
    bit
}

// ---------------------------------------------------------------------------
// Per-Operator State & Envelope Generator
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum EgStage {
    Attack = 0,
    Decay = 1,
    Sustain = 2,
    Release = 3,
    Off = 4,
}

#[derive(Clone, Copy)]
struct OpState {
    phase: f32,
    stage: EgStage,
    atten_db: f32,
    sustain_db: f32,
    ksl_db: f32,
    rof: u8,
    prev0: f32,
    prev1: f32,
}

impl OpState {
    const fn silent() -> Self {
        Self {
            phase: 0.0,
            stage: EgStage::Off,
            atten_db: 96.0,
            sustain_db: 96.0,
            ksl_db: 0.0,
            rof: 0,
            prev0: 0.0,
            prev1: 0.0,
        }
    }

    fn key_on(&mut self, op: OpParams, block: u8, fnum: u16) {
        self.phase = 0.0;
        self.prev0 = 0.0;
        self.prev1 = 0.0;
        self.sustain_db = opl3_sl_to_db(op.sl());
        self.ksl_db = opl3_ksl_atten_db(op.ksl(), block, fnum);
        self.rof = opl3_ksr_rof(op.ksr(), block, fnum);

        if op.ar() == 0 {
            self.stage = EgStage::Off;
            self.atten_db = 96.0;
        } else {
            let eff = (op.ar() as u32) * 4 + (self.rof as u32);
            if eff >= 60 {
                self.atten_db = 0.0;
                self.stage = EgStage::Decay;
            } else {
                self.atten_db = 96.0;
                self.stage = EgStage::Attack;
            }
        }
    }

    #[inline]
    fn key_off(&mut self) {
        if self.stage != EgStage::Off {
            self.stage = EgStage::Release;
        }
    }

    #[inline]
    fn step_eg(&mut self, op: OpParams, attack_offset: f32, inv_sr: f32) {
        match self.stage {
            EgStage::Off => {
                self.atten_db = 96.0;
            }
            EgStage::Attack => {
                let ar = op.ar();
                if ar == 0 {
                    self.atten_db = 96.0;
                    self.stage = EgStage::Off;
                    return;
                }
                let eff = (ar as f32 * 4.0 + self.rof as f32 + attack_offset).clamp(4.0, 63.0);
                if eff >= 60.0 {
                    self.atten_db = 0.0;
                    self.stage = EgStage::Decay;
                } else {
                    // Exponential-in-attenuation rise matching YMF262 hardware concave curve
                    // (~2.83 s at eff=4, halving per +4).
                    let rate_scale = opl3_eg_rate_scale(eff);
                    let alpha = 1.1374 * rate_scale;
                    let c = 4.0;
                    self.atten_db = (self.atten_db + c) * (-alpha * inv_sr).exp() - c;
                    if self.atten_db <= 0.0 {
                        self.atten_db = 0.0;
                        self.stage = EgStage::Decay;
                    }
                }
            }
            EgStage::Decay => {
                let dr = op.dr();
                if dr > 0 {
                    let eff = (dr as f32 * 4.0 + self.rof as f32).clamp(4.0, 63.0);
                    let db_per_sec = 2.444 * opl3_eg_rate_scale(eff);
                    self.atten_db += db_per_sec * inv_sr;
                }
                if self.atten_db >= self.sustain_db {
                    self.atten_db = self.sustain_db;
                    if op.sustaining() {
                        self.stage = EgStage::Sustain;
                    } else {
                        self.stage = EgStage::Release;
                    }
                }
            }
            EgStage::Sustain => {
                if !op.sustaining() {
                    self.stage = EgStage::Release;
                }
            }
            EgStage::Release => {
                let rr = op.rr();
                if rr > 0 {
                    let eff = (rr as f32 * 4.0 + self.rof as f32).clamp(4.0, 63.0);
                    let db_per_sec = 2.444 * opl3_eg_rate_scale(eff);
                    self.atten_db += db_per_sec * inv_sr;
                } else {
                    // Hardware RR=0 holds indefinitely; apply an ultra-slow tail only after release
                    // so voice slots cannot leak infinitely in silent tails.
                    self.atten_db += 0.35 * inv_sr;
                }
                if self.atten_db >= 96.0 {
                    self.atten_db = 96.0;
                    self.stage = EgStage::Off;
                }
            }
        }
    }

    #[inline]
    fn eval(
        &mut self,
        op: OpParams,
        phase_inc: f32,
        phase_mod_cycles: f32,
        extra_atten_db: f32,
        am_db: f32,
    ) -> f32 {
        let p = self.phase + phase_mod_cycles;
        self.phase += phase_inc;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
        }
        let wave = opl3_waveform(op.ws(), p);
        let tl_db = op.tl() as f32 * 0.75;
        let am_add = if op.am() { am_db } else { 0.0 };
        let total_db = (self.atten_db + tl_db + self.ksl_db + extra_atten_db + am_add).max(0.0);
        let out = wave * atten_db_to_lin(total_db);
        self.prev1 = self.prev0;
        self.prev0 = out;
        out
    }
}

// ---------------------------------------------------------------------------
// Voice & MIDI Channel State
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ChannelState {
    bank_msb: u8,
    bank_lsb: u8,
    program: u8,
    volume: f32,     // CC7 (default 100/127)
    pan: f32,        // CC10 (-1..+1, 0 = center)
    expression: f32, // CC11 (default 1.0)
    mod_wheel: f32,  // CC1
    breath: f32,     // CC2
    foot: f32,       // CC4
    brightness: f32, // CC74 (-1..+1, 0 = neutral)
    sustain: bool,   // CC64
    sostenuto: bool, // CC66
    soft: bool,      // CC67
    pitch_bend: f32, // -1..+1
    bend_range: f32, // semitones (default 2.0)
    aftertouch: f32, // 0..1
    rpn: [u8; 2],    // CC101 (MSB), CC100 (LSB)
}

impl ChannelState {
    fn new(default_program: u8) -> Self {
        Self {
            bank_msb: 0,
            bank_lsb: 0,
            program: default_program,
            volume: 100.0 / 127.0,
            pan: 0.0,
            expression: 1.0,
            mod_wheel: 0.0,
            breath: 0.0,
            foot: 0.0,
            brightness: 0.0,
            sustain: false,
            sostenuto: false,
            soft: false,
            pitch_bend: 0.0,
            bend_range: 2.0,
            aftertouch: 0.0,
            rpn: [127, 127],
        }
    }

    fn reset_controllers(&mut self) {
        self.volume = 100.0 / 127.0;
        self.pan = 0.0;
        self.expression = 1.0;
        self.mod_wheel = 0.0;
        self.breath = 0.0;
        self.foot = 0.0;
        self.brightness = 0.0;
        self.sustain = false;
        self.sostenuto = false;
        self.soft = false;
        self.pitch_bend = 0.0;
        self.bend_range = 2.0;
        self.aftertouch = 0.0;
        self.rpn = [127, 127];
    }
}

#[derive(Clone, Copy)]
struct Voice {
    active: bool,
    held: bool,
    sustaining: bool,
    sostenuto: bool,
    channel: u8,
    note: u8,
    velocity: u8,
    poly_pressure: f32,
    age: u64,
    is_percussion: bool,
    patch: InstrumentPatch,
    ops: [OpState; 4],
    base_note1: f32,
    base_note2: f32,
    /// Subtle per-slot stereo offset so chords have natural OPL3 width.
    slot_pan: f32,
}

impl Voice {
    const fn inactive(slot_idx: usize) -> Self {
        // Gentle symmetric micro-panning across voice slots (-0.12 .. +0.12)
        let norm = ((slot_idx % 8) as f32 / 7.0) * 2.0 - 1.0;
        Self {
            active: false,
            held: false,
            sustaining: false,
            sostenuto: false,
            channel: 0,
            note: 60,
            velocity: 100,
            poly_pressure: 0.0,
            age: 0,
            is_percussion: false,
            patch: InstrumentPatch::BLANK,
            ops: [OpState::silent(); 4],
            base_note1: 60.0,
            base_note2: 60.0,
            slot_pan: norm * 0.12,
        }
    }

    fn note_on(
        &mut self,
        channel: u8,
        note: u8,
        velocity: u8,
        age: u64,
        is_percussion: bool,
        patch: InstrumentPatch,
    ) {
        if patch.is_blank() {
            self.active = false;
            return;
        }
        self.active = true;
        self.held = true;
        self.sustaining = false;
        self.sostenuto = false;
        self.channel = channel;
        self.note = note;
        let eff_vel = (velocity as i32 + patch.velocity_offset as i32).clamp(1, 127) as u8;
        self.velocity = eff_vel;
        self.poly_pressure = 0.0;
        self.age = age;
        self.is_percussion = is_percussion;
        self.patch = patch;

        let root_note =
            if (is_percussion || patch.is_fixed_note()) && patch.percussion_key_number > 0 {
                patch.percussion_key_number as f32
            } else {
                note as f32
            };

        self.base_note1 = (root_note + patch.note_offset1 as f32).clamp(0.0, 127.0);
        self.base_note2 =
            (root_note + patch.note_offset2 as f32 + patch.second_voice_detune_semitones())
                .clamp(0.0, 127.0);

        let freq1 = midi_note_to_hz(self.base_note1);
        let (b1, f1) = hz_to_opl3_block_fnum(freq1);
        let freq2 = midi_note_to_hz(self.base_note2);
        let (b2, f2) = hz_to_opl3_block_fnum(freq2);

        self.ops[0].key_on(patch.ops[0], b1, f1);
        self.ops[1].key_on(patch.ops[1], b1, f1);
        if patch.is_true_4op() {
            self.ops[2].key_on(patch.ops[2], b1, f1);
            self.ops[3].key_on(patch.ops[3], b1, f1);
        } else if patch.is_pseudo_4op() {
            self.ops[2].key_on(patch.ops[2], b2, f2);
            self.ops[3].key_on(patch.ops[3], b2, f2);
        } else {
            self.ops[2] = OpState::silent();
            self.ops[3] = OpState::silent();
        }
    }

    fn trigger_release(&mut self) {
        self.held = false;
        self.sustaining = false;
        self.sostenuto = false;
        for op in &mut self.ops {
            op.key_off();
        }
    }

    fn is_silent(&self) -> bool {
        let rhythm = self.patch.rhythm_type();
        if rhythm >= 2 && rhythm <= 5 {
            // Single-carrier rhythm drums (SD, TT, CY, HH) use ops[0] (Carrier1)
            return self.ops[0].stage == EgStage::Off;
        }
        if self.patch.is_true_4op() {
            match (self.patch.cnt1(), self.patch.cnt2()) {
                (0, 0) => self.ops[2].stage == EgStage::Off,
                (0, 1) => self.ops[0].stage == EgStage::Off && self.ops[2].stage == EgStage::Off,
                (1, 0) => self.ops[1].stage == EgStage::Off && self.ops[2].stage == EgStage::Off,
                _ => {
                    self.ops[1].stage == EgStage::Off
                        && self.ops[3].stage == EgStage::Off
                        && self.ops[2].stage == EgStage::Off
                }
            }
        } else if self.patch.is_pseudo_4op() {
            let v1_off = if self.patch.cnt1() == 0 {
                self.ops[0].stage == EgStage::Off
            } else {
                self.ops[0].stage == EgStage::Off && self.ops[1].stage == EgStage::Off
            };
            let v2_off = if self.patch.cnt2() == 0 {
                self.ops[2].stage == EgStage::Off
            } else {
                self.ops[2].stage == EgStage::Off && self.ops[3].stage == EgStage::Off
            };
            v1_off && v2_off
        } else if self.patch.cnt1() == 0 {
            self.ops[0].stage == EgStage::Off
        } else {
            self.ops[0].stage == EgStage::Off && self.ops[1].stage == EgStage::Off
        }
    }

    #[inline]
    fn tick(
        &mut self,
        ch: &ChannelState,
        macros: &MacroTargets,
        volume_model: u8,
        am_db: f32,
        vib_semitones: f32,
        noise_bit: bool,
        inv_sr: f32,
    ) -> [f32; 2] {
        if !self.active {
            return [0.0, 0.0];
        }

        // Dynamic MIDI volume / velocity / expression attenuation for carrier operators
        let soft_scale = if ch.soft { 0.72 } else { 1.0 };
        let vol_norm = (self.velocity as f32 / 127.0) * ch.volume * ch.expression * soft_scale;
        let car_atten_db = volume_model_atten_db(volume_model, vol_norm);

        // Modulator index offset from Brightness CC74, Breath/Foot/Pressure, and Index macro
        let mod_express_db =
            -ch.brightness * 9.0 - (ch.breath + ch.foot + self.poly_pressure) * 4.5;
        let mod_atten_db = macros.mod_atten_db + mod_express_db;

        // Pitch bend + extra MIDI vibrato (Mod Wheel + Channel Aftertouch)
        let bend_semi = if self.is_percussion || self.patch.is_fixed_note() {
            0.0
        } else {
            ch.pitch_bend * ch.bend_range
        };
        let extra_vib_depth = (ch.mod_wheel * 0.45 + ch.aftertouch * 0.30).min(0.60);
        // Reuse the global vibrato phase polarity via vib_semitones normalized sign/shape
        let extra_vib_semi = if extra_vib_depth > 0.0 {
            vib_semitones * (1.0 + extra_vib_depth * 6.0)
        } else {
            vib_semitones
        };

        let f1_base = midi_note_to_hz(self.base_note1 + bend_semi + macros.detune_semi);
        let f2_base = midi_note_to_hz(self.base_note2 + bend_semi - macros.detune_semi * 0.5);

        // Step envelope generators
        for i in 0..4 {
            if i < 2 || self.patch.is_true_4op() || self.patch.is_pseudo_4op() {
                self.ops[i].step_eg(self.patch.ops[i], macros.attack_rate_add, inv_sr);
            }
        }

        let fb1_eff = feedback_cycles(self.patch.fb1() as f32 + macros.fb_offset);
        let fb2_eff = feedback_cycles(self.patch.fb2() as f32 + macros.fb_offset);

        // Compute per-operator phase increments with VIB and Ratio macro on modulators
        let op_inc = |op: OpParams, base_hz: f32, is_mod: bool| -> f32 {
            let vib_mul = if op.vib() {
                (extra_vib_semi / 12.0).exp2()
            } else if extra_vib_depth > 0.0 {
                ((vib_semitones * extra_vib_depth * 4.0) / 12.0).exp2()
            } else {
                1.0
            };
            let ratio_mul = if is_mod {
                (1.0 + macros.ratio_shift).clamp(0.5, 2.0)
            } else {
                1.0
            };
            let hz = (base_hz * op.mult() * ratio_mul * vib_mul).clamp(0.5, 22_000.0);
            hz * inv_sr
        };

        let rhythm = self.patch.rhythm_type();
        let (out1, out2) = if rhythm >= 2 && rhythm <= 5 {
            // OPL3 Rhythm-mode single-carrier percussion (SD=2, TT=3, CY=4, HH=5)
            let car_op = self.patch.ops[0];
            let mod_op = self.patch.ops[1];
            let car_inc = op_inc(car_op, f1_base, false);
            let mod_inc = op_inc(mod_op, f1_base, true);
            // Advance helper phase for metallic XOR bit generation (CY/HH)
            self.ops[1].phase += mod_inc;
            if self.ops[1].phase >= 1.0 {
                self.ops[1].phase -= self.ops[1].phase.floor();
            }
            let p_car = (self.ops[0].phase * 1024.0) as u32;
            let p_mod = (self.ops[1].phase * 1024.0) as u32;
            let bit_hh_cy = (((p_car >> 2) ^ (p_car >> 7)) & 1) != 0
                || (((p_mod >> 3) ^ (p_mod >> 5)) & 1) != 0;

            let phase_override = match rhythm {
                // 2: Snare Drum — phase bit 8 combined with 23-bit LFSR noise
                2 => {
                    let bit8 = ((p_car >> 8) & 1) != 0;
                    match (bit8, noise_bit) {
                        (false, false) => 0.0,
                        (false, true) => 0.25,
                        (true, false) => 0.5,
                        (true, true) => 0.75,
                    }
                }
                // 3: Tom-Tom — clean pitched single-operator drum
                3 => 0.0,
                // 4: Top Cymbal — metallic XOR bit driving sharp phase switching
                4 => {
                    if bit_hh_cy {
                        0.125
                    } else {
                        0.625
                    }
                }
                // 5: Hi-Hat — metallic XOR + 23-bit LFSR noise
                _ => match (bit_hh_cy, noise_bit) {
                    (true, true) => 0.325,
                    (true, false) => 0.05,
                    (false, true) => 0.75,
                    (false, false) => 0.525,
                },
            };

            let y = if rhythm == 3 {
                self.ops[0].eval(car_op, car_inc, 0.0, car_atten_db, am_db)
            } else {
                // Step phase normally while injecting rhythm phase synthesis
                self.ops[0].phase += car_inc;
                if self.ops[0].phase >= 1.0 {
                    self.ops[0].phase -= self.ops[0].phase.floor();
                }
                let wave = opl3_waveform(car_op.ws(), phase_override);
                let tl_db = car_op.tl() as f32 * 0.75;
                let am_add = if car_op.am() { am_db } else { 0.0 };
                let total_db =
                    (self.ops[0].atten_db + tl_db + self.ops[0].ksl_db + car_atten_db + am_add)
                        .max(0.0);
                wave * atten_db_to_lin(total_db)
            };
            (y, 0.0)
        } else if self.patch.is_true_4op() {
            // True YMF262 4-operator channel:
            // Op1 = ops[1] (Mod1, carries FB1), Op2 = ops[0] (Car1),
            // Op3 = ops[3] (Mod2), Op4 = ops[2] (Car2).
            let cnt1 = self.patch.cnt1();
            let cnt2 = self.patch.cnt2();

            // Determine carrier roles for each of the 4 YMF262 4-op topologies
            let op1_is_car = cnt1 == 1;
            let op2_is_car = cnt1 == 0 && cnt2 == 1;
            let op3_is_car = cnt1 == 1 && cnt2 == 1;
            // Op4 is always a carrier in all 4 topologies.

            let fb1_mod = (self.ops[1].prev0 + self.ops[1].prev1) * 0.5 * fb1_eff;
            let inc1 = op_inc(self.patch.ops[1], f1_base, !op1_is_car);
            let inc2 = op_inc(self.patch.ops[0], f1_base, !op2_is_car);
            let inc3 = op_inc(self.patch.ops[3], f1_base, !op3_is_car);
            let inc4 = op_inc(self.patch.ops[2], f1_base, false);

            let op1_out = self.ops[1].eval(
                self.patch.ops[1],
                inc1,
                fb1_mod,
                if op1_is_car {
                    car_atten_db
                } else {
                    mod_atten_db
                },
                am_db,
            );
            let op2_in = if cnt1 == 0 { op1_out * 4.0 } else { 0.0 };
            let op2_out = self.ops[0].eval(
                self.patch.ops[0],
                inc2,
                op2_in,
                if op2_is_car {
                    car_atten_db
                } else {
                    mod_atten_db
                },
                am_db,
            );
            let op3_in = match (cnt1, cnt2) {
                (0, 0) | (1, 0) | (1, 1) => op2_out * 4.0,
                _ => 0.0, // (0, 1) FM-AM: (Op1->Op2) + (Op3->Op4)
            };
            let op3_out = self.ops[3].eval(
                self.patch.ops[3],
                inc3,
                op3_in,
                if op3_is_car {
                    car_atten_db
                } else {
                    mod_atten_db
                },
                am_db,
            );
            let op4_in = match (cnt1, cnt2) {
                (1, 1) => 0.0, // AM-AM: Op1 + (Op2->Op3) + Op4
                _ => op3_out * 4.0,
            };
            let op4_out = self.ops[2].eval(self.patch.ops[2], inc4, op4_in, car_atten_db, am_db);

            let sum = match (cnt1, cnt2) {
                (0, 0) => op4_out,                          // FM-FM
                (0, 1) => (op2_out + op4_out) * 0.707,      // FM-AM
                (1, 0) => (op1_out + op4_out) * 0.707,      // AM-FM
                _ => (op1_out + op3_out + op4_out) * 0.577, // AM-AM
            };
            (sum, 0.0)
        } else if self.patch.is_pseudo_4op() {
            // Pseudo-4-operator (double-voice): two independent 2-op voices
            let cnt1 = self.patch.cnt1();
            let cnt2 = self.patch.cnt2();

            // Voice 1: Mod1 (ops[1]) & Car1 (ops[0])
            let fb1_mod = (self.ops[1].prev0 + self.ops[1].prev1) * 0.5 * fb1_eff;
            let inc_m1 = op_inc(self.patch.ops[1], f1_base, cnt1 == 0);
            let inc_c1 = op_inc(self.patch.ops[0], f1_base, false);
            let m1 = self.ops[1].eval(
                self.patch.ops[1],
                inc_m1,
                fb1_mod,
                if cnt1 == 1 {
                    car_atten_db
                } else {
                    mod_atten_db
                },
                am_db,
            );
            let c1 = self.ops[0].eval(
                self.patch.ops[0],
                inc_c1,
                if cnt1 == 0 { m1 * 4.0 } else { 0.0 },
                car_atten_db,
                am_db,
            );
            let v1 = if cnt1 == 0 { c1 } else { (m1 + c1) * 0.707 };

            // Voice 2: Mod2 (ops[3]) & Car2 (ops[2])
            let fb2_mod = (self.ops[3].prev0 + self.ops[3].prev1) * 0.5 * fb2_eff;
            let inc_m2 = op_inc(self.patch.ops[3], f2_base, cnt2 == 0);
            let inc_c2 = op_inc(self.patch.ops[2], f2_base, false);
            let m2 = self.ops[3].eval(
                self.patch.ops[3],
                inc_m2,
                fb2_mod,
                if cnt2 == 1 {
                    car_atten_db
                } else {
                    mod_atten_db
                },
                am_db,
            );
            let c2 = self.ops[2].eval(
                self.patch.ops[2],
                inc_c2,
                if cnt2 == 0 { m2 * 4.0 } else { 0.0 },
                car_atten_db,
                am_db,
            );
            let v2 = if cnt2 == 0 { c2 } else { (m2 + c2) * 0.707 };
            (v1 * 0.707, v2 * 0.707)
        } else {
            // Standard 2-operator channel (including rhythm BD type 1)
            let cnt1 = self.patch.cnt1();
            let fb1_mod = (self.ops[1].prev0 + self.ops[1].prev1) * 0.5 * fb1_eff;
            let inc_m1 = op_inc(self.patch.ops[1], f1_base, cnt1 == 0);
            let inc_c1 = op_inc(self.patch.ops[0], f1_base, false);
            let m1 = self.ops[1].eval(
                self.patch.ops[1],
                inc_m1,
                fb1_mod,
                if cnt1 == 1 {
                    car_atten_db
                } else {
                    mod_atten_db
                },
                am_db,
            );
            let c1 = self.ops[0].eval(
                self.patch.ops[0],
                inc_c1,
                if cnt1 == 0 { m1 * 4.0 } else { 0.0 },
                car_atten_db,
                am_db,
            );
            let v1 = if cnt1 == 0 { c1 } else { (m1 + c1) * 0.707 };
            (v1, 0.0)
        };

        if self.is_silent() {
            self.active = false;
        }

        // Stereo routing:
        // - Honor optional OPL3 0xC0 hard Left/Right bits when explicitly set
        // - Apply equal-power MIDI CC10 panning + voice/double-voice stereo width
        let (m1_l, m1_r) = InstrumentPatch::stereo_mask(self.patch.fb_conn1);
        let spread = macros.stereo_spread;
        let pan1 = if ch.pan.abs() > 0.98 {
            ch.pan
        } else if self.patch.is_pseudo_4op() {
            (ch.pan - 0.24 * spread + self.slot_pan * spread * 0.5).clamp(-1.0, 1.0)
        } else {
            (ch.pan + self.slot_pan * spread).clamp(-1.0, 1.0)
        };
        let (g1_l, g1_r) = equal_power_pan(pan1);
        let mut out_l = out1 * g1_l * m1_l;
        let mut out_r = out1 * g1_r * m1_r;

        if self.patch.is_pseudo_4op() {
            let (m2_l, m2_r) = InstrumentPatch::stereo_mask(self.patch.fb_conn2);
            let pan2 = if ch.pan.abs() > 0.98 {
                ch.pan
            } else {
                (ch.pan + 0.24 * spread + self.slot_pan * spread * 0.5).clamp(-1.0, 1.0)
            };
            let (g2_l, g2_r) = equal_power_pan(pan2);
            out_l += out2 * g2_l * m2_l;
            out_r += out2 * g2_r * m2_r;
        }

        [out_l, out_r]
    }
}

#[inline]
fn midi_note_to_hz(note: f32) -> f32 {
    440.0 * ((note - 69.0) / 12.0).exp2()
}

#[inline]
fn equal_power_pan(pan: f32) -> (f32, f32) {
    let theta = (pan.clamp(-1.0, 1.0) * 0.5 + 0.5) * FRAC_PI_2;
    (theta.cos(), theta.sin())
}

// ---------------------------------------------------------------------------
// Device #010 Macro Mapping (`W/authoring/synth.json`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct MacroTargets {
    ratio_shift: f32,
    detune_semi: f32,
    mod_atten_db: f32,
    fb_offset: f32,
    attack_rate_add: f32,
    stereo_spread: f32,
    tone_cutoff_hz: f32,
}

impl MacroTargets {
    fn from_device_knobs(id: usize, k: [f32; 4]) -> Self {
        let [a, b, c, d] = k;
        match id {
            // #010 ADLplug ("Brass registers"): ["Ratio", "Index", "Feedback", "Brass"]
            // Defaults: [0.34, 0.48, 0.26, 0.55] — neutral patch timbre at defaults.
            10 => Self {
                ratio_shift: (a - 0.34) * 0.22,
                detune_semi: (a - 0.34) * 0.24,
                mod_atten_db: (0.48 - b) * 24.0,
                fb_offset: (c - 0.26) * 5.0,
                attack_rate_add: (d - 0.55) * 14.0,
                stereo_spread: 0.35 + d * 0.65,
                tone_cutoff_hz: 1_100.0 + d * d * 20_000.0,
            },
            _ => Self {
                ratio_shift: (a - 0.5) * 0.22,
                detune_semi: (a - 0.5) * 0.24,
                mod_atten_db: (0.5 - b) * 24.0,
                fb_offset: (c - 0.5) * 5.0,
                attack_rate_add: (d - 0.5) * 14.0,
                stereo_spread: 0.35 + d * 0.65,
                tone_cutoff_hz: 1_100.0 + d * d * 20_000.0,
            },
        }
    }
}

fn default_knobs_for_id(id: usize) -> [f32; 4] {
    if id == 10 {
        DEVICE_10_DEFAULT_KNOBS
    } else {
        [0.5, 0.5, 0.5, 0.5]
    }
}

fn default_key_for_id(id: usize) -> u8 {
    if id == 10 { DEVICE_10_DEFAULT_KEY } else { 60 }
}

// ---------------------------------------------------------------------------
// Real-Time Allocation-Free Polyphonic Stereo OPL3 Player
// ---------------------------------------------------------------------------

/// Live real-time 24-voice polyphonic stereo YMF262 (OPL3) player.
///
/// `Send`, fixed-size state, zero heap allocation/deallocation, zero locks, zero I/O,
/// and panic-free across `midi`, `update`, `tick`, and `reset`.
pub struct Player {
    programs: Arc<[(usize, u8)]>,
    bank: Arc<BankData>,
    id: usize,
    rate: f32,
    inv_sr: f32,
    default_program: u8,
    knobs_target: [f32; 4],
    knobs_smooth: [f32; 4],
    key: u8,
    bpm: f32,
    age_counter: u64,
    am_phase: f32,
    vib_phase: f32,
    lfsr_state: u32,
    lfsr_accum: f32,
    lfsr_bit: bool,
    channels: [ChannelState; 16],
    voices: [Voice; MAX_VOICES],
    /// Stereo 1-pole output warmth/brightness filter state `[L, R]`
    lp_state: [f32; 2],
    /// Independent right-channel 1st-order allpass state for subtle stereo decorrelation
    /// (zero bleed on hard CC10 pans because it operates only on channel R)
    ap_x1: f32,
    ap_y1: f32,
    /// Independent L/R DC blocker state
    dc_x1: [f32; 2],
    dc_y1: [f32; 2],
}

impl Player {
    fn new(bank: Arc<BankData>, programs: Arc<[(usize, u8)]>, id: usize, rate: f32) -> Self {
        let default_program = find_default_melodic_program(&bank);
        let knobs = default_knobs_for_id(id);
        let key = default_key_for_id(id);
        let mut result = Self {
            bank,
            programs,
            id,
            rate,
            inv_sr: 1.0 / rate,
            default_program,
            knobs_target: knobs,
            knobs_smooth: knobs,
            key,
            bpm: 120.0,
            age_counter: 0,
            am_phase: 0.0,
            vib_phase: 0.0,
            lfsr_state: 0x0001_0001,
            lfsr_accum: 0.0,
            lfsr_bit: false,
            channels: [ChannelState::new(default_program); 16],
            voices: std::array::from_fn(Voice::inactive),
            lp_state: [0.0; 2],
            ap_x1: 0.0,
            ap_y1: 0.0,
            dc_x1: [0.0; 2],
            dc_y1: [0.0; 2],
        };
        result.select_program(0);
        result
    }
    pub fn select_program(&mut self, index: usize) {
        let Some(&(b, p)) = self.programs.get(index) else {
            return;
        };
        let bank = &self.bank.melodic_banks[b];
        for (i, ch) in self.channels.iter_mut().enumerate() {
            if i == 9 && !self.bank.percussion_banks.is_empty() {
                continue;
            }
            ch.bank_msb = bank.msb;
            ch.bank_lsb = bank.lsb;
            ch.program = p;
        }
    }

    /// Handle incoming 3-byte MIDI channel voice / controller messages.
    pub fn midi(&mut self, msg: [u8; 3]) {
        let status = msg[0];
        if !(0x80..0xF0).contains(&status) {
            return;
        }
        let kind = status & 0xF0;
        let ch_idx = (status & 0x0F) as usize;
        let d1 = msg[1] & 0x7F;
        let d2 = msg[2] & 0x7F;

        match kind {
            0x90 if d2 > 0 => {
                // Note On
                let (patch, is_perc) = self.resolve_instrument(ch_idx, d1);
                if patch.is_blank() {
                    return;
                }
                let pick = self.allocate_voice();
                self.age_counter = self.age_counter.wrapping_add(1);
                let age = self.age_counter;
                self.voices[pick].note_on(ch_idx as u8, d1, d2, age, is_perc, patch);
            }
            0x80 | 0x90 => {
                // Note Off (oldest held matching channel + note)
                let sustain = self.channels[ch_idx].sustain;
                let mut target: Option<usize> = None;
                for (i, v) in self.voices.iter().enumerate() {
                    if v.active && v.held && v.channel as usize == ch_idx && v.note == d1 {
                        if target.is_none_or(|t| v.age < self.voices[t].age) {
                            target = Some(i);
                        }
                    }
                }
                if let Some(i) = target {
                    self.voices[i].held = false;
                    if sustain {
                        self.voices[i].sustaining = true;
                    } else if !self.voices[i].sostenuto {
                        self.voices[i].trigger_release();
                    }
                }
            }
            0xA0 => {
                // Polyphonic Key Pressure
                let pressure = d2 as f32 / 127.0;
                for v in &mut self.voices {
                    if v.active && v.channel as usize == ch_idx && v.note == d1 {
                        v.poly_pressure = pressure;
                    }
                }
            }
            0xB0 => {
                // Control Change
                let unit = d2 as f32 / 127.0;
                match d1 {
                    0 => self.channels[ch_idx].bank_msb = d2,
                    1 => self.channels[ch_idx].mod_wheel = unit,
                    2 => self.channels[ch_idx].breath = unit,
                    4 => self.channels[ch_idx].foot = unit,
                    6 => {
                        if self.channels[ch_idx].rpn == [0, 0] {
                            self.channels[ch_idx].bend_range = (d2 as f32).clamp(1.0, 24.0);
                        }
                    }
                    7 => self.channels[ch_idx].volume = unit,
                    10 => {
                        self.channels[ch_idx].pan = if d2 == 64 {
                            0.0
                        } else if d2 < 64 {
                            (d2 as f32 - 64.0) / 64.0
                        } else {
                            (d2 as f32 - 64.0) / 63.0
                        }
                        .clamp(-1.0, 1.0);
                    }
                    11 => self.channels[ch_idx].expression = unit,
                    32 => self.channels[ch_idx].bank_lsb = d2,
                    64 => {
                        let down = d2 >= 64;
                        self.channels[ch_idx].sustain = down;
                        if !down {
                            for v in &mut self.voices {
                                if v.active
                                    && v.channel as usize == ch_idx
                                    && v.sustaining
                                    && !v.held
                                    && !v.sostenuto
                                {
                                    v.trigger_release();
                                }
                            }
                        }
                    }
                    66 => {
                        let down = d2 >= 64;
                        if self.channels[ch_idx].sostenuto != down {
                            self.channels[ch_idx].sostenuto = down;
                            for v in &mut self.voices {
                                if v.active && v.channel as usize == ch_idx {
                                    if down {
                                        if v.held {
                                            v.sostenuto = true;
                                        }
                                    } else if v.sostenuto {
                                        v.sostenuto = false;
                                        if !v.held && !v.sustaining {
                                            v.trigger_release();
                                        }
                                    }
                                }
                            }
                        }
                    }
                    67 => self.channels[ch_idx].soft = d2 >= 64,
                    74 => {
                        self.channels[ch_idx].brightness =
                            ((d2 as f32 - 64.0) / 63.0).clamp(-1.0, 1.0);
                    }
                    100 => self.channels[ch_idx].rpn[1] = d2,
                    101 => self.channels[ch_idx].rpn[0] = d2,
                    120 => {
                        // All Sound Off
                        for v in &mut self.voices {
                            if v.channel as usize == ch_idx {
                                v.active = false;
                                v.held = false;
                                v.sustaining = false;
                                v.sostenuto = false;
                            }
                        }
                    }
                    121 => {
                        // Reset All Controllers
                        self.channels[ch_idx].reset_controllers();
                    }
                    123 => {
                        // All Notes Off
                        for v in &mut self.voices {
                            if v.active && v.channel as usize == ch_idx {
                                v.trigger_release();
                            }
                        }
                    }
                    _ => {}
                }
            }
            0xC0 => {
                // Program Change
                self.channels[ch_idx].program = d1;
            }
            0xD0 => {
                // Channel Aftertouch
                self.channels[ch_idx].aftertouch = d1 as f32 / 127.0;
            }
            0xE0 => {
                // Pitch Bend (14-bit signed around 8192)
                let raw = ((d2 as i32) << 7) | (d1 as i32);
                self.channels[ch_idx].pitch_bend = ((raw - 8192) as f32 / 8192.0).clamp(-1.0, 1.0);
            }
            _ => {}
        }
    }

    /// Update normalized macro knobs (`0..=1`), panel root key, and host BPM.
    pub fn update(&mut self, knobs: [f32; 4], key: u8, bpm: f32) {
        let defaults = default_knobs_for_id(self.id);
        for i in 0..4 {
            let k = knobs[i];
            self.knobs_target[i] = if k.is_finite() {
                k.clamp(0.0, 1.0)
            } else {
                defaults[i]
            };
        }
        self.key = key.min(127);
        self.bpm = if bpm.is_finite() {
            bpm.clamp(20.0, 300.0)
        } else {
            120.0
        };
    }

    /// Render one true-stereo OPL3 audio frame (`[L, R]`), guaranteed finite in `[-1.0, 1.0]`.
    pub fn tick(&mut self, _input: [f32; 2]) -> [f32; 2] {
        // Smooth macro knobs with sample-rate-independent 1-pole slew (~12 ms)
        let smooth_alpha = 1.0 - (-85.0 * self.inv_sr).exp();
        for i in 0..4 {
            self.knobs_smooth[i] += smooth_alpha * (self.knobs_target[i] - self.knobs_smooth[i]);
        }
        let macros = MacroTargets::from_device_knobs(self.id, self.knobs_smooth);

        // Advance global YMF262 AM (tremolo) and VIB (vibrato) LFOs
        self.am_phase += OPL3_AM_LFO_HZ * self.inv_sr;
        if self.am_phase >= 1.0 {
            self.am_phase -= self.am_phase.floor();
        }
        let am_tri = if self.am_phase < 0.5 {
            self.am_phase * 2.0
        } else {
            (1.0 - self.am_phase) * 2.0
        };
        let am_depth_db = if self.bank.deep_tremolo { 4.8 } else { 1.0 };
        let am_db = am_tri * am_depth_db;

        self.vib_phase += OPL3_VIB_LFO_HZ * self.inv_sr;
        if self.vib_phase >= 1.0 {
            self.vib_phase -= self.vib_phase.floor();
        }
        let vib_depth_semi = if self.bank.deep_vibrato { 0.14 } else { 0.07 };
        let vib_semi = (self.vib_phase * TAU).sin() * vib_depth_semi;

        // Advance OPL3 23-bit LFSR noise generator locked to OPL3 native clock rate
        self.lfsr_accum += OPL3_NATIVE_RATE * self.inv_sr;
        let steps = (self.lfsr_accum as u32).min(16);
        self.lfsr_accum -= steps as f32;
        for _ in 0..steps {
            self.lfsr_bit = step_opl3_lfsr(&mut self.lfsr_state);
        }

        // Sum all active voices
        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;
        let vol_model = self.bank.volume_model;
        let inv_sr = self.inv_sr;
        let noise_bit = self.lfsr_bit;

        for voice in &mut self.voices {
            if voice.active {
                let ch = &self.channels[voice.channel as usize & 0x0F];
                let [vl, vr] =
                    voice.tick(ch, &macros, vol_model, am_db, vib_semi, noise_bit, inv_sr);
                sum_l += vl;
                sum_r += vr;
            }
        }

        // Headroom scaling for polyphonic OPL3 mix
        let mut out_l = sum_l * 0.34;
        let mut out_r = sum_r * 0.34;

        // Subtle right-channel 1st-order allpass phase decorrelation (zero cross-bleed on hard pan)
        let ap_coeff = 0.12 * macros.stereo_spread;
        let ap_y = -ap_coeff * out_r + self.ap_x1 + ap_coeff * self.ap_y1;
        self.ap_x1 = out_r;
        self.ap_y1 = if ap_y.is_finite() { ap_y } else { 0.0 };
        out_r = self.ap_y1;

        // Output tone filter (steered by Brass macro; transparent when open)
        let cutoff = macros.tone_cutoff_hz.clamp(250.0, self.rate * 0.45);
        let lp_a = 1.0 - (-TAU * cutoff * self.inv_sr).exp();
        self.lp_state[0] += lp_a * (out_l - self.lp_state[0]);
        self.lp_state[1] += lp_a * (out_r - self.lp_state[1]);
        out_l = self.lp_state[0];
        out_r = self.lp_state[1];

        // Independent L/R DC blockers (~12 Hz high-pass)
        let dc_r = (-TAU * 12.0 * self.inv_sr).exp();
        let yl = out_l - self.dc_x1[0] + dc_r * self.dc_y1[0];
        self.dc_x1[0] = out_l;
        self.dc_y1[0] = if yl.is_finite() { yl } else { 0.0 };

        let yr = out_r - self.dc_x1[1] + dc_r * self.dc_y1[1];
        self.dc_x1[1] = out_r;
        self.dc_y1[1] = if yr.is_finite() { yr } else { 0.0 };

        // Smooth soft-limiter guaranteeing finite output in [-1.0, 1.0]
        [soft_clip(self.dc_y1[0]), soft_clip(self.dc_y1[1])]
    }

    /// Clear all active voices, envelopes, LFO/LFSR phases, filters, and controllers without I/O
    /// or heap allocation.
    pub fn reset(&mut self) {
        self.age_counter = 0;
        self.am_phase = 0.0;
        self.vib_phase = 0.0;
        self.lfsr_state = 0x0001_0001;
        self.lfsr_accum = 0.0;
        self.lfsr_bit = false;
        self.knobs_smooth = self.knobs_target;
        for ch in &mut self.channels {
            *ch = ChannelState::new(self.default_program);
        }
        for (i, v) in self.voices.iter_mut().enumerate() {
            *v = Voice::inactive(i);
        }
        self.lp_state = [0.0; 2];
        self.ap_x1 = 0.0;
        self.ap_y1 = 0.0;
        self.dc_x1 = [0.0; 2];
        self.dc_y1 = [0.0; 2];
        self.select_program(0);
    }

    fn allocate_voice(&self) -> usize {
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        let mut pick = 0usize;
        for i in 1..MAX_VOICES {
            let cand = &self.voices[i];
            let best = &self.voices[pick];
            let cand_released = !cand.held && !cand.sustaining && !cand.sostenuto;
            let best_released = !best.held && !best.sustaining && !best.sostenuto;
            if (cand_released, best.age) > (best_released, cand.age) {
                pick = i;
            }
        }
        pick
    }

    fn resolve_instrument(&self, ch_idx: usize, note: u8) -> (InstrumentPatch, bool) {
        // Single-instrument OPLI always plays its single patch on any channel
        if self.bank.is_opli {
            if self.bank.opli_is_percussion {
                if let Some(b) = self.bank.percussion_banks.first()
                    && let Some(&p) = b.patches.first()
                {
                    return (p, true);
                }
            } else if let Some(b) = self.bank.melodic_banks.first()
                && let Some(&p) = b.patches.first()
            {
                return (p, false);
            }
            return (InstrumentPatch::BLANK, false);
        }

        let ch = &self.channels[ch_idx & 0x0F];
        let want_perc = ch_idx == 9 || self.bank.melodic_banks.is_empty();
        if want_perc && !self.bank.percussion_banks.is_empty() {
            let bank = select_bank(&self.bank.percussion_banks, ch.bank_msb, ch.bank_lsb);
            let idx = (note as usize).min(bank.patches.len().saturating_sub(1));
            return (bank.patches[idx], true);
        }
        if !self.bank.melodic_banks.is_empty() {
            let bank = select_bank(&self.bank.melodic_banks, ch.bank_msb, ch.bank_lsb);
            let idx = (ch.program as usize).min(bank.patches.len().saturating_sub(1));
            return (bank.patches[idx], false);
        }
        (InstrumentPatch::BLANK, false)
    }
}

fn select_bank(banks: &[OplBank], msb: u8, lsb: u8) -> &OplBank {
    // 1. Exact (MSB, LSB) match
    if let Some(b) = banks.iter().find(|b| b.msb == msb && b.lsb == lsb) {
        return b;
    }
    // 2. Fallback: matching MSB with LSB=0
    if let Some(b) = banks.iter().find(|b| b.msb == msb && b.lsb == 0) {
        return b;
    }
    // 3. Fallback: any bank with matching MSB
    if let Some(b) = banks.iter().find(|b| b.msb == msb) {
        return b;
    }
    // 4. Default to first bank
    &banks[0]
}

fn find_default_melodic_program(bank: &BankData) -> u8 {
    if bank.is_opli {
        return 0;
    }
    if let Some(b0) = bank.melodic_banks.first() {
        if b0.patches.first().is_some_and(|p| !p.is_blank()) {
            return 0;
        }
        for (i, p) in b0.patches.iter().enumerate() {
            if !p.is_blank() {
                return i as u8;
            }
        }
    }
    0
}

#[inline]
fn soft_clip(x: f32) -> f32 {
    if !x.is_finite() {
        0.0
    } else if x.abs() <= 0.85 {
        x
    } else {
        x.tanh().clamp(-1.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_file_traits<T: Clone + Send + Sync>() {}
    fn assert_player_traits<T: Send>() {}

    fn make_2op_patch(
        fb: u8,
        cnt: u8,
        mod_tl: u8,
        car_tl: u8,
        mod_ws: u8,
        car_ws: u8,
        mod_mult: u8,
        car_mult: u8,
        sustaining: bool,
    ) -> InstrumentPatch {
        let egt = if sustaining { 0x20 } else { 0x00 };
        InstrumentPatch {
            note_offset1: 0,
            note_offset2: 0,
            velocity_offset: 0,
            second_voice_detune: 0,
            percussion_key_number: 0,
            inst_flags: 0,
            fb_conn1: ((fb & 0x07) << 1) | (cnt & 0x01),
            fb_conn2: 0,
            ops: [
                // ops[0] = Carrier 1
                OpParams {
                    avekm: egt | (car_mult & 0x0F),
                    ksl_tl: car_tl & 0x3F,
                    atdec: 0xF3,
                    susrel: 0x26,
                    waveform: car_ws & 0x07,
                },
                // ops[1] = Modulator 1
                OpParams {
                    avekm: egt | (mod_mult & 0x0F),
                    ksl_tl: mod_tl & 0x3F,
                    atdec: 0xF4,
                    susrel: 0x36,
                    waveform: mod_ws & 0x07,
                },
                OpParams::SILENT,
                OpParams::SILENT,
            ],
            delay_on_ms: 0,
            delay_off_ms: 0,
        }
    }

    fn make_4op_patch(cnt1: u8, cnt2: u8, fb1: u8) -> InstrumentPatch {
        InstrumentPatch {
            note_offset1: 0,
            note_offset2: 0,
            velocity_offset: 0,
            second_voice_detune: 0,
            percussion_key_number: 0,
            inst_flags: FLAG_IS_4OP,
            fb_conn1: ((fb1 & 0x07) << 1) | (cnt1 & 0x01),
            fb_conn2: cnt2 & 0x01,
            ops: [
                // ops[0] = Op2 (Car1)
                OpParams {
                    avekm: 0x22,
                    ksl_tl: 12,
                    atdec: 0xF3,
                    susrel: 0x26,
                    waveform: 0,
                },
                // ops[1] = Op1 (Mod1, carries FB1)
                OpParams {
                    avekm: 0x21,
                    ksl_tl: 16,
                    atdec: 0xF4,
                    susrel: 0x26,
                    waveform: 1,
                },
                // ops[2] = Op4 (Car2)
                OpParams {
                    avekm: 0x21,
                    ksl_tl: 4,
                    atdec: 0xF2,
                    susrel: 0x15,
                    waveform: 0,
                },
                // ops[3] = Op3 (Mod2)
                OpParams {
                    avekm: 0x23,
                    ksl_tl: 14,
                    atdec: 0xF3,
                    susrel: 0x25,
                    waveform: 4,
                },
            ],
            delay_on_ms: 120,
            delay_off_ms: 240,
        }
    }

    fn make_pseudo_4op_patch(detune: i8, offset2: i16) -> InstrumentPatch {
        let mut p = make_4op_patch(0, 0, 4);
        p.inst_flags = FLAG_IS_4OP | FLAG_IS_PSEUDO_4OP; // 0x03 standard WOPL flag
        p.note_offset2 = offset2;
        p.second_voice_detune = detune;
        p.fb_conn2 = (3 << 1) | 1;
        p
    }

    fn build_synthetic_opli(
        version: u16,
        is_perc: bool,
        name: &str,
        patch: &InstrumentPatch,
    ) -> Vec<u8> {
        let mut out = vec![0u8; OPLI_FILE_LEN];
        out[0..11].copy_from_slice(WOPL_INST_MAGIC);
        out[11..13].copy_from_slice(&version.to_le_bytes());
        out[13] = if is_perc { 1 } else { 0 };
        encode_wopl_entry(patch, name, false, &mut out[14..76]);
        out
    }

    fn build_synthetic_wopl(
        version: u16,
        deep_trem: bool,
        deep_vib: bool,
        vol_model: u8,
        melodic: &[(&str, u8, u8, &[InstrumentPatch])],
        percussion: &[(&str, u8, u8, &[InstrumentPatch])],
    ) -> Vec<u8> {
        let entry_len = if version >= 3 {
            WOPL_ENTRY_V3_LEN
        } else {
            WOPL_ENTRY_V1_LEN
        };
        let mut out = Vec::new();
        out.extend_from_slice(WOPL_BANK_MAGIC);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&(melodic.len() as u16).to_be_bytes());
        out.extend_from_slice(&(percussion.len() as u16).to_be_bytes());
        let gflags = (if deep_trem { 1 } else { 0 }) | (if deep_vib { 2 } else { 0 });
        out.push(gflags);
        out.push(vol_model);

        if version >= 2 {
            for &(name, lsb, msb, _) in melodic.iter().chain(percussion.iter()) {
                let mut meta = [0u8; 34];
                let nb = name.as_bytes();
                let n = nb.len().min(31);
                meta[..n].copy_from_slice(&nb[..n]);
                meta[32] = lsb;
                meta[33] = msb;
                out.extend_from_slice(&meta);
            }
        }

        let mut entry = vec![0u8; entry_len];
        for &(bname, _, _, patches) in melodic.iter().chain(percussion.iter()) {
            for i in 0..INSTRUMENTS_PER_BANK {
                let patch = patches.get(i).copied().unwrap_or(InstrumentPatch::BLANK);
                let iname = if patch.is_blank() {
                    String::new()
                } else {
                    format!("{bname} #{i}")
                };
                encode_wopl_entry(&patch, &iname, version >= 3, &mut entry);
                out.extend_from_slice(&entry);
            }
        }
        out
    }

    fn render_rms(player: &mut Player, frames: usize) -> (f32, f32, f32) {
        let mut sl = 0.0f64;
        let mut sr = 0.0f64;
        let mut max_side = 0.0f32;
        for _ in 0..frames {
            let [l, r] = player.tick([0.0, 0.0]);
            assert!(l.is_finite() && r.is_finite());
            assert!(l.abs() <= 1.0 && r.abs() <= 1.0);
            sl += (l as f64) * (l as f64);
            sr += (r as f64) * (r as f64);
            max_side = max_side.max((l - r).abs());
        }
        (
            (sl / frames as f64).sqrt() as f32,
            (sr / frames as f64).sqrt() as f32,
            max_side,
        )
    }

    #[test]
    fn public_traits_and_ymf262_equations() {
        assert_file_traits::<File>();
        assert_player_traits::<Player>();

        // Verify all 8 YMF262 waveforms are bounded and distinct
        let mut sigs = [[0.0f32; 8]; 8];
        for ws in 0..8u8 {
            for k in 0..8usize {
                let p = (k as f32 + 0.37) / 8.0;
                let y = opl3_waveform(ws, p);
                assert!(y.is_finite() && y.abs() <= 1.0001);
                sigs[ws as usize][k] = y;
            }
        }
        for i in 0..8 {
            for j in (i + 1)..8 {
                let diff: f32 = sigs[i]
                    .iter()
                    .zip(&sigs[j])
                    .map(|(a, b)| (a - b).abs())
                    .sum();
                assert!(diff > 0.1, "waveforms {i} and {j} must be distinct");
            }
        }

        // Verify YMF262 KSL bit swap (01 = 3.0 dB/oct > 10 = 1.5 dB/oct, 11 = 6.0 dB/oct)
        let ksl_0 = opl3_ksl_atten_db(0, 6, 512);
        let ksl_1 = opl3_ksl_atten_db(1, 6, 512);
        let ksl_2 = opl3_ksl_atten_db(2, 6, 512);
        let ksl_3 = opl3_ksl_atten_db(3, 6, 512);
        assert_eq!(ksl_0, 0.0);
        assert!((ksl_1 - 18.0).abs() < 1e-4);
        assert!((ksl_2 - 9.0).abs() < 1e-4);
        assert!((ksl_3 - 36.0).abs() < 1e-4);

        // Verify exact 6 dB/octave drop between block 6 and block 5 at KSL=3
        let ksl_3_b5 = opl3_ksl_atten_db(3, 5, 512);
        assert!((ksl_3 - ksl_3_b5 - 6.0).abs() < 1e-4);

        // Verify SL=15 -> 93 dB hardware rule
        assert_eq!(opl3_sl_to_db(0), 0.0);
        assert_eq!(opl3_sl_to_db(14), 42.0);
        assert_eq!(opl3_sl_to_db(15), 93.0);

        // Verify block/fnum round-trip accuracy for A4 = 440 Hz
        let (blk, fnum) = hz_to_opl3_block_fnum(440.0);
        let reconstructed = (fnum as f32) * OPL3_NATIVE_RATE / (1u32 << (20 - blk)) as f32;
        assert!((reconstructed - 440.0).abs() < 1.0);

        // Verify 23-bit LFSR produces non-trivial pseudorandom bits
        let mut lfsr = 0x0001_0001u32;
        let mut ones = 0usize;
        for _ in 0..1024 {
            if step_opl3_lfsr(&mut lfsr) {
                ones += 1;
            }
        }
        assert!(ones > 200 && ones < 800);
    }

    #[test]
    fn wopl_v1_v2_v3_and_opli_roundtrip_and_validation() {
        let p_brass = make_2op_patch(5, 0, 14, 4, 0, 0, 1, 1, true);
        let p_4op = make_4op_patch(0, 1, 4);
        let p_pseudo = make_pseudo_4op_patch(16, 12);

        // 1. OPLI melodic & percussion
        for &(ver, is_perc) in &[(1u16, false), (2u16, true), (3u16, false)] {
            let raw = build_synthetic_opli(ver, is_perc, "Synth Horn", &p_brass);
            let f = File::decode(10, &raw).expect("valid OPLI must decode");
            assert_eq!(f.title(), "Synth Horn");
            let enc = f.encode();
            let f2 = File::decode(10, &enc).expect("OPLB roundtrip must decode");
            assert_eq!(f2.title(), "Synth Horn");
            assert_eq!(f2.inner.is_opli, true);
            assert_eq!(f2.inner.opli_is_percussion, is_perc);
        }

        // 2. WOPL v1, v2, v3 with multiple banks & percussion
        let mut perc_bd = make_2op_patch(2, 0, 10, 2, 0, 0, 1, 1, false);
        perc_bd.percussion_key_number = 36;
        perc_bd.inst_flags = 1 << FLAG_RHYTHM_SHIFT;
        let mut perc_sd = make_2op_patch(0, 0, 20, 2, 0, 0, 1, 1, false);
        perc_sd.percussion_key_number = 48;
        perc_sd.inst_flags = 2 << FLAG_RHYTHM_SHIFT;

        for ver in [1u16, 2, 3] {
            let raw = build_synthetic_wopl(
                ver,
                true,
                true,
                2,
                &[
                    ("GM Main", 0, 0, &[p_brass, p_4op, p_pseudo]),
                    ("GS Alt", 3, 1, &[p_pseudo, p_brass]),
                ],
                &[("Standard Kit", 0, 0, &[perc_bd, perc_sd])],
            );
            let f = File::decode(10, &raw).expect("valid WOPL must decode");
            assert!(f.inner.deep_tremolo && f.inner.deep_vibrato);
            assert_eq!(f.inner.volume_model, 2);
            assert_eq!(f.inner.melodic_banks.len(), 2);
            assert_eq!(f.inner.percussion_banks.len(), 1);
            if ver >= 2 {
                assert_eq!(f.inner.melodic_banks[1].msb, 1);
                assert_eq!(f.inner.melodic_banks[1].lsb, 3);
            }
            if ver >= 3 {
                assert_eq!(f.inner.melodic_banks[0].patches[1].delay_on_ms, 120);
                assert_eq!(f.inner.melodic_banks[0].patches[1].delay_off_ms, 240);
            }
            let enc = f.encode();
            let f2 = File::decode(10, &enc).expect("WOPL OPLB roundtrip");
            assert_eq!(
                f2.inner.melodic_banks[0].patches[1],
                f.inner.melodic_banks[0].patches[1]
            );
            assert_eq!(
                f2.inner.melodic_banks[0].patches[2],
                f.inner.melodic_banks[0].patches[2]
            );

            // Corrupt CRC must fail
            let mut bad_crc = enc.clone();
            let last = bad_crc.len() - 1;
            bad_crc[last] ^= 0x55;
            assert!(File::decode(10, &bad_crc).is_err());
        }

        // 3. Invalid payloads & sample rates rejected cleanly
        assert!(File::decode(10, &[]).is_err());
        assert!(File::decode(10, b"NOT_AN_OPL_FILE").is_err());
        assert!(File::decode(10, b"WOPL3-INST\0\x02\x00\x00short").is_err());
        let mut bad_ver = build_synthetic_opli(9, false, "Bad", &p_brass);
        assert!(File::decode(10, &bad_ver).is_err());
        bad_ver[11] = 2;
        bad_ver[13] = 9; // invalid perc flag
        assert!(File::decode(10, &bad_ver).is_err());

        let ok = File::decode(10, &build_synthetic_opli(2, false, "OK", &p_brass)).unwrap();
        assert!(ok.prepare(10, 7999.0).is_err());
        assert!(ok.prepare(10, 384001.0).is_err());
        assert!(ok.prepare(10, f32::NAN).is_err());
        assert!(ok.prepare(10, 8000.0).is_ok());
        assert!(ok.prepare(10, 48000.0).is_ok());
        assert!(ok.prepare(10, 384000.0).is_ok());
    }

    #[test]
    fn synthesis_modes_2op_4op_pseudo4op_percussion_and_rhythm() {
        let p_2op_fm = make_2op_patch(4, 0, 12, 4, 0, 0, 2, 1, true);
        let p_2op_am = make_2op_patch(2, 1, 8, 4, 2, 6, 1, 2, true);
        let p_4op_fmfm = make_4op_patch(0, 0, 4);
        let p_4op_fmam = make_4op_patch(0, 1, 3);
        let p_4op_amfm = make_4op_patch(1, 0, 2);
        let p_4op_amam = make_4op_patch(1, 1, 1);
        let p_pseudo = make_pseudo_4op_patch(18, 0);
        let p_blank = InstrumentPatch::BLANK;

        let mut perc = vec![InstrumentPatch::BLANK; 128];
        for (idx, rtype) in [(36usize, 1u8), (38, 2), (45, 3), (49, 4), (42, 5)] {
            let mut d = make_2op_patch(2, 0, 12, 2, 0, 0, 1, 1, false);
            d.percussion_key_number = idx as u8;
            d.inst_flags = rtype << FLAG_RHYTHM_SHIFT;
            perc[idx] = d;
        }

        let raw = build_synthetic_wopl(
            3,
            true,
            true,
            0,
            &[(
                "Modes",
                0,
                0,
                &[
                    p_2op_fm, p_2op_am, p_4op_fmfm, p_4op_fmam, p_4op_amfm, p_4op_amam, p_pseudo,
                    p_blank,
                ],
            )],
            &[("Kit", 0, 0, &perc)],
        );
        let file = File::decode(10, &raw).unwrap();
        let mut player = file.prepare(10, 48_000.0).unwrap();

        // All 7 active melodic programs must render audible stereo audio; program 7 (blank) must stay silent
        for prog in 0..8u8 {
            player.reset();
            player.midi([0xC0, prog, 0]);
            player.midi([0x90, 60, 110]);
            let (rms_l, rms_r, side) = render_rms(&mut player, 4096);
            if prog == 7 {
                assert_eq!(rms_l, 0.0, "blank instrument must stay silent");
                assert_eq!(rms_r, 0.0, "blank instrument must stay silent");
            } else {
                assert!(
                    rms_l > 0.01 && rms_r > 0.01,
                    "prog {prog} silent: {rms_l}, {rms_r}"
                );
                assert!(side > 1e-4, "prog {prog} must be true stereo");
            }
        }

        // All 5 rhythm-mode percussion drums on GM channel 10 (index 9) must render distinct audio
        for &note in &[36u8, 38, 45, 49, 42] {
            player.reset();
            player.midi([0x99, note, 115]);
            let (rms_l, rms_r, _) = render_rms(&mut player, 2048);
            assert!(
                rms_l > 0.005 && rms_r > 0.005,
                "percussion note {note} silent: {rms_l}, {rms_r}"
            );
        }
    }

    #[test]
    fn midi_banks_expression_stereo_pan_sustain_and_device10_macros() {
        let p_low = make_2op_patch(3, 0, 16, 4, 0, 0, 1, 1, true);
        let p_high = make_2op_patch(6, 0, 6, 4, 5, 7, 3, 2, true);
        let raw = build_synthetic_wopl(
            3,
            false,
            false,
            1,
            &[("Bank A", 0, 0, &[p_low]), ("Bank B", 5, 2, &[p_high])],
            &[],
        );
        let file = File::decode(10, &raw).unwrap();
        let mut player = file.prepare(10, 48_000.0).unwrap();

        // Hard left pan (CC10=0) vs hard right pan (CC10=127)
        player.midi([0xB0, 10, 0]);
        player.midi([0x90, 60, 110]);
        let (l_left, r_left, _) = render_rms(&mut player, 2048);
        assert!(
            l_left > 0.02 && r_left < 1e-4,
            "hard left pan failed: L={l_left} R={r_left}"
        );

        player.reset();
        player.midi([0xB0, 10, 127]);
        player.midi([0x90, 60, 110]);
        let (l_right, r_right, _) = render_rms(&mut player, 2048);
        assert!(
            r_right > 0.02 && l_right < 1e-4,
            "hard right pan failed: L={l_right} R={r_right}"
        );

        // Expression CC11 attenuates cleanly
        player.reset();
        player.midi([0xB0, 11, 127]);
        player.midi([0x90, 60, 110]);
        let (rms_loud, _, _) = render_rms(&mut player, 2048);

        player.reset();
        player.midi([0xB0, 11, 32]);
        player.midi([0x90, 60, 110]);
        let (rms_quiet, _, _) = render_rms(&mut player, 2048);
        assert!(rms_loud > rms_quiet * 2.0, "CC11 expression must attenuate");

        // Bank Select (MSB=2, LSB=5) selects Bank B with different timbre
        player.reset();
        player.midi([0x90, 60, 110]);
        let buf_a: Vec<[f32; 2]> = (0..1024).map(|_| player.tick([0.0, 0.0])).collect();

        player.reset();
        player.midi([0xB0, 0, 2]);
        player.midi([0xB0, 32, 5]);
        player.midi([0xC0, 0, 0]);
        player.midi([0x90, 60, 110]);
        let buf_b: Vec<[f32; 2]> = (0..1024).map(|_| player.tick([0.0, 0.0])).collect();
        let diff_banks: f32 = buf_a
            .iter()
            .zip(&buf_b)
            .map(|(a, b)| (a[0] - b[0]).abs())
            .sum();
        assert!(
            diff_banks > 5.0,
            "Bank Select MSB/LSB must change patch timbre"
        );

        // Sustain pedal holds after Note Off until released
        player.reset();
        player.midi([0xB0, 64, 127]);
        player.midi([0x90, 60, 110]);
        let _ = render_rms(&mut player, 1024);
        player.midi([0x80, 60, 0]);
        let (rms_sustained, _, _) = render_rms(&mut player, 2048);
        assert!(rms_sustained > 0.01, "sustain pedal must hold note");
        player.midi([0xB0, 64, 0]);
        let _ = render_rms(&mut player, 24000);
        let (rms_after, _, _) = render_rms(&mut player, 2048);
        assert!(
            rms_after < rms_sustained * 0.2,
            "releasing sustain must let note decay"
        );

        // All 4 #010 ADLplug knobs (Ratio, Index, Feedback, Brass) measurably alter output
        let base_knobs = DEVICE_10_DEFAULT_KNOBS;
        let render_with = |knobs: [f32; 4]| -> Vec<[f32; 2]> {
            let mut p = file.prepare(10, 48_000.0).unwrap();
            p.update(knobs, DEVICE_10_DEFAULT_KEY, 120.0);
            // Settle smoother
            for _ in 0..1024 {
                let _ = p.tick([0.0, 0.0]);
            }
            p.midi([0x90, 59, 110]);
            (0..2048).map(|_| p.tick([0.0, 0.0])).collect()
        };
        let baseline = render_with(base_knobs);
        for knob_idx in 0..4 {
            let mut mod_k = base_knobs;
            mod_k[knob_idx] = if base_knobs[knob_idx] < 0.5 {
                0.92
            } else {
                0.08
            };
            let varied = render_with(mod_k);
            let delta: f32 = baseline
                .iter()
                .zip(&varied)
                .map(|(a, b)| (a[0] - b[0]).abs() + (a[1] - b[1]).abs())
                .sum();
            assert!(
                delta > 1.0,
                "device #010 knob {knob_idx} had insufficient effect (delta={delta})"
            );
        }
    }

    #[test]
    fn opl3_stereo_mask_fixed_note_egt_pitchbend_and_volume_models() {
        // 1. OPL3 0xC0 stereo channel mask: 0x10 = Left only, 0x20 = Right only
        let mut p_left = make_2op_patch(3, 0, 12, 4, 0, 0, 1, 1, true);
        p_left.fb_conn1 |= 0x10;
        let mut p_right = make_2op_patch(3, 0, 12, 4, 0, 0, 1, 1, true);
        p_right.fb_conn1 |= 0x20;
        // 2. Non-sustaining (EGT=0) percussive patch must auto-release even while key is held
        let mut p_perc_egt = make_2op_patch(2, 0, 14, 4, 0, 0, 1, 1, false);
        p_perc_egt.ops[0].atdec = 0xFA; // fast decay
        p_perc_egt.ops[0].susrel = 0xAA; // high SL + fast RR
        // 3. Fixed-note melodic patch (FLAG_FIXED_NOTE = 0x40)
        let mut p_fixed = make_2op_patch(0, 0, 63, 4, 0, 0, 1, 1, true);
        p_fixed.inst_flags = FLAG_FIXED_NOTE;
        p_fixed.percussion_key_number = 69; // Always A4 regardless of MIDI note

        let raw = build_synthetic_wopl(
            3,
            false,
            false,
            0,
            &[("Special", 0, 0, &[p_left, p_right, p_perc_egt, p_fixed])],
            &[],
        );
        let file = File::decode(10, &raw).unwrap();
        let mut player = file.prepare(10, 48_000.0).unwrap();

        // Hard 0xC0 left-only
        player.midi([0xC0, 0, 0]);
        player.midi([0x90, 60, 110]);
        let (ll, lr, _) = render_rms(&mut player, 2048);
        assert!(
            ll > 0.01 && lr < 1e-6,
            "0x10 left-only mask failed: L={ll} R={lr}"
        );

        // Hard 0xC0 right-only
        player.reset();
        player.midi([0xC0, 1, 0]);
        player.midi([0x90, 60, 110]);
        let (rl, rr, _) = render_rms(&mut player, 2048);
        assert!(
            rr > 0.01 && rl < 1e-6,
            "0x20 right-only mask failed: L={rl} R={rr}"
        );

        // EGT=0 auto-releases without Note Off
        player.reset();
        player.midi([0xC0, 2, 0]);
        player.midi([0x90, 60, 110]);
        let (early_l, _, _) = render_rms(&mut player, 1024);
        let _ = render_rms(&mut player, 24_000);
        let (late_l, _, _) = render_rms(&mut player, 1024);
        assert!(
            early_l > 0.01 && late_l < early_l * 0.05,
            "EGT=0 non-sustaining patch must auto-release while held (early={early_l}, late={late_l})"
        );

        // Fixed note (0x40) produces identical pitch for MIDI 48 and MIDI 72
        player.reset();
        player.midi([0xC0, 3, 0]);
        player.midi([0x90, 48, 110]);
        let fixed_a: Vec<[f32; 2]> = (0..1024).map(|_| player.tick([0.0, 0.0])).collect();
        player.reset();
        player.midi([0xC0, 3, 0]);
        player.midi([0x90, 72, 110]);
        let fixed_b: Vec<[f32; 2]> = (0..1024).map(|_| player.tick([0.0, 0.0])).collect();
        assert_eq!(
            fixed_a, fixed_b,
            "FLAG_FIXED_NOTE must lock pitch to percussion_key_number"
        );

        // RPN 0/0 Pitch Bend Range + Pitch Bend + All Sound Off
        player.reset();
        player.midi([0xC0, 0, 0]);
        player.midi([0xB0, 101, 0]);
        player.midi([0xB0, 100, 0]);
        player.midi([0xB0, 6, 12]); // +-12 semitones
        player.midi([0xE0, 0x7F, 0x7F]); // full up bend
        player.midi([0x90, 60, 110]);
        let bent: Vec<[f32; 2]> = (0..1024).map(|_| player.tick([0.0, 0.0])).collect();
        player.reset();
        player.midi([0xC0, 0, 0]);
        player.midi([0x90, 60, 110]);
        let unbent: Vec<[f32; 2]> = (0..1024).map(|_| player.tick([0.0, 0.0])).collect();
        let bend_diff: f32 = bent
            .iter()
            .zip(&unbent)
            .map(|(a, b)| (a[0] - b[0]).abs())
            .sum();
        assert!(bend_diff > 10.0, "Pitch Bend must shift voice pitch");

        // All Sound Off (CC120) immediately silences active voices
        player.midi([0xB0, 120, 0]);
        assert!(
            player.voices.iter().all(|v| !v.active),
            "CC120 must immediately deactivate all voices on channel 0"
        );
        let _ = render_rms(&mut player, 4096); // flush 12 Hz DC blocker tail
        let (sil_l, sil_r, _) = render_rms(&mut player, 512);
        assert!(
            sil_l < 1e-4 && sil_r < 1e-4,
            "CC120 All Sound Off must silence voices (L={sil_l}, R={sil_r})"
        );

        // All 14 WOPL volume scaling models (0..=13) are monotonic & finite
        for model in 0..=13u8 {
            let att_hi = volume_model_atten_db(model, 1.0);
            let att_mid = volume_model_atten_db(model, 0.5);
            let att_lo = volume_model_atten_db(model, 0.1);
            assert!(att_hi.is_finite() && att_mid.is_finite() && att_lo.is_finite());
            assert!(
                att_hi <= att_mid && att_mid < att_lo,
                "volume model {model} must be monotonically attenuating"
            );
        }
    }
}
