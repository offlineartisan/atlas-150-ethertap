//! Native pure-Rust Yamaha DX7 `.syx` patch bank importer and 6-operator stereo FM voice engine.
//!
//! Supports single-voice (`VCED`, 163 bytes) and 32-voice bulk (`VMEM`, 4104 bytes) DX7 System
//! Exclusive files (including concatenated multi-message banks up to 128 MiB) with strict framing,
//! 7-bit data validation, and 7-bit two's-complement checksum verification.
//!
//! Real-time playback (`Player::midi`, `Player::update`, `Player::tick`, `Player::reset`) uses
//! fixed-size voice and channel arrays with zero heap allocation, zero locks, zero I/O, and
//! sample-rate-independent DSP across 8 kHz to 384 kHz.

use std::{
    f32::consts::{FRAC_PI_2, PI, TAU},
    fs,
    io::Read,
    path::Path,
    sync::Arc,
};

const MAX_PAYLOAD_BYTES: usize = 128 * 1024 * 1024;
const MAX_PATCHES: usize = 4096;
const MAX_VOICES: usize = 16;
const NUM_OPS: usize = 6;

const SYSEX_START: u8 = 0xF0;
const SYSEX_END: u8 = 0xF7;
const YAMAHA_ID: u8 = 0x43;
const FORMAT_VCED_1: u8 = 0x00;
const FORMAT_VMEM_32: u8 = 0x09;
const VCED_DATA_LEN: usize = 155;
const VMEM_VOICE_LEN: usize = 128;
const VMEM_DATA_LEN: usize = 32 * VMEM_VOICE_LEN;

const ENCODE_MAGIC: &[u8; 4] = b"FMBK";
const ENCODE_VERSION: u8 = 1;
const MAX_TITLE_BYTES: usize = 128;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Immutable, cheaply cloneable (`Arc`-backed) FM patch bank loaded from a DX7 `.syx` file
/// or restored from a self-contained encoded payload.
#[derive(Clone)]
pub struct File {
    inner: Arc<BankData>,
}

struct BankData {
    title: String,
    patches: Vec<VoicePatch>,
}

impl File {
    /// Load and validate a DX7 `.syx` file (or encoded `FMBK` bank payload) from disk.
    /// Reads only on explicit caller selection and never stores the file path in the bank.
    pub fn open(_id: usize, path: &Path) -> Result<Self, String> {
        let mut raw = Vec::new();
        fs::File::open(path)
            .map_err(|e| format!("Failed to open FM bank: {e}"))?
            .take((MAX_PAYLOAD_BYTES + 1) as u64)
            .read_to_end(&mut raw)
            .map_err(|e| format!("Failed to read FM bank: {e}"))?;
        if raw.len() > MAX_PAYLOAD_BYTES {
            return Err("FM bank exceeds 128 MiB limit".into());
        }
        let fallback_title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(sanitize_title)
            .filter(|s| !s.is_empty());
        decode_inner(&raw, fallback_title.as_deref())
    }

    /// Serialize the full patch bank into a self-contained binary payload with CRC-32 integrity.
    /// Never embeds filesystem paths.
    pub fn encode(&self) -> Vec<u8> {
        let title_bytes = self.inner.title.as_bytes();
        let title_len = title_bytes.len().min(MAX_TITLE_BYTES);
        let patch_count = self.inner.patches.len().min(MAX_PATCHES);
        let capacity = 4 + 1 + 1 + 2 + title_len + 4 + patch_count * VMEM_VOICE_LEN + 4;
        let mut out = Vec::with_capacity(capacity);
        out.extend_from_slice(ENCODE_MAGIC);
        out.push(ENCODE_VERSION);
        out.push(0u8);
        out.extend_from_slice(&(title_len as u16).to_le_bytes());
        out.extend_from_slice(&title_bytes[..title_len]);
        out.extend_from_slice(&(patch_count as u32).to_le_bytes());
        for patch in &self.inner.patches[..patch_count] {
            let packed = patch.pack_vmem();
            out.extend_from_slice(&packed);
        }
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decode a previously encoded `File` payload or raw DX7 `.syx` byte slice without I/O.
    pub fn decode(_id: usize, bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_PAYLOAD_BYTES {
            return Err("FM bank payload exceeds 128 MiB limit".into());
        }
        decode_inner(bytes, None)
    }

    /// Prepare a live, allocation-free real-time 6-operator stereo FM player for `id` at `rate`.
    pub fn prepare(&self, id: usize, rate: f32) -> Result<Player, String> {
        if !rate.is_finite() || !(8_000.0..=384_000.0).contains(&rate) {
            return Err(format!("Unsupported sample rate: {rate}"));
        }
        if self.inner.patches.is_empty() {
            return Err("FM bank contains no patches".into());
        }
        Ok(Player::new(Arc::clone(&self.inner), id, rate))
    }

    pub fn program_count(&self) -> usize {
        self.inner.patches.len()
    }
    pub fn program_name(&self, i: usize) -> String {
        self.inner.patches[i].name_string()
    }
    pub fn initial_program(&self) -> usize {
        0
    }
    /// Human-readable title for the loaded patch or bank.
    pub fn title(&self) -> String {
        self.inner.title.clone()
    }
}

fn decode_inner(bytes: &[u8], fallback_title: Option<&str>) -> Result<File, String> {
    if bytes.is_empty() {
        return Err("Empty FM bank payload".into());
    }
    if bytes.starts_with(ENCODE_MAGIC) {
        return decode_fmbk(bytes);
    }
    if bytes[0] == SYSEX_START {
        let patches = parse_syx_stream(bytes)?;
        let title = derive_bank_title(&patches, fallback_title);
        return Ok(File {
            inner: Arc::new(BankData { title, patches }),
        });
    }
    Err("Unrecognized FM bank format (expected DX7 .syx or FMBK payload)".into())
}

fn decode_fmbk(bytes: &[u8]) -> Result<File, String> {
    // Header: 4 magic + 1 ver + 1 flags + 2 title_len + 4 patch_count + 4 crc = 16 min
    if bytes.len() < 16 {
        return Err("Truncated FMBK payload".into());
    }
    if &bytes[0..4] != ENCODE_MAGIC {
        return Err("Invalid FMBK magic".into());
    }
    if bytes[4] != ENCODE_VERSION {
        return Err(format!("Unsupported FMBK version {}", bytes[4]));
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
        return Err("FMBK checksum mismatch".into());
    }
    let title_len = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
    if title_len > MAX_TITLE_BYTES || 8 + title_len + 4 > body_len {
        return Err("Invalid FMBK title length".into());
    }
    let title_raw = std::str::from_utf8(&bytes[8..8 + title_len])
        .map_err(|_| "Invalid UTF-8 in FMBK title".to_string())?;
    let mut off = 8 + title_len;
    let patch_count =
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
    off += 4;
    if patch_count == 0 || patch_count > MAX_PATCHES {
        return Err(format!("Invalid FMBK patch count: {patch_count}"));
    }
    let expected_end = off
        .checked_add(patch_count.saturating_mul(VMEM_VOICE_LEN))
        .ok_or_else(|| "FMBK size overflow".to_string())?;
    if expected_end != body_len {
        return Err("FMBK payload length mismatch".into());
    }
    let mut patches = Vec::with_capacity(patch_count);
    for i in 0..patch_count {
        let start = off + i * VMEM_VOICE_LEN;
        let slice = &bytes[start..start + VMEM_VOICE_LEN];
        if slice.iter().any(|&b| b >= 0x80) {
            return Err(format!("Non-7-bit data byte in encoded voice {}", i + 1));
        }
        patches.push(VoicePatch::unpack_vmem(slice));
    }
    let title = {
        let clean = sanitize_title(title_raw);
        if clean.is_empty() {
            derive_bank_title(&patches, None)
        } else {
            clean
        }
    };
    Ok(File {
        inner: Arc::new(BankData { title, patches }),
    })
}

// ---------------------------------------------------------------------------
// DX7 SysEx Parser (VCED 1-voice & VMEM 32-voice)
// ---------------------------------------------------------------------------

fn dx7_checksum(data: &[u8]) -> u8 {
    let mut sum = 0u8;
    for &b in data {
        sum = sum.wrapping_add(b);
    }
    0u8.wrapping_sub(sum) & 0x7F
}

fn parse_syx_stream(bytes: &[u8]) -> Result<Vec<VoicePatch>, String> {
    let mut patches = Vec::new();
    let mut pos = 0usize;
    let mut msg_index = 0usize;

    while pos < bytes.len() {
        if bytes[pos] != SYSEX_START {
            return Err(format!(
                "Unexpected byte 0x{:02X} at offset {pos} (expected 0xF0)",
                bytes[pos]
            ));
        }
        let rel_end = bytes[pos + 1..]
            .iter()
            .position(|&b| b == SYSEX_END)
            .ok_or_else(|| format!("Unterminated SysEx message at offset {pos}"))?;
        let end = pos + 1 + rel_end;
        let msg = &bytes[pos..=end];
        msg_index += 1;

        parse_single_syx_message(msg, msg_index, &mut patches)?;
        if patches.len() > MAX_PATCHES {
            return Err(format!("Bank exceeds maximum of {MAX_PATCHES} voices"));
        }
        pos = end + 1;
    }

    if patches.is_empty() {
        return Err("SysEx file contains no DX7 voice patches".into());
    }
    Ok(patches)
}

fn parse_single_syx_message(
    msg: &[u8],
    msg_index: usize,
    out: &mut Vec<VoicePatch>,
) -> Result<(), String> {
    // Minimum framing: F0 43 0c fmt msb lsb <data> csum F7 => 8 bytes + data
    if msg.len() < 8 {
        return Err(format!("SysEx message #{msg_index} too short"));
    }
    if msg[0] != SYSEX_START || *msg.last().unwrap_or(&0) != SYSEX_END {
        return Err(format!("SysEx message #{msg_index} missing F0/F7 framing"));
    }
    // Check all interior bytes are 7-bit MIDI data bytes (< 0x80)
    if let Some((i, &bad)) = msg[1..msg.len() - 1]
        .iter()
        .enumerate()
        .find(|&(_, &b)| b >= 0x80)
    {
        return Err(format!(
            "SysEx message #{msg_index} contains non-7-bit byte 0x{bad:02X} at payload offset {}",
            i + 1
        ));
    }
    if msg[1] != YAMAHA_ID {
        return Err(format!(
            "SysEx message #{msg_index} manufacturer ID 0x{:02X} is not Yamaha (0x43)",
            msg[1]
        ));
    }
    let sub_status = (msg[2] >> 4) & 0x07;
    if sub_status != 0 {
        return Err(format!(
            "SysEx message #{msg_index} unsupported sub-status {sub_status} (expected 0)"
        ));
    }
    let format = msg[3];
    let declared_len = ((msg[4] as usize) << 7) | (msg[5] as usize);
    let data = &msg[6..msg.len() - 2];
    let checksum_byte = msg[msg.len() - 2];

    let expected_len = match format {
        FORMAT_VCED_1 => VCED_DATA_LEN,
        FORMAT_VMEM_32 => VMEM_DATA_LEN,
        _ => {
            return Err(format!(
                "SysEx message #{msg_index} unsupported DX7 format 0x{format:02X} (expected 0x00 or 0x09)"
            ));
        }
    };

    if declared_len != expected_len {
        return Err(format!(
            "SysEx message #{msg_index} byte count header {declared_len} does not match expected {expected_len}"
        ));
    }
    if data.len() != expected_len {
        return Err(format!(
            "SysEx message #{msg_index} data length {} does not match expected {expected_len}",
            data.len()
        ));
    }

    let expected_csum = dx7_checksum(data);
    if checksum_byte != expected_csum {
        return Err(format!(
            "SysEx message #{msg_index} bad checksum: got 0x{checksum_byte:02X}, expected 0x{expected_csum:02X}"
        ));
    }

    match format {
        FORMAT_VCED_1 => {
            out.push(VoicePatch::unpack_vced(data));
        }
        FORMAT_VMEM_32 => {
            out.reserve(32);
            for i in 0..32 {
                let start = i * VMEM_VOICE_LEN;
                out.push(VoicePatch::unpack_vmem(
                    &data[start..start + VMEM_VOICE_LEN],
                ));
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn sanitize_title(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len().min(MAX_TITLE_BYTES));
    for ch in raw.chars() {
        if s.len() >= MAX_TITLE_BYTES {
            break;
        }
        if ch.is_ascii_graphic() || ch == ' ' {
            s.push(ch);
        }
    }
    s.trim().to_string()
}

fn derive_bank_title(patches: &[VoicePatch], fallback: Option<&str>) -> String {
    let first_name = patches
        .first()
        .map(VoicePatch::name_string)
        .unwrap_or_default();
    let base = if !first_name.is_empty() {
        first_name
    } else if let Some(fb) = fallback {
        fb.to_string()
    } else {
        "DX7 Bank".to_string()
    };
    if patches.len() > 1 {
        let suffix = format!(" ({})", patches.len());
        let max_base = MAX_TITLE_BYTES.saturating_sub(suffix.len());
        let trimmed: String = base.chars().take(max_base).collect();
        format!("{trimmed}{suffix}")
    } else {
        base
    }
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

// ---------------------------------------------------------------------------
// DX7 Patch Data Structures
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OpPatch {
    eg_rate: [u8; 4],  // 0..=99
    eg_level: [u8; 4], // 0..=99
    kbd_bp: u8,        // 0..=99 (39 = C3 = MIDI 60)
    kbd_ld: u8,        // 0..=99
    kbd_rd: u8,        // 0..=99
    kbd_lc: u8,        // 0=-LIN, 1=-EXP, 2=+EXP, 3=+LIN
    kbd_rc: u8,        // 0=-LIN, 1=-EXP, 2=+EXP, 3=+LIN
    kbd_rs: u8,        // 0..=7
    ams: u8,           // 0..=3
    kvs: u8,           // 0..=7
    out_level: u8,     // 0..=99
    osc_mode: u8,      // 0=Ratio, 1=Fixed
    freq_coarse: u8,   // 0..=31
    freq_fine: u8,     // 0..=99
    detune: u8,        // 0..=14 (7 = center 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VoicePatch {
    /// Stored in SysEx order: `ops[0]` is OP6, `ops[5]` is OP1.
    ops: [OpPatch; NUM_OPS],
    pitch_eg_rate: [u8; 4],  // 0..=99
    pitch_eg_level: [u8; 4], // 0..=99 (50 = center)
    algorithm: u8,           // 0..=31 (DX7 Alg 1..=32)
    feedback: u8,            // 0..=7
    osc_sync: u8,            // 0..=1
    lfo_speed: u8,           // 0..=99
    lfo_delay: u8,           // 0..=99
    lfo_pmd: u8,             // 0..=99
    lfo_amd: u8,             // 0..=99
    lfo_sync: u8,            // 0..=1
    lfo_wave: u8,            // 0..=5 (TR, SD, SU, SQ, SI, S&H)
    lfo_pms: u8,             // 0..=7
    transpose: u8,           // 0..=48 (24 = C3 / 0 semitones)
    name: [u8; 10],          // 10 ASCII bytes
}

impl VoicePatch {
    fn unpack_vmem(raw: &[u8]) -> Self {
        let mut ops = [OpPatch {
            eg_rate: [99; 4],
            eg_level: [99, 99, 99, 0],
            kbd_bp: 39,
            kbd_ld: 0,
            kbd_rd: 0,
            kbd_lc: 0,
            kbd_rc: 0,
            kbd_rs: 0,
            ams: 0,
            kvs: 0,
            out_level: 0,
            osc_mode: 0,
            freq_coarse: 1,
            freq_fine: 0,
            detune: 7,
        }; NUM_OPS];

        for (k, op) in ops.iter_mut().enumerate() {
            let o = &raw[k * 17..(k + 1) * 17];
            op.eg_rate = [o[0].min(99), o[1].min(99), o[2].min(99), o[3].min(99)];
            op.eg_level = [o[4].min(99), o[5].min(99), o[6].min(99), o[7].min(99)];
            op.kbd_bp = o[8].min(99);
            op.kbd_ld = o[9].min(99);
            op.kbd_rd = o[10].min(99);
            op.kbd_lc = o[11] & 0x03;
            op.kbd_rc = (o[11] >> 2) & 0x03;
            op.kbd_rs = o[12] & 0x07;
            op.detune = ((o[12] >> 3) & 0x0F).min(14);
            op.ams = o[13] & 0x03;
            op.kvs = (o[13] >> 2) & 0x07;
            op.out_level = o[14].min(99);
            op.osc_mode = o[15] & 0x01;
            op.freq_coarse = (o[15] >> 1) & 0x1F;
            op.freq_fine = o[16].min(99);
        }

        let mut name = [b' '; 10];
        name.copy_from_slice(&raw[118..128]);
        Self {
            ops,
            pitch_eg_rate: [
                raw[102].min(99),
                raw[103].min(99),
                raw[104].min(99),
                raw[105].min(99),
            ],
            pitch_eg_level: [
                raw[106].min(99),
                raw[107].min(99),
                raw[108].min(99),
                raw[109].min(99),
            ],
            algorithm: raw[110] & 0x1F,
            feedback: raw[111] & 0x07,
            osc_sync: (raw[111] >> 3) & 0x01,
            lfo_speed: raw[112].min(99),
            lfo_delay: raw[113].min(99),
            lfo_pmd: raw[114].min(99),
            lfo_amd: raw[115].min(99),
            lfo_sync: raw[116] & 0x01,
            lfo_wave: ((raw[116] >> 1) & 0x07).min(5),
            lfo_pms: (raw[116] >> 4) & 0x07,
            transpose: raw[117].min(48),
            name,
        }
    }

    fn unpack_vced(raw: &[u8]) -> Self {
        let mut ops = [OpPatch {
            eg_rate: [99; 4],
            eg_level: [99, 99, 99, 0],
            kbd_bp: 39,
            kbd_ld: 0,
            kbd_rd: 0,
            kbd_lc: 0,
            kbd_rc: 0,
            kbd_rs: 0,
            ams: 0,
            kvs: 0,
            out_level: 0,
            osc_mode: 0,
            freq_coarse: 1,
            freq_fine: 0,
            detune: 7,
        }; NUM_OPS];

        for (k, op) in ops.iter_mut().enumerate() {
            let o = &raw[k * 21..(k + 1) * 21];
            op.eg_rate = [o[0].min(99), o[1].min(99), o[2].min(99), o[3].min(99)];
            op.eg_level = [o[4].min(99), o[5].min(99), o[6].min(99), o[7].min(99)];
            op.kbd_bp = o[8].min(99);
            op.kbd_ld = o[9].min(99);
            op.kbd_rd = o[10].min(99);
            op.kbd_lc = o[11] & 0x03;
            op.kbd_rc = o[12] & 0x03;
            op.kbd_rs = o[13] & 0x07;
            op.ams = o[14] & 0x03;
            op.kvs = o[15] & 0x07;
            op.out_level = o[16].min(99);
            op.osc_mode = o[17] & 0x01;
            op.freq_coarse = o[18] & 0x1F;
            op.freq_fine = o[19].min(99);
            op.detune = o[20].min(14);
        }

        let mut name = [b' '; 10];
        name.copy_from_slice(&raw[145..155]);
        Self {
            ops,
            pitch_eg_rate: [
                raw[126].min(99),
                raw[127].min(99),
                raw[128].min(99),
                raw[129].min(99),
            ],
            pitch_eg_level: [
                raw[130].min(99),
                raw[131].min(99),
                raw[132].min(99),
                raw[133].min(99),
            ],
            algorithm: raw[134] & 0x1F,
            feedback: raw[135] & 0x07,
            osc_sync: raw[136] & 0x01,
            lfo_speed: raw[137].min(99),
            lfo_delay: raw[138].min(99),
            lfo_pmd: raw[139].min(99),
            lfo_amd: raw[140].min(99),
            lfo_sync: raw[141] & 0x01,
            lfo_wave: (raw[142] & 0x07).min(5),
            lfo_pms: raw[143] & 0x07,
            transpose: raw[144].min(48),
            name,
        }
    }

    fn pack_vmem(&self) -> [u8; VMEM_VOICE_LEN] {
        let mut out = [0u8; VMEM_VOICE_LEN];
        for (k, op) in self.ops.iter().enumerate() {
            let o = &mut out[k * 17..(k + 1) * 17];
            o[0] = op.eg_rate[0].min(99);
            o[1] = op.eg_rate[1].min(99);
            o[2] = op.eg_rate[2].min(99);
            o[3] = op.eg_rate[3].min(99);
            o[4] = op.eg_level[0].min(99);
            o[5] = op.eg_level[1].min(99);
            o[6] = op.eg_level[2].min(99);
            o[7] = op.eg_level[3].min(99);
            o[8] = op.kbd_bp.min(99);
            o[9] = op.kbd_ld.min(99);
            o[10] = op.kbd_rd.min(99);
            o[11] = (op.kbd_lc & 0x03) | ((op.kbd_rc & 0x03) << 2);
            o[12] = (op.kbd_rs & 0x07) | ((op.detune.min(14) & 0x0F) << 3);
            o[13] = (op.ams & 0x03) | ((op.kvs & 0x07) << 2);
            o[14] = op.out_level.min(99);
            o[15] = (op.osc_mode & 0x01) | ((op.freq_coarse & 0x1F) << 1);
            o[16] = op.freq_fine.min(99);
        }
        out[102..106].copy_from_slice(&self.pitch_eg_rate);
        out[106..110].copy_from_slice(&self.pitch_eg_level);
        out[110] = self.algorithm & 0x1F;
        out[111] = (self.feedback & 0x07) | ((self.osc_sync & 0x01) << 3);
        out[112] = self.lfo_speed.min(99);
        out[113] = self.lfo_delay.min(99);
        out[114] = self.lfo_pmd.min(99);
        out[115] = self.lfo_amd.min(99);
        out[116] = (self.lfo_sync & 0x01)
            | ((self.lfo_wave.min(5) & 0x07) << 1)
            | ((self.lfo_pms & 0x07) << 4);
        out[117] = self.transpose.min(48);
        for (dst, &b) in out[118..128].iter_mut().zip(self.name.iter()) {
            *dst = b & 0x7F;
        }
        out
    }

    fn name_string(&self) -> String {
        let mut s = String::with_capacity(10);
        for &b in &self.name {
            let c = (b & 0x7F) as char;
            if c.is_ascii_graphic() || c == ' ' {
                s.push(c);
            }
        }
        s.trim().to_string()
    }
}

// ---------------------------------------------------------------------------
// All 32 Public Yamaha DX7 FM Algorithm Topologies
// ---------------------------------------------------------------------------
//
// Internal operator index matches SysEx order:
//   idx 0 = OP6, idx 1 = OP5, idx 2 = OP4, idx 3 = OP3, idx 4 = OP2, idx 5 = OP1.
// Helper `op_bit(op_num)` maps documented DX7 operator number 1..=6 to bit `(6 - op_num)`.
// Because every forward modulation edge runs from a higher DX7 OP number to a lower OP number,
// every bit set in `mod_masks[k]` strictly satisfies `src_idx < k`, allowing single-pass evaluation
// in order `k = 0..6` (OP6 down to OP1).

const fn op_idx(op_num: u8) -> usize {
    (6 - op_num) as usize
}

const fn op_bit(op_num: u8) -> u8 {
    1u8 << op_idx(op_num)
}

#[derive(Clone, Copy)]
struct Algorithm {
    /// For each internal operator index `0..6` (OP6..OP1), bitmask of modulating operator indices.
    mod_masks: [u8; NUM_OPS],
    /// Bitmask of internal operator indices summed to the carrier output.
    carrier_mask: u8,
    /// Internal operator index whose output feeds the 2-sample feedback delay register.
    fb_src: u8,
    /// Internal operator index whose phase receives feedback modulation.
    fb_dst: u8,
    /// Number of carrier operators (1..=6).
    carrier_count: u8,
}

const fn make_alg(edges: &[(u8, u8)], carriers: &[u8], fb_src_op: u8, fb_dst_op: u8) -> Algorithm {
    let mut mod_masks = [0u8; NUM_OPS];
    let mut i = 0;
    while i < edges.len() {
        let (src, dst) = edges[i];
        mod_masks[op_idx(dst)] |= op_bit(src);
        i += 1;
    }
    let mut carrier_mask = 0u8;
    let mut c = 0;
    while c < carriers.len() {
        carrier_mask |= op_bit(carriers[c]);
        c += 1;
    }
    Algorithm {
        mod_masks,
        carrier_mask,
        fb_src: op_idx(fb_src_op) as u8,
        fb_dst: op_idx(fb_dst_op) as u8,
        carrier_count: carriers.len() as u8,
    }
}

/// Complete table of all 32 standard Yamaha DX7 algorithms (indexed 0..=31 for Alg 1..=32).
const ALGORITHMS: [Algorithm; 32] = [
    // Alg 1: (2->1) + (6(fb)->5->4->3)
    make_alg(&[(2, 1), (6, 5), (5, 4), (4, 3)], &[1, 3], 6, 6),
    // Alg 2: (2(fb)->1) + (6->5->4->3)
    make_alg(&[(2, 1), (6, 5), (5, 4), (4, 3)], &[1, 3], 2, 2),
    // Alg 3: (3->2->1) + (6(fb)->5->4)
    make_alg(&[(3, 2), (2, 1), (6, 5), (5, 4)], &[1, 4], 6, 6),
    // Alg 4: (3->2->1) + (6->5->4, loop 4->6)
    make_alg(&[(3, 2), (2, 1), (6, 5), (5, 4)], &[1, 4], 4, 6),
    // Alg 5: (2->1) + (4->3) + (6(fb)->5)
    make_alg(&[(2, 1), (4, 3), (6, 5)], &[1, 3, 5], 6, 6),
    // Alg 6: (2->1) + (4->3) + (6->5, loop 5->6)
    make_alg(&[(2, 1), (4, 3), (6, 5)], &[1, 3, 5], 5, 6),
    // Alg 7: (2->1) + ((4 + (6(fb)->5))->3)
    make_alg(&[(2, 1), (4, 3), (6, 5), (5, 3)], &[1, 3], 6, 6),
    // Alg 8: (2->1) + ((4(fb) + (6->5))->3)
    make_alg(&[(2, 1), (4, 3), (6, 5), (5, 3)], &[1, 3], 4, 4),
    // Alg 9: (2(fb)->1) + ((4 + (6->5))->3)
    make_alg(&[(2, 1), (4, 3), (6, 5), (5, 3)], &[1, 3], 2, 2),
    // Alg 10: (3(fb)->2->1) + ((5 + 6)->4)
    make_alg(&[(3, 2), (2, 1), (5, 4), (6, 4)], &[1, 4], 3, 3),
    // Alg 11: (3->2->1) + ((5 + 6(fb))->4)
    make_alg(&[(3, 2), (2, 1), (5, 4), (6, 4)], &[1, 4], 6, 6),
    // Alg 12: (2(fb)->1) + ((4 + 5 + 6)->3)
    make_alg(&[(2, 1), (4, 3), (5, 3), (6, 3)], &[1, 3], 2, 2),
    // Alg 13: (2->1) + ((4 + 5 + 6(fb))->3)
    make_alg(&[(2, 1), (4, 3), (5, 3), (6, 3)], &[1, 3], 6, 6),
    // Alg 14: (2->1) + (((5 + 6(fb))->4)->3)
    make_alg(&[(2, 1), (5, 4), (6, 4), (4, 3)], &[1, 3], 6, 6),
    // Alg 15: (2(fb)->1) + (((5 + 6)->4)->3)
    make_alg(&[(2, 1), (5, 4), (6, 4), (4, 3)], &[1, 3], 2, 2),
    // Alg 16: (2 + (4->3) + (6(fb)->5)) -> 1
    make_alg(&[(2, 1), (4, 3), (3, 1), (6, 5), (5, 1)], &[1], 6, 6),
    // Alg 17: (2(fb) + (4->3) + (6->5)) -> 1
    make_alg(&[(2, 1), (4, 3), (3, 1), (6, 5), (5, 1)], &[1], 2, 2),
    // Alg 18: (2 + 3(fb) + (6->5->4)) -> 1
    make_alg(&[(2, 1), (3, 1), (6, 5), (5, 4), (4, 1)], &[1], 3, 3),
    // Alg 19: (3->2->1) + (6(fb)->4) + (6(fb)->5)
    make_alg(&[(3, 2), (2, 1), (6, 4), (6, 5)], &[1, 4, 5], 6, 6),
    // Alg 20: (3(fb)->1) + (3(fb)->2) + ((5 + 6)->4)
    make_alg(&[(3, 1), (3, 2), (5, 4), (6, 4)], &[1, 2, 4], 3, 3),
    // Alg 21: (3(fb)->1) + (3(fb)->2) + (6->4) + (6->5)
    make_alg(&[(3, 1), (3, 2), (6, 4), (6, 5)], &[1, 2, 4, 5], 3, 3),
    // Alg 22: (2->1) + (6(fb)->3,4,5)
    make_alg(&[(2, 1), (6, 3), (6, 4), (6, 5)], &[1, 3, 4, 5], 6, 6),
    // Alg 23: 1 + (3->2) + (6(fb)->4,5)
    make_alg(&[(3, 2), (6, 4), (6, 5)], &[1, 2, 4, 5], 6, 6),
    // Alg 24: 1 + 2 + (6(fb)->3,4,5)
    make_alg(&[(6, 3), (6, 4), (6, 5)], &[1, 2, 3, 4, 5], 6, 6),
    // Alg 25: 1 + 2 + 3 + (6(fb)->4,5)
    make_alg(&[(6, 4), (6, 5)], &[1, 2, 3, 4, 5], 6, 6),
    // Alg 26: 1 + (3->2) + ((5 + 6(fb))->4)
    make_alg(&[(3, 2), (5, 4), (6, 4)], &[1, 2, 4], 6, 6),
    // Alg 27: 1 + (3(fb)->2) + ((5 + 6)->4)
    make_alg(&[(3, 2), (5, 4), (6, 4)], &[1, 2, 4], 3, 3),
    // Alg 28: (2->1) + (5(fb)->4->3) + 6
    make_alg(&[(2, 1), (5, 4), (4, 3)], &[1, 3, 6], 5, 5),
    // Alg 29: 1 + 2 + (4->3) + (6(fb)->5)
    make_alg(&[(4, 3), (6, 5)], &[1, 2, 3, 5], 6, 6),
    // Alg 30: 1 + 2 + (5(fb)->4->3) + 6
    make_alg(&[(5, 4), (4, 3)], &[1, 2, 3, 6], 5, 5),
    // Alg 31: 1 + 2 + 3 + 4 + (6(fb)->5)
    make_alg(&[(6, 5)], &[1, 2, 3, 4, 5], 6, 6),
    // Alg 32: 1 + 2 + 3 + 4 + 5 + 6(fb)
    make_alg(&[], &[1, 2, 3, 4, 5, 6], 6, 6),
];

// ---------------------------------------------------------------------------
// DSP Curves & Scaling Helpers (Pure Math, Zero Alloc)
// ---------------------------------------------------------------------------

/// Map DX7 level/output-level `0..=99` to attenuation in dB (`0.0` at 99, `96.0` at 0).
#[inline]
fn dx7_level_to_atten_db(level: u8) -> f32 {
    let l = level.min(99);
    if l == 0 {
        96.0
    } else if l < 20 {
        // Steep bottom curve from ~96 dB down to 60 dB at level 20
        let t = l as f32 / 20.0;
        96.0 - 36.0 * t.sqrt()
    } else {
        // Standard DX7 0.75 dB/step linear-in-dB region from level 20..99
        (99 - l) as f32 * 0.75
    }
}

/// Convert dB attenuation (`0.0` = unity, `>= 96.0` = silence) to linear amplitude.
#[inline]
fn atten_db_to_lin(atten_db: f32) -> f32 {
    if atten_db >= 95.5 {
        0.0
    } else if atten_db <= 0.0 {
        1.0
    } else {
        // 10^(-atten_db / 20) == 2^(-atten_db / 6.0205999)
        (-atten_db * 0.1660964).exp2()
    }
}

/// Convert DX7 EG rate `0..=99` (+ keyboard rate scale + macro multiplier) to dB/sample step.
/// Rising transitions move 4x faster than falling transitions, matching DX7 EG behavior.
#[inline]
fn dx7_rate_to_db_per_sample(rate: f32, rising: bool, inv_sr: f32) -> f32 {
    let r = rate.clamp(0.0, 108.0);
    let rise_db_per_sec = 8.0 * ((r - 16.0) * 0.155).exp2();
    let db_per_sec = if rising {
        rise_db_per_sec
    } else {
        rise_db_per_sec * 0.25
    };
    (db_per_sec * inv_sr).clamp(1e-6, 96.0)
}

/// Compute DX7 Keyboard Level Scaling attenuation adjustment in dB (`+` attenuates, `-` boosts).
#[inline]
fn kls_atten_db(op: &OpPatch, midi_note: u8) -> f32 {
    let bp_note = op.kbd_bp as i32 + 21; // BP 39 == C3 == MIDI 60
    let diff = midi_note as i32 - bp_note;
    if diff == 0 {
        return 0.0;
    }
    let (depth, curve, dist) = if diff < 0 {
        (op.kbd_ld, op.kbd_lc, (-diff) as f32)
    } else {
        (op.kbd_rd, op.kbd_rc, diff as f32)
    };
    if depth == 0 {
        return 0.0;
    }
    let scale = depth as f32 / 99.0;
    let mag = match curve & 0x03 {
        0 | 3 => (scale * (dist / 36.0) * 30.0).min(48.0), // -LIN / +LIN
        _ => (scale * (((dist / 12.0).min(4.0)).exp2() - 1.0) * 3.0).min(48.0), // -EXP / +EXP
    };
    match curve & 0x03 {
        0 | 1 => mag, // -LIN / -EXP => attenuate
        _ => -mag,    // +EXP / +LIN => boost
    }
}

/// Map DX7 Pitch EG level `0..=99` (center `50`) to semitone offset (`-48..=+48`).
#[inline]
fn pitch_eg_level_to_semitones(level: u8) -> f32 {
    let d = level.min(99) as f32 - 50.0;
    let sign = d.signum();
    let x = d.abs() / 50.0; // 0..1
    // Fine resolution near center (50) and sweeping out to +/-4 octaves at extremes
    sign * (12.0 * x + 36.0 * x * x * x)
}

/// Map DX7 Pitch Mod Sensitivity `0..=7` to peak semitones at full LFO PMD.
#[inline]
fn pms_to_semitones(pms: u8) -> f32 {
    const TABLE: [f32; 8] = [0.0, 0.15, 0.35, 0.70, 1.35, 2.50, 5.00, 12.0];
    TABLE[(pms & 0x07) as usize]
}

/// Map DX7 Amp Mod Sensitivity `0..=3` to peak dB attenuation at full LFO AMD.
#[inline]
fn ams_to_max_db(ams: u8) -> f32 {
    const TABLE: [f32; 4] = [0.0, 12.0, 24.0, 48.0];
    TABLE[(ams & 0x03) as usize]
}

// ---------------------------------------------------------------------------
// Per-Operator Amplitude EG, Pitch EG, and LFO
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum EgStage {
    Attack = 0,
    Decay1 = 1,
    Decay2 = 2,
    Sustain = 3,
    Release = 4,
    End = 5,
}

#[derive(Clone, Copy)]
struct OpEg {
    stage: EgStage,
    atten_db: f32,
    targets_db: [f32; 4], // L1, L2, L3, L4 in dB attenuation (0..96)
    rates: [f32; 4],      // Effective R1..R4 (0..108)
    op_base_atten_db: f32,
    release_fade: f32,
}

impl OpEg {
    const fn silent() -> Self {
        Self {
            stage: EgStage::End,
            atten_db: 96.0,
            targets_db: [96.0; 4],
            rates: [99.0; 4],
            op_base_atten_db: 96.0,
            release_fade: 0.0,
        }
    }

    fn key_on(&mut self, op: &OpPatch, midi_note: u8, velocity: u8, vel_scale_macro: f32) {
        for i in 0..4 {
            self.targets_db[i] = dx7_level_to_atten_db(op.eg_level[i]);
        }
        // Keyboard rate scaling: higher notes accelerate EG rates proportional to RS (0..7)
        let note_idx = ((midi_note as i32 - 21).clamp(0, 96) as f32) / 3.0; // 0..32
        let rs_add = (op.kbd_rs as f32) * note_idx * 0.08;
        for i in 0..4 {
            self.rates[i] = (op.eg_rate[i] as f32 + rs_add).clamp(0.0, 108.0);
        }

        let base_ol = dx7_level_to_atten_db(op.out_level);
        let kls = kls_atten_db(op, midi_note);
        let vel_norm = (velocity as f32 / 127.0).clamp(0.0, 1.0);
        let kvs_atten = if op.kvs == 0 {
            0.0
        } else {
            (1.0 - vel_norm) * (op.kvs as f32 / 7.0) * 36.0 * vel_scale_macro.clamp(0.35, 2.0)
        };
        self.op_base_atten_db = if op.out_level == 0 {
            96.0
        } else {
            (base_ol + kls + kvs_atten).clamp(0.0, 96.0)
        };

        self.atten_db = self.targets_db[3];
        self.stage = EgStage::Attack;
        self.release_fade = 1.0;
    }

    fn key_off(&mut self) {
        if !matches!(self.stage, EgStage::Release | EgStage::End) {
            self.stage = EgStage::Release;
        }
    }

    #[inline]
    fn tick(
        &mut self,
        inv_sr: f32,
        attack_rate_mul: f32,
        decay_rate_mul: f32,
        amp_mod_db: f32,
        extra_atten_db: f32,
    ) -> f32 {
        match self.stage {
            EgStage::Attack | EgStage::Decay1 | EgStage::Decay2 | EgStage::Release => {
                let idx = match self.stage {
                    EgStage::Attack => 0,
                    EgStage::Decay1 => 1,
                    EgStage::Decay2 => 2,
                    EgStage::Release => 3,
                    _ => 3,
                };
                let target = self.targets_db[idx];
                let rate_mul = if idx == 0 {
                    attack_rate_mul
                } else {
                    decay_rate_mul
                };
                let eff_rate = (self.rates[idx] + rate_mul).clamp(0.0, 108.0);
                if (self.atten_db - target).abs() <= 1e-4 {
                    self.atten_db = target;
                    self.advance();
                } else if self.atten_db > target {
                    // Rising level (decreasing attenuation)
                    let step = dx7_rate_to_db_per_sample(eff_rate, true, inv_sr);
                    self.atten_db -= step;
                    if self.atten_db <= target {
                        self.atten_db = target;
                        self.advance();
                    }
                } else {
                    // Falling level (increasing attenuation)
                    let step = dx7_rate_to_db_per_sample(eff_rate, false, inv_sr);
                    self.atten_db += step;
                    if self.atten_db >= target {
                        self.atten_db = target;
                        self.advance();
                    }
                }
            }
            EgStage::Sustain => {
                self.atten_db = self.targets_db[2];
            }
            EgStage::End => {
                // Smooth short tail if patch had L4 > 0 so voices cleanly finish without clicks
                if self.release_fade > 0.0 {
                    self.release_fade = (self.release_fade - 50.0 * inv_sr).max(0.0);
                }
            }
        }

        if self.op_base_atten_db >= 95.5 || (self.stage == EgStage::End && self.release_fade <= 0.0)
        {
            return 0.0;
        }
        let total_db =
            (self.atten_db + self.op_base_atten_db + amp_mod_db + extra_atten_db).clamp(0.0, 96.0);
        atten_db_to_lin(total_db) * self.release_fade
    }

    #[inline]
    fn advance(&mut self) {
        self.stage = match self.stage {
            EgStage::Attack => EgStage::Decay1,
            EgStage::Decay1 => EgStage::Decay2,
            EgStage::Decay2 => EgStage::Sustain,
            EgStage::Sustain => EgStage::Sustain,
            EgStage::Release => EgStage::End,
            EgStage::End => EgStage::End,
        };
    }

    #[inline]
    fn is_done(&self) -> bool {
        self.stage == EgStage::End && self.release_fade <= 0.0
    }
}

#[derive(Clone, Copy)]
struct PitchEgState {
    stage: EgStage,
    semitones: f32,
    targets: [f32; 4],
    rates: [f32; 4],
}

impl PitchEgState {
    const fn neutral() -> Self {
        Self {
            stage: EgStage::End,
            semitones: 0.0,
            targets: [0.0; 4],
            rates: [99.0; 4],
        }
    }

    fn key_on(&mut self, patch: &VoicePatch) {
        for i in 0..4 {
            self.targets[i] = pitch_eg_level_to_semitones(patch.pitch_eg_level[i]);
            self.rates[i] = patch.pitch_eg_rate[i] as f32;
        }
        self.semitones = self.targets[3];
        self.stage = EgStage::Attack;
    }

    fn key_off(&mut self) {
        if !matches!(self.stage, EgStage::Release | EgStage::End) {
            self.stage = EgStage::Release;
        }
    }

    #[inline]
    fn tick(&mut self, inv_sr: f32) -> f32 {
        match self.stage {
            EgStage::Attack | EgStage::Decay1 | EgStage::Decay2 | EgStage::Release => {
                let idx = match self.stage {
                    EgStage::Attack => 0,
                    EgStage::Decay1 => 1,
                    EgStage::Decay2 => 2,
                    EgStage::Release => 3,
                    _ => 3,
                };
                let target = self.targets[idx];
                // Rate 0..99 => ~0.25 to ~400 semitones/sec
                let semi_per_sec = 0.25 * (self.rates[idx] * 0.108).exp2();
                let step = (semi_per_sec * inv_sr).clamp(1e-6, 48.0);
                let diff = target - self.semitones;
                if diff.abs() <= step {
                    self.semitones = target;
                    self.stage = match self.stage {
                        EgStage::Attack => EgStage::Decay1,
                        EgStage::Decay1 => EgStage::Decay2,
                        EgStage::Decay2 => EgStage::Sustain,
                        EgStage::Release => EgStage::End,
                        s => s,
                    };
                } else {
                    self.semitones += diff.signum() * step;
                }
            }
            EgStage::Sustain | EgStage::End => {}
        }
        self.semitones
    }
}

#[derive(Clone, Copy)]
struct LfoState {
    phase: f32,
    delay_timer: f32,
    fade: f32,
    sh_value: f32,
    rng: u32,
}

impl LfoState {
    const fn new(seed: u32) -> Self {
        Self {
            phase: 0.0,
            delay_timer: 0.0,
            fade: 1.0,
            sh_value: 0.0,
            rng: seed,
        }
    }

    fn key_on(&mut self, patch: &VoicePatch) {
        if patch.lfo_sync != 0 {
            self.phase = 0.0;
        }
        if patch.lfo_delay == 0 {
            self.delay_timer = 0.0;
            self.fade = 1.0;
        } else {
            // Delay 1..99 => ~0.015s .. 4.0s
            self.delay_timer = 0.015 * ((patch.lfo_delay as f32) * 0.0815).exp2();
            self.fade = 0.0;
        }
    }

    #[inline]
    fn tick(&mut self, patch: &VoicePatch, speed_mul: f32, inv_sr: f32) -> (f32, f32) {
        if self.delay_timer > 0.0 {
            self.delay_timer = (self.delay_timer - inv_sr).max(0.0);
        } else if self.fade < 1.0 {
            let fade_time = (0.02 + 0.025 * patch.lfo_delay as f32).max(0.02);
            self.fade = (self.fade + inv_sr / fade_time).min(1.0);
        }

        let hz = (0.06 * (patch.lfo_speed as f32 * 0.096).exp2() * speed_mul).clamp(0.04, 60.0);
        let prev = self.phase;
        self.phase += hz * inv_sr;
        let wrapped = self.phase >= 1.0;
        if wrapped {
            self.phase -= self.phase.floor();
            self.rng = self.rng.wrapping_mul(1664525).wrapping_add(1013904223);
            self.sh_value = ((self.rng >> 16) as f32 / 32767.5) - 1.0;
        } else if prev == 0.0 && self.sh_value == 0.0 {
            self.rng = self.rng.wrapping_mul(1664525).wrapping_add(1013904223);
            self.sh_value = ((self.rng >> 16) as f32 / 32767.5) - 1.0;
        }

        let p = self.phase;
        let wave = match patch.lfo_wave {
            0 => {
                // Triangle (-1..+1)
                if p < 0.25 {
                    4.0 * p
                } else if p < 0.75 {
                    2.0 - 4.0 * p
                } else {
                    4.0 * p - 4.0
                }
            }
            1 => 1.0 - 2.0 * p, // Saw Down
            2 => 2.0 * p - 1.0, // Saw Up
            3 => {
                if p < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            } // Square
            4 => (TAU * p).sin(), // Sine
            _ => self.sh_value, // Sample & Hold
        };
        (wave, self.fade)
    }
}

// ---------------------------------------------------------------------------
// Voice & Channel State
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ChannelState {
    bend: f32,       // -1.0..=+1.0
    bend_range: f32, // semitones (default 2.0)
    mod_wheel: f32,  // 0.0..=1.0 (CC1)
    breath: f32,     // 0.0..=1.0 (CC2)
    foot: f32,       // 0.0..=1.0 (CC4)
    volume: f32,     // 0.0..=1.0 (CC7)
    pan: f32,        // -1.0..=+1.0 (CC10)
    expression: f32, // 0.0..=1.0 (CC11)
    brightness: f32, // 0.0..=1.0 (CC74, default 0.5)
    aftertouch: f32, // 0.0..=1.0 (0xD0)
    sustain: bool,   // CC64 >= 64
    sostenuto: bool, // CC66 >= 64
    soft: bool,      // CC67 >= 64
    rpn: [u8; 2],    // CC101 (MSB), CC100 (LSB)
}

impl Default for ChannelState {
    fn default() -> Self {
        Self {
            bend: 0.0,
            bend_range: 2.0,
            mod_wheel: 0.0,
            breath: 0.0,
            foot: 0.0,
            volume: 1.0,
            pan: 0.0,
            expression: 1.0,
            brightness: 0.5,
            aftertouch: 0.0,
            sustain: false,
            sostenuto: false,
            soft: false,
            rpn: [127, 127],
        }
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
    patch: VoicePatch,
    phases: [f64; NUM_OPS],
    egs: [OpEg; NUM_OPS],
    pitch_eg: PitchEgState,
    lfo: LfoState,
    fb1: f32,
    fb2: f32,
}

impl Voice {
    fn new(seed: u32, patch: VoicePatch) -> Self {
        Self {
            active: false,
            held: false,
            sustaining: false,
            sostenuto: false,
            channel: 0,
            note: 60,
            velocity: 0,
            poly_pressure: 0.0,
            age: 0,
            patch,
            phases: [0.0; NUM_OPS],
            egs: [OpEg::silent(); NUM_OPS],
            pitch_eg: PitchEgState::neutral(),
            lfo: LfoState::new(seed),
            fb1: 0.0,
            fb2: 0.0,
        }
    }

    fn note_on(
        &mut self,
        channel: u8,
        note: u8,
        velocity: u8,
        age: u64,
        patch: VoicePatch,
        vel_scale_macro: f32,
    ) {
        self.active = true;
        self.held = true;
        self.sustaining = false;
        self.sostenuto = false;
        self.channel = channel;
        self.note = note;
        self.velocity = velocity;
        self.poly_pressure = 0.0;
        self.age = age;
        self.patch = patch;

        if patch.osc_sync != 0 {
            self.phases = [0.0; NUM_OPS];
        }
        self.fb1 = 0.0;
        self.fb2 = 0.0;

        for (k, op) in patch.ops.iter().enumerate() {
            self.egs[k].key_on(op, note, velocity, vel_scale_macro);
        }
        self.pitch_eg.key_on(&patch);
        self.lfo.key_on(&patch);
    }

    fn trigger_release(&mut self) {
        self.sustaining = false;
        self.sostenuto = false;
        for eg in &mut self.egs {
            eg.key_off();
        }
        self.pitch_eg.key_off();
    }

    #[inline]
    fn tick(&mut self, ch: &ChannelState, macros: &MacroTargets, sr: f64, inv_sr: f32) -> [f32; 2] {
        if !self.active {
            return [0.0, 0.0];
        }

        let alg = &ALGORITHMS[(self.patch.algorithm & 0x1F) as usize];

        // 1. LFO & Pitch EG
        let (lfo_wave, lfo_fade) = self.lfo.tick(&self.patch, macros.lfo_speed_mul, inv_sr);
        let pitch_eg_semi = self.pitch_eg.tick(inv_sr);

        let mod_ctrl = (ch.mod_wheel
            + ch.aftertouch * 0.7
            + self.poly_pressure * 0.7
            + ch.breath * 0.5
            + ch.foot * 0.5)
            .clamp(0.0, 1.5);
        let base_pmd = self.patch.lfo_pmd as f32 / 99.0;
        let eff_pmd =
            (base_pmd * lfo_fade + mod_ctrl * 0.55 + macros.lfo_depth_add).clamp(0.0, 1.5);
        let pms_semi = if self.patch.lfo_pms > 0 {
            pms_to_semitones(self.patch.lfo_pms)
        } else if mod_ctrl > 0.01 {
            0.35 // Allow mod wheel/aftertouch subtle vibrato even if patch PMS=0
        } else {
            0.0
        };
        let lfo_pitch_semi = lfo_wave * eff_pmd * pms_semi;

        let base_amd = self.patch.lfo_amd as f32 / 99.0;
        let eff_amd =
            (base_amd * lfo_fade + mod_ctrl * 0.35 + macros.lfo_tremolo_add).clamp(0.0, 1.2);
        let lfo_unipolar = (1.0 - lfo_wave) * 0.5;

        // 2. Transposed fundamental pitch with pitch bend + pitch EG + LFO
        let transposed = self.note as f64 + (self.patch.transpose as i32 - 24) as f64;
        let total_semi = transposed
            + (ch.bend * ch.bend_range) as f64
            + pitch_eg_semi as f64
            + lfo_pitch_semi as f64;
        let base_hz = 440.0 * ((total_semi - 69.0) / 12.0).exp2();
        let max_hz = 0.45 * sr;

        // 3. Modulator index & feedback scaling from macros + CC74 brightness
        let cc_bright_db = (0.5 - ch.brightness) * 10.0; // CC74 > 64 boosts modulators
        let mod_atten_bias_db = macros.mod_atten_db + cc_bright_db;
        let eff_fb = (self.patch.feedback as f32 + macros.fb_offset).clamp(0.0, 7.0);
        // DX7 feedback scale: 0 => off, 7 => 1.0 cycle (2*pi rad) of 2-sample averaged self-PM
        // matching YM21280 OPS ((fb1 + fb2) >> ((7 - fb) + 2)) in 12-bit phase space
        let fb_scale_cycles = if eff_fb <= 0.01 {
            0.0
        } else {
            (eff_fb - 7.0).exp2()
        };

        // 4. Evaluate all 6 operators in SysEx topological order (OP6 idx 0 -> OP1 idx 5)
        let mut op_out = [0.0f32; NUM_OPS];
        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;
        let mut carrier_idx = 0usize;
        let mut carriers_done = true;

        for k in 0..NUM_OPS {
            let op = &self.patch.ops[k];
            let is_carrier = (alg.carrier_mask & (1u8 << k)) != 0;

            // Compute operator frequency
            let detune_semi = (op.detune as f64 - 7.0) * 0.016
                + macros.detune_semi as f64 * (k as f64 - 2.5) * 0.35;
            let op_hz = if op.osc_mode == 0 {
                // Ratio mode
                let coarse = if op.freq_coarse == 0 {
                    0.5
                } else {
                    op.freq_coarse as f64
                };
                let ratio_trim = if is_carrier {
                    1.0
                } else {
                    1.0 + macros.ratio_shift as f64
                };
                let ratio = coarse * (1.0 + op.freq_fine as f64 * 0.01) * ratio_trim;
                base_hz * ratio * (detune_semi / 12.0).exp2()
            } else {
                // Fixed frequency mode: 10^(coarse & 3) * 10^(fine / 100) Hz
                let decade = match op.freq_coarse & 0x03 {
                    0 => 1.0,
                    1 => 10.0,
                    2 => 100.0,
                    _ => 1000.0,
                };
                decade
                    * 10.0_f64.powf(op.freq_fine as f64 * 0.01)
                    * ((detune_semi + pitch_eg_semi as f64 + lfo_pitch_semi as f64) / 12.0).exp2()
            }
            .clamp(0.05, max_hz);

            // Advance phase accumulator in [0, 1)
            let mut ph = self.phases[k] + op_hz / sr;
            ph -= ph.floor();
            self.phases[k] = ph;

            // Sum incoming phase modulation in cycles (full-scale modulator == +/- 2.0 cycles == +/- 4*pi rad)
            let mask = alg.mod_masks[k];
            let mut pm_cycles = 0.0f32;
            if mask != 0 {
                for src in 0..k {
                    if (mask & (1u8 << src)) != 0 {
                        pm_cycles += op_out[src] * 2.0;
                    }
                }
            }
            if k == alg.fb_dst as usize && fb_scale_cycles > 0.0 {
                pm_cycles += 0.5 * (self.fb1 + self.fb2) * fb_scale_cycles;
            }

            // Envelope + LFO amplitude modulation
            let ams_db = if op.ams > 0 {
                lfo_unipolar * eff_amd * ams_to_max_db(op.ams)
            } else if macros.lfo_tremolo_add > 0.01 && is_carrier {
                lfo_unipolar * macros.lfo_tremolo_add * 14.0
            } else {
                0.0
            };
            let extra_atten = if is_carrier {
                // Subtle carrier upper-operator harmonic balance so even 6-carrier Alg 32 responds to index knob
                macros.carrier_tilt_db * (5 - k) as f32 * 0.25
            } else {
                mod_atten_bias_db
            };

            let amp = self.egs[k].tick(
                inv_sr,
                macros.attack_rate_add,
                macros.decay_rate_add,
                ams_db,
                extra_atten,
            );
            let sample = if amp > 0.0 {
                let angle = TAU * ((ph as f32) + pm_cycles);
                angle.sin() * amp
            } else {
                0.0
            };
            op_out[k] = sample;

            if is_carrier {
                if !self.egs[k].is_done() {
                    carriers_done = false;
                }
                // Gentle per-carrier stereo spread when algorithm has multiple carriers
                let c_pan = if alg.carrier_count > 1 {
                    let norm = (carrier_idx as f32 / (alg.carrier_count - 1) as f32) * 2.0 - 1.0;
                    norm * (0.28 * macros.stereo_spread)
                } else {
                    0.0
                };
                let theta = (c_pan.clamp(-1.0, 1.0) + 1.0) * 0.5 * FRAC_PI_2;
                sum_l += sample * theta.cos();
                sum_r += sample * theta.sin();
                carrier_idx += 1;
            }
        }

        // Update 2-sample feedback delay register from the algorithm's feedback source op
        let fb_val = op_out[alg.fb_src as usize];
        self.fb2 = self.fb1;
        self.fb1 = fb_val;

        if carriers_done {
            self.active = false;
            return [0.0, 0.0];
        }

        // Normalize carrier sum and apply channel volume, expression, soft pedal, and stereo pan
        let carrier_norm = 0.52 / (alg.carrier_count.max(1) as f32).sqrt();
        let soft_gain = if ch.soft { 0.72 } else { 1.0 };
        let gain = carrier_norm * ch.volume * ch.expression * soft_gain;

        // Keyboard-tracking voice pan blended with MIDI CC10 channel pan
        let key_pan =
            ((self.note as f32 - 60.0) / 36.0).clamp(-1.0, 1.0) * (0.22 * macros.stereo_spread);
        let eff_pan = (ch.pan + key_pan * (1.0 - ch.pan.abs())).clamp(-1.0, 1.0);
        let pan_angle = (eff_pan + 1.0) * 0.5 * FRAC_PI_2;
        let pan_l = pan_angle.cos() * std::f32::consts::SQRT_2;
        let pan_r = pan_angle.sin() * std::f32::consts::SQRT_2;

        [sum_l * gain * pan_l, sum_r * gain * pan_r]
    }
}

// ---------------------------------------------------------------------------
// Device-Specific Macro Knob Mapping (Honoring W/authoring/synth.json)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct MacroTargets {
    mod_atten_db: f32,
    carrier_tilt_db: f32,
    fb_offset: f32,
    ratio_shift: f32,
    detune_semi: f32,
    attack_rate_add: f32,
    decay_rate_add: f32,
    vel_scale: f32,
    stereo_spread: f32,
    tone_cutoff_hz: f32,
    lfo_speed_mul: f32,
    lfo_depth_add: f32,
    lfo_tremolo_add: f32,
}

impl Default for MacroTargets {
    fn default() -> Self {
        Self {
            mod_atten_db: 0.0,
            carrier_tilt_db: 0.0,
            fb_offset: 0.0,
            ratio_shift: 0.0,
            detune_semi: 0.0,
            attack_rate_add: 0.0,
            decay_rate_add: 0.0,
            vel_scale: 1.0,
            stereo_spread: 0.65,
            tone_cutoff_hz: 18_000.0,
            lfo_speed_mul: 1.0,
            lfo_depth_add: 0.0,
            lfo_tremolo_add: 0.0,
        }
    }
}

impl MacroTargets {
    /// Map device-specific 4 normalized knobs (`0..=1`) from `W/authoring/synth.json`.
    fn from_device_knobs(id: usize, k: [f32; 4]) -> Self {
        let [a, b, c, d] = k;
        let mut m = Self::default();
        match id {
            // #077 picoX7: ["Tine", "Hammer", "Ratio", "Wood"]
            77 => {
                m.mod_atten_db = (0.42 - a) * 20.0;
                m.carrier_tilt_db = (0.42 - a) * 10.0;
                m.attack_rate_add = (b - 0.5) * 22.0;
                m.vel_scale = 0.55 + b * 0.95;
                m.fb_offset = (b - 0.5) * 2.0;
                m.ratio_shift = (c - 0.31) * 0.12;
                m.detune_semi = (c - 0.31) * 0.25;
                m.stereo_spread = 0.35 + c * 0.65;
                m.decay_rate_add = (0.5 - d) * 18.0;
                m.tone_cutoff_hz = 1_400.0 + d * d * 18_000.0;
            }
            // #010 ADLplug: ["Ratio", "Index", "Feedback", "Brass"]
            10 => {
                m.ratio_shift = (a - 0.34) * 0.16;
                m.detune_semi = (a - 0.34) * 0.22;
                m.mod_atten_db = (0.48 - b) * 22.0;
                m.carrier_tilt_db = (0.48 - b) * 10.0;
                m.fb_offset = (c - 0.26) * 5.0;
                m.attack_rate_add = (0.55 - d) * 20.0;
                m.tone_cutoff_hz = 1_100.0 + d * d * 18_500.0;
                m.stereo_spread = 0.40 + d * 0.55;
            }
            // #011 fm1-emu: ["Ratio", "Strike", "Glass", "Return"]
            11 => {
                m.ratio_shift = (a - 0.39) * 0.18;
                m.detune_semi = (a - 0.39) * 0.24;
                m.attack_rate_add = (b - 0.5) * 24.0;
                m.vel_scale = 0.5 + b * 1.0;
                m.mod_atten_db = (0.45 - c) * 22.0;
                m.carrier_tilt_db = (0.45 - c) * 12.0;
                m.fb_offset = (d - 0.31) * 4.5;
                m.decay_rate_add = (0.5 - d) * 18.0;
                m.tone_cutoff_hz = 1_800.0 + c * 17_000.0;
            }
            // #019 six-sines: ["Index", "Cross", "Feedback", "Ratio"]
            19 => {
                m.mod_atten_db = (0.42 - a) * 22.0;
                m.carrier_tilt_db = (0.42 - a) * 10.0;
                m.stereo_spread = 0.25 + b * 0.75;
                m.lfo_depth_add = b * 0.25;
                m.detune_semi = (b - 0.33) * 0.28;
                m.fb_offset = (c - 0.13) * 5.5;
                m.ratio_shift = (d - 0.49) * 0.18;
                m.tone_cutoff_hz = 2_000.0 + a * 17_000.0;
            }
            // #020 LIRA-8: ["Spread", "Coupling", "Drones", "Tremolo"]
            20 => {
                m.detune_semi = (a - 0.25) * 0.45;
                m.stereo_spread = 0.30 + a * 0.70;
                m.mod_atten_db = (0.48 - b) * 20.0;
                m.fb_offset = (b - 0.35) * 4.5;
                m.decay_rate_add = (0.45 - c) * 24.0;
                m.tone_cutoff_hz = 1_200.0 + b * 16_000.0;
                m.lfo_speed_mul = 0.5 + d * 2.2;
                m.lfo_tremolo_add = d * 0.55;
            }
            // #022 64klang: ["Ratio", "Fold", "Return", "Smear"]
            22 => {
                m.ratio_shift = (a - 0.26) * 0.18;
                m.mod_atten_db = (0.54 - b) * 24.0 + (0.65 - c) * 4.0;
                m.carrier_tilt_db = (0.54 - b) * 10.0;
                m.fb_offset = (c - 0.35) * 6.5;
                m.decay_rate_add = (0.5 - d) * 20.0;
                m.stereo_spread = 0.30 + d * 0.70;
                m.tone_cutoff_hz = 1_500.0 + (1.0 - d * 0.5) * 16_000.0;
            }
            // #031 S-MU2000: ["Attack", "Body", "Metal", "Chime"]
            31 => {
                m.attack_rate_add = (a - 0.5) * 24.0;
                m.decay_rate_add = (0.5 - b) * 18.0;
                m.tone_cutoff_hz = 1_200.0 + b * 17_000.0;
                m.mod_atten_db = (0.55 - c) * 22.0;
                m.fb_offset = (c - 0.4) * 4.0;
                m.ratio_shift = (d - 0.31) * 0.16;
                m.stereo_spread = 0.35 + d * 0.65;
            }
            // #050 oxo_synth2: ["Swarm", "Pulse", "Spread", "Envelope"]
            50 => {
                m.detune_semi = (a - 0.4) * 0.38;
                m.mod_atten_db = (0.45 - b) * 20.0;
                m.carrier_tilt_db = (0.45 - b) * 10.0;
                m.fb_offset = (b - 0.35) * 4.5;
                m.stereo_spread = 0.25 + c * 0.75;
                m.ratio_shift = (c - 0.42) * 0.08;
                m.decay_rate_add = (0.57 - d) * 20.0;
                m.tone_cutoff_hz = 1_000.0 + d * d * 18_500.0;
            }
            // #062 Tsumiki: ["Division", "Degree", "FM", "Pulse"]
            62 => {
                m.ratio_shift = (a - 0.45) * 0.20;
                m.detune_semi = (b - 0.23) * 0.36;
                m.mod_atten_db = (0.31 - c) * 22.0;
                m.carrier_tilt_db = (0.31 - c) * 10.0;
                m.fb_offset = (d - 0.36) * 4.5;
                m.tone_cutoff_hz = 1_400.0 + d * 17_500.0;
                m.stereo_spread = 0.35 + a * 0.55;
            }
            // #140 TinyFreaky: ["String", "Modal", "Vowel", "Index"]
            140 => {
                m.decay_rate_add = (0.65 - a) * 22.0;
                m.ratio_shift = (b - 0.49) * 0.18;
                m.detune_semi = (b - 0.49) * 0.24;
                m.tone_cutoff_hz = 900.0 + c * c * 18_500.0;
                m.stereo_spread = 0.30 + c * 0.65;
                m.mod_atten_db = (0.41 - d) * 22.0;
                m.fb_offset = (d - 0.41) * 4.0;
            }
            // General fallback for any other device ID
            _ => {
                m.mod_atten_db = (0.5 - a) * 22.0;
                m.carrier_tilt_db = (0.5 - a) * 10.0;
                m.fb_offset = (b - 0.5) * 5.0;
                m.attack_rate_add = (b - 0.5) * 18.0;
                m.ratio_shift = (c - 0.5) * 0.16;
                m.detune_semi = (c - 0.5) * 0.28;
                m.stereo_spread = 0.30 + c * 0.70;
                m.decay_rate_add = (0.5 - d) * 20.0;
                m.tone_cutoff_hz = 1_200.0 + d * d * 18_000.0;
            }
        }
        m
    }
}

// ---------------------------------------------------------------------------
// Real-Time Allocation-Free Stereo FM Player
// ---------------------------------------------------------------------------

/// Live real-time 16-voice 6-operator stereo FM player.
///
/// `Send`, fixed-size state, zero heap allocation/deallocation, zero locks, zero I/O,
/// and panic-free across `midi`, `update`, `tick`, and `reset`.
pub struct Player {
    bank: Arc<BankData>,
    id: usize,
    rate: f32,
    inv_sr: f32,
    program: usize,
    bank_lsb: usize,
    knobs_target: [f32; 4],
    knobs_smooth: [f32; 4],
    key: u8,
    bpm: f32,
    age_counter: u64,
    channels: [ChannelState; 16],
    voices: [Voice; MAX_VOICES],
    /// Stereo 1-pole output warmth filter state `[L, R]`
    lp_state: [f32; 2],
    /// Subtle right-channel 1st-order allpass state for true-stereo phase decorrelation
    /// (preserves mono compatibility and strict CC10 hard-panning)
    ap_x1: f32,
    ap_y1: f32,
    /// Subtle per-channel DC blocker state `[L, R]`
    dc_x1: [f32; 2],
    dc_y1: [f32; 2],
}

impl Player {
    fn new(bank: Arc<BankData>, id: usize, rate: f32) -> Self {
        let initial_patch = bank.patches[0];
        let voices = std::array::from_fn(|i| {
            let seed =
                0x9E37_79B9u32.wrapping_mul((i as u32) + 1) ^ (id as u32).wrapping_mul(2654435761);
            Voice::new(seed | 1, initial_patch)
        });
        Self {
            bank,
            id,
            rate,
            inv_sr: 1.0 / rate,
            program: 0,
            bank_lsb: 0,
            knobs_target: [0.5; 4],
            knobs_smooth: [0.5; 4],
            key: 60,
            bpm: 120.0,
            age_counter: 0,
            channels: [ChannelState::default(); 16],
            voices,
            lp_state: [0.0; 2],
            ap_x1: 0.0,
            ap_y1: 0.0,
            dc_x1: [0.0; 2],
            dc_y1: [0.0; 2],
        }
    }

    #[inline]
    fn current_patch(&self) -> VoicePatch {
        let len = self.bank.patches.len();
        if len == 0 {
            self.voices[0].patch
        } else {
            self.bank.patches[self.program % len]
        }
    }

    #[inline]
    pub fn select_program(&mut self, program_num: usize) {
        let len = self.bank.patches.len();
        if len > 0 {
            self.program = program_num % len;
        }
    }

    /// Handle one 3-byte MIDI message with zero heap allocation.
    pub fn midi(&mut self, msg: [u8; 3]) {
        let status = msg[0];
        if status < 0x80 || status >= 0xF0 {
            return;
        }
        let kind = status & 0xF0;
        let ch_idx = (status & 0x0F) as usize;
        let d1 = msg[1] & 0x7F;
        let d2 = msg[2] & 0x7F;

        match kind {
            0x90 if d2 > 0 => {
                // Note On: choose free voice, else oldest released voice, else oldest active voice
                let mut pick = 0usize;
                let mut found_free = false;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.active {
                        pick = i;
                        found_free = true;
                        break;
                    }
                }
                if !found_free {
                    for i in 1..MAX_VOICES {
                        let cand = &self.voices[i];
                        let best = &self.voices[pick];
                        let cand_released = !cand.held && !cand.sustaining && !cand.sostenuto;
                        let best_released = !best.held && !best.sustaining && !best.sostenuto;
                        if (cand_released, best.age) > (best_released, cand.age) {
                            pick = i;
                        }
                    }
                }
                self.age_counter = self.age_counter.wrapping_add(1);
                let age = self.age_counter;
                let patch = self.current_patch();
                let macros = MacroTargets::from_device_knobs(self.id, self.knobs_smooth);
                self.voices[pick].note_on(ch_idx as u8, d1, d2, age, patch, macros.vel_scale);
            }
            0x80 | 0x90 => {
                // Note Off (FIFO oldest held matching channel + note)
                let sustain = self.channels[ch_idx].sustain;
                let mut target: Option<usize> = None;
                for (i, v) in self.voices.iter().enumerate() {
                    if v.active && v.held && v.channel as usize == ch_idx && v.note == d1 {
                        if target.map_or(true, |t| v.age < self.voices[t].age) {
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
                    0 => {
                        // Bank Select MSB
                        self.bank_lsb = (d2 as usize) << 7;
                    }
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
                    32 => {
                        // Bank Select LSB
                        self.bank_lsb = (self.bank_lsb & !0x7F) | (d2 as usize);
                    }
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
                    74 => self.channels[ch_idx].brightness = unit,
                    100 => self.channels[ch_idx].rpn[1] = d2,
                    101 => self.channels[ch_idx].rpn[0] = d2,
                    119 => {
                        // picoX7 convenience CC119 program select
                        self.select_program(d2 as usize);
                    }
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
                        self.channels[ch_idx] = ChannelState::default();
                        for v in &mut self.voices {
                            if v.active && v.channel as usize == ch_idx {
                                v.poly_pressure = 0.0;
                                v.sostenuto = false;
                                if v.sustaining && !v.held {
                                    v.trigger_release();
                                }
                            }
                        }
                    }
                    123 => {
                        // All Notes Off
                        for v in &mut self.voices {
                            if v.active && v.channel as usize == ch_idx {
                                v.held = false;
                                v.trigger_release();
                            }
                        }
                    }
                    _ => {}
                }
            }
            0xC0 => {
                // Program Change
                let target = if self.bank.patches.len() > 128 {
                    self.bank_lsb.saturating_add(d1 as usize)
                } else {
                    d1 as usize
                };
                self.select_program(target);
            }
            0xD0 => {
                // Channel Aftertouch
                self.channels[ch_idx].aftertouch = d1 as f32 / 127.0;
            }
            0xE0 => {
                // Pitch Bend (14-bit centered at 8192)
                let raw14 = (d1 as i32) | ((d2 as i32) << 7);
                self.channels[ch_idx].bend = ((raw14 - 8192) as f32 / 8192.0).clamp(-1.0, 1.0);
            }
            _ => {}
        }
    }

    /// Update normalized macro knobs (`[0, 1]`), root key (`0..=127`), and tempo (`bpm`).
    pub fn update(&mut self, knobs: [f32; 4], key: u8, bpm: f32) {
        for (dst, &x) in self.knobs_target.iter_mut().zip(knobs.iter()) {
            *dst = if x.is_finite() {
                x.clamp(0.0, 1.0)
            } else {
                0.5
            };
        }
        self.key = key & 0x7F;
        self.bpm = if bpm.is_finite() {
            bpm.clamp(20.0, 300.0)
        } else {
            120.0
        };
    }

    /// Render one stereo frame with zero heap allocation. Output is guaranteed finite and in `[-1, 1]`.
    pub fn tick(&mut self, _input: [f32; 2]) -> [f32; 2] {
        // One-pole knob smoothing (~12 ms time constant, sample-rate scaled)
        let smooth_k = (85.0 * self.inv_sr).clamp(0.0005, 1.0);
        for (s, &t) in self.knobs_smooth.iter_mut().zip(self.knobs_target.iter()) {
            *s += smooth_k * (t - *s);
        }

        let macros = MacroTargets::from_device_knobs(self.id, self.knobs_smooth);
        let sr = self.rate as f64;
        let inv_sr = self.inv_sr;

        let mut mix = [0.0f32; 2];
        for v in &mut self.voices {
            if v.active {
                let ch = &self.channels[(v.channel & 0x0F) as usize];
                let frame = v.tick(ch, &macros, sr, inv_sr);
                mix[0] += frame[0];
                mix[1] += frame[1];
            }
        }

        // Subtle right-channel 1st-order allpass phase decorrelation for true stereo on mono-carrier
        // patches without disrupting strict L/R hard panning (only runs on right channel signal).
        let ap_coeff = (0.38 * macros.stereo_spread).clamp(0.05, 0.55);
        let r_in = mix[1];
        let r_ap = -ap_coeff * r_in + self.ap_x1 + ap_coeff * self.ap_y1;
        self.ap_x1 = r_in;
        self.ap_y1 = if r_ap.abs() < 1e-20 { 0.0 } else { r_ap };
        mix[1] = r_in + (r_ap - r_in) * (0.28 * macros.stereo_spread);

        // Gentle sample-rate-scaled stereo 1-pole output warmth filter
        let fc = macros.tone_cutoff_hz.clamp(400.0, 0.44 * self.rate);
        let alpha = 1.0 - (-TAU * fc * inv_sr).exp();
        let dc_r = (1.0 - 2.0 * PI * 10.0 * inv_sr).clamp(0.95, 0.9999);

        let mut out = [0.0f32; 2];
        for c in 0..2 {
            // Output warmth LP
            let lp = self.lp_state[c] + alpha * (mix[c] - self.lp_state[c]);
            self.lp_state[c] = if lp.abs() < 1e-20 { 0.0 } else { lp };

            // DC blocker (~10 Hz)
            let dc = lp - self.dc_x1[c] + dc_r * self.dc_y1[c];
            self.dc_x1[c] = lp;
            self.dc_y1[c] = if dc.abs() < 1e-20 { 0.0 } else { dc };

            // Smooth soft ceiling guaranteeing finite output in [-1, 1]
            let limited = (dc * 1.15).tanh();
            out[c] = if limited.is_finite() {
                limited.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        out
    }

    /// Reset all voices, envelopes, filters, and MIDI controllers to clean initial state.
    pub fn reset(&mut self) {
        self.channels = [ChannelState::default(); 16];
        self.age_counter = 0;
        self.knobs_smooth = self.knobs_target;
        self.lp_state = [0.0; 2];
        self.ap_x1 = 0.0;
        self.ap_y1 = 0.0;
        self.dc_x1 = [0.0; 2];
        self.dc_y1 = [0.0; 2];
        let patch = self.current_patch();
        for (i, v) in self.voices.iter_mut().enumerate() {
            let seed = 0x9E37_79B9u32.wrapping_mul((i as u32) + 1)
                ^ (self.id as u32).wrapping_mul(2654435761);
            *v = Voice::new(seed | 1, patch);
        }
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit & Validation Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_file_traits<T: Clone + Send + Sync>() {}
    fn assert_player_traits<T: Send>() {}

    fn build_vced_syx(patch: &VoicePatch, channel: u8) -> Vec<u8> {
        let mut data = [0u8; VCED_DATA_LEN];
        for (k, op) in patch.ops.iter().enumerate() {
            let o = &mut data[k * 21..(k + 1) * 21];
            o[0..4].copy_from_slice(&op.eg_rate);
            o[4..8].copy_from_slice(&op.eg_level);
            o[8] = op.kbd_bp;
            o[9] = op.kbd_ld;
            o[10] = op.kbd_rd;
            o[11] = op.kbd_lc;
            o[12] = op.kbd_rc;
            o[13] = op.kbd_rs;
            o[14] = op.ams;
            o[15] = op.kvs;
            o[16] = op.out_level;
            o[17] = op.osc_mode;
            o[18] = op.freq_coarse;
            o[19] = op.freq_fine;
            o[20] = op.detune;
        }
        data[126..130].copy_from_slice(&patch.pitch_eg_rate);
        data[130..134].copy_from_slice(&patch.pitch_eg_level);
        data[134] = patch.algorithm;
        data[135] = patch.feedback;
        data[136] = patch.osc_sync;
        data[137] = patch.lfo_speed;
        data[138] = patch.lfo_delay;
        data[139] = patch.lfo_pmd;
        data[140] = patch.lfo_amd;
        data[141] = patch.lfo_sync;
        data[142] = patch.lfo_wave;
        data[143] = patch.lfo_pms;
        data[144] = patch.transpose;
        data[145..155].copy_from_slice(&patch.name);

        let mut msg = Vec::with_capacity(163);
        msg.push(SYSEX_START);
        msg.push(YAMAHA_ID);
        msg.push(channel & 0x0F);
        msg.push(FORMAT_VCED_1);
        msg.push(0x01);
        msg.push(0x1B);
        msg.extend_from_slice(&data);
        msg.push(dx7_checksum(&data));
        msg.push(SYSEX_END);
        msg
    }

    fn build_vmem_syx(patches: &[VoicePatch; 32], channel: u8) -> Vec<u8> {
        let mut data = Vec::with_capacity(VMEM_DATA_LEN);
        for p in patches {
            data.extend_from_slice(&p.pack_vmem());
        }
        let mut msg = Vec::with_capacity(4104);
        msg.push(SYSEX_START);
        msg.push(YAMAHA_ID);
        msg.push(channel & 0x0F);
        msg.push(FORMAT_VMEM_32);
        msg.push(0x20);
        msg.push(0x00);
        msg.extend_from_slice(&data);
        msg.push(dx7_checksum(&data));
        msg.push(SYSEX_END);
        msg
    }

    /// Construct a clean synthetic FM tine/bell patch with configurable parameters.
    fn synthetic_tine_patch(name: &[u8; 10], alg: u8, fb: u8, transpose: u8) -> VoicePatch {
        let mut op = OpPatch {
            eg_rate: [96, 75, 50, 58],
            eg_level: [99, 86, 65, 0],
            kbd_bp: 39,
            kbd_ld: 10,
            kbd_rd: 12,
            kbd_lc: 0,
            kbd_rc: 1,
            kbd_rs: 2,
            ams: 1,
            kvs: 5,
            out_level: 82,
            osc_mode: 0,
            freq_coarse: 1,
            freq_fine: 0,
            detune: 7,
        };
        let mut ops = [op; NUM_OPS];
        // OP6 (idx 0): bright modulator
        op.freq_coarse = 14;
        op.out_level = 64;
        op.eg_rate = [98, 66, 44, 62];
        op.eg_level = [99, 45, 0, 0];
        op.detune = 9;
        ops[0] = op;
        // OP5 (idx 1): carrier / stack
        op.freq_coarse = 1;
        op.out_level = 92;
        op.eg_rate = [96, 52, 34, 54];
        op.eg_level = [99, 80, 55, 0];
        op.detune = 6;
        ops[1] = op;
        // OP4 (idx 2): modulator
        op.freq_coarse = 3;
        op.out_level = 70;
        op.eg_rate = [95, 62, 48, 60];
        op.eg_level = [99, 60, 20, 0];
        op.detune = 8;
        ops[2] = op;
        // OP3 (idx 3): carrier / mid
        op.freq_coarse = 1;
        op.out_level = 90;
        op.eg_rate = [94, 48, 30, 52];
        op.eg_level = [99, 85, 60, 0];
        op.detune = 7;
        ops[3] = op;
        // OP2 (idx 4): warm modulator
        op.freq_coarse = 2;
        op.out_level = 74;
        op.eg_rate = [92, 58, 42, 56];
        op.eg_level = [99, 70, 30, 0];
        op.detune = 5;
        ops[4] = op;
        // OP1 (idx 5): primary carrier
        op.freq_coarse = 1;
        op.out_level = 96;
        op.eg_rate = [96, 50, 32, 54];
        op.eg_level = [99, 88, 68, 0];
        op.detune = 7;
        ops[5] = op;

        VoicePatch {
            ops,
            pitch_eg_rate: [95, 80, 70, 65],
            pitch_eg_level: [50, 50, 50, 50],
            algorithm: alg & 31,
            feedback: fb & 7,
            osc_sync: 1,
            lfo_speed: 35,
            lfo_delay: 8,
            lfo_pmd: 12,
            lfo_amd: 10,
            lfo_sync: 1,
            lfo_wave: 4,
            lfo_pms: 2,
            transpose,
            name: *name,
        }
    }

    /// Deterministic 32-voice synthetic VMEM fixture matching the picoX7 MIT `SysEx.h` C++ oracle.
    fn build_oracle_vmem_syx() -> Vec<u8> {
        let mut raw = vec![0u8; VMEM_DATA_LEN];
        for p in 0..32usize {
            let v = &mut raw[p * 128..(p + 1) * 128];
            for k in 0..6usize {
                let o = &mut v[k * 17..(k + 1) * 17];
                o[0] = ((20 + p * 2 + k * 7) % 100) as u8;
                o[1] = ((30 + p + k * 5) % 100) as u8;
                o[2] = ((40 + p * 3 + k * 3) % 100) as u8;
                o[3] = ((50 + p + k * 9) % 100) as u8;
                o[4] = 99;
                o[5] = ((60 + p + k * 4) % 100) as u8;
                o[6] = ((50 + p + k * 2) % 100) as u8;
                o[7] = 0;
                o[8] = ((15 + p * 2 + k * 3) % 100) as u8;
                o[9] = ((p * 3 + k * 7) % 100) as u8;
                o[10] = ((p * 5 + k * 11) % 100) as u8;
                let lc = ((p + k) & 3) as u8;
                let rc = ((p + k + 1) & 3) as u8;
                o[11] = lc | (rc << 2);
                let rs = ((p + k) & 7) as u8;
                let det = ((p + k * 2) % 15) as u8;
                o[12] = rs | (det << 3);
                let ams = ((p + k) & 3) as u8;
                let kvs = ((p + k + 2) & 7) as u8;
                o[13] = ams | (kvs << 2);
                o[14] = ((50 + p + k * 6) % 100) as u8;
                let mode = if p == 31 && k == 0 { 1u8 } else { 0u8 };
                let fc = ((1 + k + (p & 3)) & 31) as u8;
                o[15] = mode | (fc << 1);
                o[16] = ((p * 3 + k * 13) % 100) as u8;
            }
            v[102] = 99;
            v[103] = 80;
            v[104] = 70;
            v[105] = 60;
            v[106] = 50;
            v[107] = 52;
            v[108] = 50;
            v[109] = 48;
            v[110] = p as u8;
            let fb = (p & 7) as u8;
            let oks = (p & 1) as u8;
            v[111] = fb | (oks << 3);
            v[112] = ((20 + p * 2) % 100) as u8;
            v[113] = ((p * 3) % 100) as u8;
            v[114] = ((p * 2) % 100) as u8;
            v[115] = ((p * 4) % 100) as u8;
            let lfks = ((p >> 1) & 1) as u8;
            let lfw = (p % 6) as u8;
            let lpms = (p & 7) as u8;
            v[116] = lfks | (lfw << 1) | (lpms << 4);
            v[117] = (12 + (p % 25)) as u8;
            let name = format!("SYNTH{:02}   ", p + 1);
            v[118..128].copy_from_slice(&name.as_bytes()[..10]);
        }
        let mut msg = Vec::with_capacity(4104);
        msg.push(SYSEX_START);
        msg.push(YAMAHA_ID);
        msg.push(0x00);
        msg.push(FORMAT_VMEM_32);
        msg.push(0x20);
        msg.push(0x00);
        msg.extend_from_slice(&raw);
        msg.push(dx7_checksum(&raw));
        msg.push(SYSEX_END);
        msg
    }

    #[test]
    fn public_traits_and_algorithm_invariants() {
        assert_file_traits::<File>();
        assert_player_traits::<Player>();

        // Verify topological invariant & valid carriers/feedback for all 32 DX7 algorithms
        for (idx, alg) in ALGORITHMS.iter().enumerate() {
            assert!(
                alg.carrier_mask != 0 && alg.carrier_count >= 1 && alg.carrier_count <= 6,
                "invalid carriers on alg {}",
                idx + 1
            );
            assert_eq!(alg.carrier_mask.count_ones() as u8, alg.carrier_count);
            assert!((alg.fb_src as usize) < NUM_OPS && (alg.fb_dst as usize) < NUM_OPS);
            for (dst, &mask) in alg.mod_masks.iter().enumerate() {
                for src in 0..NUM_OPS {
                    if (mask & (1 << src)) != 0 {
                        assert!(
                            src < dst,
                            "non-topological forward edge {src}->{dst} in alg {}",
                            idx + 1
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sysex_vmem_matches_picox7_mit_oracle() {
        let syx = build_oracle_vmem_syx();
        assert_eq!(syx.len(), 4104);
        assert_eq!(syx[4102], 0x79); // Matches picoX7 C++ oracle checksum
        let file = File::decode(77, &syx).expect("valid 32-voice VMEM must decode");
        assert_eq!(file.inner.patches.len(), 32);
        assert_eq!(file.title(), "SYNTH01 (32)");

        // Compute exact same FNV-64 digest over all unpacked fields as C++ SysEx.h oracle
        let mut h: u64 = 14695981039346656037;
        let mut mix = |b: u8| {
            h ^= b as u64;
            h = h.wrapping_mul(1099511628211);
        };
        for voice in &file.inner.patches {
            for op in &voice.ops {
                for &r in &op.eg_rate {
                    mix(r);
                }
                for &l in &op.eg_level {
                    mix(l);
                }
                mix(op.kbd_bp);
                mix(op.kbd_ld);
                mix(op.kbd_rd);
                mix(op.kbd_lc);
                mix(op.kbd_rc);
                mix(op.kbd_rs);
                mix(op.ams);
                mix(op.kvs);
                mix(op.out_level);
                mix(op.osc_mode);
                mix(op.freq_coarse);
                mix(op.freq_fine);
                mix(op.detune);
            }
            for &r in &voice.pitch_eg_rate {
                mix(r);
            }
            for &l in &voice.pitch_eg_level {
                mix(l);
            }
            mix(voice.algorithm);
            mix(voice.feedback);
            mix(voice.osc_sync);
            mix(voice.lfo_speed);
            mix(voice.lfo_delay);
            mix(voice.lfo_pmd);
            mix(voice.lfo_amd);
            mix(voice.lfo_sync);
            mix(voice.lfo_wave);
            mix(voice.lfo_pms);
            mix(voice.transpose);
            for &b in &voice.name {
                mix(b);
            }
        }
        assert_eq!(
            h, 0xe564_4ab2_efee_40e2,
            "must match picoX7 MIT SysEx.h oracle"
        );
    }

    #[test]
    fn sysex_vced_vmem_encode_decode_and_validation() {
        let p0 = synthetic_tine_patch(b"TINE ONE  ", 4, 3, 24);
        let vced = build_vced_syx(&p0, 3);
        assert_eq!(vced.len(), 163);
        let f1 = File::decode(77, &vced).expect("valid VCED");
        assert_eq!(f1.title(), "TINE ONE");
        assert_eq!(f1.inner.patches, vec![p0]);

        // Encode -> decode lossless round trip
        let enc = f1.encode();
        let f2 = File::decode(77, &enc).expect("valid FMBK round trip");
        assert_eq!(f2.title(), f1.title());
        assert_eq!(f2.inner.patches, f1.inner.patches);

        // Multi-message concatenated VCED + VMEM
        let mut concat = vced.clone();
        concat.extend_from_slice(&build_oracle_vmem_syx());
        let f_multi = File::decode(77, &concat).expect("concatenated VCED+VMEM");
        assert_eq!(f_multi.inner.patches.len(), 33);

        // Bad checksum in VCED
        let mut bad_vced = vced.clone();
        bad_vced[161] ^= 0x01;
        assert!(File::decode(77, &bad_vced).is_err());

        // Bad checksum in VMEM
        let mut bad_vmem = build_oracle_vmem_syx();
        bad_vmem[4102] = (bad_vmem[4102] + 1) & 0x7F;
        assert!(File::decode(77, &bad_vmem).is_err());

        // High-bit-set byte inside SysEx data
        let mut bad_7bit = vced.clone();
        bad_7bit[20] |= 0x80;
        assert!(File::decode(77, &bad_7bit).is_err());

        // Truncated, wrong manufacturer, bad format, missing F7, bad FMBK CRC
        assert!(File::decode(77, &[]).is_err());
        assert!(File::decode(77, &vced[..100]).is_err());
        let mut bad_mfr = vced.clone();
        bad_mfr[1] = 0x41;
        assert!(File::decode(77, &bad_mfr).is_err());
        let mut bad_fmt = vced.clone();
        bad_fmt[3] = 0x05;
        assert!(File::decode(77, &bad_fmt).is_err());
        let mut bad_end = vced.clone();
        bad_end[162] = 0x00;
        assert!(File::decode(77, &bad_end).is_err());
        let mut bad_crc = enc.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xFF;
        assert!(File::decode(77, &bad_crc).is_err());

        // Sample rate rejection bounds
        assert!(f1.prepare(77, 7999.0).is_err());
        assert!(f1.prepare(77, 384_001.0).is_err());
        assert!(f1.prepare(77, f32::NAN).is_err());
        assert!(f1.prepare(77, 8_000.0).is_ok());
        assert!(f1.prepare(77, 384_000.0).is_ok());
    }

    #[test]
    fn all_32_algorithms_render_finite_stereo_and_program_change_switches() {
        let mut bank_patches = [synthetic_tine_patch(b"ALG 01    ", 0, 4, 24); 32];
        for (i, p) in bank_patches.iter_mut().enumerate() {
            let mut nm = *b"ALG 00    ";
            nm[4] = b'0' + ((i + 1) / 10) as u8;
            nm[5] = b'0' + ((i + 1) % 10) as u8;
            *p = synthetic_tine_patch(&nm, i as u8, (i & 7) as u8, 24);
        }
        let syx = build_vmem_syx(&bank_patches, 0);
        let file = File::decode(77, &syx).unwrap();
        let mut player = file.prepare(77, 48_000.0).unwrap();
        player.update([0.42, 0.62, 0.31, 0.39], 60, 120.0);

        let mut prev_energy = -1.0f32;
        let mut distinct_pairs = 0usize;
        for prog in 0..32u8 {
            player.reset();
            player.midi([0xC0, prog, 0]);
            player.midi([0x90, 60, 110]);
            let mut peak = [0.0f32; 2];
            let mut side = 0.0f32;
            let mut energy = 0.0f32;
            for i in 0..2400 {
                if i == 1600 {
                    player.midi([0x80, 60, 0]);
                }
                let y = player.tick([0.0; 2]);
                assert!(y[0].is_finite() && y[1].is_finite());
                assert!(y[0].abs() <= 1.0 && y[1].abs() <= 1.0);
                peak[0] = peak[0].max(y[0].abs());
                peak[1] = peak[1].max(y[1].abs());
                side = side.max((y[0] - y[1]).abs());
                energy += y[0] * y[0] + y[1] * y[1];
            }
            assert!(peak[0] > 1e-4 && peak[1] > 1e-4, "silent alg {}", prog + 1);
            assert!(side > 1e-5, "dual mono on alg {}", prog + 1);
            if prev_energy >= 0.0 && (energy - prev_energy).abs() > 1e-3 {
                distinct_pairs += 1;
            }
            prev_energy = energy;
        }
        assert!(
            distinct_pairs >= 10,
            "program change must switch algorithms"
        );
    }

    #[test]
    fn midi_controls_sustain_velocity_pan_pitchbend_transpose_lfo_feedback() {
        // 1. Velocity response
        let p = synthetic_tine_patch(b"VEL TEST  ", 4, 5, 24);
        let f = File::decode(77, &build_vced_syx(&p, 0)).unwrap();
        let render_note =
            |file: &File, vel: u8, setup: &dyn Fn(&mut Player)| -> (f32, f32, Vec<[f32; 2]>) {
                let mut pl = file.prepare(77, 48_000.0).unwrap();
                pl.update([0.5, 0.5, 0.5, 0.5], 60, 120.0);
                setup(&mut pl);
                pl.midi([0x90, 60, vel]);
                let mut l_e = 0.0f32;
                let mut r_e = 0.0f32;
                let mut out = Vec::with_capacity(4800);
                for _ in 0..4800 {
                    let y = pl.tick([0.0; 2]);
                    l_e += y[0] * y[0];
                    r_e += y[1] * y[1];
                    out.push(y);
                }
                (l_e, r_e, out)
            };

        let (soft_l, _, _) = render_note(&f, 24, &|_| {});
        let (loud_l, _, _) = render_note(&f, 120, &|_| {});
        assert!(loud_l > soft_l * 2.0, "higher velocity must be louder");

        // 2. Stereo pan CC10 hard left vs hard right
        let (ll, lr, _) = render_note(&f, 100, &|pl| pl.midi([0xB0, 10, 0]));
        let (rl, rr, _) = render_note(&f, 100, &|pl| pl.midi([0xB0, 10, 127]));
        assert!(
            ll > lr * 100.0 && rr > rl * 100.0,
            "CC10 pan must steer L/R"
        );

        // 3. Pitch bend shifts waveform
        let (_, _, no_bend) = render_note(&f, 100, &|_| {});
        let (_, _, bent) = render_note(&f, 100, &|pl| pl.midi([0xE0, 0x7F, 0x7F]));
        assert_ne!(no_bend, bent, "pitch bend must alter rendered pitch");

        // 4. Transpose shifts pitch
        let p_up = synthetic_tine_patch(b"TRNP UP   ", 4, 5, 36); // +12 semitones
        let f_up = File::decode(77, &build_vced_syx(&p_up, 0)).unwrap();
        let (_, _, up_buf) = render_note(&f_up, 100, &|_| {});
        assert_ne!(no_bend, up_buf, "transpose must alter pitch");

        // 5. Sustain pedal CC64 holds note after NoteOff until pedal up
        let mut pl = f.prepare(77, 48_000.0).unwrap();
        pl.update([0.5, 0.5, 0.5, 0.5], 60, 120.0);
        pl.midi([0xB0, 64, 127]); // Sustain down
        pl.midi([0x90, 60, 110]);
        for _ in 0..2000 {
            pl.tick([0.0; 2]);
        }
        pl.midi([0x80, 60, 0]); // Note off while sustain down
        let mut held_energy = 0.0f32;
        for _ in 0..16_000 {
            let y = pl.tick([0.0; 2]);
            held_energy += y[0] * y[0];
        }
        assert!(held_energy > 1.0, "sustain pedal must hold note");
        pl.midi([0xB0, 64, 0]); // Release sustain
        for _ in 0..32_000 {
            pl.tick([0.0; 2]);
        }
        let mut tail_peak = 0.0f32;
        for _ in 0..2000 {
            let y = pl.tick([0.0; 2]);
            tail_peak = tail_peak.max(y[0].abs()).max(y[1].abs());
        }
        assert!(tail_peak < 0.05, "releasing sustain must let note decay");

        // 6. Feedback 0 vs 7 changes timbre (incl. multi-op loops Alg 4 & Alg 6)
        for &alg in &[0u8, 3u8, 5u8] {
            let p_fb0 = synthetic_tine_patch(b"FB ZERO   ", alg, 0, 24);
            let p_fb7 = synthetic_tine_patch(b"FB SEVEN  ", alg, 7, 24);
            let f_fb0 = File::decode(77, &build_vced_syx(&p_fb0, 0)).unwrap();
            let f_fb7 = File::decode(77, &build_vced_syx(&p_fb7, 0)).unwrap();
            let (_, _, b0) = render_note(&f_fb0, 100, &|_| {});
            let (_, _, b7) = render_note(&f_fb7, 100, &|_| {});
            assert_ne!(b0, b7, "feedback must change timbre on alg {}", alg + 1);
        }

        // 7. Detune changes phase/beating
        let mut p_det_lo = synthetic_tine_patch(b"DET LO    ", 31, 0, 24);
        let mut p_det_hi = p_det_lo;
        for op in &mut p_det_lo.ops {
            op.detune = 0;
        }
        for op in &mut p_det_hi.ops {
            op.detune = 14;
        }
        let (_, _, d_lo) = render_note(
            &File::decode(77, &build_vced_syx(&p_det_lo, 0)).unwrap(),
            100,
            &|_| {},
        );
        let (_, _, d_hi) = render_note(
            &File::decode(77, &build_vced_syx(&p_det_hi, 0)).unwrap(),
            100,
            &|_| {},
        );
        assert_ne!(d_lo, d_hi, "operator detune must alter output");

        // 8. Fixed-frequency operator mode produces identical pitch regardless of MIDI note
        let mut p_fixed = synthetic_tine_patch(b"FIXED FRQ ", 31, 0, 24);
        for (i, op) in p_fixed.ops.iter_mut().enumerate() {
            op.out_level = if i == 5 { 99 } else { 0 };
            op.osc_mode = 1; // Fixed
            op.freq_coarse = 2; // 100 Hz decade
            op.freq_fine = 64; // ~436.5 Hz
            op.kbd_ld = 0;
            op.kbd_rd = 0;
            op.kbd_rs = 0;
            op.kvs = 0;
        }
        p_fixed.lfo_pmd = 0;
        p_fixed.lfo_amd = 0;
        let f_fixed = File::decode(77, &build_vced_syx(&p_fixed, 0)).unwrap();
        let render_key = |k: u8| -> Vec<f32> {
            let mut pl = f_fixed.prepare(77, 48_000.0).unwrap();
            pl.update([0.5, 0.5, 0.5, 0.5], 60, 120.0);
            pl.midi([0xB0, 10, 0]); // Hard left so key_pan doesn't differ
            pl.midi([0x90, k, 100]);
            (0..1024).map(|_| pl.tick([0.0; 2])[0]).collect()
        };
        let fix_c3 = render_key(48);
        let fix_c5 = render_key(72);
        let max_diff = fix_c3
            .iter()
            .zip(fix_c5.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "fixed-mode operator must be pitch-invariant across keys (diff={max_diff})"
        );

        // 9. Envelope generator walks Attack -> Decay1 -> Decay2 -> Sustain -> Release -> End
        let mut eg = OpEg::silent();
        let mut op = synthetic_tine_patch(b"EG STAGE  ", 31, 0, 24).ops[5];
        op.eg_rate = [88, 84, 80, 82];
        op.eg_level = [99, 70, 50, 0];
        op.out_level = 99;
        op.kvs = 0;
        op.kbd_ld = 0;
        op.kbd_rd = 0;
        eg.key_on(&op, 60, 100, 1.0);
        let mut seen = [false; 6];
        let inv_sr = 1.0 / 48_000.0;
        for i in 0..48_000 {
            if i == 24_000 {
                eg.key_off();
            }
            seen[eg.stage as usize] = true;
            let _ = eg.tick(inv_sr, 0.0, 0.0, 0.0, 0.0);
        }
        assert!(
            seen.iter().all(|&s| s),
            "EG must traverse all 6 stages: {seen:?}"
        );

        // 10. All 6 LFO waveforms run cleanly and modulate pitch/amp
        let mut lfo_sigs = Vec::new();
        for w in 0..6u8 {
            let mut plfo = synthetic_tine_patch(b"LFO WAVE  ", 31, 0, 24);
            plfo.lfo_wave = w;
            plfo.lfo_speed = 70;
            plfo.lfo_delay = 0;
            plfo.lfo_pmd = 60;
            plfo.lfo_amd = 55;
            plfo.lfo_pms = 5;
            for op in &mut plfo.ops {
                op.ams = 2;
            }
            let fl = File::decode(77, &build_vced_syx(&plfo, 0)).unwrap();
            let (_, _, buf) = render_note(&fl, 100, &|_| {});
            lfo_sigs.push(buf);
        }
        for i in 0..5 {
            assert_ne!(
                lfo_sigs[i],
                lfo_sigs[i + 1],
                "distinct LFO waveforms must differ"
            );
        }
    }

    #[test]
    fn all_fm_device_ids_honor_all_four_knobs() {
        let p = synthetic_tine_patch(b"KNOB TEST ", 4, 3, 24);
        let syx = build_vced_syx(&p, 0);
        let fm_ids: &[(usize, [f32; 4])] = &[
            (10, [0.34, 0.48, 0.26, 0.55]),
            (11, [0.39, 0.59, 0.45, 0.31]),
            (19, [0.42, 0.33, 0.13, 0.49]),
            (20, [0.34, 0.48, 0.39, 0.57]),
            (22, [0.26, 0.54, 0.65, 0.32]),
            (31, [0.53, 0.37, 0.55, 0.31]),
            (50, [0.63, 0.45, 0.42, 0.57]),
            (62, [0.45, 0.23, 0.31, 0.36]),
            (77, [0.42, 0.62, 0.31, 0.39]),
            (140, [0.65, 0.49, 0.38, 0.41]),
        ];

        for &(id, defaults) in fm_ids {
            let file = File::decode(id, &syx).unwrap();
            let run = |knobs: [f32; 4]| -> Vec<[f32; 2]> {
                let mut pl = file.prepare(id, 48_000.0).unwrap();
                pl.update(knobs, 60, 120.0);
                pl.midi([0x90, 60, 100]);
                let mut buf = Vec::with_capacity(4096);
                for i in 0..4096 {
                    if i == 2400 {
                        pl.midi([0x80, 60, 0]);
                    }
                    buf.push(pl.tick([0.0; 2]));
                }
                buf
            };
            let base = run(defaults);
            for k in 0..4 {
                let mut alt = defaults;
                alt[k] = if defaults[k] < 0.5 { 0.95 } else { 0.05 };
                let changed = run(alt);
                let diff = base
                    .iter()
                    .zip(changed.iter())
                    .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
                    .fold(0.0f32, f32::max);
                assert!(
                    diff > 1e-4,
                    "knob {k} unresponsive on device {id} (diff={diff})"
                );
            }
        }
    }
}
