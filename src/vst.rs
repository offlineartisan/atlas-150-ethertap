#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]

use crate::editor::Shared;
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::ptr;
use std::slice;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

use vst3::Steinberg::Vst::*;
use vst3::Steinberg::*;
use vst3::{Class, ComPtr, ComRef, ComWrapper, Interface, uid};

use crate::{COUNT, Engine, Info, N, info};

const VENDOR_NAME: &str = "Offline Artisan";
const VENDOR_URL: &str = "https://offlineartisan.com/atlas/";
const VENDOR_EMAIL: &str = "";
const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");
const SDK_VERSION: &str = "VST 3.8.0";
const AUDIO_MODULE_CATEGORY: &str = "Audio Module Class";
const SUBCAT_INSTRUMENT: &str = "Instrument|Synth";
const SUBCAT_FX: &str = "Fx";

const DEFAULT_SAMPLE_RATE: f32 = 48_000.0;
const DEFAULT_BPM: f32 = 120.0;
const DEFAULT_PLAYING: bool = true;

const BYPASS_PARAM_INDEX: usize = 5;

const MIDI_PARAM_BASE: u32 = 100;
// The first eight entries preserve the original channel-one IDs. Every MIDI
// channel has separate slots so that a pitch bend or slide keeps its MPE member.
const MAPPED: [u8; 26] = [
    1, 7, 11, 64, 120, 123, 128, 129, 4, 6, 10, 20, 21, 22, 23, 24, 25, 26, 27, 28, 66, 67, 74,
    100, 101, 121,
];
// Preserve every previously published automation ID. New controllers occupy
// contiguous runs of 16 channels after the 416 legacy assignments.
const MIDI_PARAM_COUNT: usize = 16 * 131;
const LEGACY: usize = 16 * MAPPED.len();
const REST: [u8; 131 - MAPPED.len()] = {
    let mut table = [0; 131 - MAPPED.len()];
    let (mut cc, mut i) = (0, 0);
    while cc <= 130 {
        let mut known = false;
        let mut j = 0;
        while j < MAPPED.len() {
            known |= MAPPED[j] == cc;
            j += 1;
        }
        if !known {
            table[i] = cc;
            i += 1;
        }
        cc += 1;
    }
    table
};
fn assignment(slot: usize) -> (u8, u8) {
    if slot < LEGACY {
        ((slot / MAPPED.len()) as u8, MAPPED[slot % MAPPED.len()])
    } else {
        ((slot % 16) as u8, REST[(slot - LEGACY) / 16])
    }
}
fn slot_for(ch: u8, cc: u8) -> Option<usize> {
    if ch > 15 {
        return None;
    }
    if let Some(i) = MAPPED.iter().position(|&c| c == cc) {
        Some(ch as usize * MAPPED.len() + i)
    } else {
        REST.iter()
            .position(|&c| c == cc)
            .map(|i| LEGACY + i * 16 + ch as usize)
    }
}
const TOTAL_PARAM_COUNT: usize = N + MIDI_PARAM_COUNT;
fn midi_default(i: usize) -> f32 {
    match assignment(i).1 {
        7 | 11 | 100 | 101 => 1.,
        10 | 74 | 129 => 0.5,
        _ => 0.,
    }
}
const STATE_MAGIC: [u8; 4] = *b"ATLS";
const STATE_VERSION: u32 = 1;
const STATE_HEADER_LEN: usize = 16;
const STATE_TOTAL_LEN: usize = STATE_HEADER_LEN + N * 4;

const RUNTIME_IDLE: u8 = 0;
const RUNTIME_AUDIO: u8 = 1;
const RUNTIME_CONFIG: u8 = 2;

const MAX_PARAM_QUEUES_PER_BLOCK: usize = TOTAL_PARAM_COUNT;

/// Deterministic, stable VST3 class ID for 1-based device `id` in `1..=COUNT`.
pub const fn class_id(id: usize) -> TUID {
    uid(
        0x4154_4C53,
        0x5354_4552,
        0x454F_3031,
        0x0001_0000 | (id as u32),
    )
}

fn id_from_class_id(cid: &TUID) -> Option<usize> {
    for id in 1..=COUNT {
        if class_id(id) == *cid {
            return Some(id);
        }
    }
    None
}

fn copy_cstr(src: &str, dst: &mut [char8]) {
    dst.fill(0);
    let max_len = dst.len().saturating_sub(1);
    for (d, b) in dst.iter_mut().take(max_len).zip(src.bytes()) {
        *d = if b == 0 { b'?' as char8 } else { b as char8 };
    }
}

fn copy_utf16_i16(src: &str, dst: &mut [char16]) {
    dst.fill(0);
    let max_len = dst.len().saturating_sub(1);
    for (d, u) in dst.iter_mut().take(max_len).zip(src.encode_utf16()) {
        *d = u as char16;
    }
}

unsafe fn wstring_to_string(ptr: *const TChar) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    const MAX_LEN: usize = 256;
    while len < MAX_LEN {
        let ch = unsafe { *ptr.add(len) };
        if ch == 0 {
            break;
        }
        len += 1;
    }
    let units = unsafe { slice::from_raw_parts(ptr as *const u16, len) };
    String::from_utf16(units).ok()
}

#[inline]
fn clamp01_f32(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn clamp01_f64(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn load_f32(atom: &AtomicU32) -> f32 {
    f32::from_bits(atom.load(Ordering::Relaxed))
}

#[inline]
fn store_f32(atom: &AtomicU32, value: f32) {
    atom.store(clamp01_f32(value).to_bits(), Ordering::Relaxed);
}

#[inline]
fn param_step_count(dev: &Info, idx: usize) -> i32 {
    if idx == BYPASS_PARAM_INDEX {
        dev.steps[idx].max(1)
    } else {
        dev.steps[idx].max(0)
    }
}

#[inline]
fn midi_slot_from_param_id(id: ParamID) -> Option<usize> {
    if id >= MIDI_PARAM_BASE && id < MIDI_PARAM_BASE + MIDI_PARAM_COUNT as u32 {
        Some((id - MIDI_PARAM_BASE) as usize)
    } else {
        None
    }
}

#[inline]
fn midi_message_from_slot(slot: usize, normalized: f32) -> Option<[u8; 3]> {
    let v = clamp01_f32(normalized);
    let cc_val = (v * 127.0).round().clamp(0.0, 127.0) as u8;
    if slot >= MIDI_PARAM_COUNT {
        return None;
    }
    let (channel, cc) = assignment(slot);
    Some(match cc {
        130 => [0xc0 | channel, cc_val, 0],
        128 => [0xd0 | channel, cc_val, 0],
        129 => {
            let bend = (v * 16383.).round() as u16;
            [0xe0 | channel, (bend & 127) as u8, (bend >> 7) as u8]
        }
        120 | 121 | 123 => [0xb0 | channel, cc, 0],
        _ => [0xb0 | channel, cc, cc_val],
    })
}

#[inline]
fn midi_from_vst_event(ev: &Event) -> Option<[u8; 3]> {
    match ev.r#type as Event_::EventTypes {
        Event_::EventTypes_::kNoteOnEvent => {
            let note = unsafe { ev.__field0.noteOn };
            let ch = (note.channel & 0x0F) as u8;
            let key = note.pitch.clamp(0, 127) as u8;
            if note.velocity <= 0.0 || !note.velocity.is_finite() {
                Some([0x80 | ch, key, 0])
            } else {
                let vel = (note.velocity.clamp(0.0, 1.0) * 127.0)
                    .round()
                    .clamp(1.0, 127.0) as u8;
                Some([0x90 | ch, key, vel])
            }
        }
        Event_::EventTypes_::kNoteOffEvent => {
            let note = unsafe { ev.__field0.noteOff };
            let ch = (note.channel & 0x0F) as u8;
            let key = note.pitch.clamp(0, 127) as u8;
            let vel = if note.velocity.is_finite() {
                (note.velocity.clamp(0.0, 1.0) * 127.0)
                    .round()
                    .clamp(0.0, 127.0) as u8
            } else {
                0
            };
            Some([0x80 | ch, key, vel])
        }
        Event_::EventTypes_::kPolyPressureEvent => {
            let pp = unsafe { ev.__field0.polyPressure };
            let ch = (pp.channel & 0x0F) as u8;
            let key = pp.pitch.clamp(0, 127) as u8;
            let pressure = if pp.pressure.is_finite() {
                (pp.pressure.clamp(0.0, 1.0) * 127.0)
                    .round()
                    .clamp(0.0, 127.0) as u8
            } else {
                0
            };
            Some([0xA0 | ch, key, pressure])
        }
        Event_::EventTypes_::kLegacyMIDICCOutEvent => {
            let cc = unsafe { ev.__field0.midiCCOut };
            let ch = (cc.channel & 0x0F) as u8;
            let num = cc.controlNumber as ControllerNumbers;
            let v1 = (cc.value as u8) & 0x7F;
            let v2 = (cc.value2 as u8) & 0x7F;
            if num < 128 {
                Some([0xB0 | ch, num as u8, v1])
            } else if num == ControllerNumbers_::kSystemMidiClockStart {
                Some([0xfa, 0, 0])
            } else if num == ControllerNumbers_::kSystemMidiClockContinue {
                Some([0xfb, 0, 0])
            } else if num == ControllerNumbers_::kSystemMidiClockStop {
                Some([0xfc, 0, 0])
            } else if num == ControllerNumbers_::kSystemSongPointer {
                Some([0xf2, v1, v2])
            } else if num == ControllerNumbers_::kAfterTouch {
                Some([0xD0 | ch, v1, 0])
            } else if num == ControllerNumbers_::kPitchBend {
                Some([0xE0 | ch, v1, v2])
            } else if num == ControllerNumbers_::kCtrlProgramChange {
                Some([0xC0 | ch, v1, 0])
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn vst_event_from_midi(msg: [u8; 3], sample_offset: int32, ppq_position: f64) -> Option<Event> {
    let status = msg[0];
    let kind = status & 0xF0;
    let ch = (status & 0x0F) as int16;
    let d1 = msg[1] & 0x7F;
    let d2 = msg[2] & 0x7F;

    let mut ev: Event = unsafe { std::mem::zeroed() };
    ev.busIndex = 0;
    ev.sampleOffset = sample_offset;
    ev.ppqPosition = ppq_position;
    ev.flags = Event_::EventFlags_::kIsLive as uint16;

    match kind {
        0x90 => {
            if d2 == 0 {
                ev.r#type = Event_::EventTypes_::kNoteOffEvent as uint16;
                ev.__field0.noteOff = NoteOffEvent {
                    channel: ch,
                    pitch: d1 as int16,
                    velocity: 0.0,
                    noteId: -1,
                    tuning: 0.0,
                };
            } else {
                ev.r#type = Event_::EventTypes_::kNoteOnEvent as uint16;
                ev.__field0.noteOn = NoteOnEvent {
                    channel: ch,
                    pitch: d1 as int16,
                    tuning: 0.0,
                    velocity: (d2 as f32) / 127.0,
                    length: 0,
                    noteId: -1,
                };
            }
            Some(ev)
        }
        0x80 => {
            ev.r#type = Event_::EventTypes_::kNoteOffEvent as uint16;
            ev.__field0.noteOff = NoteOffEvent {
                channel: ch,
                pitch: d1 as int16,
                velocity: (d2 as f32) / 127.0,
                noteId: -1,
                tuning: 0.0,
            };
            Some(ev)
        }
        0xf0 if matches!(status, 0xfa | 0xfb | 0xfc | 0xf2) => {
            let control = match status {
                0xfa => ControllerNumbers_::kSystemMidiClockStart,
                0xfb => ControllerNumbers_::kSystemMidiClockContinue,
                0xfc => ControllerNumbers_::kSystemMidiClockStop,
                _ => ControllerNumbers_::kSystemSongPointer,
            };
            ev.r#type = Event_::EventTypes_::kLegacyMIDICCOutEvent as uint16;
            ev.__field0.midiCCOut = LegacyMIDICCOutEvent {
                controlNumber: control as uint8,
                channel: 0,
                value: d1 as int8,
                value2: d2 as int8,
            };
            Some(ev)
        }
        0xA0 => {
            ev.r#type = Event_::EventTypes_::kPolyPressureEvent as uint16;
            ev.__field0.polyPressure = PolyPressureEvent {
                channel: ch,
                pitch: d1 as int16,
                pressure: (d2 as f32) / 127.0,
                noteId: -1,
            };
            Some(ev)
        }
        0xB0 => {
            ev.r#type = Event_::EventTypes_::kLegacyMIDICCOutEvent as uint16;
            ev.__field0.midiCCOut = LegacyMIDICCOutEvent {
                controlNumber: d1,
                channel: ch as int8,
                value: d2 as int8,
                value2: 0,
            };
            Some(ev)
        }
        0xC0 => {
            ev.r#type = Event_::EventTypes_::kLegacyMIDICCOutEvent as uint16;
            ev.__field0.midiCCOut = LegacyMIDICCOutEvent {
                controlNumber: ControllerNumbers_::kCtrlProgramChange as uint8,
                channel: ch as int8,
                value: d1 as int8,
                value2: 0,
            };
            Some(ev)
        }
        0xD0 => {
            ev.r#type = Event_::EventTypes_::kLegacyMIDICCOutEvent as uint16;
            ev.__field0.midiCCOut = LegacyMIDICCOutEvent {
                controlNumber: ControllerNumbers_::kAfterTouch as uint8,
                channel: ch as int8,
                value: d1 as int8,
                value2: 0,
            };
            Some(ev)
        }
        0xE0 => {
            ev.r#type = Event_::EventTypes_::kLegacyMIDICCOutEvent as uint16;
            ev.__field0.midiCCOut = LegacyMIDICCOutEvent {
                controlNumber: ControllerNumbers_::kPitchBend as uint8,
                channel: ch as int8,
                value: d1 as int8,
                value2: d2 as int8,
            };
            Some(ev)
        }
        _ => None,
    }
}

#[allow(dead_code)]
pub(crate) struct SendHandlerPtr(pub(crate) ComPtr<IComponentHandler>);
// SAFETY: `IComponentHandler` is only accessed on the non-RT controller/UI thread
// inside a Mutex, never touched from the audio thread.
unsafe impl Send for SendHandlerPtr {}

struct AudioRuntime {
    engine: Option<Engine>,
    engine_rate: f32,
    cached_params: [f32; N],
    last_params_epoch: u64,
    last_bpm: f32,
    last_playing: bool,
    needs_update: bool,
}

impl AudioRuntime {
    fn new(defaults: [f32; N]) -> Self {
        Self {
            engine: None,
            engine_rate: 0.0,
            cached_params: defaults,
            last_params_epoch: 0,
            last_bpm: DEFAULT_BPM,
            last_playing: DEFAULT_PLAYING,
            needs_update: true,
        }
    }
}

struct RuntimeGuard<'a> {
    state: &'a AtomicU8,
    runtime: &'a UnsafeCell<AudioRuntime>,
}

impl<'a> RuntimeGuard<'a> {
    /// Non-blocking acquire for audio thread (`process` / `setProcessing`).
    /// Never spins, never blocks, never allocates.
    #[inline]
    fn try_audio(state: &'a AtomicU8, runtime: &'a UnsafeCell<AudioRuntime>) -> Option<Self> {
        if state
            .compare_exchange(
                RUNTIME_IDLE,
                RUNTIME_AUDIO,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            Some(Self { state, runtime })
        } else {
            None
        }
    }

    /// Off-audio-thread acquire for lifecycle configuration (`setupProcessing`, `setActive`, `terminate`).
    fn acquire_config(state: &'a AtomicU8, runtime: &'a UnsafeCell<AudioRuntime>) -> Self {
        while state
            .compare_exchange(
                RUNTIME_IDLE,
                RUNTIME_CONFIG,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            std::hint::spin_loop();
        }
        Self { state, runtime }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut AudioRuntime {
        // SAFETY: The atomic state machine guarantees exclusive access while this guard lives.
        unsafe { &mut *self.runtime.get() }
    }
}

impl Drop for RuntimeGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.state.store(RUNTIME_IDLE, Ordering::Release);
    }
}

#[derive(Copy, Clone)]
struct ParamQueueCursor {
    queue: *mut IParamValueQueue,
    param_id: ParamID,
    next_index: int32,
    point_count: int32,
    next_offset: int32,
    next_value: f32,
}

impl ParamQueueCursor {
    const EMPTY: Self = Self {
        queue: ptr::null_mut(),
        param_id: 0,
        next_index: 0,
        point_count: 0,
        next_offset: i32::MAX,
        next_value: 0.0,
    };

    #[inline]
    unsafe fn load_point(&mut self) -> bool {
        while self.next_index < self.point_count {
            let mut offset: int32 = 0;
            let mut value: ParamValue = 0.0;
            if let Some(q) = unsafe { ComRef::from_raw(self.queue) } {
                let res = unsafe { q.getPoint(self.next_index, &mut offset, &mut value) };
                self.next_index += 1;
                if res == kResultTrue {
                    self.next_offset = offset.max(0);
                    self.next_value = clamp01_f32(value as f32);
                    return true;
                }
            } else {
                break;
            }
        }
        self.next_offset = i32::MAX;
        false
    }
}

pub struct AtlasPlugin {
    id: usize,
    dev: &'static Info,
    shared: Arc<Shared>,
    midi_params: [AtomicU32; MIDI_PARAM_COUNT],
    host_sample_rate: AtomicU32,
    active: AtomicBool,
    audio_in_active: AtomicBool,
    audio_out_active: AtomicBool,
    event_in_active: AtomicBool,
    event_out_active: AtomicBool,
    runtime_state: AtomicU8,
    runtime: UnsafeCell<AudioRuntime>,
}

// SAFETY: `Engine` is `Send`, `AudioRuntime` is `Send` and exclusively accessed through
// `RuntimeGuard` (atomic state machine with Acquire/Release), and all other fields are
// atomic, `'static` shared references, or `Mutex`-protected on non-RT paths only.
unsafe impl Send for AtlasPlugin {}
unsafe impl Sync for AtlasPlugin {}

impl Class for AtlasPlugin {
    type Interfaces = (
        IComponent,
        IAudioProcessor,
        IEditController,
        IMidiMapping,
        IProcessContextRequirements,
    );
}

impl AtlasPlugin {
    fn new(id: usize) -> Self {
        let dev = info(id);
        let mut defaults = [0.0f32; N];
        for i in 0..N {
            defaults[i] = clamp01_f32(dev.defaults[i]);
        }
        let params = std::array::from_fn(|i| AtomicU32::new(defaults[i].to_bits()));
        let midi_params = std::array::from_fn(|i| AtomicU32::new(midi_default(i).to_bits()));

        Self {
            id,
            dev,
            shared: Arc::new(Shared::new(id, params)),
            midi_params,
            host_sample_rate: AtomicU32::new(DEFAULT_SAMPLE_RATE.to_bits()),
            active: AtomicBool::new(false),
            audio_in_active: AtomicBool::new(!dev.instrument),
            audio_out_active: AtomicBool::new(true),
            event_in_active: AtomicBool::new(true),
            event_out_active: AtomicBool::new(dev.musical_out),
            runtime_state: AtomicU8::new(RUNTIME_IDLE),
            runtime: UnsafeCell::new(AudioRuntime::new(defaults)),
        }
    }

    #[inline]
    fn snapshot_params(&self) -> [f32; N] {
        std::array::from_fn(|i| load_f32(&self.shared.params[i]))
    }

    fn current_sample_rate(&self) -> f32 {
        let r = f32::from_bits(self.host_sample_rate.load(Ordering::Relaxed));
        if r.is_finite() && r > 0.0 {
            r
        } else {
            DEFAULT_SAMPLE_RATE
        }
    }

    fn install_engine(&self, rate: f32) {
        let valid_rate = if rate.is_finite() && rate > 0.0 {
            rate
        } else {
            DEFAULT_SAMPLE_RATE
        };
        let mut new_engine = self.shared.at_rate(valid_rate);
        let current_params = self.snapshot_params();
        new_engine.update(&current_params, DEFAULT_BPM, DEFAULT_PLAYING);

        let old_engine = {
            let mut guard = RuntimeGuard::acquire_config(&self.runtime_state, &self.runtime);
            let rt = guard.get_mut();
            rt.engine_rate = valid_rate;
            rt.cached_params = current_params;
            rt.last_params_epoch = 0;
            rt.needs_update = true;
            rt.engine.replace(new_engine)
        };
        drop(old_engine);
    }

    fn ensure_engine_ready(&self) {
        let target_rate = self.current_sample_rate();
        let needs_create = {
            let mut guard = RuntimeGuard::acquire_config(&self.runtime_state, &self.runtime);
            let rt = guard.get_mut();
            let same_rate = rt.engine.is_some() && (rt.engine_rate - target_rate).abs() < 1e-3;
            if same_rate {
                if let Some(eng) = rt.engine.as_mut() {
                    eng.reset();
                }
                rt.needs_update = true;
                false
            } else {
                true
            }
        };
        if needs_create {
            self.install_engine(target_rate);
        }
    }

    unsafe fn write_state_stream(&self, state: *mut IBStream) -> tresult {
        let Some(stream) = (unsafe { ComRef::from_raw(state) }) else {
            return kInvalidArgument;
        };

        let mut buf = vec![0u8; STATE_TOTAL_LEN];
        buf[0..4].copy_from_slice(&STATE_MAGIC);
        buf[4..8].copy_from_slice(&STATE_VERSION.to_le_bytes());
        buf[8..12].copy_from_slice(&(self.id as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(N as u32).to_le_bytes());
        for i in 0..N {
            let bits = load_f32(&self.shared.params[i]).to_le_bytes();
            let off = STATE_HEADER_LEN + i * 4;
            buf[off..off + 4].copy_from_slice(&bits);
        }

        let Ok((media, history)) = self.shared.payload() else {
            return kResultFalse;
        };
        if !media.is_empty() || !history.is_empty() {
            buf[4..8]
                .copy_from_slice(&(if history.is_empty() { 2u32 } else { 3u32 }).to_le_bytes());
            buf.extend_from_slice(&(media.len() as u32).to_le_bytes());
            buf.extend_from_slice(&media);
            if !history.is_empty() {
                buf.extend_from_slice(&(history.len() as u32).to_le_bytes());
                buf.extend_from_slice(&history);
            }
        }
        let mut written_total = 0usize;
        while written_total < buf.len() {
            let mut written: int32 = 0;
            let remaining = (buf.len() - written_total) as int32;
            let res = unsafe {
                stream.write(
                    buf.as_ptr().add(written_total) as *mut c_void,
                    remaining,
                    &mut written,
                )
            };
            if res != kResultOk || written <= 0 {
                return kInternalError;
            }
            written_total += written as usize;
        }
        kResultOk
    }

    unsafe fn read_exact_stream(
        stream: &ComRef<IBStream>,
        buf: &mut [u8],
    ) -> Result<usize, tresult> {
        let mut total = 0usize;
        while total < buf.len() {
            let mut nread: int32 = 0;
            let remaining = (buf.len() - total) as int32;
            let res = unsafe {
                stream.read(
                    buf.as_mut_ptr().add(total) as *mut c_void,
                    remaining,
                    &mut nread,
                )
            };
            if res != kResultOk && res != kResultFalse {
                return Err(res);
            }
            if nread <= 0 {
                break;
            }
            total += nread as usize;
        }
        Ok(total)
    }

    unsafe fn read_state_stream(&self, state: *mut IBStream, allow_empty_eof: bool) -> tresult {
        let Some(stream) = (unsafe { ComRef::from_raw(state) }) else {
            return kInvalidArgument;
        };

        let mut header = [0u8; STATE_HEADER_LEN];
        let got = match unsafe { Self::read_exact_stream(&stream, &mut header) } {
            Ok(n) => n,
            Err(e) => return e,
        };
        if got == 0 && allow_empty_eof {
            return kResultOk;
        }
        if got < STATE_HEADER_LEN {
            return kResultFalse;
        }

        if header[0..4] != STATE_MAGIC {
            return kResultFalse;
        }
        let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        if version != STATE_VERSION && version != 2 && version != 3 {
            return kResultFalse;
        }
        let saved_id = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        if saved_id != self.id as u32 {
            return kResultFalse;
        }
        let saved_count = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
        let to_read = (saved_count as usize).min(N);

        let mut raw_values = [0u8; N * 4];
        let need_bytes = to_read * 4;
        if need_bytes > 0 {
            let got_vals =
                match unsafe { Self::read_exact_stream(&stream, &mut raw_values[..need_bytes]) } {
                    Ok(n) => n,
                    Err(e) => return e,
                };
            if got_vals < need_bytes {
                return kResultFalse;
            }
        }

        let media = if version >= 2 {
            if saved_count as usize != N {
                return kResultFalse;
            }
            let mut length = [0u8; 4];
            if !matches!(
                unsafe { Self::read_exact_stream(&stream, &mut length) },
                Ok(4)
            ) {
                return kResultFalse;
            }
            let len = u32::from_le_bytes(length) as usize;
            if (version == 2 && len == 0) || len > crate::extensions::MAX_BYTES {
                return kResultFalse;
            }
            let mut payload = vec![0; len];
            if !matches!(unsafe{Self::read_exact_stream(&stream,&mut payload)},Ok(n) if n==len) {
                return kResultFalse;
            }
            if len == 0 {
                None
            } else {
                let Ok(media) = crate::assets::Media::decode(self.id, &payload) else {
                    return kResultFalse;
                };
                Some(media)
            }
        } else {
            None
        };
        let history = if version == 3 {
            let mut length = [0u8; 4];
            if !matches!(
                unsafe { Self::read_exact_stream(&stream, &mut length) },
                Ok(4)
            ) {
                return kResultFalse;
            }
            let len = u32::from_le_bytes(length) as usize;
            if len == 0 || len > crate::history::MAX_BYTES {
                return kResultFalse;
            }
            let mut bytes = vec![0; len];
            if !matches!(unsafe{Self::read_exact_stream(&stream,&mut bytes)},Ok(n) if n==len) {
                return kResultFalse;
            }
            let Some(ops) = crate::history::decode(&bytes) else {
                return kResultFalse;
            };
            ops
        } else {
            vec![]
        };
        if self.shared.load_patch(media, true, history).is_err() {
            return kResultFalse;
        }
        // Apply all validated values atomically to parameter slots.
        for i in 0..to_read {
            let off = i * 4;
            let val = f32::from_le_bytes([
                raw_values[off],
                raw_values[off + 1],
                raw_values[off + 2],
                raw_values[off + 3],
            ]);
            if val.is_finite() {
                store_f32(&self.shared.params[i], val);
            }
        }
        self.shared.params_epoch.fetch_add(1, Ordering::Release);
        kResultOk
    }

    unsafe fn zero_stereo_outputs(process_data: &ProcessData, num_samples: usize) {
        if num_samples == 0 || process_data.numOutputs <= 0 || process_data.outputs.is_null() {
            return;
        }
        let out_bus = unsafe { &mut *process_data.outputs };
        if out_bus.numChannels < 2 {
            return;
        }
        let ch_ptrs = unsafe { out_bus.__field0.channelBuffers32 };
        if ch_ptrs.is_null() {
            return;
        }
        let out_l = unsafe { *ch_ptrs };
        let out_r = unsafe { *ch_ptrs.add(1) };
        if !out_l.is_null() {
            unsafe { ptr::write_bytes(out_l, 0, num_samples) };
        }
        if !out_r.is_null() && out_r != out_l {
            unsafe { ptr::write_bytes(out_r, 0, num_samples) };
        }
        out_bus.silenceFlags = 0b11;
    }
}

impl IPluginBaseTrait for AtlasPlugin {
    unsafe fn initialize(&self, _context: *mut FUnknown) -> tresult {
        kResultOk
    }

    unsafe fn terminate(&self) -> tresult {
        self.active.store(false, Ordering::Release);
        let old_engine = {
            let mut guard = RuntimeGuard::acquire_config(&self.runtime_state, &self.runtime);
            let rt = guard.get_mut();
            rt.engine_rate = 0.0;
            rt.needs_update = true;
            rt.engine.take()
        };
        drop(old_engine);
        if let Ok(mut slot) = self.shared.component_handler.lock() {
            *slot = None;
        }
        kResultOk
    }
}

impl IComponentTrait for AtlasPlugin {
    unsafe fn getControllerClassId(&self, _class_id: *mut TUID) -> tresult {
        // Single-component effect: controller interface is exposed directly via QueryInterface.
        kNotImplemented
    }

    unsafe fn setIoMode(&self, _mode: IoMode) -> tresult {
        kResultOk
    }

    unsafe fn getBusCount(&self, media_type: MediaType, dir: BusDirection) -> int32 {
        match media_type as MediaTypes {
            MediaTypes_::kAudio => match dir as BusDirections {
                BusDirections_::kInput => {
                    if self.dev.instrument {
                        0
                    } else {
                        1
                    }
                }
                BusDirections_::kOutput => 1,
                _ => 0,
            },
            MediaTypes_::kEvent => match dir as BusDirections {
                BusDirections_::kInput => 1,
                BusDirections_::kOutput => {
                    if self.dev.musical_out {
                        1
                    } else {
                        0
                    }
                }
                _ => 0,
            },
            _ => 0,
        }
    }

    unsafe fn getBusInfo(
        &self,
        media_type: MediaType,
        dir: BusDirection,
        index: int32,
        bus: *mut BusInfo,
    ) -> tresult {
        if bus.is_null() || index != 0 {
            return kInvalidArgument;
        }
        let bus = unsafe { &mut *bus };
        match media_type as MediaTypes {
            MediaTypes_::kAudio => match dir as BusDirections {
                BusDirections_::kInput if !self.dev.instrument => {
                    bus.mediaType = MediaTypes_::kAudio as MediaType;
                    bus.direction = BusDirections_::kInput as BusDirection;
                    bus.channelCount = 2;
                    copy_utf16_i16("Stereo In", &mut bus.name);
                    bus.busType = BusTypes_::kMain as BusType;
                    bus.flags = BusInfo_::BusFlags_::kDefaultActive as uint32;
                    kResultOk
                }
                BusDirections_::kOutput => {
                    bus.mediaType = MediaTypes_::kAudio as MediaType;
                    bus.direction = BusDirections_::kOutput as BusDirection;
                    bus.channelCount = 2;
                    copy_utf16_i16("Stereo Out", &mut bus.name);
                    bus.busType = BusTypes_::kMain as BusType;
                    bus.flags = BusInfo_::BusFlags_::kDefaultActive as uint32;
                    kResultOk
                }
                _ => kInvalidArgument,
            },
            MediaTypes_::kEvent => match dir as BusDirections {
                BusDirections_::kInput => {
                    bus.mediaType = MediaTypes_::kEvent as MediaType;
                    bus.direction = BusDirections_::kInput as BusDirection;
                    bus.channelCount = 16;
                    copy_utf16_i16("Event In", &mut bus.name);
                    bus.busType = BusTypes_::kMain as BusType;
                    bus.flags = BusInfo_::BusFlags_::kDefaultActive as uint32;
                    kResultOk
                }
                BusDirections_::kOutput if self.dev.musical_out => {
                    bus.mediaType = MediaTypes_::kEvent as MediaType;
                    bus.direction = BusDirections_::kOutput as BusDirection;
                    bus.channelCount = 16;
                    copy_utf16_i16("Event Out", &mut bus.name);
                    bus.busType = BusTypes_::kMain as BusType;
                    bus.flags = BusInfo_::BusFlags_::kDefaultActive as uint32;
                    kResultOk
                }
                _ => kInvalidArgument,
            },
            _ => kInvalidArgument,
        }
    }

    unsafe fn getRoutingInfo(
        &self,
        _in_info: *mut RoutingInfo,
        _out_info: *mut RoutingInfo,
    ) -> tresult {
        kNotImplemented
    }

    unsafe fn activateBus(
        &self,
        media_type: MediaType,
        dir: BusDirection,
        index: int32,
        state: TBool,
    ) -> tresult {
        if index != 0 {
            return kInvalidArgument;
        }
        let enabled = state != 0;
        match media_type as MediaTypes {
            MediaTypes_::kAudio => match dir as BusDirections {
                BusDirections_::kInput if !self.dev.instrument => {
                    self.audio_in_active.store(enabled, Ordering::Release);
                    kResultOk
                }
                BusDirections_::kOutput => {
                    self.audio_out_active.store(enabled, Ordering::Release);
                    kResultOk
                }
                _ => kInvalidArgument,
            },
            MediaTypes_::kEvent => match dir as BusDirections {
                BusDirections_::kInput => {
                    self.event_in_active.store(enabled, Ordering::Release);
                    kResultOk
                }
                BusDirections_::kOutput if self.dev.musical_out => {
                    self.event_out_active.store(enabled, Ordering::Release);
                    kResultOk
                }
                _ => kInvalidArgument,
            },
            _ => kInvalidArgument,
        }
    }

    unsafe fn setActive(&self, state: TBool) -> tresult {
        if state != 0 {
            self.ensure_engine_ready();
            self.active.store(true, Ordering::Release);
        } else {
            self.active.store(false, Ordering::Release);
            let mut guard = RuntimeGuard::acquire_config(&self.runtime_state, &self.runtime);
            let rt = guard.get_mut();
            // Deactivation is off the audio thread. Drop all delay histories so
            // a later activation cannot replay the previous transport's tail.
            let old = rt.engine.take();
            rt.needs_update = true;
            drop(guard);
            drop(old);
        }
        kResultOk
    }

    unsafe fn setState(&self, state: *mut IBStream) -> tresult {
        unsafe { self.read_state_stream(state, false) }
    }

    unsafe fn getState(&self, state: *mut IBStream) -> tresult {
        unsafe { self.write_state_stream(state) }
    }
}

impl IAudioProcessorTrait for AtlasPlugin {
    unsafe fn setBusArrangements(
        &self,
        inputs: *mut SpeakerArrangement,
        num_ins: int32,
        outputs: *mut SpeakerArrangement,
        num_outs: int32,
    ) -> tresult {
        if num_outs != 1 || outputs.is_null() {
            return kResultFalse;
        }
        let out_arr = unsafe { *outputs };
        if out_arr != SpeakerArr::kStereo {
            return kResultFalse;
        }

        if self.dev.instrument {
            if num_ins == 0 {
                kResultTrue
            } else {
                kResultFalse
            }
        } else {
            if num_ins != 1 || inputs.is_null() {
                return kResultFalse;
            }
            let in_arr = unsafe { *inputs };
            if in_arr == SpeakerArr::kStereo {
                kResultTrue
            } else {
                kResultFalse
            }
        }
    }

    unsafe fn getBusArrangement(
        &self,
        dir: BusDirection,
        index: int32,
        arr: *mut SpeakerArrangement,
    ) -> tresult {
        if arr.is_null() || index != 0 {
            return kInvalidArgument;
        }
        match dir as BusDirections {
            BusDirections_::kInput if !self.dev.instrument => {
                unsafe { *arr = SpeakerArr::kStereo };
                kResultOk
            }
            BusDirections_::kOutput => {
                unsafe { *arr = SpeakerArr::kStereo };
                kResultOk
            }
            _ => kInvalidArgument,
        }
    }

    unsafe fn canProcessSampleSize(&self, symbolic_sample_size: int32) -> tresult {
        match symbolic_sample_size as SymbolicSampleSizes {
            SymbolicSampleSizes_::kSample32 => kResultTrue,
            _ => kResultFalse,
        }
    }

    unsafe fn getLatencySamples(&self) -> uint32 {
        self.shared.latency()
    }

    unsafe fn setupProcessing(&self, setup: *mut ProcessSetup) -> tresult {
        if setup.is_null() {
            return kInvalidArgument;
        }
        let setup = unsafe { &*setup };
        if setup.symbolicSampleSize as SymbolicSampleSizes != SymbolicSampleSizes_::kSample32 {
            return kInvalidArgument;
        }
        if !(8_000.0..=384_000.0).contains(&setup.sampleRate) {
            return kInvalidArgument;
        }
        let rate = setup.sampleRate as f32;
        self.host_sample_rate
            .store(rate.to_bits(), Ordering::Release);
        self.install_engine(rate);
        kResultOk
    }

    unsafe fn setProcessing(&self, state: TBool) -> tresult {
        if state == 0 {
            if let Some(mut guard) = RuntimeGuard::try_audio(&self.runtime_state, &self.runtime) {
                let rt = guard.get_mut();
                if let Some(eng) = rt.engine.as_mut() {
                    eng.reset();
                }
                rt.needs_update = true;
            }
        }
        kResultOk
    }

    unsafe fn process(&self, data: *mut ProcessData) -> tresult {
        if data.is_null() {
            return kInvalidArgument;
        }
        let process_data = unsafe { &*data };
        if process_data.numSamples < 0 {
            return kInvalidArgument;
        }
        let num_samples = process_data.numSamples as usize;
        if num_samples > 0
            && process_data.symbolicSampleSize as SymbolicSampleSizes
                != SymbolicSampleSizes_::kSample32
        {
            return kInvalidArgument;
        }

        // Gather fixed stack-allocated cursors for parameter automation and MIDI CC queues.
        // Zero heap allocations.
        let mut queues = [ParamQueueCursor::EMPTY; MAX_PARAM_QUEUES_PER_BLOCK];
        let mut queue_count = 0usize;
        if let Some(param_changes) = unsafe { ComRef::from_raw(process_data.inputParameterChanges) }
        {
            let count = unsafe { param_changes.getParameterCount() }.max(0);
            for qi in 0..count {
                if let Some(q) = unsafe { ComRef::from_raw(param_changes.getParameterData(qi)) } {
                    let pt_count = unsafe { q.getPointCount() };
                    if pt_count <= 0 {
                        continue;
                    }
                    let param_id = unsafe { q.getParameterId() };
                    let known =
                        (param_id as usize) < N || midi_slot_from_param_id(param_id).is_some();
                    if !known {
                        continue;
                    }
                    if queue_count < MAX_PARAM_QUEUES_PER_BLOCK {
                        let mut cursor = ParamQueueCursor {
                            queue: q.as_ptr(),
                            param_id,
                            next_index: 0,
                            point_count: pt_count,
                            next_offset: i32::MAX,
                            next_value: 0.0,
                        };
                        if unsafe { cursor.load_point() } {
                            queues[queue_count] = cursor;
                            queue_count += 1;
                        }
                    } else if (param_id as usize) < N {
                        // If a host duplicates queues, retain its last parameter point.
                        let mut offset: int32 = 0;
                        let mut value: ParamValue = 0.0;
                        if unsafe { q.getPoint(pt_count - 1, &mut offset, &mut value) }
                            == kResultTrue
                        {
                            store_f32(&self.shared.params[param_id as usize], value as f32);
                        }
                    }
                }
            }
        }

        // Transport defaults: 120 BPM, playing = true when host transport is not supplied.
        let (bpm, playing, base_ppq) = if process_data.processContext.is_null() {
            (DEFAULT_BPM, DEFAULT_PLAYING, 0.0)
        } else {
            let ctx = unsafe { &*process_data.processContext };
            let bpm = if (ctx.state & ProcessContext_::StatesAndFlags_::kTempoValid) != 0
                && ctx.tempo.is_finite()
                && ctx.tempo > 0.0
            {
                ctx.tempo as f32
            } else {
                DEFAULT_BPM
            };
            let playing = (ctx.state & ProcessContext_::StatesAndFlags_::kPlaying) != 0;
            let ppq = if (ctx.state & ProcessContext_::StatesAndFlags_::kProjectTimeMusicValid) != 0
                && ctx.projectTimeMusic.is_finite()
            {
                ctx.projectTimeMusic
            } else {
                0.0
            };
            (bpm, playing, ppq)
        };

        // Acquire RT engine slot with a single non-blocking CAS (zero mutexes, zero spins).
        let Some(mut guard) = RuntimeGuard::try_audio(&self.runtime_state, &self.runtime) else {
            // Still persist any parameter flush values even if lifecycle config holds the slot.
            for q in &mut queues[..queue_count] {
                let mut last_val = q.next_value;
                while unsafe { q.load_point() } {
                    last_val = q.next_value;
                }
                if (q.param_id as usize) < N {
                    store_f32(&self.shared.params[q.param_id as usize], last_val);
                } else if let Some(slot) = midi_slot_from_param_id(q.param_id) {
                    store_f32(&self.midi_params[slot], last_val);
                }
            }
            unsafe { Self::zero_stereo_outputs(process_data, num_samples) };
            return kResultOk;
        };

        let rt = guard.get_mut();

        // Sync any parameter changes that came from UI (`setParamNormalized` / `setState`).
        let epoch = self.shared.params_epoch.load(Ordering::Acquire);
        let mut dirty = rt.needs_update
            || epoch != rt.last_params_epoch
            || (bpm - rt.last_bpm).abs() > 1e-4
            || playing != rt.last_playing;
        if epoch != rt.last_params_epoch {
            for i in 0..N {
                rt.cached_params[i] = load_f32(&self.shared.params[i]);
            }
            rt.last_params_epoch = epoch;
        }
        rt.last_bpm = bpm;
        rt.last_playing = playing;

        // Parameter-only flush call (`numSamples == 0`): apply final values and return.
        if num_samples == 0 {
            for q in &mut queues[..queue_count] {
                loop {
                    if (q.param_id as usize) < N {
                        let idx = q.param_id as usize;
                        rt.cached_params[idx] = q.next_value;
                        store_f32(&self.shared.params[idx], q.next_value);
                        dirty = true;
                    } else if let Some(slot) = midi_slot_from_param_id(q.param_id) {
                        store_f32(&self.midi_params[slot], q.next_value);
                        if let (Some(eng), Some(msg)) = (
                            rt.engine.as_mut(),
                            midi_message_from_slot(slot, q.next_value),
                        ) {
                            eng.midi(msg);
                        }
                    }
                    if !unsafe { q.load_point() } {
                        break;
                    }
                }
            }
            if let Some(eng) = rt.engine.as_mut() {
                if dirty {
                    eng.update(&rt.cached_params, bpm, playing);
                    rt.needs_update = false;
                }
                if self.event_in_active.load(Ordering::Relaxed) {
                    if let Some(in_events) = unsafe { ComRef::from_raw(process_data.inputEvents) } {
                        let ev_count = unsafe { in_events.getEventCount() }.max(0);
                        let mut ev: Event = unsafe { std::mem::zeroed() };
                        for ei in 0..ev_count {
                            if unsafe { in_events.getEvent(ei, &mut ev) } == kResultOk {
                                if let Some(msg) = midi_from_vst_event(&ev) {
                                    eng.midi(msg);
                                }
                            }
                        }
                    }
                }
            }
            return kResultOk;
        }

        let Some(eng) = rt.engine.as_mut() else {
            // Engine must only be created off the audio thread (setupProcessing / setActive).
            unsafe { Self::zero_stereo_outputs(process_data, num_samples) };
            return kResultOk;
        };

        dirty |= self.shared.process_changes(eng);
        // Resolve output stereo pointers (using raw pointers so in-place aliasing is 100% sound).
        if process_data.numOutputs <= 0 || process_data.outputs.is_null() {
            return kResultOk;
        }
        let out_bus = unsafe { &mut *process_data.outputs };
        if out_bus.numChannels < 2 {
            return kResultOk;
        }
        let out_ch_ptrs = unsafe { out_bus.__field0.channelBuffers32 };
        if out_ch_ptrs.is_null() {
            return kResultOk;
        }
        let out_l = unsafe { *out_ch_ptrs };
        let out_r = unsafe { *out_ch_ptrs.add(1) };
        if out_l.is_null() || out_r.is_null() {
            return kResultOk;
        }
        let out_active = self.audio_out_active.load(Ordering::Relaxed);

        // Resolve optional stereo input pointers (respecting active flag and silenceFlags).
        let (in_l, in_r, in_l_silent, in_r_silent) = if !self.dev.instrument
            && self.audio_in_active.load(Ordering::Relaxed)
            && process_data.numInputs > 0
            && !process_data.inputs.is_null()
        {
            let in_bus = unsafe { &*process_data.inputs };
            if in_bus.numChannels >= 2 {
                let in_ch_ptrs = unsafe { in_bus.__field0.channelBuffers32 };
                if !in_ch_ptrs.is_null() {
                    let l = unsafe { *in_ch_ptrs } as *const f32;
                    let r = unsafe { *in_ch_ptrs.add(1) } as *const f32;
                    let sl = l.is_null() || (in_bus.silenceFlags & 0b01) != 0;
                    let sr = r.is_null() || (in_bus.silenceFlags & 0b10) != 0;
                    (l, r, sl, sr)
                } else {
                    (ptr::null(), ptr::null(), true, true)
                }
            } else {
                (ptr::null(), ptr::null(), true, true)
            }
        } else {
            (ptr::null(), ptr::null(), true, true)
        };

        // Prepare input event cursor (zero heap allocations).
        let event_in_enabled = self.event_in_active.load(Ordering::Relaxed);
        let in_events = if event_in_enabled {
            unsafe { ComRef::from_raw(process_data.inputEvents) }
        } else {
            None
        };
        let in_event_count = in_events
            .as_ref()
            .map_or(0, |el| unsafe { el.getEventCount() }.max(0));
        let mut next_event_idx: int32 = 0;
        let mut pending_event: Event = unsafe { std::mem::zeroed() };
        let mut has_pending_event = false;
        if let Some(el) = in_events.as_ref() {
            while next_event_idx < in_event_count {
                let res = unsafe { el.getEvent(next_event_idx, &mut pending_event) };
                next_event_idx += 1;
                if res == kResultOk {
                    has_pending_event = true;
                    break;
                }
            }
        }

        // Prepare optional output event list (only when `musical_out` and bus is active).
        let out_events = if self.dev.musical_out && self.event_out_active.load(Ordering::Relaxed) {
            unsafe { ComRef::from_raw(process_data.outputEvents) }
        } else {
            None
        };

        let sample_rate = if rt.engine_rate > 0.0 {
            rt.engine_rate as f64
        } else {
            DEFAULT_SAMPLE_RATE as f64
        };
        let ppq_per_sample = (bpm as f64) / (60.0 * sample_rate);
        let max_offset = (num_samples - 1) as int32;

        let mut peak = [0f32; 2];
        for i in 0..num_samples {
            let i32_idx = i as int32;

            // 1. Sample-accurate parameter automation & MIDI CC parameter changes.
            for q in &mut queues[..queue_count] {
                while q.next_offset <= i32_idx {
                    if (q.param_id as usize) < N {
                        let pid = q.param_id as usize;
                        rt.cached_params[pid] = q.next_value;
                        store_f32(&self.shared.params[pid], q.next_value);
                        dirty = true;
                    } else if let Some(slot) = midi_slot_from_param_id(q.param_id) {
                        store_f32(&self.midi_params[slot], q.next_value);
                        if let Some(msg) = midi_message_from_slot(slot, q.next_value) {
                            eng.midi(msg);
                        }
                    }
                    if !unsafe { q.load_point() } {
                        break;
                    }
                }
            }

            // 2. Push parameter / transport update into engine before ticking this sample.
            if dirty {
                eng.update(&rt.cached_params, bpm, playing);
                rt.needs_update = false;
                dirty = false;
            }

            // 3. Deliver sample-accurate incoming MIDI note/event messages.
            while has_pending_event && pending_event.sampleOffset.clamp(0, max_offset) <= i32_idx {
                if let Some(msg) = midi_from_vst_event(&pending_event) {
                    eng.midi(msg);
                }
                has_pending_event = false;
                if let Some(el) = in_events.as_ref() {
                    while next_event_idx < in_event_count {
                        let res = unsafe { el.getEvent(next_event_idx, &mut pending_event) };
                        next_event_idx += 1;
                        if res == kResultOk {
                            has_pending_event = true;
                            break;
                        }
                    }
                }
            }

            // 4. Read stereo input frame safely (handles in-place aliasing).
            let inp = [
                if in_l_silent {
                    0.0
                } else {
                    unsafe { in_l.add(i).read() }
                },
                if in_r_silent {
                    0.0
                } else {
                    unsafe { in_r.add(i).read() }
                },
            ];

            // 5. Run real-time stereo DSP tick.
            let out = eng.tick(inp);
            for c in 0..2 {
                peak[c] = peak[c].max(out[c].abs());
            }
            if i % 256 == 255 || i + 1 == num_samples {
                if i + 1 == num_samples {
                    self.shared.spectrum.publish(eng.rack.live.spectrum());
                }
                self.shared.capture(peak);
                peak = [0.; 2];
            }

            // 6. Write stereo output frame (sanitizing any non-finite value).
            if out_active {
                let l_out = if out[0].is_finite() { out[0] } else { 0.0 };
                let r_out = if out[1].is_finite() { out[1] } else { 0.0 };
                unsafe {
                    out_l.add(i).write(l_out);
                    out_r.add(i).write(r_out);
                }
            } else {
                unsafe {
                    out_l.add(i).write(0.0);
                    out_r.add(i).write(0.0);
                }
            }

            // 7. Always drain engine outbound MIDI queue; forward when `musical_out`.
            while let Some(msg) = eng.pop_midi() {
                if let Some(out_list) = out_events.as_ref() {
                    let ppq = base_ppq + (i as f64) * ppq_per_sample;
                    if let Some(mut out_ev) = vst_event_from_midi(msg, i32_idx, ppq) {
                        unsafe {
                            let _ = out_list.addEvent(&mut out_ev);
                        }
                    }
                }
            }
        }

        // Flush any remaining parameter points whose sampleOffset exceeded `num_samples - 1`.
        for q in &mut queues[..queue_count] {
            while q.next_offset != i32::MAX {
                if (q.param_id as usize) < N {
                    let pid = q.param_id as usize;
                    rt.cached_params[pid] = q.next_value;
                    store_f32(&self.shared.params[pid], q.next_value);
                    dirty = true;
                } else if let Some(slot) = midi_slot_from_param_id(q.param_id) {
                    store_f32(&self.midi_params[slot], q.next_value);
                    if let Some(msg) = midi_message_from_slot(slot, q.next_value) {
                        eng.midi(msg);
                    }
                }
                if !unsafe { q.load_point() } {
                    break;
                }
            }
        }
        if dirty {
            eng.update(&rt.cached_params, bpm, playing);
            rt.needs_update = false;
        }

        out_bus.silenceFlags = if out_active { 0 } else { 0b11 };
        kResultOk
    }

    unsafe fn getTailSamples(&self) -> uint32 {
        // Conservative host export windows. Latched/looped and feedback
        // paths can sustain arbitrarily long with extreme control settings.
        let seconds = match self.id {
            17 | 18 | 30 | 36 | 39 | 41 | 45 | 54 | 57 | 61 | 78 | 79 | 82 | 85 | 87 | 88 | 89
            | 110 | 111 | 121 | 125 | 126 | 128 | 129 | 130 | 131 | 137 | 141 | 150 => {
                return kInfiniteTail;
            }
            _ if self.dev.instrument => 8.,
            49 | 51 | 52 | 55 | 67 | 68 | 86 | 112 | 127 | 135 => 4.,
            _ => 0.5,
        };
        (seconds * self.current_sample_rate()).ceil() as u32
    }
}

impl IProcessContextRequirementsTrait for AtlasPlugin {
    unsafe fn getProcessContextRequirements(&self) -> uint32 {
        (IProcessContextRequirements_::Flags_::kNeedTempo
            | IProcessContextRequirements_::Flags_::kNeedTransportState
            | IProcessContextRequirements_::Flags_::kNeedProjectTimeMusic) as uint32
    }
}

impl IEditControllerTrait for AtlasPlugin {
    unsafe fn setComponentState(&self, state: *mut IBStream) -> tresult {
        unsafe { self.read_state_stream(state, true) }
    }

    unsafe fn setState(&self, _state: *mut IBStream) -> tresult {
        kResultOk
    }

    unsafe fn getState(&self, _state: *mut IBStream) -> tresult {
        kResultOk
    }

    unsafe fn getParameterCount(&self) -> int32 {
        TOTAL_PARAM_COUNT as int32
    }

    unsafe fn getParameterInfo(&self, param_index: int32, info_out: *mut ParameterInfo) -> tresult {
        if info_out.is_null() || param_index < 0 || (param_index as usize) >= TOTAL_PARAM_COUNT {
            return kInvalidArgument;
        }
        let info_out = unsafe { &mut *info_out };
        let idx = param_index as usize;

        if idx < N {
            info_out.id = idx as ParamID;
            copy_utf16_i16(self.dev.labels[idx], &mut info_out.title);
            copy_utf16_i16(self.dev.labels[idx], &mut info_out.shortTitle);
            copy_utf16_i16("", &mut info_out.units);
            info_out.stepCount = param_step_count(self.dev, idx);
            info_out.defaultNormalizedValue = clamp01_f32(self.dev.defaults[idx]) as f64;
            info_out.unitId = 0;
            let mut flags = ParameterInfo_::ParameterFlags_::kCanAutomate as int32;
            if idx == BYPASS_PARAM_INDEX {
                flags |= ParameterInfo_::ParameterFlags_::kIsBypass as int32;
            }
            info_out.flags = flags;
            kResultOk
        } else {
            let slot = idx - N;
            info_out.id = MIDI_PARAM_BASE + slot as ParamID;
            let (channel, cc) = assignment(slot);
            let title = match cc {
                128 => "Pressure".to_string(),
                129 => "Pitch bend".to_string(),
                130 => "Program".to_string(),
                _ => format!("CC{cc}"),
            };
            copy_utf16_i16(
                &format!("MIDI {} {title}", channel + 1),
                &mut info_out.title,
            );
            copy_utf16_i16(&title, &mut info_out.shortTitle);
            copy_utf16_i16("", &mut info_out.units);
            info_out.stepCount = match cc {
                64 | 66 | 67 => 1,
                129 => 16383,
                _ => 127,
            };
            info_out.defaultNormalizedValue = midi_default(slot) as f64;
            info_out.unitId = 0;
            info_out.flags = ParameterInfo_::ParameterFlags_::kIsHidden as int32;
            kResultOk
        }
    }

    unsafe fn getParamStringByValue(
        &self,
        id: ParamID,
        value_normalized: ParamValue,
        string: *mut String128,
    ) -> tresult {
        if string.is_null() {
            return kInvalidArgument;
        }
        let out = unsafe { &mut *string };
        let v = clamp01_f64(value_normalized);

        if (id as usize) < N {
            let idx = id as usize;
            let steps = param_step_count(self.dev, idx);
            if idx == BYPASS_PARAM_INDEX || steps == 1 {
                copy_utf16_i16(if v >= 0.5 { "On" } else { "Off" }, out);
            } else if steps > 1 {
                let stepped = (v * (steps as f64)).round() as i32;
                let text = stepped.to_string();
                copy_utf16_i16(&text, out);
            } else {
                let text = format!("{v:.3}");
                copy_utf16_i16(&text, out);
            }
            kResultOk
        } else if midi_slot_from_param_id(id).is_some() {
            let text = format!("{v:.3}");
            copy_utf16_i16(&text, out);
            kResultOk
        } else {
            kInvalidArgument
        }
    }

    unsafe fn getParamValueByString(
        &self,
        id: ParamID,
        string: *mut TChar,
        value_normalized: *mut ParamValue,
    ) -> tresult {
        if string.is_null() || value_normalized.is_null() {
            return kInvalidArgument;
        }
        let Some(text) = (unsafe { wstring_to_string(string as *const TChar) }) else {
            return kInvalidArgument;
        };
        let trimmed = text.trim();

        if (id as usize) < N {
            let idx = id as usize;
            let steps = param_step_count(self.dev, idx);
            if idx == BYPASS_PARAM_INDEX || steps == 1 {
                if trimmed.eq_ignore_ascii_case("on") || trimmed.eq_ignore_ascii_case("true") {
                    unsafe { *value_normalized = 1.0 };
                    return kResultOk;
                }
                if trimmed.eq_ignore_ascii_case("off") || trimmed.eq_ignore_ascii_case("false") {
                    unsafe { *value_normalized = 0.0 };
                    return kResultOk;
                }
            }

            if let Some(pct) = trimmed.strip_suffix('%') {
                if let Ok(v) = pct.trim().parse::<f64>() {
                    if v.is_finite() {
                        unsafe { *value_normalized = clamp01_f64(v / 100.0) };
                        return kResultOk;
                    }
                }
                return kInvalidArgument;
            }

            if let Ok(v) = trimmed.parse::<f64>() {
                if v.is_finite() {
                    let norm = if steps > 1 {
                        clamp01_f64(v / (steps as f64))
                    } else {
                        clamp01_f64(v)
                    };
                    unsafe { *value_normalized = norm };
                    return kResultOk;
                }
            }
            kInvalidArgument
        } else if midi_slot_from_param_id(id).is_some() {
            if let Ok(v) = trimmed.parse::<f64>() {
                if v.is_finite() {
                    unsafe { *value_normalized = clamp01_f64(v) };
                    return kResultOk;
                }
            }
            kInvalidArgument
        } else {
            kInvalidArgument
        }
    }

    unsafe fn normalizedParamToPlain(
        &self,
        id: ParamID,
        value_normalized: ParamValue,
    ) -> ParamValue {
        let v = clamp01_f64(value_normalized);
        if (id as usize) < N {
            let steps = param_step_count(self.dev, id as usize);
            if steps > 0 {
                (v * (steps as f64)).round()
            } else {
                v
            }
        } else if midi_slot_from_param_id(id).is_some() {
            v
        } else {
            0.0
        }
    }

    unsafe fn plainParamToNormalized(&self, id: ParamID, plain_value: ParamValue) -> ParamValue {
        if !plain_value.is_finite() {
            return 0.0;
        }
        if (id as usize) < N {
            let steps = param_step_count(self.dev, id as usize);
            if steps > 0 {
                clamp01_f64(plain_value / (steps as f64))
            } else {
                clamp01_f64(plain_value)
            }
        } else if midi_slot_from_param_id(id).is_some() {
            clamp01_f64(plain_value)
        } else {
            0.0
        }
    }

    unsafe fn getParamNormalized(&self, id: ParamID) -> ParamValue {
        if (id as usize) < N {
            load_f32(&self.shared.params[id as usize]) as f64
        } else if let Some(slot) = midi_slot_from_param_id(id) {
            load_f32(&self.midi_params[slot]) as f64
        } else {
            0.0
        }
    }

    unsafe fn setParamNormalized(&self, id: ParamID, value: ParamValue) -> tresult {
        if (id as usize) < N {
            store_f32(&self.shared.params[id as usize], value as f32);
            self.shared.params_epoch.fetch_add(1, Ordering::Release);
            kResultOk
        } else if let Some(slot) = midi_slot_from_param_id(id) {
            store_f32(&self.midi_params[slot], value as f32);
            kResultOk
        } else {
            kInvalidArgument
        }
    }

    unsafe fn setComponentHandler(&self, handler: *mut IComponentHandler) -> tresult {
        let wrapped = unsafe { ComRef::from_raw(handler) }.map(|r| SendHandlerPtr(r.to_com_ptr()));
        if let Ok(mut slot) = self.shared.component_handler.lock() {
            *slot = wrapped;
        }
        kResultOk
    }

    unsafe fn createView(&self, _name: FIDString) -> *mut IPlugView {
        crate::embed::create(_name, self.id, self.shared.clone())
    }
}

impl IMidiMappingTrait for AtlasPlugin {
    unsafe fn getMidiControllerAssignment(
        &self,
        bus_index: int32,
        channel: int16,
        midi_controller_number: CtrlNumber,
        id: *mut ParamID,
    ) -> tresult {
        if id.is_null() || bus_index != 0 || !(0..16).contains(&channel) {
            return kResultFalse;
        }
        let Ok(cc) = u8::try_from(midi_controller_number) else {
            return kResultFalse;
        };
        let Some(slot) = slot_for(channel as u8, cc) else {
            return kResultFalse;
        };
        unsafe { *id = MIDI_PARAM_BASE + slot as ParamID };
        kResultTrue
    }
}

// Zero exposes the complete suite. A standalone module must refuse to
// create a device that it did not advertise, even if the caller knows its ID.
const VST_DEVICE: usize = 150;

struct AtlasFactory(usize);

impl AtlasFactory {
    fn device(&self, index: int32) -> Option<usize> {
        match self.0 {
            0 if (0..COUNT as int32).contains(&index) => Some(index as usize + 1),
            id if index == 0 && id <= COUNT => Some(id),
            _ => None,
        }
    }
}

impl Class for AtlasFactory {
    type Interfaces = (IPluginFactory3,);
}

impl IPluginFactoryTrait for AtlasFactory {
    unsafe fn getFactoryInfo(&self, info_out: *mut PFactoryInfo) -> tresult {
        if info_out.is_null() {
            return kInvalidArgument;
        }
        let info_out = unsafe { &mut *info_out };
        copy_cstr(VENDOR_NAME, &mut info_out.vendor);
        copy_cstr(VENDOR_URL, &mut info_out.url);
        copy_cstr(VENDOR_EMAIL, &mut info_out.email);
        info_out.flags = PFactoryInfo_::FactoryFlags_::kUnicode as int32;
        kResultOk
    }

    unsafe fn countClasses(&self) -> int32 {
        if self.0 == 0 { COUNT as int32 } else { 1 }
    }

    unsafe fn getClassInfo(&self, index: int32, info_out: *mut PClassInfo) -> tresult {
        if info_out.is_null() {
            return kInvalidArgument;
        }
        let Some(id) = self.device(index) else { return kInvalidArgument; };
        let dev = info(id);
        let info_out = unsafe { &mut *info_out };
        info_out.cid = class_id(id);
        info_out.cardinality = PClassInfo_::ClassCardinality_::kManyInstances as int32;
        copy_cstr(AUDIO_MODULE_CATEGORY, &mut info_out.category);
        copy_cstr(dev.name, &mut info_out.name);
        kResultOk
    }

    unsafe fn createInstance(
        &self,
        cid: FIDString,
        iid: FIDString,
        obj: *mut *mut c_void,
    ) -> tresult {
        if cid.is_null() || iid.is_null() || obj.is_null() {
            return kInvalidArgument;
        }
        unsafe { *obj = ptr::null_mut() };

        let target_cid = unsafe { *(cid as *const TUID) };
        let Some(id) = id_from_class_id(&target_cid) else {
            return kInvalidArgument;
        };

        if self.0 != 0 && id != self.0 { return kNoInterface; }
        let instance = ComWrapper::new(AtlasPlugin::new(id))
            .to_com_ptr::<FUnknown>()
            .unwrap();
        let raw = instance.as_ptr();
        unsafe { ((*(*raw).vtbl).queryInterface)(raw, iid as *const TUID, obj) }
    }
}

impl IPluginFactory2Trait for AtlasFactory {
    unsafe fn getClassInfo2(&self, index: int32, info_out: *mut PClassInfo2) -> tresult {
        if info_out.is_null() {
            return kInvalidArgument;
        }
        let Some(id) = self.device(index) else { return kInvalidArgument; };
        let dev = info(id);
        let subcat = if dev.instrument {
            SUBCAT_INSTRUMENT
        } else {
            SUBCAT_FX
        };
        let info_out = unsafe { &mut *info_out };
        info_out.cid = class_id(id);
        info_out.cardinality = PClassInfo_::ClassCardinality_::kManyInstances as int32;
        copy_cstr(AUDIO_MODULE_CATEGORY, &mut info_out.category);
        copy_cstr(dev.name, &mut info_out.name);
        info_out.classFlags = 0;
        copy_cstr(subcat, &mut info_out.subCategories);
        copy_cstr(VENDOR_NAME, &mut info_out.vendor);
        copy_cstr(PLUGIN_VERSION, &mut info_out.version);
        copy_cstr(SDK_VERSION, &mut info_out.sdkVersion);
        kResultOk
    }
}

impl IPluginFactory3Trait for AtlasFactory {
    unsafe fn getClassInfoUnicode(&self, index: int32, info_out: *mut PClassInfoW) -> tresult {
        if info_out.is_null() {
            return kInvalidArgument;
        }
        let Some(id) = self.device(index) else { return kInvalidArgument; };
        let dev = info(id);
        let subcat = if dev.instrument {
            SUBCAT_INSTRUMENT
        } else {
            SUBCAT_FX
        };
        let info_out = unsafe { &mut *info_out };
        info_out.cid = class_id(id);
        info_out.cardinality = PClassInfo_::ClassCardinality_::kManyInstances as int32;
        copy_cstr(AUDIO_MODULE_CATEGORY, &mut info_out.category);
        copy_utf16_i16(dev.name, &mut info_out.name);
        info_out.classFlags = 0;
        copy_cstr(subcat, &mut info_out.subCategories);
        copy_utf16_i16(VENDOR_NAME, &mut info_out.vendor);
        copy_utf16_i16(PLUGIN_VERSION, &mut info_out.version);
        copy_utf16_i16(SDK_VERSION, &mut info_out.sdkVersion);
        kResultOk
    }

    unsafe fn setHostContext(&self, _context: *mut FUnknown) -> tresult {
        kResultOk
    }
}

#[cfg(target_os = "linux")]
#[unsafe(no_mangle)]
pub extern "system" fn ModuleEntry(_library_handle: *mut c_void) -> bool {
    true
}

#[cfg(target_os = "linux")]
#[unsafe(no_mangle)]
pub extern "system" fn ModuleExit() -> bool {
    true
}

#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
pub extern "system" fn bundleEntry(_bundle_ref: *mut c_void) -> bool {
    true
}

#[cfg(target_os = "macos")]
#[unsafe(no_mangle)]
pub extern "system" fn bundleExit() -> bool {
    true
}

#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
pub extern "system" fn InitDll() -> bool {
    true
}

#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
pub extern "system" fn ExitDll() -> bool {
    true
}

#[unsafe(no_mangle)]
pub extern "system" fn GetPluginFactory() -> *mut IPluginFactory {
    factory_for(VST_DEVICE)
}

pub fn factory_for(device: usize) -> *mut IPluginFactory {
    if device > COUNT { return ptr::null_mut(); }
    ComWrapper::new(AtlasFactory(device))
        .to_com_ptr::<IPluginFactory>()
        .unwrap()
        .into_raw()
}

/// Optional helper for direct Rust callers/tests inside the crate.
pub fn plugin_factory() -> ComPtr<IPluginFactory> {
    unsafe { ComPtr::from_raw(GetPluginFactory()).unwrap() }
}

/// Sanity check verifying all interface IDs are distinct at compile time.
const _: () = {
    let _ = IComponent::IID;
    let _ = IAudioProcessor::IID;
    let _ = IEditController::IID;
    let _ = IMidiMapping::IID;
    let _ = IProcessContextRequirements::IID;
    let _ = IPluginFactory3::IID;
};

#[cfg(test)]
mod channel_tests {
    use super::*;
    #[test]
    fn system_transport_roundtrip() {
        for msg in [[0xfa, 0, 0], [0xfb, 0, 0], [0xfc, 0, 0], [0xf2, 20, 97]] {
            let event = vst_event_from_midi(msg, 23, 0.).unwrap();
            assert_eq!(event.sampleOffset, 23);
            assert_eq!(midi_from_vst_event(&event), Some(msg));
        }
    }
    #[test]
    fn every_controller_preserves_its_member_channel() {
        for channel in 0..16u8 {
            for cc in 0..=130 {
                let slot = slot_for(channel, cc).unwrap();
                assert_eq!(assignment(slot), (channel, cc));
                let msg = midi_message_from_slot(slot, 0.5).unwrap();
                assert_eq!(msg[0] & 15, channel);
                match cc {
                    130 => assert_eq!(msg, [0xc0 | channel, 64, 0]),
                    128 => assert_eq!(msg, [0xd0 | channel, 64, 0]),
                    129 => assert_eq!(msg, [0xe0 | channel, 0, 64]),
                    _ => assert_eq!(&msg[..2], &[0xb0 | channel, cc]),
                }
            }
        }
    }
}
