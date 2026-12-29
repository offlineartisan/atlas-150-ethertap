//! Cross-platform CLAP 1.2.0 plugin entry for Atlas (Linux X11 + macOS Cocoa).
//! Supports single-device builds via `ATLAS_DEVICE_ID=1..=150` or all 150 when unset.
#![allow(non_camel_case_types, non_snake_case, dead_code)]

use crate::{
    COUNT, Engine, N,
    assets::Media,
    editor::{Panel, Shared},
    info,
};
use std::{
    ffi::{CStr, CString, c_char, c_double, c_void},
    ptr,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU32, Ordering::*},
    },
};

const WIDTH: u32 = 752;
const HEIGHT: u32 = 346;
const STRIDE: usize = WIDTH as usize * 4;
const STATE_MAGIC: &[u8; 4] = b"ATLC";
const STATE_VERSION: u32 = 1;

const fn parse_env_id(s: Option<&str>) -> Option<usize> {
    let Some(s) = s else { return None };
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut val = 0usize;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c < b'0' || c > b'9' {
            return None;
        }
        val = val * 10 + (c - b'0') as usize;
        i += 1;
    }
    if val >= 1 && val <= COUNT {
        Some(val)
    } else {
        None
    }
}

const SINGLE_DEVICE: Option<usize> = Some(150);

// ── CLAP 1.2.0 C ABI types ──────────────────────────────────────────────────

#[repr(C)]
#[derive(Copy, Clone)]
pub struct clap_version {
    pub major: u32,
    pub minor: u32,
    pub revision: u32,
}

pub const CLAP_VERSION: clap_version = clap_version {
    major: 1,
    minor: 2,
    revision: 0,
};

#[repr(C)]
pub struct clap_plugin_entry {
    pub clap_version: clap_version,
    pub init: Option<unsafe extern "C" fn(plugin_path: *const c_char) -> bool>,
    pub deinit: Option<unsafe extern "C" fn()>,
    pub get_factory: Option<unsafe extern "C" fn(factory_id: *const c_char) -> *const c_void>,
}
unsafe impl Sync for clap_plugin_entry {}

#[repr(C)]
pub struct clap_plugin_descriptor {
    pub clap_version: clap_version,
    pub id: *const c_char,
    pub name: *const c_char,
    pub vendor: *const c_char,
    pub url: *const c_char,
    pub manual_url: *const c_char,
    pub support_url: *const c_char,
    pub version: *const c_char,
    pub description: *const c_char,
    pub features: *const *const c_char,
}
unsafe impl Sync for clap_plugin_descriptor {}

#[repr(C)]
pub struct clap_host {
    pub clap_version: clap_version,
    pub host_data: *mut c_void,
    pub name: *const c_char,
    pub vendor: *const c_char,
    pub url: *const c_char,
    pub version: *const c_char,
    pub get_extension: Option<
        unsafe extern "C" fn(host: *const clap_host, extension_id: *const c_char) -> *const c_void,
    >,
    pub request_restart: Option<unsafe extern "C" fn(host: *const clap_host)>,
    pub request_process: Option<unsafe extern "C" fn(host: *const clap_host)>,
    pub request_callback: Option<unsafe extern "C" fn(host: *const clap_host)>,
}

#[repr(C)]
pub struct clap_plugin {
    pub desc: *const clap_plugin_descriptor,
    pub plugin_data: *mut c_void,
    pub init: Option<unsafe extern "C" fn(plugin: *const clap_plugin) -> bool>,
    pub destroy: Option<unsafe extern "C" fn(plugin: *const clap_plugin)>,
    pub activate: Option<
        unsafe extern "C" fn(
            plugin: *const clap_plugin,
            sample_rate: c_double,
            min_frames_count: u32,
            max_frames_count: u32,
        ) -> bool,
    >,
    pub deactivate: Option<unsafe extern "C" fn(plugin: *const clap_plugin)>,
    pub start_processing: Option<unsafe extern "C" fn(plugin: *const clap_plugin) -> bool>,
    pub stop_processing: Option<unsafe extern "C" fn(plugin: *const clap_plugin)>,
    pub reset: Option<unsafe extern "C" fn(plugin: *const clap_plugin)>,
    pub process: Option<
        unsafe extern "C" fn(plugin: *const clap_plugin, process: *const clap_process) -> i32,
    >,
    pub get_extension: Option<
        unsafe extern "C" fn(plugin: *const clap_plugin, id: *const c_char) -> *const c_void,
    >,
    pub on_main_thread: Option<unsafe extern "C" fn(plugin: *const clap_plugin)>,
}

#[repr(C)]
pub struct clap_plugin_factory {
    pub get_plugin_count: Option<unsafe extern "C" fn(factory: *const clap_plugin_factory) -> u32>,
    pub get_plugin_descriptor: Option<
        unsafe extern "C" fn(
            factory: *const clap_plugin_factory,
            index: u32,
        ) -> *const clap_plugin_descriptor,
    >,
    pub create_plugin: Option<
        unsafe extern "C" fn(
            factory: *const clap_plugin_factory,
            host: *const clap_host,
            plugin_id: *const c_char,
        ) -> *const clap_plugin,
    >,
}
unsafe impl Sync for clap_plugin_factory {}

// Process & Events
const CLAP_PROCESS_CONTINUE: i32 = 1;
const CLAP_CORE_EVENT_SPACE_ID: u16 = 0;
const CLAP_EVENT_NOTE_ON: u16 = 0;
const CLAP_EVENT_NOTE_OFF: u16 = 1;
const CLAP_EVENT_NOTE_CHOKE: u16 = 2;
const CLAP_EVENT_NOTE_EXPRESSION: u16 = 4;
const CLAP_EVENT_PARAM_VALUE: u16 = 5;
const CLAP_EVENT_MIDI: u16 = 10;

#[repr(C)]
pub struct clap_event_header {
    pub size: u32,
    pub time: u32,
    pub space_id: u16,
    pub type_: u16,
    pub flags: u32,
}

#[repr(C)]
pub struct clap_event_note {
    pub header: clap_event_header,
    pub note_id: i32,
    pub port_index: i16,
    pub channel: i16,
    pub key: i16,
    pub velocity: c_double,
}

#[repr(C)]
pub struct clap_event_note_expression {
    pub header: clap_event_header,
    pub expression_id: i32,
    pub note_id: i32,
    pub port_index: i16,
    pub channel: i16,
    pub key: i16,
    pub value: c_double,
}

#[repr(C)]
pub struct clap_event_param_value {
    pub header: clap_event_header,
    pub param_id: u32,
    pub cookie: *mut c_void,
    pub note_id: i32,
    pub port_index: i16,
    pub channel: i16,
    pub key: i16,
    pub value: c_double,
}

#[repr(C)]
pub struct clap_event_midi {
    pub header: clap_event_header,
    pub port_index: u16,
    pub data: [u8; 3],
}

#[repr(C)]
pub struct clap_input_events {
    pub ctx: *mut c_void,
    pub size: Option<unsafe extern "C" fn(list: *const clap_input_events) -> u32>,
    pub get: Option<
        unsafe extern "C" fn(
            list: *const clap_input_events,
            index: u32,
        ) -> *const clap_event_header,
    >,
}

#[repr(C)]
pub struct clap_output_events {
    pub ctx: *mut c_void,
    pub try_push: Option<
        unsafe extern "C" fn(
            list: *const clap_output_events,
            event: *const clap_event_header,
        ) -> bool,
    >,
}

#[repr(C)]
pub struct clap_event_transport {
    pub header: clap_event_header,
    pub flags: u32,
    pub song_pos_beats: i64,
    pub song_pos_seconds: i64,
    pub tempo: c_double,
    pub tempo_inc: c_double,
    pub loop_start_beats: i64,
    pub loop_end_beats: i64,
    pub loop_start_seconds: i64,
    pub loop_end_seconds: i64,
    pub bar_start: i64,
    pub bar_number: i32,
    pub tsig_num: u16,
    pub tsig_denom: u16,
}

#[repr(C)]
pub struct clap_audio_buffer {
    pub data32: *mut *mut f32,
    pub data64: *mut *mut f64,
    pub channel_count: u32,
    pub latency: u32,
    pub constant_mask: u64,
}

#[repr(C)]
pub struct clap_process {
    pub steady_time: i64,
    pub frames_count: u32,
    pub transport: *const clap_event_transport,
    pub audio_inputs: *const clap_audio_buffer,
    pub audio_outputs: *mut clap_audio_buffer,
    pub audio_inputs_count: u32,
    pub audio_outputs_count: u32,
    pub in_events: *const clap_input_events,
    pub out_events: *const clap_output_events,
}

// Extensions
const CLAP_PORT_IS_MAIN: u32 = 1 << 0;
const CLAP_NOTE_DIALECT_CLAP: u32 = 1 << 0;
const CLAP_NOTE_DIALECT_MIDI: u32 = 1 << 1;
const CLAP_PARAM_IS_STEPPED: u32 = 1 << 0;
const CLAP_PARAM_IS_AUTOMATABLE: u32 = 1 << 5;

#[repr(C)]
pub struct clap_audio_port_info {
    pub id: u32,
    pub name: [c_char; 256],
    pub flags: u32,
    pub channel_count: u32,
    pub port_type: *const c_char,
    pub in_place_pair: u32,
}

#[repr(C)]
pub struct clap_plugin_audio_ports {
    pub count: Option<unsafe extern "C" fn(plugin: *const clap_plugin, is_input: bool) -> u32>,
    pub get: Option<
        unsafe extern "C" fn(
            plugin: *const clap_plugin,
            index: u32,
            is_input: bool,
            info: *mut clap_audio_port_info,
        ) -> bool,
    >,
}
unsafe impl Sync for clap_plugin_audio_ports {}

#[repr(C)]
pub struct clap_note_port_info {
    pub id: u32,
    pub supported_dialects: u32,
    pub preferred_dialect: u32,
    pub name: [c_char; 256],
}

#[repr(C)]
pub struct clap_plugin_note_ports {
    pub count: Option<unsafe extern "C" fn(plugin: *const clap_plugin, is_input: bool) -> u32>,
    pub get: Option<
        unsafe extern "C" fn(
            plugin: *const clap_plugin,
            index: u32,
            is_input: bool,
            info: *mut clap_note_port_info,
        ) -> bool,
    >,
}
unsafe impl Sync for clap_plugin_note_ports {}

#[repr(C)]
pub struct clap_param_info {
    pub id: u32,
    pub flags: u32,
    pub cookie: *mut c_void,
    pub name: [c_char; 256],
    pub module: [c_char; 1024],
    pub min_value: c_double,
    pub max_value: c_double,
    pub default_value: c_double,
}

#[repr(C)]
pub struct clap_plugin_params {
    pub count: Option<unsafe extern "C" fn(plugin: *const clap_plugin) -> u32>,
    pub get_info: Option<
        unsafe extern "C" fn(
            plugin: *const clap_plugin,
            param_index: u32,
            param_info: *mut clap_param_info,
        ) -> bool,
    >,
    pub get_value: Option<
        unsafe extern "C" fn(
            plugin: *const clap_plugin,
            param_id: u32,
            out_value: *mut c_double,
        ) -> bool,
    >,
    pub value_to_text: Option<
        unsafe extern "C" fn(
            plugin: *const clap_plugin,
            param_id: u32,
            value: c_double,
            out_buffer: *mut c_char,
            out_buffer_capacity: u32,
        ) -> bool,
    >,
    pub text_to_value: Option<
        unsafe extern "C" fn(
            plugin: *const clap_plugin,
            param_id: u32,
            param_value_text: *const c_char,
            out_value: *mut c_double,
        ) -> bool,
    >,
    pub flush: Option<
        unsafe extern "C" fn(
            plugin: *const clap_plugin,
            in_events: *const clap_input_events,
            out_events: *const clap_output_events,
        ),
    >,
}
unsafe impl Sync for clap_plugin_params {}

#[repr(C)]
pub struct clap_istream {
    pub ctx: *mut c_void,
    pub read: Option<
        unsafe extern "C" fn(stream: *const clap_istream, buffer: *mut c_void, size: u64) -> i64,
    >,
}

#[repr(C)]
pub struct clap_ostream {
    pub ctx: *mut c_void,
    pub write: Option<
        unsafe extern "C" fn(stream: *const clap_ostream, buffer: *const c_void, size: u64) -> i64,
    >,
}

#[repr(C)]
pub struct clap_plugin_state {
    pub save: Option<
        unsafe extern "C" fn(plugin: *const clap_plugin, stream: *const clap_ostream) -> bool,
    >,
    pub load: Option<
        unsafe extern "C" fn(plugin: *const clap_plugin, stream: *const clap_istream) -> bool,
    >,
}
unsafe impl Sync for clap_plugin_state {}

#[repr(C)]
pub struct clap_plugin_latency {
    pub get: Option<unsafe extern "C" fn(plugin: *const clap_plugin) -> u32>,
}
unsafe impl Sync for clap_plugin_latency {}

#[repr(C)]
pub union clap_window_handle {
    pub cocoa: *mut c_void,
    pub x11: u64,
    pub win32: *mut c_void,
    pub ptr: *mut c_void,
}

#[repr(C)]
pub struct clap_window {
    pub api: *const c_char,
    pub handle: clap_window_handle,
}

#[repr(C)]
pub struct clap_gui_resize_hints {
    pub can_resize_horizontally: bool,
    pub can_resize_vertically: bool,
    pub preserve_aspect_ratio: bool,
    pub aspect_ratio_width: u32,
    pub aspect_ratio_height: u32,
}

#[repr(C)]
pub struct clap_plugin_gui {
    pub is_api_supported: Option<
        unsafe extern "C" fn(
            plugin: *const clap_plugin,
            api: *const c_char,
            is_floating: bool,
        ) -> bool,
    >,
    pub get_preferred_api: Option<
        unsafe extern "C" fn(
            plugin: *const clap_plugin,
            api: *mut *const c_char,
            is_floating: *mut bool,
        ) -> bool,
    >,
    pub create: Option<
        unsafe extern "C" fn(
            plugin: *const clap_plugin,
            api: *const c_char,
            is_floating: bool,
        ) -> bool,
    >,
    pub destroy: Option<unsafe extern "C" fn(plugin: *const clap_plugin)>,
    pub set_scale:
        Option<unsafe extern "C" fn(plugin: *const clap_plugin, scale: c_double) -> bool>,
    pub get_size: Option<
        unsafe extern "C" fn(plugin: *const clap_plugin, width: *mut u32, height: *mut u32) -> bool,
    >,
    pub can_resize: Option<unsafe extern "C" fn(plugin: *const clap_plugin) -> bool>,
    pub get_resize_hints: Option<
        unsafe extern "C" fn(plugin: *const clap_plugin, hints: *mut clap_gui_resize_hints) -> bool,
    >,
    pub adjust_size: Option<
        unsafe extern "C" fn(plugin: *const clap_plugin, width: *mut u32, height: *mut u32) -> bool,
    >,
    pub set_size:
        Option<unsafe extern "C" fn(plugin: *const clap_plugin, width: u32, height: u32) -> bool>,
    pub set_parent: Option<
        unsafe extern "C" fn(plugin: *const clap_plugin, window: *const clap_window) -> bool,
    >,
    pub set_transient: Option<
        unsafe extern "C" fn(plugin: *const clap_plugin, window: *const clap_window) -> bool,
    >,
    pub suggest_title:
        Option<unsafe extern "C" fn(plugin: *const clap_plugin, title: *const c_char)>,
    pub show: Option<unsafe extern "C" fn(plugin: *const clap_plugin) -> bool>,
    pub hide: Option<unsafe extern "C" fn(plugin: *const clap_plugin) -> bool>,
}
unsafe impl Sync for clap_plugin_gui {}

#[repr(C)]
pub struct clap_plugin_timer_support {
    pub on_timer: Option<unsafe extern "C" fn(plugin: *const clap_plugin, timer_id: u32)>,
}
unsafe impl Sync for clap_plugin_timer_support {}

#[repr(C)]
pub struct clap_host_timer_support {
    pub register_timer: Option<
        unsafe extern "C" fn(host: *const clap_host, period_ms: u32, timer_id: *mut u32) -> bool,
    >,
    pub unregister_timer:
        Option<unsafe extern "C" fn(host: *const clap_host, timer_id: u32) -> bool>,
}

// ── Descriptors ─────────────────────────────────────────────────────────────

struct DescriptorStore {
    _strings: Vec<CString>,
    _features: Vec<Vec<*const c_char>>,
    descs: Vec<clap_plugin_descriptor>,
    ids: Vec<usize>,
}
unsafe impl Sync for DescriptorStore {}
unsafe impl Send for DescriptorStore {}

fn slug_for(name: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    out.trim_end_matches('-').to_string()
}

fn descriptors() -> &'static DescriptorStore {
    static STORE: OnceLock<DescriptorStore> = OnceLock::new();
    STORE.get_or_init(|| {
        let ids: Vec<usize> = match SINGLE_DEVICE {
            Some(id) => vec![id],
            None => (1..=COUNT).collect(),
        };
        let mut strings = Vec::with_capacity(ids.len() * 6 + 10);
        let push = |strings: &mut Vec<CString>, s: &str| -> *const c_char {
            strings.push(CString::new(s).unwrap());
            strings.last().unwrap().as_ptr()
        };
        let vendor = push(&mut strings, "Offline Artisan / GEDK");
        let version = push(&mut strings, env!("CARGO_PKG_VERSION"));
        let gedk_url = push(&mut strings, "https://github.com/offlineartisan/gedk");
        let f_inst = push(&mut strings, "instrument");
        let f_synth = push(&mut strings, "synthesizer");
        let f_fx = push(&mut strings, "audio-effect");
        let f_note = push(&mut strings, "note-effect");
        let f_stereo = push(&mut strings, "stereo");

        let mut features = Vec::with_capacity(ids.len());
        let mut descs = Vec::with_capacity(ids.len());
        for &id in &ids {
            let spec = info(id);
            let slug = format!("atlas-{id:03}-{}", slug_for(spec.name));
            let cid = push(&mut strings, &format!("com.offlineartisan.{slug}"));
            let name = push(&mut strings, spec.name);
            const PACKAGES: [&str; 150] = include!("packages.rs");
            let url = push(
                &mut strings,
                &format!("https://github.com/offlineartisan/{}", PACKAGES[id - 1]),
            );
            let desc = push(
                &mut strings,
                &format!("{} — GEDK real-time stereo CLAP plugin", spec.name),
            );
            let feat = if spec.instrument {
                vec![f_inst, f_synth, f_stereo, ptr::null()]
            } else if spec.musical_out {
                vec![f_fx, f_note, f_stereo, ptr::null()]
            } else {
                vec![f_fx, f_stereo, ptr::null()]
            };
            let feat_ptr = feat.as_ptr();
            features.push(feat);
            descs.push(clap_plugin_descriptor {
                clap_version: CLAP_VERSION,
                id: cid,
                name,
                vendor,
                url,
                manual_url: gedk_url,
                support_url: url,
                version,
                description: desc,
                features: feat_ptr,
            });
        }
        DescriptorStore {
            _strings: strings,
            _features: features,
            descs,
            ids,
        }
    })
}

// ── Plugin Instance ─────────────────────────────────────────────────────────

struct Instance {
    id: usize,
    host: *const clap_host,
    shared: Arc<Shared>,
    engine: Engine,
    params_epoch: u64,
    rate: f32,
    gui: Option<GuiSurface>,
    timer_id: Option<u32>,
}

impl Instance {
    fn sync_params(&mut self, bpm: f32, playing: bool) {
        let ep = self.shared.params_epoch.load(Acquire);
        if ep != self.params_epoch {
            self.params_epoch = ep;
            let vals: [f32; N] =
                std::array::from_fn(|i| f32::from_bits(self.shared.params[i].load(Acquire)));
            self.engine.update(&vals, bpm, playing);
        }
    }

    fn apply_param(&mut self, param_id: u32, value: f64) {
        let i = param_id as usize;
        if i < N && value.is_finite() {
            let v = (value as f32).clamp(0.0, 1.0);
            self.shared.params[i].store(v.to_bits(), Release);
            self.shared.params_epoch.fetch_add(1, Release);
        }
    }

    fn handle_event(&mut self, ev: *const clap_event_header) {
        if ev.is_null() {
            return;
        }
        let hdr = unsafe { &*ev };
        if hdr.space_id != CLAP_CORE_EVENT_SPACE_ID {
            return;
        }
        match hdr.type_ {
            CLAP_EVENT_NOTE_ON => {
                let n = unsafe { &*(ev as *const clap_event_note) };
                let ch = (n.channel.clamp(0, 15)) as u8;
                let key = (n.key.clamp(0, 127)) as u8;
                let vel = ((n.velocity.clamp(0.0, 1.0) * 127.0).round() as u8).max(1);
                self.engine.midi([0x90 | ch, key, vel]);
            }
            CLAP_EVENT_NOTE_OFF | CLAP_EVENT_NOTE_CHOKE => {
                let n = unsafe { &*(ev as *const clap_event_note) };
                let ch = (n.channel.clamp(0, 15)) as u8;
                let key = (n.key.clamp(0, 127)) as u8;
                self.engine.midi([0x80 | ch, key, 0]);
            }
            CLAP_EVENT_MIDI => {
                let m = unsafe { &*(ev as *const clap_event_midi) };
                self.engine.midi(m.data);
            }
            CLAP_EVENT_PARAM_VALUE => {
                let p = unsafe { &*(ev as *const clap_event_param_value) };
                self.apply_param(p.param_id, p.value);
            }
            CLAP_EVENT_NOTE_EXPRESSION => {
                let e = unsafe { &*(ev as *const clap_event_note_expression) };
                let ch = (e.channel.clamp(0, 15)) as u8;
                match e.expression_id {
                    // Pressure -> channel pressure
                    3 => {
                        let v = (e.value.clamp(0.0, 1.0) * 127.0).round() as u8;
                        self.engine.midi([0xD0 | ch, v, 0]);
                    }
                    // Brightness -> CC 74
                    4 => {
                        let v = (e.value.clamp(0.0, 1.0) * 127.0).round() as u8;
                        self.engine.midi([0xB0 | ch, 74, v]);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn emit_dirty_params(&self, out_events: *const clap_output_events) {
        if out_events.is_null() {
            return;
        }
        let mask = self.shared.clap_dirty.swap(0, AcqRel);
        if mask == 0 {
            return;
        }
        let Some(try_push) = (unsafe { (*out_events).try_push }) else {
            return;
        };
        for i in 0..N {
            if (mask & (1u32 << i)) != 0 {
                let v = f32::from_bits(self.shared.params[i].load(Acquire)) as f64;
                let ev = clap_event_param_value {
                    header: clap_event_header {
                        size: std::mem::size_of::<clap_event_param_value>() as u32,
                        time: 0,
                        space_id: CLAP_CORE_EVENT_SPACE_ID,
                        type_: CLAP_EVENT_PARAM_VALUE,
                        flags: 0,
                    },
                    param_id: i as u32,
                    cookie: ptr::null_mut(),
                    note_id: -1,
                    port_index: -1,
                    channel: -1,
                    key: -1,
                    value: v,
                };
                unsafe {
                    try_push(out_events, &ev.header);
                }
            }
        }
    }
}

unsafe fn inst_mut<'a>(plugin: *const clap_plugin) -> Option<&'a mut Instance> {
    if plugin.is_null() {
        return None;
    }
    let ptr = unsafe { (*plugin).plugin_data as *mut Instance };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { &mut *ptr })
    }
}

unsafe fn inst_ref<'a>(plugin: *const clap_plugin) -> Option<&'a Instance> {
    if plugin.is_null() {
        return None;
    }
    let ptr = unsafe { (*plugin).plugin_data as *const Instance };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { &*ptr })
    }
}

// ── Plugin Callbacks ────────────────────────────────────────────────────────

unsafe extern "C" fn plugin_init(_plugin: *const clap_plugin) -> bool {
    true
}

unsafe extern "C" fn plugin_destroy(plugin: *const clap_plugin) {
    if plugin.is_null() {
        return;
    }
    let raw = unsafe { (*plugin).plugin_data as *mut Instance };
    if !raw.is_null() {
        unsafe {
            drop(Box::from_raw(raw));
        }
    }
    unsafe {
        drop(Box::from_raw(plugin as *mut clap_plugin));
    }
}

unsafe extern "C" fn plugin_activate(
    plugin: *const clap_plugin,
    sample_rate: c_double,
    _min_frames: u32,
    _max_frames: u32,
) -> bool {
    let Some(inst) = (unsafe { inst_mut(plugin) }) else {
        return false;
    };
    inst.rate = (sample_rate as f32).clamp(8_000.0, 384_000.0);
    inst.engine = inst.shared.at_rate(inst.rate);
    inst.params_epoch = 0;
    inst.sync_params(120.0, true);
    true
}

unsafe extern "C" fn plugin_deactivate(_plugin: *const clap_plugin) {}
unsafe extern "C" fn plugin_start_processing(_plugin: *const clap_plugin) -> bool {
    true
}
unsafe extern "C" fn plugin_stop_processing(_plugin: *const clap_plugin) {}

unsafe extern "C" fn plugin_reset(plugin: *const clap_plugin) {
    if let Some(inst) = unsafe { inst_mut(plugin) } {
        inst.engine.reset();
    }
}

unsafe extern "C" fn plugin_process(
    plugin: *const clap_plugin,
    process: *const clap_process,
) -> i32 {
    let (Some(inst), false) = (unsafe { inst_mut(plugin) }, process.is_null()) else {
        return CLAP_PROCESS_CONTINUE;
    };
    let proc = unsafe { &*process };
    let frames = proc.frames_count as usize;
    let bpm = if !proc.transport.is_null() {
        let t = unsafe { (*proc.transport).tempo };
        if t.is_finite() && t > 0.0 {
            t as f32
        } else {
            120.0
        }
    } else {
        120.0
    };

    inst.shared.process_changes(&mut inst.engine);
    inst.emit_dirty_params(proc.out_events);

    let in_count = if !proc.in_events.is_null() {
        unsafe { (*proc.in_events).size.map_or(0, |f| f(proc.in_events)) }
    } else {
        0
    };
    let mut ev_idx = 0u32;

    let (in_l, in_r) = if proc.audio_inputs_count > 0 && !proc.audio_inputs.is_null() {
        let buf = unsafe { &*proc.audio_inputs };
        if !buf.data32.is_null() && buf.channel_count >= 2 {
            unsafe { (*buf.data32, *buf.data32.add(1)) }
        } else if !buf.data32.is_null() && buf.channel_count == 1 {
            unsafe { (*buf.data32, *buf.data32) }
        } else {
            (ptr::null_mut(), ptr::null_mut())
        }
    } else {
        (ptr::null_mut(), ptr::null_mut())
    };

    let (out_l, out_r) = if proc.audio_outputs_count > 0 && !proc.audio_outputs.is_null() {
        let buf = unsafe { &mut *proc.audio_outputs };
        if !buf.data32.is_null() && buf.channel_count >= 2 {
            unsafe { (*buf.data32, *buf.data32.add(1)) }
        } else if !buf.data32.is_null() && buf.channel_count == 1 {
            unsafe { (*buf.data32, ptr::null_mut()) }
        } else {
            (ptr::null_mut(), ptr::null_mut())
        }
    } else {
        (ptr::null_mut(), ptr::null_mut())
    };

    let try_push = if !proc.out_events.is_null() {
        unsafe { (*proc.out_events).try_push }
    } else {
        None
    };

    inst.sync_params(bpm, true);

    for i in 0..frames {
        while ev_idx < in_count {
            let ev = unsafe {
                (*proc.in_events)
                    .get
                    .map_or(ptr::null(), |f| f(proc.in_events, ev_idx))
            };
            if ev.is_null() || unsafe { (*ev).time as usize } > i {
                break;
            }
            inst.handle_event(ev);
            ev_idx += 1;
        }
        inst.sync_params(bpm, true);

        let x = if !in_l.is_null() && !in_r.is_null() {
            unsafe { [*in_l.add(i), *in_r.add(i)] }
        } else {
            [0.0, 0.0]
        };
        let y = inst.engine.tick(x);
        if (i & 3) == 0 {
            inst.shared.capture(y);
        }
        if !out_l.is_null() {
            unsafe {
                *out_l.add(i) = y[0];
            }
        }
        if !out_r.is_null() {
            unsafe {
                *out_r.add(i) = y[1];
            }
        }
        while let Some(data) = inst.engine.pop_midi() {
            if let Some(push) = try_push {
                let ev = clap_event_midi {
                    header: clap_event_header {
                        size: std::mem::size_of::<clap_event_midi>() as u32,
                        time: i as u32,
                        space_id: CLAP_CORE_EVENT_SPACE_ID,
                        type_: CLAP_EVENT_MIDI,
                        flags: 0,
                    },
                    port_index: 0,
                    data,
                };
                unsafe {
                    push(proc.out_events, &ev.header);
                }
            }
        }
    }
    inst.shared
        .spectrum
        .publish(inst.engine.rack.live.spectrum());
    CLAP_PROCESS_CONTINUE
}

unsafe extern "C" fn plugin_on_main_thread(_plugin: *const clap_plugin) {}

unsafe extern "C" fn plugin_get_extension(
    _plugin: *const clap_plugin,
    id: *const c_char,
) -> *const c_void {
    if id.is_null() {
        return ptr::null();
    }
    let Ok(name) = unsafe { CStr::from_ptr(id) }.to_str() else {
        return ptr::null();
    };
    match name {
        "clap.audio-ports" => &AUDIO_PORTS as *const _ as *const c_void,
        "clap.note-ports" => &NOTE_PORTS as *const _ as *const c_void,
        "clap.params" => &PARAMS as *const _ as *const c_void,
        "clap.state" => &STATE as *const _ as *const c_void,
        "clap.latency" => &LATENCY as *const _ as *const c_void,
        "clap.gui" => &GUI as *const _ as *const c_void,
        "clap.timer-support" => &TIMER_SUPPORT as *const _ as *const c_void,
        _ => ptr::null(),
    }
}

// ── Audio Ports ─────────────────────────────────────────────────────────────

fn write_cstr(dst: &mut [c_char], s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(dst.len().saturating_sub(1));
    for (d, &b) in dst.iter_mut().take(len).zip(bytes.iter()) {
        *d = b as c_char;
    }
    dst[len] = 0;
}

unsafe extern "C" fn audio_ports_count(plugin: *const clap_plugin, is_input: bool) -> u32 {
    let Some(inst) = (unsafe { inst_ref(plugin) }) else {
        return 0;
    };
    if is_input && info(inst.id).instrument {
        0
    } else {
        1
    }
}

unsafe extern "C" fn audio_ports_get(
    plugin: *const clap_plugin,
    index: u32,
    is_input: bool,
    port_info: *mut clap_audio_port_info,
) -> bool {
    let Some(inst) = (unsafe { inst_ref(plugin) }) else {
        return false;
    };
    if index != 0 || port_info.is_null() || (is_input && info(inst.id).instrument) {
        return false;
    }
    let out = unsafe { &mut *port_info };
    out.id = if is_input { 0 } else { 1 };
    write_cstr(
        &mut out.name,
        if is_input { "Audio In" } else { "Audio Out" },
    );
    out.flags = CLAP_PORT_IS_MAIN;
    out.channel_count = 2;
    out.port_type = c"stereo".as_ptr();
    out.in_place_pair = u32::MAX;
    true
}

static AUDIO_PORTS: clap_plugin_audio_ports = clap_plugin_audio_ports {
    count: Some(audio_ports_count),
    get: Some(audio_ports_get),
};

// ── Note Ports ──────────────────────────────────────────────────────────────

unsafe extern "C" fn note_ports_count(plugin: *const clap_plugin, is_input: bool) -> u32 {
    let Some(inst) = (unsafe { inst_ref(plugin) }) else {
        return 0;
    };
    if is_input {
        1
    } else if info(inst.id).musical_out {
        1
    } else {
        0
    }
}

unsafe extern "C" fn note_ports_get(
    plugin: *const clap_plugin,
    index: u32,
    is_input: bool,
    port_info: *mut clap_note_port_info,
) -> bool {
    let Some(inst) = (unsafe { inst_ref(plugin) }) else {
        return false;
    };
    if index != 0 || port_info.is_null() || (!is_input && !info(inst.id).musical_out) {
        return false;
    }
    let out = unsafe { &mut *port_info };
    out.id = if is_input { 0 } else { 1 };
    out.supported_dialects = CLAP_NOTE_DIALECT_CLAP | CLAP_NOTE_DIALECT_MIDI;
    out.preferred_dialect = CLAP_NOTE_DIALECT_MIDI;
    write_cstr(&mut out.name, if is_input { "MIDI In" } else { "MIDI Out" });
    true
}

static NOTE_PORTS: clap_plugin_note_ports = clap_plugin_note_ports {
    count: Some(note_ports_count),
    get: Some(note_ports_get),
};

// ── Params ──────────────────────────────────────────────────────────────────

unsafe extern "C" fn params_count(_plugin: *const clap_plugin) -> u32 {
    N as u32
}

unsafe extern "C" fn params_get_info(
    plugin: *const clap_plugin,
    param_index: u32,
    param_info: *mut clap_param_info,
) -> bool {
    let Some(inst) = (unsafe { inst_ref(plugin) }) else {
        return false;
    };
    let i = param_index as usize;
    if i >= N || param_info.is_null() {
        return false;
    }
    let spec = info(inst.id);
    let out = unsafe { &mut *param_info };
    out.id = param_index;
    out.flags = CLAP_PARAM_IS_AUTOMATABLE
        | if i == 5 { 1 << 4 } else { 0 }
        | if spec.steps[i] == 1 {
            // CLAP steps are integers, our port values span 0..1.
            CLAP_PARAM_IS_STEPPED
        } else {
            0
        };
    out.cookie = ptr::null_mut();
    write_cstr(&mut out.name, spec.labels[i]);
    write_cstr(&mut out.module, "");
    out.min_value = 0.0;
    out.max_value = 1.0;
    out.default_value = spec.defaults[i] as f64;
    true
}

unsafe extern "C" fn params_get_value(
    plugin: *const clap_plugin,
    param_id: u32,
    out_value: *mut c_double,
) -> bool {
    let Some(inst) = (unsafe { inst_ref(plugin) }) else {
        return false;
    };
    let i = param_id as usize;
    if i >= N || out_value.is_null() {
        return false;
    }
    unsafe {
        *out_value = f32::from_bits(inst.shared.params[i].load(Acquire)) as f64;
    }
    true
}

unsafe extern "C" fn params_value_to_text(
    _plugin: *const clap_plugin,
    _param_id: u32,
    value: c_double,
    out_buffer: *mut c_char,
    cap: u32,
) -> bool {
    if out_buffer.is_null() || cap == 0 {
        return false;
    }
    let s = format!("{:.1}%", value.clamp(0.0, 1.0) * 100.0);
    let slice = unsafe { std::slice::from_raw_parts_mut(out_buffer, cap as usize) };
    write_cstr(slice, &s);
    true
}

unsafe extern "C" fn params_text_to_value(
    _plugin: *const clap_plugin,
    _param_id: u32,
    text: *const c_char,
    out_value: *mut c_double,
) -> bool {
    if text.is_null() || out_value.is_null() {
        return false;
    }
    let Ok(s) = unsafe { CStr::from_ptr(text) }.to_str() else {
        return false;
    };
    let trimmed = s.trim();
    let parsed = if let Some(pct) = trimmed.strip_suffix('%') {
        pct.trim().parse::<f64>().ok().map(|v| v / 100.0)
    } else {
        trimmed.parse::<f64>().ok()
    };
    if let Some(v) = parsed {
        unsafe {
            *out_value = v.clamp(0.0, 1.0);
        }
        true
    } else {
        false
    }
}

unsafe extern "C" fn params_flush(
    plugin: *const clap_plugin,
    in_events: *const clap_input_events,
    out_events: *const clap_output_events,
) {
    let Some(inst) = (unsafe { inst_mut(plugin) }) else {
        return;
    };
    if !in_events.is_null() {
        let count = unsafe { (*in_events).size.map_or(0, |f| f(in_events)) };
        for idx in 0..count {
            let ev = unsafe { (*in_events).get.map_or(ptr::null(), |f| f(in_events, idx)) };
            inst.handle_event(ev);
        }
    }
    inst.sync_params(120.0, true);
    inst.emit_dirty_params(out_events);
}

static PARAMS: clap_plugin_params = clap_plugin_params {
    count: Some(params_count),
    get_info: Some(params_get_info),
    get_value: Some(params_get_value),
    value_to_text: Some(params_value_to_text),
    text_to_value: Some(params_text_to_value),
    flush: Some(params_flush),
};

// ── State ───────────────────────────────────────────────────────────────────

unsafe extern "C" fn state_save(plugin: *const clap_plugin, stream: *const clap_ostream) -> bool {
    let (Some(inst), false) = (unsafe { inst_ref(plugin) }, stream.is_null()) else {
        return false;
    };
    let Some(write_fn) = (unsafe { (*stream).write }) else {
        return false;
    };
    let Ok((media_bytes, hist_bytes)) = inst.shared.payload() else {
        return false;
    };
    let mut buf = Vec::with_capacity(16 + N * 4 + media_bytes.len() + hist_bytes.len());
    buf.extend_from_slice(STATE_MAGIC);
    buf.extend_from_slice(&STATE_VERSION.to_le_bytes());
    for i in 0..N {
        buf.extend_from_slice(&inst.shared.params[i].load(Acquire).to_le_bytes());
    }
    buf.extend_from_slice(&(media_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&media_bytes);
    buf.extend_from_slice(&(hist_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&hist_bytes);

    let mut written = 0usize;
    while written < buf.len() {
        let n = unsafe {
            write_fn(
                stream,
                buf.as_ptr().add(written) as *const c_void,
                (buf.len() - written) as u64,
            )
        };
        if n <= 0 {
            return false;
        }
        written += n as usize;
    }
    true
}

unsafe extern "C" fn state_load(plugin: *const clap_plugin, stream: *const clap_istream) -> bool {
    let (Some(inst), false) = (unsafe { inst_mut(plugin) }, stream.is_null()) else {
        return false;
    };
    let Some(read_fn) = (unsafe { (*stream).read }) else {
        return false;
    };
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = unsafe {
            read_fn(
                stream,
                chunk.as_mut_ptr() as *mut c_void,
                chunk.len() as u64,
            )
        };
        if n < 0 {
            return false;
        }
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n as usize]);
        if buf.len() > 64 * 1024 * 1024 {
            return false;
        }
    }
    let header_len = 8 + N * 4 + 8;
    if buf.len() < header_len || &buf[..4] != STATE_MAGIC {
        return false;
    }
    let ver = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    if ver != STATE_VERSION {
        return false;
    }
    let mut off = 8;
    let mut vals = [0f32; N];
    for v in &mut vals {
        let f = f32::from_bits(u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()));
        if !f.is_finite() {
            return false;
        }
        *v = f.clamp(0.0, 1.0);
        off += 4;
    }
    let media_len = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
    off += 4;
    if off + media_len + 4 > buf.len() {
        return false;
    }
    let media_bytes = &buf[off..off + media_len];
    off += media_len;
    let hist_len = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
    off += 4;
    if off + hist_len != buf.len() {
        return false;
    }
    let hist_bytes = &buf[off..off + hist_len];

    let media = if media_bytes.is_empty() {
        None
    } else {
        match Media::decode(inst.id, media_bytes) {
            Ok(m) => Some(m),
            Err(_) => return false,
        }
    };
    let hist = if hist_bytes.is_empty() {
        vec![]
    } else {
        match crate::history::decode(hist_bytes) {
            Some(h) => h,
            None => return false,
        }
    };
    if inst.shared.load_patch(media, true, hist).is_err() {
        return false;
    }
    for (i, &v) in vals.iter().enumerate() {
        inst.shared.params[i].store(v.to_bits(), Release);
    }
    inst.shared.params_epoch.fetch_add(1, Release);
    inst.sync_params(120.0, true);
    true
}

static STATE: clap_plugin_state = clap_plugin_state {
    save: Some(state_save),
    load: Some(state_load),
};

// ── Latency ─────────────────────────────────────────────────────────────────

unsafe extern "C" fn latency_get(plugin: *const clap_plugin) -> u32 {
    unsafe { inst_ref(plugin) }.map_or(0, |i| i.shared.latency())
}

static LATENCY: clap_plugin_latency = clap_plugin_latency {
    get: Some(latency_get),
};

// ── Platform GUI Surface (Linux X11 / macOS Cocoa) ──────────────────────────

#[cfg(target_os = "linux")]
struct GuiSurface {
    conn: x11rb::rust_connection::RustConnection,
    window: u32,
    gc: u32,
    depth: u8,
    rows: usize,
    panel: Panel,
}

#[cfg(target_os = "linux")]
impl GuiSurface {
    fn create(
        parent: u64,
        id: usize,
        shared: Arc<Shared>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        use x11rb::connection::Connection;
        use x11rb::protocol::xproto::*;
        use x11rb::wrapper::ConnectionExt as _;

        let parent = parent as Window;
        let (conn, _) = x11rb::connect(None)?;
        let visual = conn.get_window_attributes(parent)?.reply()?.visual;
        let setup = conn.setup();
        let depth = setup
            .roots
            .iter()
            .flat_map(|s| &s.allowed_depths)
            .find(|d| {
                d.visuals.iter().any(|v| {
                    v.visual_id == visual
                        && v.class == VisualClass::TRUE_COLOR
                        && (v.red_mask, v.green_mask, v.blue_mask) == (0xff0000, 0xff00, 0xff)
                })
            })
            .ok_or("unsupported X11 visual")?
            .depth;
        let rows = (usize::from(setup.maximum_request_length) * 4).saturating_sub(24) / STRIDE;
        if rows == 0 {
            return Err("X11 request too small".into());
        }
        let window = conn.generate_id()?;
        let gc = conn.generate_id()?;
        let mask = EventMask::EXPOSURE
            | EventMask::POINTER_MOTION
            | EventMask::BUTTON_PRESS
            | EventMask::BUTTON_RELEASE;
        conn.create_window(
            depth,
            window,
            parent,
            0,
            0,
            WIDTH as u16,
            HEIGHT as u16,
            0,
            WindowClass::INPUT_OUTPUT,
            visual,
            &CreateWindowAux::new().event_mask(mask),
        )?
        .check()?;
        conn.create_gc(gc, window, &CreateGCAux::new())?.check()?;
        let info_atom = conn.intern_atom(false, b"_XEMBED_INFO")?.reply()?.atom;
        conn.change_property32(PropMode::REPLACE, window, info_atom, info_atom, &[0, 1])?
            .check()?;
        let panel = Panel::new(id, shared)?;
        Ok(Self {
            conn,
            window,
            gc,
            depth,
            rows,
            panel,
        })
    }

    fn show(&mut self) -> bool {
        use x11rb::protocol::xproto::ConnectionExt as _;
        let _ = self.conn.map_window(self.window);
        self.draw(true)
    }

    fn hide(&mut self) {
        use x11rb::connection::Connection;
        use x11rb::protocol::xproto::ConnectionExt as _;
        let _ = self.conn.unmap_window(self.window);
        let _ = self.conn.flush();
    }

    fn draw(&mut self, force: bool) -> bool {
        use x11rb::connection::Connection;
        use x11rb::protocol::xproto::{ConnectionExt as _, ImageFormat};
        let Some(bytes) = self.panel.frame(force) else {
            return true;
        };
        if bytes.len() != STRIDE * HEIGHT as usize {
            return false;
        }
        for (i, band) in bytes.chunks(self.rows * STRIDE).enumerate() {
            let h = (band.len() / STRIDE) as u16;
            let y = (i * self.rows) as i16;
            let _ = self.conn.put_image(
                ImageFormat::Z_PIXMAP,
                self.window,
                self.gc,
                WIDTH as u16,
                h,
                0,
                y,
                0,
                self.depth,
                band,
            );
        }
        let _ = self.conn.flush();
        true
    }

    fn pump(&mut self) {
        use x11rb::connection::Connection;
        use x11rb::protocol::Event;
        let mut exposed = false;
        while let Ok(Some(ev)) = self.conn.poll_for_event() {
            match ev {
                Event::Expose(_) => exposed = true,
                Event::ButtonPress(e) if matches!(e.detail, 1 | 3 | 4 | 5) => {
                    self.panel.pointer(
                        e.detail,
                        e.event_x as f32,
                        e.event_y as f32,
                        (u16::from(e.state) & 1) != 0,
                    );
                }
                Event::ButtonRelease(e) if e.detail == 1 => {
                    self.panel.pointer(
                        2,
                        e.event_x as f32,
                        e.event_y as f32,
                        (u16::from(e.state) & 1) != 0,
                    );
                }
                Event::MotionNotify(e) => {
                    self.panel.pointer(
                        0,
                        e.event_x as f32,
                        e.event_y as f32,
                        (u16::from(e.state) & 1) != 0,
                    );
                }
                _ => {}
            }
        }
        self.draw(exposed);
    }
}

#[cfg(target_os = "linux")]
impl Drop for GuiSurface {
    fn drop(&mut self) {
        use x11rb::connection::Connection;
        use x11rb::protocol::xproto::ConnectionExt as _;
        let _ = self.conn.free_gc(self.gc);
        let _ = self.conn.destroy_window(self.window);
        let _ = self.conn.flush();
    }
}

#[cfg(target_os = "macos")]
mod cocoa {
    use super::macos_ffi::*;
    use super::*;
    use std::{
        cell::RefCell,
        collections::HashMap,
        rc::{Rc, Weak},
    };
    type Id = *mut c_void;
    type Handler = unsafe extern "C" fn(Id, Id, Id);
    unsafe extern "C" {
        fn objc_allocateClassPair(base: Id, name: *const c_char, extra: usize) -> Id;
        fn objc_registerClassPair(cls: Id);
        fn class_addMethod(cls: Id, sel: Id, imp: Handler, types: *const c_char) -> bool;
    }
    thread_local! {
        // NSView and all CLAP GUI operations run on the main thread. Never
        // retain an address into a movable Instance or a panel across a call.
        static VIEWS:RefCell<HashMap<Id,Weak<RefCell<MacView>>>> = RefCell::new(HashMap::new());
    }
    pub(super) struct GuiSurface {
        state: Rc<RefCell<MacView>>,
        timer: Id,
    }
    unsafe extern "C" fn handle(view: Id, cmd: Id, event: Id) {
        let Some(state) = VIEWS.with(|v| v.borrow().get(&view).and_then(Weak::upgrade)) else {
            return;
        };
        let Ok(mut surface) = state.try_borrow_mut() else {
            return;
        };
        unsafe {
            let sel = |s: &CStr| sel_registerName(s.as_ptr());
            if cmd == sel(c"atlasRefresh:") {
                surface.pump();
                return;
            }
            let location: unsafe extern "C" fn(Id, Id) -> NSPoint =
                std::mem::transmute(objc_msgSend as *const ());
            let convert: unsafe extern "C" fn(Id, Id, NSPoint, Id) -> NSPoint =
                std::mem::transmute(objc_msgSend as *const ());
            let modifiers: unsafe extern "C" fn(Id, Id) -> usize =
                std::mem::transmute(objc_msgSend as *const ());
            let delta: unsafe extern "C" fn(Id, Id) -> f64 =
                std::mem::transmute(objc_msgSend as *const ());
            let pos = convert(
                view,
                sel(c"convertPoint:fromView:"),
                location(event, sel(c"locationInWindow")),
                ptr::null_mut(),
            );
            let shift = modifiers(event, sel(c"modifierFlags")) & (1 << 17) != 0;
            let kind = if cmd == sel(c"mouseDown:") {
                1
            } else if cmd == sel(c"mouseUp:") {
                2
            } else if cmd == sel(c"rightMouseDown:") {
                3
            } else if cmd == sel(c"scrollWheel:") {
                let d = delta(event, sel(c"scrollingDeltaY"));
                if d == 0. {
                    return;
                }
                if d > 0. { 4 } else { 5 }
            } else {
                0
            };
            surface
                .panel
                .pointer(kind, pos.x as f32, HEIGHT as f32 - pos.y as f32, shift);
            surface.draw(true);
        }
    }
    pub(super) fn view_class() -> Id {
        static CLASS: OnceLock<usize> = OnceLock::new();
        *CLASS.get_or_init(|| unsafe {
            // A host may load many Atlas images. Do not share IMPs between
            // dylibs, including when a previously unloaded address is reused.
            let base = objc_getClass(c"NSView".as_ptr());
            if base.is_null() {
                return 0;
            }
            for nonce in 0..1024 {
                let name = CString::new(format!(
                    "AtlasPanel_{:x}_{nonce}",
                    handle as *const () as usize
                ))
                .unwrap();
                let class = objc_allocateClassPair(base, name.as_ptr(), 0);
                if class.is_null() {
                    continue;
                }
                for method in [
                    c"mouseDown:",
                    c"mouseUp:",
                    c"mouseDragged:",
                    c"mouseMoved:",
                    c"rightMouseDown:",
                    c"scrollWheel:",
                    c"atlasRefresh:",
                ] {
                    if !class_addMethod(
                        class,
                        sel_registerName(method.as_ptr()),
                        handle,
                        c"v@:@".as_ptr(),
                    ) {
                        return 0;
                    }
                }
                objc_registerClassPair(class);
                return class as usize;
            }
            0
        }) as Id
    }
    impl GuiSurface {
        pub(super) fn create(
            parent: Id,
            id: usize,
            shared: Arc<Shared>,
        ) -> Result<Self, Box<dyn std::error::Error>> {
            let state = Rc::new(RefCell::new(MacView::create(parent, id, shared)?));
            let view = state.borrow().view;
            VIEWS.with(|v| v.borrow_mut().insert(view, Rc::downgrade(&state)));
            // Cocoa hosts need not implement the optional CLAP timer extension.
            let timer = unsafe {
                let schedule: unsafe extern "C" fn(Id, Id, f64, Id, Id, Id, bool) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                schedule(
                    objc_getClass(c"NSTimer".as_ptr()),
                    sel_registerName(
                        c"scheduledTimerWithTimeInterval:target:selector:userInfo:repeats:"
                            .as_ptr(),
                    ),
                    1. / 30.,
                    view,
                    sel_registerName(c"atlasRefresh:".as_ptr()),
                    ptr::null_mut(),
                    true,
                )
            };
            Ok(Self { state, timer })
        }
        pub(super) fn show(&mut self) -> bool {
            self.state.borrow_mut().show()
        }
        pub(super) fn hide(&mut self) {
            self.state.borrow_mut().hide()
        }
        pub(super) fn pump(&mut self) {
            if let Ok(mut state) = self.state.try_borrow_mut() {
                state.pump()
            }
        }
    }
    impl Drop for GuiSurface {
        fn drop(&mut self) {
            unsafe {
                let invalidate: unsafe extern "C" fn(Id, Id) =
                    std::mem::transmute(objc_msgSend as *const ());
                invalidate(self.timer, sel_registerName(c"invalidate".as_ptr()));
            }
            VIEWS.with(|v| v.borrow_mut().remove(&self.state.borrow().view));
        }
    }
}
#[cfg(target_os = "macos")]
use cocoa::GuiSurface;
#[cfg(target_os = "macos")]
struct MacView {
    view: *mut c_void,
    panel: Panel,
}

#[cfg(target_os = "macos")]
mod macos_ffi {
    use std::ffi::{c_char, c_void};

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct NSPoint {
        pub x: f64,
        pub y: f64,
    }
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct NSSize {
        pub width: f64,
        pub height: f64,
    }
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct NSRect {
        pub origin: NSPoint,
        pub size: NSSize,
    }

    #[link(name = "objc")]
    unsafe extern "C" {
        pub fn objc_getClass(name: *const c_char) -> *mut c_void;
        pub fn sel_registerName(name: *const c_char) -> *mut c_void;
        pub fn objc_msgSend();
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        pub fn CFDataCreate(allocator: *const c_void, data: *const u8, len: isize)
        -> *const c_void;
        pub fn CFRelease(data: *const c_void);
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        pub fn CGColorSpaceCreateDeviceRGB() -> *mut c_void;
        pub fn CGColorSpaceRelease(cs: *mut c_void);
        pub fn CGDataProviderCreateWithCFData(data: *const c_void) -> *mut c_void;
        pub fn CGDataProviderRelease(provider: *mut c_void);
        pub fn CGImageCreate(
            width: usize,
            height: usize,
            bits_per_component: usize,
            bits_per_pixel: usize,
            bytes_per_row: usize,
            space: *mut c_void,
            bitmap_info: u32,
            provider: *mut c_void,
            decode: *const f64,
            should_interpolate: bool,
            intent: i32,
        ) -> *mut c_void;
        pub fn CGImageRelease(image: *mut c_void);
    }

    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {}
}

#[cfg(target_os = "macos")]
impl MacView {
    fn create(
        parent: *mut c_void,
        id: usize,
        shared: Arc<Shared>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        use macos_ffi::*;
        if parent.is_null() {
            return Err("null Cocoa parent".into());
        }
        let panel = Panel::new(id, shared)?;
        unsafe {
            let cls = cocoa::view_class();
            if cls.is_null() {
                return Err("Cocoa class registration failed".into());
            }
            let alloc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const ());
            let init_frame: unsafe extern "C" fn(*mut c_void, *mut c_void, NSRect) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const ());
            let set_bool: unsafe extern "C" fn(*mut c_void, *mut c_void, bool) =
                std::mem::transmute(objc_msgSend as *const ());
            let add_subview: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const ());

            let view = alloc(cls, sel_registerName(c"alloc".as_ptr()));
            let frame = NSRect {
                origin: NSPoint { x: 0.0, y: 0.0 },
                size: NSSize {
                    width: WIDTH as f64,
                    height: HEIGHT as f64,
                },
            };
            let view = init_frame(view, sel_registerName(c"initWithFrame:".as_ptr()), frame);
            if view.is_null() {
                return Err("Cocoa view creation failed".into());
            }
            set_bool(view, sel_registerName(c"setWantsLayer:".as_ptr()), true);
            add_subview(parent, sel_registerName(c"addSubview:".as_ptr()), view);
            Ok(Self { view, panel })
        }
    }

    fn show(&mut self) -> bool {
        use macos_ffi::*;
        unsafe {
            let set_bool: unsafe extern "C" fn(*mut c_void, *mut c_void, bool) =
                std::mem::transmute(objc_msgSend as *const ());
            set_bool(self.view, sel_registerName(c"setHidden:".as_ptr()), false);
        }
        self.draw(true)
    }

    fn hide(&mut self) {
        use macos_ffi::*;
        unsafe {
            let set_bool: unsafe extern "C" fn(*mut c_void, *mut c_void, bool) =
                std::mem::transmute(objc_msgSend as *const ());
            set_bool(self.view, sel_registerName(c"setHidden:".as_ptr()), true);
        }
    }

    fn draw(&mut self, force: bool) -> bool {
        use macos_ffi::*;
        let Some(bytes) = self.panel.frame(force) else {
            return true;
        };
        if bytes.len() != STRIDE * HEIGHT as usize {
            return false;
        }
        unsafe {
            let get_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const ());
            let set_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const ());
            let layer = get_ptr(self.view, sel_registerName(c"layer".as_ptr()));
            if layer.is_null() {
                return true;
            }
            let cs = CGColorSpaceCreateDeviceRGB();
            // CALayer can retain a frame beyond the next render. Give the
            // provider immutable storage and release it with the last image.
            let data = CFDataCreate(ptr::null(), bytes.as_ptr(), bytes.len() as isize);
            if data.is_null() {
                CGColorSpaceRelease(cs);
                return false;
            }
            let provider = CGDataProviderCreateWithCFData(data);
            CFRelease(data);
            if provider.is_null() {
                CGColorSpaceRelease(cs);
                return false;
            }
            // kCGBitmapByteOrder32Little (2 << 12) | kCGImageAlphaPremultipliedFirst (2) = BGRA
            let bitmap_info = (2u32 << 12) | 2u32;
            let img = CGImageCreate(
                WIDTH as usize,
                HEIGHT as usize,
                8,
                32,
                STRIDE,
                cs,
                bitmap_info,
                provider,
                ptr::null(),
                false,
                0,
            );
            if !img.is_null() {
                set_ptr(layer, sel_registerName(c"setContents:".as_ptr()), img);
                CGImageRelease(img);
            }
            CGDataProviderRelease(provider);
            CGColorSpaceRelease(cs);
        }
        true
    }

    fn pump(&mut self) {
        self.draw(false);
    }
}

#[cfg(target_os = "macos")]
impl Drop for MacView {
    fn drop(&mut self) {
        use macos_ffi::*;
        if !self.view.is_null() {
            unsafe {
                let call0: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(objc_msgSend as *const ());
                call0(self.view, sel_registerName(c"removeFromSuperview".as_ptr()));
                call0(self.view, sel_registerName(c"release".as_ptr()));
            }
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
struct GuiSurface;

// ── CLAP GUI & Timer Support ────────────────────────────────────────────────

fn preferred_gui_api() -> &'static CStr {
    #[cfg(target_os = "macos")]
    {
        c"cocoa"
    }
    #[cfg(not(target_os = "macos"))]
    {
        c"x11"
    }
}

unsafe extern "C" fn gui_is_api_supported(
    _plugin: *const clap_plugin,
    api: *const c_char,
    is_floating: bool,
) -> bool {
    if is_floating || api.is_null() {
        return false;
    }
    unsafe { CStr::from_ptr(api) == preferred_gui_api() }
}

unsafe extern "C" fn gui_get_preferred_api(
    _plugin: *const clap_plugin,
    api: *mut *const c_char,
    is_floating: *mut bool,
) -> bool {
    if api.is_null() || is_floating.is_null() {
        return false;
    }
    unsafe {
        *api = preferred_gui_api().as_ptr();
        *is_floating = false;
    }
    true
}

unsafe extern "C" fn gui_create(
    plugin: *const clap_plugin,
    api: *const c_char,
    is_floating: bool,
) -> bool {
    unsafe { gui_is_api_supported(plugin, api, is_floating) }
}

unsafe extern "C" fn gui_destroy(plugin: *const clap_plugin) {
    let Some(inst) = (unsafe { inst_mut(plugin) }) else {
        return;
    };
    if let Some(tid) = inst.timer_id.take() {
        if let Some(get_ext) = unsafe { (*inst.host).get_extension } {
            let ext = unsafe { get_ext(inst.host, c"clap.timer-support".as_ptr()) }
                as *const clap_host_timer_support;
            if !ext.is_null() {
                if let Some(unreg) = unsafe { (*ext).unregister_timer } {
                    unsafe {
                        unreg(inst.host, tid);
                    }
                }
            }
        }
    }
    inst.gui = None;
}

unsafe extern "C" fn gui_set_scale(_plugin: *const clap_plugin, _scale: c_double) -> bool {
    false
}

unsafe extern "C" fn gui_get_size(
    _plugin: *const clap_plugin,
    width: *mut u32,
    height: *mut u32,
) -> bool {
    if width.is_null() || height.is_null() {
        return false;
    }
    unsafe {
        *width = WIDTH;
        *height = HEIGHT;
    }
    true
}

unsafe extern "C" fn gui_can_resize(_plugin: *const clap_plugin) -> bool {
    false
}

unsafe extern "C" fn gui_get_resize_hints(
    _plugin: *const clap_plugin,
    hints: *mut clap_gui_resize_hints,
) -> bool {
    if hints.is_null() {
        return false;
    }
    unsafe {
        *hints = clap_gui_resize_hints {
            can_resize_horizontally: false,
            can_resize_vertically: false,
            preserve_aspect_ratio: true,
            aspect_ratio_width: WIDTH,
            aspect_ratio_height: HEIGHT,
        };
    }
    true
}

unsafe extern "C" fn gui_adjust_size(
    _plugin: *const clap_plugin,
    width: *mut u32,
    height: *mut u32,
) -> bool {
    if width.is_null() || height.is_null() {
        return false;
    }
    unsafe {
        *width = WIDTH;
        *height = HEIGHT;
    }
    true
}

unsafe extern "C" fn gui_set_size(_plugin: *const clap_plugin, width: u32, height: u32) -> bool {
    width == WIDTH && height == HEIGHT
}

unsafe extern "C" fn gui_set_parent(
    plugin: *const clap_plugin,
    window: *const clap_window,
) -> bool {
    let (Some(inst), false) = (unsafe { inst_mut(plugin) }, window.is_null()) else {
        return false;
    };
    let win = unsafe { &*window };
    if win.api.is_null() || unsafe { CStr::from_ptr(win.api) != preferred_gui_api() } {
        return false;
    }
    #[cfg(target_os = "linux")]
    let surface = GuiSurface::create(unsafe { win.handle.x11 }, inst.id, inst.shared.clone());
    #[cfg(target_os = "macos")]
    let surface = GuiSurface::create(unsafe { win.handle.cocoa }, inst.id, inst.shared.clone());
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let surface: Result<GuiSurface, Box<dyn std::error::Error>> = Err("unsupported".into());

    match surface {
        Ok(s) => {
            inst.gui = Some(s);
            #[cfg(target_os = "linux")]
            if let Some(get_ext) = unsafe { (*inst.host).get_extension } {
                let ext = unsafe { get_ext(inst.host, c"clap.timer-support".as_ptr()) }
                    as *const clap_host_timer_support;
                if !ext.is_null() {
                    if let Some(reg) = unsafe { (*ext).register_timer } {
                        let mut tid = 0u32;
                        if unsafe { reg(inst.host, 16, &mut tid) } {
                            inst.timer_id = Some(tid);
                        }
                    }
                }
            }
            true
        }
        Err(_) => false,
    }
}

unsafe extern "C" fn gui_set_transient(
    _plugin: *const clap_plugin,
    _window: *const clap_window,
) -> bool {
    false
}

unsafe extern "C" fn gui_suggest_title(_plugin: *const clap_plugin, _title: *const c_char) {}

unsafe extern "C" fn gui_show(plugin: *const clap_plugin) -> bool {
    let Some(inst) = (unsafe { inst_mut(plugin) }) else {
        return false;
    };
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if let Some(gui) = &mut inst.gui {
        return gui.show();
    }
    false
}

unsafe extern "C" fn gui_hide(plugin: *const clap_plugin) -> bool {
    let Some(inst) = (unsafe { inst_mut(plugin) }) else {
        return false;
    };
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if let Some(gui) = &mut inst.gui {
        gui.hide();
        return true;
    }
    false
}

static GUI: clap_plugin_gui = clap_plugin_gui {
    is_api_supported: Some(gui_is_api_supported),
    get_preferred_api: Some(gui_get_preferred_api),
    create: Some(gui_create),
    destroy: Some(gui_destroy),
    set_scale: Some(gui_set_scale),
    get_size: Some(gui_get_size),
    can_resize: Some(gui_can_resize),
    get_resize_hints: Some(gui_get_resize_hints),
    adjust_size: Some(gui_adjust_size),
    set_size: Some(gui_set_size),
    set_parent: Some(gui_set_parent),
    set_transient: Some(gui_set_transient),
    suggest_title: Some(gui_suggest_title),
    show: Some(gui_show),
    hide: Some(gui_hide),
};

unsafe extern "C" fn on_timer(plugin: *const clap_plugin, _timer_id: u32) {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if let Some(inst) = unsafe { inst_mut(plugin) } {
        if let Some(gui) = &mut inst.gui {
            gui.pump();
        }
    }
}

static TIMER_SUPPORT: clap_plugin_timer_support = clap_plugin_timer_support {
    on_timer: Some(on_timer),
};

// ── Factory & Entry ─────────────────────────────────────────────────────────

unsafe extern "C" fn factory_get_plugin_count(_factory: *const clap_plugin_factory) -> u32 {
    descriptors().descs.len() as u32
}

unsafe extern "C" fn factory_get_plugin_descriptor(
    _factory: *const clap_plugin_factory,
    index: u32,
) -> *const clap_plugin_descriptor {
    descriptors()
        .descs
        .get(index as usize)
        .map_or(ptr::null(), |d| d as *const _)
}

unsafe extern "C" fn factory_create_plugin(
    _factory: *const clap_plugin_factory,
    host: *const clap_host,
    plugin_id: *const c_char,
) -> *const clap_plugin {
    if host.is_null() || plugin_id.is_null() {
        return ptr::null();
    }
    let Ok(wanted) = unsafe { CStr::from_ptr(plugin_id) }.to_str() else {
        return ptr::null();
    };
    let store = descriptors();
    let Some(pos) = store.descs.iter().position(|d| {
        unsafe { CStr::from_ptr(d.id) }
            .to_str()
            .is_ok_and(|s| s == wanted)
    }) else {
        return ptr::null();
    };
    let id = store.ids[pos];
    let defaults = info(id).defaults;
    let params = std::array::from_fn(|i| AtomicU32::new(defaults[i].to_bits()));
    let shared = Arc::new(Shared::new(id, params));
    let engine = shared.at_rate(48_000.0);
    let inst = Box::new(Instance {
        id,
        host,
        shared,
        engine,
        params_epoch: 0,
        rate: 48_000.0,
        gui: None,
        timer_id: None,
    });
    let plugin = Box::new(clap_plugin {
        desc: &store.descs[pos] as *const _,
        plugin_data: Box::into_raw(inst) as *mut c_void,
        init: Some(plugin_init),
        destroy: Some(plugin_destroy),
        activate: Some(plugin_activate),
        deactivate: Some(plugin_deactivate),
        start_processing: Some(plugin_start_processing),
        stop_processing: Some(plugin_stop_processing),
        reset: Some(plugin_reset),
        process: Some(plugin_process),
        get_extension: Some(plugin_get_extension),
        on_main_thread: Some(plugin_on_main_thread),
    });
    Box::into_raw(plugin)
}

static FACTORY: clap_plugin_factory = clap_plugin_factory {
    get_plugin_count: Some(factory_get_plugin_count),
    get_plugin_descriptor: Some(factory_get_plugin_descriptor),
    create_plugin: Some(factory_create_plugin),
};

unsafe extern "C" fn entry_init(_path: *const c_char) -> bool {
    let _ = descriptors();
    true
}

unsafe extern "C" fn entry_deinit() {}

unsafe extern "C" fn entry_get_factory(factory_id: *const c_char) -> *const c_void {
    if factory_id.is_null() {
        return ptr::null();
    }
    if unsafe { CStr::from_ptr(factory_id) } == c"clap.plugin-factory" {
        &FACTORY as *const _ as *const c_void
    } else {
        ptr::null()
    }
}

#[unsafe(no_mangle)]
pub static clap_entry: clap_plugin_entry = clap_plugin_entry {
    clap_version: CLAP_VERSION,
    init: Some(entry_init),
    deinit: Some(entry_deinit),
    get_factory: Some(entry_get_factory),
};
