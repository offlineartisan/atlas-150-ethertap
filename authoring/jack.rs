//! Native full-duplex stereo audio and MIDI binding for Linux JACK (including PipeWire-JACK).
//!
//! Pure `std` FFI with `#[link(name = "jack")]` on Linux and a compile-tested
//! unsupported fallback on non-Linux targets.

pub trait Processor: Send + 'static {
    fn begin(&mut self);
    fn midi(&mut self, msg: [u8; 3]);
    fn tick(&mut self, input: [f32; 2]) -> [f32; 2];
    fn pop_midi(&mut self) -> Option<[u8; 3]>;
    fn end(&mut self);
}

#[cfg(target_os = "linux")]
mod imp {
    use super::Processor;
    use std::{
        any::Any,
        cell::UnsafeCell,
        ffi::{CString, c_int, c_uint, c_ulong, c_void},
        hint,
        panic::{AssertUnwindSafe, catch_unwind},
        ptr,
        sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
        thread,
    };

    const MAX_MIDI_PER_FRAME: u32 = 64;

    mod ffi {
        use std::ffi::{CStr, c_char, c_int, c_uint, c_ulong, c_void};

        #[repr(C)]
        pub struct JackClient {
            _private: [u8; 0],
        }

        #[repr(C)]
        pub struct JackPort {
            _private: [u8; 0],
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct JackMidiEvent {
            pub time: u32,
            pub size: usize,
            pub buffer: *mut u8,
        }

        impl Default for JackMidiEvent {
            fn default() -> Self {
                Self {
                    time: 0,
                    size: 0,
                    buffer: std::ptr::null_mut(),
                }
            }
        }

        pub const JACK_DEFAULT_AUDIO_TYPE: &CStr = c"32 bit float mono audio";
        pub const JACK_DEFAULT_MIDI_TYPE: &CStr = c"8 bit raw midi";

        pub const JACK_NO_START_SERVER: c_uint = 0x01;

        pub const JACK_SERVER_FAILED: c_uint = 0x10;
        pub const JACK_SERVER_ERROR: c_uint = 0x20;
        pub const JACK_SHM_FAILURE: c_uint = 0x200;
        pub const JACK_VERSION_ERROR: c_uint = 0x400;
        pub const JACK_BACKEND_ERROR: c_uint = 0x800;

        pub const JACK_PORT_IS_INPUT: c_ulong = 0x1;
        pub const JACK_PORT_IS_OUTPUT: c_ulong = 0x2;
        pub const JACK_PORT_IS_PHYSICAL: c_ulong = 0x4;

        #[link(name = "jack")]
        unsafe extern "C" {
            pub fn jack_client_open(
                client_name: *const c_char,
                options: c_uint,
                status: *mut c_uint,
                ...
            ) -> *mut JackClient;
            pub fn jack_client_close(client: *mut JackClient) -> c_int;
            pub fn jack_activate(client: *mut JackClient) -> c_int;
            pub fn jack_deactivate(client: *mut JackClient) -> c_int;
            pub fn jack_get_sample_rate(client: *mut JackClient) -> u32;

            pub fn jack_port_register(
                client: *mut JackClient,
                port_name: *const c_char,
                port_type: *const c_char,
                flags: c_ulong,
                buffer_size: c_ulong,
            ) -> *mut JackPort;
            pub fn jack_port_unregister(client: *mut JackClient, port: *mut JackPort) -> c_int;
            pub fn jack_port_name(port: *const JackPort) -> *const c_char;
            pub fn jack_port_get_buffer(port: *mut JackPort, nframes: u32) -> *mut c_void;

            pub fn jack_get_ports(
                client: *mut JackClient,
                port_name_pattern: *const c_char,
                type_name_pattern: *const c_char,
                flags: c_ulong,
            ) -> *mut *const c_char;
            pub fn jack_connect(
                client: *mut JackClient,
                source_port: *const c_char,
                destination_port: *const c_char,
            ) -> c_int;
            pub fn jack_free(ptr: *mut c_void);

            pub fn jack_set_process_callback(
                client: *mut JackClient,
                cb: extern "C" fn(u32, *mut c_void) -> c_int,
                arg: *mut c_void,
            ) -> c_int;
            pub fn jack_set_sample_rate_callback(
                client: *mut JackClient,
                cb: extern "C" fn(u32, *mut c_void) -> c_int,
                arg: *mut c_void,
            ) -> c_int;
            pub fn jack_set_xrun_callback(
                client: *mut JackClient,
                cb: extern "C" fn(*mut c_void) -> c_int,
                arg: *mut c_void,
            ) -> c_int;
            pub fn jack_on_shutdown(
                client: *mut JackClient,
                cb: extern "C" fn(*mut c_void),
                arg: *mut c_void,
            );

            pub fn jack_midi_get_event_count(port_buffer: *mut c_void) -> u32;
            pub fn jack_midi_event_get(
                event: *mut JackMidiEvent,
                port_buffer: *mut c_void,
                event_index: u32,
            ) -> c_int;
            pub fn jack_midi_clear_buffer(port_buffer: *mut c_void);
            pub fn jack_midi_event_write(
                port_buffer: *mut c_void,
                time: u32,
                data: *const u8,
                data_size: usize,
            ) -> c_int;
        }
    }

    #[derive(Clone, Copy)]
    struct Ports {
        in_l: *mut ffi::JackPort,
        in_r: *mut ffi::JackPort,
        out_l: *mut ffi::JackPort,
        out_r: *mut ffi::JackPort,
        midi_in: *mut ffi::JackPort,
        midi_out: *mut ffi::JackPort,
    }

    impl Ports {
        fn empty() -> Self {
            Self {
                in_l: ptr::null_mut(),
                in_r: ptr::null_mut(),
                out_l: ptr::null_mut(),
                out_r: ptr::null_mut(),
                midi_in: ptr::null_mut(),
                midi_out: ptr::null_mut(),
            }
        }

        fn all(&self) -> [*mut ffi::JackPort; 6] {
            [
                self.in_l,
                self.in_r,
                self.out_l,
                self.out_r,
                self.midi_in,
                self.midi_out,
            ]
        }
    }

    struct Shared {
        ports: Ports,
        processor: UnsafeCell<Option<Box<dyn Processor>>>,
        panic_payload: UnsafeCell<Option<Box<dyn Any + Send>>>,
        active: AtomicBool,
        in_process: AtomicUsize,
        shutdown: AtomicBool,
        rate_changed: AtomicBool,
        faulted: AtomicBool,
        rate: AtomicU32,
        expected_rate: AtomicU32,
        xruns: AtomicU32,
    }

    impl Shared {
        fn new(ports: Ports, initial_rate: u32) -> Self {
            Self {
                ports,
                processor: UnsafeCell::new(None),
                panic_payload: UnsafeCell::new(None),
                active: AtomicBool::new(false),
                in_process: AtomicUsize::new(0),
                shutdown: AtomicBool::new(false),
                rate_changed: AtomicBool::new(false),
                faulted: AtomicBool::new(false),
                rate: AtomicU32::new(initial_rate),
                expected_rate: AtomicU32::new(initial_rate),
                xruns: AtomicU32::new(0),
            }
        }

        #[inline]
        fn is_ended(&self) -> bool {
            self.shutdown.load(Ordering::Acquire)
                || self.rate_changed.load(Ordering::Acquire)
                || self.faulted.load(Ordering::Acquire)
        }
    }

    pub struct Client {
        raw: *mut ffi::JackClient,
        ports: Ports,
        shared: *mut Shared,
        activated: bool,
    }

    // SAFETY: `Client` owns the JACK client handle, its registered ports, and `Shared`.
    // Lifecycle operations (`start`, `drop`) require `&mut self` or owned `self`, and all
    // `&self` accessors (`rate`, `ended`, `xruns`) perform only atomic loads on `Shared`.
    unsafe impl Send for Client {}
    unsafe impl Sync for Client {}

    impl Client {
        pub fn open(name: &str) -> Result<Self, String> {
            if name.is_empty() {
                return Err("Empty JACK client name".into());
            }
            let c_name =
                CString::new(name).map_err(|_| String::from("Invalid JACK client name"))?;

            let mut status: c_uint = 0;
            let raw = unsafe {
                ffi::jack_client_open(c_name.as_ptr(), ffi::JACK_NO_START_SERVER, &mut status)
            };
            if raw.is_null() {
                return Err(describe_open_error(status));
            }

            let initial_rate = unsafe { ffi::jack_get_sample_rate(raw) };
            if initial_rate == 0 {
                unsafe {
                    ffi::jack_client_close(raw);
                }
                return Err("JACK reported 0 Hz sample rate".into());
            }

            let mut ports = Ports::empty();
            let reg = |short_name: &std::ffi::CStr,
                       port_type: &std::ffi::CStr,
                       flags: c_ulong|
             -> *mut ffi::JackPort {
                unsafe {
                    ffi::jack_port_register(raw, short_name.as_ptr(), port_type.as_ptr(), flags, 0)
                }
            };

            ports.in_l = reg(
                c"in_l",
                ffi::JACK_DEFAULT_AUDIO_TYPE,
                ffi::JACK_PORT_IS_INPUT,
            );
            ports.in_r = reg(
                c"in_r",
                ffi::JACK_DEFAULT_AUDIO_TYPE,
                ffi::JACK_PORT_IS_INPUT,
            );
            ports.out_l = reg(
                c"out_l",
                ffi::JACK_DEFAULT_AUDIO_TYPE,
                ffi::JACK_PORT_IS_OUTPUT,
            );
            ports.out_r = reg(
                c"out_r",
                ffi::JACK_DEFAULT_AUDIO_TYPE,
                ffi::JACK_PORT_IS_OUTPUT,
            );
            ports.midi_in = reg(
                c"midi_in",
                ffi::JACK_DEFAULT_MIDI_TYPE,
                ffi::JACK_PORT_IS_INPUT,
            );
            ports.midi_out = reg(
                c"midi_out",
                ffi::JACK_DEFAULT_MIDI_TYPE,
                ffi::JACK_PORT_IS_OUTPUT,
            );

            if ports.all().iter().any(|p| p.is_null()) {
                for p in ports.all() {
                    if !p.is_null() {
                        unsafe {
                            ffi::jack_port_unregister(raw, p);
                        }
                    }
                }
                unsafe {
                    ffi::jack_client_close(raw);
                }
                return Err("JACK port registration failed".into());
            }

            let shared = Box::into_raw(Box::new(Shared::new(ports, initial_rate)));
            let client = Self {
                raw,
                ports,
                shared,
                activated: false,
            };

            let arg = shared as *mut c_void;
            unsafe {
                ffi::jack_on_shutdown(client.raw, on_shutdown, arg);
                if ffi::jack_set_xrun_callback(client.raw, on_xrun, arg) != 0 {
                    return Err("JACK xrun callback registration failed".into());
                }
                if ffi::jack_set_sample_rate_callback(client.raw, on_sample_rate, arg) != 0 {
                    return Err("JACK sample-rate callback registration failed".into());
                }
                if ffi::jack_set_process_callback(client.raw, on_process, arg) != 0 {
                    return Err("JACK process callback registration failed".into());
                }
            }

            Ok(client)
        }

        pub fn rate(&self) -> u32 {
            // SAFETY: `self.shared` remains valid for the entire lifetime of `self`.
            unsafe { (*self.shared).rate.load(Ordering::Acquire) }
        }

        pub fn start<P: Processor>(&mut self, p: P, monitor: bool) -> Result<(), String> {
            // SAFETY: `self.shared` is valid for the lifetime of `self`.
            let shared = unsafe { &*self.shared };
            if shared.shutdown.load(Ordering::Acquire) {
                return Err("JACK server disconnected; reopen client".into());
            }

            if self.activated {
                self.deactivate_and_drain();
                if shared.shutdown.load(Ordering::Acquire) {
                    return Err("JACK server disconnected; reopen client".into());
                }
            }

            // Refresh sample rate before arming the processor so a restart after a
            // sample-rate change resumes cleanly at the current engine rate.
            let current_rate = unsafe { ffi::jack_get_sample_rate(self.raw) };
            let target_rate = if current_rate > 0 {
                shared.rate.store(current_rate, Ordering::Release);
                current_rate
            } else {
                shared.rate.load(Ordering::Acquire)
            };
            shared.expected_rate.store(target_rate, Ordering::Release);
            shared.rate_changed.store(false, Ordering::Release);
            shared.faulted.store(false, Ordering::Release);

            // SAFETY: Client is deactivated and `in_process == 0`, so no callback can
            // access `processor` or `panic_payload`. Drop any previous values off-RT.
            unsafe {
                let _old_panic = (*shared.panic_payload.get()).take();
                let _old_proc = (*shared.processor.get()).replace(Box::new(p));
            }

            shared.active.store(true, Ordering::SeqCst);
            let rc = unsafe { ffi::jack_activate(self.raw) };
            if rc != 0 {
                shared.active.store(false, Ordering::SeqCst);
                self.wait_for_process_exit();
                unsafe {
                    let _ = (*shared.processor.get()).take();
                }
                return Err(format!("JACK activate failed ({rc})"));
            }
            self.activated = true;

            if monitor {
                self.connect_physical_playback();
            }

            Ok(())
        }

        pub fn ended(&self) -> bool {
            // SAFETY: `self.shared` remains valid for the entire lifetime of `self`.
            unsafe { (*self.shared).is_ended() }
        }

        pub fn xruns(&self) -> u32 {
            // SAFETY: `self.shared` remains valid for the entire lifetime of `self`.
            unsafe { (*self.shared).xruns.load(Ordering::Acquire) }
        }

        fn connect_physical_playback(&self) {
            unsafe {
                let phys = ffi::jack_get_ports(
                    self.raw,
                    ptr::null(),
                    ffi::JACK_DEFAULT_AUDIO_TYPE.as_ptr(),
                    ffi::JACK_PORT_IS_PHYSICAL | ffi::JACK_PORT_IS_INPUT,
                );
                if phys.is_null() {
                    return;
                }
                let p0 = *phys;
                let p1 = if !p0.is_null() {
                    *phys.add(1)
                } else {
                    ptr::null()
                };
                if !p0.is_null() && !p1.is_null() {
                    let src_l = ffi::jack_port_name(self.ports.out_l);
                    let src_r = ffi::jack_port_name(self.ports.out_r);
                    if !src_l.is_null() && !src_r.is_null() {
                        let _ = ffi::jack_connect(self.raw, src_l, p0);
                        let _ = ffi::jack_connect(self.raw, src_r, p1);
                    }
                }
                ffi::jack_free(phys as *mut c_void);
            }
        }

        fn wait_for_process_exit(&self) {
            let shared = unsafe { &*self.shared };
            let mut spins = 0u32;
            while shared.in_process.load(Ordering::SeqCst) != 0 {
                if spins < 64 {
                    hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                }
            }
        }

        fn deactivate_and_drain(&mut self) {
            let shared = unsafe { &*self.shared };
            // Dekker fence paired with `on_process`: publish `active = false` before
            // deactivating and draining `in_process`.
            shared.active.store(false, Ordering::SeqCst);
            if self.activated {
                unsafe {
                    ffi::jack_deactivate(self.raw);
                }
                self.activated = false;
            }
            self.wait_for_process_exit();
        }
    }

    impl Drop for Client {
        fn drop(&mut self) {
            self.deactivate_and_drain();
            for port in self.ports.all() {
                if !port.is_null() {
                    unsafe {
                        ffi::jack_port_unregister(self.raw, port);
                    }
                }
            }
            // `jack_client_close` tears down and joins all JACK/PipeWire client threads
            // before returning, guaranteeing no callback can observe `self.shared` afterward.
            unsafe {
                ffi::jack_client_close(self.raw);
            }
            // SAFETY: Allocated with `Box::into_raw` in `open`; no JACK thread exists now.
            unsafe {
                drop(Box::from_raw(self.shared));
            }
        }
    }

    fn describe_open_error(status: c_uint) -> String {
        if status & ffi::JACK_SERVER_FAILED != 0 {
            "JACK server unavailable".into()
        } else if status & ffi::JACK_SERVER_ERROR != 0 {
            "JACK server communication error".into()
        } else if status & ffi::JACK_SHM_FAILURE != 0 {
            "JACK shared memory error".into()
        } else if status & ffi::JACK_VERSION_ERROR != 0 {
            "JACK protocol version mismatch".into()
        } else if status & ffi::JACK_BACKEND_ERROR != 0 {
            "JACK backend error".into()
        } else {
            format!("JACK open failed (0x{status:x})")
        }
    }

    #[inline]
    fn midi_msg_len(status: u8) -> usize {
        match status & 0xF0 {
            0x80 | 0x90 | 0xA0 | 0xB0 | 0xE0 => 3,
            0xC0 | 0xD0 => 2,
            0xF0 => match status {
                0xF1 | 0xF3 => 2,
                0xF2 => 3,
                0xF6 | 0xF8..=0xFF => 1,
                _ => 0,
            },
            _ => 0,
        }
    }

    unsafe fn zero_outputs(shared: &Shared, nframes: u32) {
        let midi_out = unsafe { ffi::jack_port_get_buffer(shared.ports.midi_out, nframes) };
        if !midi_out.is_null() {
            unsafe { ffi::jack_midi_clear_buffer(midi_out) };
        }
        if nframes == 0 {
            return;
        }
        let out_l = unsafe { ffi::jack_port_get_buffer(shared.ports.out_l, nframes) as *mut f32 };
        if !out_l.is_null() {
            unsafe { ptr::write_bytes(out_l, 0, nframes as usize) };
        }
        let out_r = unsafe { ffi::jack_port_get_buffer(shared.ports.out_r, nframes) as *mut f32 };
        if !out_r.is_null() {
            unsafe { ptr::write_bytes(out_r, 0, nframes as usize) };
        }
    }

    unsafe fn deliver_midi_event(ev: &ffi::JackMidiEvent, processor: &mut dyn Processor) {
        if ev.size >= 1 && ev.size <= 3 && !ev.buffer.is_null() {
            let mut msg = [0u8; 3];
            for (k, slot) in msg.iter_mut().take(ev.size).enumerate() {
                *slot = unsafe { *ev.buffer.add(k) };
            }
            processor.midi(msg);
        }
    }

    unsafe fn process_block(shared: &Shared, processor: &mut dyn Processor, nframes: u32) {
        let in_l = unsafe { ffi::jack_port_get_buffer(shared.ports.in_l, nframes) as *const f32 };
        let in_r = unsafe { ffi::jack_port_get_buffer(shared.ports.in_r, nframes) as *const f32 };
        let out_l = unsafe { ffi::jack_port_get_buffer(shared.ports.out_l, nframes) as *mut f32 };
        let out_r = unsafe { ffi::jack_port_get_buffer(shared.ports.out_r, nframes) as *mut f32 };
        let midi_in = unsafe { ffi::jack_port_get_buffer(shared.ports.midi_in, nframes) };
        let midi_out = unsafe { ffi::jack_port_get_buffer(shared.ports.midi_out, nframes) };

        if !midi_out.is_null() {
            unsafe { ffi::jack_midi_clear_buffer(midi_out) };
        }

        let in_l_ok = !in_l.is_null() && in_l.is_aligned();
        let in_r_ok = !in_r.is_null() && in_r.is_aligned();
        let out_l_ok = !out_l.is_null() && out_l.is_aligned();
        let out_r_ok = !out_r.is_null() && out_r.is_aligned();

        let event_count = if midi_in.is_null() {
            0
        } else {
            unsafe { ffi::jack_midi_get_event_count(midi_in) }
        };
        let mut ev_idx = 0u32;
        let mut cur_ev = ffi::JackMidiEvent::default();
        let mut has_ev =
            event_count > 0 && unsafe { ffi::jack_midi_event_get(&mut cur_ev, midi_in, 0) == 0 };

        processor.begin();

        let mut midi_out_full = midi_out.is_null();
        for frame in 0..nframes {
            while has_ev && cur_ev.time <= frame {
                unsafe { deliver_midi_event(&cur_ev, processor) };
                ev_idx += 1;
                has_ev = ev_idx < event_count
                    && unsafe { ffi::jack_midi_event_get(&mut cur_ev, midi_in, ev_idx) == 0 };
            }

            let idx = frame as usize;
            let x0 = if in_l_ok {
                unsafe { *in_l.add(idx) }
            } else {
                0.0
            };
            let x1 = if in_r_ok {
                unsafe { *in_r.add(idx) }
            } else {
                0.0
            };

            let [y0, y1] = processor.tick([x0, x1]);
            if out_l_ok {
                unsafe { *out_l.add(idx) = if y0.is_finite() { y0 } else { 0.0 } };
            }
            if out_r_ok {
                unsafe { *out_r.add(idx) = if y1.is_finite() { y1 } else { 0.0 } };
            }

            let mut emitted = 0u32;
            while emitted < MAX_MIDI_PER_FRAME {
                let Some(msg) = processor.pop_midi() else {
                    break;
                };
                emitted += 1;
                if !midi_out_full {
                    let len = midi_msg_len(msg[0]);
                    if len > 0 {
                        let rc = unsafe {
                            ffi::jack_midi_event_write(midi_out, frame, msg.as_ptr(), len)
                        };
                        if rc != 0 {
                            midi_out_full = true;
                        }
                    }
                }
            }
        }

        while has_ev {
            unsafe { deliver_midi_event(&cur_ev, processor) };
            ev_idx += 1;
            has_ev = ev_idx < event_count
                && unsafe { ffi::jack_midi_event_get(&mut cur_ev, midi_in, ev_idx) == 0 };
        }

        processor.end();
    }

    extern "C" fn on_process(nframes: u32, arg: *mut c_void) -> c_int {
        if arg.is_null() {
            return 0;
        }
        let shared = unsafe { &*(arg as *const Shared) };

        struct Guard<'a>(&'a AtomicUsize);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }

        let prev = shared.in_process.fetch_add(1, Ordering::SeqCst);
        let _guard = Guard(&shared.in_process);
        if prev != 0 {
            return 0;
        }

        if !shared.active.load(Ordering::SeqCst) || shared.is_ended() {
            unsafe { zero_outputs(shared, nframes) };
            return 0;
        }

        // SAFETY: `active == true` observed after `in_process` increment (`SeqCst`) and
        // `prev == 0` guarantees exclusive access until `_guard` drops.
        let proc_slot = unsafe { &mut *shared.processor.get() };
        let Some(processor) = proc_slot.as_deref_mut() else {
            unsafe { zero_outputs(shared, nframes) };
            return 0;
        };

        let result = catch_unwind(AssertUnwindSafe(|| unsafe {
            process_block(shared, processor, nframes);
        }));
        if let Err(payload) = result {
            // `panic_payload` is always `None` while active, so storing `Some(payload)`
            // avoids dropping/freeing on the RT thread; it is freed off-RT on stop/drop.
            unsafe {
                *shared.panic_payload.get() = Some(payload);
            }
            shared.faulted.store(true, Ordering::Release);
            shared.active.store(false, Ordering::SeqCst);
            unsafe { zero_outputs(shared, nframes) };
        }
        0
    }

    extern "C" fn on_sample_rate(nframes: u32, arg: *mut c_void) -> c_int {
        if arg.is_null() {
            return 0;
        }
        let shared = unsafe { &*(arg as *const Shared) };
        if nframes > 0 {
            shared.rate.store(nframes, Ordering::Release);
            let expected = shared.expected_rate.load(Ordering::Acquire);
            if expected != 0 && nframes != expected {
                shared.rate_changed.store(true, Ordering::Release);
                shared.active.store(false, Ordering::SeqCst);
            }
        }
        0
    }

    extern "C" fn on_xrun(arg: *mut c_void) -> c_int {
        if arg.is_null() {
            return 0;
        }
        let shared = unsafe { &*(arg as *const Shared) };
        shared.xruns.fetch_add(1, Ordering::Relaxed);
        0
    }

    extern "C" fn on_shutdown(arg: *mut c_void) {
        if arg.is_null() {
            return;
        }
        let shared = unsafe { &*(arg as *const Shared) };
        shared.shutdown.store(true, Ordering::Release);
        shared.active.store(false, Ordering::SeqCst);
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use super::Processor;

    pub struct Client {
        _private: (),
    }

    impl Client {
        pub fn open(_name: &str) -> Result<Self, String> {
            Err("JACK audio is only supported on Linux".into())
        }

        pub fn rate(&self) -> u32 {
            0
        }

        pub fn start<P: Processor>(&mut self, _p: P, _monitor: bool) -> Result<(), String> {
            Err("JACK audio is only supported on Linux".into())
        }

        pub fn ended(&self) -> bool {
            true
        }

        pub fn xruns(&self) -> u32 {
            0
        }
    }
}

pub use imp::Client;
