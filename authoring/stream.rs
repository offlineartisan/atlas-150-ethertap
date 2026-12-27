//! The callback owns the graph. The editor owns construction and destruction.
//! Pending edits coalesce. A retired snapshot waits for the UI to reclaim it.
use crate::{
    audio::{self, Graph, Job},
    device, jack, record,
    stereo::{Frame, Setting},
};
use std::{
    ptr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering::*},
    },
};

struct Change {
    settings: Box<Setting>,
    graph: Option<Box<Graph>>,
    trigger: bool,
}
struct Slot(AtomicPtr<Change>);
impl Slot {
    fn new() -> Self {
        Self(AtomicPtr::new(ptr::null_mut()))
    }
    fn take(&self) -> Option<Box<Change>> {
        let old = self.0.swap(ptr::null_mut(), AcqRel);
        // Each pointer originates from a unique Box in put. An atomic swap
        // transfers exclusive ownership to one caller, including at shutdown.
        if old.is_null() {
            None
        } else {
            Some(unsafe { Box::from_raw(old) })
        }
    }
    fn put(&self, value: Box<Change>) {
        debug_assert!(self.0.load(Acquire).is_null());
        self.0.store(Box::into_raw(value), Release);
    }
}
impl Drop for Slot {
    fn drop(&mut self) {
        drop(self.take())
    }
}

const BUCKETS: usize = 240;
struct Shared {
    pending: Slot,
    retired: Slot,
    events: [AtomicU32; 128],
    write: AtomicUsize,
    read: AtomicUsize,
    panic: AtomicBool,
    stop: AtomicBool,
    flushed: AtomicBool,
    spectrum: crate::stereo::Spectrum,
    meters: [AtomicU64; BUCKETS],
    count: AtomicUsize,
    reading: AtomicU64,
}
fn pack([x, y]: Frame) -> u64 {
    (x.to_bits() as u64) | ((y.to_bits() as u64) << 32)
}
fn unpack(x: u64) -> Frame {
    [f32::from_bits(x as u32), f32::from_bits((x >> 32) as u32)]
}
impl Shared {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            pending: Slot::new(),
            retired: Slot::new(),
            events: std::array::from_fn(|_| AtomicU32::new(0)),
            read: AtomicUsize::new(0),
            write: AtomicUsize::new(0),
            panic: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            flushed: AtomicBool::new(false),
            spectrum: crate::stereo::Spectrum::new(device::ID),
            meters: std::array::from_fn(|_| AtomicU64::new(0)),
            count: AtomicUsize::new(0),
            reading: AtomicU64::new(0),
        })
    }
}
struct Callback {
    graph: Box<Graph>,
    shared: Arc<Shared>,
    tap: record::Tap,
    until: usize,
    peak: Frame,
    notes: [u128; 16],
    closing: bool,
}
impl jack::Processor for Callback {
    fn begin(&mut self) {
        let shared = &self.shared;
        if shared.stop.load(Acquire) {
            if self.closing && self.notes.iter().all(|n| *n == 0) {
                // The graph has advanced past the block carrying the last release.
                shared.flushed.store(true, Release);
            }
            self.closing = true;
            return;
        }
        if shared.retired.0.load(Acquire).is_null()
            && let Some(mut next) = shared.pending.take()
        {
            if let Some(fresh) = &mut next.graph {
                std::mem::swap(&mut self.graph, fresh);
            }
            std::mem::swap(&mut self.graph.rack.settings, &mut next.settings);
            self.graph.rack.update();
            if next.trigger {
                self.graph.note(self.graph.rack.settings.patch.note)
            }
            shared.retired.put(next);
        }
        let mut head = shared.read.load(Relaxed);
        let end = shared.write.load(Acquire);
        if shared.panic.swap(false, AcqRel) {
            head = end;
            self.graph.release();
            for ch in 0..16 {
                self.graph.rack.midi([0xb0 | ch, 123, 0])
            }
        }
        while head != end {
            let [a, b, c, _] = shared.events[head % 128].load(Relaxed).to_le_bytes();
            if a >> 4 == 9 && c != 0 {
                self.graph.release();
            }
            self.graph.rack.midi([a, b, c]);
            head = head.wrapping_add(1);
        }
        self.shared.read.store(head, Release);
    }
    fn midi(&mut self, msg: [u8; 3]) {
        if msg[0] >> 4 == 9 && msg[2] != 0 {
            self.graph.release();
        }
        self.graph.rack.midi(msg)
    }
    fn tick(&mut self, input: Frame) -> Frame {
        if self.closing {
            return [0.; 2];
        }
        let y = self
            .graph
            .tick(input.map(|x| if x.is_finite() { x } else { 0. }));
        self.tap.tick(y);
        for (p, x) in self.peak.iter_mut().zip(y) {
            *p = p.max(x.abs())
        }
        if self.until == 0 {
            let i = self.shared.count.load(Relaxed);
            self.shared.meters[i % BUCKETS].store(pack(self.peak), Relaxed);
            self.shared.count.store(i.wrapping_add(1), Release);
            self.peak = [0.; 2];
            self.until = (self.graph.rack.rate / 480.) as usize;
        }
        self.until = self.until.saturating_sub(1);
        y
    }
    fn pop_midi(&mut self) -> Option<[u8; 3]> {
        if self.closing {
            let (ch, mask) = self.notes.iter_mut().enumerate().find(|(_, n)| **n != 0)?;
            let key = mask.trailing_zeros() as u8;
            *mask &= !(1u128 << key);
            return Some([0x80 | ch as u8, key, 0]);
        }
        let msg @ [status, key, value] = self.graph.rack.pop_midi()?;
        let notes = &mut self.notes[(status & 15) as usize];
        match status >> 4 {
            9 if value != 0 => *notes |= 1u128 << (key & 127),
            8 | 9 => *notes &= !(1u128 << (key & 127)),
            11 if matches!(key, 120 | 123) => *notes = 0,
            _ => (),
        }
        Some(msg)
    }
    fn end(&mut self) {
        self.shared
            .spectrum
            .publish(device::spectrum(&self.graph.rack.live));
        self.shared
            .reading
            .store(pack(device::reading(&self.graph.rack.live)), Relaxed);
    }
}
pub struct Player {
    client: jack::Client,
    shared: Arc<Shared>,
    rec: record::Recorder,
    source: audio::Clip,
    model: Option<Arc<String>>,
    extra: Option<Arc<crate::extensions::File>>,
}
impl Player {
    pub fn start(job: Job) -> Result<Self, String> {
        let mut client = jack::Client::open(&format!("Atlas-{:03}", device::ID))?;
        let rate = client.rate();
        if !(8000..=192000).contains(&rate) {
            return Err("Unsupported rate".into());
        }
        let graph = Graph::new(&job, rate)?;
        let shared = Shared::new();
        let (tap, rec) = record::pair();
        let process = Callback {
            graph,
            shared: shared.clone(),
            tap,
            until: 0,
            peak: [0.; 2],
            notes: [0; 16],
            closing: false,
        };
        client.start(process, std::env::var_os("ATLAS_NO_MONITOR").is_none())?;
        Ok(Self {
            client,
            shared,
            rec,
            source: job.input,
            model: job.model,
            extra: job.extra,
        })
    }
    pub fn edit(&mut self, job: Job, trigger: bool) -> Result<(), String> {
        drop(self.shared.retired.take());
        let replace = !Arc::ptr_eq(&self.source, &job.input)
            || self.extra.as_ref().map(Arc::as_ptr) != job.extra.as_ref().map(Arc::as_ptr)
            || self.model.as_ref().map(Arc::as_ptr) != job.model.as_ref().map(Arc::as_ptr);
        let fresh = if replace {
            Some(Graph::new(&job, self.rate())?)
        } else {
            None
        };
        let mut edit = self.shared.pending.take().unwrap_or_else(|| {
            Box::new(Change {
                settings: Box::new(job.settings.clone()),
                graph: None,
                trigger: false,
            })
        });
        if let Some(graph) = fresh {
            edit.graph = Some(graph);
            self.source = job.input;
            self.model = job.model;
            self.extra = job.extra;
        }
        edit.settings = Box::new(job.settings);
        edit.trigger |= trigger;
        self.shared.pending.put(edit);
        Ok(())
    }
    pub fn send(&mut self, [a, b, c]: [u8; 3]) {
        let tail = self.shared.write.load(Relaxed);
        if tail.wrapping_sub(self.shared.read.load(Acquire)) >= 128 {
            self.shared.panic.store(true, Release);
            return;
        }
        self.shared.events[tail % 128].store(u32::from_le_bytes([a, b, c, 0]), Relaxed);
        self.shared.write.store(tail.wrapping_add(1), Release);
    }
    pub fn spectrum(&self) -> Option<Vec<f32>> {
        self.shared.spectrum.read()
    }
    pub fn meters(&self) -> (Vec<Frame>, Frame) {
        let n = self.shared.count.load(Acquire);
        let trace = (0..BUCKETS)
            .map(|i| unpack(self.shared.meters[(n % BUCKETS + i) % BUCKETS].load(Relaxed)))
            .collect();
        (trace, unpack(self.shared.reading.load(Relaxed)))
    }
    pub fn ended(&self) -> bool {
        // Reclaim on UI ticks too: the last edit can race a block boundary.
        drop(self.shared.retired.take());
        self.client.ended()
    }
    pub fn rate(&self) -> u32 {
        self.client.rate()
    }
    pub fn xruns(&self) -> u32 {
        self.client.xruns()
    }
    pub fn recording(&self) -> bool {
        self.rec.active()
    }
    pub fn record(&mut self) -> Result<(), String> {
        if self.rec.active() {
            self.rec.stop()
        } else {
            self.rec.start(
                &audio::export_path("wav").map_err(|_| "Folder error")?,
                self.rate(),
            )
        }
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        if device::ROLE != "midi" || self.client.ended() {
            return;
        }
        // Release only our outgoing pitches. Never panic other instruments
        // sharing a destination. Bound the wait if the server stops responding.
        self.shared.stop.store(true, Release);
        let start = std::time::Instant::now();
        while !self.shared.flushed.load(Acquire)
            && !self.client.ended()
            && start.elapsed().as_millis() < 125
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}
