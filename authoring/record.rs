//! Bounded wait-free SPSC stereo WAV recorder for real-time audio callbacks.
//!
//! `Tap::tick` runs on the audio thread with zero allocations, deallocations,
//! locks, I/O, or wake syscalls. `Recorder` is owned by the UI thread and drives
//! a dedicated writer thread per recording session.

use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Seek, SeekFrom, Write},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

/// 44-byte canonical RIFF/WAVE PCM header size.
const WAV_HEADER_BYTES: u32 = 44;
/// 2 channels * 16-bit signed LE PCM = 4 bytes per stereo frame.
const FRAME_BYTES: u32 = 4;
/// Maximum 4-byte-aligned `data` chunk byte length whose `RIFF` chunk size
/// (`36 + data_bytes`) fits within the 32-bit RIFF limit (`u32::MAX`).
/// `(4_294_967_295 - 36) & !3 = 4_294_967_256` bytes (`1_073_741_814` stereo frames).
const MAX_WAV_DATA_BYTES: u32 = (u32::MAX - 36) & !(FRAME_BYTES - 1);
/// Default bounded SPSC ring capacity in stereo frames (power of two).
/// 131,072 frames = ~2.73 s at 48 kHz, ~1.36 s at 96 kHz, ~0.68 s at 192 kHz.
const DEFAULT_CAPACITY: usize = 1 << 17;
/// Writer poll interval when the ring buffer is empty.
const POLL_INTERVAL: Duration = Duration::from_millis(2);
/// Stack batch size for PCM conversion in the writer thread (1,024 frames = 4 KiB).
const CHUNK_BYTES: usize = 4096;
/// Userspace I/O write buffer size in the writer thread.
const IO_BUF_BYTES: usize = 64 * 1024;

#[repr(align(64))]
struct CachePadded<T>(T);

struct Slot {
    data: AtomicU64,
    epoch: AtomicU64,
}

impl Slot {
    fn new() -> Self {
        Self {
            data: AtomicU64::new(0),
            epoch: AtomicU64::new(0),
        }
    }
}

struct Shared {
    slots: Box<[Slot]>,
    capacity: usize,
    mask: usize,
    /// `0` when idle; monotonic session epoch `1..=u32::MAX` while recording.
    active_epoch: CachePadded<AtomicU64>,
    /// Monotonic producer frame cursor; written solely by `Tap::tick`.
    write_pos: CachePadded<AtomicU64>,
    /// Monotonic consumer frame cursor; written solely by the active writer thread
    /// (or `Recorder::start` before the writer thread is spawned).
    read_pos: CachePadded<AtomicU64>,
    /// Packed `(epoch << 32) | saturating_u32_count`; written solely by `Tap::tick`.
    overruns: CachePadded<AtomicU64>,
}

impl Shared {
    fn new(capacity: usize) -> Arc<Self> {
        debug_assert!(capacity.is_power_of_two() && capacity >= 2);
        let mut slots = Vec::with_capacity(capacity);
        slots.resize_with(capacity, Slot::new);
        Arc::new(Self {
            slots: slots.into_boxed_slice(),
            capacity,
            mask: capacity - 1,
            active_epoch: CachePadded(AtomicU64::new(0)),
            write_pos: CachePadded(AtomicU64::new(0)),
            read_pos: CachePadded(AtomicU64::new(0)),
            overruns: CachePadded(AtomicU64::new(0)),
        })
    }
}

#[inline]
fn pack_frame(frame: [f32; 2]) -> u64 {
    (frame[0].to_bits() as u64) | ((frame[1].to_bits() as u64) << 32)
}

#[inline]
fn unpack_frame(bits: u64) -> [f32; 2] {
    [
        f32::from_bits(bits as u32),
        f32::from_bits((bits >> 32) as u32),
    ]
}

#[inline]
fn pcm_i16_le(sample: f32) -> [u8; 2] {
    let clamped = if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else if sample.is_nan() {
        0.0
    } else if sample.is_sign_positive() {
        1.0
    } else {
        -1.0
    };
    ((clamped * 32767.0).round() as i16).to_le_bytes()
}

fn wav_header(rate: u32, data_bytes: u32) -> [u8; 44] {
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = rate.saturating_mul(FRAME_BYTES);
    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&riff_size.to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM format tag
    hdr[22..24].copy_from_slice(&2u16.to_le_bytes()); // Stereo (2 channels)
    hdr[24..28].copy_from_slice(&rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    hdr[32..34].copy_from_slice(&(FRAME_BYTES as u16).to_le_bytes()); // Block align
    hdr[34..36].copy_from_slice(&16u16.to_le_bytes()); // Bits per sample
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    hdr
}

/// Create a linked `(Tap, Recorder)` pair with owned bounded SPSC storage.
/// Call once during audio client initialization (off the audio thread).
pub fn pair() -> (Tap, Recorder) {
    pair_with_capacity(DEFAULT_CAPACITY)
}

fn pair_with_capacity(capacity: usize) -> (Tap, Recorder) {
    let shared = Shared::new(capacity);
    let tap = Tap {
        shared: Arc::clone(&shared),
        write_pos: 0,
        cached_read: 0,
        overrun_epoch: 0,
        overrun_count: 0,
    };
    let recorder = Recorder {
        shared,
        epoch: 0,
        session: None,
    };
    (tap, recorder)
}

/// Audio-thread producer handle. `Send`, owned by the audio processor, dropped off audio.
pub struct Tap {
    shared: Arc<Shared>,
    write_pos: u64,
    cached_read: u64,
    overrun_epoch: u64,
    overrun_count: u64,
}

impl Tap {
    /// Push one stereo frame at the native audio sample rate.
    /// Wait-free: no allocations, deallocations, locks, I/O, or wake syscalls.
    #[inline]
    pub fn tick(&mut self, frame: [f32; 2]) {
        let epoch = self.shared.active_epoch.0.load(Ordering::Acquire);
        if epoch == 0 {
            return;
        }
        let w = self.write_pos;
        let cap = self.shared.capacity as u64;
        if w.wrapping_sub(self.cached_read) >= cap {
            self.cached_read = self.shared.read_pos.0.load(Ordering::Acquire);
            if w.wrapping_sub(self.cached_read) >= cap {
                if self.overrun_epoch != epoch {
                    self.overrun_epoch = epoch;
                    self.overrun_count = 1;
                } else {
                    self.overrun_count = self.overrun_count.saturating_add(1);
                }
                let packed = (epoch << 32) | self.overrun_count.min(u32::MAX as u64);
                self.shared.overruns.0.store(packed, Ordering::Release);
                return;
            }
        }
        if let Some(slot) = self.shared.slots.get((w as usize) & self.shared.mask) {
            slot.data.store(pack_frame(frame), Ordering::Relaxed);
            slot.epoch.store(epoch, Ordering::Relaxed);
            let next = w.wrapping_add(1);
            self.write_pos = next;
            self.shared.write_pos.0.store(next, Ordering::Release);
        }
    }
}

struct WriterOutcome {
    io_err: Option<String>,
    limit_hit: bool,
}

struct Session {
    epoch: u64,
    stop: Arc<AtomicBool>,
    handle: JoinHandle<WriterOutcome>,
}

/// UI-owned recording controller. Reusable across arbitrary start/stop sessions.
pub struct Recorder {
    shared: Arc<Shared>,
    epoch: u64,
    session: Option<Session>,
}

impl Recorder {
    /// Start streaming stereo 16-bit PCM WAV recording to a new file at `path`.
    /// Fails if already active, if `rate` is invalid, or if `path` already exists.
    pub fn start(&mut self, path: &Path, rate: u32) -> Result<(), String> {
        self.start_with_limit(path, rate, MAX_WAV_DATA_BYTES)
    }

    fn start_with_limit(
        &mut self,
        path: &Path,
        rate: u32,
        max_data_bytes: u32,
    ) -> Result<(), String> {
        if self.session.is_some() {
            return Err("Recording already active".into());
        }
        if rate == 0 || rate.checked_mul(FRAME_BYTES).is_none() {
            return Err(format!("Invalid sample rate: {rate}"));
        }
        if self.epoch == u32::MAX as u64 {
            return Err("Recorder session limit reached".into());
        }
        let limit = max_data_bytes.min(MAX_WAV_DATA_BYTES) & !(FRAME_BYTES - 1);

        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| format!("Failed to create recording file: {e}"))?;

        if let Err(e) = file.write_all(&wav_header(rate, 0)) {
            drop(file);
            let _ = fs::remove_file(path);
            return Err(format!("Failed to write WAV header: {e}"));
        }

        // Discard any stale frames from before this session while no writer thread exists.
        let w = self.shared.write_pos.0.load(Ordering::Acquire);
        self.shared.read_pos.0.store(w, Ordering::Release);

        let next_epoch = self.epoch + 1;
        let stop = Arc::new(AtomicBool::new(false));
        let shared = Arc::clone(&self.shared);
        let stop_worker = Arc::clone(&stop);

        let handle = match thread::Builder::new()
            .name("atlas-record".into())
            .spawn(move || run_file_writer(shared, stop_worker, file, rate, next_epoch, limit))
        {
            Ok(h) => h,
            Err(e) => {
                let _ = fs::remove_file(path);
                return Err(format!("Failed to spawn recorder thread: {e}"));
            }
        };

        self.epoch = next_epoch;
        self.shared
            .active_epoch
            .0
            .store(next_epoch, Ordering::Release);
        self.session = Some(Session {
            epoch: next_epoch,
            stop,
            handle,
        });
        Ok(())
    }

    /// Stop the active recording, drain buffered frames, finalize the WAV header,
    /// and join the writer thread. Safe even when the audio client is stopped.
    /// Returns an error if I/O failed, the WAV size limit was exceeded, or overruns occurred.
    pub fn stop(&mut self) -> Result<(), String> {
        let Some(session) = self.session.take() else {
            return Ok(());
        };

        let _ = self.shared.active_epoch.0.compare_exchange(
            session.epoch,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        session.stop.store(true, Ordering::Release);
        session.handle.thread().unpark();

        let outcome = match session.handle.join() {
            Ok(outcome) => outcome,
            Err(_) => return Err("Recorder writer thread panicked".into()),
        };

        let packed_ov = self.shared.overruns.0.load(Ordering::Acquire);
        let ov_epoch = packed_ov >> 32;
        let ov_count = if ov_epoch == session.epoch {
            packed_ov & 0xFFFF_FFFF
        } else {
            0
        };

        let mut errs = Vec::new();
        if let Some(io_err) = outcome.io_err {
            errs.push(io_err);
        }
        if outcome.limit_hit {
            errs.push("WAV size limit reached".into());
        }
        if ov_count > 0 {
            errs.push(format!("Recording overrun: {ov_count} frame(s) dropped"));
        }

        if errs.is_empty() {
            Ok(())
        } else {
            Err(errs.join("; "))
        }
    }

    /// Returns `true` while a recording session is open (between `start` and `stop`).
    pub fn active(&self) -> bool {
        self.session.is_some()
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn run_file_writer(
    shared: Arc<Shared>,
    stop: Arc<AtomicBool>,
    file: File,
    rate: u32,
    my_epoch: u64,
    max_data_bytes: u32,
) -> WriterOutcome {
    run_writer_generic(
        shared,
        stop,
        file,
        rate,
        my_epoch,
        max_data_bytes,
        |f, max_bytes| repair_file_length(f, max_bytes),
    )
}

fn repair_file_length(file: &mut File, max_data_bytes: u32) -> Option<u32> {
    let meta = file.metadata().ok()?;
    let len = meta.len();
    let raw_data = len.saturating_sub(WAV_HEADER_BYTES as u64);
    let aligned = (raw_data.min(max_data_bytes as u64) as u32) & !(FRAME_BYTES - 1);
    let target_len = WAV_HEADER_BYTES as u64 + aligned as u64;
    if len != target_len {
        let _ = file.set_len(target_len);
    }
    Some(aligned)
}

fn run_writer_generic<W, F>(
    shared: Arc<Shared>,
    stop: Arc<AtomicBool>,
    sink: W,
    rate: u32,
    my_epoch: u64,
    max_data_bytes: u32,
    repair_len: F,
) -> WriterOutcome
where
    W: Write + Seek,
    F: FnOnce(&mut W, u32) -> Option<u32>,
{
    let mut writer = BufWriter::with_capacity(IO_BUF_BYTES, sink);
    let mut read_pos = shared.read_pos.0.load(Ordering::Acquire);
    let mut data_bytes: u32 = 0;
    let mut io_err: Option<String> = None;
    let mut limit_hit = false;
    let mut chunk = [0u8; CHUNK_BYTES];

    let mut drain = |writer: &mut BufWriter<W>,
                     read_pos: &mut u64,
                     data_bytes: &mut u32,
                     io_err: &mut Option<String>,
                     limit_hit: &mut bool| {
        let w = shared.write_pos.0.load(Ordering::Acquire);
        while *read_pos != w && io_err.is_none() && !*limit_hit {
            let remaining = (max_data_bytes - *data_bytes) as usize;
            let mut out_len = 0usize;

            while *read_pos != w && out_len < chunk.len() {
                let slot = &shared.slots[(*read_pos as usize) & shared.mask];
                let slot_epoch = slot.epoch.load(Ordering::Relaxed);
                let bits = slot.data.load(Ordering::Relaxed);
                *read_pos = read_pos.wrapping_add(1);

                if slot_epoch != my_epoch {
                    continue;
                }
                if out_len >= remaining {
                    *limit_hit = true;
                    let _ = shared.active_epoch.0.compare_exchange(
                        my_epoch,
                        0,
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    );
                    break;
                }

                let [left, right] = unpack_frame(bits);
                let lb = pcm_i16_le(left);
                let rb = pcm_i16_le(right);
                chunk[out_len] = lb[0];
                chunk[out_len + 1] = lb[1];
                chunk[out_len + 2] = rb[0];
                chunk[out_len + 3] = rb[1];
                out_len += 4;
            }

            shared.read_pos.0.store(*read_pos, Ordering::Release);

            if out_len > 0 {
                match writer.write_all(&chunk[..out_len]) {
                    Ok(()) => *data_bytes += out_len as u32,
                    Err(e) => {
                        *io_err = Some(format!("WAV write failed: {e}"));
                        let _ = shared.active_epoch.0.compare_exchange(
                            my_epoch,
                            0,
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        );
                    }
                }
            }
        }
    };

    loop {
        drain(
            &mut writer,
            &mut read_pos,
            &mut data_bytes,
            &mut io_err,
            &mut limit_hit,
        );
        if io_err.is_some() || limit_hit {
            break;
        }
        if stop.load(Ordering::Acquire) {
            drain(
                &mut writer,
                &mut read_pos,
                &mut data_bytes,
                &mut io_err,
                &mut limit_hit,
            );
            break;
        }
        thread::park_timeout(POLL_INTERVAL);
    }

    if let Err(e) = writer.flush()
        && io_err.is_none()
    {
        io_err = Some(format!("WAV flush failed: {e}"));
    }

    let (mut sink, _) = writer.into_parts();

    let final_data_bytes = if io_err.is_none() {
        data_bytes
    } else {
        repair_len(&mut sink, max_data_bytes).unwrap_or(data_bytes)
    };

    let header = wav_header(rate, final_data_bytes);
    if let Err(e) = sink
        .seek(SeekFrom::Start(0))
        .and_then(|_| sink.write_all(&header))
        .and_then(|_| sink.flush())
        && io_err.is_none()
    {
        io_err = Some(format!("WAV header finalization failed: {e}"));
    }

    WriterOutcome { io_err, limit_hit }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{self, Cursor},
        path::PathBuf,
        sync::atomic::AtomicUsize,
        time::{Instant, SystemTime, UNIX_EPOCH},
    };

    static DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            let base = std::env::var_os("ATLAS_RECORD_TEST_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            let pid = std::process::id();
            let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let dir = base.join(format!("atlas-rec-{tag}-{pid}-{seq}-{nanos}"));
            fs::create_dir_all(&dir).expect("create test temp dir");
            Self(dir)
        }

        fn path(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct ParsedWav {
        rate: u32,
        frames: Vec<[i16; 2]>,
    }

    fn parse_wav(bytes: &[u8]) -> ParsedWav {
        assert!(bytes.len() >= 44, "WAV too short: {} bytes", bytes.len());
        assert_eq!(&bytes[0..4], b"RIFF");
        let riff_size = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        assert_eq!(riff_size as usize + 8, bytes.len(), "RIFF size mismatch");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(bytes[20..22].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(bytes[22..24].try_into().unwrap()), 2);
        let rate = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
        let byte_rate = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
        assert_eq!(byte_rate, rate * 4);
        assert_eq!(u16::from_le_bytes(bytes[32..34].try_into().unwrap()), 4);
        assert_eq!(u16::from_le_bytes(bytes[34..36].try_into().unwrap()), 16);
        assert_eq!(&bytes[36..40], b"data");
        let data_size = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
        assert_eq!(data_size as usize, bytes.len() - 44, "data size mismatch");
        assert_eq!(data_size % 4, 0, "data size not 4-byte frame aligned");

        let frames = bytes[44..]
            .chunks_exact(4)
            .map(|c| {
                [
                    i16::from_le_bytes([c[0], c[1]]),
                    i16::from_le_bytes([c[2], c[3]]),
                ]
            })
            .collect();
        ParsedWav { rate, frames }
    }

    fn expected_i16(x: f32) -> i16 {
        i16::from_le_bytes(pcm_i16_le(x))
    }

    #[test]
    fn types_are_send() {
        fn assert_send<T: Send>() {}
        assert_send::<Tap>();
        assert_send::<Recorder>();
    }

    #[test]
    fn no_file_created_until_start_and_idle_stop_ok() {
        let dir = TestDir::new("idle");
        let (mut tap, mut rec) = pair();
        assert!(!rec.active());
        for i in 0..256 {
            let v = (i as f32 / 256.0) * 2.0 - 1.0;
            tap.tick([v, -v]);
        }
        assert!(rec.stop().is_ok());
        assert!(!rec.active());
        let entries: Vec<_> = fs::read_dir(&dir.0).unwrap().collect();
        assert!(entries.is_empty());
    }

    #[test]
    fn synthetic_stereo_roundtrip_and_non_finite_clamping() {
        let dir = TestDir::new("roundtrip");
        let path = dir.path("stereo.wav");
        let (mut tap, mut rec) = pair();
        let rate = 48_000u32;

        rec.start(&path, rate).unwrap();
        assert!(rec.active());

        let mut input = Vec::with_capacity(4800 + 8);
        let tau = std::f32::consts::TAU;
        for i in 0..4800 {
            let t = i as f32 / rate as f32;
            let l = (tau * 440.0 * t).sin() * 0.85;
            let r = (tau * 660.0 * t).cos() * 0.72;
            input.push([l, r]);
        }
        input.extend_from_slice(&[
            [-1.0, 1.0],
            [0.0, -0.0],
            [f32::NAN, f32::INFINITY],
            [f32::NEG_INFINITY, 2.75],
            [-3.25, f32::MIN_POSITIVE],
        ]);

        for &frame in &input {
            tap.tick(frame);
        }

        rec.stop().unwrap();
        assert!(!rec.active());

        let bytes = fs::read(&path).unwrap();
        let wav = parse_wav(&bytes);
        assert_eq!(wav.rate, rate);
        assert_eq!(wav.frames.len(), input.len());

        for (idx, (&[l, r], &[wl, wr])) in input.iter().zip(&wav.frames).enumerate() {
            assert_eq!(wl, expected_i16(l), "left mismatch at frame {idx}");
            assert_eq!(wr, expected_i16(r), "right mismatch at frame {idx}");
        }
        // Explicitly check special edge frames
        let base = 4800;
        assert_eq!(wav.frames[base], [-32767, 32767]);
        assert_eq!(wav.frames[base + 1], [0, 0]);
        assert_eq!(wav.frames[base + 2], [0, 32767]);
        assert_eq!(wav.frames[base + 3], [-32767, 32767]);
        assert_eq!(wav.frames[base + 4], [-32767, 0]);
    }

    #[test]
    fn create_new_refuses_overwrite_and_rejects_bad_inputs() {
        let dir = TestDir::new("errors");
        let existing = dir.path("existing.wav");
        fs::write(&existing, b"DO-NOT-OVERWRITE").unwrap();

        let (_tap, mut rec) = pair();

        // Existing file must not be overwritten.
        assert!(rec.start(&existing, 48_000).is_err());
        assert!(!rec.active());
        assert_eq!(fs::read(&existing).unwrap(), b"DO-NOT-OVERWRITE");

        // Invalid sample rates must not create files.
        let bad0 = dir.path("rate0.wav");
        assert!(rec.start(&bad0, 0).is_err());
        assert!(!bad0.exists());
        assert!(!rec.active());

        let bad_hi = dir.path("rate_hi.wav");
        assert!(rec.start(&bad_hi, u32::MAX).is_err());
        assert!(!bad_hi.exists());
        assert!(!rec.active());

        // Missing parent directory fails cleanly.
        let missing = dir.path("no-such-dir/out.wav");
        assert!(rec.start(&missing, 48_000).is_err());
        assert!(!rec.active());
    }

    #[test]
    fn start_while_active_returns_error_without_disrupting_session() {
        let dir = TestDir::new("double_start");
        let path_a = dir.path("a.wav");
        let path_b = dir.path("b.wav");
        let (mut tap, mut rec) = pair();

        rec.start(&path_a, 44_100).unwrap();
        for i in 0..100 {
            let v = i as f32 / 100.0;
            tap.tick([v, -v]);
        }

        assert!(rec.start(&path_b, 44_100).is_err());
        assert!(!path_b.exists());
        assert!(rec.active());

        for i in 100..200 {
            let v = i as f32 / 200.0;
            tap.tick([v, -v]);
        }
        rec.stop().unwrap();

        let wav = parse_wav(&fs::read(&path_a).unwrap());
        assert_eq!(wav.rate, 44_100);
        assert_eq!(wav.frames.len(), 200);
    }

    #[test]
    fn reuse_across_multiple_sessions_and_sample_rates() {
        let dir = TestDir::new("reuse");
        let (mut tap, mut rec) = pair();
        let rates = [22_050u32, 44_100, 48_000, 96_000, 192_000];

        for (idx, &rate) in rates.iter().enumerate() {
            // Idle ticks between sessions must never leak into the next take.
            for _ in 0..128 {
                tap.tick([0.99, -0.99]);
            }

            let path = dir.path(&format!("take_{idx}.wav"));
            rec.start(&path, rate).unwrap();
            let count = 300 + idx * 173;
            let amp = (idx as f32 + 1.0) * 0.12;
            for n in 0..count {
                let s = ((n as f32 * 0.05).sin() * amp).clamp(-1.0, 1.0);
                tap.tick([s, -s * 0.5]);
            }
            rec.stop().unwrap();
            assert!(!rec.active());

            let wav = parse_wav(&fs::read(&path).unwrap());
            assert_eq!(wav.rate, rate);
            assert_eq!(wav.frames.len(), count);
            for (n, &[wl, wr]) in wav.frames.iter().enumerate() {
                let s = ((n as f32 * 0.05).sin() * amp).clamp(-1.0, 1.0);
                assert_eq!(wl, expected_i16(s));
                assert_eq!(wr, expected_i16(-s * 0.5));
            }
        }
    }

    #[test]
    fn stop_safe_when_audio_client_stopped_or_tap_dropped() {
        let dir = TestDir::new("stopped_client");
        let (tap, mut rec) = pair();

        // Session 1: Tap exists but never ticks.
        let p1 = dir.path("zero1.wav");
        rec.start(&p1, 48_000).unwrap();
        let t0 = Instant::now();
        rec.stop().unwrap();
        assert!(t0.elapsed() < Duration::from_secs(2));
        let wav1 = parse_wav(&fs::read(&p1).unwrap());
        assert_eq!(wav1.rate, 48_000);
        assert_eq!(wav1.frames.len(), 0);

        // Session 2: Tap dropped while recording is active.
        let p2 = dir.path("zero2.wav");
        rec.start(&p2, 44_100).unwrap();
        drop(tap);
        rec.stop().unwrap();
        let wav2 = parse_wav(&fs::read(&p2).unwrap());
        assert_eq!(wav2.rate, 44_100);
        assert_eq!(wav2.frames.len(), 0);
    }

    #[test]
    fn drop_recorder_finishes_and_joins_while_tap_alive_and_ticking() {
        let dir = TestDir::new("drop_live");
        let path = dir.path("dropped.wav");
        let (mut tap, mut rec) = pair();
        let keep_running = Arc::new(AtomicBool::new(true));
        let ticked = Arc::new(AtomicU64::new(0));

        let run_flag = Arc::clone(&keep_running);
        let tick_ctr = Arc::clone(&ticked);
        let audio = thread::spawn(move || {
            let mut n = 0u64;
            while run_flag.load(Ordering::Relaxed) {
                let v = ((n % 100) as f32 / 100.0) * 0.5;
                tap.tick([v, -v]);
                n += 1;
                if n % 64 == 0 {
                    tick_ctr.store(n, Ordering::Release);
                    thread::sleep(Duration::from_micros(200));
                }
            }
            // Keep tapping briefly after Recorder drop to verify zero panics/races.
            for _ in 0..500 {
                tap.tick([0.25, -0.25]);
            }
        });

        rec.start(&path, 48_000).unwrap();
        while ticked.load(Ordering::Acquire) < 512 {
            thread::sleep(Duration::from_millis(1));
        }
        // Drop Recorder while audio thread is still ticking!
        drop(rec);

        let wav = parse_wav(&fs::read(&path).unwrap());
        assert_eq!(wav.rate, 48_000);
        assert!(
            !wav.frames.is_empty(),
            "expected recorded frames before drop"
        );

        keep_running.store(false, Ordering::Relaxed);
        audio.join().unwrap();
    }

    #[test]
    fn overrun_reports_error_finalizes_valid_wav_and_allows_reuse() {
        let dir = TestDir::new("overrun");
        let (mut tap, mut rec) = pair_with_capacity(64);
        let p1 = dir.path("overrun.wav");

        rec.start(&p1, 48_000).unwrap();
        // Push far more frames synchronously than the 64-frame ring can absorb at once.
        for i in 0..20_000 {
            let v = ((i % 200) as f32 / 200.0) - 0.5;
            tap.tick([v, -v]);
        }
        let err = rec.stop().expect_err("expected overrun error");
        assert!(
            err.to_lowercase().contains("overrun"),
            "unexpected error: {err}"
        );
        assert!(!rec.active());

        // File must still be a valid finalized WAV.
        let wav1 = parse_wav(&fs::read(&p1).unwrap());
        assert_eq!(wav1.rate, 48_000);
        assert!(wav1.frames.len() < 20_000);

        // Recorder must still be cleanly reusable with no stale overrun error.
        let p2 = dir.path("clean_after_overrun.wav");
        rec.start(&p2, 48_000).unwrap();
        for i in 0..32 {
            let v = i as f32 / 32.0;
            tap.tick([v, -v]);
        }
        rec.stop().unwrap();
        let wav2 = parse_wav(&fs::read(&p2).unwrap());
        assert_eq!(wav2.frames.len(), 32);
    }

    #[test]
    fn wav_size_limit_constants_and_truncation_enforcement() {
        // Verify exact RIFF 32-bit boundary math.
        assert_eq!(MAX_WAV_DATA_BYTES % FRAME_BYTES, 0);
        assert!(36u32.checked_add(MAX_WAV_DATA_BYTES).is_some());
        assert!(
            36u32
                .checked_add(MAX_WAV_DATA_BYTES + FRAME_BYTES)
                .is_none()
        );

        let dir = TestDir::new("wav_limit");
        let (mut tap, mut rec) = pair();

        // Exact fit at limit succeeds with Ok(()).
        let exact = dir.path("exact.wav");
        rec.start_with_limit(&exact, 48_000, 40).unwrap(); // 10 frames
        for i in 0..10 {
            let v = (i as f32 + 1.0) / 10.0;
            tap.tick([v, -v]);
        }
        rec.stop().unwrap();
        let wav_exact = parse_wav(&fs::read(&exact).unwrap());
        assert_eq!(wav_exact.frames.len(), 10);

        // Exceeding limit (with unaligned limit 43 -> floored to 40) bounds file and returns Err.
        let capped = dir.path("capped.wav");
        rec.start_with_limit(&capped, 48_000, 43).unwrap();
        for i in 0..25 {
            let v = (i as f32 + 1.0) / 25.0;
            tap.tick([v, -v]);
        }
        let err = rec.stop().expect_err("expected WAV size limit error");
        assert!(err.contains("WAV size limit"), "unexpected error: {err}");
        assert!(!rec.active());

        let raw = fs::read(&capped).unwrap();
        assert_eq!(raw.len(), 44 + 40);
        let wav_capped = parse_wav(&raw);
        assert_eq!(wav_capped.frames.len(), 10);
        for i in 0..10 {
            let v = (i as f32 + 1.0) / 25.0;
            assert_eq!(wav_capped.frames[i], [expected_i16(v), expected_i16(-v)]);
        }

        // Reusable after hitting size limit.
        let after = dir.path("after_limit.wav");
        rec.start(&after, 48_000).unwrap();
        tap.tick([0.5, -0.5]);
        rec.stop().unwrap();
        let wav_after = parse_wav(&fs::read(&after).unwrap());
        assert_eq!(
            wav_after.frames,
            vec![[expected_i16(0.5), expected_i16(-0.5)]]
        );
    }

    #[test]
    fn concurrent_rapid_start_stop_race_and_epoch_isolation() {
        let dir = TestDir::new("race");
        let (mut tap, mut rec) = pair();
        let running = Arc::new(AtomicBool::new(true));
        let run_flag = Arc::clone(&running);

        // Audio producer continuously emits a strictly increasing ramp wrapped in (-1, 1).
        let producer = thread::spawn(move || {
            let mut seq = 0u32;
            while run_flag.load(Ordering::Relaxed) {
                // Encode low 14 bits on L and next 14 bits on R as exact i16-surviving values.
                let lo = (seq & 0x3FFF) as f32 / 32767.0;
                let hi = ((seq >> 14) & 0x3FFF) as f32 / 32767.0;
                tap.tick([lo, hi]);
                seq = seq.wrapping_add(1);
                if seq % 128 == 0 {
                    thread::sleep(Duration::from_micros(50));
                }
            }
        });

        for k in 0..20 {
            let path = dir.path(&format!("race_{k}.wav"));
            rec.start(&path, 48_000).unwrap();
            thread::sleep(Duration::from_millis(4));
            rec.stop().unwrap();

            let wav = parse_wav(&fs::read(&path).unwrap());
            assert_eq!(wav.rate, 48_000);
            // Every consecutive frame within a take must have strictly contiguous sequence numbers.
            let mut prev: Option<u32> = None;
            for &[l, r] in &wav.frames {
                let s = (l as u32) | ((r as u32) << 14);
                if let Some(p) = prev {
                    assert_eq!(
                        s,
                        (p + 1) & 0x0FFF_FFFF,
                        "non-contiguous or stale frame in take {k}: prev={p}, cur={s}"
                    );
                }
                prev = Some(s);
            }
        }

        running.store(false, Ordering::Relaxed);
        producer.join().unwrap();
    }

    struct FailingSink {
        inner: Cursor<Vec<u8>>,
        fail_after: usize,
        written_total: usize,
    }

    impl FailingSink {
        fn new(fail_after: usize) -> Self {
            let mut v = vec![0u8; 44];
            v.copy_from_slice(&wav_header(48_000, 0));
            let mut inner = Cursor::new(v);
            inner.set_position(44);
            Self {
                inner,
                fail_after,
                written_total: 0,
            }
        }
    }

    impl Write for FailingSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            // Allow header seek-back write at offset 0.
            if self.inner.position() == 0 {
                return self.inner.write(buf);
            }
            if self.written_total >= self.fail_after {
                return Err(io::Error::new(
                    io::ErrorKind::StorageFull,
                    "simulated ENOSPC",
                ));
            }
            let allow = (self.fail_after - self.written_total).min(buf.len());
            let n = self.inner.write(&buf[..allow])?;
            self.written_total += n;
            Ok(n)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.inner.flush()
        }
    }

    impl Seek for FailingSink {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    #[test]
    fn mid_stream_io_error_surfaces_and_disarms_active_epoch() {
        let shared = Shared::new(32_768);
        let stop = Arc::new(AtomicBool::new(false));
        let epoch = 1u64;
        shared.active_epoch.0.store(epoch, Ordering::Release);

        // Pre-fill 20,000 frames (80,000 bytes > IO_BUF_BYTES=65,536) so BufWriter
        // flushes mid-stream without waiting for `stop`; sink fails after 16 bytes (4 frames).
        for i in 0..20_000u64 {
            let slot = &shared.slots[i as usize];
            slot.data.store(pack_frame([0.5, -0.5]), Ordering::Relaxed);
            slot.epoch.store(epoch, Ordering::Relaxed);
        }
        shared.write_pos.0.store(20_000, Ordering::Release);

        let sink = FailingSink::new(16);
        let repaired_wav = Arc::new(std::sync::Mutex::new(Vec::new()));
        let repaired_clone = Arc::clone(&repaired_wav);

        let outcome = run_writer_generic(
            Arc::clone(&shared),
            stop,
            sink,
            48_000,
            epoch,
            MAX_WAV_DATA_BYTES,
            move |s, max_b| {
                let raw = s.inner.get_ref().len().saturating_sub(44) as u64;
                let aligned = (raw.min(max_b as u64) as u32) & !3;
                s.inner.get_mut().truncate(44 + aligned as usize);
                *repaired_clone.lock().unwrap() = s.inner.get_ref().clone();
                Some(aligned)
            },
        );

        assert!(
            outcome
                .io_err
                .as_deref()
                .is_some_and(|e| e.contains("simulated ENOSPC")),
            "expected simulated ENOSPC error, got {:?}",
            outcome.io_err
        );
        assert_eq!(
            shared.active_epoch.0.load(Ordering::Acquire),
            0,
            "writer must disarm active_epoch on I/O failure"
        );
        assert_eq!(repaired_wav.lock().unwrap().len(), 44 + 16);
    }

    #[test]
    fn flush_time_io_error_surfaces_on_stop() {
        let shared = Shared::new(256);
        let stop = Arc::new(AtomicBool::new(true));
        let epoch = 1u64;
        shared.active_epoch.0.store(epoch, Ordering::Release);

        // 20 frames (80 bytes < IO_BUF_BYTES) hit FailingSink during final flush on stop.
        for i in 0..20u64 {
            let slot = &shared.slots[i as usize];
            slot.data
                .store(pack_frame([0.25, -0.25]), Ordering::Relaxed);
            slot.epoch.store(epoch, Ordering::Relaxed);
        }
        shared.write_pos.0.store(20, Ordering::Release);

        let sink = FailingSink::new(12);
        let outcome = run_writer_generic(
            Arc::clone(&shared),
            stop,
            sink,
            48_000,
            epoch,
            MAX_WAV_DATA_BYTES,
            |s, max_b| {
                let raw = s.inner.get_ref().len().saturating_sub(44) as u64;
                Some((raw.min(max_b as u64) as u32) & !3)
            },
        );

        assert!(
            outcome
                .io_err
                .as_deref()
                .is_some_and(|e| e.contains("simulated ENOSPC")),
            "expected flush ENOSPC error, got {:?}",
            outcome.io_err
        );
    }
}
