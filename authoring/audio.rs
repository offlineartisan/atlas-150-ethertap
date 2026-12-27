//! Stereo sources and offline bounces. No filesystem access from the live graph.
use crate::{
    common::{LEN, RATE},
    device::*,
    stereo::{self, Frame, PREVIEW, Rack, Samples, Setting},
};
use gedk::prelude::{ImpulseResponse, Wavetable};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

pub struct Source {
    samples: Samples,
    rate: u32,
    // 24 kHz mono copy for the legacy graph analysis API only.
    thumbnail: Vec<f32>,
    file: bool,
    pub cache_id: Option<u64>,
}
pub type Clip = Arc<Source>;
impl std::ops::Deref for Source {
    type Target = [f32];
    fn deref(&self) -> &Self::Target {
        &self.thumbnail
    }
}
impl Source {
    fn new(samples: Samples, rate: u32, file: bool, cache_id: Option<u64>) -> Clip {
        let thumbnail = (0..LEN)
            .map(|i| {
                let j = i * rate as usize / RATE;
                samples.get(j).map_or(0., |f| (f[0] + f[1]) * 0.5)
            })
            .collect();
        Arc::new(Self {
            samples,
            rate,
            thumbnail,
            file,
            cache_id,
        })
    }
    pub fn at(&self, rate: u32) -> Result<Samples, String> {
        crate::clip_io::resample(&self.samples, self.rate as f32, rate as f32)
    }
    pub fn populate(&self, model: &mut gedk::audio_controls::ControlModel) {
        if self.file {
            crate::clip_io::populate(model, &self.samples, self.rate as f32);
        }
    }
}
pub fn demo(variant: usize, key: u8) -> Clip {
    Source::new(
        stereo::signal(variant, key, PREVIEW as f32),
        PREVIEW as u32,
        false,
        None,
    )
}
pub fn from_file(path: &Path) -> Result<Clip, String> {
    use std::io::Read;
    let limit = 64 * 1024 * 1024;
    let mut raw = Vec::new();
    fs::File::open(path)
        .map_err(|_| "Read failed")?
        .take(limit + 1)
        .read_to_end(&mut raw)
        .map_err(|_| "Read failed")?;
    if raw.len() as u64 > limit {
        return Err("File over 64 MiB".into());
    }
    file_data(&raw, None)
}
pub fn file_data(raw: &[u8], known: Option<u64>) -> Result<Clip, String> {
    let (samples, rate) = crate::clip_io::read_clip(raw)?;
    Ok(Source::new(
        samples,
        rate.round() as u32,
        true,
        known.or_else(|| crate::shelf::put(raw)),
    ))
}
pub fn cycle(w: &Wavetable, pos: f32) -> Vec<f32> {
    let at = pos * (w.frames() - 1) as f32;
    let i = at as usize;
    w.frame(i)
        .iter()
        .zip(w.frame((i + 1).min(w.frames() - 1)))
        .map(|(&a, &b)| a + (b - a) * at.fract())
        .collect()
}
pub fn spaces() -> Vec<ImpulseResponse> {
    let names = if matches!(ID, 4 | 5 | 13 | 27 | 34 | 94) {
        ["Open back", "Twin cone", "Closed stack"]
    } else {
        ["Glass booth", "Live room", "Deep vault"]
    };
    names
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            ImpulseResponse::new(
                if matches!(ID, 34 | 87 | 121) && i == 0 {
                    "No impulse"
                } else {
                    name
                },
                vec![stereo::impulse(ID, i)],
                24000.,
            )
            .unwrap()
        })
        .collect()
}
#[derive(Clone)]
pub struct Job {
    pub extra: Option<Arc<crate::extensions::File>>,
    pub settings: Setting,
    pub input: Clip,
    pub model: Option<Arc<String>>,
}
pub struct Graph {
    pub rack: Rack,
    amp: Preamp,
    delay: Vec<Frame>,
    delay_pos: usize,
    pub pitch: Option<u8>,
}
impl Graph {
    pub fn new(job: &Job, rate: u32) -> Result<Box<Self>, String> {
        let clip = job.input.at(rate)?;
        let amp = Preamp::new(job.model.as_deref().map(String::as_str), rate as f32)?;
        let mut rack = Rack::new(
            ID,
            rate as f32,
            Box::new(job.settings.clone()),
            clip,
            ROLE == "ir",
        );
        if let Some(f) = &job.extra {
            rack.attach(Some(f.prepare(rate as f32)?));
            rack.update();
        }
        let mut g = Box::new(Self {
            delay: vec![[0.; 2]; stereo::latency(ID, rate as f32) + amp.latency()],
            delay_pos: 0,
            rack,
            amp,
            pitch: None,
        });
        if (matches!(ROLE, "synth" | "wave")
            || ID == 96
            || job.extra.as_ref().is_some_and(|f| f.instrument()))
            && !job.settings.external
        {
            g.note(job.settings.patch.note)
        }
        Ok(g)
    }
    pub fn note(&mut self, key: u8) {
        self.release();
        self.rack.midi([0x90, key, 105]);
        self.pitch = Some(key);
    }
    pub fn release(&mut self) {
        if let Some(n) = self.pitch.take() {
            self.rack.midi([0x80, n, 0])
        }
    }
    #[inline]
    pub fn tick(&mut self, input: Frame) -> Frame {
        let x = if self.rack.settings.external {
            input
        } else {
            self.rack.frame()
        };
        let y = self.amp.tick(x);
        let dry = if self.delay.is_empty() {
            x
        } else {
            let f = std::mem::replace(&mut self.delay[self.delay_pos], x);
            self.delay_pos = (self.delay_pos + 1) % self.delay.len();
            f
        };
        self.rack.tick(dry, y)
    }
}
pub type Events = Vec<(u32, [u8; 3])>;
pub struct Output {
    pub spectrum: Option<Vec<f32>>,
    pub clip: Vec<Frame>,
    pub peaks: Vec<Frame>,
    pub peak: f32,
    pub midi: Events,
    pub info: String,
    pub bpm: f32,
}
pub fn peaks(clip: &[Frame]) -> Vec<Frame> {
    clip.chunks(clip.len().div_ceil(240).max(1))
        .map(|group| {
            group.iter().fold([0f32; 2], |a, x| {
                [a[0].max(x[0].abs()), a[1].max(x[1].abs())]
            })
        })
        .collect()
}
impl Job {
    pub fn render(&self) -> Result<Output, String> {
        let mut graph = Graph::new(self, PREVIEW as u32)?;
        let frames = (PREVIEW as f32 * 240. / self.settings.bpm) as usize;
        let mut midi = vec![];
        let mut clip = Vec::with_capacity(frames);
        for i in 0..frames {
            if i == frames * 7 / 8 {
                graph.release()
            }
            clip.push(graph.tick([0.; 2]));
            for _ in 0..128 {
                let Some(msg) = graph.rack.pop_midi() else {
                    break;
                };
                midi.push((i as u32, msg));
            }
        }
        let peak = clip.iter().flatten().map(|x| x.abs()).fold(0., f32::max);
        let info = if self.settings.external {
            "Live in · L / R".into()
        } else if !midi.is_empty() {
            format!("{} events", midi.len())
        } else {
            "Stereo · L / R".into()
        };
        Ok(Output {
            spectrum: crate::device::spectrum(&graph.rack.live).map(|a| a.to_vec()),
            peak,
            peaks: peaks(&clip),
            clip,
            midi,
            info,
            bpm: self.settings.bpm,
        })
    }
    pub fn export(&self, midi: bool) -> Result<(), String> {
        if midi {
            let out = self.render()?;
            if out.midi.is_empty() {
                return Err("No MIDI events".into());
            }
            write_export("mid", &smf(&out.midi, out.bpm)).map_err(|_| "Save failed")?;
        } else {
            let rate = if self.input.file {
                self.input.rate
            } else {
                PREVIEW as u32
            };
            let mut graph = Graph::new(self, rate)?;
            let len = if self.input.file {
                graph.rack.clip.len()
            } else {
                (rate as f32 * 240. / self.settings.bpm) as usize
            };
            let file = fs::File::create_new(export_path("wav").map_err(|_| "Folder error")?)
                .map_err(|_| "Save failed")?;
            let mut file = io::BufWriter::new(file);
            file.write_all(&header(len, rate))
                .map_err(|_| "Write failed")?;
            for i in 0..len {
                if i == len * 7 / 8 {
                    graph.release()
                }
                for x in graph.tick([0.; 2]) {
                    file.write_all(&pcm(x)).map_err(|_| "Write failed")?;
                }
            }
            file.flush().map_err(|_| "Write failed")?;
        }
        Ok(())
    }
}
fn header(frames: usize, rate: u32) -> Vec<u8> {
    let n = frames as u32 * 4;
    let mut out = b"RIFF".to_vec();
    out.extend((36 + n).to_le_bytes());
    out.extend(b"WAVEfmt \x10\0\0\0\x01\0\x02\0");
    out.extend(rate.to_le_bytes());
    out.extend((rate * 4).to_le_bytes());
    out.extend(b"\x04\0\x10\0data");
    out.extend(n.to_le_bytes());
    out
}
fn pcm(x: f32) -> [u8; 2] {
    ((x.clamp(-1., 1.) * 32767.).round() as i16).to_le_bytes()
}
pub fn wav(samples: &[Frame]) -> Vec<u8> {
    let mut out = header(samples.len(), PREVIEW as u32);
    for &v in samples.iter().flatten() {
        out.extend(pcm(v))
    }
    out
}
pub fn smf(events: &[(u32, [u8; 3])], bpm: f32) -> Vec<u8> {
    fn vlq(buf: &mut Vec<u8>, v: u32) {
        if v > 127 {
            vlq(buf, v >> 7);
            *buf.last_mut().unwrap() |= 128;
        }
        buf.push((v & 127) as u8);
    }
    let tempo = (60_000_000. / bpm).round() as u32;
    let mut track = vec![0, 0xff, 0x51, 3];
    track.extend(&tempo.to_be_bytes()[1..]);
    let mut prev = 0;
    let mut held = [[false; 128]; 16];
    for &(at, [status, a, b]) in events {
        if !(0x80..0xf0).contains(&status) {
            continue;
        }
        let t = ((at as f64 * 480. * bpm as f64 / (60. * PREVIEW as f64)).round() as u32).max(prev);
        let a = a & 127;
        let b = b & 127;
        vlq(&mut track, t - prev);
        prev = t;
        track.extend([status, a]);
        if !matches!(status >> 4, 12 | 13) {
            track.push(b)
        }
        if matches!(status >> 4, 8 | 9) {
            held[(status & 15) as usize][a as usize] = status >> 4 == 9 && b > 0
        }
    }
    for (ch, set) in held.iter().enumerate() {
        for (key, x) in set.iter().enumerate() {
            if *x {
                vlq(&mut track, 1920u32.saturating_sub(prev));
                prev = 1920;
                track.extend([0x80 + ch as u8, key as u8, 0]);
            }
        }
    }
    track.extend([0, 255, 47, 0]);
    let mut data = b"MThd\0\0\0\x06\0\0\0\x01\x01\xe0MTrk".to_vec();
    data.extend((track.len() as u32).to_be_bytes());
    data.extend(track);
    data
}
pub fn export_path(ext: &str) -> io::Result<PathBuf> {
    let folder = std::env::var_os("ATLAS_OUTPUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join("Music/VST3 Atlas")
        });
    fs::create_dir_all(&folder)?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    Ok(folder.join(format!("{}-{stamp}.{ext}", env!("CARGO_PKG_NAME"))))
}
pub fn write_export(ext: &str, bytes: &[u8]) -> io::Result<PathBuf> {
    let path = export_path(ext)?;
    fs::File::create_new(&path)?.write_all(bytes)?;
    Ok(path)
}
