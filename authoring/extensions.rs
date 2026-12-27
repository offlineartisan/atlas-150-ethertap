//! File-backed DSP. Only the matching modules are compiled into each panel.
//! Encoded data is self-contained. Project restore never follows file paths.
use crate::stereo::{Frame, Setting};
use std::{path::Path, sync::Arc};
pub const MAX_BYTES: usize = (128 << 20) + 9;
const MAGIC: &[u8; 4] = b"ATX1";
pub fn tagged(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC) || bytes.starts_with(b"ATX2")
}
pub fn button(id: usize) -> Option<&'static str> {
    Some(match id {
        8 | 24 | 25 | 47 | 81 | 83 | 88 | 110 | 138 => "Bank",
        10 | 11 | 19 | 20 | 22 | 31 | 50 | 62 | 77 | 140 => "DX7",
        5 | 21 | 94 => "Model",
        26 | 71 | 116 | 118 | 142 => "Table",
        4 | 13 | 27 | 34 | 36 | 41 | 54 | 87 | 121 | 129 | 130 | 131 | 137 => "IR",
        id if tunable(id) => "Tuning",
        _ => return None,
    })
}
fn tunable(id: usize) -> bool {
    matches!(
        id,
        1 | 2
            | 6
            | 9
            | 10
            | 11
            | 12
            | 14
            | 19
            | 20
            | 22
            | 23
            | 26
            | 28
            | 31
            | 32
            | 35
            | 37
            | 38
            | 46
            | 50
            | 56
            | 59
            | 62
            | 64
            | 69
            | 70
            | 71
            | 72
            | 73
            | 77
            | 80
            | 91
            | 93
            | 95
            | 96
            | 101
            | 102
            | 103
            | 104
            | 105
            | 106
            | 107
            | 108
            | 109
            | 116
            | 117
            | 118
            | 119
            | 140
            | 142
            | 143
            | 145
            | 146
    )
}
pub fn filter(id: usize, combined: bool) -> &'static str {
    match (button(id), combined) {
        (Some("Bank"), true) if matches!(id, 88 | 110) => {
            "--file-filter=Sample or SFZ | *.wav *.WAV *.aif *.aiff *.AIFF *.AIF *.sfz *.SFZ"
        }
        (Some("Bank"), false) if matches!(id, 88 | 110) => "--file-filter=SFZ | *.sfz *.SFZ",
        (Some("Bank"), true) => {
            "--file-filter=Sample or bank | *.wav *.WAV *.aif *.aiff *.AIFF *.AIF *.sfz *.SFZ *.sf2 *.SF2"
        }
        (Some("Bank"), false) => "--file-filter=Sampler bank | *.sfz *.SFZ *.sf2 *.SF2",
        (Some("DX7"), _) if id == 10 => {
            "--file-filter=OPL, DX7 or tuning | *.opli *.OPLI *.wopl *.WOPL *.syx *.SYX *.scl *.SCL *.kbm *.KBM"
        }
        (Some("DX7"), _) => "--file-filter=DX7 or tuning | *.syx *.SYX *.scl *.SCL *.kbm *.KBM",
        (Some("Model"), _) if id == 21 => "--file-filter=GuitarML | *.json *.JSON",
        (Some("Model"), _) => {
            "--file-filter=Model or impulse | *.json *.JSON *.wav *.WAV *.aif *.aiff *.AIFF *.AIF"
        }
        (Some("Tuning"), true) if id == 96 => {
            "--file-filter=Audio or tuning | *.wav *.WAV *.aif *.aiff *.AIF *.AIFF *.scl *.SCL *.kbm *.KBM"
        }
        (Some("Tuning"), _) => "--file-filter=Scala scale or mapping | *.scl *.SCL *.kbm *.KBM",
        (Some("Table"), _) => {
            "--file-filter=Wavetable or tuning | *.scl *.SCL *.kbm *.KBM *.wt *.WT *.wav *.WAV *.aif *.aiff *.AIFF *.AIF"
        }
        (Some("IR"), _) if matches!(id, 4 | 13 | 27 | 34) => {
            "--file-filter=NAM or impulse | *.nam *.NAM *.wav *.WAV *.aif *.aiff *.AIFF *.AIF"
        }
        _ => "--file-filter=Audio | *.wav *.WAV *.aif *.aiff *.AIFF *.AIF",
    }
}
pub fn accepts(id: usize, path: &Path) -> bool {
    tag(id, path).is_some()
}
fn tag(id: usize, path: &Path) -> Option<u8> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match (button(id)?, ext.as_str()) {
        (_, "scl" | "kbm") if tunable(id) => Some(7),
        ("Bank", "sfz") => Some(1),
        ("Bank", "sf2") if !matches!(id, 88 | 110) => Some(2),
        ("DX7", "wopl" | "opli") if id == 10 => Some(8),
        ("DX7", "syx") => Some(3),
        ("Model", "json") => Some(4),
        ("IR" | "Model", "wav" | "aif" | "aiff") if id != 21 => Some(5),
        ("Table", "wt" | "wav" | "aiff" | "aif") => Some(6),
        _ => None,
    }
}
pub trait Player: Send {
    fn select(&mut self, _index: usize) {}
    fn install(&self, _live: &mut crate::live::Live) {}
    fn update(&mut self, s: &mut Setting);
    fn midi(&mut self, _msg: [u8; 3]) {}
    fn reset(&mut self) {}
    fn tick(&mut self, input: Frame) -> Frame {
        input
    }
}
trait Asset: Send + Sync {
    fn count(&self) -> usize {
        0
    }
    fn name(&self, _i: usize) -> String {
        self.title()
    }
    fn initial(&self) -> usize {
        0
    }
    fn prepare(&self, id: usize, rate: f32) -> Result<Box<dyn Player>, String>;
    fn title(&self) -> String;
    fn encode(&self) -> Vec<u8>;
}
#[derive(Clone)]
pub struct File {
    id: usize,
    kind: u8,
    asset: Arc<dyn Asset>,
    selected: Option<usize>,
}
pub struct Prepared {
    pub kind: u8,
    pub engine: Box<dyn Player>,
    selected: Option<usize>,
}
impl Prepared {
    pub fn reset(&mut self) {
        self.engine.reset();
        if let Some(index) = self.selected {
            self.engine.select(index)
        }
    }
}
impl File {
    pub fn selected(&self) -> Option<usize> {
        self.selected
    }
    pub fn programs(&self) -> usize {
        self.asset.count()
    }
    pub fn program(&self) -> usize {
        self.selected.unwrap_or_else(|| self.asset.initial())
    }
    pub fn caption(&self) -> String {
        format!(
            "{} · {}",
            self.program() + 1,
            self.asset.name(self.program())
        )
    }
    pub fn select(&mut self, n: usize) -> Result<(), String> {
        if n >= self.programs() {
            return Err("Invalid program".into());
        }
        self.selected = Some(n);
        Ok(())
    }
    pub fn step(&mut self, by: i32) {
        if self.programs() > 0 {
            let _ = self.select(
                (self.program() as i64 + by as i64).rem_euclid(self.programs() as i64) as usize,
            );
        }
    }
    /// Original document for the GEDK wavetable and impulse previews.
    pub fn preview(&self) -> Option<Vec<u8>> {
        matches!(self.kind, 5 | 6).then(|| self.asset.encode())
    }
    pub fn kind(&self) -> u8 {
        self.kind
    }
    pub fn open(id: usize, path: &Path) -> Result<Self, String> {
        let kind = tag(id, path).ok_or("Unsupported file type")?;
        let stat = path.metadata().map_err(|e| e.to_string())?;
        if !stat.is_file() || stat.len() == 0 || stat.len() > (MAX_BYTES - 5) as u64 {
            return Err("Select a regular file up to 128 MiB".into());
        }
        let asset = load(id, kind, Some(path), &[])?;
        Ok(Self {
            id,
            kind,
            asset,
            selected: None,
        })
    }
    pub fn decode(id: usize, bytes: &[u8]) -> Result<Self, String> {
        if !tagged(bytes) || bytes.len() <= 5 || bytes.len() > MAX_BYTES {
            return Err("Invalid Atlas media".into());
        }
        let kind = bytes[4];
        let ext = match kind {
            1 => "file.sfz",
            2 => "file.sf2",
            3 => "file.syx",
            4 => "file.json",
            5 => "file.wav",
            6 => "file.wt",
            7 => "file.scl",
            8 => "file.opli",
            _ => return Err("Unknown format".into()),
        };
        if tag(id, Path::new(ext)) != Some(kind) {
            return Err("Wrong device".into());
        }
        let has_program = bytes.starts_with(b"ATX2");
        let start = if has_program { 9 } else { 5 };
        if bytes.len() <= start || bytes.len() - start > 128 << 20 {
            return Err("Invalid payload".into());
        }
        let mut result = Self {
            id,
            kind,
            asset: load(id, kind, None, &bytes[start..])?,
            selected: None,
        };
        if has_program {
            result.select(u32::from_le_bytes(bytes[5..9].try_into().unwrap()) as usize)?
        }
        Ok(result)
    }
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = self.asset.encode();
        if let Some(i) = self.selected {
            bytes.splice(
                ..0,
                b"ATX2"
                    .iter()
                    .copied()
                    .chain([self.kind])
                    .chain((i as u32).to_le_bytes()),
            );
        } else {
            bytes.splice(..0, MAGIC.iter().copied().chain([self.kind]));
        }
        bytes
    }
    pub fn title(&self) -> String {
        self.asset.title()
    }
    pub fn instrument(&self) -> bool {
        matches!(self.kind, 1..=3 | 8)
    }
    pub fn prepare(&self, rate: f32) -> Result<Prepared, String> {
        if !(8000.0..=384000.0).contains(&rate) {
            return Err("Invalid sample rate".into());
        }
        let mut engine = self.asset.prepare(self.id, rate)?;
        if let Some(i) = self.selected {
            engine.select(i)
        }
        Ok(Prepared {
            kind: self.kind,
            engine,
            selected: self.selected,
        })
    }
}
#[allow(unused_macros)]
macro_rules! adapter {
    ($m:ident $(,$bank:ident)?) => {
        impl Player for crate::$m::Player {
            $(fn select(&mut self,i:usize){crate::$bank::Player::select_program(self,i)})?
            fn update(&mut self, s: &mut Setting) {
                self.update(s.patch.knobs, s.patch.note, s.bpm)
            }
            fn midi(&mut self, msg: [u8; 3]) {
                self.midi(msg)
            }
            fn tick(&mut self, x: Frame) -> Frame {
                self.tick(x)
            }
            fn reset(&mut self) {
                self.reset()
            }
        }
    };
}
#[allow(unused_macros)]
macro_rules! asset {
    ($m:ident $(,$bank:ident)?) => {
        impl Asset for crate::$m::File {
            $(fn count(&self)->usize{crate::$bank::File::program_count(self)}
              fn name(&self,i:usize)->String{crate::$bank::File::program_name(self,i)}
              fn initial(&self)->usize{crate::$bank::File::initial_program(self)})?
            fn prepare(&self, id: usize, rate: f32) -> Result<Box<dyn Player>, String> {
                Ok(Box::new(self.prepare(id, rate)?))
            }
            fn title(&self) -> String {
                self.title()
            }
            fn encode(&self) -> Vec<u8> {
                self.encode()
            }
        }
    };
}
#[allow(unused_macros)]
macro_rules! register {
    ($m:ident,$tag:literal, $kind:ident,$id:ident,$path:ident,$bytes:ident) => {
        if $kind == $tag {
            let f = match $path {
                Some(p) => crate::$m::File::open($id, p)?,
                None => crate::$m::File::decode($id, $bytes)?,
            };
            return Ok(Arc::new(f));
        }
    };
}
adapter!(opl, opl);
asset!(opl, opl);
adapter!(sfz);
adapter!(sf2, sf2);
adapter!(fm_bank, fm_bank);
adapter!(guitar_ml);
asset!(sfz);
asset!(sf2, sf2);
asset!(fm_bank, fm_bank);
asset!(guitar_ml);
asset!(convolution);
asset!(wave_file);
asset!(scala);
#[allow(unused_variables)]
fn load(id: usize, kind: u8, path: Option<&Path>, bytes: &[u8]) -> Result<Arc<dyn Asset>, String> {
    register!(opl, 8, kind, id, path, bytes);
    register!(sfz, 1, kind, id, path, bytes);
    register!(sf2, 2, kind, id, path, bytes);
    register!(fm_bank, 3, kind, id, path, bytes);
    register!(guitar_ml, 4, kind, id, path, bytes);
    register!(convolution, 5, kind, id, path, bytes);
    register!(wave_file, 6, kind, id, path, bytes);
    register!(scala, 7, kind, id, path, bytes);
    Err("Unsupported device media".into())
}
pub fn read_limited(path: &Path, max: usize) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut data = vec![];
    std::fs::File::open(path)
        .and_then(|f| f.take(max as u64 + 1).read_to_end(&mut data))
        .map_err(|e| e.to_string())?;
    if data.len() > max {
        return Err("File too large".into());
    }
    Ok(data)
}
