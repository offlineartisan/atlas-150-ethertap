use gedk::audio_controls::ControlModel;

pub const RATE: usize = 24000;
pub const LEN: usize = RATE * 2;
#[derive(Clone)]
pub struct Patch {
    pub knobs: [f32; 4],
    pub note: u8,
    pub model: ControlModel,
    pub wave: Vec<f32>,
}

#[derive(Default)]
pub struct Take {
    pub samples: Vec<f32>,
    pub info: String,
    pub midi: Vec<(u32, u8, u8, u32)>, // offset in samples, key, velocity, duration in samples
}
