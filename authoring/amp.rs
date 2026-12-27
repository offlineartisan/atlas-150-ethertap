use crate::rate_bridge::StereoAmp;
pub struct Preamp(Option<Box<StereoAmp>>);
impl Preamp {
    pub fn new(text: Option<&str>, rate: f32) -> Result<Self, String> {
        Ok(Self(
            text.map(|t| StereoAmp::new(t, rate).map(Box::new))
                .transpose()?,
        ))
    }
    pub fn latency(&self) -> usize {
        self.0.as_ref().map_or(0, |a| a.latency_frames())
    }
    pub fn tick(&mut self, frame: [f32; 2]) -> [f32; 2] {
        self.0.as_mut().map_or(frame, |amp| amp.tick(frame))
    }
}
pub fn validate(text: &str) -> Result<(), String> {
    Preamp::new(Some(text), 48000.)
        .map(|_| ())
        .map_err(|_| "Unsupported NAM".to_string())
}
