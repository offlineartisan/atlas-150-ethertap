pub struct Preamp;
impl Preamp {
    pub fn new(_: Option<&str>, _: f32) -> Result<Self, String> {
        Ok(Self)
    }
    pub fn latency(&self) -> usize {
        0
    }
    #[inline]
    pub fn tick(&mut self, frame: [f32; 2]) -> [f32; 2] {
        frame
    }
}
pub fn validate(_: &str) -> Result<(), String> {
    Err("No model slot".into())
}
