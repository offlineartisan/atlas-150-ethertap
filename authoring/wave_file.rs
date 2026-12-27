//! Interpolate between adjacent cycles in an imported GEDK wavetable.
//! Phase-wrap inside each source frame, even when its size differs from the oscillator.
use crate::{extensions, stereo::Setting};
use gedk::prelude::Wavetable;
use std::{path::Path, sync::Arc};
const LIMIT: usize = 16 << 20;
#[derive(Clone)]
pub struct File {
    table: Wavetable,
    raw: Arc<Vec<u8>>,
}
impl File {
    pub fn open(id: usize, p: &Path) -> Result<Self, String> {
        Self::decode(id, &extensions::read_limited(p, LIMIT)?)
    }
    pub fn decode(_: usize, b: &[u8]) -> Result<Self, String> {
        if b.len() > LIMIT {
            return Err("Table exceeds 16 MiB".into());
        }
        let table = Wavetable::decode("User table", b)?;
        Ok(Self {
            table,
            raw: Arc::new(b.to_vec()),
        })
    }
    pub fn encode(&self) -> Vec<u8> {
        self.raw.as_ref().clone()
    }
    pub fn title(&self) -> String {
        format!("{} cycles", self.table.frames())
    }
    pub fn prepare(&self, _: usize, _: f32) -> Result<Player, String> {
        Ok(Player(self.table.clone()))
    }
}
pub struct Player(Wavetable);
impl extensions::Player for Player {
    fn update(&mut self, s: &mut Setting) {
        let wave = &mut s.patch.wave;
        let pos = (self.0.frames() - 1) as f32 * s.depth.clamp(0., 1.);
        let a = self.0.frame(pos as usize);
        let b = self.0.frame((pos as usize + 1).min(self.0.frames() - 1));
        let scale = a.len() as f64 / wave.len().max(1) as f64;
        for (j, y) in wave.iter_mut().enumerate() {
            let x = j as f64 * scale;
            let i = (x as usize).min(a.len() - 1);
            let k = (i + 1) % a.len();
            let at = |f: &[f32]| f[i] + (f[k] - f[i]) * x.fract() as f32;
            let v = at(a) + (at(b) - at(a)) * pos.fract();
            *y = if v.is_finite() { v.clamp(-1., 1.) } else { 0. };
        }
    }
}
