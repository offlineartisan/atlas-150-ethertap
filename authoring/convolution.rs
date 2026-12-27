//! Zero-latency stereo FIR. A direct head covers two blocks while the tail
//! takes staggered frequency-domain dot products over the previous blocks.
use crate::{
    clip_io, extensions,
    stereo::{Frame, Samples, Setting},
};
use std::{path::Path, sync::Arc};
const BLOCK: usize = 128;
const N: usize = 2 * BLOCK;
const LIMIT: usize = 196608;
#[derive(Clone)]
pub struct File {
    samples: Samples,
    rate: f32,
    raw: Arc<Vec<u8>>,
}
impl File {
    pub fn open(id: usize, path: &Path) -> Result<Self, String> {
        Self::decode(id, &extensions::read_limited(path, 8 << 20)?)
    }
    pub fn decode(_: usize, bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > 8 << 20 {
            return Err("IR exceeds 8 MiB".into());
        }
        let (samples, rate) = clip_io::read_clip(bytes)?;
        if samples.iter().flatten().any(|s| !s.is_finite()) {
            return Err("Invalid impulse".into());
        }
        Ok(Self {
            samples,
            rate,
            raw: Arc::new(bytes.to_vec()),
        })
    }
    pub fn encode(&self) -> Vec<u8> {
        self.raw.as_ref().clone()
    }
    pub fn title(&self) -> String {
        format!("{:.0} ms IR", self.samples.len() as f32 * 1000. / self.rate)
    }
    pub fn prepare(&self, _: usize, rate: f32) -> Result<Player, String> {
        if (self.samples.len() as f64 * rate as f64 / self.rate as f64).round() > LIMIT as f64 {
            return Err(format!("IR exceeds {LIMIT} host frames"));
        }
        let mut samples = clip_io::resample(&self.samples, self.rate, rate)?;
        if self.rate != rate {
            for x in Arc::make_mut(&mut samples).iter_mut().flatten() {
                *x *= self.rate / rate
            }
        }
        Ok(Player::new(&samples))
    }
}
#[derive(Copy, Clone, Default)]
struct C(f32, f32);
impl C {
    #[inline]
    fn mul(self, b: Self) -> Self {
        Self(self.0 * b.0 - self.1 * b.1, self.0 * b.1 + self.1 * b.0)
    }
}
type Spectrum = [C; N];
fn fft(a: &mut Spectrum, w: &[C; BLOCK], inverse: bool) {
    for i in 0..N {
        let j = i.reverse_bits() >> (usize::BITS - N.ilog2());
        if i < j {
            a.swap(i, j)
        }
    }
    let mut h = 1;
    while h < N {
        let step = BLOCK / h;
        for pair in a.chunks_exact_mut(2 * h) {
            let (low, high) = pair.split_at_mut(h);
            for (j, (x, y)) in low.iter_mut().zip(high).enumerate() {
                let mut t = w[j * step];
                if inverse {
                    t.1 = -t.1;
                }
                let v = y.mul(t);
                *y = C(x.0 - v.0, x.1 - v.1);
                x.0 += v.0;
                x.1 += v.1;
            }
        }
        h *= 2;
    }
}
struct Channel {
    head: [f32; N],
    ring: [f32; N],
    fft_in: Spectrum,
    ir: Vec<Spectrum>,
    past: Vec<Spectrum>,
    sum: Spectrum,
    overlap: [f32; BLOCK],
    ready: [f32; BLOCK],
}
impl Channel {
    fn new(ir: &[Frame], c: usize, w: &[C; BLOCK]) -> Self {
        let mut head = [0.; N];
        for (h, v) in head.iter_mut().zip(ir) {
            *h = v[c]
        }
        let ir: Vec<_> = ir
            .get(N..)
            .unwrap_or_default()
            .chunks(BLOCK)
            .map(|part| {
                let mut a = [C::default(); N];
                for (x, v) in a.iter_mut().zip(part) {
                    x.0 = v[c] / N as f32;
                }
                fft(&mut a, w, false);
                a
            })
            .collect();
        Self {
            head,
            ring: [0.; N],
            past: vec![[C::default(); N]; ir.len()],
            ir,
            fft_in: [C::default(); N],
            sum: [C::default(); N],
            overlap: [0.; BLOCK],
            ready: [0.; BLOCK],
        }
    }
    fn reset(&mut self) {
        self.ring.fill(0.);
        self.past.fill([C::default(); N]);
        self.fft_in.fill(C::default());
        self.sum.fill(C::default());
        self.overlap.fill(0.);
        self.ready.fill(0.);
    }
    fn run(&mut self, x: f32, t: usize, taps: usize, w: &[C; BLOCK]) -> f32 {
        let p = t % N;
        let i = t % BLOCK;
        self.ring[p] = x;
        let mut out = self.ready[i];
        for j in 0..taps.min(N) {
            out += self.ring[(p + N - j) % N] * self.head[j];
        }
        let count = self.ir.len();
        if count == 0 {
            return out;
        }
        self.fft_in[i].0 = x;
        let write = (t / BLOCK) % count;
        // The incoming block will first be heard after one more block. Process
        // previous spectra incrementally so the summation doesn't burst at a boundary.
        let parts = taps.saturating_sub(N).div_ceil(BLOCK).min(count);
        for j in (i..parts).step_by(BLOCK) {
            let past = &self.past[(write + count - 1 - j) % count];
            let kernel = &self.ir[j];
            for k in 0..=BLOCK {
                let v = kernel[k].mul(past[k]);
                self.sum[k].0 += v.0;
                self.sum[k].1 += v.1;
            }
        }
        if i + 1 == BLOCK {
            for k in 1..BLOCK {
                let C(r, im) = self.sum[k];
                self.sum[N - k] = C(r, -im)
            }
            fft(&mut self.sum, w, true);
            for k in 0..BLOCK {
                self.ready[k] = self.sum[k].0 + self.overlap[k];
                self.overlap[k] = self.sum[k + BLOCK].0;
            }
            self.sum.fill(C::default());
            fft(&mut self.fft_in, w, false);
            std::mem::swap(&mut self.fft_in, &mut self.past[write]);
            self.fft_in.fill(C::default());
        }
        out
    }
}
pub struct Player {
    channels: [Channel; 2],
    t: usize,
    w: [C; BLOCK],
    len: usize,
    taps: usize,
}
impl Player {
    fn new(ir: &[Frame]) -> Self {
        let w = std::array::from_fn(|k| {
            let (s, c) = (-std::f32::consts::TAU * k as f32 / N as f32).sin_cos();
            C(c, s)
        });
        Self {
            channels: std::array::from_fn(|i| Channel::new(ir, i, &w)),
            t: 0,
            w,
            len: ir.len(),
            taps: ir.len(),
        }
    }
}
impl extensions::Player for Player {
    fn update(&mut self, s: &mut Setting) {
        // The factory depth (84%) and higher play the entire imported response.
        self.taps = ((s.depth / 0.84).clamp(0., 1.) * self.len as f32)
            .round()
            .max(1.) as usize;
    }
    fn reset(&mut self) {
        self.t = 0;
        self.channels.iter_mut().for_each(Channel::reset)
    }
    fn tick(&mut self, x: Frame) -> Frame {
        let y = std::array::from_fn(|c| self.channels[c].run(x[c], self.t, self.taps, &self.w));
        self.t = self.t.wrapping_add(1);
        y
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::extensions::Player as _;
    #[test]
    fn stereo_matches_direct_across_blocks_and_after_reset() {
        let ir: Vec<_> = (0..2335)
            .map(|j| {
                [
                    (j as f32 * 0.71).sin() * 0.003,
                    (j as f32 * 0.23).cos() * 0.002,
                ]
            })
            .collect();
        let x: Vec<_> = (0..5107)
            .map(|j| [(j as f32 * 0.09).cos(), (j as f32 * 0.17).sin()])
            .collect();
        let mut p = Player::new(&ir);
        for (i, &f) in x.iter().enumerate() {
            let out = p.tick(f);
            for c in 0..2 {
                let direct = ir
                    .iter()
                    .zip(x[..=i].iter().rev())
                    .map(|(h, x)| h[c] as f64 * x[c] as f64)
                    .sum::<f64>();
                assert!(
                    (out[c] as f64 - direct).abs() < 2e-6,
                    "{i} {c} {direct} {}",
                    out[c]
                );
            }
        }
        p.reset();
        for (j, &h) in ir.iter().enumerate() {
            let test = p.tick(if j == 0 { [1., 0.] } else { [0.; 2] });
            assert!((test[0] - h[0]).abs() < 1e-7 && test[1] == 0.);
        }
    }
}
