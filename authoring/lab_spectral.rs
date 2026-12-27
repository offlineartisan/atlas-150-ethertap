//! Selected kernels from Spectrum, deshimmer and HPR. Source terms and
//! numerical comparisons are in evidence/parity/lab-notices.md and lab.md.
use std::f32::consts::{PI, TAU};

const FFT: usize = 4096;
const BANDS: usize = 320;
const FLOOR: f32 = -75.;
const EPS: f32 = 1e-12;
type Transform = fn(&mut [(f32, f32)], bool);

/// One complex transform contains the two real input channels. Keeping their
/// individual magnitudes avoids cancelling anti-phase sources in a mono downmix.
pub(crate) struct Spectrum {
    input: Vec<[f32; 2]>,
    work: Vec<(f32, f32)>,
    window: Vec<f32>,
    banks: Vec<(usize, f32)>,
    db: [f32; BANDS],
    values: [f32; BANDS],
    pos: usize,
    hop: usize,
    rate: f32,
    transform: Transform,
}
fn ballistics(old: f32, peak: f32, dt: f32) -> f32 {
    let target = if peak > 0. {
        (20. * peak.log10()).max(FLOOR)
    } else {
        FLOOR
    };
    let rate = if target > old { 18. } else { 0.85 };
    let a = (rate * dt).clamp(0., 1.);
    a * target + (1. - a) * old
}
impl Spectrum {
    pub fn new(rate: f32, transform: Transform) -> Self {
        let window: Vec<_> = (0..FFT)
            .map(|j| {
                let t = TAU * j as f32 / (FFT - 1) as f32;
                0.35875 - 0.48829 * t.cos() + 0.14128 * (2. * t).cos() - 0.01168 * (3. * t).cos()
            })
            .collect();
        let mut work: Vec<_> = window
            .iter()
            .enumerate()
            .map(|(i, w)| ((TAU * 1000. * i as f32 / rate).sin() * w, 0.))
            .collect();
        transform(&mut work, false);
        let scale = 1.
            / work[..=FFT / 2]
                .iter()
                .map(|&(a, b)| a.hypot(b))
                .fold(0f32, f32::max)
                .max(EPS);
        let banks = (0..=FFT / 2)
            .map(|k| {
                let f = k as f32 * rate / FFT as f32;
                if !(15.0..30000.0).contains(&f) {
                    return (BANDS, 0.);
                }
                let index = ((f / 15.).log2() * BANDS as f32 / 2000f32.log2()) as usize;
                let weight = 10f32.powf(6. * (f / 1000.).log2() / 20.) * scale;
                (index, weight)
            })
            .collect();
        Self {
            input: vec![[0.; 2]; FFT],
            work,
            window,
            banks,
            db: [FLOOR; BANDS],
            values: [0.; BANDS],
            pos: 0,
            hop: (rate / 48.).round().clamp(512., 4096.) as usize,
            rate,
            transform,
        }
    }
    pub fn levels(&self) -> &[f32] {
        &self.values
    }
    pub fn tick(&mut self, x: [f32; 2], time: u64) {
        self.input[self.pos] = x;
        self.pos = (self.pos + 1) % FFT;
        if !(time + 1).is_multiple_of(self.hop as u64) {
            return;
        }
        for (i, z) in self.work.iter_mut().enumerate() {
            let [l, r] = self.input[(self.pos + i) % FFT];
            *z = (l * self.window[i], r * self.window[i]);
        }
        (self.transform)(&mut self.work, false);
        let mut peaks = [0f32; BANDS];
        let mut filled = [false; BANDS];
        for k in 1..=FFT / 2 {
            let (band, scale) = self.banks[k];
            if band >= BANDS {
                continue;
            }
            let (a, b) = self.work[k];
            let (c, d) = self.work[FFT - k];
            let left = (a + c).powi(2) + (b - d).powi(2);
            let right = (a - c).powi(2) + (b + d).powi(2);
            peaks[band] = peaks[band].max(left.max(right).sqrt() * 0.5 * scale);
            filled[band] = true;
        }
        let mut last = None::<usize>;
        for i in 0..BANDS {
            if !filled[i] {
                continue;
            }
            if let Some(j) = last {
                for k in j + 1..i {
                    peaks[k] = peaks[j] + (peaks[i] - peaks[j]) * (k - j) as f32 / (i - j) as f32;
                }
            }
            last = Some(i);
        }
        for (i, peak) in peaks.into_iter().enumerate() {
            let level = ballistics(self.db[i], peak, self.hop as f32 / self.rate);
            self.db[i] = level;
            self.values[i] = if level <= FLOOR {
                0.
            } else {
                10f32.powf(level / 20.)
            };
        }
    }
}

/// HPR uses the upper middle value for its even temporal window.
fn upper(values: &mut [f32]) -> f32 {
    let n = values.len() / 2;
    *values.select_nth_unstable_by(n, f32::total_cmp).1
}
pub(crate) struct Hpr {
    time: Vec<[f32; 16]>,
    frame: usize,
}
impl Hpr {
    pub fn new(n: usize) -> Self {
        Self {
            time: vec![[0.; 16]; n],
            frame: 0,
        }
    }
    pub fn push(&mut self, amps: &[f32]) {
        for (row, mag) in self.time.iter_mut().zip(amps) {
            row[self.frame] = *mag;
        }
        self.frame = (self.frame + 1) % 16;
    }
    pub fn masks(&self, amps: &[f32], k: usize, contrast: f32) -> [f32; 3] {
        let harmonic = upper(&mut self.time[k].clone());
        let percussive = if k < 10 || k + 10 >= amps.len() {
            0.
        } else {
            let mut row = [0.; 21];
            row.copy_from_slice(&amps[k - 10..=k + 10]);
            upper(&mut row)
        };
        let eps = f32::MIN_POSITIVE;
        // Contrast reserves a residual band around ties. At zero, use the
        // original strict H/P and inclusive P/H decision.
        let threshold = 1. + contrast * 2.;
        let h = (harmonic / (percussive + eps) > threshold) as u8 as f32;
        let p = (percussive / (harmonic + eps) >= threshold) as u8 as f32;
        [h, p, 1. - h - p]
    }
}
fn taper(f: f32, lo: f32, hi: f32) -> f32 {
    let rel = ((f - lo).min(hi - f) / 200.).clamp(0., 1.);
    0.5 - 0.5 * (PI * rel).cos()
}
fn median_window(src: &[f32], i: usize, half: usize) -> f32 {
    let mut tmp = [0f32; 31];
    let window = &mut tmp[..=2 * half];
    for (j, value) in window.iter_mut().enumerate() {
        *value = src[(i + j).saturating_sub(half).min(src.len() - 1)];
    }
    upper(window)
}
/// Band-local spectral flatness controls confidence. Inpainting moves excess
/// magnitudes toward a median log envelope with a raised-cosine edge taper.
pub(crate) struct Shimmer {
    logs: Vec<f32>,
    medians: Vec<f32>,
    pub gains: Vec<f32>,
}
impl Shimmer {
    pub fn new(n: usize) -> Self {
        Self {
            logs: vec![0.; n],
            medians: vec![0.; n],
            gains: vec![1.; n],
        }
    }
    pub fn frame(&mut self, amps: &[f32], df: f32, lo: f32, hi: f32, half: usize) {
        self.gains.fill(1.);
        let first = (lo / df).ceil() as usize;
        let last = ((hi / df).floor() as usize).min(amps.len() - 1);
        if last < first + 7 {
            return;
        }
        let n = last + 1 - first;
        let mut power = 0f64;
        let mut log_power = 0f64;
        for (i, &a) in amps[first..=last].iter().enumerate() {
            let p = (a * a + EPS) as f64;
            power += p;
            log_power += p.ln();
            self.logs[i] = (a + EPS).ln();
        }
        let inv = 1. / n as f32;
        let flat = ((log_power * inv as f64).exp() / (power * inv as f64 + EPS as f64)) as f32;
        let noise = ((flat - 0.25) / (0.70 - 0.25)).clamp(0., 1.);
        let mut excess = 0;
        for i in 0..n {
            let median = median_window(&self.logs[..n], i, half.min(15));
            self.medians[i] = median;
            let r = (self.logs[i] - median) * 8.685889;
            if r > 8. {
                excess += 1;
            }
        }
        let density = excess as f32 * inv;
        let depth = noise * (1. - ((density - 0.02) / (0.15 - 0.02)).clamp(0., 1.));
        for k in first..=last {
            let i = k - first;
            let r = (self.logs[i] - self.medians[i]) * 8.685889;
            let confidence = ((r - 8.) / 8.).clamp(0., 1.);
            let m = amps[k];
            let target = m.min((self.medians[i] + 8. * 0.115129255).exp());
            let amount = depth * taper(k as f32 * df, lo, hi) * confidence;
            self.gains[k] = (((1. - amount) * m + amount * target) / (m + EPS)).clamp(0., 1.);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hpr_decisions_match_reference_interior_bins() {
        let mut m = Hpr::new(513);
        let mut hash = 0xcbf29ce484222325u64;
        for t in 0..25 {
            let x: [f32; 513] = std::array::from_fn(|i| ((i * 193 + t * 71) % 53) as f32);
            m.push(&x);
            for i in 10..492 {
                let [h, p, r] = m.masks(&x, i, 0.);
                assert_eq!(h + p + r, 1.);
                for b in [h, p] {
                    hash = (hash ^ b as u64).wrapping_mul(1099511628211);
                }
            }
        }
        assert_eq!(hash, 0x1e09ddddbab976e9);
    }
    #[test]
    fn deshimmer_inpainting_matches_reference_gains() {
        let mut m = Shimmer::new(513);
        let mut x: [f32; 513] = std::array::from_fn(|i| 0.33 + (i % 7) as f32 * 0.03);
        x[110] = 2.1;
        x[130] = 3.1;
        x[140] = 1.8;
        m.frame(&x, 46.875, 5000., 8000., 4);
        for (i, g) in m.gains.iter().enumerate() {
            let expected = match i {
                110 => 0.85587549,
                130 => 0.74823552,
                140 => 0.93082619,
                _ => 1.,
            };
            assert!((g - expected).abs() < 2e-6, "gain {i} {g}");
        }
    }
    #[test]
    fn decibel_ballistics_match_analyzer_reference() {
        let mut db = FLOOR;
        for (mag, expected) in [
            (0.01, -61.875),
            (0.1, -46.171875),
            (1., -28.857422),
            (0.03, -28.885758),
            (0., -29.702364),
            (0., -30.504510),
            (0., -31.292451),
        ] {
            db = ballistics(db, mag, 1. / 48.);
            assert!((db - expected).abs() < 0.00001);
        }
    }
}
