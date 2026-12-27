//! Scala scale and keyboard mapping files. See
//! https://www.huygens-fokker.org/scala/scl_format.html
//! Each MIDI key receives a frequency. Zero means unmapped.
use crate::extensions;
use std::{path::Path, sync::Arc};
const LIMIT: usize = 256 << 10;
#[derive(Clone)]
pub struct File {
    bytes: Arc<Vec<u8>>,
    hz: [f32; 128],
    degrees: usize,
}
impl File {
    pub fn open(id: usize, path: &Path) -> Result<Self, String> {
        // A same-stem keyboard mapping is optional. Never follow a path supplied
        // inside the document or look for any file while restoring host state.
        fn read(path: &Path) -> Result<Vec<u8>, String> {
            let m = path.metadata().map_err(|e| e.to_string())?;
            if !m.is_file() || m.len() > LIMIT as u64 {
                return Err("Invalid tuning file".into());
            }
            extensions::read_limited(path, LIMIT)
        }
        let find = |ext: &str| {
            let p = path.with_extension(ext);
            if p.exists() {
                p
            } else {
                path.with_extension(ext.to_uppercase())
            }
        };
        let kbm = path
            .extension()
            .unwrap_or_default()
            .eq_ignore_ascii_case("kbm");
        let scale = if kbm {
            read(&find("scl"))?
        } else {
            read(path)?
        };
        let mapping = if kbm {
            read(path)?
        } else {
            let p = find("kbm");
            if p.exists() { read(&p)? } else { vec![] }
        };
        let mut bytes = (scale.len() as u32).to_le_bytes().to_vec();
        bytes.extend(scale);
        bytes.extend(mapping);
        Self::decode(id, &bytes)
    }
    pub fn decode(_: usize, bytes: &[u8]) -> Result<Self, String> {
        let parse = || -> Option<Self> {
            let len = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
            if len > LIMIT || bytes.len() > 4 + len + LIMIT {
                return None;
            }
            let text = String::from_utf8_lossy(bytes.get(4..4 + len)?);
            let mut lines = text
                .trim_start_matches('\u{feff}')
                .lines()
                .map(str::trim)
                .filter(|x| !x.starts_with('!'));
            lines.next()?;
            let n = lines
                .next()?
                .split_whitespace()
                .next()?
                .parse::<usize>()
                .ok()?;
            if !(1..=4096).contains(&n) {
                return None;
            }
            let mut steps = vec![0f64];
            for _ in 0..n {
                let p = lines.next()?.split_whitespace().next()?;
                let log2 = if p.contains('.') {
                    p.parse::<f64>().ok()? / 1200.
                } else {
                    let (a, b) = p.split_once('/').unwrap_or((p, "1"));
                    (a.parse::<u64>().ok()? as f64 / b.parse::<u64>().ok()? as f64).log2()
                };
                if !log2.is_finite() || log2.abs() > 64. {
                    return None;
                }
                steps.push(log2);
            }
            let period = steps[n];
            if period <= 0. {
                return None;
            }
            let mut start = 0;
            let mut end = 127;
            let mut middle = 60;
            let mut reference = 69;
            let mut ref_hz = 440.;
            let mut stride = n as i64;
            let mut mapping: Vec<Option<i64>> = vec![];
            if bytes.len() > 4 + len {
                let k = String::from_utf8_lossy(&bytes[4 + len..]);
                let mut lines = k
                    .trim_start_matches('\u{feff}')
                    .lines()
                    .map(str::trim)
                    .filter(|s| !s.starts_with('!'))
                    .filter_map(|s| s.split_whitespace().next());
                let count = lines.next()?.parse::<usize>().ok()?;
                if count > 4096 {
                    return None;
                }
                start = lines.next()?.parse::<u8>().ok()?;
                end = lines.next()?.parse::<u8>().ok()?;
                middle = lines.next()?.parse::<u8>().ok()?;
                reference = lines.next()?.parse::<u8>().ok()?;
                ref_hz = lines.next()?.parse::<f64>().ok()?;
                if start > end
                    || end > 127
                    || middle > 127
                    || reference > 127
                    || !(0.001..=100000.).contains(&ref_hz)
                {
                    return None;
                }
                let jump = lines.next()?.parse::<u16>().ok()?;
                if jump > 0 {
                    stride = jump as i64;
                }
                for _ in 0..count {
                    let field = lines.next().unwrap_or("x");
                    mapping.push(if field.eq_ignore_ascii_case("x") {
                        None
                    } else {
                        Some(field.parse::<i32>().ok()? as i64)
                    });
                }
            }
            let pitch = |key: u8| -> Option<f64> {
                let k = key as i64 - middle as i64;
                let width = mapping.len() as i64;
                let degree = if width == 0 {
                    k
                } else {
                    mapping[k.rem_euclid(width) as usize]? + k.div_euclid(width) * stride
                };
                Some(
                    steps[degree.rem_euclid(n as i64) as usize]
                        + period * degree.div_euclid(n as i64) as f64,
                )
            };
            let base = pitch(reference)?;
            let hz = std::array::from_fn(|i| {
                let key = i as u8;
                if !(start..=end).contains(&key) {
                    return 0.;
                }
                let Some(v) = pitch(key) else { return 0. };
                let f = ref_hz * (v - base).exp2();
                if (0.01..=100000.).contains(&f) {
                    f as f32
                } else {
                    0.
                }
            });
            if hz.iter().all(|&v| v == 0.) {
                return None;
            }
            Some(Self {
                hz,
                bytes: Arc::new(bytes.to_vec()),
                degrees: n,
            })
        };
        parse().ok_or_else(|| "Invalid Scala scale or mapping".to_string())
    }
    pub fn encode(&self) -> Vec<u8> {
        self.bytes.as_ref().clone()
    }
    pub fn prepare(&self, _: usize, _: f32) -> Result<Player, String> {
        Ok(Player(self.hz))
    }
    pub fn title(&self) -> String {
        format!("{} degrees", self.degrees)
    }
}
pub struct Player([f32; 128]);
impl extensions::Player for Player {
    fn install(&self, live: &mut crate::live::Live) {
        live.set_tuning(&self.0)
    }
    fn update(&mut self, _: &mut crate::stereo::Setting) {}
}
#[cfg(test)]
mod tests {
    use super::*;
    fn load(s: &str, k: &str) -> Result<File, String> {
        let mut v = (s.len() as u32).to_le_bytes().to_vec();
        v.extend(s.as_bytes());
        v.extend(k.as_bytes());
        File::decode(62, &v)
    }
    #[test]
    fn ratios_cents_gaps_and_negative_degrees() {
        let scale = "! test\r\n\r\n3\r\n 400.0 cents\n 3/2\n2\n";
        let f = load(scale, "! map\n4\n42\n90\n60\n60\n256.0\n3\n0\nx\n1\n2\n").unwrap();
        assert_eq!(
            (f.hz[56], f.hz[60], f.hz[61], f.hz[63], f.hz[64]),
            (128., 256., 0., 384., 512.)
        );
        assert_eq!(f.hz[41], 0.);
        assert!((f.hz[62] - 322.5398).abs() < 0.001);
        assert_eq!(load(scale, "").unwrap().hz[69], 440.);
        for bad in [
            "n\n0\n",
            "m\n2\n3/0\n2",
            "n\n1\n-1/1",
            "n\n1\nNaN.0",
            "z\n128\n2",
        ] {
            assert!(load(bad, "").is_err());
        }
    }
}
