//! Selected native ReplicantTr8s, BeatCrafter and 0x808 kernels.
//! See evidence/parity/lab-notices.md for the MIT source notices.
use std::f32::consts::{PI, TAU};

struct Patch {
    algorithm: usize,
    amp: [f32; 4],
    ops: [[f32; 7]; 4],
}
const PATCHES: &[Patch] = &[
    // FM Bell
    Patch {
        algorithm: 0,
        amp: [0.001, 3.0, 0.0, 2.0],
        ops: [
            [1.0, 1.0, 0.0, 0.001, 3.0, 0.0, 2.0],
            [3.5, 0.6, 0.0, 0.001, 2.0, 0.0, 1.0],
            [7.0, 0.3, 0.0, 0.001, 1.0, 0.0, 0.5],
            [11.0, 0.15, 0.0, 0.001, 0.6, 0.0, 0.3],
        ],
    },
    // FM EPiano
    Patch {
        algorithm: 2,
        amp: [0.001, 2.5, 0.0, 0.8],
        ops: [
            [1.0, 1.0, 0.0, 0.001, 1.5, 0.25, 0.8],
            [1.0, 0.35, 0.0, 0.001, 0.6, 0.05, 0.3],
            [2.0, 0.4, 0.0, 0.001, 0.5, 0.0, 0.3],
            [14.0, 0.2, 0.0, 0.001, 0.15, 0.0, 0.08],
        ],
    },
    // FM Metal
    Patch {
        algorithm: 1,
        amp: [0.001, 0.5, 0.0, 0.2],
        ops: [
            [1.0, 1.0, 0.0, 0.001, 0.5, 0.0, 0.2],
            [1.41, 0.8, 0.0, 0.001, 0.3, 0.0, 0.1],
            [2.82, 0.5, 0.0, 0.001, 0.2, 0.0, 0.08],
            [5.0, 0.6, 0.15, 0.001, 0.15, 0.0, 0.06],
        ],
    },
    // FM Bass
    Patch {
        algorithm: 0,
        amp: [0.001, 0.6, 0.0, 0.1],
        ops: [
            [1.0, 1.0, 0.0, 0.001, 0.6, 0.0, 0.1],
            [1.0, 0.6, 0.0, 0.001, 0.12, 0.0, 0.03],
            [2.0, 0.25, 0.0, 0.001, 0.08, 0.0, 0.02],
            [3.0, 0.15, 0.0, 0.001, 0.04, 0.0, 0.01],
        ],
    },
    // FM Pad
    Patch {
        algorithm: 6,
        amp: [1.0, 3.0, 0.0, 2.0],
        ops: [
            [1.0, 1.0, 0.0, 0.8, 0.5, 0.85, 2.0],
            [2.0, 0.4, 0.0, 1.2, 0.5, 0.6, 1.5],
            [3.0, 0.2, 0.0, 1.5, 0.5, 0.35, 1.0],
            [5.0, 0.1, 0.05, 0.5, 1.5, 0.15, 2.5],
        ],
    },
    // DX Piano
    Patch {
        algorithm: 2,
        amp: [0.001, 2.5, 0.0, 1.0],
        ops: [
            [1.0, 1.0, 0.0, 0.001, 2.0, 0.15, 1.0],
            [1.0, 0.5, 0.0, 0.001, 0.3, 0.0, 0.15],
            [3.0, 0.4, 0.0, 0.001, 0.6, 0.0, 0.25],
            [7.0, 0.2, 0.0, 0.001, 0.12, 0.0, 0.06],
        ],
    },
    // DX Vibes
    Patch {
        algorithm: 0,
        amp: [0.001, 3.0, 0.0, 1.5],
        ops: [
            [1.0, 1.0, 0.0, 0.001, 3.0, 0.0, 1.5],
            [4.0, 0.5, 0.0, 0.001, 1.0, 0.0, 0.5],
            [10.0, 0.15, 0.0, 0.001, 0.3, 0.0, 0.1],
            [1.0, 0.1, 0.0, 0.001, 0.5, 0.0, 0.3],
        ],
    },
    // DX Organ
    Patch {
        algorithm: 6,
        amp: [0.001, 3.0, 0.0, 0.05],
        ops: [
            [1.0, 1.0, 0.0, 0.001, 0.01, 1.0, 0.05],
            [2.0, 0.7, 0.0, 0.001, 0.01, 1.0, 0.05],
            [3.0, 0.4, 0.0, 0.001, 0.01, 1.0, 0.05],
            [4.0, 0.2, 0.0, 0.001, 0.01, 0.8, 0.05],
        ],
    },
    // DX Marimba
    Patch {
        algorithm: 0,
        amp: [0.001, 0.6, 0.0, 0.3],
        ops: [
            [1.0, 1.0, 0.0, 0.001, 0.6, 0.0, 0.3],
            [4.0, 0.6, 0.0, 0.001, 0.15, 0.0, 0.05],
            [10.0, 0.2, 0.0, 0.001, 0.05, 0.0, 0.02],
            [1.0, 0.0, 0.0, 0.001, 0.01, 0.0, 0.01],
        ],
    },
    // DX Clav
    Patch {
        algorithm: 2,
        amp: [0.001, 0.3, 0.0, 0.1],
        ops: [
            [1.0, 1.0, 0.0, 0.001, 0.3, 0.0, 0.1],
            [3.0, 0.8, 0.0, 0.001, 0.05, 0.0, 0.02],
            [2.0, 0.6, 0.0, 0.001, 0.2, 0.0, 0.08],
            [6.0, 0.5, 0.0, 0.001, 0.03, 0.0, 0.01],
        ],
    },
    // DX Strings
    Patch {
        algorithm: 5,
        amp: [0.6, 2.9, 0.0, 1.0],
        ops: [
            [1.0, 1.0, 0.0, 0.6, 0.4, 0.85, 1.0],
            [2.0, 0.6, 0.0, 0.8, 0.5, 0.7, 0.8],
            [3.0, 0.4, 0.0, 0.5, 0.6, 0.5, 0.6],
            [1.0, 0.3, 0.05, 0.4, 0.3, 0.6, 0.5],
        ],
    },
    // DX Koto
    Patch {
        algorithm: 1,
        amp: [0.001, 1.0, 0.0, 0.5],
        ops: [
            [1.0, 1.0, 0.0, 0.001, 1.0, 0.0, 0.5],
            [1.0, 0.9, 0.0, 0.001, 0.3, 0.0, 0.1],
            [5.0, 0.4, 0.0, 0.001, 0.1, 0.0, 0.05],
            [8.0, 0.3, 0.0, 0.001, 0.05, 0.0, 0.02],
        ],
    },
    // DX Flute
    Patch {
        algorithm: 3,
        amp: [0.05, 2.5, 0.0, 0.3],
        ops: [
            [1.0, 1.0, 0.0, 0.05, 0.1, 0.8, 0.3],
            [1.0, 0.15, 0.0, 0.05, 0.2, 0.1, 0.2],
            [2.0, 0.1, 0.0, 0.1, 0.3, 0.05, 0.1],
            [3.0, 0.05, 0.15, 0.001, 0.01, 0.8, 0.1],
        ],
    },
    // DX Harm
    Patch {
        algorithm: 4,
        amp: [0.02, 2.4, 0.0, 0.2],
        ops: [
            [1.0, 1.0, 0.0, 0.02, 0.15, 0.75, 0.2],
            [2.0, 0.4, 0.0, 0.02, 0.2, 0.3, 0.15],
            [1.0, 0.3, 0.0, 0.001, 0.01, 0.9, 0.1],
            [3.0, 0.5, 0.0, 0.01, 0.01, 0.85, 0.1],
        ],
    },
    // DX Sitar
    Patch {
        algorithm: 0,
        amp: [0.001, 1.5, 0.0, 0.8],
        ops: [
            [1.0, 1.0, 0.0, 0.001, 1.5, 0.0, 0.8],
            [1.01, 1.0, 0.0, 0.001, 0.8, 0.0, 0.4],
            [5.0, 0.5, 0.0, 0.001, 0.3, 0.0, 0.15],
            [9.0, 0.3, 0.1, 0.001, 0.15, 0.0, 0.08],
        ],
    },
];
#[derive(Clone, Copy, Default)]
struct Env {
    stage: u8,
    level: f32,
    step: f32,
}
impl Env {
    fn tick(&mut self, [a, d, s, r]: [f32; 4], rate: f32, off: bool) -> f32 {
        if off && self.stage < 4 {
            self.stage = 4;
            self.step = self.level / (r.max(0.001) * rate);
        }
        if self.stage == 0 {
            self.stage = 1;
            self.step = 1. / (a.max(0.001) * rate);
        }
        match self.stage {
            1 => {
                self.level += self.step;
                if self.level >= 1. {
                    self.level = 1.;
                    self.stage = 2;
                    self.step = (1. - s) / (d.max(0.001) * rate);
                }
            }
            2 => {
                self.level -= self.step;
                if self.level <= s {
                    self.level = s;
                    self.stage = 3;
                }
            }
            4 => {
                self.level = (self.level - self.step).max(0.);
            }
            _ => {}
        }
        self.level
    }
}
#[derive(Clone, Copy, Default)]
pub(crate) struct Fm {
    pub preset: usize,
    pub algorithm: Option<usize>,
    phase: [f64; 4],
    previous: [f32; 4],
    env: [Env; 5],
    pub solo: bool,
}
impl Fm {
    pub fn run(&mut self, f: f32, rate: f32, index: f32, off: bool) -> f32 {
        let patch = &PATCHES[self.preset.min(PATCHES.len() - 1)];
        let alg = self.algorithm.unwrap_or(patch.algorithm).min(7);
        let routing = [
            [2u8, 4, 8, 0],
            [10, 4, 0, 0],
            [2, 0, 8, 0],
            [0, 4, 8, 0],
            [2, 0, 0, 0],
            [0, 0, 8, 0],
            [0, 0, 0, 0],
            [0, 8, 8, 0],
        ][alg];
        let carriers = [1u8, 1, 5, 3, 13, 7, 15, 7][alg];
        let amp = self.env[4].tick(patch.amp, rate, off);
        let mut out = [0.; 4];
        for op in (0..4).rev() {
            let [ratio, level, feedback, a, d, s, r] = patch.ops[op];
            let env = self.env[op].tick([a, d, s, r], rate, off);
            let mut modulation = 0.;
            for j in op + 1..4 {
                if routing[op] & (1 << j) != 0 {
                    modulation += out[j];
                }
            }
            modulation = modulation * index + self.previous[op] * feedback;
            let value = ((self.phase[op] + modulation as f64) * std::f64::consts::TAU) as f32;
            self.previous[op] = value.sin();
            out[op] = self.previous[op] * level * env;
            self.phase[op] += (f * ratio) as f64 / rate as f64;
            if self.phase[op] >= 1. {
                self.phase[op] -= 1.;
            }
        }
        let mut sum = 0.;
        for (i, v) in out.iter().enumerate() {
            if carriers & (1 << i) != 0 {
                sum += v;
            }
        }
        sum / (carriers.count_ones() as f32).sqrt() * amp
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Drum {
    phase: [f32; 6],
    lp: [f32; 2],
    bp: [f32; 2],
    seed: u32,
    time: f32,
}
impl Default for Drum {
    fn default() -> Self {
        Self {
            phase: [0.; 6],
            lp: [0.; 2],
            bp: [0.; 2],
            seed: 0x12345678,
            time: 0.,
        }
    }
}
impl Drum {
    fn noise(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        self.seed as i32 as f32 / 2147483648.
    }
    fn hp(&mut self, ch: usize, x: f32, f: f32, q: f32, limit: f32) -> f32 {
        let k = 2. * (PI * f.min(limit)).sin();
        let y = x - self.lp[ch] - q * self.bp[ch];
        self.bp[ch] += k * y;
        self.lp[ch] += k * self.bp[ch];
        y
    }
    fn osc(&mut self, ch: usize, step: f32) -> f32 {
        self.phase[ch] += step;
        if self.phase[ch] >= 1. {
            self.phase[ch] -= 1.;
        }
        self.phase[ch]
    }
    /// ReplicantTr8s 808 equations, selected by musical role. No firmware,
    /// tone ROM, external samples or factory sequence assets are required.
    pub fn render(&mut self, note: u8, rate: f32, tune: f32, decay: f32, control: f32) -> f32 {
        let dt = 1. / rate;
        let t = self.time;
        self.time += dt;
        let ratio = 2f32.powf((tune - 0.5) * 1.4);
        let scale = 0.22 + 2.25 * decay;
        let fall = |speed: f32| (-t * speed).exp();
        match note {
            35 | 36 => {
                let base = if note == 35 { 49. } else { 46.5 };
                let depth = if note == 35 { 2.1 } else { 1.45 };
                let punch = fall(34.);
                let f = base
                    * ratio
                    * (0.95
                        + 0.08 * fall(3.2)
                        + 0.42 * punch
                        + (depth + control * 2.2) * fall(215.));
                let theta = self.osc(0, f * dt) * TAU;
                let amp = (-t / (0.48 * scale).max(0.045)).exp();
                if amp < 0.0004 {
                    return 0.;
                }
                let body = theta.sin() + (0.07 + 0.12 * punch) * (theta * 2.).sin()
                    - 0.025 * (theta * 3.).cos();
                let click = (t * TAU * 1180.).sin() * fall(680.);
                let knock = self.noise() * fall(520.);
                self.lp[0] += 0.14 * (knock - self.lp[0]);
                ((body * amp + (click * 0.48 + self.lp[0] * 0.55) * (0.22 + control * 0.95)) * 1.28)
                    .tanh()
            }
            38 | 40 => {
                let head = 1. + 0.36 * fall(135.);
                let [a, b] = if note == 40 {
                    [188., 342.]
                } else {
                    [180., 330.]
                };
                let x = self.osc(0, a * ratio * head * dt) * TAU;
                let y = self.osc(1, b * ratio * head * dt) * TAU;
                let wire = 0.35 * fall(52.) + 0.65 * fall(10.2 / scale);
                if fall(16.5 / scale) < 0.0004 && wire < 0.0004 {
                    return 0.;
                }
                let shell =
                    x.sin() * fall(16.5 / scale) * 0.64 + y.sin() * fall(23. / scale) * 0.42;
                let noise = self.noise();
                let hp = self.hp(0, noise, 2650. * ratio / rate, 0.42, 0.22);
                let snap = (hp * 0.68 + self.bp[0] * 0.52) * wire * (0.22 + control * 1.25);
                let click = (t * TAU * 920.).sin() * fall(580.) * 0.22;
                ((shell * 0.88 + snap * 0.78 + click) * 1.22).tanh()
            }
            _ => {
                let mut sum = 0f32;
                for (i, f) in [205.3, 304.4, 369.6, 522.7, 540., 800.]
                    .into_iter()
                    .enumerate()
                {
                    sum += if self.osc(i, f * ratio * dt) < 0.48 {
                        1.
                    } else {
                        -0.92
                    };
                }
                let hp = self.hp(
                    0,
                    (sum * 0.65).tanh() - sum * 0.25,
                    3440. * ratio / rate,
                    0.28,
                    0.21,
                );
                let top = self.hp(1, hp, 7100. * ratio / rate, 0.32, 0.22);
                if matches!(note, 49 | 51 | 57) {
                    let balance = 0.35 + control * 0.65;
                    let low = fall(6.2 / scale);
                    let high = (1. - fall(95.))
                        * fall(if note == 51 {
                            3.6 / scale
                        } else {
                            1.45 / scale
                        });
                    if low < 0.0004 && high < 0.0004 {
                        return 0.;
                    }
                    let cym = self.bp[0] * low * (1.15 - balance * 0.45)
                        + (top * 0.85 + self.bp[1] * 0.65) * high * (0.85 + balance * 0.65);
                    return (cym * 1.45).tanh();
                }
                let env = fall(if note == 46 { 4.2 / scale } else { 28. / scale });
                if env < 0.0004 {
                    return 0.;
                }
                ((top * 0.92 + self.bp[1] * 0.68 + self.bp[0] * 0.25)
                    * env
                    * (0.95 + control * 0.45)
                    * 1.55)
                    .tanh()
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Performance {
    pub triplet: bool,
    pub human: f32,
    pub omit: f32,
    pub offset: [f32; 3],
    pub notes: [u8; 3],
    pub probability: [f32; 3],
    pub slot: usize,
}
impl Default for Performance {
    fn default() -> Self {
        Self {
            triplet: false,
            human: 0.,
            omit: 0.,
            offset: [0.; 3],
            notes: [36, 38, 42],
            probability: [1.; 3],
            slot: 0,
        }
    }
}
impl Performance {
    pub fn control(&mut self, k: u8, v: u8) -> bool {
        match k {
            16 => self.triplet = v >= 64,
            17 => self.human = v as f32 / 254.,
            18 => self.omit = v as f32 / 127.,
            19 => self.slot = v.min(2) as usize,
            20 => self.offset[self.slot] = ((v as f32 - 64.) / 63.).clamp(-1., 1.),
            21 => self.notes[self.slot] = v,
            22 => self.probability[self.slot] = v as f32 / 127.,
            _ => return false,
        }
        true
    }
    pub fn estimate(&self, lane: usize, i: usize) -> f32 {
        self.omit
            * match lane {
                0 if matches!(i, 0 | 8) => 0.1,
                0 => 0.5,
                1 if matches!(i, 4 | 12) => 0.15,
                1 => 0.6,
                2 => 1.5,
                _ => 2.5,
            }
    }
    pub fn timing(&self, nominal: usize, step: usize, lane: usize) -> (usize, usize) {
        let delta = (self.offset[lane] * step as f32 * 0.1) as isize;
        let start = nominal.saturating_add_signed(delta);
        (start, 4410.min((nominal + step - 1).saturating_sub(start)))
    }
}

#[cfg(test)]
mod upstream {
    use super::*;
    #[test]
    fn eight_algorithms_from_fm_render_voice() {
        let expected = [
            820.73026299264211,
            854.77587111581875,
            521.09245605233593,
            734.16223075023458,
            422.48030320246988,
            507.85433349016290,
            432.27307319400177,
            524.62603990502271,
        ];
        for (i, target) in expected.into_iter().enumerate() {
            let mut v = Fm {
                preset: 2,
                algorithm: Some(i),
                ..Fm::default()
            };
            let e: f64 = (0..2048)
                .map(|_| (v.run(220., 48000., 1., false) as f64).powi(2))
                .sum();
            assert!((e - target).abs() < 0.002, "alg {i} {e} {target}");
        }
    }
    #[test]
    fn four_replicant_808_voice_energies() {
        for (note, target) in [
            (36, 457.21264165767064),
            (38, 250.55824419599216),
            (42, 175.10769022737850),
            (49, 110.84475964706374),
        ] {
            let mut v = Drum::default();
            let e: f64 = (0..1024)
                .map(|_| (v.render(note, 48000., 0.5, 0.5, 0.5) as f64).powi(2))
                .sum();
            assert!((e - target).abs() < 0.001, "note {note} {e} {target}");
        }
    }
    #[test]
    fn beatcrafter_note_edges() {
        let mut p = Performance::default();
        assert!(p.control(20, 127));
        assert_eq!(p.timing(5000, 6000, 0), (5600, 4410));
        assert_eq!(p.timing(3000, 3000, 0), (3300, 2699));
        assert!(p.control(20, 1));
        assert_eq!(p.timing(0, 3000, 0), (0, 2999));
    }
}
#[test]
fn beatcrafter_omissions_and_microtiming_reference() {
    let mut perf = Performance::default();
    let mut digest = 0xcbf29ce484222325u64;
    let mut hash = |x: u32| {
        digest = (digest ^ x as u64).wrapping_mul(0x100000001b3);
    };
    for lane in 0..3 {
        perf.control(19, lane as u8);
        for v in 0..128 {
            perf.control(18, v);
            perf.control(20, v);
            for i in 0..16 {
                hash(perf.estimate(lane, i).to_bits());
                for n in [1000, 3000, 5512, 6000, 9600] {
                    let (start, len) = perf.timing(i * n, n, lane);
                    hash(start as u32);
                    hash(len as u32);
                }
            }
        }
    }
    assert_eq!(digest, 0x9a705861f490606b);
}
