//! The control, typography and display all resolve the same Workbench design ID.
use super::*;
use gedk::audio_controls::panel_colors;

#[derive(Clone, Copy)]
pub(super) struct Skin {
    pub style: usize,
    pub ty: PanelType,
    pub radius: f32,
    pub face: u32,
    pub print: u32,
    pub accent: u32,
    pub lit: u32,
    pub quiet: u32,
    pub well: u32,
    pub ink: u32,
    pub second: u32,
    pub grid: u32,
    pub dim: u32,
    pub line: u32,
    pub hot: u32,
    pub cap: u32,
    pub hover: u32,
    pub active: u32,
    pub on: u32,
}

fn blend(a: u32, b: u32, t: f32) -> u32 {
    let channel = |i: u32| {
        ((((a >> i) & 255) as f32 * (1. - t) + ((b >> i) & 255) as f32 * t).round() as u32) << i
    };
    channel(16) | channel(8) | channel(0)
}
fn lum(c: u32) -> f32 {
    let l = |i: u32| {
        let x = ((c >> i) & 255) as f32 / 255.;
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    };
    l(16) * 0.2126 + l(8) * 0.7152 + l(0) * 0.0722
}
fn contrast(a: u32, b: u32) -> f32 {
    let (x, y) = (lum(a), lum(b));
    (x.max(y) + 0.05) / (x.min(y) + 0.05)
}
fn readable(c: u32, bg: u32) -> u32 {
    let target = if lum(bg) > 0.179 { 0 } else { 0xffffff };
    (0..=20)
        .map(|n| blend(c, target, n as f32 / 20.))
        .find(|&v| contrast(v, bg) >= 4.6)
        .unwrap_or(target)
}
impl Skin {
    pub fn new(id: usize) -> Self {
        let (style, name) = DESIGNS[id - 1];
        let (face, label, accent) = panel_colors(name);
        let screen = WavetableStyle::for_design(name).expect("Atlas design");
        let pack = |c: gedk::Rgba| {
            ((c.r * 255.).round() as u32) << 16
                | ((c.g * 255.).round() as u32) << 8
                | (c.b * 255.).round() as u32
        };
        let well = pack(screen.well);
        let ink = readable(pack(screen.ink), well);
        let dim = readable(blend(well, ink, 0.76), well);
        let second = readable(
            if screen.hot == screen.ink {
                blend(ink, if lum(well) > 0.4 { 0x093751 } else { 0xffffff }, 0.42)
            } else {
                pack(screen.hot)
            },
            well,
        );
        let cap = blend(face, if lum(face) > 0.179 { 0 } else { 0xffffff }, 0.07);
        let print = readable(label, cap);
        Self {
            style,
            ty: screen.typography,
            radius: screen.radius,
            face,
            print,
            accent,
            lit: readable(accent, cap),
            quiet: readable(blend(face, print, 0.75), face),
            well,
            ink,
            second,
            dim,
            grid: blend(well, ink, 0.17),
            line: blend(face, print, 0.32),
            cap,
            hover: blend(face, print, 0.045),
            active: cap,
            hot: readable(0xe63e28, well),
            on: if lum(accent) > 0.179 { 0 } else { 0xffffff },
        }
    }
    pub fn dial(self, i: usize) -> (u32, u32) {
        let c = match self.style {
            0 => {
                if i == 4 {
                    0x943229
                } else {
                    0x37312b
                }
            }
            1 => {
                if i == 0 {
                    self.accent
                } else {
                    0x414144
                }
            }
            3 => [0xeb5932, 0x376cc3, 0xe8ad19, 0x848788, 0x303335][i],
            4 => [0x278b8c, 0xdf732a, 0x345789, 0x922c28, 0x313032][i],
            6 | 11 | 18 => 0x2e3032,
            8 => 0x9ea7b5,
            9 => 0x542b19,
            12 => [0xe34b33, 0xf7be21, 0x3f89dc, 0x3aa477, 0x263450][i],
            14 => 0xeee4d6,
            16 => 0x23241b,
            _ => self.cap,
        };
        (c, readable(self.lit, c))
    }
}

#[cfg(test)]
#[test]
fn atlas_contrast() {
    let mut counts = [0; 20];
    for id in 1..=150 {
        let s = Skin::new(id);
        counts[s.style] += 1;
        for (a, b) in [
            (s.print, s.face),
            (s.quiet, s.face),
            (s.lit, s.face),
            (s.ink, s.well),
            (s.dim, s.well),
            (s.second, s.well),
            (s.print, s.cap),
            (s.on, s.accent),
            (s.lit, s.active),
        ] {
            assert!(contrast(a, b) >= 4.5, "{id}: {a:x} on {b:x}");
        }
    }
    assert!(counts.into_iter().all(|n| n == 7 || n == 8));
}
