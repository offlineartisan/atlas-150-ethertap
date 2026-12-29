//! The four strips share the host editor's logical hit coordinates. The middle
//! 169 pixels are a native GEDK control with its own focus and pointer handling.
use crate::editor::View;
use gedk::{
    audio_controls::typography::{PanelType, tabular},
    platform::CursorShape,
    prelude::*,
};

#[path = "skin.rs"]
mod skin;
use skin::Skin;
const DESIGNS: [(usize, &str); 150] = include!("designs.rs");
pub(crate) fn design(id: usize) -> &'static str {
    DESIGNS[id - 1].1
}

fn strip(height: f32) -> Div {
    div()
        .w_full()
        .h(px(height))
        .flex_shrink_0()
        .flex()
        .items_center()
}
fn legend(s: Skin, text: impl Into<String>, color: u32) -> Div {
    div()
        .font_family(s.ty.label.family)
        .text_size(px(s.ty.label.size.max(10.5)))
        .line_height(px(15.))
        .text_color(rgb(color))
        .whitespace_nowrap()
        .child(s.ty.legend(&text.into()))
}
fn display(s: Skin, text: impl Into<String>, color: u32) -> Div {
    div()
        .font_family(s.ty.value.family)
        .text_size(px(s.ty.value.size))
        .line_height(px(17.))
        .text_color(rgb(color))
        .whitespace_nowrap()
        .child(text.into())
}
fn db(gain: f32) -> String {
    if gain < 1e-5 {
        "-inf".into()
    } else {
        format!("{:.1}", 20. * gain.log10())
    }
}
fn value(id: usize, slot: usize, v: f32) -> String {
    let role = crate::entry(id).role;
    match (id, slot) {
        (_, 4) => format!("{} dB", db(v)),
        (99, 0) => format!("{:.2}x", 0.5 * 32f32.powf(v)),
        (99, 1 | 2) => format!("{:.2}x", 0.25 * 16f32.powf(v)),
        (99, 3) => format!("{:.2}", 1. + 7. * v),
        (78, 0) => format!(
            "{} ms",
            [20, 40, 80, 120, 220, 400][(v * 5.).round() as usize]
        ),
        (87, 0) => {
            ["Room", "Plate", "Hall", "Cathedral", "Cosmos"][(v * 4.).round() as usize].into()
        }
        (92, 0 | 1) => [
            "GM",
            "AD2",
            "Trivium",
            "EZD 2",
            "EZD 3",
            "GGD Arch",
            "GGD Metal",
            "SSD 5",
            "SD 3",
            "Ugritone",
        ][(v * 9.).round() as usize]
            .into(),
        (121, 0) => [
            "Hall", "Room", "Plate", "Chamber", "Ambience", "Space", "Random", "User",
        ][(v * 7.).round() as usize]
            .into(),
        (123, 2) => if v < 0.5 { "Slow" } else { "Fast" }.into(),
        (122, 0) => if v < 1. / 3. {
            "mu-law"
        } else if v < 2. / 3. {
            "A-law"
        } else {
            "GSM"
        }
        .into(),
        (130, 0) => if v < 0.5 { "Parallel" } else { "6171" }.into(),
        (132, 0 | 2) => format!("{:.0} Hz", 50. * 175f32.powf(v)),
        (132, 1) => format!("{:.3}", 0.45 + 0.532 * v),
        (132, 3) => format!("{:.3}", 0.45 + 0.55 * v),
        (150, 0) => format!("{:.0} BPM", 60. + 120. * v),
        (150, 1) => format!("FX {}", 1 + (v * 3.).round() as u8),
        (150, 2) => if v < 0.5 { "Stereo" } else { "Tap" }.into(),
        (_, 10) if role == "wave" => {
            let tables = crate::tables();
            let index = (v * crate::info(id).steps[10] as f32).round() as usize;
            tables
                .get(index)
                .map_or_else(|| format!("#{}", index + 1), |t| t.name().to_owned())
        }
        (34 | 87 | 121, 10) if v < 0.25 => "No IR".into(),
        (_, 10) if role == "ir" => {
            let spaces = if matches!(id, 4 | 5 | 13 | 27 | 34 | 94) {
                ["Open back", "Twin cone", "Closed stack"]
            } else {
                ["Glass booth", "Live room", "Deep vault"]
            };
            spaces[(v * 2.).round() as usize].into()
        }
        (_, 10) => format!("{:.0}%", v * 200.),
        (_, 11) if !matches!(role, "ir" | "wave") => {
            let offset = (200. * v - 100.).round() as i32;
            match offset.cmp(&0) {
                std::cmp::Ordering::Less => format!("L {}%", -offset),
                std::cmp::Ordering::Greater => format!("R {offset}%"),
                _ => "Center".into(),
            }
        }
        (_, 12) => {
            let names = [
                "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
            ];
            let key = (v * 127.).round() as i32;
            format!("{}{}  {}", names[key as usize % 12], key / 12 - 1, key)
        }
        _ => format!("{:.0}%", 100. * v),
    }
}
fn key(s: Skin, text: &'static str, width: f32, on: bool) -> Div {
    div()
        .w(px(width))
        .h(px(36.))
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .a11y_name(text)
        .a11y_role(AccessibilityRole::Button)
        .a11y_selected(on)
        .cursor(CursorShape::PointingHand)
        .child(
            div()
                .w(px(width - 6.))
                .h(px(25.))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(s.radius))
                .border_1()
                .border_color(rgb(if on { s.lit } else { s.line }))
                .bg(rgb(if on { s.accent } else { s.cap }))
                .hover(move |el| el.border_color(rgb(s.lit)))
                .child(legend(s, text, if on { s.on } else { s.print })),
        )
}

pub(crate) fn load_action(id: usize) -> Option<&'static str> {
    if id == 150 {
        Some(if crate::console::enabled() {
            "Send OSC"
        } else {
            "Save OSC"
        })
    } else if matches!(id, 4 | 13 | 27 | 34) {
        Some("NAM / IR")
    } else if let Some(name) = crate::extensions::button(id) {
        Some(match name {
            "DX7" if id == 10 => "OPL / FM",
            "Bank" => "File / bank",
            "Table" => "WT / SCL",
            "Tuning" if id == 96 => "Clip / SCL",
            "Tuning" => "Tuning",
            "Model" if id != 21 => "ML / IR",
            "Model" => "Load ML",
            "IR" => "Load IR",
            _ => "DX7 / SCL",
        })
    } else if crate::entry(id).role == "sample" && id != 96 {
        Some("Load audio")
    } else {
        None
    }
}
fn header(view: &View) -> Div {
    let s = Skin::new(view.id);
    let name = crate::info(view.id).name;
    let name = name.splitn(3, ' ').nth(2).unwrap_or(name);
    let (title, source) = name.split_once(" (").unwrap_or((name, ""));
    let source = view
        .media_name
        .as_deref()
        .unwrap_or_else(|| source.trim_end_matches(')'));
    let load = load_action(view.id);
    let bypass = view.params[5] >= 0.5;
    let status = if view.message.is_empty() {
        if bypass {
            "Bypassed"
        } else if view.active.is_some() {
            "Shift for fine"
        } else {
            "Ready"
        }
    } else {
        view.message.as_str()
    };
    let mut row = strip(36.)
        .border_b_1()
        .border_color(rgb(s.line))
        .child(
            div()
                .flex()
                .items_center()
                .flex_shrink_0()
                .w(px(104.))
                .pl(px(9.))
                .gap(px(6.))
                .child(
                    canvas(move |b, w, _| {
                        let mut bars = PathBuilder::stroke(px(2.));
                        for (i, h) in [3., 8., 5., 11., 7., 3.].into_iter().enumerate() {
                            let x = b.origin.x + px(1. + 3. * i as f32);
                            bars.move_to(point(x, b.origin.y + px(12. - h)));
                            bars.line_to(point(x, b.origin.y + px(12.)));
                        }
                        w.paint_path_builder(&mut bars, rgb(s.accent));
                    })
                    .w(px(17.))
                    .h(px(13.)),
                )
                .child(legend(s, "ATLAS", s.print).font_weight(FontWeight::BOLD))
                .child(display(s, format!("{:03}", view.id), s.lit)),
        )
        .child(if let Some(program) = &view.program {
            strip(25.)
                .w(px(344.))
                .px(px(5.))
                .justify_between()
                .overflow_hidden()
                .cursor(CursorShape::PointingHand)
                .child(display(s, "◀", s.lit))
                .child(display(s, program, s.print).overflow_hidden())
                .child(display(s, "▶", s.lit))
        } else {
            div()
                .w(px(if load.is_some() { 344. } else { 430. }))
                .flex_shrink_0()
                .h(px(20.))
                .pl(px(10.))
                .border_l_1()
                .border_color(rgb(s.line))
                .flex()
                .items_center()
                .gap(px(9.))
                .overflow_hidden()
                .child(
                    legend(s, title, s.print)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_size(px(13.))
                        .flex_shrink_0(),
                )
                .child(legend(s, source, s.quiet).overflow_hidden())
        })
        .child(
            div()
                .flex_shrink_0()
                .w(px(148.))
                .h(px(24.))
                .px(px(7.))
                .gap(px(6.))
                .bg(rgb(s.well))
                .flex()
                .items_center()
                .overflow_hidden()
                .child(
                    div()
                        .w(px(5.))
                        .h(px(5.))
                        .rounded(px(3.))
                        .flex_shrink_0()
                        .bg(rgb(if bypass { s.dim } else { s.ink })),
                )
                .child(display(s, status, if bypass { s.dim } else { s.ink }).text_size(px(12.))),
        );
    if let Some(load) = load {
        row = row.child(key(
            s,
            if view.loaded { "Unload" } else { load },
            86.,
            view.loaded,
        ));
    }
    row.child(key(s, "Bypass", 70., bypass))
}

fn scope(view: &View) -> Div {
    let s = Skin::new(view.id);
    let peaks = view.scope;
    let spectrum = view.spectrum.clone();
    let mut readouts = div()
        .h_full()
        .w(px(76.))
        .flex_shrink_0()
        .flex()
        .flex_col()
        .justify_center();
    for (ch, color) in [s.ink, s.second].into_iter().enumerate() {
        let peak = peaks.iter().map(|v| v[ch].abs()).fold(0f32, f32::max);
        readouts = readouts.child(
            strip(27.)
                .justify_between()
                .px(px(3.))
                .child(display(s, if ch == 0 { "L" } else { "R" }, color))
                .child(display(s, db(peak), if peak >= 1. { s.hot } else { color })),
        );
    }
    let plot = canvas(move |bounds, w, _| {
        let at = |x: f32, y: f32| {
            point(
                bounds.origin.x + px(x * bounds.size.width.0),
                bounds.origin.y + px(y * (bounds.size.height.0 - 1.)),
            )
        };
        let mut grid = PathBuilder::stroke(px(0.8));
        for i in 0..=12 {
            let x = i as f32 / 12.;
            grid.move_to(at(x, 0.));
            grid.line_to(at(x, 1.));
        }
        for i in 0..=8 {
            let y = i as f32 / 8.;
            grid.move_to(at(0., y));
            grid.line_to(at(1., y));
        }
        w.paint_path_builder(&mut grid, rgb(s.grid));
        if let Some(levels) = &spectrum {
            let mut bars = PathBuilder::stroke(px(1.));
            let mut line = PathBuilder::stroke(px(1.6));
            for (i, &level) in levels.iter().enumerate() {
                let x = i as f32 / (levels.len() - 1) as f32;
                let y = crate::stereo::spectrum_y(level) * 0.96 + 0.02;
                bars.move_to(at(x, 1.));
                bars.line_to(at(x, y));
                if i == 0 {
                    line.move_to(at(x, y))
                } else {
                    line.line_to(at(x, y))
                }
            }
            w.paint_path_builder(&mut bars, rgb(s.grid));
            w.paint_path_builder(&mut line, rgb(s.ink));
            return;
        }
        for (ch, color) in [s.ink, s.second].into_iter().enumerate() {
            let y = 0.25 + ch as f32 * 0.5;
            if matches!(s.style, 0 | 5 | 8 | 9 | 16 | 19) {
                let level = peaks.iter().map(|p| p[ch].abs()).fold(0f32, f32::max);
                let u = ((20. * level.max(0.0001).log10() + 48.) / 48.).clamp(0., 1.);
                for i in 0..32 {
                    let x = (i as f32 + 0.5) / 32.;
                    let mut segment = PathBuilder::stroke(px(4.));
                    segment.move_to(at(x, y - 0.14));
                    segment.line_to(at(x, y + 0.14));
                    w.paint_path_builder(
                        &mut segment,
                        rgb(if x > u {
                            s.grid
                        } else if i >= 30 {
                            s.hot
                        } else {
                            color
                        }),
                    );
                }
                continue;
            }
            let mut zero = PathBuilder::stroke(px(1.));
            zero.move_to(at(0., y));
            zero.line_to(at(1., y));
            w.paint_path_builder(&mut zero, rgb(s.grid));
            let mut trace =
                PathBuilder::stroke(px((bounds.size.width.0 / peaks.len() as f32).max(1.)));
            for (i, v) in peaks.iter().enumerate() {
                let x = (i as f32 + 0.5) / peaks.len() as f32;
                let h = 0.007 + v[ch].abs().clamp(0., 1.).sqrt() * 0.224;
                trace.move_to(at(x, y - h));
                trace.line_to(at(x, y + h));
            }
            w.paint_path_builder(&mut trace, rgb(color));
        }
    })
    .flex_1()
    .h_full();
    div().w(px(312.)).h_full().flex_shrink_0().p(px(6.)).child(
        div()
            .size_full()
            .flex()
            .flex_col()
            .px(px(6.))
            .py(px(4.))
            .bg(rgb(s.well))
            .rounded(px(s.radius))
            .border_1()
            .border_color(rgb(s.line))
            .child(
                strip(15.)
                    .justify_between()
                    .child(legend(
                        s,
                        if matches!(view.id, 90 | 114) {
                            "15 Hz · 30 kHz"
                        } else {
                            "Stereo out"
                        },
                        s.dim,
                    ))
                    .child(legend(s, "Peak  dBFS", s.dim)),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .flex_1()
                    .gap(px(6.))
                    .child(plot)
                    .child(readouts),
            ),
    )
}
fn knob(view: &View, i: usize) -> Div {
    let s = Skin::new(view.id);
    let active = view.active == Some(i);
    let v = view.params[i].clamp(0., 1.);
    let mut text = match (i, view.media_kind) {
        (10, 5 | 6) => "User".into(),
        (11, 5) => format!("{}%", (100. * (v / 0.84).min(1.)).round()),
        _ => value(view.id, i, v),
    };
    if active && text.ends_with('%') {
        text = format!("{:.1}%", v * 100.);
    }
    let name = crate::info(view.id).labels[i];
    let accent = if active {
        s.lit
    } else if i == 4 {
        s.print
    } else {
        s.lit
    };
    let graphic = canvas(move |b, w, _| {
        let (dial, pin) = s.dial(i);
        if matches!(s.style, 2 | 5 | 7 | 19) {
            let at = |x: f32, y: f32| point(b.origin.x + px(x), b.origin.y + px(y));
            let mut ruler = PathBuilder::stroke(px(1.));
            for n in 0..=10 {
                let y = 6. + 4. * n as f32;
                let d = if n % 5 == 0 { 16. } else { 12. };
                ruler.move_to(at(28. - d, y));
                ruler.line_to(at(28. + d, y));
            }
            w.paint_path_builder(&mut ruler, rgb(s.line));
            let y = 46. - 40. * v;
            for (from, to, width, c) in [
                (6., 46., 6., s.well),
                (y, 46., 2., s.lit),
                (y - 5., y + 5., 19., s.print),
                (y - 1., y + 1., 19., s.face),
            ] {
                let mut p = PathBuilder::stroke(px(width));
                p.move_to(at(28., from));
                p.line_to(at(28., to));
                w.paint_path_builder(&mut p, rgb(c));
            }
            return;
        }
        let radius = if i == 0 {
            20.
        } else if i == 4 {
            16.
        } else {
            18.
        };
        let pt = |v: f32, r: f32| {
            let a = (v - 0.5) * 4.72;
            point(
                b.origin.x + px(28. + a.sin() * r),
                b.origin.y + px(27. - a.cos() * r),
            )
        };
        let mut fill = PathBuilder::fill();
        fill.circle(pt(0., 0.), px(radius - 3.));
        w.paint_path_builder(&mut fill, rgb(dial));
        for (end, color) in [(1., s.line), (v, accent)] {
            if end <= 0. {
                continue;
            }
            let mut arc = PathBuilder::stroke(px(if matches!(s.style, 3 | 4 | 6 | 12 | 14) {
                1.2
            } else {
                2.5
            }));
            arc.move_to(pt(0., radius));
            for n in 1..=40 {
                arc.line_to(pt(end * n as f32 / 40., radius));
            }
            w.paint_path_builder(&mut arc, rgb(color));
        }
        let mut marks = PathBuilder::stroke(px(1.));
        for n in 0..=20 {
            let u = n as f32 / 20.;
            marks.move_to(pt(u, radius + 3.));
            marks.line_to(pt(u, radius + if n % 5 == 0 { 6. } else { 4.5 }));
        }
        w.paint_path_builder(&mut marks, rgb(if active { s.lit } else { s.quiet }));
        let mut pointer = PathBuilder::stroke(px(2.));
        pointer.move_to(pt(
            v,
            if matches!(s.style, 0 | 1 | 8 | 9 | 11 | 16) {
                radius * 0.45
            } else {
                2.
            },
        ));
        pointer.line_to(pt(v, radius - 3.));
        w.paint_path_builder(&mut pointer, rgb(pin));
    })
    .w(px(56.))
    .h(px(52.));
    div()
        .w(px(88.))
        .h_full()
        .flex_shrink_0()
        .flex()
        .flex_col()
        .justify_center()
        .items_center()
        .border_1()
        .border_color(rgb(if active { s.lit } else { s.face }))
        .bg(rgb(if active { s.active } else { s.face }))
        .hover(move |el| el.bg(rgb(s.hover)))
        .cursor(CursorShape::VSize)
        .a11y_role(AccessibilityRole::Slider)
        .a11y_name(name)
        .a11y_value(text.clone())
        .a11y_numeric(v as f64, 0., 1., 0.01)
        .child(legend(s, name, if active { s.lit } else { s.print }))
        .child(graphic)
        .child(display(s, text, if active { s.lit } else { accent }))
}
fn track(view: &View, slot: usize) -> Div {
    let s = Skin::new(view.id);
    let v = view.params[slot].clamp(0., 1.);
    let active = view.active == Some(slot);
    let name = if slot == 12 {
        "Root key"
    } else {
        crate::info(view.id).labels[slot]
    };
    let text = value(view.id, slot, v);
    let steps = crate::info(view.id).steps[slot];
    let bipolar = slot == 11 && name == "Balance";
    let marks = canvas(move |b, w, _| {
        let at = |x: f32, y: f32| {
            point(
                b.origin.x + px(1. + x * (b.size.width.0 - 2.)),
                b.origin.y + px(y),
            )
        };
        let mut path = PathBuilder::stroke(px(2.));
        path.move_to(at(0., 5.));
        path.line_to(at(1., 5.));
        w.paint_path_builder(&mut path, rgb(s.line));
        let start = if bipolar { 0.5 } else { 0. };
        if v != start {
            let mut fill = PathBuilder::stroke(px(2.));
            fill.move_to(at(start, 5.));
            fill.line_to(at(v, 5.));
            w.paint_path_builder(&mut fill, rgb(s.lit));
        }
        let mut ticks = PathBuilder::stroke(px(1.));
        let divisions = if steps > 0 && steps < 20 { steps } else { 4 };
        for n in 0..=divisions {
            let u = n as f32 / divisions as f32;
            ticks.move_to(at(u, 3.));
            ticks.line_to(at(u, 7.));
        }
        w.paint_path_builder(&mut ticks, rgb(s.quiet));
        let mut cursor = PathBuilder::stroke(px(3.));
        cursor.move_to(at(v, 0.5));
        cursor.line_to(at(v, 9.5));
        w.paint_path_builder(&mut cursor, rgb(if active { s.print } else { s.lit }));
    })
    .w_full()
    .h(px(10.));
    div()
        .w(px(188.))
        .h_full()
        .flex_shrink_0()
        .flex()
        .flex_col()
        .justify_center()
        .gap(px(3.))
        .px(px(9.))
        .border_r_1()
        .border_color(rgb(s.line))
        .bg(rgb(if active { s.active } else { s.face }))
        .hover(move |el| el.bg(rgb(s.hover)))
        .cursor(CursorShape::VSize)
        .a11y_role(AccessibilityRole::Slider)
        .a11y_name(name)
        .a11y_value(text.clone())
        .a11y_numeric(
            v as f64,
            0.,
            1.,
            if steps > 0 { 1. / steps as f64 } else { 0.01 },
        )
        .child(
            strip(17.)
                .justify_between()
                .child(legend(s, name, s.print))
                .child(display(s, text, s.lit)),
        )
        .child(marks)
}

impl gedk::prelude::Render for View {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let s = Skin::new(self.id);
        s.ty.prepare(cx);
        let mut macros = strip(97.)
            .border_t_1()
            .border_color(rgb(s.line))
            .child(scope(self));
        for i in 0..5 {
            macros = macros.child(knob(self, i));
        }
        div()
            .w(px(752.))
            .h(px(346.))
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(rgb(s.face))
            .font_family(s.ty.label.family)
            .font_features(tabular())
            .text_color(rgb(s.print))
            .whitespace_nowrap()
            .child(header(self))
            .child(self.editor.clone())
            .child(macros)
            .child(
                strip(44.)
                    .border_t_1()
                    .border_color(rgb(s.line))
                    .child(track(self, 10))
                    .child(track(self, 11))
                    .child(track(self, 12))
                    .child(
                        div()
                            .w(px(188.))
                            .h_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(key(s, "Reset patch", 178., false)),
                    ),
            )
    }
}
