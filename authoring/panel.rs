use crate::{
    DESIGN,
    app::{AppView, CommandKey, has_model, uses_input},
    device::*,
};
use gedk::{
    audio_controls::typography::tabular,
    platform::{CursorShape, Modifiers},
    prelude::*,
};

const KEY_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];
fn row() -> Div {
    div().flex().items_center().flex_shrink_0().w_full()
}
fn label(s: impl Into<String>, color: Rgba) -> Div {
    div()
        .font_family(PANEL.screen.typography.label.family)
        .text_size(px(11.))
        .line_height(px(15.))
        .text_color(color)
        .whitespace_nowrap()
        .child(s.into())
}
fn number(s: impl Into<String>, color: Rgba) -> Div {
    div()
        .font_family(PANEL.screen.typography.value.family)
        .font_features(tabular())
        .text_size(px(PANEL.screen.typography.value.size))
        .line_height(px(17.))
        .text_color(color)
        .whitespace_nowrap()
        .child(s.into())
}
fn rule() -> Div {
    div().w(px(1.)).h(px(24.)).bg(PANEL.line)
}
fn note_name(n: u8) -> String {
    format!("{}{}", KEY_NAMES[n as usize % 12], n / 12 - 1)
}
impl AppView {
    fn key(
        &self,
        idx: usize,
        text: &str,
        width: f32,
        on: bool,
        action: CommandKey,
        cx: &mut Context<Self>,
    ) -> Div {
        let f = self.focus[idx].clone();
        let disabled = matches!(action, CommandKey::Octave(-1)) && self.bank.key < 36
            || matches!(action, CommandKey::Octave(1)) && self.bank.key >= 84
            || matches!(action, CommandKey::Save(_))
                && (self.busy() || self.failed || self.source == 4)
            || matches!(action, CommandKey::Record | CommandKey::Panic) && self.player.is_none();
        let black = matches!(action, CommandKey::Key(_)) && text.contains('#');
        let (bg, fg) = if disabled {
            (PANEL.key, PANEL.disabled)
        } else if on {
            (PANEL.selected, PANEL.selected_ink)
        } else if black {
            (PANEL.sharp, PANEL.sharp_ink)
        } else {
            (PANEL.key, PANEL.key_ink)
        };
        let ty = PANEL.screen.typography;
        let caption = if matches!(action, CommandKey::Key(_)) {
            text.to_string()
        } else {
            ty.legend(text)
        };
        let size = ty.action.fit(cx, &caption, width - 4.);
        let title = match action {
            CommandKey::Key(k) => format!("Note {}", note_name(k)),
            CommandKey::Source(4) => "Live input".into(),
            CommandKey::Panic => "Release all notes".into(),
            CommandKey::Tempo(-1) => "Slower".into(),
            CommandKey::Tempo(1) => "Faster".into(),
            CommandKey::Tempo(_) => "Reset tempo".into(),
            _ => text.to_string(),
        };
        div()
            .id(("atlas-key", idx))
            .track_focus(&f)
            .flex_shrink_0()
            .w(px(width))
            .h(px(25.))
            .flex()
            .items_center()
            .justify_center()
            .rounded(px(PANEL.key_radius))
            .bg(bg)
            .border_1()
            .border_color(if on { PANEL.accent } else { PANEL.line })
            .focus(|s| s.border_color(PANEL.print))
            .hover(|s| s.border_color(PANEL.accent))
            .cursor(CursorShape::PointingHand)
            .a11y_name(title)
            .a11y_role(AccessibilityRole::Button)
            .a11y_selected(on)
            .a11y_disabled(disabled)
            .on_click(cx.listener(move |s, _: &ClickEvent, w, cx| {
                if !disabled {
                    w.focus(&f, cx);
                    s.perform(action, cx)
                }
            }))
            .on_key_down(cx.listener(move |s, e: &KeyDownEvent, w, cx| {
                if !disabled
                    && !e.is_held
                    && matches!(e.keystroke.key.as_str(), "enter" | "space" | " ")
                {
                    s.perform(action, cx);
                    w.stop_propagation()
                }
            }))
            .child(
                label(caption, fg)
                    .font_family(ty.action.family)
                    .text_size(px(size)),
            )
    }
    fn dial(&self, i: usize, cx: &mut Context<Self>) -> Div {
        let v = self.value(i);
        let name = if i == 4 { "Level" } else { LABELS[i] };
        let read = if i == 4 {
            if v < 0.0001 {
                "-inf dB".into()
            } else {
                format!("{:.1} dB", 20. * v.log10())
            }
        } else {
            match (ID, i) {
                (99, 0) => format!("{:.2}x", 0.5 * 32f32.powf(v)),
                (99, 1 | 2) => format!("{:.2}x", 0.25 * 16f32.powf(v)),
                (99, 3) => format!("{:.2}", 1. + 7. * v),
                (78, 0) => format!(
                    "{} ms",
                    [20, 40, 80, 120, 220, 400][(v * 5.).round() as usize]
                ),
                (87, 0) => ["Room", "Plate", "Hall", "Cathedral", "Cosmos"]
                    [(v * 4.).round() as usize]
                    .into(),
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
                _ => format!("{:.0}%", v * 100.),
            }
        };
        let ty = PANEL.screen.typography;
        let caption = ty.legend(name);
        let name_size = ty.label.fit(cx, &caption, 74.);
        let value_size = ty.value.fit(cx, &read, 74.);
        let f = self.focus[30 + i].clone();
        let active = self.drag.is_some_and(|(j, _, _)| j == i);
        let radius = match i {
            0 => 18.,
            4 => 12.,
            _ => 15.,
        };
        div()
            .id(("atlas-dial", i))
            .track_focus(&f)
            .w(px(78.))
            .h(px(92.))
            .flex()
            .flex_col()
            .justify_center()
            .items_center()
            .a11y_role(AccessibilityRole::Slider)
            .a11y_name(format!("Macro {name}"))
            .a11y_value(read.clone())
            .a11y_numeric(v as f64, 0., 1., 0.01)
            .border_1()
            .border_color(if active { PANEL.accent } else { PANEL.face })
            .hover(|s| s.bg(PANEL.key))
            .focus(|s| s.border_color(PANEL.accent))
            .cursor(CursorShape::VSize)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |s, e: &MouseDownEvent, w, cx| {
                    w.focus(&f, cx);
                    if e.click_count == 2 {
                        s.adjust(i, if i == 4 { 0.78 } else { KNOBS[i] });
                    } else {
                        s.drag = Some((i, e.position.y.0, s.value(i)));
                        w.capture_pointer_with_on_cancel(cx.handler(|s, _, cx| {
                            if let Some((j, _, prior)) = s.drag.take() {
                                s.adjust(j, prior);
                                cx.notify()
                            }
                        }));
                    }
                    cx.notify();
                    w.stop_propagation();
                }),
            )
            .on_mouse_move(cx.listener(move |s, e: &MouseMoveEvent, w, cx| {
                if let Some((j, y, start)) = s.drag
                    && i == j
                    && w.dispatching_element_has_pointer_capture()
                {
                    let span = if e.modifiers.contains(Modifiers::SHIFT) {
                        850.
                    } else {
                        130.
                    };
                    s.adjust(i, start + (y - e.position.y.0) / span);
                    cx.notify();
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(move |s, _: &MouseUpEvent, _, cx| {
                    s.drag = None;
                    cx.notify()
                }),
            )
            .on_scroll_wheel(cx.listener(move |s, e: &ScrollWheelEvent, w, cx| {
                let delta = e.delta.pixel_delta(px(24.)).y.0;
                if delta.abs() > 0. {
                    s.adjust(i, s.value(i) - delta.signum() * 0.01);
                    cx.notify();
                    w.stop_propagation()
                }
            }))
            .on_key_down(cx.listener(move |s, e: &KeyDownEvent, w, cx| {
                let step = if e.keystroke.modifiers.contains(Modifiers::SHIFT) {
                    0.001
                } else {
                    0.01
                };
                let val = match e.keystroke.key.as_str() {
                    "up" | "right" => s.value(i) + step,
                    "down" | "left" => s.value(i) - step,
                    "home" => 0.,
                    "end" => 1.,
                    "pageup" => s.value(i) + 0.1,
                    "pagedown" => s.value(i) - 0.1,
                    "escape" => {
                        if let Some((_, _, v)) = s.drag.take() {
                            w.release_pointer_capture();
                            v
                        } else {
                            return;
                        }
                    }
                    _ => return,
                };
                s.adjust(i, val);
                cx.notify();
                w.stop_propagation()
            }))
            .on_a11y_increment(cx.handler(move |s, _, cx| {
                s.adjust(i, s.value(i) + 0.01);
                cx.notify()
            }))
            .on_a11y_decrement(cx.handler(move |s, _, cx| {
                s.adjust(i, s.value(i) - 0.01);
                cx.notify()
            }))
            .on_a11y_set_numeric_value(cx.value_listener(move |s, v: f64, _, cx| {
                s.adjust(i, v as f32);
                cx.notify()
            }))
            .child(
                canvas(move |b, w, _| {
                    let p = |t: f32, r: f32| {
                        let a = (t - 0.5) * 4.72;
                        point(
                            b.origin.x + px(27. + r * a.sin()),
                            b.origin.y + px(26. - r * a.cos()),
                        )
                    };
                    let cap = |w: &mut Window, r: f32, color: Rgba| {
                        w.paint_quad(PaintQuad {
                            corner_radii: gedk::Corners::all(px(r)),
                            ..fill(
                                Bounds::new(
                                    point(b.origin.x + px(27. - r), b.origin.y + px(26. - r)),
                                    size(px(2. * r), px(2. * r)),
                                ),
                                color,
                            )
                        });
                    };
                    cap(w, radius - 2., PANEL.rim);
                    cap(w, radius - 4., PANEL.cap);
                    for (t, c) in [(1., PANEL.line), (v, PANEL.selected)] {
                        if t == 0. {
                            continue;
                        }
                        let mut path = PathBuilder::stroke(px(2.5));
                        path.move_to(p(0., radius));
                        for n in 1..=36 {
                            path.line_to(p(t * n as f32 / 36., radius));
                        }
                        w.paint_path_builder(&mut path, c);
                    }
                    let mut ticks = PathBuilder::stroke(px(1.));
                    for n in 0..=10 {
                        let t = n as f32 * 0.1;
                        ticks.move_to(p(t, radius + 3.));
                        ticks.line_to(p(t, radius + if n % 5 == 0 { 6. } else { 4. }));
                    }
                    w.paint_path_builder(&mut ticks, PANEL.quiet);
                    let mut pointer = PathBuilder::stroke(px(2.));
                    pointer.move_to(p(v, 2.));
                    pointer.line_to(p(v, radius - 4.));
                    w.paint_path_builder(&mut pointer, PANEL.pointer);
                })
                .w(px(54.))
                .h(px(50.)),
            )
            .child(label(caption, PANEL.print).text_size(px(name_size)))
            .child(number(read, PANEL.accent).text_size(px(value_size)))
    }
    fn scope(&self, still: bool) -> Div {
        let (peaks, reading) = if let Some(p) = &self.player {
            p.meters()
        } else {
            (self.output.peaks.clone(), [0.; 2])
        };
        let peak = peaks.iter().flatten().copied().fold(0.0f32, f32::max);
        let meter = if peak < 0.00001 {
            "-inf".into()
        } else {
            format!("{:.1} dB", 20. * peak.log10())
        };
        let spectrum = if let Some(p) = &self.player {
            if still { None } else { p.spectrum() }
        } else {
            self.output.spectrum.clone()
        };
        let info = if spectrum.is_some() {
            "15 Hz · 30 kHz".into()
        } else if reading[0] > 0. && reading[0].is_finite() {
            format!("{:.1} Hz  {:.0}%", reading[0], reading[1] * 100.)
        } else if self.player.is_some() {
            if self.source == 4 {
                "Live input · L / R".into()
            } else {
                "Output · L / R".into()
            }
        } else {
            self.output.info.clone()
        };
        let frozen = still && self.player.is_some();
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(PANEL.screen.well)
            .border_1()
            .border_color(PANEL.screen.dim)
            .p(px(6.))
            .child(
                row()
                    .justify_between()
                    .child(label(info, PANEL.screen.ink))
                    .child(number(
                        meter,
                        if peak >= 1. {
                            PANEL.warning
                        } else {
                            PANEL.screen.ink
                        },
                    )),
            )
            .child(
                canvas(move |b, w, _| {
                    let (x, y) = (b.origin.x.0, b.origin.y.0);
                    let (bw, bh) = (b.size.width.0, b.size.height.0);
                    let pt = |u: f32, v: f32| point(px(x + bw * u), px(y + bh * v));
                    let mut grid = PathBuilder::stroke(px(0.65));
                    for i in 0..=8 {
                        let u = i as f32 / 8.;
                        grid.move_to(pt(u, 0.));
                        grid.line_to(pt(u, 1.));
                    }
                    for i in 0..=4 {
                        let v = i as f32 / 4.;
                        grid.move_to(pt(0., v));
                        grid.line_to(pt(1., v));
                    }
                    w.paint_path_builder(&mut grid, PANEL.grid);
                    if let Some(levels) = &spectrum {
                        let mut bars = PathBuilder::stroke(px(1.));
                        let mut line = PathBuilder::stroke(px(1.6));
                        for (i, &level) in levels.iter().enumerate() {
                            let x = i as f32 / (levels.len() - 1) as f32;
                            let y = crate::stereo::spectrum_y(level) * 0.96 + 0.02;
                            bars.move_to(pt(x, 1.));
                            bars.line_to(pt(x, y));
                            if i == 0 {
                                line.move_to(pt(x, y))
                            } else {
                                line.line_to(pt(x, y))
                            }
                        }
                        w.paint_path_builder(&mut bars, PANEL.bars);
                        w.paint_path_builder(&mut line, PANEL.left);
                        return;
                    }
                    for (ch, color) in [PANEL.left, PANEL.right].into_iter().enumerate() {
                        let mut stroke =
                            PathBuilder::stroke(px((bw / peaks.len().max(1) as f32).max(1.)));
                        let amp = 0.225 / peak.max(0.1);
                        let centre = 0.25 + 0.5 * ch as f32;
                        let value = peaks.iter().map(|v| v[ch]).fold(0.0, f32::max);
                        for (i, v) in peaks.iter().enumerate() {
                            let u = (i as f32 + 0.5) / peaks.len() as f32;
                            let a = if frozen {
                                if u < value { 0.08 } else { 0. }
                            } else {
                                v[ch] * amp
                            };
                            stroke.move_to(pt(u, centre - 0.007 - a));
                            stroke.line_to(pt(u, centre + 0.007 + a));
                        }
                        w.paint_path_builder(&mut stroke, color);
                    }
                })
                .w_full()
                .flex_1(),
            )
    }
    pub fn panel(&self, w: &mut Window, cx: &mut Context<Self>) -> Div {
        use CommandKey::*;
        let ty = PANEL.screen.typography;
        ty.prepare(cx);
        let title_size = ty.label.fit(cx, TITLE, 116.);
        let still = w.prefers_reduced_motion();
        let recording = self.player.as_ref().is_some_and(|p| p.recording());
        let mut top = row()
            .h(px(35.))
            .px(px(6.))
            .gap(px(4.))
            .border_b_1()
            .border_color(PANEL.line)
            .child(self.key(
                0,
                if self.player.is_some() {
                    "Stop"
                } else {
                    "Play"
                },
                48.,
                self.player.is_some(),
                Play,
                cx,
            ))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(9.))
                    .h(px(25.))
                    .px(px(7.))
                    .w(px(165.))
                    .bg(PANEL.screen.well)
                    .child(number(format!("{ID:03}"), PANEL.left))
                    .overflow_hidden()
                    .child(label(TITLE, PANEL.screen.ink).text_size(px(title_size))),
            )
            .child(self.key(1, "A", 28., self.slot == 0, Slot(0), cx))
            .child(self.key(2, "B", 28., self.slot == 1, Slot(1), cx))
            .child(self.key(
                3,
                if self.slot == 0 { "A > B" } else { "B > A" },
                48.,
                false,
                Copy,
                cx,
            ))
            .child(self.key(4, "Reset", 46., false, Reset, cx))
            .child(rule())
            .child(self.key(
                28,
                if recording { "End" } else { "Rec" },
                36.,
                recording,
                Record,
                cx,
            ));
        if uses_input() {
            top = top.child(self.key(5, "Dry", 42., self.bypass, Bypass, cx));
        }
        if let Some(b) = crate::extensions::button(ID) {
            let loaded = self.amp.is_some() || self.extra.is_some();
            top = top.child(self.key(
                6,
                if loaded {
                    "Unload"
                } else if ID == 10 {
                    "OPL/FM"
                } else if has_model() {
                    "NAM/IR"
                } else if b == "Model" && ID != 21 {
                    "ML/IR"
                } else {
                    b
                },
                55.,
                loaded,
                Open(true),
                cx,
            ));
        }
        let status = if !self.message.is_empty() {
            self.message.clone()
        } else if self.busy() {
            "Working".into()
        } else if let Some(p) = &self.player {
            if p.xruns() > 0 {
                format!("{} xruns", p.xruns())
            } else if recording {
                "Recording".into()
            } else {
                format!("{}k  L/R", p.rate() as f32 / 1000.)
            }
        } else if self.bypass {
            "Bypassed".into()
        } else if let Some(f) = &self.extra {
            f.title()
        } else if self.source == 3 {
            self.filename.clone()
        } else if self.source == 4 {
            "JACK in".into()
        } else {
            if crate::extensions::button(ID).is_some() || ROLE == "midi" || ID == 150 {
                "L / R".into()
            } else {
                format!("{} · Stereo", ROLE.to_uppercase())
            }
        };
        if self.busy() {
            top = top.child(
                activity_indicator("work", "Rendering or loading")
                    .pattern(ActivityPattern::Sweep)
                    .size(px(14.)),
            );
        }
        top = top.child(
            div()
                .flex_1()
                .min_w(px(0.))
                .overflow_hidden()
                .text_size(px(11.))
                .text_color(PANEL.quiet)
                .child(TextElement::new(status).truncate()),
        );
        top = top
            .child(self.key(35, "−", 21., false, Tempo(-1), cx))
            .child(self.key(
                36,
                &format!("{} bpm", self.bpm as u32),
                55.,
                false,
                Tempo(0),
                cx,
            ))
            .child(self.key(37, "+", 21., false, Tempo(1), cx));
        if ROLE == "midi" || !self.output.midi.is_empty() {
            top = top.child(self.key(7, "MIDI", 45., false, Save(true), cx));
        }
        if ID == 150 {
            top = top.child(self.key(
                27,
                if crate::console::enabled() {
                    "Send"
                } else {
                    "OSC"
                },
                45.,
                false,
                Packet,
                cx,
            ));
        }
        top = top.child(self.key(8, "WAV", 46., false, Save(false), cx));
        let style = PANEL.screen;
        let slot = div().w(px(318.)).h(px(97.)).flex_shrink_0();
        let slot = match ROLE {
            "wave" => slot.child(
                wavetable(
                    "table",
                    self.user_table.as_ref().unwrap_or(&self.tables),
                    if self.user_table.is_some() {
                        0
                    } else {
                        self.bank.pick
                    },
                )
                .position(self.bank.depth)
                .reset_position(0.33)
                .label("Oscillator bank")
                .look(style)
                .still()
                .on_select(cx.value_listener(|s, i, _, cx| {
                    s.bank.pick = i;
                    s.refresh();
                    cx.notify()
                }))
                .on_position(cx.value_listener(|s, v, _, cx| {
                    s.bank.depth = v;
                    s.refresh();
                    cx.notify()
                }))
                .size_full(),
            ),
            "ir" => slot.child(
                impulse_response(
                    "room",
                    self.user_ir.as_ref().unwrap_or(&self.spaces),
                    if self.user_ir.is_some() {
                        0
                    } else {
                        self.bank.pick
                    },
                )
                .length(if self.user_ir.is_some() {
                    (self.bank.depth / 0.84).min(1.)
                } else {
                    self.bank.depth
                })
                .live(None)
                .label("Impulse bank")
                .look(style)
                .still()
                .on_select(cx.value_listener(|s, i, _, cx| {
                    s.bank.pick = i;
                    s.refresh();
                    cx.notify()
                }))
                .on_length(cx.value_listener(|s, v, _, cx| {
                    s.bank.depth = if s.user_ir.is_some() { v * 0.84 } else { v };
                    s.refresh();
                    cx.notify()
                }))
                .size_full(),
            ),
            _ => slot.child(self.scope(still)),
        };
        let mut main = row()
            .h(px(103.))
            .px(px(6.))
            .border_t_1()
            .border_color(PANEL.line)
            .justify_between()
            .child(slot);
        for i in 0..5 {
            if i == 4 {
                main = main.child(rule());
            }
            main = main.child(self.dial(i, cx));
        }
        let mut bottom = row()
            .h(px(39.))
            .px(px(6.))
            .gap(px(3.))
            .border_t_1()
            .border_color(PANEL.line);
        if let Some(program) = self.extra.as_ref().filter(|f| f.programs() > 0) {
            bottom = bottom
                .child(self.key(39, "◀", 24., false, Program(-1), cx))
                .child(
                    div()
                        .w(px(111.))
                        .overflow_hidden()
                        .text_color(PANEL.accent)
                        .text_size(px(12.))
                        .child(TextElement::new(program.caption()).truncate()),
                )
                .child(self.key(40, "▶", 24., false, Program(1), cx))
        } else if uses_input() {
            for (i, name) in ["Pluck", "Pulse", "Noise"].into_iter().enumerate() {
                bottom = bottom.child(self.key(9 + i, name, 39., self.source == i, Source(i), cx));
            }
            bottom = bottom.child(self.key(12, "Load", 37., self.source == 3, Open(false), cx));
        } else {
            bottom = bottom
                .child(label(EDITOR.label(), PANEL.quiet).w(px(109.)))
                .child(number("MIDI", PANEL.quiet).w(px(51.)));
        }
        bottom = bottom
            .child(self.key(29, "Live", 36., self.source == 4, Source(4), cx))
            .child(self.key(38, "Off", 30., false, Panic, cx))
            .child(rule())
            .child(self.key(13, "Oct ↓", 40., false, Octave(-1), cx))
            .child(
                div()
                    .w(px(33.))
                    .flex()
                    .justify_center()
                    .child(number(note_name(self.bank.key), PANEL.accent)),
            )
            .child(self.key(14, "Oct ↑", 40., false, Octave(1), cx));
        let base = self.bank.key / 12 * 12;
        for i in 0..12 {
            let n = base + i;
            bottom = bottom.child(self.key(
                15 + i as usize,
                KEY_NAMES[n as usize % 12],
                28.,
                n == self.bank.key,
                Key(n),
                cx,
            ));
        }
        div()
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(PANEL.face)
            .text_color(PANEL.print)
            .font_family(PANEL.screen.typography.label.family)
            .whitespace_nowrap()
            .child(top)
            .child(self.editor.clone())
            .child(main)
            .child(bottom)
    }
}

use gedk::audio_controls::panel_colors;
use std::sync::LazyLock;
static PANEL: LazyLock<Panel> = LazyLock::new(|| Panel::new(DESIGN));

struct Panel {
    screen: WavetableStyle,
    face: Rgba,
    print: Rgba,
    quiet: Rgba,
    accent: Rgba,
    line: Rgba,
    cap: Rgba,
    rim: Rgba,
    pointer: Rgba,
    key: Rgba,
    sharp: Rgba,
    selected: Rgba,
    selected_ink: Rgba,
    key_ink: Rgba,
    sharp_ink: Rgba,
    disabled: Rgba,
    key_radius: f32,
    grid: Rgba,
    bars: Rgba,
    left: Rgba,
    right: Rgba,
    warning: Rgba,
}

fn mix(a: Rgba, b: Rgba, t: f32) -> Rgba {
    let c = |x, y| x + (y - x) * t;
    Rgba::new(c(a.r, b.r), c(a.g, b.g), c(a.b, b.b), 1.)
}

fn contrast(a: Rgba, b: Rgba) -> f32 {
    let luminance = |color: Rgba| {
        let linear = |x: f32| {
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        };
        linear(color.r) * 0.2126 + linear(color.g) * 0.7152 + linear(color.b) * 0.0722 + 0.05
    };
    let ratio = luminance(a) / luminance(b);
    ratio.max(ratio.recip())
}

// The front panel and its display can have opposite polarity. Keep the system
// hue where it passes, adjusting only the affected foreground otherwise.
fn ink(bg: Rgba, fg: Rgba, target: f32) -> Rgba {
    let end = if contrast(bg, rgb(0)) > contrast(bg, rgb(0xffffff)) {
        rgb(0)
    } else {
        rgb(0xffffff)
    };
    for i in 0..20 {
        let value = mix(fg, end, i as f32 / 20.);
        if contrast(bg, value) >= target {
            return value;
        }
    }
    end
}

impl Panel {
    fn new(id: &str) -> Self {
        let mut screen = WavetableStyle::for_design(id).expect("GEDK audio system");
        let (face, print, accent) = panel_colors(id);
        let face = rgb(face);
        let print = ink(face, rgb(print), 4.6);
        let accent = rgb(accent);
        let selected = ink(face, accent, 3.1);
        let key = mix(face, print, 0.09);
        let sharp = mix(face, rgb(0x080809), 0.82);
        let metal = matches!(
            id,
            "studio-heritage-v1"
                | "west-coast-modular-v1"
                | "broadcast-desk-v1"
                | "mastering-rack-v1"
        );
        let cap = if metal {
            rgb(0xbcb8ac)
        } else {
            mix(face, print, 0.15)
        };
        let line = mix(face, print, 0.25);
        screen.ink = ink(screen.well, screen.ink, 4.6);
        let left = ink(screen.well, screen.hot, 4.6);
        let right = ink(screen.well, mix(screen.ink, screen.well, 0.25), 3.1);
        Self {
            screen,
            face,
            print,
            line,
            cap,
            selected,
            key,
            sharp,
            left,
            right,
            quiet: ink(face, mix(face, print, 0.7), 4.6),
            accent: ink(face, accent, 4.6),
            rim: if metal { rgb(0x252525) } else { line },
            pointer: ink(cap, if metal { rgb(0) } else { print }, 4.6),
            selected_ink: ink(selected, face, 4.6),
            key_ink: ink(key, print, 4.6),
            sharp_ink: ink(sharp, rgb(0xeeeeee), 4.6),
            disabled: ink(key, mix(key, print, 0.59), 4.6),
            key_radius: if id == "playroom-v1" {
                10.
            } else {
                screen.radius
            },
            grid: mix(screen.well, screen.ink, 0.16),
            bars: mix(screen.well, left, 0.34),
            warning: ink(screen.well, rgb(0xe43329), 4.6),
        }
    }
}

#[test]
fn panel_ink_contrast() {
    let p = &*PANEL;
    for (bg, fg) in [
        (p.face, p.print),
        (p.face, p.quiet),
        (p.face, p.accent),
        (p.key, p.key_ink),
        (p.sharp, p.sharp_ink),
        (p.selected, p.selected_ink),
        (p.key, p.disabled),
        (p.cap, p.pointer),
        (p.screen.well, p.screen.ink),
        (p.screen.well, p.left),
        (p.screen.well, p.warning),
    ] {
        assert!(contrast(bg, fg) >= 4.5, "{DESIGN} {bg:?} {fg:?}");
    }
    assert!(contrast(p.face, p.selected) >= 3.);
    assert!(contrast(p.screen.well, p.right) >= 3.);
}

#[test]
fn panel_text_fits() {
    use crate::device::{LABELS, TITLE};
    let mut app = App::new();
    let _ = app.load_bundled_fonts();
    let ty = PANEL.screen.typography;
    ty.prepare(&mut app);
    let mut check = |font: gedk::audio_controls::typography::Face, text: &str, max: f32| {
        let size = font.fit(&mut app, text, max);
        let measured = app
            .measure_text_with_features(text, Some(font.family), size, Some("tnum=1"))
            .0;
        assert!(
            measured <= max,
            "{DESIGN} {text} measures {measured} px on {max} px"
        );
    };
    check(ty.label, TITLE, 116.);
    for label in LABELS {
        check(ty.label, &ty.legend(label), 74.);
    }
    for text in ["-79.9 dB", "100%", "GGD Metal"] {
        check(ty.value, text, 74.);
    }
    for (text, width) in [
        ("Oct ↓", 40.),
        ("Load", 37.),
        ("Pulse", 39.),
        ("120 bpm", 55.),
        ("A > B", 48.),
        ("Unload", 55.),
    ] {
        check(ty.action, &ty.legend(text), width - 4.);
    }
}
