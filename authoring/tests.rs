use crate::*;
use gedk::testing::TestApp;
#[test]
fn native_control_round_trip() {
    let o = window_options();
    let mut t = TestApp::open_window(o.width as f32, o.height as f32, create_app);
    let start = t.read_root().bank.knobs;
    let name = format!("Macro {}", device::LABELS[0]);
    let (x, y) = t.find_by_name(&name).unwrap().center();
    t.press_mouse_at(x, y);
    t.move_mouse(x, y - 28.);
    t.release_mouse_at(x, y - 28.);
    assert_ne!(t.read_root().bank.knobs, start);
    let edited = t.read_root().bank.knobs;
    assert!(t.click_by_name("B"));
    assert_eq!(t.read_root().bank.knobs, start);
    assert!(t.click_by_name("A"));
    assert_eq!(t.read_root().bank.knobs, edited);
    assert!(t.click_by_name("Reset"));
    assert_eq!(t.read_root().bank.knobs, start);
    assert!(t.click_by_name("A > B"));
    t.update_root(|v, cx| v.perform(app::CommandKey::Key(24), cx));
    assert!(t.click_by_name("Oct ↓"));
    assert_eq!(t.read_root().bank.key, 24);
    assert!(t.click_by_name("Oct ↑"));
    assert_eq!(t.read_root().bank.key, 36);
    t.update_root(|v, cx| v.perform(app::CommandKey::Key(95), cx));
    assert!(t.click_by_name("Oct ↑"));
    assert_eq!(t.read_root().bank.key, 95);
    assert!(t.click_by_name("Faster"));
    assert_eq!(t.read_root().bpm, 121.);
    assert!(t.click_by_name("Live input"));
    assert_eq!(t.read_root().source, 4);
    assert!(t.click_by_name("Live input"));
    assert_eq!(t.read_root().source, 0);
    let snap = workbench_state::save(t.read_root());
    assert!(!t.update_root(|v, _| workbench_state::restore(v, &[f64::NAN; 27])));
    assert!(t.update_root(|v, _| workbench_state::restore(v, &snap)));
    assert!(t.find_by_name(device::EDITOR.title()).is_some());
    for node in t.nodes() {
        if node.role == AccessibilityRole::Button {
            assert!(
                node.bounds.origin.x.0 + node.bounds.size.width.0 <= 752.5,
                "{node:?}"
            );
        }
    }
}
#[test]
fn finite_signal_and_exports() {
    let t = TestApp::open_window(752., 346., create_app);
    let v = t.read_root();
    let o = &v.output;
    let frames = stereo::PREVIEW * 2;
    assert_eq!(o.clip.len(), frames);
    assert!(
        o.clip
            .iter()
            .flatten()
            .all(|x| x.is_finite() && x.abs() <= 1.)
    );
    for channel in 0..2 {
        assert!(
            o.clip.iter().any(|x| x[channel].abs() > 1e-6),
            "silent {channel} on {}",
            device::ID
        );
    }
    assert_eq!(
        o.peak,
        o.peaks.iter().flatten().copied().fold(0f32, f32::max)
    );
    let mut dry = v.job();
    dry.settings.bypass = true;
    let expected = dry.input.at(48000).unwrap()[130].map(|x| x * dry.settings.level);
    let bypass = dry.render().unwrap();
    let delay = match device::ID {
        17 | 55 | 66 | 76 | 82 | 90 | 100 | 111 | 112 | 113 | 114 => 1024,
        118 => 44,
        123 => 8192,
        _ => 0,
    };
    assert!(bypass.clip[..delay].iter().all(|&x| x == [0.; 2]));
    assert_eq!(bypass.clip[130 + delay], expected);
    assert!(
        o.clip.iter().any(|x| (x[0] - x[1]).abs() > 1e-5),
        "dual mono on {}",
        device::ID
    );
    let wav = audio::wav(&o.clip);
    let (decoded_stereo, rate) = clip_io::read_clip(&wav).unwrap();
    assert_eq!((decoded_stereo.len(), rate), (frames, 48000.));
    let mut editor = v.bank.model.clone();
    clip_io::populate(&mut editor, &decoded_stereo, rate);
    assert_eq!(wav.len(), frames * 4 + 44);
    let decoded = ImpulseResponse::decode("Round trip", &wav).unwrap();
    assert_eq!(decoded.channel(0).len(), frames);
    assert_eq!(decoded.channel(1).len(), frames);
    assert_eq!(decoded.sample_rate(), 48000.);
    let midi = audio::smf(&[(0, [0x90, 60, 99]), (24000, [0x80, 60, 0])], 120.);
    assert_eq!(&midi[..4], b"MThd");
    assert!(midi.ends_with(&[0x83, 0x60, 0x80, 60, 0, 0, 255, 47, 0]));
    assert!(v.job().render().unwrap().clip == o.clip);
    if app::has_model() {
        let text = r#"{"version":"0.5.4","architecture":"Linear","config":{"receptive_field":1,"bias":false},"weights":[0.25],"sample_rate":24000}"#;
        assert!(device::validate(text).is_ok());
        assert!(device::validate("broken").is_err());
        let mut amp = device::Preamp::new(Some(text), 24000.).unwrap();
        assert_eq!(amp.tick([1., -1.]), [0.25, -0.25]);
        let mut job = v.job();
        job.model = Some(std::sync::Arc::new(text.to_string()));
        assert_ne!(*job.render().unwrap().clip, *o.clip);
    }
    if device::ID == 150 {
        assert_eq!(device::packet(device::KNOBS).unwrap().len(), 24);
    }
    if let Some(folder) = std::env::var_os("ATLAS_CAPTURE") {
        capture(folder);
    }
}

fn capture(folder: std::ffi::OsString) {
    use gedk::platform::{AccessibilityPreferences, Appearance};
    use gedk::software::SoftwareRunner;
    use std::{fs, path::PathBuf};
    let folder = PathBuf::from(folder);
    let id = device::ID;
    let mut r = SoftwareRunner::new((752, 346), 1., create_app).unwrap();
    let _ = r.load_bundled_fonts();
    let v = r.root.read(&r.app);
    if let Some(packet) = device::packet(v.bank.knobs) {
        fs::write(folder.join(format!("{id:03}.osc")), packet).unwrap();
    }
    let file = folder.join(format!("{id:03}.wav"));
    fs::write(file, audio::wav(&v.output.clip)).unwrap();
    if !v.output.midi.is_empty() {
        fs::write(
            folder.join(format!("{id:03}.mid")),
            audio::smf(&v.output.midi, v.output.bpm),
        )
        .unwrap();
    }
    fs::write(
        folder.join(format!("{id:03}.txt")),
        format!(
            "{}\t{}\t{}\t{}\t{}\n",
            device::REPO,
            device::ROLE,
            v.output.peak,
            v.output.midi.len(),
            v.output.info
        ),
    )
    .unwrap();
    for state in 0..if [1, 4, 8, 26, 60, 130, 150].contains(&id) {
        4
    } else {
        1
    } {
        if state == 1 {
            r.root.update(&mut r.app, |v, cx| {
                v.adjust(2, 0.87);
                cx.notify();
            });
            std::thread::sleep(std::time::Duration::from_millis(130));
        }
        if state >= 2 {
            r.window.set_os_preferences(
                Appearance::Dark,
                AccessibilityPreferences {
                    reduce_motion: Some(state == 3),
                    ..Default::default()
                },
            );
            r.root.update(&mut r.app, |v, cx| {
                v.adjust(3, 0.05 * state as f32);
                cx.notify();
            });
        }
        for _ in 0..2 {
            r.window.mark_dirty();
            r.frame([0., 0., 0., 1.]).unwrap();
        }
        let px = r.pixels();
        // Count visible boundaries across the face regardless of hue or polarity.
        // Check each band separately so a missing editor or footer cannot pass.
        assert_eq!(px.len(), 752 * 346 * 4);
        for (start, end) in [(0, 35), (35, 204), (204, 307), (307, 346)] {
            let edges = px[752 * 4 * start..752 * 4 * end]
                .chunks_exact(752 * 4)
                .map(|row| {
                    row.windows(8)
                        .step_by(4)
                        .filter(|pair| (0..3).any(|c| pair[c].abs_diff(pair[c + 4]) > 24))
                        .count()
                })
                .sum::<usize>();
            assert!(
                edges > 900,
                "Atlas {id} {DESIGN} rows {start}..{end}: {edges} edges"
            );
        }
        let name = if state == 0 {
            format!("{id:03}.bgra")
        } else {
            format!("{id:03}-{state}.bgra")
        };
        fs::write(folder.join(name), px).unwrap();
    }
}

#[test]
fn both_drawn_editors_survive_reload() {
    use gedk::audio_controls::ControlEdit::*;
    let mut t = TestApp::open_window(752., 346., create_app);
    let (x, y) = t.find_by_name(device::EDITOR.title()).unwrap().center();
    t.press_mouse_at(x - 55., y - 5.);
    t.move_mouse(x + 35., y + 12.);
    t.release_mouse_at(x + 35., y + 12.);
    let active = t.read_root().bank.model.clone();
    let state = workbench_state::save(t.read_root());
    assert!(state.len() <= 256);
    t.update_root(|v, _| {
        assert!(workbench_state::restore(v, &state));
        assert_eq!(active, v.bank.model);
        let applied = [Press(281.5, 127., true), Drag(376.25, 200., false), Release];
        v.other.edits = applied.to_vec();
        assert!(v.other.model.replay(&applied));
        let other = v.other.model.clone();
        let snap = workbench_state::save(v);
        assert!(snap.len() > 29 && snap.len() <= 256);
        v.other = app::Bank::new(&v.input);
        assert!(!workbench_state::restore(v, &snap[..snap.len() - 1]));
        assert!(workbench_state::restore(v, &snap));
        assert_eq!(v.other.model, other);
        assert_eq!(v.bank.model, active);
        assert!(!v.bank.model.replay(&[Drag(0., 0., false)]));
        assert!(!v.bank.model.replay(&[Press(f32::NAN, 0., false)]));
        assert_eq!(v.bank.model, active);
    });
}

#[test]
fn file_panel_carries_its_media_and_edits() {
    // Standalone exported panels have no dependency on a surrounding suite.
    let Some(folder) = std::env::var_os("ATLAS_EXAMPLES") else {
        return;
    };
    let file = match device::ID {
        4 => "Diffuser.wav",
        5 => "Shape.json",
        10 => "Alloy.opli",
        26 => "Prism.wav",
        47 => "Tines.sfz",
        62 => "Nineteen.scl",
        77 => "Operators.syx",
        81 => "Interval.sf2",
        _ => return,
    };
    use gedk::software::SoftwareRunner;
    use std::{path::PathBuf, sync::Arc};
    let mut r = SoftwareRunner::new((752, 346), 1., create_app).unwrap();
    let _ = r.load_bundled_fonts();
    let asset = extensions::File::open(device::ID, &PathBuf::from(folder).join(file)).unwrap();
    r.root.update(&mut r.app, |v, cx| {
        v.media_id = Some(shelf::put(&asset.encode()).unwrap());
        v.extra = Some(Arc::new(asset));
        if device::ID == 77 {
            v.perform(app::CommandKey::Program(3), cx);
        }
        v.sync_media();
        let want = v.extra.as_ref().unwrap().caption();
        let rendered = v.job().render().unwrap();
        assert!(rendered.peak > 0.);
        let snap = workbench_state::save(v);
        v.extra = None;
        v.media_id = None;
        v.sync_media();
        assert!(workbench_state::restore(v, &snap));
        assert_eq!(v.extra.as_ref().unwrap().caption(), want);
        if device::ID == 77 {
            assert_eq!(v.extra.as_ref().unwrap().program(), 3)
        }
        if device::ID == 26 {
            assert_eq!(v.user_table.as_ref().unwrap()[0].frames(), 16)
        }
        if device::ID == 4 {
            assert!(v.user_ir.is_some())
        }
        assert_eq!(v.job().render().unwrap().clip, rendered.clip);
        v.output = rendered;
        v.restore_pending = false;
        v.sync_editor(cx);
        cx.notify()
    });
    for _ in 0..2 {
        r.window.mark_dirty();
        r.frame([0., 0., 0., 1.]).unwrap();
    }
    if let Some(dir) = std::env::var_os("ATLAS_CAPTURE") {
        std::fs::write(
            PathBuf::from(dir).join(format!("{:03}-file.bgra", device::ID)),
            r.pixels(),
        )
        .unwrap();
    }
}
