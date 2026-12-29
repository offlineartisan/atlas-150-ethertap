//! Drive the native editor through the same events sent by the host adapters.
//! ATLAS_CAPTURE optionally records unscaled BGRA frames, without compositing.
use super::*;
#[test]
fn atlas_ux() {
    let dest = std::env::var_os("ATLAS_CAPTURE").map(std::path::PathBuf::from);
    for id in 1..=150 {
        let dev = info(id);
        let shared = Arc::new(Shared::new(
            id,
            dev.defaults.map(|v| AtomicU32::new(v.to_bits())),
        ));
        let mut panel = Panel::new(id, shared.clone()).unwrap();
        let mut engine = shared.at_rate(48000.);
        engine.update(&dev.defaults, 120., true);
        engine.midi([0x90, 60, 108]);
        let _ = panel.frame(true);
        let mut best = 0.;
        let mut pixels = vec![];
        for block in 0..30 {
            let mut power = 0.;
            for n in 0..1024 {
                let i = (block * 1024 + n) as f32;
                let x = if dev.instrument {
                    [0.; 2]
                } else {
                    [
                        (i * 0.05759).sin() * 0.28 + (i * 0.113).cos() * 0.094,
                        (i * 0.072).cos() * 0.26,
                    ]
                };
                let y = engine.tick(x);
                assert!(y[0].is_finite() && y[1].is_finite(), "{id}");
                if n % 4 == 0 {
                    shared.capture(y);
                }
                if n >= 384 {
                    power += y[0] * y[0] + y[1] * y[1];
                }
                while engine.pop_midi().is_some() {}
            }
            if block == 2 || (block > 2 && power > best) {
                best = power;
                shared.spectrum.publish(engine.rack.live.spectrum());
                pixels = panel.frame(true).unwrap().to_vec();
            }
        }
        assert_eq!(pixels.len(), 752 * 346 * 4);
        if let Some(out) = &dest {
            std::fs::write(out.join(format!("{id:03}.bgra")), &pixels).unwrap();
        }
        for slot in [0, 1, 2, 3, 4, 10, 11, 12] {
            let (x, y) = if slot < 5 {
                (356. + 88. * slot as f32, 250.)
            } else {
                (94. + 188. * (slot - 10) as f32, 320.)
            };
            let start = shared.values()[slot];
            let sign = if start < 0.5 { 1. } else { -1. };
            panel.pointer(0, x, y, false);
            panel.pointer(1, x, y, false);
            assert_eq!(panel.drag.unwrap().0, slot);
            panel.pointer(0, x, y - 22. * sign, true);
            let fine = shared.values()[slot];
            panel.pointer(0, x, y - 162. * sign, false);
            panel.pointer(2, x, y - 162. * sign, false);
            assert!(panel.drag.is_none());
            assert!(
                (fine - start).abs() < (shared.values()[slot] - start).abs() + 0.0001,
                "{id}/{slot}"
            );
            assert_ne!(start, shared.values()[slot], "{id}/{slot} drag");
            panel.pointer(3, x, y, false);
            assert_eq!(dev.defaults[slot], shared.values()[slot]);
            panel.pointer(if sign > 0. { 4 } else { 5 }, x, y, true);
            assert_ne!(start, shared.values()[slot], "{id}/{slot} wheel");
        }
        panel.pointer(1, 715., 17., false);
        panel.pointer(2, 715., 17., false);
        assert!(shared.values()[5] >= 0.5);
        for (k, x, y) in [
            (0, 614., 85.),
            (1, 614., 85.),
            (0, 614., 64.),
            (2, 614., 64.),
        ] {
            panel.pointer(k, x, y, false);
            let _ = panel.frame(true);
        }
        assert!(!panel.graph);
        panel.pointer(1, 650., 322., false);
        panel.pointer(2, 650., 322., false);
        assert_eq!(dev.defaults, shared.values(), "{id} reset");
        assert_eq!(panel.frame(true).unwrap().len(), pixels.len());
        eprintln!("UX {id:03} ok");
    }
}
