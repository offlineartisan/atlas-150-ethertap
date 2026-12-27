//! Render Atlas devices directly in the GEDK DSP stack, without a VST3 host.
use crate::{Engine, assets::Media, info};
use gedk_fx_audio::{AudioError, AudioProcessor, RawMidiMessage};
impl Engine {
    /// Construct a sample or neural instrument off the audio thread.
    /// Use an ordinary Engine::new for factory instruments and effects.
    pub fn with_file(id: usize, rate: f32, path: &std::path::Path) -> Result<Self, String> {
        let media = Media::open(id, path)?;
        let prepared = media.prepare(rate)?;
        let mut engine = Self::new(id, rate);
        media.populate(&mut engine.rack.settings.patch.model);
        if let Some(clip) = prepared.clip {
            if id == 96 {
                engine.rack.settings.external = false;
            }
            engine.rack = crate::stereo::Rack::new(id, rate, engine.rack.settings, clip, false);
        }
        engine.rack.attach(prepared.extra);
        engine.attach_amp(prepared.amp);
        engine.rack.update();
        Ok(engine)
    }
}
impl AudioProcessor for Engine {
    type Event = RawMidiMessage;
    type OutEvent = RawMidiMessage;
    fn num_inputs(&self) -> usize {
        if info(self.id).instrument { 0 } else { 2 }
    }
    fn num_outputs(&self) -> usize {
        2
    }
    /// Supply input events sorted by offset. Excess output messages are drained
    /// if the caller's buffer fills. The returned count never exceeds capacity.
    fn process_block(
        &mut self,
        inputs: &[&[f32]],
        outputs: &mut [&mut [f32]],
        frames: usize,
        events: &[RawMidiMessage],
        messages: &mut [RawMidiMessage],
    ) -> Result<usize, AudioError> {
        let mut incoming = events.iter().peekable();
        let mut written = 0;
        let inputs = if self.num_inputs() == 0 {
            &[][..]
        } else {
            inputs
        };
        for i in 0..frames {
            while let Some(event) = incoming.next_if(|m| m.sample_offset as usize <= i) {
                self.midi(event.data);
            }
            let x = std::array::from_fn(|ch| {
                inputs
                    .get(ch)
                    .and_then(|src| src.get(i))
                    .copied()
                    .unwrap_or(0.)
            });
            let y = self.tick(x);
            for (ch, dst) in outputs.iter_mut().enumerate() {
                if let Some(v) = dst.get_mut(i) {
                    *v = y.get(ch).copied().unwrap_or_default();
                }
            }
            while let Some(data) = self.pop_midi() {
                if let Some(out) = messages.get_mut(written) {
                    *out = RawMidiMessage {
                        data,
                        sample_offset: i as u32,
                    };
                    written += 1;
                }
            }
        }
        Ok(written)
    }
    fn reset(&mut self) {
        Engine::reset(self)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn latency_aligned_bypass() {
        for id in [17, 55, 66, 76, 82, 90, 100, 111, 112, 113, 114, 123] {
            let mut e = Engine::new(id, 48000.);
            let mut p = info(id).defaults;
            p[5] = 1.;
            e.update(&p, 120., true);
            assert_eq!(e.latency_frames(), if id == 123 { 8192 } else { 1024 });
            let x = [0.25, -0.75];
            assert_eq!(e.tick(x), [0.; 2]);
            for _ in 1..e.latency_frames() {
                assert_eq!(e.tick([0.; 2]), [0.; 2]);
            }
            assert_eq!(e.tick([0.; 2]), x);
        }
    }
    #[test]
    fn stereo_stack() {
        let events = [RawMidiMessage {
            data: [0x90, 60, 116],
            sample_offset: 29,
        }];
        let mut l = [0.; 1024];
        let mut r = l;
        let mut instrument = Engine::new(1, 48000.);
        instrument
            .process_block(&[], &mut [&mut l, &mut r], 1024, &events, &mut [])
            .unwrap();
        assert!(l[..29].iter().chain(&r[..29]).all(|x| *x == 0.));
        assert_ne!(l, r);
        let mut fx = Engine::new(4, 48000.);
        let mut a = [0.; 1024];
        let mut b = a;
        fx.process_block(&[&l, &r], &mut [&mut a, &mut b], 1024, &[], &mut [])
            .unwrap();
        assert_ne!(a, b);
        let mut seq = Engine::new(60, 48000.);
        let mut out = [RawMidiMessage::default(); 8];
        let n = seq
            .process_block(&[], &mut [&mut a, &mut b], 1024, &[], &mut out)
            .unwrap();
        assert!(n > 0 && n <= out.len());
        assert!(out[..n].iter().all(|m| m.sample_offset < 1024));
    }
}
