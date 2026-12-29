//! File and project media for Atlas. All entry points run outside process().
//! Keep the original bytes, never a pathname, so a restored session is portable.
use crate::clip_io::{read_clip, resample};
use crate::{rate_bridge::StereoAmp, stereo::Samples};
use std::{fs::File, io::Read, path::Path, sync::Arc};

const SAMPLE_LIMIT: usize = 64 * 1024 * 1024;
const MODEL_LIMIT: usize = 16 * 1024 * 1024;

#[derive(Clone)]
pub struct Media {
    bytes: Arc<Vec<u8>>,
    clip: Option<(Samples, f32)>,
    extra: Option<crate::extensions::File>,
}

pub struct Prepared {
    pub extra: Option<crate::extensions::Prepared>,
    pub clip: Option<Samples>,
    pub amp: Option<Box<StereoAmp>>,
}

#[derive(Clone, Copy)]
enum Kind {
    Model,
    Sample,
}

impl Kind {
    fn for_id(id: usize) -> Result<Self, String> {
        match id {
            4 | 13 | 27 | 34 => Ok(Self::Model),
            1..=crate::COUNT if crate::entry(id).role == "sample" => Ok(Self::Sample),
            _ => Err("This Atlas device does not accept external media".into()),
        }
    }

    fn limit(self) -> usize {
        match self {
            Self::Model => MODEL_LIMIT,
            Self::Sample => SAMPLE_LIMIT,
        }
    }

    fn check(self, len: u64) -> Result<(), String> {
        if len == 0 {
            return Err("Empty media".into());
        }
        if len > self.limit() as u64 {
            return Err(format!("Media exceeds {} MiB", self.limit() >> 20));
        }
        Ok(())
    }
}

impl Media {
    pub fn bank(&self) -> Option<&crate::extensions::File> {
        self.extra.as_ref().filter(|f| f.programs() > 0)
    }
    pub fn step(&mut self, by: i32) {
        if let Some(f) = &mut self.extra {
            f.step(by)
        }
    }
    pub fn title(&self) -> Option<String> {
        self.extra.as_ref().map(|f| f.title())
    }
    pub fn kind(&self) -> u8 {
        self.extra.as_ref().map_or(0, |f| f.kind())
    }
    pub fn open(id: usize, path: &Path) -> Result<Self, String> {
        if crate::extensions::accepts(id, path) {
            let file = crate::extensions::File::open(id, path)?;
            if file.encode().len() > crate::extensions::MAX_BYTES {
                return Err("Encoded bank exceeds 128 MiB".into());
            }
            return Ok(Self {
                bytes: Arc::default(),
                clip: None,
                extra: Some(file),
            });
        }
        let kind = Kind::for_id(id)?;
        // Reject pipes before opening. Cap the actual read too, since a file
        // can grow between the metadata check and the end of the read.
        let metadata = path.metadata().map_err(|e| e.to_string())?;
        if !metadata.is_file() {
            return Err("Select a regular file".into());
        }
        kind.check(metadata.len())?;
        let file = File::open(path).map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(metadata.len() as usize + 1)
            .map_err(|e| e.to_string())?;
        file.take(kind.limit() as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        kind.check(bytes.len() as u64)?;
        Self::from_bytes(kind, bytes)
    }

    /// Original WAV, AIFF or NAM document for the host's length-prefixed state.
    pub fn encode(&self) -> Vec<u8> {
        if let Some(f) = &self.extra {
            return f.encode();
        }
        self.bytes.as_ref().clone()
    }

    /// Validate again on restore. This path performs no filesystem operations.
    pub fn decode(id: usize, bytes: &[u8]) -> Result<Self, String> {
        if crate::extensions::tagged(bytes) {
            let extra = crate::extensions::File::decode(id, bytes)?;
            return Ok(Self {
                bytes: Arc::default(),
                clip: None,
                extra: Some(extra),
            });
        }
        let kind = Kind::for_id(id)?;
        kind.check(bytes.len() as u64)?;
        Self::from_bytes(kind, bytes.to_vec())
    }

    fn from_bytes(kind: Kind, bytes: Vec<u8>) -> Result<Self, String> {
        let clip = match kind {
            Kind::Sample => Some(read_clip(&bytes)?),
            Kind::Model => {
                // Validate the same mono topology and rate limits as Workbench.
                StereoAmp::new(model_text(&bytes)?, 48_000.)?;
                None
            }
        };
        Ok(Self {
            bytes: Arc::new(bytes),
            extra: None,
            clip,
        })
    }

    pub fn populate(&self, model: &mut gedk::audio_controls::ControlModel) {
        if let Some((clip, rate)) = &self.clip {
            crate::clip_io::populate(model, clip, *rate);
        }
    }
    /// Build a fresh pair of model states or a clip on the host's sample clock.
    pub fn prepare(&self, rate: f32) -> Result<Prepared, String> {
        if !(8_000.0..=384_000.0).contains(&rate) {
            return Err("Host rate must be 8–384 kHz".into());
        }
        if let Some(f) = &self.extra {
            return Ok(Prepared {
                extra: Some(f.prepare(rate)?),
                amp: None,
                clip: None,
            });
        }
        match &self.clip {
            Some((frames, source_rate)) => Ok(Prepared {
                extra: None,
                clip: Some(resample(frames, *source_rate, rate)?),
                amp: None,
            }),
            None => Ok(Prepared {
                extra: None,
                clip: None,
                amp: Some(Box::new(StereoAmp::new(model_text(&self.bytes)?, rate)?)),
            }),
        }
    }
}

fn model_text(bytes: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(bytes).map_err(|_| "NAM must be a UTF-8 document".into())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;

    const MODEL:&[u8]=br#"{"version":"0.5.4","architecture":"Linear","config":{"receptive_field":1,"bias":false},"weights":[0.5],"sample_rate":48000}"#;
    pub(crate) fn wav(rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let size = 2 * samples.len() as u32;
        let mut out = b"RIFF".to_vec();
        out.extend((36 + size).to_le_bytes());
        out.extend(b"WAVEfmt ");
        out.extend(16u32.to_le_bytes());
        out.extend(1u16.to_le_bytes());
        out.extend(channels.to_le_bytes());
        out.extend(rate.to_le_bytes());
        out.extend(rate.saturating_mul(u32::from(channels) * 2).to_le_bytes());
        out.extend((channels * 2).to_le_bytes());
        out.extend(16u16.to_le_bytes());
        out.extend(b"data");
        out.extend(size.to_le_bytes());
        for sample in samples {
            out.extend(sample.to_le_bytes());
        }
        out
    }

    fn aiff() -> Vec<u8> {
        let mut out = b"FORM\0\0\0\x34AIFFCOMM\0\0\0\x12".to_vec();
        out.extend(2u16.to_be_bytes());
        out.extend(1u32.to_be_bytes());
        out.extend(16u16.to_be_bytes());
        out.extend([0x40, 0x0e, 0xbb, 0x80, 0, 0, 0, 0, 0, 0]); // 48 kHz
        out.extend(b"SSND\0\0\0\x0e");
        out.extend(2u32.to_be_bytes());
        out.extend(0u32.to_be_bytes());
        out.extend([0x7f, 0x7f]); // 2-byte offset
        out.extend((-8192i16).to_be_bytes());
        out.extend(16384i16.to_be_bytes());
        out
    }

    #[test]
    fn device_routes_include_only_sample_players_and_model_loaders() {
        fn media_traits<T: Clone + Send + Sync>() {}
        media_traits::<Media>();
        let audio = wav(48000, 1, &[123]);
        for id in 0..=crate::COUNT + 1 {
            assert_eq!(
                Media::decode(id, MODEL).is_ok(),
                matches!(id, 4 | 13 | 27 | 34),
                "NAM {id}"
            );
            assert_eq!(
                Media::decode(id, &audio).is_ok(),
                matches!(id, 8 | 24 | 25 | 47 | 81 | 83 | 88 | 96 | 110 | 138),
                "audio {id}"
            );
        }
        assert!(Media::decode(usize::MAX, &audio).is_err());
    }

    #[test]
    fn wav_rate_conversion_preserves_stereo_edges_and_duration() {
        let file = wav(24000, 2, &[16384, -16384, 0, 8192]);
        let media = Media::decode(8, &file).unwrap();
        let native = media.prepare(24000.).unwrap();
        assert!(native.amp.is_none());
        let reused = media.clone().prepare(24000.).unwrap().clip.unwrap();
        assert!(Arc::ptr_eq(&native.clip.unwrap(), &reused));
        assert_eq!(
            media.prepare(48000.).unwrap().clip.unwrap().as_slice(),
            &[[0.5, -0.5], [0.25, -0.125], [0., 0.25], [0., 0.25]]
        );
        assert_eq!(
            media.prepare(8000.).unwrap().clip.unwrap().as_slice(),
            &[[0.5, -0.5]]
        );
        let mono = Media::decode(138, &wav(192000, 1, &[-32768])).unwrap();
        assert_eq!(
            mono.prepare(8000.).unwrap().clip.unwrap().as_slice(),
            &[[-1., -1.]]
        );
        assert_eq!(
            mono.prepare(384000.).unwrap().clip.unwrap().as_slice(),
            &[[-1., -1.]; 2]
        );
        for rate in [f32::INFINITY, f32::NAN, -1., 0., 7999., 384001.] {
            assert!(media.prepare(rate).is_err());
        }
    }

    #[test]
    fn pcm_and_float_depths_preserve_polarity_and_limit_invalid_values() {
        let mut pcm = wav(48000, 2, &[0; 3]);
        pcm[28..32].copy_from_slice(&(48000u32 * 6).to_le_bytes());
        pcm[32..34].copy_from_slice(&6u16.to_le_bytes());
        pcm[34..36].copy_from_slice(&24u16.to_le_bytes());
        pcm[44..].copy_from_slice(&[0, 0, 0xc0, 0, 0, 0x20]);
        let frame = |bytes: &[u8]| {
            Media::decode(25, bytes)
                .unwrap()
                .prepare(48000.)
                .unwrap()
                .clip
                .unwrap()[0]
        };
        assert_eq!(frame(&pcm), [-0.5, 0.25]);

        let mut pcm = wav(48000, 2, &[0; 4]);
        pcm[28..32].copy_from_slice(&(48000u32 * 8).to_le_bytes());
        pcm[32..34].copy_from_slice(&8u16.to_le_bytes());
        pcm[34..36].copy_from_slice(&32u16.to_le_bytes());
        pcm[44..48].copy_from_slice(&i32::MIN.to_le_bytes());
        pcm[48..52].copy_from_slice(&(1i32 << 30).to_le_bytes());
        assert_eq!(frame(&pcm), [-1., 0.5]);

        pcm[20..22].copy_from_slice(&3u16.to_le_bytes());
        pcm[44..48].copy_from_slice(&2.5f32.to_le_bytes());
        pcm[48..52].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(frame(&pcm), [1., 0.]);
    }

    #[test]
    fn aiff_honors_sound_offset_and_restores_the_original_document() {
        let raw = aiff();
        let media = Media::decode(110, &raw).unwrap();
        assert_eq!(media.encode(), raw);
        let source = media.prepare(48000.).unwrap().clip.unwrap();
        assert_eq!(source.as_slice(), &[[-0.25, 0.5]]);
        for (i, v) in [(21, 0), (21, 3), (25, 0), (49, 255)] {
            let mut bad = raw.clone();
            bad[i] = v;
            assert!(Media::decode(110, &bad).is_err());
        }
    }

    #[test]
    fn malformed_or_oversize_payloads_are_rejected_before_playback() {
        for (id, limit) in [(4, MODEL_LIMIT), (8, SAMPLE_LIMIT)] {
            let kind = Kind::for_id(id).unwrap();
            assert!(kind.check(limit as u64).is_ok());
            assert!(kind.check(limit as u64 + 1).is_err());
            assert!(Media::decode(id, &[]).is_err());
            assert!(Media::decode(id, b"/no/path/in/state").is_err());
        }
        let valid = wav(48000, 2, &[1, 2, 3, 4]);
        for len in 0..valid.len() {
            assert!(Media::decode(8, &valid[..len]).is_err());
        }
        for invalid in [
            wav(48000, 0, &[1]),
            wav(48000, 3, &[1, 2, 3]),
            wav(48000, 2, &[1, 2, 3]),
            wav(8000, 1, &[]),
            wav(7999, 1, &[0]),
            wav(192001, 1, &[0]),
        ] {
            assert!(Media::decode(8, &invalid).is_err());
        }
        let mut truncated = valid;
        truncated[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Media::decode(8, &truncated).is_err());
        assert!(Media::decode(8, &wav(8000, 1, &vec![0; 8000 * 360 + 1])).is_err());
        assert!(Media::decode(4, b"{}").is_err());
        assert!(Media::decode(4, &[255]).is_err());
    }

    #[test]
    fn model_preparation_builds_independent_native_and_rate_converted_channels() {
        let media = Media::decode(34, MODEL).unwrap();
        let mut prepared = media.prepare(48000.).unwrap();
        assert!(prepared.clip.is_none());
        let amp = prepared.amp.as_mut().unwrap();
        assert_eq!(amp.latency_frames(), 0);
        assert_eq!(amp.tick([0.75, -0.125]), [0.375, -0.0625]);
        let mut converted = media.clone().prepare(44100.).unwrap().amp.unwrap();
        assert!(converted.latency_frames() > 0);
        let mut peak = 0f32;
        for i in 0..1024 {
            let [a, b] = converted.tick([if i == 0 { 1. } else { 0. }, 0.]);
            assert_eq!(b, 0.);
            assert!(a.is_finite());
            peak = peak.max(a.abs());
        }
        assert!(peak > 0.1);
    }

    #[test]
    fn state_restore_survives_removal_of_both_source_files() {
        let sample = wav(44100, 2, &[1, -2, 3, 4]);
        for (id, bytes, ext) in [(4, MODEL, "nam"), (25, sample.as_slice(), "wav")] {
            let path =
                std::env::temp_dir().join(format!("gedk-atlas-test-{}.{ext}", std::process::id()));
            let mut file = File::create_new(&path).unwrap();
            file.write_all(bytes).unwrap();
            drop(file);
            let result = Media::open(id, &path);
            std::fs::remove_file(&path).unwrap();
            let state = result.unwrap().encode();
            assert_eq!(state, bytes);
            let restored = Media::decode(id, &state).unwrap().prepare(44100.).unwrap();
            assert_eq!(restored.amp.is_some(), id == 4);
            assert_eq!(restored.clip.is_some(), id == 25);
        }
    }
    #[test]
    fn sample_editors_cover_both_channels_and_the_end_of_the_source() {
        use gedk::audio_controls::{ControlKind, ControlModel as M};
        let mut pcm = vec![0i16; 48_000];
        pcm[0] = 8192;
        pcm[47_999] = -16384;
        let media = Media::decode(8, &wav(8000, 2, &pcm)).unwrap();
        let mut slices = ControlKind::Slices.initial();
        media.populate(&mut slices);
        let M::Slices(s) = slices else { panic!() };
        assert_eq!(s.envelope.first(), Some(&0.25));
        assert_eq!(s.envelope.last(), Some(&0.5));
        let mut grains = ControlKind::Grains.initial();
        media.populate(&mut grains);
        let M::Grains(g) = grains else { panic!() };
        assert_eq!(g.waveform(), s.envelope);
        let mut seam = ControlKind::LoopSeam.initial();
        media.populate(&mut seam);
        let M::LoopSeam(l) = seam else { panic!() };
        assert_eq!(l.sample_rate, 8000.);
        assert_eq!(l.duration_ms, 3000.);
        assert_eq!(l.samples().last(), Some(&-0.5));
        let mut zones = ControlKind::VelocityZones.initial();
        media.populate(&mut zones);
        let M::VelocityZones(v) = zones else { panic!() };
        assert!(v.recent_notes.is_empty());
        let mut tiny = ControlKind::LoopSeam.initial();
        Media::decode(25, &wav(8000, 1, &[8192]))
            .unwrap()
            .populate(&mut tiny);
        let M::LoopSeam(short) = tiny else { panic!() };
        assert_eq!(short.samples(), &[0.25; 16]);
        assert_eq!(short.duration_ms, 120.);
    }

    #[test]
    fn frozen_spectrum_tracks_a_late_change_without_stereo_cancellation() {
        use gedk::audio_controls::{ControlKind, ControlModel as M};
        let mut pcm = Vec::new();
        for i in 0..72_000 {
            let hz = if i < 56_000 { 187.5 } else { 375. };
            let x = (16_384. * (i as f32 * hz * std::f32::consts::TAU / 24_000.).sin()) as i16;
            pcm.extend([x, -x]);
        }
        let media = Media::decode(110, &wav(24_000, 2, &pcm)).unwrap();
        let mut model = ControlKind::OvertoneRake.initial();
        media.populate(&mut model);
        let M::OvertoneRake(m) = model else { panic!() };
        assert_eq!((m.spec_cols, m.spec_rows), (64, 48));
        let track = m.fundamental_track();
        assert!((track[0] - 187.5).abs() < 1.);
        assert!((track.last().unwrap() - 375.).abs() < 1.);
    }
}
