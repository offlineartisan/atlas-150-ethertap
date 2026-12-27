//! Full stereo recordings, checked import and display data. Call off the audio thread.
use crate::stereo::Samples;
use gedk::prelude::ImpulseResponse;
use std::{borrow::Cow, sync::Arc};
const MAX_SECONDS: f64 = 360.;
pub fn populate(model: &mut gedk::audio_controls::ControlModel, clip: &[[f32; 2]], rate: f32) {
    use gedk::audio_controls::ControlModel as M;
    if clip.is_empty() {
        return;
    }
    let seconds = clip.len() as f32 / rate;
    let peaks = || display_peaks(clip, 768, false);
    match model {
        M::Orbit(m) => m.set_input_signal(peaks()),
        M::Warp(m) => m.set_waveform(peaks()),
        M::Slices(m) => m.set_recording(peaks()),
        M::Grains(m) => m.set_waveform(&peaks()),
        M::VelocityZones(m) => m.clear_notes(),
        M::LoopSeam(m) => {
            let (start, end) = (m.value(0), m.value(1));
            let waveform = display_peaks(clip, clip.len().clamp(16, 131_072), true);
            // The editor requires at least 120 ms for its two handles.
            // Playback maps the normalized positions onto the actual clip.
            m.set_samples(waveform, (seconds * 1000.).max(120.));
            m.sample_rate = rate;
            m.set_value(0, 0.);
            m.set_value(1, end);
            m.set_value(0, start);
        }
        M::OvertoneRake(m) => {
            m.set_duration_secs(seconds);
            spectral_preview(m, clip, rate);
        }
        _ => {}
    }
}

// Integer column boundaries cover the last frame exactly. Very short clips
// repeat the nearest frame so GEDK still receives a complete display buffer.
fn column(clip: &[[f32; 2]], i: usize, n: usize) -> &[[f32; 2]] {
    let index = |j: usize| (j as u64 * clip.len() as u64 / n as u64) as usize;
    let start = index(i);
    &clip[start..index(i + 1).max(start + 1)]
}

fn display_peaks(clip: &[[f32; 2]], n: usize, signed: bool) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let mut peak = 0f32;
            for frame in column(clip, i, n) {
                for &s in frame {
                    if s.abs() > peak.abs() {
                        peak = s;
                    }
                }
            }
            if signed { peak } else { peak.abs() }
        })
        .collect()
}

// Find the loudest point across both channels of each time column, then
// measure 96 low-frequency bins around that point with a Goertzel bank.
// This summarizes long recordings with bounded spectral work and avoids
// cancellation when the channels are polarity inverses.
fn spectral_preview(
    m: &mut gedk::audio_controls::overtone_rake::Model,
    clip: &[[f32; 2]],
    rate: f32,
) {
    use std::f32::consts::TAU;
    const COLS: usize = 64;
    const ROWS: usize = 48;
    const BINS: usize = ROWS * 2;
    let stride = ((rate / 24_000.).floor() as usize).max(1);
    let effective = rate / stride as f32;
    let n = (effective * 1024. / 24_000.).round() as usize;
    let spacing = effective / n as f32;
    let mut frame = vec![[0.; 2]; n];
    let mut spectrum = vec![0.; COLS * ROWS];
    let mut pitch = vec![m.root_hz; COLS];
    for i in 0..COLS {
        let region = column(clip, i, COLS);
        let mut peak = 0.;
        let mut point = region.len() / 2;
        for (offset, pair) in region.iter().enumerate() {
            let amplitude = pair[0].abs().max(pair[1].abs());
            if amplitude > peak {
                peak = amplitude;
                point = offset;
            }
        }
        let center = clip.len() * i / COLS + point;
        for (t, y) in frame.iter_mut().enumerate() {
            let mut sum = [0.; 2];
            let anchor = center + t * stride;
            if let Some(start) = anchor.checked_sub((n / 2) * stride)
                && let Some(samples) = clip.get(start..)
            {
                for x in samples.iter().take(stride) {
                    sum[0] += x[0];
                    sum[1] += x[1];
                }
            }
            let w = (0.5 - 0.5 * (TAU * t as f32 / n as f32).cos()) / stride as f32;
            *y = [sum[0] * w, sum[1] * w];
        }
        let mut best = 0.0001;
        for k in 1..=BINS {
            let coefficient = 2. * (TAU * k as f32 / n as f32).cos();
            let mut a = [0.; 2];
            let mut b = [0.; 2];
            for x in &frame {
                for c in 0..2 {
                    let y = x[c] + coefficient * a[c] - b[c];
                    b[c] = a[c];
                    a[c] = y;
                }
            }
            let power = |c: usize| a[c] * a[c] + b[c] * b[c] - coefficient * a[c] * b[c];
            let amplitude = power(0).max(power(1)).max(0.).sqrt() * 4. / n as f32;
            if (2..=26).contains(&k) && amplitude > best {
                best = amplitude;
                pitch[i] = k as f32 * spacing;
            }
            let cell = &mut spectrum[(ROWS - 1 - (k - 1) / 2) * COLS + i];
            *cell = f32::max(*cell, (amplitude * 100.).ln_1p() / 101f32.ln());
        }
    }
    m.set_spectrogram(COLS, ROWS, spacing * BINS as f32, spectrum);
    m.set_fundamental_track(pitch);
}

// The GEDK decoder also reads wavetable files, tolerates incomplete frames
// and treats a zero-channel declaration as mono. Validate those fields at
// the host-state boundary before decoding any samples.
fn checked_audio(bytes: &[u8]) -> Result<Cow<'_, [u8]>, String> {
    let big = match (bytes.get(..4), bytes.get(8..12)) {
        (Some(b"RIFF"), Some(b"WAVE")) => false,
        (Some(b"FORM"), Some(b"AIFF" | b"AIFC")) => true,
        _ => return Err("Use a WAV or AIFF recording".into()),
    };
    let word = |b: &[u8]| {
        let v = [b[0], b[1], b[2], b[3]];
        (if big {
            u32::from_be_bytes(v)
        } else {
            u32::from_le_bytes(v)
        }) as usize
    };
    let end = word(&bytes[4..8]).checked_add(8).ok_or("Bad file size")?;
    if end != bytes.len() {
        return Err("Incorrect audio file size".into());
    }
    let mut format = None;
    let mut audio = None;
    let mut next = 12;
    while next < end {
        let header = bytes
            .get(next..next + 8)
            .ok_or("Incomplete audio chunk header")?;
        let size = word(&header[4..]);
        let start = next + 8;
        let stop = start
            .checked_add(size)
            .filter(|&i| i <= end)
            .ok_or("Incomplete audio chunk")?;
        let body = &bytes[start..stop];
        match (big, &header[..4]) {
            (false, b"fmt ") | (true, b"COMM") => {
                if format.replace(body).is_some() {
                    return Err("Multiple audio formats".into());
                }
            }
            (false, b"data") | (true, b"SSND") => {
                if audio.replace((start, body)).is_some() {
                    return Err("Multiple audio streams".into());
                }
            }
            _ => {}
        }
        next = stop + (size & 1);
    }
    let f = format.ok_or("Missing audio format")?;
    let (start, body) = audio.ok_or("Missing audio data")?;
    let (channels, bits, offset) = if big {
        if f.len() < 18 || body.len() < 8 || f[8] & 0x80 != 0 {
            return Err("Invalid AIFF header".into());
        }
        (
            u16::from_be_bytes([f[0], f[1]]),
            u16::from_be_bytes([f[6], f[7]]),
            word(body),
        )
    } else {
        if f.len() < 16 {
            return Err("Invalid WAV header".into());
        }
        (
            u16::from_le_bytes([f[2], f[3]]),
            u16::from_le_bytes([f[14], f[15]]),
            0,
        )
    };
    if !matches!(channels, 1 | 2) || !matches!(bits, 16 | 24 | 32) {
        return Err("Use mono or stereo 16/24/32-bit audio".into());
    }
    let stride = usize::from(channels * (bits / 8));
    let skip = if big {
        offset.checked_add(8).ok_or("Invalid AIFF offset")?
    } else {
        0
    };
    if body.len() <= skip || !(body.len() - skip).is_multiple_of(stride) {
        return Err("Empty or incomplete audio frames".into());
    }
    if big {
        if &bytes[8..12] == b"AIFC" {
            let packing = f.get(18..22).ok_or("Missing AIFF-C encoding")?;
            if matches!(packing, b"fl32" | b"FL32") && bits != 32 {
                return Err("Invalid AIFF-C floating-point depth".into());
            }
        }
        if word(&f[2..6]) != (body.len() - skip) / stride {
            return Err("Incorrect AIFF frame count".into());
        }
        if offset > 0 {
            // GEDK assumes audio starts at the end of the eight-byte SSND
            // header. Remove any alignment prefix from the decoder's copy.
            let sound = &body[skip..];
            let mut normalized = bytes[..start + 8].to_vec();
            normalized[start - 4..start].copy_from_slice(&((8 + sound.len()) as u32).to_be_bytes());
            normalized[start..start + 4].fill(0);
            normalized.extend_from_slice(sound);
            if sound.len() % 2 != 0 {
                normalized.push(0);
            }
            normalized.extend_from_slice(&bytes[(start + body.len() + body.len() % 2).min(end)..]);
            let size = (normalized.len() - 8) as u32;
            normalized[4..8].copy_from_slice(&size.to_be_bytes());
            return Ok(Cow::Owned(normalized));
        }
    } else if usize::from(u16::from_le_bytes([f[12], f[13]])) != stride {
        return Err("Incorrect WAV frame size".into());
    }
    Ok(Cow::Borrowed(bytes))
}

pub fn read_clip(bytes: &[u8]) -> Result<(Samples, f32), String> {
    let audio = ImpulseResponse::decode("Input", &checked_audio(bytes)?)?;
    let rate = audio.sample_rate();
    if !(8_000.0..=192_000.0).contains(&rate) || !matches!(audio.channels(), 1 | 2) {
        return Err("Use mono or stereo audio at 8–192 kHz".into());
    }
    let left = audio.channel(0);
    let right = audio.channel(audio.channels() - 1);
    if left.is_empty() || left.len() != right.len() {
        return Err("Incomplete audio".into());
    }
    if left.len() as f64 > rate as f64 * MAX_SECONDS {
        return Err("Recording exceeds six minutes".into());
    }
    let mut frames = Vec::new();
    frames
        .try_reserve_exact(left.len())
        .map_err(|e| e.to_string())?;
    frames.extend(
        left.iter()
            .zip(right)
            .map(|(&l, &r)| [l.clamp(-1., 1.), r.clamp(-1., 1.)]),
    );
    Ok((Arc::new(frames), rate))
}

// Match Workbench's fractional source clock and hold the final sample at
// the right edge instead of wrapping to frame zero.
pub fn resample(source: &Samples, from: f32, to: f32) -> Result<Samples, String> {
    if from == to {
        return Ok(source.clone());
    }
    let step = from as f64 / to as f64;
    let len = (source.len() as f64 / step).round().max(1.) as usize;
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|e| e.to_string())?;
    let last = source.len() - 1;
    out.extend((0..len).map(|i| {
        let pos = i as f64 * step;
        let j = (pos as usize).min(last);
        let a = source[j];
        let b = source[(j + 1).min(last)];
        std::array::from_fn(|c| a[c] + (b[c] - a[c]) * pos.fract() as f32)
    }));
    Ok(Arc::new(out))
}
