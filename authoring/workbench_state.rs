//! Backwards-compatible Workbench carry. Inline short edit sequences as exact
//! six-byte integers. Long edits and media use bounded local cache records.
use crate::{app::Bank, history, shelf};
use std::sync::Arc;
const TAG: f64 = 32147.;
fn parts(id: u64) -> [f64; 2] {
    [id as u32 as f64, (id >> 32) as f64]
}
fn key(v: &[f64]) -> u64 {
    v[0] as u32 as u64 | ((v[1] as u32 as u64) << 32)
}
fn trails(v: &AppView) -> Option<Vec<u8>> {
    let mut bytes = vec![];
    for bank in [&v.bank, &v.other] {
        let ops = history::encode(&bank.edits).ok()?;
        bytes.extend((ops.len() as u32).to_le_bytes());
        bytes.extend(ops);
    }
    if let Some(i) = v.extra.as_ref().and_then(|f| f.selected()) {
        bytes.extend((i as u32).to_le_bytes());
    }
    Some(bytes)
}
use crate::{app::AppView, device::ID};
pub const SCHEMA: u64 = 0x41544c00 + ID as u64;
pub fn save(v: &AppView) -> Vec<f64> {
    let mut x = vec![
        v.slot as f64,
        v.bypass as u8 as f64,
        (if v.source == 4 {
            v.last_source
        } else {
            v.source
        } % 3) as f64,
    ];
    for b in [&v.bank, &v.other] {
        x.extend(b.knobs.map(f64::from));
        x.extend([
            b.level as f64,
            b.key as f64,
            b.pick as f64,
            b.depth as f64,
            b.model.mode() as f64,
        ]);
        x.extend((0..3).map(|i| b.model.value(i) as f64));
    }
    x.extend([v.bpm as f64, (v.source == 4) as u8 as f64]);
    let Some(bytes) = trails(v) else { return x };
    if bytes.len() == 8 && v.media_id.is_none() && v.input.cache_id.is_none() {
        return x;
    }
    x.push(TAG);
    x.extend(parts(v.input.cache_id.unwrap_or(0)));
    x.extend(parts(v.media_id.unwrap_or(0)));
    if bytes.len() <= 6 * 221 {
        x.push(bytes.len() as f64);
        for c in bytes.chunks(6) {
            let mut b = [0; 8];
            b[..c.len()].copy_from_slice(c);
            x.push(u64::from_le_bytes(b) as f64)
        }
    } else if let Some(id) = shelf::put(&bytes) {
        x.push(0.);
        x.extend(parts(id));
    } else {
        x.truncate(29)
    }
    x
}
type Ops = Vec<gedk::audio_controls::ControlEdit>;
fn unpack(v: &[f64]) -> Option<(u64, u64, [Ops; 2], Option<usize>)> {
    if matches!(v.len(), 27 | 29) {
        return Some((0, 0, [vec![], vec![]], None));
    }
    if !(36..=256).contains(&v.len())
        || v[29] != TAG
        || v[30..]
            .iter()
            .any(|x| *x < 0. || *x >= 281474976710656. || x.fract() != 0.)
    {
        return None;
    }
    let size = v[34] as usize;
    let bytes = if size == 0 && v.len() == 37 {
        shelf::get(key(&v[35..]), history::MAX_BYTES * 2 + 12)?
    } else {
        if size > 6 * 221 || size.div_ceil(6) != v.len() - 35 {
            return None;
        }
        v[35..]
            .iter()
            .flat_map(|&x| (x as u64).to_le_bytes().into_iter().take(6))
            .take(size)
            .collect()
    };
    let mut data = &bytes[..];
    let mut ops = [vec![], vec![]];
    for trail in &mut ops {
        let n = u32::from_le_bytes(data.get(..4)?.try_into().ok()?) as usize;
        let b = data.get(4..4 + n)?;
        *trail = history::decode(b)?;
        data = &data[4 + n..];
    }
    let program = if data.is_empty() {
        None
    } else {
        Some(u32::from_le_bytes(data.try_into().ok()?) as usize)
    };
    Some((key(&v[30..]), key(&v[32..]), ops, program))
}
pub fn restore(v: &mut AppView, data: &[f64]) -> bool {
    if !data.iter().all(|x| x.is_finite()) {
        return false;
    }
    let Some((source, media, ops, program)) = unpack(data) else {
        return false;
    };
    let count = v.tables.len().max(v.spaces.len()).max(1);
    let slot = (data[0] as usize).min(1);
    let mut last_source = (data[2] as usize).min(2);
    let key = if crate::device::ROLE == "sample" || matches!(ID, 3 | 89 | 112 | 141) {
        crate::device::KEY
    } else {
        (data[8] as u8).clamp(24, 95)
    };
    let input = if source != 0 {
        let Some(raw) = shelf::get(source, 64 << 20) else {
            return false;
        };
        let Ok(input) = crate::audio::file_data(&raw, Some(source)) else {
            return false;
        };
        last_source = 3;
        input
    } else {
        crate::audio::demo(last_source, key)
    };
    let (mut extra, mut amp) = (None, None);
    if media != 0 {
        let Some(raw) = shelf::get(media, crate::extensions::MAX_BYTES) else {
            return false;
        };
        if crate::extensions::tagged(&raw) {
            let Ok(file) = crate::extensions::File::decode(ID, &raw) else {
                return false;
            };
            extra = Some(Arc::new(file));
        } else {
            let Ok(text) = String::from_utf8(raw) else {
                return false;
            };
            if !crate::app::has_model() || crate::device::validate(&text).is_err() {
                return false;
            }
            amp = Some(Arc::new(text));
        }
    }
    if let Some(i) = program {
        let Some(f) = &mut extra else { return false };
        if Arc::make_mut(f).select(i).is_err() {
            return false;
        }
    }
    let mut bank = Bank::new(&input);
    let mut other = bank.clone();
    for ((b, fields), edits) in [&mut bank, &mut other]
        .into_iter()
        .zip(data[3..].chunks_exact(12))
        .zip(ops)
    {
        let unit = |i: usize| fields[i].clamp(0., 1.) as f32;
        b.knobs = std::array::from_fn(unit);
        b.level = unit(4);
        b.key = (fields[5] as u8).clamp(24, 95);
        b.pick = (fields[6] as usize).min(count - 1);
        b.depth = unit(7);
        if !b.model.replay(&edits) {
            return false;
        }
        b.edits = edits;
        if b.model.mode() != fields[8] as usize {
            b.model.set_mode(fields[8] as usize);
        }
        for i in 0..3 {
            if b.model.value(i) != unit(i + 9) {
                b.model.set_value(i, unit(i + 9))
            }
        }
    }
    v.bpm = data.get(27).copied().unwrap_or(120.).clamp(30., 300.) as f32;
    v.slot = slot;
    v.bypass = data[1] > 0.5;
    v.bank = bank;
    v.other = other;
    v.last_source = last_source;
    v.source = if data.get(28).copied().unwrap_or(0.) > 0.5 {
        4
    } else {
        last_source
    };
    v.input = input;
    v.media_id = (media != 0).then_some(media);
    v.amp = amp;
    v.extra = extra;
    v.sync_media();
    if source != 0 {
        v.filename = "Saved audio".into()
    }
    v.restore_pending = true;
    true
}
