//! Stable, bounded Atlas gesture representation. Pointer coordinates retain
//! their exact float values. No executable data or access to original paths.
use gedk::audio_controls::ControlEdit::{self, *};
pub const MAX_OPS: usize = 8192;
pub const MAX_BYTES: usize = MAX_OPS * 9;
pub fn encode(edits: &[ControlEdit]) -> Result<Vec<u8>, String> {
    if edits.len() > MAX_OPS {
        return Err("Too many edits for patch".into());
    }
    let mut result = Vec::with_capacity(edits.len() * 5);
    for &edit in edits {
        match edit {
            Mode(i) => result.extend([0, i as u8]),
            Value(i, v) => {
                result.push(1 + i as u8);
                result.extend(v.to_le_bytes())
            }
            Action => result.push(4),
            Release => result.push(5),
            Press(x, y, f) | Drag(x, y, f) => {
                result.push(6 + 2 * u8::from(matches!(edit, Drag(..))) + u8::from(f));
                result.extend(x.to_le_bytes());
                result.extend(y.to_le_bytes());
            }
        }
    }
    Ok(result)
}
pub fn decode(bytes: &[u8]) -> Option<Vec<ControlEdit>> {
    if bytes.len() > MAX_BYTES {
        return None;
    }
    let mut data = bytes;
    fn num(data: &mut &[u8]) -> Option<f32> {
        let x = f32::from_le_bytes(data.get(..4)?.try_into().ok()?);
        *data = &data[4..];
        x.is_finite().then_some(x)
    }
    let mut edits = vec![];
    while let Some((&op, rest)) = data.split_first() {
        if edits.len() >= MAX_OPS {
            return None;
        }
        data = rest;
        edits.push(match op {
            0 => {
                let (&i, left) = data.split_first()?;
                data = left;
                Mode(i as usize)
            }
            1..=3 => Value((op - 1) as usize, num(&mut data)?),
            4 => Action,
            5 => Release,
            6 | 7 => Press(num(&mut data)?, num(&mut data)?, op == 7),
            8 | 9 => Drag(num(&mut data)?, num(&mut data)?, op == 9),
            _ => return None,
        })
    }
    if matches!(edits.last(), Some(Press(..) | Drag(..))) {
        edits.push(Release);
    }
    (edits.len() <= MAX_OPS).then_some(edits)
}
