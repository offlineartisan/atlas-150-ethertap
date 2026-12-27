//! Workbench's carry ABI is 256 f64s. Larger graphs and imported data are
//! cached locally by content. A carry record never supplies a filesystem path.
use std::{
    fs,
    io::{Read, Write},
    path::PathBuf,
};
fn folder() -> Option<PathBuf> {
    if let Some(base) = std::env::var_os("ATLAS_PATCH_HOME") {
        return Some(base.into());
    }
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|s| PathBuf::from(s).join(".cache")))?;
    Some(base.join("btv/atlas/patches"))
}
// Stable content key for the local cache, independent of Rust releases.
fn key(data: &[u8]) -> u64 {
    data.iter()
        .fold(0xcbf29ce484222325u64, |h, &v| {
            (h ^ v as u64).wrapping_mul(0x100000001b3)
        })
        .max(1)
}
pub fn put(data: &[u8]) -> Option<u64> {
    if data.is_empty() || data.len() > crate::extensions::MAX_BYTES {
        return None;
    }
    let id = key(data);
    let dir = folder()?;
    fs::create_dir_all(&dir).ok()?;
    let path = dir.join(format!("{id:016x}.media"));
    if path.exists() {
        return Some(id);
    }
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;
    let mut opts = fs::OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let temp = dir.join(format!(
        "{id:016x}.{}.{:?}.stage",
        std::process::id(),
        std::thread::current().id()
    ));
    let mut f = opts.open(&temp).ok()?;
    if f.write_all(data)
        .and_then(|_| fs::rename(&temp, path))
        .is_err()
    {
        let _ = fs::remove_file(&temp);
        return None;
    }
    Some(id)
}
pub fn get(id: u64, limit: usize) -> Option<Vec<u8>> {
    if id == 0 {
        return None;
    }
    let file = folder()?.join(format!("{id:016x}.media"));
    let meta = fs::symlink_metadata(&file).ok()?;
    if !meta.is_file() || meta.len() > limit as u64 {
        return None;
    }
    let mut b = vec![];
    fs::File::open(file)
        .ok()?
        .take((limit + 1) as u64)
        .read_to_end(&mut b)
        .ok()?;
    (b.len() <= limit && key(&b) == id).then_some(b)
}
