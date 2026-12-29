//! Per-instance native GEDK controls and UI-to-DSP handoff.
#[cfg(feature = "vst3")]
use crate::vst::SendHandlerPtr;
use crate::{Engine, N, assets::Media, entry, info};
use gedk::{
    audio_controls::{AudioControl, ControlModel, Edit},
    platform::{Modifiers, PlatformEvent, WindowId},
    prelude::*,
    software::SoftwareRunner,
};
use std::{
    process::{Child, Command, Stdio},
    ptr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering::*},
    },
};
#[cfg(feature = "vst3")]
use vst3::Steinberg::Vst::IComponentHandlerTrait;

// Publication and reclamation are separate. One producer under the edit lock,
// one audio consumer. The second retire slot covers publication racing a swap.
struct Exchange<T> {
    pending: AtomicPtr<T>,
    retired: [AtomicPtr<T>; 2],
}
impl<T: Send> Exchange<T> {
    fn new() -> Self {
        Self {
            pending: AtomicPtr::new(ptr::null_mut()),
            retired: std::array::from_fn(|_| AtomicPtr::new(ptr::null_mut())),
        }
    }
    fn publish(&self, x: T) {
        for slot in &self.retired {
            reclaim(slot.swap(ptr::null_mut(), AcqRel));
        }
        reclaim(self.pending.swap(Box::into_raw(Box::new(x)), AcqRel));
    }
    fn replace(&self, dest: &mut T) -> bool {
        if self.pending.load(Acquire).is_null() {
            return false;
        }
        let Some(slot) = self
            .retired
            .iter()
            .find(|slot| slot.load(Acquire).is_null())
        else {
            return false;
        };
        let next = self.pending.swap(ptr::null_mut(), AcqRel);
        if next.is_null() {
            return false;
        }
        // SAFETY: swapping out of pending gives the audio consumer sole ownership.
        unsafe {
            ptr::swap(next, dest);
        }
        slot.store(next, Release);
        true
    }
}
fn reclaim<T>(raw: *mut T) {
    if !raw.is_null() {
        // SAFETY: each pointer originated from Box::into_raw and has been unlinked.
        drop(unsafe { Box::from_raw(raw) });
    }
}
impl<T> Drop for Exchange<T> {
    fn drop(&mut self) {
        reclaim(*self.pending.get_mut());
        for p in &mut self.retired {
            reclaim(*p.get_mut())
        }
    }
}

struct Settings {
    trail: Vec<gedk::audio_controls::ControlEdit>,
    model: ControlModel,
    media: Option<Media>,
    rate: f32,
}
pub(crate) struct Shared {
    id: usize,
    pub params: [AtomicU32; N],
    pub params_epoch: AtomicU64,
    #[cfg(feature = "vst3")]
    pub component_handler: Mutex<Option<SendHandlerPtr>>,
    #[cfg(feature = "clap")]
    pub clap_dirty: AtomicU32,
    edits: Mutex<Settings>,
    engine: Exchange<Engine>,
    model: Exchange<ControlModel>,
    pub spectrum: crate::stereo::Spectrum,
    scope: [AtomicU64; 160],
    count: AtomicUsize,
    revision: AtomicU64,
    latency: AtomicU32,
}
impl Shared {
    pub fn new(id: usize, params: [AtomicU32; N]) -> Self {
        Self {
            id,
            params,
            params_epoch: AtomicU64::new(1),
            #[cfg(feature = "vst3")]
            component_handler: Mutex::new(None),
            #[cfg(feature = "clap")]
            clap_dirty: AtomicU32::new(0),
            edits: Mutex::new(Settings {
                trail: vec![],
                model: entry(id).kind.initial(),
                media: None,
                rate: 48000.,
            }),
            engine: Exchange::new(),
            model: Exchange::new(),
            spectrum: crate::stereo::Spectrum::new(id),
            scope: std::array::from_fn(|_| AtomicU64::new(0)),
            count: AtomicUsize::new(0),
            revision: AtomicU64::new(0),
            latency: AtomicU32::new(crate::stereo::latency(id, 48000.) as u32),
        }
    }
    fn values(&self) -> [f32; N] {
        std::array::from_fn(|i| f32::from_bits(self.params[i].load(Acquire)))
    }
    #[cfg(feature = "vst3")]
    fn notify(&self, cb: impl FnOnce(&vst3::ComPtr<vst3::Steinberg::Vst::IComponentHandler>)) {
        // Release the mutex before making any reentrant host calls.
        let handler = self
            .component_handler
            .lock()
            .ok()
            .and_then(|h| h.as_ref().map(|x| x.0.clone()));
        if let Some(h) = handler {
            cb(&h)
        }
    }
    pub fn begin(&self, i: usize) {
        #[cfg(feature = "vst3")]
        self.notify(|h| unsafe {
            h.beginEdit(i as u32);
        });
        #[cfg(not(feature = "vst3"))]
        let _ = i;
    }
    pub fn edit(&self, i: usize, v: f32) {
        let v = if v.is_finite() {
            v.clamp(0., 1.)
        } else {
            info(self.id).defaults[i]
        };
        self.params[i].store(v.to_bits(), Release);
        self.params_epoch.fetch_add(1, Release);
        #[cfg(feature = "clap")]
        if i < 32 {
            self.clap_dirty.fetch_or(1u32 << i, Release);
        }
        #[cfg(feature = "vst3")]
        self.notify(|h| unsafe {
            h.performEdit(i as u32, v as f64);
        });
    }
    pub fn end(&self, i: usize) {
        #[cfg(feature = "vst3")]
        self.notify(|h| unsafe {
            h.endEdit(i as u32);
        });
        #[cfg(not(feature = "vst3"))]
        let _ = i;
    }
    fn change(&self, i: usize, v: f32) {
        self.begin(i);
        self.edit(i, v);
        self.end(i)
    }
    pub fn capture(&self, x: [f32; 2]) {
        let n = self.count.load(Relaxed);
        self.scope[n % 160].store(
            x[0].to_bits() as u64 | ((x[1].to_bits() as u64) << 32),
            Relaxed,
        );
        self.count.store(n.wrapping_add(1), Release);
    }
    fn set_model(&self, m: &ControlModel, trail: &[gedk::audio_controls::ControlEdit]) {
        let mut s = self.edits.lock().unwrap_or_else(|e| e.into_inner());
        s.model = m.clone();
        s.trail.clear();
        s.trail.extend_from_slice(trail);
        if m == &entry(self.id).kind.initial()
            && let Some(media) = &s.media
        {
            let mut reset = m.clone();
            media.populate(&mut reset);
            s.model = reset;
        }
        self.model.publish(s.model.clone());
        self.revision.fetch_add(1, Release);
    }
    pub fn process_changes(&self, eng: &mut Engine) -> bool {
        let changed = self.engine.replace(eng);
        if self.model.replace(&mut eng.rack.settings.patch.model) {
            eng.rack.update();
        }
        changed
    }
    fn make(&self, s: &Settings) -> Result<Engine, String> {
        let mut e = Engine::new(self.id, s.rate);
        if let Some(media) = &s.media {
            let p = media.prepare(s.rate)?;
            if let Some(c) = p.clip {
                if self.id == 96 {
                    e.rack.settings.external = false;
                }
                e.rack = crate::stereo::Rack::new(self.id, s.rate, e.rack.settings, c, false)
            }
            e.rack.attach(p.extra);
            e.attach_amp(p.amp);
        }
        e.rack.settings.patch.model = s.model.clone();
        e.params = [f32::NAN; N];
        e.update(&self.values(), 120., true);
        self.latency.store(e.latency_frames() as u32, Release);
        Ok(e)
    }
    pub fn at_rate(&self, rate: f32) -> Engine {
        let mut s = self.edits.lock().unwrap_or_else(|e| e.into_inner());
        s.rate = rate;
        // Lifecycle calls are serialized by the VST3 host. Never apply a stale-rate
        // sample swap after the next activation.
        reclaim(self.engine.pending.swap(ptr::null_mut(), AcqRel));
        self.make(&s).unwrap_or_else(|_| Engine::new(self.id, rate))
    }
    pub fn latency(&self) -> u32 {
        self.latency.load(Acquire)
    }
    pub fn payload(&self) -> Result<(Vec<u8>, Vec<u8>), String> {
        let s = self.edits.lock().map_err(|_| "State unavailable")?;
        Ok((
            s.media.as_ref().map(Media::encode).unwrap_or_default(),
            crate::history::encode(&s.trail)?,
        ))
    }
    pub fn set_media(&self, media: Option<Media>, restoring: bool) -> Result<(), String> {
        self.load_patch(media, restoring, vec![])
    }
    pub fn load_patch(
        &self,
        media: Option<Media>,
        restoring: bool,
        history: Vec<gedk::audio_controls::ControlEdit>,
    ) -> Result<(), String> {
        let mut s = self.edits.lock().map_err(|_| "State unavailable")?;
        let previous = self.latency();
        let mut next = Settings {
            trail: if restoring || media.is_none() {
                history
            } else {
                s.trail.clone()
            },
            model: if restoring || media.is_none() {
                entry(self.id).kind.initial()
            } else {
                s.model.clone()
            },
            media,
            rate: s.rate,
        };
        if let Some(file) = &next.media {
            file.populate(&mut next.model);
        }
        if restoring && !next.model.replay(&next.trail) {
            return Err("Invalid plot edits".into());
        }
        let new = self.make(&next)?;
        reclaim(self.model.pending.swap(ptr::null_mut(), AcqRel));
        *s = next;
        self.engine.publish(new);
        self.revision.fetch_add(1, Release);
        drop(s);
        #[cfg(feature = "vst3")]
        if self.latency() != previous {
            self.notify(|h| unsafe {
                h.restartComponent(1 << 3);
            });
        }
        #[cfg(not(feature = "vst3"))]
        let _ = previous;
        Ok(())
    }
}
pub(crate) struct View {
    pub(crate) id: usize,
    pub(crate) params: [f32; N],
    pub(crate) editor: Entity<AudioControl>,
    pub(crate) spectrum: Option<Vec<f32>>,
    pub(crate) scope: [[f32; 2]; 160],
    pub(crate) message: String,
    pub(crate) loaded: bool,
    pub(crate) program: Option<String>,
    pub(crate) media_name: Option<String>,
    pub(crate) media_kind: u8,
    pub(crate) active: Option<usize>,
    shared: Arc<Shared>,
    model: ControlModel,
    revision: u64,
    count: usize,
    editing: bool,
}
impl View {
    fn new(id: usize, shared: Arc<Shared>, cx: &mut Context<Self>) -> Self {
        let kind = entry(id).kind;
        let editor = cx.new_entity(|cx| AudioControl::new(kind, crate::face::design(id), cx));
        cx.subscribe(&editor, |s, e, event: &Edit, cx| {
            if *event == Edit::Begin {
                s.editing = true;
            }
            let next = e.read(cx).model().clone();
            if next != s.model {
                let mut values = s.params;
                for i in 0..3 {
                    values[6 + i] = next.value(i);
                }
                values[9] = next.mode() as f32 / info(s.id).steps[9].max(1) as f32;
                s.shared.set_model(&next, e.read(cx).edits());
                s.model = next;
                s.revision = s.shared.revision.load(Acquire);
                for (i, &v) in values.iter().enumerate().take(10).skip(6) {
                    if v != s.params[i] {
                        s.shared.change(i, v);
                        s.params[i] = v;
                    }
                }
                cx.notify()
            }
            if matches!(event, Edit::End | Edit::Cancel) {
                if let Ok(mut state) = s.shared.edits.lock() {
                    state.trail = e.read(cx).edits().to_vec();
                }
                s.editing = false;
            }
        })
        .detach();
        let mut s = Self {
            id,
            params: [f32::NAN; N],
            editor,
            spectrum: None,
            scope: [[0.; 2]; 160],
            message: String::new(),
            loaded: false,
            program: None,
            media_name: None,
            media_kind: 0,
            active: None,
            shared,
            model: kind.initial(),
            revision: u64::MAX,
            count: 0,
            editing: false,
        };
        s.sync(cx);
        s
    }
    fn sync(&mut self, cx: &mut Context<Self>) {
        let p = self.shared.values();
        let r = self.shared.revision.load(Acquire);
        if !self.editing && (self.params != p || r != self.revision) {
            if self.params[6..10] != p[6..10] || r != self.revision {
                let mut trail = self.editor.read(cx).edits().to_vec();
                if self.revision != r
                    && let Ok(s) = self.shared.edits.lock()
                {
                    self.model = s.model.clone();
                    trail = s.trail.clone();
                    self.loaded = s.media.is_some();
                    self.program = s.media.as_ref().and_then(Media::bank).map(|f| f.caption());
                    self.media_name = s.media.as_ref().and_then(Media::title);
                    self.media_kind = s.media.as_ref().map_or(0, Media::kind);
                }
                let mode = (p[9] * info(self.id).steps[9] as f32).round() as usize;
                if self.model.mode() != mode {
                    self.model.set_mode(mode);
                    trail.push(gedk::audio_controls::ControlEdit::Mode(mode));
                }
                for i in 0..3 {
                    if self.model.value(i) != p[6 + i] {
                        self.model.set_value(i, p[6 + i]);
                        trail.push(gedk::audio_controls::ControlEdit::Value(i, p[6 + i]));
                    }
                }
                self.editor.update(cx, |e, cx| {
                    if e.replace(self.model.clone(), cx) {
                        e.record_edits(trail)
                    }
                });
            }
            self.params = p;
            self.revision = r;
            cx.notify();
        }
        let count = self.shared.count.load(Acquire);
        if count != self.count {
            self.count = count;
            self.spectrum = self.shared.spectrum.read();
            self.scope = std::array::from_fn(|i| {
                let raw = self.shared.scope[(i + count) % 160].load(Relaxed);
                [
                    f32::from_bits(raw as u32),
                    f32::from_bits((raw >> 32) as u32),
                ]
            });
            cx.notify();
        }
    }
}
pub(crate) struct Panel {
    runner: SoftwareRunner<View>,
    shared: Arc<Shared>,
    drag: Option<(usize, f32, f32)>,
    picker: Option<Child>,
    graph: bool,
}
impl Panel {
    pub fn new(id: usize, shared: Arc<Shared>) -> Result<Self, String> {
        let mut runner = SoftwareRunner::new((752, 346), 1., |app| {
            app.set_theme_family(ThemeFamily::Workbench);
            let _ = app.load_bundled_fonts();
            app.new_entity(|cx| View::new(id, shared.clone(), cx))
        })
        .map_err(|e| e.to_string())?;
        let _ = runner.load_bundled_fonts();
        Ok(Self {
            runner,
            shared,
            drag: None,
            picker: None,
            graph: false,
        })
    }
    fn message(&mut self, msg: &str) {
        self.runner.root.update(&mut self.runner.app, |v, cx| {
            v.message = msg.chars().take(18).collect();
            cx.notify()
        });
    }
    fn export_osc(&self) -> std::io::Result<()> {
        if crate::console::enabled() {
            let p = self.shared.values();
            return crate::console::send(&gedk_fx_audio::atlas::tempo::osc([
                p[0], p[1], p[2], p[3],
            ]));
        }
        use std::{
            io::Write,
            path::PathBuf,
            time::{SystemTime, UNIX_EPOCH},
        };
        let folder = std::env::var_os("ATLAS_OUTPUT")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Music/VST3 Atlas")))
            .ok_or(std::io::ErrorKind::NotFound)?;
        std::fs::create_dir_all(&folder)?;
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let p = self.shared.values();
        let packet = gedk_fx_audio::atlas::tempo::osc([p[0], p[1], p[2], p[3]]);
        std::fs::File::create_new(folder.join(format!("atlas-150-{stamp}.osc")))?.write_all(&packet)
    }
    fn choose(&mut self) {
        if self.picker.is_some() {
            return;
        }
        let id = self.shared.id;
        if id == 150 {
            self.message(if self.export_osc().is_ok() {
                if crate::console::enabled() {
                    "OSC sent"
                } else {
                    "OSC saved"
                }
            } else {
                "OSC failed"
            });
            return;
        }
        let nam = matches!(id, 4 | 13 | 27 | 34);
        if crate::extensions::button(id).is_none()
            && !nam
            && (entry(id).role != "sample" || id == 96)
        {
            return;
        }
        if self.runner.root.read(&self.runner.app).loaded {
            match self.shared.set_media(None, false) {
                Ok(()) => self.message("Unloaded"),
                Err(e) => self.message(&e),
            }
            return;
        }
        let filter = crate::extensions::filter(id, true);
        match Command::new("zenity")
            .args(["--file-selection", filter])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(p) => self.picker = Some(p),
            Err(_) => self.message("No file picker"),
        }
    }
    pub fn frame(&mut self, force: bool) -> Option<&[u8]> {
        if let Some(p) = &mut self.picker
            && !matches!(p.try_wait(), Ok(None))
        {
            let result = self.picker.take()?.wait_with_output().ok();
            if let Some(o) = result
                && o.status.success()
            {
                use std::os::unix::ffi::OsStrExt;
                let bytes = o.stdout.strip_suffix(b"\n").unwrap_or(&o.stdout);
                let path = std::path::Path::new(std::ffi::OsStr::from_bytes(bytes));
                match Media::open(self.shared.id, path)
                    .and_then(|media| self.shared.set_media(Some(media), false))
                {
                    Ok(()) => self.message("Loaded"),
                    Err(e) => self.message(&e),
                }
            }
        }
        let r = &mut self.runner;
        r.root.update(&mut r.app, |v, cx| v.sync(cx));
        if !force && !r.wants_tick() {
            return None;
        }
        r.frame([0., 0., 0., 1.]).ok()?;
        Some(r.pixels())
    }
    fn adjust(&self, i: usize, value: f32) -> f32 {
        let v = value.clamp(0., 1.);
        let n = info(self.shared.id).steps[i];
        if n > 0 {
            (v * n as f32).round() / n as f32
        } else {
            v
        }
    }
    pub fn pointer(&mut self, kind: u8, x: f32, y: f32, shift: bool) {
        let modifiers = if shift {
            Modifiers::SHIFT
        } else {
            Modifiers::empty()
        };
        let window_id = WindowId::PRIMARY;
        if kind == 2
            && let Some((i, _, _)) = self.drag.take()
        {
            self.shared.end(i);
            self.runner.root.update(&mut self.runner.app, |v, cx| {
                v.active = None;
                cx.notify()
            });
            return;
        }
        if let Some((i, start, value)) = self.drag {
            if kind == 0 {
                let span = if shift { 1200. } else { 158. };
                self.shared
                    .edit(i, self.adjust(i, value + (start - y) / span));
            }
            return;
        }
        if kind == 0 || self.graph || (36.0..205.).contains(&y) {
            if kind == 1 {
                self.graph = true;
            } else if kind == 2 {
                self.graph = false;
            }
            let event = match kind {
                1..=3 => PlatformEvent::PointerButton {
                    window_id,
                    x,
                    y,
                    modifiers,
                    button: if kind == 3 { 2 } else { 1 },
                    pressed: kind != 2,
                },
                4 | 5 => PlatformEvent::PointerScroll {
                    window_id,
                    x,
                    y,
                    modifiers,
                    delta_x: 0.,
                    delta_y: if kind == 4 { 1. } else { -1. },
                },
                _ => PlatformEvent::PointerMoved {
                    window_id,
                    x,
                    y,
                    delta_x: 0.,
                    delta_y: 0.,
                    modifiers,
                },
            };
            self.runner.event(&event);
            if kind == 3 {
                self.runner.event(&PlatformEvent::PointerButton {
                    window_id,
                    x,
                    y,
                    modifiers,
                    button: 2,
                    pressed: false,
                })
            }
            return;
        }
        if !(0.0..752.).contains(&x) || !(0.0..346.).contains(&y) {
            return;
        }
        let values = self.shared.values();
        let dev = info(self.shared.id);
        if y < 36. {
            if kind == 1 {
                if x >= 682. {
                    self.shared
                        .change(5, if values[5] >= 0.5 { 0. } else { 1. });
                } else if x >= 596. && crate::face::load_action(self.shared.id).is_some() {
                    self.choose();
                } else if (104.0..448.).contains(&x)
                    && self.runner.root.read(&self.runner.app).program.is_some()
                {
                    let mut media = self.shared.edits.lock().ok().and_then(|s| s.media.clone());
                    if let Some(m) = &mut media {
                        m.step(if x < 276. { -1 } else { 1 });
                    }
                    if let Err(e) = self.shared.set_media(media, false) {
                        self.message(&e)
                    }
                }
            }
            return;
        }
        let i = if y >= 302. {
            if x >= 564. {
                if kind == 1 {
                    self.shared
                        .set_model(&entry(self.shared.id).kind.initial(), &[]);
                    for (j, &v) in dev.defaults.iter().enumerate() {
                        if values[j] != v {
                            self.shared.change(j, v)
                        }
                    }
                    self.message("Reset");
                }
                return;
            }
            10 + (x / 188.) as usize
        } else if x >= 312. {
            ((x - 312.) / 88.) as usize
        } else {
            return;
        };
        match kind {
            1 => {
                self.shared.begin(i);
                self.drag = Some((i, y, values[i]));
                self.runner.root.update(&mut self.runner.app, |v, cx| {
                    v.active = Some(i);
                    cx.notify()
                });
            }
            3 => self.shared.change(i, dev.defaults[i]),
            4 | 5 => {
                let step = if dev.steps[i] > 0 {
                    1. / dev.steps[i] as f32
                } else if shift {
                    0.001
                } else {
                    0.02
                };
                self.shared.change(
                    i,
                    self.adjust(i, values[i] + if kind == 4 { step } else { -step }),
                );
            }
            _ => (),
        }
    }
}
impl Drop for Panel {
    fn drop(&mut self) {
        if let Some((i, _, _)) = self.drag.take() {
            self.shared.end(i);
        }
        if let Some(mut p) = self.picker.take() {
            let _ = p.kill();
            let _ = p.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn shared(id: usize) -> Arc<Shared> {
        Arc::new(Shared::new(
            id,
            info(id).defaults.map(|v| AtomicU32::new(v.to_bits())),
        ))
    }
    #[test]
    fn imported_bank_navigation_and_restore() {
        let shared = shared(77);
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/fixtures");
        let file = Media::open(77, &dir.join("Operators.syx")).unwrap();
        shared.set_media(Some(file), false).unwrap();
        let mut panel = Panel::new(77, shared.clone()).unwrap();
        let _ = panel.frame(true);
        for x in [128., 415., 415.] {
            panel.pointer(1, x, 18., false);
            panel.pointer(2, x, 18., false);
            let _ = panel.frame(true);
        }
        let (data, _) = shared.payload().unwrap();
        let restored = Media::decode(77, &data).unwrap();
        assert_eq!(restored.bank().unwrap().program(), 1);
        assert!(
            panel
                .runner
                .root
                .read(&panel.runner.app)
                .program
                .as_ref()
                .unwrap()
                .contains("ATLAS   02")
        );
        if let Some(dir) = std::env::var_os("ATLAS_CAPTURE") {
            std::fs::write(
                std::path::PathBuf::from(dir).join("077-host.bgra"),
                panel.frame(true).unwrap(),
            )
            .unwrap();
        }
    }
    #[test]
    fn media_swap_and_rate_change() {
        let s = shared(8);
        let mut engine = s.at_rate(44100.);
        let original = engine.rack.clip.clone();
        let media = Media::decode(8, &crate::assets::tests::wav(24000, 1, &vec![2048; 48000])).unwrap();
        s.set_media(Some(media), false).unwrap();
        assert!(s.process_changes(&mut engine));
        assert_eq!(engine.rack.clip.len(), 88200);
        assert_ne!(&original[..128], &engine.rack.clip[..128]);
        let newer = s.at_rate(96000.);
        assert_eq!(newer.rack.clip.len(), 192000);
        s.set_media(None, false).unwrap();
        let mut e = s.at_rate(44100.);
        assert!(!s.process_changes(&mut e));
        assert_eq!(&original[..128], &e.rack.clip[..128]);
    }
    #[test]
    fn editor_graph_and_dsp_share_changes() {
        let s = shared(4);
        let mut engine = s.at_rate(48000.);
        let mut panel = Panel::new(4, s.clone()).unwrap();
        assert_eq!(panel.frame(true).unwrap().len(), 752 * 346 * 4);
        let initial = engine.rack.settings.patch.model.clone();
        for (kind, x, y) in [
            (0, 614., 85.),
            (1, 614., 85.),
            (0, 614., 64.),
            (2, 614., 64.),
        ] {
            panel.pointer(kind, x, y, false);
            let _ = panel.frame(true);
        }
        s.process_changes(&mut engine);
        assert_ne!(engine.rack.settings.patch.model, initial);
        assert_ne!(info(4).defaults[6], s.values()[6]);
        let (_, encoded) = s.payload().unwrap();
        assert!(!encoded.is_empty());
        let stored = s.edits.lock().unwrap().model.clone();
        let loaded = shared(4);
        for (a, v) in loaded.params.iter().zip(s.values()) {
            a.store(v.to_bits(), Relaxed)
        }
        loaded
            .load_patch(None, true, crate::history::decode(&encoded).unwrap())
            .unwrap();
        assert_eq!(loaded.edits.lock().unwrap().model, stored);
        let mut copy = loaded.at_rate(48000.);
        assert_eq!(
            copy.rack.settings.patch.model,
            engine.rack.settings.patch.model
        );
        for i in 0..2048 {
            let frame = [(i as f32 * 0.36).sin() * 0.2, 0.1];
            assert_eq!(copy.tick(frame), engine.tick(frame));
        }
        panel.pointer(1, 660., 329., false);
        panel.pointer(2, 660., 329., false);
        s.process_changes(&mut engine);
        assert_eq!(s.values(), info(4).defaults);
        assert_eq!(engine.rack.settings.patch.model, initial);
    }
    #[test]
    fn final_edit_wins_during_audio_swap() {
        let x = Arc::new(Exchange::new());
        let thread = x.clone();
        let audio = std::thread::spawn(move || {
            let mut local = 0;
            while local < 50000 {
                thread.replace(&mut local);
            }
            local
        });
        for i in 1..=50000 {
            x.publish(i);
        }
        assert_eq!(audio.join().unwrap(), 50000);
    }
}

#[cfg(test)]
#[path = "ux.rs"]
mod ux;
