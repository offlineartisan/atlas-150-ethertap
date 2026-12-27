use crate::{
    DESIGN,
    audio::{self, Clip, Job, Output},
    common::Patch,
    device::*,
    node_bus::{BusEvent, NodeBusClient},
    stereo::Setting,
    stream::Player,
};
use gedk::{
    audio_controls::{AudioControl, ControlModel, Edit},
    prelude::*,
};
use std::{
    path::PathBuf,
    process::{Child, Command, Stdio},
    rc::Rc,
    sync::Arc,
    thread::{self, JoinHandle},
};
pub fn has_model() -> bool {
    matches!(ID, 4 | 13 | 27 | 34)
}
pub fn uses_input() -> bool {
    !matches!(ROLE, "synth" | "wave" | "midi") || matches!(ID, 3 | 96 | 148)
}

#[derive(Clone)]
pub struct Bank {
    pub knobs: [f32; 4],
    pub key: u8,
    pub level: f32,
    pub model: ControlModel,
    pub edits: Vec<gedk::audio_controls::ControlEdit>,
    pub pick: usize,
    pub depth: f32,
}
impl Bank {
    pub fn new(input: &Clip) -> Self {
        let mut model = EDITOR.initial();
        load_signal(&mut model, input);
        input.populate(&mut model);
        Self {
            knobs: KNOBS,
            key: KEY,
            level: 0.78,
            model,
            edits: vec![],
            pick: 0,
            depth: if ROLE == "ir" { 0.84 } else { 0.33 },
        }
    }
}
#[derive(Copy, Clone, Debug)]
pub enum CommandKey {
    Play,
    Record,
    Tempo(i8),
    Panic,
    Slot(usize),
    Copy,
    Reset,
    Bypass,
    Source(usize),
    Open(bool),
    Program(i32),
    Save(bool),
    Packet,
    Key(u8),
    Octave(i8),
}
pub struct AppView {
    pub bank: Bank,
    pub other: Bank,
    pub slot: usize,
    pub bypass: bool,
    pub source: usize,
    pub last_source: usize,
    pub bpm: f32,
    saving: Option<JoinHandle<Result<bool, String>>>,
    pub tables: Rc<[Wavetable]>,
    pub user_table: Option<Rc<[Wavetable]>>,
    pub user_ir: Option<Rc<[ImpulseResponse]>>,
    pub spaces: Rc<[ImpulseResponse]>,
    pub editor: Entity<AudioControl>,
    pub focus: Vec<FocusHandle>,
    pub drag: Option<(usize, f32, f32)>,
    pub player: Option<Player>,
    pub output: Output,
    pub message: String,
    pub input: Clip,
    pub filename: String,
    pub media_id: Option<u64>,
    pub amp: Option<Arc<String>>,
    pub extra: Option<Arc<crate::extensions::File>>,
    pub restore_pending: bool,
    bus: Option<NodeBusClient>,
    running: Option<JoinHandle<Result<Output, String>>>,
    queued: Option<Job>,
    dialog: Option<(Child, bool)>,
    loading: Option<JoinHandle<Result<Loaded, String>>>,
    pub failed: bool,
    rewind: bool,
}
enum Loaded {
    Extra(Arc<crate::extensions::File>, Option<u64>),
    Source(Clip, String),
    Model(Arc<String>, Option<u64>),
}
fn make_job(
    bank: &Bank,
    input: Clip,
    tables: &[Wavetable],
    bpm: f32,
    external: bool,
    amp: Option<Arc<String>>,
    bypass: bool,
) -> Job {
    let wave = if tables.is_empty() {
        vec![]
    } else {
        audio::cycle(&tables[bank.pick], bank.depth)
    };
    let patch = Patch {
        knobs: bank.knobs,
        note: bank.key,
        model: bank.model.clone(),
        wave,
    };
    Job {
        settings: Setting {
            patch,
            level: bank.level,
            bypass,
            bank: bank.pick,
            depth: bank.depth,
            bpm,
            external,
        },
        input,
        model: amp,
        extra: None,
    }
}
impl AppView {
    pub fn new(cx: &mut Context<Self>) -> Self {
        let input = audio::demo(0, KEY);
        let bank = Bank::new(&input);
        let editor = cx.new_entity(|cx| {
            let mut e = AudioControl::new(EDITOR, DESIGN, cx);
            e.replace(bank.model.clone(), cx);
            e.record_edits(vec![]);
            e
        });
        cx.subscribe(&editor, |s, e, event: &Edit, cx| {
            if matches!(event, Edit::Change | Edit::Cancel | Edit::End) {
                if matches!(event, Edit::End | Edit::Cancel) {
                    s.bank.edits = e.read(cx).edits().to_vec();
                }
                let next = e.read(cx).model();
                if *next != s.bank.model {
                    s.bank.model = next.clone();
                    s.refresh();
                }
                cx.notify();
            }
        })
        .detach();
        let tables = if ROLE == "wave" {
            Wavetable::factory()
        } else {
            vec![]
        };
        let spaces = if ROLE == "ir" {
            audio::spaces()
        } else {
            vec![]
        };
        let output = make_job(&bank, input.clone(), &tables, 120., false, None, false)
            .render()
            .expect("factory signal");
        let bus = NodeBusClient::connect_from_env(env!("CARGO_PKG_NAME"));
        if let Some(b) = &bus {
            let _ = b.join("atlas/transport");
        }
        Self {
            bank: bank.clone(),
            other: bank,
            slot: 0,
            bypass: false,
            source: 0,
            last_source: 0,
            bpm: 120.,
            saving: None,
            tables: tables.into(),
            user_table: None,
            user_ir: None,
            spaces: spaces.into(),
            editor,
            focus: (0..44).map(|i| cx.focus_handle().tab_index(i)).collect(),
            drag: None,
            player: None,
            output,
            input,
            filename: String::new(),
            media_id: None,
            message: String::new(),
            amp: None,
            extra: None,
            restore_pending: false,
            bus,
            running: None,
            queued: None,
            dialog: None,
            loading: None,
            failed: false,
            rewind: false,
        }
    }
    pub fn job(&self) -> Job {
        let mut job = make_job(
            &self.bank,
            self.input.clone(),
            &self.tables,
            self.bpm,
            self.source == 4,
            self.amp.clone(),
            self.bypass,
        );
        job.extra = self.extra.clone();
        job
    }
    pub fn busy(&self) -> bool {
        self.saving.is_some()
            || self.running.is_some()
            || self.loading.is_some()
            || self.dialog.is_some()
            || self.queued.is_some()
    }
    pub fn refresh(&mut self) {
        self.message.clear();
        self.failed = false;
        let job = self.job();
        if let Some(player) = self.player.as_mut() {
            let key = std::mem::take(&mut self.rewind);
            if let Err(e) = player.edit(job, key) {
                self.message = e;
                self.failed = true;
            }
            return;
        }
        self.rewind = false;
        if self.running.is_some() {
            self.queued = Some(job)
        } else {
            self.running = Some(thread::spawn(move || job.render()))
        }
    }
    pub fn value(&self, i: usize) -> f32 {
        if i == 4 {
            self.bank.level
        } else {
            self.bank.knobs[i]
        }
    }
    pub fn adjust(&mut self, i: usize, v: f32) {
        if !v.is_finite() {
            return;
        }
        let v = v.clamp(0., 1.);
        if v == self.value(i) {
            return;
        }
        if i == 4 {
            self.bank.level = v
        } else {
            self.bank.knobs[i] = v
        }
        self.refresh()
    }
    pub fn sync_editor(&mut self, cx: &mut Context<Self>) {
        self.restore_pending = !self.editor.update(cx, |e, cx| {
            if !e.replace(self.bank.model.clone(), cx) {
                return false;
            }
            e.record_edits(self.bank.edits.clone());
            true
        });
    }
    fn set_input(&mut self, source: usize, input: Clip, cx: &mut Context<Self>) {
        self.source = source;
        self.input = input;
        load_signal(&mut self.bank.model, &self.input);
        load_signal(&mut self.other.model, &self.input);
        self.input.populate(&mut self.bank.model);
        self.input.populate(&mut self.other.model);
        self.sync_editor(cx);
    }
    pub fn sync_media(&mut self) {
        self.user_table = None;
        self.user_ir = None;
        if let Some(f) = &self.extra
            && let Some(raw) = f.preview()
        {
            if f.kind() == 6 {
                self.user_table = Wavetable::decode("User table", &raw)
                    .ok()
                    .map(|x| vec![x].into());
            } else if f.kind() == 5 {
                self.user_ir = ImpulseResponse::decode("User impulse", &raw)
                    .ok()
                    .map(|x| vec![x].into());
            }
        }
    }
    fn start_picker(&mut self, model: bool) {
        if self.dialog.is_some() || self.loading.is_some() {
            return;
        }
        if model && (self.amp.is_some() || self.extra.is_some()) {
            self.extra = None;
            self.media_id = None;
            self.sync_media();
            self.amp = None;
            self.refresh();
            return;
        }
        let filter = if model {
            crate::extensions::filter(ID, false)
        } else {
            "--file-filter=Audio | *.wav *.aiff *.aif *.WAV *.AIFF *.AIF"
        };
        match Command::new("zenity")
            .args(["--file-selection", filter, "--title=Atlas input"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => self.dialog = Some((child, model)),
            Err(_) => self.message = "No file picker".into(),
        }
    }
    fn tune_source(&self) -> bool {
        uses_input() && ROLE != "sample" && !matches!(ID, 3 | 89 | 112 | 141)
    }
    pub fn perform(&mut self, key: CommandKey, cx: &mut Context<Self>) {
        use CommandKey::*;
        self.message.clear();
        let mut update = false;
        match key {
            Play => {
                if let Some(mut active) = self.player.take() {
                    if active.recording() {
                        self.message = active
                            .record()
                            .err()
                            .unwrap_or_else(|| "Take saved".to_string());
                    }
                    if !self.failed && self.source != 4 {
                        let job = self.job();
                        if self.running.is_some() {
                            self.queued = Some(job)
                        } else {
                            self.running = Some(thread::spawn(move || job.render()))
                        }
                    }
                } else {
                    match Player::start(self.job()) {
                        Ok(p) => {
                            self.failed = false;
                            self.player = Some(p)
                        }
                        Err(e) => self.message = e,
                    }
                }
            }
            Record => {
                if let Some(player) = &mut self.player {
                    self.message = match player.record() {
                        Ok(()) if player.recording() => "Recording".into(),
                        Ok(()) => "Take saved".into(),
                        Err(e) => e,
                    }
                }
            }
            Panic => {
                if let Some(player) = &mut self.player {
                    for ch in 0..16 {
                        player.send([0xb0 | ch, 123, 0]);
                        player.send([0xb0 | ch, 120, 0]);
                    }
                }
            }
            Tempo(step) => {
                self.bpm = if step == 0 {
                    120.
                } else {
                    (self.bpm + step as f32).clamp(30., 300.)
                };
                update = true;
            }
            Slot(n) => {
                if self.slot != n {
                    std::mem::swap(&mut self.bank, &mut self.other);
                    self.slot = n;
                    self.sync_editor(cx);
                    update = true;
                }
            }
            Copy => {
                self.other = self.bank.clone();
                self.message = "Patch copied".into();
            }
            Reset => {
                self.bank = Bank::new(&self.input);
                self.bypass = false;
                self.sync_editor(cx);
                update = true;
            }
            Bypass => {
                self.bypass = !self.bypass;
                update = true;
            }
            Source(4) => {
                self.source = if self.source == 4 {
                    self.last_source
                } else {
                    self.last_source = self.source;
                    4
                };
                if let Some(p) = self.player.as_mut() {
                    p.send([0xb0, 123, 0]);
                }
                self.rewind = self.source != 4 && (matches!(ROLE, "synth" | "wave") || ID == 96);
                update = true;
            }
            Source(n) => {
                self.set_input(
                    n,
                    audio::demo(
                        n,
                        if self.tune_source() {
                            self.bank.key
                        } else {
                            KEY
                        },
                    ),
                    cx,
                );
                update = true;
            }
            Open(model) => self.start_picker(model),
            Program(step) => {
                if let Some(f) = &mut self.extra {
                    Arc::make_mut(f).step(step);
                    update = true;
                }
            }
            Save(midi) => {
                if self.saving.is_none() && self.source != 4 {
                    let job = self.job();
                    self.saving = Some(thread::spawn(move || job.export(midi).map(|_| midi)));
                }
            }
            Packet => {
                if ID == 150 {
                    self.message = match crate::device::packet(self.bank.knobs) {
                        Some(data) if crate::console::enabled() => {
                            if crate::console::send(&data).is_ok() {
                                "OSC sent".into()
                            } else {
                                "Send failed".into()
                            }
                        }
                        Some(data) if audio::write_export("osc", &data).is_ok() => "OSC saved",
                        _ => "Save failed",
                    }
                    .into()
                }
            }
            Key(n) => {
                self.rewind = true;
                self.bank.key = n.clamp(24, 95);
                update = true;
            }
            Octave(d) => {
                let next = self.bank.key as i16 + d as i16 * 12;
                if !(24..=95).contains(&next) {
                    return;
                }
                self.bank.key = next as u8;
                self.rewind = true;
                update = true;
            }
        }
        if update {
            if self.source < 3
                && self.tune_source()
                && matches!(key, Key(_) | Octave(_) | Reset | Slot(_))
            {
                self.set_input(self.source, audio::demo(self.source, self.bank.key), cx);
            }
            self.refresh();
        }
        if let Some(b) = &self.bus {
            let _ = b.publish("atlas/state", self.status().as_bytes(), false);
        }
        cx.notify();
    }
    fn status(&self) -> String {
        format!(
            "{} {} {} {}",
            ID,
            self.slot,
            self.bank.key,
            if self.player.is_some() {
                "playing"
            } else {
                "stopped"
            }
        )
    }
    fn poll_bus(&mut self, cx: &mut Context<Self>) {
        for e in self
            .bus
            .as_ref()
            .map_or_else(Vec::new, NodeBusClient::drain_events)
        {
            match e {
                BusEvent::Deliver { payload, .. } => match payload.as_slice() {
                    b"play" if self.player.is_none() => self.perform(CommandKey::Play, cx),
                    b"stop" if self.player.is_some() => self.perform(CommandKey::Play, cx),
                    [status, key, vel]
                        if (0x80..=0xef).contains(status) && *key < 128 && *vel < 128 =>
                    {
                        if status >> 4 == 9 && *vel != 0 {
                            if let ControlModel::VelocityFan(m) = &mut self.bank.model
                                && m.learning
                            {
                                m.record_note(*vel);
                                self.sync_editor(cx);
                                self.refresh();
                            }
                            if self.player.is_none() {
                                self.perform(CommandKey::Play, cx)
                            }
                        }
                        if let Some(player) = &mut self.player {
                            player.send([*status, *key, *vel]);
                        }
                    }
                    _ => {}
                },
                #[cfg(unix)]
                BusEvent::RpcCall {
                    from,
                    req_id,
                    method,
                    ..
                } => {
                    if let Some(b) = &self.bus {
                        let _ = b.rpc_reply(
                            req_id,
                            &from,
                            method == "status",
                            self.status().as_bytes(),
                        );
                    }
                }
                _ => {}
            }
        }
    }
    fn pump(&mut self, cx: &mut Context<Self>) {
        if self.saving.as_ref().is_some_and(JoinHandle::is_finished) {
            self.message = match self.saving.take().unwrap().join() {
                Ok(Ok(true)) => "MIDI saved".into(),
                Ok(Ok(false)) => "WAV saved".into(),
                Ok(Err(e)) => e,
                _ => "Save failed".into(),
            }
        }

        if self.restore_pending {
            self.sync_editor(cx);
            self.refresh();
        }
        if self
            .dialog
            .as_mut()
            .is_some_and(|(d, _)| !matches!(d.try_wait(), Ok(None)))
        {
            let (child, model) = self.dialog.take().unwrap();
            if let Ok(o) = child.wait_with_output()
                && o.status.success()
            {
                let path = PathBuf::from(String::from_utf8_lossy(&o.stdout).trim_end());
                self.loading = Some(thread::spawn(move || {
                    if model && crate::extensions::accepts(ID, &path) {
                        let f = crate::extensions::File::open(ID, &path)?;
                        f.prepare(48000.)?;
                        let cache = crate::shelf::put(&f.encode());
                        Ok(Loaded::Extra(Arc::new(f), cache))
                    } else if model && has_model() {
                        if std::fs::metadata(&path).map_err(|_| "Read failed")?.len()
                            > 16 * 1024 * 1024
                        {
                            return Err("Model too large".into());
                        }
                        let text = std::fs::read_to_string(&path).map_err(|_| "Invalid file")?;
                        crate::device::validate(&text)?;
                        let cache = crate::shelf::put(text.as_bytes());
                        Ok(Loaded::Model(Arc::new(text), cache))
                    } else if model {
                        Err("Unsupported bank or model".into())
                    } else {
                        let clip = audio::from_file(&path)?;
                        let name = path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_string();
                        Ok(Loaded::Source(clip, name))
                    }
                }));
            }
        }
        if self.loading.as_ref().is_some_and(JoinHandle::is_finished) {
            match self
                .loading
                .take()
                .unwrap()
                .join()
                .unwrap_or_else(|_| Err("Load failed".into()))
            {
                Ok(Loaded::Source(clip, name)) => {
                    self.filename = name;
                    if self.extra.as_ref().is_some_and(|f| f.instrument()) {
                        self.extra = None;
                        self.media_id = None;
                    }
                    self.set_input(3, clip, cx);
                    self.refresh()
                }
                Ok(Loaded::Extra(f, cache)) => {
                    self.media_id = cache;
                    self.extra = Some(f);
                    self.sync_media();
                    self.amp = None;
                    self.refresh()
                }
                Ok(Loaded::Model(text, cache)) => {
                    self.media_id = cache;
                    self.extra = None;
                    self.amp = Some(text);
                    self.sync_media();
                    self.refresh()
                }
                Err(e) => self.message = e,
            }
        }
        if self.running.as_ref().is_some_and(JoinHandle::is_finished) {
            let result = self
                .running
                .take()
                .unwrap()
                .join()
                .unwrap_or_else(|_| Err("Render failed".into()));
            if let Some(job) = self.queued.take() {
                self.running = Some(thread::spawn(move || job.render()))
            } else {
                match result {
                    Ok(output) => {
                        self.output = output;
                        self.failed = false;
                    }
                    Err(e) => {
                        self.message = e;
                        if self.player.is_none() {
                            self.failed = true;
                        }
                    }
                }
            }
        }
        if self.player.as_ref().is_some_and(Player::ended) {
            self.player = None;
            self.message = "Audio unavailable".into();
        }
    }
}
impl Drop for AppView {
    fn drop(&mut self) {
        if let Some((mut child, _)) = self.dialog.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        drop(self.player.take());
        if let Some(t) = self.saving.take() {
            let _ = t.join();
        }
        if let Some(t) = self.loading.take() {
            let _ = t.join();
        }
        if let Some(t) = self.running.take() {
            let _ = t.join();
        }
    }
}
impl Render for AppView {
    fn render(&mut self, w: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.poll_bus(cx);
        self.pump(cx);
        if self.busy() || self.player.is_some() || self.bus.is_some() {
            w.request_animation_frame();
        }
        self.panel(w, cx)
    }
}
