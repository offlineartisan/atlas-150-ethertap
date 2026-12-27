//! Eurorack Grain Resonator. MIT © 2026 scopalaffairs, revision e53e220e.
//! Adaptation for a stereo Atlas insert. See evidence/parity/lab-notices.md.
//! Each side owns its own resonator, oscillator, grains and memory.
//! Floating-point intrinsics use the standard library.
pub mod exciter {
    //! Anregung des Resonators: Einzelimpuls plus Rauschen mit abklingender Hülle.
    //! docs/design.md, Abschnitt 4.

    use super::params::{ExciteParams, sanitize_sample_rate};
    use super::rng::Pcg32;

    /// Zeitkonstante, mit der das Rauschen nach Note-off ausgeblendet wird.
    const RELEASE_S: f32 = 0.02;

    #[derive(Clone, Debug)]
    pub struct Exciter {
        sample_rate: f32,
        seed: u64,
        rng: Pcg32,
        params: ExciteParams,
        decay_coeff: f32,
        release_coeff: f32,
        env: f32,
        gate: bool,
        velocity: f32,
        pending_impulse: f32,
        noise_scale: f32,
    }

    impl Exciter {
        pub fn new(sample_rate: f32, seed: u64) -> Self {
            let sample_rate = sanitize_sample_rate(sample_rate);
            let mut e = Self {
                sample_rate,
                seed,
                rng: Pcg32::new(seed, 0x4558_4349), // Stream "EXCI"
                params: ExciteParams::default(),
                decay_coeff: 0.0,
                release_coeff: 1.0 - f32::exp(-1.0 / (sample_rate * RELEASE_S)),
                env: 0.0,
                gate: false,
                velocity: 0.0,
                pending_impulse: 0.0,
                noise_scale: 1.0,
            };
            e.set_params(&ExciteParams::default());
            e
        }

        pub fn set_params(&mut self, params: &ExciteParams) {
            self.params = params.sanitized();
            self.decay_coeff =
                1.0 - f32::exp(-1.0 / (self.sample_rate * self.params.noise_decay_ms * 0.001));
        }

        /// Skaliert nur das Rauschen (der Impuls bleibt unverändert).
        ///
        /// Dauerrauschen in einen Resonator mit Abklingzeit T60 ergibt pro Mode einen Effektivwert von
        /// etwa `sigma * w * sqrt(fs * T60 / 27,6)`. Die Stimme gleicht das mit
        /// `sqrt(27,6 / (fs * T60))` aus, damit `noise = 1` unabhängig von `decay` ähnlich laut bleibt.
        pub fn set_noise_scale(&mut self, scale: f32) {
            self.noise_scale = if scale.is_finite() {
                scale.clamp(0.0, 1.0)
            } else {
                1.0
            };
        }

        /// Anschlag. `velocity` in 0..=1.
        pub fn trigger(&mut self, velocity: f32) {
            self.velocity = velocity.clamp(0.0, 1.0);
            self.pending_impulse = self.params.impulse * self.velocity;
            self.env = 1.0;
            self.gate = true;
        }

        pub fn release(&mut self) {
            self.gate = false;
        }

        /// Setzt den Zufallsstrom auf den Anfang zurück (gleicher Seed, gleiche Folge).
        pub fn reseed(&mut self) {
            self.rng = Pcg32::new(self.seed, 0x4558_4349);
        }

        pub fn reset(&mut self) {
            self.env = 0.0;
            self.gate = false;
            self.pending_impulse = 0.0;
        }

        /// Hülle ausgeklungen und kein Impuls ausstehend.
        pub fn is_idle(&self) -> bool {
            !self.gate && self.pending_impulse == 0.0 && self.env < 1e-5
        }

        #[inline]
        pub fn next(&mut self) -> f32 {
            let impulse = core::mem::take(&mut self.pending_impulse);
            let (target, coeff) = if self.gate {
                (self.params.noise_sustain, self.decay_coeff)
            } else {
                (0.0, self.release_coeff)
            };
            self.env += (target - self.env) * coeff;
            if self.env < 1e-9 {
                self.env = 0.0;
            }
            let noise = self.rng.next_bipolar()
                * self.env
                * self.params.noise
                * self.velocity
                * self.noise_scale;
            impulse + noise
        }
    }
}
pub mod grain {
    //! Granulare Sampleanregung: ein fester Pool von Grains liest aus einem Sample und speist den
    //! Resonator. docs/design.md, Abschnitt 15.4.

    use super::params::{GrainParams, sanitize_sample_rate};
    use super::rng::Pcg32;

    /// Obergrenze gleichzeitiger Grains pro Stimme. Ist der Pool voll, wird ein neuer Grain ausgelassen.
    pub const MAX_GRAINS: usize = 16;

    /// Feste Verstärkung, damit `level = 1` bei rauschartigem Material ungefähr so laut klingt wie die
    /// Rauschanregung der Stimme bei `noise = 1` (gemessen: Verhältnis 2,0 bis 3,3, Mittel 2,6).
    pub const GRAIN_GAIN: f32 = 2.5;

    /// Obergrenze für Sample-Werte (24 dB über Vollaussteuerung). Riesige, aber endliche Werte aus
    /// beschädigten Dateien würden den Resonator sonst minutenlang nachklingen lassen.
    pub const SAMPLE_LIMIT: f32 = 16.0;

    /// Dauer, in der Grains nach einem Samplewechsel ausgeblendet werden.
    pub const FADE_S: f32 = 0.008;

    pub(crate) const WINDOW_POINTS: usize = 256;

    /// Kleinste Überlappung (Grains gleichzeitig), ab der die Pegelnormierung nicht weiter anhebt.
    pub(crate) const MIN_OVERLAP: f32 = 0.05;

    /// Hann-Fenster als Tabelle (auch von den Gedächtnis-Grains benutzt).
    pub(crate) fn hann_table() -> [f32; WINDOW_POINTS + 1] {
        let mut window = [0.0f32; WINDOW_POINTS + 1];
        for (i, w) in window.iter_mut().enumerate() {
            let x = i as f32 / WINDOW_POINTS as f32;
            *w = 0.5 - 0.5 * f32::cos(2.0 * core::f32::consts::PI * x);
        }
        window
    }

    /// Fensterwert bei `x` in 0..=1 (lineare Interpolation in der Tabelle).
    #[inline]
    pub(crate) fn window_lookup(table: &[f32; WINDOW_POINTS + 1], x: f32) -> f32 {
        let t = x.clamp(0.0, 1.0) * WINDOW_POINTS as f32;
        let i = (t as usize).min(WINDOW_POINTS - 1);
        let frac = t - i as f32;
        table[i] * (1.0 - frac) + table[i + 1] * frac
    }

    /// Sicht auf ein Sample, vom Aufrufer pro Block übergeben (mono). Der Kern liest nur.
    #[derive(Clone, Copy, Debug)]
    pub struct SampleView<'a> {
        pub data: &'a [f32],
        /// Samplerate der Daten. Weicht sie von der Engine-Rate ab, ändert sich die Tonhöhe.
        pub sample_rate: f32,
        /// Erhöht sich bei jedem neuen Sample; löst das Ausblenden laufender Grains aus.
        pub generation: u32,
    }

    impl SampleView<'static> {
        pub const EMPTY: SampleView<'static> = SampleView {
            data: &[],
            sample_rate: 48_000.0,
            generation: 0,
        };
    }

    #[derive(Clone, Copy, Debug, Default)]
    struct Grain {
        active: bool,
        /// Leseposition im Sample (f64: bei Samples von mehreren Millionen Frames reicht f32 nicht).
        pos: f64,
        inc: f64,
        age: u32,
        len: u32,
        gain: f32,
        /// Letzter Ausgabewert (ohne `gain`); beim Samplewechsel wird er gehalten und ausgeblendet.
        last: f32,
        frozen: bool,
        fade_step: f32,
    }

    #[derive(Clone, Debug)]
    pub struct GrainPool {
        sample_rate: f32,
        seed: u64,
        rng: Pcg32,
        params: GrainParams,
        grains: [Grain; MAX_GRAINS],
        window: [f32; WINDOW_POINTS + 1],
        countdown: f32,
        generation: u32,
        started: u64,
    }

    fn new_rng(seed: u64) -> Pcg32 {
        Pcg32::new(seed, 0x4752_4149) // Stream "GRAI"
    }

    impl GrainPool {
        pub fn new(sample_rate: f32, seed: u64) -> Self {
            Self {
                sample_rate: sanitize_sample_rate(sample_rate),
                seed,
                rng: new_rng(seed),
                params: GrainParams::DEFAULT,
                grains: [Grain::default(); MAX_GRAINS],
                window: hann_table(),
                countdown: 0.0,
                generation: 0,
                started: 0,
            }
        }

        pub fn set_params(&mut self, params: &GrainParams) {
            self.params = params.sanitized();
        }

        /// Anzahl gerade klingender Grains.
        pub fn active_grains(&self) -> usize {
            self.grains.iter().filter(|g| g.active).count()
        }

        /// Anzahl insgesamt gestarteter Grains seit dem Erzeugen (für Tests und die spätere Anzeige).
        pub fn started(&self) -> u64 {
            self.started
        }

        pub fn is_idle(&self) -> bool {
            self.active_grains() == 0
        }

        /// Beendet alle Grains sofort (Stimme stumm); der Zufallsstrom läuft weiter.
        pub fn clear(&mut self) {
            for g in &mut self.grains {
                g.active = false;
            }
        }

        /// Setzt den Zufallsstrom auf den Anfang (gleicher Seed, gleiche Folge).
        pub fn reseed(&mut self) {
            self.rng = new_rng(self.seed);
            self.countdown = 0.0;
        }

        /// Neuer Anschlag: der nächste Grain startet sofort.
        pub fn retrigger(&mut self) {
            self.countdown = 0.0;
        }

        #[inline]
        fn window_at(&self, x: f32) -> f32 {
            window_lookup(&self.window, x)
        }

        /// Samplewechsel: Die alten Daten stehen nicht mehr zur Verfügung, und ein Weiterlesen aus dem
        /// neuen Sample würde die Ausgabe springen lassen. Deshalb hält jeder aktive Grain seinen letzten
        /// Wert und blendet ihn in `FADE_S` linear aus. Die Ausgabe bleibt stetig.
        fn start_fade(&mut self) {
            let fade_samples = (FADE_S * self.sample_rate).max(1.0);
            for g in self.grains.iter_mut().filter(|g| g.active) {
                g.frozen = true;
                g.fade_step = g.gain / fade_samples;
            }
        }

        fn spawn(&mut self, sample: &SampleView<'_>, note: u8) {
            let len = sample.data.len();
            let p = self.params;
            let rate_ratio = if sample.sample_rate.is_finite() && sample.sample_rate > 0.0 {
                sample.sample_rate / self.sample_rate
            } else {
                1.0
            };
            let semitones =
                p.rate_semitones + p.key_follow * (note.min(127) as f32 - p.root_note as f32);
            let inc = f32::exp2(semitones / 12.0) as f64 * rate_ratio as f64;

            let u = 0.5 * self.rng.next_bipolar();
            let start = (p.position + p.jitter * 0.1 * u).clamp(0.0, 1.0) as f64 * (len - 1) as f64;
            let size = (p.size_ms * 0.001 * self.sample_rate) as f64;
            let available = ((len - 1) as f64 - start) / inc;
            let grain_len = f64::floor(size.min(available));
            if !(grain_len >= 2.0) {
                return;
            }
            if let Some(slot) = self.grains.iter_mut().find(|g| !g.active) {
                *slot = Grain {
                    active: true,
                    pos: start,
                    inc,
                    age: 0,
                    len: grain_len as u32,
                    gain: 1.0,
                    last: 0.0,
                    frozen: false,
                    fade_step: 0.0,
                };
                self.started += 1;
            }
        }

        /// Ein Sample der Grain-Summe (vor Pegel durch die Stimme). `spawn` erlaubt neue Grains
        /// (solange die Note gehalten wird); laufende Grains klingen immer zu Ende.
        #[inline]
        pub fn next(&mut self, sample: &SampleView<'_>, note: u8, spawn: bool) -> f32 {
            if sample.generation != self.generation {
                self.generation = sample.generation;
                self.start_fade();
            }
            let len = sample.data.len();
            if spawn && len >= 2 {
                self.countdown -= 1.0;
                if self.countdown <= 0.0 {
                    self.spawn(sample, note);
                    let interval = self.sample_rate / self.params.density;
                    let u = 0.5 * self.rng.next_bipolar();
                    self.countdown += interval * (1.0 + self.params.jitter * u);
                }
            }

            let mut sum = 0.0f32;
            for i in 0..MAX_GRAINS {
                let g = self.grains[i];
                if !g.active {
                    continue;
                }
                if g.frozen {
                    sum += g.last * g.gain;
                    let gr = &mut self.grains[i];
                    gr.gain -= gr.fade_step;
                    if gr.gain <= 0.0 {
                        gr.active = false;
                    }
                    continue;
                }
                if len < 2 || g.age >= g.len {
                    self.grains[i].active = false;
                    continue;
                }
                let idx = f64::floor(g.pos);
                let frac = (g.pos - idx) as f32;
                let i0 = (idx as usize).min(len - 1);
                let i1 = (i0 + 1).min(len - 1);
                let s = sample.data[i0] * (1.0 - frac) + sample.data[i1] * frac;
                let x = g.age as f32 / (g.len - 1) as f32;
                let value = s.clamp(-SAMPLE_LIMIT, SAMPLE_LIMIT) * self.window_at(x);
                sum += value;

                let gr = &mut self.grains[i];
                gr.last = value;
                gr.pos += gr.inc;
                gr.age += 1;
            }
            // Gleich laute Anregung über Dichte und Größe: unkorrelierte Grains addieren sich mit
            // sqrt(Überlappung). Die Untergrenze 0,05 begrenzt die Verstärkung seltener, kurzer Grains
            // auf etwa das 4,5-Fache.
            let overlap = self.params.density * self.params.size_ms * 0.001;
            let norm = 1.0 / f32::sqrt(overlap.max(MIN_OVERLAP));
            let out = sum * self.params.level * norm * GRAIN_GAIN;
            if out.is_finite() { out } else { 0.0 }
        }
    }
}
pub mod limiter {
    //! Ausgangsschutz für die Stimme. Rein statisch (ohne Zustand), unter `KNEE` transparent.
    //!
    //! Schützt vor Summation bei schnellem Neuanschlagen. Beweist keine Stabilität interner
    //! Rückwege (siehe docs/design.md, Abschnitt 4.1): der Resonator selbst ist linear und stabil
    //! und wird davon unabhängig getestet.

    pub const KNEE: f32 = 0.8;

    /// Identisch bis `KNEE`, danach stetig differenzierbar mit Asymptote bei ±1.
    /// `NaN` wird zu 0, ±∞ zu ±1; so erreicht nie ein nicht endlicher Wert den Ausgang.
    #[inline]
    pub fn soft_limit(x: f32) -> f32 {
        if x.is_nan() {
            return 0.0;
        }
        let a = x.abs();
        if a.is_infinite() {
            return if x < 0.0 { -1.0 } else { 1.0 };
        }
        if a <= KNEE {
            return x;
        }
        let range = 1.0 - KNEE;
        let over = a - KNEE;
        let limited = KNEE + range * over / (over + range);
        if x < 0.0 { -limited } else { limited }
    }
}
pub mod memory {
    //! Klanggedächtnis (docs/design.md, Abschnitt 17): Ring mit Schreibpfad und die Gedächtnis-Grains.

    use super::grain::{MAX_GRAINS, MIN_OVERLAP, WINDOW_POINTS, hann_table, window_lookup};
    use super::limiter::soft_limit;
    use super::params::{GrainParams, MemoryParams, sanitize_sample_rate};
    use super::rng::Pcg32;

    /// Länge des Rings in Sekunden [Startwert].
    pub const MEMORY_SECONDS: f32 = 2.0;

    /// Kleinster Abstand zwischen Lesekopf und neuestem Sample, damit die lineare Interpolation nie das
    /// Schreibsample berührt (das neueste Sample hat den Abstand 1).
    pub const MIN_DELAY: usize = 4;

    /// Aufnahmenote einer nie beschriebenen Stelle. Dort gibt es nichts umzustimmen: `order` ändert die Rate
    /// der Grains nur, wo wirklich eine Note aufgenommen wurde (sonst würde ein frischer oder geleerter Ring
    /// die gespielte Note gegen Note 0 umstimmen).
    pub const NOTE_UNKNOWN: u8 = 255;

    /// Eckfrequenz des Hochpasses am Schreibpfad (entfernt Gleichanteil).
    const HP_HZ: f32 = 20.0;

    /// Dauer, in der ein Grain ausgeblendet wird, wenn er den erlaubten Abstandsbereich verlassen würde
    /// (nur nach einem Wechsel von `freeze`).
    pub const FADE_S: f32 = 0.002;

    /// Die Rate der Gedächtnis-Grains wird auf diesen Betrag (in Halbtönen) begrenzt.
    pub const MAX_RATE_SEMITONES: f32 = 48.0;

    /// Feste Verstärkung der Gedächtnis-Grains vor dem Resonator [Startwert; Kalibrierung in
    /// docs/design.md, Abschnitt 17.4]. `memory = 1` entspricht dieser Verstärkung.
    pub const MEMORY_GAIN: f32 = 0.6;

    /// Pegel des Resonatorausgangs, ab dem die Rückführung zurückgenommen wird [Startwert]. Der Pegelfolger
    /// (`Leveler`) hält eine sich selbst tragende Textur etwa auf Notenlautstärke.
    pub const LEVELER_THRESHOLD: f32 = 0.18;
    const LEVELER_ATTACK_S: f32 = 0.005;
    const LEVELER_RELEASE_S: f32 = 0.150;

    /// Obergrenze des Ringinhalts (Asymptote der Begrenzung). Bis 0,8 · `RING_CEILING` bleibt der Schreibpfad
    /// transparent; darüber sättigt er weich. Damit ist der Rückweg beschränkt, auch wenn er sich selbst anregt.
    pub const RING_CEILING: f32 = 0.6;

    /// Eingänge des Schreibpfads werden auf diesen Betrag begrenzt, bevor der Hochpass sie sieht.
    const INPUT_LIMIT: f32 = 16.0;

    /// Ring aus Audio und Aufnahmenoten. Allokiert nur in `new`.
    #[derive(Clone, Debug)]
    pub struct MemoryBuffer {
        data: Vec<f32>,
        notes: Vec<u8>,
        /// Index, an den das nächste Sample geschrieben wird (das älteste liegt dort).
        write: usize,
        written: u64,
        hp_r: f32,
        hp_x1: f32,
        hp_y1: f32,
    }

    impl MemoryBuffer {
        pub fn new(sample_rate: f32) -> Self {
            let sample_rate = sanitize_sample_rate(sample_rate);
            let len = ((sample_rate * MEMORY_SECONDS) as usize).max(MIN_DELAY * 4);
            Self {
                data: vec![0.0; len],
                notes: vec![NOTE_UNKNOWN; len],
                write: 0,
                written: 0,
                hp_r: 1.0 - 2.0 * core::f32::consts::PI * HP_HZ / sample_rate,
                hp_x1: 0.0,
                hp_y1: 0.0,
            }
        }

        pub fn len(&self) -> usize {
            self.data.len()
        }

        pub fn is_empty(&self) -> bool {
            self.data.is_empty()
        }

        /// Größter lesbarer Abstand: das Sample an der Schreibposition (das älteste) wird als Nächstes
        /// überschrieben und bleibt unberührt.
        pub fn max_delay(&self) -> f64 {
            (self.data.len() - MIN_DELAY) as f64
        }

        /// Größe des Rings auf dem Heap in Bytes (Audio und Aufnahmenoten).
        pub fn heap_bytes(&self) -> usize {
            self.data.len() * core::mem::size_of::<f32>() + self.notes.len()
        }

        /// Anzahl der seit dem Anlegen oder `clear` geschriebenen Samples (für Tests und Anzeige).
        pub fn written(&self) -> u64 {
            self.written
        }

        fn clamp_delay(&self, delay: f64) -> f64 {
            if delay.is_nan() {
                MIN_DELAY as f64
            } else {
                delay.clamp(MIN_DELAY as f64, self.max_delay())
            }
        }

        fn floor_index(&self, delay: f64) -> (usize, f32) {
            let p = self.write as f64 - self.clamp_delay(delay);
            let base = f64::floor(p);
            let index = (base as i64).rem_euclid(self.data.len() as i64) as usize;
            (index, (p - base) as f32)
        }

        /// Wert beim Abstand `delay` (in Samples, linear interpoliert). Abstände außerhalb von
        /// `MIN_DELAY..=max_delay()` werden geklemmt.
        #[inline]
        pub fn read(&self, delay: f64) -> f32 {
            let (i0, frac) = self.floor_index(delay);
            let i1 = if i0 + 1 == self.data.len() { 0 } else { i0 + 1 };
            let get = |i: usize| {
                if (i as u64) < self.written {
                    self.data[i]
                } else {
                    0.
                }
            };
            get(i0) * (1.0 - frac) + get(i1) * frac
        }

        /// MIDI-Note, die beim Schreiben der Stelle `delay` galt.
        #[inline]
        pub fn note_at(&self, delay: f64) -> u8 {
            let i = self.floor_index(delay).0;
            if (i as u64) < self.written {
                self.notes[i]
            } else {
                NOTE_UNKNOWN
            }
        }

        /// Schreibt ohne Filter (für Tests und als letzter Schritt von `write`).
        pub fn write_raw(&mut self, value: f32, note: u8) {
            self.data[self.write] = value;
            self.notes[self.write] = note;
            self.write += 1;
            if self.write == self.data.len() {
                self.write = 0;
            }
            self.written += 1;
        }

        /// Schreibpfad: Eingang bereinigen, Hochpass (Gleichanteil), weiche Begrenzung unter 1, in den Ring.
        #[inline]
        pub fn write(&mut self, y: f32, note: u8) {
            let x = if y.is_finite() {
                y.clamp(-INPUT_LIMIT, INPUT_LIMIT)
            } else {
                0.0
            };
            let hp = x - self.hp_x1 + self.hp_r * self.hp_y1;
            self.hp_x1 = x;
            self.hp_y1 = if hp.abs() < 1e-18 { 0.0 } else { hp };
            self.write_raw(soft_limit(hp / RING_CEILING) * RING_CEILING, note);
        }

        /// Leert den Ring, die Noten, die Schreibposition und den Hochpass. Allokiert nicht.
        pub fn clear(&mut self) {
            // Invalidate the prefix in O(1); the ring is filled sequentially from index zero.
            self.write = 0;
            self.written = 0;
            self.hp_x1 = 0.0;
            self.hp_y1 = 0.0;
        }
    }

    #[derive(Clone, Copy, Debug, Default)]
    struct MemoryGrain {
        active: bool,
        /// Abstand des Lesekopfs zum neuesten Sample (f64: der Abstand ändert sich um Bruchteile).
        delay: f64,
        inc: f64,
        age: u32,
        len: u32,
        /// Letzter Ausgabewert (ohne `gain`), wird beim Ausblenden gehalten.
        last: f32,
        gain: f32,
        fade_step: f32,
        fading: bool,
    }

    /// Pool von Grains, die aus dem Gedächtnisring lesen (docs/design.md, Abschnitt 17.3). Benutzt Size,
    /// Density, Jitter und Rate der Sample-Grains; der Abstand hinter dem Schreibzeiger ist `MemoryParams::time_s`
    /// (nicht die Grain-Position, 22.1).
    #[derive(Clone, Debug)]
    pub struct MemoryGrains {
        sample_rate: f32,
        seed: u64,
        rng: Pcg32,
        params: GrainParams,
        order: f32,
        time_s: f32,
        grains: [MemoryGrain; MAX_GRAINS],
        window: [f32; WINDOW_POINTS + 1],
        countdown: f32,
        started: u64,
    }

    fn new_rng(seed: u64) -> Pcg32 {
        Pcg32::new(seed, 0x4d45_4d4f) // Stream "MEMO"
    }

    impl MemoryGrains {
        pub fn new(sample_rate: f32, seed: u64) -> Self {
            Self {
                sample_rate: sanitize_sample_rate(sample_rate),
                seed,
                rng: new_rng(seed),
                params: GrainParams::DEFAULT,
                order: MemoryParams::DEFAULT.order,
                time_s: MemoryParams::DEFAULT.time_s,
                grains: [MemoryGrain::default(); MAX_GRAINS],
                window: hann_table(),
                countdown: 0.0,
                started: 0,
            }
        }

        pub fn set_params(&mut self, grains: &GrainParams, memory: &MemoryParams) {
            self.params = grains.sanitized();
            let memory = memory.sanitized();
            self.order = memory.order;
            self.time_s = memory.time_s;
        }

        pub fn active_grains(&self) -> usize {
            self.grains.iter().filter(|g| g.active).count()
        }

        pub fn started(&self) -> u64 {
            self.started
        }

        pub fn is_idle(&self) -> bool {
            self.active_grains() == 0
        }

        /// Beendet alle Grains sofort; der Zufallsstrom läuft weiter.
        pub fn clear(&mut self) {
            for g in &mut self.grains {
                g.active = false;
            }
        }

        pub fn reseed(&mut self) {
            self.rng = new_rng(self.seed);
            self.countdown = 0.0;
        }

        /// Neuer Anschlag: der nächste Grain startet sofort.
        pub fn retrigger(&mut self) {
            self.countdown = 0.0;
        }

        fn spawn(&mut self, ring: &MemoryBuffer, note: u8, write_step: f64) {
            let p = self.params;
            // Spawn-Grenzen mit einem Sample Reserve gegenüber den Lesegrenzen (Rundungsfehler).
            let min = MIN_DELAY as f64 + 1.0;
            let max = ring.max_delay() - 1.0;

            // Rückblick `time_s`, gestreut um bis zu ±20 % · Jitter (docs/design.md, 22.1).
            let u = 0.5 * self.rng.next_bipolar();
            let spread = 1.0 + 0.4 * p.jitter * u;
            let mut delay = (self.time_s * spread * self.sample_rate) as f64;
            delay = delay.clamp(min, max);

            let recorded = match ring.note_at(delay) {
                NOTE_UNKNOWN => note.min(127), // nie beschrieben: kein Retuning
                known => known,
            };
            let semitones = (p.rate_semitones
                + self.order * (note.min(127) as f32 - recorded as f32))
                .clamp(-MAX_RATE_SEMITONES, MAX_RATE_SEMITONES);
            let inc = f32::exp2(semitones / 12.0) as f64;

            // Lesekopf und Schreibzeiger laufen mit `inc` und `write_step`; der Abstand ändert sich pro
            // Sample um `drift`. Länge und Start so wählen, dass er im ganzen Grain im erlaubten Bereich bleibt.
            let drift = write_step - inc;
            let mut len = p.size_ms as f64 * 0.001 * self.sample_rate as f64;
            if drift != 0.0 {
                len = len.min((max - min) / drift.abs());
            }
            let len = f64::floor(len);
            if !(len >= 2.0) {
                return;
            }
            let lo = min + (-len * drift).max(0.0);
            let hi = max - (len * drift).max(0.0);
            delay = delay.clamp(lo, hi);

            if let Some(slot) = self.grains.iter_mut().find(|g| !g.active) {
                *slot = MemoryGrain {
                    active: true,
                    delay,
                    inc,
                    age: 0,
                    len: len as u32,
                    last: 0.0,
                    gain: 1.0,
                    fade_step: 0.0,
                    fading: false,
                };
                self.started += 1;
            }
        }

        /// Ein Sample der Gedächtnis-Grain-Summe, normiert auf die Überlappung (ohne `memory` und ohne
        /// feste Verstärkung; beides setzt die Stimme). `spawn` erlaubt neue Grains (solange die Note
        /// gehalten wird); laufende klingen immer zu Ende. `writing` sagt, ob der Schreibzeiger läuft.
        #[inline]
        pub fn next(&mut self, ring: &MemoryBuffer, note: u8, spawn: bool, writing: bool) -> f32 {
            let write_step = if writing { 1.0 } else { 0.0 };
            if spawn {
                self.countdown -= 1.0;
                if self.countdown <= 0.0 {
                    self.spawn(ring, note, write_step);
                    let interval = self.sample_rate / self.params.density;
                    let u = 0.5 * self.rng.next_bipolar();
                    self.countdown += interval * (1.0 + self.params.jitter * u);
                }
            }

            let min = MIN_DELAY as f64;
            let max = ring.max_delay();
            let fade_samples = (FADE_S * self.sample_rate).max(1.0);
            let mut sum = 0.0f32;
            for i in 0..MAX_GRAINS {
                let g = self.grains[i];
                if !g.active {
                    continue;
                }
                if g.fading {
                    sum += g.last * g.gain;
                    let gr = &mut self.grains[i];
                    gr.gain -= gr.fade_step;
                    if gr.gain <= 0.0 {
                        gr.active = false;
                    }
                    continue;
                }
                if g.age >= g.len {
                    self.grains[i].active = false;
                    continue;
                }
                debug_assert!(
                    g.delay >= min && g.delay <= max,
                    "Lesekopf außerhalb des erlaubten Bereichs: {}",
                    g.delay
                );
                let x = g.age as f32 / (g.len - 1) as f32;
                let value = ring.read(g.delay) * window_lookup(&self.window, x);
                sum += value;

                let gr = &mut self.grains[i];
                gr.last = value;
                let next = g.delay + (write_step - g.inc);
                if next < min || next > max {
                    // Nach einem Wechsel von `freeze` würde der Grain den Bereich verlassen: halten und ausblenden.
                    gr.fading = true;
                    gr.gain = 1.0;
                    gr.fade_step = 1.0 / fade_samples;
                } else {
                    gr.delay = next;
                    gr.age += 1;
                }
            }
            let overlap = self.params.density * self.params.size_ms * 0.001;
            let out = sum / f32::sqrt(overlap.max(MIN_OVERLAP));
            if out.is_finite() { out } else { 0.0 }
        }
    }

    /// Pegelfolger in der Rückführung (docs/design.md, Abschnitt 17.4): verfolgt den Betrag des
    /// Resonatorausgangs und liefert eine Verstärkung `1 / (1 + (Pegel / LEVELER_THRESHOLD)²)` für die
    /// Gedächtnis-Grains. Bei kleinen Pegeln ist sie 1; wird der Resonator lauter, schrumpft die Rückführung,
    /// sodass auch eine weit über die Eigenanregung hinaus aufgedrehte Rückführung etwa Notenlautstärke hält.
    #[derive(Clone, Debug)]
    pub struct Leveler {
        env: f32,
        attack: f32,
        release: f32,
    }

    impl Leveler {
        pub fn new(sample_rate: f32) -> Self {
            let sr = sanitize_sample_rate(sample_rate);
            Self {
                env: 0.0,
                attack: 1.0 - f32::exp(-1.0 / (LEVELER_ATTACK_S * sr)),
                release: 1.0 - f32::exp(-1.0 / (LEVELER_RELEASE_S * sr)),
            }
        }

        /// Verstärkung für das nächste Sample (aus dem Pegel der vorigen).
        #[inline]
        pub fn gain(&self) -> f32 {
            let r = self.env / LEVELER_THRESHOLD;
            1.0 / (1.0 + r * r)
        }

        /// Pegel mit dem aktuellen Resonatorausgang nachführen. Nicht endliche Werte zählen als 0.
        #[inline]
        pub fn update(&mut self, raw: f32) {
            let a = if raw.is_finite() { raw.abs() } else { 0.0 };
            let k = if a > self.env {
                self.attack
            } else {
                self.release
            };
            self.env += (a - self.env) * k;
            if self.env < 1e-18 {
                self.env = 0.0;
            }
        }

        pub fn reset(&mut self) {
            self.env = 0.0;
        }
    }
}
pub mod modes {
    //! Frequenzverhältnisse der Resonatormoden ("Material"). docs/design.md, Abschnitt 4.2.
    //!
    //! Alle Tabellen liefern für Mode 1 exakt das Verhältnis 1.0, damit `f0` die Grundfrequenz ist,
    //! und sind streng monoton steigend.

    use core::f32::consts::PI;

    /// Anzahl der Materialtabellen: harmonisch, ungeradzahlig (Rohr), freier Stab, inharmonische Platte.
    pub const TABLES: usize = 4;

    /// Verhältnis `f_n / f_0` der Mode `index` (0-basiert, Mode-Nummer n = index + 1) in Tabelle `table`.
    pub fn ratio(table: usize, index: usize) -> f32 {
        let n = (index + 1) as f32;
        match table {
            0 => n,
            1 => 2.0 * n - 1.0,
            2 => {
                // Frei-freier Stab: (beta_n / beta_1)^2 mit beta_1 = 4.7300407, beta_n = (n + 0.5) * pi für n >= 2.
                let beta = |m: f32| if m < 1.5 { 4.730_040_7 } else { (m + 0.5) * PI };
                let r = beta(n) / beta(1.0);
                r * r
            }
            _ => {
                // Inharmonische Platte: n^1.6 plus feste, deterministische Störung, normiert auf Mode 1.
                // Die additive Störung (|0.4|) bleibt kleiner als der kleinste Modenabstand (> 2.0),
                // daher bleibt die Reihenfolge der Moden erhalten.
                let raw = |m: f32| f32::powf(m, 1.6) + 0.4 * f32::sin(2.399 * m);
                raw(n) / raw(1.0)
            }
        }
    }

    /// Verhältnis für `material` in [0, 1]: lineare Überblendung benachbarter Tabellen.
    pub fn ratio_for_material(material: f32, index: usize) -> f32 {
        let pos = material.clamp(0.0, 1.0) * (TABLES - 1) as f32;
        let lo = (pos as usize).min(TABLES - 2);
        let frac = pos - lo as f32;
        (1.0 - frac) * ratio(lo, index) + frac * ratio(lo + 1, index)
    }
}
pub mod oscillator {
    //! Oszillator mit vier Wellenformen und Hülle (docs/design.md, Abschnitt 18.3).
    //! Säge und Puls laufen mit PolyBLEP, damit Aliasing das Spektrum nicht verfälscht.

    use super::params::{OscParams, Wave, sanitize_sample_rate};

    const ATTACK_S: f32 = 0.002;
    /// Größter Phasenschritt pro Sample (0,45 der Samplerate); darüber ist die Korrektur sinnlos.
    const MAX_STEP: f32 = 0.45;
    /// ln(1000): Ausklingzeit T60 = Zeitkonstante · ln(1000).
    const LN_1000: f32 = 6.907_755;
    /// Unter diesem Hüllenwert nach Note-off ist der Oszillator still.
    const IDLE_LEVEL: f32 = 1e-5;

    #[derive(Clone, Debug)]
    pub struct Oscillator {
        sample_rate: f32,
        params: OscParams,
        phase: f32,
        step: f32,
        env: f32,
        gate: bool,
        velocity: f32,
        attack_coeff: f32,
        release_coeff: f32,
    }

    impl Oscillator {
        pub fn new(sample_rate: f32) -> Self {
            let sample_rate = sanitize_sample_rate(sample_rate);
            let mut o = Self {
                sample_rate,
                params: OscParams::DEFAULT,
                phase: 0.0,
                step: 0.0,
                env: 0.0,
                gate: false,
                velocity: 0.0,
                attack_coeff: 1.0 - f32::exp(-1.0 / (sample_rate * ATTACK_S)),
                release_coeff: 0.0,
            };
            o.set_release(0.3);
            o
        }

        pub fn set_params(&mut self, params: &OscParams) {
            self.params = params.sanitized();
        }

        /// Ausklingzeit nach Note-off (T60) in Sekunden.
        pub fn set_release(&mut self, seconds: f32) {
            let tau = seconds.max(0.001) / LN_1000; // `max` ignoriert NaN
            self.release_coeff = 1.0 - f32::exp(-1.0 / (self.sample_rate * tau));
        }

        /// Nicht endliche Werte werden ignoriert, negative und zu hohe geklemmt.
        pub fn set_frequency(&mut self, hz: f32) {
            if hz.is_finite() {
                self.step = (hz / self.sample_rate).clamp(0.0, MAX_STEP);
            }
        }

        pub fn note_on(&mut self, velocity: f32) {
            self.velocity = if velocity.is_finite() {
                velocity.clamp(0.0, 1.0)
            } else {
                0.5
            };
            self.phase = 0.0;
            self.gate = true;
        }

        pub fn note_off(&mut self) {
            self.gate = false;
        }

        pub fn reset(&mut self) {
            self.env = 0.0;
            self.gate = false;
            self.phase = 0.0;
        }

        pub fn is_idle(&self) -> bool {
            !self.gate && self.env == 0.0
        }

        #[inline]
        pub fn next(&mut self) -> f32 {
            let (target, coeff) = if self.gate {
                (1.0, self.attack_coeff)
            } else {
                (0.0, self.release_coeff)
            };
            self.env += (target - self.env) * coeff;
            if !self.gate && self.env < IDLE_LEVEL {
                self.env = 0.0;
                return 0.0;
            }
            let (t, dt) = (self.phase, self.step);
            let raw = match self.params.wave {
                Wave::Sine => f32::sin(core::f32::consts::TAU * t),
                // shortcut: Dreieck ohne PolyBLAMP, bei Aliasing im Spektrum (5b) nachrüsten.
                Wave::Triangle => {
                    // Um eine Viertelperiode verschoben, damit er wie der Sinus bei 0 beginnt.
                    let u = if t + 0.75 >= 1.0 { t - 0.25 } else { t + 0.75 };
                    4.0 * (u - 0.5).abs() - 1.0
                }
                // shortcut: Zweipunkt-PolyBLEP, die Aliasspitze direkt unter Nyquist liegt nur 8 bis 24 dB unter der
                // naiven Säge; bei Bedarf (5b zeigt es im Spektrum) Vierpunkt-PolyBLEP oder Oversampling.
                Wave::Saw => 2.0 * t - 1.0 - poly_blep(t, dt),
                Wave::Pulse => {
                    let half = if t + 0.5 >= 1.0 { t - 0.5 } else { t + 0.5 };
                    (if t < 0.5 { 1.0 } else { -1.0 }) + poly_blep(t, dt) - poly_blep(half, dt)
                }
            };
            self.phase += dt;
            if self.phase >= 1.0 {
                self.phase -= 1.0;
            }
            raw * self.env * self.params.level * self.velocity
        }
    }

    /// Zweipunkt-PolyBLEP: Korrektur der Sprungstelle bei `t = 0` (Phase in 0..1, Schritt `dt`).
    #[inline]
    fn poly_blep(t: f32, dt: f32) -> f32 {
        if dt <= 0.0 {
            return 0.0;
        }
        if t < dt {
            let x = t / dt;
            x + x - x * x - 1.0
        } else if t > 1.0 - dt {
            let x = (t - 1.0) / dt;
            x * x + x + x + 1.0
        } else {
            0.0
        }
    }
}
pub mod params {
    //! Parameter der Stimme mit festen Bereichen. Ungültige Werte (NaN, Inf, außerhalb) werden
    //! bereinigt, bevor sie den Klang erreichen. docs/design.md, Abschnitt 6.

    use super::patch::{Modules, Patch};

    pub const DECAY_MIN_S: f32 = 0.05;
    pub const DECAY_MAX_S: f32 = 10.0;
    pub const RELEASE_MIN_S: f32 = 0.01;
    pub const RELEASE_MAX_S: f32 = 5.0;
    pub const TUNE_MAX_SEMITONES: f32 = 24.0;
    pub const OSC_TUNE_MAX_SEMITONES: f32 = 24.0;
    pub const NOISE_DECAY_MIN_MS: f32 = 0.1;
    pub const NOISE_DECAY_MAX_MS: f32 = 2_000.0;

    pub const GRAIN_SIZE_MIN_MS: f32 = 5.0;
    pub const GRAIN_SIZE_MAX_MS: f32 = 500.0;
    pub const GRAIN_DENSITY_MIN: f32 = 1.0;
    pub const GRAIN_DENSITY_MAX: f32 = 100.0;
    pub const GRAIN_RATE_MAX_SEMITONES: f32 = 24.0;

    /// Rückblick des Gedächtnisses in Sekunden. Der Ring ist `memory::MEMORY_SECONDS` lang; 0 heißt kleinster erlaubter Abstand.
    pub const MEMORY_TIME_MIN_S: f32 = 0.0;
    pub const MEMORY_TIME_MAX_S: f32 = 2.0;

    /// Kleinste unterstützte Samplerate. Darunter (und bei NaN/∞) gilt `DEFAULT_SAMPLE_RATE`.
    pub const MIN_SAMPLE_RATE: f32 = 1_000.0;
    pub const DEFAULT_SAMPLE_RATE: f32 = 48_000.0;

    /// Die Samplerate kommt vom Host. Ein ungültiger Wert darf im Audiothread nicht zu einem Panic
    /// (`f32::clamp` mit min > max oder NaN) oder zu NaN-Zuständen führen.
    pub fn sanitize_sample_rate(sample_rate: f32) -> f32 {
        if sample_rate.is_finite() && sample_rate >= MIN_SAMPLE_RATE {
            sample_rate
        } else {
            DEFAULT_SAMPLE_RATE
        }
    }

    fn clamp_or(value: f32, lo: f32, hi: f32, default: f32) -> f32 {
        if value.is_finite() {
            value.clamp(lo, hi)
        } else {
            default
        }
    }

    /// Anregung: ein Impuls und/oder Rauschen mit abklingender Hüllkurve.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct ExciteParams {
        /// 0..=1: Pegel des Einzelimpulses beim Anschlag.
        pub impulse: f32,
        /// 0..=1: Pegel des Rauschens.
        pub noise: f32,
        /// Zeitkonstante, mit der die Rauschhülle auf `noise_sustain` fällt.
        pub noise_decay_ms: f32,
        /// 0..=1: Pegel, auf dem das Rauschen bei gehaltener Note bleibt (0 = Rauschstoß).
        pub noise_sustain: f32,
    }

    impl Default for ExciteParams {
        fn default() -> Self {
            Self {
                impulse: 1.0,
                noise: 0.0,
                noise_decay_ms: 5.0,
                noise_sustain: 0.0,
            }
        }
    }

    impl ExciteParams {
        pub fn sanitized(&self) -> Self {
            let d = Self::default();
            Self {
                impulse: clamp_or(self.impulse, 0.0, 1.0, d.impulse),
                noise: clamp_or(self.noise, 0.0, 1.0, d.noise),
                noise_decay_ms: clamp_or(
                    self.noise_decay_ms,
                    NOISE_DECAY_MIN_MS,
                    NOISE_DECAY_MAX_MS,
                    d.noise_decay_ms,
                ),
                noise_sustain: clamp_or(self.noise_sustain, 0.0, 1.0, d.noise_sustain),
            }
        }
    }

    /// Granulare Anregung aus einem Sample (docs/design.md, Abschnitt 15.4).
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct GrainParams {
        /// 0..=1, Standard 0 (aus): ohne Grains bleibt der Klang wie in Etappe 2.
        pub level: f32,
        /// 0..=1: Startposition im Sample.
        pub position: f32,
        pub size_ms: f32,
        /// Grains pro Sekunde.
        pub density: f32,
        /// 0..=1: Streuung von Abstand und Startposition.
        pub jitter: f32,
        /// Freie Abspielrate in Halbtönen.
        pub rate_semitones: f32,
        /// 0..=1: Anteil, mit dem die Rate der MIDI-Note relativ zu `root_note` folgt.
        pub key_follow: f32,
        pub root_note: u8,
    }

    impl GrainParams {
        pub const DEFAULT: Self = Self {
            level: 0.0,
            position: 0.0,
            size_ms: 60.0,
            density: 20.0,
            jitter: 0.2,
            rate_semitones: 0.0,
            key_follow: 0.0,
            root_note: 60,
        };

        pub fn sanitized(&self) -> Self {
            let d = Self::DEFAULT;
            Self {
                level: clamp_or(self.level, 0.0, 1.0, d.level),
                position: clamp_or(self.position, 0.0, 1.0, d.position),
                size_ms: clamp_or(
                    self.size_ms,
                    GRAIN_SIZE_MIN_MS,
                    GRAIN_SIZE_MAX_MS,
                    d.size_ms,
                ),
                density: clamp_or(
                    self.density,
                    GRAIN_DENSITY_MIN,
                    GRAIN_DENSITY_MAX,
                    d.density,
                ),
                jitter: clamp_or(self.jitter, 0.0, 1.0, d.jitter),
                rate_semitones: clamp_or(
                    self.rate_semitones,
                    -GRAIN_RATE_MAX_SEMITONES,
                    GRAIN_RATE_MAX_SEMITONES,
                    d.rate_semitones,
                ),
                key_follow: clamp_or(self.key_follow, 0.0, 1.0, d.key_follow),
                root_note: self.root_note.min(127),
            }
        }
    }

    impl Default for GrainParams {
        fn default() -> Self {
            Self::DEFAULT
        }
    }

    /// Klanggedächtnis (docs/design.md, Abschnitt 17.1).
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct MemoryParams {
        /// 0..=1, Standard 0 (aus): Stärke der Rückführung. Geschrieben wird auch bei 0.
        pub amount: f32,
        /// 0..=1: Anteil, mit dem die Gedächtnis-Grains auf die gespielte Note umgestimmt werden.
        pub order: f32,
        /// Hält den Schreibzeiger an: es wird nichts mehr aufgenommen oder überschrieben.
        pub freeze: bool,
        /// Rückblick in Sekunden: wie weit hinter dem Schreibzeiger die Gedächtnis-Grains lesen (`Jitter` streut ihn
        /// in Prozent). Eigener Regler, nicht die Grain-Position (docs/design.md, 22.1).
        pub time_s: f32,
    }

    impl MemoryParams {
        pub const DEFAULT: Self = Self {
            amount: 0.0,
            order: 0.5,
            freeze: false,
            time_s: 0.1,
        };

        pub fn sanitized(&self) -> Self {
            let d = Self::DEFAULT;
            Self {
                amount: clamp_or(self.amount, 0.0, 1.0, d.amount),
                order: clamp_or(self.order, 0.0, 1.0, d.order),
                freeze: self.freeze,
                time_s: clamp_or(self.time_s, MEMORY_TIME_MIN_S, MEMORY_TIME_MAX_S, d.time_s),
            }
        }
    }

    impl Default for MemoryParams {
        fn default() -> Self {
            Self::DEFAULT
        }
    }

    /// Wellenform des Oszillators (docs/design.md, Abschnitt 18.3).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Wave {
        Sine,
        Triangle,
        Saw,
        Pulse,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct OscParams {
        pub wave: Wave,
        /// 0..=1.
        pub level: f32,
        /// Versatz zur Note in Halbtönen, zusätzlich zu `VoiceParams::tune_semitones`.
        pub tune_semitones: f32,
    }

    impl OscParams {
        pub const DEFAULT: Self = Self {
            wave: Wave::Saw,
            level: 0.5,
            tune_semitones: 0.0,
        };

        pub fn sanitized(&self) -> Self {
            let d = Self::DEFAULT;
            Self {
                wave: self.wave,
                level: clamp_or(self.level, 0.0, 1.0, d.level),
                tune_semitones: clamp_or(
                    self.tune_semitones,
                    -OSC_TUNE_MAX_SEMITONES,
                    OSC_TUNE_MAX_SEMITONES,
                    d.tune_semitones,
                ),
            }
        }
    }

    impl Default for OscParams {
        fn default() -> Self {
            Self::DEFAULT
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct VoiceParams {
        pub material: f32,
        pub brightness: f32,
        pub decay_s: f32,
        /// Abklingzeit nach Note-off (wirkt nur, wenn kürzer als `decay_s`).
        pub release_s: f32,
        pub tune_semitones: f32,
        /// Linearer Ausgangspegel 0..=1.
        pub level: f32,
        pub excite: ExciteParams,
        pub grains: GrainParams,
        pub memory: MemoryParams,
        pub osc: OscParams,
        pub modules: Modules,
        pub patch: Patch,
    }

    impl Default for VoiceParams {
        fn default() -> Self {
            Self {
                material: 0.3,
                brightness: 0.6,
                decay_s: 1.5,
                release_s: 0.3,
                tune_semitones: 0.0,
                level: 0.5,
                excite: ExciteParams::default(),
                grains: GrainParams::DEFAULT,
                memory: MemoryParams::DEFAULT,
                osc: OscParams::DEFAULT,
                modules: Modules::DEFAULT,
                patch: Patch::DEFAULT,
            }
        }
    }

    impl VoiceParams {
        pub fn sanitized(&self) -> Self {
            let d = Self::default();
            Self {
                material: clamp_or(self.material, 0.0, 1.0, d.material),
                brightness: clamp_or(self.brightness, 0.0, 1.0, d.brightness),
                decay_s: clamp_or(self.decay_s, DECAY_MIN_S, DECAY_MAX_S, d.decay_s),
                release_s: clamp_or(self.release_s, RELEASE_MIN_S, RELEASE_MAX_S, d.release_s),
                tune_semitones: clamp_or(
                    self.tune_semitones,
                    -TUNE_MAX_SEMITONES,
                    TUNE_MAX_SEMITONES,
                    d.tune_semitones,
                ),
                level: clamp_or(self.level, 0.0, 1.0, d.level),
                excite: self.excite.sanitized(),
                grains: self.grains.sanitized(),
                memory: self.memory.sanitized(),
                osc: self.osc.sanitized(),
                modules: self.modules,
                patch: Patch::from_bits(self.patch.bits()),
            }
        }
    }
}
pub mod patch {
    //! Routing-Matrix und Modul-Schalter (docs/design.md, Abschnitt 18.3).

    /// Quellen (Ausgänge). Die Reihenfolge ist die Auswertungsreihenfolge und das Bitlayout.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Src {
        Exc = 0,
        Osc = 1,
        Grn = 2,
        Mem = 3,
        Res = 4,
    }

    impl Src {
        pub const ALL: [Src; 5] = [Src::Exc, Src::Osc, Src::Grn, Src::Mem, Src::Res];
    }

    /// Messpunkte des Oszilloskops: die fünf Quellen und der Ausgang der Stimme (docs/design.md, Abschnitt 23.2).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Probe {
        Exc = 0,
        Osc = 1,
        Grn = 2,
        Mem = 3,
        Res = 4,
        Out = 5,
    }

    impl Probe {
        pub const ALL: [Probe; 6] = [
            Probe::Exc,
            Probe::Osc,
            Probe::Grn,
            Probe::Mem,
            Probe::Res,
            Probe::Out,
        ];

        pub const fn index(self) -> u32 {
            self as u32
        }

        /// Unbekannte Werte (aus einem fremden oder beschädigten Zustand) ergeben den Ausgang.
        pub const fn from_index(index: u32) -> Self {
            match index {
                0 => Probe::Exc,
                1 => Probe::Osc,
                2 => Probe::Grn,
                3 => Probe::Mem,
                4 => Probe::Res,
                _ => Probe::Out,
            }
        }
    }

    /// Ziele (Eingänge).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Dst {
        Res = 0,
        Mem = 1,
        Out = 2,
    }

    impl Dst {
        pub const ALL: [Dst; 3] = [Dst::Res, Dst::Mem, Dst::Out];
    }

    /// Fünf Quellenbits je Ziel; ein Byte pro Ziel lässt Platz für acht Quellen und vier Ziele.
    const SRC_BITS: u32 = 0b1_1111;
    const VALID: u32 = SRC_BITS | SRC_BITS << 8 | SRC_BITS << 16;

    /// Die Matrix: eine Zelle ist ein Ein/Aus-Schalter von einer Quelle zu einem Ziel.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Patch(u32);

    impl Patch {
        /// EXC, GRN, MEM → RES; RES → MEM; RES → OUT: der Signalweg bis Etappe 4.
        pub const DEFAULT: Self = Self(0x0010_100D);
        pub const EMPTY: Self = Self(0);

        /// Unbekannte Bits (aus einem fremden oder beschädigten Zustand) werden verworfen.
        pub const fn from_bits(bits: u32) -> Self {
            Self(bits & VALID)
        }

        pub const fn bits(self) -> u32 {
            self.0
        }

        const fn bit(src: Src, dst: Dst) -> u32 {
            1 << (dst as u32 * 8 + src as u32)
        }

        pub const fn has(self, src: Src, dst: Dst) -> bool {
            self.0 & Self::bit(src, dst) != 0
        }

        pub const fn with(self, src: Src, dst: Dst, on: bool) -> Self {
            let b = Self::bit(src, dst);
            Self(if on { self.0 | b } else { self.0 & !b })
        }

        pub const fn toggled(self, src: Src, dst: Dst) -> Self {
            Self(self.0 ^ Self::bit(src, dst))
        }

        /// Geht von `src` mindestens eine Zelle zu irgendeinem Ziel? Ein Modul ohne Ausgang kann nichts hörbar ändern.
        pub const fn has_output(self, src: Src) -> bool {
            let mut i = 0;
            while i < Dst::ALL.len() {
                if self.has(src, Dst::ALL[i]) {
                    return true;
                }
                i += 1;
            }
            false
        }
    }

    impl Default for Patch {
        fn default() -> Self {
            Self::DEFAULT
        }
    }

    /// Modul-Schalter. Aus heißt: Ausgang stumm, das Modul rechnet nicht (docs/design.md, 18.3).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Modules {
        pub exc: bool,
        pub osc: bool,
        pub grn: bool,
        pub mem: bool,
        pub res: bool,
    }

    impl Modules {
        /// Der Oszillator ist aus, damit alte Projekte klanggleich bleiben.
        pub const DEFAULT: Self = Self {
            exc: true,
            osc: false,
            grn: true,
            mem: true,
            res: true,
        };

        pub const fn as_array(&self) -> [bool; 5] {
            [self.exc, self.osc, self.grn, self.mem, self.res]
        }

        pub const fn get(&self, src: Src) -> bool {
            self.as_array()[src as usize]
        }
    }

    impl Default for Modules {
        fn default() -> Self {
            Self::DEFAULT
        }
    }
}
pub mod resonator {
    //! Modalbank: Summe von Zweipol-Bandpässen (TPT-Zustandsvariablenfilter).
    //! docs/design.md, Abschnitt 4.2.

    use super::modes::ratio_for_material;
    use super::params::sanitize_sample_rate;
    use core::f32::consts::PI;

    /// Obergrenze der Moden pro Resonator (feste Speichergrenze, keine Allokation).
    pub const MAX_MODES: usize = 32;

    /// Moden oberhalb dieses Anteils der Samplerate werden abgeschaltet.
    pub const MAX_FREQ_RATIO: f32 = 0.45;

    /// ln(1000): Faktor für 60 dB Abklingen.
    const LN_1000: f32 = 6.907_755;

    /// Ein Resonanzmode. Ein Einheitsimpuls (ein Sample mit Wert 1) regt eine Schwingung mit der
    /// Spitzenamplitude `weight` an, die in `t60` Sekunden um 60 dB abklingt.
    ///
    /// Die Impulsantwort des TPT-Filters beginnt mit `weight / 2` und erreicht beim zweiten Sample
    /// bereits `weight`; deshalb die Verstärkung `weight / (2 * a2)`.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Mode {
        a1: f32,
        a2: f32,
        a3: f32,
        gain: f32,
        ic1: f32,
        ic2: f32,
    }

    impl Mode {
        /// Berechnet die Koeffizienten. Der Filterzustand bleibt erhalten, damit Änderungen
        /// während des Klingens keine Sprünge erzeugen.
        ///
        /// Voraussetzung: `0 < freq_hz < sample_rate / 2`, `t60 > 0`. Die Funktion klemmt zur Sicherheit.
        pub fn configure(&mut self, sample_rate: f32, freq_hz: f32, t60: f32, weight: f32) {
            let sample_rate = sanitize_sample_rate(sample_rate);
            let f = freq_hz.clamp(1.0, sample_rate * 0.499);
            let t60 = t60.max(1e-4);
            let g = f32::tan(PI * f / sample_rate);
            // Polradius des TPT-Filters: r^2 = (1 + g^2 - g*k) / (1 + g^2 + g*k). Soll r^(t60*fs) = 1e-3
            // gelten, folgt k = (1 + g^2) / g * tanh(ln(1000) / (t60 * fs)). Für kleine g entspricht das
            // ln(1000) / (pi * f * t60); nahe Nyquist wäre diese einfachere Formel um ein Vielfaches
            // zu lang (bei 0,44*fs etwa 8-mal). Die Klemme k <= 2 hält den Filter stabil (k < (1+g^2)/g).
            let k = ((1.0 + g * g) / g * f32::tanh(LN_1000 / (t60 * sample_rate))).clamp(1e-6, 2.0);
            let a1 = 1.0 / (1.0 + g * (g + k));
            let a2 = g * a1;
            // Der Zustand `ic1` ist geschwindigkeitsartig und wächst mit g. Beim Umstimmen mitskalieren,
            // sonst ändert sich die Ausgangsamplitude ungefähr mit 1/f (zwei Oktaven tiefer: 4x lauter).
            // Die Ausgabe bleibt dabei stetig (bis auf den kleinen Unterschied von a1).
            if self.a2 > 0.0 {
                self.ic1 *= a2 / self.a2;
            }
            self.a1 = a1;
            self.a2 = a2;
            self.a3 = g * a2;
            self.gain = weight / (2.0 * a2);
        }

        #[inline]
        pub fn process(&mut self, x: f32) -> f32 {
            let v3 = x - self.ic2;
            let v1 = self.a1 * self.ic1 + self.a2 * v3;
            let v2 = self.ic2 + self.a2 * self.ic1 + self.a3 * v3;
            self.ic1 = 2.0 * v1 - self.ic1;
            self.ic2 = 2.0 * v2 - self.ic2;
            self.gain * v1
        }

        pub fn reset(&mut self) {
            self.ic1 = 0.0;
            self.ic2 = 0.0;
        }

        /// Setzt sehr kleine Zustände auf 0, damit keine Denormalzahlen entstehen.
        pub fn flush_denormals(&mut self) {
            if self.ic1.abs() < 1e-18 {
                self.ic1 = 0.0;
            }
            if self.ic2.abs() < 1e-18 {
                self.ic2 = 0.0;
            }
        }
    }

    /// Parameter der Modalbank.
    #[derive(Clone, Copy, Debug)]
    pub struct ResonatorShape {
        pub f0_hz: f32,
        /// 0..=1: harmonisch → Rohr → Stab → Platte.
        pub material: f32,
        /// 0..=1: dunkel (hohe Moden leise und kurz) → hell.
        pub brightness: f32,
        /// Abklingzeit (60 dB) der Grundmode in Sekunden.
        pub decay_s: f32,
    }

    #[derive(Clone, Debug)]
    pub struct Resonator {
        sample_rate: f32,
        modes: [Mode; MAX_MODES],
        active: usize,
        /// Größte Resonanzstärke `Gewicht · T60` aller Moden in Sekunden (siehe `peak_resonance`).
        peak_resonance: f32,
    }

    impl Resonator {
        pub fn new(sample_rate: f32) -> Self {
            Self {
                sample_rate: sanitize_sample_rate(sample_rate),
                modes: [Mode::default(); MAX_MODES],
                active: 0,
                peak_resonance: 0.0,
            }
        }

        pub fn active_modes(&self) -> usize {
            self.active
        }

        /// Größte Resonanzstärke `Gewicht · T60` aller Moden in Sekunden. Die Verstärkung eines Modus bei seiner
        /// Mittenfrequenz ist etwa `Gewicht · T60 · fs / (2 · ln 1000)`; daraus folgt, wie stark eine Rückführung
        /// sein darf, bevor sie selbst schwingt (docs/design.md, 18.3).
        pub fn peak_resonance(&self) -> f32 {
            self.peak_resonance
        }

        /// Berechnet alle Moden neu. Zustände bleiben erhalten.
        pub fn configure(&mut self, shape: &ResonatorShape) {
            // Nicht endliche Eingaben würden die Filterzustände vergiften: lieber Stille.
            let finite = shape.f0_hz.is_finite()
                && shape.material.is_finite()
                && shape.brightness.is_finite()
                && shape.decay_s.is_finite();
            if !finite {
                self.reset();
                self.active = 0;
                self.peak_resonance = 0.0;
                return;
            }
            let f0 = shape.f0_hz.clamp(1.0, self.sample_rate * MAX_FREQ_RATIO);
            let brightness = shape.brightness.clamp(0.0, 1.0);
            let weight_slope = 1.6 - 1.3 * brightness;
            let damp_exp = 1.5 - 1.4 * brightness;
            let limit = self.sample_rate * MAX_FREQ_RATIO;

            let mut count = 0;
            let mut weight_sum = 0.0;
            let mut ratios = [0.0f32; MAX_MODES];
            for (i, slot) in ratios.iter_mut().enumerate() {
                let r = ratio_for_material(shape.material, i);
                if f0 * r >= limit {
                    break;
                }
                *slot = r;
                weight_sum += f32::powf(r, -weight_slope);
                count = i + 1;
            }
            let mut peak_resonance = 0.0f32;
            for i in 0..count {
                let r = ratios[i];
                let weight = f32::powf(r, -weight_slope) / weight_sum;
                let t60 = (shape.decay_s * f32::powf(r, -damp_exp)).max(0.002);
                self.modes[i].configure(self.sample_rate, f0 * r, t60, weight);
                peak_resonance = peak_resonance.max(weight * t60);
            }
            self.peak_resonance = peak_resonance;
            // Abgeschaltete Moden stumm und ohne Restzustand lassen.
            for mode in &mut self.modes[count..self.active.max(count)] {
                mode.reset();
            }
            self.active = count;
        }

        #[inline]
        pub fn process(&mut self, x: f32) -> f32 {
            let mut sum = 0.0;
            for mode in &mut self.modes[..self.active] {
                sum += mode.process(x);
            }
            sum
        }

        pub fn reset(&mut self) {
            for mode in &mut self.modes {
                mode.reset();
            }
        }

        pub fn flush_denormals(&mut self) {
            for mode in &mut self.modes[..self.active] {
                mode.flush_denormals();
            }
        }
    }
}
pub mod rng {
    //! Deterministischer Zufall (PCG32, XSH-RR). Gleicher Seed und Stream ergeben dieselbe Folge.

    #[derive(Clone, Debug)]
    pub struct Pcg32 {
        state: u64,
        inc: u64,
    }

    impl Pcg32 {
        /// Entspricht `pcg32_srandom(seed, stream)` der Referenzimplementierung.
        pub fn new(seed: u64, stream: u64) -> Self {
            let mut rng = Pcg32 {
                state: 0,
                inc: (stream << 1) | 1,
            };
            rng.next_u32();
            rng.state = rng.state.wrapping_add(seed);
            rng.next_u32();
            rng
        }

        pub fn next_u32(&mut self) -> u32 {
            let old = self.state;
            self.state = old
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(self.inc);
            let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
            let rot = (old >> 59) as u32;
            xorshifted.rotate_right(rot)
        }

        /// Gleichverteilt in [-1, 1).
        pub fn next_bipolar(&mut self) -> f32 {
            let v = (self.next_u32() >> 8) as f32 * (1.0 / 8_388_608.0);
            v - 1.0
        }
    }
}
pub mod smooth {
    //! Einpol-Glättung für Parameter (docs/design.md, Abschnitt 5).

    #[derive(Clone, Copy, Debug)]
    pub struct Smoother {
        value: f32,
        target: f32,
        coeff: f32,
    }

    impl Smoother {
        /// Ohne `set_time` springt der Wert sofort (Koeffizient 1).
        pub fn new(value: f32) -> Self {
            Self {
                value,
                target: value,
                coeff: 1.0,
            }
        }

        pub fn set_time(&mut self, sample_rate: f32, seconds: f32) {
            self.coeff = if !(seconds > 0.0) || !(sample_rate > 0.0) || !sample_rate.is_finite() {
                1.0
            } else {
                1.0 - f32::exp(-1.0 / (sample_rate * seconds))
            };
        }

        pub fn set_target(&mut self, target: f32) {
            self.target = target;
        }

        /// Setzt Wert und Ziel, ohne zu gleiten.
        pub fn jump(&mut self, value: f32) {
            self.value = value;
            self.target = value;
        }

        pub fn value(&self) -> f32 {
            self.value
        }

        pub fn next(&mut self) -> f32 {
            let stepped = self.value + (self.target - self.value) * self.coeff;
            // Bleibt der Schritt unter der f32-Auflösung stehen, rastet der Wert aufs Ziel ein.
            self.value = if stepped == self.value {
                self.target
            } else {
                stepped
            };
            self.value
        }
    }
}
pub mod voice {
    //! Monophone Stimme: Quellen → Patch-Matrix → Resonator, Gedächtnis und Ausgang, mit Parameterglättung
    //! und Note-Zustand. docs/design.md, Abschnitte 5, 7 und 18.3 (Matrix und Oszillator, Etappe 5a).

    use super::exciter::Exciter;
    use super::grain::{GrainPool, SampleView};
    use super::limiter::soft_limit;
    use super::memory::{Leveler, MEMORY_GAIN, MemoryBuffer, MemoryGrains};
    use super::oscillator::Oscillator;
    use super::params::VoiceParams;
    use super::params::sanitize_sample_rate;
    use super::patch::{Dst, Patch, Probe, Src};
    use super::resonator::{Resonator, ResonatorShape};
    use super::smooth::Smoother;

    /// Die Modalbank wird alle `CONTROL_PERIOD` Samples neu berechnet (Control-Rate).
    pub const CONTROL_PERIOD: u32 = 32;

    /// Unter dieser Amplitude gilt der Ausgang als still.
    const SILENCE_THRESHOLD: f32 = 1e-6;
    /// So lange (in Sekunden) muss der Ausgang still sein, bevor die Stimme abgeschaltet wird.
    const SILENCE_HOLD_S: f32 = 0.1;

    /// Zeitkonstante, mit der ein Modul beim Ein- oder Ausschalten ein- oder ausblendet.
    const MODULE_FADE_S: f32 = 0.001;
    /// Unter diesem Fade-Wert gilt ein ausgeschaltetes Modul als verstummt; es rechnet nicht mehr.
    const FADE_FLOOR: f32 = 1e-4;
    /// Eigenrückführung des Resonators (docs/design.md, 18.3). Ein Modus verstärkt bei seiner Mittenfrequenz um etwa
    /// `Gewicht · T60 · fs / (2 · ln 1000)`, bei Sekunden Abklingzeit also um Tausende. Eine feste Rückführungs-
    /// verstärkung schwingt deshalb sofort in die Sättigung und endet nie (gemessen). Die Verstärkung ist darum auf die
    /// größte Resonanzstärke des Resonators normiert (`Resonator::peak_resonance`): `RES_FEEDBACK_AMOUNT` ist der
    /// Bruchteil der Verstärkung, bei der die Rückführung selbst schwingt (1,0). Dieselbe Normierung gilt für die
    /// Einspeisung des Oszillators in den Resonator. Darunter verlängert sie die
    /// Ausklingzeit etwa um den Faktor `1 / (1 - amount)`.
    const RES_FEEDBACK_AMOUNT: f32 = 0.5;
    /// Deckel der Rückführung (weiche Begrenzung), bleibt als Sicherung bei sehr lautem Eingang.
    const RES_FEEDBACK_CEILING: f32 = 0.6;
    const LN_1000: f32 = 6.907_755;

    const EXC: usize = Src::Exc as usize;
    const OSC: usize = Src::Osc as usize;
    const GRN: usize = Src::Grn as usize;
    const MEM: usize = Src::Mem as usize;
    const RES: usize = Src::Res as usize;

    fn mix(acc: &mut Option<f32>, v: f32) {
        *acc = Some(match *acc {
            Some(a) => a + v,
            None => v,
        });
    }

    /// Summe der Quellen, die zu `dst` verbunden sind, in Quellenreihenfolge und ab dem ersten Beitrag
    /// (nicht ab 0,0): So bleibt der Standardpatch bitgleich zu den früheren Etappen.
    fn route(patch: Patch, dst: Dst, src: &[Option<f32>; 5]) -> Option<f32> {
        let mut acc = None;
        for s in Src::ALL {
            if patch.has(s, dst) {
                if let Some(v) = src[s as usize] {
                    mix(&mut acc, v);
                }
            }
        }
        acc
    }

    #[derive(Clone, Debug)]
    pub struct MonoVoice {
        pub input: f32,
        sample_rate: f32,
        exciter: Exciter,
        grains: GrainPool,
        memory: MemoryBuffer,
        memory_grains: MemoryGrains,
        leveler: Leveler,
        resonator: Resonator,
        params: VoiceParams,
        note: u8,
        velocity: f32,
        noise_scale: f32,
        gate: bool,
        active: bool,
        quiet_samples: u32,
        control_counter: u32,
        osc: Oscillator,
        patch: Patch,
        /// Modul-Schalter in der Reihenfolge von `Src::ALL`.
        on: [bool; 5],
        /// Ein- und Ausblenden je Modul.
        fades: [Smoother; 5],
        /// Eigenrückführung des Resonators vom vorigen Sample, schon begrenzt und verstärkt.
        res_feedback: f32,
        /// Rückführungsverstärkung, mit der Abklingzeit nachgeführt (Control-Rate).
        res_fb_gain: f32,
        /// Verstärkung für den Anteil des Oszillators, der in den Resonator geht (Einheitsverstärkung bei Resonanz).
        res_in_gain: f32,
        res_running: bool,
        tune: Smoother,
        material: Smoother,
        brightness: Smoother,
        decay: Smoother,
        level: Smoother,
    }

    impl MonoVoice {
        pub fn new(sample_rate: f32, seed: u64) -> Self {
            let sample_rate = sanitize_sample_rate(sample_rate);
            let params = VoiceParams::default();
            let mut voice = Self {
                input: 0.,
                sample_rate,
                exciter: Exciter::new(sample_rate, seed),
                grains: GrainPool::new(sample_rate, seed),
                memory: MemoryBuffer::new(sample_rate),
                memory_grains: MemoryGrains::new(sample_rate, seed),
                leveler: Leveler::new(sample_rate),
                resonator: Resonator::new(sample_rate),
                params,
                note: 60,
                velocity: 0.0,
                noise_scale: 1.0,
                gate: false,
                active: false,
                quiet_samples: 0,
                control_counter: 0,
                osc: Oscillator::new(sample_rate),
                patch: Patch::DEFAULT,
                on: params.modules.as_array(),
                fades: [Smoother::new(1.0); 5],
                res_feedback: 0.0,
                res_fb_gain: 0.0,
                res_in_gain: 0.0,
                res_running: false,
                tune: Smoother::new(0.0),
                material: Smoother::new(0.0),
                brightness: Smoother::new(0.0),
                decay: Smoother::new(0.0),
                level: Smoother::new(0.0),
            };
            for s in [
                &mut voice.tune,
                &mut voice.material,
                &mut voice.brightness,
                &mut voice.level,
            ] {
                s.set_time(sample_rate, 0.020);
            }
            voice.decay.set_time(sample_rate, 0.010);
            for fade in &mut voice.fades {
                fade.set_time(sample_rate, MODULE_FADE_S);
            }
            voice.set_params(&params);
            voice.snap_smoothers();
            voice
        }

        fn snap_smoothers(&mut self) {
            self.tune.jump(self.params.tune_semitones);
            self.material.jump(self.params.material);
            self.brightness.jump(self.params.brightness);
            self.level.jump(self.params.level);
            self.decay.jump(self.decay_target());
            for (fade, on) in self.fades.iter_mut().zip(self.on) {
                fade.jump(if on { 1.0 } else { 0.0 });
            }
        }

        fn decay_target(&self) -> f32 {
            if self.gate {
                self.params.decay_s
            } else {
                self.params.decay_s.min(self.params.release_s)
            }
        }

        pub fn set_params(&mut self, params: &VoiceParams) {
            self.params = params.sanitized();
            self.tune.set_target(self.params.tune_semitones);
            self.material.set_target(self.params.material);
            self.brightness.set_target(self.params.brightness);
            self.level.set_target(self.params.level);
            self.decay.set_target(self.decay_target());
            self.exciter.set_params(&self.params.excite);
            // 27,6 = 4 * ln(1000); Herleitung in `Exciter::set_noise_scale`.
            let noise_scale = f32::sqrt(27.631_021 / (self.sample_rate * self.params.decay_s));
            self.exciter.set_noise_scale(noise_scale);
            self.noise_scale = noise_scale;
            self.grains.set_params(&self.params.grains);
            if self.params.grains.level <= 0.0 {
                // Bei Level 0 läuft der Pool nicht mehr weiter (siehe `render`); laufende Grains blieben
                // sonst für immer aktiv und die Stimme würde nie still. Sie sind ohnehin unhörbar.
                self.grains.clear();
            }
            self.memory_grains
                .set_params(&self.params.grains, &self.params.memory);
            if self.params.memory.amount <= 0.0 {
                // Wie bei den Sample-Grains: ohne Rückführung läuft der Pool nicht weiter (siehe `render`).
                self.memory_grains.clear();
            }
            self.osc.set_params(&self.params.osc);
            self.osc.set_release(self.params.release_s);
            self.patch = self.params.patch;
            self.on = self.params.modules.as_array();
            for (fade, on) in self.fades.iter_mut().zip(self.on) {
                fade.set_target(if on { 1.0 } else { 0.0 });
            }
        }

        pub fn note_on(&mut self, note: u8, velocity: f32) {
            // Nicht endliche Anschlagstärke ist ein Fehler des Aufrufers; mittlere Stärke ist harmlos.
            let velocity = if velocity.is_finite() { velocity } else { 0.5 };
            self.note = note.min(127);
            self.gate = true;
            if !self.active {
                // Aus der Stille beginnt die Note mit den aktuellen Parametern. In Stille laufen die
                // Glätter nicht; ohne Snap glitte die erste Note von veralteten Werten (bis ca. 100 ms).
                self.snap_smoothers();
            }
            self.active = true;
            self.quiet_samples = 0;
            self.decay.set_target(self.decay_target());
            self.control_counter = 0; // Resonator sofort auf die neue Note stimmen
            if self.on[EXC] {
                self.exciter.trigger(velocity); // ein ausgeschalteter Anreger feuert später keinen verspäteten Impuls
            }
            self.osc.note_on(velocity);
            self.velocity = velocity.clamp(0.0, 1.0);
            self.grains.retrigger();
            self.memory_grains.retrigger();
        }

        /// Lässt die Stimme nur ausklingen, wenn `note` die aktuelle Note ist.
        pub fn note_off(&mut self, note: u8) {
            if self.gate && note.min(127) == self.note {
                self.gate = false;
                self.exciter.release();
                self.osc.note_off();
                self.decay.set_target(self.decay_target());
            }
        }

        /// Zustand wie bei einer neuen Stimme mit den aktuellen Parametern: stumm, Zufallsstrom am
        /// Anfang, Glätter auf den Zielwerten. Gleiche Ereignisse ergeben danach dieselbe Ausgabe.
        pub fn reset(&mut self) {
            self.all_sound_off();
            self.exciter.reseed();
            self.grains.reseed();
            self.memory.clear();
            self.memory_grains.clear();
            self.memory_grains.reseed();
            self.leveler.reset();
            self.snap_smoothers();
            self.control_counter = 0;
        }

        pub fn all_sound_off(&mut self) {
            self.gate = false;
            self.active = false;
            self.exciter.reset();
            self.grains.clear();
            self.memory_grains.clear();
            self.leveler.reset();
            self.resonator.reset();
            self.osc.reset();
            self.res_feedback = 0.0;
            self.res_running = false;
            self.quiet_samples = 0;
        }

        /// Leert nur das Gedächtnis (Ring, Noten, Schreibpfad); Resonator und Sample-Grains laufen weiter.
        /// Laufende Gedächtnis-Grains lesen danach Stille und enden von selbst.
        pub fn clear_memory(&mut self) {
            self.memory.clear();
        }

        /// Größe des Gedächtnisrings auf dem Heap in Bytes.
        pub fn memory_heap_bytes(&self) -> usize {
            self.memory.heap_bytes()
        }

        /// Anzahl der seit dem Anlegen oder dem letzten Leeren aufgenommenen Samples.
        pub fn memory_written(&self) -> u64 {
            self.memory.written()
        }

        pub fn is_silent(&self) -> bool {
            !self.active
        }

        pub fn active_modes(&self) -> usize {
            self.resonator.active_modes()
        }

        fn update_resonator(&mut self) {
            let semis = self.note as f32 - 69.0 + self.tune.value();
            let f0 = 440.0 * f32::exp2(semis / 12.0);
            self.resonator.configure(&ResonatorShape {
                f0_hz: f0,
                material: self.material.value(),
                brightness: self.brightness.value(),
                decay_s: self.decay.value(),
            });
            self.resonator.flush_denormals();
            let peak = self.resonator.peak_resonance().max(1e-4);
            // Die Verstärkung eines Modus bei Resonanz ist etwa `peak · fs / (2 ln 1000)`; die Kehrwert-Verstärkung `unit`
            // macht daraus Einheitsverstärkung.
            let unit = 2.0 * LN_1000 / (peak * self.sample_rate);
            self.res_fb_gain = RES_FEEDBACK_AMOUNT * unit;
            self.res_in_gain = unit;
        }

        fn update_oscillator(&mut self) {
            let semis =
                self.note as f32 - 69.0 + self.tune.value() + self.params.osc.tune_semitones;
            self.osc.set_frequency(440.0 * f32::exp2(semis / 12.0));
        }

        /// Schreibt Mono-Audio nach `out` (überschreibt). `sample` speist die Grains (siehe `GrainParams`).
        /// Auswertungsreihenfolge und Verzögerungen: docs/design.md, Abschnitt 18.3.
        pub fn render(&mut self, sample: &SampleView<'_>, out: &mut [f32]) {
            self.render_inner(sample, out, None);
        }

        /// Wie `render`, und `tap` bekommt zusätzlich den Messpunkt `probe` (docs/design.md, Abschnitt 23.2). Der Klang
        /// ändert sich dadurch nicht. `tap` ist mindestens so lang wie `out`.
        pub fn render_tapped(
            &mut self,
            sample: &SampleView<'_>,
            out: &mut [f32],
            probe: Probe,
            tap: &mut [f32],
        ) {
            assert!(
                tap.len() >= out.len(),
                "der Messpunktpuffer ist kürzer als der Block"
            );
            let n = out.len();
            self.render_inner(sample, out, Some((probe, &mut tap[..n])));
        }

        fn render_inner(
            &mut self,
            sample: &SampleView<'_>,
            out: &mut [f32],
            mut tap: Option<(Probe, &mut [f32])>,
        ) {
            if !self.active {
                out.fill(0.0);
                if let Some((_, t)) = tap {
                    t.fill(0.0);
                }
                return;
            }
            let hold = (self.sample_rate * SILENCE_HOLD_S) as u32;
            let mem_amount = self.params.memory.amount;
            let writing = !self.params.memory.freeze;
            let patch = self.patch;
            for i in 0..out.len() {
                let fade: [f32; 5] = core::array::from_fn(|k| self.fades[k].next());
                let live: [bool; 5] = core::array::from_fn(|k| self.on[k] || fade[k] > FADE_FLOOR);

                if self.control_counter == 0 {
                    if live[RES] {
                        self.update_resonator();
                    }
                    if live[OSC] {
                        self.update_oscillator();
                    }
                }
                self.control_counter = (self.control_counter + 1) % CONTROL_PERIOD;

                self.tune.next();
                self.material.next();
                self.brightness.next();
                self.decay.next();
                let level = self.level.next();

                // Quellen vor dem Resonator. `None`: das Modul liefert nichts (aus oder ohne Pegel).
                let mut src: [Option<f32>; 5] = [None; 5];
                if live[EXC] {
                    src[EXC] = Some((self.exciter.next() + self.input) * fade[EXC]);
                }
                if live[OSC] {
                    src[OSC] = Some(self.osc.next() * fade[OSC]);
                }
                if live[GRN] && self.params.grains.level > 0.0 {
                    // Skalierung wie beim Rauschen (Abschnitt 4.2), zusätzlich mit der Anschlagstärke.
                    src[GRN] = Some(
                        self.grains.next(sample, self.note, self.gate)
                            * self.noise_scale
                            * self.velocity
                            * fade[GRN],
                    );
                }
                // `src[MEM]` ist auf den Eingang des Resonators und die Rückführung skaliert (wie Rauschen, 17.4); der
                // Ausgang bekommt `mem_out`, den Ringpegel (docs/design.md, 22.2). Sonst läge Memory → Ausgang um etwa 50 dB
                // unter dem Resonator.
                let mut mem_out = None;
                if live[MEM] && mem_amount > 0.0 {
                    // Lesen vor Schreiben: mindestens ein Sample Verzögerung in der Rückführung (17.2).
                    let replay =
                        self.memory_grains
                            .next(&self.memory, self.note, self.gate, writing);
                    src[MEM] = Some(
                        replay
                            * mem_amount
                            * MEMORY_GAIN
                            * self.noise_scale
                            * self.leveler.gain()
                            * fade[MEM],
                    );
                    mem_out = Some(replay * mem_amount * fade[MEM]);
                }

                // Resonator. Die Eigenrückführung (RES → RES) kommt vom vorigen Sample und steht in der Summe zuletzt.
                // Der Oszillator ist ein Dauerton: Ohne Normierung verstärkte ihn der Resonator in der Stimmung um Tausende
                // (docs/design.md, 18.8 und 19.2). Nur dieser Weg; die Summen für Gedächtnis und Ausgang sehen `src`.
                let osc_raw = src[OSC];
                src[OSC] = osc_raw.map(|v| v * self.res_in_gain);
                let mut x = route(patch, Dst::Res, &src);
                src[OSC] = osc_raw;
                if patch.has(Src::Res, Dst::Res) {
                    mix(&mut x, self.res_feedback);
                }
                if live[RES] {
                    self.res_running = true;
                    let r = self.resonator.process(x.unwrap_or(0.0)) * fade[RES];
                    src[RES] = Some(r);
                    self.res_feedback = if patch.has(Src::Res, Dst::Res) {
                        self.res_fb_gain
                            * RES_FEEDBACK_CEILING
                            * soft_limit(r / RES_FEEDBACK_CEILING)
                    } else {
                        0.0
                    };
                } else if self.res_running {
                    // Ausgeblendet: sauber zurücksetzen, damit das Wiedereinschalten still beginnt.
                    self.res_running = false;
                    self.resonator.reset();
                    self.res_feedback = 0.0;
                }

                // Gedächtnis schreiben. Vor `level`: der Pegelregler soll die Rückführung nicht verändern.
                if live[MEM] {
                    let m_in = route(patch, Dst::Mem, &src).unwrap_or(0.0);
                    self.leveler.update(m_in);
                    if writing {
                        self.memory.write(m_in, self.note);
                    }
                }

                src[MEM] = mem_out;
                let y = route(patch, Dst::Out, &src).unwrap_or(0.0) * level;
                out[i] = soft_limit(y);
                if let Some((probe, t)) = tap.as_mut() {
                    // `src[OSC]` wurde nach dem Resonator zurückgesetzt (`osc_raw`), `src[MEM]` ist `mem_out`.
                    t[i] = match probe {
                        Probe::Exc => src[EXC],
                        Probe::Osc => src[OSC],
                        Probe::Grn => src[GRN],
                        Probe::Mem => src[MEM],
                        Probe::Res => src[RES],
                        Probe::Out => Some(out[i]),
                    }
                    .unwrap_or(0.0);
                }

                if !self.gate
                    && (!live[EXC] || self.exciter.is_idle())
                    && (!live[OSC] || self.osc.is_idle())
                    && (!live[GRN] || self.grains.is_idle())
                    && (!live[MEM] || self.memory_grains.is_idle())
                    && y.abs() < SILENCE_THRESHOLD
                {
                    self.quiet_samples += 1;
                    if self.quiet_samples >= hold {
                        self.active = false;
                        self.resonator.reset();
                        self.exciter.reset();
                        self.grains.clear();
                        self.memory_grains.clear();
                        self.leveler.reset();
                        self.osc.reset();
                        self.res_feedback = 0.0;
                        self.res_running = false;
                        // Der Rest des Blocks ist still und wird nicht mehr verarbeitet: genau wie ein späterer
                        // Aufruf mit `!active` (sonst hinge der Zustand, etwa die Schreibposition im Gedächtnis,
                        // von der Blockgröße des Hosts ab).
                        out[i..].fill(0.0);
                        if let Some((_, t)) = tap.as_mut() {
                            t[i..].fill(0.0); // wie `out`, damit der Messpunkt `Out` genau die Ausgabe ist
                        }
                        return;
                    }
                } else {
                    self.quiet_samples = 0;
                }
            }
        }
    }
}

use grain::SampleView;
use params::{VoiceParams, Wave};
use patch::{Dst, Src};
use voice::MonoVoice;
pub(crate) struct StereoResonator {
    voices: [MonoVoice; 2],
    params: VoiceParams,
    input_gain: f32,
    mix: f32,
    key: u8,
    rate: f32,
    samples: [Vec<f32>; 2],
    played: bool,
}
impl StereoResonator {
    pub fn new(sr: f32, clip: &[[f32; 2]]) -> Self {
        let mut params = VoiceParams::default();
        params.excite.impulse = 0.;
        params.grains.level = if clip.len() > 2 { 0.3 } else { 0. };
        let samples = std::array::from_fn(|ch| clip.iter().map(|x| x[ch]).collect());
        Self {
            voices: [MonoVoice::new(sr, 19), MonoVoice::new(sr, 37)],
            params,
            input_gain: 0.017,
            mix: 0.56,
            key: 60,
            rate: sr,
            samples,
            played: false,
        }
    }
    fn refresh(&mut self) {
        for v in &mut self.voices {
            v.set_params(&self.params);
        }
    }
    pub fn update(&mut self, p: &crate::common::Patch) {
        let gedk::audio_controls::ControlModel::Grains(m) = &p.model else {
            return;
        };
        let [pitch, feedback, damp, comb] = p.knobs;
        self.params.memory.amount = feedback;
        self.params.memory.time_s = (m.lens_time_range().0 * 0.6 + 0.015).min(2.);
        self.params.tune_semitones = 24. * (pitch - 0.5);
        self.params.brightness = 1. - damp;
        self.params.material = comb;
        self.params.grains.size_ms = m.size_ms();
        self.params.grains.position = m.lens_time_range().0;
        self.params.grains.density = m.rate_hz();
        self.params.grains.jitter = (m.spread_semitones() / 24.).clamp(0., 1.);
        self.params.decay_s = 0.2 + feedback * 5.;
        self.refresh();
        if self.key != p.note || !self.played {
            self.key = p.note;
            for voice in &mut self.voices {
                voice.note_on(self.key, 1.);
            }
            self.played = true;
        }
    }
    pub fn midi(&mut self, [s, k, v]: [u8; 3]) -> bool {
        match s & 0xf0 {
            0x90 if v > 0 => {
                for a in &mut self.voices {
                    a.note_on(k, v as f32 / 127.);
                }
            }
            0x80 | 0x90 => {
                for a in &mut self.voices {
                    a.note_off(k);
                }
            }
            0xb0 => {
                let x = v as f32 / 127.;
                match k {
                    16 => self.params.memory.freeze = v >= 64,
                    17 => self.params.memory.order = x,
                    18 => self.params.excite.impulse = x,
                    19 => self.params.excite.noise = x,
                    20 => {
                        self.params.osc.wave =
                            [Wave::Sine, Wave::Triangle, Wave::Saw, Wave::Pulse][v.min(3) as usize]
                    }
                    21 => {
                        self.params.osc.level = x;
                        self.params.modules.osc = v > 0;
                        self.params.patch = self.params.patch.with(Src::Osc, Dst::Res, v > 0);
                    }
                    22 => self.params.osc.tune_semitones = (v as f32 - 64.).clamp(-24., 24.),
                    23 => self.params.grains.level = x,
                    24 => self.input_gain = x * 0.08,
                    25 => self.mix = x,
                    26 => self.params.release_s = 0.01 + 4.99 * x,
                    27 if v >= 64 => {
                        for a in &mut self.voices {
                            a.clear_memory();
                        }
                    }
                    80..=94 => {
                        let i = (k - 80) as usize;
                        self.params.patch =
                            self.params
                                .patch
                                .with(Src::ALL[i % 5], Dst::ALL[i / 5], v >= 64);
                    }
                    95 => {
                        self.params.patch = patch::Patch::DEFAULT;
                    }
                    _ => return false,
                }
                self.refresh();
            }
            _ => return false,
        }
        true
    }
    pub fn restart(&mut self) {
        for v in &mut self.voices {
            v.note_on(self.key, 1.);
        }
    }
    pub fn stop(&mut self) {
        for v in &mut self.voices {
            v.all_sound_off();
        }
    }
    pub fn tick(&mut self, x: [f32; 2]) -> [f32; 2] {
        std::array::from_fn(|ch| {
            let mut out = [0.];
            let voice = &mut self.voices[ch];
            voice.input = x[ch] * self.input_gain;
            let sample = SampleView {
                data: &self.samples[ch],
                sample_rate: self.rate,
                generation: 1,
            };
            voice.render(&sample, &mut out);
            x[ch] + self.mix * (out[0] - x[ch])
        })
    }
}
#[cfg(all(test, target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
#[test]
fn upstream_resonator_voice_memory() {
    let mut v = voice::MonoVoice::new(48000., 19);
    let mut p = params::VoiceParams::default();
    p.memory.amount = 0.6;
    v.set_params(&p);
    v.note_on(63, 0.82);
    let mut digest = 0xcbf29ce484222325u64;
    for j in 0..1500 {
        if j == 360 {
            v.note_on(66, 0.75);
        }
        if j == 700 {
            v.note_off(66);
        }
        let mut out = [0.; 32];
        v.render(&grain::SampleView::EMPTY, &mut out);
        for x in out {
            for b in x.to_le_bytes() {
                digest = (digest ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
    }
    assert_eq!(digest, 16716742405132618420);
}
