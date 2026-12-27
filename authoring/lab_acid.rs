//! Picadura, MIT © 2026 piducancore. Adapted from c106f2f6.
//! See evidence/parity/lab-notices.md for terms and integration notes.
//! Cache 64 steps on edit. The audio clock then advances without re-rolling the pattern.
use crate::common::Patch;
use gedk::audio_controls::ControlModel;
const SCALES: [&[i32]; 16] = [
    &[0, 2, 3, 5, 7, 8, 10],                 // Minor
    &[0, 2, 3, 5, 7, 9, 10],                 // Dorian
    &[0, 1, 3, 5, 7, 8, 10],                 // Phrygian
    &[0, 2, 4, 5, 7, 9, 11],                 // Major
    &[0, 3, 5, 7, 10],                       // Pentatonic
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], // Chromatic
    &[0, 2, 4, 6, 7, 9, 11],                 // Lydian
    &[0, 2, 4, 5, 7, 9, 10],                 // Mixolydian
    &[0, 1, 3, 5, 6, 8, 10],                 // Locrian
    &[0, 2, 3, 5, 7, 8, 11],                 // HarmonicMinor
    &[0, 2, 3, 5, 7, 9, 11],                 // MelodicMinor
    &[0, 2, 4, 7, 9],                        // MajorPentatonic
    &[0, 3, 5, 6, 7, 10],                    // Blues
    &[0, 2, 4, 6, 8, 10],                    // WholeTone
    &[0, 2, 3, 5, 6, 8, 9, 11],              // DiminishedWholeHalf
    &[0, 1, 3, 4, 6, 7, 9, 10],              // DiminishedHalfWhole
];
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub learned: [u32; 12],
    pub influence: f64,
    pub strict: bool,
    pub follow_root: bool,
    pub movement: f64,
    pub locks: [i32; 64], // -1 unlocked; packed note/on/accent/slide snapshot
    pub root: i32,
    pub scale: usize,
    pub length: usize,
    pub density: f64,
    pub accent: f64,
    pub gate: f64,
    pub slide: f64,
    pub swing: f64,
    pub octaves: i32,
    pub seeds: [u32; 3],
    pub timings: [f64; 64],   // fractions of one sixteenth, -0.25..0.25
    pub overrides: [i32; 64], // -2 generated, -1 rest, 0..127 explicit note
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            learned: [0; 12],
            influence: 1.0,
            strict: false,
            follow_root: false,
            movement: 1.0,
            locks: [-1; 64],
            root: 36,
            scale: 0,
            length: 16,
            density: 0.7,
            accent: 0.3,
            gate: 0.55,
            slide: 0.2,
            swing: 0.0,
            octaves: 2,
            seeds: [1, 7, 11],
            overrides: [-2; 64],
            timings: [0.0; 64],
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Step {
    pub note: u8,
    pub on: bool,
    pub accent: bool,
    pub slide: bool,
}

fn random(seed: u32, index: usize, lane: u32) -> u32 {
    let mut x = seed.wrapping_add((index as u32).wrapping_mul(0x9e3779b9)) ^ lane;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}
fn chance(seed: u32, index: usize, lane: u32, amount: f64) -> bool {
    f64::from(random(seed, index, lane)) / (f64::from(u32::MAX) + 1.0) < amount
}
/// Build a fixed-size pitch pool. With no learning (or zero influence),
/// the legacy scale path is left bit-for-bit unchanged.
struct PitchPool {
    offsets: [i32; 12],
    weights: [f64; 12],
    len: usize,
    root: i32,
    guided: bool,
}
impl PitchPool {
    fn new(s: &Settings) -> Self {
        let scale = SCALES[s.scale];
        let total: u32 = s.learned.iter().sum();
        let guided = total > 0 && (s.influence > 0.0 || s.strict);
        let mut pool = Self {
            offsets: [0; 12],
            weights: [0.0; 12],
            len: 0,
            root: s.root,
            guided,
        };
        if !guided {
            pool.offsets[..scale.len()].copy_from_slice(scale);
            pool.len = scale.len();
            return pool;
        }
        if s.follow_root {
            let dominant = (0..12).max_by_key(|i| s.learned[*i]).unwrap_or(0);
            pool.root = s.root.div_euclid(12) * 12 + dominant as i32;
        }
        for offset in 0..12 {
            let pc = (pool.root + offset).rem_euclid(12) as usize;
            let learned = f64::from(s.learned[pc]) / f64::from(total);
            let base = if scale.contains(&offset) {
                0.75 / scale.len() as f64 + if offset == 0 { 0.25 } else { 0.0 }
            } else {
                0.0
            };
            let weight = if s.strict {
                learned
            } else {
                (1.0 - s.influence) * base + s.influence * learned
            };
            if weight > 0.0 {
                pool.offsets[pool.len] = offset;
                pool.weights[pool.len] = weight;
                pool.len += 1;
            }
        }
        pool
    }
    fn choose(&self, choice: u32) -> usize {
        let mut remaining = f64::from(choice) / (f64::from(u32::MAX) + 1.0);
        for (i, weight) in self.weights.iter().enumerate().take(self.len) {
            remaining -= weight;
            if remaining < 0.0 {
                return i;
            }
        }
        self.len - 1
    }
}

pub fn pattern(s: &Settings) -> [Step; 64] {
    let pool = PitchPool::new(s);
    let scale = &pool.offsets[..pool.len];
    let mut previous_degree = 0i32;
    std::array::from_fn(|i| {
        // Repeated roots supply an anchor; other steps explore scale tones.
        let choice = random(s.seeds[0], i, 15);
        let degree = if pool.guided {
            pool.choose(choice)
        } else if choice.is_multiple_of(4) {
            0
        } else {
            // The root decision already consumed the low two bits. Reusing
            // them with 8/12-note scales would exclude degrees 4 and 8.
            let degree_choice = if scale.len().is_multiple_of(4) {
                choice / 4
            } else {
                choice
            };
            degree_choice as usize % scale.len()
        };
        let octave = (random(s.seeds[0], i, 32) % s.octaves as u32) as i32;
        let target = degree as i32 + octave * scale.len() as i32;
        let position = if s.movement >= 1.0 {
            target // Original generator at 100%, including saved projects.
        } else if s.movement <= 0.0 {
            0
        } else {
            let reach = (s.movement * (scale.len() as i32 * s.octaves - 1) as f64).ceil() as i32;
            if chance(s.seeds[0], i, 93, (1.0 - s.movement) * 0.5) {
                previous_degree
            } else {
                previous_degree + (target - previous_degree).clamp(-reach, reach)
            }
        };
        // Overrides and locks do not feed back into the contour: mutating one
        // note must not silently regenerate every following note.
        previous_degree = position;
        let note = (pool.root
            + scale[position as usize % scale.len()]
            + position / scale.len() as i32 * 12)
            .clamp(0, 127) as u8;
        let forced = s.overrides[i];
        let generated = Step {
            note: if forced >= 0 { forced as u8 } else { note },
            on: i < s.length
                && match forced {
                    -2 => chance(s.seeds[1], i, 41, s.density),
                    -1 => false,
                    _ => true,
                },
            accent: chance(s.seeds[2], i, 56, s.accent),
            slide: chance(s.seeds[2], i, 77, s.slide),
        };
        if s.locks[i] >= 0 {
            let mut locked = Step::unpack(s.locks[i]);
            locked.on &= i < s.length;
            locked
        } else {
            generated
        }
    })
}

impl Step {
    pub fn pack(self) -> i32 {
        i32::from(self.note)
            | ((self.on as i32) << 7)
            | ((self.accent as i32) << 8)
            | ((self.slide as i32) << 9)
    }
    fn unpack(value: i32) -> Self {
        Self {
            note: (value & 127) as u8,
            on: value & 128 != 0,
            accent: value & 256 != 0,
            slide: value & 512 != 0,
        }
    }
}

/// Change exactly ceil(eligible/4) sounding notes, selected without replacement.
/// Pitch overrides preserve rhythm, expression and every unselected step.
pub fn mutations(s: &Settings, seed: u32) -> [Option<u8>; 64] {
    let steps = pattern(s);
    let pool = PitchPool::new(s);
    let scale = &pool.offsets[..pool.len];
    let mut eligible = [0usize; 64];
    let mut count = 0;
    for (i, step) in steps.iter().enumerate().take(s.length) {
        if step.on && s.locks[i] < 0 {
            eligible[count] = i;
            count += 1;
        }
    }
    let mut result = [None; 64];
    for n in 0..count.div_ceil(4) {
        let pick = n + random(seed, n, 114) as usize % (count - n);
        eligible.swap(n, pick);
        let slot = eligible[n];
        let mut candidates = [0u8; 36];
        let mut len = 0;
        let mut nearest = i32::MAX;
        let reach = (s.movement * 36.0).ceil().max(2.0) as i32;
        // First establish the nearest different scale note for off-scale edits.
        for octave in 0..s.octaves {
            for degree in scale {
                let note = (pool.root + degree + octave * 12).clamp(0, 127);
                let distance = (note - i32::from(steps[slot].note)).abs();
                if distance > 0 {
                    nearest = nearest.min(distance);
                }
            }
        }
        for octave in 0..s.octaves {
            for degree in scale {
                let note = (pool.root + degree + octave * 12).clamp(0, 127);
                let distance = (note - i32::from(steps[slot].note)).abs();
                if distance > 0 && distance <= reach.max(nearest) {
                    candidates[len] = note as u8;
                    len += 1;
                }
            }
        }
        if len > 0 {
            result[slot] = Some(candidates[random(seed, slot, 129) as usize % len]);
        }
    }
    result
}

/// Index of the sixteenth containing `beat`, including delayed offbeats.
pub fn step_at(beat: f64, swing: f64) -> i64 {
    let pair = (beat / 0.5).floor();
    let second = beat - pair * 0.5 + 1e-10 >= 0.25 + swing * 0.125;
    pair as i64 * 2 + i64::from(second)
}
fn boundary(index: i64, swing: f64) -> f64 {
    index as f64 * 0.25
        + if index.rem_euclid(2) == 1 {
            swing * 0.125
        } else {
            0.0
        }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Midi {
    On(u8, u8),
    Off(u8),
}
#[derive(Clone, Copy)]
struct Voice {
    note: u8,
    until: f64,
}
#[derive(Default)]
pub struct Sequencer {
    voices: [Option<Voice>; 2],
    expected: Option<f64>,
    next_step: i64,
    swing: f64,
}
fn onset(index: i64, s: &Settings) -> f64 {
    boundary(index, s.swing) + s.timings[index.rem_euclid(s.length as i64) as usize] * 0.25
}
impl Sequencer {
    fn flush(&mut self, offset: u32, emit: &mut impl FnMut(u32, Midi)) {
        for v in &mut self.voices {
            if let Some(v) = v.take() {
                emit(offset, Midi::Off(v.note));
            }
        }
    }
    pub fn stop(&mut self, emit: &mut impl FnMut(u32, Midi)) {
        self.flush(0, emit);
        self.expected = None;
    }
    // Scalars keep the engine independent of any host transport type.
    #[allow(clippy::too_many_arguments)]
    pub fn process(
        &mut self,
        s: &Settings,
        steps: &[Step; 64],
        beat: f64,
        tempo: f64,
        sample_rate: f64,
        frames: usize,
        playing: bool,
        mut emit: impl FnMut(u32, Midi),
    ) {
        if frames == 0 {
            return;
        }
        if !playing
            || !beat.is_finite()
            || !tempo.is_finite()
            || tempo <= 0.0
            || !sample_rate.is_finite()
            || sample_rate <= 0.0
        {
            self.stop(&mut emit);
            return;
        }
        let delta = tempo / (60.0 * sample_rate);
        let jump = self
            .expected
            .is_none_or(|v| (v - beat).abs() > delta * 2.0 + 1e-7);
        if jump || self.swing != s.swing {
            self.flush(0, &mut emit);
            // Look behind the nominal grid for delayed notes, and ahead for early notes.
            // A note before a fresh transport start is skipped: no retroactive event.
            self.next_step = step_at(beat, s.swing) - 1;
            while onset(self.next_step, s) < beat - 1e-10 {
                self.next_step += 1;
            }
        }
        self.swing = s.swing;
        for frame in 0..frames {
            let now = beat + frame as f64 * delta;
            let offset = frame as u32;
            for voice in &mut self.voices {
                if voice.is_some_and(|v| now + 1e-10 >= v.until) {
                    emit(offset, Midi::Off(voice.take().unwrap().note));
                }
            }
            if now + 1e-10 < onset(self.next_step, s) {
                continue;
            }
            let index = self.next_step;
            self.next_step += 1;
            let slot = index.rem_euclid(s.length as i64) as usize;
            let step = steps[slot];
            if !step.on {
                self.flush(offset, &mut emit);
                continue;
            }
            for v in &mut self.voices {
                if v.is_some_and(|v| v.note == step.note) {
                    emit(offset, Midi::Off(v.take().unwrap().note));
                }
            }
            let start = onset(index, s);
            let end = onset(index + 1, s);
            let next = steps[(slot + 1) % s.length];
            // Offset bounds keep onsets ordered even at maximum swing. Gates stretch
            // to the next shifted onset; slides still overlap the following note.
            let until = if step.slide && next.on && next.note != step.note {
                end + 0.01
            } else {
                start + (end - start) * s.gate
            };
            // Automation can move an onset into the past; release stale voices before
            // emitting a late event. Never panic or exceed the fixed voice capacity.
            let position = self
                .voices
                .iter()
                .position(Option::is_none)
                .unwrap_or_else(|| {
                    self.flush(offset, &mut emit);
                    0
                });
            self.voices[position] = Some(Voice {
                note: step.note,
                until: until.max(now + delta),
            });
            emit(
                offset,
                Midi::On(step.note, if step.accent { 120 } else { 78 }),
            );
        }
        self.expected = Some(beat + frames as f64 * delta);
    }
}

const WINDOW: usize = 256;
const FRAME: usize = 512;
const HOP: usize = 128;

pub struct PitchDetector {
    samples: [f32; FRAME],
    count: usize,
    decimation: usize,
    phase: usize,
    rate: f64,
    lowpass: [f32; 2],
    alpha: f32,
    candidate: Option<u8>,
    stable: u8,
}
impl Default for PitchDetector {
    fn default() -> Self {
        Self {
            samples: [0.0; FRAME],
            count: 0,
            decimation: 1,
            phase: 0,
            rate: 0.0,
            lowpass: [0.0; 2],
            alpha: 0.0,
            candidate: None,
            stable: 0,
        }
    }
}
impl PitchDetector {
    pub fn push(&mut self, sample: f32, rate: f64) -> Option<u8> {
        if !rate.is_finite() || !(8000.0..=384000.0).contains(&rate) {
            return None;
        }
        if self.rate != rate {
            *self = Self::default();
            self.rate = rate;
            self.decimation = (rate / 6000.0).floor().max(1.0) as usize;
            self.alpha = (1.0 - (-std::f64::consts::TAU * 1500.0 / rate).exp()) as f32;
        }
        if !sample.is_finite() {
            *self = Self::default();
            return None;
        }
        self.lowpass[0] += self.alpha * (sample - self.lowpass[0]);
        self.lowpass[1] += self.alpha * (self.lowpass[0] - self.lowpass[1]);
        self.phase += 1;
        if self.phase < self.decimation {
            return None;
        }
        self.phase = 0;
        self.samples[self.count] = self.lowpass[1];
        self.count += 1;
        if self.count < FRAME {
            return None;
        }
        let detected = self.estimate(self.rate / self.decimation as f64);
        self.samples.copy_within(HOP.., 0);
        self.count = FRAME - HOP;
        if detected == self.candidate {
            self.stable = self.stable.saturating_add(1);
        } else {
            self.candidate = detected;
            self.stable = 1;
        }
        if self.stable >= 2 { detected } else { None }
    }
    fn estimate(&self, rate: f64) -> Option<u8> {
        let mean = self.samples.iter().sum::<f32>() / FRAME as f32;
        let energy = self.samples.iter().map(|s| (s - mean).powi(2)).sum::<f32>() / FRAME as f32;
        // About -50 dBFS RMS, and reject a non-periodic/noisy window rather
        // than returning a best guess when there is no confident trough.
        if energy < 0.00001 {
            return None;
        }
        let min_lag = (rate / 1200.0).floor().max(2.0) as usize;
        let max_lag = ((rate / 40.0).ceil() as usize).min(WINDOW - 1);
        let mut normalized = [1.0f32; WINDOW];
        let mut sum = 0.0;
        for (lag, value) in normalized.iter_mut().enumerate().take(max_lag + 1).skip(1) {
            let mut difference = 0.0;
            for i in 0..WINDOW {
                difference += (self.samples[i] - self.samples[i + lag]).powi(2);
            }
            sum += difference;
            *value = if sum > 1e-12 {
                difference * lag as f32 / sum
            } else {
                1.0
            };
        }
        let mut lag = min_lag;
        while lag < max_lag {
            if normalized[lag] < 0.12 {
                while lag + 1 < max_lag && normalized[lag + 1] < normalized[lag] {
                    lag += 1;
                }
                let a = normalized[lag - 1];
                let b = normalized[lag];
                let c = normalized[lag + 1];
                let denominator = a - 2.0 * b + c;
                let correction = if denominator.abs() > 1e-9 {
                    (0.5 * (a - c) / denominator).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                let frequency = rate / (lag as f64 + f64::from(correction));
                let midi = 69.0 + 12.0 * (frequency / 440.0).log2();
                if (40.0..=1200.0).contains(&frequency) && (midi - midi.round()).abs() <= 0.45 {
                    return Some(midi.round().clamp(0.0, 127.0) as u8);
                }
                return None;
            }
            lag += 1;
        }
        None
    }
}

/// Atlas adapter. All controller state is local to one instance.
pub(crate) struct Acid {
    settings: Settings,
    steps: [Step; 64],
    mask: [[bool; 16]; 4],
    use_mask: bool,
    learning: u8,
    detector: PitchDetector,
    selected: usize,
    revision: u32,
    sequencer: Sequencer,
    dirty: bool,
}

impl Default for Acid {
    fn default() -> Self {
        Self {
            settings: Settings {
                length: 64,
                density: 1.,
                ..Default::default()
            },
            steps: [Step::default(); 64],
            mask: [[true; 16]; 4],
            use_mask: true,
            learning: 0,
            detector: PitchDetector::default(),
            selected: 0,
            revision: 0,
            sequencer: Sequencer::default(),
            dirty: true,
        }
    }
}

impl Acid {
    pub(crate) fn reset(&mut self) {
        self.sequencer = Sequencer::default();
        self.detector = PitchDetector::default();
    }
    pub(crate) fn update(&mut self, p: &Patch, keyboard: Option<u8>) {
        let [seed, octaves, slide, accent] = p.knobs;
        let s = &mut self.settings;
        s.root = keyboard.unwrap_or(p.note) as i32;
        s.octaves = 1 + (octaves * 2.).round() as i32;
        s.slide = slide as f64;
        s.accent = accent as f64;
        let seed = (seed * 65535.).round() as u32;
        s.seeds = [seed, seed + 6, seed + 10];
        if let ControlModel::Conditions(m) = &p.model {
            self.mask = m.preview_passes();
        }
        self.dirty = true;
    }
    fn refresh(&mut self) {
        if !self.dirty {
            return;
        }
        self.steps = pattern(&self.settings);
        if self.use_mask {
            for (i, step) in self.steps.iter_mut().enumerate() {
                if self.settings.locks[i] < 0 && self.settings.overrides[i] == -2 {
                    step.on &= self.mask[i / 16][i % 16];
                }
            }
        }
        self.dirty = false;
    }
    fn add(&mut self, key: u8) {
        let hist = &mut self.settings.learned[key as usize % 12];
        *hist = (*hist + 1).min(1_000_000);
        self.dirty = true;
    }
    pub(crate) fn note(&mut self, key: u8) -> bool {
        if self.learning != 1 {
            return false;
        }
        self.add(key);
        true
    }
    pub(crate) fn control(&mut self, cc: u8, value: u8) -> bool {
        let v = value as f64 / 127.;
        let i = self.selected;
        match cc {
            16 => self.settings.scale = value.min(15) as usize,
            17 => self.settings.length = value.clamp(1, 64) as usize,
            18 => self.settings.density = v,
            19 => self.settings.gate = v.max(0.01),
            20 => self.settings.swing = v,
            21 => self.settings.movement = v,
            22 => {
                self.learning = value.min(2);
                self.detector = PitchDetector::default();
            }
            23 => self.settings.influence = v,
            24 => self.settings.strict = value >= 64,
            25 => self.settings.follow_root = value >= 64,
            26 => {
                if value >= 64 {
                    self.settings.learned.fill(0);
                    self.detector = PitchDetector::default();
                }
            }
            27 => {
                if value >= 64 {
                    self.revision = self.revision.wrapping_add(1);
                    let changes = mutations(
                        &self.settings,
                        self.settings.seeds[0].wrapping_add(self.revision),
                    );
                    for (out, change) in self.settings.overrides.iter_mut().zip(changes) {
                        if let Some(note) = change {
                            *out = note as i32;
                        }
                    }
                }
            }
            28 => self.use_mask = value >= 64,
            29 => self.selected = value.min(63) as usize,
            30 => self.settings.overrides[i] = value as i32,
            31 => self.settings.timings[i] = ((value as f64 - 64.) / 252.).clamp(-0.25, 0.25),
            80 => {
                self.refresh();
                self.settings.locks[i] = if value >= 64 {
                    self.steps[i].pack()
                } else {
                    -1
                };
            }
            81 => {
                self.settings.locks[i] = -1;
                self.settings.overrides[i] = if value >= 64 { -1 } else { -2 };
            }
            82 | 83 => {
                self.refresh();
                let mut step = self.steps[i];
                if cc == 82 {
                    step.accent = value >= 64;
                } else {
                    step.slide = value >= 64;
                }
                self.settings.locks[i] = step.pack();
            }
            _ => return false,
        }
        self.dirty = true;
        true
    }
    pub(crate) fn listen(&mut self, input: [f32; 2], rate: f32) {
        if self.learning == 2 {
            let sample = if input[0].abs() > input[1].abs() {
                input[0]
            } else {
                input[1]
            };
            if let Some(key) = self.detector.push(sample, rate as f64) {
                self.add(key);
            }
        }
    }
    pub(crate) fn tick(
        &mut self,
        bar: usize,
        pos: usize,
        cycle: u32,
        rate: f32,
    ) -> [Option<Midi>; 4] {
        self.refresh();
        let mut out = [None; 4];
        let mut n = 0;
        let beat = (cycle as f64 + pos as f64 / bar as f64) * 4.;
        self.sequencer.process(
            &self.settings,
            &self.steps,
            beat,
            240. * rate as f64 / bar as f64,
            rate as f64,
            1,
            true,
            |_, evt| {
                out[n] = Some(evt);
                n += 1;
            },
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const INIT: u64 = 0xcbf29ce484222325;
    fn fp(h: &mut u64, b: u8) {
        *h = (*h ^ b as u64).wrapping_mul(1099511628211);
    }
    fn fixture(scale: usize) -> Settings {
        let mut s = Settings {
            scale,
            length: 64,
            root: 41,
            octaves: 3,
            movement: 0.68,
            swing: 0.42,
            density: 0.8,
            seeds: [21, 22, 23],
            ..Default::default()
        };
        s.timings[0] = 0.1;
        s.timings[15] = -0.1;
        s.overrides[24] = 55;
        s.locks[25] = 731;
        s
    }
    #[test]
    fn picadura_all_scales_and_mutation() {
        let mut h = INIT;
        for scale in 0..16 {
            let mut s = fixture(scale);
            if scale % 3 == 0 {
                s.learned[2] = 7;
                s.learned[9] = 3;
                s.influence = 0.6;
            }
            for st in pattern(&s) {
                for x in st.pack().to_le_bytes() {
                    fp(&mut h, x);
                }
            }
            for mutation in mutations(&s, 11) {
                fp(&mut h, mutation.unwrap_or(255));
            }
        }
        assert_eq!(h, 0xf4c92f6c52ba8a44);
    }
    #[test]
    fn picadura_sample_clock_matches_block_reference() {
        let mut acid = Acid {
            settings: fixture(6),
            use_mask: false,
            ..Default::default()
        };
        let mut h = INIT;
        let mut count = 0;
        for i in 0u32..480000 {
            for evt in acid
                .tick(96000, (i % 96000) as usize, i / 96000, 48000.)
                .into_iter()
                .flatten()
            {
                count += 1;
                for x in i.to_le_bytes() {
                    fp(&mut h, x);
                }
                let (note, vel) = match evt {
                    Midi::On(n, v) => (n, v),
                    Midi::Off(n) => (n, 0),
                };
                fp(&mut h, note);
                fp(&mut h, vel);
            }
        }
        assert_eq!(count, 126);
        assert_eq!(h, 0xdbe80d5595e567b8);
    }
    #[test]
    fn learns_either_side_and_edit_locks_survive_rebuild() {
        let mut acid = Acid::default();
        acid.control(22, 2);
        for i in 0..48000 {
            acid.listen(
                [0., (std::f32::consts::TAU * 440. * i as f32 / 48000.).sin()],
                48000.,
            );
        }
        assert!(acid.settings.learned[9] > 1);
        acid.control(22, 1);
        acid.note(36);
        acid.note(36);
        assert_eq!(acid.settings.learned[0], 2);
        acid.control(29, 63);
        acid.control(30, 31);
        acid.control(80, 127);
        acid.control(30, 86);
        acid.control(27, 127);
        acid.refresh();
        assert_eq!(acid.steps[63].note, 31);
        assert!(acid.steps[63].on);
        acid.control(26, 127);
        assert_eq!(acid.settings.learned, [0; 12]);
    }
}
