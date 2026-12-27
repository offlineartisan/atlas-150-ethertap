//! Allocation-free Atlas MIDI processors. All large state is constructed off the audio thread.
//! See evidence/parity/lab.md and lab-notices.md for pinned sources and correspondence.
use crate::common::Patch;

const ORDER: usize = 8;
const WINDOW: usize = 256;

/// A bounded observation sequence stores repetitions directly. Looking for the longest
/// matching suffix on demand avoids allocating hash maps or locking during note input.
struct Chain<T: Copy + Default> {
    values: [T; WINDOW],
    end: usize,
    count: usize,
    input: [T; ORDER],
    output: [T; ORDER],
}
impl<T: Copy + Default> Default for Chain<T> {
    fn default() -> Self {
        Self {
            values: [T::default(); WINDOW],
            end: 0,
            count: 0,
            input: [T::default(); ORDER],
            output: [T::default(); ORDER],
        }
    }
}
fn toss(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed >> 8
}
impl<T: Copy + Default + Eq> Chain<T> {
    fn observe(&mut self, value: T, learn: bool) {
        self.input.rotate_left(1);
        self.input[ORDER - 1] = value;
        if learn {
            self.values[self.end] = value;
            self.end = (self.end + 1) % WINDOW;
            self.count = (self.count + 1).min(WINDOW);
        }
    }
    fn next(&mut self, seed: &mut u32, order: usize, follow: bool) -> Option<T> {
        if self.count == 0 {
            return None;
        }
        let history = if follow { &self.input } else { &self.output };
        let mut longest = 0;
        let mut choices = 0;
        let mut pick = self.values[0];
        for age in 0..self.count {
            let slot = (self.end + WINDOW - 1 - age) % WINDOW;
            let mut len = 0;
            while len < order
                && len + age + 1 < self.count
                && self.values[(slot + WINDOW - 1 - len) % WINDOW] == history[ORDER - 1 - len]
            {
                len += 1;
            }
            if len < longest {
                continue;
            }
            if len > longest {
                longest = len;
                choices = 0;
            }
            choices += 1;
            if choices == 1 || toss(seed).is_multiple_of(choices) {
                pick = self.values[slot];
            }
        }
        self.output.rotate_left(1);
        self.output[ORDER - 1] = pick;
        Some(pick)
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct Chord {
    pub keys: [u8; 16],
    pub count: usize,
}
impl Chord {
    fn add(&mut self, key: u8) {
        if self.count < self.keys.len() && !self.keys[..self.count].contains(&key) {
            self.keys[self.count] = key;
            self.count += 1;
        }
    }
}
pub(crate) struct Response {
    pub chord: Chord,
    pub velocity: u8,
    pub duration: usize,
}
pub(crate) fn quantise(samples: usize, grid: usize) -> usize {
    if grid == 0 {
        return samples.max(1);
    }
    let q = samples / grid;
    let r = samples % grid;
    let up = r > grid / 2 || (r == grid / 2 && q % 2 == 1);
    (q + usize::from(up)).max(1) * grid
}

/// MIDI Improviser. Pitch is a chord token. Timing, dynamics and polyphony have
/// their own transition histories, as in the source processor's analysis pass.
pub(crate) struct Improviser {
    pitch: Chain<Chord>,
    polyphony: Chain<usize>,
    length: Chain<usize>,
    ioi: Chain<usize>,
    velocity: Chain<u8>,
    pressed: [[Option<u64>; 128]; 16],
    chord: Chord,
    last: Option<u64>,
    due: u64,
    learn: bool,
    play: bool,
    follow: bool,
    probability: u8,
    division: usize,
    transpose: i16,
    seed: u32,
    knob: u32,
    pub active: bool,
}
impl Default for Improviser {
    fn default() -> Self {
        Self {
            pitch: Chain::default(),
            polyphony: Chain::default(),
            length: Chain::default(),
            ioi: Chain::default(),
            velocity: Chain::default(),
            pressed: [[None; 128]; 16],
            chord: Chord::default(),
            last: None,
            due: 0,
            learn: true,
            play: true,
            follow: false,
            probability: 127,
            division: 0,
            transpose: 0,
            seed: 1,
            knob: u32::MAX,
            active: false,
        }
    }
}
impl Improviser {
    pub fn control(&mut self, cc: u8, v: u8) -> bool {
        match cc {
            16 => self.learn = v >= 64,
            17 => {
                self.play = v >= 64;
                self.active = true;
            }
            18 => self.follow = v >= 64,
            19 => self.probability = v,
            20 => self.division = [0, 4, 8, 12, 16, 24, 32, 64][v.min(7) as usize],
            21 => self.transpose = (v as i16 - 64).clamp(-48, 48),
            22 if v >= 64 => {
                *self = Self::default();
            }
            _ => return false,
        }
        true
    }
    pub fn reset_clock(&mut self) {
        self.pressed.fill([None; 128]);
        self.commit();
        self.last = None;
        self.due = 0;
    }
    fn grid(&self, bar: usize) -> usize {
        bar.checked_div(self.division).unwrap_or(0)
    }
    fn commit(&mut self) {
        if self.chord.count > 0 {
            self.pitch.observe(self.chord, self.learn);
            self.polyphony.observe(self.chord.count, self.learn);
            self.chord = Chord::default();
        }
    }
    pub fn observe(
        &mut self,
        [status, key, v]: [u8; 3],
        time: u64,
        rate: f32,
        bar: usize,
        p: &Patch,
    ) {
        let ch = (status & 15) as usize;
        if status & 0xf0 == 0x90 && v != 0 {
            if let Some(last) = self.last {
                let dt = time.saturating_sub(last) as usize;
                if dt > (rate * 0.05) as usize {
                    self.commit();
                    if dt < (rate * 2.) as usize {
                        self.ioi.observe(quantise(dt, self.grid(bar)), self.learn);
                    }
                }
            }
            self.pressed[ch][key as usize] = Some(time);
            self.chord.add(key);
            self.last = Some(time);
            self.velocity.observe(v, self.learn);
            if !self.active || self.pitch.count == 0 {
                self.due = time + (rate * 0.05) as u64 + (p.knobs[0] * bar as f32 / 16.) as u64;
            }
            self.active = true;
        } else if let Some(start) = self.pressed[ch][key as usize].take() {
            self.length.observe(
                quantise(time.saturating_sub(start) as usize, self.grid(bar)),
                self.learn,
            );
        }
    }
    pub fn tick(&mut self, time: u64, rate: f32, bar: usize, p: &Patch) -> Option<Response> {
        if self.chord.count > 0
            && self
                .last
                .is_some_and(|last| time.saturating_sub(last) > (rate * 0.05) as u64)
        {
            self.commit();
        }
        if !self.play || time < self.due || self.pitch.count == 0 {
            return None;
        }
        let [memory, range, seed, gate] = p.knobs;
        let knob = (seed * 65535.).round() as u32;
        if knob != self.knob {
            self.knob = knob;
            self.seed = knob + 1;
        }
        let order = (memory * ORDER as f32).round() as usize;
        let follow = self.follow;
        let spacing = self
            .ioi
            .next(&mut self.seed, order, follow)
            .unwrap_or(bar / 8);
        self.due = time.saturating_add(spacing.max(1) as u64);
        if toss(&mut self.seed) % 127 >= self.probability as u32 {
            return None;
        }
        let mut chord = self.pitch.next(&mut self.seed, order, follow)?;
        let count = self
            .polyphony
            .next(&mut self.seed, order, follow)
            .unwrap_or(chord.count);
        chord.count = chord.count.min(count);
        let mut shifted = Chord::default();
        for k in &chord.keys[..chord.count] {
            let note =
                p.note as f32 + (*k as f32 - p.note as f32) * (0.5 + range) + self.transpose as f32;
            shifted.add(note.round().clamp(0., 127.) as u8);
        }
        let duration = self
            .length
            .next(&mut self.seed, order, follow)
            .unwrap_or(spacing);
        let velocity = self
            .velocity
            .next(&mut self.seed, order, follow)
            .unwrap_or(96);
        Some(Response {
            chord: shifted,
            velocity,
            duration: ((duration as f32 * (0.1 + gate * 1.8)).round() as usize).max(1),
        })
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Press {
    pub key: u8,
    pub ch: u8,
    pub vel: u8,
}
#[derive(Clone, Copy, Default)]
struct Mapping {
    transpose: i16,
    intervals: [i16; 12],
    bypass: bool,
}
/// Monophonic last-note priority, with a remembered source channel and velocity for each press.
pub(crate) struct Pedals {
    held: Vec<Press>,
    sustained: [u128; 16],
    selected: usize,
    maps: [Option<Mapping>; 12],
    input: u8,
    output: u8,
    octave: i16,
    pub arp: u8,
    division: usize,
    speed: f64,
    pub native: bool,
    cursor: usize,
    due: Option<u64>,
}
impl Default for Pedals {
    fn default() -> Self {
        Self {
            held: Vec::with_capacity(2048),
            sustained: [0; 16],
            selected: 0,
            maps: [None; 12],
            input: 0,
            output: 0,
            octave: 0,
            arp: 0,
            division: 2,
            speed: 0.5,
            native: false,
            cursor: 0,
            due: None,
        }
    }
}
impl Pedals {
    pub fn reset(&mut self) {
        self.held.clear();
        self.sustained.fill(0);
        self.cursor = 0;
        self.due = None;
    }
    pub fn control(&mut self, cc: u8, v: u8) -> bool {
        match cc {
            16 => self.input = v.min(16),
            17 => self.output = v.min(16),
            18 => self.octave = v.min(5) as i16 - 1,
            19 => self.selected = (v % 12) as usize,
            20 => {
                self.maps[self.selected].get_or_insert_default().transpose =
                    (v as i16 - 64).clamp(-12, 12)
            }
            21 => self.maps[self.selected].get_or_insert_default().bypass = v < 64,
            22 => {
                self.arp = v.min(2);
                self.due = None;
                self.cursor = 0;
            }
            23 => {
                self.division = v.min(8) as usize;
                self.due = None;
            }
            24 => {
                self.speed = v as f64 / 127.;
                self.due = None;
            }
            25 => self.native = v >= 64,
            26 => self.maps[self.selected] = None,
            80..=91 => {
                self.maps[self.selected].get_or_insert_default().intervals[(cc - 80) as usize] =
                    (v as i16 - 64).clamp(-12, 12)
            }
            _ => return false,
        }
        true
    }
    pub fn accepts(&self, ch: u8) -> bool {
        self.input == 0 || self.input == ch + 1
    }
    pub fn current(&self) -> Option<Press> {
        self.held.last().copied().map(|mut p| {
            if self.output > 0 {
                p.ch = self.output - 1;
            }
            p
        })
    }
    pub fn press(&mut self, p: Press) {
        self.held.retain(|k| (k.ch, k.key) != (p.ch, p.key));
        self.held.push(p);
        self.sustained[p.ch as usize] &= !(1u128 << p.key);
        self.cursor = 0;
    }
    pub fn hold(&mut self, ch: u8, key: u8) {
        self.sustained[ch as usize] |= 1u128 << key;
    }
    pub fn lift(&mut self, ch: u8) -> bool {
        let mask = std::mem::take(&mut self.sustained[ch as usize]);
        let remove = |p: &Press| p.ch == ch && mask & (1u128 << p.key) != 0;
        let active = self.held.last().is_some_and(remove);
        self.held.retain(|p| !remove(p));
        if active {
            self.cursor = 0;
        }
        if self.held.is_empty() {
            self.due = None;
        }
        active
    }
    pub fn release(&mut self, ch: u8, key: u8) -> bool {
        let active = self.held.last().is_some_and(|p| (p.ch, p.key) == (ch, key));
        self.held.retain(|p| (p.ch, p.key) != (ch, key));
        if active {
            self.cursor = 0;
        }
        if self.held.is_empty() {
            self.due = None;
        }
        active
    }
    pub fn chord(&self, key: u8, p: &Patch) -> Chord {
        let mut chord = Chord::default();
        let mut add = |note: i16| {
            if (0..=127).contains(&note) {
                chord.add(note as u8)
            }
        };
        let map = self.maps[(key % 12) as usize];
        if self.octave != 0 {
            add(key as i16);
        }
        let root = key as i16 + 12 * self.octave;
        if self.native || map.is_some() {
            let map = map.unwrap_or_default();
            if map.bypass {
                add(root);
            } else {
                let mut values = [0i16; 13];
                values[1..].copy_from_slice(&map.intervals);
                values.sort_unstable();
                for n in values {
                    add(root + map.transpose + n);
                }
            }
        } else {
            let [a, b, _, _] = p.knobs;
            let transpose = if let gedk::audio_controls::ControlModel::Remap(m) = &p.model {
                (m.live_output() * 7.).round() as i16
            } else {
                0
            };
            for (j, delta) in [0., 3. + 5. * a, 7. + 5. * a].iter().enumerate() {
                let inv = if j < (b * 2.).round() as usize { 12 } else { 0 };
                add(root + transpose + inv + delta.round() as i16);
            }
        }
        chord
    }
    pub fn next(
        &mut self,
        sample: u64,
        offset: usize,
        rate: f32,
        bar: usize,
        p: &Patch,
    ) -> Option<Press> {
        let mut press = self.current()?;
        if self.arp == 0 {
            return None;
        }
        let ticks = [4., 2., 1.5, 1., 0.75, 2. / 3., 0.5, 1. / 3., 0.25][self.division];
        let period = if self.arp == 2 {
            (bar as f64 * ticks / 4.).ceil() as u64
        } else {
            (rate as f64 * 0.1 * (0.1 + 5. - 5. * self.speed)).ceil() as u64
        };
        let due = self.due.get_or_insert_with(|| {
            if self.arp == 2 {
                let snap = period.min((bar / 4) as u64);
                sample + snap - (offset as u64 % snap)
            } else {
                sample + period
            }
        });
        if sample < *due {
            return None;
        }
        *due = sample + period;
        let chord = self.chord(press.key, p);
        if chord.count == 0 {
            return None;
        }
        press.key = chord.keys[self.cursor % chord.count];
        self.cursor = (self.cursor + 1) % chord.count;
        Some(press)
    }
}

#[derive(Clone, Copy)]
struct Lane {
    active: bool,
    steps: u8,
    beats: u8,
    notes: [u8; 16],
    levels: [u8; 16],
    enabled: [bool; 16],
    due: u64,
    step: usize,
    period: u64,
}
impl Default for Lane {
    fn default() -> Self {
        Self {
            active: false,
            steps: 4,
            beats: 4,
            notes: [60; 16],
            levels: [127; 16],
            enabled: [true; 16],
            due: 0,
            step: 0,
            period: 1,
        }
    }
}
impl Lane {
    fn sync(&mut self, time: u64, beat: u64) {
        let count = self.steps as u64;
        let length = self.beats as u64 * beat;
        self.period = (length / count).max(1);
        let progress = time % length;
        let next = (progress * count).div_ceil(length);
        self.due = time - progress + next * self.period;
        self.step = next as usize % self.steps as usize;
        if self.due < time {
            self.advance();
        }
    }
    fn advance(&mut self) {
        self.due += self.period;
        self.step = (self.step + 1) % self.steps as usize;
    }
}
/// LondonClockT lanes have independent integer step durations and independent
/// cycle lengths. A lane remains in phase across Atlas's four-beat display wrap.
#[derive(Default)]
pub(crate) struct Clock {
    lanes: [Lane; 16],
    selected: usize,
    step: usize,
    beat: u64,
    time: u64,
    pub custom: bool,
}
impl Clock {
    pub fn update(&mut self, rate: f32, bpm: f32) {
        self.beat = (rate as f64 * 60. / bpm as f64).floor() as u64;
        for lane in &mut self.lanes {
            lane.sync(self.time, self.beat);
        }
    }
    pub fn reset(&mut self) {
        self.time = 0;
        for lane in &mut self.lanes {
            lane.sync(0, self.beat.max(1));
        }
    }
    pub fn control(&mut self, cc: u8, v: u8) -> bool {
        let lane = &mut self.lanes[self.selected];
        match cc {
            16 => self.selected = v.min(15) as usize,
            17 => lane.active = v >= 64,
            18 => lane.steps = v.clamp(1, 16),
            19 => lane.beats = v.clamp(1, 16),
            20 => self.step = v.min(15) as usize,
            21 => lane.notes[self.step] = v,
            22 => lane.levels[self.step] = v,
            23 => lane.enabled[self.step] = v >= 64,
            24 => {}
            _ => return false,
        }
        if matches!(cc, 17..=19 | 24) {
            if self.custom {
                lane.sync(self.time, self.beat.max(1));
            } else {
                for lane in &mut self.lanes {
                    lane.sync(self.time, self.beat.max(1));
                }
            }
            self.custom = cc != 24 || v >= 64;
        }
        true
    }
    pub fn tick(&mut self) -> [Option<(u8, u8, usize)>; 16] {
        let mut events = [None; 16];
        if self.custom {
            for (lane, evt) in self.lanes.iter_mut().zip(&mut events) {
                if lane.active && self.time == lane.due {
                    let k = lane.step;
                    if lane.enabled[k] && lane.levels[k] > 0 {
                        *evt = Some((lane.notes[k], lane.levels[k], (lane.period / 4) as usize));
                    }
                    lane.advance();
                }
            }
        }
        self.time += 1;
        events
    }
}

/// GenerativeMIDI's bounded grammar catalogue, including truncation before the terminator.
fn expand(grammar: usize, generations: u8) -> ([u8; 95], usize) {
    let rules: [[&[u8]; 2]; 4] = [
        [b"AB", b"A"],
        [b"AB", b"BA"],
        [b"ABA", b"BBB"],
        [b"A+B", b"A-B"],
    ];
    let mut buf = [0; 95];
    buf[0] = b'A';
    let mut len = 1;
    for _ in 0..generations.min(8) {
        let mut next = [0; 95];
        let mut n = 0;
        for symbol in &buf[..len] {
            let replacement = match symbol {
                b'A' | b'B' => rules[grammar.min(3)][(*symbol - b'A') as usize],
                _ => std::slice::from_ref(symbol),
            };
            let size = replacement.len().min(next.len() - n);
            next[n..n + size].copy_from_slice(&replacement[..size]);
            n += size;
            if n == next.len() {
                break;
            }
        }
        len = n;
        buf = next;
    }
    (buf, len)
}
fn evolve(row: u32, rule: u8) -> u32 {
    let mut next = 0;
    for i in 0..32 {
        let left = (row.rotate_left(1) >> i) & 1;
        let middle = (row >> i) & 1;
        let right = (row.rotate_right(1) >> i) & 1;
        next |= u32::from((rule >> (4 * left + 2 * middle + right)) & 1) << i;
    }
    next
}

pub(crate) struct Orbit {
    pub mode: u8,
    grammar: usize,
    generations: u8,
    interval: i16,
    symbols: [u8; 95],
    len: usize,
    index: usize,
    shift: i16,
    rule: u8,
    seed: u8,
    cell: u8,
    row: u32,
    last: Option<i16>,
    direction: i16,
    run: u8,
    order: u8,
    random: u32,
}
impl Default for Orbit {
    fn default() -> Self {
        let (symbols, len) = expand(0, 4);
        Self {
            mode: 0,
            grammar: 0,
            generations: 4,
            interval: 2,
            symbols,
            len,
            index: 0,
            shift: 0,
            rule: 30,
            seed: 16,
            cell: 16,
            row: 1 << 16,
            last: None,
            direction: 1,
            run: 0,
            order: 2,
            random: 1,
        }
    }
}
impl Orbit {
    pub fn reset(&mut self, p: &Patch) {
        (self.symbols, self.len) = expand(self.grammar, self.generations);
        self.index = 0;
        self.shift = 0;
        self.row = 1 << self.seed;
        self.last = None;
        self.direction = 1;
        self.run = 0;
        self.random = (p.knobs[3] * 65535.) as u32 + 1;
    }
    pub fn control(&mut self, cc: u8, v: u8, p: &Patch) -> bool {
        match cc {
            16 => self.mode = v.min(5),
            17 => self.grammar = v.min(3) as usize,
            18 => self.generations = v.min(6),
            19 => self.interval = v.clamp(1, 12) as i16,
            20 => self.rule = (self.rule & 128) | v,
            21 => self.rule = (self.rule & 127) | ((v >= 64) as u8) * 128,
            22 => self.seed = v.min(31),
            23 => self.cell = v.min(31),
            24 => self.order = v.clamp(1, 4),
            _ => return false,
        }
        self.reset(p);
        true
    }
    pub fn next(&mut self, p: &Patch) -> Option<u8> {
        let lo = p.note as i16;
        let hi = (lo + 5 + (p.knobs[2] * 24.).round() as i16).min(127);
        let center = (lo + hi) / 2;
        let last = self.last.unwrap_or(center);
        let value = match self.mode {
            1 => loop {
                if self.index == self.len {
                    self.index = 0;
                    self.shift = 0;
                }
                let symbol = self.symbols[self.index];
                self.index += 1;
                match symbol {
                    b'A' => break center + self.shift,
                    b'B' => break center + self.shift + self.interval,
                    b'+' => self.shift = (center + self.shift + 12).min(127) - center,
                    b'-' => self.shift = (center + self.shift - 12).max(0) - center,
                    _ => {}
                }
            },
            2 => {
                self.row = evolve(self.row, self.rule);
                let bits = self.row.rotate_right(self.cell as u32);
                if bits & 1 == 0 {
                    return None;
                }
                let weight = (0..32)
                    .filter(|i| (bits >> i) & 1 == 1)
                    .map(|i| i + 1)
                    .sum::<u32>();
                lo + ((weight * (hi - lo) as u32) / 528) as i16
            }
            3 => {
                if (toss(&mut self.random) as f32) < p.knobs[1] * 16777216. {
                    self.run = 0;
                    lo + (toss(&mut self.random) % (hi - lo + 1) as u32) as i16
                } else {
                    if self.run >= self.order {
                        self.direction = -self.direction;
                        self.run = 0;
                    }
                    let next = last + self.direction * self.interval;
                    if next > hi {
                        self.direction = -1;
                        self.run = 0;
                    }
                    if next < lo {
                        self.direction = 1;
                        self.run = 0;
                    }
                    self.run += 1;
                    next
                }
            }
            4 => {
                let dir = if toss(&mut self.random) % 2 == 0 {
                    1
                } else {
                    -1
                };
                last + dir * ((toss(&mut self.random) % 4) as i16)
            }
            _ => return None,
        }
        .clamp(lo, hi);
        self.last = Some(value);
        Some(value as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const INIT: u64 = 0xcbf29ce484222325;
    fn fp(h: &mut u64, b: u8) {
        *h = (*h ^ b as u64).wrapping_mul(1099511628211);
    }
    fn word(h: &mut u64, n: u32) {
        for b in n.to_le_bytes() {
            fp(h, b);
        }
    }

    #[test]
    fn improviser_chord_grouping_and_quantisation() {
        let mut h = INIT;
        for q in [0, 3, 8, 57, 71, 200, 1000, 6000] {
            for i in (1..=48000).step_by(11) {
                word(&mut h, quantise(i, q) as u32);
            }
        }
        assert_eq!(h, 0xb2d3973342deca8e);
        let mut m = Improviser::default();
        let p = Patch {
            note: 57,
            model: gedk::audio_controls::ControlKind::Conditions.initial(),
            knobs: [0.5; 4],
            wave: vec![],
        };
        h = INIT;
        for (key, t) in [(43, 0), (67, 200), (99, 300), (29, 3800), (109, 6400)] {
            let prev = m.pitch.count;
            m.observe([0x90, key, 73], t, 48000., 96000, &p);
            if m.pitch.count != prev {
                let chord = m.pitch.values[prev];
                for k in &chord.keys[..chord.count] {
                    fp(&mut h, *k);
                }
                fp(&mut h, 255);
            }
        }
        assert_eq!(h, 0x70e2bf79782f3c15);
        let mut single = Improviser::default();
        single.observe([0x91, 51, 72], 0, 48000., 96000, &p);
        single.observe([0x81, 51, 20], 3211, 48000., 96000, &p);
        let response = single.tick(6000, 48000., 96000, &p).unwrap();
        assert_eq!(
            (response.chord.keys[0], response.duration, response.velocity),
            (51, 3211, 72)
        );
        single.control(16, 0);
        single.observe([0x91, 90, 77], 8100, 48000., 96000, &p);
        single.commit();
        assert_eq!(single.pitch.count, 1);
    }
    #[test]
    fn prediction_uses_the_longest_observed_context() {
        let mut m = Chain::<u8>::default();
        for v in [36, 90, 51, 64, 90, 88, 36, 90] {
            m.observe(v, true);
        }
        let mut seed = 1;
        assert_eq!(m.next(&mut seed, 2, true), Some(51));
        for v in 0..512 {
            m.observe((v % 89) as u8, true);
        }
        assert_eq!(m.count, WINDOW);
        assert_eq!(m.next(&mut seed, 8, true), Some((512 % 89) as u8));
    }
    #[test]
    fn generative_midi_grammar_and_automata() {
        let mut h = INIT;
        for i in 0..4 {
            for g in 0..=8 {
                let (symbols, n) = expand(i, g);
                fp(&mut h, n as u8);
                for b in &symbols[..n] {
                    fp(&mut h, *b);
                }
            }
        }
        assert_eq!(h, 0xfef99271aafb8853);
        h = INIT;
        for r in 0..=255 {
            let mut row = 1 << 16;
            for _ in 0..32 {
                row = evolve(row, r);
                word(&mut h, row);
            }
        }
        assert_eq!(h, 0xc30f5f949e1562ab);
    }
    #[test]
    fn london_clock_note_events() {
        let mut h = INIT;
        for beats in [1, 3, 7, 11] {
            for count in [4, 7, 13, 16] {
                let mut clock = Clock::default();
                clock.update(44100., 137.);
                clock.control(17, 127);
                clock.control(18, count);
                clock.control(19, beats);
                for i in 0..count {
                    clock.control(20, i);
                    clock.control(21, 35 + i);
                    clock.control(22, 99 - i);
                    clock.control(23, if i % 3 != 1 { 127 } else { 0 });
                }
                let mut off = None;
                for sample in 0..240000 {
                    if let Some((k, v, len)) = clock.tick()[0] {
                        word(&mut h, sample);
                        fp(&mut h, k);
                        fp(&mut h, v);
                        off = Some((sample + len as u32, k));
                    }
                    if let Some((t, k)) = off
                        && t == sample
                    {
                        word(&mut h, t);
                        fp(&mut h, k);
                        fp(&mut h, 0);
                        off = None;
                    }
                }
            }
        }
        assert_eq!(h, 0x141df2375821e8dd);
    }
}
