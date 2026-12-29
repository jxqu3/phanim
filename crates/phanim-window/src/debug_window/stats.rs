//! What the tables of the profiler say about a frame and those before it.

use std::ops::RangeInclusive;

use super::history::{History, ProfileFrame, Roots};

/// The time each picture has at the frame rate of the preview (`WINDOW_FPS` in `timeline.py`).
pub(super) const FRAME_MS: f64 = 1000.0 / 60.0;
/// How far back averages reach, and how long rows stay which the last frame does not have.
const AVERAGED_MS: f64 = 1000.0;
/// GPU times come up to 3 frames late, or not at all if the GPU is far behind.
const LATE_FRAMES: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum RowId {
    Cpu(u32),
    /// What the parts of a section leave over.
    Other(u32),
    Gpu(&'static str),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Row {
    pub id: RowId,
    pub parent: Option<RowId>,
    pub name: String,
    /// Whether other rows are parts of this one.
    pub has_parts: bool,
    /// Milliseconds in the frame that is shown, unless it did without.
    pub shown: Option<f64>,
    pub average: f64,
    /// Among all frames that are kept.
    pub worst: f64,
    pub calls: u32,
}

/// The frame that is shown, and those that averages are taken of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Focus {
    pub at: usize,
    first: usize,
}

impl Focus {
    /// `at` has to be the place of a frame.
    pub fn new(history: &History, at: usize) -> Self {
        let mut first = at;
        let mut passed = history.frames()[at].roots.total();
        while first > 0 && passed < AVERAGED_MS {
            first -= 1;
            passed += history.frames()[first].roots.total();
        }
        Self { at, first }
    }

    /// The latest frame, or a bit earlier the latest that has its GPU times.
    pub fn latest(history: &History) -> Option<Self> {
        let frames = history.frames();
        let late = || (0..frames.len()).rev().take(LATE_FRAMES);
        let at = late()
            .find(|&at| frames[at].has_whole_gpu())
            .or_else(|| late().find(|&at| !frames[at].gpu.is_empty()))
            .or(frames.len().checked_sub(1))?;
        Some(Self::new(history, at))
    }

    fn averaged(&self) -> RangeInclusive<usize> {
        self.first..=self.at
    }

    fn averaged_frames<'a>(&self, history: &'a History) -> impl Iterator<Item = &'a ProfileFrame> {
        history.frames().range(self.averaged())
    }

    /// The average of what the time between two pictures went to.
    pub fn average_roots(&self, history: &History) -> Roots {
        let mut sum = Roots::default();
        let mut count = 0.0;
        for frame in self.averaged_frames(history) {
            sum.playback += frame.roots.playback;
            sum.building += frame.roots.building;
            sum.waiting += frame.roots.waiting;
            count += 1.0;
        }
        Roots {
            playback: sum.playback / count,
            building: sum.building / count,
            waiting: sum.waiting / count,
        }
    }

    /// The average time of the GPU, if any frame has it.
    pub fn average_gpu(&self, history: &History) -> Option<f64> {
        let is_timed = timed_frames(history, self);
        let times: Vec<f64> = (self.averaged_frames(history))
            .filter(|frame| is_timed(frame))
            .map(ProfileFrame::gpu_ms)
            .collect();
        (!times.is_empty()).then(|| times.iter().sum::<f64>() / times.len() as f64)
    }
}

/// Which frames count for the GPU: those with all of their times, if any frame has them.
fn timed_frames(history: &History, focus: &Focus) -> fn(&ProfileFrame) -> bool {
    if (focus.averaged_frames(history)).any(ProfileFrame::has_whole_gpu) {
        ProfileFrame::has_whole_gpu
    } else {
        |frame| !frame.gpu.is_empty()
    }
}

/// Adds up one row over the frames.
#[derive(Clone, Copy, Debug, Default)]
struct Sum {
    shown: Option<f64>,
    total: f64,
    worst: f64,
    /// Whether any of the averaged frames has it.
    present: bool,
    calls: u32,
}

impl Sum {
    fn add(&mut self, focus: &Focus, at: usize, ms: f64, calls: u32) {
        self.worst = self.worst.max(ms);
        if focus.averaged().contains(&at) {
            self.total += ms;
            self.present = true;
        }
        if at == focus.at {
            self.shown = Some(ms);
            self.calls = calls;
        }
    }

    fn row(&self, id: RowId, parent: Option<RowId>, name: &str, frames: f64) -> Row {
        Row {
            id,
            parent,
            name: name.into(),
            has_parts: false,
            shown: self.shown,
            average: self.total / frames,
            worst: self.worst,
            calls: self.calls,
        }
    }
}

/// Every section of the averaged frames, in the order they first came in.
pub(super) fn cpu_rows(history: &History, focus: &Focus) -> Vec<Row> {
    let names = history.names();
    let mut sums = vec![Sum::default(); names.len()];
    let mut others = sums.clone();
    let mut in_parts = vec![0.0; names.len()];
    for (at, frame) in history.frames().iter().enumerate() {
        let times = || (frame.cpu.iter()).filter(|time| (time.section as usize) < names.len());
        for time in times() {
            in_parts[time.section as usize] = 0.0;
        }
        for time in times() {
            sums[time.section as usize].add(focus, at, time.ms, time.calls);
            if let Some(parent) = names[time.section as usize].parent {
                in_parts[parent as usize] += time.ms;
            }
        }
        for time in times() {
            let section = time.section as usize;
            others[section].add(focus, at, (time.ms - in_parts[section]).max(0.0), 0);
        }
    }

    let frames = focus.averaged().count() as f64;
    let mut has_parts = vec![false; names.len()];
    for (sum, name) in sums.iter().zip(names) {
        if let (true, Some(parent)) = (sum.present, name.parent) {
            has_parts[parent as usize] = true;
        }
    }
    let mut rows = Vec::new();
    for (section, name) in names.iter().enumerate() {
        let sum = &sums[section];
        if sum.present {
            let id = RowId::Cpu(section as u32);
            let mut row = sum.row(id, name.parent.map(RowId::Cpu), &name.name, frames);
            row.has_parts = has_parts[section];
            rows.push(row);
        }
    }
    // After all others, so that each comes last among the parts
    for (section, other) in others.iter().enumerate() {
        // Below that it would only ever show as 0.00
        if has_parts[section] && other.present && other.worst >= 0.005 {
            let parent = Some(RowId::Cpu(section as u32));
            rows.push(other.row(RowId::Other(section as u32), parent, "other", frames));
        }
    }
    rows
}

/// Every section of the averaged frames, in the order the GPU works on them.
pub(super) fn gpu_rows(history: &History, focus: &Focus) -> Vec<Row> {
    let is_timed = timed_frames(history, focus);
    let mut labels: Vec<&'static str> = Vec::new();
    // Not every frame has all sections, so put new ones behind what they followed
    for frame in (focus.averaged_frames(history)).filter(|frame| is_timed(frame)) {
        let mut next = 0;
        for (label, _) in &frame.gpu {
            let place = find_from(&labels, next, label).unwrap_or_else(|| {
                labels.insert(next, label);
                next
            });
            next = place + 1;
        }
    }

    // Each group right before its first part
    let mut nodes: Vec<(&'static str, Option<&'static str>)> = Vec::new();
    for label in labels {
        let group = label.split_once('/').map(|(group, _)| group);
        if let Some(group) = group
            && !nodes.contains(&(group, None))
        {
            nodes.push((group, None));
        }
        nodes.push((label, group));
    }
    let names: Vec<_> = nodes.iter().map(|(label, _)| *label).collect();
    let groups: Vec<_> = (nodes.iter())
        .map(|(_, group)| group.and_then(|group| names.iter().position(|name| *name == group)))
        .collect();

    let mut sums = vec![Sum::default(); nodes.len()];
    let mut frames: f64 = 0.0;
    for (at, frame) in history.frames().iter().enumerate() {
        if !is_timed(frame) {
            continue;
        }
        if focus.averaged().contains(&at) {
            frames += 1.0;
        }
        let mut times: Vec<Option<f64>> = vec![None; nodes.len()];
        let mut next = 0;
        for (label, ms) in &frame.gpu {
            let Some(node) = find_from(&names, next, label) else {
                continue;
            };
            next = node + 1;
            for node in [Some(node), groups[node]].into_iter().flatten() {
                *times[node].get_or_insert(0.0) += ms;
            }
        }
        for (sum, ms) in sums.iter_mut().zip(times) {
            if let Some(ms) = ms {
                sum.add(focus, at, ms, 1);
            }
        }
    }
    (nodes.iter().zip(&sums))
        .map(|(&(label, group), sum)| {
            let mut row = sum.row(RowId::Gpu(label), group.map(RowId::Gpu), label, frames);
            row.has_parts = nodes.iter().any(|(_, group)| *group == Some(label));
            row
        })
        .collect()
}

/// The place of a label. It is most likely at `from`, as frames have about the same sections.
fn find_from(labels: &[&str], from: usize, label: &str) -> Option<usize> {
    let ahead = labels.iter().skip(from).position(|known| *known == label);
    ahead
        .map(|place| from + place)
        .or_else(|| labels.iter().position(|known| *known == label))
}

/// What keeps the preview from being faster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Limit {
    /// It has the frame rate it aims for.
    Nothing,
    /// It is slower, but neither side has that much to do.
    Waiting,
    Playback,
    Building,
    Gpu,
    /// The CPU has little to do, and the GPU cannot be timed.
    Unknown,
}

impl Limit {
    /// The GPU finishes a frame before the next one is presented, so the work of both adds up.
    pub fn find(roots: &Roots, gpu: Option<f64>) -> Self {
        let work = roots.work();
        // Pictures come a little unevenly also when nothing is slow
        if roots.total() <= 1.1 * FRAME_MS {
            return Self::Nothing;
        }
        match gpu {
            None if work <= FRAME_MS => Self::Unknown,
            Some(gpu) if work + gpu <= FRAME_MS => Self::Waiting,
            Some(gpu) if gpu > work => Self::Gpu,
            _ if roots.building > roots.playback => Self::Building,
            _ => Self::Playback,
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::history::{CpuTime, SectionName};
    use super::*;

    /// A scene with an updater that is slow now and then. Every picture takes 20 ms.
    pub fn example_history(frames: u64) -> History {
        let mut history = History::default();
        let names = [
            (None, "playback"),
            (None, "building"),
            (None, "waiting"),
            (Some(0), "drawing"),
            (Some(1), "updaters"),
            (Some(4), "swarm on Dot"),
            (Some(4), "camera"),
        ];
        let mut news: Vec<_> = (names.iter())
            .map(|&(parent, name)| SectionName {
                parent,
                name: name.into(),
            })
            .collect();
        for number in 0..frames {
            let slow = if number % 50 == 10 { 30.0 } else { 3.0 };
            let mut times = vec![(0, 2.0), (1, slow + 1.0), (2, 17.0 - slow), (3, 1.5)];
            times.extend([(4, slow + 1.0), (5, slow)]);
            if number == 0 {
                times.push((6, 0.5));
            }
            let cpu = (times.into_iter())
                .map(|(section, ms)| CpuTime {
                    section,
                    ms: f64::max(ms, 0.0),
                    calls: section,
                })
                .collect();
            history.add(std::mem::take(&mut news), ProfileFrame::new(number, cpu));
            let mut gpu = vec![("shadow", 1.0), ("scene", 4.0), ("post/bloom", 0.5)];
            if number % 2 == 1 {
                gpu.insert(1, ("sky", 2.0));
            }
            gpu.push(("post/tone curve", 0.25));
            // Either may be first to arrive
            let window = vec![("present/window", 0.125)];
            let parts = if number % 3 == 0 {
                [gpu, window]
            } else {
                [window, gpu]
            };
            for part in parts {
                history.add_gpu(number, part);
            }
        }
        history
    }

    fn find<'a>(rows: &'a [Row], name: &str) -> &'a Row {
        rows.iter().find(|row| row.name == name).expect(name)
    }

    #[test]
    fn rows_have_the_frame_the_last_second_and_the_worst_of_all() {
        let history = example_history(111);
        // Of the slow frames 10, 60 and 110, the last second has only the second. It goes back
        // from frame 109, and 50 pictures take a second.
        let focus = Focus::new(&history, 109);
        let rows = cpu_rows(&history, &focus);
        let updater = find(&rows, "swarm on Dot");
        assert_eq!((updater.shown, updater.worst), (Some(3.0), 30.0));
        let frames = focus.averaged().count() as f64;
        assert!((48.0..=50.0).contains(&frames), "{frames}");
        assert!((updater.average - (3.0 + 27.0 / frames)).abs() < 1e-9);
        assert_eq!(updater.calls, 5);
        // What left the last second has no row anymore
        assert!(rows.iter().all(|row| row.name != "camera"));
        let early = cpu_rows(&history, &Focus::new(&history, 5));
        assert_eq!(find(&early, "camera").shown, None);
        assert!(find(&early, "camera").average > 0.0);
    }

    #[test]
    fn what_the_parts_leave_over_is_shown_as_other() {
        let history = example_history(20);
        let rows = cpu_rows(&history, &Focus::new(&history, 19));
        let others: Vec<_> = (rows.iter())
            .filter(|row| matches!(row.id, RowId::Other(_)))
            .map(|row| (row.parent, row.shown))
            .collect();
        assert_eq!(
            others,
            [
                (Some(RowId::Cpu(0)), Some(0.5)),
                (Some(RowId::Cpu(4)), Some(1.0))
            ]
        );
    }

    #[test]
    fn gpu_sections_keep_their_order_and_parts_add_up() {
        let mut history = example_history(20);
        // The times of the window alone are only a part of a frame
        history.add(vec![], ProfileFrame::new(20, vec![]));
        history.add_gpu(20, vec![("present/window", 9.0)]);
        let focus = Focus::latest(&history).unwrap();
        assert_eq!(focus.at, 19);
        let names = |rows: &[Row]| {
            rows.iter()
                .map(|row| row.name.to_string())
                .collect::<Vec<_>>()
        };
        let expected = [
            "shadow",
            "sky",
            "scene",
            "post",
            "post/bloom",
            "post/tone curve",
            "present",
            "present/window",
        ];
        let rows = gpu_rows(&history, &focus);
        assert_eq!(names(&rows), expected);
        assert_eq!(find(&rows, "post").shown, Some(0.75));
        assert_eq!(find(&rows, "present").worst, 0.125);
        assert!((find(&rows, "sky").average - 1.0).abs() < 1e-9);
        // It has no sky, but keeps the row
        let rows = gpu_rows(&history, &Focus::new(&history, 18));
        assert_eq!(names(&rows), expected);
        assert_eq!(find(&rows, "sky").shown, None);
        assert!((focus.average_gpu(&history).unwrap() - 6.875).abs() < 1e-9);
    }

    #[test]
    fn the_slower_side_limits_a_preview_that_misses_its_frame_rate() {
        let find = |playback, building, waiting, gpu| {
            let roots = Roots {
                playback,
                building,
                waiting,
            };
            Limit::find(&roots, gpu)
        };
        assert_eq!(find(2.0, 0.0, 15.0, Some(12.0)), Limit::Nothing);
        assert_eq!(find(2.0, 0.0, 30.0, Some(4.0)), Limit::Waiting);
        assert_eq!(find(2.0, 0.0, 30.0, Some(28.0)), Limit::Gpu);
        assert_eq!(find(20.0, 3.0, 5.0, Some(8.0)), Limit::Playback);
        assert_eq!(find(3.0, 20.0, 5.0, Some(8.0)), Limit::Building);
        assert_eq!(find(2.0, 0.0, 30.0, None), Limit::Unknown);
        assert_eq!(find(25.0, 0.0, 1.0, None), Limit::Playback);
    }

    #[test]
    fn the_frame_rate_is_that_of_the_preview() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../phanimlib/scene/timeline.py"
        );
        let source = std::fs::read_to_string(path).unwrap();
        let line = source
            .lines()
            .find_map(|line| line.strip_prefix("WINDOW_FPS = "));
        let fps: f64 = line.expect("the constant is there").trim().parse().unwrap();
        assert!((FRAME_MS * fps - 1000.0).abs() < 1e-9);
    }
}
