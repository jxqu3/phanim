//! The times of recent frames, as the profiler measured them.

use std::collections::VecDeque;

/// How many frames are kept, 10 seconds at 60 fps.
pub(super) const MAX_FRAMES: usize = 600;

/// A section of the CPU side, named once and then only by its place in the list of names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionName {
    /// The section it is a part of, which always comes earlier.
    pub parent: Option<u32>,
    pub name: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuTime {
    pub section: u32,
    /// With the parts of the section.
    pub ms: f64,
    pub calls: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProfileFrame {
    pub number: u64,
    pub cpu: Vec<CpuTime>,
    /// Empty until the times arrive, and for good if the GPU cannot time.
    /// `"post/bloom"` is the part `bloom` of the section `post`.
    pub gpu: Vec<(&'static str, f64)>,
    /// Filled in by [`History::add`].
    pub(super) roots: Roots,
}

impl ProfileFrame {
    pub fn new(number: u64, cpu: Vec<CpuTime>) -> Self {
        Self {
            number,
            cpu,
            ..Default::default()
        }
    }

    pub(super) fn gpu_ms(&self) -> f64 {
        self.gpu.iter().map(|(_, ms)| ms).sum()
    }

    /// Whether the GPU times of both the scene and the window are there.
    pub(super) fn has_whole_gpu(&self) -> bool {
        let of_window = |(label, _): &(&str, f64)| label.starts_with("present/");
        self.gpu.iter().any(of_window) && !self.gpu.iter().all(of_window)
    }
}

/// The sections that share the time from one picture to the next, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Roots {
    pub playback: f64,
    pub building: f64,
    pub waiting: f64,
}

impl Roots {
    pub fn work(&self) -> f64 {
        self.playback + self.building
    }

    pub fn total(&self) -> f64 {
        self.work() + self.waiting
    }
}

#[derive(Debug, Default)]
pub struct History {
    names: Vec<SectionName>,
    frames: VecDeque<ProfileFrame>,
    /// Whether to keep the frames there are, and add no new ones.
    pub(super) paused: bool,
    /// Counts the changes to the frames.
    pub(super) revision: u64,
}

impl History {
    /// Add a frame, along with the names of the sections it is the first to have.
    pub fn add(&mut self, names: Vec<SectionName>, mut frame: ProfileFrame) {
        // Also while paused, as they are only sent once
        self.names.extend(names);
        if self.paused {
            return;
        }
        for time in &frame.cpu {
            let root = match self.names.get(time.section as usize) {
                Some(SectionName { parent: None, name }) => name.as_str(),
                _ => continue,
            };
            match root {
                "playback" => frame.roots.playback = time.ms,
                "building" => frame.roots.building = time.ms,
                "waiting" => frame.roots.waiting = time.ms,
                _ => {}
            }
        }
        self.revision += 1;
        if self.frames.len() == MAX_FRAMES {
            self.frames.pop_front();
        }
        self.frames.push_back(frame);
    }

    /// Add GPU times to the frame they belong to. They come later than the rest of it, and
    /// in several parts, as the scene and the window are drawn by different code.
    pub fn add_gpu(&mut self, number: u64, times: Vec<(&'static str, f64)>) {
        let late = self.frames.iter_mut().rev();
        if let Some(frame) = late
            .take_while(|frame| frame.number >= number)
            .find(|frame| frame.number == number)
        {
            self.revision += 1;
            // Those of the window may be first to arrive, but it is drawn last
            let is_of_window = |(label, _): &(&str, f64)| label.starts_with("present/");
            if times.iter().any(is_of_window) {
                frame.gpu.extend(times);
            } else {
                let place = frame.gpu.iter().position(is_of_window);
                let place = place.unwrap_or(frame.gpu.len());
                frame.gpu.splice(place..place, times);
            }
        }
    }

    pub fn names(&self) -> &[SectionName] {
        &self.names
    }

    /// The place of the frame with this number, if it is still there.
    pub(super) fn find(&self, number: u64) -> Option<usize> {
        (self
            .frames
            .binary_search_by_key(&number, |frame| frame.number))
        .ok()
    }

    /// The frames from the oldest to the latest.
    pub fn frames(&self) -> &VecDeque<ProfileFrame> {
        &self.frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(number: u64) -> ProfileFrame {
        ProfileFrame::new(number, vec![])
    }

    #[test]
    fn a_paused_history_only_takes_names_and_late_gpu_times() {
        let mut history = History::default();
        let name = |name: &str| SectionName {
            parent: None,
            name: name.into(),
        };
        history.add(vec![name("playback")], frame(1));
        history.paused = true;
        history.add(vec![name("building")], frame(2));
        history.add_gpu(1, vec![("scene", 1.0)]);
        history.paused = false;
        let time = CpuTime {
            section: 1,
            ms: 3.0,
            calls: 0,
        };
        history.add(vec![], ProfileFrame::new(3, vec![time]));
        let numbers: Vec<_> = history.frames().iter().map(|f| f.number).collect();
        assert_eq!(numbers, [1, 3]);
        assert_eq!(history.frames()[0].gpu.len(), 1);
        assert_eq!(history.frames()[1].roots.building, 3.0);
    }

    #[test]
    fn gpu_times_find_their_frame_among_those_that_are_kept() {
        let mut history = History::default();
        // Not every number is there, as after the profiler was off for a while
        for number in (0..2 * MAX_FRAMES as u64 + 2).step_by(2) {
            history.add(vec![], frame(number));
        }
        assert_eq!(history.frames().len(), MAX_FRAMES);
        let (first, last) = (2, 2 * MAX_FRAMES as u64);
        for number in [0, first, 7, last - 4, last, last + 2] {
            history.add_gpu(number, vec![("scene", number as f64)]);
        }
        history.add_gpu(last - 4, vec![("present/screen", 1.0)]);
        let timed: Vec<_> = (history.frames().iter())
            .filter(|frame| !frame.gpu.is_empty())
            .map(|frame| (frame.number, frame.gpu.len(), frame.gpu[0].1))
            .collect();
        assert_eq!(
            timed,
            [
                (first, 1, first as f64),
                (last - 4, 2, (last - 4) as f64),
                (last, 1, last as f64)
            ]
        );
    }
}
