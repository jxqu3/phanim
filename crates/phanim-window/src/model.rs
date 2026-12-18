//! Pure window state machine shared by the host and automated tests.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowModel {
    pub title: String,
    pub logical_size: (u32, u32),
    pub physical_size: (u32, u32),
    pub hidden: bool,
    pub closed: bool,
    pub undrawn_event: bool,
}

impl WindowModel {
    pub fn new(title: impl Into<String>, size: (u32, u32)) -> Self {
        Self {
            title: title.into(),
            logical_size: size,
            physical_size: size,
            hidden: false,
            closed: false,
            undrawn_event: true,
        }
    }

    pub fn set_title(&mut self, title: impl Into<String>) -> String {
        self.title = title.into();
        self.title.clone()
    }

    pub fn hide(&mut self) {
        self.hidden = true;
    }

    pub fn show(&mut self) {
        self.hidden = false;
    }

    /// Record a resize. A zero-size resize is kept for layout, but presentation
    /// is skipped until the window has a positive drawable again.
    pub fn resize(&mut self, logical: (u32, u32), physical: (u32, u32)) -> bool {
        self.logical_size = logical;
        self.physical_size = physical;
        self.undrawn_event = true;
        self.should_present()
    }

    pub fn should_present(&self) -> bool {
        !self.hidden && !self.closed && self.physical_size.0 > 0 && self.physical_size.1 > 0
    }

    pub fn close(&mut self) {
        self.closed = true;
        self.undrawn_event = true;
    }

    pub fn note_event(&mut self) {
        self.undrawn_event = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_and_lifecycle_transitions() {
        let mut model = WindowModel::new("Scene", (640, 360));
        assert_eq!(model.set_title("Error"), "Error");
        model.hide();
        assert!(!model.should_present());
        model.show();
        assert!(model.should_present());
        model.close();
        assert!(model.closed);
        assert!(!model.should_present());
    }

    #[test]
    fn zero_size_resize_skips_presentation_until_restored() {
        let mut model = WindowModel::new("Scene", (640, 360));
        assert!(!model.resize((0, 0), (0, 0)));
        assert_eq!(model.logical_size, (0, 0));
        assert!(model.resize((640, 360), (1280, 720)));
        assert_eq!(model.physical_size, (1280, 720));
        assert!(model.should_present());
    }
}
