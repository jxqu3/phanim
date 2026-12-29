//! Input translation from winit events into manim-style event payloads.

use std::collections::HashMap;

use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::keyboard::{Key, ModifiersState, NamedKey, PhysicalKey};

use crate::debug_window::{DebugTab, PageRequest};
use crate::overlay::OverlayAction;

pub fn translate_key_name(key: &str, text: Option<&str>) -> Option<String> {
    let parsed = match key {
        "Enter" => Key::Named(NamedKey::Enter),
        "Escape" => Key::Named(NamedKey::Escape),
        "Space" => Key::Named(NamedKey::Space),
        "F5" => Key::Named(NamedKey::F5),
        "F11" => Key::Named(NamedKey::F11),
        "F12" => Key::Named(NamedKey::F12),
        "Shift" => Key::Named(NamedKey::Shift),
        other => Key::Character(other.into()),
    };
    translate_key(&parsed, text)
}

/// Whether an event asks to open or close the debug window.
pub fn is_debug_key(event: &WindowEvent) -> bool {
    matches!(
        event,
        WindowEvent::KeyboardInput {
            event: KeyEvent {
                logical_key: Key::Named(NamedKey::F12),
                state: ElementState::Pressed,
                repeat: false,
                ..
            },
            ..
        }
    )
}

pub const WHEEL_NOTCH: f64 = 100.0;

#[derive(Clone, Debug, PartialEq)]
pub enum HostEvent {
    PointerMove {
        x: f64,
        y: f64,
        buttons: Vec<u32>,
        modifiers: Vec<String>,
    },
    PointerDown {
        x: f64,
        y: f64,
        button: u32,
        modifiers: Vec<String>,
    },
    PointerUp {
        x: f64,
        y: f64,
        button: u32,
        modifiers: Vec<String>,
    },
    Wheel {
        x: f64,
        y: f64,
        dx: f64,
        dy: f64,
    },
    KeyDown {
        key: String,
        modifiers: Vec<String>,
    },
    KeyUp {
        key: String,
        modifiers: Vec<String>,
    },
    Resize {
        width: u32,
        height: u32,
    },
    /// An overlay widget was used; the timeline handles it.
    OverlayAction(OverlayAction),
    /// What the debug window shows now, or `None` once it is closed.
    DebugView(Option<DebugTab>),
    /// What a tab of the debug window asks for.
    PageRequest(PageRequest),
    /// The overlay consumed an input event; a frame is still needed.
    Wake,
    Close,
}

/// Modifier names used by the existing Python window facade.
pub fn translate_modifiers(modifiers: ModifiersState) -> Vec<String> {
    let mut names = Vec::new();
    if modifiers.shift_key() {
        names.push("Shift".to_string());
    }
    if modifiers.control_key() {
        names.push("Control".to_string());
    }
    if modifiers.alt_key() {
        names.push("Alt".to_string());
    }
    if modifiers.super_key() {
        names.push("Meta".to_string());
    }
    names
}

pub fn mouse_button_code(button: MouseButton) -> u32 {
    match button {
        MouseButton::Left => 0,
        MouseButton::Middle => 1,
        MouseButton::Right => 2,
        MouseButton::Back => 3,
        MouseButton::Forward => 4,
        MouseButton::Other(code) => 100 + code as u32,
    }
}

fn named_key_name(key: NamedKey) -> Option<&'static str> {
    match key {
        NamedKey::Backspace => Some("Backspace"),
        NamedKey::Tab => Some("Tab"),
        NamedKey::Enter => Some("Enter"),
        NamedKey::Escape => Some("Escape"),
        NamedKey::Delete => Some("Delete"),
        NamedKey::ArrowLeft => Some("ArrowLeft"),
        NamedKey::ArrowRight => Some("ArrowRight"),
        NamedKey::ArrowUp => Some("ArrowUp"),
        NamedKey::ArrowDown => Some("ArrowDown"),
        NamedKey::Home => Some("Home"),
        NamedKey::End => Some("End"),
        NamedKey::F5 => Some("F5"),
        NamedKey::F11 => Some("F11"),
        NamedKey::F12 => Some("F12"),
        NamedKey::Shift => Some("Shift"),
        NamedKey::Control => Some("Control"),
        NamedKey::Alt => Some("Alt"),
        NamedKey::Meta => Some("Meta"),
        NamedKey::Space => Some(" "),
        _ => None,
    }
}

/// Map a winit key to the browser-like key name expected by `window.to_key`.
pub fn translate_key(key: &Key, text: Option<&str>) -> Option<String> {
    if let Some(text) = text
        && !text.is_empty()
        && !text.chars().any(|ch| ch.is_control())
    {
        return Some(text.to_string());
    }
    match key {
        Key::Named(named) => named_key_name(*named).map(str::to_string),
        Key::Character(chars) => {
            if chars.is_empty() {
                None
            } else {
                Some(chars.to_string())
            }
        }
        _ => None,
    }
}

pub fn translate_key_event(event: &KeyEvent) -> Option<String> {
    translate_key(&event.logical_key, event.text.as_deref())
}

/// The keys which are down, by the names they were pressed as.
///
/// A key is named by what it types, which changes with shift, so its release has
/// to give the name of its press.
#[derive(Debug, Default)]
pub struct HeldKeys(HashMap<PhysicalKey, String>);

impl HeldKeys {
    /// Note a press. Returns another name the key was held as, which is up now.
    pub fn press(&mut self, code: PhysicalKey, name: &str) -> Option<String> {
        self.0
            .insert(code, name.to_string())
            .filter(|held| held != name)
    }

    /// Note a release. Returns the name to release, `name` if the press was not seen.
    pub fn release(&mut self, code: PhysicalKey, name: Option<String>) -> Option<String> {
        self.0.remove(&code).or(name)
    }
}

/// The mouse buttons whose press went to the scene, which has to get their release
/// as well, wherever the pointer is by then.
#[derive(Debug, Default)]
pub struct SceneButtons(Vec<u32>);

impl SceneButtons {
    /// Note a press. Returns whether the scene gets it.
    pub fn press(&mut self, button: u32, consumed: bool) -> bool {
        self.0.retain(|held| *held != button);
        if !consumed {
            self.0.push(button);
        }
        !consumed
    }

    /// Note a release. Returns whether the scene gets it.
    pub fn release(&mut self, button: u32, consumed: bool) -> bool {
        let count = self.0.len();
        self.0.retain(|held| *held != button);
        self.0.len() < count || !consumed
    }
}

pub fn wheel_units(delta: MouseScrollDelta) -> (f64, f64) {
    // Match the old canvas convention: positive dy means scroll down, so scrolling
    // up gives a negative dy and zooms in.
    match delta {
        MouseScrollDelta::LineDelta(dx, dy) => (dx as f64 * WHEEL_NOTCH, -dy as f64 * WHEEL_NOTCH),
        MouseScrollDelta::PixelDelta(position) => {
            let scale = 100.0 / 50.0;
            (position.x * scale, -position.y * scale)
        }
    }
}

pub fn logical_size_from_physical(size: PhysicalSize<u32>, scale_factor: f64) -> (u32, u32) {
    let scale = if scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    };
    (
        (size.width as f64 / scale).round() as u32,
        (size.height as f64 / scale).round() as u32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use winit::event::Modifiers;
    use winit::keyboard::{KeyCode, ModifiersState, SmolStr};

    #[test]
    fn translates_named_and_character_keys() {
        assert_eq!(
            translate_key(&Key::Named(NamedKey::Enter), None),
            Some("Enter".to_string())
        );
        assert_eq!(
            translate_key(&Key::Named(NamedKey::ArrowRight), None),
            Some("ArrowRight".to_string())
        );
        assert_eq!(
            translate_key(&Key::Character(SmolStr::new("a")), None),
            Some("a".to_string())
        );
        assert_eq!(
            translate_key(&Key::Character(SmolStr::new("A")), Some("A")),
            Some("A".to_string())
        );
        assert_eq!(
            translate_key(&Key::Named(NamedKey::Escape), None),
            Some("Escape".to_string())
        );
    }

    #[test]
    fn a_key_is_released_by_the_name_it_was_pressed_as() {
        let code = PhysicalKey::Code(KeyCode::Digit1);
        let mut held = HeldKeys::default();
        assert_eq!(held.press(code, "!"), None);
        assert_eq!(held.release(code, Some("1".into())), Some("!".into()));
        // Shift is released first, and the key repeats as another one
        held.press(code, "!");
        assert_eq!(held.press(code, "1"), Some("!".into()));
        assert_eq!(held.release(code, Some("1".into())), Some("1".into()));
        assert_eq!(held.release(code, Some("1".into())), Some("1".into()));
    }

    #[test]
    fn a_release_goes_where_its_press_went() {
        let mut buttons = SceneButtons::default();
        assert!(buttons.press(0, false));
        assert!(buttons.release(0, true));
        assert!(!buttons.press(0, true));
        assert!(!buttons.release(0, true));
    }

    #[test]
    fn translates_modifiers_and_buttons() {
        let mods = ModifiersState::SHIFT | ModifiersState::CONTROL;
        assert_eq!(
            translate_modifiers(mods),
            vec!["Shift".to_string(), "Control".to_string()]
        );
        assert_eq!(mouse_button_code(MouseButton::Left), 0);
        assert_eq!(mouse_button_code(MouseButton::Right), 2);
        assert_eq!(Modifiers::default().state(), ModifiersState::empty());
    }

    #[test]
    fn wheel_line_and_pixel_units() {
        assert_eq!(
            wheel_units(MouseScrollDelta::LineDelta(1.0, -2.0)),
            (100.0, 200.0)
        );
        assert_eq!(
            wheel_units(MouseScrollDelta::PixelDelta(
                winit::dpi::PhysicalPosition::new(50.0, -25.0)
            )),
            (100.0, 50.0)
        );
    }

    #[test]
    fn logical_size_rounds_physical_size() {
        assert_eq!(
            logical_size_from_physical(PhysicalSize::new(1280, 720), 2.0),
            (640, 360)
        );
        assert_eq!(
            logical_size_from_physical(PhysicalSize::new(0, 0), 1.5),
            (0, 0)
        );
        assert_eq!(
            translate_key(&Key::Named(NamedKey::Space), None),
            Some(" ".to_string())
        );
    }
}
