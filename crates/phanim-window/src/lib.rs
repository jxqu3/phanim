//! Rust window, input and presentation host for phanim.

pub mod debug_window;
pub mod host;
pub mod input;
pub mod math;
pub mod model;
pub mod overlay;
pub mod presenter;
pub mod scaler;

pub use debug_window::DebugTab;
pub use host::{HostStatus, WindowHost, WindowOptions};
pub use input::{
    HostEvent, logical_size_from_physical, mouse_button_code, translate_key, translate_key_event,
    translate_key_name, translate_modifiers, wheel_units,
};
pub use math::{
    MonitorArea, clamp_monitor_index, default_size, logical_area, position_fraction,
    position_from_string, select_surface_format, select_surface_format_names,
    validate_position_string,
};
pub use model::WindowModel;
pub use overlay::{FsrStatus, InteractiveOverlay, OverlayAction, OverlayState, Toggle};
pub use presenter::{Presenter, WgpuPresenter};
pub use scaler::{FrameScaler, ScalerShaders, Upscaler};
