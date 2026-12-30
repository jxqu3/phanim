//! Rust renderer for phanim, built on wgpu.

pub mod acceleration;
mod brdf_table;
pub mod device;
mod emitters;
pub mod environment;
mod frame;
mod glass;
mod lamps;
pub mod material;
pub mod memory;
pub mod pipeline;
pub mod postprocess;
pub mod readback;
mod reflections;
pub mod renderer;
pub mod resources;
mod rt_atrous;
pub mod screen_gi;
pub(crate) mod screen_shadows;
pub mod shader;
pub mod shadow_mips;
mod shadow_tints;
pub mod shared_buffer;
pub mod surface;
pub mod targets;
mod temporal;
mod texture_mips;
pub mod timing;
mod voxel_keep;
mod voxel_light;
pub mod voxels;

pub use acceleration::*;
pub use device::{GpuTier, open_device};
pub use frame::{DrawCount, DrawStats};
pub use material::*;
pub use memory::{MemoryReport, MemoryUse};
pub use pipeline::*;
pub use postprocess::*;
pub use readback::*;
pub use renderer::*;
pub use resources::*;
pub use screen_gi::ScreenGiInput;
pub use shader::*;
pub use shared_buffer::*;
pub use targets::*;
/// For crates that pass devices and encoders on to this one.
pub use wgpu;

pub use timing::{GpuTimer, Section, TIMING_FEATURES, WhenBusy};
