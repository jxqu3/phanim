//! How the GPU device is chosen and opened, for the renderer and for a preview window,
//! whose device the renderer shares.
//!
//! Two environment variables help to test on more than the machine's best GPU:
//! `PHANIM_GPU_TIER` leaves out what lesser devices lack, see [`GpuTier`], and
//! `PHANIM_GPU_ADAPTER` picks the first adapter whose name contains it.

use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use wgpu::{
    Adapter, Backends, Device, DeviceDescriptor, DeviceLostReason, ExperimentalFeatures, Features,
    Instance, Limits, PowerPreference, Queue, RequestAdapterOptions, Surface,
};

use crate::timing::TIMING_FEATURES;

/// How many textures a shader may read on devices without ray tracing, if the adapter
/// has as many. WebGPU's default of 16 leaves few to the textures of a material.
const SAMPLED_TEXTURES: u32 = 48;

/// How much of an adapter is used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuTier {
    /// All of it.
    #[default]
    Full,
    /// No ray tracing.
    Raster,
    /// Neither ray tracing nor more than WebGPU's default limits.
    Minimum,
}

impl GpuTier {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_lowercase().as_str() {
            "" | "full" => Ok(Self::Full),
            "raster" => Ok(Self::Raster),
            "minimum" => Ok(Self::Minimum),
            other => Err(format!(
                "PHANIM_GPU_TIER is '{other}', but has to be 'full', 'raster' or 'minimum'"
            )),
        }
    }

    /// The features and limits to ask an adapter for that has these ones.
    fn request(self, features: Features, limits: &Limits) -> (Features, Limits) {
        let timing = features & TIMING_FEATURES;
        // Hardware ray queries are an experimental wgpu feature. Without support
        // everything falls back to raster.
        if self == Self::Full && features.contains(Features::EXPERIMENTAL_RAY_QUERY) {
            // The default limits leave the acceleration structure counts at
            // zero, so ray tracing has to ask for the adapter's own limits.
            return (timing | Features::EXPERIMENTAL_RAY_QUERY, limits.clone());
        }
        let mut wanted = Limits::default();
        if self != Self::Minimum {
            wanted.max_sampled_textures_per_shader_stage = limits
                .max_sampled_textures_per_shader_stage
                .min(SAMPLED_TEXTURES)
                .max(wanted.max_sampled_textures_per_shader_stage);
        }
        (timing, wanted)
    }
}

/// The explicit opt-in wgpu requires before a device may request an
/// experimental feature such as `EXPERIMENTAL_RAY_QUERY`.
#[allow(unsafe_code)]
fn experimental_features() -> ExperimentalFeatures {
    // SAFETY: this only acknowledges wgpu's experimental-feature contract.
    // The feature itself is requested solely when the adapter reports it.
    unsafe { ExperimentalFeatures::enabled() }
}

fn variable(name: &str) -> String {
    std::env::var(name).unwrap_or_default()
}

fn adapter_name() -> String {
    variable("PHANIM_GPU_ADAPTER").trim().to_lowercase()
}

/// The adapter with this in its name, or the fastest one, that can draw to the
/// surface if there is one.
fn choose_adapter(
    instance: &Instance,
    surface: Option<&Surface<'_>>,
    name: &str,
) -> Result<Adapter, String> {
    if name.is_empty() {
        return pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: surface,
            ..Default::default()
        }))
        .map_err(|e| format!("failed to request GPU adapter: {e}"));
    }
    let mut adapters = pollster::block_on(instance.enumerate_adapters(Backends::all()));
    // A GPU is listed once for each of its APIs
    let mut names: Vec<String> = adapters.iter().map(|a| a.get_info().name).collect();
    names.sort();
    names.dedup();
    let chosen = adapters.iter().position(|adapter| {
        adapter.get_info().name.to_lowercase().contains(name)
            && surface.is_none_or(|surface| adapter.is_surface_supported(surface))
    });
    match chosen {
        Some(index) => Ok(adapters.swap_remove(index)),
        None => Err(format!(
            "PHANIM_GPU_ADAPTER is '{name}', but the usable GPUs are: {}",
            names.join(", ")
        )),
    }
}

/// The PCI vendor of AMD's GPUs.
const AMD: u32 = 0x1002;

/// A device which is never closed, and what it was opened for.
struct KeptDevice {
    tier: GpuTier,
    adapter_name: String,
    for_window: bool,
    device: Device,
    queue: Queue,
    loss: LossWatch,
}

/// The devices of AMD's GPUs in this process. If one is closed, the driver (24.10.38) takes
/// away memory with which the others find the samples of multisampled textures, and the next
/// one to read such a texture is lost.
///
/// Those of other GPUs are not kept. On an RTX 4060, a few values of a frame differed in their
/// last bit from run to run once renderers had shared a device.
static KEPT_DEVICES: Mutex<Vec<KeptDevice>> = Mutex::new(Vec::new());

/// The device of a renderer without a window. Renderers share it if it has to be kept.
pub fn renderer_device() -> Result<(Device, Queue), String> {
    let tier = GpuTier::parse(&variable("PHANIM_GPU_TIER"))?;
    let name = adapter_name();
    {
        let kept = KEPT_DEVICES.lock().unwrap_or_else(PoisonError::into_inner);
        let usable = kept.iter().find(|kept| {
            !kept.for_window
                && kept.tier == tier
                && kept.adapter_name == name
                && kept.loss.check().is_ok()
        });
        if let Some(kept) = usable {
            return Ok((kept.device.clone(), kept.queue.clone()));
        }
    }
    let instance = Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let (_, device, queue) = open_device(&instance, None)?;
    Ok((device, queue))
}

/// Open a device to draw with.
pub fn open_device(
    instance: &Instance,
    surface: Option<&Surface<'_>>,
) -> Result<(Adapter, Device, Queue), String> {
    let tier = GpuTier::parse(&variable("PHANIM_GPU_TIER"))?;
    let name = adapter_name();
    let adapter = choose_adapter(instance, surface, &name)?;
    let (required_features, required_limits) = tier.request(adapter.features(), &adapter.limits());
    let ray_query = required_features.contains(Features::EXPERIMENTAL_RAY_QUERY);
    let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
        label: Some("phanim"),
        required_features,
        required_limits,
        experimental_features: if ray_query {
            experimental_features()
        } else {
            ExperimentalFeatures::disabled()
        },
        ..Default::default()
    }))
    .map_err(|e| format!("failed to request GPU device: {e}"))?;
    if adapter.get_info().vendor == AMD {
        let mut kept = KEPT_DEVICES.lock().unwrap_or_else(PoisonError::into_inner);
        kept.push(KeptDevice {
            tier,
            adapter_name: name,
            for_window: surface.is_some(),
            device: device.clone(),
            queue: queue.clone(),
            loss: LossWatch::new(&device),
        });
    }
    Ok((adapter, device, queue))
}

/// Notices when a device is lost, after which every call fails without saying why.
#[derive(Clone, Default)]
pub struct LossWatch(Arc<OnceLock<String>>);

impl LossWatch {
    fn new(device: &Device) -> Self {
        let watch = Self::default();
        let seen = watch.0.clone();
        device.set_device_lost_callback(move |reason, message| {
            if reason != DeviceLostReason::Destroyed {
                let _ = seen.set(message);
            }
        });
        watch
    }

    /// The watch of a device, which has only one.
    pub fn of(device: &Device) -> Self {
        let kept = KEPT_DEVICES.lock().unwrap_or_else(PoisonError::into_inner);
        (kept.iter().find(|kept| kept.device == *device))
            .map_or_else(|| Self::new(device), |kept| kept.loss.clone())
    }

    pub fn check(&self) -> Result<(), String> {
        match self.0.get() {
            None => Ok(()),
            Some(message) => Err(format!(
                "the GPU stopped working on this scene and was reset ({message}). This is mostly a \
                 fault of its driver, so try a newer one. PHANIM_GPU_TIER=raster leaves out ray \
                 tracing, and PHANIM_GPU_ADAPTER picks another GPU by its name"
            )),
        }
    }

    /// The reason for an error, which is the loss if there was one.
    pub fn explain(&self, error: String) -> String {
        self.check().err().unwrap_or(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers_ask_for_what_they_promise() {
        let features = TIMING_FEATURES | Features::EXPERIMENTAL_RAY_QUERY;
        let limits = |textures| Limits {
            max_sampled_textures_per_shader_stage: textures,
            ..Default::default()
        };
        let request = |tier: GpuTier, textures| {
            let (features, limits) = tier.request(features, &limits(textures));
            (
                features.contains(Features::EXPERIMENTAL_RAY_QUERY),
                limits.max_sampled_textures_per_shader_stage,
            )
        };
        assert_eq!(request(GpuTier::Full, 1000), (true, 1000));
        assert_eq!(request(GpuTier::Raster, 1000), (false, SAMPLED_TEXTURES));
        assert_eq!(request(GpuTier::Minimum, 1000), (false, 16));
        // Never more than the adapter has
        assert_eq!(request(GpuTier::Raster, 20), (false, 20));
        assert!(GpuTier::parse("rater").is_err());
    }
}
