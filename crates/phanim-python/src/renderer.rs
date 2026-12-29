//! PyO3 bindings for the Rust wgpu renderer.

use std::path::PathBuf;
use std::sync::Arc;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use phanim_core::storage::Field;
use phanim_render::environment::EnvironmentInput;
use phanim_render::material::{DrawingKind, MaterialDesc, ModuleSpec};
use phanim_render::postprocess::EffectDesc;
use phanim_render::renderer::{
    DrawInput, FrameInput, Renderer as InnerRenderer, ShadowLight, TextureInput,
};
use phanim_render::resources::TextureKind;
use phanim_render::screen_gi::ScreenGiInput;
use phanim_render::timing::{Section, WhenBusy};
use phanim_render::voxels::{VoxelCube, VoxelInput};
use phanim_window::scaler::{FrameScaler, ScalerShaders, Upscaler};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyBytes};

use crate::bridge::catch_string;
use crate::timeline::TimelineNode;

/// `(group, label, count, bytes)` of what has the same label.
type LabelUse = (&'static str, String, u32, u64);

struct ParsedTexture {
    key: String,
    kind: TextureKind,
    version: u64,
    width: u32,
    height: u32,
    layers: u32,
    pixels: Option<Vec<u8>>,
}

/// The bytes of a buffer: a copy of a live one, or a recorded one, which cannot change.
enum Buffer {
    Copied(Vec<u8>),
    Recorded(Arc<[u8]>),
}

impl Buffer {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Copied(bytes) => bytes,
            Self::Recorded(bytes) => bytes,
        }
    }
}

struct ParsedDraw {
    id: u64,
    material_key: String,
    data: Option<Buffer>,
    data_version: u64,
    uniforms: Option<Buffer>,
    uniform_version: u64,
    depth_test: bool,
    stroke_behind: bool,
    fill_group: Option<u64>,
    sort_to_camera: bool,
    z_index: f64,
    texture_filter: String,
    texture_wrap: String,
    textures: Vec<ParsedTexture>,
    ray_tracing: bool,
}

/// The sky that lights a frame: its material key, uniforms, texture filter, textures and wrap.
struct ParsedEnvironment {
    material_key: String,
    uniforms: Vec<u8>,
    texture_filter: String,
    textures: Vec<ParsedTexture>,
    texture_wrap: String,
}

fn parse_environment(item: &Bound<'_, PyAny>) -> PyResult<Option<ParsedEnvironment>> {
    if item.is_none() {
        return Ok(None);
    }
    Ok(Some(ParsedEnvironment {
        material_key: item.get_item(0)?.extract()?,
        uniforms: optional_bytes(&item.get_item(1)?)?.unwrap_or_default(),
        texture_filter: item.get_item(2)?.extract()?,
        textures: parse_textures(&item.get_item(3)?)?,
        texture_wrap: item.get_item(4)?.extract()?,
    }))
}

fn texture_inputs(textures: &[ParsedTexture]) -> Vec<TextureInput<'_>> {
    textures
        .iter()
        .map(|texture| TextureInput {
            key: &texture.key,
            kind: texture.kind,
            version: texture.version,
            width: texture.width,
            height: texture.height,
            layers: texture.layers,
            pixels: texture.pixels.as_deref(),
        })
        .collect()
}

fn optional_bytes(obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<u8>>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(handle) = obj.extract::<u64>() {
        return crate::storage::field_bytes_for_render(handle, 0);
    }
    let array: PyReadonlyArray1<'_, u8> = obj.extract()?;
    let slice = array
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("byte payload must be contiguous: {e}")))?;
    Ok(Some(slice.to_vec()))
}

/// What to upload for a drawing: None, the handle of a live mobject, the node of a
/// recorded one, or an array of bytes.
fn optional_buffer(obj: &Bound<'_, PyAny>, field: Field) -> PyResult<Option<Buffer>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(node) = obj.cast::<TimelineNode>() {
        return Ok(Some(Buffer::Recorded(node.get().shared_bytes(field)?)));
    }
    let copied = if let Ok(handle) = obj.extract::<u64>() {
        crate::storage::field_bytes_for_render(handle, field as u8)?
    } else {
        optional_bytes(obj)?
    };
    Ok(copied.map(Buffer::Copied))
}

fn parse_textures(list: &Bound<'_, PyAny>) -> PyResult<Vec<ParsedTexture>> {
    let mut textures = Vec::new();
    for item in list.try_iter()? {
        let item = item?;
        let key: String = item.get_item(0)?.extract()?;
        let kind_name: String = item.get_item(1)?.extract()?;
        let kind = TextureKind::parse(&kind_name).map_err(PyValueError::new_err)?;
        let version: u64 = item.get_item(2)?.extract()?;
        let width: u32 = item.get_item(3)?.extract()?;
        let height: u32 = item.get_item(4)?.extract()?;
        let layers: u32 = item.get_item(5)?.extract()?;
        let pixels = optional_bytes(&item.get_item(6)?)?;
        textures.push(ParsedTexture {
            key,
            kind,
            version,
            width,
            height,
            layers,
            pixels,
        });
    }
    Ok(textures)
}

fn parse_draws(list: &Bound<'_, PyAny>) -> PyResult<Vec<ParsedDraw>> {
    let mut draws = Vec::new();
    for item in list.try_iter()? {
        let item = item?;
        let id: u64 = item.get_item(0)?.extract()?;
        let material_key: String = item.get_item(1)?.extract()?;
        let data = optional_buffer(&item.get_item(2)?, Field::Data)?;
        let data_version: u64 = item.get_item(3)?.extract()?;
        let uniforms = optional_buffer(&item.get_item(4)?, Field::Uniforms)?;
        let uniform_version: u64 = item.get_item(5)?.extract()?;
        let depth_test: bool = item.get_item(6)?.extract()?;
        let stroke_behind: bool = item.get_item(7)?.extract()?;
        let fill_group: Option<u64> = item.get_item(8)?.extract()?;
        let sort_to_camera: bool = item.get_item(9)?.extract()?;
        let z_index: f64 = item.get_item(10)?.extract()?;
        let texture_filter: String = item.get_item(11)?.extract()?;
        let textures = parse_textures(&item.get_item(12)?)?;
        let texture_wrap: String = item.get_item(13)?.extract()?;
        let ray_tracing: bool = item.get_item(14)?.extract()?;
        draws.push(ParsedDraw {
            id,
            material_key,
            data,
            data_version,
            uniforms,
            uniform_version,
            depth_test,
            stroke_behind,
            fill_group,
            sort_to_camera,
            z_index,
            texture_filter,
            texture_wrap,
            textures,
            ray_tracing,
        });
    }
    Ok(draws)
}

/// The members of `VoxelCube`, in this order.
type ParsedCube = ([f32; 3], f32, f32, f32, Vec<u8>);

/// What `_voxel_input` in rust_backend.py returns.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct ParsedVoxels {
    cubes: Vec<ParsedCube>,
    center: [f32; 3],
    edge: f32,
    count: u32,
    cones: u32,
    cone_step: u32,
    lamps: u32,
    lamp_cones: u32,
    height: f32,
    bounces: u32,
    intensity: f32,
    ambient: [f32; 3],
    sky_light: f32,
}

impl ParsedVoxels {
    fn input(&self) -> VoxelInput<'_> {
        VoxelInput {
            cubes: self
                .cubes
                .iter()
                .map(|(low, size, reach, share, frame_uniforms)| VoxelCube {
                    low: *low,
                    size: *size,
                    reach: *reach,
                    share: *share,
                    frame_uniforms,
                })
                .collect(),
            center: self.center,
            edge: self.edge,
            count: self.count,
            cones: self.cones,
            cone_step: self.cone_step,
            lamps: self.lamps,
            lamp_cones: self.lamp_cones,
            height: self.height,
            bounces: self.bounces,
            intensity: self.intensity,
            ambient: self.ambient,
            sky_light: self.sky_light,
        }
    }
}

fn parse_effects(list: &Bound<'_, PyAny>) -> PyResult<Vec<EffectDesc>> {
    let mut effects = Vec::new();
    for item in list.try_iter()? {
        let item = item?;
        let kind: String = item.get_item(0)?.extract()?;
        match kind.as_str() {
            "bloom" => {
                let intensity: f32 = item.get_item(1)?.extract()?;
                let threshold: f32 = item.get_item(2)?.extract()?;
                let radius: f32 = item.get_item(3)?.extract()?;
                let resolution_scale: u32 = item.get_item(4)?.extract()?;
                effects.push(EffectDesc::Bloom {
                    intensity,
                    threshold,
                    radius,
                    resolution_scale,
                });
            }
            "rt_atrous" => {
                effects.push(EffectDesc::RtAtrous {
                    strength: item.get_item(1)?.extract()?,
                    levels: item.get_item(2)?.extract()?,
                    noise_sigma: item.get_item(3)?.extract()?,
                    firefly_clamp: item.get_item(4)?.extract()?,
                });
            }
            "shader" => {
                let wgsl_code: String = item.get_item(1)?.extract()?;
                let helper_functions: String = item.get_item(2)?.extract()?;
                let params: (f32, f32, f32, f32) = item.get_item(3)?.extract()?;
                let linear: bool = item.get_item(4)?.extract()?;
                effects.push(EffectDesc::Shader {
                    wgsl_code,
                    helper_functions,
                    params: [params.0, params.1, params.2, params.3],
                    linear,
                });
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown post-processing effect kind '{other}'"
                )));
            }
        }
    }
    Ok(effects)
}

/// Size in bytes of the frame uniform block, which mirrors the Python dtype.
#[pyfunction]
pub fn frame_uniform_size() -> usize {
    phanim_render::pipeline::FRAME_UNIFORM_SIZE
}

/// The shared texture-kind table: (name, WGSL type, view dimension).
#[pyfunction]
pub fn texture_kinds() -> Vec<(&'static str, &'static str, &'static str)> {
    phanim_render::resources::TEXTURE_KINDS
        .iter()
        .map(|spec| (spec.name, spec.wgsl_type, spec.view_dimension))
        .collect()
}

/// Decode a Radiance `.hdr` picture into its width, height and the bytes of
/// half-float RGBA pixels, for textures of the kind `2d-light`.
#[pyfunction]
pub fn decode_radiance<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<(u32, u32, Bound<'py, PyArray1<u8>>)> {
    let picture = catch_string(|| phanim_core::radiance::decode(data))?;
    let bytes: Vec<u8> = picture
        .pixels
        .iter()
        .flat_map(|half| half.to_ne_bytes())
        .collect();
    Ok((picture.width, picture.height, bytes.into_pyarray(py)))
}

#[pyclass(module = "phanimlib._phanim", name = "RustRenderer")]
pub struct RustRenderer {
    inner: InnerRenderer,
    /// Whether the device came from a window, so its output texture can be
    /// presented without a readback.
    shared_device: bool,
}

#[pymethods]
impl RustRenderer {
    #[new]
    #[pyo3(signature = (shader_dir, bundle=true, window=None))]
    fn new(
        shader_dir: String,
        bundle: bool,
        window: Option<&crate::window::RustWindow>,
    ) -> PyResult<Self> {
        let shader_dir = PathBuf::from(shader_dir);
        let inner = match window {
            Some(window) => {
                let host = window.host()?;
                let (device, queue) = catch_string(|| host.render_device())?;
                catch_string(|| InnerRenderer::with_device(shader_dir, bundle, device, queue))?
            }
            None => catch_string(|| InnerRenderer::new(shader_dir, bundle))?,
        };
        Ok(Self {
            inner,
            shared_device: window.is_some(),
        })
    }

    /// Present the last rendered frame directly on the window's device.
    /// Returns false when this renderer does not share that device.
    fn present_to(&self, window: &crate::window::RustWindow) -> PyResult<bool> {
        if !self.shared_device {
            return Ok(false);
        }
        let host = match window.host() {
            Ok(host) => host,
            Err(_) => return Ok(false),
        };
        catch_string(|| host.present_texture(self.inner.output_view()))?;
        Ok(true)
    }

    /// Draw the last rendered frame as a window of the given size would show
    /// it, without a window. Returns the RGBA bytes and, if the device can time
    /// it, the GPU milliseconds. For tests and benchmarks.
    fn preview_scaled<'py>(
        &mut self,
        py: Python<'py>,
        shader_source: String,
        upscale_source: String,
        upscaler: &str,
        upscale_sharpness: f64,
        size: (u32, u32),
    ) -> PyResult<(Bound<'py, PyBytes>, Option<f64>)> {
        let shaders = ScalerShaders {
            present: shader_source,
            upscale: upscale_source,
        };
        let upscaler =
            Upscaler::from_settings(upscaler, upscale_sharpness).map_err(PyValueError::new_err)?;
        let (bytes, ms) = catch_string(|| {
            let format = phanim_render::pipeline::COLOR_FORMAT;
            let mut scaler = FrameScaler::new(self.inner.device(), format, &shaders, upscaler);
            let frame = self.inner.output_view();
            let bind_group = scaler.bind(self.inner.device(), &frame);
            let frame_size = (frame.texture().width(), frame.texture().height());
            self.inner.draw_offscreen(
                size,
                |device, encoder| {
                    scaler.prepare(device, encoder, &bind_group, frame_size, size);
                    scaler
                },
                |scaler, pass| scaler.draw(pass, &bind_group),
            )
        })?;
        Ok((PyBytes::new(py, &bytes), ms))
    }

    /// Whether a frame of this size can be drawn and read back.
    fn frame_fits(&self, width: u32, height: u32) -> bool {
        self.inner.frame_fits(width, height)
    }

    fn new_generation(&mut self) -> PyResult<()> {
        self.inner
            .new_generation()
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }

    /// Whether the GPU device has hardware ray queries enabled.
    fn ray_tracing_supported(&self) -> bool {
        self.inner.ray_tracing_supported()
    }

    /// The name of the GPU this renderer draws with.
    fn adapter_name(&self) -> String {
        self.inner.adapter_name()
    }

    /// The graphics API the GPU is reached through.
    fn backend_name(&self) -> String {
        self.inner.backend_name()
    }

    /// `(pass, draw calls, triangles, vertices)` for each pass of the last frame that draws
    /// mobjects, and whether the commands of the scene were those of an earlier frame.
    fn draw_stats(&self) -> (Vec<(&'static str, u64, u64, u64)>, bool) {
        let stats = self.inner.draw_stats();
        let passes = (stats.passes.iter())
            .map(|(name, count)| (*name, count.draws, count.triangles(), count.vertices))
            .collect();
        (passes, stats.reused_bundle)
    }

    /// How many lamps lit surfaces directly in the last frame.
    fn lamp_count(&self) -> usize {
        self.inner.lamp_count()
    }

    /// What takes up the memory of the GPU: the uses by label, the bytes in use and those
    /// reserved. `None` if the graphics API does not tell.
    fn memory_report(&self) -> Option<(Vec<LabelUse>, u64, u64)> {
        let report = self.inner.memory_report()?;
        let uses = (report.uses.into_iter())
            .map(|part| (part.group, part.label, part.count, part.bytes))
            .collect();
        Some((uses, report.used_bytes, report.reserved_bytes))
    }

    /// Switch per-section GPU timing on or off; returns whether it is on. Without `wait`,
    /// a frame gets no times if those of too many earlier ones are still on their way.
    #[pyo3(signature = (enabled, wait=true))]
    fn set_gpu_timing(&mut self, enabled: bool, wait: bool) -> bool {
        let busy = if wait { WhenBusy::Wait } else { WhenBusy::Skip };
        self.inner.set_gpu_timing(enabled.then_some(busy))
    }

    /// Switch timing of the stages of a frame on the CPU on or off, see `cpu_timings`.
    fn set_cpu_timing(&mut self, enabled: bool) {
        self.inner.set_cpu_timing(enabled);
    }

    /// The number that `take_gpu_timings` gives the times of the next frame with.
    fn set_frame_number(&mut self, number: u64) {
        self.inner.set_frame_number(number);
    }

    /// `(frame, [(section, milliseconds)])` for each frame whose GPU times have arrived
    /// since the last call. Parts of a section are called `section/part`. Never waits.
    fn take_gpu_timings(&mut self) -> PyResult<Vec<(u64, Vec<Section>)>> {
        catch_string(|| self.inner.take_gpu_timings())
    }

    /// Like `take_gpu_timings`, but give them to the debug window.
    fn send_gpu_timings(&mut self, window: &crate::window::RustWindow) -> PyResult<()> {
        let frames = catch_string(|| self.inner.take_gpu_timings())?;
        if frames.is_empty() {
            return Ok(());
        }
        let host = window.host()?;
        catch_string(|| host.add_gpu_times(frames))
    }

    /// `(stage, milliseconds)` of the last frame on the CPU.
    fn cpu_timings(&self) -> Vec<Section> {
        self.inner.cpu_timings().to_vec()
    }

    /// Wait for the last frame and return `(section, milliseconds)` pairs.
    fn gpu_timings(&mut self) -> PyResult<Vec<Section>> {
        self.inner
            .gpu_timings()
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }

    /// `(instances, blas, triangles, skipped, builds, blas_builds, emitters)` for the last
    /// frame, or `None` when ray tracing is unavailable.
    #[allow(clippy::type_complexity)]
    fn acceleration_info(&self) -> Option<(u32, u32, u64, u32, u64, u64, u32)> {
        self.inner.acceleration_stats().map(|stats| {
            (
                stats.instances,
                stats.blas,
                stats.triangles,
                stats.skipped,
                stats.builds,
                stats.blas_builds,
                stats.emitters,
            )
        })
    }

    fn drop_images(&mut self) {
        self.inner.drop_images();
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (
        key, kind, verts_per_record, vertices, record_size, uniform_size,
        data_layout_json, uniform_layout_json,
        texture_names, texture_kinds, merges, records_between, modules, gi_mask,
        ray_tracing=false
    ))]
    fn register_material(
        &mut self,
        key: String,
        kind: String,
        verts_per_record: u32,
        vertices: Option<u32>,
        record_size: u32,
        uniform_size: u32,
        data_layout_json: String,
        uniform_layout_json: String,
        texture_names: Vec<String>,
        texture_kinds: Vec<String>,
        merges: bool,
        records_between: u32,
        modules: Vec<(String, String, Vec<(String, String)>)>,
        gi_mask: bool,
        ray_tracing: bool,
    ) -> PyResult<()> {
        let kind = DrawingKind::parse(&kind).map_err(PyValueError::new_err)?;
        let modules = modules
            .into_iter()
            .map(|(name, filename, replacements)| ModuleSpec {
                name,
                filename,
                replacements,
            })
            .collect();
        let desc = MaterialDesc {
            key,
            verts_per_record,
            vertices,
            record_size,
            uniform_size,
            data_layout_json,
            uniform_layout_json,
            texture_names,
            texture_kinds,
            kind,
            merges,
            records_between,
            modules,
            gi_mask,
            ray_tracing,
        };
        catch_string(|| self.inner.register_material(desc))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        width, height, samples, background, frame_uniforms, lighting_uniforms,
        lighting_members, environment, effects, draws,
        bundle=true, together=true, shadow_lights=Vec::new(), shadow_resolution=2048,
        screen_gi=None, voxels=None,
        tone_mapping=0, exposure=1.0, history_epoch=None
    ))]
    #[allow(clippy::type_complexity)]
    fn render_frame(
        &mut self,
        width: u32,
        height: u32,
        samples: u32,
        background: (f32, f32, f32, f32),
        frame_uniforms: PyReadonlyArray1<'_, u8>,
        lighting_uniforms: PyReadonlyArray1<'_, u8>,
        lighting_members: &str,
        environment: &Bound<'_, PyAny>,
        effects: &Bound<'_, PyAny>,
        draws: &Bound<'_, PyAny>,
        bundle: bool,
        together: bool,
        shadow_lights: Vec<(usize, Vec<u8>, u64, bool)>,
        shadow_resolution: u32,
        screen_gi: Option<(f32, u32, u32, bool)>,
        voxels: Option<ParsedVoxels>,
        tone_mapping: u32,
        exposure: f32,
        history_epoch: Option<u64>,
    ) -> PyResult<Vec<String>> {
        self.inner.start_laps();
        let frame_slice = frame_uniforms.as_slice().map_err(|e| {
            PyValueError::new_err(format!("frame uniforms must be contiguous: {e}"))
        })?;
        let lighting_slice = lighting_uniforms.as_slice().map_err(|e| {
            PyValueError::new_err(format!("lighting uniforms must be contiguous: {e}"))
        })?;
        let sky = parse_environment(environment)?;
        let parsed_effects = parse_effects(effects)?;
        let parsed_draws = parse_draws(draws)?;
        let mut inputs = Vec::with_capacity(parsed_draws.len());
        for draw in &parsed_draws {
            inputs.push(DrawInput {
                id: draw.id,
                material_key: &draw.material_key,
                data: draw.data.as_ref().map(Buffer::bytes),
                data_version: draw.data_version,
                uniforms: draw.uniforms.as_ref().map(Buffer::bytes),
                uniform_version: draw.uniform_version,
                depth_test: draw.depth_test,
                stroke_behind: draw.stroke_behind,
                fill_group: draw.fill_group,
                sort_to_camera: draw.sort_to_camera,
                z_index: draw.z_index,
                texture_filter: &draw.texture_filter,
                texture_wrap: &draw.texture_wrap,
                textures: texture_inputs(&draw.textures),
                ray_tracing: draw.ray_tracing,
            });
        }
        let frame = FrameInput {
            width,
            height,
            samples,
            background: [background.0, background.1, background.2, background.3],
            frame_uniforms: frame_slice,
            lighting_uniforms: lighting_slice,
            lighting_members,
            environment: sky.as_ref().map(|sky| EnvironmentInput {
                material_key: &sky.material_key,
                uniforms: &sky.uniforms,
                texture_filter: &sky.texture_filter,
                texture_wrap: &sky.texture_wrap,
                textures: texture_inputs(&sky.textures),
            }),
            effects: parsed_effects,
            draws: inputs,
            bundle,
            together,
            shadow_lights: shadow_lights
                .iter()
                .map(|(layer, frame_uniforms, key, soft)| ShadowLight {
                    layer: *layer,
                    frame_uniforms,
                    key: *key,
                    soft: *soft,
                })
                .collect(),
            shadow_resolution,
            screen_gi: screen_gi.map(|(radius, slices, steps, only_screen)| ScreenGiInput {
                only_screen,
                radius,
                slices,
                steps,
            }),
            voxels: voxels.as_ref().map(ParsedVoxels::input),
            tone_mapping,
            exposure,
            history_epoch,
        };
        self.inner.lap("reading inputs");
        catch_string(|| self.inner.render_frame(&frame))
    }

    fn get_frame_bytes<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = catch_string(|| self.inner.get_frame_bytes())?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Whether light can bounce in a voxel volume on this GPU.
    fn voxels_supported(&self) -> bool {
        self.inner.voxels_supported()
    }

    /// Whether surfaces that stay as they are are only drawn into the voxels once. For tests.
    fn keep_voxels(&mut self, keeps: bool) {
        self.inner.keep_voxels(keeps);
    }

    /// How many voxel cubes the last frame filled without drawing all surfaces again.
    fn restored_cubes(&self) -> usize {
        self.inner.restored_cubes()
    }

    /// Bytes on the GPU of the voxel volume, 0 if the last frame had none.
    fn voxel_bytes(&self) -> u64 {
        self.inner.voxel_bytes()
    }

    /// What went wrong in the last frames without stopping them, once.
    fn take_warnings(&mut self) -> Vec<String> {
        self.inner.take_warnings()
    }

    /// `(width, height, bytes)` of a texture of the last frame's motion data or
    /// history, or `None` if the frame had none. For tests.
    fn temporal_buffer<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> PyResult<Option<(u32, u32, Bound<'py, PyBytes>)>> {
        let buffer = catch_string(|| self.inner.temporal_buffer(name))?;
        Ok(buffer.map(|(width, height, bytes)| (width, height, PyBytes::new(py, &bytes))))
    }

    fn create_readback_ring(&mut self, width: u32, height: u32, behind: usize) -> u64 {
        self.inner.create_readback_ring(width, height, behind)
    }

    fn readback_send<'py>(
        &mut self,
        py: Python<'py>,
        id: u64,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let frame = catch_string(|| self.inner.readback_send(id))?;
        Ok(frame.map(|bytes| PyBytes::new(py, &bytes)))
    }

    fn readback_drain<'py>(
        &mut self,
        py: Python<'py>,
        id: u64,
    ) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let frames = catch_string(|| self.inner.readback_drain(id))?;
        Ok(frames.iter().map(|bytes| PyBytes::new(py, bytes)).collect())
    }

    fn drop_readback_ring(&mut self, id: u64) {
        self.inner.drop_readback_ring(id);
    }

    fn drawing_info(&self, id: u64) -> Option<(bool, u32)> {
        self.inner.drawing_info(id)
    }

    fn clear_surface_cache(&mut self) {
        self.inner.clear_surface_cache();
    }
}
