//! What Python gives the renderer to draw: `Draw`, its textures, and `PostEffect`.
//!
//! Python keeps a `Draw` for as long as a mobject looks the same, so that a frame only has
//! to look at what changed, see `refresh_draws`.

use std::sync::Arc;

use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use phanim_core::storage::{Field, MobjectStore};
use phanim_core::timeline::Blob;
use phanim_render::postprocess::EffectDesc;
use phanim_render::renderer::{DrawInput, Renderer, TextureInput};
use phanim_render::resources::TextureKind;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::storage::store;
use crate::timeline::TimelineNode;

/// Buffers of live mobjects are told apart by counting the writes, recorded ones by the id of
/// their blob. This keeps the two from meeting where a mobject is drawn both ways in turn.
const RECORDED_VERSIONS: u64 = 1 << 62;

/// What the attributes of a mobject say of how it is drawn.
#[pyclass(frozen, module = "phanimlib._phanim")]
pub struct DrawLook {
    depth_test: bool,
    stroke_behind: bool,
    fill_group: Option<u64>,
    sort_to_camera: bool,
    z_index: f64,
    texture_filter: String,
    texture_wrap: String,
}

#[pymethods]
impl DrawLook {
    #[new]
    #[pyo3(signature = (
        *, depth_test, stroke_behind, fill_group, sort_to_camera, z_index, texture_filter,
        texture_wrap
    ))]
    fn new(
        depth_test: bool,
        stroke_behind: bool,
        fill_group: Option<u64>,
        sort_to_camera: bool,
        z_index: f64,
        texture_filter: String,
        texture_wrap: String,
    ) -> Self {
        Self {
            depth_test,
            stroke_behind,
            fill_group,
            sort_to_camera,
            z_index,
            texture_filter,
            texture_wrap,
        }
    }
}

/// A texture of a draw. `pixels` is None if the renderer has this version already.
#[pyclass(frozen, module = "phanimlib._phanim")]
pub struct DrawTexture {
    key: String,
    kind: TextureKind,
    version: u64,
    width: u32,
    height: u32,
    layers: u32,
    pixels: Option<Py<PyArray1<u8>>>,
}

#[pymethods]
impl DrawTexture {
    #[new]
    #[pyo3(signature = (*, key, kind, version, width, height, layers, pixels))]
    fn new(
        key: String,
        kind: &str,
        version: u64,
        width: u32,
        height: u32,
        layers: u32,
        pixels: Option<Py<PyArray1<u8>>>,
    ) -> PyResult<Self> {
        Ok(Self {
            key,
            kind: TextureKind::parse(kind).map_err(PyValueError::new_err)?,
            version,
            width,
            height,
            layers,
            pixels,
        })
    }
}

/// Where the records and uniforms of a draw are, in this order.
enum Source {
    /// In the storage of the engine, under the id of the draw.
    Live,
    /// In the timeline. The node is not kept, since the garbage collector could not see it.
    Recorded([Arc<Blob>; 2]),
    /// In the arrays of a mobject without a handle.
    Copied([Py<PyArray1<u8>>; 2]),
}

/// One mobject to draw.
#[pyclass(module = "phanimlib._phanim")]
pub struct Draw {
    id: u64,
    look: Py<DrawLook>,
    source: Source,
    /// A version never returns with other content.
    #[pyo3(get)]
    data_version: u64,
    #[pyo3(get)]
    uniform_version: u64,
    /// Whether it has no records.
    #[pyo3(get)]
    is_empty: bool,
    material_key: String,
    ray_tracing: bool,
    #[pyo3(set)]
    textures: Vec<Py<DrawTexture>>,
}

#[pymethods]
impl Draw {
    /// A live mobject, as the storage of the engine has it now.
    #[staticmethod]
    fn live(handle: u64, look: Py<DrawLook>) -> PyResult<Self> {
        let mut draw = Self::from_source(handle, look, Source::Live, [0; 2], true);
        draw.refresh(&*store()?);
        Ok(draw)
    }

    /// A mobject as the timeline recorded it.
    #[staticmethod]
    fn recorded(node: &Bound<'_, TimelineNode>, look: Py<DrawLook>) -> Self {
        let node = node.get();
        let blobs = [
            node.shared_blob(Field::Data),
            node.shared_blob(Field::Uniforms),
        ];
        let versions = [&blobs[0], &blobs[1]].map(|blob| RECORDED_VERSIONS + blob.id());
        let is_empty = blobs[0].is_empty();
        Self::from_source(
            node.handle,
            look,
            Source::Recorded(blobs),
            versions,
            is_empty,
        )
    }

    /// A mobject without a handle, such as a read-only copy.
    #[staticmethod]
    #[pyo3(signature = (id, look, *, data, data_version, uniforms, uniform_version))]
    fn copied(
        id: u64,
        look: Py<DrawLook>,
        data: Bound<'_, PyArray1<u8>>,
        data_version: u64,
        uniforms: Bound<'_, PyArray1<u8>>,
        uniform_version: u64,
    ) -> Self {
        let is_empty = data.is_empty();
        let source = Source::Copied([data.unbind(), uniforms.unbind()]);
        Self::from_source(id, look, source, [data_version, uniform_version], is_empty)
    }

    fn set_material(&mut self, key: String, ray_tracing: bool) {
        self.material_key = key;
        self.ray_tracing = ray_tracing;
    }

    /// The same mobject with another material, and without textures.
    fn with_material(&self, py: Python<'_>, key: String) -> Self {
        let source = match &self.source {
            Source::Live => Source::Live,
            Source::Recorded(blobs) => Source::Recorded(blobs.clone()),
            Source::Copied([data, uniforms]) => {
                Source::Copied([data.clone_ref(py), uniforms.clone_ref(py)])
            }
        };
        let versions = [self.data_version, self.uniform_version];
        let look = self.look.clone_ref(py);
        let mut draw = Self::from_source(self.id, look, source, versions, self.is_empty);
        draw.material_key = key;
        draw
    }
}

impl Draw {
    fn from_source(
        id: u64,
        look: Py<DrawLook>,
        source: Source,
        [data_version, uniform_version]: [u64; 2],
        is_empty: bool,
    ) -> Self {
        Self {
            id,
            look,
            source,
            data_version,
            uniform_version,
            is_empty,
            material_key: String::new(),
            ray_tracing: false,
            textures: Vec::new(),
        }
    }

    /// Look at the storage again. Returns whether the uniforms were written to, and whether
    /// it got its first records or lost its last ones.
    fn refresh(&mut self, store: &MobjectStore) -> (bool, bool) {
        if !matches!(self.source, Source::Live) {
            return (false, false);
        }
        let data_version = store.version(self.id, Field::Data).unwrap_or(0);
        let uniform_version = store.version(self.id, Field::Uniforms).unwrap_or(0);
        let is_empty = store
            .field_bytes(self.id, Field::Data)
            .is_none_or(<[u8]>::is_empty);
        let changed = (
            uniform_version != self.uniform_version,
            is_empty != self.is_empty,
        );
        self.data_version = data_version;
        self.uniform_version = uniform_version;
        self.is_empty = is_empty;
        changed
    }

    fn bytes(&self, py: Python<'_>, field: Field) -> PyResult<Option<Buffer>> {
        Ok(match &self.source {
            Source::Live => {
                (store()?.field_bytes(self.id, field)).map(|bytes| Buffer::Copied(bytes.to_vec()))
            }
            Source::Recorded(blobs) => Some(Buffer::Recorded(blobs[field as usize].read()?)),
            Source::Copied(arrays) => Some(Buffer::Copied(copy(arrays[field as usize].bind(py))?)),
        })
    }
}

/// Bring the draws of live mobjects up to date with the storage of the engine. Returns the
/// indices of those whose uniforms were written to, and whether any of them got its first
/// records or lost its last ones.
#[pyfunction]
pub fn refresh_draws(draws: &Bound<'_, PyList>) -> PyResult<(Vec<usize>, bool)> {
    let store = store()?;
    let mut written = Vec::new();
    let mut appeared = false;
    for (index, draw) in draws.iter().enumerate() {
        let (uniforms, records) = draw.cast::<Draw>()?.try_borrow_mut()?.refresh(&store);
        if uniforms {
            written.push(index);
        }
        appeared |= records;
    }
    Ok((written, appeared))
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

fn copy(array: &Bound<'_, PyArray1<u8>>) -> PyResult<Vec<u8>> {
    let array = array.readonly();
    let bytes = array
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("byte payload must be contiguous: {e}")))?;
    Ok(bytes.to_vec())
}

/// A draw with the bytes that the renderer does not have yet.
pub struct ReadDraw<'py> {
    draw: PyRef<'py, Draw>,
    data: Option<Buffer>,
    uniforms: Option<Buffer>,
    /// The pixels of each of its textures.
    pixels: Vec<Option<Vec<u8>>>,
}

impl<'py> ReadDraw<'py> {
    fn new(draw: PyRef<'py, Draw>, wants_data: bool, wants_uniforms: bool) -> PyResult<Self> {
        let py = draw.py();
        let read = |field, wanted: bool| {
            if wanted {
                draw.bytes(py, field)
            } else {
                Ok(None)
            }
        };
        let data = read(Field::Data, wants_data)?;
        let uniforms = read(Field::Uniforms, wants_uniforms)?;
        let pixels = (draw.textures.iter())
            .map(|texture| {
                let pixels = texture.get().pixels.as_ref();
                pixels.map(|pixels| copy(pixels.bind(py))).transpose()
            })
            .collect::<PyResult<_>>()?;
        Ok(Self {
            draw,
            data,
            uniforms,
            pixels,
        })
    }

    /// A sky as light, of which only the uniforms and the textures matter.
    pub fn sky(draw: PyRef<'py, Draw>) -> PyResult<Self> {
        Self::new(draw, false, true)
    }

    pub fn list(draws: &Bound<'py, PyList>, renderer: &Renderer) -> PyResult<Vec<Self>> {
        (draws.iter())
            .map(|draw| {
                let draw = draw.cast::<Draw>()?.try_borrow()?;
                // A new material may have records of another size under the same version
                let held = (renderer.held_versions(draw.id))
                    .filter(|(material_key, ..)| *material_key == draw.material_key);
                let wants_data = held.is_none_or(|(_, data, _)| data != draw.data_version);
                let wants_uniforms =
                    held.is_none_or(|(.., uniforms)| uniforms != draw.uniform_version);
                Self::new(draw, wants_data, wants_uniforms)
            })
            .collect()
    }

    pub fn material_key(&self) -> &str {
        &self.draw.material_key
    }

    pub fn texture_filter(&self) -> &str {
        &self.draw.look.get().texture_filter
    }

    pub fn texture_wrap(&self) -> &str {
        &self.draw.look.get().texture_wrap
    }

    pub fn uniforms(&self) -> Option<&[u8]> {
        self.uniforms.as_ref().map(Buffer::bytes)
    }

    pub fn textures(&self) -> Vec<TextureInput<'_>> {
        (self.draw.textures.iter().zip(&self.pixels))
            .map(|(texture, pixels)| {
                let texture = texture.get();
                TextureInput {
                    key: &texture.key,
                    kind: texture.kind,
                    version: texture.version,
                    width: texture.width,
                    height: texture.height,
                    layers: texture.layers,
                    pixels: pixels.as_deref(),
                }
            })
            .collect()
    }

    pub fn input(&self) -> DrawInput<'_> {
        let look = self.draw.look.get();
        DrawInput {
            id: self.draw.id,
            material_key: self.material_key(),
            data: self.data.as_ref().map(Buffer::bytes),
            data_version: self.draw.data_version,
            uniforms: self.uniforms(),
            uniform_version: self.draw.uniform_version,
            depth_test: look.depth_test,
            stroke_behind: look.stroke_behind,
            fill_group: look.fill_group,
            sort_to_camera: look.sort_to_camera,
            z_index: look.z_index,
            texture_filter: self.texture_filter(),
            texture_wrap: self.texture_wrap(),
            textures: self.textures(),
            ray_tracing: self.draw.ray_tracing,
        }
    }
}

/// A post-processing effect with its settings.
#[pyclass(frozen, eq, module = "phanimlib._phanim")]
#[derive(PartialEq)]
pub struct PostEffect(EffectDesc);

#[pymethods]
impl PostEffect {
    #[staticmethod]
    #[pyo3(signature = (*, intensity, threshold, radius, resolution_scale))]
    fn bloom(intensity: f32, threshold: f32, radius: f32, resolution_scale: u32) -> Self {
        Self(EffectDesc::Bloom {
            intensity,
            threshold,
            radius,
            resolution_scale,
        })
    }

    /// The denoiser of ray-traced frames.
    #[staticmethod]
    #[pyo3(signature = (*, strength, levels, noise_sigma, firefly_clamp))]
    fn denoise(strength: f32, levels: u32, noise_sigma: f32, firefly_clamp: bool) -> Self {
        Self(EffectDesc::RtAtrous {
            strength,
            levels,
            noise_sigma,
            firefly_clamp,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (*, wgsl_code, helper_functions, params, linear))]
    fn shader(wgsl_code: String, helper_functions: String, params: [f32; 4], linear: bool) -> Self {
        Self(EffectDesc::Shader {
            wgsl_code,
            helper_functions,
            params,
            linear,
        })
    }

    fn __repr__(&self) -> String {
        format!("PostEffect({:?})", self.0)
    }
}

impl PostEffect {
    pub fn list(effects: &Bound<'_, PyList>) -> PyResult<Vec<EffectDesc>> {
        (effects.iter())
            .map(|effect| match effect.cast::<Self>() {
                Ok(effect) => Ok(effect.get().0.clone()),
                Err(_) => Err(PyTypeError::new_err("effects must be PostEffects")),
            })
            .collect()
    }
}
