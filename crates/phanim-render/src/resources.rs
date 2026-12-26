//! Texture, image and sampler resource store.

use std::collections::HashMap;
use std::path::Path;

use wgpu::{
    AddressMode, CommandEncoderDescriptor, Device, Extent3d, FilterMode, MipmapFilterMode,
    Origin3d, Queue, Sampler, SamplerDescriptor, TexelCopyBufferLayout, TexelCopyTextureInfo,
    Texture, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor, TextureViewDimension,
};

use crate::material::ShaderCaches;
use crate::texture_mips::{TextureMips, level_count};

/// One row of the shared texture-kind table.
///
/// The name, the WGSL type a shader declares and the view dimension of every
/// texture kind live here once. Python reads the same rows through
/// `_phanim.texture_kinds()` instead of keeping its own copy, so adding a kind
/// is a single edit in [`TEXTURE_KINDS`].
pub struct TextureKindSpec {
    /// The name exchanged with Python and the material store.
    pub name: &'static str,
    /// The WGSL type a shader declares for a binding of this kind.
    pub wgsl_type: &'static str,
    /// How the texture view is bound, spelled as wgpu names the dimension.
    pub view_dimension: &'static str,
    /// How the pixels are stored.
    pub format: TextureFormat,
}

/// Every texture kind, in the order the shared table is handed to Python.
///
/// The first row is the default for a shader binding that names no kind.
pub const TEXTURE_KINDS: &[TextureKindSpec] = &[
    TextureKindSpec {
        name: "2d",
        wgsl_type: "texture_2d<f32>",
        view_dimension: "2d",
        format: TextureFormat::Rgba8Unorm,
    },
    TextureKindSpec {
        name: "2d-array",
        wgsl_type: "texture_2d_array<f32>",
        view_dimension: "2d-array",
        format: TextureFormat::Rgba8Unorm,
    },
    // Linear light, which may go far above white
    TextureKindSpec {
        name: "2d-light",
        wgsl_type: "texture_2d<f32>",
        view_dimension: "2d",
        format: TextureFormat::Rgba16Float,
    },
];

/// A texture kind, identified by its row in [`TEXTURE_KINDS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureKind(usize);

impl TextureKind {
    /// The row describing this kind.
    pub fn spec(self) -> &'static TextureKindSpec {
        &TEXTURE_KINDS[self.0]
    }

    /// Look a kind up by the name exchanged with Python and the material store.
    pub fn parse(name: &str) -> Result<Self, String> {
        TEXTURE_KINDS
            .iter()
            .position(|spec| spec.name == name)
            .map(Self)
            .ok_or_else(|| format!("unknown texture kind '{name}'"))
    }

    /// The name this kind is exchanged under.
    pub fn name(self) -> &'static str {
        self.spec().name
    }

    /// The WGSL type a shader declares for a binding of this kind.
    pub fn wgsl_type(self) -> &'static str {
        self.spec().wgsl_type
    }

    /// The wgpu view dimension the texture binding uses.
    pub fn view_dimension(self) -> TextureViewDimension {
        match self.spec().view_dimension {
            "2d-array" => TextureViewDimension::D2Array,
            _ => TextureViewDimension::D2,
        }
    }
}

impl TextureKind {
    fn bytes_per_pixel(self) -> u32 {
        self.spec().format.block_copy_size(None).unwrap_or(4)
    }
}

impl Default for TextureKind {
    /// The kind a shader binding gets when none is named.
    fn default() -> Self {
        Self(0)
    }
}

pub struct GpuTexture {
    pub texture: Texture,
    pub view: TextureView,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub kind: TextureKind,
    pub version: u64,
    pub pixels_len: usize,
    /// Whether every pixel is known to have full alpha.
    pub opaque: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextureUpload {
    pub key: String,
    pub kind: TextureKind,
    pub version: u64,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    /// Whether it is read with smaller levels, see [`ResourceStore::draw_mips`].
    pub mips: bool,
}

pub struct ResourceStore {
    pub textures: HashMap<String, GpuTexture>,
    pub samplers: HashMap<String, Sampler>,
    /// Built when a texture first needs it.
    mips: Option<TextureMips>,
    /// Textures whose smaller levels are out of date. Those which had none before come with the
    /// texture they replace, whose pixels they still lack.
    pending_mips: Vec<(String, Option<Texture>)>,
}

/// Minimum side of the RT hit texture array layers. Larger source textures
/// raise the layer size up to the device limit rather than being dropped.
pub const RT_ATLAS_SIZE: u32 = 2048;
const RT_ATLAS_PADDING: u32 = 2;

/// One packed rectangle inside one RT atlas layer, in pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtAtlasRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Result of packing RT textures into layered atlas pages.
#[derive(Debug, Default)]
struct RtAtlasPlan {
    size: u32,
    layers: u32,
    layout: HashMap<String, RtAtlasRect>,
    slot_layers: HashMap<String, u32>,
    copies: Vec<(String, RtAtlasRect, u32)>,
    skipped: usize,
}

fn plan_rt_atlas(
    sorted: &[(String, u32, u32, u64)],
    max_dimension: u32,
    max_layers: u32,
) -> RtAtlasPlan {
    let max_dimension = max_dimension.max(1);
    let max_layers = max_layers.max(1);
    let required = sorted
        .iter()
        .filter(|(_, width, height, _)| {
            *width > 0 && *height > 0 && *width <= max_dimension && *height <= max_dimension
        })
        .map(|(_, width, height, _)| (*width).max(*height))
        .max()
        .unwrap_or(0);
    let size = RT_ATLAS_SIZE.max(required).min(max_dimension);
    let mut plan = RtAtlasPlan {
        size,
        ..RtAtlasPlan::default()
    };
    let mut layer = 0u32;
    let mut x = 0u32;
    let mut y = 0u32;
    let mut row_height = 0u32;
    let mut used_layer = false;
    for (key, width, height, _version) in sorted {
        let (width, height) = (*width, *height);
        if width == 0 || height == 0 {
            continue;
        }
        if width > size || height > size {
            plan.skipped += 1;
            continue;
        }
        if used_layer {
            if x + width > size {
                x = 0;
                y += row_height;
                row_height = 0;
            }
            if y + height > size {
                layer += 1;
                x = 0;
                y = 0;
                row_height = 0;
            }
        }
        if layer >= max_layers {
            plan.skipped += 1;
            continue;
        }
        let rect = RtAtlasRect {
            x,
            y,
            width,
            height,
        };
        plan.layout.insert(key.clone(), rect);
        plan.slot_layers.insert(key.clone(), layer);
        plan.copies.push((key.clone(), rect, layer));
        used_layer = true;
        x += width + RT_ATLAS_PADDING;
        row_height = row_height.max(height + RT_ATLAS_PADDING);
    }
    plan.layers = plan
        .slot_layers
        .values()
        .copied()
        .max()
        .map_or(0, |last| last + 1);
    plan
}

/// Shared atlas of every texture used by RT hit shading. A linear RGBA8
/// texture array holds copies of the source textures, one page per layer; the
/// hit shader applies wrap modes itself and samples the atlas with an explicit
/// level. Layers grow with the number of textures, and the layer side grows
/// when a source texture is larger than the 2048 default.
pub struct RtAtlas {
    pub texture: Option<Texture>,
    pub view: Option<TextureView>,
    pub size: u32,
    pub layers: u32,
    signature: String,
    layout: HashMap<String, RtAtlasRect>,
    slot_layers: HashMap<String, u32>,
    pending_copies: Vec<(String, RtAtlasRect, u32)>,
    warned: bool,
}

impl Default for RtAtlas {
    fn default() -> Self {
        Self::new()
    }
}

impl RtAtlas {
    pub fn new() -> Self {
        Self {
            texture: None,
            view: None,
            size: RT_ATLAS_SIZE,
            layers: 0,
            signature: String::new(),
            layout: HashMap::new(),
            slot_layers: HashMap::new(),
            pending_copies: Vec::new(),
            warned: false,
        }
    }

    /// Lay out the given textures and recreate the atlas when their set,
    /// versions or sizes changed. Returns whether the atlas was rebuilt.
    pub fn prepare(
        &mut self,
        device: &Device,
        entries: &[(String, u32, u32, u64)],
        max_dimension: u32,
    ) -> bool {
        let mut sorted: Vec<(String, u32, u32, u64)> = entries.to_vec();
        sorted.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });
        sorted.dedup_by(|a, b| a.0 == b.0);
        let signature = sorted
            .iter()
            .map(|(key, width, height, version)| format!("{key}@{version}:{width}x{height}"))
            .collect::<Vec<_>>()
            .join(";");
        if signature == self.signature && (self.texture.is_some() || sorted.is_empty()) {
            return false;
        }
        let plan = plan_rt_atlas(
            &sorted,
            max_dimension,
            device.limits().max_texture_array_layers,
        );
        self.size = plan.size;
        self.layers = plan.layers.max(1);
        let size = self.size;
        let layers = self.layers;
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("phanim rt atlas"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: Some(TextureViewDimension::D2Array),
        });
        let view = texture.create_view(&TextureViewDescriptor {
            label: Some("phanim rt atlas view"),
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        if plan.skipped > 0 && !self.warned {
            self.warned = true;
            eprintln!(
                "[phanim] RT texture atlas ({size}x{size}, {layers} layer(s)) is full: \
                 {} texture(s) left out of ray-traced hit shading",
                plan.skipped
            );
        } else if plan.skipped == 0 {
            self.warned = false;
        }
        self.texture = Some(texture);
        self.view = Some(view);
        self.signature = signature;
        self.layout = plan.layout;
        self.slot_layers = plan.slot_layers;
        self.pending_copies = plan.copies;
        true
    }

    /// Copy the packed source textures into the atlas. Copies are queued only
    /// on the frame the atlas was rebuilt.
    pub fn encode_copies(&mut self, encoder: &mut wgpu::CommandEncoder, resources: &ResourceStore) {
        let Some(target) = self.texture.as_ref() else {
            return;
        };
        for (key, rect, layer) in self.pending_copies.drain(..) {
            let Some(source) = resources.textures.get(&key) else {
                continue;
            };
            encoder.copy_texture_to_texture(
                TexelCopyTextureInfo {
                    texture: &source.texture,
                    mip_level: 0,
                    origin: Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                TexelCopyTextureInfo {
                    texture: target,
                    mip_level: 0,
                    origin: Origin3d {
                        x: rect.x,
                        y: rect.y,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                Extent3d {
                    width: rect.width,
                    height: rect.height,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Normalized atlas rectangle (min u, min v, width, height) for a key.
    pub fn rect_uv(&self, key: &str) -> Option<[f32; 4]> {
        let rect = self.layout.get(key)?;
        let size = self.size as f32;
        Some([
            rect.x as f32 / size,
            rect.y as f32 / size,
            rect.width as f32 / size,
            rect.height as f32 / size,
        ])
    }

    /// Array layer of a packed texture.
    pub fn layer(&self, key: &str) -> Option<u32> {
        self.slot_layers.get(key).copied()
    }
}

impl Default for ResourceStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ResourceStore {
    pub fn new() -> Self {
        Self {
            textures: HashMap::new(),
            samplers: HashMap::new(),
            mips: None,
            pending_mips: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.textures.clear();
        self.pending_mips.clear();
    }

    pub fn sampler_key(filter: &str, wrap: &str, mips: bool) -> String {
        format!("{filter}|{wrap}|{mips}")
    }

    fn address_mode(mode: &str) -> Result<AddressMode, String> {
        match mode {
            "clamp" => Ok(AddressMode::ClampToEdge),
            "repeat" => Ok(AddressMode::Repeat),
            "mirror" => Ok(AddressMode::MirrorRepeat),
            other => Err(format!(
                "No such texture wrap mode {other:?}, expected 'clamp', 'repeat' or 'mirror'"
            )),
        }
    }

    pub fn sampler(
        &mut self,
        device: &Device,
        filter: &str,
        wrap: &str,
        mips: bool,
    ) -> Result<Sampler, String> {
        let key = Self::sampler_key(filter, wrap, mips);
        if let Some(sampler) = self.samplers.get(&key) {
            return Ok(sampler.clone());
        }
        let mode = match filter {
            "linear" => FilterMode::Linear,
            "nearest" => FilterMode::Nearest,
            other => {
                return Err(format!(
                    "No such texture filter {other:?}, expected one of 'linear', 'nearest'"
                ));
            }
        };
        let (wrap_u, wrap_v) = wrap.split_once(',').unwrap_or((wrap, wrap));
        let address_u = Self::address_mode(wrap_u.trim())?;
        let address_v = Self::address_mode(wrap_v.trim())?;
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("phanim sampler"),
            address_mode_u: address_u,
            address_mode_v: address_v,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: mode,
            min_filter: mode,
            mipmap_filter: if mips {
                MipmapFilterMode::Linear
            } else {
                MipmapFilterMode::Nearest
            },
            lod_min_clamp: 0.0,
            // Another drawing may have asked for the smaller levels of the same texture
            lod_max_clamp: if mips { 32.0 } else { 0.0 },
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        self.samplers.insert(key, sampler.clone());
        Ok(sampler)
    }

    /// Ensure a texture exists. Pixels are uploaded when supplied, or when the
    /// texture is new and pixels are required.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_texture(
        &mut self,
        device: &Device,
        queue: &Queue,
        upload: &TextureUpload,
        pixels: Option<&[u8]>,
    ) -> Result<&GpuTexture, String> {
        let pixel_size = upload.kind.bytes_per_pixel();
        let needed = upload.width as usize
            * upload.height as usize
            * upload.layers as usize
            * pixel_size as usize;
        let mips = upload.mips && level_count(upload.width, upload.height) > 1;
        let recreate = match self.textures.get(&upload.key) {
            Some(tex) => {
                tex.kind != upload.kind
                    || tex.width != upload.width
                    || tex.height != upload.height
                    || tex.layers != upload.layers
            }
            None => true,
        };
        let without_mips = self
            .textures
            .get(&upload.key)
            .filter(|tex| !recreate && mips && tex.texture.mip_level_count() == 1)
            .map(|tex| (tex.texture.clone(), tex.version, tex.pixels_len, tex.opaque));
        if recreate || without_mips.is_some() {
            let most = device.limits().max_texture_dimension_2d;
            if upload.width.max(upload.height) > most {
                return Err(format!(
                    "an image of {}x{} pixels is too large, this GPU allows {most} along a side",
                    upload.width, upload.height,
                ));
            }
            let texture = device.create_texture(&TextureDescriptor {
                label: Some("phanim texture"),
                size: Extent3d {
                    width: upload.width.max(1),
                    height: upload.height.max(1),
                    depth_or_array_layers: upload.layers.max(1),
                },
                mip_level_count: if mips {
                    level_count(upload.width, upload.height)
                } else {
                    1
                },
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: upload.kind.spec().format,
                usage: TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::COPY_SRC
                    | if mips {
                        TextureUsages::RENDER_ATTACHMENT
                    } else {
                        TextureUsages::empty()
                    },
                view_formats: &[],
                texture_binding_view_dimension: Some(upload.kind.view_dimension()),
            });
            let view = texture.create_view(&TextureViewDescriptor {
                label: Some("phanim texture view"),
                dimension: Some(upload.kind.view_dimension()),
                ..Default::default()
            });
            let (old, version, pixels_len, opaque) = match without_mips {
                Some((old, version, pixels_len, opaque)) => {
                    (Some(old), version, pixels_len, opaque)
                }
                None => (None, upload.version, 0, false),
            };
            if old.is_some() {
                self.pending_mips.push((upload.key.clone(), old));
            }
            let entry = GpuTexture {
                texture,
                view,
                width: upload.width,
                height: upload.height,
                layers: upload.layers,
                kind: upload.kind,
                version,
                pixels_len,
                opaque,
            };
            self.textures.insert(upload.key.clone(), entry);
        }
        let entry = self
            .textures
            .get_mut(&upload.key)
            .ok_or_else(|| "texture disappeared".to_string())?;
        // A new version for the same shape reuses the GPU texture and view and
        // only rewrites the pixels, so bind groups that hold the view stay valid.
        let version_changed = entry.version != upload.version;
        if recreate || version_changed {
            entry.version = upload.version;
        }
        if let Some(bytes) = pixels {
            if bytes.len() != needed {
                return Err(format!(
                    "texture '{}' got {} pixels bytes, expected {needed} for {}x{}x{}",
                    upload.key,
                    bytes.len(),
                    upload.width,
                    upload.height,
                    upload.layers
                ));
            }
            if recreate || version_changed || entry.pixels_len == 0 {
                queue.write_texture(
                    TexelCopyTextureInfo {
                        texture: &entry.texture,
                        mip_level: 0,
                        origin: Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytes,
                    TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(pixel_size * upload.width),
                        rows_per_image: Some(upload.height),
                    },
                    Extent3d {
                        width: upload.width,
                        height: upload.height,
                        depth_or_array_layers: upload.layers,
                    },
                );
                entry.pixels_len = bytes.len();
                if entry.texture.mip_level_count() > 1 {
                    // Replaces a copy of older pixels, which would undo this one
                    self.pending_mips.retain(|(key, _)| *key != upload.key);
                    self.pending_mips.push((upload.key.clone(), None));
                }
                // Only the ray-tracing atlas asks, and it takes this kind only.
                entry.opaque = upload.kind == TextureKind::default() && alpha_is_full(bytes);
            }
        } else if entry.pixels_len == 0 {
            return Err(format!(
                "texture '{}' was not given pixels on its first upload",
                upload.key
            ));
        }
        Ok(entry)
    }

    /// Draw the smaller levels of textures that got new pixels, before a frame reads them.
    pub fn draw_mips(
        &mut self,
        device: &Device,
        queue: &Queue,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
    ) -> Result<(), String> {
        if self.pending_mips.is_empty() {
            return Ok(());
        }
        if self.mips.is_none() {
            let format = TextureKind::default().spec().format;
            self.mips = Some(TextureMips::new(device, shader_dir, caches, format)?);
        }
        let mips = self.mips.as_ref().unwrap();
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("phanim texture levels"),
        });
        for (key, old) in self.pending_mips.drain(..) {
            let Some(GpuTexture { texture, .. }) = self.textures.get(&key) else {
                continue;
            };
            if let Some(old) = old {
                encoder.copy_texture_to_texture(
                    old.as_image_copy(),
                    texture.as_image_copy(),
                    old.size(),
                );
            }
            mips.encode(device, &mut encoder, texture);
        }
        queue.submit([encoder.finish()]);
        Ok(())
    }

    pub fn remove_unused(
        &mut self,
        active_keys: &std::collections::HashSet<String>,
    ) -> Vec<String> {
        let mut evicted: Vec<String> = self
            .textures
            .keys()
            .filter(|key| !active_keys.contains(*key) && key.starts_with("unique:"))
            .cloned()
            .collect();
        for key in &evicted {
            self.textures.remove(key);
        }
        evicted.sort();
        evicted
    }
}

/// Whether every RGBA8 pixel has full alpha. It has no early exit, so that the
/// compiler can vectorize it.
fn alpha_is_full(pixels: &[u8]) -> bool {
    pixels
        .chunks_exact(4)
        .fold(u8::MAX, |alpha, pixel| alpha & pixel[3])
        == u8::MAX
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_faded_pixel_makes_a_texture_not_opaque() {
        let mut pixels = [0u8, 0, 0, 255].repeat(9);
        assert!(alpha_is_full(&pixels));
        pixels[4 * 5 + 3] = 254;
        assert!(!alpha_is_full(&pixels));
    }

    #[test]
    fn texture_kinds_are_unique_and_round_trip() {
        let mut names = std::collections::HashSet::new();
        for (index, spec) in TEXTURE_KINDS.iter().enumerate() {
            assert!(
                names.insert(spec.name),
                "duplicate texture kind {}",
                spec.name
            );
            let kind = TextureKind::parse(spec.name).unwrap();
            assert_eq!(kind.0, index);
            assert_eq!(kind.name(), spec.name);
            assert_eq!(kind.wgsl_type(), spec.wgsl_type);
        }
        assert!(TextureKind::parse("not-a-kind").is_err());
    }

    #[test]
    fn default_texture_kind_is_the_first_row() {
        assert_eq!(TEXTURE_KINDS[TextureKind::default().0].name, "2d");
    }

    #[test]
    fn rt_atlas_reports_normalized_rectangles() {
        let mut atlas = RtAtlas::new();
        atlas.size = 2048;
        atlas.layout.insert(
            "a".to_string(),
            RtAtlasRect {
                x: 512,
                y: 1024,
                width: 256,
                height: 128,
            },
        );
        atlas.slot_layers.insert("a".to_string(), 2);
        assert_eq!(atlas.rect_uv("a"), Some([0.25, 0.5, 0.125, 0.0625]));
        assert_eq!(atlas.rect_uv("missing"), None);
        assert_eq!(atlas.layer("a"), Some(2));
        assert_eq!(atlas.layer("missing"), None);
    }

    #[test]
    fn rt_atlas_layers_fit_large_textures() {
        let entries: Vec<(String, u32, u32, u64)> = (0..5)
            .map(|index| (format!("t{index}"), 2048, 2048, 1))
            .collect();
        let plan = plan_rt_atlas(&entries, 8192, 256);
        assert_eq!(plan.size, 2048);
        assert_eq!(plan.layers, 5);
        assert_eq!(plan.skipped, 0);
        for index in 0..5 {
            let key = format!("t{index}");
            assert_eq!(plan.layout[&key].width, 2048);
            assert_eq!(plan.slot_layers[&key], index);
        }
    }

    #[test]
    fn rt_atlas_layer_size_grows_and_respects_limits() {
        let entries = vec![
            ("big".to_string(), 3000, 1500, 1),
            ("small".to_string(), 64, 64, 1),
        ];
        let plan = plan_rt_atlas(&entries, 4096, 4);
        assert_eq!(plan.size, 3000);
        assert_eq!(plan.layers, 1);
        assert_eq!(plan.skipped, 0);
        assert_eq!(plan.layout["big"].width, 3000);
        assert_eq!(plan.slot_layers["big"], 0);
        assert_eq!(plan.slot_layers["small"], 0);

        let too_wide = vec![("wide".to_string(), 5000, 100, 1)];
        let wide_plan = plan_rt_atlas(&too_wide, 4096, 4);
        assert_eq!(wide_plan.skipped, 1);
        assert!(wide_plan.layout.is_empty());

        let many: Vec<(String, u32, u32, u64)> = (0..3)
            .map(|index| (format!("p{index}"), 2048, 2048, 1))
            .collect();
        let capped = plan_rt_atlas(&many, 4096, 2);
        assert_eq!(capped.layers, 2);
        assert_eq!(capped.skipped, 1);
    }
}
