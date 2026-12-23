//! Texture, image and sampler resource store.

use std::collections::HashMap;

use wgpu::{
    AddressMode, Device, Extent3d, FilterMode, MipmapFilterMode, Origin3d, Queue, Sampler,
    SamplerDescriptor, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureDescriptor,
    TextureDimension, TextureFormat, TextureUsages, TextureView, TextureViewDescriptor,
    TextureViewDimension,
};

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
}

/// Every texture kind, in the order the shared table is handed to Python.
///
/// The first row is the default for a shader binding that names no kind.
pub const TEXTURE_KINDS: &[TextureKindSpec] = &[
    TextureKindSpec {
        name: "2d",
        wgsl_type: "texture_2d<f32>",
        view_dimension: "2d",
    },
    TextureKindSpec {
        name: "2d-array",
        wgsl_type: "texture_2d_array<f32>",
        view_dimension: "2d-array",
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
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextureUpload {
    pub key: String,
    pub kind: TextureKind,
    pub version: u64,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}

pub struct ResourceStore {
    pub textures: HashMap<String, GpuTexture>,
    pub samplers: HashMap<String, Sampler>,
}

/// Fixed size of the RT hit texture atlas. Source textures larger than this
/// are left out of hit shading rather than rescaled.
pub const RT_ATLAS_SIZE: u32 = 2048;
const RT_ATLAS_PADDING: u32 = 2;

/// One packed rectangle inside the RT atlas, in pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtAtlasRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Shared atlas of every texture used by RT hit shading. One linear RGBA8
/// texture holds copies of the source textures; the hit shader applies wrap
/// modes itself and samples the atlas with an explicit level.
pub struct RtAtlas {
    pub texture: Option<Texture>,
    pub view: Option<TextureView>,
    pub size: u32,
    signature: String,
    layout: HashMap<String, RtAtlasRect>,
    pending_copies: Vec<(String, RtAtlasRect)>,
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
            signature: String::new(),
            layout: HashMap::new(),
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
        self.size = RT_ATLAS_SIZE.min(max_dimension.max(1));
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
        let size = self.size;
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("phanim rt atlas"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        let mut layout = HashMap::new();
        let mut copies = Vec::new();
        let mut x = 0u32;
        let mut y = 0u32;
        let mut row_height = 0u32;
        let mut skipped = 0usize;
        for (key, width, height, _version) in sorted {
            if width == 0 || height == 0 {
                continue;
            }
            if width + RT_ATLAS_PADDING > size || height + RT_ATLAS_PADDING > size {
                skipped += 1;
                continue;
            }
            if x + width > size {
                x = 0;
                y += row_height;
                row_height = 0;
            }
            if y + height > size {
                skipped += 1;
                continue;
            }
            let rect = RtAtlasRect {
                x,
                y,
                width,
                height,
            };
            layout.insert(key.clone(), rect);
            copies.push((key, rect));
            x += width + RT_ATLAS_PADDING;
            row_height = row_height.max(height + RT_ATLAS_PADDING);
        }
        if skipped > 0 && !self.warned {
            self.warned = true;
            eprintln!(
                "[phanim] RT texture atlas ({size}x{size}) is full: {skipped} texture(s) \
                 left out of ray-traced hit shading"
            );
        } else if skipped == 0 {
            self.warned = false;
        }
        self.texture = Some(texture);
        self.view = Some(view);
        self.signature = signature;
        self.layout = layout;
        self.pending_copies = copies;
        true
    }

    /// Copy the packed source textures into the atlas. Copies are queued only
    /// on the frame the atlas was rebuilt.
    pub fn encode_copies(&mut self, encoder: &mut wgpu::CommandEncoder, resources: &ResourceStore) {
        let Some(target) = self.texture.as_ref() else {
            return;
        };
        for (key, rect) in self.pending_copies.drain(..) {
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
                        z: 0,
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
        }
    }

    pub fn clear(&mut self) {
        self.textures.clear();
    }

    pub fn sampler_key(filter: &str, wrap: &str) -> String {
        format!("{filter}|{wrap}")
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
    ) -> Result<Sampler, String> {
        let key = Self::sampler_key(filter, wrap);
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
            mipmap_filter: MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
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
        let needed = upload.width as usize * upload.height as usize * upload.layers as usize * 4;
        let recreate = match self.textures.get(&upload.key) {
            Some(tex) => {
                tex.kind != upload.kind
                    || tex.width != upload.width
                    || tex.height != upload.height
                    || tex.layers != upload.layers
            }
            None => true,
        };
        if recreate {
            let texture = device.create_texture(&TextureDescriptor {
                label: Some("phanim texture"),
                size: Extent3d {
                    width: upload.width.max(1),
                    height: upload.height.max(1),
                    depth_or_array_layers: upload.layers.max(1),
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: Some(upload.kind.view_dimension()),
            });
            let view = texture.create_view(&TextureViewDescriptor {
                label: Some("phanim texture view"),
                dimension: Some(upload.kind.view_dimension()),
                ..Default::default()
            });
            let entry = GpuTexture {
                texture,
                view,
                width: upload.width,
                height: upload.height,
                layers: upload.layers,
                kind: upload.kind,
                version: upload.version,
                pixels_len: 0,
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
                        bytes_per_row: Some(4 * upload.width),
                        rows_per_image: Some(upload.height),
                    },
                    Extent3d {
                        width: upload.width,
                        height: upload.height,
                        depth_or_array_layers: upload.layers,
                    },
                );
                entry.pixels_len = bytes.len();
            }
        } else if entry.pixels_len == 0 {
            return Err(format!(
                "texture '{}' was not given pixels on its first upload",
                upload.key
            ));
        }
        Ok(entry)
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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(atlas.rect_uv("a"), Some([0.25, 0.5, 0.125, 0.0625]));
        assert_eq!(atlas.rect_uv("missing"), None);
    }
}
