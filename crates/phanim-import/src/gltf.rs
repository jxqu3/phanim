//! glTF/GLB import: parsed geometry, hierarchy, materials and encoded images.
//!
//! The parser keeps glTF's Y-up, right-handed coordinates in Rust. The Python
//! wrapper converts them to Phanim's Z-up frame. Images are returned as their
//! original encoded bytes and decoded by Python's PIL, so no image decoder is
//! added here.
//!
//! Parsed scenes are cached by canonical path, file length and modification
//! time, also of the external files a scene reads.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::SystemTime;

use phanim_core::error::CoreError;

/// One node of the scene graph. Transforms are column-major 4x4 matrices.
#[derive(Clone, Debug)]
pub struct GltfNode {
    pub name: Option<String>,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub transform: [f32; 16],
    pub mesh: Option<usize>,
}

/// A mesh is a named list of primitives.
#[derive(Clone, Debug)]
pub struct GltfMesh {
    pub name: Option<String>,
    pub primitives: Vec<GltfPrimitive>,
}

/// One triangle-list primitive. Geometry is flat, row-major: positions are
/// `3 * vertex_count` floats, uvs are `2 * vertex_count` and linear vertex
/// colors are `4 * vertex_count` RGBA floats.
#[derive(Clone, Debug)]
pub struct GltfPrimitive {
    pub positions: Vec<f32>,
    pub normals: Option<Vec<f32>>,
    pub uvs: Option<Vec<f32>>,
    pub colors: Option<Vec<f32>>,
    pub indices: Vec<u32>,
    pub material: Option<usize>,
    pub mode: u32,
}

#[derive(Clone, Debug)]
pub struct GltfMaterial {
    pub name: Option<String>,
    pub base_color_factor: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    pub alpha_mode: String,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub base_color_texture: Option<usize>,
    pub metallic_roughness_texture: Option<usize>,
    pub normal_texture: Option<usize>,
    pub normal_scale: f32,
    pub emissive_texture: Option<usize>,
    pub occlusion_texture: Option<usize>,
    pub occlusion_strength: f32,
}

/// One texture entry, naming its image and sampler wrap modes.
#[derive(Clone, Debug)]
pub struct GltfTexture {
    pub name: Option<String>,
    pub image: Option<usize>,
    pub wrap_s: String,
    pub wrap_t: String,
}

/// One encoded image, as stored in the glTF file or an external file.
#[derive(Clone, Debug)]
pub struct GltfImage {
    pub name: Option<String>,
    pub mime_type: String,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct GltfScene {
    pub nodes: Vec<GltfNode>,
    pub meshes: Vec<GltfMesh>,
    pub materials: Vec<GltfMaterial>,
    pub textures: Vec<GltfTexture>,
    pub images: Vec<GltfImage>,
}

/// Length and modification time of a file, or none if it cannot be read.
type FileStamp = Option<(u64, Option<SystemTime>)>;

fn file_stamp(path: &Path) -> FileStamp {
    let metadata = std::fs::metadata(path).ok()?;
    Some((metadata.len(), metadata.modified().ok()))
}

struct CachedScene {
    stamp: FileStamp,
    /// The buffers and images stored in files of their own.
    external: Vec<(PathBuf, FileStamp)>,
    scene: Arc<GltfScene>,
}

const CACHE_LIMIT: usize = 64;

static GLTF_CACHE: LazyLock<Mutex<HashMap<PathBuf, CachedScene>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn error(message: impl Into<String>) -> CoreError {
    CoreError::runtime_error(message.into())
}

fn base64_decode(input: &str) -> Option<Vec<u8>> {
    let mut values = Vec::with_capacity(input.len() * 3 / 4);
    let mut buffer: u32 = 0;
    let mut bits = 0u32;
    for byte in input.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return None,
        };
        buffer = (buffer << 6) | value as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            values.push((buffer >> bits) as u8);
        }
    }
    Some(values)
}

fn decode_data_uri(uri: &str) -> Option<(String, Vec<u8>)> {
    let rest = uri.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let (mime_type, encoding) = match meta.split_once(';') {
        Some((mime, rest)) => {
            if rest.contains("base64") {
                (mime.to_string(), "base64")
            } else {
                (mime.to_string(), "text")
            }
        }
        None => (meta.to_string(), "text"),
    };
    let bytes = if encoding == "base64" {
        base64_decode(data)?
    } else {
        data.as_bytes().to_vec()
    };
    Some((mime_type, bytes))
}

fn mime_from_uri(uri: &str) -> String {
    let lower = uri.to_ascii_lowercase();
    if lower.ends_with(".png") {
        "image/png".to_string()
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg".to_string()
    } else if lower.ends_with(".webp") {
        "image/webp".to_string()
    } else {
        "application/octet-stream".to_string()
    }
}

fn decode_uri(uri: &str) -> String {
    let mut out = Vec::with_capacity(uri.len());
    let bytes = uri.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).ok();
            if let Some(byte) = hex.and_then(|value| u8::from_str_radix(value, 16).ok()) {
                out.push(byte);
                index += 3;
                continue;
            }
        }
        out.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn collect_images(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    base: &Path,
) -> Vec<GltfImage> {
    let mut images = Vec::new();
    for image in document.images() {
        let name = image.name().map(str::to_string);
        match image.source() {
            gltf::image::Source::View { view, mime_type } => {
                let data = buffers.get(view.buffer().index()).map(|b| b.0.as_slice());
                let start = view.offset();
                let end = start.saturating_add(view.length());
                let bytes = data
                    .and_then(|slice| slice.get(start..end))
                    .map(|slice| slice.to_vec())
                    .unwrap_or_default();
                images.push(GltfImage {
                    name,
                    mime_type: mime_type.to_string(),
                    bytes,
                });
            }
            gltf::image::Source::Uri { uri, mime_type } => {
                if let Some((data_mime, bytes)) = decode_data_uri(uri) {
                    images.push(GltfImage {
                        name,
                        mime_type: mime_type.map(str::to_string).unwrap_or(data_mime),
                        bytes,
                    });
                    continue;
                }
                let decoded = decode_uri(uri);
                let path = base.join(decoded);
                match std::fs::read(&path) {
                    Ok(bytes) => images.push(GltfImage {
                        name,
                        mime_type: mime_type
                            .map(str::to_string)
                            .unwrap_or_else(|| mime_from_uri(uri)),
                        bytes,
                    }),
                    Err(err) => {
                        log::warn!(
                            "glTF image '{}' could not be read from {}: {err}",
                            uri,
                            path.display()
                        );
                        // Textures name their images by index, so it keeps its place
                        images.push(GltfImage {
                            name,
                            mime_type: String::new(),
                            bytes: Vec::new(),
                        });
                    }
                }
            }
        }
    }
    images
}

/// The files a document reads besides its own, as they are now.
fn external_files(document: &gltf::Document, base: &Path) -> Vec<(PathBuf, FileStamp)> {
    let buffers = document
        .buffers()
        .filter_map(|buffer| match buffer.source() {
            gltf::buffer::Source::Uri(uri) => Some(uri),
            gltf::buffer::Source::Bin => None,
        });
    let images = document.images().filter_map(|image| match image.source() {
        gltf::image::Source::Uri { uri, .. } => Some(uri),
        gltf::image::Source::View { .. } => None,
    });
    buffers
        .chain(images)
        .filter(|uri| !uri.starts_with("data:"))
        .map(|uri| {
            let path = base.join(decode_uri(uri));
            let stamp = file_stamp(&path);
            (path, stamp)
        })
        .collect()
}

/// What a texture slot asks of the UVs: a set, moved by `KHR_texture_transform`.
#[derive(Clone, Copy, PartialEq)]
struct UvSlot {
    set: u32,
    offset: [f32; 2],
    rotation: f32,
    scale: [f32; 2],
}

impl UvSlot {
    fn info(info: &gltf::texture::Info<'_>) -> Self {
        let transform = info.texture_transform();
        match transform {
            Some(transform) => Self {
                set: transform.tex_coord().unwrap_or_else(|| info.tex_coord()),
                offset: transform.offset(),
                rotation: transform.rotation(),
                scale: transform.scale(),
            },
            None => Self::json(info.tex_coord(), None),
        }
    }

    /// For the normal and occlusion slots, whose transform `gltf` leaves as JSON.
    fn json(set: u32, transform: Option<&gltf::json::Value>) -> Self {
        let get = |key: &str| transform.and_then(|value| value.get(key));
        let number = |value: Option<&gltf::json::Value>, default: f32| {
            value
                .and_then(|value| value.as_f64())
                .map_or(default, |value| value as f32)
        };
        let pair = |key: &str, default: f32| {
            [0, 1].map(|index| number(get(key).and_then(|pair| pair.get(index)), default))
        };
        Self {
            set: get("texCoord")
                .and_then(|value| value.as_u64())
                .map_or(set, |value| value as u32),
            offset: pair("offset", 0.0),
            rotation: number(get("rotation"), 0.0),
            scale: pair("scale", 1.0),
        }
    }

    /// Scale, then rotate counter-clockwise as seen on the image, then move.
    fn apply(&self, [u, v]: [f32; 2]) -> [f32; 2] {
        let (sin, cos) = self.rotation.sin_cos();
        let (u, v) = (u * self.scale[0], v * self.scale[1]);
        [
            cos * u + sin * v + self.offset[0],
            cos * v - sin * u + self.offset[1],
        ]
    }
}

fn read_primitive(
    primitive: &gltf::Primitive<'_>,
    buffers: &[gltf::buffer::Data],
) -> Option<GltfPrimitive> {
    let mode = match primitive.mode() {
        gltf::mesh::Mode::Triangles => 4u32,
        _ => {
            log::warn!(
                "glTF primitive mode {:?} is not triangles; skipped",
                primitive.mode()
            );
            return None;
        }
    };
    let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(|b| b.0.as_slice()));
    let positions: Vec<f32> = match reader.read_positions() {
        Some(iter) => iter.flat_map(|p| p.into_iter()).collect(),
        None => {
            log::warn!("glTF primitive has no positions; skipped");
            return None;
        }
    };
    let normals = reader
        .read_normals()
        .map(|iter| iter.flat_map(|n| n.into_iter()).collect());
    // A primitive carries one set of UVs: use what its material's texture slots
    // ask for. Distinct sets or transforms across slots cannot all be bound
    // to one surface, so use the first and warn.
    let material = primitive.material();
    let pbr = material.pbr_metallic_roughness();
    let mut slots: Vec<UvSlot> = Vec::new();
    for slot in [
        pbr.base_color_texture().map(|info| UvSlot::info(&info)),
        pbr.metallic_roughness_texture()
            .map(|info| UvSlot::info(&info)),
        material.normal_texture().map(|info| {
            UvSlot::json(
                info.tex_coord(),
                info.extension_value("KHR_texture_transform"),
            )
        }),
        material.emissive_texture().map(|info| UvSlot::info(&info)),
        material.occlusion_texture().map(|info| {
            UvSlot::json(
                info.tex_coord(),
                info.extension_value("KHR_texture_transform"),
            )
        }),
    ]
    .into_iter()
    .flatten()
    {
        if !slots.contains(&slot) {
            slots.push(slot);
        }
    }
    if slots.len() > 1 {
        log::warn!(
            "glTF material {:?} uses several texCoord sets or texture transforms; \
             only one is supported, using the first",
            material.name(),
        );
    }
    let slot = slots
        .first()
        .copied()
        .unwrap_or_else(|| UvSlot::json(0, None));
    let uvs = reader
        .read_tex_coords(slot.set)
        .map(|iter| iter.into_f32().flat_map(|uv| slot.apply(uv)).collect());
    let colors = reader
        .read_colors(0)
        .map(|iter| iter.into_rgba_f32().flat_map(|c| c.into_iter()).collect());
    let indices = reader
        .read_indices()
        .map(|iter| iter.into_u32().collect())
        .unwrap_or_default();
    Some(GltfPrimitive {
        positions,
        normals,
        uvs,
        colors,
        indices,
        material: primitive.material().index(),
        mode,
    })
}

fn parse_file(path: &Path) -> Result<(GltfScene, Vec<(PathBuf, FileStamp)>), CoreError> {
    let gltf =
        gltf::Gltf::open(path).map_err(|err| error(format!("failed to import glTF: {err}")))?;
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    let document = gltf.document;
    // Taken before the files are read, so that a change in between is not missed
    let external = external_files(&document, base);
    let buffers = gltf::import_buffers(&document, Some(base), gltf.blob)
        .map_err(|err| error(format!("failed to load glTF buffers: {err}")))?;

    let mut parents: Vec<Option<usize>> = vec![None; document.nodes().len()];
    for node in document.nodes() {
        for child in node.children() {
            if let Some(slot) = parents.get_mut(child.index()) {
                *slot = Some(node.index());
            }
        }
    }

    let nodes: Vec<GltfNode> = document
        .nodes()
        .map(|node| {
            let matrix = node.transform().matrix();
            let mut transform = [0.0f32; 16];
            for (column, values) in matrix.iter().enumerate() {
                transform[column * 4..column * 4 + 4].copy_from_slice(values);
            }
            GltfNode {
                name: node.name().map(str::to_string),
                parent: parents[node.index()],
                children: node.children().map(|child| child.index()).collect(),
                transform,
                mesh: node.mesh().map(|mesh| mesh.index()),
            }
        })
        .collect();

    let meshes: Vec<GltfMesh> = document
        .meshes()
        .map(|mesh| GltfMesh {
            name: mesh.name().map(str::to_string),
            primitives: mesh
                .primitives()
                .filter_map(|primitive| read_primitive(&primitive, &buffers))
                .collect(),
        })
        .collect();

    let materials: Vec<GltfMaterial> = document
        .materials()
        .map(|material| {
            let pbr = material.pbr_metallic_roughness();
            let normal_texture = material.normal_texture();
            let occlusion_texture = material.occlusion_texture();
            let alpha_mode = match material.alpha_mode() {
                gltf::material::AlphaMode::Opaque => "OPAQUE",
                gltf::material::AlphaMode::Mask => "MASK",
                gltf::material::AlphaMode::Blend => "BLEND",
            };
            GltfMaterial {
                name: material.name().map(str::to_string),
                base_color_factor: pbr.base_color_factor(),
                metallic: pbr.metallic_factor(),
                roughness: pbr.roughness_factor(),
                emissive: material.emissive_factor(),
                emissive_strength: material.emissive_strength().unwrap_or(1.0),
                alpha_mode: alpha_mode.to_string(),
                alpha_cutoff: material.alpha_cutoff().unwrap_or(0.5),
                double_sided: material.double_sided(),
                base_color_texture: pbr.base_color_texture().map(|info| info.texture().index()),
                metallic_roughness_texture: pbr
                    .metallic_roughness_texture()
                    .map(|info| info.texture().index()),
                normal_texture: normal_texture.as_ref().map(|info| info.texture().index()),
                normal_scale: normal_texture.map(|info| info.scale()).unwrap_or(1.0),
                emissive_texture: material
                    .emissive_texture()
                    .map(|info| info.texture().index()),
                occlusion_texture: occlusion_texture
                    .as_ref()
                    .map(|info| info.texture().index()),
                occlusion_strength: occlusion_texture.map(|info| info.strength()).unwrap_or(1.0),
            }
        })
        .collect();

    let textures: Vec<GltfTexture> = document
        .textures()
        .map(|texture| {
            let wrap = |mode: gltf::texture::WrappingMode| match mode {
                gltf::texture::WrappingMode::ClampToEdge => "CLAMP_TO_EDGE".to_string(),
                gltf::texture::WrappingMode::MirroredRepeat => "MIRRORED_REPEAT".to_string(),
                gltf::texture::WrappingMode::Repeat => "REPEAT".to_string(),
            };
            GltfTexture {
                name: texture.name().map(str::to_string),
                image: Some(texture.source().index()),
                wrap_s: wrap(texture.sampler().wrap_s()),
                wrap_t: wrap(texture.sampler().wrap_t()),
            }
        })
        .collect();

    let images = collect_images(&document, &buffers, base);

    let scene = GltfScene {
        nodes,
        meshes,
        materials,
        textures,
        images,
    };
    Ok((scene, external))
}

/// Parse a glTF/GLB file, reusing a cached result while the file is unchanged.
pub fn load_scene(path: &str) -> Result<GltfScene, CoreError> {
    let source = Path::new(path);
    let canonical = std::fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
    let metadata = std::fs::metadata(&canonical).map_err(|err| {
        error(format!(
            "cannot read glTF file '{}': {err}",
            source.display()
        ))
    })?;
    let stamp = Some((metadata.len(), metadata.modified().ok()));
    if let Some(cache) = GLTF_CACHE.lock().ok()
        && let Some(entry) = cache.get(&canonical)
        && entry.stamp == stamp
        && entry
            .external
            .iter()
            .all(|(path, stamp)| file_stamp(path) == *stamp)
    {
        return Ok((*entry.scene).clone());
    }
    let (scene, external) = parse_file(&canonical)?;
    let scene = Arc::new(scene);
    if let Ok(mut cache) = GLTF_CACHE.lock() {
        if cache.len() >= CACHE_LIMIT && !cache.contains_key(&canonical) {
            cache.clear();
        }
        cache.insert(
            canonical,
            CachedScene {
                stamp,
                external,
                scene: scene.clone(),
            },
        );
    }
    Ok((*scene).clone())
}

/// Number of parsed scenes currently cached.
pub fn cache_size() -> usize {
    GLTF_CACHE.lock().map(|cache| cache.len()).unwrap_or(0)
}

/// Drop every cached scene, e.g. when the scene reloads.
pub fn clear_cache() {
    if let Ok(mut cache) = GLTF_CACHE.lock() {
        cache.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!("phanim_gltf_test_{}_{name}", std::process::id()));
        path
    }

    fn cached_scene(path: &Path) -> Option<Arc<GltfScene>> {
        let path = std::fs::canonicalize(path).unwrap();
        let cache = GLTF_CACHE.lock().unwrap();
        cache.get(&path).map(|entry| entry.scene.clone())
    }

    /// Build a tiny GLB with one triangle, a material and an embedded PNG image.
    fn write_triangle_glb(path: &Path) {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let normals: [f32; 9] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let uvs: [f32; 6] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let indices: [u16; 3] = [0, 1, 2];
        let png: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
        let mut bin = Vec::new();
        for value in positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        for value in normals {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        for value in uvs {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let indices_offset = bin.len();
        for value in indices {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let image_offset = bin.len();
        bin.extend_from_slice(&png);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let json = format!(
            r#"{{
              "asset": {{"version": "2.0"}},
              "extensionsUsed": ["KHR_texture_transform"],
              "extensionsRequired": ["KHR_texture_transform"],
              "scene": 0,
              "scenes": [{{"nodes": [0]}}],
              "nodes": [{{"name": "tri", "mesh": 0, "translation": [0, 1, 0]}}],
              "meshes": [{{"name": "triangle", "primitives": [{{
                "mode": 4,
                "attributes": {{"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}},
                "indices": 3,
                "material": 0
              }}]}}],
              "materials": [{{"name": "gold", "doubleSided": true,
                "pbrMetallicRoughness": {{
                  "baseColorFactor": [1.0, 0.5, 0.0, 1.0],
                  "metallicFactor": 0.8,
                  "roughnessFactor": 0.25,
                  "baseColorTexture": {{"index": 0, "extensions": {{"KHR_texture_transform": {{
                    "offset": [0.5, 0.25], "rotation": 1.5707964, "scale": [2, 3]
                  }}}}}}
                }},
                "emissiveFactor": [0.1, 0.2, 0.3],
                "alphaMode": "MASK", "alphaCutoff": 0.4
              }}],
              "textures": [{{"source": 0, "sampler": 0}}],
              "samplers": [{{"wrapS": 10497, "wrapT": 33071}}],
              "images": [{{"name": "pixel", "bufferView": 2, "mimeType": "image/png"}}],
              "accessors": [
                {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]}},
                {{"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"}},
                {{"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"}},
                {{"bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR"}}
              ],
              "bufferViews": [
                {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
                {{"buffer": 0, "byteOffset": 36, "byteLength": 36}},
                {{"buffer": 0, "byteOffset": {image_offset}, "byteLength": 8}},
                {{"buffer": 0, "byteOffset": 72, "byteLength": 24}},
                {{"buffer": 0, "byteOffset": {indices_offset}, "byteLength": 6}}
              ],
              "buffers": [{{"byteLength": {bin_len}}}]
            }}"#,
            bin_len = bin.len()
        );
        let mut json_bytes = json.into_bytes();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);
        std::fs::write(path, glb).unwrap();
    }

    #[test]
    fn loads_a_glb_with_hierarchy_material_and_image() {
        let path = temp_path("triangle.glb");
        write_triangle_glb(&path);
        let scene = load_scene(path.to_str().unwrap()).unwrap();
        assert_eq!(scene.nodes.len(), 1);
        assert_eq!(scene.nodes[0].name.as_deref(), Some("tri"));
        assert_eq!(scene.nodes[0].mesh, Some(0));
        assert_eq!(scene.nodes[0].parent, None);
        // Column-major translation sits in the last column.
        assert_eq!(scene.nodes[0].transform[12], 0.0);
        assert_eq!(scene.nodes[0].transform[13], 1.0);
        assert_eq!(scene.meshes.len(), 1);
        let primitive = &scene.meshes[0].primitives[0];
        assert_eq!(primitive.positions.len(), 9);
        assert_eq!(primitive.indices, vec![0, 1, 2]);
        assert_eq!(primitive.material, Some(0));
        assert!(primitive.normals.is_some());
        // Scaled, turned a quarter and moved
        let uvs = primitive.uvs.as_ref().unwrap();
        for (uv, expected) in uvs.iter().zip([0.5, 0.25, 0.5, -1.75, 3.5, 0.25]) {
            assert!((uv - expected).abs() < 1e-5, "{uvs:?}");
        }
        assert_eq!(scene.materials.len(), 1);
        let material = &scene.materials[0];
        assert_eq!(material.name.as_deref(), Some("gold"));
        assert_eq!(material.metallic, 0.8);
        assert_eq!(material.roughness, 0.25);
        assert_eq!(material.alpha_mode, "MASK");
        assert_eq!(material.alpha_cutoff, 0.4);
        assert!(material.double_sided);
        assert_eq!(material.base_color_texture, Some(0));
        assert_eq!(material.emissive, [0.1, 0.2, 0.3]);
        assert_eq!(scene.textures[0].image, Some(0));
        assert_eq!(scene.textures[0].wrap_s, "REPEAT");
        assert_eq!(scene.textures[0].wrap_t, "CLAMP_TO_EDGE");
        assert_eq!(scene.images.len(), 1);
        assert_eq!(scene.images[0].mime_type, "image/png");
        assert_eq!(scene.images[0].bytes, vec![137, 80, 78, 71, 13, 10, 26, 10]);
        // Second load is a cache hit. Other tests share the cache, so only look at
        // the entry of this file.
        let cached = || cached_scene(&path).unwrap();
        let first = cached();
        let again = load_scene(path.to_str().unwrap()).unwrap();
        assert!(Arc::ptr_eq(&first, &cached()));
        assert_eq!(again.materials[0].metallic, 0.8);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn invalid_input_is_an_error() {
        let path = temp_path("invalid.gltf");
        std::fs::write(&path, b"not a gltf file").unwrap();
        let result = load_scene(path.to_str().unwrap());
        assert!(result.is_err());
        let _ = std::fs::remove_file(path);
        assert!(load_scene("Z:\\no\\such\\file.gltf").is_err());
    }

    #[test]
    fn a_changed_external_file_is_read_again() {
        let path = temp_path("external.gltf");
        let image = temp_path("external image.png");
        let uri = image.file_name().unwrap().to_str().unwrap();
        let json = format!(
            r#"{{"asset": {{"version": "2.0"}}, "images": [{{"uri": "{}"}}]}}"#,
            uri.replace(' ', "%20")
        );
        std::fs::write(&path, json).unwrap();
        for bytes in [vec![1u8, 2], vec![3u8, 4, 5]] {
            std::fs::write(&image, &bytes).unwrap();
            let scene = load_scene(path.to_str().unwrap()).unwrap();
            assert_eq!(scene.images[0].bytes, bytes);
        }
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(image);
    }
}
