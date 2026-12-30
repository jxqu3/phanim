//! What glass lets through of each light, next to its shadow map, see `inserts/shadow_tint.wgsl`.

use wgpu::{
    Color, Device, Extent3d, LoadOp, Operations, RenderPassColorAttachment, StoreOp, Texture,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
};

use crate::renderer::{SHADOW_LAYERS, array_view};
use crate::shadow_mips::level_view;

/// The color of the light, and the distance to the light that it has this color from.
pub const TINT_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
/// Farther than any light shines, and still a number in 16 bits.
const NOTHING: f64 = 60000.0;

pub struct ShadowTints {
    /// Pixels along each side. 1 while no glass casts a shadow.
    pub size: u32,
    pub view: TextureView,
    layers: [TextureView; SHADOW_LAYERS],
}

impl ShadowTints {
    pub fn new(device: &Device, size: u32) -> Self {
        let texture: Texture = device.create_texture(&TextureDescriptor {
            label: Some("phanim shadow tints"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: SHADOW_LAYERS as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TINT_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self {
            size,
            view: array_view(&texture),
            layers: std::array::from_fn(|layer| level_view(&texture, layer, 0)),
        }
    }

    /// One light's layer, with nothing in the way of the light.
    pub fn cleared(&self, layer: usize) -> RenderPassColorAttachment<'_> {
        RenderPassColorAttachment {
            view: &self.layers[layer],
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(Color {
                    a: NOTHING,
                    ..Color::WHITE
                }),
                store: StoreOp::Store,
            },
        }
    }
}
