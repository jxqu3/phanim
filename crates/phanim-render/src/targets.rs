//! Render target and attachment management.

use std::sync::atomic::{AtomicU64, Ordering};

use wgpu::{
    Device, Extent3d, Texture, TextureAspect, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureView, TextureViewDescriptor,
};

use crate::pipeline::{
    COLOR_FORMAT, DEPTH_STENCIL_FORMAT, DISPLAY_FORMAT, NOISE_FORMAT, REFLECTING_FORMAT,
    SCENE_FORMAT, SHARE_FORMAT, SceneExtra,
};

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// A color target next to the scene's own.
pub struct ExtraTarget {
    /// One sample per pixel, also what a multisampled target resolves into.
    pub texture: Texture,
    pub view: TextureView,
    pub multisample_view: Option<TextureView>,
}

/// What the à-trous denoiser knows of a ray-traced scene besides its colors.
pub struct NoiseTargets {
    /// How noisy each pixel is, in `NOISE_FORMAT`.
    pub noise: ExtraTarget,
    /// Its color with nothing in the way of the lights, in `SCENE_FORMAT`.
    pub unshadowed: ExtraTarget,
}

/// What `reflections.rs` knows of a scene besides its colors.
pub struct ReflectionTargets {
    /// How much of its surroundings each pixel reflects, in `SHARE_FORMAT`.
    pub shares: ExtraTarget,
    /// The surfaces that do, in `REFLECTING_FORMAT`, with as many samples as the scene.
    pub surfaces: TextureView,
}

/// What decides which targets a frame needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetLayout {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    /// How many effects there are, and which of them is the tone curve.
    pub effect_count: usize,
    pub curve: usize,
    /// Whether the background lets something through, see display.wgsl.
    pub transparent: bool,
    /// What else the scene draws.
    pub extra: SceneExtra,
}

pub struct RenderTargets {
    pub generation: u64,
    pub layout: TargetLayout,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub color_texture: Texture,
    pub color_view: TextureView,
    pub resolve_view: Option<TextureView>,
    pub output_texture: Texture,
    pub output_view: TextureView,
    pub multisample_texture: Option<Texture>,
    /// What the tone curve is drawn through.
    pub curve_view: TextureView,
    pub post_textures: Vec<Texture>,
    pub post_views: Vec<TextureView>,
    /// Drawn with the scene if the frame's denoiser reads it.
    pub noise: Option<NoiseTargets>,
    /// Drawn with the scene if the frame has reflections.
    pub reflections: Option<ReflectionTargets>,
    pub depth_texture: Texture,
    pub depth_view: TextureView,
    /// Depth-only view for shader reads, without the stencil aspect.
    pub depth_sample_view: TextureView,
}

pub(crate) fn make_target_texture(
    device: &Device,
    width: u32,
    height: u32,
    samples: u32,
    format: TextureFormat,
) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some("phanim target"),
        size: Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::COPY_SRC
            | TextureUsages::TEXTURE_BINDING,
        view_formats: if format == COLOR_FORMAT {
            &[DISPLAY_FORMAT]
        } else {
            &[]
        },
        texture_binding_view_dimension: None,
    })
}

fn view(device: &Device, texture: &Texture) -> TextureView {
    let _ = device;
    texture.create_view(&TextureViewDescriptor::default())
}

impl TargetLayout {
    /// What the tone curve is drawn into.
    pub fn curve_format(&self) -> TextureFormat {
        if self.transparent {
            SCENE_FORMAT
        } else {
            DISPLAY_FORMAT
        }
    }
}

impl RenderTargets {
    pub fn empty(device: &Device) -> Self {
        Self::new(
            device,
            TargetLayout {
                width: 1,
                height: 1,
                samples: 1,
                effect_count: 1,
                curve: 0,
                transparent: false,
                extra: SceneExtra::Nothing,
            },
        )
    }

    pub fn new(device: &Device, layout: TargetLayout) -> Self {
        let TargetLayout {
            width,
            height,
            samples,
            ..
        } = layout;
        let format = SCENE_FORMAT;
        let color_texture = make_target_texture(device, width, height, 1, format);
        let (multisample_texture, color_view, resolve_view) = if samples > 1 {
            let msaa = make_target_texture(device, width, height, samples, format);
            let msaa_view = view(device, &msaa);
            let resolve = view(device, &color_texture);
            (Some(msaa), msaa_view, Some(resolve))
        } else {
            let single = view(device, &color_texture);
            (None, single, None)
        };
        // Readback, video and the window all take RGBA8
        let output_texture = make_target_texture(device, width, height, 1, COLOR_FORMAT);
        let output_view = view(device, &output_texture);
        let mut post_textures = Vec::new();
        let mut post_views = Vec::new();
        for index in 0..layout.effect_count.saturating_sub(1) {
            let linear = index < layout.curve || (index == layout.curve && layout.transparent);
            let format = if linear { SCENE_FORMAT } else { COLOR_FORMAT };
            let texture = make_target_texture(device, width, height, 1, format);
            let view = view(device, &texture);
            post_textures.push(texture);
            post_views.push(view);
        }
        let curve_view = post_textures
            .get(layout.curve)
            .unwrap_or(&output_texture)
            .create_view(&TextureViewDescriptor {
                format: Some(layout.curve_format()),
                ..Default::default()
            });
        let extra = |format| {
            let make = |samples| make_target_texture(device, width, height, samples, format);
            let texture = make(1);
            ExtraTarget {
                view: view(device, &texture),
                multisample_view: (samples > 1).then(|| view(device, &make(samples))),
                texture,
            }
        };
        let noise = (layout.extra == SceneExtra::Noise).then(|| NoiseTargets {
            noise: extra(NOISE_FORMAT),
            unshadowed: extra(format),
        });
        let reflections = (layout.extra == SceneExtra::Reflections).then(|| {
            let surfaces = make_target_texture(device, width, height, samples, REFLECTING_FORMAT);
            ReflectionTargets {
                shares: extra(SHARE_FORMAT),
                surfaces: view(device, &surfaces),
            }
        });
        let depth_texture = device.create_texture(&TextureDescriptor {
            label: Some("phanim depth stencil"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: TextureDimension::D2,
            format: DEPTH_STENCIL_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = view(device, &depth_texture);
        let depth_sample_view = depth_texture.create_view(&TextureViewDescriptor {
            aspect: TextureAspect::DepthOnly,
            ..Default::default()
        });
        Self {
            generation: NEXT_GENERATION.fetch_add(1, Ordering::Relaxed),
            layout,
            width,
            height,
            samples,
            color_texture,
            color_view,
            resolve_view,
            output_texture,
            output_view,
            multisample_texture,
            curve_view,
            post_textures,
            post_views,
            noise,
            reflections,
            depth_texture,
            depth_view,
            depth_sample_view,
        }
    }

    pub fn drawn_view(&self) -> &TextureView {
        &self.color_view
    }

    pub fn post_output_view(&self, index: usize) -> &TextureView {
        self.post_views.get(index).unwrap_or(&self.output_view)
    }
}

#[allow(dead_code)]
pub fn _formats_are_plain() -> (TextureFormat, TextureFormat) {
    (COLOR_FORMAT, DEPTH_STENCIL_FORMAT)
}
