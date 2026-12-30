//! Pipeline state and wgpu pipeline creation.

use std::mem::size_of;

use wgpu::{
    BindGroupLayout, BlendComponent, BlendFactor, BlendOperation, BlendState, ColorTargetState,
    ColorWrites, CompareFunction, DepthStencilState, Device, Face, FragmentState, MultisampleState,
    PipelineCompilationOptions, PipelineLayout, PipelineLayoutDescriptor, PrimitiveState,
    PrimitiveTopology, RenderPipeline, RenderPipelineDescriptor, ShaderModule, ShaderStages,
    StencilFaceState, StencilOperation, StencilState, TextureFormat, VertexState,
};

use crate::glass::FAR_FORMAT;
use crate::shadow_tints::TINT_FORMAT;

/// The finished picture, which readback, video and the window take, and what effects
/// after the tone curve work on.
pub const COLOR_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
/// A view of such a picture that encodes and blends the linear colors drawn into it.
pub const DISPLAY_FORMAT: TextureFormat = TextureFormat::Rgba8UnormSrgb;
/// The scene in linear light, up to the tone curve.
pub const SCENE_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
pub const DEPTH_STENCIL_FORMAT: TextureFormat = TextureFormat::Depth24PlusStencil8;
pub const SHADOW_DEPTH_FORMAT: TextureFormat = TextureFormat::Depth32Float;
pub const GI_TARGET_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
pub const GI_DEPTH_FORMAT: TextureFormat = TextureFormat::Depth24Plus;
/// Normals with depth, and velocity, see `temporal.rs`.
pub const TEMPORAL_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
/// Depths of the prepass, which has its normals in `TEMPORAL_FORMAT`, see `screen_gi.rs`.
pub const PREPASS_DEPTH_FORMAT: TextureFormat = TextureFormat::R32Float;

/// Stencil bit written by PBR surfaces and tested by the SSGI/SSAO composite.
pub const GI_MASK_BIT: u32 = 0x80;

/// The variance of ray-traced colors, summed over the channels.
pub const NOISE_FORMAT: TextureFormat = TextureFormat::R16Float;

/// How much of its surroundings a pixel reflects. 8 bits would show steps, since most surfaces
/// reflect only 4%.
pub const SHARE_FORMAT: TextureFormat = TextureFormat::Rgb10a2Unorm;
/// The surface that does, see `PBR_REFLECTS_LATER` in `pbr.wgsl`.
pub const REFLECTING_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// What the scene pass draws besides colors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SceneExtra {
    #[default]
    Nothing,
    /// See `NoiseTargets`.
    Noise,
    /// See `ReflectionTargets`.
    Reflections,
}

impl SceneExtra {
    /// The formats of its two targets.
    pub fn formats(self) -> &'static [TextureFormat] {
        match self {
            Self::Nothing => &[],
            Self::Noise => &[NOISE_FORMAT, SCENE_FORMAT],
            Self::Reflections => &[SHARE_FORMAT, REFLECTING_FORMAT],
        }
    }
}

/// What a scene pipeline does with those targets. Every pipeline of a pass has to declare the
/// same ones, so those that draw nothing there need a variant too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExtraTargets {
    pub kind: SceneExtra,
    /// Whether the shader writes them, see `shader::noise_variant` and
    /// `shader::reflection_variant`. Noise is only read where the PBR mask is set, so what clears
    /// the mask can leave it.
    pub written: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StencilOp {
    Keep,
    Zero,
    IncrementWrap,
    DecrementWrap,
    Replace,
}

impl StencilOp {
    fn to_wgpu(self) -> StencilOperation {
        match self {
            Self::Keep => StencilOperation::Keep,
            Self::Zero => StencilOperation::Zero,
            Self::IncrementWrap => StencilOperation::IncrementWrap,
            Self::DecrementWrap => StencilOperation::DecrementWrap,
            Self::Replace => StencilOperation::Replace,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StencilCompare {
    Always,
    Equal,
    NotEqual,
}

impl StencilCompare {
    fn to_wgpu(self) -> CompareFunction {
        match self {
            Self::Always => CompareFunction::Always,
            Self::Equal => CompareFunction::Equal,
            Self::NotEqual => CompareFunction::NotEqual,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineState {
    pub depth_test: Option<bool>,
    pub depth_write: bool,
    /// Constant depth bias, in units of the depth buffer's resolvable step. Negative pulls
    /// the primitive toward the camera, so a pass with a smaller bias wins over a coplanar
    /// one drawn earlier.
    pub depth_bias: i32,
    pub color_write: bool,
    pub stencil_compare: StencilCompare,
    pub front: [StencilOp; 3],
    pub back: [StencilOp; 3],
    pub stencil_read_mask: u32,
    pub stencil_write_mask: u32,
    pub stencil_reference: u32,
    /// Whether a PBR surface looks for light that bounces itself, since the prepass left it
    /// out, see `pbr_trace_bounced` in pbr.wgsl. Others are slower if they only could.
    pub traces_voxels: bool,
    /// Whether a PBR surface shows highlights of the lamps in `lamps.rs`.
    pub shows_lamps: bool,
    /// Whether a PBR surface takes its shadows from the screen alone, see `pbr_read_blended`.
    pub only_screen: bool,
    /// Whether a PBR surface leaves what it reflects of its surroundings to `reflections.rs`.
    pub reflects_later: bool,
    /// Whether reflected rays end at this surface, which then hands on its depth.
    pub blocks_reflections: bool,
    /// Whether a PBR surface shows the colored shadows of glass, see `shadow_tints.rs`.
    pub shows_tints: bool,
    /// Whether a glTF surface covers what is behind it by the alpha of its base color.
    pub blends: bool,
}

const KEEP: [StencilOp; 3] = [StencilOp::Keep, StencilOp::Keep, StencilOp::Keep];

impl Default for PipelineState {
    fn default() -> Self {
        Self {
            depth_test: None,
            depth_write: true,
            depth_bias: 0,
            color_write: true,
            stencil_compare: StencilCompare::Always,
            front: KEEP,
            back: KEEP,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            stencil_reference: 0,
            traces_voxels: false,
            shows_lamps: false,
            only_screen: false,
            reflects_later: false,
            blocks_reflections: false,
            shows_tints: false,
            blends: false,
        }
    }
}

impl PipelineState {
    pub const DEFAULT: Self = Self {
        depth_test: None,
        depth_write: true,
        depth_bias: 0,
        color_write: true,
        stencil_compare: StencilCompare::Always,
        front: KEEP,
        back: KEEP,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        stencil_reference: 0,
        traces_voxels: false,
        shows_lamps: false,
        only_screen: false,
        reflects_later: false,
        blocks_reflections: false,
        shows_tints: false,
        blends: false,
    };

    pub const WINDING_COUNT: Self = Self {
        depth_test: Some(false),
        depth_write: false,
        depth_bias: 0,
        color_write: false,
        stencil_compare: StencilCompare::Always,
        front: [
            StencilOp::Keep,
            StencilOp::IncrementWrap,
            StencilOp::IncrementWrap,
        ],
        back: [
            StencilOp::Keep,
            StencilOp::DecrementWrap,
            StencilOp::DecrementWrap,
        ],
        // Winding counts use the low seven bits; the GI mask bit is left alone.
        stencil_read_mask: 0x7F,
        stencil_write_mask: 0x7F,
        stencil_reference: GI_MASK_BIT,
        traces_voxels: false,
        shows_lamps: false,
        only_screen: false,
        reflects_later: false,
        blocks_reflections: false,
        shows_tints: false,
        blends: false,
    };

    pub const FILL_BORDER: Self = Self {
        depth_test: None,
        depth_write: true,
        depth_bias: 8,
        color_write: true,
        stencil_compare: StencilCompare::Equal,
        front: [StencilOp::Keep, StencilOp::Keep, StencilOp::Zero],
        back: [StencilOp::Keep, StencilOp::Keep, StencilOp::Zero],
        stencil_read_mask: 0x7F,
        stencil_write_mask: GI_MASK_BIT,
        stencil_reference: GI_MASK_BIT,
        traces_voxels: false,
        shows_lamps: false,
        only_screen: false,
        reflects_later: false,
        blocks_reflections: false,
        shows_tints: false,
        blends: false,
    };

    pub const WINDING_COVER: Self = Self {
        depth_test: None,
        depth_write: true,
        depth_bias: 0,
        color_write: true,
        stencil_compare: StencilCompare::NotEqual,
        front: [StencilOp::Keep, StencilOp::Zero, StencilOp::Zero],
        back: [StencilOp::Keep, StencilOp::Zero, StencilOp::Zero],
        stencil_read_mask: 0x7F,
        // Only the winding bits are reset. The depth-fail zero op used to clear
        // the GI mask bit as well, which erased a PBR surface's mask wherever a
        // hidden vector fill was drawn after it.
        stencil_write_mask: 0x7F,
        stencil_reference: GI_MASK_BIT,
        traces_voxels: false,
        shows_lamps: false,
        only_screen: false,
        reflects_later: false,
        blocks_reflections: false,
        shows_tints: false,
        blends: false,
    };

    /// Stencil-only pass that clears the GI mask bit on visible vector fills.
    /// `WINDING_COVER` may no longer touch the bit, so the fill interior is
    /// cleared here, depth tested, without writing color or depth again.
    pub const GI_MASK_CLEAR: Self = Self {
        depth_test: None,
        depth_write: false,
        depth_bias: 0,
        color_write: false,
        stencil_compare: StencilCompare::Always,
        front: [StencilOp::Keep, StencilOp::Keep, StencilOp::Zero],
        back: [StencilOp::Keep, StencilOp::Keep, StencilOp::Zero],
        stencil_read_mask: GI_MASK_BIT,
        stencil_write_mask: GI_MASK_BIT,
        stencil_reference: GI_MASK_BIT,
        traces_voxels: false,
        shows_lamps: false,
        only_screen: false,
        reflects_later: false,
        blocks_reflections: false,
        shows_tints: false,
        blends: false,
    };

    /// A stroke sits on top of its own fill and border, and its quads overlap each other at
    /// every joint. Letting it test against the depth buffer but not write to it keeps it
    /// behind whatever is genuinely in front, without its own pieces rejecting each other.
    /// The small bias covers the floating-point gap left between the stroke and the fill it
    /// was projected onto, see stroke.wgsl.
    pub const STROKE: Self = Self {
        depth_test: None,
        depth_write: false,
        depth_bias: -8,
        color_write: true,
        stencil_compare: StencilCompare::Always,
        front: [StencilOp::Keep, StencilOp::Keep, StencilOp::Zero],
        back: [StencilOp::Keep, StencilOp::Keep, StencilOp::Zero],
        stencil_read_mask: 0x7F,
        stencil_write_mask: GI_MASK_BIT,
        stencil_reference: GI_MASK_BIT,
        traces_voxels: false,
        shows_lamps: false,
        only_screen: false,
        reflects_later: false,
        blocks_reflections: false,
        shows_tints: false,
        blends: false,
    };

    /// Non-PBR draws clear the GI mask bit so an overlay is not tinted by GI.
    /// The pass op is `Zero` (not `Replace`) because the shared reference is
    /// 0x80: replacing would write the mask bit back instead of clearing it.
    pub const CLEAR_GI_MASK: Self = Self {
        depth_test: None,
        depth_write: true,
        depth_bias: 0,
        color_write: true,
        stencil_compare: StencilCompare::Always,
        front: [StencilOp::Keep, StencilOp::Keep, StencilOp::Zero],
        back: [StencilOp::Keep, StencilOp::Keep, StencilOp::Zero],
        stencil_read_mask: GI_MASK_BIT,
        stencil_write_mask: GI_MASK_BIT,
        stencil_reference: GI_MASK_BIT,
        traces_voxels: false,
        shows_lamps: false,
        only_screen: false,
        reflects_later: false,
        blocks_reflections: false,
        shows_tints: false,
        blends: false,
    };

    /// PBR surfaces set the GI mask bit without changing the vector winding bits.
    pub const PBR_MASK: Self = Self {
        depth_test: None,
        depth_write: true,
        depth_bias: 0,
        color_write: true,
        stencil_compare: StencilCompare::Always,
        front: [StencilOp::Keep, StencilOp::Keep, StencilOp::Replace],
        back: [StencilOp::Keep, StencilOp::Keep, StencilOp::Replace],
        stencil_read_mask: GI_MASK_BIT,
        stencil_write_mask: GI_MASK_BIT,
        stencil_reference: GI_MASK_BIT,
        traces_voxels: false,
        shows_lamps: false,
        only_screen: false,
        reflects_later: false,
        blocks_reflections: false,
        shows_tints: false,
        blends: false,
    };

    /// Full-screen GI composite: draw only where the PBR mask bit is set.
    pub const GI_COMPOSITE: Self = Self {
        depth_test: Some(false),
        depth_write: false,
        depth_bias: 0,
        color_write: true,
        stencil_compare: StencilCompare::Equal,
        front: KEEP,
        back: KEEP,
        stencil_read_mask: GI_MASK_BIT,
        stencil_write_mask: 0,
        stencil_reference: GI_MASK_BIT,
        traces_voxels: false,
        shows_lamps: false,
        only_screen: false,
        reflects_later: false,
        blocks_reflections: false,
        shows_tints: false,
        blends: false,
    };

    pub fn resolved(self, depth_test: bool) -> Self {
        if self.depth_test.is_some() {
            self
        } else {
            Self {
                depth_test: Some(depth_test),
                ..self
            }
        }
    }

    pub fn tracing_voxels(mut self, traces: bool) -> Self {
        self.traces_voxels = traces;
        self
    }

    pub fn showing_lamps(mut self, shows: bool) -> Self {
        self.shows_lamps = shows;
        self
    }

    pub fn reading_only_screen(mut self, reads: bool) -> Self {
        self.only_screen = reads;
        self
    }

    pub fn reflecting_later(mut self, reflects: bool) -> Self {
        self.reflects_later = reflects;
        self
    }

    pub fn blocking_reflections(mut self, blocks: bool) -> Self {
        self.blocks_reflections = blocks;
        self
    }

    pub fn showing_tints(mut self, shows: bool) -> Self {
        self.shows_tints = shows;
        self
    }

    pub fn blending(mut self, blends: bool) -> Self {
        self.blends = blends;
        self
    }

    /// The same stencil behaviour, but leaving the depth buffer untouched.
    pub fn without_depth_write(mut self) -> Self {
        self.depth_write = false;
        self
    }
}

fn face(compare: StencilCompare, ops: [StencilOp; 3]) -> StencilFaceState {
    StencilFaceState {
        compare: compare.to_wgpu(),
        fail_op: ops[0].to_wgpu(),
        depth_fail_op: ops[1].to_wgpu(),
        pass_op: ops[2].to_wgpu(),
    }
}

pub fn blend_state() -> BlendState {
    BlendState {
        color: BlendComponent {
            src_factor: BlendFactor::SrcAlpha,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            operation: BlendOperation::Add,
        },
        alpha: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            operation: BlendOperation::Add,
        },
    }
}

pub fn depth_stencil_state(state: PipelineState) -> DepthStencilState {
    let depth_test = state.depth_test.unwrap_or(false);
    DepthStencilState {
        format: DEPTH_STENCIL_FORMAT,
        depth_write_enabled: Some(state.depth_write),
        depth_compare: Some(if depth_test {
            CompareFunction::LessEqual
        } else {
            CompareFunction::Always
        }),
        stencil: StencilState {
            front: face(state.stencil_compare, state.front),
            back: face(state.stencil_compare, state.back),
            read_mask: state.stencil_read_mask,
            write_mask: state.stencil_write_mask,
        },
        bias: wgpu::DepthBiasState {
            constant: state.depth_bias,
            slope_scale: 0.0,
            clamp: 0.0,
        },
    }
}

pub fn pipeline_layout(
    device: &Device,
    frame_layout: &BindGroupLayout,
    mobject_layout: &BindGroupLayout,
    resource_layout: &BindGroupLayout,
    fourth_layout: Option<&BindGroupLayout>,
) -> PipelineLayout {
    let mut layouts = vec![
        Some(frame_layout),
        Some(mobject_layout),
        Some(resource_layout),
    ];
    if let Some(layout) = fourth_layout {
        layouts.push(Some(layout));
    }
    device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("phanim pipeline layout"),
        bind_group_layouts: &layouts,
        immediate_size: 0,
    })
}

pub fn build_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
    state: PipelineState,
    samples: u32,
    format: TextureFormat,
    extra: ExtraTargets,
) -> RenderPipeline {
    let depth_stencil = depth_stencil_state(state);
    let mut targets = vec![Some(ColorTargetState {
        format,
        blend: Some(blend_state()),
        write_mask: if state.color_write {
            ColorWrites::ALL
        } else {
            ColorWrites::empty()
        },
    })];
    // The shader has scaled what it writes by its alpha already.
    let over = BlendComponent {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::OneMinusSrcAlpha,
        operation: BlendOperation::Add,
    };
    for &format in extra.kind.formats() {
        // Two surfaces cannot be blended. One that lets others through reflects nothing here, and
        // leaves the depth of what is behind it.
        let is_surface = extra.kind == SceneExtra::Reflections && format == REFLECTING_FORMAT;
        let written =
            extra.written && state.color_write && (!is_surface || state.blocks_reflections);
        targets.push(Some(ColorTargetState {
            format,
            blend: (written && !is_surface).then_some(BlendState {
                color: over,
                alpha: over,
            }),
            write_mask: if written {
                ColorWrites::ALL
            } else {
                ColorWrites::empty()
            },
        }));
    }
    let constants: Vec<(&str, f64)> = [
        ("PBR_TRACES_VOXELS", state.traces_voxels),
        ("PBR_HAS_LAMPS", state.shows_lamps),
        ("PBR_ONLY_SCREEN", state.only_screen),
        ("PBR_REFLECTS_LATER", state.reflects_later),
        ("PBR_HAS_TINTS", state.shows_tints),
        ("PBR_BLENDS", state.blends),
    ]
    .into_iter()
    .filter_map(|(name, is_on)| is_on.then_some((name, 1.0)))
    .collect();
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("phanim pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: Some(depth_stencil),
        multisample: MultisampleState {
            count: samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// A simple full-screen post-processing pipeline.
pub fn build_postprocess_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
) -> RenderPipeline {
    build_postprocess_pipeline_with(device, layout, module, COLOR_FORMAT, 1, None)
}

/// A full-screen post-processing pipeline with an explicit target, sample count
/// and optional depth/stencil state.
pub fn build_postprocess_pipeline_with(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
    format: TextureFormat,
    samples: u32,
    depth_stencil: Option<DepthStencilState>,
) -> RenderPipeline {
    build_postprocess_pipeline_entry(
        device,
        layout,
        module,
        "fs_main",
        format,
        samples,
        depth_stencil,
    )
}

/// Like `build_postprocess_pipeline_with`, with an explicit fragment entry.
pub fn build_postprocess_pipeline_entry(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
    fragment_entry: &str,
    format: TextureFormat,
    samples: u32,
    depth_stencil: Option<DepthStencilState>,
) -> RenderPipeline {
    build_blended_postprocess_pipeline(
        device,
        layout,
        module,
        fragment_entry,
        format,
        samples,
        depth_stencil,
        None,
    )
}

/// Like `build_postprocess_pipeline_entry`, blended into what the target holds.
#[allow(clippy::too_many_arguments)]
pub fn build_blended_postprocess_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
    fragment_entry: &str,
    format: TextureFormat,
    samples: u32,
    depth_stencil: Option<DepthStencilState>,
    blend: Option<BlendState>,
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("phanim postprocess pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil,
        multisample: MultisampleState {
            count: samples.max(1),
            ..Default::default()
        },
        fragment: Some(FragmentState {
            module,
            entry_point: Some(fragment_entry),
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState {
                format,
                blend,
                write_mask: ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// A depth-only pipeline that writes fragment depth into a depth target.
pub fn build_depth_resolve_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("phanim gi depth resolve pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: Some(DepthStencilState {
            format: GI_DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::Always),
            stencil: StencilState {
                front: face(StencilCompare::Always, KEEP),
                back: face(StencilCompare::Always, KEEP),
                read_mask: 0,
                write_mask: 0,
            },
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Draws only the depth of a scene pipeline's triangles, with the same vertex code, so that
/// both come to the same depths.
pub fn build_depth_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
    samples: u32,
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("phanim depth pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: Some(depth_stencil_state(PipelineState::DEFAULT.resolved(true))),
        multisample: MultisampleState {
            count: samples,
            ..Default::default()
        },
        fragment: None,
        multiview_mask: None,
        cache: None,
    })
}

/// A depth-only pipeline for the key light's shadow map. A small slope-scaled
/// depth bias keeps a surface from shadowing itself on faces angled to the light.
pub fn build_shadow_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("phanim shadow pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: Some(DepthStencilState {
            format: SHADOW_DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::LessEqual),
            stencil: StencilState {
                front: face(StencilCompare::Always, KEEP),
                back: face(StencilCompare::Always, KEEP),
                read_mask: 0,
                write_mask: 0,
            },
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: MultisampleState::default(),
        // A depth-only fragment stage, with no color targets, so the shader can
        // discard clipped fragments. Discard is not available in a vertex shader.
        fragment: Some(FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// The pass of `temporal_surface.wgsl`: two color targets and its own depth.
pub fn build_temporal_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
) -> RenderPipeline {
    let formats = [TEMPORAL_FORMAT; 2];
    build_surface_data_pipeline(device, layout, module, "phanim temporal pipeline", formats)
}

/// The prepass, see `inserts/prepass.wgsl`: likewise with two targets and its own depth.
pub fn build_prepass_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
) -> RenderPipeline {
    let formats = [TEMPORAL_FORMAT, PREPASS_DEPTH_FORMAT];
    build_surface_data_pipeline(device, layout, module, "phanim prepass pipeline", formats)
}

/// The far side of glass, see `glass.rs`: the prepass, but for what is farthest away.
pub fn build_far_side_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
) -> RenderPipeline {
    let depth = DepthStencilState {
        format: GI_DEPTH_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(CompareFunction::Greater),
        stencil: StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    };
    let target = ColorTargetState {
        format: FAR_FORMAT,
        blend: None,
        write_mask: ColorWrites::ALL,
    };
    let constants = [("PREPASS_FINDS_FAR", 1.0)];
    build_glass_pipeline(device, layout, module, Some(depth), target, &constants)
}

/// The shadow of glass, see `inserts/shadow_tint.wgsl`.
pub fn build_tint_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
) -> RenderPipeline {
    let target = ColorTargetState {
        format: TINT_FORMAT,
        blend: Some(BlendState {
            // Every surface takes its part of the light
            color: BlendComponent {
                src_factor: BlendFactor::Dst,
                dst_factor: BlendFactor::Zero,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Min,
            },
        }),
        write_mask: ColorWrites::ALL,
    };
    build_glass_pipeline(device, layout, module, None, target, &[])
}

fn build_glass_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
    depth_stencil: Option<DepthStencilState>,
    target: ColorTargetState,
    constants: &[(&str, f64)],
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("phanim glass data pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil,
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            targets: &[Some(target)],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// What the voxel pass draws into, which no shader writes to.
pub const VOXEL_TARGET_FORMAT: TextureFormat = TextureFormat::R8Unorm;
/// Several, so that triangles between the centers of pixels are drawn too.
pub const VOXEL_TARGET_SAMPLES: u32 = 4;

/// The pass of `shader::voxel_variant`, which only writes to its storage buffer.
pub fn build_voxel_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("phanim voxel pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: MultisampleState {
            count: VOXEL_TARGET_SAMPLES,
            ..Default::default()
        },
        fragment: Some(FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState {
                format: VOXEL_TARGET_FORMAT,
                blend: None,
                write_mask: ColorWrites::empty(),
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn build_surface_data_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
    label: &str,
    formats: [TextureFormat; 2],
) -> RenderPipeline {
    let targets = formats.map(|format| {
        Some(ColorTargetState {
            format,
            blend: None,
            write_mask: ColorWrites::ALL,
        })
    });
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: Some(DepthStencilState {
            format: GI_DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::LessEqual),
            stencil: StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Size of the frame uniform block mirroring `FRAME_UNIFORMS`.
pub const FRAME_UNIFORM_SIZE: usize = 320;

pub fn buffer_size_nonzero(size: u64) -> Option<wgpu::BufferSize> {
    std::num::NonZeroU64::new(size)
}

pub const FRAME_VISIBILITY: ShaderStages = ShaderStages::VERTEX_FRAGMENT;

pub fn _assert_size() {
    let _ = size_of::<PipelineState>();
    let _ = Face::Front;
}
