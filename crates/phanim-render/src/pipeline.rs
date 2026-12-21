//! Pipeline state and wgpu pipeline creation.

use std::mem::size_of;

use wgpu::{
    BindGroupLayout, BlendComponent, BlendFactor, BlendOperation, BlendState, ColorTargetState,
    ColorWrites, CompareFunction, DepthStencilState, Device, Face, FragmentState, MultisampleState,
    PipelineLayout, PipelineLayoutDescriptor, PrimitiveState, PrimitiveTopology, RenderPipeline,
    RenderPipelineDescriptor, ShaderModule, ShaderStages, StencilFaceState, StencilOperation,
    StencilState, TextureFormat, VertexState,
};

pub const COLOR_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
pub const DEPTH_STENCIL_FORMAT: TextureFormat = TextureFormat::Depth24PlusStencil8;
pub const SHADOW_DEPTH_FORMAT: TextureFormat = TextureFormat::Depth32Float;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StencilOp {
    Keep,
    Zero,
    IncrementWrap,
    DecrementWrap,
}

impl StencilOp {
    fn to_wgpu(self) -> StencilOperation {
        match self {
            Self::Keep => StencilOperation::Keep,
            Self::Zero => StencilOperation::Zero,
            Self::IncrementWrap => StencilOperation::IncrementWrap,
            Self::DecrementWrap => StencilOperation::DecrementWrap,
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
    };

    pub const FILL_BORDER: Self = Self {
        depth_test: None,
        depth_write: true,
        depth_bias: 8,
        color_write: true,
        stencil_compare: StencilCompare::Equal,
        front: KEEP,
        back: KEEP,
    };

    pub const WINDING_COVER: Self = Self {
        depth_test: None,
        depth_write: true,
        depth_bias: 0,
        color_write: true,
        stencil_compare: StencilCompare::NotEqual,
        front: [StencilOp::Keep, StencilOp::Zero, StencilOp::Zero],
        back: [StencilOp::Keep, StencilOp::Zero, StencilOp::Zero],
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
        front: KEEP,
        back: KEEP,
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
            read_mask: 0xFF,
            write_mask: 0xFF,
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
) -> PipelineLayout {
    let layouts = [
        Some(frame_layout),
        Some(mobject_layout),
        Some(resource_layout),
    ];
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
) -> RenderPipeline {
    let depth_stencil = depth_stencil_state(state);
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
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState {
                format: COLOR_FORMAT,
                blend: Some(blend_state()),
                write_mask: if state.color_write {
                    ColorWrites::ALL
                } else {
                    ColorWrites::empty()
                },
            })],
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
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState {
                format: COLOR_FORMAT,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
        }),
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

/// Size of the frame uniform block mirroring `FRAME_UNIFORMS`.
pub const FRAME_UNIFORM_SIZE: usize = 304;

pub fn buffer_size_nonzero(size: u64) -> Option<wgpu::BufferSize> {
    std::num::NonZeroU64::new(size)
}

pub const FRAME_VISIBILITY: ShaderStages = ShaderStages::VERTEX_FRAGMENT;

pub fn _assert_size() {
    let _ = size_of::<PipelineState>();
    let _ = Face::Front;
}
