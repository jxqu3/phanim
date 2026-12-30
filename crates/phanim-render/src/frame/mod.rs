//! A frame, one stage after the other. `render_frame` lists them in the order they run.
//!
//! A stage returns what it changed for the stages after it, see `Changes`.

mod ahead;
mod bundle;
mod counts;
mod effects;
mod group;
mod ray_tracing;
mod record;
mod see_through;
mod sync;
mod textures;
mod upload;

use std::collections::HashSet;
use std::ops::BitOrAssign;

use wgpu::{BindGroup, Buffer, DynamicOffset, RenderBundle, RenderPipeline};

use crate::material::Material;
use crate::pipeline::{FRAME_UNIFORM_SIZE, SceneExtra};
use crate::renderer::{DrawInput, FrameInput, Renderer, SHADOW_LAYERS};
use crate::surface::SurfaceOrder;
use crate::targets::{RenderTargets, TargetLayout};
use crate::temporal::{DrawHistory, TemporalHistory};
use phanim_core::transform::{IDENTITY, Model};

pub use counts::{DrawCount, DrawStats};
use effects::{EffectPlan, plan_effects};
use see_through::KnownBounds;
pub(crate) use see_through::{Group, SeeThrough};
use sync::replace;

/// What a stage changed for the stages after it. Neither implies the other: a color
/// which changes in every frame must not throw the bundle away.
#[must_use]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Changes {
    /// Neighbours may merge differently now.
    grouping: bool,
    /// Recorded commands no longer fit.
    commands: bool,
}

impl Changes {
    fn grouping(grouping: bool) -> Self {
        Self {
            grouping,
            commands: false,
        }
    }

    fn commands(commands: bool) -> Self {
        Self {
            grouping: false,
            commands,
        }
    }

    fn both(changed: bool) -> Self {
        Self {
            grouping: changed,
            commands: changed,
        }
    }
}

impl BitOrAssign for Changes {
    fn bitor_assign(&mut self, other: Self) {
        self.grouping |= other.grouping;
        self.commands |= other.commands;
    }
}

pub(crate) struct DrawState {
    material_key: String,
    data: Vec<u8>,
    /// The records of the last frame, and what is known of it, for the
    /// temporal pass. Kept up only on frames with a history.
    previous_data: Vec<u8>,
    previous_model: Model,
    history: DrawHistory,
    data_version: u64,
    data_version_seen: u64,
    uniforms: Vec<u8>,
    uniform_version: u64,
    uniform_version_seen: u64,
    uniform_offset: u64,
    data_offset: u64,
    data_repeats: usize,
    records: usize,
    depth_test: bool,
    stroke_behind: bool,
    fill_group: Option<u64>,
    has_fill: bool,
    fixed_in_frame: bool,
    sort_to_camera: bool,
    repeats_uniforms: bool,
    pub surface_order: SurfaceOrder,
    pub see_through: SeeThrough,
    /// When it is drawn, see `see_through.rs`.
    stage: u32,
    /// Its box in the world.
    bounds: Option<KnownBounds>,
    /// Whether its mesh has an edge, and the version of the data that this is of.
    open: Option<(u64, bool)>,
    /// See `PipelineState::traces_voxels`.
    pub traces_voxels: bool,
    /// See `PipelineState::only_screen`.
    pub only_screen: bool,
    /// See `PipelineState::reflects_later`.
    pub reflects_later: bool,
    /// See `PipelineState::blocks_reflections`.
    pub blocks_reflections: bool,
    pub ordered: bool,
    pub order_count: u32,
    pub texture_keys: Vec<String>,
    pub texture_versions: Vec<u64>,
    pub texture_signature: String,
    pub own_bind_group: Option<BindGroup>,
}

impl DrawState {
    fn new(input: &DrawInput) -> Self {
        Self {
            material_key: input.material_key.to_string(),
            data: Vec::new(),
            previous_data: Vec::new(),
            previous_model: IDENTITY,
            history: DrawHistory::None,
            data_version: input.data_version,
            data_version_seen: 0,
            uniforms: Vec::new(),
            uniform_version: input.uniform_version,
            uniform_version_seen: 0,
            uniform_offset: u64::MAX,
            data_offset: u64::MAX,
            data_repeats: 0,
            records: 0,
            depth_test: false,
            stroke_behind: false,
            fill_group: None,
            has_fill: false,
            fixed_in_frame: false,
            sort_to_camera: false,
            repeats_uniforms: false,
            surface_order: SurfaceOrder::new(),
            see_through: SeeThrough::No,
            stage: 0,
            bounds: None,
            open: None,
            traces_voxels: false,
            only_screen: false,
            reflects_later: false,
            blocks_reflections: false,
            ordered: false,
            order_count: 0,
            texture_keys: Vec::new(),
            texture_versions: Vec::new(),
            texture_signature: String::new(),
            own_bind_group: None,
        }
    }

    /// See `Renderer::held_versions`.
    pub fn held_versions(&self) -> (&str, u64, u64) {
        (&self.material_key, self.data_version, self.uniform_version)
    }

    /// As the uniforms have it. After `sync_draws`, read `fixed_in_frame` instead.
    fn is_fixed_in_frame(&self, material: &Material) -> bool {
        material
            .uniform_layout
            .field("is_fixed_in_frame")
            .and_then(|field| self.uniforms.get(field.offset..field.offset + 4))
            .is_some_and(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) > 0.5)
    }
}

pub(crate) struct BundlingState {
    allowed: bool,
    bundle: Option<RenderBundle>,
    /// The draws that come after the scene pass, which no bundle has.
    later: Vec<DrawBatch>,
    /// What the draws of the scene add up to, also while the bundle has them.
    count: DrawCount,
    settled: u32,
    stale: bool,
    /// Whether the cached bundle was recorded for a frame with GI effects.
    gi_active: bool,
}

impl BundlingState {
    pub fn new(allowed: bool) -> Self {
        Self {
            allowed,
            bundle: None,
            later: Vec::new(),
            count: DrawCount::default(),
            settled: 0,
            stale: true,
            gi_active: false,
        }
    }

    pub fn invalidate(&mut self) {
        self.stale = true;
    }
}

struct DrawBatch {
    uniform_bg: BindGroup,
    uniform_offset: DynamicOffset,
    resource_bg: BindGroup,
    data_offset: DynamicOffset,
    passes: Vec<PassDraw>,
    ray_tracing: bool,
    /// See `see_through.rs`.
    stage: u32,
    /// Whether it reads what is behind it, see `glass.rs`.
    is_glass: bool,
}

struct PassDraw {
    pipeline: RenderPipeline,
    vertices: u32,
    indexed: Option<(Buffer, u32)>,
    stencil_reference: u32,
}

/// A surface in one of the passes ahead of the scene, the shadow maps and the prepass.
pub(crate) struct SurfaceDraw {
    pipeline: RenderPipeline,
    uniform_bg: BindGroup,
    uniform_offset: DynamicOffset,
    resource_bg: BindGroup,
    data_offset: DynamicOffset,
    vertices: u32,
    /// Where voxels find which of its lamps are listed, see `LampList::slice_of`.
    lamps: DynamicOffset,
}

impl Renderer {
    /// Draw a frame. Returns the keys of the textures which it no longer needed.
    pub fn render_frame(&mut self, frame: &FrameInput) -> Result<Vec<String>, String> {
        check_frame(frame)?;
        self.loss.check()?;
        let result = self.run_stages(frame);
        if result.is_err() {
            // What the stages before the error have changed counts as seen by now, so the
            // next frame would not learn of it.
            self.bundling.invalidate();
        }
        result
    }

    fn run_stages(&mut self, frame: &FrameInput) -> Result<Vec<String>, String> {
        let ray_tracing = self.traces_rays(frame);
        let transparent = frame.background[3] < 1.0;
        let plan = plan_effects(
            &frame.effects,
            ray_tracing,
            transparent,
            frame.tone_mapping,
            frame.exposure,
        );
        let mut changes = self.prepare_frame(frame, &plan, ray_tracing)?;
        self.lap("targets and uniforms");
        let (order, synced) = self.sync_draws(frame)?;
        changes |= synced;
        self.lap("syncing draws");
        let (evicted, uploaded) = self.upload_textures(frame, &order)?;
        changes |= uploaded;
        self.lap("uploading textures");
        changes |= self.group_runs(frame, &order, changes)?;
        changes |= self.upload_records(frame, &order)?;
        self.mark_panes(frame);
        self.lap("uploading mobjects");
        changes |= self.bind_textures(frame, &order)?;
        changes |= self.find_lamps(frame, &order);
        changes |= self.prepare_glass(frame, &order)?;
        self.lap("binding");
        let batches = self.choose_bundle(changes, plan.reads_depth())?;
        self.lap("draw commands");
        let ahead = self.prepare_ahead(frame, &order)?;
        self.update_acceleration(frame, &order, ray_tracing);
        self.lap("shadows, voxels, rays");
        self.record_frame(
            frame,
            &order,
            &plan.effects,
            &ahead,
            batches.as_deref(),
            ray_tracing,
        )?;

        // Drop state for drawings no longer present.
        let active_inputs: HashSet<u64> = frame.draws.iter().map(|i| i.id).collect();
        self.draws.retain(|id, _| active_inputs.contains(id));
        self.lap("tidying up");
        Ok(evicted)
    }

    fn traces_rays(&self, frame: &FrameInput) -> bool {
        frame.draws.iter().any(|input| {
            self.materials
                .get(input.material_key)
                .is_some_and(|material| material.desc.ray_tracing)
        })
    }

    /// Get the targets, what every shader reads and the history ready.
    fn prepare_frame(
        &mut self,
        frame: &FrameInput,
        plan: &EffectPlan,
        ray_tracing: bool,
    ) -> Result<Changes, String> {
        self.ensure_shadow_target(!frame.shadow_lights.is_empty(), frame.shadow_resolution)?;
        let width = frame.width.max(1);
        let height = frame.height.max(1);
        let samples = frame.samples.max(1);
        if plan.noise {
            for input in &frame.draws {
                if let Some(material) = self.materials.get_mut(input.material_key) {
                    material.ensure_noise_module(&mut self.caches);
                }
            }
        }
        if frame.reflections {
            for input in &frame.draws {
                if let Some(material) = self.materials.get_mut(input.material_key) {
                    material.ensure_reflection_modules(&mut self.caches);
                }
            }
        }
        let layout = TargetLayout {
            width,
            height,
            samples,
            effect_count: plan.effects.len(),
            curve: plan.curve,
            transparent: plan.transparent,
            extra: if plan.noise {
                SceneExtra::Noise
            } else if frame.reflections {
                SceneExtra::Reflections
            } else {
                SceneExtra::Nothing
            },
        };
        if self.targets.layout != layout {
            self.targets = RenderTargets::new(&self.device, layout);
        }
        let mut changes = Changes::commands(self.samples != samples || self.extra != layout.extra);
        self.extra = layout.extra;
        self.samples = samples;
        // Ray-traced materials bind the TLAS at group 3 and those bind groups
        // change with the acceleration structures, so a cached render bundle
        // cannot be reused while any of them is active.
        self.bundling.allowed = frame.bundle && !ray_tracing;
        changes |= Changes::both(ray_tracing);

        if self.frame_uniforms.as_slice() != frame.frame_uniforms {
            self.frame_uniforms.clear();
            self.frame_uniforms.extend_from_slice(frame.frame_uniforms);
            self.queue
                .write_buffer(&self.frame_buffer, 0, &self.frame_uniforms);
        }

        self.write_lighting_uniforms(frame.lighting_uniforms);

        let new_views = self.screen_gi.prepare(
            &self.device,
            &self.queue,
            &self.shader_dir,
            &mut self.caches,
            &self.frame_buffer,
            frame.screen_gi.as_ref(),
            (width, height),
        )?;
        let new_voxel_view = self.voxels.prepare(
            &self.device,
            &self.queue,
            &self.shader_dir,
            &mut self.caches,
            frame.voxels.as_ref(),
            frame.lighting_members,
            &self.screen_gi,
        )?;
        if new_views || new_voxel_view {
            self.rebind_frame();
        }

        self.reflections.prepare(
            &self.device,
            &self.shader_dir,
            &mut self.caches,
            &self.frame_layout,
            frame.lighting_members,
            &self.targets,
        )?;

        if let Some(epoch) = frame.history_epoch {
            if self.temporal.is_none() {
                self.temporal = Some(TemporalHistory::new(
                    &self.device,
                    &self.shader_dir,
                    width,
                    height,
                )?);
            }
            if let Some(temporal) = &mut self.temporal {
                temporal.begin(&self.device, width, height, epoch);
            }
        } else {
            self.temporal = None;
        }
        Ok(changes)
    }
}

fn check_frame(frame: &FrameInput) -> Result<(), String> {
    if frame.frame_uniforms.len() != FRAME_UNIFORM_SIZE {
        return Err(format!(
            "frame uniforms have {} bytes, expected {FRAME_UNIFORM_SIZE}",
            frame.frame_uniforms.len()
        ));
    }
    for light in &frame.shadow_lights {
        if light.layer >= SHADOW_LAYERS || light.frame_uniforms.len() != FRAME_UNIFORM_SIZE {
            return Err("the view of a shadow map does not fit the renderer".to_string());
        }
    }
    if let Some(input) = &frame.voxels {
        input.check()?;
    }
    if frame.reflections && frame.draws.iter().any(|input| input.ray_tracing) {
        return Err("a frame with ray tracing has no reflections of the screen".to_string());
    }
    Ok(())
}
