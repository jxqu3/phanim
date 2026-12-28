//! Refreshes the acceleration structures and the texture atlas that rays read.

use wgpu::{BindGroup, BindGroupDescriptor, BindGroupEntry, BindingResource, BufferBinding};

use crate::acceleration::{RT_TEXTURE_SLOTS, RtTextureSlot, SurfaceRecordLayout, SurfaceSource};
use crate::frame::DrawState;
use crate::material::{DrawingKind, Material};
use crate::renderer::{BufferKey, DrawInput, FrameInput, Renderer};
use crate::resources::TextureKind;

/// A drawing that rays can hit.
struct Traced<'a> {
    input: &'a DrawInput<'a>,
    material: &'a Material,
    state: &'a DrawState,
}

impl<'a> Traced<'a> {
    /// The textures that rays read, as their slot and key.
    fn textures(&self) -> impl Iterator<Item = (usize, &'a String)> {
        let (input, material) = (self.input, self.material);
        let keys = self.state.texture_keys.iter().enumerate();
        keys.filter_map(move |(index, key)| {
            let slot = rt_texture_slot_index(material.desc.texture_names.get(index)?)?;
            let kind = input.textures.get(index)?.kind;
            (slot < RT_TEXTURE_SLOTS && kind == TextureKind::default()).then_some((slot, key))
        })
    }
}

impl Renderer {
    /// Bring the structures up to date with the display list, before the frame is encoded.
    pub(super) fn update_acceleration(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
        ray_tracing: bool,
    ) {
        // Taken out while the surfaces borrow the renderer
        let Some(mut acceleration) = self.acceleration.take() else {
            return;
        };
        let eligible: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&index| self.traced(&frame.draws[index]).is_some())
            .collect();
        self.fill_atlas(frame, &eligible);
        if ray_tracing {
            acceleration.ensure_tlas(&self.device);
        }
        let sources: Vec<SurfaceSource> = eligible
            .iter()
            .filter_map(|&index| self.traced(&frame.draws[index]))
            .map(|traced| self.surface_source(&traced))
            .collect();
        acceleration.update(&self.device, &self.queue, &sources);
        // Tell each surface whether it is open, as rays which hit it know already
        for &index in &eligible {
            let input = &frame.draws[index];
            let (Some(material), Some(state)) = (
                self.materials.get(input.material_key),
                self.draws.get(&input.id),
            ) else {
                continue;
            };
            let size = state.uniforms.len() as u32;
            if let Some(field) = material.uniform_layout.field("pbr_light_options")
                && let Some(buffer) = self.shared_buffers.get_mut(&BufferKey::Uniform(size))
            {
                let open = f32::from(acceleration.is_open(input.id));
                let at = state.uniform_offset + field.offset as u64 + 12;
                buffer.amend(&self.queue, at, &open.to_le_bytes());
            }
        }
        self.acceleration = Some(acceleration);
    }

    /// Hardware ray tracing only sees depth-tested, non-fixed 3D surfaces
    /// which asked for it through a ray-tracing group. Alpha-transparent
    /// surfaces stay in the TLAS so shadow and AO rays can attenuate through
    /// them; the hit shaders pass through them by transmittance.
    fn traced<'a>(&'a self, input: &'a DrawInput<'a>) -> Option<Traced<'a>> {
        if !input.ray_tracing || !input.depth_test {
            return None;
        }
        let material = self.materials.get(input.material_key)?;
        let state = self.draws.get(&input.id)?;
        // The PBR model flag is the snapshot-consistent truth: the
        // group binding stack is bookkeeping and may lag a timeline
        // seek.
        let legacy = material
            .uniform_layout
            .field("pbr_params")
            .and_then(|field| state.uniforms.get(field.offset + 12..field.offset + 16))
            .is_some_and(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) <= 0.5);
        let traced = material.desc.kind == DrawingKind::Surface
            && material.desc.record_size != 0
            && !state.data.is_empty()
            && !state.fixed_in_frame
            && !legacy
            && material.point_offset.is_some();
        traced.then_some(Traced {
            input,
            material,
            state,
        })
    }

    /// Pack every texture used by an eligible surface into the shared
    /// RT atlas before building the per-instance slots that point into
    /// it.
    fn fill_atlas(&mut self, frame: &FrameInput, eligible: &[usize]) {
        let mut entries = Vec::new();
        for &index in eligible {
            let Some(traced) = self.traced(&frame.draws[index]) else {
                continue;
            };
            for (_, key) in traced.textures() {
                if let Some(texture) = self.resources.textures.get(key) {
                    entries.push((key.clone(), texture.width, texture.height, texture.version));
                }
            }
        }
        let max_dimension = self.device.limits().max_texture_dimension_2d;
        self.rt_atlas.prepare(&self.device, &entries, max_dimension);
    }

    fn surface_source<'a>(&self, traced: &Traced<'a>) -> SurfaceSource<'a> {
        let Traced {
            input,
            material,
            state,
        } = traced;
        let offset = |name: &str| material.data_layout.field(name).map(|field| field.offset);
        let layout = SurfaceRecordLayout {
            record_size: material.desc.record_size as usize,
            point_offset: material.point_offset.unwrap_or(0),
            normal_offset: offset("normal"),
            color_offset: offset("rgba"),
            opacity_offset: offset("opacity"),
            uv_offset: offset("im_coords"),
        };
        let mut rt_material = material.rt_material(&state.uniforms);
        let (wrap_u, wrap_v) = rt_wrap_modes(input.texture_wrap);
        for (slot, key) in traced.textures() {
            let texture = self.resources.textures.get(key);
            if slot == 0 && texture.is_some_and(|texture| !texture.opaque) {
                rt_material.flags[2] = 1.0;
            }
            if let Some(rect) = self.rt_atlas.rect_uv(key) {
                let layer = self.rt_atlas.layer(key).unwrap_or(0) as f32;
                rt_material.textures[slot] = RtTextureSlot {
                    rect,
                    flags: [1.0, wrap_u, wrap_v, layer],
                };
            } else if texture.is_some() {
                // The draw supplies a texture for this slot, but the
                // atlas could not pack it. Mark it missing so shaders
                // do not fall back to the material's raw factors (for
                // example a white emissive factor).
                rt_material.textures[slot] = RtTextureSlot {
                    rect: [0.0; 4],
                    flags: [0.0, wrap_u, wrap_v, -1.0],
                };
            }
        }
        SurfaceSource {
            model: material.model(&state.uniforms),
            draw_id: input.id,
            data_version: state.data_version,
            data: &state.data,
            layout,
            resolution: material.resolution(&state.uniforms),
            closed_axes: material.closed_axes(&state.uniforms),
            material: rt_material,
        }
    }

    /// Bind what rays read. To be called once the structures are encoded, which can still
    /// replace them.
    pub(super) fn make_ray_tracing_bind_group(&self) -> Result<BindGroup, String> {
        let acceleration = self.acceleration.as_ref();
        let (Some(layout), Some(tlas), Some(buffers)) = (
            self.ray_tracing_layout.as_ref(),
            acceleration.and_then(|a| a.tlas()),
            acceleration.and_then(|a| a.rt_buffers()),
        ) else {
            return Err(
                "ray tracing material requires an acceleration structure, but none is \
                 available"
                    .to_string(),
            );
        };
        let atlas_view = self.rt_atlas.view.as_ref().unwrap_or(&self.rt_dummy_view);
        let whole = |buffer| {
            BindingResource::Buffer(BufferBinding {
                buffer,
                offset: 0,
                size: None,
            })
        };
        let resources = [
            BindingResource::AccelerationStructure(tlas),
            whole(buffers.vertices),
            whole(buffers.indices),
            whole(buffers.instances),
            whole(buffers.ranges),
            BindingResource::Sampler(&self.rt_atlas_sampler),
            BindingResource::TextureView(atlas_view),
            whole(buffers.emitters),
            whole(buffers.emitter_triangles),
        ];
        let entries: Vec<BindGroupEntry> = (0..)
            .zip(resources)
            .map(|(binding, resource)| BindGroupEntry { binding, resource })
            .collect();
        Ok(self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("phanim ray tracing bind group"),
            layout,
            entries: &entries,
        }))
    }
}

fn rt_texture_slot_index(name: &str) -> Option<usize> {
    match name {
        "BaseColorTexture" => Some(0),
        "MetallicRoughnessTexture" => Some(1),
        "NormalTexture" => Some(2),
        "EmissiveTexture" => Some(3),
        "OcclusionTexture" => Some(4),
        _ => None,
    }
}

fn rt_wrap_mode(token: &str) -> f32 {
    match token.trim() {
        "repeat" => 1.0,
        "mirror" => 2.0,
        _ => 0.0,
    }
}

fn rt_wrap_modes(wrap: &str) -> (f32, f32) {
    match wrap.split_once(',') {
        Some((wrap_u, wrap_v)) => (rt_wrap_mode(wrap_u), rt_wrap_mode(wrap_v)),
        None => (rt_wrap_mode(wrap), rt_wrap_mode(wrap)),
    }
}
