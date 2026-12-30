//! Uploads textures and the sky, drops unused ones, and binds them.

use std::collections::HashSet;

use wgpu::{BindGroupDescriptor, BindGroupEntry, BindingResource, BufferBinding};

use crate::frame::Changes;
use crate::material::DrawingKind;
use crate::renderer::{BufferKey, DrawInput, FrameInput, Renderer};
use crate::resources::ResourceStore;

impl Renderer {
    /// Returns the keys of textures that were dropped too.
    pub(super) fn upload_textures(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<(Vec<String>, Changes), String> {
        // Realize textures.
        let mut active_texture_keys = HashSet::new();
        // Pixels come with the first of the inputs to name a texture, which may be drawn
        // after others that share it, so all of them go up before any is read
        for input in &frame.draws {
            let mips = self.reads_mips(input);
            for texture in input.textures.iter().filter(|t| t.pixels.is_some()) {
                self.resources.upload_texture(
                    &self.device,
                    &self.queue,
                    &texture.upload(mips),
                    texture.pixels,
                )?;
            }
        }
        for &index in order {
            let input = &frame.draws[index];
            let mut keys = Vec::new();
            let mut versions = Vec::new();
            let mips = self.reads_mips(input);
            for texture in &input.textures {
                let entry = self.resources.upload_texture(
                    &self.device,
                    &self.queue,
                    &texture.upload(mips),
                    texture.pixels,
                )?;
                keys.push(texture.key.to_string());
                versions.push(entry.version);
                active_texture_keys.insert(texture.key.to_string());
            }
            self.resources
                .sampler(&self.device, input.texture_filter, input.texture_wrap, mips)?;
            let state = self.draws.get_mut(&input.id).unwrap();
            state.texture_keys = keys;
            state.texture_versions = versions;
        }
        // After the draws, since a sky that is drawn too comes with its pixels there
        if let Some(sky) = &frame.environment {
            for texture in &sky.textures {
                self.resources.upload_texture(
                    &self.device,
                    &self.queue,
                    &texture.upload(false),
                    texture.pixels,
                )?;
                active_texture_keys.insert(texture.key.to_string());
            }
            self.resources
                .sampler(&self.device, sky.texture_filter, sky.texture_wrap, false)?;
            let material = self
                .materials
                .get(sky.material_key)
                .ok_or_else(|| "the material of the sky is not registered".to_string())?;
            let new_view = self.environment.prepare(
                &self.device,
                &self.queue,
                &mut self.caches,
                sky,
                material,
                &self.resources,
                &self.frame_uniforms,
                &self.shadow_frame_layout,
                &self.mobject_layout,
            )?;
            if new_view {
                self.rebind_frame();
            }
        }
        self.resources.draw_mips(
            &self.device,
            &self.queue,
            &self.shader_dir,
            &mut self.caches,
        )?;
        let evicted_textures = self.resources.remove_unused(&active_texture_keys);
        let mut changes = Changes::default();
        if !evicted_textures.is_empty() {
            for state in self.draws.values_mut() {
                if state
                    .texture_keys
                    .iter()
                    .any(|key| evicted_textures.contains(key))
                {
                    state.texture_signature.clear();
                    state.own_bind_group = None;
                    changes |= Changes::both(true);
                }
            }
        }
        Ok((evicted_textures, changes))
    }

    /// Build per-mobject texture bind groups after the shared data windows settle.
    pub(super) fn bind_textures(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<Changes, String> {
        let mut changes = Changes::default();
        for &index in order {
            let input = &frame.draws[index];
            let (keys, versions, signature_old) = {
                let state = self.draws.get(&input.id).unwrap();
                (
                    state.texture_keys.clone(),
                    state.texture_versions.clone(),
                    state.texture_signature.clone(),
                )
            };
            if keys.is_empty() {
                continue;
            }
            let data_size = self
                .materials
                .get(input.material_key)
                .map(|m| m.desc.record_size)
                .ok_or_else(|| "material missing for textured drawing".to_string())?;
            let shared = self
                .shared_buffers
                .get(&BufferKey::Data(data_size))
                .ok_or_else(|| "data buffer missing for textured material".to_string())?;
            // A texture is replaced when it gets smaller levels for another drawing
            let levels: u32 = keys
                .iter()
                .filter_map(|key| self.resources.textures.get(key))
                .map(|texture| texture.texture.mip_level_count())
                .sum();
            let mips = self.reads_mips(input);
            let signature = format!(
                "{}|{}|{mips}|{levels}|{}|{}|{}",
                input.texture_filter,
                input.texture_wrap,
                keys.join(","),
                versions
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
                shared.generation
            );
            let needs_new = signature != signature_old
                || self
                    .draws
                    .get(&input.id)
                    .map(|s| s.own_bind_group.is_none())
                    .unwrap_or(true);
            if !needs_new {
                continue;
            }
            let data_buffer = shared
                .buffer
                .as_ref()
                .ok_or_else(|| "data buffer not allocated".to_string())?;
            let sampler_key =
                ResourceStore::sampler_key(input.texture_filter, input.texture_wrap, mips);
            let sampler = self
                .resources
                .samplers
                .get(&sampler_key)
                .ok_or_else(|| "sampler missing".to_string())?;
            let mut entries = vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: data_buffer,
                    offset: 0,
                    size: std::num::NonZeroU64::new(shared.window.max(1)),
                }),
            }];
            entries.push(BindGroupEntry {
                binding: 1,
                resource: BindingResource::Sampler(sampler),
            });
            let mut views = Vec::new();
            for key in &keys {
                let texture = self
                    .resources
                    .textures
                    .get(key)
                    .ok_or_else(|| format!("texture '{key}' missing"))?;
                views.push(texture.view.clone());
            }
            for (offset, view) in views.iter().enumerate() {
                entries.push(BindGroupEntry {
                    binding: 2 + offset as u32,
                    resource: BindingResource::TextureView(view),
                });
            }
            let material = self.materials.get(input.material_key).unwrap();
            let bind_group = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("phanim resource bind group"),
                layout: &material.resource_layout,
                entries: &entries,
            });
            let state = self.draws.get_mut(&input.id).unwrap();
            state.own_bind_group = Some(bind_group);
            state.texture_signature = signature;
            changes |= Changes::commands(true);
        }
        Ok(changes)
    }

    /// Whether a drawing reads smaller levels of its textures: surfaces do, which may be far
    /// away, unless they were asked to show the texels as they are.
    fn reads_mips(&self, input: &DrawInput) -> bool {
        input.texture_filter == "linear"
            && self
                .materials
                .get(input.material_key)
                .is_some_and(|material| material.desc.kind == DrawingKind::Surface)
    }
}
