/*
A glTF/GLB triangle mesh shaded with the metallic-roughness PBR model.

The geometry is a triangle list (surface_mesh.wgsl's resolution-zero branch),
and the stored normal is read through the TRIANGLE NORMAL OVERRIDE marker when
the mesh has normals. All five texture slots are always bound; unused slots hold
neutral one-pixel images (white for base/metal-roughness/occlusion, flat normal
for normal, black for emissive), so multiplication by the glTF factors is the
same with or without a texture.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT surface_mesh.wgsl
#INSERT finalize_color.wgsl
#INSERT clip_test.wgsl

// TEXTURES

// Whether the material has the alpha mode BLEND and is drawn after what is behind it. Rays and voxels
// take it as opaque.
override PBR_BLENDS: bool = false;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) point: vec3f,
    @location(2) normal: vec3f,
    @location(3) uv: vec2f,
    @location(4) color: vec4f,
    @location(5) opacity: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var out: VertexOutput;
    let vertex = read_surface_vertex(index);
    if (!vertex.drawn) {
        out.position = vec4f(0.0, 0.0, 0.0, 1.0);
        return out;
    }
    let point = vertex.point;
    let normal = vertex.normal;
    let projection = project_point(point);
    out.position = projection.position;
    out.clip_distances = projection.clip_distances;
    out.point = point;
    out.normal = normal;
    out.uv = read_vec2(vertex.index, DATA_OFFSET_im_coords);
    // Stored as linear light, which glTF has them in, while a color function is
    // given and gives written colors
    let own_color = read_vec4(vertex.index, DATA_OFFSET_rgba);
    let color = apply_color_function(
        vec4f(linear_to_written(own_color.rgb), own_color.a), point, normal,
    );
    out.color = vec4f(written_to_linear(color.rgb), color.a);
    out.opacity = read_float(vertex.index, DATA_OFFSET_opacity);
    return out;
}

/* Screen-space derivative tangent frame, so meshes without stored tangents
still get normal mapping. */
fn gltf_tangent_frame(point: vec3f, uv: vec2f, normal: vec3f) -> mat3x3f {
    let dp1 = dpdx(point);
    let dp2 = dpdy(point);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    var tangent = vec3f(1.0, 0.0, 0.0);
    var bitangent = vec3f(0.0, 1.0, 0.0);
    if (abs(det) > 1e-9) {
        let scale = 1.0 / det;
        tangent = (dp1 * duv2.y - dp2 * duv1.y) * scale;
        bitangent = (dp2 * duv1.x - dp1 * duv2.x) * scale;
    }
    tangent = tangent - normal * dot(normal, tangent);
    let tangent_len = length(tangent);
    if (tangent_len < 1e-6) {
        tangent = cross(normal, vec3f(0.0, 1.0, 0.0));
        if (length(tangent) < 1e-6) {
            tangent = vec3f(1.0, 0.0, 0.0);
        }
    }
    tangent = normalize(tangent);
    bitangent = bitangent
        - normal * dot(normal, bitangent)
        - tangent * dot(tangent, bitangent);
    let bitangent_len = length(bitangent);
    if (bitangent_len < 1e-6) {
        bitangent = normalize(cross(normal, tangent));
    } else {
        bitangent = bitangent / bitangent_len;
    }
    return mat3x3f(tangent, bitangent, normal);
}

/* Base color and emissive textures are sRGB encoded (glTF spec), while the
lighting works in linear light. Metallic-roughness, normal and occlusion
textures are linear and are read as stored. */

@fragment
fn fs_main(
    in: VertexOutput,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4f {
    clip_test(in.clip_distances);
    // Sample every texture before any non-uniform discard.
    let base_sample = textureSample(BaseColorTexture, image_sampler, in.uv);
    let mr_sample = textureSample(
        MetallicRoughnessTexture, image_sampler, in.uv,
    );
    let normal_sample = textureSample(NormalTexture, image_sampler, in.uv);
    let emissive_sample = textureSample(
        EmissiveTexture, image_sampler, in.uv,
    );
    let occlusion_sample = textureSample(
        OcclusionTexture, image_sampler, in.uv,
    );

    let double_sided = mob.gltf_options.x > 0.5;
    if (!double_sided && !front_facing) { discard; }

    // The texture is sRGB, the base color factor in in.color is linear.
    let base = vec4f(srgb_to_linear(base_sample.rgb), base_sample.a) * in.color;
    let source_alpha = base.a * in.opacity;
    let cutoff = mob.gltf_options.y;
    if (cutoff > 0.0 && source_alpha < cutoff) { discard; }
    // Otherwise only BLEND uses the alpha of the base color: OPAQUE ignores it, and MASK is
    // binary once it passes. The mobject's own opacity always applies.
    let alpha = select(in.opacity, source_alpha, PBR_BLENDS);

    // glTF metallic-roughness: roughness in G, metallic in B, multiplied by
    // the material factors in pbr_params.
    let roughness = clamp(mob.pbr_params.y * mr_sample.g, PBR_MIN_ROUGHNESS, 1.0);
    let metallic = clamp(mob.pbr_params.x * mr_sample.b, 0.0, 1.0);

    var normal = normalize(in.normal);
    if (!front_facing) { normal = -normal; }
    pbr_surface_normal = normal;
    let normal_scale = mob.gltf_options.z;
    let mapped = normal_sample.rgb * 2.0 - vec3f(1.0);
    let tbn = gltf_tangent_frame(in.point, in.uv, normal);
    normal = normalize(tbn * vec3f(mapped.x * normal_scale, mapped.y * normal_scale, mapped.z));

    let occlusion = mix(
        1.0, clamp(occlusion_sample.r, 0.0, 1.0),
        clamp(mob.gltf_options.w, 0.0, 1.0),
    );
    let emission = vec4f(
        srgb_to_linear(emissive_sample.rgb) * mob.pbr_emission.rgb,
        mob.pbr_emission.a,
    );
    let lit = pbr_lighting_ex(
        base.rgb, metallic, roughness, mob.pbr_params.z,
        in.point, normal, occlusion,
    );
    var color = pbr_finish(lit, emission, alpha);
    let point = in.point;
    ///// INSERT FILL FRAGMENT COLOR HERE /////
    return bounded_light(color);
}
