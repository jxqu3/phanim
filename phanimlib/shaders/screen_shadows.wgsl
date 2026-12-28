/*
How much of the key, fill and rim light gets past the raster shadow maps to each place of the
prepass, with the same filter that pbr.wgsl has. Surfaces read it where it is as good as their
own answer, see pbr_read_screen, since soft shadows change little from pixel to pixel.
*/
#INSERT frame_uniforms.wgsl
#INSERT lighting_uniforms.wgsl
#INSERT screen_surface.wgsl
#INSERT raster_shadows.wgsl

// The numbers of pbr.wgsl for what both read, and then what the prepass has drawn, see
// inserts/prepass.wgsl
@group(0) @binding(10) var normals: texture_2d<f32>;
@group(0) @binding(11) var depths: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(2.0 * corner - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(position.xy);
    let w = textureLoad(depths, pixel, 0).r;
    if (w <= 0.0) {
        return vec4f(1.0);
    }
    let point = screen_point(position.xy / vec2f(textureDimensions(depths)), w);
    let normal = normalize(textureLoad(normals, pixel, 0).xyz);
    var visible = pbr_shadows(point, normal);
    for (var light = 0u; light < PBR_LIGHTS; light++) {
        // None gets to a surface that faces away, or its bright texels would shine around the bend
        if (dot(normal, pbr_light_position(light) - point) <= 0.0) {
            visible[light] = 0.0;
        }
    }
    return vec4f(visible, 1.0);
}
