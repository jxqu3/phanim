/*
What PBR surfaces are lit by besides the three lights. The members are generated from
LIGHTING_UNIFORMS in camera.py.
*/
struct LightingUniforms {
// LIGHTING_UNIFORMS
}

@group(0) @binding(5) var<uniform> lighting: LightingUniforms;
