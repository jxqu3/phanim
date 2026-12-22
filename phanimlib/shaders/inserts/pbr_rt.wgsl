/*
Ray-query declarations for the opt-in ray tracing material variant.

The loader hoists the enable directive to the top of the assembled module,
before any declarations, and replaces `///// INSERT PBR RAY TRACING /////` in
pbr.wgsl with the rest of this file.
*/
enable wgpu_ray_query;

@group(3) @binding(0) var tlas: acceleration_structure;
