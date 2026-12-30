use pyo3::prelude::*;

use crate::core::*;
use crate::draw::{Draw, DrawLook, DrawTexture, PostEffect, refresh_draws};
use crate::expr::ExprProgram;
use crate::field_lines::{
    FieldLinesState, field_lines_update, field_lines_update_batched,
    field_lines_write_batched_arrows,
};
use crate::geometry::{
    ArcPath, BlendRules, geometry_arrays_equal_f32, geometry_bounds, geometry_corner_handles,
    geometry_path_contains, geometry_resize_with_interpolation, geometry_transform_points,
    geometry_transformed_bounds,
};
use crate::implicit::{
    implicit_mesh_field, implicit_mesh_key, implicit_mesh_only, implicit_sample_compiled,
};
use crate::import::{
    import_clear_gltf_cache, import_clear_raw_path_cache, import_gltf, import_gltf_cache_size,
    import_latex_to_svg, import_raw_path_cache_size, import_raw_path_points,
    import_simplify_typst_svg, import_svg_content_height, import_svg_records, import_tex_template,
    import_typst_clear_cache, import_typst_document, import_typst_records, import_typst_svg,
};
use crate::layout::{layout_codes, layout_validate};
use crate::renderer::{RustRenderer, decode_radiance, frame_uniform_size, texture_kinds};
use crate::shadow::{shadow_caster_bounds, shadow_light_axes, shadow_narrowest_cone};
use crate::storage::{
    storage_append_child, storage_append_parent, storage_attach_buffer, storage_buffer_address,
    storage_buffer_len, storage_bump_field_version, storage_children, storage_create_handle,
    storage_detach_children, storage_family, storage_field_bytes, storage_field_info,
    storage_field_version, storage_handle_exists, storage_insert_child, storage_parents,
    storage_release_buffer, storage_release_handle, storage_remove_child_at, storage_remove_parent,
    storage_replace_bytes, storage_replace_child, storage_resize_field, storage_set_children,
    storage_set_field_version, storage_set_parents, storage_set_z_index, storage_touch_tree,
    storage_tree_revision, storage_z_index, storage_set_static,
};
use crate::timeline::{
    BlendEnds, TimelineAttributes, TimelineCarrier, TimelineChunk, TimelineNode,
    timeline_blend_ends, timeline_capture, timeline_changed_trees, timeline_family, timeline_held,
    timeline_is_stand_in, timeline_keep, timeline_resolve, timeline_restore, timeline_stand_in,
    timeline_stats,
};
use crate::window::{
    RustWindow, RustWindowModel, window_clamp_monitor_index, window_default_size,
    window_logical_area, window_position_from_string, window_select_surface_format,
    window_translate_key,
};

/// Version reported by the bridge crate.
#[pyfunction]
fn engine_version() -> &'static str {
    crate::binding_version()
}

/// Truthy when the Rust extension module is built and loaded.
#[pyfunction]
fn backend_available() -> bool {
    true
}

/// Alias used by panic-guard tests.
#[pyfunction]
fn _test_panic() -> PyResult<()> {
    test_panic()
}

/// Version of the linked `phanim-core` crate.
#[pyfunction]
fn core_version() -> &'static str {
    crate::linked_core_version()
}

/// Trivial binding used to check that calls cross the extension boundary.
#[pyfunction]
fn ping() -> &'static str {
    "pong"
}

#[pymodule]
fn _phanim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(engine_version, m)?)?;
    m.add_function(wrap_pyfunction!(backend_available, m)?)?;
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add_function(wrap_pyfunction!(ping, m)?)?;
    m.add_class::<ExprProgram>()?;
    m.add_class::<FieldLinesState>()?;
    m.add_function(wrap_pyfunction!(field_lines_update, m)?)?;
    m.add_function(wrap_pyfunction!(field_lines_update_batched, m)?)?;
    m.add_function(wrap_pyfunction!(field_lines_write_batched_arrows, m)?)?;
    m.add_class::<RustRenderer>()?;
    m.add_class::<Draw>()?;
    m.add_class::<DrawLook>()?;
    m.add_class::<DrawTexture>()?;
    m.add_class::<PostEffect>()?;
    m.add_function(wrap_pyfunction!(refresh_draws, m)?)?;
    m.add_function(wrap_pyfunction!(texture_kinds, m)?)?;
    m.add_function(wrap_pyfunction!(decode_radiance, m)?)?;
    m.add_function(wrap_pyfunction!(frame_uniform_size, m)?)?;
    m.add_class::<RustWindow>()?;
    m.add_class::<RustWindowModel>()?;
    m.add_function(wrap_pyfunction!(window_position_from_string, m)?)?;
    m.add_function(wrap_pyfunction!(window_default_size, m)?)?;
    m.add_function(wrap_pyfunction!(window_clamp_monitor_index, m)?)?;
    m.add_function(wrap_pyfunction!(window_logical_area, m)?)?;
    m.add_function(wrap_pyfunction!(window_translate_key, m)?)?;
    m.add_function(wrap_pyfunction!(window_select_surface_format, m)?)?;
    m.add_function(wrap_pyfunction!(implicit_sample_compiled, m)?)?;
    m.add_function(wrap_pyfunction!(implicit_mesh_only, m)?)?;
    m.add_function(wrap_pyfunction!(implicit_mesh_field, m)?)?;
    m.add_function(wrap_pyfunction!(implicit_mesh_key, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_transform_points, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_transformed_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(shadow_light_axes, m)?)?;
    m.add_function(wrap_pyfunction!(shadow_narrowest_cone, m)?)?;
    m.add_function(wrap_pyfunction!(shadow_caster_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_arrays_equal_f32, m)?)?;
    m.add_class::<ArcPath>()?;
    m.add_class::<BlendRules>()?;
    m.add_function(wrap_pyfunction!(geometry_resize_with_interpolation, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_corner_handles, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_path_contains, m)?)?;
    m.add_function(wrap_pyfunction!(import_typst_svg, m)?)?;
    m.add_function(wrap_pyfunction!(import_typst_document, m)?)?;
    m.add_function(wrap_pyfunction!(import_typst_clear_cache, m)?)?;
    m.add_function(wrap_pyfunction!(import_typst_records, m)?)?;
    m.add_function(wrap_pyfunction!(import_svg_records, m)?)?;
    m.add_function(wrap_pyfunction!(import_svg_content_height, m)?)?;
    m.add_function(wrap_pyfunction!(import_raw_path_points, m)?)?;
    m.add_function(wrap_pyfunction!(import_raw_path_cache_size, m)?)?;
    m.add_function(wrap_pyfunction!(import_clear_raw_path_cache, m)?)?;
    m.add_function(wrap_pyfunction!(import_simplify_typst_svg, m)?)?;
    m.add_function(wrap_pyfunction!(import_tex_template, m)?)?;
    m.add_function(wrap_pyfunction!(import_latex_to_svg, m)?)?;
    m.add_function(wrap_pyfunction!(import_gltf, m)?)?;
    m.add_function(wrap_pyfunction!(import_clear_gltf_cache, m)?)?;
    m.add_function(wrap_pyfunction!(import_gltf_cache_size, m)?)?;
    m.add_class::<TimelineAttributes>()?;
    m.add_class::<TimelineCarrier>()?;
    m.add_class::<TimelineChunk>()?;
    m.add_class::<TimelineNode>()?;
    m.add_class::<BlendEnds>()?;
    m.add_function(wrap_pyfunction!(timeline_blend_ends, m)?)?;
    m.add_function(wrap_pyfunction!(timeline_capture, m)?)?;
    m.add_function(wrap_pyfunction!(timeline_keep, m)?)?;
    m.add_function(wrap_pyfunction!(timeline_changed_trees, m)?)?;
    m.add_function(wrap_pyfunction!(timeline_held, m)?)?;
    m.add_function(wrap_pyfunction!(timeline_is_stand_in, m)?)?;
    m.add_function(wrap_pyfunction!(timeline_family, m)?)?;
    m.add_function(wrap_pyfunction!(timeline_resolve, m)?)?;
    m.add_function(wrap_pyfunction!(timeline_restore, m)?)?;
    m.add_function(wrap_pyfunction!(timeline_stand_in, m)?)?;
    m.add_function(wrap_pyfunction!(timeline_stats, m)?)?;
    m.add_function(wrap_pyfunction!(storage_create_handle, m)?)?;
    m.add_function(wrap_pyfunction!(storage_release_handle, m)?)?;
    m.add_function(wrap_pyfunction!(storage_handle_exists, m)?)?;
    m.add_function(wrap_pyfunction!(storage_attach_buffer, m)?)?;
    m.add_function(wrap_pyfunction!(storage_replace_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(storage_resize_field, m)?)?;
    m.add_function(wrap_pyfunction!(storage_field_info, m)?)?;
    m.add_function(wrap_pyfunction!(storage_buffer_address, m)?)?;
    m.add_function(wrap_pyfunction!(storage_buffer_len, m)?)?;
    m.add_function(wrap_pyfunction!(storage_release_buffer, m)?)?;
    m.add_function(wrap_pyfunction!(storage_field_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(storage_field_version, m)?)?;
    m.add_function(wrap_pyfunction!(storage_bump_field_version, m)?)?;
    m.add_function(wrap_pyfunction!(storage_set_field_version, m)?)?;
    m.add_function(wrap_pyfunction!(storage_children, m)?)?;
    m.add_function(wrap_pyfunction!(storage_parents, m)?)?;
    m.add_function(wrap_pyfunction!(storage_set_children, m)?)?;
    m.add_function(wrap_pyfunction!(storage_append_child, m)?)?;
    m.add_function(wrap_pyfunction!(storage_insert_child, m)?)?;
    m.add_function(wrap_pyfunction!(storage_remove_child_at, m)?)?;
    m.add_function(wrap_pyfunction!(storage_replace_child, m)?)?;
    m.add_function(wrap_pyfunction!(storage_set_parents, m)?)?;
    m.add_function(wrap_pyfunction!(storage_append_parent, m)?)?;
    m.add_function(wrap_pyfunction!(storage_remove_parent, m)?)?;
    m.add_function(wrap_pyfunction!(storage_family, m)?)?;
    m.add_function(wrap_pyfunction!(storage_detach_children, m)?)?;
    m.add_function(wrap_pyfunction!(storage_z_index, m)?)?;
    m.add_function(wrap_pyfunction!(storage_set_z_index, m)?)?;
    m.add_function(wrap_pyfunction!(storage_tree_revision, m)?)?;
    m.add_function(wrap_pyfunction!(storage_touch_tree, m)?)?;
    m.add_function(wrap_pyfunction!(layout_validate, m)?)?;
    m.add_function(wrap_pyfunction!(layout_codes, m)?)?;
    m.add_function(wrap_pyfunction!(space_norm, m)?)?;
    m.add_function(wrap_pyfunction!(space_get_dist, m)?)?;
    m.add_function(wrap_pyfunction!(space_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(space_poly_line_length, m)?)?;
    m.add_function(wrap_pyfunction!(space_cross, m)?)?;
    m.add_function(wrap_pyfunction!(space_cross_batch, m)?)?;
    m.add_function(wrap_pyfunction!(space_cross2d_batch, m)?)?;
    m.add_function(wrap_pyfunction!(space_quaternion_mult, m)?)?;
    m.add_function(wrap_pyfunction!(space_quaternion_from_angle_axis, m)?)?;
    m.add_function(wrap_pyfunction!(space_angle_axis_from_quaternion, m)?)?;
    m.add_function(wrap_pyfunction!(space_quaternion_conjugate, m)?)?;
    m.add_function(wrap_pyfunction!(space_rotate_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(space_rotation_matrix_from_quat, m)?)?;
    m.add_function(wrap_pyfunction!(space_rotation_matrix_from_angle_axis, m)?)?;
    m.add_function(wrap_pyfunction!(space_rotation_between_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(space_angle_of_vector, m)?)?;
    m.add_function(wrap_pyfunction!(space_angle_between_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(space_project_along_vector, m)?)?;
    m.add_function(wrap_pyfunction!(space_normalize_along_axis_rows, m)?)?;
    m.add_function(wrap_pyfunction!(space_get_unit_normal, m)?)?;
    m.add_function(wrap_pyfunction!(space_line_intersection, m)?)?;
    m.add_function(wrap_pyfunction!(space_find_intersection, m)?)?;
    m.add_function(wrap_pyfunction!(space_closest_point_on_line, m)?)?;
    m.add_function(wrap_pyfunction!(space_line_intersects_path, m)?)?;
    m.add_function(wrap_pyfunction!(space_boxes_are_disjoint, m)?)?;
    m.add_function(wrap_pyfunction!(bezier_interpolate_flat, m)?)?;
    m.add_function(wrap_pyfunction!(bezier_interpolate_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(bezier_mid_flat, m)?)?;
    m.add_function(wrap_pyfunction!(bezier_inverse_flat, m)?)?;
    m.add_function(wrap_pyfunction!(bezier_eval_flat, m)?)?;
    m.add_function(wrap_pyfunction!(bezier_partial, m)?)?;
    m.add_function(wrap_pyfunction!(bezier_partial_quadratic, m)?)?;
    m.add_function(wrap_pyfunction!(bezier_arc, m)?)?;
    m.add_function(wrap_pyfunction!(bezier_approx_handles, m)?)?;
    m.add_function(wrap_pyfunction!(color_hex_to_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(color_rgb_to_hex, m)?)?;
    m.add_function(wrap_pyfunction!(color_rgb_to_hsv, m)?)?;
    m.add_function(wrap_pyfunction!(color_hsv_to_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(color_resample, m)?)?;
    m.add_function(wrap_pyfunction!(color_lookup, m)?)?;
    m.add_function(wrap_pyfunction!(array_sum_squares, m)?)?;
    m.add_function(wrap_pyfunction!(array_add_inplace, m)?)?;
    m.add_function(wrap_pyfunction!(array_linspace, m)?)?;
    m.add_function(wrap_pyfunction!(gil_check_spin, m)?)?;
    m.add_function(wrap_pyfunction!(test_panic, m)?)?;
    m.add_function(wrap_pyfunction!(_test_panic, m)?)?;
    m.add_function(wrap_pyfunction!(storage_set_static, m)?)?;
    Ok(())
}
