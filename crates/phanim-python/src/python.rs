use pyo3::prelude::*;

use crate::core::*;
use crate::expr::ExprProgram;
use crate::field_lines::FieldLinesState;
use crate::geometry::{
    geometry_arrays_equal_f32, geometry_blend_f32, geometry_bounds, geometry_corner_handles,
    geometry_path_contains, geometry_resize_with_interpolation, geometry_transform_points,
};
use crate::implicit::{
    implicit_mesh_field, implicit_mesh_key, implicit_mesh_only, implicit_sample_compiled,
};
use crate::import::{
    import_clear_raw_path_cache, import_latex_to_svg, import_raw_path_cache_size,
    import_raw_path_points, import_simplify_typst_svg, import_svg_content_height,
    import_svg_records, import_tex_template, import_typst_clear_cache, import_typst_document,
    import_typst_records, import_typst_svg,
};
use crate::layout::{layout_codes, layout_validate};
use crate::renderer::RustRenderer;
use crate::snapshot::{
    snapshot_blob_bytes, snapshot_blob_equals, snapshot_blob_len, snapshot_clear, snapshot_create,
    snapshot_release, snapshot_restore_blob, snapshot_stats,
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
    m.add_class::<RustRenderer>()?;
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
    m.add_function(wrap_pyfunction!(geometry_arrays_equal_f32, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_blend_f32, m)?)?;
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
    m.add_function(wrap_pyfunction!(snapshot_create, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_release, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_blob_equals, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_restore_blob, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_blob_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_blob_len, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_stats, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_clear, m)?)?;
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binding_version_is_not_empty() {
        assert!(!engine_version().is_empty());
        assert_eq!(ping(), "pong");
    }
}
