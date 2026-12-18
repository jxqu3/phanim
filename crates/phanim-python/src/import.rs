//! Phase 2E PyO3 bindings for Typst, LaTeX and SVG import.

use numpy::PyArray1;
use phanim_core::error::CoreError;
use phanim_import::latex;
use phanim_import::svg;
use phanim_import::typst;
use pyo3::prelude::*;

use crate::bridge::{catch_core, detach_core};

type RecordTuple = (
    String,
    Py<PyArray1<f64>>,
    Py<PyArray1<f64>>,
    (f64, f64, f64, f64, f64, f64),
    Option<String>,
    f64,
    Option<String>,
    f64,
    f64,
);

fn records_to_py(py: Python<'_>, records: Vec<svg::Record>) -> Vec<RecordTuple> {
    records
        .into_iter()
        .map(|record| {
            (
                record.kind,
                PyArray1::from_vec(py, record.points).unbind(),
                PyArray1::from_vec(py, record.params).unbind(),
                (
                    record.transform[0],
                    record.transform[1],
                    record.transform[2],
                    record.transform[3],
                    record.transform[4],
                    record.transform[5],
                ),
                record.fill,
                record.fill_opacity,
                record.stroke,
                record.stroke_opacity,
                record.stroke_width,
            )
        })
        .collect()
}

#[pyfunction]
pub fn import_typst_svg(py: Python<'_>, source: String) -> PyResult<String> {
    detach_core(py, move || typst::compile_svg(&source))
}

#[pyfunction]
#[pyo3(signature = (content, preamble = ""))]
pub fn import_typst_document(py: Python<'_>, content: String, preamble: &str) -> PyResult<String> {
    let preamble = preamble.to_string();
    detach_core(py, move || typst::compile_document(&content, &preamble))
}

#[pyfunction]
pub fn import_typst_clear_cache() {
    typst::clear_document_cache();
}

#[pyfunction]
pub fn import_typst_records(
    py: Python<'_>,
    content: String,
    preamble: String,
) -> PyResult<Vec<RecordTuple>> {
    let svg_text = detach_core(py, move || typst::compile_document(&content, &preamble))?;
    // Typst's fast importer keeps float64 coordinates for cubics.
    let records = catch_core(|| svg::parse_svg_records_with_options(&svg_text, false, false))?;
    Ok(records_to_py(py, records))
}

#[pyfunction]
#[pyo3(signature = (svg_text, simple_cubic_approx = false, vmobject_f32_points = true))]
pub fn import_svg_records(
    py: Python<'_>,
    svg_text: String,
    simple_cubic_approx: bool,
    vmobject_f32_points: bool,
) -> PyResult<Vec<RecordTuple>> {
    let records = catch_core(|| {
        svg::parse_svg_records_with_options(&svg_text, simple_cubic_approx, vmobject_f32_points)
    })?;
    Ok(records_to_py(py, records))
}

#[pyfunction]
pub fn import_svg_content_height(py: Python<'_>, svg_text: String) -> PyResult<f64> {
    detach_core(py, move || svg::svg_content_height(&svg_text))
}

#[pyfunction]
pub fn import_raw_path_points(py: Python<'_>, path_d: &str) -> Option<Py<PyArray1<f64>>> {
    svg::raw_path_points(path_d).map(|points| PyArray1::from_vec(py, points).unbind())
}

#[pyfunction]
pub fn import_raw_path_cache_size() -> usize {
    svg::raw_path_cache_size()
}

#[pyfunction]
pub fn import_clear_raw_path_cache() {
    svg::clear_raw_path_cache();
}

#[pyfunction]
pub fn import_simplify_typst_svg(svg_text: &str) -> PyResult<String> {
    catch_core(|| svg::simplify_typst_svg(svg_text))
}

#[pyfunction]
pub fn import_tex_template(yaml: &str, template_name: &str) -> PyResult<(String, String)> {
    catch_core(|| latex::read_tex_template(yaml, template_name))
}

#[pyfunction]
pub fn import_latex_to_svg(
    py: Python<'_>,
    full_tex: String,
    compiler: String,
    cache_dir: String,
) -> PyResult<String> {
    detach_core(py, move || {
        latex::full_tex_to_svg(&full_tex, &compiler, &cache_dir)
            .map_err(|e| CoreError::runtime_error(e.message().to_string()))
    })
}
