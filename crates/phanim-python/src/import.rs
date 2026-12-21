//! Phase 2E PyO3 bindings for Typst, LaTeX and SVG import.

use numpy::PyArray1;
use phanim_core::error::CoreError;
use phanim_import::gltf::{self, GltfMaterial, GltfPrimitive, GltfScene};
use phanim_import::latex;
use phanim_import::svg;
use phanim_import::typst;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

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

fn primitive_to_py<'py>(py: Python<'py>, primitive: GltfPrimitive) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item(
        "positions",
        PyArray1::from_vec(py, primitive.positions).unbind(),
    )?;
    dict.set_item(
        "normals",
        primitive
            .normals
            .map(|values| PyArray1::from_vec(py, values).unbind()),
    )?;
    dict.set_item(
        "tangents",
        primitive
            .tangents
            .map(|values| PyArray1::from_vec(py, values).unbind()),
    )?;
    dict.set_item(
        "uvs",
        primitive
            .uvs
            .map(|values| PyArray1::from_vec(py, values).unbind()),
    )?;
    dict.set_item(
        "indices",
        PyArray1::from_vec(py, primitive.indices).unbind(),
    )?;
    dict.set_item("material", primitive.material)?;
    dict.set_item("mode", primitive.mode)?;
    Ok(dict)
}

fn material_to_py<'py>(py: Python<'py>, material: GltfMaterial) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", material.name)?;
    dict.set_item("base_color_factor", material.base_color_factor.to_vec())?;
    dict.set_item("metallic", material.metallic)?;
    dict.set_item("roughness", material.roughness)?;
    dict.set_item("emissive", material.emissive.to_vec())?;
    dict.set_item("emissive_strength", material.emissive_strength)?;
    dict.set_item("alpha_mode", material.alpha_mode)?;
    dict.set_item("alpha_cutoff", material.alpha_cutoff)?;
    dict.set_item("double_sided", material.double_sided)?;
    dict.set_item("base_color_texture", material.base_color_texture)?;
    dict.set_item(
        "metallic_roughness_texture",
        material.metallic_roughness_texture,
    )?;
    dict.set_item("normal_texture", material.normal_texture)?;
    dict.set_item("normal_scale", material.normal_scale)?;
    dict.set_item("emissive_texture", material.emissive_texture)?;
    dict.set_item("occlusion_texture", material.occlusion_texture)?;
    dict.set_item("occlusion_strength", material.occlusion_strength)?;
    Ok(dict)
}

fn scene_to_py(py: Python<'_>, scene: GltfScene) -> PyResult<Py<PyDict>> {
    let root = PyDict::new(py);

    let nodes = PyList::empty(py);
    for node in scene.nodes {
        let dict = PyDict::new(py);
        dict.set_item("name", node.name)?;
        dict.set_item("parent", node.parent)?;
        dict.set_item("children", node.children)?;
        dict.set_item("transform", node.transform.to_vec())?;
        dict.set_item("mesh", node.mesh)?;
        nodes.append(dict)?;
    }
    root.set_item("nodes", nodes)?;

    let meshes = PyList::empty(py);
    for mesh in scene.meshes {
        let dict = PyDict::new(py);
        dict.set_item("name", mesh.name)?;
        let primitives = PyList::empty(py);
        for primitive in mesh.primitives {
            primitives.append(primitive_to_py(py, primitive)?)?;
        }
        dict.set_item("primitives", primitives)?;
        meshes.append(dict)?;
    }
    root.set_item("meshes", meshes)?;

    let materials = PyList::empty(py);
    for material in scene.materials {
        materials.append(material_to_py(py, material)?)?;
    }
    root.set_item("materials", materials)?;

    let textures = PyList::empty(py);
    for texture in scene.textures {
        let dict = PyDict::new(py);
        dict.set_item("name", texture.name)?;
        dict.set_item("image", texture.image)?;
        dict.set_item("wrap_s", texture.wrap_s)?;
        dict.set_item("wrap_t", texture.wrap_t)?;
        textures.append(dict)?;
    }
    root.set_item("textures", textures)?;

    let images = PyList::empty(py);
    for image in scene.images {
        let dict = PyDict::new(py);
        dict.set_item("name", image.name)?;
        dict.set_item("mime_type", image.mime_type)?;
        dict.set_item("bytes", PyBytes::new(py, &image.bytes))?;
        images.append(dict)?;
    }
    root.set_item("images", images)?;
    Ok(root.unbind())
}

#[pyfunction]
pub fn import_gltf(py: Python<'_>, path: String) -> PyResult<Py<PyDict>> {
    let scene = detach_core(py, move || gltf::load_scene(&path))?;
    scene_to_py(py, scene)
}

#[pyfunction]
pub fn import_clear_gltf_cache() {
    gltf::clear_cache();
}

#[pyfunction]
pub fn import_gltf_cache_size() -> usize {
    gltf::cache_size()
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
