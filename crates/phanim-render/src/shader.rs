//! Shader source loading, layout insertion and naga validation.

use std::fs;
use std::path::{Path, PathBuf};

use phanim_core::layout::LayoutSpec;

use crate::resources::TextureKind;

/// A layout descriptor plus its validated generated WGSL fragments.
#[derive(Clone, Debug)]
pub struct ShaderLayout {
    pub spec: LayoutSpec,
    pub data_layout_code: String,
    pub uniform_block_code: String,
}

impl ShaderLayout {
    pub fn from_json(source: &str, expected_size: usize) -> Result<Self, String> {
        let spec = LayoutSpec::from_json(source).map_err(|e| e.to_string())?;
        if spec.record_size != expected_size {
            return Err(format!(
                "layout record_size {} does not match descriptor {}",
                spec.record_size, expected_size
            ));
        }
        let data_layout_code = spec.data_layout_code().map_err(|e| e.to_string())?;
        let uniform_block_code = spec.uniform_block_code().map_err(|e| e.to_string())?;
        Ok(Self {
            spec,
            data_layout_code,
            uniform_block_code,
        })
    }

    pub fn field(&self, name: &str) -> Option<&phanim_core::layout::FieldSpec> {
        self.spec.fields.iter().find(|field| field.name == name)
    }
}

/// Locate a shader source file the same way the Python shader reader does.
pub fn resolve_shader_path(filename: &str, shader_dir: &Path) -> Option<PathBuf> {
    let direct = Path::new(filename);
    if direct.exists() {
        return Some(direct.to_path_buf());
    }
    let in_dir = shader_dir.join(filename);
    if in_dir.exists() {
        return Some(in_dir);
    }
    // Mirror find_file's fallback search from the filesystem root.
    let rooted = PathBuf::from("/").join(filename);
    if rooted.exists() {
        return Some(rooted);
    }
    None
}

/// Read a shader file and expand its `#INSERT` lines.
pub fn read_shader_file(filename: &str, shader_dir: &Path) -> Result<String, String> {
    if filename.is_empty() {
        return Err("empty shader filename".to_string());
    }
    read_shader_file_inner(filename, shader_dir, 0)
}

fn read_shader_file_inner(
    filename: &str,
    shader_dir: &Path,
    depth: usize,
) -> Result<String, String> {
    if depth > 32 {
        return Err(format!("shader include cycle at '{filename}'"));
    }
    let path = resolve_shader_path(filename, shader_dir)
        .ok_or_else(|| format!("shader file '{filename}' not found"))?;
    let source = fs::read_to_string(&path)
        .map_err(|e| format!("could not read shader '{}': {e}", path.display()))?;
    let mut out = String::with_capacity(source.len());
    for line in source.split_inclusive('\n') {
        let stripped = line.trim_end_matches(['\r', '\n']);
        if let Some(rest) = stripped.strip_prefix("#INSERT ")
            && rest.trim_end().ends_with(".wgsl")
        {
            let include = format!("inserts/{}", rest.trim());
            let included = read_shader_file_inner(&include, shader_dir, depth + 1)?;
            out.push_str(&included);
            if line.ends_with('\n') && !included.ends_with('\n') {
                out.push('\n');
            }
            continue;
        }
        out.push_str(line);
    }
    Ok(out)
}

/// The integer value of a `const NAME: u32 = N;` (or `i32`) declaration in WGSL source.
///
/// Constants shared between a shader and the code which draws it are read from the
/// shader this way, so there is one place to change them.
pub fn int_constant(source: &str, name: &str) -> Option<u32> {
    for line in source.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("const ") else {
            continue;
        };
        let Some((declaration, value)) = rest.split_once('=') else {
            continue;
        };
        let mut parts = declaration.split(':');
        if parts.next().map(str::trim) != Some(name) {
            continue;
        }
        let value = value.trim().trim_end_matches(';').trim();
        let value = value.trim_end_matches(['u', 'i']);
        return value.parse::<u32>().ok();
    }
    None
}

/// The members of the frame uniforms that a piece of shader code reads. What it draws
/// changes with them, and with `time` in every frame.
pub fn frame_uniforms_read(code: &str) -> Vec<String> {
    let code = without_comments(code);
    let is_name = |c: char| c.is_alphanumeric() || c == '_';
    code.match_indices("frame.")
        .filter(|(at, _)| !code[..*at].ends_with(is_name))
        .map(|(at, name)| {
            let field = &code[at + name.len()..];
            field[..field.find(|c| !is_name(c)).unwrap_or(field.len())].to_string()
        })
        .collect()
}

pub fn without_comments(source: &str) -> String {
    let mut code = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("//").into_iter().chain(rest.find("/*")).min() {
        code.push_str(&rest[..start]);
        let comment = &rest[start..];
        let end = if comment.starts_with("//") {
            comment.find('\n')
        } else {
            comment.find("*/").map(|end| end + 2)
        };
        rest = end.map_or("", |end| &comment[end..]);
    }
    code.push_str(rest);
    code
}

/// Pull `enable ...;` directives out of a source fragment so they can be
/// placed before any declaration in the assembled module. WGSL only allows
/// directives before global declarations.
pub fn split_enable_directives(source: &str) -> (String, String) {
    let mut directives = String::new();
    let mut body = String::with_capacity(source.len());
    for line in source.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.starts_with("enable ") && trimmed.ends_with(';') {
            directives.push_str(trimmed);
            directives.push('\n');
        } else {
            body.push_str(line);
        }
    }
    (directives, body)
}

/// Compile a shader source with inserted layout descriptors and replacements.
pub fn build_shader_source(
    filename: &str,
    shader_dir: &Path,
    data_layout: &ShaderLayout,
    uniform_layout: &ShaderLayout,
    texture_names: &[String],
    texture_kinds: &[String],
    replacements: &[(String, String)],
) -> Result<String, String> {
    build_shader_source_with_directives(
        filename,
        shader_dir,
        data_layout,
        uniform_layout,
        texture_names,
        texture_kinds,
        replacements,
        "",
    )
}

/// Compile a shader source and prepend module-level directives such as the
/// ray-query extension enable before any declarations.
#[allow(clippy::too_many_arguments)]
pub fn build_shader_source_with_directives(
    filename: &str,
    shader_dir: &Path,
    data_layout: &ShaderLayout,
    uniform_layout: &ShaderLayout,
    texture_names: &[String],
    texture_kinds: &[String],
    replacements: &[(String, String)],
    directives: &str,
) -> Result<String, String> {
    let mut code = read_shader_file(filename, shader_dir)?;
    code = code.replace("// DATA_LAYOUT", &data_layout.data_layout_code);
    code = code.replace("// MOBJECT_UNIFORMS", &uniform_layout.uniform_block_code);
    code = code.replace(
        "// TEXTURES",
        &texture_binding_code(texture_names, texture_kinds),
    );
    for (old, new) in replacements {
        code = code.replace(old, new);
    }
    if !directives.is_empty() {
        let mut assembled = String::with_capacity(directives.len() + code.len() + 1);
        assembled.push_str(directives);
        if !directives.ends_with('\n') {
            assembled.push('\n');
        }
        assembled.push_str(&code);
        code = assembled;
    }
    validate_wgsl(&code)?;
    Ok(code)
}

/// How a texture is declared and bound in a shader.
pub fn texture_binding_code(names: &[String], kinds: &[String]) -> String {
    if names.is_empty() {
        return String::new();
    }
    let mut lines = vec!["@group(2) @binding(1) var image_sampler: sampler;".to_string()];
    for (index, name) in names.iter().enumerate() {
        let kind = kinds
            .get(index)
            .and_then(|kind| TextureKind::parse(kind).ok())
            .unwrap_or_default();
        lines.push(format!(
            "@group(2) @binding({}) var {name}: {};",
            index + 2,
            kind.wgsl_type()
        ));
    }
    lines.join("\n")
}

/// A fragment shader cut up around its entry point, which becomes a plain function that a new
/// one calls.
struct FragmentEntry<'a> {
    before: &'a str,
    /// As they are written, each with its attribute if it has one.
    parameters: Vec<&'a str>,
    /// The body, and all that comes after.
    after: &'a str,
}

impl<'a> FragmentEntry<'a> {
    /// `None` if `fs_main` does not return one color.
    fn find(source: &'a str) -> Option<Self> {
        const ENTRY: &str = "fn fs_main(";
        const RESULT: &str = "-> @location(0) vec4f";
        let name = source.find(ENTRY)?;
        let attribute = source[..name].rfind("@fragment")?;
        let result = name + source[name..].find(RESULT)?;
        let parameters = source[name + ENTRY.len()..result]
            .trim_end()
            .strip_suffix(')')?;

        // Split at the commas between parameters, not those of an attribute.
        let mut depth = 0;
        let parameters = parameters
            .split(|c: char| {
                depth += i32::from(c == '(') - i32::from(c == ')');
                c == ',' && depth == 0
            })
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .collect();
        Some(Self {
            before: &source[..attribute],
            parameters,
            after: &source[result + RESULT.len()..],
        })
    }

    /// The source with `fs_main_color` in place of the entry point.
    fn as_function(&self) -> Option<String> {
        let plain: Option<Vec<&str>> = self.parameters.iter().map(|p| undecorated(p)).collect();
        Some(format!(
            "{}fn fs_main_color({}) -> vec4f{}",
            self.before,
            plain?.join(", "),
            self.after,
        ))
    }
}

/// A parameter without its attribute: `front: bool` of `@builtin(front_facing) front: bool`.
fn undecorated(parameter: &str) -> Option<&str> {
    match parameter.strip_prefix('@') {
        Some(attribute) => Some(attribute.rsplit_once(')')?.1.trim()),
        None => Some(parameter),
    }
}

fn parameter_name(parameter: &str) -> Option<&str> {
    Some(undecorated(parameter)?.split_once(':')?.0.trim())
}

/// A PBR surface shader that also writes to the targets of the à-trous denoiser:
/// how noisy its color is (`pbr_rt_noise`), and that color with nothing in the way
/// of its lights (`pbr_rt_unshadowed`). A surface that is not ray traced writes 0
/// and its own color. `None` if `fs_main` does not return one color.
///
/// `fs_main` becomes a plain function that the new entry point calls. Both blend
/// like the color, by the alpha in the last channel.
pub fn noise_variant(source: &str) -> Option<String> {
    let entry = FragmentEntry::find(source)?;
    let arguments: Option<Vec<&str>> = entry.parameters.iter().map(|p| parameter_name(p)).collect();

    let ray_traced = source.contains("var<private> pbr_rt_noise: f32");
    let mut variant = format!(
        "{}\n\n\
         struct NoisyColor {{\n    \
             @location(0) color: vec4f,\n    \
             @location(1) noise: vec4f,\n    \
             @location(2) unshadowed: vec4f,\n\
         }}\n\n\
         @fragment\n\
         fn fs_main({}) -> NoisyColor {{\n    \
             let color = fs_main_color({});\n    \
             let noise = {} * color.a * color.a;\n    \
             let unshadowed = {} * color.a;\n    \
             return NoisyColor(\n        \
                 color, vec4f(noise, 0.0, 0.0, color.a), vec4f(unshadowed, color.a),\n    \
             );\n\
         }}\n",
        entry.as_function()?,
        entry.parameters.join(", "),
        arguments?.join(", "),
        if ray_traced { "pbr_rt_noise" } else { "0.0" },
        if ray_traced {
            "pbr_rt_unshadowed"
        } else {
            "color.rgb"
        },
    );
    if ray_traced {
        variant = variant
            .replace(
                "const PBR_RT_MEASURES_NOISE: bool = false;",
                "const PBR_RT_MEASURES_NOISE: bool = true;",
            )
            .replace(
                "///// INSERT PBR NOISE /////",
                "pbr_rt_noise = pbr_rt_compared_noise(color + emission.rgb * max(emission.a, 0.0));
    pbr_rt_unshadowed = min(
        pbr_rt_unshadowed + emission.rgb * max(emission.a, 0.0), vec3f(MAX_LIGHT),
    );",
            );
    }
    Some(variant)
}

/// A PBR surface shader for the pass of glass, which shows what is behind the surface. `glass` is
/// `inserts/glass.wgsl`. `None` if the shader has no PBR surfaces.
pub fn glass_variant(source: &str, glass: &str) -> Option<String> {
    // Light on the diffuse part comes from the voxels, since the screen has it for solid surfaces
    const SCREEN: &str = "pbr_lamps_reach = 1.0;
    if (PBR_TRACES_VOXELS && lighting.has_gi > 0.0 && mob.pbr_transmission.x < 0.999) {
        pbr_has_bounced = true;
        pbr_bounced_light = pbr_trace_bounced(point, normal_in);
    }
    return;";
    const LIGHTING: &str = "color = pbr_glass(
        color, albedo, roughness, highlight_roughness, point, normal, view_dir, key, fill, rim,
    );";
    let mut variant = source.to_string();
    for (old, new) in [
        ("///// INSERT PBR GLASS /////", glass),
        ("///// INSERT PBR GLASS SCREEN /////", SCREEN),
        ("///// INSERT PBR GLASS LIGHTING /////", LIGHTING),
        (
            "const VOXEL_BLENDS_LEVELS: bool = false;",
            "const VOXEL_BLENDS_LEVELS: bool = true;",
        ),
        (
            "const PBR_IS_GLASS: bool = false;",
            "const PBR_IS_GLASS: bool = true;",
        ),
    ] {
        if !variant.contains(old) {
            return None;
        }
        variant = variant.replace(old, new);
    }
    Some(variant)
}

/// A shader that also tells how much of its surroundings each pixel reflects, and the surface that
/// does, for `reflections.wgsl`. One without PBR surfaces reflects nothing, and covers what is
/// behind it by its alpha. What reflects nothing writes only its clip w, negated, since reflected
/// rays end there too. `None` if `fs_main` does not return one color.
pub fn reflection_variant(source: &str) -> Option<String> {
    let entry = FragmentEntry::find(source)?;
    let arguments: Option<Vec<&str>> = entry.parameters.iter().map(|p| parameter_name(p)).collect();
    let (share, surface) = if source.contains("override PBR_REFLECTS_LATER") {
        ("pbr_reflected_share * color.a", "pbr_reflecting")
    } else {
        ("vec3f(0.0)", "vec4f(0.0)")
    };
    // Only one input may have the position, so take it from where the shader has it
    let mut parameters = entry.parameters.clone();
    let position = (entry.parameters.iter()).find_map(|parameter| {
        let name = parameter_name(parameter)?;
        if parameter.contains("@builtin(position)") {
            return Some(name.to_string());
        }
        let kind = parameter.rsplit_once(':')?.1.trim();
        let member = struct_member(source, kind, |member| member.contains("@builtin(position)"))?;
        Some(format!("{name}.{member}"))
    });
    let position = position.unwrap_or_else(|| {
        parameters.push("@builtin(position) reflection_place: vec4f");
        "reflection_place".to_string()
    });
    Some(format!(
        "{}\n\n\
         struct ReflectingColor {{\n    \
             @location(0) color: vec4f,\n    \
             @location(1) share: vec4f,\n    \
             @location(2) surface: vec4f,\n\
         }}\n\n\
         @fragment\n\
         fn fs_main({}) -> ReflectingColor {{\n    \
             let color = fs_main_color({});\n    \
             // The inverse of project_point.wgsl's mapping, and 0 for the sky\n    \
             let depth = {position}.z;\n    \
             let away = select(0.1 / max(1.1 - 2.0 * depth, 1e-6), 0.0, depth >= 0.9);\n    \
             let surface = {surface};\n    \
             return ReflectingColor(\n        \
                 color, vec4f({share}, color.a),\n        \
                 select(vec4f(0.0, 0.0, 0.0, -away), surface, surface.w > 0.0),\n    \
             );\n\
         }}\n",
        entry.as_function()?,
        parameters.join(", "),
        arguments?.join(", "),
    ))
}

/// The shader of a surface that stores what it is made of in a voxel volume in place of returning
/// its color, on both of its sides. `store` is `inserts/voxel_store.wgsl`. `None` if the vertex shader does
/// not hand on a `point` and a normal, or `fs_main` does not return one color.
///
/// Both entry points become plain functions that new ones call, so the material's own code
/// decides the color, whatever it does. Where it asks for light, it gets what it reflects.
pub fn voxel_variant(source: &str, store: &str) -> Option<String> {
    const VERTEX: &str = "fn vs_main(";
    const LIGHTING: &str = "///// INSERT PBR RAY TRACING LIGHTING /////";
    let entry = FragmentEntry::find(source)?;
    let code = entry.as_function()?;

    let name = code.find(VERTEX)?;
    let attribute = code[..name].rfind("@vertex")?;
    let brace = name + code[name..].find('{')?;
    let (parameters, output) = code[name + VERTEX.len()..brace].split_once("->")?;
    let index = parameters.trim().strip_suffix(')')?.trim_end_matches(',');
    if !index.contains("vertex_index") || index.contains(',') {
        return None;
    }
    let output = output.trim();
    let position = struct_member(&code, output, |member| {
        member.contains("@builtin(position)")
    })?;
    let vector = |name: &str| {
        struct_member(&code, output, |member| {
            let member = member.split_whitespace().collect::<String>();
            member.ends_with(&format!("{name}:vec3f"))
        })
    };
    let point = vector(")point")?;
    let normal = vector(")normal").or_else(|| vector("normal"))?;

    // Which side is seen means nothing along the axis of a voxel, so each is asked for
    let is_side = |parameter: &&&str| parameter.contains("front_facing");
    let own: Vec<&str> = (entry.parameters.iter())
        .filter(|parameter| !is_side(parameter))
        .copied()
        .collect();
    let [input] = own[..] else {
        return None;
    };
    let input = parameter_name(input)?;
    let shade = |side: &str| -> Option<String> {
        let arguments: Option<Vec<&str>> = (entry.parameters.iter())
            .map(|parameter| {
                if is_side(&parameter) {
                    Some(side)
                } else {
                    parameter_name(parameter)
                }
            })
            .collect();
        Some(format!("fs_main_color({})", arguments?.join(", ")))
    };
    // A shader which culls discards the second side, after the first one is stored
    let other_side = if entry.parameters.iter().any(|parameter| is_side(&parameter)) {
        format!(
            "\n        voxel_store({}, {input}.{point}, -normal, triangle, 0u);",
            shade("false")?
        )
    } else {
        String::new()
    };

    let variant = format!(
        "{}fn vs_main_surface({}) -> {output} {}\n{store}\n\
         @vertex\n\
         fn vs_main(\n    \
             @builtin(vertex_index) index: u32, @builtin(instance_index) axis: u32,\n\
         ) -> {output} {{\n    \
             var out = vs_main_surface(index);\n    \
             out.{position} = voxel_position(out.{point}, axis);\n    \
             return out;\n\
         }}\n\n\
         @fragment\n\
         fn fs_main({}, @builtin(sample_mask) voxel_samples: u32) {{\n    \
             let triangle = cross(dpdx({input}.{point}), dpdy({input}.{point}));\n    \
             if (voxel_is_best_view({input}.{position}.z, triangle)) {{\n        \
                 let flat_normal = pbr_safe_normal(triangle, vec3f(0.0, 0.0, 1.0));\n        \
                 let turned = dot(flat_normal, {input}.{normal}) < 0.0;\n        \
                 let normal = select(flat_normal, -flat_normal, turned);\n        \
                 voxel_store({}, {input}.{point}, normal, triangle, voxel_samples);{other_side}\n    \
             }}\n\
         }}\n",
        &code[..attribute],
        undecorated(index.trim())?,
        &code[brace..],
        own.join(", "),
        shade("true")?,
    );
    // What follows the lighting in its function would never run
    let variant = match variant.split_once(LIGHTING) {
        Some((before, after)) => {
            let end = after.find("\n}")?;
            format!(
                "{before}return pbr_voxel_lighting(albedo, metallic);{}",
                &after[end..]
            )
        }
        None => variant,
    };
    Some(variant.replace(
        "///// INSERT PBR NOISE /////",
        "voxel_split(color, emission.rgb * max(emission.a, 0.0));",
    ))
}

/// The name of the first member of a struct whose declaration fits.
fn struct_member<'a>(code: &'a str, name: &str, fits: impl Fn(&str) -> bool) -> Option<&'a str> {
    let (_, members) = code.split_once(&format!("struct {name} {{"))?;
    let member = members
        .split_once('}')?
        .0
        .lines()
        .find(|member| fits(member.trim().trim_end_matches(',')))?;
    let (declared, _) = member.rsplit_once(':')?;
    declared.rsplit([' ', ')']).next()
}

/// Parse and validate a WGSL module with naga.
pub fn validate_wgsl(source: &str) -> Result<(), String> {
    let module =
        naga::front::wgsl::parse_str(source).map_err(|e| format!("WGSL parse error: {e}"))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|e| format!("WGSL validation error: {e}"))?;
    Ok(())
}

/// Validate every shipped built-in shader with its known descriptors.
#[cfg(test)]
mod tests {
    use super::*;

    fn shader_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("phanimlib")
            .join("shaders")
    }

    fn descriptor(fields: &[(&str, usize, usize, &[usize])]) -> String {
        let mut parts = Vec::new();
        for (name, offset, size, shape) in fields {
            let shape: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
            parts.push(format!(
                "{{\"name\":\"{name}\",\"offset\":{offset},\"size\":{size},\"shape\":[{}],\"kind\":\"f32\"}}",
                shape.join(",")
            ));
        }
        format!(
            "{{\"record_size\":{}, \"fields\":[{}]}}",
            0,
            parts.join(",")
        )
    }

    fn layout(record_size: usize, fields: &[(&str, usize, usize, &[usize])]) -> ShaderLayout {
        let json = if fields.is_empty() {
            format!("{{\"record_size\":{record_size},\"fields\":[]}}")
        } else {
            let mut parts = Vec::new();
            for (name, offset, size, shape) in fields {
                let shape: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
                parts.push(format!(
                    "{{\"name\":\"{name}\",\"offset\":{offset},\"size\":{size},\"shape\":[{}],\"kind\":\"f32\"}}",
                    shape.join(",")
                ));
            }
            format!(
                "{{\"record_size\":{record_size},\"fields\":[{}]}}",
                parts.join(",")
            )
        };
        ShaderLayout::from_json(&json, record_size).unwrap()
    }

    /// As camera.py generates it
    fn lighting_block() -> (String, String) {
        (
            "// LIGHTING_UNIFORMS".to_string(),
            "    sky_light: f32,\n    sky_cover: f32,\n    ambient_share: f32,\n    \
             ao_strength: f32,\n    has_gi: f32,\n    light_colors: array<vec4f, 3>,\n    \
             shadow_columns: array<vec4f, 12>,\n    shadow_settings: array<vec4f, 3>,\n    \
             shadow_depth: array<vec4f, 3>,"
                .to_string(),
        )
    }

    #[test]
    fn loads_and_validates_all_shaders() {
        let dir = shader_dir();
        let common_uniforms = [
            ("is_fixed_in_frame", 0usize, 4usize, &[1usize][..]),
            ("shading", 16, 12, &[3][..]),
            ("pbr_params", 32, 16, &[4][..]),
            ("pbr_emission", 48, 16, &[4][..]),
            ("pbr_options", 64, 16, &[4][..]),
            ("pbr_transmission", 80, 16, &[4][..]),
            ("pbr_rt_samples", 96, 16, &[4][..]),
            ("pbr_optics", 112, 16, &[4][..]),
            ("pbr_optics_extra", 128, 16, &[4][..]),
            ("pbr_light_options", 144, 16, &[4][..]),
            ("clip_plane0", 160, 16, &[4][..]),
            ("clip_plane1", 176, 16, &[4][..]),
            ("clip_plane2", 192, 16, &[4][..]),
            ("clip_plane3", 208, 16, &[4][..]),
            ("style_params", 224, 16, &[4][..]),
            ("style_params_extra", 240, 48, &[3, 4][..]),
            ("model", 288, 48, &[3, 4][..]),
        ];
        let point_uniforms = {
            let mut v = common_uniforms.to_vec();
            v.push(("anti_alias_width", 336, 4, &[1][..]));
            v.push(("joint_roundness", 340, 4, &[1][..]));
            v.push(("flat_stroke", 344, 4, &[1][..]));
            v.push(("stroke_width_in_scene_units", 348, 4, &[1][..]));
            v.push(("unit_normal", 352, 12, &[3][..]));
            v.push(("fill_rgba", 368, 16, &[4][..]));
            v.push(("fill_rgba_end", 384, 16, &[4][..]));
            v.push(("gradient_start", 400, 12, &[3][..]));
            v.push(("gradient_end", 416, 12, &[3][..]));
            v.push(("fill_border_width", 428, 4, &[1][..]));
            v
        };
        let surface_uniforms = {
            let mut v = common_uniforms.to_vec();
            v.push(("resolution", 336, 8, &[2][..]));
            v.push(("closed_axes", 344, 8, &[2][..]));
            v
        };
        let textured_surface_uniforms = {
            let mut v = surface_uniforms.clone();
            v.push(("num_textures", 352, 4, &[1][..]));
            v
        };
        let gltf_surface_uniforms = {
            let mut v = surface_uniforms.clone();
            v.push(("gltf_options", 352, 16, &[4][..]));
            v
        };
        let point_layout = layout(
            40,
            &[
                ("point", 0, 12, &[3]),
                ("stroke_rgba", 12, 16, &[4]),
                ("stroke_width", 28, 4, &[1]),
                ("subpath_range", 32, 8, &[2]),
            ],
        );
        let surface_layout = layout(28, &[("mesh_point", 0, 12, &[3]), ("rgba", 12, 16, &[4])]);
        let textured_surface_layout = layout(
            24,
            &[
                ("mesh_point", 0, 12, &[3]),
                ("im_coords", 12, 8, &[2]),
                ("opacity", 20, 4, &[1]),
            ],
        );
        let gltf_surface_layout = layout(
            52,
            &[
                ("mesh_point", 0, 12, &[3]),
                ("normal", 12, 12, &[3]),
                ("im_coords", 24, 8, &[2]),
                ("opacity", 32, 4, &[1]),
                ("rgba", 36, 16, &[4]),
            ],
        );
        let fractal_layout = layout(12, &[("point", 0, 12, &[3])]);
        let image_layout = layout(
            24,
            &[
                ("point", 0, 12, &[3]),
                ("im_coords", 12, 8, &[2]),
                ("opacity", 20, 4, &[1]),
            ],
        );
        let dot_layout = layout(
            32,
            &[
                ("point", 0, 12, &[3]),
                ("radius", 12, 4, &[1]),
                ("rgba", 16, 16, &[4]),
            ],
        );
        let empty_data = layout(0, &[]);
        let point_u = layout(432, &point_uniforms);
        let surface_u = layout(352, &surface_uniforms);
        let textured_u = layout(368, &textured_surface_uniforms);
        let gltf_u = layout(368, &gltf_surface_uniforms);
        let dot_uniforms = {
            let mut v = common_uniforms.to_vec();
            v.push(("anti_alias_width", 336, 4, &[1][..]));
            v.push(("glow_factor", 340, 4, &[1][..]));
            v
        };
        let dot_u = layout(352, &dot_uniforms);
        let fractal_uniforms = {
            let mut v = common_uniforms.to_vec();
            v.push(("scale_factor", 336, 4, &[1][..]));
            v.push(("offset", 352, 12, &[3][..]));
            v.push(("parameter", 368, 8, &[2][..]));
            v.push(("opacity", 376, 4, &[1][..]));
            v.push(("n_steps", 380, 4, &[1][..]));
            v.push(("mandelbrot", 384, 4, &[1][..]));
            v.push(("colors", 400, 144, &[9, 4][..]));
            v
        };
        let fractal_u = layout(544, &fractal_uniforms);
        let wave_optics_uniforms = {
            let mut v = common_uniforms.to_vec();
            v.push(("mode", 336, 4, &[1][..]));
            v.push(("wavelength", 340, 4, &[1][..]));
            v.push(("opacity", 344, 4, &[1][..]));
            v.push(("brightness", 348, 4, &[1][..]));
            v.push(("color", 352, 16, &[4][..]));
            v.push(("slit_width", 368, 4, &[1][..]));
            v.push(("separation", 372, 4, &[1][..]));
            v.push(("n_slits", 376, 4, &[1][..]));
            v.push(("distance", 380, 4, &[1][..]));
            v.push(("field_width", 384, 4, &[1][..]));
            v.push(("aperture", 388, 4, &[1][..]));
            v.push(("phase", 392, 4, &[1][..]));
            v.push(("n_sources", 396, 4, &[1][..]));
            v.push(("intensity_display", 400, 4, &[1][..]));
            v.push(("sources", 416, 256, &[16, 4][..]));
            v
        };
        let wave_optics_u = layout(672, &wave_optics_uniforms);
        let newton_uniforms = {
            let mut v = common_uniforms.to_vec();
            v.push(("scale_factor", 336, 4, &[1][..]));
            v.push(("offset", 352, 12, &[3][..]));
            v.push(("n_roots", 364, 4, &[1][..]));
            v.push(("n_steps", 368, 4, &[1][..]));
            v.push(("julia_highlight", 372, 4, &[1][..]));
            v.push(("saturation_factor", 376, 4, &[1][..]));
            v.push(("black_for_cycles", 380, 4, &[1][..]));
            v.push(("is_parameter_space", 384, 4, &[1][..]));
            v.push(("coefs", 400, 96, &[6, 4][..]));
            v.push(("roots", 496, 80, &[5, 4][..]));
            v.push(("colors", 576, 80, &[5, 4][..]));
            v
        };
        let newton_u = layout(656, &newton_uniforms);

        let plain_uniforms = layout(336, &common_uniforms);
        let video_uniforms = {
            let mut v = common_uniforms.to_vec();
            v.push(("frame", 336, 4, &[1][..]));
            v
        };
        let video_u = layout(352, &video_uniforms);
        type ShaderCase<'a> = (
            &'a str,
            &'a ShaderLayout,
            &'a ShaderLayout,
            &'a [&'a str],
            &'a [&'a str],
            &'a [(&'a str, &'a str)],
        );
        let shaders: &[ShaderCase] = &[
            ("fill.wgsl", &point_layout, &point_u, &[], &[], &[]),
            ("stroke.wgsl", &point_layout, &point_u, &[], &[], &[]),
            ("surface.wgsl", &surface_layout, &surface_u, &[], &[], &[]),
            (
                "shadow_surface.wgsl",
                &surface_layout,
                &surface_u,
                &[],
                &[],
                &[],
            ),
            (
                "shadow_styled_surface.wgsl",
                &surface_layout,
                &surface_u,
                &[],
                &[],
                &[],
            ),
            (
                "shadow_cutout.wgsl",
                &gltf_surface_layout,
                &gltf_u,
                &["BaseColorTexture"],
                &["2d"],
                &[],
            ),
            (
                "shadow_tint.wgsl",
                &surface_layout,
                &surface_u,
                &[],
                &[],
                &[],
            ),
            (
                "shadow_tint_gltf.wgsl",
                &gltf_surface_layout,
                &gltf_u,
                &["BaseColorTexture"],
                &["2d"],
                &[],
            ),
            ("glass_data.wgsl", &empty_data, &point_u, &[], &[], &[]),
            (
                "temporal_surface.wgsl",
                &surface_layout,
                &surface_u,
                &[],
                &[],
                &[],
            ),
            (
                "prepass_surface.wgsl",
                &surface_layout,
                &surface_u,
                &[],
                &[],
                &[],
            ),
            (
                "prepass_gltf.wgsl",
                &gltf_surface_layout,
                &gltf_u,
                &["BaseColorTexture"],
                &["2d"],
                &[],
            ),
            (
                "textured_surface.wgsl",
                &textured_surface_layout,
                &textured_u,
                &["LightTexture", "DarkTexture"],
                &["2d", "2d"],
                &[],
            ),
            (
                "gltf_surface.wgsl",
                &gltf_surface_layout,
                &gltf_u,
                &[
                    "BaseColorTexture",
                    "MetallicRoughnessTexture",
                    "NormalTexture",
                    "EmissiveTexture",
                    "OcclusionTexture",
                ],
                &["2d", "2d", "2d", "2d", "2d"],
                &[(
                    "///// INSERT TRIANGLE NORMAL OVERRIDE /////",
                    "out.normal = normalize(read_vec3(vertex_index, DATA_OFFSET_normal));",
                )],
            ),
            (
                "image.wgsl",
                &image_layout,
                &plain_uniforms,
                &["Texture"],
                &["2d"],
                &[],
            ),
            (
                "video.wgsl",
                &image_layout,
                &video_u,
                &["Texture"],
                &["2d-array"],
                &[],
            ),
            (
                "skybox.wgsl",
                &image_layout,
                &plain_uniforms,
                &["Texture"],
                &["2d"],
                &[],
            ),
            ("true_dot.wgsl", &dot_layout, &dot_u, &[], &[], &[]),
            (
                "mandelbrot_fractal.wgsl",
                &fractal_layout,
                &fractal_u,
                &[],
                &[],
                &[],
            ),
            (
                "wave_optics.wgsl",
                &fractal_layout,
                &wave_optics_u,
                &[],
                &[],
                &[],
            ),
            (
                "newton_fractal.wgsl",
                &fractal_layout,
                &newton_u,
                &[],
                &[],
                &[],
            ),
            ("present.wgsl", &empty_data, &plain_uniforms, &[], &[], &[]),
            (
                "shadow_mips.wgsl",
                &empty_data,
                &plain_uniforms,
                &[],
                &[],
                &[],
            ),
            ("upscale.wgsl", &empty_data, &plain_uniforms, &[], &[], &[]),
            ("voxels.wgsl", &empty_data, &plain_uniforms, &[], &[], &[]),
            (
                "voxel_light.wgsl",
                &empty_data,
                &plain_uniforms,
                &[],
                &[],
                &[],
            ),
            (
                "voxel_cones.wgsl",
                &empty_data,
                &plain_uniforms,
                &[],
                &[],
                &[],
            ),
            (
                "voxel_surface.wgsl",
                &surface_layout,
                &surface_u,
                &[],
                &[],
                &[],
            ),
            (
                "screen_shadows.wgsl",
                &empty_data,
                &plain_uniforms,
                &[],
                &[],
                &[],
            ),
            (
                "reflections.wgsl",
                &empty_data,
                &plain_uniforms,
                &[],
                &[],
                &[],
            ),
            (
                "reflection_data.wgsl",
                &empty_data,
                &plain_uniforms,
                &[],
                &[],
                &[],
            ),
            (
                "reflection_levels.wgsl",
                &empty_data,
                &plain_uniforms,
                &[],
                &[],
                &[],
            ),
            (
                "ambient_occlusion.wgsl",
                &empty_data,
                &plain_uniforms,
                &[],
                &[],
                &[],
            ),
        ];
        let store = read_shader_file("inserts/voxel_store.wgsl", &dir).unwrap();
        let glass = read_shader_file("inserts/glass.wgsl", &dir).unwrap();
        for (file, data, uniforms, textures, kinds, replacements) in shaders {
            let names: Vec<String> = textures.iter().map(|s| s.to_string()).collect();
            let kinds: Vec<String> = kinds.iter().map(|s| s.to_string()).collect();
            let reps: Vec<(String, String)> = replacements
                .iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .chain([lighting_block()])
                .collect();
            if [
                "present.wgsl",
                "shadow_mips.wgsl",
                "upscale.wgsl",
                "ambient_occlusion.wgsl",
                "screen_shadows.wgsl",
                "voxels.wgsl",
                "voxel_light.wgsl",
                "voxel_cones.wgsl",
                "reflections.wgsl",
                "reflection_data.wgsl",
                "reflection_levels.wgsl",
                "glass_data.wgsl",
            ]
            .contains(file)
            {
                // These are standalone texture shaders, not mobject shaders.
                let source = read_shader_file(file, &dir).unwrap();
                let (marker, members) = lighting_block();
                validate_wgsl(&source.replace(&marker, &members))
                    .unwrap_or_else(|e| panic!("{file}: {e}"));
                continue;
            }
            let code = build_shader_source(file, &dir, data, uniforms, &names, &kinds, &reps)
                .unwrap_or_else(|e| panic!("{file}: {e}"));
            validate_wgsl(&code).unwrap_or_else(|e| panic!("{file}: {e}"));
            let is_drawn_in_scene = !["shadow_", "prepass_", "temporal_"]
                .iter()
                .any(|pass| file.starts_with(pass));
            if is_drawn_in_scene {
                let variant = reflection_variant(&code).unwrap_or_else(|| panic!("{file}"));
                validate_wgsl(&variant).unwrap_or_else(|e| panic!("reflections of {file}: {e}"));
                if let Some(variant) = glass_variant(&code, &glass) {
                    validate_wgsl(&variant).unwrap_or_else(|e| panic!("glass of {file}: {e}"));
                }
            }
            // Every shader of a surface bounces light
            if [
                "surface.wgsl",
                "textured_surface.wgsl",
                "gltf_surface.wgsl",
                "voxel_surface.wgsl",
            ]
            .contains(file)
            {
                assert!(glass_variant(&code, &glass).is_some(), "{file}");
                let variant = voxel_variant(&code, &store).unwrap();
                assert!(variant.contains("return pbr_voxel_lighting("));
                assert!(variant.contains("    voxel_split("));
                assert_eq!(
                    variant
                        .matches("        voxel_store(fs_main_color(")
                        .count(),
                    if *file == "voxel_surface.wgsl" { 1 } else { 2 },
                );
                validate_wgsl(&variant).unwrap_or_else(|e| panic!("voxels of {file}: {e}"));
            }
        }
    }

    #[test]
    fn pbr_ray_tracing_variant_validates() {
        let dir = shader_dir();
        let common_uniforms = [
            ("is_fixed_in_frame", 0usize, 4usize, &[1usize][..]),
            ("shading", 16, 12, &[3][..]),
            ("pbr_params", 32, 16, &[4][..]),
            ("pbr_emission", 48, 16, &[4][..]),
            ("pbr_options", 64, 16, &[4][..]),
            ("pbr_transmission", 80, 16, &[4][..]),
            ("pbr_rt_samples", 96, 16, &[4][..]),
            ("pbr_optics", 112, 16, &[4][..]),
            ("pbr_optics_extra", 128, 16, &[4][..]),
            ("pbr_light_options", 144, 16, &[4][..]),
            ("clip_plane0", 160, 16, &[4][..]),
            ("clip_plane1", 176, 16, &[4][..]),
            ("clip_plane2", 192, 16, &[4][..]),
            ("clip_plane3", 208, 16, &[4][..]),
            ("style_params", 224, 16, &[4][..]),
            ("style_params_extra", 240, 48, &[3, 4][..]),
            ("model", 288, 48, &[3, 4][..]),
        ];
        let mut surface_uniforms = common_uniforms.to_vec();
        surface_uniforms.push(("resolution", 336, 8, &[2][..]));
        surface_uniforms.push(("closed_axes", 344, 8, &[2][..]));
        let surface_layout = layout(28, &[("mesh_point", 0, 12, &[3]), ("rgba", 12, 16, &[4])]);
        let surface_u = layout(352, &surface_uniforms);
        let rt_source = read_shader_file("inserts/pbr_rt.wgsl", &dir).unwrap();
        let (directives, body) = split_enable_directives(&rt_source);
        assert!(directives.contains("enable wgpu_ray_query;"));
        assert!(body.contains("@group(3) @binding(0) var tlas: acceleration_structure;"));
        let replacements = vec![
            ("///// INSERT PBR RAY TRACING /////".to_string(), body),
            (
                "///// INSERT PBR RAY TRACING LIGHTING /////".to_string(),
                "return pbr_rt_lighting_ex(albedo, metallic, roughness_in, \
                 specular, point, normal_in, ambient_scale);"
                    .to_string(),
            ),
            lighting_block(),
        ];
        let code = build_shader_source_with_directives(
            "surface.wgsl",
            &dir,
            &surface_layout,
            &surface_u,
            &[],
            &[],
            &replacements,
            &directives,
        )
        .unwrap();
        assert!(code.trim_start().starts_with("enable wgpu_ray_query;"));
        assert!(code.contains("fn pbr_rt_shadow_transmittance("));
        assert!(code.contains("fn pbr_rt_surface_transmittance("));
        assert!(code.contains("const PBR_RT_MAX_ATTENUATION_HITS: i32 = 8;"));
        assert!(code.contains("const PBR_RT_PREVIEW_MAX_ATTENUATION_HITS: i32 = 4;"));
        assert!(code.contains("const PBR_RT_MAX_INTERFACES: i32 = 8;"));
        assert!(code.contains("const PBR_RT_PREVIEW_MAX_INTERFACES: i32 = 4;"));
        assert!(code.contains("const PBR_RT_MAX_BOUNCES: i32 = 3;"));
        assert!(code.contains("const PBR_RT_PREVIEW_MAX_BOUNCES: i32 = 1;"));
        assert!(code.contains("const PBR_RT_MAX_PATH_SEGMENTS: i32 = 10;"));
        assert!(code.contains("const PBR_RT_PREVIEW_MAX_PATH_SEGMENTS: i32 = 6;"));
        assert!(code.contains("const PBR_RT_MAX_MEDIUM_STACK: u32 = 8u;"));
        assert!(code.contains("const PBR_RT_PREVIEW_MAX_SHADOW_SAMPLES: i32 = 4;"));
        assert!(code.contains("const PBR_RT_PREVIEW_MAX_AO_SAMPLES: i32 = 8;"));
        assert!(code.contains("const PBR_RT_PREVIEW_MAX_REFLECTION_SAMPLES: i32 = 8;"));
        assert!(code.contains("fn pbr_rt_trace_path("));
        assert!(code.contains("fn pbr_fresnel_dielectric("));
        assert!(code.contains("return pbr_rt_lighting_ex("));
        validate_wgsl(&code).unwrap();
        let noisy = noise_variant(&code).unwrap();
        assert!(noisy.contains("const PBR_RT_MEASURES_NOISE: bool = true;"));
        assert!(!noisy.contains("INSERT PBR NOISE"));
        validate_wgsl(&noisy).unwrap();
        let plain = build_shader_source(
            "surface.wgsl",
            &dir,
            &surface_layout,
            &surface_u,
            &[],
            &[],
            &[lighting_block()],
        )
        .unwrap();
        assert!(!plain.contains("enable wgpu_ray_query;"));
        assert!(!plain.contains("var tlas: acceleration_structure;"));
        assert!(!plain.contains("pbr_rt_lighting_ex"));
        validate_wgsl(&plain).unwrap();
        let noisy = noise_variant(&plain).unwrap();
        assert!(noisy.contains("let noise = 0.0 * color.a"));
        validate_wgsl(&noisy).unwrap();
    }

    #[test]
    fn planets_and_stars_have_voxel_variants_and_odd_shaders_have_none() {
        let store = read_shader_file("inserts/voxel_store.wgsl", &shader_dir()).unwrap();
        for file in ["planet.wgsl", "star.wgsl"] {
            // Their uniforms are laid out in Python, so test_voxel_gi.py draws them
            let source = read_shader_file(file, &shader_dir()).unwrap();
            let variant = voxel_variant(&source, &store).unwrap();
            assert_eq!(variant.matches("voxel_store(fs_main_color(in)").count(), 1);
        }
        let source = read_shader_file("surface.wgsl", &shader_dir()).unwrap();
        for (old, new) in [
            (
                "    @location(2) point: vec3f,",
                "    @location(2) place: vec3f,",
            ),
            ("-> @location(0) vec4f", "-> TwoColors"),
            (
                "    in: VertexOutput,",
                "    in: VertexOutput, @builtin(sample_index) i: u32,",
            ),
        ] {
            assert!(source.contains(old));
            assert!(voxel_variant(&source.replace(old, new), &store).is_none());
        }
    }

    #[test]
    fn voxel_sums_do_not_overflow() {
        let source = read_shader_file("inserts/voxel_volume.wgsl", &shader_dir()).unwrap();
        let constant = |name| u64::from(int_constant(&source, name).unwrap());
        // Normals and places are signed, and a place is up to half the diagonal of a voxel away
        let fragments = constant("VOXEL_MOST_FRAGMENTS");
        assert!(fragments * constant("VOXEL_STEPS") <= i32::MAX as u64);
        assert!(2 * fragments < 1 << 16);

        // A block has 8 voxels with two sides. The weight of a fragment is at most three times
        // the share of a pixel in the face of the block.
        let pixels = (2 * constant("VOXEL_PIXELS")).pow(2);
        let fragments = 8 * constant("VOXEL_SIDES") * fragments;
        let steps = constant("VOXEL_GLOW_AREA_STEPS");
        assert!(3 * fragments * steps / pixels <= u64::from(u32::MAX));
        // Light and signed areas end with the most area, but for what the GPU draws at once
        let most = 2 * constant("VOXEL_GLOW_MOST_AREA");
        let light = constant("VOXEL_GLOW_LIGHT_STEPS") * constant("VOXEL_BRIGHTEST");
        assert!(most * light <= u64::from(u32::MAX));
        assert!(most * steps <= i32::MAX as u64);
        assert_eq!(
            constant("VOXEL_PIXELS"),
            u64::from(crate::voxels::PIXELS_PER_VOXEL)
        );
        assert_eq!(
            constant("VOXEL_SAMPLES"),
            u64::from(crate::pipeline::VOXEL_TARGET_SAMPLES)
        );
    }

    #[test]
    fn placeholder_descriptor_is_unused() {
        // Keeps the helper referenced if fields change.
        let _ = descriptor(&[]);
    }

    #[test]
    fn int_constant_reads_declarations() {
        let source = "// comment\nconst MAX_STEPS: i32 = 32;\nconst VERTS: u32 = 6u;\n";
        assert_eq!(int_constant(source, "MAX_STEPS"), Some(32));
        assert_eq!(int_constant(source, "VERTS"), Some(6));
        assert_eq!(int_constant(source, "MISSING"), None);
    }

    #[test]
    fn frame_uniforms_are_found_in_code_only() {
        let code = "a = frame.time; // frame.view\n b = previous_frame.fovy + frame.exposure2";
        assert_eq!(frame_uniforms_read(code), ["time", "exposure2"]);
        assert!(frame_uniforms_read("/* frame.time */ point + normal").is_empty());
    }

    #[test]
    fn shaders_declare_constants_that_other_code_reads() {
        let dir = shader_dir();
        // material.rs counts stroke vertices from MAX_STEPS.
        let stroke = read_shader_file("stroke.wgsl", &dir).unwrap();
        assert!(int_constant(&stroke, "MAX_STEPS").is_some());
        // temporal.rs reads what is known of a surface's last frame, and
        // material.rs switches on STYLE_READS_TIME.
        let temporal = read_shader_file("temporal_surface.wgsl", &dir).unwrap();
        for name in ["HISTORY_NONE", "HISTORY_STILL", "HISTORY_MOVED"] {
            assert!(int_constant(&temporal, name).is_some());
        }
        assert!(temporal.contains("const STYLE_READS_TIME: bool = false;"));
        let accumulate = read_shader_file("postprocess/rt_accumulate.wgsl", &dir).unwrap();
        assert!(int_constant(&accumulate, "HAS_AVERAGE").is_some());
        let ray_tracing = read_shader_file("inserts/pbr_rt.wgsl", &dir).unwrap();
        assert_eq!(
            int_constant(&ray_tracing, "PBR_RT_SHADOW_MASK"),
            Some(crate::acceleration::SHADOW_INSTANCE_MASK as u32),
        );
        // Python reads COLORMAP_STOPS from this insert at import.
        let finalize = read_shader_file("inserts/finalize_color.wgsl", &dir).unwrap();
        assert!(int_constant(&finalize, "COLORMAP_STOPS").is_some());
        assert_eq!(
            int_constant(&finalize, "PBR_LIGHTS"),
            Some(crate::renderer::SHADOW_LAYERS as u32),
        );
    }
}
