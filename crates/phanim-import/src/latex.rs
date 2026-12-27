//! LaTeX toolchain runner and template reader.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use phanim_core::error::CoreError;

static NEXT_WORKING_ID: AtomicU64 = AtomicU64::new(0);

fn unique_working_paths(temp_dir: &Path, dvi_ext: &str) -> (PathBuf, PathBuf) {
    let call_id = NEXT_WORKING_ID.fetch_add(1, Ordering::Relaxed);
    let stem = format!("working-{}-{call_id}", std::process::id());
    (
        temp_dir.join(format!("{stem}.tex")),
        temp_dir.join(format!("{stem}{dvi_ext}")),
    )
}

struct TempFiles(Vec<PathBuf>);

impl Drop for TempFiles {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

fn normalize_template_name(name: &str) -> String {
    name.replace(' ', "_").to_ascii_lowercase()
}

/// Parse the small subset of `tex_templates.yml` used by phanim.
pub fn read_tex_template(yaml: &str, template_name: &str) -> Result<(String, String), CoreError> {
    let wanted = normalize_template_name(template_name);
    let mut templates: Vec<(String, String, String)> = Vec::new();
    let mut current_name: Option<String> = None;
    let mut compiler = String::new();
    let mut preamble: Option<String> = None;
    let mut in_preamble = false;
    let mut preamble_lines: Vec<String> = Vec::new();

    let finish = |templates: &mut Vec<(String, String, String)>,
                  name: &mut Option<String>,
                  compiler: &mut String,
                  preamble: &mut Option<String>,
                  in_preamble: &mut bool,
                  lines: &mut Vec<String>| {
        if *in_preamble {
            let mut text = lines.join("\n");
            while text.ends_with('\n') {
                text.pop();
            }
            *preamble = Some(text);
        }
        if let Some(name) = name.take() {
            let body = preamble.take().unwrap_or_default();
            templates.push((name, std::mem::take(compiler), body));
        }
        lines.clear();
        *in_preamble = false;
    };

    for raw_line in yaml.lines() {
        let line = raw_line.trim_end_matches('\r');
        if in_preamble {
            if line.trim().is_empty() || line.starts_with(' ') || line.starts_with('\t') {
                let stripped = line.strip_prefix("    ").unwrap_or(line);
                preamble_lines.push(stripped.to_string());
                continue;
            }
            finish(
                &mut templates,
                &mut current_name,
                &mut compiler,
                &mut preamble,
                &mut in_preamble,
                &mut preamble_lines,
            );
        }
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        if !line.starts_with(' ') && line.trim_end().ends_with(':') {
            finish(
                &mut templates,
                &mut current_name,
                &mut compiler,
                &mut preamble,
                &mut in_preamble,
                &mut preamble_lines,
            );
            current_name = Some(
                line.trim_end()
                    .trim_end_matches(':')
                    .trim()
                    .to_ascii_lowercase(),
            );
            continue;
        }
        if current_name.is_none() {
            continue;
        }
        let trimmed = line.trim();
        if let Some(value) = trimmed.strip_prefix("compiler:") {
            compiler = value
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .to_string();
        } else if let Some(value) = trimmed.strip_prefix("preamble:") {
            let value = value.trim();
            if value == "|-" || value == "|" || value == ">" {
                in_preamble = true;
                preamble_lines.clear();
            } else if value.is_empty() || value == "\"\"" || value == "''" {
                preamble = Some(String::new());
            } else {
                preamble = Some(value.trim_matches('"').trim_matches('\'').to_string());
            }
        }
    }
    finish(
        &mut templates,
        &mut current_name,
        &mut compiler,
        &mut preamble,
        &mut in_preamble,
        &mut preamble_lines,
    );

    let find = |name: &str| templates.iter().find(|(key, _, _)| key == name);
    let chosen = find(&wanted).or_else(|| find("default")).ok_or_else(|| {
        CoreError::value_error(format!("cannot find LaTeX template {template_name:?}"))
    })?;
    Ok((chosen.1.clone(), chosen.2.clone()))
}

fn extract_latex_error(log_content: &str) -> Option<String> {
    let marker = log_content.find("\n! ")?;
    let rest = &log_content[marker + 3..];
    let mut lines = rest.lines();
    let first = lines.next().unwrap_or("");
    let second = lines.next().unwrap_or("");
    if second.is_empty() {
        Some(format!("{first}\n"))
    } else {
        Some(format!("{first}\n{second}\n"))
    }
}

/// Compile a full TeX document and convert its DVI/XDV output with dvisvgm.
pub fn full_tex_to_svg(
    full_tex: &str,
    compiler: &str,
    cache_dir: &str,
) -> Result<String, CoreError> {
    let dvi_ext = match compiler {
        "latex" => ".dvi",
        "xelatex" => ".xdv",
        other => {
            return Err(CoreError::value_error(format!(
                "Compiler '{other}' is not implemented"
            )));
        }
    };
    let temp_dir = PathBuf::from(cache_dir);
    fs::create_dir_all(&temp_dir).map_err(|e| {
        CoreError::runtime_error(format!("cannot create LaTeX cache directory: {e}"))
    })?;
    let (tex_path, dvi_path) = unique_working_paths(&temp_dir, dvi_ext);
    let _cleanup = TempFiles(vec![
        tex_path.clone(),
        dvi_path.clone(),
        tex_path.with_extension("log"),
        tex_path.with_extension("aux"),
        tex_path.with_extension("out"),
    ]);
    fs::write(&tex_path, full_tex)
        .map_err(|e| CoreError::runtime_error(format!("cannot write LaTeX source: {e}")))?;
    let _ = fs::remove_file(&dvi_path);

    let mut command = Command::new(compiler);
    if compiler == "xelatex" {
        command.arg("-no-pdf");
    }
    command
        .arg("-interaction=batchmode")
        .arg("-halt-on-error")
        .arg(format!("-output-directory={}", temp_dir.display()))
        .arg(tex_path.to_string_lossy().replace('\\', "/"));
    let output = command
        .output()
        .map_err(|e| CoreError::runtime_error(format!("failed to run {compiler}: {e}")))?;
    if !output.status.success() {
        let error_str = fs::read(tex_path.with_extension("log"))
            .ok()
            .and_then(|content| extract_latex_error(&String::from_utf8_lossy(&content)));
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let message = error_str
            .filter(|text| !text.is_empty())
            .or_else(|| (!stderr.is_empty()).then_some(stderr))
            .unwrap_or_else(|| "LaTeX compilation failed".to_string());
        return Err(CoreError::runtime_error(message));
    }

    let dvi_arg = dvi_path.to_string_lossy().to_string();
    let svg_output = Command::new("dvisvgm")
        .args([dvi_arg.as_str(), "-n", "-v", "0", "--stdout"])
        .output()
        .map_err(|e| CoreError::runtime_error(format!("failed to run dvisvgm: {e}")))?;
    if !svg_output.status.success() {
        let stderr = String::from_utf8_lossy(&svg_output.stderr)
            .trim()
            .to_string();
        let message = if stderr.is_empty() {
            "dvisvgm failed to convert DVI to SVG".to_string()
        } else {
            stderr
        };
        return Err(CoreError::runtime_error(message));
    }
    String::from_utf8(svg_output.stdout)
        .map_err(|e| CoreError::runtime_error(format!("dvisvgm output is not UTF-8: {e}")))
}

pub fn template_path_from_str(path: &str) -> &Path {
    Path::new(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_template_subset() {
        let yaml = "default:\n  description: \"\"\n  compiler: latex\n  preamble: |-\n    \\usepackage{amsmath}\n    \\usepackage{xcolor}\nempty:\n  compiler: xelatex\n  preamble: \"\"\n";
        let (compiler, preamble) = read_tex_template(yaml, "default").unwrap();
        assert_eq!(compiler, "latex");
        assert_eq!(preamble, "\\usepackage{amsmath}\n\\usepackage{xcolor}");
        let (compiler, preamble) = read_tex_template(yaml, "empty").unwrap();
        assert_eq!(compiler, "xelatex");
        assert_eq!(preamble, "");
        let (compiler, _) = read_tex_template(yaml, "missing").unwrap();
        assert_eq!(compiler, "latex");
    }

    #[test]
    fn working_paths_are_unique() {
        let temp_dir = Path::new("cache");
        let (first_tex, first_dvi) = unique_working_paths(temp_dir, ".dvi");
        let (second_tex, second_dvi) = unique_working_paths(temp_dir, ".dvi");
        assert_ne!(first_tex, second_tex);
        assert_ne!(first_dvi, second_dvi);
        assert_eq!(first_tex.parent(), Some(temp_dir));
        assert_eq!(
            first_tex.extension().and_then(|ext| ext.to_str()),
            Some("tex")
        );
        assert_eq!(
            first_dvi.extension().and_then(|ext| ext.to_str()),
            Some("dvi")
        );
    }

    #[test]
    fn temporary_files_are_removed() {
        let id = NEXT_WORKING_ID.fetch_add(1, Ordering::Relaxed);
        let temp_dir =
            std::env::temp_dir().join(format!("phanim-latex-test-{}-{id}", std::process::id()));
        fs::create_dir_all(&temp_dir).unwrap();
        let tex_path = temp_dir.join("working.tex");
        let dvi_path = temp_dir.join("working.dvi");
        fs::write(&tex_path, "x").unwrap();
        fs::write(&dvi_path, "x").unwrap();
        {
            let _cleanup = TempFiles(vec![tex_path.clone(), dvi_path.clone()]);
        }
        assert!(!tex_path.exists());
        assert!(!dvi_path.exists());
        let _ = fs::remove_dir(&temp_dir);
    }
}
