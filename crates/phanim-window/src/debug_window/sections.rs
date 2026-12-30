//! What the sections of the profiler are called, and what makes them cheaper.

pub(super) struct Section {
    /// What the code calls it.
    name: &'static str,
    pub title: &'static str,
    pub hint: &'static str,
}

const fn section(name: &'static str, title: &'static str, hint: &'static str) -> Section {
    Section { name, title, hint }
}

/// The parts of the CPU side with a name of ours. Updaters, animations and scopes of a scene have
/// names that need no explanation.
const CPU: &[Section] = &[
    section(
        "playback",
        "playback",
        "The work for the picture on screen.",
    ),
    section(
        "building",
        "building ahead",
        "Work of construct() between two pictures, while the preview builds the scene ahead of the \
         playhead. It ends once the scene is built, and playback alone is not slowed down by it.",
    ),
    section(
        "waiting",
        "waiting",
        "Time left over: waiting for the next picture to be due, for the screen or for the GPU.",
    ),
    section(
        "events",
        "events",
        "Handles the mouse, the keyboard and what the scene does with them.",
    ),
    section(
        "watching files",
        "watching files",
        "Looks for changed source files, for the hot reload.",
    ),
    section(
        "interface state",
        "interface state",
        "Collects what the controls over the preview show.",
    ),
    section(
        "updaters",
        "updaters",
        "The updaters of the scene, each by its name. Split a slow one up with \
         self.profile(\"name\").",
    ),
    section(
        "animations",
        "animations",
        "The animations that are playing, each by its type. Mobjects with fewer points are \
         cheaper to animate.",
    ),
    section(
        "starting animations",
        "starting animations",
        "Copies and aligns the mobjects of animations that begin. It only happens once for each.",
    ),
    section(
        "recording",
        "recording",
        "Keeps the frame for the timeline. Mobjects that did not change cost next to nothing.",
    ),
    section(
        "memory budget",
        "memory budget",
        "Packs recorded frames, and moves them to disk past timeline.memory_budget_mb.",
    ),
    section(
        "restoring the scene",
        "restoring the scene",
        "Gives the mobjects the state of the frame on screen, so that the scene can react to you.",
    ),
    section(
        "finding the state",
        "finding the state",
        "Gets the recorded frame at the playhead, which may have to be unpacked or read from disk.",
    ),
    section(
        "camera",
        "camera",
        "Works out the view, the lights and the settings of the frame.",
    ),
    section(
        "describing mobjects",
        "describing mobjects",
        "Lists what to draw. It grows with the number of mobjects, not with their points.",
    ),
    section("drawing", "drawing", "Hands the frame to the renderer."),
    section(
        "rendering",
        "rendering",
        "The renderer's work on the CPU. What the GPU does is in the other table.",
    ),
    section(
        "reading inputs",
        "reading inputs",
        "Reads the list of what to draw. It grows with the number of mobjects.",
    ),
    section(
        "targets and uniforms",
        "targets and uniforms",
        "Prepares the images to draw into, which are new after a change of size or antialiasing.",
    ),
    section(
        "syncing draws",
        "comparing with the last frame",
        "Finds out what changed, and uploads new points. Mobjects that keep their shape are \
         cheaper.",
    ),
    section(
        "uploading textures",
        "uploading textures",
        "Sends new or changed images to the GPU.",
    ),
    section(
        "uploading mobjects",
        "uploading mobjects",
        "Sends the settings of the mobjects to the GPU. It grows with their number.",
    ),
    section(
        "binding",
        "binding",
        "Tells the GPU which textures belong to what, and picks the strongest lamps.",
    ),
    section(
        "draw commands",
        "draw commands",
        "Records how to draw the scene. It is used again while the same things are drawn.",
    ),
    section(
        "shadows, voxels, rays",
        "shadows, bounces, rays",
        "Prepares shadow maps, bounced light and ray tracing. A lower pbr_quality has less of it.",
    ),
    section(
        "encoding",
        "writing GPU commands",
        "Writes down the commands of the frame for the GPU.",
    ),
    section(
        "submitting",
        "submitting",
        "Hands the commands and the uploads to the GPU driver.",
    ),
    section(
        "tidying up",
        "tidying up",
        "Forgets mobjects that are gone.",
    ),
    section(
        "reading back",
        "reading back",
        "Copies the picture from the GPU, as the window could not take it directly.",
    ),
    section(
        "presenting",
        "presenting",
        "Shows the picture in the window, without the time spent waiting for the screen.",
    ),
    section(
        "interface",
        "controls",
        "Lays out the controls over the preview.",
    ),
    section(
        "profiler",
        "profiler",
        "What measuring costs by itself. It ends when this tab is closed.",
    ),
];

/// The parts of the GPU side. `"post/bloom"` is the part `bloom` of `post`.
const GPU: &[Section] = &[
    section(
        "accel",
        "ray tracing structures",
        "Builds what rays are traced against. Ray-traced surfaces that change their shape or color \
         cost time here. Those that stand still or only move do not.",
    ),
    section(
        "shadow",
        "shadow maps",
        "Draws what casts shadows, once for each light. Maps are smaller with \
         pbr_quality = \"low\" or enable_shadows(resolution=1024).",
    ),
    section(
        "sky",
        "light of the sky",
        "Works out the light that comes from the sky, only in frames in which it changed.",
    ),
    section(
        "voxels",
        "light grid",
        "Draws surfaces into the grid that light bounces in. The grid is coarser with a lower \
         pbr_quality, and set_pbr_quality(..., gi=False) turns it off.",
    ),
    section(
        "prepass",
        "surfaces for light",
        "Draws surfaces once ahead of the picture, to find soft shadows, ambient occlusion and \
         bounced light on them. Only pbr_quality = \"off\" does without.",
    ),
    section(
        "soft",
        "soft shadows",
        "Takes more samples with a higher pbr_quality.",
    ),
    section(
        "ao",
        "ambient occlusion",
        "Darkens corners. It takes fewer samples with a lower pbr_quality.",
    ),
    section(
        "lamps",
        "lamps",
        "Light and shadows of the strongest lamps: 16 with pbr_quality = \"high\", 8 with \
         \"medium\", and none with \"low\".",
    ),
    section(
        "cones",
        "bounced light",
        "Collects the light that reaches each place from other surfaces. It is cheaper with a \
         lower pbr_quality, and set_pbr_quality(..., gi=False) turns it off.",
    ),
    section(
        "depth",
        "depths",
        "Draws the depths of plain surfaces, so that hidden ones need no light. That saves time in \
         \"scene\".",
    ),
    section(
        "scene",
        "scene",
        "Draws the mobjects, with their light and rays. It grows with the render scale and the \
         antialiasing (samples of the scene). With ray tracing, lower rt_ao_samples first, then \
         rt_shadow_samples and rt_reflection_samples.",
    ),
    section(
        "reflections",
        "reflections",
        "Finds what surfaces reflect of the scene around them. It grows with the area of smooth \
         surfaces and the render scale. set_pbr_quality(..., reflections=False) turns it off.",
    ),
    section(
        "glass/depths",
        "glass, depths behind",
        "Finds how far away everything behind glass is. It grows with the render scale alone.",
    ),
    section(
        "glass/surfaces",
        "glass",
        "Surfaces with transmission, those of glTF files that blend, and all that is drawn in \
         front of them. Glass that overlaps other glass costs more, up to the layers of the PBR \
         quality.",
    ),
    section(
        "temporal",
        "averaging frames",
        "Averages ray-traced frames with the ones before, only in the preview. \
         camera.temporal_history = False turns it off, but \"scene\" then traces more rays.",
    ),
    section(
        "post",
        "effects",
        "What happens to the finished picture. All of it grows with the render scale.",
    ),
    section(
        "post/depth",
        "copying depths",
        "Prepares the depths for effects that read them.",
    ),
    section(
        "post/denoise",
        "ray tracing denoiser",
        "Smooths the noise of ray tracing. RTDenoise(levels=1) is cheaper, and \
         RTDenoise(enabled=False) turns it off.",
    ),
    section(
        "post/bloom",
        "bloom",
        "The glow around bright things, from the Bloom effect.",
    ),
    section(
        "post/shader 1",
        "custom shader 1",
        "The first custom effect of the camera.",
    ),
    section(
        "post/shader 2",
        "custom shader 2",
        "The second custom effect of the camera.",
    ),
    section(
        "post/shader 3",
        "custom shader 3",
        "The third custom effect of the camera.",
    ),
    section(
        "post/shader 4",
        "custom shader 4",
        "The fourth custom effect of the camera.",
    ),
    section(
        "post/shader 5",
        "custom shader 5",
        "The fifth custom effect of the camera.",
    ),
    section(
        "post/more shaders",
        "more custom shaders",
        "All custom effects past the fifth together.",
    ),
    section(
        "post/tone curve",
        "tone curve",
        "Turns light into the colors of the screen, with the exposure and the tone curve.",
    ),
    section(
        "post/alpha",
        "transparency",
        "Prepares the picture for a transparent background.",
    ),
    section(
        "present",
        "window",
        "Shows the picture in the preview. Written videos do without.",
    ),
    section(
        "present/upscale",
        "upscaling",
        "Enlarges the picture to the window if the render scale is below 100%.",
    ),
    section(
        "present/window",
        "picture and controls",
        "Draws the picture and the controls into the window.",
    ),
];

pub(super) fn find_cpu(name: &str) -> Option<&'static Section> {
    CPU.iter().find(|section| section.name == name)
}

pub(super) fn find_gpu(name: &str) -> Option<&'static Section> {
    GPU.iter().find(|section| section.name == name)
}

/// Whether what is below a section has names given by the scene.
pub(super) fn holds_own_names(name: &str) -> bool {
    ["updaters", "animations", "starting animations"].contains(&name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn read_all(path: &Path, extension: &str, text: &mut String) {
        if path.is_dir() {
            for entry in std::fs::read_dir(path).unwrap() {
                read_all(&entry.unwrap().path(), extension, text);
            }
        } else if path.extension().is_some_and(|found| found == extension) {
            text.push_str(&std::fs::read_to_string(path).unwrap());
        }
    }

    /// Every string that follows one of the patterns, which end in its first quote.
    fn find_names(paths: &[&str], extension: &str, patterns: &[&str]) -> Vec<String> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut text = String::new();
        for path in paths {
            read_all(&root.join(path), extension, &mut text);
        }
        let mut names = Vec::new();
        for pattern in patterns {
            let found = text.split(pattern).skip(1);
            names.extend(found.map(|rest| rest.split('"').next().unwrap().to_string()));
        }
        names.retain(|name| !name.is_empty());
        names
    }

    #[test]
    fn everything_that_is_timed_has_an_explanation() {
        let mut cpu = find_names(
            &["phanimlib"],
            "py",
            &["section(\"", "timed(\"", "add_parts(((\""],
        );
        cpu.extend(find_names(
            &["crates/phanim-render/src", "crates/phanim-python/src"],
            "rs",
            &[".lap(\""],
        ));
        assert!(cpu.len() > 25, "{cpu:?}");
        for name in cpu {
            assert!(find_cpu(&name).is_some(), "{name}");
        }
        let mut gpu = find_names(
            &[
                "crates/phanim-render/src/frame",
                "crates/phanim-window/src/presenter.rs",
            ],
            "rs",
            &["mark(encoder, \"", "mark(&mut encoder, \""],
        );
        let effects = find_names(
            &["crates/phanim-render/src/postprocess.rs"],
            "rs",
            &["\"post/"],
        );
        gpu.extend(effects.iter().map(|name| format!("post/{name}")));
        assert!(gpu.len() > 20, "{gpu:?}");
        for name in gpu {
            assert!(find_gpu(&name).is_some(), "{name}");
        }
    }
}
