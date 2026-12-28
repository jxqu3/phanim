//! The effects of a frame, in the order they run.

use crate::postprocess::EffectDesc;

pub(super) struct EffectPlan {
    pub effects: Vec<EffectDesc>,
    /// How many effects run ahead of the tone curve.
    pub curve: usize,
    pub transparent: bool,
    /// Whether the denoiser needs more than colors, see `NoiseTargets`.
    pub noise: bool,
}

impl EffectPlan {
    pub fn reads_depth(&self) -> bool {
        self.effects.iter().any(EffectDesc::is_depth_reader)
    }
}

/// Put the effects of a frame in order, with those that the renderer adds.
///
/// Ray-traced frames get an internal edge-aware denoise chain before
/// user post-processing. An explicit RTDenoise in the effect list
/// configures it and is moved to the front; without one the defaults
/// are inserted. A disabled denoise leaves the raw ray-traced output,
/// and non-RT frames keep their exact effect chain and output.
pub(super) fn plan_effects(
    given: &[EffectDesc],
    ray_tracing: bool,
    transparent: bool,
    tone_mapping: u32,
    exposure: f32,
) -> EffectPlan {
    let mut effects = Vec::with_capacity(given.len() + 3);
    if ray_tracing {
        let explicit = given.iter().find(|effect| effect.is_rt_denoise()).cloned();
        let selected = explicit.unwrap_or_else(EffectDesc::default_rt_denoise);
        if selected.rt_denoise_active() {
            effects.push(selected);
        }
    }
    let (picture_effects, light_effects): (Vec<_>, Vec<_>) = given
        .iter()
        .filter(|effect| !effect.is_rt_denoise())
        .cloned()
        .partition(EffectDesc::follows_curve);
    effects.extend(light_effects);
    let noise = effects.iter().any(EffectDesc::is_rt_denoise);
    let curve = effects.len();
    effects.push(EffectDesc::Display {
        tone_mapping,
        exposure,
        transparent,
    });
    if transparent {
        effects.push(EffectDesc::StraightAlpha);
    }
    effects.extend(picture_effects);
    EffectPlan {
        effects,
        curve,
        transparent,
        noise,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader(linear: bool) -> EffectDesc {
        EffectDesc::Shader {
            wgsl_code: String::new(),
            helper_functions: String::new(),
            params: [0.0; 4],
            linear,
        }
    }

    fn denoise(strength: f32) -> EffectDesc {
        EffectDesc::RtAtrous {
            strength,
            levels: 3,
            noise_sigma: 1.0,
            firefly_clamp: false,
        }
    }

    fn names(plan: &EffectPlan) -> Vec<&'static str> {
        plan.effects
            .iter()
            .map(|effect| match effect {
                EffectDesc::Shader { linear: true, .. } => "light",
                EffectDesc::Shader { linear: false, .. } => "picture",
                EffectDesc::RtAtrous { levels: 3, .. } => "own denoise",
                EffectDesc::RtAtrous { .. } => "denoise",
                EffectDesc::Display { .. } => "curve",
                EffectDesc::StraightAlpha => "alpha",
                _ => "other",
            })
            .collect()
    }

    #[test]
    fn effects_run_on_their_side_of_the_curve() {
        let given = [shader(false), shader(true), denoise(1.0), shader(true)];
        let plan = plan_effects(&given, true, true, 0, 1.0);
        let expected = ["own denoise", "light", "light", "curve", "alpha", "picture"];
        assert_eq!(names(&plan), expected);
        assert_eq!(plan.curve, 3);
        assert!(plan.noise);
    }

    #[test]
    fn only_ray_traced_frames_are_denoised() {
        let plan = |given: &[EffectDesc], ray_tracing| {
            let plan = plan_effects(given, ray_tracing, false, 0, 1.0);
            assert_eq!(plan.noise, plan.curve == 1);
            names(&plan)
        };
        assert_eq!(plan(&[], true), ["denoise", "curve"]);
        assert_eq!(plan(&[denoise(0.0)], true), ["curve"]);
        assert_eq!(plan(&[denoise(1.0)], false), ["curve"]);
    }
}
