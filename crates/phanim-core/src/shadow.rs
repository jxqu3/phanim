//! What a light's shadow map covers: the box around each caster, and the cone around all of them.

use crate::error::CoreError;
use crate::math::cross3;
use crate::transform::{Model, placed_bounds};

/// Each step of a fitted cone is narrower by this, down to about half a degree.
const CONE_STEP: f64 = std::f64::consts::FRAC_1_SQRT_2;
const CONE_STEPS: usize = 16;
/// The part of a fitted cone that casters may fill.
const CONE_FILL: f64 = 0.98;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Which way is right and up in the shadow map of a light that looks along `forward`.
pub fn light_axes(forward: [f64; 3]) -> [[f64; 3]; 2] {
    let up_hint = if forward[2].abs() < 0.99 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let right = cross3(forward, up_hint);
    let length = norm(right);
    let right = right.map(|x| x / length);
    [right, cross3(right, forward)]
}

/// The target and half-angle in degrees of the narrowest cone from `eye` around some points,
/// or None if not even one of `widest` degrees fits. Direction and angle move in steps, or
/// the edges of shadows would crawl whenever a caster moves.
pub fn narrowest_cone(eye: [f64; 3], points: &[[f64; 3]], widest: f64) -> Option<([f64; 3], f64)> {
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for point in points {
        for i in 0..3 {
            low[i] = low[i].min(point[i]);
            high[i] = high[i].max(point[i]);
        }
    }
    let middle: [f64; 3] = std::array::from_fn(|i| (low[i] + high[i]) / 2.0 - eye[i]);
    let distance = norm(middle);
    if points.is_empty() || distance < 1e-9 {
        return None;
    }
    let mut fitted = None;
    let mut tangent = widest.to_radians().tan();
    for _ in 0..CONE_STEPS {
        let step = tangent / 4.0;
        let aim = middle.map(|x| (x / distance / step).round_ties_even() * step);
        let length = norm(aim);
        if length > 1e-9 {
            let aim = aim.map(|x| x / length);
            let [right, up] = light_axes(aim);
            let fits = points.iter().all(|point| {
                let ray = std::array::from_fn(|i| point[i] - eye[i]);
                let depth = dot(ray, aim);
                let side = dot(ray, right).abs().max(dot(ray, up).abs());
                depth > 0.0 && side <= CONE_FILL * tangent * depth
            });
            if fits {
                let target = std::array::from_fn(|i| eye[i] + aim[i] * distance);
                fitted = Some((target, tangent.atan().to_degrees()));
            } else if fitted.is_some() {
                // A narrower cone fits no better, unless its direction was rounded badly
                break;
            }
        }
        tangent *= CONE_STEP;
    }
    fitted
}

/// Where the records and uniforms of a surface hold what its shadow depends on, in bytes.
#[derive(Debug, Clone, Copy)]
pub struct CasterLayout {
    pub stride: usize,
    pub point: usize,
    pub model: usize,
    pub casts_shadow: usize,
    pub fixed_in_frame: usize,
}

/// The lowest and highest corner around a surface, or None if it casts no shadow.
pub fn caster_bounds(
    records: &[u8],
    uniforms: &[u8],
    layout: &CasterLayout,
) -> Result<Option<[[f32; 3]; 2]>, CoreError> {
    let read = |at: usize| {
        uniforms
            .get(at..at + 4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .ok_or_else(|| CoreError::value_error("uniforms do not hold what a caster needs"))
    };
    if read(layout.casts_shadow)? <= 0.5 || read(layout.fixed_in_frame)? != 0.0 {
        return Ok(None);
    }
    let mut model: Model = [0.0; 12];
    for (i, value) in model.iter_mut().enumerate() {
        *value = read(layout.model + 4 * i)?;
    }
    placed_bounds(records, layout.stride, layout.point, &model).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_casts_a_shadow_has_a_box() {
        let bytes =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let layout = CasterLayout {
            stride: 16,
            point: 4,
            model: 0,
            casts_shadow: 48,
            fixed_in_frame: 52,
        };
        let records = bytes(&[9.0, 1.0, 2.0, 3.0, 9.0, -1.0, 4.0, 0.0]);
        let bounds = |casts, fixed| {
            let mut uniforms = vec![1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            uniforms.extend([casts, fixed]);
            caster_bounds(&records, &bytes(&uniforms), &layout).unwrap()
        };
        assert_eq!(bounds(1.0, 0.0), Some([[4.0, 2.0, 0.0], [6.0, 4.0, 3.0]]));
        assert_eq!(bounds(0.0, 0.0), None);
        assert_eq!(bounds(1.0, 1.0), None);
        assert!(caster_bounds(&records, &[0; 8], &layout).is_err());
    }
}
