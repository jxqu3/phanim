//! The 3x4 matrix which places a mesh in the world.
//!
//! Its rows are the x, y and z of the result and its last column the translation,
//! as in `phanimlib/utils/transforms.py` and `surface_mesh.wgsl`.

use crate::error::CoreError;

/// Twelve floats, row by row.
pub type Model = [f32; 12];

pub const IDENTITY: Model = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// Where a point of the mesh is in the world. Worked out in `f64`, as Python does.
pub fn place_point(model: &Model, point: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|row| {
        let [a, b, c, shift] = std::array::from_fn(|i| f64::from(model[4 * row + i]));
        let [x, y, z] = point.map(f64::from);
        (a * x + b * y + c * z + shift) as f32
    })
}

/// The columns of the linear part: where the mesh's unit vectors lead.
fn columns(model: &Model) -> [[f64; 3]; 3] {
    std::array::from_fn(|column| std::array::from_fn(|row| f64::from(model[4 * row + column])))
}

fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// How many times larger volumes are in the world, negative if the matrix mirrors.
pub fn determinant(model: &Model) -> f64 {
    let [x, y, z] = columns(model);
    x[0] * (y[1] * z[2] - y[2] * z[1])
        + x[1] * (y[2] * z[0] - y[0] * z[2])
        + x[2] * (y[0] * z[1] - y[1] * z[0])
}

/// Whether rays can be taken into the coordinates of the mesh. They cannot where the
/// matrix is flat, or nearly, however large or small it is otherwise.
pub fn is_invertible(model: &Model) -> bool {
    let lengths = columns(model).map(|column| dot64(column, column).sqrt());
    model.iter().all(|value| value.is_finite())
        && lengths.iter().all(|&length| length > 1e-9)
        && determinant(model).abs() > 1e-6 * lengths.iter().product::<f64>()
}

/// How many times larger lengths are under `second` than under `first`, if that is the
/// same in all directions, so that the two differ by no more than a turn, a mirroring, a
/// shift and an even scale.
pub fn even_scale(first: &Model, second: &Model) -> Option<f64> {
    // The lengths and angles between the unit vectors tell all but the turn
    let products = |model| {
        let [x, y, z] = columns(model);
        [
            dot64(x, x),
            dot64(y, y),
            dot64(z, z),
            dot64(x, y),
            dot64(y, z),
            dot64(z, x),
        ]
    };
    let (first, second) = (products(first), products(second));
    let size = |products: &[f64; 6]| products[..3].iter().sum::<f64>();
    let ratio = size(&second) / size(&first);
    let near = first
        .iter()
        .zip(&second)
        .all(|(a, b)| (a * ratio - b).abs() <= 1e-4 * size(&second));
    (ratio > 0.0 && ratio.is_finite() && near).then(|| ratio.sqrt())
}

/// Where a direction with a length, such as an edge of the mesh, leads in the world.
pub fn place_vector(model: &Model, vector: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|row| {
        let [a, b, c] = std::array::from_fn(|i| f64::from(model[4 * row + i]));
        let [x, y, z] = vector.map(f64::from);
        (a * x + b * y + c * z) as f32
    })
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The inverse transpose of a matrix's linear part, as cofactors so that a flat
/// matrix still gives a direction.
pub struct Normals([[f32; 3]; 3]);

impl Normals {
    pub fn new(model: &Model) -> Self {
        let [x, y, z] = std::array::from_fn(|row| std::array::from_fn(|i| model[4 * row + i]));
        let rows = [cross(y, z), cross(z, x), cross(x, y)];
        let sign = if dot(x, rows[0]) < 0.0 { -1.0 } else { 1.0 };
        Self(rows.map(|row| row.map(|value| sign * value)))
    }

    /// The unit normal in the world, or zero where there is none.
    pub fn place(&self, normal: [f32; 3]) -> [f32; 3] {
        let placed = self.0.map(|row| dot(row, normal));
        let length = dot(placed, placed).sqrt();
        if length > 0.0 {
            placed.map(|value| value / length)
        } else {
            placed
        }
    }
}

/// The lowest and highest corner around the placed points of some records,
/// which hold three `f32` at `offset` of every `stride` bytes.
pub fn placed_bounds(
    records: &[u8],
    stride: usize,
    offset: usize,
    model: &Model,
) -> Result<[[f32; 3]; 2], CoreError> {
    if stride == 0 || offset + 12 > stride || !records.len().is_multiple_of(stride) {
        return Err(CoreError::value_error("records do not hold such points"));
    }
    if records.is_empty() {
        return Ok([[0.0; 3]; 2]);
    }
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for record in records.chunks_exact(stride) {
        let point = std::array::from_fn(|i| {
            let at = offset + 4 * i;
            f32::from_le_bytes(record[at..at + 4].try_into().unwrap())
        });
        for (i, value) in place_point(model, point).into_iter().enumerate() {
            // NaN is kept, as NumPy's min and max keep it
            if value < low[i] || value.is_nan() {
                low[i] = value;
            }
            if value > high[i] || value.is_nan() {
                high[i] = value;
            }
        }
    }
    Ok([low, high])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quarter turn about z, stretched along x of the world, then shifted.
    const MODEL: Model = [0.0, -2.0, 0.0, 5.0, 1.0, 0.0, 0.0, 6.0, 0.0, 0.0, 1.0, 7.0];

    #[test]
    fn a_normal_stays_across_a_placed_surface() {
        let origin = place_point(&MODEL, [0.0; 3]);
        let along = |point| {
            let placed = place_point(&MODEL, point);
            std::array::from_fn(|i| placed[i] - origin[i])
        };
        let tangents: [[f32; 3]; 2] = [along([1.0, -1.0, 0.0]), along([0.0, 0.0, 1.0])];
        let normal = Normals::new(&MODEL).place([1.0, 1.0, 0.0]);
        for tangent in tangents {
            assert!(dot(tangent, normal).abs() < 1e-6);
        }
        // On the same side as before
        assert!(dot(along([1.0, 1.0, 0.0]), normal) > 0.0);
    }

    #[test]
    fn matrices_are_told_apart_by_what_they_do_to_a_shape() {
        assert_eq!(determinant(&MODEL), 2.0);
        let scaled = |x: f32, y: f32, z: f32| {
            let mut model = MODEL;
            for row in model.chunks_exact_mut(4) {
                for (value, factor) in row.iter_mut().zip([x, y, z]) {
                    *value *= factor;
                }
            }
            model
        };
        assert!(determinant(&scaled(1.0, 1.0, -1.0)) < 0.0);
        assert!(is_invertible(&MODEL));
        assert!(is_invertible(&scaled(1e-4, 1e-4, 1e-4)));
        assert!(!is_invertible(&scaled(1.0, 1.0, 0.0)));
        assert!(!is_invertible(&scaled(0.0, 0.0, 0.0)));

        // MODEL turned about x, mirrored and made three times as large
        let (sin, cos) = 0.7f32.sin_cos();
        let mut turned = MODEL;
        for i in 0..4 {
            let (y, z) = (MODEL[4 + i], MODEL[8 + i]);
            turned[i] *= -3.0;
            turned[4 + i] = 3.0 * (cos * y - sin * z);
            turned[8 + i] = 3.0 * (sin * y + cos * z);
        }
        assert!((even_scale(&MODEL, &turned).unwrap() - 3.0).abs() < 1e-5);
        assert_eq!(even_scale(&MODEL, &scaled(1.0, 1.1, 1.0)), None);
        assert_eq!(even_scale(&MODEL, &scaled(0.0, 0.0, 0.0)), None);
    }

    #[test]
    fn bounds_are_those_of_the_placed_points() {
        let points: [f32; 8] = [1.0, 0.0, 0.0, 9.0, 0.0, 1.0, 2.0, 9.0];
        let records: Vec<u8> = points.iter().flat_map(|x| x.to_le_bytes()).collect();
        let [low, high] = placed_bounds(&records, 16, 0, &MODEL).unwrap();
        assert_eq!(low, [3.0, 6.0, 7.0]);
        assert_eq!(high, [5.0, 7.0, 9.0]);
    }
}
