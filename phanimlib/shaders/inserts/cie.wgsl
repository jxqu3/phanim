/* Multilobe Gaussian fit of the CIE 1931 color matching functions
(Wyman, Sloan and Shirley, 2013). It is an approximation, but it avoids a
lookup texture and is deterministic across adapters. */
fn cie_g(x: f32, mu: f32, s1: f32, s2: f32) -> f32 {
    let t = (x - mu) / select(s2, s1, x < mu);
    return exp(-0.5 * t * t);
}

fn cie_xyz(lambda_nm: f32) -> vec3f {
    let x = 1.056 * cie_g(lambda_nm, 599.8, 37.9, 31.0)
        + 0.362 * cie_g(lambda_nm, 442.0, 16.0, 26.7)
        - 0.065 * cie_g(lambda_nm, 501.1, 20.4, 26.2);
    let y = 0.821 * cie_g(lambda_nm, 568.8, 46.9, 40.5)
        + 0.286 * cie_g(lambda_nm, 530.9, 16.3, 31.1);
    let z = 1.217 * cie_g(lambda_nm, 437.0, 11.8, 36.0)
        + 0.681 * cie_g(lambda_nm, 459.0, 26.0, 13.8);
    return vec3f(x, y, z);
}

fn cie_xyz_to_rgb(xyz: vec3f) -> vec3f {
    return vec3f(
        3.2406 * xyz.x - 1.5372 * xyz.y - 0.4986 * xyz.z,
        -0.9689 * xyz.x + 1.8758 * xyz.y + 0.0415 * xyz.z,
        0.0557 * xyz.x - 0.2040 * xyz.y + 1.0570 * xyz.z,
    );
}
