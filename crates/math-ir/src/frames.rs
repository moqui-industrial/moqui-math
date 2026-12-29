//! Changes of coordinates (Language.md 8.3, A7): the test both the compiler and the engines apply to one.

/// The linear part of a change of coordinates of ℝⁿ: the whole n × n matrix of a linear map, the top-left n × n
/// block R of the homogeneous form [R t; 0 1], (n + 1) × (n + 1). `values` are row-major, `rows` the matrix's rows.
pub fn linear_part(values: &[f64], rows: usize, homogeneous: bool) -> Option<(Vec<f64>, usize)> {
    let n = if homogeneous { rows.checked_sub(1)? } else { rows };
    if n == 0 || values.len() != rows * rows {
        return None;
    }
    Some(((0..n).flat_map(|i| values[i * rows..i * rows + n].iter().copied()).collect(), n))
}

/// Whether the n × n matrix `a` (row-major) is singular: an LU with partial pivoting finds a pivot of at most
/// n · ε · the largest |entry| (a matrix of zeros, or with a value that is not finite, is singular).
pub fn is_singular(a: &[f64], n: usize) -> bool {
    if n == 0 || a.len() != n * n || a.iter().any(|x| !x.is_finite()) {
        return true;
    }
    let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if scale == 0.0 {
        return true;
    }
    let tol = n as f64 * f64::EPSILON * scale;
    let mut m = a.to_vec();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| m[i * n + k].abs().total_cmp(&m[j * n + k].abs())).unwrap_or(k);
        if m[p * n + k].abs() <= tol {
            return true;
        }
        if p != k {
            for c in 0..n {
                m.swap(k * n + c, p * n + c);
            }
        }
        for i in k + 1..n {
            let f = m[i * n + k] / m[k * n + k];
            for c in k..n {
                m[i * n + c] -= f * m[k * n + c];
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::{is_singular, linear_part};

    #[test]
    fn a_change_of_coordinates_is_held_to_an_invertible_linear_part() {
        // [1 2; 2 4]: the second row twice the first
        assert!(is_singular(&[1., 2., 2., 4.], 2));
        assert!(!is_singular(&[0., -1., 1., 0.], 2), "a rotation");
        // an oblique base is a frame: not orthonormal, still invertible
        assert!(!is_singular(&[1., 1., 0., 1.], 2));
        assert!(is_singular(&[0.; 9], 3));
        assert!(is_singular(&[1., f64::NAN, 0., 1.], 2));
        // scaled far from 1 the answer is the same
        assert!(!is_singular(&[1e-12, 0., 0., 1e-12], 2));
        assert!(is_singular(&[1e12, 2e12, 2e12, 4e12], 2));
        // R of [R t; 0 1]
        let h = [0., -1., 0., 10., 1., 0., 0., 20., 0., 0., 1., 30., 0., 0., 0., 1.];
        let (r, n) = linear_part(&h, 4, true).unwrap();
        assert_eq!(n, 3);
        assert_eq!(r, vec![0., -1., 0., 1., 0., 0., 0., 0., 1.]);
        assert!(!is_singular(&r, n));
        let (whole, n) = linear_part(&[1., 2., 2., 4.], 2, false).unwrap();
        assert!(n == 2 && is_singular(&whole, n));
        assert!(linear_part(&[1.; 5], 2, false).is_none(), "values of another size");
    }
}
