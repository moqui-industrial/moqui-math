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

/// What the check of a linear part found (A13). A matrix is singular in mathematics when its determinant is 0; in
/// binary64 the check can only tell a pivot that is exactly 0 from one that is too small to trust.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Invertibility {
    /// Every pivot is above n · ε (of the matrix divided by its largest |entry|).
    Invertible,
    /// A pivot is exactly 0 in the elimination: the rows are dependent ([1 2; 2 4]), or the matrix is all zeros.
    Singular,
    /// A pivot is not 0 but at most n · ε: invertible in exact arithmetic, perhaps (diag(1, 10⁻¹⁸) is), but its
    /// inverse cannot be trusted at the working precision, so it is no change of coordinates either.
    NumericallySingular,
    /// An entry is NaN or infinite.
    NotFinite,
    /// Not n × n with n ≥ 1, or the values are not n · n.
    Shape,
}

/// The check of the n × n matrix `a` (row-major): an LU with partial pivoting of `a` divided by its largest |entry|,
/// so the answer does not change with the scale and no finite matrix overflows in the elimination (with partial
/// pivoting an entry grows at most 2ⁿ⁻¹ times, and the entries start at 1 or less).
pub fn invertibility(a: &[f64], n: usize) -> Invertibility {
    if n == 0 || n.checked_mul(n) != Some(a.len()) {
        return Invertibility::Shape;
    }
    if a.iter().any(|x| !x.is_finite()) {
        return Invertibility::NotFinite;
    }
    let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if scale == 0.0 {
        return Invertibility::Singular;
    }
    let tol = n as f64 * f64::EPSILON;
    let mut m: Vec<f64> = a.iter().map(|x| x / scale).collect();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| m[i * n + k].abs().total_cmp(&m[j * n + k].abs())).unwrap_or(k);
        let pivot = m[p * n + k].abs();
        if !pivot.is_finite() {
            return Invertibility::NotFinite;
        }
        if pivot == 0.0 {
            return Invertibility::Singular;
        }
        if pivot <= tol {
            return Invertibility::NumericallySingular;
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
    Invertibility::Invertible
}

/// Whether the n × n matrix `a` (row-major) cannot be a change of coordinates: anything but [`Invertibility::Invertible`].
pub fn is_singular(a: &[f64], n: usize) -> bool {
    invertibility(a, n) != Invertibility::Invertible
}

#[cfg(test)]
mod tests {
    use super::{Invertibility, invertibility, is_singular, linear_part};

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

    /// A13: dependent rows, too small a pivot, a value that is not finite and a wrong size are told apart; the
    /// scale changes nothing, and a finite matrix near the largest binary64 does not overflow in the check.
    #[test]
    fn the_four_answers_of_the_check_are_told_apart() {
        assert_eq!(invertibility(&[1., 2., 2., 4.], 2), Invertibility::Singular);
        assert_eq!(invertibility(&[0.; 4], 2), Invertibility::Singular);
        // invertible in exact arithmetic, its determinant 10⁻¹⁸, but not at the working precision
        assert_eq!(invertibility(&[1., 0., 0., 1e-18], 2), Invertibility::NumericallySingular);
        // ill-conditioned but still above n · ε: kept
        assert_eq!(invertibility(&[1., 0., 0., 1e-12], 2), Invertibility::Invertible);
        // a nearly dependent pair: 1 and 1 + 10⁻¹⁷ are the same binary64, so exactly singular in the arithmetic
        assert_eq!(invertibility(&[1., 1., 1., 1. + 1e-17], 2), Invertibility::Singular);
        // 1 + ε, the next binary64: a pivot of ε, under n · ε = 2ε; 1 + 10⁻¹⁵ leaves about 4.5ε, above it
        assert_eq!(invertibility(&[1., 1., 1., 1. + f64::EPSILON], 2), Invertibility::NumericallySingular);
        assert_eq!(invertibility(&[1., 1., 1., 1. + 1e-15], 2), Invertibility::Invertible);
        assert_eq!(invertibility(&[1., f64::INFINITY, 0., 1.], 2), Invertibility::NotFinite);
        assert_eq!(invertibility(&[1., 0., 0., f64::NAN], 2), Invertibility::NotFinite);
        assert_eq!(invertibility(&[1.; 5], 2), Invertibility::Shape);
        assert_eq!(invertibility(&[], 0), Invertibility::Shape);
        // the same matrix scaled by 10³⁰⁰ or 10⁻³⁰⁰ gets the same answer
        for s in [1e300, 1e-300] {
            assert_eq!(invertibility(&[s, 2. * s, 3. * s, 4. * s], 2), Invertibility::Invertible, "{s}");
            assert_eq!(invertibility(&[s, 0., 0., 1e-18 * s], 2), Invertibility::NumericallySingular, "{s}");
        }
        // without the division by the largest entry, 1e308 + 1e308 would be ∞ in the elimination
        let big = f64::MAX / 2.;
        assert_eq!(invertibility(&[big, big, -big, big], 2), Invertibility::Invertible);
    }
}
