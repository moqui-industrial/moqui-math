//! Changes of coordinates (Language.md 8.3, D9): what every engine checks before it uses one.

use crate::MathError;
use math_text::text;

/// The homogeneous form of an affine map of ℝⁿ, (n + 1) × (n + 1), ends with the row (0, …, 0, 1), exactly: `E046`
/// otherwise, with the row found. `values` are row-major.
pub fn homogeneous_last_row(id: &str, shape: &[usize], values: &[f64]) -> Result<(), MathError> {
    let [rows, cols] = shape else {
        return Err(MathError::coded("E046", text!("${id}: the homogeneous form is a square matrix", id), id));
    };
    if rows != cols || *rows < 2 || values.len() != rows * cols {
        return Err(MathError::coded("E046", text!("${id}: the homogeneous form is a square matrix", id), id));
    }
    let last = &values[(rows - 1) * cols..];
    let unit = |k: usize| if k + 1 == *cols { 1.0 } else { 0.0 };
    if last.iter().enumerate().any(|(k, x)| *x != unit(k)) {
        let row = last.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
        let expected = (0..*cols).map(|k| unit(k).to_string()).collect::<Vec<_>>().join(", ");
        return Err(MathError::coded(
            "E046",
            text!("${id}: the last row of the homogeneous matrix is (${row}), not (${expected})", id, row, expected),
            id,
        ));
    }
    Ok(())
}

/// A change of coordinates can be undone: its linear part (the matrix, or R of [R t; 0 1]) is not singular
/// (Language.md 8.3, A7), `E046` otherwise. `values` are row-major.
pub fn invertible(id: &str, shape: &[usize], values: &[f64], homogeneous: bool) -> Result<(), MathError> {
    let singular = match shape {
        [rows, cols] if rows == cols => math_ir::frames::linear_part(values, *rows, homogeneous)
            .is_none_or(|(r, n)| math_ir::frames::is_singular(&r, n)),
        _ => true,
    };
    if singular {
        return Err(MathError::coded(
            "E046",
            text!("${id}: the linear part of the change of coordinates is singular, it cannot be undone", id),
            id,
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{homogeneous_last_row, invertible};

    #[test]
    fn a_change_of_coordinates_with_a_singular_linear_part_is_e046() {
        let e = invertible("T", &[2, 2], &[1., 2., 2., 4.], false).unwrap_err();
        assert_eq!(e.code, Some("E046"));
        assert!(e.message.contains("cannot be undone"), "{}", e.message);
        assert!(invertible("T", &[2, 2], &[1., 1., 0., 1.], false).is_ok(), "an oblique frame");
        // [R t; 0 1] with R singular, the translation does not help
        assert!(invertible("T", &[3, 3], &[1., 2., 5., 2., 4., 6., 0., 0., 1.], true).is_err());
        assert!(invertible("T", &[3, 3], &[0., -1., 5., 1., 0., 6., 0., 0., 1.], true).is_ok());
    }

    #[test]
    fn the_last_row_of_a_homogeneous_matrix_is_0_0_0_1_exactly() {
        let h = [0., -1., 0., 10., 1., 0., 0., 20., 0., 0., 1., 30., 0., 0., 0., 1.];
        assert!(homogeneous_last_row("T", &[4, 4], &h).is_ok());
        let mut bad = h;
        bad[14] = 0.5;
        let e = homogeneous_last_row("T", &[4, 4], &bad).unwrap_err();
        assert_eq!(e.code, Some("E046"));
        assert!(e.message.contains("(0, 0, 0.5, 1)"), "{}", e.message);
        assert!(homogeneous_last_row("T", &[3, 4], &[0.; 12]).is_err(), "not square");
        assert!(homogeneous_last_row("T", &[4, 4], &[0.; 15]).is_err(), "values of another size");
    }
}
