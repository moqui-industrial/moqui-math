//! The comparison of computed numbers with expected ones, for every check against a golden or an oracle. A comparison
//! that pairs the numbers with `zip` and takes the largest difference with `f64::max` passes on an empty result, a
//! truncated one, or one made of NaN: `zip` stops at the shorter side, an empty fold is 0, and `max` drops a NaN. Here
//! the count, the shape when there is one, and the finiteness of every number are checked first, and any of them
//! wrong is an error that says which.

use crate::tensor::TensorData;

/// The largest |got − want| of two lists of numbers, after checking that they have as many numbers, none of them empty,
/// and that every number is finite.
pub fn largest_difference(got: &[f64], want: &[f64]) -> Result<f64, String> {
    if got.len() != want.len() {
        return Err(format!("{} numbers where {} are expected", got.len(), want.len()));
    }
    if want.is_empty() {
        return Err("no numbers to compare".into());
    }
    for (side, values) in [("computed", got), ("expected", want)] {
        if let Some(k) = values.iter().position(|x| !x.is_finite()) {
            return Err(format!("the {side} number {k} is {}", values[k]));
        }
    }
    Ok(got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max))
}

/// As [`largest_difference`], with the shapes of the two arrays equal first and as many numbers as the shape says.
pub fn largest_tensor_difference(got: &TensorData, want: &TensorData) -> Result<f64, String> {
    if got.shape != want.shape {
        return Err(format!("shape {:?} where {:?} is expected", got.shape, want.shape));
    }
    let n: usize = want.shape.iter().product();
    if got.data.len() != n || want.data.len() != n {
        return Err(format!(
            "{} and {} numbers for the shape {:?}",
            got.data.len(),
            want.data.len(),
            want.shape
        ));
    }
    largest_difference(&got.data, &want.data)
}

/// Asserts that `got` is within `tolerance` of `want` everywhere, with the reason when it is not.
#[track_caller]
pub fn assert_within(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    match largest_difference(got, want) {
        Ok(d) => assert!(d <= tolerance, "{what}: largest difference {d:e}, over {tolerance:e}"),
        Err(e) => panic!("{what}: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_zip_and_max_let_through_is_refused() {
        let want = [1.0, 2.0, 3.0];
        assert_eq!(largest_difference(&[1.0, 2.5, 3.0], &want), Ok(0.5));
        assert!(
            largest_difference(&[], &want)
                .unwrap_err()
                .contains("0 numbers where 3")
        );
        assert!(
            largest_difference(&[1.0], &want)
                .unwrap_err()
                .contains("1 numbers where 3")
        );
        assert!(
            largest_difference(&[1.0, 2.0, 3.0, 4.0], &want)
                .unwrap_err()
                .contains("4 numbers where 3")
        );
        assert!(
            largest_difference(&[f64::NAN; 3], &want)
                .unwrap_err()
                .contains("computed number 0 is NaN")
        );
        assert!(
            largest_difference(&[1.0, f64::INFINITY, 3.0], &want)
                .unwrap_err()
                .contains("number 1 is inf")
        );
        assert!(
            largest_difference(&[1.0, 2.0, 3.0], &[1.0, 2.0, f64::NEG_INFINITY])
                .unwrap_err()
                .contains("expected number 2")
        );
        assert!(largest_difference(&[], &[]).unwrap_err().contains("no numbers"));
        // what the fold alone gives on the same inputs: 0 each time
        let naive = |g: &[f64]| g.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert_eq!((naive(&[]), naive(&[f64::NAN; 3]), naive(&[1.0])), (0.0, 0.0, 0.0));
    }

    #[test]
    fn a_tensor_has_its_shape_and_its_count() {
        let t = |shape: &[usize], data: &[f64]| TensorData {
            shape: shape.to_vec(),
            data: data.to_vec(),
            imaginary: None,
        };
        assert_eq!(
            largest_tensor_difference(&t(&[2], &[1.0, 2.0]), &t(&[2], &[1.0, 2.0])),
            Ok(0.0)
        );
        assert!(
            largest_tensor_difference(&t(&[1, 2], &[1.0, 2.0]), &t(&[2], &[1.0, 2.0]))
                .unwrap_err()
                .contains("shape")
        );
        assert!(
            largest_tensor_difference(&t(&[2], &[1.0]), &t(&[2], &[1.0, 2.0]))
                .unwrap_err()
                .contains("for the shape")
        );
    }

    #[test]
    #[should_panic(expected = "the computed number 1 is NaN")]
    fn the_assertion_says_why() {
        assert_within(&[1.0, f64::NAN], &[1.0, 2.0], 1e-9, "a check");
    }
}
