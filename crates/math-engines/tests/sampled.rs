//! Numerical calculus on samples, against NumPy 2.5.1 and SciPy 1.18.0 (docs/SampledFunctions.md).

use math_engines::sampled::{Interpolation, Local, Sampled};

const X: [f64; 10] = [0.0, 0.1, 0.25, 0.45, 0.5, 0.8, 1.1, 1.15, 1.6, 2.0];
const Y: [f64; 10] = [1.0, 1.3, 0.9, 2.1, 2.0, -0.4, 0.7, 0.8, 3.2, 2.5];

fn curve(x: &[f64], y: &[f64]) -> Sampled {
    Sampled::new(x.to_vec(), y.iter().map(|y| vec![*y]).collect()).unwrap()
}

fn near(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-10 * (1.0 + w.abs()), "{got:?} is not {want:?}");
    }
}

fn first(v: &[Vec<f64>]) -> Vec<f64> {
    v.iter().map(|v| v[0]).collect()
}

#[test]
fn finite_differences_are_those_of_numpy_gradient() {
    let local = Local::differences(1, 2, 10);
    assert_eq!((local.window, local.degree), (3, 2));
    let d = curve(&X, &Y).local(1, local).unwrap();
    let want = [
        5.266666666666669,
        0.7333333333333334,
        1.047619047619048,
        -0.4000000000000057,
        -2.8571428571428545,
        -2.1666666666666665,
        2.238095238095246,
        2.3333333333333393,
        1.5833333333333306,
        -5.083333333333336,
    ];
    near(&first(d.y()), &want);
}

#[test]
fn a_wider_window_is_scipy_savgol_filter() {
    let x: Vec<f64> = (0..12).map(|i| f64::from(i) * 0.2).collect();
    let y = [0.0, 0.3, 0.1, 0.7, 0.9, 0.8, 1.4, 1.2, 1.9, 1.7, 2.5, 2.2];
    let local = Local { window: 7, degree: 3 };
    let want: [[f64; 12]; 3] = [
        [
            0.011904761904762414,
            0.18809523809523837,
            0.3595238095238098,
            0.5428571428571433,
            0.8000000000000006,
            1.0047619047619054,
            1.2095238095238103,
            1.376190476190477,
            1.7333333333333343,
            1.997619047619049,
            2.197619047619049,
            2.3000000000000043,
        ],
        [
            0.9206349206349186,
            0.8551587301587296,
            0.8730158730158735,
            0.9742063492063502,
            1.4503968253968256,
            0.4543650793650795,
            1.353174603174603,
            1.073412698412699,
            1.4265873015873016,
            1.1884920634920637,
            0.783730158730165,
            0.2123015873016039,
        ],
        [
            -0.5357142857142773,
            -0.11904761904761253,
            0.2976190476190522,
            0.7142857142857116,
            -0.3571428571428589,
            -0.05952380952381211,
            0.23809523809523536,
            1.369047619047617,
            -0.7738095238095264,
            -1.6071428571428361,
            -2.44047619047615,
            -3.273809523809463,
        ],
    ];
    for (order, want) in want.iter().enumerate() {
        near(&first(curve(&x, &y).local(order, local).unwrap().y()), want);
    }
}

#[test]
fn the_cubic_spline_is_scipys() {
    let c = curve(&X, &Y);
    let p = [0.0, 0.07, 0.3, 0.77, 1.12, 1.9, 2.0];
    let want: [&[f64]; 4] = [
        &[
            1.0,
            1.3397089162256535,
            1.136620413947477,
            -0.2771672673922967,
            0.7446382826502621,
            3.338704731135547,
            2.5,
        ],
        &[
            10.697150544024694,
            0.07319333095614633,
            6.828052769554788,
            -5.310936969148177,
            1.9025541275506954,
            -5.623091899389577,
            -11.334871492714923,
        ],
        &[
            -197.3868818993581,
            -106.15475275974325,
            61.51759406525311,
            75.30409802462857,
            -21.28596161044009,
            -51.601732851446144,
            -62.63385901506072,
        ],
        &[
            1303.316130565926,
            1303.316130565926,
            -1338.4911335374086,
            579.6738568131148,
            1747.5058328701189,
            -110.32126163614575,
        ],
    ];
    for (order, want) in want.iter().enumerate() {
        near(
            &first(&c.evaluate(&p[..want.len()], order, Interpolation::CubicSpline).unwrap()),
            want,
        );
    }
    near(
        &first(&c.evaluate(&p, 4, Interpolation::CubicSpline).unwrap()),
        &[0.0; 7],
    );
    near(
        &c.integrate(0.07, 1.9, Interpolation::CubicSpline).unwrap(),
        &[2.7838107741356115],
    );
    near(
        &c.integrate(1.9, 0.07, Interpolation::CubicSpline).unwrap(),
        &[-2.7838107741356115],
    );
    let short = |n: usize, p: &[f64]| {
        first(
            &curve(&X[..n], &Y[..n])
                .evaluate(p, 0, Interpolation::CubicSpline)
                .unwrap(),
        )
    };
    near(&short(3, &[0.05, 0.2]), &[1.2066666666666668, 1.1466666666666665]);
    near(
        &short(4, &[0.05, 0.2, 0.4]),
        &[1.2593650793650792, 1.0412698412698413, 1.377142857142857],
    );
    near(&short(2, &[0.05]), &[1.15]);
}

#[test]
fn straight_lines_give_the_trapezoidal_rule() {
    let c = curve(&X, &Y);
    near(&c.integrate(0.0, 2.0, Interpolation::Linear).unwrap(), &[3.045]);
    // on one segment, from (0, 1) to (0.1, 1.3): 1.06 at 0.02 and 1.24 at 0.08
    near(&c.integrate(0.02, 0.08, Interpolation::Linear).unwrap(), &[0.06 * 1.15]);
    near(
        &first(&c.evaluate(&[0.05, 2.0], 0, Interpolation::Linear).unwrap()),
        &[1.15, 2.5],
    );
}

#[test]
fn catmull_rom_goes_through_the_samples_with_the_slope_of_the_neighbours() {
    let c = curve(&[0.0, 1.0, 2.0, 3.0], &[0.0, 1.0, 4.0, 9.0]);
    let at = |p: &[f64], order| first(&c.evaluate(p, order, Interpolation::CatmullRom).unwrap());
    near(&at(&[0.0, 1.0, 2.0, 3.0], 0), &[0.0, 1.0, 4.0, 9.0]);
    near(&at(&[1.0, 2.0], 1), &[2.0, 4.0]);
    // between two inner samples, whose slopes are those of x²
    near(&at(&[1.5], 0), &[2.25]);
}

#[test]
fn differences_are_exact_on_polynomials_at_any_spacing_and_order() {
    // x⁴ with a channel 1 − x: the orders 1 to 4, at the ends too
    let of = |x: f64| vec![x.powi(4), 1.0 - x];
    let x: Vec<f64> = [0.0, 0.3, 0.5, 1.1, 1.2, 1.9, 2.5, 2.6].into();
    let c = Sampled::new(x.clone(), x.iter().map(|x| of(*x)).collect()).unwrap();
    let wide = |order| Local::differences(order, 2, x.len()).window.max(5);
    let mut factor = 1.0;
    for order in 1..=4 {
        factor *= (5 - order) as f64;
        let window = wide(order);
        let d = c
            .local(
                order,
                Local {
                    window,
                    degree: window - 1,
                },
            )
            .unwrap();
        for (x, d) in x.iter().zip(d.y()) {
            let want = factor * x.powi(4 - order as i32);
            assert!((d[0] - want).abs() < 1e-8, "order {order} at {x}: {} not {want}", d[0]);
            let line = if order == 1 { -1.0 } else { 0.0 };
            assert!((d[1] - line).abs() < 1e-9);
        }
    }
}

#[test]
fn statistics_are_numpys() {
    let s = curve(&X, &Y).statistics()[0];
    assert_eq!(s.count, 10);
    let got = [
        s.minimum,
        s.maximum,
        s.mean,
        s.variance,
        s.standard_deviation,
        s.median,
        s.root_mean_square,
        s.weighted_mean,
    ];
    let want = [
        -0.4,
        3.2,
        1.41,
        1.089888888888889,
        1.0439774369635049,
        1.15,
        1.7230786401090348,
        1.5225,
    ];
    near(&got, &want);
    let one = curve(&[3.0], &[7.0]).statistics()[0];
    assert_eq!((one.mean, one.weighted_mean), (7.0, 7.0));
    // n − 1 is 0: one sample has no variance
    assert!(one.variance.is_nan() && one.standard_deviation.is_nan());
}

#[test]
fn what_cannot_be_computed_is_refused() {
    let said = |r: Result<Sampled, math_engines::Text>| r.unwrap_err().to_string();
    let two = || vec![vec![1.0], vec![2.0]];
    assert_eq!(said(Sampled::new(vec![], vec![])), "no samples");
    assert!(said(Sampled::new(vec![1.0, 1.0], two())).starts_with("the abscissas must increase"));
    assert!(said(Sampled::new(vec![0.0, f64::NAN], two())).starts_with("sample 2 has a value"));
    assert!(said(Sampled::new(vec![0.0, 1.0], vec![vec![1.0], vec![]])).starts_with("sample 2 has 0 values"));
    let c = curve(&X, &Y);
    assert!(said(c.local(1, Local { window: 11, degree: 2 })).starts_with("a window of 11"));
    assert!(said(c.local(1, Local { window: 3, degree: 3 })).starts_with("a polynomial of degree 3"));
    assert!(said(c.local(3, Local { window: 5, degree: 2 })).starts_with("a derivative of order 3"));
    let outside = c.evaluate(&[2.1], 0, Interpolation::Linear).unwrap_err().to_string();
    assert!(outside.contains("not extrapolated"), "{outside}");
}
