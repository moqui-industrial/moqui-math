//! `moqui-math-worker --self-test`: one small computation with each native library this build links, so that an
//! installation (the container of `podman/`, or a host build) shows that each library loads and runs. It prints one
//! line per library and exits with 1 when one fails. It reads no run directory and never runs as the worker.

/// Each library of the build, with the result of its computation or why it failed.
// one push per feature of the build: a `vec![…]` cannot hold the `#[cfg]`s
#[allow(clippy::vec_init_then_push)]
pub fn run() -> Vec<(&'static str, Result<String, String>)> {
    #[allow(unused_mut)]
    let mut checks: Vec<(&'static str, Result<String, String>)> = Vec::new();
    #[cfg(feature = "libtorch")]
    checks.push(("libtorch", libtorch()));
    #[cfg(feature = "ort")]
    checks.push(("onnxruntime", onnxruntime()));
    #[cfg(feature = "highs")]
    checks.push(("highs", highs()));
    #[cfg(feature = "opencv")]
    checks.push(("opencv", opencv()));
    #[cfg(feature = "openfoam")]
    checks.push(("openfoam", openfoam()));
    checks
}

/// 1 + 2 + 3 in a LibTorch tensor.
#[cfg(feature = "libtorch")]
fn libtorch() -> Result<String, String> {
    let sum = tch::Tensor::from_slice(&[1.0f64, 2.0, 3.0])
        .sum(tch::Kind::Double)
        .double_value(&[]);
    if sum == 6.0 {
        Ok(format!("sum [1, 2, 3] = {sum}"))
    } else {
        Err(format!("sum [1, 2, 3] = {sum}, not 6"))
    }
}

/// The library named by `ORT_DYLIB_PATH`, loaded, and its build information.
#[cfg(feature = "ort")]
fn onnxruntime() -> Result<String, String> {
    let path = std::env::var("ORT_DYLIB_PATH").map_err(|_| "ORT_DYLIB_PATH is not set".to_string())?;
    // loads the library; the environment is not needed to read its build information
    let _ = ort::init_from(&path).map_err(|e| format!("{path}: {e}"))?;
    Ok(ort::info().to_string())
}

/// max x + y with x + y ≤ 1, x, y ≥ 0: the objective is 1.
#[cfg(feature = "highs")]
fn highs() -> Result<String, String> {
    let mut pb = highs::RowProblem::default();
    let x = pb.add_column(1., 0..);
    let y = pb.add_column(1., 0..);
    pb.add_row(..=1, [(x, 1.), (y, 1.)]);
    let solved = pb.optimise(highs::Sense::Maximise).solve();
    let status = solved.status();
    let objective = solved.objective_value();
    if status == highs::HighsModelStatus::Optimal && (objective - 1.0).abs() < 1e-9 {
        Ok(format!("max x + y, x + y ≤ 1: {objective}"))
    } else {
        Err(format!("max x + y, x + y ≤ 1: {status:?}, {objective}"))
    }
}

/// The version of the OpenCV library loaded.
#[cfg(feature = "opencv")]
fn opencv() -> Result<String, String> {
    opencv::core::get_version_string().map_err(|e| e.to_string())
}

/// The OpenFOAM programs the engine launches, on the `PATH`.
#[cfg(feature = "openfoam")]
fn openfoam() -> Result<String, String> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    let found: Vec<&str> = ["blockMesh", "icoFoam", "simpleFoam"]
        .into_iter()
        .filter(|p| std::env::split_paths(&path).any(|d| d.join(p).is_file()))
        .collect();
    if found.len() == 3 {
        Ok(found.join(", "))
    } else {
        Err(format!("on the PATH: {}", found.join(", ")))
    }
}
