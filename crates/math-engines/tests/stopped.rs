//! R041: a run stopped (cancelled or out of time) stops at the next evaluation of argmin, with no value.

mod common;
use common::ir_of;
use math_engines::{Inputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;
use std::sync::atomic::Ordering;

const SRC: &str = "definition D : NonlinearProgram, Optimisation
  let y, one ∈ ℝ^4
  min_{m ∈ ℝ} Σ_{i} (m one_i − y_i)²
model d ≔ D solved by QuasiNewton
  where one = (1, 1, 1, 1),  y = (1, 2, 4, 9)
";

fn run(stopped: bool) -> Result<f64, String> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let budget = RunBudget::new(60, 1 << 30);
    budget.stop.store(stopped, Ordering::Relaxed);
    let mut plan = ProviderRegistry::with_builtin_pure_rust()
        .get("MmsmArgmin")
        .unwrap()
        .compile(&ir_of(SRC), &request)
        .map_err(|e| e.message.clone())?;
    let out = plan.execute(&Inputs::default(), &budget).map_err(|e| e.message.clone())?;
    Ok(out.tensors["m"].data[0])
}

#[test]
fn a_stopped_run_of_argmin_gives_no_value() {
    let m = run(false).expect("the run that is not stopped");
    assert!((m - 4.0).abs() < 1e-6, "{m}");
    let e = run(true).expect_err("a stopped run");
    assert!(e.contains("run stopped"), "{e}");
}
