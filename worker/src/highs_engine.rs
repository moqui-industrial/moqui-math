//! `MmsmHighs` (phase 3 section 4, docs/Providers.md): LP, convex QP and MILP read from the model's DAG as for
//! `MmsmClarabel`, solved by HiGHS. The objective and the constraints are polynomials of degree at most 2 in the
//! unknowns ([`Quad`]); each constraint element is a row `lo ≤ a·x ≤ hi`, each bound a column bound, each unknown in
//! `ℤ` or `𝔹` an integer column.

use highs::{HessianFormat, HighsModelStatus, HighsSolutionStatus, RowProblem};
use math_engines::eval::Quad;
use math_engines::model::ModelView;
use math_engines::problem::{Domain, Problem, Rel, Sense};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError};
use math_ir::MathIr;
use std::collections::{BTreeMap, HashMap};

/// The operations the engine takes: those [`Quad`] evaluates and the relations of a problem.
pub const OPERATIONS: &[&str] = &[
    "TtMinimize",
    "TtMaximize",
    "TtFind",
    "TtEquality",
    "TtLessEqual",
    "TtGreaterEqual",
    "TtLessThan",
    "TtGreaterThan",
    "TtAnd",
    "TtTensorAdd",
    "TtTensorSub",
    "TtTensorMul",
    "TtTensorPermute",
    "TtTupleSelect",
    "TtTupleSum",
    "TtFunctionValue",
    "TtDerivative",
    "TtIntegral",
    "TtTensorUnsqueeze",
    "TtTensorDiv",
    "TtTensorNeg",
    "TtTensorPow",
    "TtTensorSum",
    "TtVectorDot",
    "TtTensorElement",
    "TtMatrixProduct",
    "TtMatrixTranspose",
    "TtTensorConcat",
];

/// What a run gives: the values by symbol, the status and the messages to record.
pub struct Solved {
    pub tensors: BTreeMap<String, TensorData>,
    pub status: String,
    pub messages: Vec<String>,
}

fn unsupported(message: String, id: &str) -> MathError {
    MathError::coded("E013", message, id)
}

pub fn run(
    ir: &MathIr,
    model_id: Option<&str>,
    defaults: &BTreeMap<String, f64>,
    inputs: &Inputs,
    outputs: &[String],
) -> Result<Solved, MathError> {
    let mut view = ModelView::new(ir, model_id)?;
    view.set_defaults(defaults.iter().map(|(k, v)| (k.clone(), *v)).collect());
    view.bind_inputs(inputs)?;
    for t in view.topological(&view.linked_transformations())? {
        let ty = view
            .transformation(&t)
            .and_then(|a| a.get("transformationTypeEnumId"))
            .cloned()
            .unwrap_or_default();
        if !OPERATIONS.contains(&ty.as_str()) {
            return Err(unsupported(
                format!("engine MmsmHighs does not run {ty} (Transformation {t}, docs/Providers.md)"),
                &t,
            ));
        }
    }
    let problem = Problem::new(&view)?;
    let method = view.method.clone().unwrap_or_default();
    let integer = problem.domains.iter().any(|d| *d != Domain::Continuous);
    if integer && method == "MmsmSimplex" {
        let k = problem.domains.iter().position(|d| *d != Domain::Continuous).unwrap();
        let u = problem
            .unknowns
            .iter()
            .rev()
            .find(|u| u.offset <= k)
            .expect("an unknown");
        return Err(MathError::at(
            format!(
                "`{}` is an integer: Simplex solves continuous problems (use BranchAndBound)",
                u.name
            ),
            &u.record,
        ));
    }
    if let Some(g) = problem.globals.first() {
        return Err(unsupported(
            format!("global constraint (Transformation {g}): HiGHS takes linear constraints"),
            g,
        ));
    }
    let n = problem.n;
    let vars: Vec<Quad> = (0..n).map(Quad::var).collect();
    let mut ev = problem.eval_at(&vars);
    let (sense, objective_id) = problem
        .objective
        .clone()
        .ok_or_else(|| MathError::at("the model has no objective", &view.def_id))?;
    let f = problem.objective_at(&mut ev)?;
    if f.degree() > 2 {
        return Err(unsupported("an objective of degree above 2".into(), &objective_id));
    }
    if f.degree() == 2 && integer {
        return Err(unsupported(
            "a quadratic objective with integer unknowns: HiGHS has no MIQP".into(),
            &objective_id,
        ));
    }
    let relations = problem.relations(&mut ev)?;

    let mut pb = RowProblem::default();
    let mut cols = Vec::with_capacity(n);
    for i in 0..n {
        let (mut lo, mut hi) = problem.bounds[i];
        if problem.domains[i] == Domain::Binary {
            lo = lo.max(0.0);
            hi = hi.min(1.0);
        }
        let cost = f.lin.get(&i).copied().unwrap_or(0.0);
        cols.push(pb.add_column_with_integrality(cost, lo..=hi, problem.domains[i] != Domain::Continuous));
    }
    for r in &relations {
        for g in &r.g.data {
            if g.degree() > 1 {
                return Err(unsupported(
                    format!(
                        "non-linear constraint (Transformation {}): HiGHS takes linear constraints",
                        r.record
                    ),
                    &r.record,
                ));
            }
            let row: Vec<_> = g
                .lin
                .iter()
                .filter(|(_, v)| **v != 0.0)
                .map(|(i, v)| (cols[*i], *v))
                .collect();
            let rhs = -g.c;
            match r.rel {
                Rel::Equal => pb.add_row(rhs..=rhs, row),
                Rel::LessEqual | Rel::Less => pb.add_row(f64::NEG_INFINITY..=rhs, row),
                Rel::NotEqual => {
                    return Err(unsupported(
                        format!(
                            "≠ (Transformation {}): HiGHS takes linear constraints, use a CP method",
                            r.record
                        ),
                        &r.record,
                    ));
                }
            }
        }
    }
    let mut model = pb.optimise(match sense {
        // `find`: the objective is 0 (Language.md 8.5)
        Sense::Minimize | Sense::Find => highs::Sense::Minimise,
        Sense::Maximize => highs::Sense::Maximise,
    });
    model.make_quiet();
    model.set_option("threads", 1);
    model.set_option("mip_rel_gap", problem.default("HighsMipRelGap")?);
    model.set_option("primal_feasibility_tolerance", problem.default("HighsFeasTol")?);
    model.set_option("dual_feasibility_tolerance", problem.default("HighsFeasTol")?);
    model.set_option("mip_feasibility_tolerance", problem.default("HighsFeasTol")?);
    model.set_option("time_limit", problem.default("HighsTimeLimit")?);
    if f.degree() == 2 {
        // ½ xᵀQx, Q lower triangular by columns: x_i² counts twice, x_i x_j once below the diagonal
        let mut columns: Vec<Vec<(i32, f64)>> = vec![Vec::new(); n];
        let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        for ((i, j), v) in &f.quad {
            let (r, c) = if i >= j { (*i, *j) } else { (*j, *i) };
            *entries.entry((c, r)).or_default() += if i == j { 2.0 * v } else { *v };
        }
        for ((c, r), v) in entries {
            if v != 0.0 {
                columns[c].push((r as i32, v));
            }
        }
        model
            .try_pass_hessian(HessianFormat::Triangular, columns)
            .map_err(|e| MathError::at(format!("HiGHS: {e}"), &objective_id))?;
    }
    let solved = model
        .try_solve()
        .map_err(|e| MathError::new(format!("HiGHS did not solve the problem: {e:?}")))?;
    let feasible = solved.primal_solution_status() == HighsSolutionStatus::Feasible;
    let status = highs_status(solved.status(), feasible)
        .map_err(|other| MathError::new(format!("HiGHS did not solve the problem: {other}")))?;
    let mut messages = vec![format!(
        "HiGHS: {} simplex iterations, {} interior-point iterations",
        solved.simplex_iteration_count(),
        solved.ipm_iteration_count()
    )];
    if integer {
        messages.push(format!("HiGHS: MIP gap {:e}", solved.mip_gap()));
    }
    if status == "Feasible" {
        messages.push(format!("HiGHS: stopped by {:?}", solved.status()));
    }
    if !matches!(status, "Solved" | "Feasible") {
        return Ok(Solved {
            tensors: BTreeMap::new(),
            status: status.into(),
            messages,
        });
    }
    let mut x = solved.get_solution().columns().to_vec();
    for (i, d) in problem.domains.iter().enumerate() {
        if *d != Domain::Continuous {
            x[i] = x[i].round();
        }
    }
    let out = problem.outputs(&x, status)?;
    let mut tensors: BTreeMap<String, TensorData> = out.tensors.into_iter().collect();
    let mut overrides = HashMap::new();
    for u in &problem.unknowns {
        let size: usize = u.shape.iter().product();
        overrides.insert(
            u.record.clone(),
            math_engines::eval::Tens {
                shape: u.shape.clone(),
                data: x[u.offset..u.offset + size].to_vec(),
            },
        );
    }
    let mut extra = math_engines::Outputs::default();
    let rest: Vec<String> = outputs.iter().filter(|o| !tensors.contains_key(*o)).cloned().collect();
    math_engines::problem::computed_outputs(&view, &rest, overrides, &mut extra)?;
    tensors.extend(extra.tensors);
    Ok(Solved {
        tensors,
        status: status.into(),
        messages,
    })
}

/// The status of a run from HiGHS's (Language.md 8.5): a limit with a feasible point is `Feasible`, without one the
/// limit itself, never a value; a status that is no answer is refused with its name.
fn highs_status(status: HighsModelStatus, feasible: bool) -> Result<&'static str, String> {
    Ok(match status {
        HighsModelStatus::Optimal | HighsModelStatus::ModelEmpty => "Solved",
        HighsModelStatus::Infeasible => "Infeasible",
        HighsModelStatus::Unbounded => "Unbounded",
        HighsModelStatus::UnboundedOrInfeasible => "InfeasibleOrUnbounded",
        HighsModelStatus::ReachedTimeLimit
        | HighsModelStatus::ReachedIterationLimit
        | HighsModelStatus::ReachedSolutionLimit
        | HighsModelStatus::ReachedInterrupt
        | HighsModelStatus::ReachedMemoryLimit
            if feasible =>
        {
            "Feasible"
        }
        HighsModelStatus::ReachedTimeLimit => "TimeLimit",
        HighsModelStatus::ReachedIterationLimit => "IterationLimit",
        HighsModelStatus::ReachedMemoryLimit => "Stalled",
        HighsModelStatus::ReachedSolutionLimit | HighsModelStatus::ReachedInterrupt => "Unknown",
        other => return Err(format!("{other:?}")),
    })
}

#[cfg(test)]
mod tests {
    //! The corpus models written `solved by Simplex` or `BranchAndBound` against their published or hand-computed
    //! optima, a MILP whose integer optimum differs from its relaxation's, a QP, and the statuses without values.
    use super::*;
    use math_lang::vocab::seed::SeedVocabulary;
    use math_lang::{Options, translate};
    use std::path::Path;

    fn component() -> &'static Path {
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
    }

    fn vocab() -> SeedVocabulary {
        SeedVocabulary::load_from_component_dir(component()).unwrap()
    }

    fn solve(src: &str) -> Result<Solved, MathError> {
        let t = translate(src, "test.math", &vocab(), &Options::default())
            .unwrap_or_else(|d| panic!("{}", d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
        let ir = MathIr::from_seed_xml(&t.xml).unwrap();
        let defaults = vocab().parameter_defaults().into_iter().collect();
        // the outputs the server asks for when the caller names none: the unknowns and the computed symbols
        let outputs = math_engines::default_outputs(&ModelView::new(&ir, None).unwrap());
        run(&ir, None, &defaults, &Inputs::default(), &outputs)
    }

    fn corpus(name: &str) -> Solved {
        let src = std::fs::read_to_string(component().join("test/math").join(format!("{name}.math"))).unwrap();
        solve(&src).unwrap_or_else(|e| panic!("{name}: {}", e.message))
    }

    fn value(s: &Solved, name: &str) -> Vec<f64> {
        s.tensors.get(name).unwrap_or_else(|| panic!("no {name}")).data.clone()
    }

    fn close(found: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(found.len(), expected.len(), "{found:?} vs {expected:?}");
        for (f, e) in found.iter().zip(expected) {
            assert!((f - e).abs() <= tol * e.abs().max(1.0), "{found:?} vs {expected:?}");
        }
    }

    /// R044: each status of HiGHS, injected, gives its own status of the run.
    #[test]
    fn each_status_of_highs_is_its_own() {
        use HighsModelStatus as H;
        for (status, feasible, want) in [
            (H::Optimal, true, Ok("Solved")),
            (H::ModelEmpty, false, Ok("Solved")),
            (H::Infeasible, false, Ok("Infeasible")),
            (H::Unbounded, false, Ok("Unbounded")),
            (H::UnboundedOrInfeasible, false, Ok("InfeasibleOrUnbounded")),
            (H::ReachedTimeLimit, true, Ok("Feasible")),
            (H::ReachedIterationLimit, true, Ok("Feasible")),
            (H::ReachedTimeLimit, false, Ok("TimeLimit")),
            (H::ReachedIterationLimit, false, Ok("IterationLimit")),
            (H::ReachedMemoryLimit, false, Ok("Stalled")),
            (H::ReachedInterrupt, false, Ok("Unknown")),
            (H::ReachedSolutionLimit, false, Ok("Unknown")),
        ] {
            assert_eq!(highs_status(status, feasible), want, "{status:?} {feasible}");
        }
        assert!(highs_status(H::SolveError, false).is_err());
    }

    #[test]
    fn the_corpus_lps_reach_their_optima() {
        // (model, objective, unknown and its values when they are unique)
        let cases: &[(&str, f64, Option<(&str, &[f64])>)] = &[
            ("ortools_lp", 34.0, Some(("x", &[6.0]))),
            ("production_plan", 2200.0, Some(("x", &[40.0, 20.0]))),
            ("ampl_transport", 196200.0, None),
            ("ampl_steel", 192000.0, Some(("Make", &[6000.0, 1400.0]))),
            ("load_limit", 12.0, Some(("x", &[12.0]))),
            ("premium_floor", 3100.0, Some(("x", &[40.0, 50.0]))),
            ("ampl_diet", 88.2, None),
            ("ampl_multmip1", 420.0, Some(("Use", &[1.0, 0.0, 0.0, 1.0]))),
        ];
        for (name, objective, unknown) in cases {
            let s = corpus(name);
            assert_eq!(s.status, "Solved", "{name}");
            close(&value(&s, "objective"), &[*objective], 1e-9);
            if let Some((u, v)) = unknown {
                close(&value(&s, u), v, 1e-7);
            }
        }
    }

    #[test]
    fn the_integer_optimum_differs_from_the_relaxation() {
        // Winston's example: the LP relaxation is 41.25 at (3.75, 2.25), the integer optimum 40 at (5, 0)
        let integer = solve(
            "definition Pick \"integer pick\" : MixedIntegerLinearProgram, Optimisation\n\
             \x20 max_{x, y ∈ ℤ}  8x + 5y\n\
             \x20 s.t.\n\
             \x20   a:  x + y ≤ 6\n\
             \x20   b:  9x + 5y ≤ 45\n\
             \x20   c:  x ≥ 0\n\
             \x20   d:  y ≥ 0\n\
             model pick ≔ Pick solved by BranchAndBound\n",
        )
        .unwrap();
        assert_eq!(integer.status, "Solved");
        close(&value(&integer, "objective"), &[40.0], 1e-9);
        close(&value(&integer, "x"), &[5.0], 0.0);
        close(&value(&integer, "y"), &[0.0], 0.0);
        let relaxed = solve(
            "definition Pick \"relaxed pick\" : LinearProgram, Optimisation\n\
             \x20 max_{x, y ∈ ℝ₊}  8x + 5y\n\
             \x20 s.t.\n\
             \x20   a:  x + y ≤ 6\n\
             \x20   b:  9x + 5y ≤ 45\n\
             model pick ≔ Pick solved by Simplex\n",
        )
        .unwrap();
        close(&value(&relaxed, "objective"), &[41.25], 1e-9);
        close(&value(&relaxed, "x"), &[3.75], 1e-9);
    }

    #[test]
    fn simplex_refuses_integer_unknowns() {
        let e = solve(
            "definition Pick \"integer pick\" : MixedIntegerLinearProgram, Optimisation\n\
             \x20 max_{x ∈ ℤ}  x\n\
             \x20 s.t.\n\
             \x20   a:  2x ≤ 5\n\
             model pick ≔ Pick solved by Simplex\n",
        )
        .err()
        .expect("refused");
        assert!(e.message.contains("BranchAndBound"), "{}", e.message);
    }

    #[test]
    fn a_convex_qp_is_solved_with_its_hessian() {
        // energy_dispatch: p² + 2e² − 8p − 8e on [0, 5] × [0, 3], optimum −24 at (4, 2)
        let s = corpus("energy_dispatch");
        assert_eq!(s.status, "Solved");
        close(&value(&s, "objective"), &[-24.0], 1e-7);
        close(&value(&s, "p"), &[4.0], 1e-5);
        close(&value(&s, "e"), &[2.0], 1e-5);
    }

    #[test]
    fn infeasible_and_unbounded_are_statuses_without_values() {
        let infeasible = solve(
            "definition Never \"never\" : LinearProgram, Optimisation\n\
             \x20 max_{x ∈ ℝ}  x\n\
             \x20 s.t.\n\
             \x20   low:  x ≥ 3\n\
             \x20   high: x ≤ 1\n\
             model never ≔ Never solved by Simplex\n",
        )
        .unwrap();
        assert!(
            matches!(infeasible.status.as_str(), "Infeasible" | "InfeasibleOrUnbounded"),
            "{}",
            infeasible.status
        );
        assert!(infeasible.tensors.is_empty());
        let unbounded = solve(
            "definition Endless \"endless\" : LinearProgram, Optimisation\n\
             \x20 max_{x, y ∈ ℝ₊}  x + y\n\
             \x20 s.t.\n\
             \x20   gap:  x − y ≤ 1\n\
             model endless ≔ Endless solved by Simplex\n",
        )
        .unwrap();
        assert!(
            matches!(unbounded.status.as_str(), "Unbounded" | "InfeasibleOrUnbounded"),
            "{}",
            unbounded.status
        );
        assert!(unbounded.tensors.is_empty());
    }

    #[test]
    fn a_non_linear_constraint_is_e013() {
        let e = solve(
            "definition Bent \"bent\" : NonlinearProgram, Optimisation\n\
             \x20 max_{x, y ∈ ℝ₊}  x + y\n\
             \x20 s.t.\n\
             \x20   disc:  x y ≤ 4\n\
             model bent ≔ Bent solved by Simplex\n",
        )
        .err()
        .expect("refused");
        assert_eq!(e.code.as_deref(), Some("E013"), "{}", e.message);
    }
}
