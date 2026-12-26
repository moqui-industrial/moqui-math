//! Notation plan N3: models composed into one problem before it is solved (Language.md 8.5).
//! Goldens by hand: the two orders of NotationNotes.md (joint 4, one after the other 10) and
//! route_transport.math (390, worked in its header).
mod common;
use common::{corpus, ir_of};
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const TOL: f64 = 1e-7;

fn seed() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap()
}

fn run_on(engine: &str, src: &str) -> Result<Outputs, MathError> {
    let ir = ir_of(src);
    let req = PlanRequest {
        defaults: seed().parameter_defaults(),
        choices: seed().parameter_choices(),
        ..Default::default()
    };
    let reg = ProviderRegistry::with_builtin_pure_rust();
    reg.get(engine)
        .unwrap()
        .compile(&ir, &req)?
        .execute(&Inputs::default(), &RunBudget::new(60, 1 << 30))
}

fn values(out: &Outputs, name: &str) -> Vec<f64> {
    out.tensors
        .get(name)
        .unwrap_or_else(|| panic!("no output `{name}`"))
        .data
        .clone()
}

fn one(out: &Outputs, name: &str) -> f64 {
    let v = values(out, name);
    assert_eq!(v.len(), 1, "`{name}` is one value");
    v[0]
}

fn near(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= TOL * want.abs().max(1.0),
        "{what}: {got}, want {want}"
    );
}

fn solved(src: &str) -> Outputs {
    let out = run_on("MmsmClarabel", src).unwrap();
    assert_eq!(out.status.as_deref(), Some("Solved"));
    out
}

/// One call of the solver on the whole problem, of `unknowns` unknowns: the pieces of a composition are not solved apart.
fn one_solve(out: &Outputs, unknowns: usize) {
    let calls: Vec<&String> = out.messages.iter().filter(|m| m.starts_with("Clarabel:")).collect();
    assert_eq!(calls.len(), 1, "{:?}", out.messages);
    assert!(calls[0].starts_with(&format!("Clarabel: 1 solve, {unknowns} unknowns,")), "{:?}", out.messages);
}

/// Two orders that fall back on a cost when they do not get the scarce resource.
fn joint(objective: &str) -> String {
    format!(
        "definition Joint \"two orders, one scarce resource\" : LinearProgram, Optimisation\n  \
         fallback(c, z) ≔ c (1 − z)\n  min_{{x ∈ [0, 1], y ∈ [0, 1]}}  {objective}\n  s.t.\n    \
         Shared:  x + y ≤ 1\n\nmodel joint ≔ Joint solved by InteriorPoint\n"
    )
}

#[test]
fn route_transport_gives_390_by_the_route_and_in_any_order() {
    let src = corpus("route_transport.math");
    let out = solved(&src);
    near(one(&out, "objective"), 390.0, "objective");
    let x = values(&out, "x");
    for (got, want) in x.iter().zip([20.0, 10.0, 15.0, 25.0]) {
        near(*got, want, "x");
    }
    // P1 gives all its 30, P2 40 of its 50: a slack of 10 on Supply at P2
    near(50.0 - (x[2] + x[3]), 10.0, "slack of P2");
    near(30.0 - (x[0] + x[1]), 0.0, "slack of P1");

    // the routes listed backwards with their costs: each value stays with its route
    let perm = src
        .replace(
            "let R = {(P1,C1), (P1,C2), (P2,C2), (P2,C3)}",
            "let R = {(P2,C3), (P2,C2), (P1,C2), (P1,C1)}",
        )
        .replace("cost = (4, 6, 5, 3)", "cost = (3, 5, 6, 4)");
    assert_ne!(perm, src);
    let out = solved(&perm);
    near(one(&out, "objective"), 390.0, "objective permuted");
    for (got, want) in values(&out, "x").iter().zip([25.0, 15.0, 10.0, 20.0]) {
        near(*got, want, "x permuted");
    }
}

#[test]
fn a_limit_that_leaves_no_answer_gives_the_status_and_no_values() {
    // P2 to C2 limited to 14: C2 needs 25, P1 gives it at most 10 after C1
    let src = corpus("route_transport.math").replace("0 15 25 ]", "0 14 25 ]");
    let out = run_on("MmsmClarabel", &src).unwrap();
    assert_eq!(out.status.as_deref(), Some("Infeasible"));
    assert!(
        out.tensors.is_empty(),
        "no values for a problem without answer: {:?}",
        out.tensors.keys()
    );
}

#[test]
fn two_models_joined_before_solving_cost_4_where_one_after_the_other_costs_10() {
    let out = solved(&joint("fallback(4, x) + fallback(10, y)"));
    near(one(&out, "objective"), 4.0, "joint");
    one_solve(&out, 2);
    near(one(&out, "x"), 0.0, "x");
    near(one(&out, "y"), 1.0, "y");

    // the fragments in the other order: the same problem
    let out = solved(&joint("fallback(10, y) + fallback(4, x)"));
    near(one(&out, "objective"), 4.0, "swapped");
    near(one(&out, "y"), 1.0, "y swapped");

    // one after the other: A alone takes the resource, B gets what is left
    let a = solved(
        "definition A : LinearProgram, Optimisation\n  min_{x ∈ [0, 1]}  4 (1 − x)\n\nmodel a ≔ A solved by InteriorPoint\n",
    );
    let xa = one(&a, "x");
    near(xa, 1.0, "A alone");
    let b = solved(&format!(
        "definition B : LinearProgram, Optimisation\n  let used ∈ ℝ\n  min_{{y ∈ [0, 1]}}  10 (1 − y)\n  s.t.\n    \
         Left:  used + y ≤ 1\n\nmodel b ≔ B solved by InteriorPoint\n  where used = {}\n",
        xa.round()
    ));
    near(one(&a, "objective") + one(&b, "objective"), 10.0, "one after the other");

    // each alone, without the shared constraint: both take the resource, 2 units of 1
    let alone = |c: f64, z: &str| {
        let s = solved(&format!(
            "definition O : LinearProgram, Optimisation\n  min_{{{z} ∈ [0, 1]}}  {c} (1 − {z})\n\nmodel o ≔ O solved by InteriorPoint\n"
        ));
        one(&s, z)
    };
    assert!(
        alone(4.0, "x") + alone(10.0, "y") > 1.0 + 0.5,
        "independent answers break the shared resource"
    );
}

#[test]
fn the_joint_objective_reads_its_fragments_and_ties_are_kept() {
    // nothing given to either order: 4 + 10
    let src = joint("fallback(4, x) + fallback(10, y)").replace("x ∈ [0, 1], y ∈ [0, 1]", "x ∈ [0, 0], y ∈ [0, 0]");
    near(one(&solved(&src), "objective"), 14.0, "no resource");

    // equal costs: any split of the resource is an answer, the cost is 4 and the resource is used up
    let out = solved(&joint("fallback(4, x) + fallback(4, y)"));
    near(one(&out, "objective"), 4.0, "tie");
    near(one(&out, "x") + one(&out, "y"), 1.0, "tie uses the resource");
}

#[test]
fn real_and_integer_unknowns_are_not_the_same_problem() {
    let real = solved(
        "definition Real : LinearProgram, Optimisation\n  max_{x ∈ ℝ, 0 ≤ x ≤ 1.5}  x\n\nmodel real ≔ Real solved by InteriorPoint\n",
    );
    near(one(&real, "objective"), 1.5, "real");
    // Pumpkin takes integer coefficients and says so, instead of rounding 1.5
    let e = run_on(
        "MmsmPumpkin",
        "definition Int : LinearProgram, Optimisation\n  max_{x ∈ ℤ, 0 ≤ x ≤ 1.5}  x\n\nmodel int ≔ Int solved by ConstraintProgramming\n",
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("1.5") && e.contains("integer"), "{e}");
}

#[test]
fn the_shortest_path_balances_every_place_by_an_incidence_built_apart() {
    // the restricted sums of the model against an incidence matrix written here, column per road:
    // +1 where the road leaves, −1 where it arrives (Ahuja, Magnanti, Orlin 1.2)
    let src = corpus("shortest_path.math").replace("solved by Simplex", "solved by InteriorPoint");
    let out = solved(&src);
    near(one(&out, "objective"), 8.0, "s → b → a → t is 1 + 2 + 5");
    let places = ["s", "a", "b", "t"];
    let roads = [("s", "a"), ("s", "b"), ("b", "a"), ("a", "t"), ("b", "t")];
    let x = values(&out, "x");
    assert_eq!(x.len(), roads.len());
    for (got, want) in x.iter().zip([0.0, 1.0, 1.0, 1.0, 0.0]) {
        near(*got, want, "roads taken");
    }
    for (place, balance) in places.iter().zip([1.0, 0.0, 0.0, -1.0]) {
        let net: f64 = roads
            .iter()
            .zip(&x)
            .map(|((from, to), flow)| {
                (if from == place { 1.0 } else { 0.0 } - if to == place { 1.0 } else { 0.0 }) * flow
            })
            .sum();
        near(net, balance, place);
    }
}

/// A reusable cost written once as a component and used twice by the joint problem (Language.md 11.10): the same
/// one problem, the same 4.
const FALLBACK: &str = "definition Fallback \"what an order costs without the resource\" : LinearProgram\n  \
                        let c, z ∈ ℝ\n  f ≔ c (1 − z)\n\n";

#[test]
fn the_joint_problem_from_a_reusable_component_is_the_same_problem() {
    let src = format!(
        "{FALLBACK}definition Joint \"two orders, one scarce resource\" : LinearProgram, Optimisation\n  \
         uses Fallback as a, b\n  a: c = 4, z = x\n  b: c = 10, z = y\n  \
         min_{{x ∈ [0, 1], y ∈ [0, 1]}}  a.f + b.f\n  s.t.\n    Shared:  x + y ≤ 1\n\n\
         model joint ≔ Joint solved by InteriorPoint\n"
    );
    let out = solved(&src);
    near(one(&out, "objective"), 4.0, "joint by component");
    one_solve(&out, 2);
    near(one(&out, "x"), 0.0, "x");
    near(one(&out, "y"), 1.0, "y");
}


/// The cost written as a composition of two arrows the component leaves open (Language.md 11.13, 11.14): what an
/// order misses, then its cost per unit. Each use binds its own, and the whole is still the one problem.
#[test]
fn the_joint_problem_from_composed_arrows_is_the_same_problem() {
    let src = "definition Shortfall \"an order's cost by what it misses\" : LinearProgram\n  \
               let z ∈ ℝ\n  F : ℝ → ℝ\n  G : ℝ → ℝ\n  R ≔ F ∘ G\n  f ≔ R(z)\n\n\
               definition Joint \"two orders, one scarce resource\" : LinearProgram, Optimisation\n  \
               miss(t) ≔ 1 − t\n  cost4(q) ≔ 4 q\n  cost10(q) ≔ 10 q\n  uses Shortfall as a, b\n  \
               a: F = cost4, G = miss, z = x\n  b: F = cost10, G = miss, z = y\n  min_{x ∈ [0, 1], y ∈ [0, 1]}  a.f + b.f\n  s.t.\n    Shared:  x + y ≤ 1\n\n\
               model joint ≔ Joint solved by InteriorPoint\n";
    let out = solved(src);
    near(one(&out, "objective"), 4.0, "joint by arrows");
    one_solve(&out, 2);
    near(one(&out, "x"), 0.0, "x");
    near(one(&out, "y"), 1.0, "y");
    // the costs bound the other way round: the resource goes to x, which now costs 10
    let out = solved(&src.replace("a: F = cost4", "a: F = cost10").replace("b: F = cost10", "b: F = cost4"));
    near(one(&out, "objective"), 4.0, "swapped bindings");
    near(one(&out, "x"), 1.0, "x swapped");
    near(one(&out, "y"), 0.0, "y swapped");
}

/// The records of each component as the database holds them (its closure), and the composite translated against them.
fn from_database(components: &[(&str, &str)], src: &str) -> Result<math_ir::MathIr, String> {
    let vocab = seed();
    let stored = components
        .iter()
        .map(|(name, text)| {
            let t = math_lang::translate(text, &format!("{name}.math"), &vocab, &math_lang::Options::default()).unwrap();
            let ir = math_ir::MathIr::from_seed_xml(&t.xml).unwrap();
            let closure = math_ir::closure::definition_closure(name, &ir).unwrap().expect("the definition");
            math_lang::StoredDefinition {
                def: name.to_string(),
                records: closure.entities.into_iter().flat_map(|(e, m)| m.into_values().map(move |a| (e.clone(), a))).collect(),
            }
        })
        .collect();
    let opts = math_lang::Options { stored, ..Default::default() };
    let t = math_lang::translate(src, "joint.math", &vocab, &opts).map_err(|d| d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n"))?;
    Ok(math_ir::MathIr::from_seed_xml(&t.xml).expect("seed xml"))
}

fn solved_ir(ir: &math_ir::MathIr) -> Outputs {
    let req = PlanRequest { defaults: seed().parameter_defaults(), choices: seed().parameter_choices(), ..Default::default() };
    let reg = ProviderRegistry::with_builtin_pure_rust();
    let out = reg.get("MmsmClarabel").unwrap().compile(ir, &req).unwrap().execute(&Inputs::default(), &RunBudget::new(60, 1 << 30)).unwrap();
    assert_eq!(out.status.as_deref(), Some("Solved"));
    out
}

#[test]
fn the_joint_problem_from_components_of_the_database_is_the_same_problem() {
    let composite = |cost: &str| {
        format!(
            "definition JointDb : LinearProgram, Optimisation\n  {cost}\n  min_{{x ∈ [0, 1], y ∈ [0, 1]}}  a.f + b.f\n  \
             s.t.\n    Shared:  x + y ≤ 1\n\nmodel joint ≔ JointDb solved by InteriorPoint\n"
        )
    };
    let fallback = FALLBACK.trim_end();
    let ir = from_database(&[("Fallback", fallback)], &composite("uses Fallback as a, b\n  a: c = 4, z = x\n  b: c = 10, z = y")).unwrap();
    let out = solved_ir(&ir);
    near(one(&out, "objective"), 4.0, "joint by a stored formula");
    one_solve(&out, 2);
    near(one(&out, "y"), 1.0, "y");

    let shortfall = "definition Shortfall \"an order's cost by what it misses\" : LinearProgram\n  \
                     let z ∈ ℝ\n  F : ℝ → ℝ\n  G : ℝ → ℝ\n  R ≔ F ∘ G\n  f ≔ R(z)";
    let arrows = from_database(
        &[("Shortfall", shortfall)],
        &composite("miss(t) ≔ 1 − t\n  cost4(q) ≔ 4 q\n  cost10(q) ≔ 10 q\n  uses Shortfall as a, b\n  \
                    a: F = cost4, G = miss, z = x\n  b: F = cost10, G = miss, z = y"),
    );
    let out = solved_ir(&arrows.unwrap());
    near(one(&out, "objective"), 4.0, "joint by stored arrows");
    one_solve(&out, 2);
    near(one(&out, "y"), 1.0, "y");
    let swapped = from_database(
        &[("Shortfall", shortfall)],
        &composite("miss(t) ≔ 1 − t\n  cost4(q) ≔ 4 q\n  cost10(q) ≔ 10 q\n  uses Shortfall as a, b\n  \
                    a: F = cost10, G = miss, z = x\n  b: F = cost4, G = miss, z = y"),
    )
    .unwrap();
    let out = solved_ir(&swapped);
    near(one(&out, "objective"), 4.0, "stored arrows, swapped");
    near(one(&out, "x"), 1.0, "x swapped");

    // an application to another expression still has no name to bind (Language.md 11.13)
    let doubled = shortfall.replace("  R ≔ F ∘ G\n  f ≔ R(z)", "  f ≔ F(2 z)");
    let refused = from_database(&[("Shortfall", &doubled)], &composite("cost4(q) ≔ 4 q\n  uses Shortfall as a, b\n  a: F = cost4, G = cost4, z = x\n  b: F = cost4, G = cost4, z = y"))
        .unwrap_err();
    assert!(refused.contains("M040") && refused.contains("applied to an expression"), "{refused}");
}
