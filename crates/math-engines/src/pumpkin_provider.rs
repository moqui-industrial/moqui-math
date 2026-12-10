//! `MmsmPumpkin` (T5.7): constraint programming over the model's integer unknowns. The constraints are read as
//! expressions of the unknowns ([`Cp`]): sums with integer coefficients of the unknowns and of terms `|e|` and `e f`,
//! each of which gets an auxiliary variable with Pumpkin's `absolute` or `times` (Language.md 8.5); they are posted
//! as `≤`, `<`, `=`, `≠`, with the global constraints `cumulative`, `disjunctive` and `all_different`. A domain comes
//! from the bounds and from the constraints on one variable. A constant objective is a satisfaction problem, another
//! is a variable optimised (linear SAT-UNSAT).

use crate::eval::{Elem, Func};
use crate::model::ModelView;
use crate::problem::{Domain, Global, Problem, Rel, Sense};
use crate::{Inputs, MathError, MathProvider, Outputs, Plan, PlanRequest, RunBudget, Text, text};
use math_ir::MathIr;
use pumpkin_solver::Solver;
use pumpkin_solver::constraint_arguments::ArgDisjunctiveTask;
use pumpkin_solver::constraints;
use pumpkin_solver::optimisation::OptimisationDirection;
use pumpkin_solver::optimisation::linear_sat_unsat::LinearSatUnsat;
use pumpkin_solver::proof::ConstraintTag;
use pumpkin_solver::results::{OptimisationResult, ProblemSolution, SatisfactionResult, SolutionReference};
use pumpkin_solver::termination::TimeBudget;
use pumpkin_solver::variables::{AffineView, DomainId, TransformableVariable};
use std::time::Duration;

pub struct PumpkinProvider;

impl MathProvider for PumpkinProvider {
    fn engine(&self) -> &'static str {
        "MmsmPumpkin"
    }

    fn version(&self) -> &'static str {
        "pumpkin-solver 0.2"
    }

    fn capabilities(&self) -> &[&'static str] {
        &[
            "TtMinimize",
            "TtMaximize",
            "TtEquality",
            "TtNotEqual",
            "TtLessEqual",
            "TtLessThan",
            "TtGreaterEqual",
            "TtGreaterThan",
            "TtAnd",
            "TtTensorAdd",
            "TtTensorSub",
            "TtTensorMul",
            "TtTensorNeg",
            "TtTensorDiv",
            "TtTensorPow",
            "TtTensorAbs",
            "TtTensorMax",
            "TtTensorMin",
            "TtTensorSum",
            "TtVectorDot",
            "TtTensorElement",
            "TtMatrixProduct",
            "TtCumulative",
            "TtAllDifferent",
            "TtDisjunctive",
        ]
    }

    fn compile(&self, ir: &MathIr, plan: &PlanRequest) -> Result<Box<dyn Plan>, MathError> {
        let view = ModelView::new(ir, plan.model_id.as_deref())?;
        crate::require_capabilities(&view, self)?;
        Ok(Box::new(PumpkinPlan {
            ir: ir.clone(),
            request: plan.clone(),
        }))
    }
}

struct PumpkinPlan {
    ir: MathIr,
    request: PlanRequest,
}

/// `v` as an integer; `what` names it in the error (`the duration`), as a phrase of its own (Language.md 6.1).
fn integer(v: f64, what: &str, record: &str) -> Result<i32, MathError> {
    if v.fract() != 0.0 || v.abs() > i32::MAX as f64 {
        return Err(MathError::at(
            text!("${what} ${value} is not an integer: Pumpkin takes integer coefficients", what = @text!(what), value = v),
            record,
        ));
    }
    Ok(v as i32)
}

/// An expression of the integer unknowns as Pumpkin is given it (Language.md 8.5, integer arithmetic): an affine
/// combination of atoms, each an unknown or a term that gets an auxiliary integer of its own (`|e|`, `e f`).
#[derive(Debug, Clone, PartialEq)]
pub struct Cp {
    c: f64,
    terms: Vec<(f64, Atom)>,
}

#[derive(Debug, Clone, PartialEq)]
enum Atom {
    Var(usize),
    Abs(Box<Cp>),
    Times(Box<Cp>, Box<Cp>),
    /// `items[index]`, `index` 1-based.
    Element(Vec<Cp>, Box<Cp>),
    /// `max(items)` (`true`) or `min(items)`.
    Extremum(bool, Vec<Cp>),
}

impl Cp {
    fn var(i: usize) -> Self {
        Cp {
            c: 0.0,
            terms: vec![(1.0, Atom::Var(i))],
        }
    }

    fn scaled(&self, k: f64) -> Self {
        if k == 0.0 {
            return Cp::constant(0.0);
        }
        Cp {
            c: self.c * k,
            terms: self.terms.iter().map(|(a, t)| (a * k, t.clone())).collect(),
        }
    }

    fn plus(&self, o: &Cp) -> Self {
        let mut terms = self.terms.clone();
        for (a, t) in &o.terms {
            match terms.iter_mut().find(|(_, u)| u == t) {
                Some(e) => e.0 += a,
                None => terms.push((*a, t.clone())),
            }
        }
        terms.retain(|(a, _)| *a != 0.0);
        Cp { c: self.c + o.c, terms }
    }

    /// The single unknown `x` when the expression is `a x + c`.
    fn single_var(&self) -> Option<(usize, f64)> {
        match self.terms.as_slice() {
            [(a, Atom::Var(i))] => Some((*i, *a)),
            _ => None,
        }
    }
}

impl Elem for Cp {
    fn constant(v: f64) -> Self {
        Cp {
            c: v,
            terms: Vec::new(),
        }
    }
    fn as_constant(&self) -> Option<f64> {
        self.terms.is_empty().then_some(self.c)
    }
    fn add(&self, o: &Self) -> Result<Self, Text> {
        Ok(self.plus(o))
    }
    fn sub(&self, o: &Self) -> Result<Self, Text> {
        Ok(self.plus(&o.scaled(-1.0)))
    }
    fn mul(&self, o: &Self) -> Result<Self, Text> {
        Ok(match (self.as_constant(), o.as_constant()) {
            (Some(k), _) => o.scaled(k),
            (_, Some(k)) => self.scaled(k),
            _ => Cp {
                c: 0.0,
                terms: vec![(1.0, Atom::Times(Box::new(self.clone()), Box::new(o.clone())))],
            },
        })
    }
    fn div(&self, o: &Self) -> Result<Self, Text> {
        match o.as_constant() {
            Some(k) if k != 0.0 => Ok(self.scaled(1.0 / k)),
            Some(_) => Err(text!("a division by zero")),
            None => Err(text!("a division by an expression of the unknowns")),
        }
    }
    fn neg(&self) -> Self {
        self.scaled(-1.0)
    }
    fn powf(&self, e: f64) -> Result<Self, Text> {
        if let Some(k) = self.as_constant() {
            return Ok(Cp::constant(Elem::powf(&k, e)?));
        }
        if e.fract() != 0.0 || e < 0.0 {
            return Err(text!(
                "Pumpkin takes whole powers of the unknowns: given ${exponent}",
                exponent = e
            ));
        }
        let mut out = Cp::constant(1.0);
        for _ in 0..e as u32 {
            out = out.mul(self)?;
        }
        Ok(out)
    }
    fn apply(&self, f: Func) -> Result<Self, Text> {
        if let Some(k) = self.as_constant() {
            return Ok(Cp::constant(Elem::apply(&k, f)?));
        }
        match f {
            Func::Abs => Ok(Cp {
                c: 0.0,
                terms: vec![(1.0, Atom::Abs(Box::new(self.clone())))],
            }),
            other => Err(text!(
                "${function} of the unknowns: Pumpkin takes sums, products and |·| of them",
                function = format!("{other:?}")
            )),
        }
    }
    fn element(items: &[Self], index: &Self) -> Result<Self, Text> {
        if let Some(k) = index.as_constant() {
            if k.fract() != 0.0 || k < 1.0 || k > items.len() as f64 {
                return Err(text!(
                    "the index ${index} is not a position from 1 to ${count}",
                    index = k,
                    count = items.len()
                ));
            }
            return Ok(items[k as usize - 1].clone());
        }
        Ok(Cp {
            c: 0.0,
            terms: vec![(1.0, Atom::Element(items.to_vec(), Box::new(index.clone())))],
        })
    }
    fn extremum(items: &[Self], max: bool) -> Result<Self, Text> {
        if items.is_empty() {
            return Err(text!("max or min of no value"));
        }
        if let Some(values) = items.iter().map(Elem::as_constant).collect::<Option<Vec<f64>>>() {
            let pick = if max { f64::max } else { f64::min };
            return Ok(Cp::constant(values.into_iter().reduce(pick).expect("a value")));
        }
        Ok(Cp {
            c: 0.0,
            terms: vec![(1.0, Atom::Extremum(max, items.to_vec()))],
        })
    }
}

/// Gives Pumpkin the expressions of the unknowns: each atom a variable, an auxiliary one with its constraint for
/// `|e|` and `e f`, bounded by interval arithmetic on the bounds of the unknowns.
struct Compiler<'s> {
    solver: &'s mut Solver,
    vars: Vec<DomainId>,
    bounds: Vec<(f64, f64)>,
    tag: ConstraintTag,
    /// The auxiliary variable of each atom met, with its bounds: an atom met twice is one variable.
    made: Vec<(Atom, DomainId, (f64, f64))>,
}

impl Compiler<'_> {
    fn bounds_of(&self, e: &Cp) -> (f64, f64) {
        let mut lo = e.c;
        let mut hi = e.c;
        for (a, t) in &e.terms {
            let (l, h) = self.atom_bounds(t);
            let (p, q) = (a * l, a * h);
            lo += p.min(q);
            hi += p.max(q);
        }
        (lo, hi)
    }

    fn atom_bounds(&self, t: &Atom) -> (f64, f64) {
        match t {
            Atom::Var(i) => self.bounds[*i],
            Atom::Abs(e) => {
                let (l, h) = self.bounds_of(e);
                if l >= 0.0 {
                    (l, h)
                } else if h <= 0.0 {
                    (-h, -l)
                } else {
                    (0.0, (-l).max(h))
                }
            }
            Atom::Times(a, b) => {
                let ((al, ah), (bl, bh)) = (self.bounds_of(a), self.bounds_of(b));
                let p = [al * bl, al * bh, ah * bl, ah * bh];
                (
                    p.iter().copied().fold(f64::INFINITY, f64::min),
                    p.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                )
            }
            Atom::Element(items, _) => items
                .iter()
                .map(|e| self.bounds_of(e))
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (l, h)| {
                    (lo.min(l), hi.max(h))
                }),
            Atom::Extremum(max, items) => {
                let b: Vec<(f64, f64)> = items.iter().map(|e| self.bounds_of(e)).collect();
                let (los, his) = (b.iter().map(|x| x.0), b.iter().map(|x| x.1));
                if *max {
                    (
                        los.fold(f64::NEG_INFINITY, f64::max),
                        his.fold(f64::NEG_INFINITY, f64::max),
                    )
                } else {
                    (los.fold(f64::INFINITY, f64::min), his.fold(f64::INFINITY, f64::min))
                }
            }
        }
    }

    fn new_var(&mut self, (lo, hi): (f64, f64), record: &str) -> Result<DomainId, MathError> {
        let range = |v: f64| {
            (v.abs() <= i32::MAX as f64).then_some(v as i32).ok_or_else(|| {
                MathError::at(
                    text!("an intermediate value beyond the 32-bit integers: ${value}", value = v),
                    record,
                )
            })
        };
        Ok(self.solver.new_bounded_integer(range(lo)?, range(hi)?))
    }

    /// The variable equal to `e`: the unknown itself for `x`, an auxiliary one otherwise.
    fn var_of(&mut self, e: &Cp, record: &str) -> Result<DomainId, MathError> {
        if e.c == 0.0
            && let Some((i, 1.0)) = e.single_var()
        {
            return Ok(self.vars[i]);
        }
        let y = self.new_var(self.bounds_of(e), record)?;
        let (mut terms, rhs) = self.terms(e, record)?;
        terms.push(y.scaled(-1));
        let _ = self
            .solver
            .add_constraint(constraints::equals(terms, rhs, self.tag))
            .post();
        Ok(y)
    }

    fn atom_var(&mut self, t: &Atom, record: &str) -> Result<DomainId, MathError> {
        if let Atom::Var(i) = t {
            return Ok(self.vars[*i]);
        }
        if let Some((_, v, _)) = self.made.iter().find(|(a, _, _)| a == t) {
            return Ok(*v);
        }
        let b = self.atom_bounds(t);
        let z = self.new_var(b, record)?;
        match t {
            Atom::Abs(e) => {
                let y = self.var_of(e, record)?;
                let _ = self.solver.add_constraint(constraints::absolute(y, z, self.tag)).post();
            }
            Atom::Times(a, c) => {
                let (ya, yc) = (self.var_of(a, record)?, self.var_of(c, record)?);
                let _ = self
                    .solver
                    .add_constraint(constraints::times(ya, yc, z, self.tag))
                    .post();
            }
            Atom::Element(items, index) => {
                let y = self.var_of(index, record)?;
                let array = items
                    .iter()
                    .map(|e| self.var_of(e, record))
                    .collect::<Result<Vec<DomainId>, MathError>>()?;
                // Pumpkin's index is 0-based, the text's 1-based (Language.md 8.4)
                let _ = self
                    .solver
                    .add_constraint(constraints::element(y.offset(-1), array, z, self.tag))
                    .post();
            }
            Atom::Extremum(max, items) => {
                let array = items
                    .iter()
                    .map(|e| self.var_of(e, record))
                    .collect::<Result<Vec<DomainId>, MathError>>()?;
                let c = if *max {
                    self.solver
                        .add_constraint(constraints::maximum(array, z, self.tag))
                        .post()
                } else {
                    self.solver
                        .add_constraint(constraints::minimum(array, z, self.tag))
                        .post()
                };
                let _ = c;
            }
            Atom::Var(_) => unreachable!("an unknown is its own variable"),
        }
        self.made.push((t.clone(), z, b));
        Ok(z)
    }

    /// `Σ a_k t_k + c` as Pumpkin terms and the constant moved to the right: `Σ a_k t_k ⋈ −c`.
    fn terms(&mut self, e: &Cp, record: &str) -> Result<(Vec<AffineView<DomainId>>, i32), MathError> {
        let mut out = Vec::with_capacity(e.terms.len());
        for (a, t) in &e.terms {
            let v = self.atom_var(t, record)?;
            out.push(v.scaled(integer(*a, "the coefficient", record)?));
        }
        Ok((out, integer(-e.c, "the constant term", record)?))
    }
}

impl Plan for PumpkinPlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.set_defaults(self.request.defaults.clone());
        view.bind_inputs(inputs)?;
        let problem = Problem::new(&view)?;
        if let Some(k) = problem.domains.iter().position(|d| *d == Domain::Continuous) {
            let u = problem
                .unknowns
                .iter()
                .rev()
                .find(|u| u.offset <= k)
                .expect("an unknown");
            return Err(MathError::at(
                text!(
                    "`${name}` is continuous: Pumpkin solves integer problems (ℤ, ℕ, 𝔹)",
                    name = u.name
                ),
                &u.record,
            ));
        }
        let n = problem.n;
        let x: Vec<Cp> = (0..n).map(Cp::var).collect();
        let mut ev = problem.eval_at(&x);
        let relations = problem.relations(&mut ev)?;

        // domains: the bounds, narrowed by the constraints on one variable
        let mut bounds: Vec<(f64, f64)> = problem.bounds.clone();
        for (i, d) in problem.domains.iter().enumerate() {
            if *d == Domain::Binary {
                bounds[i] = (bounds[i].0.max(0.0), bounds[i].1.min(1.0));
            }
        }
        for r in &relations {
            for g in &r.g.data {
                if let Some((i, a)) = g.single_var()
                    && matches!(r.rel, Rel::LessEqual | Rel::Less)
                {
                    let strict = if r.rel == Rel::Less { 1.0 } else { 0.0 };
                    // a x + c ≤ 0 (or < 0)
                    let limit = -g.c / a;
                    if a > 0.0 {
                        bounds[i].1 = bounds[i].1.min((limit - strict / a).floor());
                    } else {
                        bounds[i].0 = bounds[i].0.max((limit - strict / a).ceil());
                    }
                }
            }
        }
        let mut solver = Solver::default();
        let mut vars = Vec::with_capacity(n);
        for (i, (lo, hi)) in bounds.iter().enumerate() {
            if !lo.is_finite() || !hi.is_finite() {
                let u = problem
                    .unknowns
                    .iter()
                    .rev()
                    .find(|u| u.offset <= i)
                    .expect("an unknown");
                return Err(MathError::at(
                    text!(
                        "the domain of `${name}` is not bounded: give its bounds in the domain or with a constraint",
                        name = u.name
                    ),
                    &u.record,
                ));
            }
            vars.push(solver.new_bounded_integer(*lo as i32, *hi as i32));
        }
        let tag = solver.new_constraint_tag();
        let mut cc = Compiler {
            solver: &mut solver,
            vars: vars.clone(),
            bounds: bounds.clone(),
            tag,
            made: Vec::new(),
        };
        let mut infeasible_constant = None;
        for r in &relations {
            for g in &r.g.data {
                let (terms, rhs) = cc.terms(g, &r.record)?;
                if terms.is_empty() {
                    let holds = match r.rel {
                        Rel::LessEqual => 0 <= rhs,
                        Rel::Less => 0 < rhs,
                        Rel::Equal => rhs == 0,
                        Rel::NotEqual => rhs != 0,
                    };
                    if !holds {
                        infeasible_constant = Some(r.record.clone());
                    }
                    continue;
                }
                let posted = match r.rel {
                    Rel::LessEqual => cc
                        .solver
                        .add_constraint(constraints::less_than_or_equals(terms, rhs, tag))
                        .post(),
                    Rel::Less => cc.solver.add_constraint(constraints::less_than(terms, rhs, tag)).post(),
                    Rel::Equal => cc.solver.add_constraint(constraints::equals(terms, rhs, tag)).post(),
                    Rel::NotEqual => cc
                        .solver
                        .add_constraint(constraints::not_equals(terms, rhs, tag))
                        .post(),
                };
                if posted.is_err() {
                    infeasible_constant = Some(r.record.clone());
                }
            }
        }
        for g in problem.globals(&mut ev)? {
            let c = match g {
                Global::Cumulative(c) => c,
                Global::AllDifferent { vars: v, record } => {
                    let all: Vec<DomainId> = v.iter().map(|i| vars[*i]).collect();
                    if cc
                        .solver
                        .add_constraint(constraints::all_different(all, tag))
                        .post()
                        .is_err()
                    {
                        infeasible_constant = Some(record);
                    }
                    continue;
                }
                Global::Disjunctive {
                    starts,
                    durations,
                    record,
                } => {
                    let mut tasks = Vec::with_capacity(starts.len());
                    for (i, d) in starts.iter().zip(&durations) {
                        tasks.push(ArgDisjunctiveTask {
                            start_time: vars[*i],
                            processing_time: integer(*d, "the duration", &record)?,
                        });
                    }
                    if cc
                        .solver
                        .add_constraint(constraints::disjunctive_strict(tasks, tag))
                        .post()
                        .is_err()
                    {
                        infeasible_constant = Some(record);
                    }
                    continue;
                }
            };
            let ints = |v: &[f64], what: &str| -> Result<Vec<i32>, MathError> {
                v.iter().map(|x| integer(*x, what, &c.record)).collect()
            };
            let durations = ints(&c.durations, "the duration")?;
            let demands = ints(&c.demands, "the demand")?;
            let capacity = integer(c.capacity, "the capacity", &c.record)?;
            let starts: Vec<DomainId> = c.starts.iter().map(|i| vars[*i]).collect();
            if cc
                .solver
                .add_constraint(constraints::cumulative(starts, durations, demands, capacity, tag))
                .post()
                .is_err()
            {
                infeasible_constant = Some(c.record.clone());
            }
        }
        // the objective as a variable o = f(x), made before the brancher so that it branches on every variable
        let objective = problem.objective_at(&mut ev)?;
        let goal = match objective.as_constant() {
            Some(_) => None,
            None => {
                let (_, oid) = problem.objective.clone().expect("an objective");
                let o = cc.new_var(cc.bounds_of(&objective), &oid)?;
                let (mut with_o, rhs) = cc.terms(&objective, &oid)?;
                with_o.push(o.scaled(-1));
                let _ = cc.solver.add_constraint(constraints::equals(with_o, rhs, tag)).post();
                Some(o)
            }
        };
        if let Some(record) = infeasible_constant {
            let mut out = Outputs {
                status: Some("Unsatisfiable".into()),
                ..Default::default()
            };
            out.messages
                .push(format!("Pumpkin: unsatisfiable at the root ({record})"));
            return Ok(out);
        }
        budget.check()?;
        let mut termination = TimeBudget::starting_now(Duration::from_secs(budget.max_run_seconds));
        let mut brancher = solver.default_brancher();
        let read = |sol: &dyn Fn(DomainId) -> i32| vars.iter().map(|v| sol(*v) as f64).collect::<Vec<f64>>();
        let (status, values) = match goal {
            None => match solver.satisfy(&mut brancher, &mut termination) {
                SatisfactionResult::Satisfiable(s) => {
                    let sol = s.solution();
                    ("Satisfiable", Some(read(&|v| sol.get_integer_value(v))))
                }
                SatisfactionResult::Unsatisfiable(_, _) => ("Unsatisfiable", None),
                SatisfactionResult::Unknown(_, _) => ("Unknown", None),
            },
            Some(o) => {
                let direction = match problem.objective.as_ref().map(|(s, _)| *s) {
                    Some(Sense::Maximize) => OptimisationDirection::Maximise,
                    _ => OptimisationDirection::Minimise,
                };
                let callback = |_: &Solver, _: SolutionReference, _: &_| {};
                match solver.optimise(
                    &mut brancher,
                    &mut termination,
                    LinearSatUnsat::new(direction, o, callback),
                ) {
                    OptimisationResult::Optimal(sol) => ("Optimal", Some(read(&|v| sol.get_integer_value(v)))),
                    OptimisationResult::Satisfiable(sol) => ("Satisfiable", Some(read(&|v| sol.get_integer_value(v)))),
                    OptimisationResult::Unsatisfiable => ("Unsatisfiable", None),
                    OptimisationResult::Unknown => ("Unknown", None),
                }
            }
        };
        match values {
            Some(x) => {
                let mut out = problem.outputs(&x, status)?;
                out.messages.push(format!("Pumpkin: {status}"));
                Ok(out)
            }
            None => {
                let mut out = Outputs {
                    status: Some(status.into()),
                    ..Default::default()
                };
                out.messages.push(format!("Pumpkin: {status}, no solution"));
                Ok(out)
            }
        }
    }
}
