//! `MmsmDiffsol` (T5.8, D7): initial value problems with diffsol, without DiffSL. The system comes from the model's
//! equations (`TpEquation`): the left side is a time derivative `ẋ` (`TtTimeDerivative` of a symbol), the right side
//! a DAG read with [`Eval`]. A derivative of order k is brought to first order: the states are `x, ẋ, …, x⁽ᵏ⁻¹⁾`,
//! in the order of the equations (Language.md, `starting from`). The right side is evaluated in `f64`; the
//! Jacobian-vector product `J v` is exact, one pass with [`Dual`] numbers along `v`. `MmsmOdeBdf` is diffsol's BDF
//! with a dense LU (stiff systems), `MmsmOdeSdirk` its SDIRK with the tableau of the choice `OdeScheme` (TR-BDF2 or
//! ESDIRK 3(4)), `MmsmOdeRungeKutta` its Tsitouras 5(4).

use crate::eval::{Dual, Elem, Eval, Tens};
use crate::model::{ModelView, Operand};
use crate::tensor::TensorData;
use crate::{Inputs, MathError, MathProvider, Outputs, Plan, PlanRequest, RunBudget, text};
use diffsol::{NalgebraLU, NalgebraMat, OdeBuilder, OdeSolverMethod, OdeSolverStopReason, Vector};
use math_ir::MathIr;
use std::cell::RefCell;

pub struct DiffsolProvider;

impl MathProvider for DiffsolProvider {
    fn engine(&self) -> &'static str {
        "MmsmDiffsol"
    }

    fn version(&self) -> &'static str {
        "diffsol 0.20"
    }

    fn capabilities(&self) -> &[&'static str] {
        &[
            "TtEquality",
            "TtTimeDerivative",
            "TtTensorAdd",
            "TtTensorSub",
            "TtTensorMul",
            "TtTensorDiv",
            "TtTensorNeg",
            "TtTensorPow",
            "TtTensorSqrt",
            "TtTensorExp",
            "TtTensorLog",
            "TtTensorCos",
            "TtTensorSin",
            "TtTensorTanh",
            "TtTensorAbs",
        ]
    }

    fn compile(&self, ir: &MathIr, plan: &PlanRequest) -> Result<Box<dyn Plan>, MathError> {
        let mut view = ModelView::new(ir, plan.model_id.as_deref())?;
        view.engine_as_method("MmsmDiffsol", "MmsmOdeBdf");
        match view.method.as_deref() {
            Some("MmsmOdeBdf" | "MmsmOdeRungeKutta" | "MmsmOdeSdirk") => {}
            other => {
                return Err(MathError::at(
                    text!(
                        "diffsol has no solver for the method ${method}",
                        method = format!("{other:?}")
                    ),
                    &view.model_id,
                ));
            }
        }
        crate::require_capabilities(&view, self)?;
        OdeSystem::new(&view)?;
        Ok(Box::new(DiffsolPlan {
            ir: ir.clone(),
            request: plan.clone(),
        }))
    }
}

struct DiffsolPlan {
    ir: MathIr,
    request: PlanRequest,
}

/// One state: symbol `name` derived `order` times.
#[derive(Debug, Clone)]
pub struct State {
    pub symbol: String,
    pub record: String,
    pub order: usize,
}

impl State {
    /// `x`, `ẋ`, `ẍ`, then `x⁽ᵏ⁾` with combining dots.
    pub fn name(&self) -> String {
        match self.order {
            0 => self.symbol.clone(),
            1 => format!("{}\u{307}", self.symbol),
            2 => format!("{}\u{308}", self.symbol),
            k => format!("{}^({k})", self.symbol),
        }
    }
}

/// The first-order system of a model's equations.
pub struct OdeSystem {
    pub states: Vec<State>,
    /// For each state, what its derivative is: the next state, or the right side of an equation.
    derivative: Vec<Derivative>,
    /// `TtTimeDerivative` transformations and the state they stand for on a right side.
    derivative_nodes: Vec<(String, usize)>,
    /// The record of `t` and its interval.
    pub time: (String, f64, f64),
    /// The states that are differential, the first ones; the others are algebraic.
    pub differential: usize,
}

enum Derivative {
    State(usize),
    Rhs(crate::model::OperandRef, String),
    /// The residual `left − right` of an algebraic equation: 0 on a solution.
    Residual(crate::model::OperandRef, crate::model::OperandRef, String),
}

/// `(symbol record, order)` of a chain of `TtTimeDerivative` ending in a parameter.
fn derivative_chain(view: &ModelView<'_>, id: &str) -> Option<(String, usize)> {
    let ty = view.transformation(id)?.get("transformationTypeEnumId")?;
    if ty != "TtTimeDerivative" {
        return None;
    }
    let op = view.operands(id).first()?;
    match &op.operand {
        Operand::Parameter(p) => Some((p.clone(), 1)),
        Operand::Transformation(t) => derivative_chain(view, t).map(|(p, k)| (p, k + 1)),
        _ => None,
    }
}

/// Is the model a system of ODEs: does it link equations with a time derivative on the left?
pub fn is_ode(view: &ModelView<'_>) -> bool {
    OdeSystem::equations(view).iter().any(|(_, l, _, _)| l.is_some())
}

impl OdeSystem {
    /// `(equation, (state record, order) of the left side, right side, left side)` for each linked `TpEquation`.
    #[allow(clippy::type_complexity)]
    fn equations(
        view: &ModelView<'_>,
    ) -> Vec<(
        String,
        Option<(String, usize)>,
        Option<crate::model::OperandRef>,
        Option<crate::model::OperandRef>,
    )> {
        view.linked_transformations()
            .into_iter()
            .filter(|t| {
                view.transformation(t)
                    .and_then(|a| a.get("purposeEnumId"))
                    .map(String::as_str)
                    == Some("TpEquation")
            })
            .map(|t| {
                let ops = view.operands(&t);
                let left = ops.iter().find(|o| o.role == "TotLeft").and_then(|o| match &o.operand {
                    Operand::Transformation(d) => derivative_chain(view, d),
                    _ => None,
                });
                let right = ops.iter().find(|o| o.role == "TotRight").cloned();
                let left_operand = ops.iter().find(|o| o.role == "TotLeft").cloned();
                (t, left, right, left_operand)
            })
            .collect()
    }

    pub fn new(view: &ModelView<'_>) -> Result<Self, MathError> {
        let mut states: Vec<State> = Vec::new();
        let mut rhs: Vec<(String, usize, crate::model::OperandRef, String)> = Vec::new();
        let mut residuals = Vec::new();
        for (t, left, right, left_operand) in Self::equations(view) {
            let right = right.ok_or_else(|| MathError::at("an equation without a right side", &t))?;
            let Some((record, order)) = left else {
                // `0 = g(…)`: an algebraic equation, its residual left − right (Language.md 8.6)
                let left = left_operand.ok_or_else(|| MathError::at("an equation without a left side", &t))?;
                residuals.push(Derivative::Residual(left, right, t));
                continue;
            };
            let symbol = view
                .symbol_of_record(&record)
                .map(|s| s.name.clone())
                .ok_or_else(|| MathError::at(text!("${id} is not a symbol of the model", id = record), &t))?;
            for k in 0..order {
                if !states.iter().any(|s| s.record == record && s.order == k) {
                    states.push(State {
                        symbol: symbol.clone(),
                        record: record.clone(),
                        order: k,
                    });
                }
            }
            if rhs.iter().any(|(r, o, _, _)| *r == record && *o == order) {
                return Err(MathError::at(
                    text!("two equations give the derivative of `${name}`", name = symbol),
                    &t,
                ));
            }
            rhs.push((record, order, right, t));
        }
        if states.is_empty() {
            return Err(MathError::at("the model has no differential equations", &view.model_id));
        }
        let mut derivative = Vec::with_capacity(states.len());
        for s in &states {
            let next = states
                .iter()
                .position(|n| n.record == s.record && n.order == s.order + 1);
            match (
                next,
                rhs.iter().find(|(r, o, _, _)| *r == s.record && *o == s.order + 1),
            ) {
                (Some(n), _) => derivative.push(Derivative::State(n)),
                (None, Some((_, _, op, t))) => derivative.push(Derivative::Rhs(op.clone(), t.clone())),
                (None, None) => {
                    return Err(MathError::at(
                        text!("no equation gives the derivative of `${name}`", name = s.name()),
                        &view.model_id,
                    ));
                }
            }
        }
        let differential = states.len();
        // the algebraic variables, after the states, in the order of `starting from`
        for name in view.linked_symbols("MmdpAlgebraicVars") {
            let sym = view.symbol(&name).ok_or_else(|| {
                MathError::at(
                    text!("`${name}` is not a symbol of the model", name = name.clone()),
                    &view.model_id,
                )
            })?;
            states.push(State {
                symbol: name.clone(),
                record: sym.record.clone(),
                order: 0,
            });
        }
        let algebraic = states.len() - differential;
        if residuals.len() != algebraic {
            return Err(MathError::at(
                text!(
                    "${equations} algebraic equations for ${variables} algebraic variables: give each name of `starting from` that no `ẋ = …` differentiates one equation `0 = …`",
                    equations = residuals.len(),
                    variables = algebraic
                ),
                &view.model_id,
            ));
        }
        derivative.extend(residuals);
        let mut derivative_nodes = Vec::new();
        if let Some(ts) = view.ir.entities.get("moqui.math.Transformation") {
            for id in ts.keys() {
                if let Some((record, order)) = derivative_chain(view, id)
                    && let Some(i) = states.iter().position(|s| s.record == record && s.order == order)
                {
                    derivative_nodes.push((id.clone(), i));
                }
            }
        }
        let t = view.symbol("t").ok_or_else(|| {
            MathError::at(
                "the independent variable is missing: declare `let t ∈ [t₀, t₁]`",
                &view.def_id,
            )
        })?;
        let def = view
            .parameter_def(&t.record)
            .and_then(|d| view.record("moqui.math.ParameterDef", d));
        let bound = |f: &str| def.and_then(|a| a.get(f)).and_then(|v| v.parse::<f64>().ok());
        let (Some(t0), Some(t1)) = (bound("minValue"), bound("maxValue")) else {
            return Err(MathError::at(
                "the interval of `t` is not closed: declare `let t ∈ [t₀, t₁]`",
                &t.record,
            ));
        };
        if t1 <= t0 {
            return Err(MathError::at(
                text!("the interval of `t` is empty: [${from}, ${to}]", from = t0, to = t1),
                &t.record,
            ));
        }
        Ok(Self {
            states,
            derivative,
            derivative_nodes,
            time: (t.record.clone(), t0, t1),
            differential,
        })
    }

    /// `dy/dt` at `(t, y)`, in the element type of the caller.
    fn rhs<T: Elem>(&self, ev: &mut Eval<'_, '_, T>, t: f64, y: &[T]) -> Result<Vec<T>, MathError> {
        ev.clear();
        ev.overrides.clear();
        ev.overrides.insert(self.time.0.clone(), Tens::scalar(T::constant(t)));
        for (s, v) in self.states.iter().zip(y) {
            if s.order == 0 {
                ev.overrides.insert(s.record.clone(), Tens::scalar(v.clone()));
            }
        }
        for (node, i) in &self.derivative_nodes {
            ev.overrides.insert(node.clone(), Tens::scalar(y[*i].clone()));
        }
        let mut dy = Vec::with_capacity(y.len());
        for d in &self.derivative {
            match d {
                Derivative::State(n) => dy.push(y[*n].clone()),
                Derivative::Rhs(op, eq) => {
                    let v = ev.operand(op)?;
                    if v.data.len() != 1 {
                        return Err(MathError::at(
                            text!(
                                "a right side of shape ${shape}: diffsol integrates scalar states",
                                shape = format!("{:?}", v.shape)
                            ),
                            eq,
                        ));
                    }
                    dy.push(v.data[0].clone());
                }
                Derivative::Residual(left, right, eq) => {
                    let (a, b) = (ev.operand(left)?, ev.operand(right)?);
                    if a.data.len() != 1 || b.data.len() != 1 {
                        return Err(MathError::at(
                            text!(
                                "a right side of shape ${shape}: diffsol integrates scalar states",
                                shape = format!("{:?}", b.shape)
                            ),
                            eq,
                        ));
                    }
                    dy.push(a.data[0].sub(&b.data[0]).map_err(|m| MathError::at(m, eq))?);
                }
            }
        }
        Ok(dy)
    }
}

/// Steps `solver` to the end of the interval and samples the solution at `ts`.
fn sample<'a, Eqn, S>(
    mut solver: S,
    ts: &[f64],
    budget: &RunBudget,
    error: &RefCell<Option<MathError>>,
) -> Result<Vec<Vec<f64>>, MathError>
where
    Eqn: diffsol::OdeEquations<T = f64> + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    let fail = |e: diffsol::error::DiffsolError| {
        error
            .borrow_mut()
            .take()
            .unwrap_or_else(|| MathError::new(format!("diffsol: {e}")))
    };
    let t1 = *ts.last().expect("samples");
    solver.set_stop_time(t1).map_err(fail)?;
    let mut out = Vec::with_capacity(ts.len());
    loop {
        budget.check()?;
        let reason = solver.step().map_err(fail)?;
        if let Some(e) = error.borrow_mut().take() {
            return Err(e);
        }
        let now = solver.state().t;
        while out.len() < ts.len() && ts[out.len()] <= now {
            let t = ts[out.len()];
            let y = if t == now {
                solver.state().y.clone_as_vec()
            } else {
                solver.interpolate(t).map_err(fail)?.clone_as_vec()
            };
            out.push(y);
        }
        if matches!(reason, OdeSolverStopReason::TstopReached) || out.len() == ts.len() {
            break;
        }
    }
    while out.len() < ts.len() {
        out.push(solver.state().y.clone_as_vec());
    }
    Ok(out)
}

impl Plan for DiffsolPlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.engine_as_method("MmsmDiffsol", "MmsmOdeBdf");
        view.set_defaults(self.request.defaults.clone());
        view.set_choices(self.request.choices.clone());
        view.bind_inputs(inputs)?;
        let system = OdeSystem::new(&view)?;
        let n = system.states.len();
        let y0 = view.linked_vector("MmdpInitialCondition").ok_or_else(|| {
            MathError::at(
                "the initial state is missing: `starting from` with a value for each state",
                &view.model_id,
            )
        })?;
        if y0.len() != n {
            let names: Vec<String> = system.states.iter().map(State::name).collect();
            return Err(MathError::at(
                text!(
                    "the initial state has ${given} values, the states are ${count}: ${states}",
                    given = y0.len(),
                    count = n,
                    states = names.join(", ")
                ),
                &view.model_id,
            ));
        }
        let default = |d: &str| {
            view.default_of(d)
                .ok_or_else(|| MathError::new(text!("the seed gives no default for ${parameter}", parameter = d)))
        };
        let (rtol, atol, count) = (
            default("OdeRelTol")?,
            default("OdeAbsTol")?,
            default("OdeSampleCount")? as usize,
        );
        if count < 2 {
            return Err(MathError::new("OdeSampleCount must be at least 2"));
        }
        let (_, t0, t1) = system.time.clone();
        let ts: Vec<f64> = (0..count)
            .map(|i| t0 + (t1 - t0) * i as f64 / (count - 1) as f64)
            .collect();

        // the closures report an evaluation error here: diffsol's callbacks cannot fail
        let error: RefCell<Option<MathError>> = RefCell::new(None);
        let ev_f: RefCell<Eval<'_, '_, f64>> = RefCell::new(Eval::new(&view));
        let ev_d: RefCell<Eval<'_, '_, Dual>> = RefCell::new(Eval::new(&view));
        let rhs = |x: &[f64], _p: &[f64], t: f64, y: &mut [f64]| match system.rhs(&mut ev_f.borrow_mut(), t, x) {
            Ok(v) => y.copy_from_slice(&v),
            Err(e) => {
                error.borrow_mut().get_or_insert(e);
                y.fill(f64::NAN);
            }
        };
        let jac = |x: &[f64], _p: &[f64], t: f64, v: &[f64], y: &mut [f64]| {
            let xd: Vec<Dual> = x.iter().zip(v).map(|(x, v)| Dual { v: *x, d: *v }).collect();
            match system.rhs(&mut ev_d.borrow_mut(), t, &xd) {
                Ok(f) => {
                    for (yi, fi) in y.iter_mut().zip(f) {
                        *yi = fi.d;
                    }
                }
                Err(e) => {
                    error.borrow_mut().get_or_insert(e);
                    y.fill(f64::NAN);
                }
            }
        };
        let init = |_p: &[f64], _t: f64, y: &mut [f64]| y.copy_from_slice(&y0);
        let method = view.method.clone().unwrap_or_default();
        let fail = |e: diffsol::error::DiffsolError| MathError::new(format!("diffsol: {e}"));
        let max_steps = default("OdeMaxSteps")?.max(1.0) as usize;
        let scheme = view.choice_of("OdeScheme");
        // the methods on a built problem, with or without a mass matrix: the two are of different types
        macro_rules! integrate {
            ($problem:expr) => {{
                let mut problem = $problem;
                problem.ode_options.max_number_timesteps = max_steps;
                if method == "MmsmOdeBdf" {
                    (
                        sample(
                            problem.bdf::<NalgebraLU<f64>>().map_err(fail)?,
                            &ts,
                            budget,
                            &error,
                        )?,
                        "BDF, dense LU, exact J·v (dual numbers)",
                    )
                } else if method == "MmsmOdeSdirk" {
                    // the tableau of the choice `OdeScheme` (Language.md 8.6)
                    if scheme.as_deref() == Some("OssEsdirk34") {
                        (
                            sample(
                                problem.esdirk34::<NalgebraLU<f64>>().map_err(fail)?,
                                &ts,
                                budget,
                                &error,
                            )?,
                            "SDIRK ESDIRK 3(4), dense LU, exact J·v (dual numbers)",
                        )
                    } else {
                        (
                            sample(
                                problem.tr_bdf2::<NalgebraLU<f64>>().map_err(fail)?,
                                &ts,
                                budget,
                                &error,
                            )?,
                            "SDIRK TR-BDF2, dense LU, exact J·v (dual numbers)",
                        )
                    }
                } else {
                    (
                        sample(problem.tsit45().map_err(fail)?, &ts, budget, &error)?,
                        "Tsitouras 5(4)",
                    )
                }
            }};
        }
        let differential = system.differential;
        let (ys, note) = if differential == n {
            integrate!(
                OdeBuilder::<NalgebraMat<f64>>::new()
                    .t0(t0)
                    .rtol(rtol)
                    .atol([atol])
                    .rhs_implicit(rhs, jac)
                    .init(init, n)
                    .build()
                    .map_err(fail)?
            )
        } else {
            // M ẏ = f(y, t), M = diag(1, …, 1, 0, …, 0): one 0 per algebraic variable (Language.md 8.6)
            if method == "MmsmOdeRungeKutta" {
                return Err(MathError::at(
                    text!(
                        "the model has algebraic equations: an explicit method cannot integrate them, use OdeBdf or OdeSdirk"
                    ),
                    &view.model_id,
                ));
            }
            let mass = |v: &[f64], _p: &[f64], _t: f64, beta: f64, y: &mut [f64]| {
                for (i, yi) in y.iter_mut().enumerate() {
                    *yi = if i < differential { v[i] } else { 0.0 } + beta * *yi;
                }
            };
            integrate!(
                OdeBuilder::<NalgebraMat<f64>>::new()
                    .t0(t0)
                    .rtol(rtol)
                    .atol([atol])
                    .rhs_implicit(rhs, jac)
                    .mass(mass)
                    .init(init, n)
                    .build()
                    .map_err(fail)?
            )
        };
        let mut out = Outputs {
            status: Some("Solved".into()),
            ..Default::default()
        };
        out.tensors.insert(
            "t".into(),
            TensorData {
                shape: vec![count],
                data: ts,
            },
        );
        for (i, s) in system.states.iter().enumerate() {
            out.tensors.insert(
                s.name(),
                TensorData {
                    shape: vec![count],
                    data: ys.iter().map(|y| y[i]).collect(),
                },
            );
        }
        out.messages.push(format!(
            "diffsol: {note}, rtol {rtol:e}, atol {atol:e}, {count} samples on [{t0}, {t1}]"
        ));
        Ok(out)
    }
}

/// The outputs of an ODE model when the caller names none: `t` and the states.
pub fn ode_outputs(view: &ModelView<'_>) -> Vec<String> {
    match OdeSystem::new(view) {
        Ok(s) => std::iter::once("t".to_string())
            .chain(s.states.iter().map(State::name))
            .collect(),
        Err(_) => Vec::new(),
    }
}
