//! `MmsmDiffsol` (T5.8, D7): initial value problems with diffsol, without DiffSL. The system comes from the model's
//! equations (`TpEquation`): the left side is a time derivative `ẋ` (`TtTimeDerivative` of a symbol), the right side
//! a DAG read with [`Eval`]. A derivative of order k is brought to first order: the states are `x, ẋ, …, x⁽ᵏ⁻¹⁾`,
//! in the order of the equations (Language.md, `starting from`). The right side is evaluated in `f64`; the
//! Jacobian-vector product `J v` is exact, one pass with [`Dual`] numbers along `v`. `MmsmOdeBdf` is diffsol's BDF
//! with a dense LU (stiff systems), `MmsmOdeSdirk` its SDIRK with the tableau of the choice `OdeScheme` (TR-BDF2 or
//! ESDIRK 3(4)), `MmsmOdeRungeKutta` its Tsitouras 5(4).

use crate::eval::{Dual, Elem, Eval, HyperDual, Tens};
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
            "TtTensorConcat",
            "TtFunctionValue",
            "TtDerivative",
            "TtTensorReLu",
            "TtTensorGelu",
            "TtTensorSilu",
            "TtTensorSelu",
            "TtTensorMish",
            "TtTensorHardSigmoid",
            "TtTensorPRelu",
            "TtTensorSwiGlu",
            "TtTensorLogSumExp",
            "TtTensorArgSort",
            "TtTensorStack",
            "TtTensorRoll",
            "TtTensorOneHot",
            "TtLossNll",
            "TtLossHuber",
            "TtTensorFull",
            "TtTensorArange",
            "TtTensorMeshgrid",
            "TtTensorToDtype",
            "TtTensorSigmoid",
            "TtGradient",
            "TtJacobian",
            "TtHessian",
            "TtJvp",
            "TtVjp",
            "TtTensorTan",
            "TtTensorSinh",
            "TtTensorCosh",
            "TtTensorAcos",
            "TtTensorAsin",
            "TtTensorAtan",
            "TtTensorAcosh",
            "TtTensorAsinh",
            "TtTensorAtanh",
            "TtTensorErf",
            "TtTensorExpm1",
            "TtTensorLog1p",
            "TtTensorLog2",
            "TtTensorLog10",
            "TtTensorCeil",
            "TtTensorFloor",
            "TtTensorTrunc",
            "TtTensorRound",
            "TtTensorSign",
            "TtTensorReciprocal",
            "TtTensorRsqrt",
            "TtTensorClamp",
            "TtTensorHardTanh",
            "TtTensorElu",
            "TtTensorLeakyReLu",
            "TtTensorAtan2",
            "TtTensorFmod",
            "TtTensorRemainder",
            "TtTensorMaximum",
            "TtTensorMinimum",
            "TtTensorEq",
            "TtTensorNe",
            "TtTensorLt",
            "TtTensorLe",
            "TtTensorGt",
            "TtTensorGe",
            "TtTensorLogicalAnd",
            "TtTensorLogicalOr",
            "TtTensorLogicalNot",
            "TtTensorLogicalXor",
            "TtTensorBitwiseAnd",
            "TtTensorBitwiseOr",
            "TtTensorBitwiseXor",
            "TtTensorBitwiseNot",
            "TtTensorWhere",
            "TtTensorIsNan",
            "TtTensorIsInf",
            "TtTensorIndicator",
            // phase 3, 2-bis c: reductions and sorting (Language.md 8.4)
            "TtTensorSum",
            "TtTensorMax",
            "TtTensorMin",
            "TtTensorMean",
            "TtWeightedMean",
            "TtWeightedVar",
            "TtTensorQuantile",
            "TtTensorMoment",
            "TtCovariance",
            "TtCorrelation",
            "TtHistogram",
            "TtTensorWindows",
            #[cfg(feature = "signal")]
            "TtConvolution",
            #[cfg(feature = "signal")]
            "TtAutocorrelation",
            #[cfg(feature = "probability")]
            "TtProbabilityDensity",
            #[cfg(feature = "probability")]
            "TtCumulativeProbability",
            #[cfg(feature = "probability")]
            "TtInverseProbability",
            #[cfg(feature = "probability")]
            "TtRandom",
            #[cfg(feature = "probability")]
            "TtGumbelSoftmax",
            "TtTensorProd",
            "TtTensorVar",
            "TtTensorArgMax",
            "TtTensorArgMin",
            "TtTensorAny",
            "TtTensorCumSum",
            "TtTensorSqueeze",
            "TtTensorUnsqueeze",
            "TtTensorPermute",
            "TtTensorExpand",
            "TtTensorRepeat",
            "TtTensorFlip",
            "TtTensorPad",
            "TtTensorReflectionPad",
            "TtTensorReplicationPad",
            "TtTensorCircularPad",
            "TtTensorGather",
            "TtTensorIndexSelect",
            "TtTensorScatter",
            "TtTensorScatterAdd",
            "TtTensorScatterReduce",
            "TtTensorIndexAdd",
            "TtTensorIndexCopy",
            "TtTensorIndexFill",
            "TtTensorIndexPut",
            "TtTensorSelectScatter",
            "TtTensorSliceScatter",
            "TtTensorDiagonalScatter",
            "TtTensorNonzero",
            "TtConv1d",
            "TtConv2d",
            "TtConv3d",
            "TtConvTranspose1d",
            "TtConvTranspose2d",
            "TtConvTranspose3d",
            "TtLstm",
            "TtGru",
            "TtGatedDeltaNet",
            "TtMaxPool1d",
            "TtMaxPool2d",
            "TtMaxPool3d",
            "TtAvgPool1d",
            "TtAvgPool2d",
            "TtAvgPool3d",
            "TtAdaptiveAvgPool1d",
            "TtAdaptiveAvgPool2d",
            "TtAdaptiveAvgPool3d",
            "TtAdaptiveMaxPool1d",
            "TtAdaptiveMaxPool2d",
            "TtAdaptiveMaxPool3d",
            "TtBatchNorm",
            "TtGroupNorm",
            "TtInstanceNorm",
            "TtUpsample",
            "TtGridSample",
            "TtUnfold",
            "TtFold",
            "TtEmbeddingBag",
            "TtCdist",
            "TtPdist",
            "TtSampledValue",
            "TtSampledIntegral",
            "TtSampledDerivative",
            "TtSampledSmooth",
            "TtTensorSort",
            "TtTensorTopK",
            "TtTensorLogSoftmax",
            "TtLossMse",
            "TtLossL1",
            "TtLossBceWithLogits",
            "TtLossCrossEntropy",
            "TtIntegral",
            "TtRangeSum",
            "TtRangeProd",
            "TtMatrixDeterminant",
            "TtMatrixTrace",
            "TtMatrixIdentity",
            "TtVectorCross",
            "TtFactorial",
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
    /// The events `stop when a = b` (`MmdpEvent`): the two sides and the record.
    pub events: Vec<(crate::model::OperandRef, crate::model::OperandRef, String)>,
    /// The integrals `J ≔ ∫_a^b e dt` (`TtIntegral`): each a quadrature state `q̇ = e` after the others.
    pub integrals: Vec<Integral>,
}

/// `J ≔ ∫_a^b e dt`: the symbol, the integrand, the limits and the record.
pub struct Integral {
    pub name: String,
    integrand: crate::model::OperandRef,
    lower: crate::model::OperandRef,
    upper: crate::model::OperandRef,
    pub id: String,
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
        // the events `stop when a = b` (Language.md 8.5): a root of a − b
        let mut events = Vec::new();
        for id in view.linked("MmdpEvent", "transformationId") {
            let ty = view
                .transformation(&id)
                .and_then(|a| a.get("transformationTypeEnumId"))
                .cloned()
                .unwrap_or_default();
            let ops = view.operands(&id);
            let side = |r: &str| ops.iter().find(|o| o.role.starts_with(r)).cloned();
            match (ty.as_str(), side("TotLeft"), side("TotRight")) {
                ("TtEquality", Some(a), Some(b)) => events.push((a, b, id.clone())),
                _ => {
                    return Err(MathError::at(
                        text!(
                            "an event is `stop when a = b`: ${operation} is not an equality",
                            operation = ty
                        ),
                        &id,
                    ));
                }
            }
        }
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
        let (time, t0, t1) = view.time_interval()?;
        // the integrals `J ≔ ∫_a^b e dt` over `t` (Language.md 8.6)
        let mut integrals = Vec::new();
        for id in view.linked_transformations() {
            let Some(attrs) = view.transformation(&id) else {
                continue;
            };
            if attrs.get("transformationTypeEnumId").map(String::as_str) != Some("TtIntegral") {
                continue;
            }
            let ops = view.operands(&id);
            let role = |r: &str| ops.iter().find(|o| o.role == r).cloned();
            let (Some(integrand), Some(variable), Some(lower), Some(upper)) = (
                role("TotSingle"),
                role("TotVariable"),
                role("TotLowerLimit"),
                role("TotUpperLimit"),
            ) else {
                return Err(MathError::at(
                    "an integral has an integrand, a variable and two limits",
                    &id,
                ));
            };
            // over another variable it is a value as any other, computed where an equation reads it (Language.md 8.12)
            if !matches!(&variable.operand, Operand::Parameter(r) if *r == time) {
                continue;
            }
            integrals.push(Integral {
                name: attrs.get("symbol").cloned().unwrap_or_else(|| id.clone()),
                integrand,
                lower,
                upper,
                id: id.clone(),
            });
        }
        // inside an equation the states are known at one time only: their integral over `t` is a state of its own
        let sides = derivative.iter().filter_map(|d| match d {
            Derivative::Rhs(o, _) => Some(o),
            _ => None,
        });
        let sides = sides
            .chain(events.iter().flat_map(|(a, b, _)| [a, b]))
            .chain(integrals.iter().flat_map(|q| [&q.integrand, &q.lower, &q.upper]));
        let roots: Vec<String> = sides
            .filter_map(|o| match &o.operand {
                Operand::Transformation(id) => Some(id.clone()),
                _ => None,
            })
            .collect();
        for id in view.topological(&roots)? {
            let over_t = view
                .transformation(&id)
                .is_some_and(|a| a.get("transformationTypeEnumId").map(String::as_str) == Some("TtIntegral"))
                && view
                    .operands(&id)
                    .iter()
                    .any(|o| o.role == "TotVariable" && matches!(&o.operand, Operand::Parameter(r) if *r == time));
            if over_t && states.iter().any(|s| view.reads(&id).contains(&s.record)) {
                return Err(MathError::coded(
                    "E013",
                    text!(
                        "Transformation ${id} (TtIntegral): an integral of the states over `t` read by an equation; write it as a state of its own, `q̇ = …`",
                        id
                    ),
                    &id,
                ));
            }
        }
        Ok(Self {
            states,
            derivative,
            derivative_nodes,
            time: (time, t0, t1),
            differential,
            events,
            integrals,
        })
    }

    /// `a − b` of each event at `(t, y)`; with no event one value that is never 0, as diffsol wants a root function.
    fn roots(&self, ev: &mut Eval<'_, '_, f64>, t: f64, y: &[f64]) -> Result<Vec<f64>, MathError> {
        if self.events.is_empty() {
            return Ok(vec![1.0]);
        }
        self.set_point(ev, t, y, &[]);
        let mut out = Vec::with_capacity(self.events.len());
        for (a, b, id) in &self.events {
            let (a, b) = (ev.operand(a)?, ev.operand(b)?);
            match (a.data.as_slice(), b.data.as_slice()) {
                ([a], [b]) => out.push(a - b),
                _ => return Err(MathError::at("an event compares two scalars", id)),
            }
        }
        Ok(out)
    }

    /// The values of `t`, the states and the derivatives they stand for, as the overrides of a walk.
    fn set_point<T: Elem>(&self, ev: &mut Eval<'_, '_, T>, t: f64, y: &[T], extra: &[(String, T)]) {
        ev.clear();
        ev.overrides.clear();
        for (record, v) in extra {
            ev.overrides.insert(record.clone(), Tens::scalar(v.clone()));
        }
        ev.overrides.insert(self.time.0.clone(), Tens::scalar(T::constant(t)));
        for (s, v) in self.states.iter().zip(y) {
            if s.order == 0 {
                ev.overrides.insert(s.record.clone(), Tens::scalar(v.clone()));
            }
        }
        for (node, i) in &self.derivative_nodes {
            ev.overrides.insert(node.clone(), Tens::scalar(y[*i].clone()));
        }
    }

    /// The integrands at `(t, y)`: the derivatives of the quadrature states.
    fn integrands<T: Elem>(
        &self,
        ev: &mut Eval<'_, '_, T>,
        t: f64,
        y: &[T],
        extra: &[(String, T)],
    ) -> Result<Vec<T>, MathError> {
        self.set_point(ev, t, y, extra);
        let mut out = Vec::with_capacity(self.integrals.len());
        for q in &self.integrals {
            let v = ev.operand(&q.integrand)?;
            if v.data.len() != 1 {
                return Err(MathError::at(
                    text!(
                        "an integrand of shape ${shape}: diffsol integrates a scalar",
                        shape = format!("{:?}", v.shape)
                    ),
                    &q.id,
                ));
            }
            out.push(v.data[0].clone());
        }
        Ok(out)
    }

    /// `dy/dt` at `(t, y)`; `extra` gives values in place of records (a parameter carrying a sensitivity direction).
    fn rhs<T: Elem>(
        &self,
        ev: &mut Eval<'_, '_, T>,
        t: f64,
        y: &[T],
        extra: &[(String, T)],
    ) -> Result<Vec<T>, MathError> {
        self.set_point(ev, t, y, extra);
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

/// The solution at the sample times, and where an event stopped it.
struct Sampled {
    ts: Vec<f64>,
    ys: Vec<Vec<f64>>,
    /// The time and the index of the event that stopped the integration.
    stop: Option<(f64, usize)>,
}

/// Steps `solver` to the end of the interval and samples the solution at `ts`; an event (a root) stops it, the
/// samples then being those up to its time, and the time itself.
fn sample<'a, Eqn, S>(
    mut solver: S,
    ts: &[f64],
    budget: &RunBudget,
    error: &RefCell<Option<MathError>>,
) -> Result<Sampled, MathError>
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
        // a root: the samples up to it, then its own time (the state is past it, interpolated back)
        let until = match reason {
            OdeSolverStopReason::RootFound(t, _) => t,
            _ => now,
        };
        while out.len() < ts.len() && ts[out.len()] <= until {
            let t = ts[out.len()];
            let y = if t == now {
                solver.state().y.clone_as_vec()
            } else {
                solver.interpolate(t).map_err(fail)?.clone_as_vec()
            };
            out.push(y);
        }
        if let OdeSolverStopReason::RootFound(t, i) = reason {
            let mut times = ts[..out.len()].to_vec();
            if times.last() != Some(&t) {
                out.push(solver.interpolate(t).map_err(fail)?.clone_as_vec());
                times.push(t);
            }
            return Ok(Sampled {
                ts: times,
                ys: out,
                stop: Some((t, i)),
            });
        }
        if matches!(reason, OdeSolverStopReason::TstopReached) || out.len() == ts.len() {
            break;
        }
    }
    while out.len() < ts.len() {
        out.push(solver.state().y.clone_as_vec());
    }
    Ok(Sampled {
        ts: ts.to_vec(),
        ys: out,
        stop: None,
    })
}

impl Plan for DiffsolPlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.engine_as_method("MmsmDiffsol", "MmsmOdeBdf");
        view.set_request(&self.request);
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

        // forward sensitivities asked as outputs `∂y/∂k` (Language.md 8.6): for each parameter k a block
        // s = ∂y/∂k after the states, ṡ = J s + ∂f/∂k, s(0) = 0
        let mut params: Vec<(String, f64)> = Vec::new();
        let mut wanted: Vec<(String, usize, usize)> = Vec::new();
        for o in &self.request.outputs {
            let Some((y, k)) = o.strip_prefix('∂').and_then(|r| r.split_once("/∂")) else {
                continue;
            };
            let si = system.states.iter().position(|s| s.name() == y).ok_or_else(|| {
                MathError::at(
                    text!(
                        "`${output}`: `${name}` is not a state of the model",
                        output = o.clone(),
                        name = y.to_string()
                    ),
                    &view.model_id,
                )
            })?;
            let not_a_parameter = || {
                MathError::at(
                    text!(
                        "`${output}`: `${name}` is not a scalar symbol with a value of the model",
                        output = o.clone(),
                        name = k.to_string()
                    ),
                    &view.model_id,
                )
            };
            let sym = view.symbol(k).ok_or_else(not_a_parameter)?;
            if system.states.iter().any(|s| s.record == sym.record) {
                return Err(not_a_parameter());
            }
            let value = Eval::<f64>::new(&view)
                .operand(&crate::model::OperandRef {
                    index: 0,
                    role: "TotSingle".into(),
                    operand: Operand::Parameter(sym.record.clone()),
                })
                .ok()
                .and_then(|v| (v.data.len() == 1).then(|| v.data[0]))
                .ok_or_else(not_a_parameter)?;
            let j = match params.iter().position(|p| p.0 == sym.record) {
                Some(j) => j,
                None => {
                    params.push((sym.record.clone(), value));
                    params.len() - 1
                }
            };
            wanted.push((o.clone(), si, j));
        }
        let m = params.len();
        let big = n * (1 + m);
        // the integrals: a quadrature state each after the sensitivities, their limits on the samples
        let nq = system.integrals.len();
        let total = big + nq;
        let mut limits = Vec::with_capacity(nq);
        for q in &system.integrals {
            let mut ev = Eval::<f64>::new(&view);
            let mut limit = |o: &crate::model::OperandRef| -> Result<f64, MathError> {
                let v = ev.operand(o)?;
                match v.data.as_slice() {
                    [x] => Ok(*x),
                    _ => Err(MathError::at("a limit of an integral is a scalar", &q.id)),
                }
            };
            let (a, b) = (limit(&q.lower)?, limit(&q.upper)?);
            if !(t0 <= a && a <= b && b <= t1) {
                return Err(MathError::at(
                    text!(
                        "the limits of `${name}` are ${from} and ${to}: they must lie in order in the interval of `t`, [${start}, ${end}]",
                        name = q.name.clone(),
                        from = a,
                        to = b,
                        start = t0,
                        end = t1
                    ),
                    &q.id,
                ));
            }
            limits.push((a, b));
        }
        let mut grid = ts.clone();
        for (a, b) in &limits {
            grid.push(*a);
            grid.push(*b);
        }
        grid.sort_by(f64::total_cmp);
        grid.dedup();
        // the parameters as duals: 1 along the sensitivity of block j
        let along = |j: Option<usize>| -> Vec<(String, Dual)> {
            params
                .iter()
                .enumerate()
                .map(|(q, (r, v))| {
                    (
                        r.clone(),
                        Dual {
                            v: *v,
                            d: if Some(q) == j { 1.0 } else { 0.0 },
                        },
                    )
                })
                .collect()
        };

        // the closures report an evaluation error here: diffsol's callbacks cannot fail
        let error: RefCell<Option<MathError>> = RefCell::new(None);
        let ev_f: RefCell<Eval<'_, '_, f64>> = RefCell::new(Eval::new(&view));
        let ev_d: RefCell<Eval<'_, '_, Dual>> = RefCell::new(Eval::new(&view));
        let ev_h: RefCell<Eval<'_, '_, HyperDual>> = RefCell::new(Eval::new(&view));
        let report = |e: MathError, y: &mut [f64]| {
            error.borrow_mut().get_or_insert(e);
            y.fill(f64::NAN);
        };
        let rhs = |x: &[f64], _p: &[f64], t: f64, y: &mut [f64]| {
            // the quadrature states: q̇ = e
            if nq > 0 {
                match system.integrands(&mut ev_f.borrow_mut(), t, &x[..n], &[]) {
                    Ok(v) => y[big..].copy_from_slice(&v),
                    Err(e) => return report(e, y),
                }
            }
            if m == 0 {
                match system.rhs(&mut ev_f.borrow_mut(), t, &x[..n], &[]) {
                    Ok(v) => y[..n].copy_from_slice(&v),
                    Err(e) => report(e, y),
                }
                return;
            }
            // one pass with duals per block: the value f and J s_j + ∂f/∂k_j
            for j in 0..m {
                let xd: Vec<Dual> = (0..n)
                    .map(|i| Dual {
                        v: x[i],
                        d: x[n * (1 + j) + i],
                    })
                    .collect();
                match system.rhs(&mut ev_d.borrow_mut(), t, &xd, &along(Some(j))) {
                    Ok(f) => {
                        for i in 0..n {
                            if j == 0 {
                                y[i] = f[i].v;
                            }
                            y[n * (1 + j) + i] = f[i].d;
                        }
                    }
                    Err(e) => return report(e, y),
                }
            }
        };
        let jac = |x: &[f64], _p: &[f64], t: f64, v: &[f64], y: &mut [f64]| {
            // J v on the states
            let xd: Vec<Dual> = (0..n).map(|i| Dual { v: x[i], d: v[i] }).collect();
            match system.rhs(&mut ev_d.borrow_mut(), t, &xd, &along(None)) {
                Ok(f) => {
                    for i in 0..n {
                        y[i] = f[i].d;
                    }
                }
                Err(e) => return report(e, y),
            }
            // the quadrature rows: ∂e/∂y · v (e does not depend on the quadrature states)
            if nq > 0 {
                match system.integrands(&mut ev_d.borrow_mut(), t, &xd, &along(None)) {
                    Ok(f) => {
                        for (q, fq) in f.iter().enumerate() {
                            y[big + q] = fq.d;
                        }
                    }
                    Err(e) => return report(e, y),
                }
            }
            // each block: ∂(J s_j + ∂f/∂k_j)/∂y · v (hyper-duals: a along s_j and k_j, b along v) + J w_j
            for j in 0..m {
                let xh: Vec<HyperDual> = (0..n)
                    .map(|i| HyperDual {
                        v: x[i],
                        a: x[n * (1 + j) + i],
                        b: v[i],
                        ab: 0.0,
                    })
                    .collect();
                let kh: Vec<(String, HyperDual)> = params
                    .iter()
                    .enumerate()
                    .map(|(q, (r, val))| {
                        (
                            r.clone(),
                            HyperDual {
                                v: *val,
                                a: if q == j { 1.0 } else { 0.0 },
                                b: 0.0,
                                ab: 0.0,
                            },
                        )
                    })
                    .collect();
                let second = match system.rhs(&mut ev_h.borrow_mut(), t, &xh, &kh) {
                    Ok(f) => f,
                    Err(e) => return report(e, y),
                };
                let xw: Vec<Dual> = (0..n)
                    .map(|i| Dual {
                        v: x[i],
                        d: v[n * (1 + j) + i],
                    })
                    .collect();
                let jw = match system.rhs(&mut ev_d.borrow_mut(), t, &xw, &along(None)) {
                    Ok(f) => f,
                    Err(e) => return report(e, y),
                };
                for i in 0..n {
                    y[n * (1 + j) + i] = second[i].ab + jw[i].d;
                }
            }
        };
        let init = |_p: &[f64], _t: f64, y: &mut [f64]| {
            y.fill(0.0);
            y[..n].copy_from_slice(&y0);
        };
        // the events: a root function always, one that is never 0 when the model has none
        let ev_r: RefCell<Eval<'_, '_, f64>> = RefCell::new(Eval::new(&view));
        let nroots = system.events.len().max(1);
        let root = |x: &[f64], _p: &[f64], t: f64, y: &mut [f64]| match system.roots(&mut ev_r.borrow_mut(), t, &x[..n])
        {
            Ok(v) => y.copy_from_slice(&v),
            Err(e) => {
                error.borrow_mut().get_or_insert(e);
                y.fill(1.0);
            }
        };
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
                            &grid,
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
                                &grid,
                                budget,
                                &error,
                            )?,
                            "SDIRK ESDIRK 3(4), dense LU, exact J·v (dual numbers)",
                        )
                    } else {
                        (
                            sample(
                                problem.tr_bdf2::<NalgebraLU<f64>>().map_err(fail)?,
                                &grid,
                                budget,
                                &error,
                            )?,
                            "SDIRK TR-BDF2, dense LU, exact J·v (dual numbers)",
                        )
                    }
                } else {
                    (
                        sample(problem.tsit45().map_err(fail)?, &grid, budget, &error)?,
                        "Tsitouras 5(4)",
                    )
                }
            }};
        }
        let differential = system.differential;
        let (sampled, note) = if differential == n {
            integrate!(
                OdeBuilder::<NalgebraMat<f64>>::new()
                    .t0(t0)
                    .rtol(rtol)
                    .atol([atol])
                    .rhs_implicit(rhs, jac)
                    .root(root, nroots)
                    .init(init, total)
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
                    *yi = if i >= big || i % n < differential { v[i] } else { 0.0 } + beta * *yi;
                }
            };
            integrate!(
                OdeBuilder::<NalgebraMat<f64>>::new()
                    .t0(t0)
                    .rtol(rtol)
                    .atol([atol])
                    .rhs_implicit(rhs, jac)
                    .root(root, nroots)
                    .mass(mass)
                    .init(init, total)
                    .build()
                    .map_err(fail)?
            )
        };
        let Sampled { ts: at, ys: all, stop } = sampled;
        // the integrals from the quadrature states at their limits; an event before `b` ends them at the stop
        let reached = *at.last().expect("samples");
        let q_at = |q: usize, t: f64| -> f64 {
            let i = at.iter().position(|s| *s == t.min(reached)).unwrap_or(at.len() - 1);
            all[i][big + q]
        };
        let integrals: Vec<f64> = limits
            .iter()
            .enumerate()
            .map(|(q, (a, b))| if *a >= reached { 0.0 } else { q_at(q, *b) - q_at(q, *a) })
            .collect();
        // the samples of the grid of `OdeSampleCount` and the stop, not the limits added to the grid
        let last = at.len() - 1;
        let keep: Vec<bool> = at
            .iter()
            .enumerate()
            .map(|(i, t)| (stop.is_some() && i == last) || ts.contains(t))
            .collect();
        let (ts, ys): (Vec<f64>, Vec<Vec<f64>>) = at
            .into_iter()
            .zip(all)
            .zip(keep)
            .filter(|(_, k)| *k)
            .map(|(p, _)| p)
            .unzip();
        let k = ts.len();
        let mut out = Outputs {
            status: Some(if stop.is_some() { "Stopped" } else { "Solved" }.into()),
            ..Default::default()
        };
        out.tensors.insert(
            "t".into(),
            TensorData {
                shape: vec![k],
                data: ts,
                imaginary: None,
            },
        );
        for (i, s) in system.states.iter().enumerate() {
            out.tensors.insert(
                s.name(),
                TensorData {
                    shape: vec![k],
                    data: ys.iter().map(|y| y[i]).collect(),
                    imaginary: None,
                },
            );
        }
        out.messages.push(format!(
            "diffsol: {note}, rtol {rtol:e}, atol {atol:e}, {count} samples on [{t0}, {t1}]"
        ));
        out.messages.extend(view.draws_note());
        // the algebraic variables start where their equations hold: a guess that is not there is said (Language.md 8.6)
        if let Some(first) = ys.first() {
            for (i, s) in system.states.iter().enumerate().skip(differential) {
                let (guess, start) = (y0[i], first[i]);
                if (guess - start).abs() > atol + rtol * guess.abs().max(start.abs()) {
                    out.messages.push(format!(
                        "diffsol: the algebraic variable `{}` started from {start}, not from its guess {guess}, where the algebraic equations do not hold",
                        s.name()
                    ));
                }
            }
        }
        for (name, si, j) in &wanted {
            out.tensors.insert(
                name.clone(),
                TensorData {
                    shape: vec![k],
                    data: ys.iter().map(|y| y[n * (1 + j) + si]).collect(),
                    imaginary: None,
                },
            );
        }
        for (q, value) in system.integrals.iter().zip(integrals) {
            out.tensors.insert(
                q.name.clone(),
                TensorData {
                    shape: Vec::new(),
                    data: vec![value],
                    imaginary: None,
                },
            );
        }
        if let Some((t, i)) = stop {
            let event = system.events.get(i).map(|e| e.2.clone()).unwrap_or_default();
            out.messages
                .push(format!("diffsol: stopped at t = {t} by the event {event}"));
        }
        Ok(out)
    }
}

/// The outputs of an ODE model when the caller names none: `t` and the states.
pub fn ode_outputs(view: &ModelView<'_>) -> Vec<String> {
    match OdeSystem::new(view) {
        Ok(s) => std::iter::once("t".to_string())
            .chain(s.states.iter().map(State::name))
            .chain(s.integrals.iter().map(|q| q.name.clone()))
            .collect(),
        Err(_) => Vec::new(),
    }
}
