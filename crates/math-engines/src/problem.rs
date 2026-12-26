//! An optimization problem as the model's records state it (Language.md 8.5): the unknowns of `<Def>_DecisionVars`
//! with their bounds and domain, the objective `MmdpObjective`, the constraints `MmdpInequality`, `MmdpEquality`
//! and the bound transformations of `MmdpVarBounds`. Each engine reads the expressions through [`Eval`] with the
//! element type it needs.

use crate::eval::{Elem, Eval, Tens};
use crate::model::{ModelView, Operand, SymbolKind};
use crate::tensor::TensorData;
use crate::{MathError, Outputs, text};
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sense {
    Minimize,
    Maximize,
    /// `find` (Language.md 8.5): a point where the relations hold; nothing to minimize, the objective is 0.
    Find,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    Continuous,
    Integer,
    Binary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rel {
    /// `g ≤ 0`
    LessEqual,
    /// `g < 0`
    Less,
    /// `g = 0`
    Equal,
    /// `g ≠ 0`
    NotEqual,
}

#[derive(Debug, Clone)]
pub struct Unknown {
    pub name: String,
    pub record: String,
    pub entity: String,
    pub shape: Vec<usize>,
    /// Index of its first element among all the variables.
    pub offset: usize,
}

/// One relation `g(x) rel 0`, element-wise, from the transformation `record`.
#[derive(Debug, Clone)]
pub struct Relation<T> {
    pub g: Tens<T>,
    pub rel: Rel,
    pub record: String,
}

/// A global constraint of the model (Language.md 8.5), which only a CP engine takes.
#[derive(Debug, Clone)]
pub enum Global {
    Cumulative(Cumulative),
    /// `all_different(x)`: the variables of the unknown `x`.
    AllDifferent {
        vars: Vec<usize>,
        record: String,
    },
    /// `disjunctive(start; duration = d)`: the start times are unknowns, the durations data.
    Disjunctive {
        starts: Vec<usize>,
        durations: Vec<f64>,
        record: String,
    },
}

/// `cumulative(start; duration, demand, capacity)`: the start times are unknowns (variables `starts`), the rest data.
#[derive(Debug, Clone)]
pub struct Cumulative {
    pub starts: Vec<usize>,
    pub durations: Vec<f64>,
    pub demands: Vec<f64>,
    pub capacity: f64,
    pub record: String,
}

pub struct Problem<'v, 'a> {
    pub view: &'v ModelView<'a>,
    pub unknowns: Vec<Unknown>,
    /// Number of scalar variables.
    pub n: usize,
    pub bounds: Vec<(f64, f64)>,
    pub domains: Vec<Domain>,
    pub objective: Option<(Sense, String)>,
    /// Constraint transformations, bounds first.
    pub constraints: Vec<String>,
    /// Global constraints (`MmdpConstraint`): `cumulative`, which only a CP engine takes.
    pub globals: Vec<String>,
}

impl<'v, 'a> Problem<'v, 'a> {
    pub fn new(view: &'v ModelView<'a>) -> Result<Self, MathError> {
        let names = view.linked_symbols("MmdpDecisionVars");
        if names.is_empty() {
            return Err(MathError::at(
                "the model has no unknowns (max_/min_ without a subscript)",
                &view.def_id,
            ));
        }
        let var_bounds = view.var_bounds();
        let var_domains = view.linked_symbols("MmdpVariableDomain");
        let mut unknowns = Vec::new();
        let mut bounds = Vec::new();
        let mut domains = Vec::new();
        let mut n = 0;
        for (k, name) in names.iter().enumerate() {
            let sym = view
                .symbol(name)
                .filter(|s| s.kind == SymbolKind::Unknown)
                .ok_or_else(|| MathError::at(text!("unknown `${name}` without a declaration", name), &view.def_id))?;
            let shape = if sym.entity == "moqui.math.Parameter" {
                Vec::new()
            } else {
                view.shape(&sym.entity, &sym.record)?
            };
            let size: usize = shape.iter().product();
            let b = var_bounds.get(k).copied().unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
            let d = match var_domains.get(k).map(String::as_str) {
                Some("VdInteger") => Domain::Integer,
                Some("VdBinary") => Domain::Binary,
                _ => Domain::Continuous,
            };
            for _ in 0..size {
                bounds.push(b);
                domains.push(d);
            }
            unknowns.push(Unknown {
                name: name.clone(),
                record: sym.record.clone(),
                entity: sym.entity.clone(),
                shape,
                offset: n,
            });
            n += size;
        }
        let objective = match view.linked("MmdpObjective", "transformationId").into_iter().next() {
            Some(t) => {
                let ty = view
                    .transformation(&t)
                    .and_then(|a| a.get("transformationTypeEnumId"))
                    .cloned();
                let sense = match ty.as_deref() {
                    Some("TtMinimize") => Sense::Minimize,
                    Some("TtMaximize") => Sense::Maximize,
                    Some("TtFind") => Sense::Find,
                    other => {
                        return Err(MathError::coded(
                            "E013",
                            text!(
                                "objective Transformation ${id} of type ${operation}: the engine wants TtMinimize, TtMaximize or TtFind",
                                id = t,
                                operation = other.unwrap_or("none")
                            ),
                            &t,
                        ));
                    }
                };
                Some((sense, t))
            }
            None => None,
        };
        let mut constraints = view.linked("MmdpVarBounds", "transformationId");
        constraints.extend(view.linked("MmdpInequality", "transformationId"));
        constraints.extend(view.linked("MmdpEquality", "transformationId"));
        let globals = view.linked("MmdpConstraint", "transformationId");
        Ok(Self {
            view,
            unknowns,
            n,
            bounds,
            domains,
            objective,
            constraints,
            globals,
        })
    }

    /// An evaluator with the unknowns set to `x`.
    pub fn eval_at<T: Elem>(&self, x: &[T]) -> Eval<'v, 'a, T> {
        let mut ev = Eval::new(self.view);
        for u in &self.unknowns {
            let size: usize = u.shape.iter().product();
            ev.overrides.insert(
                u.record.clone(),
                Tens {
                    shape: u.shape.clone(),
                    data: x[u.offset..u.offset + size].to_vec(),
                },
            );
        }
        ev
    }

    /// The objective's expression (its `TotSingle`) at `x`, as a scalar.
    pub fn objective_at<T: Elem>(&self, ev: &mut Eval<'_, '_, T>) -> Result<T, MathError> {
        let (sense, t) = self
            .objective
            .as_ref()
            .ok_or_else(|| MathError::at("the model has no objective", &self.view.def_id))?;
        if *sense == Sense::Find {
            return Ok(T::constant(0.0));
        }
        let op = self
            .view
            .operands(t)
            .iter()
            .find(|o| o.role == "TotSingle")
            .cloned()
            .ok_or_else(|| MathError::at("objective without an expression", t))?;
        let v = ev.operand(&op)?;
        if v.data.len() != 1 {
            return Err(MathError::coded(
                "E014",
                text!(
                    "Transformation ${id}: the objective is not a scalar, shape ${shape}",
                    id = t,
                    shape = format!("{:?}", v.shape)
                ),
                t,
            ));
        }
        Ok(v.data[0].clone())
    }

    /// The constraints as `g rel 0`: `a ≤ b` is `a − b ≤ 0`, `a ≥ b` is `b − a ≤ 0`, a chain is its two relations.
    pub fn relations<T: Elem>(&self, ev: &mut Eval<'_, '_, T>) -> Result<Vec<Relation<T>>, MathError> {
        let mut out = Vec::new();
        for c in &self.constraints {
            self.relation(ev, c, &mut out)?;
        }
        Ok(out)
    }

    /// The variables of the unknown that operand `role` of `id` names, `None` when it names no unknown.
    fn unknown_vars(&self, id: &str, role: &str) -> Option<Vec<usize>> {
        let op = self.view.operands(id).iter().find(|o| o.role == role)?.clone();
        let u = match &op.operand {
            Operand::Tensor(t) | Operand::Vector(t) | Operand::Parameter(t) => {
                self.unknowns.iter().find(|u| &u.record == t)
            }
            _ => None,
        }?;
        let size: usize = u.shape.iter().product();
        Some((u.offset..u.offset + size).collect())
    }

    /// The global constraints, read and checked. `cumulative`: one start time per task, as many durations and
    /// demands, all of them known non-negative numbers; `disjunctive` the same without demands and capacity;
    /// `all_different` an unknown.
    pub fn globals<T: Elem>(&self, ev: &mut Eval<'_, '_, T>) -> Result<Vec<Global>, MathError> {
        let mut out = Vec::new();
        for id in &self.globals {
            let ty = self
                .view
                .transformation(id)
                .and_then(|a| a.get("transformationTypeEnumId"))
                .cloned()
                .unwrap_or_default();
            match ty.as_str() {
                "TtCumulative" => {}
                "TtAllDifferent" => {
                    let vars = self.unknown_vars(id, "TotSingle").ok_or_else(|| {
                        MathError::at("all_different: the argument must be an unknown of the model", id)
                    })?;
                    out.push(Global::AllDifferent {
                        vars,
                        record: id.clone(),
                    });
                    continue;
                }
                "TtDisjunctive" => {
                    let starts = self
                        .unknown_vars(id, "TotSingle")
                        .ok_or_else(|| MathError::at("disjunctive: the starts must be an unknown of the model", id))?;
                    let op = self
                        .view
                        .operands(id)
                        .iter()
                        .find(|o| o.role == "TotDuration")
                        .cloned()
                        .ok_or_else(|| {
                            MathError::at(
                                text!("disjunctive: the role ${role} is missing", role = "TotDuration"),
                                id,
                            )
                        })?;
                    let durations = ev
                        .operand(&op)?
                        .data
                        .iter()
                        .map(|x| {
                            x.as_constant().filter(|v| v.is_finite() && *v >= 0.0).ok_or_else(|| {
                                MathError::at(text!("disjunctive: ${role} must be data ≥ 0", role = "TotDuration"), id)
                            })
                        })
                        .collect::<Result<Vec<f64>, _>>()?;
                    if durations.len() != starts.len() {
                        return Err(MathError::at(
                            text!(
                                "disjunctive: ${starts} starts and ${durations} durations: there must be one of each per task",
                                starts = starts.len(),
                                durations = durations.len()
                            ),
                            id,
                        ));
                    }
                    out.push(Global::Disjunctive {
                        starts,
                        durations,
                        record: id.clone(),
                    });
                    continue;
                }
                _ => {
                    return Err(MathError::coded(
                        "E013",
                        text!(
                            "global constraint of type ${operation} not supported (Transformation ${id})",
                            operation = ty,
                            id
                        ),
                        id,
                    ));
                }
            }
            let ops = self.view.operands(id).to_vec();
            let role = |r: &str| {
                ops.iter()
                    .find(|o| o.role == r)
                    .cloned()
                    .ok_or_else(|| MathError::at(text!("cumulative: the role ${role} is missing", role = r), id))
            };
            let start = role("TotSingle")?;
            let starts_of = match &start.operand {
                Operand::Tensor(t) | Operand::Vector(t) | Operand::Parameter(t) => {
                    self.unknowns.iter().find(|u| &u.record == t)
                }
                _ => None,
            };
            let Some(u) = starts_of else {
                return Err(MathError::at(
                    "cumulative: the starts must be an unknown of the model",
                    id,
                ));
            };
            let size: usize = u.shape.iter().product();
            let starts: Vec<usize> = (u.offset..u.offset + size).collect();
            let mut data = |r: &str| -> Result<Vec<f64>, MathError> {
                let t = ev.operand(&role(r)?)?;
                t.data
                    .iter()
                    .map(|x| {
                        x.as_constant()
                            .filter(|v| v.is_finite() && *v >= 0.0)
                            .ok_or_else(|| MathError::at(text!("cumulative: ${role} must be data ≥ 0", role = r), id))
                    })
                    .collect()
            };
            let durations = data("TotDuration")?;
            let demands = data("TotDemand")?;
            let capacity = data("TotCapacity")?;
            let [capacity] = capacity[..] else {
                return Err(MathError::at("cumulative: the capacity is one number", id));
            };
            if durations.len() != starts.len() || demands.len() != starts.len() {
                return Err(MathError::at(
                    text!(
                        "cumulative: ${starts} starts, ${durations} durations and ${demands} demands: there must be one of each per task",
                        starts = starts.len(),
                        durations = durations.len(),
                        demands = demands.len()
                    ),
                    id,
                ));
            }
            out.push(Global::Cumulative(Cumulative {
                starts,
                durations,
                demands,
                capacity,
                record: id.clone(),
            }));
        }
        Ok(out)
    }

    /// Constraint `id` as relations `g rel 0`, added to `out` (a chain gives two).
    pub fn relation<T: Elem>(
        &self,
        ev: &mut Eval<'_, '_, T>,
        id: &str,
        out: &mut Vec<Relation<T>>,
    ) -> Result<(), MathError> {
        let ty = self
            .view
            .transformation(id)
            .and_then(|a| a.get("transformationTypeEnumId"))
            .cloned()
            .unwrap_or_default();
        if !crate::check::RELATIONS.contains(&ty.as_str()) {
            return Err(MathError::coded(
                "E013",
                text!(
                    "constraint of type ${operation} not supported (Transformation ${id}): a relation is needed",
                    operation = ty,
                    id
                ),
                id,
            ));
        }
        let ops = self.view.operands(id).to_vec();
        let side = |pred: &dyn Fn(&str) -> bool| ops.iter().find(|o| pred(&o.role)).cloned();
        let (Some(l), Some(r)) = (
            side(&|r: &str| r.contains("Left")),
            side(&|r: &str| r.contains("Right")),
        ) else {
            return Err(MathError::coded(
                "E010",
                text!(
                    "Transformation ${id} (${operation}): two sides are needed",
                    id,
                    operation = ty
                ),
                id,
            ));
        };
        if ty == "TtAnd" {
            for o in [l, r] {
                let Operand::Transformation(t) = &o.operand else {
                    return Err(MathError::coded(
                        "E013",
                        text!("Transformation ${id} (TtAnd): an operand is not a relation", id),
                        id,
                    ));
                };
                self.relation(ev, t, out)?;
            }
            return Ok(());
        }
        let (a, b) = (ev.operand(&l)?, ev.operand(&r)?);
        let diff = |x: &Tens<T>, y: &Tens<T>| -> Result<Tens<T>, MathError> {
            let unfit = || {
                MathError::coded(
                    "E014",
                    text!(
                        "Transformation ${id} (${operation}): shapes ${left} and ${right} cannot be compared",
                        id,
                        operation = ty,
                        left = format!("{:?}", x.shape),
                        right = format!("{:?}", y.shape)
                    ),
                    id,
                )
            };
            let shape = crate::tensor::broadcast_shape(&x.shape, &y.shape).map_err(|_| unfit())?;
            let n: usize = shape.iter().product();
            // sides of one rank come from index notation, aligned by their indices with axes of length 1 for the
            // missing ones (Language.md 8.4); otherwise one side is a number or both have every element
            let aligned = x.shape.len() == y.shape.len();
            let whole = |t: &Tens<T>| t.data.len() == 1 || t.data.len() == n;
            if !aligned && !(whole(x) && whole(y)) {
                return Err(unfit());
            }
            crate::eval::broadcast(x, y, |a, b| a.sub(b)).map_err(|m| MathError::at(m, id))
        };
        let (g, rel) = match ty.as_str() {
            "TtLessEqual" => (diff(&a, &b)?, Rel::LessEqual),
            "TtLessThan" => (diff(&a, &b)?, Rel::Less),
            "TtGreaterEqual" => (diff(&b, &a)?, Rel::LessEqual),
            "TtGreaterThan" => (diff(&b, &a)?, Rel::Less),
            "TtEquality" => (diff(&a, &b)?, Rel::Equal),
            "TtNotEqual" => (diff(&a, &b)?, Rel::NotEqual),
            other => {
                return Err(MathError::coded(
                    "E013",
                    text!(
                        "constraint of type ${operation} not supported (Transformation ${id})",
                        operation = other,
                        id
                    ),
                    id,
                ));
            }
        };
        out.push(Relation {
            g,
            rel,
            record: id.to_string(),
        });
        Ok(())
    }

    /// The starting point: `starting from`, else 0 clamped into the bounds. A symbol in the place of the number gives
    /// its value (Language.md 8.14).
    pub fn start(&self) -> Result<Vec<f64>, MathError> {
        // an unknown that `starting from` does not name starts from 0, the others from their own value
        let given = self.view.linked_numbers("MmdpInitialCondition");
        let named = self.start_symbols();
        let mut x = Vec::with_capacity(self.n);
        let mut ev: Eval<'_, '_, f64> = Eval::new(self.view);
        for (k, u) in self.unknowns.iter().enumerate() {
            let size: usize = u.shape.iter().product();
            let values = match named.get(&k) {
                Some(name) => {
                    let t = crate::evaluate_symbol(self.view, &mut ev, name)?;
                    if t.shape != u.shape {
                        return Err(MathError::coded(
                            "E014",
                            text!(
                                "`${unknown}` of shape ${shape} cannot start from `${name}`, of shape ${other}",
                                unknown = u.name.clone(),
                                shape = format!("{:?}", u.shape),
                                name,
                                other = format!("{:?}", t.shape)
                            ),
                            &u.record,
                        ));
                    }
                    t.data
                }
                None => vec![given.get(&k).copied().unwrap_or(0.0); size],
            };
            for (i, v) in values.into_iter().enumerate() {
                let (lo, hi) = self.bounds[u.offset + i];
                x.push(v.clamp(lo, hi));
            }
        }
        Ok(x)
    }

    /// The symbols that unknowns start from, by the position of the unknown.
    fn start_symbols(&self) -> BTreeMap<usize, String> {
        let mut named = self.view.linked_names("MmdpInitialCondition");
        // an unknown without a start has its own name there
        named.retain(|k, name| self.unknowns.get(*k).is_some_and(|u| u.name != *name));
        named
    }

    /// The names of the unknowns that `starting from` gives a start to.
    pub fn started(&self) -> Vec<String> {
        let named = self.start_symbols();
        let given = self.view.linked_numbers("MmdpInitialCondition");
        let has = |k: &usize| named.contains_key(k) || given.contains_key(k);
        self.unknowns
            .iter()
            .enumerate()
            .filter(|(k, _)| has(k))
            .map(|(_, u)| u.name.clone())
            .collect()
    }

    /// The outputs of a solution: each unknown with its shape, and `objective`.
    pub fn outputs(&self, x: &[f64], status: &str) -> Result<Outputs, MathError> {
        let mut out = Outputs {
            status: Some(status.to_string()),
            ..Default::default()
        };
        for u in &self.unknowns {
            let size: usize = u.shape.iter().product();
            out.tensors.insert(
                u.name.clone(),
                TensorData {
                    shape: u.shape.clone(),
                    data: x[u.offset..u.offset + size].to_vec(),
                    imaginary: None,
                },
            );
        }
        // `find` has no objective to give (Language.md 8.5)
        if self.objective.as_ref().is_some_and(|(s, _)| *s != Sense::Find) {
            let mut ev = self.eval_at::<f64>(x);
            let f = self.objective_at(&mut ev)?;
            out.tensors.insert(
                "objective".into(),
                TensorData {
                    shape: Vec::new(),
                    data: vec![f],
                    imaginary: None,
                },
            );
        }
        Ok(out)
    }

    /// [`Self::outputs`] with the computed symbols of `requested`, at the solution.
    pub fn outputs_with(&self, x: &[f64], status: &str, requested: &[String]) -> Result<Outputs, MathError> {
        let mut out = self.outputs(x, status)?;
        let overrides = self.eval_at::<f64>(x).overrides;
        computed_outputs(self.view, requested, overrides, &mut out)?;
        Ok(out)
    }

    /// A required default of the seed (ADR 0007).
    pub fn default(&self, def: &str) -> Result<f64, MathError> {
        self.view
            .default_of(def)
            .ok_or_else(|| MathError::new(text!("the seed gives no default for ${parameter}", parameter = def)))
    }
}

/// Values by symbol of the computed symbols a caller asked for besides the unknowns.
pub fn computed_outputs(
    view: &ModelView<'_>,
    requested: &[String],
    x_overrides: HashMap<String, Tens<f64>>,
    out: &mut Outputs,
) -> Result<(), MathError> {
    let mut ev: Eval<'_, '_, f64> = Eval::new(view);
    ev.overrides = x_overrides;
    for name in requested {
        if out.tensors.contains_key(name) {
            continue;
        }
        let v = crate::evaluate_symbol(view, &mut ev, name)?;
        out.tensors.insert(name.clone(), v);
    }
    Ok(())
}
