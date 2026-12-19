//! Charts as Vega-Lite v5 specifications (docs/Usage.md, Charts): what a symbol is drawn as, the points of a function's
//! curve, and the specification.

use crate::model::{ModelView, Symbol, SymbolKind};
use crate::tensor::TensorData;
use crate::{Inputs, MathError, Outputs, Plan, PlanRequest, RunBudget, eval};
use math_ir::MathIr;
use math_text::text;
use serde_json::{Value, json};

pub const SCHEMA: &str = "https://vega.github.io/schema/vega-lite/v5.json";
/// The prefix of a chart among the outputs of a run.
pub const PREFIX: &str = "chart:";
/// The points of a curve over the interval of its variable.
const CURVE_POINTS: usize = 201;
const MAX_POINTS: usize = 10_000;

#[derive(Debug, Clone, PartialEq)]
pub enum Drawn {
    /// A function at `points` of its variable, the parameter `record`.
    Curve { record: String, points: Vec<f64> },
    /// A state over the samples of the independent variable.
    State,
    /// A vector, with the names of its elements when they have one.
    Elements { names: Option<Vec<String>> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Axis {
    pub name: String,
    /// The `Uom` the symbol is declared with.
    pub uom_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Chart {
    pub symbol: String,
    /// The record of the symbol, for the place of an error.
    pub record: String,
    pub title: String,
    pub x: Axis,
    pub y: Axis,
    pub drawn: Drawn,
}

/// The rendering defaults, as texts by `parameterDefId` (`VizChartWidth`, …): one that is missing is left to the viewer.
pub type Style<'a> = &'a dyn Fn(&str) -> Option<String>;

impl Chart {
    /// What the symbol of `chart:<name>` is drawn as, on a view with the inputs of the run.
    pub fn of(view: &ModelView<'_>, name: &str) -> Result<Self, MathError> {
        let sym = view.symbol(name).ok_or_else(|| {
            MathError::at(
                text!(
                    "output `${output}` not declared in ${definition}",
                    output = name,
                    definition = &view.def_id
                ),
                &view.def_id,
            )
        })?;
        let title = view
            .record("moqui.math.MathModelDef", &view.def_id)
            .and_then(|d| d.get("modelName"))
            .unwrap_or(&view.def_id)
            .clone();
        let (x, drawn) = if let Some(rule) = view.function_rule(name) {
            curve(view, sym, &rule)?
        } else if is_state(view, name) {
            (axis(view, "t"), Drawn::State)
        } else {
            elements(view, sym)?
        };
        Ok(Self {
            symbol: name.to_string(),
            record: sym.record.clone(),
            title,
            x,
            y: axis(view, name),
            drawn,
        })
    }

    /// The outputs that the run's engine computes for this chart; a curve has none.
    pub fn needs(&self) -> Vec<String> {
        match self.drawn {
            Drawn::Curve { .. } => Vec::new(),
            Drawn::State => vec!["t".to_string(), self.symbol.clone()],
            Drawn::Elements { .. } => vec![self.symbol.clone()],
        }
    }

    /// The abscissas and the values drawn, from what the run computed.
    pub fn points(&self, out: &Outputs) -> Result<Vec<(f64, f64)>, MathError> {
        let get = |name: &str| {
            out.tensors.get(name).ok_or_else(|| {
                MathError::at(
                    text!("chart of `${symbol}`: no values for it", symbol = name),
                    &self.record,
                )
            })
        };
        let y = get(&self.symbol)?;
        if y.imaginary.is_some() {
            return Err(MathError::at(
                text!(
                    "chart of `${symbol}`: its values are complex, and a chart draws real numbers: `real(z)`, `imag(z)`, `|z|` or `arg(z)`",
                    symbol = &self.symbol
                ),
                &self.record,
            ));
        }
        if y.shape.len() != 1 {
            return Err(self.not_a_vector(&y.shape));
        }
        let x: Vec<f64> = match &self.drawn {
            Drawn::Curve { points, .. } => points.clone(),
            Drawn::State => get("t")?.data.clone(),
            Drawn::Elements { .. } => (1..=y.data.len()).map(|i| i as f64).collect(),
        };
        if y.data.len() > MAX_POINTS {
            return Err(too_many(&self.symbol, y.data.len(), &self.record));
        }
        if x.len() != y.data.len() {
            return Err(MathError::at(
                text!(
                    "chart of `${symbol}`: ${values} values for ${points} points",
                    symbol = &self.symbol,
                    values = y.data.len(),
                    points = x.len()
                ),
                &self.record,
            ));
        }
        Ok(x.into_iter().zip(y.data.iter().copied()).collect())
    }

    fn not_a_vector(&self, shape: &[usize]) -> MathError {
        no_chart(&self.symbol, &format!("{shape:?}"), &self.record)
    }

    /// The Vega-Lite v5 specification of the points; `unit` gives the abbreviation of a `Uom`.
    pub fn specification(
        &self,
        points: &[(f64, f64)],
        unit: &dyn Fn(&str) -> Option<String>,
        style: Style<'_>,
    ) -> Value {
        let number = |id: &str| style(id).and_then(|v| v.trim().parse::<f64>().ok()).map(|v| json!(v));
        let whole = |id: &str| style(id).and_then(|v| v.trim().parse::<i64>().ok());
        let names = match &self.drawn {
            Drawn::Elements { names: Some(n) } if n.len() == points.len() => Some(n),
            _ => None,
        };
        let elements = matches!(self.drawn, Drawn::Elements { .. });
        let values: Vec<Value> = points
            .iter()
            .enumerate()
            .map(|(i, (x, y))| {
                let x = match names {
                    Some(n) => json!(n[i]),
                    None if elements => json!(i + 1),
                    None => json!(x),
                };
                // JSON has no infinity: `json!` of one that is not finite is null, a gap of the line
                json!({ "x": x, "y": y })
            })
            .collect();
        let title = |a: &Axis| match a.uom_id.as_deref().and_then(unit) {
            Some(u) => format!("{} ({u})", a.name),
            None => a.name.clone(),
        };
        let x_type = match (names, elements) {
            (Some(_), _) => "nominal",
            (None, true) => "ordinal",
            (None, false) => "quantitative",
        };
        let channel = |field: &str, kind: &str, axis: &Axis| {
            let mut c = json!({ "field": field, "type": kind, "title": title(axis) });
            let mut options = serde_json::Map::new();
            if let Some(grid) = whole("VizAxesGrid") {
                options.insert("grid".into(), json!(grid != 0));
            }
            if let Some(ticks) = whole("VizAxesTickCount").filter(|_| kind == "quantitative") {
                options.insert("tickCount".into(), json!(ticks));
            }
            if !options.is_empty() {
                c["axis"] = Value::Object(options);
            }
            c
        };
        let mut x = channel("x", x_type, &self.x);
        if elements {
            // the order of the elements, not the alphabet
            x["sort"] = Value::Null;
        }
        let (mark, size_key, size) = match elements {
            true => ("point", "size", number("VizMarkPointSize")),
            false => ("line", "strokeWidth", number("VizMarkStrokeWidth")),
        };
        let mut mark = json!({ "type": mark, "tooltip": true });
        if let Some(v) = size {
            mark[size_key] = v;
        }
        if let Some(v) = number("VizMarkOpacity") {
            mark["opacity"] = v;
        }
        let mut spec = json!({
            "$schema": SCHEMA,
            "title": self.title,
            "data": { "values": values },
            "mark": mark,
            "encoding": { "x": x, "y": channel("y", "quantitative", &self.y) }
        });
        for (key, id) in [("width", "VizChartWidth"), ("height", "VizChartHeight")] {
            if let Some(v) = whole(id) {
                spec[key] = json!(v);
            }
        }
        if let Some(v) = style("VizChartBackground").filter(|v| !v.is_empty()) {
            spec["background"] = json!(v);
        }
        spec
    }
}

/// `points` as the stored result of a chart: two columns, without the values that are not finite numbers.
pub fn table(points: &[(f64, f64)]) -> TensorData {
    let data: Vec<f64> = points
        .iter()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .flat_map(|(x, y)| [*x, *y])
        .collect();
    TensorData {
        shape: vec![data.len() / 2, 2],
        data,
        imaginary: None,
    }
}

fn axis(view: &ModelView<'_>, name: &str) -> Axis {
    let uom_id = view
        .symbol(name)
        .and_then(|s| view.record("moqui.math.Parameter", &s.record))
        .and_then(|p| p.get("parameterUomId"))
        .cloned();
    Axis {
        name: name.to_string(),
        uom_id,
    }
}

fn too_many(symbol: &str, count: usize, record: &str) -> MathError {
    MathError::at(
        text!(
            "chart of `${symbol}`: ${count} points, at most ${most} are drawn",
            symbol,
            count,
            most = MAX_POINTS
        ),
        record,
    )
}

fn no_chart(symbol: &str, shape: &str, record: &str) -> MathError {
    MathError::at(
        text!(
            "no chart of `${symbol}`, of shape ${shape}: a function of one variable, a state over `t` or a vector is drawn",
            symbol,
            shape
        ),
        record,
    )
}

#[cfg(feature = "diffsol")]
fn is_state(view: &ModelView<'_>, name: &str) -> bool {
    crate::ode_provider::is_ode(view) && name != "t" && crate::ode_provider::ode_outputs(view).iter().any(|o| o == name)
}

#[cfg(not(feature = "diffsol"))]
fn is_state(_: &ModelView<'_>, _: &str) -> bool {
    false
}

/// The curve of the function with the rule `rule`: over the points given to its variable, else over its interval.
fn curve(view: &ModelView<'_>, sym: &Symbol, rule: &str) -> Result<(Axis, Drawn), MathError> {
    let mut free: Vec<(&Symbol, Option<&TensorData>)> = Vec::new();
    let mut records: Vec<String> = view.reads(rule).into_iter().collect();
    records.sort();
    for r in &records {
        let Some(s) = view.symbol_of_record(r) else { continue };
        match s.kind {
            SymbolKind::Scalar => match view.given(&s.name) {
                Some(points) if points.shape.len() == 1 => free.push((s, Some(points))),
                _ if view.parameter_value(r).is_err() => free.push((s, None)),
                _ => {}
            },
            SymbolKind::Array if view.array_value(&s.entity, r).is_err() => free.push((s, None)),
            SymbolKind::Unknown => {
                return Err(MathError::at(
                    text!(
                        "chart of `${symbol}`: it reads `${unknown}`, an unknown",
                        symbol = &sym.name,
                        unknown = &s.name
                    ),
                    &sym.record,
                ));
            }
            _ => {}
        }
    }
    let &[(variable, given)] = free.as_slice() else {
        let names: Vec<String> = free.iter().map(|(s, _)| format!("`{}`", s.name)).collect();
        return Err(MathError::at(
            match names.is_empty() {
                true => text!(
                    "chart of `${symbol}`: every variable has a value, one must be left without or have a list of points",
                    symbol = &sym.name
                ),
                false => text!(
                    "chart of `${symbol}`: ${variables} have no value, one variable only can be without",
                    symbol = &sym.name,
                    variables = names.join(", ")
                ),
            },
            &sym.record,
        ));
    };
    if variable.kind != SymbolKind::Scalar {
        return Err(MathError::at(
            text!(
                "chart of `${symbol}`: its variable `${variable}` is not a scalar",
                symbol = &sym.name,
                variable = &variable.name
            ),
            &sym.record,
        ));
    }
    let points = match given {
        Some(p) => p.data.clone(),
        None => {
            let def = view
                .parameter_def(&variable.record)
                .and_then(|d| view.record("moqui.math.ParameterDef", d));
            let bound = |f: &str| {
                def.and_then(|a| a.get(f))
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|v| v.is_finite())
            };
            let (Some(from), Some(to)) = (bound("minValue"), bound("maxValue")) else {
                return Err(MathError::at(
                    text!(
                        "chart of `${symbol}`: the interval of `${variable}` is not finite, give its points in the inputs",
                        symbol = &sym.name,
                        variable = &variable.name
                    ),
                    &sym.record,
                ));
            };
            let last = (CURVE_POINTS - 1) as f64;
            (0..CURVE_POINTS)
                .map(|i| (from * (last - i as f64) + to * i as f64) / last)
                .collect()
        }
    };
    if points.len() > MAX_POINTS {
        return Err(too_many(&sym.name, points.len(), &sym.record));
    }
    Ok((
        axis(view, &variable.name),
        Drawn::Curve {
            record: variable.record.clone(),
            points,
        },
    ))
}

/// The elements of a vector, named by the members of its set.
fn elements(view: &ModelView<'_>, sym: &Symbol) -> Result<(Axis, Drawn), MathError> {
    if matches!(sym.kind, SymbolKind::Scalar | SymbolKind::Set | SymbolKind::Tuples) {
        let what = match sym.kind {
            SymbolKind::Scalar => "[]",
            _ => "{}",
        };
        return Err(no_chart(&sym.name, what, &sym.record));
    }
    if sym.kind == SymbolKind::Array
        && let Ok(shape) = view.shape(&sym.entity, &sym.record)
        && shape.len() != 1
    {
        return Err(no_chart(&sym.name, &format!("{shape:?}"), &sym.record));
    }
    let sets = view.axis_sets(&sym.record);
    if sets.len() > 1 {
        let shape = format!("[{}]", vec!["·"; sets.len()].join(", "));
        return Err(no_chart(&sym.name, &shape, &sym.record));
    }
    let set = sets.into_iter().flatten().next();
    Ok((
        Axis {
            name: set.as_ref().map_or_else(|| "i".to_string(), |s| view.set_name(s)),
            uom_id: None,
        },
        Drawn::Elements {
            names: set.and_then(|s| view.set_members(&s)),
        },
    ))
}

/// Computes the curves of a run, each at its own points, with the reference executor.
pub struct CurvePlan {
    pub ir: MathIr,
    pub request: PlanRequest,
    pub charts: Vec<Chart>,
}

impl Plan for CurvePlan {
    /// The values of each curve under the name of its function.
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.set_request(&self.request);
        view.bind_inputs(inputs)?;
        let mut out = Outputs::default();
        for chart in &self.charts {
            let Drawn::Curve { record, points } = &chart.drawn else {
                continue;
            };
            let Some(rule) = view.function_rule(&chart.symbol) else {
                continue;
            };
            let mut ev: eval::Eval<'_, '_, f64> = eval::Eval::new(&view);
            ev.stop = Some(budget.stop.clone());
            #[cfg(feature = "faer")]
            {
                ev.linalg = Some(crate::faer_provider::LINEAR_ALGEBRA);
            }
            let mut data = Vec::with_capacity(points.len());
            for x in points {
                budget.check()?;
                ev.clear();
                ev.overrides.insert(record.clone(), eval::Tens::scalar(*x));
                let y = ev.transformation(&rule)?;
                if y.data.len() != 1 {
                    return Err(no_chart(&chart.symbol, &format!("{:?}", y.shape), &chart.record));
                }
                data.push(y.data[0]);
            }
            out.tensors.insert(
                chart.symbol.clone(),
                TensorData {
                    shape: vec![data.len()],
                    data,
                    imaginary: None,
                },
            );
        }
        Ok(out)
    }
}
