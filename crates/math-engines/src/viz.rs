//! Charts as Vega-Lite v5 specifications (docs/Usage.md, Charts): what a symbol is drawn as, the points of a function's
//! curve, and the specification.

use crate::model::{ModelView, Operand, OperandRef, Symbol, SymbolKind};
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
/// Those of each variable of a function of two.
const SURFACE_POINTS: usize = 81;
const MAX_POINTS: usize = 10_000;

#[derive(Debug, Clone, PartialEq)]
pub enum Drawn {
    /// A function at `points` of its variable, the parameter `record`.
    Curve { record: String, points: Vec<f64> },
    /// A function of two variables, the parameters `records`, over the grid of the points of each, in growing order.
    Surface {
        records: [String; 2],
        points: [Vec<f64>; 2],
    },
    /// A state over the samples of the independent variable.
    State,
    /// A vector or a matrix, with the names of the positions of each axis when they have one.
    Elements { names: [Option<Vec<String>>; 2] },
    /// A field over its mesh; the time, when it changes.
    Field { time: Option<Axis> },
}

/// What is drawn: a value for each abscissa, or the colour of each cell of a plane.
#[derive(Debug, Clone, PartialEq)]
pub enum Points {
    Line(Vec<(f64, f64)>),
    /// With the time of the values, when they are those of one instant.
    Cells {
        cells: Vec<Cell>,
        time: Option<f64>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Cell {
    pub at: (f64, f64),
    /// Two opposite corners of a rectangle, the three of a triangle, none for the element of a matrix.
    pub corners: Vec<(f64, f64)>,
    pub value: f64,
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
    /// The variable, the first axis of an array or the first coordinate of a field; `y` is the second.
    pub x: Axis,
    pub y: Axis,
    pub value: Axis,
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
        let (x, y, drawn) = if let Some(rule) = view.function_rule(name) {
            curve(view, sym, &rule)?
        } else if is_state(view, name) {
            (axis(view, "t"), axis(view, name), Drawn::State)
        } else if let Some(in_time) = field(view, sym) {
            let [x, y] = coordinates(view);
            let time = in_time.then(|| axis(view, "t"));
            (x, y, Drawn::Field { time })
        } else {
            elements(view, sym)?
        };
        Ok(Self {
            symbol: name.to_string(),
            record: sym.record.clone(),
            title,
            x,
            y,
            value: axis(view, name),
            drawn,
        })
    }

    /// Whether the reference executor computes it, whatever the method: a function at the points of the chart.
    pub fn is_function(&self) -> bool {
        matches!(self.drawn, Drawn::Curve { .. } | Drawn::Surface { .. })
    }

    /// The outputs that the run's engine computes for this chart; a function has none.
    pub fn needs(&self) -> Vec<String> {
        let time = matches!(self.drawn, Drawn::Field { time: Some(_) }).then(|| "t".to_string());
        match self.drawn {
            Drawn::Curve { .. } | Drawn::Surface { .. } => Vec::new(),
            Drawn::Field { .. } => {
                let mesh = format!("{}{}", crate::MESH, self.symbol);
                time.into_iter().chain([self.symbol.clone(), mesh]).collect()
            }
            Drawn::State => vec!["t".to_string(), self.symbol.clone()],
            Drawn::Elements { .. } => vec![self.symbol.clone()],
        }
    }

    /// What is drawn, from what the run computed.
    pub fn points(&self, out: &Outputs) -> Result<Points, MathError> {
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
        if let Drawn::Field { time } = &self.drawn {
            return self.over_mesh(
                y,
                get(&format!("{}{}", crate::MESH, self.symbol))?,
                match time {
                    Some(_) => Some(&get("t")?.data),
                    None => None,
                },
            );
        }
        if y.data.len() > MAX_POINTS {
            return Err(self.too_many(y.data.len()));
        }
        let x: Vec<f64> = match (&self.drawn, &y.shape[..]) {
            (Drawn::Surface { points: [a, b], .. }, [n, m]) if (*n, *m) == (a.len(), b.len()) => {
                return Ok(Points::Cells {
                    cells: grid(a, b, &y.data),
                    time: None,
                });
            }
            (Drawn::Elements { .. }, [_, columns]) => {
                let cell = |(k, v): (usize, &f64)| Cell {
                    at: ((k % columns + 1) as f64, (k / columns + 1) as f64),
                    corners: Vec::new(),
                    value: *v,
                };
                return Ok(Points::Cells {
                    cells: y.data.iter().enumerate().map(cell).collect(),
                    time: None,
                });
            }
            (Drawn::Curve { points, .. }, [_]) => points.clone(),
            (Drawn::State, [_]) => get("t")?.data.clone(),
            (Drawn::Elements { .. }, [n]) => (1..=*n).map(|i| i as f64).collect(),
            (_, shape) => return Err(no_chart(&self.symbol, &format!("{shape:?}"), &self.record)),
        };
        if x.len() != y.data.len() {
            return Err(self.uneven(y.data.len(), x.len()));
        }
        Ok(Points::Line(x.into_iter().zip(y.data.iter().copied()).collect()))
    }

    fn too_many(&self, count: usize) -> MathError {
        too_many(&self.symbol, count, &self.record)
    }

    fn uneven(&self, values: usize, points: usize) -> MathError {
        MathError::at(
            text!(
                "chart of `${symbol}`: ${values} values for ${points} points",
                symbol = &self.symbol,
                values,
                points
            ),
            &self.record,
        )
    }

    /// A field, `y` at the nodes, on the pieces of its mesh (`MESH`): a line over an interval, its colours over the time
    /// and the interval when it changes, the triangles of the plane at the last instant.
    fn over_mesh(&self, y: &TensorData, mesh: &TensorData, times: Option<&Vec<f64>>) -> Result<Points, MathError> {
        let &[pieces, corners, _] = &mesh.shape[..] else {
            return Err(self.uneven(y.data.len(), mesh.data.len()));
        };
        let nodes = mesh.data.chunks(corners).map(|c| c[0] as usize).max().unwrap_or(0);
        let instants = times.map_or(1, Vec::len);
        let count = nodes * instants;
        if count == 0 || y.data.is_empty() || !y.data.len().is_multiple_of(count) {
            return Err(self.uneven(y.data.len(), count));
        }
        // a field of vectors is drawn by its length
        let parts = y.data.len() / count;
        let value = |instant: usize, node: usize| {
            let v = &y.data[(instant * nodes + node) * parts..][..parts];
            match v {
                [v] => *v,
                _ => v.iter().map(|v| v * v).sum::<f64>().sqrt(),
            }
        };
        match corners {
            2 => {
                let mut line: Vec<(f64, usize)> = mesh.data.chunks(2).map(|c| (c[1], c[0] as usize - 1)).collect();
                line.sort_by(|a, b| a.0.total_cmp(&b.0));
                line.dedup_by_key(|p| p.1);
                if line.len() > MAX_POINTS {
                    return Err(self.too_many(line.len()));
                }
                let Some(times) = times else {
                    return Ok(Points::Line(line.iter().map(|(x, n)| (*x, value(0, *n))).collect()));
                };
                // as many of the instants, at equal steps and with the last one, as there is room for
                let kept = |step: usize| (0..instants).filter(move |i| i % step == 0 || i + 1 == instants);
                let step = (1..instants)
                    .find(|s| kept(*s).count() * line.len() <= MAX_POINTS)
                    .unwrap_or(instants);
                let shown: Vec<f64> = kept(step).map(|i| times[i]).collect();
                let data: Vec<f64> = kept(step)
                    .flat_map(|i| line.iter().map(move |(_, n)| (i, *n)))
                    .map(|(i, n)| value(i, n))
                    .collect();
                let places: Vec<f64> = line.iter().map(|p| p.0).collect();
                Ok(Points::Cells {
                    cells: grid(&shown, &places, &data),
                    time: None,
                })
            }
            3 if pieces > MAX_POINTS => Err(self.too_many(pieces)),
            3 => {
                let last = instants - 1;
                let triangle = |p: &[f64]| {
                    let mean = |k: usize| (p[k] + p[k + 3] + p[k + 6]) / 3.0;
                    Cell {
                        at: (mean(1), mean(2)),
                        corners: p.chunks(3).map(|c| (c[1], c[2])).collect(),
                        value: p.chunks(3).map(|c| value(last, c[0] as usize - 1)).sum::<f64>() / 3.0,
                    }
                };
                Ok(Points::Cells {
                    cells: mesh.data.chunks(9).map(triangle).collect(),
                    time: times.map(|t| t[last]),
                })
            }
            _ => Err(MathError::at(
                text!(
                    "no chart of `${symbol}`: its mesh is of a solid, and a field over an interval or over a domain of the plane is drawn",
                    symbol = &self.symbol
                ),
                &self.record,
            )),
        }
    }

    /// The axes of the drawing, the horizontal one first.
    fn axes(&self, points: &Points) -> (&Axis, &Axis) {
        match (points, &self.drawn) {
            (Points::Line(_), _) => (&self.x, &self.value),
            // the rows of a matrix go down
            (_, Drawn::Elements { .. }) => (&self.y, &self.x),
            (Points::Cells { time: None, .. }, Drawn::Field { time: Some(t) }) => (t, &self.x),
            _ => (&self.x, &self.y),
        }
    }

    /// The Vega-Lite v5 specification of the points; `unit` gives the abbreviation of a `Uom`.
    pub fn specification(&self, points: &Points, unit: &dyn Fn(&str) -> Option<String>, style: Style<'_>) -> Value {
        let number = |id: &str| style(id).and_then(|v| v.trim().parse::<f64>().ok()).map(|v| json!(v));
        let whole = |id: &str| style(id).and_then(|v| v.trim().parse::<i64>().ok());
        let title = |a: &Axis| match a.uom_id.as_deref().and_then(unit) {
            Some(u) => format!("{} ({u})", a.name),
            None => a.name.clone(),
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
        let elements = matches!(self.drawn, Drawn::Elements { .. });
        let (across, up) = self.axes(points);
        // a position of an array: its name or its number, in the order of the array and not in that of the alphabet
        let place = |k: usize, at: f64| match &self.drawn {
            Drawn::Elements { names } => match names[k].as_ref().and_then(|n| n.get(at as usize - 1)) {
                Some(name) => json!(name),
                None => json!(at as usize),
            },
            _ => json!(at),
        };
        let position = |field: &str, k: usize, axis: &Axis| match &self.drawn {
            Drawn::Elements { names } => {
                let mut c = channel(field, if names[k].is_some() { "nominal" } else { "ordinal" }, axis);
                c["sort"] = Value::Null;
                // across when every name is short, else slanted (docs/Usage.md)
                if field == "x" {
                    let longest = names[k].as_ref().map_or(0, |n| n.iter().map(|s| s.chars().count()).max().unwrap_or(0));
                    let angle = if longest > LONGEST_ACROSS { -45 } else { 0 };
                    match c.get_mut("axis") {
                        Some(a) => a["labelAngle"] = json!(angle),
                        None => c["axis"] = json!({ "labelAngle": angle }),
                    }
                }
                c
            }
            _ => channel(field, "quantitative", axis),
        };
        let mut mark = json!({ "tooltip": true });
        if let Some(v) = number("VizMarkOpacity") {
            mark["opacity"] = v;
        }
        let mut heading = json!(self.title);
        let mut size = (whole("VizChartWidth"), whole("VizChartHeight"));
        let (values, encoding): (Vec<Value>, Value) = match points {
            Points::Line(points) => {
                let (kind, size_key, size) = match elements {
                    true => ("point", "size", number("VizMarkPointSize")),
                    false => ("line", "strokeWidth", number("VizMarkStrokeWidth")),
                };
                mark["type"] = json!(kind);
                if let Some(v) = size {
                    mark[size_key] = v;
                }
                // JSON has no infinity: `json!` of one that is not finite is null, a gap of the line
                let values = points
                    .iter()
                    .map(|(x, y)| json!({ "x": place(0, *x), "y": y }))
                    .collect();
                let encoding = json!({ "x": position("x", 0, across), "y": channel("y", "quantitative", up) });
                (values, encoding)
            }
            Points::Cells { cells, time } => {
                let color = json!({ "field": "value", "type": "quantitative", "title": title(&self.value), "scale": colors(cells, style) });
                let corners = cells.first().map_or(0, |c| c.corners.len());
                mark["type"] = json!(if corners == 3 { "line" } else { "rect" });
                let mut x = position("x", 1, across);
                let mut y = position("y", 0, up);
                if corners > 0 {
                    for c in [&mut x, &mut y] {
                        c["scale"] = json!({ "zero": false, "nice": false });
                    }
                }
                // the cells cover the plane: no grid lines over them
                for c in [&mut x, &mut y] {
                    match c.get_mut("axis") {
                        Some(a) => a["grid"] = json!(false),
                        None => c["axis"] = json!({ "grid": false }),
                    }
                }
                if let (Some(t), Drawn::Field { time: Some(axis) }) = (time, &self.drawn) {
                    let instant = axis
                        .uom_id
                        .as_deref()
                        .and_then(unit)
                        .map_or_else(|| t.to_string(), |u| format!("{t} {u}"));
                    heading = json!({ "text": self.title, "subtitle": format!("{} = {instant}", axis.name) });
                }
                match corners {
                    // a rectangle around each point
                    2 => {
                        let values = cells
                            .iter()
                            .map(|c| {
                                let (a, b) = (c.corners[0], c.corners[1]);
                                json!({ "x": c.at.0, "y": c.at.1, "value": c.value, "left": a.0, "right": b.0, "bottom": a.1, "top": b.1 })
                            })
                            .collect();
                        x["field"] = json!("left");
                        y["field"] = json!("bottom");
                        let shown = [
                            ("x", title(across), &x),
                            ("y", title(up), &y),
                            ("value", title(&self.value), &color),
                        ];
                        let tooltip: Vec<Value> = shown
                            .iter()
                            .map(|(field, title, _)| json!({ "field": field, "type": "quantitative", "title": title }))
                            .collect();
                        let encoding = json!({
                            "x": x, "x2": { "field": "right" }, "y": y, "y2": { "field": "top" }, "color": color, "tooltip": tooltip
                        });
                        (values, encoding)
                    }
                    // a closed line around each triangle, filled with its colour
                    3 => {
                        size = to_scale(cells, size);
                        mark["interpolate"] = json!("linear-closed");
                        mark["strokeWidth"] = json!(1);
                        let values = cells
                            .iter()
                            .enumerate()
                            .flat_map(|(k, c)| {
                                let corner = move |(i, p): (usize, &(f64, f64))| {
                                    json!({ "cell": k + 1, "corner": i + 1, "x": p.0, "y": p.1, "value": c.value })
                                };
                                c.corners.iter().enumerate().map(corner)
                            })
                            .collect();
                        // one legend for both: fill and stroke alike, which Vega-Lite merges; a legend hidden on one of
                        // them would hide the merged one
                        let line = color.clone();
                        let encoding = json!({
                            "x": x, "y": y, "detail": { "field": "cell", "type": "nominal" },
                            "order": { "field": "corner", "type": "quantitative" }, "fill": color, "stroke": line
                        });
                        (values, encoding)
                    }
                    _ => {
                        let values = cells
                            .iter()
                            .map(|c| json!({ "x": place(1, c.at.0), "y": place(0, c.at.1), "value": c.value }))
                            .collect();
                        (values, json!({ "x": x, "y": y, "color": color }))
                    }
                }
            }
        };
        let mut spec = json!({
            "$schema": SCHEMA,
            "title": heading,
            "data": { "values": values },
            "mark": mark,
            "encoding": encoding
        });
        for (key, v) in [("width", size.0), ("height", size.1)] {
            if let Some(v) = v {
                spec[key] = json!(v);
            }
        }
        if let Some(v) = style("VizChartBackground").filter(|v| !v.is_empty()) {
            spec["background"] = json!(v);
        }
        spec
    }
}

/// `points` as the stored result of a chart, without the values that are not finite numbers: two columns, abscissa and
/// value, or three for a heat map, the place of each cell and its value.
pub fn table(points: &Points) -> TensorData {
    let (columns, rows): (usize, Vec<Vec<f64>>) = match points {
        Points::Line(p) => (2, p.iter().map(|(x, y)| vec![*x, *y]).collect()),
        Points::Cells { cells, .. } => (3, cells.iter().map(|c| vec![c.at.0, c.at.1, c.value]).collect()),
    };
    let data = rows
        .into_iter()
        .filter(|r| r.iter().all(|v| v.is_finite()))
        .collect::<Vec<_>>()
        .concat();
    TensorData {
        shape: vec![data.len() / columns, columns],
        data,
        imaginary: None,
    }
}

/// The colours of the values: one hue from the least to the largest, or two with the neutral one at 0, equally far from
/// it on both sides, where the values have both signs.
/// The relative difference of values that are one value but for rounding.
const ROUNDING: f64 = 1e-12;

/// The longest name of a position written across the horizontal axis; longer ones are slanted.
const LONGEST_ACROSS: usize = 12;

fn colors(cells: &[Cell], style: Style<'_>) -> Value {
    let finite = || cells.iter().map(|c| c.value).filter(|v| v.is_finite());
    let (low, high) = finite().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
    let both = low < 0.0 && high > 0.0;
    let mut scale = json!({});
    // one value up to rounding: the middle colour, not the noise spread over the hue (docs/Usage.md)
    let size = low.abs().max(high.abs());
    if low.is_finite() && size > 0.0 && high - low <= ROUNDING * size {
        let middle = (low + high) / 2.0;
        let half = middle.abs() / 2.0;
        scale["domain"] = json!([middle - half, middle + half]);
    } else if both {
        let far = high.max(-low);
        scale["domain"] = json!([-far, far]);
    }
    let scheme = style(if both {
        "VizPaletteDiverging"
    } else {
        "VizPaletteSequential"
    });
    if let Some(v) = scheme.filter(|v| !v.is_empty()) {
        scale["scheme"] = json!(v);
    }
    scale
}

/// The largest size within the one given whose unit is as long on both axes, so that a domain has its shape.
fn to_scale(cells: &[Cell], size: (Option<i64>, Option<i64>)) -> (Option<i64>, Option<i64>) {
    let (Some(width), Some(height)) = size else { return size };
    let ends = |of: fn(&(f64, f64)) -> f64| {
        let all = cells.iter().flat_map(|c| &c.corners).map(of);
        let (a, b) = all.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
        b - a
    };
    let (across, up) = (ends(|p| p.0), ends(|p| p.1));
    let unit = (width as f64 / across).min(height as f64 / up);
    match unit.is_finite() {
        true => (
            Some(((across * unit).round() as i64).max(1)),
            Some(((up * unit).round() as i64).max(1)),
        ),
        false => size,
    }
}

/// The cells around the points of a grid, the values of `y` after one another for each `x`: each cell goes half way to
/// the next point, and ends with the grid.
fn grid(x: &[f64], y: &[f64], values: &[f64]) -> Vec<Cell> {
    let ends = |p: &[f64]| -> Vec<(f64, f64)> {
        if let [one] = p {
            return vec![(one - 0.5, one + 0.5)];
        }
        let half = |i: usize| (p[i] + p[i + 1]) / 2.0;
        (0..p.len())
            .map(|i| {
                let low = if i == 0 { p[0] } else { half(i - 1) };
                (low, if i + 1 == p.len() { p[i] } else { half(i) })
            })
            .collect()
    };
    let (across, up) = (ends(x), ends(y));
    let place = |k: usize| {
        let (i, j) = (k / y.len(), k % y.len());
        Cell {
            at: (x[i], y[j]),
            corners: vec![(across[i].0, up[j].0), (across[i].1, up[j].1)],
            value: values[k],
        }
    };
    (0..values.len()).map(place).collect()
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
            "no chart of `${symbol}`, of shape ${shape}: a function of one or two variables, a state over `t`, a vector, a matrix or a field on a mesh is drawn",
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

/// Whether a symbol is a field on a mesh, and then whether it changes with the time.
#[cfg(feature = "fem")]
fn field(view: &ModelView<'_>, sym: &Symbol) -> Option<bool> {
    crate::fem::is_field(view, &sym.record).then(|| crate::fem::in_time(view))
}

#[cfg(not(feature = "fem"))]
fn field(_: &ModelView<'_>, _: &Symbol) -> Option<bool> {
    None
}

/// The coordinates of the domain by the names that the model gives them, else `x` and `y`.
fn coordinates(view: &ModelView<'_>) -> [Axis; 2] {
    let named: Vec<String> = view
        .model_data()
        .iter()
        .filter(|a| a.get("purposeEnumId").map(String::as_str) == Some("MmdpCoordinate"))
        .filter_map(|a| view.symbol_of_record(a.get("parameterId")?))
        .map(|s| s.name.clone())
        .collect();
    [0, 1].map(|k| match named.get(k) {
        Some(name) => axis(view, name),
        None => Axis {
            name: ["x", "y"][k].to_string(),
            uom_id: None,
        },
    })
}

/// The curve of the function with the rule `rule`, or its colours over two variables: over the points given to a
/// variable, else over its interval.
fn curve(view: &ModelView<'_>, sym: &Symbol, rule: &str) -> Result<(Axis, Axis, Drawn), MathError> {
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
    if free.is_empty() || free.len() > 2 {
        let names: Vec<String> = free.iter().map(|(s, _)| format!("`{}`", s.name)).collect();
        return Err(MathError::at(
            match names.is_empty() {
                true => text!(
                    "chart of `${symbol}`: every variable has a value, one must be left without or have a list of points",
                    symbol = &sym.name
                ),
                false => text!(
                    "chart of `${symbol}`: ${variables} have no value, two variables at most can be without",
                    symbol = &sym.name,
                    variables = names.join(", ")
                ),
            },
            &sym.record,
        ));
    }
    // in the order in which the function takes them
    let taken = view.function_variables(rule);
    let is = |o: &OperandRef, s: &Symbol| matches!(&o.operand, Operand::Parameter(p) if *p == s.record);
    free.sort_by_key(|(s, _)| taken.iter().position(|o| is(o, s)).unwrap_or(usize::MAX));
    let count = if free.len() == 1 { CURVE_POINTS } else { SURFACE_POINTS };
    let mut points = free
        .iter()
        .map(|(variable, given)| over(view, sym, variable, *given, count))
        .collect::<Result<Vec<_>, _>>()?;
    let records: Vec<String> = free.iter().map(|(s, _)| s.record.clone()).collect();
    let total = points.iter().map(Vec::len).product::<usize>();
    if total > MAX_POINTS {
        return Err(too_many(&sym.name, total, &sym.record));
    }
    let x = axis(view, &free[0].0.name);
    let Some(second) = free.get(1) else {
        let drawn = Drawn::Curve {
            record: records[0].clone(),
            points: points.remove(0),
        };
        return Ok((x, axis(view, &sym.name), drawn));
    };
    for p in &mut points {
        p.sort_by(f64::total_cmp);
        p.dedup();
    }
    let y = axis(view, &second.0.name);
    let drawn = Drawn::Surface {
        records: [records[0].clone(), records[1].clone()],
        points: [points.remove(0), points.remove(0)],
    };
    Ok((x, y, drawn))
}

/// The points of a variable of a chart: those given, else `count` over its interval.
fn over(
    view: &ModelView<'_>,
    sym: &Symbol,
    variable: &Symbol,
    given: Option<&TensorData>,
    count: usize,
) -> Result<Vec<f64>, MathError> {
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
    if let Some(p) = given {
        return Ok(p.data.clone());
    }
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
    let last = (count - 1) as f64;
    Ok((0..count)
        .map(|i| (from * (last - i as f64) + to * i as f64) / last)
        .collect())
}

/// The elements of a vector or of a matrix, named by the members of its sets.
fn elements(view: &ModelView<'_>, sym: &Symbol) -> Result<(Axis, Axis, Drawn), MathError> {
    if matches!(sym.kind, SymbolKind::Scalar | SymbolKind::Set | SymbolKind::Tuples) {
        let what = match sym.kind {
            SymbolKind::Scalar => "[]",
            _ => "{}",
        };
        return Err(no_chart(&sym.name, what, &sym.record));
    }
    if sym.kind == SymbolKind::Array
        && let Ok(shape) = view.shape(&sym.entity, &sym.record)
        && !matches!(shape.len(), 1 | 2)
    {
        return Err(no_chart(&sym.name, &format!("{shape:?}"), &sym.record));
    }
    let sets = view.axis_sets(&sym.record);
    if sets.len() > 2 {
        let shape = format!("[{}]", vec!["·"; sets.len()].join(", "));
        return Err(no_chart(&sym.name, &shape, &sym.record));
    }
    let set = |k: usize| sets.get(k).and_then(Option::as_ref);
    let named = |k: usize| Axis {
        name: set(k).map_or_else(|| ["i", "j"][k].to_string(), |s| view.set_name(s)),
        uom_id: None,
    };
    let names = [0, 1].map(|k| set(k).and_then(|s| view.set_members(s)));
    Ok((named(0), named(1), Drawn::Elements { names }))
}

/// Several symbols on one chart, `chart:x,v` (docs/Usage.md, Several symbols on one chart): one series each, on both axes
/// of the chart, in the order written.
#[derive(Debug, Clone, PartialEq)]
pub struct Layers {
    /// The names as asked, `x,v`: the name of the result.
    pub name: String,
    pub charts: Vec<Chart>,
}

impl Layers {
    /// The series of one chart: as many as the categorical palette has colours, never one twice.
    pub const MOST: usize = 8;

    /// The charts of the names of `list`, separated by commas, when they can share both axes.
    pub fn of(view: &ModelView<'_>, list: &str) -> Result<Self, MathError> {
        let names: Vec<&str> = list.split(',').map(str::trim).collect();
        if names.iter().any(|n| n.is_empty()) {
            return Err(MathError::at(
                text!("a chart of several symbols names each of them: `${list}`", list),
                &view.def_id,
            ));
        }
        if names.len() > Self::MOST {
            return Err(MathError::at(
                text!(
                    "a chart draws at most ${most} symbols: `${list}` names ${count}",
                    most = Self::MOST,
                    list,
                    count = names.len()
                ),
                &view.def_id,
            ));
        }
        let charts = names.iter().map(|n| Chart::of(view, n)).collect::<Result<Vec<_>, _>>()?;
        let first = &charts[0];
        for c in &charts {
            if matches!(c.drawn, Drawn::Surface { .. } | Drawn::Field { time: Some(_) }) {
                return Err(alone(c, &charts));
            }
        }
        for c in &charts[1..] {
            let (one, other) = (first.symbol.as_str(), c.symbol.as_str());
            let positions = |c: &Chart| match &c.drawn {
                Drawn::Elements { names } => Some(names[0].clone()),
                _ => None,
            };
            match (positions(first), positions(c)) {
                (Some(a), Some(b)) if a != b => {
                    return Err(MathError::at(
                        text!("`${one}` and `${other}` are over different sets: a chart has one abscissa", one, other),
                        &c.record,
                    ));
                }
                (Some(_), None) | (None, Some(_)) => {
                    return Err(MathError::at(
                        text!(
                            "`${one}` and `${other}` have no common abscissa: a line over a variable and points over the positions of a set",
                            one,
                            other
                        ),
                        &c.record,
                    ));
                }
                (None, None) if first.x.uom_id != c.x.uom_id => {
                    return Err(MathError::at(
                        text!(
                            "`${one}` and `${other}` are not over one abscissa: `${first}` and `${second}` have different units",
                            one,
                            other,
                            first = &first.x.name,
                            second = &c.x.name
                        ),
                        &c.record,
                    ));
                }
                _ => {}
            }
            if first.value.uom_id != c.value.uom_id {
                return Err(MathError::at(
                    text!(
                        "`${one}` and `${other}` have values of different units, and a chart has one value axis: draw `chart:${one}` and `chart:${other}`",
                        one,
                        other
                    ),
                    &c.record,
                ));
            }
        }
        Ok(Self { name: list.to_string(), charts })
    }

    /// The outputs that the run's engine computes for these charts.
    pub fn needs(&self) -> Vec<String> {
        let mut all: Vec<String> = Vec::new();
        for n in self.charts.iter().flat_map(Chart::needs) {
            if !all.contains(&n) {
                all.push(n);
            }
        }
        all
    }

    /// The points of each series, from what the run computed.
    pub fn points(&self, out: &Outputs) -> Result<Vec<Vec<(f64, f64)>>, MathError> {
        let mut series = Vec::new();
        for c in &self.charts {
            match c.points(out)? {
                Points::Line(p) => series.push(p),
                Points::Cells { .. } => return Err(alone(c, &self.charts)),
            }
        }
        let count: usize = series.iter().map(Vec::len).sum();
        if count > MAX_POINTS {
            return Err(too_many(&self.name, count, &self.charts[0].record));
        }
        Ok(series)
    }

    /// The Vega-Lite v5 specification of the series: one mark, the colour of each by its name in the order written.
    pub fn specification(
        &self,
        series: &[Vec<(f64, f64)>],
        unit: &dyn Fn(&str) -> Option<String>,
        style: Style<'_>,
    ) -> Value {
        let first = &self.charts[0];
        let names: Vec<&str> = self.charts.iter().map(|c| c.symbol.as_str()).collect();
        // the value axis: the names, then their one unit
        let value = Axis { name: names.join(", "), uom_id: first.value.uom_id.clone() };
        let points = Points::Line(Vec::new());
        // the specification of the first, with the title of all on the value axis
        let mut all = first.clone();
        all.value = value;
        let mut spec = all.specification(&points, unit, style);
        let place = |at: f64| match &first.drawn {
            Drawn::Elements { names } => match names[0].as_ref().and_then(|n| n.get(at as usize - 1)) {
                Some(name) => json!(name),
                None => json!(at as usize),
            },
            _ => json!(at),
        };
        let values: Vec<Value> = names
            .iter()
            .zip(series)
            .flat_map(|(name, points)| points.iter().map(move |(x, y)| (name, *x, *y)))
            .map(|(name, x, y)| json!({ "series": name, "x": place(x), "y": y }))
            .collect();
        spec["data"] = json!({ "values": values });
        let mut scale = json!({ "domain": names });
        match style("VizPaletteColorScheme").filter(|v| !v.trim().is_empty()) {
            Some(v) if v.contains(',') => scale["range"] = json!(v.split(',').map(str::trim).collect::<Vec<_>>()),
            Some(v) => scale["scheme"] = json!(v.trim()),
            None => {}
        }
        spec["encoding"]["color"] = json!({ "field": "series", "type": "nominal", "title": Value::Null, "sort": names, "scale": scale });
        spec
    }
}

/// `points` of several series as the stored result: the number of the series, from 1, the abscissa and the value.
pub fn layers_table(series: &[Vec<(f64, f64)>]) -> TensorData {
    let data: Vec<f64> = series
        .iter()
        .enumerate()
        .flat_map(|(k, p)| p.iter().map(move |(x, y)| [(k + 1) as f64, *x, *y]))
        .filter(|r| r.iter().all(|v| v.is_finite()))
        .flatten()
        .collect();
    TensorData { shape: vec![data.len() / 3, 3], data, imaginary: None }
}

/// A heat map among several symbols.
fn alone(c: &Chart, charts: &[Chart]) -> MathError {
    let other = charts.iter().find(|o| o.symbol != c.symbol).map_or("", |o| o.symbol.as_str());
    MathError::at(
        text!(
            "`${symbol}` is drawn alone, and not with `${other}`: a heat map has no series",
            symbol = &c.symbol,
            other
        ),
        &c.record,
    )
}

/// Computes the functions that the charts of a run draw, each at its own points, with the reference executor.
pub struct CurvePlan {
    pub ir: MathIr,
    pub request: PlanRequest,
    pub charts: Vec<Chart>,
}

impl Plan for CurvePlan {
    /// The values of each function under its name.
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.set_request(&self.request);
        view.bind_inputs(inputs)?;
        let mut out = Outputs::default();
        for chart in &self.charts {
            let (records, shape, points): (Vec<&String>, Vec<usize>, Vec<Vec<f64>>) = match &chart.drawn {
                Drawn::Curve { record, points } => (
                    vec![record],
                    vec![points.len()],
                    points.iter().map(|x| vec![*x]).collect(),
                ),
                Drawn::Surface {
                    records,
                    points: [x, y],
                } => (
                    records.iter().collect(),
                    vec![x.len(), y.len()],
                    x.iter().flat_map(|x| y.iter().map(|y| vec![*x, *y])).collect(),
                ),
                _ => continue,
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
            for x in &points {
                budget.check()?;
                ev.clear();
                for (record, x) in records.iter().zip(x) {
                    ev.overrides.insert(record.to_string(), eval::Tens::scalar(*x));
                }
                let y = ev.transformation(&rule)?;
                if y.data.len() != 1 {
                    return Err(no_chart(&chart.symbol, &format!("{:?}", y.shape), &chart.record));
                }
                data.push(y.data[0]);
            }
            out.tensors.insert(
                chart.symbol.clone(),
                TensorData {
                    shape,
                    data,
                    imaginary: None,
                },
            );
        }
        Ok(out)
    }
}
