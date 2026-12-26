//! A training (Language.md 8.14): the loss is the objective of the model, its unknowns are the coefficients. The gradient
//! is LibTorch's, taken through the walk of the DAG ([`TorchEval`]), the steps are those of LibTorch's own optimizers.
//! The rows of a batch take the place of the set `over N` in the data and in the shapes.

use crate::libtorch::{TorchEval, from_torch, run_kind, to_torch};
use math_engines::model::{ModelView, OperandRef, SymbolKind};
use math_engines::problem::{Domain, Problem, Sense};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Text};
use math_ir::MathIr;
use std::collections::{BTreeMap, HashMap};
use tch::nn::{Adam, AdamW, Optimizer, OptimizerConfig, Sgd, VarStore};
use tch::{Device, Kind, TchError, Tensor};

pub const METHOD: &str = "MmsmLibTorchTraining";

/// What a training gives: its values by symbol, with `objective`, and what the run records.
pub struct Trained {
    pub tensors: BTreeMap<String, TensorData>,
    pub messages: Vec<String>,
    /// By field of `MathModelPerf`.
    pub measures: BTreeMap<String, f64>,
    /// For each epoch: the epoch, the loss on all the data after it and the learning rate of its steps.
    pub curve: Vec<[f64; 3]>,
}

/// The settings of the optimizer, from the model or the seed.
struct Settings {
    optimizer: String,
    learning_rate: f64,
    weight_decay: f64,
    momentum: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    epochs: usize,
    batch: usize,
    seed: i64,
    shuffle: bool,
    schedule: String,
    step_size: usize,
    gamma: f64,
    lr_min: f64,
    patience: usize,
    threshold: f64,
    cooldown: usize,
    pct_start: f64,
    div_factor: f64,
    final_div_factor: f64,
    cycle_momentum: bool,
    max_momentum: f64,
    base_momentum: f64,
    clip_norm: f64,
    clip_value: f64,
}

impl Settings {
    fn of(view: &ModelView<'_>) -> Result<Self, MathError> {
        let number = |def: &str, alias: Option<&str>| -> Result<f64, MathError> {
            view.default_of_alias(def, alias)?
                .ok_or_else(|| MathError::new(Text::from(format!("the seed gives no default for {def}"))))
        };
        let choice = |def: &str, alias: Option<&str>| -> Result<String, MathError> {
            view.choice_of_alias(def, alias)?
                .ok_or_else(|| MathError::new(Text::from(format!("the seed gives no default for {def}"))))
        };
        Ok(Self {
            optimizer: choice("EngineOptimizer", Some("LibTorchOptimizer"))?,
            learning_rate: number("EngineLearningRate", None)?,
            weight_decay: number("EngineWeightDecay", None)?,
            momentum: number("EngineMomentum", Some("LibTorchMomentum"))?,
            beta1: number("EngineBeta1", None)?,
            beta2: number("EngineBeta2", None)?,
            eps: number("EngineEps", None)?,
            epochs: number("EngineEpochs", None)? as usize,
            batch: (number("EngineBatchSize", None)? as usize).max(1),
            seed: number("EngineSeed", None)? as i64,
            shuffle: number("EngineShuffle", Some("LibTorchShuffle"))? != 0.0,
            schedule: choice("EngineLrSchedule", Some("LibTorchLrSchedule"))?,
            step_size: (number("EngineLrStepSize", Some("LibTorchLrStepSize"))? as usize).max(1),
            gamma: number("EngineLrGamma", Some("LibTorchLrGamma"))?,
            lr_min: number("EngineLrMin", Some("LibTorchLrMin"))?,
            patience: number("EngineLrPatience", Some("LibTorchLrPatience"))? as usize,
            threshold: number("EngineLrThreshold", Some("LibTorchLrThreshold"))?,
            cooldown: number("EngineLrCooldown", Some("LibTorchLrCooldown"))? as usize,
            pct_start: number("EngineLrPctStart", Some("LibTorchLrPctStart"))?,
            div_factor: number("EngineLrDivFactor", Some("LibTorchLrDivFactor"))?,
            final_div_factor: number("EngineLrFinalDivFactor", Some("LibTorchLrFinalDivFactor"))?,
            cycle_momentum: number("EngineCycleMomentum", Some("LibTorchCycleMomentum"))? != 0.0,
            max_momentum: number("EngineMaxMomentum", Some("LibTorchMaxMomentum"))?,
            base_momentum: number("EngineBaseMomentum", Some("LibTorchBaseMomentum"))?,
            clip_norm: number("EngineClipNorm", Some("LibTorchClipNorm"))?,
            clip_value: number("EngineClipValue", Some("LibTorchClipValue"))?,
        })
    }

    /// The learning rate of the steps of epoch `epoch`, counted from 1 (Language.md 8.14): what PyTorch's scheduler gives
    /// after `epoch - 1` calls of `step()`. Plateau and OneCycle are [`Schedule`]'s.
    fn rate(&self, epoch: usize) -> Result<f64, MathError> {
        let (lr, done) = (self.learning_rate, (epoch - 1) as f64);
        Ok(match self.schedule.as_str() {
            "LtsConstant" => lr,
            "LtsStep" => lr * self.gamma.powf(((epoch - 1) / self.step_size) as f64),
            "LtsExponential" => lr * self.gamma.powf(done),
            "LtsCosine" => {
                let turn = std::f64::consts::PI * done / self.epochs as f64;
                self.lr_min + (lr - self.lr_min) * (1.0 + turn.cos()) / 2.0
            }
            other => {
                return Err(MathError::new(Text::from(format!(
                    "LibTorchLrSchedule {other} is not a schedule of this worker"
                ))));
            }
        })
    }

    fn build(&self, coefficients: &VarStore) -> Result<Optimizer, MathError> {
        let lr = self.learning_rate;
        match self.optimizer.as_str() {
            "LtoSgd" => Sgd {
                momentum: self.momentum,
                dampening: 0.0,
                wd: self.weight_decay,
                nesterov: false,
            }
            .build(coefficients, lr),
            "LtoAdam" => Adam {
                beta1: self.beta1,
                beta2: self.beta2,
                wd: self.weight_decay,
                eps: self.eps,
                amsgrad: false,
            }
            .build(coefficients, lr),
            "LtoAdamW" => AdamW {
                beta1: self.beta1,
                beta2: self.beta2,
                wd: self.weight_decay,
                eps: self.eps,
                amsgrad: false,
            }
            .build(coefficients, lr),
            other => {
                return Err(MathError::new(Text::from(format!(
                    "LibTorchOptimizer {other} is not an optimizer of this worker"
                ))));
            }
        }
        .map_err(|e| torch_error(&e, &self.optimizer))
    }
}

/// A schedule of the learning rate as PyTorch's scheduler keeps it: the rate of Plateau and what it counts, the steps of
/// OneCycle.
struct Schedule<'a> {
    settings: &'a Settings,
    rate: f64,
    best: f64,
    bad: usize,
    resting: usize,
    total: usize,
}

impl<'a> Schedule<'a> {
    fn new(settings: &'a Settings, steps_per_epoch: usize) -> Result<Self, MathError> {
        let total = settings.epochs * steps_per_epoch;
        if settings.schedule == "LtsOneCycle" && !(settings.div_factor > 0.0 && settings.final_div_factor > 0.0) {
            return Err(MathError::new(Text::from(format!(
                "OneCycle divides the rate by LibTorchLrDivFactor {} and LibTorchLrFinalDivFactor {}: both are above 0",
                settings.div_factor, settings.final_div_factor
            ))));
        }
        let first_end = settings.pct_start * total as f64 - 1.0;
        if settings.schedule == "LtsOneCycle" && (first_end == 0.0 || first_end >= total as f64 - 1.0) {
            return Err(MathError::new(Text::from(format!(
                "OneCycle rises until the step {first_end} of {total}, counted from 0: it is to rise and fall over steps; \
                 take another LibTorchLrPctStart or more steps"
            ))));
        }
        Ok(Self {
            settings,
            rate: settings.learning_rate,
            best: f64::INFINITY,
            bad: 0,
            resting: 0,
            total,
        })
    }

    /// The rate, and the momentum when the schedule moves it, of step `step` of epoch `epoch`, both counted from 0 and 1.
    fn at(&self, epoch: usize, step: usize) -> Result<(f64, Option<f64>), MathError> {
        let s = self.settings;
        match s.schedule.as_str() {
            "LtsPlateau" => Ok((self.rate, None)),
            "LtsOneCycle" => {
                // OneCycleLR with two parts and cosines: the first ends at the step pct_start · total − 1
                let cos = |start: f64, end: f64, part: f64| {
                    end + (start - end) / 2.0 * ((std::f64::consts::PI * part).cos() + 1.0)
                };
                let max = s.learning_rate;
                let initial = max / s.div_factor;
                let min = initial / s.final_div_factor;
                let first_end = s.pct_start * self.total as f64 - 1.0;
                let last_end = self.total as f64 - 1.0;
                let k = step as f64;
                let (rate, momentum) = if k <= first_end {
                    let part = k / first_end;
                    (cos(initial, max, part), cos(s.max_momentum, s.base_momentum, part))
                } else {
                    let part = (k - first_end) / (last_end - first_end);
                    (cos(max, min, part), cos(s.base_momentum, s.max_momentum, part))
                };
                Ok((rate, s.cycle_momentum.then_some(momentum)))
            }
            _ => Ok((s.rate(epoch)?, None)),
        }
    }

    /// After an epoch, with the loss on all the data: ReduceLROnPlateau's `step(loss)`, mode min, threshold relative.
    fn after_epoch(&mut self, loss: f64) {
        let s = self.settings;
        if s.schedule != "LtsPlateau" {
            return;
        }
        if self.best == f64::INFINITY || loss < self.best - s.threshold * self.best.abs() {
            self.best = loss;
            self.bad = 0;
        } else {
            self.bad += 1;
        }
        if self.resting > 0 {
            self.resting -= 1;
            self.bad = 0;
        }
        if self.bad > s.patience {
            let cut = (self.rate * s.gamma).max(s.lr_min);
            if self.rate - cut > 1e-8 {
                self.rate = cut;
            }
            self.resting = s.cooldown;
            self.bad = 0;
        }
    }
}

fn torch_error(e: &TchError, record: &str) -> MathError {
    MathError::at(Text::from(format!("LibTorch: {e}")), record)
}

/// The examples: the set of `over`, how many they are, and the axes over it of each datum, by record.
struct Examples {
    set: String,
    name: String,
    count: usize,
    axes: HashMap<String, Vec<i64>>,
}

/// The values the loss reads on a batch: the coefficients, the data cut to its rows and the others whole.
fn values_on(
    held: &HashMap<String, Tensor>,
    coefficients: &[(String, Tensor)],
    examples: Option<&Examples>,
    rows: Option<&Tensor>,
) -> Result<HashMap<String, Tensor>, MathError> {
    let mut out: HashMap<String, Tensor> = coefficients
        .iter()
        .map(|(r, t)| (r.clone(), t.shallow_clone()))
        .collect();
    for (record, t) in held {
        let mut value = t.shallow_clone();
        if let (Some(rows), Some(axes)) = (rows, examples.and_then(|e| e.axes.get(record))) {
            for axis in axes {
                value = value.f_index_select(*axis, rows).map_err(|e| torch_error(&e, record))?;
            }
        }
        out.insert(record.clone(), value);
    }
    Ok(out)
}

fn loss_on(
    view: &ModelView<'_>,
    kind: Kind,
    objective: (&OperandRef, &str),
    values: HashMap<String, Tensor>,
    training: bool,
) -> Result<Tensor, MathError> {
    let mut ev = TorchEval::new(view, kind);
    ev.training = training;
    ev.arguments = values;
    let (expression, id) = objective;
    let loss = ev.operand(expression)?;
    if loss.numel() != 1 {
        return Err(MathError::coded(
            "E014",
            Text::from(format!(
                "Transformation {id}: the objective is not a scalar, shape {:?}",
                loss.size()
            )),
            id,
        ));
    }
    loss.f_reshape([0i64; 0].as_slice()).map_err(|e| torch_error(&e, id))
}

fn number(t: &Tensor, record: &str) -> Result<f64, MathError> {
    t.f_double_value(&[]).map_err(|e| torch_error(&e, record))
}

fn refused(what: String, record: &str) -> MathError {
    MathError::coded("E013", Text::from(what), record)
}

/// What a training does not take (8.14): constraints, bounds, whole unknowns.
fn check(problem: &Problem<'_, '_>) -> Result<(), MathError> {
    if let Some(c) = problem.constraints.iter().chain(&problem.globals).next() {
        return Err(refused(
            format!("Transformation {c}: a training takes no constraint, put it in the loss"),
            c,
        ));
    }
    for u in &problem.unknowns {
        if problem.domains.get(u.offset).is_some_and(|d| *d != Domain::Continuous) {
            return Err(refused(
                format!("`{}` is a whole number: a training finds real ones", u.name),
                &u.record,
            ));
        }
        if problem
            .bounds
            .get(u.offset)
            .is_some_and(|(lo, hi)| lo.is_finite() || hi.is_finite())
        {
            return Err(refused(
                format!(
                    "`{0}` has a bound: a training takes none, write it in the mathematics ({0} = e^s)",
                    u.name
                ),
                &u.record,
            ));
        }
    }
    Ok(())
}

fn examples(view: &ModelView<'_>) -> Result<Option<Examples>, MathError> {
    let Some(set) = view.linked("MmdpTrainingData", "indexEnumTypeId").into_iter().next() else {
        return Ok(None);
    };
    let name = view.set_name(&set);
    let count = match view.set_members(&set) {
        Some(m) if !m.is_empty() => m.len(),
        _ => {
            return Err(MathError::coded(
                "E001",
                Text::from(format!(
                    "set {name} has no members: give them in the where or in the inputs"
                )),
                &set,
            ));
        }
    };
    let mut axes = HashMap::new();
    for s in view.symbols().filter(|s| s.kind == SymbolKind::Array) {
        let over: Vec<i64> = view
            .axis_sets(&s.record)
            .iter()
            .enumerate()
            .filter(|(_, a)| a.as_deref() == Some(set.as_str()))
            .map(|(i, _)| i as i64)
            .collect();
        if !over.is_empty() {
            axes.insert(s.record.clone(), over);
        }
    }
    Ok(Some(Examples { set, name, count, axes }))
}

/// Trains the model of `view` and returns its unknowns, `objective` and the computed symbols of `outputs`.
pub fn train(
    ir: &MathIr,
    view: &ModelView<'_>,
    defaults: &BTreeMap<String, f64>,
    inputs: &Inputs,
    outputs: &[String],
) -> Result<Trained, MathError> {
    let settings = Settings::of(view)?;
    let kind = run_kind(ir)?;
    let problem = Problem::new(view)?;
    check(&problem)?;
    let (sense, id) = problem
        .objective
        .clone()
        .ok_or_else(|| MathError::at(Text::from("the model has no objective".to_string()), &view.def_id))?;
    if sense == Sense::Find {
        return Err(MathError::coded(
            "E013",
            math_engines::text!("a training minimizes a loss, and `find` has none (Language.md 8.5)"),
            &id,
        ));
    }
    let expression = view
        .operands(&id)
        .iter()
        .find(|o| o.role == "TotSingle")
        .cloned()
        .ok_or_else(|| MathError::at(Text::from("objective without an expression".to_string()), &id))?;
    let objective = (&expression, id.as_str());
    let examples = examples(view)?;

    // the data, once; one without a value is missing only where the loss reads it
    let mut held = HashMap::new();
    for s in view.symbols().filter(|s| s.kind == SymbolKind::Array) {
        if let Ok(v) = view.array_value(&s.entity, &s.record) {
            let t = to_torch(&v)
                .and_then(|t| t.f_to_kind(kind))
                .map_err(|e| torch_error(&e, &s.record))?;
            held.insert(s.record.clone(), t);
        }
    }

    let start = problem.start()?;
    let store = VarStore::new(Device::Cpu);
    let mut coefficients = Vec::new();
    for (n, u) in problem.unknowns.iter().enumerate() {
        let size: usize = u.shape.iter().product();
        let value = TensorData {
            shape: u.shape.clone(),
            data: start[u.offset..u.offset + size].to_vec(),
            imaginary: None,
        };
        let t = to_torch(&value)
            .and_then(|t| t.f_to_kind(kind))
            .map_err(|e| torch_error(&e, &u.record))?;
        coefficients.push((u.record.clone(), store.root().add(&format!("u{n}"), t, true)));
    }
    let mut optimizer = settings.build(&store)?;

    // the model with a batch in the place of the set of the examples, one view for each size of a batch. The members of
    // a batch have names of their own: an element at a fixed member of the set is E005, never the row of a batch
    let size = examples.as_ref().map(|e| settings.batch.min(e.count));
    let mut views: HashMap<usize, ModelView<'_>> = HashMap::new();
    if let (Some(e), Some(size)) = (&examples, size) {
        let sizes = [size, e.count % size];
        for b in sizes.into_iter().filter(|b| *b > 0) {
            let mut cut = ModelView::new(ir, Some(&view.model_id))?;
            cut.set_defaults(defaults.iter().map(|(k, v)| (k.clone(), *v)).collect());
            let mut given = inputs.clone();
            given
                .tensors
                .retain(|name, _| name != &e.name && view.symbol(name).is_none_or(|s| !e.axes.contains_key(&s.record)));
            given
                .sets
                .insert(e.name.clone(), (1..=b).map(|k| format!("row {k} of a batch")).collect());
            cut.bind_inputs(&given)?;
            views.insert(b, cut);
        }
    }

    let whole = || values_on(&held, &coefficients, None, None);
    let loss_of_all = || tch::no_grad(|| number(&loss_on(view, kind, objective, whole()?, false)?, &id));
    let before = loss_of_all()?;
    tch::manual_seed(settings.seed);
    let mut steps = 0usize;
    let mut curve = Vec::with_capacity(settings.epochs);
    let per_epoch = match (&examples, size) {
        (Some(e), Some(size)) => e.count.div_ceil(size),
        _ => 1,
    };
    let mut schedule = Schedule::new(&settings, per_epoch)?;
    for epoch in 1..=settings.epochs {
        let mut rate = settings.learning_rate;
        let batches: Vec<Option<Tensor>> = match (&examples, size) {
            (Some(e), Some(size)) => {
                let n = e.count as i64;
                let order = match settings.shuffle {
                    true => Tensor::f_randperm(n, (Kind::Int64, Device::Cpu)),
                    false => Tensor::f_arange(n, (Kind::Int64, Device::Cpu)),
                };
                order
                    .and_then(|o| o.f_split(size as i64, 0))
                    .map_err(|e2| torch_error(&e2, &e.set))?
                    .into_iter()
                    .map(Some)
                    .collect()
            }
            _ => vec![None],
        };
        for rows in &batches {
            let (at, momentum) = schedule.at(epoch, steps)?;
            rate = at;
            optimizer.set_lr(rate);
            if let Some(m) = momentum {
                optimizer.set_momentum(m);
            }
            steps += 1;
            let view = rows.as_ref().and_then(|r| views.get(&r.numel())).unwrap_or(view);
            let values = values_on(&held, &coefficients, examples.as_ref(), rows.as_ref())?;
            let loss = loss_on(view, kind, objective, values, true)?;
            let value = number(&loss, &id)?;
            if !value.is_finite() {
                return Err(not_finite(&id, steps, epoch));
            }
            let loss = match sense {
                Sense::Minimize | Sense::Find => loss,
                Sense::Maximize => loss.f_neg().map_err(|e| torch_error(&e, &id))?,
            };
            let no_effect = |name: &str, record: &str| {
                MathError::coded(
                    "E032",
                    Text::from(format!(
                        "the loss does not depend on `{name}` through operations that have a gradient"
                    )),
                    record,
                )
            };
            if !loss.requires_grad() {
                let u = &problem.unknowns[0];
                return Err(no_effect(&u.name, &u.record));
            }
            optimizer.zero_grad();
            loss.f_backward().map_err(|e| torch_error(&e, &id))?;
            if steps == 1 {
                for (u, (_, t)) in problem.unknowns.iter().zip(&coefficients) {
                    if !t.grad().defined() {
                        return Err(no_effect(&u.name, &u.record));
                    }
                }
            }
            // the gradient held by element, then as a whole, as clip_grad_value_ and clip_grad_norm_
            if settings.clip_value > 0.0 {
                optimizer.clip_grad_value(settings.clip_value);
            }
            if settings.clip_norm > 0.0 {
                optimizer.clip_grad_norm(settings.clip_norm);
            }
            optimizer.step();
        }
        // the loss of the coefficients the epoch ends with, without dropout; it draws nothing
        let loss = loss_of_all()?;
        if !loss.is_finite() {
            return Err(not_finite(&id, steps, epoch));
        }
        curve.push([epoch as f64, loss, rate]);
        let minimized = match sense {
            Sense::Minimize | Sense::Find => loss,
            Sense::Maximize => -loss,
        };
        schedule.after_epoch(minimized);
    }
    let after = match curve.last() {
        Some(last) => last[1],
        None => loss_of_all()?,
    };

    let mut tensors = BTreeMap::new();
    tensors.insert(
        "objective".to_string(),
        TensorData {
            shape: Vec::new(),
            data: vec![after],
            imaginary: None,
        },
    );
    for (u, (record, t)) in problem.unknowns.iter().zip(&coefficients) {
        tensors.insert(
            u.name.clone(),
            from_torch(&t.detach()).map_err(|e| torch_error(&e, record))?,
        );
    }
    tch::no_grad(|| -> Result<(), MathError> {
        let mut ev = TorchEval::new(view, kind);
        ev.arguments = whole()?;
        for name in outputs {
            if !tensors.contains_key(name) {
                tensors.insert(name.clone(), ev.symbol(name)?);
            }
        }
        Ok(())
    })?;

    let mut messages = vec![match (&examples, size) {
        (Some(e), Some(size)) => format!(
            "training: {} epochs over the {} members of {} in batches of {size}, {steps} steps",
            settings.epochs, e.count, e.name
        ),
        _ => format!("training: {steps} steps on all the data"),
    }];
    messages.push(format!("loss before {before:.6e}, after {after:.6e}"));
    if let (Some(first), Some(last), false) = (curve.first(), curve.last(), settings.schedule == "LtsConstant") {
        messages.push(format!("learning rate from {:.6e} to {:.6e}", first[2], last[2]));
    }
    let named = problem.started();
    let at_zero: Vec<&str> = problem
        .unknowns
        .iter()
        .filter(|u| !named.contains(&u.name))
        .map(|u| u.name.as_str())
        .collect();
    if !at_zero.is_empty() {
        messages.push(format!("started from 0: {}", at_zero.join(", ")));
    }
    let measures = BTreeMap::from([
        ("epochs".to_string(), settings.epochs as f64),
        ("totalBatches".to_string(), steps as f64),
        ("trainLossFinal".to_string(), after),
        ("paramCount".to_string(), problem.n as f64),
    ]);
    Ok(Trained {
        tensors,
        messages,
        measures,
        curve,
    })
}

fn not_finite(id: &str, step: usize, epoch: usize) -> MathError {
    MathError::coded(
        "E032",
        Text::from(format!(
            "the loss is not finite at step {step} of epoch {epoch}: a smaller EngineLearningRate may help"
        )),
        id,
    )
}
