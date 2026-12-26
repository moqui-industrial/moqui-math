//! Candle training loop (`MmsmCandleTraining`, F5): SGD (momentum), Adam, AdamW, LR schedules, gradient
//! clipping, batching with `over`, and `starting from` warm-start.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor, Var};

use crate::candle_provider::{CandleBackend, CandleEval, ce, from_candle, to_candle};
use crate::model::{ModelView, Operand, OperandRef, SymbolKind};
use crate::problem::{Domain, Problem, Sense};
use crate::{Inputs, MathError, Outputs, RunBudget, text};

fn shuffle_with_seed(slice: &mut [u32], state: &mut u64) {
    for i in (1..slice.len()).rev() {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z as usize) % (i + 1);
        slice.swap(i, j);
    }
}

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
    seed: u64,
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
        let missing = |key: &str| MathError::coded_free("E013", text!("Missing training setting ${key}", key));
        let number = |key: &str, alias: Option<&str>| -> Result<f64, MathError> {
            view.default_of_alias(key, alias)?.ok_or_else(|| missing(key))
        };
        let choice = |key: &str, alias: Option<&str>| -> Result<String, MathError> {
            view.choice_of_alias(key, alias)?.ok_or_else(|| missing(key))
        };
        Ok(Self {
            optimizer: choice("EngineOptimizer", Some("LibTorchOptimizer"))?,
            learning_rate: number("EngineLearningRate", None)?,
            weight_decay: number("EngineWeightDecay", None)?,
            momentum: number("EngineMomentum", Some("LibTorchMomentum"))?,
            beta1: number("EngineBeta1", None)?,
            beta2: number("EngineBeta2", None)?,
            eps: number("EngineEps", None)?,
            epochs: number("EngineEpochs", None)?.max(1.0) as usize,
            batch: (number("EngineBatchSize", None)?.max(1.0)) as usize,
            seed: number("EngineSeed", None)? as u64,
            shuffle: number("EngineShuffle", Some("LibTorchShuffle"))? != 0.0,
            schedule: choice("EngineLrSchedule", Some("LibTorchLrSchedule"))?,
            step_size: (number("EngineLrStepSize", Some("LibTorchLrStepSize"))?.max(1.0)) as usize,
            gamma: number("EngineLrGamma", Some("LibTorchLrGamma"))?,
            lr_min: number("EngineLrMin", Some("LibTorchLrMin"))?,
            patience: number("EngineLrPatience", Some("LibTorchLrPatience"))?.max(0.0) as usize,
            threshold: number("EngineLrThreshold", Some("LibTorchLrThreshold"))?,
            cooldown: number("EngineLrCooldown", Some("LibTorchLrCooldown"))?.max(0.0) as usize,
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
}

struct Schedule<'a> {
    settings: &'a Settings,
    rate: f64,
    best: f64,
    bad: usize,
    resting: usize,
    total_steps: usize,
    step_idx: usize,
}

impl<'a> Schedule<'a> {
    fn new(settings: &'a Settings, total_steps: usize) -> Self {
        Self {
            settings,
            rate: settings.learning_rate,
            best: f64::INFINITY,
            bad: 0,
            resting: 0,
            total_steps: total_steps.max(1),
            step_idx: 0,
        }
    }

    fn on_step(&mut self, epoch: usize) -> Result<(f64, Option<f64>), MathError> {
        self.step_idx += 1;
        let s = self.settings;
        let lr = s.learning_rate;
        let done = (epoch - 1) as f64;
        match s.schedule.as_str() {
            "LtsConstant" => Ok((lr, None)),
            "LtsStep" => Ok((lr * s.gamma.powf(((epoch - 1) / s.step_size) as f64), None)),
            "LtsExponential" => Ok((lr * s.gamma.powf(done), None)),
            "LtsCosine" => {
                let turn = std::f64::consts::PI * done / s.epochs as f64;
                Ok((s.lr_min + (lr - s.lr_min) * (1.0 + turn.cos()) / 2.0, None))
            }
            "LtsPlateau" => Ok((self.rate, None)),
            "LtsOneCycle" => {
                if !(s.div_factor > 0.0 && s.final_div_factor > 0.0) {
                    return Err(MathError::coded_free(
                        "E013",
                        text!("OneCycle requires EngineLrDivFactor > 0 and EngineLrFinalDivFactor > 0"),
                    ));
                }
                let first_end = s.pct_start * self.total_steps as f64 - 1.0;
                let last_end = self.total_steps as f64 - 1.0;
                if first_end <= 0.0 || first_end >= last_end {
                    return Err(MathError::coded_free(
                        "E013",
                        text!("OneCycle requires 0 < pct_start * total_steps - 1 < total_steps - 1"),
                    ));
                }
                let start = lr / s.div_factor;
                let end = start / s.final_div_factor;
                let cos = |a: f64, b: f64, p: f64| b + (a - b) * (1.0 + (std::f64::consts::PI * p).cos()) / 2.0;
                let k = (self.step_idx - 1) as f64;
                let (rate, mom) = if k <= first_end {
                    let part = k / first_end;
                    (cos(start, lr, part), cos(s.max_momentum, s.base_momentum, part))
                } else {
                    let part = (k - first_end) / (last_end - first_end);
                    (cos(lr, end, part), cos(s.base_momentum, s.max_momentum, part))
                };
                Ok((rate, s.cycle_momentum.then_some(mom)))
            }
            other => Err(MathError::coded_free(
                "E013",
                text!("Unsupported LR schedule ${other}", other),
            )),
        }
    }

    fn after_epoch(&mut self, loss: f64) {
        let s = self.settings;
        if s.schedule != "LtsPlateau" {
            return;
        }
        // R10: threshold relative to |best| so negative or maximized objectives behave consistently
        if self.best.is_infinite() || loss < self.best - s.threshold * self.best.abs().max(1e-12) {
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

struct Examples {
    count: usize,
    axes: HashMap<String, Vec<usize>>,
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
                text!("set ${name} has no members", name),
                &set,
            ));
        }
    };
    let mut axes = HashMap::new();
    for s in view.symbols().filter(|s| s.kind == SymbolKind::Array) {
        let over: Vec<usize> = view
            .axis_sets(&s.record)
            .iter()
            .enumerate()
            .filter(|(_, a)| a.as_deref() == Some(set.as_str()))
            .map(|(i, _)| i)
            .collect();
        if !over.is_empty() {
            axes.insert(s.record.clone(), over);
        }
    }
    Ok(Some(Examples { count, axes }))
}

struct OptimState {
    kind: String,
    v_sgd: Vec<Option<Tensor>>,
    m_adam: Vec<Option<Tensor>>,
    v_adam: Vec<Option<Tensor>>,
    t: usize,
}

impl OptimState {
    fn new(kind: String, n: usize) -> Self {
        Self {
            kind,
            v_sgd: vec![None; n],
            m_adam: vec![None; n],
            v_adam: vec![None; n],
            t: 0,
        }
    }

    fn step(
        &mut self,
        vars: &[Var],
        grads: &mut [Tensor],
        lr: f64,
        momentum: f64,
        s: &Settings,
    ) -> Result<(), MathError> {
        // Clipping
        if s.clip_value > 0.0 {
            for g in grads.iter_mut() {
                *g = g.clamp(-s.clip_value, s.clip_value).map_err(|e| ce(e, "clip_value"))?;
            }
        }
        if s.clip_norm > 0.0 {
            let mut sq_sum = 0.0_f64;
            for g in grads.iter() {
                let n2 = g
                    .sqr()
                    .and_then(|x| x.sum_all())
                    .and_then(|x| x.to_dtype(DType::F64))
                    .and_then(|x| x.to_scalar::<f64>())
                    .map_err(|e| ce(e, "clip_norm"))?;
                sq_sum += n2;
            }
            let total_norm = sq_sum.sqrt();
            if total_norm > s.clip_norm && total_norm > 0.0 {
                let scale = s.clip_norm / total_norm;
                for g in grads.iter_mut() {
                    *g = (g.clone() * scale).map_err(|e| ce(e, "clip_norm"))?;
                }
            }
        }

        self.t += 1;
        match self.kind.as_str() {
            "LtoSgd" => {
                for (i, (var, g)) in vars.iter().zip(grads.iter()).enumerate() {
                    let p = var.as_tensor();
                    let mut d = g.clone();
                    if s.weight_decay != 0.0 {
                        let wd = (p * s.weight_decay).map_err(|e| ce(e, "sgd_wd"))?;
                        d = d.broadcast_add(&wd).map_err(|e| ce(e, "sgd_wd"))?;
                    }
                    if momentum != 0.0 {
                        let buf = match &self.v_sgd[i] {
                            Some(prev) => (prev * momentum)
                                .and_then(|m| m.broadcast_add(&d))
                                .map_err(|e| ce(e, "sgd_mom"))?,
                            None => d.clone(),
                        };
                        self.v_sgd[i] = Some(buf.clone());
                        d = buf;
                    }
                    let update = (d * lr).map_err(|e| ce(e, "sgd_step"))?;
                    let next = p.broadcast_sub(&update).map_err(|e| ce(e, "sgd_step"))?;
                    var.set(&next).map_err(|e| ce(e, "sgd_set"))?;
                }
            }
            "LtoAdam" | "LtoAdamW" => {
                let decoupled = self.kind == "LtoAdamW";
                let bc1 = 1.0 - s.beta1.powi(self.t as i32);
                let bc2 = 1.0 - s.beta2.powi(self.t as i32);
                for (i, (var, g)) in vars.iter().zip(grads.iter()).enumerate() {
                    let mut p = var.as_tensor().clone();
                    let mut grad = g.clone();
                    if s.weight_decay != 0.0 {
                        if decoupled {
                            p = (p * (1.0 - lr * s.weight_decay)).map_err(|e| ce(e, "adamw_wd"))?;
                        } else {
                            let wd = (&p * s.weight_decay).map_err(|e| ce(e, "adam_wd"))?;
                            grad = grad.broadcast_add(&wd).map_err(|e| ce(e, "adam_wd"))?;
                        }
                    }
                    let m = match &self.m_adam[i] {
                        Some(prev) => ((prev * s.beta1).map_err(|e| ce(e, "adam_m"))?)
                            .broadcast_add(&((&grad * (1.0 - s.beta1)).map_err(|e| ce(e, "adam_m"))?))
                            .map_err(|e| ce(e, "adam_m"))?,
                        None => (&grad * (1.0 - s.beta1)).map_err(|e| ce(e, "adam_m"))?,
                    };
                    let v = match &self.v_adam[i] {
                        Some(prev) => ((prev * s.beta2).map_err(|e| ce(e, "adam_v"))?)
                            .broadcast_add(
                                &((grad.sqr().map_err(|e| ce(e, "adam_v"))?) * (1.0 - s.beta2))
                                    .map_err(|e| ce(e, "adam_v"))?,
                            )
                            .map_err(|e| ce(e, "adam_v"))?,
                        None => (grad.sqr().map_err(|e| ce(e, "adam_v"))? * (1.0 - s.beta2))
                            .map_err(|e| ce(e, "adam_v"))?,
                    };
                    self.m_adam[i] = Some(m.clone());
                    self.v_adam[i] = Some(v.clone());
                    let m_hat = (&m / bc1).map_err(|e| ce(e, "adam_hat"))?;
                    let v_hat = (&v / bc2).map_err(|e| ce(e, "adam_hat"))?;
                    let denom = (v_hat.sqrt().map_err(|e| ce(e, "adam_sqrt"))? + s.eps).map_err(|e| ce(e, "adam_eps"))?;
                    let step = ((m_hat / denom).map_err(|e| ce(e, "adam_div"))? * lr).map_err(|e| ce(e, "adam_lr"))?;
                    let next = p.broadcast_sub(&step).map_err(|e| ce(e, "adam_sub"))?;
                    var.set(&next).map_err(|e| ce(e, "adam_set"))?;
                }
            }
            other => {
                return Err(MathError::coded_free(
                    "E013",
                    text!("Unsupported optimizer ${other}", other),
                ));
            }
        }
        Ok(())
    }
}

pub(crate) fn train(
    view: &ModelView<'_>,
    _inputs: &Inputs,
    device: &Device,
    dtype: DType,
    backend: CandleBackend,
    budget: &RunBudget,
) -> Result<Outputs, MathError> {
    let settings = Settings::of(view)?;
    let problem = Problem::new(view)?;
    if !problem.constraints.is_empty() || !problem.globals.is_empty() {
        return Err(MathError::coded_free(
            "E013",
            text!("A training takes no constraints; put them in the loss"),
        ));
    }
    for u in &problem.unknowns {
        if problem.domains.get(u.offset).is_some_and(|d| *d != Domain::Continuous) {
            return Err(MathError::coded(
                "E013",
                text!("`${name}` is discrete; training requires continuous parameters", name = u.name),
                &u.record,
            ));
        }
    }
    let (obj_sense, obj_id) = problem
        .objective
        .as_ref()
        .ok_or_else(|| MathError::coded_free("E013", text!("Training model has no objective")))?;
    let sign = match obj_sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
        Sense::Find => {
            return Err(MathError::coded(
                "E013",
                text!("a training minimizes a loss, and `find` has none (Language.md 8.5)"),
                obj_id,
            ));
        }
    };

    let ex = examples(view)?;
    let mut held: HashMap<String, Tensor> = HashMap::new();
    for sym in view.symbols().filter(|s| s.kind == SymbolKind::Array) {
        if problem.unknowns.iter().any(|u| u.record == sym.record) {
            continue;
        }
        if let Ok(td) = view.array_value(&sym.entity, &sym.record) {
            held.insert(sym.record.clone(), to_candle(&td, device, dtype, &sym.record)?);
        }
    }

    let start = problem.start()?;
    let mut vars: Vec<Var> = Vec::with_capacity(problem.unknowns.len());
    let mut var_records: Vec<(String, String)> = Vec::with_capacity(problem.unknowns.len());
    for u in &problem.unknowns {
        let shape = u.shape.clone();
        let size: usize = shape.iter().product::<usize>().max(1);
        let slice = &start[u.offset..u.offset + size];
        let td = crate::tensor::TensorData::new(shape, slice.to_vec())
            .map_err(|m| MathError::at(m, &u.record))?;
        let init = to_candle(&td, device, dtype, &u.record)?;
        let var = Var::from_tensor(&init).map_err(|e| ce(e, &u.record))?;
        vars.push(var);
        var_records.push((u.name.clone(), u.record.clone()));
    }

    let batches_per_epoch = match &ex {
        Some(e) => e.count.div_ceil(settings.batch),
        None => 1,
    };
    let total_steps = settings.epochs * batches_per_epoch;
    let mut schedule = Schedule::new(&settings, total_steps);
    let mut optim = OptimState::new(settings.optimizer.clone(), vars.len());
    let mut rng_state = settings.seed;
    let mut curve = Vec::with_capacity(settings.epochs);
    let mut executed_batches = 0_usize;

    let obj_ref = OperandRef {
        index: 0,
        role: String::new(),
        operand: Operand::Transformation(obj_id.clone()),
    };

    // the loss on the rows `rows` (all of them for None), with the bytes the evaluation held
    let eval_loss_held = |rows: Option<&[u32]>, training: bool| -> Result<(Tensor, usize), MathError> {
        let mut ev = CandleEval::new(view, device, dtype, training);
        for ((_, rec), v) in var_records.iter().zip(vars.iter()) {
            // the loss of the epoch, which no step derives, keeps no graph of the derivative: only its value
            let t = if training { v.as_tensor().clone() } else { v.as_tensor().detach() };
            ev.arguments.insert(rec.clone(), t);
        }
        for (rec, t) in &held {
            let mut val = t.clone();
            if let (Some(idx_slice), Some(axes)) = (rows, ex.as_ref().and_then(|e| e.axes.get(rec))) {
                let idx_t = Tensor::from_slice(idx_slice, idx_slice.len(), device).map_err(|e| ce(e, rec))?;
                for &axis in axes {
                    val = val.index_select(&idx_t, axis).map_err(|e| ce(e, rec))?;
                }
            }
            ev.arguments.insert(rec.clone(), val);
        }
        let raw = ev.operand(&obj_ref)?;
        let held = ev.held_bytes();
        let loss = if sign < 0.0 { raw.neg().map_err(|e| ce(e, obj_id))? } else { raw };
        Ok((loss, held))
    };
    let eval_loss = |rows: Option<&[u32]>, training: bool| eval_loss_held(rows, training).map(|(t, _)| t);

    // the loss of each epoch is computed on all the examples at once (Language.md, The curve): before the first step,
    // the memory of that pass is estimated from the same pass on one batch, scaled to all the examples, and a run
    // whose estimate is beyond max-tensor-bytes is refused rather than stopped by the device at its first epoch
    if let Some(e) = ex.as_ref().filter(|e| settings.batch < e.count) {
        let rows: Vec<u32> = (0..settings.batch as u32).collect();
        let (_, batch_bytes) = eval_loss_held(Some(&rows), false)?;
        // the coefficients and the data without an axis of examples are the same in both passes; the rest grows with
        // the examples
        let bytes = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
        let fixed: usize = vars.iter().map(|v| bytes(v.as_tensor())).sum::<usize>()
            + held.iter().filter(|(rec, _)| !e.axes.contains_key(*rec)).map(|(_, t)| bytes(t)).sum::<usize>();
        let grows = batch_bytes.saturating_sub(fixed) as f64;
        let estimate = fixed as f64 + grows * e.count as f64 / rows.len() as f64;
        if estimate > budget.max_tensor_bytes as f64 {
            return Err(MathError::coded(
                "E013",
                text!(
                    "the loss of an epoch on all ${count} examples would hold about ${bytes} bytes (${held} on a batch of ${batch}), over the ${limit} of max-tensor-bytes",
                    count = e.count,
                    bytes = estimate.ceil() as u64,
                    held = batch_bytes,
                    batch = rows.len(),
                    limit = budget.max_tensor_bytes
                ),
                obj_id,
            ));
        }
    }

    let step_backward = |loss: &Tensor, step_num: usize, epoch_num: usize| -> Result<Vec<Tensor>, MathError> {
        let val = loss
            .to_dtype(DType::F64)
            .and_then(|t| t.to_scalar::<f64>())
            .map_err(|e| ce(e, obj_id))?;
        if !val.is_finite() {
            return Err(MathError::coded(
                "E032",
                text!("the loss is not finite at step ${step_num} of epoch ${epoch_num}", step_num, epoch_num),
                obj_id,
            ));
        }
        let grads_store = loss.backward().map_err(|e| ce(e, obj_id))?;
        let mut grads = Vec::with_capacity(vars.len());
        for ((name, rec), v) in var_records.iter().zip(vars.iter()) {
            match grads_store.get(v.as_tensor()) {
                Some(g) => grads.push(g.clone()),
                None if step_num == 1 => {
                    return Err(MathError::coded(
                        "E032",
                        text!("the loss does not depend on `${name}` through operations that have a gradient", name),
                        rec,
                    ));
                }
                None => grads.push(Tensor::zeros(v.dims(), dtype, device).map_err(|e| ce(e, "zero_grad"))?),
            }
        }
        Ok(grads)
    };

    for epoch in 1..=settings.epochs {
        let mut epoch_lr = settings.learning_rate;
        match &ex {
            Some(e) => {
                let mut order: Vec<u32> = (0..e.count as u32).collect();
                if settings.shuffle {
                    shuffle_with_seed(&mut order, &mut rng_state);
                }
                for chunk in order.chunks(settings.batch) {
                    budget.check()?;
                    let (lr, mom_opt) = schedule.on_step(epoch)?;
                    epoch_lr = lr;
                    executed_batches += 1;
                    let loss = eval_loss(Some(chunk), true)?;
                    let mut grads = step_backward(&loss, executed_batches, epoch)?;
                    optim.step(&vars, &mut grads, lr, mom_opt.unwrap_or(settings.momentum), &settings)?;
                }
            }
            None => {
                budget.check()?;
                let (lr, mom_opt) = schedule.on_step(epoch)?;
                epoch_lr = lr;
                executed_batches += 1;
                let loss = eval_loss(None, true)?;
                let mut grads = step_backward(&loss, executed_batches, epoch)?;
                optim.step(&vars, &mut grads, lr, mom_opt.unwrap_or(settings.momentum), &settings)?;
            }
        }
        let full_loss_t = eval_loss(None, false)?;
        let full_loss = full_loss_t
            .to_dtype(DType::F64)
            .and_then(|t| t.to_scalar::<f64>())
            .map_err(|e| ce(e, obj_id))?;
        if !full_loss.is_finite() {
            return Err(MathError::coded(
                "E032",
                text!("the loss is not finite at step ${executed_batches} of epoch ${epoch}", executed_batches, epoch),
                obj_id,
            ));
        }
        let obj_val = if sign < 0.0 { -full_loss } else { full_loss };
        curve.push([epoch as f64, obj_val, epoch_lr]);
        schedule.after_epoch(full_loss);
    }

    let mut out = Outputs::default();
    for ((name, rec), v) in var_records.iter().zip(vars.iter()) {
        out.tensors.insert(name.clone(), from_candle(v.as_tensor(), rec)?);
    }
    let final_obj = match curve.last() {
        Some(last) => last[1],
        None => {
            let fl = eval_loss(None, false)?
                .to_dtype(DType::F64)
                .and_then(|t| t.to_scalar::<f64>())
                .map_err(|e| ce(e, obj_id))?;
            if sign < 0.0 { -fl } else { fl }
        }
    };
    out.tensors.insert(
        "objective".to_string(),
        crate::tensor::TensorData::new(vec![], vec![final_obj])
            .map_err(|m| MathError::at(m, obj_id))?,
    );
    let mut ev_final = CandleEval::new(view, device, dtype, false);
    for ((_, rec), v) in var_records.iter().zip(vars.iter()) {
        ev_final.arguments.insert(rec.clone(), v.as_tensor().clone());
    }
    for (rec, t) in &held {
        ev_final.arguments.insert(rec.clone(), t.clone());
    }
    for sym in view.symbols().filter(|s| s.kind == SymbolKind::Computed) {
        if !out.tensors.contains_key(&sym.name)
            && let Ok(td) = ev_final.eval_symbol(&sym.name)
        {
            out.tensors.insert(sym.name.clone(), td);
        }
    }
    let param_count: usize = vars.iter().map(|v| v.as_tensor().elem_count()).sum();
    out.status = Some("Solved".to_string());
    out.measures.insert("epochs".to_string(), settings.epochs as f64);
    out.measures.insert("batches".to_string(), executed_batches as f64);
    out.measures.insert("totalBatches".to_string(), executed_batches as f64);
    out.measures.insert("paramCount".to_string(), param_count as f64);
    out.measures.insert("loss".to_string(), final_obj);
    out.measures.insert("trainLossFinal".to_string(), final_obj);
    if let Some([_, _, lr]) = curve.last() {
        out.measures.insert("learningRate".to_string(), *lr);
    }
    out.curve = curve;
    out.messages.push(format!(
        "engine=MmsmCandleTraining backend={} optimizer={} epochs={}",
        backend.label(),
        settings.optimizer,
        settings.epochs
    ));
    Ok(out)
}
