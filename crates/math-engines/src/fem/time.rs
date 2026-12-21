//! Fields that change with the time (Language.md 8.15): `K₂ ü + K₁ u̇ + K₀ u = b(t)` for the free values, in steps of a
//! diagonally implicit Runge–Kutta method.
//!
//! At a stage u̇ = (u − Y)/g and ü = (u̇ − W)/g, with g = γh and Y, W the parts of u and u̇ that the stages before give:
//! what is left is one system `(K₂/g² + K₁/g + K₀) u = …`, the same for each stage of a step.

use super::*;
use crate::faer_provider::Factor;

/// Alexander's method of order 3, L-stable, whose last stage is the end of the step.
const GAMMA: f64 = 0.435_866_521_508_459;
const STAGES: usize = 3;
const ORDER: i32 = 3;

fn tableau() -> ([[f64; STAGES]; STAGES], [f64; STAGES]) {
    let g = GAMMA;
    let b = [
        (-6.0 * g * g + 16.0 * g - 1.0) / 4.0,
        (6.0 * g * g - 20.0 * g + 5.0) / 4.0,
    ];
    let middle = (1.0 + g) / 2.0;
    ([[g, 0.0, 0.0], [middle - g, g, 0.0], [b[0], b[1], g]], [g, middle, 1.0])
}

/// The highest derivative with respect to the time that a form can have.
pub(super) const DERIVATIVES: usize = 2;
/// A step is the interval between two samples halved this many times at most.
const HALVES: u32 = 40;
/// The step from the start that finds the fields without a derivative, as a share of the interval.
const FIRST: f64 = 1e-3;
/// The factors kept, for steps that go up and down.
const FACTORS: usize = 3;

type Elements = Vec<(usize, usize, f64)>;

/// The integrals of the form: the rows are the free values, the columns all of them; the load is what goes on the right.
#[derive(Clone)]
struct Parts {
    elements: [Elements; DERIVATIVES + 1],
    load: Vec<f64>,
}

/// u and u̇ at a time.
#[derive(Clone)]
struct State {
    u: Vec<f64>,
    rate: Vec<f64>,
}

/// What does not change from a step to the next.
struct March {
    unknowns: Vec<Unknown>,
    /// The first variable of the test functions in a form.
    tests: usize,
    found: usize,
    size: usize,
    /// The highest derivative of each unknown.
    orders: Vec<usize>,
    free: Vec<usize>,
    count: usize,
    fixed: Vec<Option<f64>>,
    /// Whether the values given, and the integrals, change with the time.
    given_change: bool,
    form_changes: bool,
    still: Parts,
    factors: BTreeMap<u32, Factor>,
    factored: usize,
}

impl Fem<'_, '_> {
    /// The record of the field under a derivative with respect to the time, and its order.
    pub(super) fn rate_of(&self, id: &str) -> Option<(&str, usize)> {
        if self.kind(id) != "TtTimeDerivative" {
            return None;
        }
        self.view.operands(id).iter().find_map(|o| match &o.operand {
            Operand::Transformation(t) if self.kind(t) == "TtFieldValue" => Some((self.field_of(t).ok()?, 1)),
            Operand::Transformation(t) => self.rate_of(t).map(|(r, k)| (r, k + 1)),
            _ => None,
        })
    }

    /// The highest derivative of a field in the equations.
    pub(super) fn order_of(&self, record: &str) -> Result<usize, MathError> {
        let mut highest = 0;
        for id in self.view.topological(&self.links.equations)? {
            if let Some((r, k)) = self.rate_of(&id)
                && r == record
            {
                if k > DERIVATIVES {
                    let msg = text!("a field has two derivatives with respect to the time at most in a weak form");
                    return Err(MathError::coded("E033", msg, &id));
                }
                highest = highest.max(k);
            }
        }
        Ok(highest)
    }

    /// Finds the fields from the start of the interval of `t` to its end; what was done, in words.
    pub(super) fn march(
        &mut self,
        unknowns: Vec<Unknown>,
        tests: usize,
        found: usize,
        size: usize,
    ) -> Result<String, MathError> {
        let default = |d: &str| {
            self.view
                .default_of(d)
                .ok_or_else(|| MathError::new(text!("the seed gives no default for ${parameter}", parameter = d)))
        };
        let (tolerance, samples) = (default("FemTimeTolerance")?, default("FemSampleCount")?);
        if !(tolerance > 0.0) || !(samples >= 2.0) || samples.fract() != 0.0 {
            return Err(MathError::at(
                text!("FemTimeTolerance is a number above 0 and FemSampleCount a whole number from 2"),
                &self.view.model_id,
            ));
        }
        if samples * size as f64 * 8.0 > self.budget.max_tensor_bytes as f64 {
            return Err(MathError::new(text!(
                "the fields at every time take ${bytes} bytes, over the ${limit} of max-tensor-bytes: ask for fewer times (FemSampleCount)",
                bytes = samples * size as f64 * 8.0,
                limit = self.budget.max_tensor_bytes
            )));
        }
        let (record, t0, t1) = self.view.time_interval()?;
        let orders = unknowns[..found]
            .iter()
            .map(|u| self.order_of(&u.record))
            .collect::<Result<Vec<_>, _>>()?;
        self.time = Some((record.clone(), t0));
        let fixed = self.fixed(&unknowns, size)?;
        let (free, count) = numbered(&fixed);
        let reads_time = |id: &String| self.view.reads(id).contains(&record);
        let mut m = March {
            given_change: self.links.given.iter().any(|(id, _)| reads_time(id)),
            form_changes: self.links.equations.iter().any(reads_time),
            unknowns,
            tests,
            found,
            size,
            orders,
            free,
            count,
            fixed,
            still: Parts {
                elements: Default::default(),
                load: Vec::new(),
            },
            factors: BTreeMap::new(),
            factored: 0,
        };
        m.still = self.integrals(&m, Which::Still)?;
        let mut state = self.start(&m)?;
        if m.orders.contains(&0) {
            self.follow(&mut m, t0, (t1 - t0) * FIRST, &mut state)?;
        }
        let mut largest = vec![[0.0f64; 2]; m.found];
        errors(&m, &state, &state, &mut largest);
        self.keep(&m, t0, &state);

        let intervals = samples as usize - 1;
        let step = (t1 - t0) / intervals as f64;
        let whole = 1u64 << HALVES;
        let mut level = 0u32;
        let (mut steps, mut shortest) = (0usize, 0u32);
        for i in 0..intervals {
            let from = t0 + step * i as f64;
            let mut at = 0u64;
            while at < whole {
                let long = whole >> level;
                let t = from + step * (at as f64 / whole as f64);
                let once = self.step(&mut m, t, step, level, &state)?;
                let half = self.step(&mut m, t, step, level + 1, &state)?;
                let middle = t + step * 0.5f64.powi(level as i32 + 1);
                let twice = self.step(&mut m, middle, step, level + 1, &half)?;
                let mut sizes = largest.clone();
                let error = errors(&m, &twice, &once, &mut sizes) / (2f64.powi(ORDER) - 1.0);
                // `!(… ≤ …)`: a step that is not a number is too long
                if !(error <= tolerance) {
                    level += 1;
                    if level >= HALVES {
                        return Err(MathError::coded(
                            "E033",
                            text!(
                                "the steps in time become too short at t = ${time}: the field changes there at once, or without end",
                                time = t
                            ),
                            &record,
                        ));
                    }
                    continue;
                }
                (state, largest) = (twice, sizes);
                at += long;
                steps += 1;
                shortest = shortest.max(level);
                // twice the step has sixteen times the error
                if error < tolerance / 32.0 && level > 0 && at.is_multiple_of(2 * long) {
                    level -= 1;
                }
            }
            let end = if i + 1 == intervals {
                t1
            } else {
                t0 + step * (i + 1) as f64
            };
            self.keep(&m, end, &state);
        }
        self.known.retain(|r, _| !m.unknowns.iter().any(|u| u.record == *r));
        Ok(format!(
            "finite elements: {} cells, {size} values, {count} of them unknown; {steps} steps in time, the shortest {:e}, {} factors",
            self.mesh.count(),
            step * 0.5f64.powi(shortest as i32),
            m.factored
        ))
    }

    /// The fields without a derivative at the start, which nothing gives: those of a very short step from it.
    fn follow(&mut self, m: &mut March, t: f64, g: f64, state: &mut State) -> Result<(), MathError> {
        let after = self.stage(m, t + g, g, u32::MAX, &state.u, &state.rate)?;
        m.factors.remove(&u32::MAX);
        if let Some(time) = &mut self.time {
            time.1 = t;
        }
        for (u, _) in m.unknowns.iter().zip(&m.orders).filter(|(_, order)| **order == 0) {
            let of = u.offset..u.offset + self.spaces[&u.space].size(self.mesh.dimension);
            state.u[of.clone()].copy_from_slice(&after[of]);
        }
        Ok(())
    }

    /// The fields at a time that is asked for.
    fn keep(&mut self, m: &March, t: f64, state: &State) {
        let d = self.mesh.dimension;
        let field = |u: &Unknown| {
            let space = &self.spaces[&u.space];
            let data = state.u[u.offset..u.offset + space.size(d)].to_vec();
            let shape = space.shape(d);
            (
                u.record.clone(),
                TensorData {
                    shape,
                    data,
                    imaginary: None,
                },
            )
        };
        self.samples
            .push((t, m.unknowns[..m.found].iter().map(field).collect()));
    }

    /// The integrals that change with the time, at the time of `self`, or those that do not.
    fn integrals(&self, m: &March, which: Which) -> Result<Parts, MathError> {
        let mut system = System {
            fixed: m.fixed.clone(),
            free: m.free.clone(),
            rhs: vec![0.0; m.count],
            elements: Vec::new(),
            limit: self.budget.max_tensor_bytes,
            whole: true,
        };
        self.assemble(&mut m.unknowns.clone(), m.tests, m.found, &mut system, which)?;
        let mut elements: [Elements; DERIVATIVES + 1] = Default::default();
        for (i, j, v) in system.merged(true)? {
            elements[j / m.size].push((i, j % m.size, v));
        }
        Ok(Parts {
            elements,
            load: system.rhs,
        })
    }

    /// The state that `u = g at t = t₀` gives, with the values given on the boundary where there are some.
    fn start(&self, m: &March) -> Result<State, MathError> {
        let mut given = [vec![None; m.size], vec![None; m.size]];
        for id in &self.links.start {
            let ops = self.view.operands(id);
            let left = ops.iter().find(|o| o.role.starts_with("TotLeft")).map(|o| &o.operand);
            let (record, rate) = match left {
                Some(Operand::Vector(r) | Operand::Matrix(r)) => (r.as_str(), 0),
                Some(Operand::Transformation(t)) => self
                    .rate_of(t)
                    .filter(|(_, k)| *k == 1)
                    .ok_or_else(|| MathError::at("a value at the start is of a field or of its derivative", id))?,
                _ => return Err(MathError::at("a condition without its field", id)),
            };
            let Some(u) = m.unknowns[..m.found].iter().find(|u| u.record == record) else {
                continue;
            };
            let nodes: Vec<usize> = (0..self.spaces[&u.space].nodes.points.len() / self.mesh.dimension).collect();
            self.set_given(id, u, &nodes, &mut given[rate])?;
        }
        for (u, order) in m.unknowns.iter().zip(&m.orders) {
            let of = u.offset..u.offset + self.spaces[&u.space].size(self.mesh.dimension);
            let name = || {
                self.view
                    .symbol_of_record(&u.record)
                    .map_or(u.record.clone(), |s| s.name.clone())
            };
            let missing = |k: usize| given[k][of.clone()].iter().any(Option::is_none);
            let message = match order {
                0 => continue,
                _ if missing(0) => text!(
                    "the field `${name}` has no value at the start: write `${name} = … at t = ${time}`",
                    name = name(),
                    time = self.time.as_ref().map_or(0.0, |t| t.1)
                ),
                2 if missing(1) => text!(
                    "the second derivative of `${name}` asks for its first at the start: write `∂${name}/∂t = … at t = ${time}`",
                    name = name(),
                    time = self.time.as_ref().map_or(0.0, |t| t.1)
                ),
                _ => continue,
            };
            return Err(MathError::coded("E033", message, &u.record));
        }
        let [u, rate] = given.map(|v| v.into_iter().map(|x| x.unwrap_or(0.0)).collect::<Vec<f64>>());
        let u = u.iter().zip(&m.fixed).map(|(x, f)| f.unwrap_or(*x)).collect();
        Ok(State { u, rate })
    }

    /// The state after a step of `interval / 2^level` from `t`.
    fn step(&mut self, m: &mut March, t: f64, interval: f64, level: u32, from: &State) -> Result<State, MathError> {
        let h = interval * 0.5f64.powi(level as i32);
        let (a, c) = tableau();
        let g = GAMMA * h;
        let mut rates: Vec<Vec<f64>> = Vec::with_capacity(STAGES);
        let mut seconds: Vec<Vec<f64>> = Vec::with_capacity(STAGES);
        let mut u = Vec::new();
        for s in 0..STAGES {
            let before = |start: &[f64], slopes: &[Vec<f64>]| -> Vec<f64> {
                let mut out = start.to_vec();
                for (k, slope) in slopes.iter().enumerate() {
                    out.iter_mut().zip(slope).for_each(|(x, v)| *x += h * a[s][k] * v);
                }
                out
            };
            let (y, w) = (before(&from.u, &rates), before(&from.rate, &seconds));
            u = self.stage(m, t + c[s] * h, g, level, &y, &w)?;
            let rate: Vec<f64> = u.iter().zip(&y).map(|(u, y)| (u - y) / g).collect();
            seconds.push(rate.iter().zip(&w).map(|(v, w)| (v - w) / g).collect());
            rates.push(rate);
        }
        Ok(State {
            u,
            rate: rates.pop().unwrap_or_default(),
        })
    }

    /// The solution of the system of a stage: u at the time `t`.
    fn stage(
        &mut self,
        m: &mut March,
        t: f64,
        g: f64,
        level: u32,
        y: &[f64],
        w: &[f64],
    ) -> Result<Vec<f64>, MathError> {
        self.budget.check()?;
        if let Some(time) = &mut self.time {
            time.1 = t;
        }
        if m.given_change {
            m.fixed = self.fixed(&m.unknowns[..m.found], m.size)?;
        }
        let changing = if m.form_changes {
            Some(self.integrals(m, Which::Changing)?)
        } else {
            None
        };
        let new_matrix = changing
            .as_ref()
            .is_some_and(|p| p.elements.iter().any(|e| !e.is_empty()));
        let weights = [1.0, 1.0 / g, 1.0 / (g * g)];
        let mut b = m.still.load.clone();
        for part in [Some(&m.still), changing.as_ref()].into_iter().flatten() {
            if !std::ptr::eq(part, &m.still) {
                b.iter_mut().zip(&part.load).for_each(|(b, l)| *b += l);
            }
            for (k, elements) in part.elements.iter().enumerate() {
                for (i, j, v) in elements {
                    // the parts of the stages before, and the values given
                    let known = match k {
                        0 => 0.0,
                        1 => y[*j] / g,
                        _ => y[*j] / (g * g) + w[*j] / g,
                    };
                    b[*i] += v * (known - m.fixed[*j].map_or(0.0, |f| f * weights[k]));
                }
            }
        }
        let values = if m.count == 0 {
            Vec::new()
        } else if new_matrix {
            let factor = self.factor(m, changing.as_ref(), &weights)?;
            m.factored += 1;
            factor.solve(&b)
        } else {
            if !m.factors.contains_key(&level) {
                if m.factors.len() >= FACTORS {
                    let farthest = m.factors.keys().copied().max_by_key(|k| k.abs_diff(level));
                    farthest.and_then(|k| m.factors.remove(&k));
                }
                let factor = self.factor(m, None, &weights)?;
                m.factored += 1;
                m.factors.insert(level, factor);
            }
            m.factors[&level].solve(&b)
        };
        Ok(m.fixed
            .iter()
            .zip(&m.free)
            .map(|(f, k)| f.unwrap_or_else(|| values[*k]))
            .collect())
    }

    /// The factor of `K₀ + K₁/g + K₂/g²`.
    fn factor(
        &self,
        m: &March,
        changing: Option<&Parts>,
        weights: &[f64; DERIVATIVES + 1],
    ) -> Result<Factor, MathError> {
        let mut system = System {
            fixed: Vec::new(),
            free: Vec::new(),
            rhs: Vec::new(),
            elements: Vec::new(),
            limit: self.budget.max_tensor_bytes,
            whole: false,
        };
        for part in [Some(&m.still), changing].into_iter().flatten() {
            for (elements, weight) in part.elements.iter().zip(weights) {
                let inside = elements.iter().filter(|(_, j, _)| m.fixed[*j].is_none());
                system
                    .elements
                    .extend(inside.map(|(i, j, v)| (*i, m.free[*j], v * weight)));
            }
        }
        self.factored(m.count, &system.merged(true)?)
    }
}

/// The largest error among the unknowns that have a derivative, as a share of the largest size they have had: the
/// difference of two states, by its mean square over the values. `largest` takes the sizes of the first.
fn errors(m: &March, a: &State, b: &State, largest: &mut [[f64; 2]]) -> f64 {
    let mut worst = 0.0f64;
    for (k, u) in m.unknowns[..m.found].iter().enumerate() {
        let end = m.unknowns[..m.found].get(k + 1).map_or(m.size, |n| n.offset);
        let parts = [(&a.u, &b.u), (&a.rate, &b.rate)];
        for (part, (x, y)) in parts.into_iter().take(m.orders[k]).enumerate() {
            let (x, y) = (&x[u.offset..end], &y[u.offset..end]);
            let mean = |sum: f64| (sum / x.len().max(1) as f64).sqrt();
            let size = mean(x.iter().map(|v| v * v).sum());
            let apart = mean(x.iter().zip(y).map(|(v, w)| (v - w) * (v - w)).sum());
            largest[k][part] = largest[k][part].max(size);
            if apart != 0.0 {
                // a difference that is not a number stays the worst
                let share = apart / largest[k][part];
                worst = if share.is_nan() {
                    f64::INFINITY
                } else {
                    worst.max(share)
                };
            }
        }
    }
    worst
}
