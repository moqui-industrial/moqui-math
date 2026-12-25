//! Operations of the Candle provider that Candle has no kernel for (ProviderCoverage.md, *Host steps*).
//!
//! Each one computes its values on the host, in `f64`, and goes back to the device of its operand: on a GPU this
//! is a copy there and back, written in the coverage manifest as `host_step`, never a silent change of engine. The
//! differentiable ones carry their derivative (`bwd`), built from Candle operations, so a training goes through
//! them; the others are integer or boolean results, whose derivative is 0 as in the reference executor.

use std::cell::RefCell;

use candle_core::{CpuStorage, CustomOp1, CustomOp2, DType, Device, Layout, Result, Shape, Tensor};

/// One read of values from the device to the host while a plan computes (Providers.md, *Host steps*): the
/// transformation and its type, and how many elements went to the host. On a GPU each is a copy to the host and
/// often one back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostRead {
    pub transformation: String,
    pub kind: String,
    pub elements: usize,
}

thread_local! {
    /// The transformation being computed, set by [`at`].
    static AT: RefCell<Option<(String, String)>> = const { RefCell::new(None) };
    /// The reads of this thread, when it records them.
    static LOG: RefCell<Option<Vec<HostRead>>> = const { RefCell::new(None) };
}

/// The transformation computed until the guard is dropped, the one before it then back.
pub struct At(Option<(String, String)>);

impl Drop for At {
    fn drop(&mut self) {
        let before = self.0.take();
        AT.with(|a| *a.borrow_mut() = before);
    }
}

/// Names the transformation `id` of type `kind` as the one whose host reads follow.
pub fn at(id: &str, kind: &str) -> At {
    At(AT.with(|a| a.borrow_mut().replace((id.to_string(), kind.to_string()))))
}

/// Whether this thread records its host reads.
pub fn recording() -> bool {
    LOG.with(|l| l.borrow().is_some())
}

/// Starts recording the host reads of this thread, from none.
pub fn start_recording() {
    LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
}

/// The host reads recorded by this thread, which stops recording.
pub fn take_recorded() -> Vec<HostRead> {
    LOG.with(|l| l.borrow_mut().take()).unwrap_or_default()
}

/// Adds reads made on another thread (the one a plan runs on) to those of this one, when it records.
pub fn extend_recorded(reads: Vec<HostRead>) {
    LOG.with(|l| {
        if let Some(v) = l.borrow_mut().as_mut() {
            v.extend(reads);
        }
    });
}

/// Records a read of `elements` values by the transformation being computed. A read outside every transformation
/// is not a host step: the results read at the end of a plan, a training's loss after each step.
fn note(elements: usize) {
    LOG.with(|l| {
        if let Some(v) = l.borrow_mut().as_mut()
            && let Some((transformation, kind)) = AT.with(|a| a.borrow().clone())
        {
            v.push(HostRead { transformation, kind, elements });
        }
    });
}

/// Records that the values of `x` are read on the host by a path that reads them itself (`from_candle`).
pub fn noted(x: &Tensor) {
    note(x.elem_count());
}

/// The values of `x` on the host, as `f64`, in row-major order. Every read of values in the middle of a plan goes
/// through here or [`read_u32`], so that it is recorded.
pub fn read(x: &Tensor) -> Result<Vec<f64>> {
    note(x.elem_count());
    x.to_dtype(DType::F64)?.flatten_all()?.to_vec1()
}

/// [`read`] of a tensor of positions.
pub fn read_u32(x: &Tensor) -> Result<Vec<u32>> {
    note(x.elem_count());
    x.flatten_all()?.to_vec1()
}

/// The values of a storage, in the order of its layout, as `f64`.
fn host_values(storage: &CpuStorage, layout: &Layout) -> Result<Vec<f64>> {
    let all: Vec<f64> = match storage {
        CpuStorage::F64(v) => v.clone(),
        CpuStorage::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
        _ => return Err(candle_core::Error::Msg("a host step computes with f32 or f64".into())),
    };
    // the operand is made contiguous before the step (on_host1, on_host2)
    match layout.contiguous_offsets() {
        Some((a, b)) => Ok(all[a..b].to_vec()),
        None => Err(candle_core::Error::Msg("a host step takes a contiguous operand".into())),
    }
}

/// A storage of the dtype of `like` holding `values`.
fn host_storage(like: &CpuStorage, values: Vec<f64>) -> CpuStorage {
    match like {
        CpuStorage::F32(_) => CpuStorage::F32(values.into_iter().map(|x| x as f32).collect()),
        _ => CpuStorage::F64(values),
    }
}

/// The elementary functions that Candle lacks, each with its derivative.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Elementary {
    Asin,
    Acos,
    Atan,
    Asinh,
    Acosh,
    Atanh,
    Expm1,
    Log1p,
}

impl Elementary {
    fn value(self, x: f64) -> f64 {
        match self {
            Self::Asin => x.asin(),
            Self::Acos => x.acos(),
            Self::Atan => x.atan(),
            Self::Asinh => x.asinh(),
            Self::Acosh => x.acosh(),
            Self::Atanh => x.atanh(),
            Self::Expm1 => x.exp_m1(),
            Self::Log1p => x.ln_1p(),
        }
    }

    /// f′(x), from Candle operations so that a second derivative goes on through it.
    fn derivative(self, x: &Tensor) -> Result<Tensor> {
        match self {
            // 1/√(1 − x²), −1/√(1 − x²)
            Self::Asin => x.sqr()?.affine(-1.0, 1.0)?.sqrt()?.recip(),
            Self::Acos => x.sqr()?.affine(-1.0, 1.0)?.sqrt()?.recip()?.neg(),
            // 1/(1 + x²)
            Self::Atan => x.sqr()?.affine(1.0, 1.0)?.recip(),
            // 1/√(x² + 1), 1/√(x² − 1), 1/(1 − x²)
            Self::Asinh => x.sqr()?.affine(1.0, 1.0)?.sqrt()?.recip(),
            Self::Acosh => x.sqr()?.affine(1.0, -1.0)?.sqrt()?.recip(),
            Self::Atanh => x.sqr()?.affine(-1.0, 1.0)?.recip(),
            // eˣ, 1/(1 + x)
            Self::Expm1 => x.exp(),
            Self::Log1p => x.affine(1.0, 1.0)?.recip(),
        }
    }
}

impl CustomOp1 for Elementary {
    fn name(&self) -> &'static str {
        match self {
            Self::Asin => "moqui-asin",
            Self::Acos => "moqui-acos",
            Self::Atan => "moqui-atan",
            Self::Asinh => "moqui-asinh",
            Self::Acosh => "moqui-acosh",
            Self::Atanh => "moqui-atanh",
            Self::Expm1 => "moqui-expm1",
            Self::Log1p => "moqui-log1p",
        }
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let values = host_values(storage, layout)?.into_iter().map(|x| self.value(x)).collect();
        Ok((host_storage(storage, values), layout.shape().clone()))
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        Ok(Some(grad_res.mul(&self.derivative(arg)?)?))
    }
}

/// atan2(y, x), the angle of the point (x, y), with its derivative in both.
pub struct Atan2;

impl CustomOp2 for Atan2 {
    fn name(&self) -> &'static str {
        "moqui-atan2"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let y = host_values(s1, l1)?;
        let x = host_values(s2, l2)?;
        let values = y.iter().zip(&x).map(|(y, x)| y.atan2(*x)).collect();
        Ok((host_storage(s1, values), l1.shape().clone()))
    }

    fn bwd(&self, y: &Tensor, x: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<(Option<Tensor>, Option<Tensor>)> {
        // ∂/∂y = x/(x² + y²), ∂/∂x = −y/(x² + y²)
        let r2 = x.sqr()?.add(&y.sqr()?)?;
        let dy = grad_res.mul(&x.div(&r2)?)?;
        let dx = grad_res.mul(&y.div(&r2)?.neg()?)?;
        Ok((Some(dy), Some(dx)))
    }
}

/// The product of the elements along one axis (all of them with `dim` None), with its derivative: the product of
/// the others, so a 0 among them is no division by 0.
pub struct Product {
    pub dim: Option<usize>,
}

impl Product {
    /// (outer, size, inner) of the lanes along the axis.
    fn lanes(&self, dims: &[usize]) -> (usize, usize, usize) {
        match self.dim {
            None => (1, dims.iter().product(), 1),
            Some(d) => (dims[..d].iter().product(), dims[d], dims[d + 1..].iter().product()),
        }
    }
}

impl CustomOp1 for Product {
    fn name(&self) -> &'static str {
        "moqui-prod"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let x = host_values(storage, layout)?;
        let dims = layout.dims();
        let (outer, size, inner) = self.lanes(dims);
        let mut out = vec![1.0; outer * inner];
        for o in 0..outer {
            for k in 0..size {
                for i in 0..inner {
                    out[o * inner + i] *= x[(o * size + k) * inner + i];
                }
            }
        }
        // the axis kept with length 1; the caller reshapes
        let shape = match self.dim {
            None => Shape::from(vec![1usize; dims.len()]),
            Some(d) => {
                let mut s = dims.to_vec();
                s[d] = 1;
                Shape::from(s)
            }
        };
        Ok((host_storage(storage, out), shape))
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        let dims = arg.dims().to_vec();
        let x = read(arg)?;
        let (outer, size, inner) = self.lanes(&dims);
        let mut others = vec![0.0; x.len()];
        for o in 0..outer {
            for i in 0..inner {
                let at = |k: usize| (o * size + k) * inner + i;
                for k in 0..size {
                    others[at(k)] = (0..size).filter(|&j| j != k).map(|j| x[at(j)]).product();
                }
            }
        }
        let others = Tensor::from_vec(others, dims.as_slice(), arg.device())?.to_dtype(arg.dtype())?;
        Ok(Some(grad_res.broadcast_as(dims.as_slice())?.mul(&others)?))
    }
}

/// Runs a host step on the CPU, going back to the device of `x`.
pub fn on_host1<C: 'static + CustomOp1 + Send + Sync>(x: &Tensor, op: C) -> Result<Tensor> {
    note(x.elem_count());
    let device = x.device().clone();
    match device {
        Device::Cpu => x.contiguous()?.apply_op1(op),
        _ => x.to_device(&Device::Cpu)?.contiguous()?.apply_op1(op)?.to_device(&device),
    }
}

/// [`on_host1`] of two operands of one shape.
pub fn on_host2<C: 'static + CustomOp2 + Send + Sync>(a: &Tensor, b: &Tensor, op: C) -> Result<Tensor> {
    note(a.elem_count() + b.elem_count());
    let device = a.device().clone();
    match device {
        Device::Cpu => a.contiguous()?.apply_op2(&b.contiguous()?, op),
        _ => {
            let cpu = Device::Cpu;
            a.to_device(&cpu)?.contiguous()?.apply_op2(&b.to_device(&cpu)?.contiguous()?, op)?.to_device(&device)
        }
    }
}

/// The values of `x` mapped one by one on the host, a new tensor without a derivative (an integer or a boolean).
pub fn host_map(x: &Tensor, f: impl Fn(f64) -> f64) -> Result<Tensor> {
    let values = read(x)?;
    Tensor::from_vec(values.into_iter().map(f).collect::<Vec<_>>(), x.dims(), x.device())?.to_dtype(x.dtype())
}

/// Two tensors of one shape mapped pair by pair on the host, as [`host_map`].
pub fn host_zip(a: &Tensor, b: &Tensor, f: impl Fn(f64, f64) -> f64) -> Result<Tensor> {
    let x = read(a)?;
    let y = read(b)?;
    let values: Vec<f64> = x.iter().zip(&y).map(|(x, y)| f(*x, *y)).collect();
    Tensor::from_vec(values, a.dims(), a.device())?.to_dtype(a.dtype())
}

/// The index of the element `n` of the row-major data of `shape`.
pub fn unravel(n: usize, shape: &[usize]) -> Vec<usize> {
    let mut rest = n;
    let mut at = vec![0; shape.len()];
    for (axis, len) in shape.iter().enumerate().rev() {
        at[axis] = rest % len.max(&1);
        rest /= len.max(&1);
    }
    at
}

/// The place in the row-major data of `shape` of the element at `index`.
pub fn ravel(index: &[usize], shape: &[usize]) -> usize {
    index.iter().zip(shape).fold(0, |acc, (i, n)| acc * n + i)
}

/// A tensor of shape `dims` whose element k is the element `map[k]` of the operands `pieces` laid one after the
/// other (each in row-major order), or `fill` where `map[k]` is None. One `index_select` on the device: the
/// derivative goes back along the copies, and a fill has none.
pub fn copied(pieces: &[&Tensor], map: &[Option<usize>], fill: f64, dims: &[usize]) -> Result<Tensor> {
    let first = pieces.first().ok_or_else(|| candle_core::Error::Msg("a copy of no operand".into()))?;
    let mut flat = Vec::with_capacity(pieces.len() + 1);
    for p in pieces {
        flat.push(p.flatten_all()?);
    }
    flat.push(Tensor::new(&[fill], first.device())?.to_dtype(first.dtype())?);
    let total: usize = pieces.iter().map(|p| p.elem_count()).sum();
    let all = Tensor::cat(&flat, 0)?;
    let index: Vec<u32> = map.iter().map(|m| m.unwrap_or(total) as u32).collect();
    let index = Tensor::from_vec(index, map.len(), first.device())?;
    all.index_select(&index, 0)?.reshape(dims)
}

/// The 1-based positions of the elements of `x` that are not 0, one row each in row-major order: n × rank.
pub fn nonzero(x: &Tensor) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let values = read(x)?;
    let mut rows = Vec::new();
    for (n, v) in values.iter().enumerate() {
        if *v != 0.0 {
            let mut rest = n;
            let mut position = vec![0.0; dims.len()];
            for (axis, len) in dims.iter().enumerate().rev() {
                position[axis] = (rest % len) as f64 + 1.0;
                rest /= len;
            }
            rows.extend(position);
        }
    }
    let rank = dims.len();
    let count = if rank == 0 { usize::from(values.first().is_some_and(|v| *v != 0.0)) } else { rows.len() / rank };
    Tensor::from_vec(rows, (count, rank), x.device())?.to_dtype(x.dtype())
}

/// The positions of the first `k` elements of each lane of the last axis in order, as the reference executor ranks
/// them: a value that is not a number above every number, the first first on a tie (a stable order), the largest
/// first when `largest`. A tensor of `u32` for `gather`.
pub fn ranked_positions(x: &Tensor, k: usize, largest: bool) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let size = *dims.last().unwrap_or(&1);
    let values = read(x)?;
    let mut out = Vec::with_capacity(values.len() / size.max(1) * k);
    for lane in values.chunks(size.max(1)) {
        let mut order: Vec<usize> = (0..lane.len()).collect();
        order.sort_by(|&i, &j| {
            let (a, b) = (lane[i], lane[j]);
            let c = a.is_nan().cmp(&b.is_nan()).then(a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal));
            if largest { c.reverse() } else { c }
        });
        out.extend(order.into_iter().take(k).map(|i| i as u32));
    }
    let mut shape = dims;
    if let Some(last) = shape.last_mut() {
        *last = k;
    }
    Tensor::from_vec(out, shape.as_slice(), x.device())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Var;

    /// The derivative by backward against central differences of the forward, at each point.
    fn check(points: &[f64], forward: impl Fn(&Tensor) -> Result<Tensor>) {
        let x = Var::from_vec(points.to_vec(), points.len(), &Device::Cpu).unwrap();
        let y = forward(x.as_tensor()).unwrap().sum_all().unwrap();
        let grads = y.backward().unwrap();
        let got: Vec<f64> = grads.get(x.as_tensor()).unwrap().to_vec1().unwrap();
        let h = 1e-6;
        for (k, &p) in points.iter().enumerate() {
            let at = |v: f64| {
                let mut q = points.to_vec();
                q[k] = v;
                let t = Tensor::from_vec(q, points.len(), &Device::Cpu).unwrap();
                forward(&t).unwrap().sum_all().unwrap().to_scalar::<f64>().unwrap()
            };
            let expected = (at(p + h) - at(p - h)) / (2.0 * h);
            assert!((got[k] - expected).abs() < 1e-6 * (1.0 + expected.abs()), "at {p}: {} against {expected}", got[k]);
        }
    }

    #[test]
    fn each_elementary_function_has_its_derivative() {
        let inside = [-0.7, -0.2, 0.1, 0.5, 0.9];
        for f in [Elementary::Asin, Elementary::Acos, Elementary::Atanh] {
            check(&inside, |x| on_host1(x, f));
        }
        let any = [-3.0, -0.5, 0.0, 0.25, 2.0];
        for f in [Elementary::Atan, Elementary::Asinh, Elementary::Expm1] {
            check(&any, |x| on_host1(x, f));
        }
        check(&[1.2, 2.0, 5.0], |x| on_host1(x, Elementary::Acosh));
        check(&[-0.5, 0.0, 3.0], |x| on_host1(x, Elementary::Log1p));
    }

    #[test]
    fn atan2_has_its_derivative_in_both_operands() {
        let ys = [1.0, -2.0, 0.5, -0.3];
        let xs = [2.0, 1.5, -1.0, -0.4];
        let fixed_x = Tensor::from_vec(xs.to_vec(), 4, &Device::Cpu).unwrap();
        check(&ys, |y| on_host2(y, &fixed_x, Atan2));
        let fixed_y = Tensor::from_vec(ys.to_vec(), 4, &Device::Cpu).unwrap();
        check(&xs, |x| on_host2(&fixed_y, x, Atan2));
    }

    #[test]
    fn the_product_has_its_derivative_with_a_zero_among_the_factors() {
        check(&[2.0, -3.0, 0.0, 0.5], |x| on_host1(x, Product { dim: None }));
        check(&[1.5, -2.0, 4.0, 0.25, 3.0, -1.0], |x| {
            on_host1(&x.reshape((2, 3))?, Product { dim: Some(1) })
        });
        // the values: 2 · (−3) · 0 · 0.5 = 0, and lanes of 1.5 · (−2) · 4 = −12, 0.25 · 3 · (−1) = −0.75
        let t = Tensor::from_vec(vec![1.5, -2.0, 4.0, 0.25, 3.0, -1.0], (2, 3), &Device::Cpu).unwrap();
        let p: Vec<f64> = on_host1(&t, Product { dim: Some(1) }).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(p, vec![-12.0, -0.75]);
    }
}

/// The member picked by a max (min) at the point, as the reference executor: one that is not a number, else the
/// largest (smallest), the first on a tie. `values` are those of the members' places.
pub fn picked(values: &[f64], members: &[usize], largest: bool) -> usize {
    if let Some(m) = members.iter().copied().find(|m| values[*m].is_nan()) {
        return m;
    }
    let mut best = members[0];
    for &m in &members[1..] {
        if (largest && values[m] > values[best]) || (!largest && values[m] < values[best]) {
            best = m;
        }
    }
    best
}

/// The rows of `members` (each the places of one result, a None for a padding) as a table filled with 0, summed
/// along the row and multiplied by `factor` (one per row, 1/the divisor of a mean): the result of each row.
pub fn row_sums(x: &Tensor, members: &[Vec<Option<usize>>], factor: &[f64], weights: Option<&[Vec<f64>]>) -> Result<Tensor> {
    let width = members.iter().map(Vec::len).max().unwrap_or(1).max(1);
    let mut map = Vec::with_capacity(members.len() * width);
    let mut w = Vec::with_capacity(members.len() * width);
    for (r, row) in members.iter().enumerate() {
        map.extend(row.iter().copied());
        map.extend(std::iter::repeat_n(None, width - row.len()));
        match weights {
            Some(ws) => {
                w.extend(ws[r].iter().copied());
                w.extend(std::iter::repeat_n(0.0, width - row.len()));
            }
            None => w.extend(std::iter::repeat_n(1.0, width)),
        }
    }
    let table = copied(&[x], &map, 0.0, &[members.len(), width])?;
    let table = match weights {
        Some(_) => table.mul(&Tensor::from_vec(w, (members.len(), width), x.device())?.to_dtype(x.dtype())?)?,
        None => table,
    };
    let f = Tensor::from_vec(factor.to_vec(), members.len(), x.device())?.to_dtype(x.dtype())?;
    table.sum(1)?.mul(&f)
}
