//! The conic forms of a constraint that `MmsmClarabel` takes besides linear relations (Language.md 8.5): read from the
//! records of the relation as written, the inner expressions evaluated as polynomials of the unknowns ([`Quad`]).

use crate::eval::{Elem, Eval, Quad, Tens};
use crate::model::{ModelView, Operand, OperandRef};
use crate::{MathError, text};

/// A constraint as the vector s of Clarabel's `A x + s = b`, s in the cone; each element affine in the unknowns.
#[derive(Debug, Clone)]
pub enum Cone {
    /// (t, E): ‖E‖₂ ≤ t, E read as one vector (the Frobenius norm of a matrix).
    SecondOrder(Vec<Quad>),
    /// (x, y, z): y e^{x/y} ≤ z.
    Exponential([Quad; 3]),
    /// (x, y, z) and α: x^α y^{1−α} ≥ |z|.
    Power(f64, [Quad; 3]),
}

/// The operations whose presence in a constraint asks for a cone.
const CONIC: [&str; 4] = ["TtNorm", "TtTensorExp", "TtTensorLog", "TtTensorAbs"];

fn kind<'v>(view: &'v ModelView<'_>, o: &OperandRef) -> Option<(&'v str, String)> {
    let Operand::Transformation(t) = &o.operand else {
        return None;
    };
    let ty = view.transformation(t)?.get("transformationTypeEnumId")?;
    Some((ty.as_str(), t.clone()))
}

fn role(view: &ModelView<'_>, id: &str, role: &str) -> Option<OperandRef> {
    view.operands(id).iter().find(|o| o.role == role).cloned()
}

/// Elements of degree at most 1, or `None`.
fn affine(t: Tens<Quad>) -> Option<Vec<Quad>> {
    t.data.iter().all(|q| q.degree() <= 1).then_some(t.data)
}

/// One affine element, or `None`.
fn scalar(t: Tens<Quad>) -> Option<Quad> {
    match affine(t)?.as_slice() {
        [q] => Some(q.clone()),
        _ => None,
    }
}

/// The cone of constraint `id`, `None` when it is linear (the caller reads it as a relation), `E024` when it holds a
/// conic operation of the unknowns in no form Clarabel takes.
pub fn cone_of(view: &ModelView<'_>, ev: &mut Eval<'_, '_, Quad>, id: &str) -> Result<Option<Cone>, MathError> {
    let ty = view
        .transformation(id)
        .and_then(|a| a.get("transformationTypeEnumId"))
        .cloned()
        .unwrap_or_default();
    let not_a_cone = |why: crate::Text| MathError::coded("E024", why, id);
    let form = || text!("the constraint is not a cone Clarabel takes (Language.md 8.5)");
    let (Some(l), Some(r)) = (role(view, id, "TotLeft"), role(view, id, "TotRight")) else {
        return Ok(None);
    };
    let (small, big) = match ty.as_str() {
        "TtLessEqual" => (l, r),
        "TtGreaterEqual" => (r, l),
        _ => return check_linear(view, ev, id).map(|_| None),
    };
    // ‖E‖ ≤ t
    if let Some(("TtNorm", n)) = kind(view, &small) {
        if let Some(order) = role(view, &n, "TotEnumValue") {
            let Operand::Enum(e) = &order.operand else {
                return Err(not_a_cone(form()));
            };
            if !matches!(e.as_str(), "NoVec2" | "NoVecDefault" | "NoMatFrobenius") {
                return Err(not_a_cone(text!(
                    "a norm ${order} is not a cone Clarabel takes: only the 2-norm (Frobenius for a matrix)",
                    order = e.clone()
                )));
            }
        }
        let inner = role(view, &n, "TotSingle").ok_or_else(|| not_a_cone(form()))?;
        let e = affine(ev.operand(&inner)?).ok_or_else(|| not_a_cone(form()))?;
        let t = scalar(ev.operand(&big)?).ok_or_else(|| not_a_cone(form()))?;
        return Ok(Some(Cone::SecondOrder(std::iter::once(t).chain(e).collect())));
    }
    // e^{a} ≤ b
    if let Some(("TtTensorExp", x)) = kind(view, &small) {
        let inner = role(view, &x, "TotSingle").ok_or_else(|| not_a_cone(form()))?;
        let a = scalar(ev.operand(&inner)?).ok_or_else(|| not_a_cone(form()))?;
        let b = scalar(ev.operand(&big)?).ok_or_else(|| not_a_cone(form()))?;
        if a.degree() == 0 && b.degree() == 0 {
            return Ok(None);
        }
        return Ok(Some(Cone::Exponential([a, Quad::constant(1.0), b])));
    }
    // b ≤ log(a)
    if let Some(("TtTensorLog", x)) = kind(view, &big) {
        let inner = role(view, &x, "TotSingle").ok_or_else(|| not_a_cone(form()))?;
        let a = scalar(ev.operand(&inner)?).ok_or_else(|| not_a_cone(form()))?;
        let b = scalar(ev.operand(&small)?).ok_or_else(|| not_a_cone(form()))?;
        if a.degree() == 0 && b.degree() == 0 {
            return Ok(None);
        }
        return Ok(Some(Cone::Exponential([b, Quad::constant(1.0), a])));
    }
    // |c| ≤ a^α b^β, α + β = 1
    if let (Some(("TtTensorAbs", x)), Some(("TtTensorMul", m))) = (kind(view, &small), kind(view, &big)) {
        let factors = [role(view, &m, "TotLeft"), role(view, &m, "TotRight")];
        let mut bases = Vec::new();
        for f in factors.iter().flatten() {
            let Some(("TtTensorPow", p)) = kind(view, f) else {
                return Err(not_a_cone(form()));
            };
            // a^{α}: the base `TotSingle` and the exponent `TotParameter` (`PowExponent`, Language.md 8.4)
            let base = role(view, &p, "TotSingle").ok_or_else(|| not_a_cone(form()))?;
            let exponent = role(view, &p, "TotParameter").ok_or_else(|| not_a_cone(form()))?;
            let alpha = scalar(ev.operand(&exponent)?)
                .and_then(|q| q.as_constant())
                .filter(|a| *a > 0.0 && *a < 1.0)
                .ok_or_else(|| not_a_cone(form()))?;
            bases.push((scalar(ev.operand(&base)?).ok_or_else(|| not_a_cone(form()))?, alpha));
        }
        let [(a, alpha), (b, beta)] = &bases[..] else {
            return Err(not_a_cone(form()));
        };
        if (alpha + beta - 1.0).abs() > 1e-12 {
            return Err(not_a_cone(text!(
                "a power cone needs exponents that add up to 1: ${alpha} + ${beta}",
                alpha = *alpha,
                beta = *beta
            )));
        }
        let inner = role(view, &x, "TotSingle").ok_or_else(|| not_a_cone(form()))?;
        let c = scalar(ev.operand(&inner)?).ok_or_else(|| not_a_cone(form()))?;
        return Ok(Some(Cone::Power(*alpha, [a.clone(), b.clone(), c])));
    }
    check_linear(view, ev, id).map(|_| None)
}

/// `E024` when a relation that is no conic form holds a norm, `e^`, `log` or `|·|` of the unknowns.
fn check_linear(view: &ModelView<'_>, ev: &mut Eval<'_, '_, Quad>, id: &str) -> Result<(), MathError> {
    let mut stack = vec![id.to_string()];
    while let Some(t) = stack.pop() {
        for o in view.operands(&t).to_vec() {
            let Some((ty, child)) = kind(view, &o) else { continue };
            if CONIC.contains(&ty)
                && let Some(inner) = role(view, &child, "TotSingle")
                && ev.operand(&inner)?.data.iter().any(|q| q.degree() > 0)
            {
                return Err(MathError::coded(
                    "E024",
                    text!("the constraint is not a cone Clarabel takes (Language.md 8.5)"),
                    id,
                ));
            }
            stack.push(child);
        }
    }
    Ok(())
}
