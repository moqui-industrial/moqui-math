//! The records of meshes, spaces, fields and weak forms (Language.md 8.15).

use super::*;
use crate::forms;

/// A field of a space, `u ∈ V`: the record of the space and the number of components.
#[derive(Debug, Clone)]
pub(super) struct Field {
    space: String,
    components: Option<usize>,
}

impl Field {
    fn shape(&self) -> Vec<Dim> {
        self.components.iter().map(|c| Dim::N(*c as i64)).collect()
    }
}

/// The JSON of a number or a scalar, its minus included.
fn length(e: &ExprAst) -> String {
    match e {
        ExprAst::Unary {
            op: UnOp::Neg, expr, ..
        } if const_num(e).is_none() => json_str(&format!("-{}", print_expr(expr))),
        e => json_value(e),
    }
}

/// `u = g`, `u₁ = g`, `∂u/∂t = g`: the name, the component, whether it is the derivative, and g.
fn given(relation: &ExprAst) -> Option<(String, Option<f64>, bool, &ExprAst)> {
    let ExprAst::Binary {
        op: BinOp::Eq,
        left,
        right,
        ..
    } = relation
    else {
        return None;
    };
    Some(match left.as_ref() {
        ExprAst::Ident { name, .. } => (name.clone(), None, false, right),
        ExprAst::Index { target, indices, .. } => match (target.as_ref(), indices.as_slice()) {
            (ExprAst::Ident { name, .. }, [k]) => (name.clone(), const_num(&k.start), false, right),
            _ => return None,
        },
        ExprAst::Call { data_args, .. } => match data_args.first().map(|a| &a.value) {
            // the value of the field, which the pass on the forms wrote
            Some(ExprAst::Call { callee, data_args, .. }) if callee == forms::VALUE => {
                (print_expr(&data_args[0].value), None, true, right)
            }
            _ => return None,
        },
        _ => return None,
    })
}

fn relation_left(relation: &ExprAst) -> &ExprAst {
    match relation {
        ExprAst::Binary { left, .. } => left,
        e => e,
    }
}

/// Whether the symbol `name` is in `e`.
fn reads(e: &ExprAst, name: &str) -> bool {
    let mut e = e.clone();
    matches!(&e, ExprAst::Ident { name: n, .. } if n == name)
        || crate::derivative::children(&mut e).into_iter().any(|c| reads(c, name))
}

impl Lowerer<'_> {
    /// `let u ∈ V`, `let (x, y) ∈ Ω`; false for another declaration.
    pub(super) fn field_or_point(
        &mut self,
        names: &[String],
        domain: &DomainAst,
        unit: Option<&str>,
        purpose: &str,
    ) -> bool {
        match &domain.kind {
            DomainKind::Point(region) => {
                self.coordinates(names, region, purpose);
                true
            }
            DomainKind::SetExpr(e) => {
                let ExprAst::Ident { name, .. } = e.as_ref() else {
                    return false;
                };
                let Some(field) = self.d().spaces.get(name).cloned() else {
                    return false;
                };
                for n in names {
                    self.field(n, &field, unit);
                }
                true
            }
            _ => false,
        }
    }

    fn field(&mut self, name: &str, field: &Field, unit: Option<&str>) {
        let shape = [vec![Dim::N(-1)], field.shape()].concat();
        self.array_decl(name, shape, Elem::Real, None, Some("MmdpModelOutputs"), unit, false);
        if let Some(l) = self.dm().links.last_mut() {
            l.space = Some(field.space.clone());
        }
        self.dm().fields.insert(name.to_string(), field.clone());
    }

    fn coordinates(&mut self, names: &[String], region: &str, purpose: &str) {
        let dimension = self.d().mesh_dim.unwrap_or(0);
        if dimension != names.len() as i64 {
            self.error(
                codes::WEAK_FORM,
                text!(
                    "a point of `${region}` has ${dimension} coordinates, not ${count}",
                    region,
                    dimension,
                    count = names.len()
                ),
            );
            return;
        }
        if !self.d().coordinates.is_empty() {
            return;
        }
        for n in names {
            let id = self.obj_id(n);
            let code = self.local_id(n);
            self.scalar_records(n, &id, &code, "PtNumberDecimal", purpose, None, None, None, None);
            self.dm()
                .links
                .push(Link::purposed("MmdtParameter", "MmdpCoordinate", "parameterId", &id));
        }
        self.dm().coordinates = names.to_vec();
    }

    /// The values of `let` of this section; false for another one.
    pub(super) fn mesh_or_space(&mut self, name: &str, e: &ExprAst) -> bool {
        match e {
            ExprAst::Interval { low, high, .. } => {
                self.region_box(name, vec![print_expr(low)], vec![print_expr(high)]);
                true
            }
            ExprAst::Call {
                callee,
                data_args,
                role_args,
                ..
            } if forms::MESHES.contains(&callee.as_str()) => {
                self.fem_mesh(name, callee, data_args, role_args);
                true
            }
            ExprAst::Call { callee, data_args, .. } if callee == forms::PART => {
                self.part(name, &print_expr(&data_args[1].value), &data_args[2].value);
                true
            }
            // `S × [a, b]`: a domain of the plane along a height (Language.md 8.15)
            ExprAst::Binary {
                op: BinOp::Cross,
                left,
                right,
                ..
            } if matches!(right.as_ref(), ExprAst::Interval { .. }) => {
                let ExprAst::Interval { low, high, .. } = right.as_ref() else {
                    unreachable!()
                };
                let (low, high) = (print_expr(low), print_expr(high));
                // a rectangle along a height is a box
                if let ExprAst::Ident { name: base, .. } = left.as_ref()
                    && let Some(Kind::Box { low: l, high: h }) = self.d().syms.get(base).map(|s| s.kind.clone())
                    && l.len() == 2
                {
                    self.region_box(name, [l, vec![low]].concat(), [h, vec![high]].concat());
                    return true;
                }
                match self.lines_of(left) {
                    Ok(Some(lines)) if self.is_number_or_scalar(&low) && self.is_number_or_scalar(&high) => {
                        self.dm().mesh_dim = Some(3);
                        let id = self.obj_id(name);
                        self.add_sym(name, Sym::new(Kind::Solid { lines, low, high }, id));
                    }
                    Err(msg) => self.error(codes::WEAK_FORM, msg),
                    _ => self.error(
                        codes::WEAK_FORM,
                        text!(
                            "`${solid}` is not a solid: write a domain of the plane along a height, `S × [0, 2]` with S a rectangle, a polygon or a disk with or without holes, and the ends numbers or scalars without a unit",
                            solid = print_expr(e)
                        ),
                    ),
                }
                true
            }
            _ => {
                if let Some((degree, components, _)) = forms::space_of(e) {
                    self.space(name, degree, components);
                    return true;
                }
                match self.lines_of(e) {
                    Ok(None) => false,
                    Ok(Some(lines)) => {
                        self.dm().mesh_dim = Some(2);
                        let id = self.obj_id(name);
                        self.add_sym(name, Sym::new(Kind::Region { lines }, id));
                        true
                    }
                    Err(msg) => {
                        self.error(codes::WEAK_FORM, msg);
                        true
                    }
                }
            }
        }
    }

    /// The lines around a domain of the plane, the outer first: `polygon(…)`, `disk((a, b), R)`, a rectangle, one of them `∖` others.
    fn lines_of(&self, e: &ExprAst) -> Result<Option<Vec<(Option<String>, String)>>, Text> {
        let one = |body: String| Ok(Some(vec![(None, body)]));
        let not_a_shape = || {
            text!(
                "`${shape}` is not a domain of the plane: write `polygon((0, 0), (2, 0), (0, 1))`, `polygon(X)` with X ∈ ℝ^{N×2}, `disk((a, b), R)` or `[0, 2] × [0, 1]`, with numbers or scalars without a unit",
                shape = print_expr(e)
            )
        };
        let pair = |e: &ExprAst| match e {
            ExprAst::Tuple { items, .. } if items.len() == 2 && items.iter().all(|i| self.is_length(i)) => {
                Some(items.iter().map(length).collect::<Vec<_>>().join(","))
            }
            _ => None,
        };
        let rectangle = |low: &[String], high: &[String]| {
            let ends = low.iter().chain(high).all(|v| self.is_number_or_scalar(v));
            let side = |k: usize| format!("[{},{}]", json_str(&low[k]), json_str(&high[k]));
            (low.len() == 2 && ends).then(|| format!("\"box\":[{},{}]", side(0), side(1)))
        };
        match e {
            ExprAst::Ident { name, .. } => match self.d().syms.get(name).map(|s| &s.kind) {
                Some(Kind::Box { low, high }) => Ok(Some(vec![(
                    Some(name.clone()),
                    rectangle(low, high).ok_or_else(not_a_shape)?,
                )])),
                Some(Kind::Region { lines }) => match lines.as_slice() {
                    [(_, body)] => Ok(Some(vec![(Some(name.clone()), body.clone())])),
                    _ => Ok(Some(lines.clone())),
                },
                _ => Ok(None),
            },
            ExprAst::Binary { op: BinOp::Cross, .. } => {
                let mut factors = Vec::new();
                flatten_cross(e, &mut factors);
                let ends = factors.iter().map(|f| match f {
                    ExprAst::Interval { low, high, .. } => Some((print_expr(low), print_expr(high))),
                    _ => None,
                });
                let Some((low, high)) = ends.collect::<Option<(Vec<_>, Vec<_>)>>() else {
                    return Ok(None);
                };
                one(rectangle(&low, &high).ok_or_else(not_a_shape)?)
            }
            ExprAst::Call {
                callee,
                data_args,
                role_args,
                ..
            } if forms::SHAPES.contains(&callee.as_str()) => {
                let args: Vec<&ExprAst> = data_args.iter().map(|a| &a.value).collect();
                let body = match (callee.as_str(), args.as_slice()) {
                    ("disk", [centre, radius]) if self.is_length(radius) => {
                        pair(centre).map(|c| format!("\"disk\":[{c},{}]", length(radius)))
                    }
                    ("polygon", [ExprAst::Ident { name, .. }]) => {
                        let corners = self
                            .d()
                            .syms
                            .get(name)
                            .filter(|s| matches!(s.kind, Kind::Matrix) && s.shape[1].size() == 2);
                        corners.map(|_| format!("\"polygon\":{}", json_str(name)))
                    }
                    ("polygon", corners @ [_, _, _, ..]) => {
                        let corners: Option<Vec<String>> =
                            corners.iter().map(|c| pair(c).map(|c| format!("[{c}]"))).collect();
                        corners.map(|c| format!("\"polygon\":[{}]", c.join(",")))
                    }
                    _ => None,
                };
                one(body.filter(|_| role_args.is_empty()).ok_or_else(not_a_shape)?)
            }
            ExprAst::Binary {
                op: BinOp::SetDiff,
                left,
                right,
                ..
            } => {
                let Some(mut lines) = self.lines_of(left)? else {
                    return Ok(None);
                };
                let mut holes = vec![right.as_ref()];
                while let Some(hole) = holes.pop() {
                    if let ExprAst::Binary {
                        op: BinOp::Union,
                        left,
                        right,
                        ..
                    } = hole
                    {
                        holes.extend([right.as_ref(), left.as_ref()]);
                        continue;
                    }
                    match self.lines_of(hole)?.as_deref() {
                        Some([line]) => lines.push(line.clone()),
                        _ => {
                            return Err(text!(
                                "`${hole}` is not a hole: a hole is a polygon, a disk or a rectangle, without holes of its own",
                                hole = print_expr(hole)
                            ));
                        }
                    }
                }
                let names: Vec<&String> = lines.iter().filter_map(|l| l.0.as_ref()).collect();
                if let Some(twice) = names.iter().enumerate().find(|(k, n)| names[..*k].contains(n)) {
                    return Err(text!(
                        "`${name}` is twice in the domain `${domain}`",
                        name = twice.1.to_string(),
                        domain = print_expr(e)
                    ));
                }
                Ok(Some(lines))
            }
            _ => Ok(None),
        }
    }

    /// A number without a unit, a scalar, one of them with a minus or a number times a scalar.
    fn is_length(&self, e: &ExprAst) -> bool {
        match e {
            ExprAst::Unary {
                op: UnOp::Neg, expr, ..
            } => self.is_length(expr),
            e => self.is_count(e),
        }
    }

    /// `triangles(Ω; size = h)`: the mesh of any domain of the plane; `tetrahedra(Ω; size = h)` of one along a height.
    fn sized_mesh(&mut self, name: &str, callee: &str, domain: &str, size: &ExprAst) {
        let id = ExprAst::Ident {
            name: domain.to_string(),
            span: self.span,
        };
        let solid = match self.d().syms.get(domain).map(|s| &s.kind) {
            Some(Kind::Solid { lines, low, high }) => Some((lines.clone(), low.clone(), high.clone())),
            _ => None,
        };
        let (mut lines, height) = match (callee, solid) {
            ("tetrahedra", Some((lines, low, high))) if self.is_length(size) => (lines, Some((low, high))),
            ("triangles", None) => match self.lines_of(&id) {
                Ok(Some(lines)) if self.is_length(size) => (lines, None),
                Err(msg) => return self.error(codes::WEAK_FORM, msg),
                _ => return self.not_a_mesh(callee),
            },
            _ => return self.not_a_mesh(callee),
        };
        // `∂Ω` is the whole boundary
        lines
            .iter_mut()
            .filter(|l| l.0.as_deref() == Some(domain))
            .for_each(|l| l.0 = None);
        let shape = |(name, body): &(Option<String>, String)| match name {
            Some(n) => format!("{{\"name\":{},{body}}}", json_str(n)),
            None => format!("{{{body}}}"),
        };
        let holes: Vec<String> = lines[1..].iter().map(shape).collect();
        let along = height.map_or(String::new(), |(a, b)| {
            format!(",\"height\":[{},{}]", json_str(&a), json_str(&b))
        });
        let topology = format!(
            "{{\"generator\":{},\"domain\":{},\"outline\":{},\"holes\":[{}]{along},\"size\":{}}}",
            json_str(callee),
            json_str(domain),
            shape(&lines[0]),
            holes.join(","),
            length(size)
        );
        let cells = if callee == "tetrahedra" {
            "MtTetrahedral"
        } else {
            "MtTriangle"
        };
        self.mesh_records(name, cells, Some(domain), topology);
        for n in lines.iter().filter_map(|l| l.0.as_ref()) {
            let id = self.boundary_group(n);
            self.add_sym(&format!("∂{n}"), Sym::new(Kind::Patch, id));
        }
    }

    /// `segments(Ω; cells = n)`, `triangles(Ω; cells = (n, m))`, `tetrahedra(Ω; cells = (n, m, l))`, `mesh(X, C)`.
    fn fem_mesh(&mut self, name: &str, callee: &str, data_args: &[CallArg], role_args: &[CallArg]) {
        if self.d().mesh_id.is_some() {
            self.error(
                codes::WEAK_FORM,
                text!("`${mesh}` is a second mesh: a definition has one", mesh = name),
            );
            return;
        }
        let named = |a: &CallArg| match &a.value {
            ExprAst::Ident { name, .. } => Some(name.clone()),
            _ => None,
        };
        let types = |d: i64| match d {
            1 => "MtSegment",
            2 => "MtTriangle",
            _ => "MtTetrahedral",
        };
        if callee == "mesh" {
            let names: Vec<String> = data_args.iter().filter_map(named).collect();
            let shape = |n: usize| {
                let sym = names
                    .get(n)
                    .and_then(|n| self.d().syms.get(n))
                    .filter(|s| matches!(s.kind, Kind::Matrix | Kind::Tensor));
                sym.filter(|s| s.shape.len() == 2).map(|s| s.shape[1].size())
            };
            let (Some(dimension @ 1..=3), Some(vertices)) = (shape(0), shape(1)) else {
                return self.not_a_mesh(callee);
            };
            if vertices != dimension + 1 || data_args.len() != 2 {
                return self.not_a_mesh(callee);
            }
            self.dm().mesh_dim = Some(dimension);
            let topology = format!(
                "{{\"generator\":\"mesh\",\"vertices\":{},\"cells\":{}}}",
                json_str(&names[0]),
                json_str(&names[1])
            );
            self.mesh_records(name, types(dimension), None, topology);
            return;
        }
        let dimension = 1 + forms::MESHES.iter().position(|m| *m == callee).unwrap_or(0) as i64;
        let domain = data_args.first().and_then(named);
        if let (
            "triangles" | "tetrahedra",
            Some(domain),
            [
                CallArg {
                    name: Some(n), value, ..
                },
            ],
            [_],
        ) = (callee, &domain, role_args, data_args)
            && n == "size"
        {
            return self.sized_mesh(name, callee, domain, value);
        }
        let corners = domain
            .as_ref()
            .and_then(|d| self.d().syms.get(d))
            .and_then(|s| match &s.kind {
                Kind::Box { low, high } => Some((low.clone(), high.clone())),
                _ => None,
            });
        let cells: Vec<&ExprAst> = match role_args {
            [
                CallArg {
                    name: Some(n), value, ..
                },
            ] if n == "cells" => match value {
                ExprAst::Tuple { items, .. } => items.iter().collect(),
                other => vec![other],
            },
            _ => Vec::new(),
        };
        let (Some(domain), Some((low, high))) = (domain, corners) else {
            return self.not_a_mesh(callee);
        };
        if low.len() as i64 != dimension || cells.len() as i64 != dimension || data_args.len() != 1 {
            return self.not_a_mesh(callee);
        }
        let ends = low.iter().chain(&high).all(|v| self.is_number_or_scalar(v));
        if !ends || !cells.iter().all(|c| self.is_count(c)) {
            self.error(
                codes::WEAK_FORM,
                text!("the ends of `${domain}` and the cells of its mesh are numbers or scalars, and a number of cells also a number times a scalar, `2 r`, whose name is not a unit (`2 m` is two metres)", domain),
            );
            return;
        }
        let list: Vec<String> = cells.iter().map(|c| json_value(c)).collect();
        let topology = format!(
            "{{\"generator\":{},\"domain\":{},\"cells\":[{}]}}",
            json_str(callee),
            json_str(&domain),
            list.join(",")
        );
        self.mesh_records(name, types(dimension), Some(&domain), topology);
    }

    fn is_patch(&self, name: &str) -> bool {
        matches!(self.d().syms.get(name), Some(Sym { kind: Kind::Patch, .. }))
    }

    fn is_number_or_scalar(&self, text: &str) -> bool {
        let digits = text.strip_prefix(['-', '−']).unwrap_or(text);
        digits.parse::<f64>().is_ok() || matches!(self.d().syms.get(text), Some(s) if s.kind_is_scalar())
    }

    fn is_count(&self, e: &ExprAst) -> bool {
        match e {
            ExprAst::Ident { name, .. } => matches!(self.d().syms.get(name), Some(s) if s.kind_is_scalar()),
            ExprAst::Binary {
                op: BinOp::Mul | BinOp::Dot,
                left,
                right,
                ..
            } => const_num(left).is_some() && self.is_count(right),
            // `2 m` is two metres
            ExprAst::Number { unit: Some(_), .. } => false,
            e => const_num(e).is_some(),
        }
    }

    fn not_a_mesh(&mut self, callee: &str) {
        self.error(
            codes::WEAK_FORM,
            text!(
                "`${mesh}(…)`: a mesh is `segments(Ω; cells = 8)`, `triangles(Ω; cells = (8, 4))` or `tetrahedra(Ω; cells = (8, 4, 4))` of a box, `triangles(Ω; size = 0.1)` of a domain of the plane, `tetrahedra(Ω; size = 0.1)` of `S × [0, 1]`, or `mesh(X, C)` with data",
                mesh = callee
            ),
        );
    }

    /// `P₂(𝓣)^2`: the space, and the boundary of its mesh.
    fn space(&mut self, name: &str, degree: usize, components: Option<usize>) {
        let id = self.obj_id(name);
        if self.d().mesh_id.is_none() {
            // the mesh had an error of its own
            return;
        }
        let mark = self.out.len();
        let mut args = vec![("TotParameter", Arg::Param("FemDegree".into(), degree as f64))];
        args.extend(components.map(|c| ("TotParameter", Arg::Param("FemComponents".into(), c as f64))));
        let vals = self.operand_values(&id, args);
        let (_, idx) = self.finish_op(mark, &id, None, "TtFunctionSpace", vals, Vec::new());
        self.top_attrs(idx, name, None, ("", String::new()));
        if let Some(i) = idx {
            self.set_attr(i, "purposeEnumId", "TpFunctionSpace".into());
        }
        self.dm().links.push(Link::trans(&id, None));
        let field = Field {
            space: id.clone(),
            components,
        };
        self.dm().spaces.insert(name.to_string(), field);
        self.add_sym(name, Sym::new(Kind::Mesh, id));
    }

    /// The boundary of the mesh under the names `∂Ω` and `∂𝓣`.
    fn whole_boundary(&mut self, mesh: &str, domain: Option<&str>) {
        let id = self.boundary_group(domain.unwrap_or(mesh));
        self.dm().boundary_id = Some(id.clone());
        for n in [Some(mesh), domain].into_iter().flatten() {
            self.add_sym(&format!("∂{n}"), Sym::new(Kind::Patch, id.clone()));
        }
    }

    /// The group of the sides on the boundary of a domain or of one of its shapes.
    fn boundary_group(&mut self, named: &str) -> String {
        let id = format!("{}_boundary", self.obj_id(named));
        let mesh_id = self.d().mesh_id.clone().unwrap_or_default();
        self.push(
            "moqui.math.MeshGroup",
            &id,
            vec![
                ("meshGroupId", id.clone()),
                ("meshId", mesh_id),
                ("purposeEnumId", "MgpBoundaryCondition".into()),
                ("groupName", format!("∂{named}")),
            ],
        );
        self.dm().links.push(Link {
            data_type: None,
            purpose: Some("MmdpRegion".into()),
            field: "",
            id: None,
            uom: None,
            mesh_group: Some(id.clone()),
            space: None,
        });
        id
    }

    fn mesh_records(&mut self, name: &str, mesh_type: &str, domain: Option<&str>, topology: String) {
        self.mesh_record(name, mesh_type, Some("MpFEM".into()), domain, topology);
        self.whole_boundary(name, domain);
    }

    /// `Γ = {(x, y) ∈ ∂Ω : c}`.
    fn part(&mut self, name: &str, region: &str, condition: &ExprAst) {
        let id = self.obj_id(name);
        let whole = self
            .d()
            .syms
            .get(region)
            .map(|s| Some(&s.id) == self.d().boundary_id.as_ref());
        if whole != Some(true) {
            let msg = match whole {
                Some(_) => text!(
                    "`${region}` is a line of the domain: a part with a condition is of the whole boundary, `{(x, y) ∈ ∂Ω : …}`",
                    region
                ),
                None => text!(
                    "`${region}` has no mesh yet: the mesh goes before the parts of its boundary",
                    region
                ),
            };
            self.error(codes::WEAK_FORM, msg);
            self.add_sym(name, Sym::new(Kind::Patch, id));
            return;
        }
        let mut a: Attrs = vec![("meshGroupId", id.clone())];
        a.extend(self.d().mesh_id.clone().map(|m| ("meshId", m)));
        a.push(("purposeEnumId", "MgpBoundaryCondition".into()));
        a.push(("groupName", name.into()));
        self.push("moqui.math.MeshGroup", &id, a);
        self.add_sym(name, Sym::new(Kind::Patch, id.clone()));
        if !self.is_bool_expr(condition) {
            self.error(codes::WEAK_FORM, text!("a part of a boundary is where a condition holds, `x = 0` or `x > 1 ∧ y = 0`: `${expression}` is not one", expression = print_expr(condition)));
            return;
        }
        let tid = format!("{id}_condition");
        self.value_ctx += 1;
        let (_, idx) = self.node(condition, &tid, None);
        self.value_ctx -= 1;
        if let Some(i) = idx {
            self.set_attr(i, "purposeEnumId", "TpPredicate".into());
        }
        self.region_link(&tid, &id);
    }

    /// The transformation `id` is on the part `group` of the mesh.
    fn region_link(&mut self, id: &str, group: &str) {
        let mut l = Link::purposed("MmdtTransformation", "MmdpRegion", "transformationId", id);
        l.mesh_group = Some(group.to_string());
        self.dm().links.push(l);
    }

    /// The test functions of `∀ v ∈ V`.
    pub(super) fn test_functions(&mut self, q: &QuantifierAst) {
        for q in q.binders() {
            let Some(field) = self.d().spaces.get(&print_expr(&q.set)).cloned() else {
                continue;
            };
            let known = self.d().fields.get(&q.var).cloned();
            if known.as_ref().is_some_and(|k| k.space != field.space) {
                self.error(
                    codes::WEAK_FORM,
                    text!("`${name}` is already a function of another space", name = q.var.clone()),
                );
                continue;
            }
            let id = self.obj_id(&q.var);
            let (entity, data_type, link) = match field.components {
                None => ("moqui.math.Vector", "MmdtVector", "vectorId"),
                Some(_) => ("moqui.math.Matrix", "MmdtMatrix", "matrixId"),
            };
            if known.is_none() {
                match field.components {
                    None => {
                        let a = vec![
                            ("vectorId", id.clone()),
                            ("name", q.var.clone()),
                            ("dimension", "-1".into()),
                        ];
                        self.push(entity, &id, a);
                    }
                    Some(c) => {
                        let a = vec![
                            ("matrixId", id.clone()),
                            ("name", q.var.clone()),
                            ("rows", "-1".into()),
                            ("cols", c.to_string()),
                        ];
                        self.push(entity, &id, a);
                    }
                }
                let kind = if field.components.is_none() {
                    Kind::Vector
                } else {
                    Kind::Matrix
                };
                let mut sym = Sym::new(kind, id.clone());
                sym.shape = [vec![Dim::N(-1)], field.shape()].concat();
                self.add_sym(&q.var, sym);
                self.dm().fields.insert(q.var.clone(), field.clone());
            }
            let tested = |l: &Link| l.purpose.as_deref() == Some("MmdpTestFunction") && l.id.as_ref() == Some(&id);
            if !self.d().links.iter().any(tested) {
                let mut l = Link::purposed(data_type, "MmdpTestFunction", link, &id);
                l.space = Some(field.space);
                self.dm().links.push(l);
            }
        }
    }

    /// `u = g on Γ` of a field; false when it is a condition of 8.8.
    pub(super) fn given_on(&mut self, relation: &ExprAst, patch: &str, group: &str) -> bool {
        let Some((name, component, false, right)) = given(relation) else {
            return false;
        };
        if !self.d().fields.contains_key(&name) {
            return false;
        }
        let of = format!("{}_{}", self.obj_id(&name), self.local_id(patch));
        if let Some(id) = self.equal_to(relation, &name, component, false, right, of) {
            let mut l = Link::purposed("MmdtTransformation", "MmdpBcDirichlet", "transformationId", &id);
            l.mesh_group = Some(group.to_string());
            self.dm().links.push(l);
        }
        true
    }

    /// `u = g at t = 0`, `∂u/∂t = w at t = 0`.
    pub(super) fn start_of_field(&mut self, relation: &ExprAst, time: &ExprAst) {
        let known = given(relation).filter(|g| self.d().fields.contains_key(&g.0));
        let Some((name, component, rate, right)) = known else {
            let msg = text!(
                "`${condition}` at a time is the start of a field, `u = g at t = 0` or `∂u/∂t = w at t = 0`, with `u ∈ V`",
                condition = print_expr(relation)
            );
            return self.error(codes::WEAK_FORM, msg);
        };
        let begins = self.d().starts;
        if begins.is_none() || const_num(time) != begins {
            let msg = match begins {
                Some(t) => text!(
                    "the start of `${name}` is given at t = ${given}, and the interval of `t` begins at ${begins}",
                    name,
                    given = print_expr(time),
                    begins = t
                ),
                None => text!(
                    "the time of `${name}` is not declared: write `let t ∈ [0, 10]` before its start",
                    name
                ),
            };
            return self.error(codes::WEAK_FORM, msg);
        }
        let of = format!("{}{}_start", self.obj_id(&name), if rate { "_rate" } else { "" });
        if let Some(id) = self.equal_to(relation, &name, component, rate, right, of) {
            self.dm().links.push(Link::purposed(
                "MmdtTransformation",
                "MmdpInitialCondition",
                "transformationId",
                &id,
            ));
        }
    }

    /// The `TtEquality` of a field, or of its derivative with respect to the time, and the value given to it.
    fn equal_to(
        &mut self,
        relation: &ExprAst,
        name: &str,
        component: Option<f64>,
        rate: bool,
        right: &ExprAst,
        mut id: String,
    ) -> Option<String> {
        let field = self.d().fields.get(name).cloned()?;
        let wanted = if component.is_some() { Vec::new() } else { field.shape() };
        let given = self.shape_of(right);
        let count = field.components.unwrap_or(0) as f64;
        if component.is_some_and(|k| k < 1.0 || k > count) || !given.is_empty() && given != wanted {
            self.error(
                codes::WEAK_FORM,
                text!(
                    "`${condition}`: `${field}` has ${count} components, and the value given is in ${shape}",
                    condition = print_expr(relation),
                    field = name,
                    count = field.components.unwrap_or(1),
                    shape = shape_text(&given)
                ),
            );
            return None;
        }
        if let Some(k) = component {
            id.push_str(&format!("_{k}"));
        }
        let mark = self.out.len();
        let u = match rate {
            false => Arg::Fixed(self.ident(name).expect("a field")),
            true => Arg::Expr(relation_left(relation)),
        };
        let mut args = vec![("TotLeft", u), ("TotRight", Arg::Expr(right))];
        args.extend(component.map(|k| ("TotParameter", Arg::Param("FemComponent".into(), k))));
        let vals = self.operand_values(&id, args);
        self.finish_op(mark, &id, None, "TtEquality", vals, Vec::new());
        Some(id)
    }

    /// The calls of this section.
    pub(super) fn form_call(&mut self, e: &ExprAst, id: &str, parent: Option<&str>) -> Option<(Val, Option<usize>)> {
        let shape = self.form_shape(e)?;
        let ExprAst::Call { callee, data_args, .. } = e else {
            return None;
        };
        let mark = self.out.len();
        let mut args = Vec::new();
        match callee.as_str() {
            forms::OVER => {
                let region = print_expr(&data_args[1].value);
                let body = &data_args[0].value;
                let given = self.shape_of(body);
                if !given.is_empty() && region.starts_with('∂') | self.is_patch(&region) && reads(body, "n") {
                    self.error(
                        codes::WEAK_FORM,
                        text!("the integrand `${expression}` is in ${shape}: here `n` is a symbol of the definition, and not the normal of the boundary, because it is declared: give it another name", expression = print_expr(body), shape = shape_text(&given)),
                    );
                    return Some((Val::lit(0.0), None));
                }
                if !given.is_empty() {
                    self.error(
                        codes::WEAK_FORM,
                        text!(
                            "the integrand `${expression}` is in ${shape}: an integral over a domain is of a number",
                            expression = print_expr(body),
                            shape = shape_text(&given)
                        ),
                    );
                    return Some((Val::lit(0.0), None));
                }
                if let Some(Sym {
                    kind: Kind::Patch,
                    id: group,
                    ..
                }) = self.d().syms.get(&region).cloned()
                {
                    self.region_link(id, &group);
                }
                args.push(("TotSingle", Arg::Expr(body)));
            }
            forms::VALUE | forms::GRADIENT => {
                let field = self.ident(&print_expr(&data_args[0].value)).expect("a field");
                args.push(("TotSingle", Arg::Fixed(field)));
                let dimension = self.d().mesh_dim.unwrap_or(0) as usize;
                if data_args.len() > 1 && data_args.len() != dimension + 1 {
                    self.error(
                        codes::WEAK_FORM,
                        text!(
                            "`${expression}`: a point of the mesh has ${count} coordinates",
                            expression = print_expr(e),
                            count = dimension
                        ),
                    );
                    return Some((Val::lit(0.0), None));
                }
                args.extend(data_args[1..].iter().map(|a| ("TotArgument", Arg::Expr(&a.value))));
            }
            "nodes" => {
                let space = self.d().spaces[&print_expr(&data_args[0].value)].space.clone();
                args.push((
                    "TotSingle",
                    Arg::Fixed(Val {
                        opd: Opd::Trans(space),
                        shape: Vec::new(),
                        axes: Vec::new(),
                    }),
                ));
            }
            _ => {}
        }
        let vals = self.operand_values(id, args);
        let ttype = match callee.as_str() {
            "nodes" => "TtMeshNodes",
            "cells" => "TtMeshCells",
            other => other,
        };
        Some(self.finish_op(mark, id, parent, ttype, vals, shape))
    }

    /// The shape of a call of this section, `None` for another one.
    pub(super) fn form_shape(&self, e: &ExprAst) -> Option<Vec<Dim>> {
        let ExprAst::Call { callee, data_args, .. } = e else {
            return None;
        };
        let dimension = self.d().mesh_dim;
        let field = || self.d().fields.get(&print_expr(&data_args.first()?.value));
        match callee.as_str() {
            forms::OVER => Some(Vec::new()),
            forms::NORMAL => Some(vec![Dim::N(dimension?)]),
            forms::GRADIENT => Some([field()?.shape(), vec![Dim::N(dimension?)]].concat()),
            forms::VALUE => {
                let points = data_args[1..]
                    .iter()
                    .fold(Vec::new(), |s, a| broadcast(&s, &self.shape_of(&a.value)));
                Some([points, field()?.shape()].concat())
            }
            "nodes" if data_args.len() == 1 && self.d().spaces.contains_key(&print_expr(&data_args[0].value)) => {
                Some(vec![Dim::N(-1), Dim::N(dimension?)])
            }
            "cells"
                if data_args.len() == 1
                    && matches!(self.d().syms.get(&print_expr(&data_args[0].value)), Some(s) if matches!(s.kind, Kind::Mesh)) =>
            {
                Some(vec![Dim::N(-1), Dim::N(dimension? + 1)])
            }
            _ => None,
        }
    }
}
