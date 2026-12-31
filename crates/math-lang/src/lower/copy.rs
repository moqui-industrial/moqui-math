//! The copy of a component of the database into the definition that uses it (Language.md 11.11): its formulas as
//! records, each with a new id, every reference rewritten through an explicit map of the old ids.

use super::*;
use std::collections::{BTreeMap, HashMap, HashSet};

type Fields = BTreeMap<String, String>;

/// The records that only describe a record and have no id of their own: they follow their record.
const CHILDREN: [(&str, &str); 9] = [
    ("moqui.math.TensorAxis", "tensorId"),
    ("moqui.math.CoordinateSystemAxis", "coordinateSystemId"),
    ("moqui.math.TensorElement", "tensorId"),
    ("moqui.math.TensorContent", "tensorId"),
    ("moqui.math.VectorComponent", "vectorId"),
    ("moqui.math.VectorContent", "vectorId"),
    ("moqui.math.MatrixComponent", "matrixId"),
    ("moqui.math.MatrixContent", "matrixId"),
    ("moqui.basic.EnumGroupMember", "enumId"),
];

/// The records of a definition that belong to the definition, not to its formulas: never copied.
const OWN: [&str; 7] = [
    "moqui.math.MathModelDef",
    "moqui.math.MathModelData",
    "moqui.math.MathModelDefComposition",
    "moqui.math.MathModelDefContent",
    "moqui.basic.EnumerationType",
    "moqui.basic.Enumeration",
    "moqui.basic.EnumGroupMember",
];

fn get<'a>(a: &'a Fields, field: &str) -> Option<&'a str> {
    a.get(field).map(String::as_str).filter(|v| !v.is_empty())
}

/// The field that holds a record's own id, when it has one ([`math_ir::closure::own_id_field`]).
fn key_field(entity: &str, a: &Fields) -> Option<String> {
    math_ir::closure::own_id_field(entity).filter(|k| a.contains_key(k))
}

/// A field that names a record (Language.md 11.4): through it the copy follows and rewrites.
fn points(entity: &str, field: &str) -> bool {
    math_ir::closure::target_of(entity, field).is_some() || field == "refPkPrimaryValue"
}

impl Lowerer<'_> {
    /// The occurrence `occurrence` of the component `component` of the database: its computed symbols as copies of
    /// its records, named as `names` says (Language.md 11.11).
    pub(super) fn copy_component(
        &mut self,
        component: &str,
        occurrence: &str,
        names: &[(String, ExprAst)],
        outputs: &[(String, DomainAst)],
        applications: &[(String, String, String)],
    ) {
        let Some(stored) = self.components.get(component).cloned() else {
            self.error(
                codes::COMPOSITION,
                text!("`${component}`, used as `${o}`, is not a definition of the database (Language.md 11.11)", component, o = occurrence),
            );
            return;
        };
        let def = self.d().id.clone();
        // each statement makes its own symbols; the records are copied once the definition has every symbol the
        // occurrence is bound to, at its end (`copy_pending`)
        if !self.copies.contains_key(occurrence) {
            self.bound_sets(&stored, occurrence, names);
            let outputs_of = computed_of(&def, component, occurrence, &stored.records);
            self.copies.insert(occurrence.to_string(), outputs_of);
            self.pending.push((component.to_string(), occurrence.to_string(), names.to_vec(), Vec::new()));
        }
        // the applications of a formal: what each reads instead, gathered over the occurrence's statements
        if let Some(p) = self.pending.iter_mut().rev().find(|p| p.1 == occurrence) {
            p.3.extend(applications.iter().map(|(t, _, v)| (t.clone(), v.clone())));
        }
        let outputs_of = self.copies.get(occurrence).cloned().unwrap_or_default();
        self.output_symbols(names, outputs, &outputs_of, &stored.records);
    }

    /// The arguments bound to the inputs of a component of the database against the sets those inputs are declared
    /// over: a set the use binds is that set, a set it leaves free is the set of the first argument over it, and an
    /// argument over another set is M004 (Language.md 5). The component's formulas are copied, not lowered again, so
    /// the check of its element by element operations is made here.
    fn bound_sets(&mut self, stored: &StoredDefinition, occurrence: &str, names: &[(String, ExprAst)]) {
        let interface = crate::compose::interface(stored);
        let sets: HashSet<&str> = interface
            .iter()
            .filter_map(|s| match s {
                StmtAst::LetBe { names, kind, .. } if kind.starts_with("set") => Some(names.iter().map(String::as_str)),
                _ => None,
            })
            .flatten()
            .collect();
        let bound = |n: &str| names.iter().find(|(m, _)| m == n).map(|(_, e)| e);
        // each set of the component as the use binds it, or as its first argument has it (a set the use leaves free
        // is the occurrence's own, `k.A`)
        let mut set_of: HashMap<String, String> = sets
            .iter()
            .filter_map(|s| match bound(s) {
                Some(ExprAst::Ident { name, .. }) if *name != format!("{occurrence}.{s}") => Some((s.to_string(), name.clone())),
                _ => None,
            })
            .collect();
        for stmt in &interface {
            let StmtAst::Let { decls, .. } = stmt else { continue };
            for d in decls {
                let DeclAst::Domain { names: inputs, domain, .. } = d else { continue };
                for input in inputs {
                    let Some(arg) = bound(input) else { continue };
                    let got = self.shape_of(arg);
                    for (axis, dim) in domain.shape.iter().rev().zip(got.iter().rev()) {
                        let (true, Dim::S { label, .. }) = (sets.contains(axis.as_str()), dim) else { continue };
                        let want = set_of.entry(axis.clone()).or_insert_with(|| label.clone()).clone();
                        if &want != label {
                            self.error(
                                codes::SHAPE_MISMATCH,
                                text!(
                                    "an array over `${left}` and one over `${right}` element by element: a member of `${left}` is not a member of `${right}`; declare both over the same set, or bind one set to the other",
                                    left = want,
                                    right = label
                                ),
                            );
                            return;
                        }
                    }
                }
            }
        }
    }

    /// The records of the occurrences of the definition being lowered, copied at its end.
    /// The records from `start` in an order where each comes after the records it names, as the database loads
    /// them (a copy is written at the end of its definition, after the records that read it); records already in such
    /// an order keep it, and a cycle keeps the order it has.
    pub(super) fn order_by_references(&mut self, start: usize) {
        use std::cmp::Reverse;
        use std::collections::{BinaryHeap, HashMap};
        let part: Vec<IrRecord> = self.out.drain(start..).collect();
        let short = |e: &str| e.rsplit('.').next().unwrap_or_default().to_string();
        let at: HashMap<(String, &str), usize> = part
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.id.contains('#'))
            .map(|(i, r)| ((short(&r.entity), r.id.as_str()), i))
            .collect();
        let mut after: Vec<Vec<usize>> = vec![Vec::new(); part.len()];
        let mut needs = vec![0usize; part.len()];
        for (i, r) in part.iter().enumerate() {
            for (k, v) in &r.attrs {
                let Some(kind) = math_ir::closure::target_of(&r.entity, k) else { continue };
                if let Some(&j) = at.get(&(kind.to_string(), v.as_str()))
                    && j != i
                {
                    after[j].push(i);
                    needs[i] += 1;
                }
            }
        }
        let mut ready: BinaryHeap<Reverse<usize>> = (0..part.len()).filter(|&i| needs[i] == 0).map(Reverse).collect();
        let mut order = Vec::with_capacity(part.len());
        let mut placed = vec![false; part.len()];
        while let Some(Reverse(i)) = ready.pop() {
            order.push(i);
            placed[i] = true;
            for &n in &after[i] {
                needs[n] -= 1;
                if needs[n] == 0 {
                    ready.push(Reverse(n));
                }
            }
        }
        order.extend((0..part.len()).filter(|&i| !placed[i]));
        let mut slots: Vec<Option<IrRecord>> = part.into_iter().map(Some).collect();
        self.out.extend(order.into_iter().map(|i| slots[i].take().expect("each record once")));
    }

    pub(super) fn copy_pending(&mut self) {
        let def = self.d().id.clone();
        for (component, occurrence, names, applications) in std::mem::take(&mut self.pending) {
            if let Some(stored) = self.components.get(&component).cloned() {
                self.copy_records(&def, &component, &occurrence, &names, &applications, stored.records);
            }
        }
    }

    /// Copies the records of the component for the occurrence; each computed symbol's name in the component, its
    /// transformation, its result, and whether that is a tensor.
    fn copy_records(
        &mut self,
        def: &str,
        component: &str,
        occurrence: &str,
        names: &[(String, ExprAst)],
        applications: &[(String, String)],
        records: Vec<(String, Fields)>,
    ) {
        let bound = |n: &str| names.iter().find(|(x, _)| x == n).map(|(_, e)| e);
        let fresh = |old: &str| fresh(def, component, occurrence, old);
        let of = |entity: &str, field: &str, id: &str| -> Option<&Fields> {
            records.iter().find(|(e, a)| e == entity && get(a, field) == Some(id)).map(|(_, a)| a)
        };
        let mut links: Vec<&Fields> = records
            .iter()
            .filter(|(e, a)| e == "moqui.math.MathModelData" && get(a, "mathModelDefId") == Some(component))
            .map(|(_, a)| a)
            .collect();
        links.sort_by_key(|a| get(a, "sequenceNum").and_then(|v| v.parse::<i64>().ok()).unwrap_or(0));

        // what each record of the interface stands for in the definition, by its entity and old id: the operand of
        // the definition's symbol it is bound to, or a literal
        let mut iface: HashMap<(String, String), Opd> = HashMap::new();
        // the old id of every record copied or stood for, to its new one: the references are rewritten through it
        let mut map: HashMap<String, String> = HashMap::new();
        // the records not copied: the interface, and the results made again below
        let mut kept_out: HashSet<(String, String)> = HashSet::new();
        for l in &links {
            let interface = match (get(l, "dataTypeEnumId"), get(l, "purposeEnumId")) {
                (Some("MmdtIndexType"), _) => get(l, "indexEnumTypeId").and_then(|id| {
                    of("moqui.basic.EnumerationType", "enumTypeId", id)
                        .and_then(|t| get(t, "description"))
                        .map(|n| ("moqui.basic.EnumerationType", id, n))
                }),
                // the value of a formula of the component is copied with it, never bound
                (Some("MmdtParameter"), _)
                    if get(l, "parameterId").is_some_and(|id| {
                        records.iter().any(|(e, a)| e == "moqui.math.Transformation" && get(a, "resultParameterId") == Some(id))
                    }) =>
                {
                    None
                }
                (Some("MmdtParameter"), _) => get(l, "parameterId").and_then(|id| {
                    of("moqui.math.Parameter", "parameterId", id).and_then(|p| get(p, "parameterAlias")).map(|n| ("moqui.math.Parameter", id, n))
                }),
                (Some("MmdtTransformation"), None) => {
                    if let Some(id) = get(l, "transformationId")
                        && let Some(t) = of("moqui.math.Transformation", "transformationId", id)
                    {
                        if let Some(r) = get(t, "resultTensorId") {
                            kept_out.insert(("moqui.math.Tensor".into(), r.to_string()));
                            map.insert(r.to_string(), fresh(r));
                        }
                        if let Some(r) = get(t, "resultParameterId") {
                            kept_out.insert(("moqui.math.Parameter".into(), r.to_string()));
                            map.insert(r.to_string(), fresh(r));
                        }
                        map.insert(id.to_string(), fresh(id));
                    }
                    None
                }
                (_, Some("MmdpModelInputs")) => [("tensorId", "moqui.math.Tensor"), ("matrixId", "moqui.math.Matrix"), ("vectorId", "moqui.math.Vector")]
                    .into_iter()
                    .find_map(|(f, entity)| {
                        let id = get(l, f)?;
                        of(entity, f, id).and_then(|a| get(a, "symbol")).map(|n| (entity, id, n))
                    }),
                _ => None,
            };
            let Some((entity, id, name)) = interface else { continue };
            let key = (entity.to_string(), id.to_string());
            match bound(name) {
                Some(ExprAst::Ident { name: n, .. }) => match self.d().syms.get(n.as_str()).cloned() {
                    Some(sym) => {
                        map.insert(id.to_string(), sym.id.clone());
                        iface.insert(key.clone(), self.sym_val(&sym, Vec::new()).opd);
                        kept_out.insert(key);
                    }
                    None => self.error(
                        codes::COMPOSITION,
                        text!(
                            "`${o}`: `${n}`, which `${x}` of `${component}` stands for, is not a symbol here (Language.md 11.11)",
                            o = occurrence,
                            n = n.as_str(),
                            x = name,
                            component
                        ),
                    ),
                },
                Some(ExprAst::Number { value, .. }) => {
                    iface.insert(key.clone(), Opd::Lit(*value));
                    kept_out.insert(key);
                }
                _ => {}
            }
        }
        // the formals (Language.md 11.13): not copied, with their variables and values; each application reads
        // the value that the expansion made for it
        for (entity, a) in &records {
            if entity == "moqui.math.Transformation"
                && get(a, "transformationTypeEnumId") == Some("TtOperatorFormal")
                && let Some(id) = get(a, "transformationId")
            {
                kept_out.insert((entity.clone(), id.to_string()));
                for (f, e) in [
                    ("resultTensorId", "moqui.math.Tensor"),
                    ("resultMatrixId", "moqui.math.Matrix"),
                    ("resultVectorId", "moqui.math.Vector"),
                    ("resultParameterId", "moqui.math.Parameter"),
                ] {
                    if let Some(r) = get(a, f) {
                        kept_out.insert((e.to_string(), r.to_string()));
                    }
                }
                for (oe, o) in &records {
                    if oe == "moqui.math.TransformationOperand"
                        && get(o, "transformationId") == Some(id)
                        && get(o, "operandTypeEnumId") == Some("TotFormalVariable")
                    {
                        for (f, e) in [
                            ("operandTensorId", "moqui.math.Tensor"),
                            ("operandMatrixId", "moqui.math.Matrix"),
                            ("operandVectorId", "moqui.math.Vector"),
                            ("operandParameterId", "moqui.math.Parameter"),
                        ] {
                            if let Some(r) = get(o, f) {
                                kept_out.insert((e.to_string(), r.to_string()));
                            }
                        }
                    }
                }
            }
        }
        // an application that is a formula of its own (`u ≔ F(x)`) stays, reading the value alone as `u ≔ v` does
        // (`TotSingle`); one inside a formula is replaced by the value
        let mut alone: HashMap<String, Opd> = HashMap::new();
        for (tid, value) in applications {
            match self.d().syms.get(value.as_str()).cloned() {
                Some(sym) => {
                    let opd = self.sym_val(&sym, Vec::new()).opd;
                    let own = of("moqui.math.Transformation", "transformationId", tid).is_some_and(|t| get(t, "parentTransformationId").is_none());
                    if own {
                        alone.insert(tid.clone(), opd);
                        continue;
                    }
                    let key = ("moqui.math.Transformation".to_string(), tid.clone());
                    iface.insert(key.clone(), opd);
                    kept_out.insert(key);
                }
                None => self.error(
                    codes::FORMAL,
                    text!("`${o}`: `${v}`, the value of an application of a formal, is not a symbol here (Language.md 11.13)", o = occurrence, v = value.as_str()),
                ),
            }
        }
        // a number only a removed application read (`F(2)`): not copied
        let removed: Vec<String> =
            kept_out.iter().filter(|(e, _)| e == "moqui.math.Transformation").map(|(_, t)| t.clone()).collect();
        for (e, o) in &records {
            if e == "moqui.math.TransformationOperand"
                && get(o, "transformationId").is_some_and(|t| removed.iter().any(|r| r == t))
                && let Some(p) = get(o, "operandParameterId")
                && of("moqui.math.Parameter", "parameterId", p).is_some_and(|a| get(a, "parameterAlias").is_none())
            {
                kept_out.insert(("moqui.math.Parameter".to_string(), p.to_string()));
            }
        }
        // the indexing system of an array that is not copied is not either (Language.md 8.3): one per array
        let indexing: Vec<(String, String)> = records
            .iter()
            .filter(|(e, a)| {
                matches!(e.as_str(), "moqui.math.Tensor" | "moqui.math.Vector" | "moqui.math.Matrix")
                    && key_field(e, a).and_then(|k| get(a, &k)).is_some_and(|id| kept_out.contains(&(e.clone(), id.to_string())))
            })
            .filter_map(|(_, a)| get(a, "coordinateSystemId"))
            .filter(|cs| {
                of("moqui.math.CoordinateSystem", "coordinateSystemId", cs)
                    .is_some_and(|c| get(c, "coordinateSystemTypeEnumId") == Some("CstIndexed"))
            })
            .map(|cs| ("moqui.math.CoordinateSystem".to_string(), cs.to_string()))
            .collect();
        kept_out.extend(indexing);
        let dropped = |t: &str| kept_out.contains(&("moqui.math.Transformation".to_string(), t.to_string()));
        // the definitions of scalars the copy does not have
        let skipped_defs: HashSet<String> = records
            .iter()
            .filter(|(e, a)| {
                e == "moqui.math.Parameter" && get(a, "parameterId").is_some_and(|id| kept_out.contains(&(e.clone(), id.to_string())))
            })
            .filter_map(|(_, a)| get(a, "parameterDefId").map(str::to_string))
            .collect();
        let parent_entity = |field: &str| match field {
            "tensorId" => "moqui.math.Tensor",
            "coordinateSystemId" => "moqui.math.CoordinateSystem",
            "vectorId" => "moqui.math.Vector",
            "matrixId" => "moqui.math.Matrix",
            _ => "moqui.basic.Enumeration",
        };
        let is_child_of_kept = |entity: &str, a: &Fields| {
            CHILDREN.iter().any(|(e, f)| *e == entity && get(a, f).is_some_and(|p| kept_out.contains(&(parent_entity(f).to_string(), p.to_string()))))
        };
        // every other record is copied, with a new id
        let mut copied: Vec<(String, Fields)> = Vec::new();
        for (entity, a) in &records {
            if OWN.contains(&entity.as_str()) || is_child_of_kept(entity, a) {
                continue;
            }
            if entity == "moqui.math.TransformationOperand" && get(a, "transformationId").is_some_and(dropped) {
                continue;
            }
            if entity == "moqui.math.ParameterDef" && get(a, "parameterDefId").is_some_and(|d| skipped_defs.contains(d)) {
                continue;
            }
            if let Some(k) = key_field(entity, a)
                && let Some(id) = get(a, &k)
            {
                if kept_out.contains(&(entity.clone(), id.to_string())) {
                    continue;
                }
                map.entry(id.to_string()).or_insert_with(|| fresh(id));
            }
            copied.push((entity.clone(), a.clone()));
        }
        // the fields rewritten: an operand of the interface as the operand of what it is bound to, the other
        // references through the map, the names through the occurrence
        let set_name = |label: &str| match bound(label) {
            Some(ExprAst::Ident { name, .. }) => name.clone(),
            _ => label.to_string(),
        };
        const OPERANDS: [(&str, &str); 5] = [
            ("operandTransformationId", "moqui.math.Transformation"),
            ("operandParameterId", "moqui.math.Parameter"),
            ("operandVectorId", "moqui.math.Vector"),
            ("operandMatrixId", "moqui.math.Matrix"),
            ("operandTensorId", "moqui.math.Tensor"),
        ];
        for (entity, mut a) in copied {
            if entity == "moqui.math.TransformationOperand"
                && let Some(t) = get(&a, "transformationId")
                && let Some(opd) = alone.get(t).cloned()
            {
                if get(&a, "operandTypeEnumId") == Some("TotSingle") {
                    let tid = map.get(t).cloned().unwrap_or_default();
                    let role = self.typed_role("TotSingle", &opd);
                    self.operand_record(&tid, 0, &role, &opd);
                }
                continue;
            }
            let own = key_field(&entity, &a).and_then(|k| get(&a, &k).map(str::to_string));
            if entity == "moqui.math.TransformationOperand"
                && let Some((field, opd)) = OPERANDS
                    .iter()
                    .find_map(|(f, e)| get(&a, f).and_then(|v| iface.get(&(e.to_string(), v.to_string()))).map(|o| (*f, o.clone())))
            {
                let tid = get(&a, "transformationId").and_then(|t| map.get(t)).cloned().unwrap_or_default();
                let index = get(&a, "operandIndex").unwrap_or("0").to_string();
                let opd = match opd {
                    Opd::Lit(x) => {
                        let oid = format!("{tid}_Op_{index}");
                        self.push(
                            "moqui.math.Parameter",
                            &oid,
                            vec![
                                ("parameterId", oid.clone()),
                                ("parameterDefId", "PdGenericDecimal".into()),
                                ("numericValue", fmt_num(x)),
                            ],
                        );
                        Opd::Param(oid)
                    }
                    other => other,
                };
                let role = self.typed_role(get(&a, "operandTypeEnumId").unwrap_or("TotSingle"), &opd);
                a.remove(field);
                self.operand_record(&tid, index.parse().unwrap_or(0), &role, &opd);
                continue;
            }
            for (k, v) in a.iter_mut() {
                if points(&entity, k)
                    && let Some(new) = map.get(v.as_str())
                {
                    *v = new.clone();
                }
            }
            if let Some(sym) = a.get_mut("symbol") {
                *sym = format!("{occurrence}.{sym}");
            }
            if let Some(alias) = a.get_mut("parameterAlias") {
                *alias = format!("{occurrence}.{alias}");
            }
            if let Some(label) = a.get_mut("label") {
                *label = set_name(label);
            }
            if let Some(sv) = get(&a, "symbolicValue").map(str::to_string) {
                // a setting that names a scalar: the number it is bound to, or that of a constant of the definition
                let value = match bound(&sv) {
                    Some(ExprAst::Number { value, .. }) => Some(Ok(*value)),
                    Some(ExprAst::Ident { name, .. }) => {
                        Some(self.d().syms.get(name.as_str()).and_then(|s| s.value).ok_or_else(|| name.clone()))
                    }
                    _ => None,
                };
                match value {
                    Some(Ok(v)) => {
                        a.remove("symbolicValue");
                        a.insert("numericValue".into(), fmt_num(v));
                    }
                    Some(Err(name)) => {
                        a.insert("symbolicValue".into(), name);
                    }
                    None => {}
                }
            }
            let id = own.as_deref().and_then(|o| map.get(o)).cloned().unwrap_or_else(|| "#".to_string());
            self.out.push(IrRecord {
                entity,
                attrs: a.into_iter().collect(),
                id,
                span: self.span,
            });
        }
    }

    /// The computed symbols `outputs`: their results made again in the definition's shapes, and their links.
    fn output_symbols(
        &mut self,
        names: &[(String, ExprAst)],
        outputs: &[(String, DomainAst)],
        outputs_of: &[(String, String, String, bool)],
        records: &[(String, Fields)],
    ) {
        for (name, domain) in outputs {
            let original = names
                .iter()
                .find(|(_, e)| matches!(e, ExprAst::Ident { name: n, .. } if n == name))
                .map(|(x, _)| x.clone());
            let Some((original, trans, result, tensor)) = original.and_then(|x| outputs_of.iter().find(|(s, ..)| *s == x).cloned()) else {
                continue;
            };
            // a scalar: its parameter made again in its place, as the text makes the value of a formula
            let of = |entity: &str, field: &str, id: &str| records.iter().find(|(e, a)| e == entity && get(a, field) == Some(id)).map(|(_, a)| a);
            let scalar = records
                .iter()
                .find(|(e, a)| e == "moqui.math.Transformation" && get(a, "symbol") == Some(original.as_str()))
                .and_then(|(_, t)| get(t, "resultParameterId"))
                .and_then(|p| of("moqui.math.Parameter", "parameterId", p));
            if let Some(p) = scalar {
                let def = get(p, "parameterDefId").and_then(|d| of("moqui.math.ParameterDef", "parameterDefId", d));
                let field = |f: &str| def.and_then(|d| get(d, f)).map(str::to_string);
                let ptype = field("parameterTypeEnumId").unwrap_or_else(|| "PtNumberDecimal".into());
                let purpose = field("purposeEnumId").unwrap_or_else(|| "PpMathModel".into());
                let u = get(p, "parameterUomId").map(str::to_string).zip(field("uomTypeEnumId"));
                let code = self.local_id(name);
                self.scalar_records(name, &result, &code, &ptype, &purpose, None, None, u, None);
                let mut sym = self.d().syms.get(name.as_str()).cloned().expect("scalar");
                sym.trans = Some(trans.clone());
                self.add_sym(name, sym);
                let at = self.d().links.len();
                self.dm().links.insert(at, Link::trans(&trans, None));
                continue;
            }
            let shape = self.dims(&domain.shape);
            let elem = elem_of(&domain.kind);
            let mut sym;
            if result.is_empty() {
                sym = Sym::new(Kind::Scalar, trans.clone());
            } else if tensor {
                self.tensor_record(&result, Some(name), &shape, elem, None);
                sym = Sym::new(Kind::Tensor, result.clone());
                sym.elem = elem;
                // a subset the component computes stays a subset of its carrier (Language.md 8.18, B2)
                let subset = records
                    .iter()
                    .find(|(e, a)| e == "moqui.math.Transformation" && get(a, "symbol") == Some(original.as_str()))
                    .and_then(|(_, t)| get(t, "resultTensorId"))
                    .and_then(|r| of("moqui.math.Tensor", "tensorId", r))
                    .is_some_and(|t| get(t, "purposeEnumId") == Some("TpSubset"));
                if let (true, [carrier]) = (subset, domain.shape.as_slice()) {
                    if let Some(i) = self.out.iter().rposition(|r| r.entity == "moqui.math.Tensor" && r.id == result) {
                        self.set_attr(i, "purposeEnumId", "TpSubset".into());
                    }
                    self.dm().subsets.insert(name.clone(), carrier.clone());
                    self.bools.insert(trans.clone());
                    self.bools.insert(result.clone());
                }
                // a relation the component computes stays a relation of its sets (Language.md 8.18, B3)
                if subset && domain.shape.len() > 1 {
                    if let Some(i) = self.out.iter().rposition(|r| r.entity == "moqui.math.Tensor" && r.id == result) {
                        self.set_attr(i, "purposeEnumId", "TpSubset".into());
                    }
                    self.dm().relations.insert(name.clone(), domain.shape.clone());
                    self.bools.insert(trans.clone());
                    self.bools.insert(result.clone());
                }
                // the unit of the component's output, on its link
                let uom = records
                    .iter()
                    .find(|(e, a)| e == "moqui.math.Transformation" && get(a, "symbol") == Some(original.as_str()))
                    .and_then(|(_, t)| get(t, "resultTensorId"))
                    .and_then(|r| {
                        records.iter().find(|(e, l)| {
                            e == "moqui.math.MathModelData" && get(l, "tensorId") == Some(r) && get(l, "purposeEnumId") == Some("MmdpModelOutputs")
                        })
                    })
                    .and_then(|(_, l)| get(l, "uomId"))
                    .map(str::to_string);
                self.dm().links.push(Link {
                    data_type: Some("MmdtTensor".into()),
                    purpose: Some("MmdpModelOutputs".into()),
                    field: "tensorId",
                    id: Some(result.clone()),
                    uom,
                    mesh_group: None,
                    space: None,
                });
            } else {
                // a vector or a matrix: its record was copied
                sym = Sym::new(Kind::Matrix, result.clone());
            }
            sym.shape = shape;
            sym.trans = Some(trans.clone());
            self.add_sym(name, sym);
            // the transformation's link before its result's, as a formula of the text has them
            let at = self.d().links.len() - usize::from(tensor);
            self.dm().links.insert(at, Link::trans(&trans, None));
        }
    }
}

/// The new id of a copied record: `<definition>_<occurrence>.<rest>`, `<rest>` the old id without the component's
/// prefix when it has one, the whole old id otherwise (Language.md 11.11).
fn fresh(def: &str, component: &str, occurrence: &str, old: &str) -> String {
    let rest = old.strip_prefix(&format!("{component}_")).unwrap_or(old);
    format!("{def}_{}.{rest}", transliterate_ascii(occurrence))
}

/// The computed symbols of a component for an occurrence: each one's name in the component, its new
/// transformation, its new result, and whether that is a tensor.
fn computed_of(def: &str, component: &str, occurrence: &str, records: &[(String, Fields)]) -> Vec<(String, String, String, bool)> {
    let of = |entity: &str, field: &str, id: &str| records.iter().find(|(e, a)| e == entity && get(a, field) == Some(id)).map(|(_, a)| a);
    let mut out = Vec::new();
    for (e, l) in records {
        if e != "moqui.math.MathModelData"
            || get(l, "mathModelDefId") != Some(component)
            || get(l, "dataTypeEnumId") != Some("MmdtTransformation")
            || get(l, "purposeEnumId").is_some()
        {
            continue;
        }
        if let Some(id) = get(l, "transformationId")
            && let Some(t) = of("moqui.math.Transformation", "transformationId", id)
            && let Some(sym) = get(t, "symbol")
        {
            let result = ["resultTensorId", "resultMatrixId", "resultVectorId", "resultParameterId"].into_iter().find_map(|f| get(t, f));
            out.push((
                sym.to_string(),
                fresh(def, component, occurrence, id),
                result.map(|r| fresh(def, component, occurrence, r)).unwrap_or_default(),
                get(t, "resultTensorId").is_some(),
            ));
        }
    }
    out
}
