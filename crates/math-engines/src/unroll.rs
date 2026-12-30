//! The blocks `∀ ℓ ∈ L:` over a set whose members come with the run (Language.md 8.7): their iterations in place of
//! the block, before an engine reads the model. The records hold the block once, with `⁽ˡ⁾` and `⁽ˡ⁺¹⁾` in the symbols.

use crate::model::{Attrs, ModelView, SymbolKind};
use crate::tensor::TensorData;
use crate::{Inputs, MathError, text};
use math_ir::closure::{children, entity_name, own_field, own_id_field, target_of};
use math_ir::{MathIr, primary_id_for};
use std::collections::{BTreeMap, BTreeSet, HashMap};

const EACH: &str = "⁽ˡ⁾";
const NEXT: &str = "⁽ˡ⁺¹⁾";
const OBJECTS: [&str; 4] = ["Parameter", "Vector", "Matrix", "Tensor"];

/// A model with its blocks unrolled.
#[derive(Debug)]
pub struct Unrolled {
    pub ir: MathIr,
    /// The record of the block that each new record comes from, for the place of an error.
    pub origin: BTreeMap<String, String>,
}

/// A record by its kind (`Tensor`) and id.
type Key = (&'static str, String);

fn symbol_field(kind: &str) -> &'static str {
    if kind == "Parameter" {
        "parameterAlias"
    } else {
        "symbol"
    }
}

fn superscript(n: i64) -> String {
    let digit = |c: char| {
        c.to_digit(10)
            .map_or(c, |d| ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'][d as usize])
    };
    n.to_string().chars().map(digit).collect()
}

/// The symbol at member `v`: `h⁽ˡ⁺¹⁾` at 2 is `h⁽³⁾`.
fn at(symbol: &str, v: i64) -> String {
    symbol
        .replace(NEXT, &format!("⁽{}⁾", superscript(v + 1)))
        .replace(EACH, &format!("⁽{}⁾", superscript(v)))
}

/// What is repeated over one set.
#[derive(Default)]
struct Repeated {
    blocks: BTreeSet<String>,
    /// The transformations of its blocks, nested ones too.
    body: BTreeSet<String>,
    objects: Vec<Key>,
    members: Vec<i64>,
}

/// The model of `ir` with the iterations of its blocks in their place, and the `inputs` of a family one by one; `None`
/// when it has no such block. `limit` is the most records the blocks may give.
pub fn unroll(
    ir: &MathIr,
    model_id: Option<&str>,
    inputs: &mut Inputs,
    limit: usize,
) -> Result<Option<Unrolled>, MathError> {
    let repeats = |a: &Attrs| a.contains_key("indexEnumTypeId") && a.len() > 1;
    if !ir
        .entities
        .get("moqui.math.MathModelData")
        .is_some_and(|m| m.values().any(repeats))
    {
        return Ok(None);
    }
    let mut view = ModelView::new(ir, model_id)?;
    let mut sets: BTreeMap<String, Repeated> = BTreeMap::new();
    for row in view.model_data() {
        let Some(set) = row.get("indexEnumTypeId") else {
            continue;
        };
        if let Some(t) = row.get("transformationId") {
            if view
                .transformation(t)
                .and_then(|a| a.get("transformationTypeEnumId"))
                .map(String::as_str)
                == Some("TtForAll")
            {
                sets.entry(set.clone()).or_default().blocks.insert(t.clone());
            }
        } else if let Some((kind, id)) = OBJECTS.iter().find_map(|k| Some((*k, row.get(&own_field(k))?))) {
            sets.entry(set.clone()).or_default().objects.push((kind, id.clone()));
        }
    }
    if sets.is_empty() {
        return Ok(None);
    }
    // the members come first: they give the rest of the inputs their names
    let is_set = |n: &String| view.symbol(n).is_some_and(|s| s.kind == SymbolKind::Set);
    let given = Inputs {
        sets: inputs.sets.clone(),
        tensors: inputs
            .tensors
            .iter()
            .filter(|(n, _)| is_set(n))
            .map(|(n, t)| (n.clone(), t.clone()))
            .collect(),
        ..Default::default()
    };
    view.bind_inputs(&given)?;

    let transformations = &ir
        .entities
        .get("moqui.math.Transformation")
        .cloned()
        .unwrap_or_default();
    let mut nested: HashMap<&String, Vec<&String>> = HashMap::new();
    for (id, t) in transformations {
        if let Some(p) = t.get("parentTransformationId") {
            nested.entry(p).or_default().push(id);
        }
    }
    let mut records = 0usize;
    for (set, repeated) in &mut sets {
        repeated.members = members(&view, set)?;
        let mut next: Vec<&String> = repeated.blocks.iter().collect();
        while let Some(t) = next.pop() {
            for child in nested.get(t).into_iter().flatten() {
                if repeated.body.insert((*child).clone()) {
                    next.push(child);
                }
            }
        }
        let each = repeated.body.len() + repeated.objects.len();
        records = records.saturating_add(each.saturating_mul(repeated.members.len()));
        if records > limit {
            return Err(MathError::coded(
                "E030",
                text!(
                    "the block ∀ ℓ ∈ ${set} with ${members} members gives ${records} records, beyond max-unrolled-records (${limit})",
                    set = view.set_name(set),
                    members = repeated.members.len(),
                    records,
                    limit
                ),
                set,
            ));
        }
    }
    let mut work = Work {
        ir: ir.clone(),
        origin: BTreeMap::new(),
        template: HashMap::new(),
        by_symbol: HashMap::new(),
        made: HashMap::new(),
    };
    for s in view.symbols() {
        if let Some(kind) = OBJECTS.iter().find(|k| entity_name(k) == s.entity)
            && !s.name.contains("⁽ˡ")
        {
            work.by_symbol.insert(s.name.clone(), (*kind, s.record.clone()));
        }
    }
    for (set, repeated) in &sets {
        for (kind, id) in &repeated.objects {
            let symbol = view
                .record(&entity_name(kind), id)
                .and_then(|a| a.get(symbol_field(kind)))
                .cloned();
            work.template
                .insert((*kind, id.clone()), (set.clone(), symbol.unwrap_or_default()));
        }
        for t in repeated.body.iter().chain(&repeated.blocks) {
            work.template
                .insert(("Transformation", t.clone()), (set.clone(), String::new()));
        }
    }
    split_inputs(&sets, &work, &view, inputs)?;

    let data: Vec<(String, Attrs)> = view
        .model_data()
        .into_iter()
        .filter(|a| repeats(a))
        .filter_map(|a| Some((a.get("mathModelDataId")?.clone(), a.clone())))
        .collect();
    drop(view);
    for repeated in sets.values() {
        // an object at ⁽ˡ⁾ before the one at ⁽ˡ⁺¹⁾: the first iteration reads the start, the others the value before
        for v in &repeated.members {
            for (kind, id) in &repeated.objects {
                work.object(kind, id, *v);
            }
        }
    }
    for repeated in sets.values() {
        for v in &repeated.members {
            for t in &repeated.body {
                work.transformation(t, *v, &repeated.blocks)?;
            }
        }
    }
    work.owned(ir, &sets)?;
    for (row, attrs) in &data {
        work.link(row, attrs, &sets)?;
    }
    work.outside(&sets)?;
    Ok(Some(Unrolled {
        ir: work.ir,
        origin: work.origin,
    }))
}

/// The members of `set`, whole numbers that increase.
fn members(view: &ModelView<'_>, set: &str) -> Result<Vec<i64>, MathError> {
    let names = view.set_members(set).ok_or_else(|| view.no_members(set))?;
    let numbers: Option<Vec<i64>> = names.iter().map(|m| m.parse().ok()).collect();
    match numbers {
        // no member is a block of no iteration (B0.1): what follows it reads the start
        Some(n) if n.windows(2).all(|w| w[0] < w[1]) && n.last().is_none_or(|l| *l < i64::MAX) => Ok(n),
        _ => Err(MathError::coded(
            "E007",
            text!(
                "${set}: the members of a block ∀ are whole numbers that increase, not ${members}",
                set = view.set_name(set),
                members = names.join(", ")
            ),
            set,
        )),
    }
}

/// `W⁽ˡ⁾` in the inputs, one array for each member on its first axis, as `W⁽⁰⁾`, `W⁽¹⁾`, ….
fn split_inputs(
    sets: &BTreeMap<String, Repeated>,
    work: &Work,
    view: &ModelView<'_>,
    inputs: &mut Inputs,
) -> Result<(), MathError> {
    for (set, repeated) in sets {
        let symbols = repeated
            .objects
            .iter()
            .filter_map(|key| Some((&key.1, &work.template.get(key)?.1)));
        for (id, symbol) in symbols.filter(|(_, s)| s.ends_with(EACH)) {
            let Some(all) = inputs.tensors.remove(symbol) else {
                continue;
            };
            let count = repeated.members.len();
            if all.shape.first() != Some(&count) {
                return Err(MathError::coded(
                    "E003",
                    text!(
                        "${name} has shape ${shape}, and its first axis is one for each of the ${count} members of ${set}",
                        name = symbol,
                        shape = format!("{:?}", all.shape),
                        count,
                        set = view.set_name(set)
                    ),
                    id,
                ));
            }
            let size = all.data.len().checked_div(count).unwrap_or(0);
            for (k, v) in repeated.members.iter().enumerate() {
                let name = at(symbol, *v);
                if inputs.tensors.contains_key(&name) {
                    return Err(MathError::at(
                        text!(
                            "the inputs give ${name} twice: alone and in ${family}",
                            name,
                            family = symbol
                        ),
                        id,
                    ));
                }
                let at = k * size..(k + 1) * size;
                let one = TensorData {
                    shape: all.shape[1..].to_vec(),
                    data: all.data[at.clone()].to_vec(),
                    imaginary: all.imaginary.as_ref().map(|im| im[at].to_vec()),
                };
                inputs.tensors.insert(name, one);
            }
        }
    }
    Ok(())
}

struct Work {
    ir: MathIr,
    origin: BTreeMap<String, String>,
    /// The records of the blocks and families, with their set and, of an object, its symbol.
    template: HashMap<Key, (String, String)>,
    /// The objects there are, by symbol.
    by_symbol: HashMap<String, Key>,
    /// The new records of each object, by member.
    made: HashMap<(Key, i64), String>,
}

impl Work {
    fn insert(&mut self, kind: &str, template: &str, attrs: Attrs) {
        let entity = entity_name(kind);
        let key = primary_id_for(&entity, &attrs);
        self.origin.insert(key.clone(), template.to_string());
        self.ir.insert_record(entity, key, attrs);
    }

    /// The object `id` at member `v`: the one that has its symbol already, else a new one.
    fn object(&mut self, kind: &'static str, id: &str, v: i64) {
        let key = (kind, id.to_string());
        let symbol = at(&self.template[&key].1, v);
        if self.by_symbol.contains_key(&symbol) {
            return;
        }
        let Some(mut attrs) = self.ir.entities.get(&entity_name(kind)).and_then(|m| m.get(id)).cloned() else {
            return;
        };
        let new = format!("{id}.{v}");
        attrs.insert(own_field(kind), new.clone());
        attrs.insert(symbol_field(kind).to_string(), symbol.clone());
        self.insert(kind, id, attrs);
        self.by_symbol.insert(symbol, (kind, new.clone()));
        self.made.insert((key, v), new);
    }

    fn transformation(&mut self, id: &str, v: i64, blocks: &BTreeSet<String>) -> Result<(), MathError> {
        let mut attrs = self.ir.entities["moqui.math.Transformation"][id].clone();
        if attrs.get("parentTransformationId").is_some_and(|p| blocks.contains(p)) {
            attrs.remove("parentTransformationId");
        }
        if let Some(s) = attrs.get_mut("symbol") {
            *s = at(s, v);
        }
        attrs = self.read_at("moqui.math.Transformation", &attrs, v)?;
        attrs.insert("transformationId".into(), format!("{id}.{v}"));
        self.insert("Transformation", id, attrs);
        Ok(())
    }

    /// `attrs` with what it names of the blocks and families at member `v`.
    fn read_at(&self, entity: &str, attrs: &Attrs, v: i64) -> Result<Attrs, MathError> {
        let mut out = Attrs::new();
        for (field, value) in attrs {
            let kind = target_of(entity, field);
            let Some((kind, (_, symbol))) = kind.and_then(|k| Some((k, self.template.get(&(k, value.clone()))?)))
            else {
                out.insert(field.clone(), value.clone());
                continue;
            };
            if kind == "Transformation" {
                out.insert(field.clone(), format!("{value}.{v}"));
                continue;
            }
            let symbol = at(symbol, v);
            let Some((now, id)) = self.by_symbol.get(&symbol) else {
                return Err(MathError::coded(
                    "E005",
                    text!(
                        "${symbol} is not there: ${member} is not a member of its set",
                        symbol,
                        member = v
                    ),
                    value,
                ));
            };
            // the start of a step can be a `Matrix` where the others are a `Tensor`
            out.insert(field.replace(kind, now), id.clone());
        }
        Ok(out)
    }

    /// The records that belong to one of a block or a family: operands, axes, components, what a decomposition gives.
    fn owned(&mut self, ir: &MathIr, sets: &BTreeMap<String, Repeated>) -> Result<(), MathError> {
        // the records of the model by the one they belong to, read once for each kind
        let mut index: HashMap<(&str, &str), HashMap<&String, Vec<(&String, &Attrs)>>> = HashMap::new();
        let mut owners: Vec<(&'static str, String, Option<Key>)> = Vec::new();
        for (kind, id) in self.template.keys() {
            owners.push((kind, id.clone(), None));
        }
        let mut gone: Vec<(String, String)> = Vec::new();
        while let Some((kind, id, root)) = owners.pop() {
            let root = root.unwrap_or_else(|| (kind, id.clone()));
            let members = &sets[&self.template[&root].0].members;
            for (child, field) in children(kind)
                .iter()
                .filter(|(c, _)| *c != "Transformation" && *c != "ApproximatedFunction")
            {
                let entity = entity_name(child);
                let by_owner = index.entry((child, field)).or_insert_with(|| {
                    let mut found: HashMap<&String, Vec<(&String, &Attrs)>> = HashMap::new();
                    for (key, a) in ir.entities.get(&entity).into_iter().flatten() {
                        if let Some(owner) = a.get(*field) {
                            found.entry(owner).or_default().push((key, a));
                        }
                    }
                    found
                });
                // a record that extends its owner (`MatrixDecomposition`) has no id of its own: `read_at` gives the
                // owner's key the member's
                let own = own_id_field(&entity);
                for (key, attrs) in by_owner.get(&id).cloned().unwrap_or_default() {
                    for v in members {
                        // a step whose value another record has: the start keeps its own axes
                        if root.0 != "Transformation" && !self.made.contains_key(&(root.clone(), *v)) {
                            continue;
                        }
                        let mut new = self.read_at(&entity, attrs, *v)?;
                        if let Some(own_id) = own.as_ref().and_then(|own| new.get_mut(own)) {
                            *own_id = format!("{own_id}.{v}");
                        }
                        if kind != root.0 {
                            new.insert(field.to_string(), format!("{id}.{v}"));
                        }
                        self.insert(child, key, new);
                    }
                    if let Some(own_id) = own.as_ref().and_then(|own| attrs.get(own)) {
                        owners.push((child, own_id.clone(), Some(root.clone())));
                    }
                    gone.push((entity.clone(), key.clone()));
                }
            }
        }
        for (entity, key) in gone {
            self.ir.entities.get_mut(&entity).expect("its records").remove(&key);
        }
        Ok(())
    }

    /// The `MathModelData` of a block, gone, or of what it repeats, one for each new record.
    fn link(&mut self, row: &str, attrs: &Attrs, sets: &BTreeMap<String, Repeated>) -> Result<(), MathError> {
        let repeated = &sets[&attrs["indexEnumTypeId"]];
        let object = OBJECTS
            .iter()
            .find_map(|k| Some((*k, attrs.get(&own_field(k))?.clone())));
        let block = attrs
            .get("transformationId")
            .is_some_and(|t| repeated.blocks.contains(t));
        if object.is_none() && !attrs.contains_key("transformationId") {
            return Ok(());
        }
        for v in repeated.members.iter().filter(|_| !block) {
            if object
                .as_ref()
                .is_some_and(|o| !self.made.contains_key(&(o.clone(), *v)))
            {
                continue;
            }
            let mut new = self.read_at("moqui.math.MathModelData", attrs, *v)?;
            new.remove("indexEnumTypeId");
            new.insert("mathModelDataId".into(), format!("{row}.{v}"));
            self.insert("MathModelData", row, new);
        }
        self.ir
            .entities
            .get_mut("moqui.math.MathModelData")
            .expect("its rows")
            .remove(row);
        Ok(())
    }

    /// Takes the blocks and families away: what stays names their last value.
    fn outside(&mut self, sets: &BTreeMap<String, Repeated>) -> Result<(), MathError> {
        // the symbol of what each step of a block gives (`h⁽ˡ⁺¹⁾`), for a block of no iteration
        let mut gives: HashMap<String, String> = HashMap::new();
        for ((kind, id), _) in self.template.iter().filter(|((k, _), _)| *k == "Transformation") {
            let given = self.ir.entities.get(&entity_name(kind)).and_then(|m| m.get(id)).and_then(|t| {
                t.iter().find_map(|(field, value)| {
                    let object = target_of("moqui.math.Transformation", field).filter(|_| field.starts_with("result"))?;
                    Some(self.template.get(&(object, value.clone()))?.1.clone())
                })
            });
            if let Some(symbol) = given {
                gives.insert(id.clone(), symbol);
            }
        }
        for (kind, id) in self.template.keys() {
            if let Some(m) = self.ir.entities.get_mut(&entity_name(kind)) {
                m.remove(id);
            }
        }
        let mut changed: Vec<(String, String, Attrs)> = Vec::new();
        for (entity, records) in &self.ir.entities {
            for (key, attrs) in records {
                let last = attrs.iter().find_map(|(field, value)| {
                    let (set, _) = self.template.get(&(target_of(entity, field)?, value.clone()))?;
                    sets[set].members.last()
                });
                if let Some(v) = last {
                    changed.push((entity.clone(), key.clone(), self.read_at(entity, attrs, *v)?));
                } else if attrs.iter().any(|(f, v)| target_of(entity, f).is_some_and(|k| self.template.contains_key(&(k, v.clone())))) {
                    changed.push((entity.clone(), key.clone(), self.read_start(entity, attrs, &gives)?));
                }
            }
        }
        for (entity, key, attrs) in changed {
            self.ir.insert_record(entity, key, attrs);
        }
        Ok(())
    }

    /// What follows a block of no iteration (its set has no member, Language.md 8.18, B0.1): `h⁽ᴸ⁾`, the value after
    /// the last step, is the start `h⁽⁰⁾`, as the composition of no step is the identity. A value of a step itself
    /// (`a⁽ˡ⁾`) has none.
    fn read_start(&self, entity: &str, attrs: &Attrs, gives: &HashMap<String, String>) -> Result<Attrs, MathError> {
        let mut out = Attrs::new();
        for (field, value) in attrs {
            let Some((kind, (set, symbol))) = target_of(entity, field).and_then(|k| Some((k, self.template.get(&(k, value.clone()))?)))
            else {
                out.insert(field.clone(), value.clone());
                continue;
            };
            let symbol = if kind == "Transformation" { gives.get(value).cloned().unwrap_or_default() } else { symbol.clone() };
            let base = symbol.strip_suffix(NEXT).unwrap_or_default();
            let digits = |m: &str| !m.is_empty() && m.chars().all(|c| "⁰¹²³⁴⁵⁶⁷⁸⁹⁻".contains(c));
            let starts: Vec<&(&'static str, String)> = self
                .by_symbol
                .iter()
                .filter(|(name, _)| !base.is_empty() && name.strip_prefix(base).and_then(|r| r.strip_prefix('⁽')?.strip_suffix('⁾')).is_some_and(digits))
                .map(|(_, at)| at)
                .collect();
            let [(object, id)] = starts.as_slice() else {
                return Err(MathError::coded(
                    "E005",
                    text!(
                        "${symbol} has no value: the block ∀ ℓ ∈ ${set} has no member, and only what follows its last step reads its start",
                        symbol = if symbol.is_empty() { value.clone() } else { symbol },
                        set = set.clone()
                    ),
                    value,
                ));
            };
            if kind == "Transformation" {
                // the start's own transformation (`h⁽⁰⁾ ≔ 2 x`), or the start itself when it is data
                let made = self.ir.entities.get("moqui.math.Transformation").and_then(|ts| {
                    ts.iter().find_map(|(t, a)| a.iter().any(|(f, v)| f.starts_with("result") && v == id).then(|| t.clone()))
                });
                match made {
                    Some(t) => out.insert(field.clone(), t),
                    None => out.insert(field.replace("Transformation", object), id.clone()),
                };
            } else {
                out.insert(field.replace(kind, object), id.clone());
            }
        }
        Ok(out)
    }
}
