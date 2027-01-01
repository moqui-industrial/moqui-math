//! Lowering `.math` AST to deterministic Moqui entity records (`IrFile`), as `docs/Language.md`
//! section 8 describes.
//!
//! All 1-based to 0-based index conversions happen exclusively in `lower::index_base`.

use crate::ast::*;
use crate::catalog::{RoleOrParamMatch, resolve_named_or_homonymous};
use crate::diag::{Diagnostic, Span, Text, codes, text};
use crate::ids::transliterate_ascii;
use crate::vocab::{Vocabulary, resolve_enum_name, setting_engine, unit_abbreviation};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

mod fields;
mod sets;
mod stored;
pub use stored::StoredDefinition;
mod copy;

/// Single point of 1-based -> 0-based index conversion (D12).
pub mod index_base {
    /// Converts a 1-based index from `.math` surface syntax into a 0-based Moqui index.
    #[inline]
    pub const fn one_to_zero(one_based: i64) -> i64 {
        one_based - 1
    }
}

/// One record: the entity, its attributes in emission order, its primary id (full, not shortened)
/// and the source position it comes from.
#[derive(Debug, Clone)]
pub struct IrRecord {
    pub entity: String,
    pub attrs: Vec<(String, String)>,
    pub id: String,
    pub span: Span,
}

impl IrRecord {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.attrs.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Default)]
pub struct IrFile {
    pub records: Vec<IrRecord>,
    pub defs: Vec<String>,
    pub models: Vec<String>,
    /// The records of the definitions taken from the database (Language.md 11.4): not written again.
    pub stored: Vec<(String, Vec<IrRecord>)>,
}

/// The hash of a source text: `sha256:` and the hex digest of its bytes.
pub fn source_hash(src: &str) -> String {
    format!("sha256:{}", hex(&Sha256::digest(src.as_bytes())))
}

/// Lowers a checked file, with the definitions of its models that come from the database (Language.md 11.4).
pub fn lower_file(
    ast: &FileAst,
    file: &str,
    vocab: &dyn Vocabulary,
    stored: &[StoredDefinition],
) -> Result<IrFile, Vec<Diagnostic>> {
    let mut lw = Lowerer {
        file,
        vocab,
        out: Vec::new(),
        diags: Vec::new(),
        defs: HashMap::new(),
        models: HashMap::new(),
        ir_defs: Vec::new(),
        ir_models: Vec::new(),
        span: Span::default(),
        def: None,
        loop_env: Vec::new(),
        repeated: HashMap::new(),
        reshape: None,
        value_ctx: 0,
        text_root: None,
        frames: Default::default(),
        bools: HashSet::new(),
        purpose_now: String::new(),
        complexes: HashSet::new(),
        shape_read: Default::default(),
        components: stored.iter().map(|s| (s.def.clone(), s.clone())).collect(),
        copies: HashMap::new(),
        pending: Vec::new(),
    };
    // the definitions of the database first, for the models that use them, their records kept apart
    let mut ranges = Vec::new();
    for s in stored {
        let from = lw.out.len();
        let (info, records) = stored::read(s);
        lw.out.extend(records);
        lw.defs.insert(s.def.clone(), info);
        ranges.push((s.def.clone(), from..lw.out.len()));
    }
    // a definition or a model given twice would write records of the same keys, the second over the first (M014)
    let mut first: HashMap<(bool, &str), u32> = HashMap::new();
    for item in &ast.items {
        let named = match item {
            TopItem::Definition(d) => Some((true, d.name.as_str(), d.span)),
            TopItem::Model(m) => Some((false, m.name.as_str(), m.span)),
            _ => None,
        };
        if let Some((definition, name, span)) = named {
            if let Some(line) = first.get(&(definition, name)) {
                lw.span = span;
                let message = if definition {
                    text!("the definition `${name}` is written twice: the first is at line ${line}; give this one another name", name, line = *line)
                } else {
                    text!("the model `${name}` is written twice: the first is at line ${line}; give this one another name", name, line = *line)
                };
                lw.error(codes::DUPLICATE_SYMBOL, message);
                continue;
            }
            first.insert((definition, name), span.line);
        }
        match item {
            TopItem::Definition(d) => lw.definition(d),
            TopItem::Model(m) => lw.model(m),
            TopItem::Graph(g) => lw.graph(g),
            TopItem::Category(c) => lw.category(c),
        }
    }
    if lw.diags.is_empty() {
        let mut records = Vec::new();
        let mut kept: Vec<(String, Vec<IrRecord>)> = ranges.iter().map(|(d, _)| (d.clone(), Vec::new())).collect();
        for (i, r) in lw.out.into_iter().enumerate() {
            match ranges.iter().position(|(_, range)| range.contains(&i)) {
                Some(k) => kept[k].1.push(r),
                None => records.push(r),
            }
        }
        Ok(IrFile {
            records,
            defs: lw.ir_defs,
            models: lw.ir_models,
            stored: kept,
        })
    } else {
        Err(lw.diags)
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A number as a plain decimal: no exponent, no trailing zeros (`1e-6` -> `0.000001`, `4.0` -> `4`).
pub fn fmt_num(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn space(n: i64) -> &'static str {
    match n {
        2 => "Eng2DEuclideanSpace",
        3 => "Eng3DEuclideanSpace",
        _ => "EngNDEuclideanSpace",
    }
}

fn superscript(n: i64) -> String {
    n.to_string()
        .chars()
        .map(|c| match c {
            '0' => '⁰',
            '1' => '¹',
            '2' => '²',
            '3' => '³',
            '4' => '⁴',
            '5' => '⁵',
            '6' => '⁶',
            '7' => '⁷',
            '8' => '⁸',
            '9' => '⁹',
            other => other,
        })
        .collect()
}

/// One axis of an array.
#[derive(Debug, Clone, PartialEq)]
enum Dim {
    /// A fixed size.
    N(i64),
    /// A size given by a scalar without value (dynamic, `axisSize = -1`).
    P { param_id: String, label: String },
    /// An axis indexed by a set: its size is -1 while the members are not known (a set without members, S1);
    /// in a model's own arrays it points at the model's group of members.
    S {
        label: String,
        type_id: String,
        size: i64,
        group: Option<String>,
    },
    /// An axis over the tuples of a tuple set (Language.md 8.10), the `Tensor` `tensor_id`: one element per tuple,
    /// written with `arity` indices; -1 while the tuples are not known.
    T {
        label: String,
        tensor_id: String,
        arity: usize,
        size: i64,
    },
}

impl Dim {
    fn size(&self) -> i64 {
        match self {
            Dim::N(n) => *n,
            Dim::S { size, .. } | Dim::T { size, .. } => *size,
            Dim::P { .. } => -1,
        }
    }
    fn label(&self) -> String {
        match self {
            Dim::S { label, size, .. } | Dim::T { label, size, .. } if *size < 0 => label.clone(),
            Dim::N(n) | Dim::S { size: n, .. } | Dim::T { size: n, .. } => n.to_string(),
            Dim::P { label, .. } => label.clone(),
        }
    }
    /// Whether two axes are one: the same length, given by a number or by one parameter, or the same set.
    fn same_axis(&self, other: &Dim) -> bool {
        match (self, other) {
            (Dim::N(a), Dim::N(b)) => a == b,
            (Dim::P { param_id: a, .. }, Dim::P { param_id: b, .. }) => a == b,
            (Dim::S { type_id: a, .. }, Dim::S { type_id: b, .. }) => a == b,
            _ => false,
        }
    }
    /// How many indices index notation writes for the axis.
    fn arity(&self) -> usize {
        match self {
            Dim::T { arity, .. } => *arity,
            _ => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Elem {
    Real,
    Int,
    Bool,
    Complex,
}

#[derive(Debug, Clone, PartialEq)]
enum Kind {
    Scalar,
    Vector,
    Matrix,
    Tensor,
    /// `free`: declared by `let J be a set`, the members come from each model or run.
    Set {
        type_id: String,
        members: Vec<String>,
        free: bool,
        ordered: bool,
    },
    /// `let E ⊆ I × J` (Language.md 8.10): the sets, and the tuples when the definition fixes them.
    Tuples {
        over: Vec<String>,
        tuples: Vec<Vec<String>>,
        free: bool,
    },
    Coord {
        record: usize,
        /// The n of `in ℝ^n` (Language.md 8.3); `None` for a scalar without value.
        dim: Option<i64>,
    },
    Opaque {
        content_id: String,
        codomain: Vec<Dim>,
    },
    Function,
    /// `let c be an object` (Language.md 11.17): a role that a `CategoryObject` of each model plays.
    Object,
    Patch,
    Mesh,
    Box {
        low: Vec<String>,
        high: Vec<String>,
    },
    /// A domain of the plane with its lines (Language.md 8.15), the outer first: the name of the shape and its JSON.
    Region {
        lines: Vec<(Option<String>, String)>,
    },
    /// A domain of the plane along a height, `S × [a, b]` (Language.md 8.15): the lines of S and the ends of the height.
    Solid {
        lines: Vec<(Option<String>, String)>,
        low: String,
        high: String,
    },
}

/// A symbol of a definition: what it is, the id of its object, its shape and, when `≔` defines it,
/// the transformation that computes it.
#[derive(Debug, Clone)]
struct Sym {
    kind: Kind,
    id: String,
    shape: Vec<Dim>,
    elem: Elem,
    trans: Option<String>,
    /// Scalars: the ParameterDef id, the parameter code and the unit.
    def_id: Option<String>,
    code: Option<String>,
    uom: Option<String>,
    /// A constant (`let B = 2`).
    value: Option<f64>,
    /// Declared with values in the definition (`let A = [...]`).
    valued: bool,
    /// Functions: their variables, and whether every symbol of the rule is a scalar (Language.md 8.11).
    variables: Vec<String>,
    of_scalars: bool,
}

impl DefInfo {
    /// The `Enumeration` of member `m` of the set `type_id`.
    fn member_id(&self, type_id: &str, m: &str) -> String {
        let known = self.member_ids.get(&(type_id.to_string(), m.to_string()));
        known.cloned().unwrap_or_else(|| format!("{type_id}_{}", transliterate_ascii(m)))
    }
}

impl Sym {
    fn kind_is_scalar(&self) -> bool {
        matches!(self.kind, Kind::Scalar)
    }

    fn new(kind: Kind, id: String) -> Self {
        Self {
            kind,
            id,
            shape: Vec::new(),
            elem: Elem::Real,
            trans: None,
            def_id: None,
            code: None,
            uom: None,
            value: None,
            valued: false,
            variables: Vec::new(),
            of_scalars: false,
        }
    }
}

/// A `MathModelData` of a definition, shared by all instances.
#[derive(Debug, Clone)]
struct Link {
    data_type: Option<String>,
    purpose: Option<String>,
    field: &'static str,
    id: Option<String>,
    uom: Option<String>,
    mesh_group: Option<String>,
    /// The space of a field (Language.md 8.15), in `transformationId` beside the field's own record.
    space: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct DefInfo {
    id: String,
    /// The symbols whose value is a text read from a record, `t ≔ Body(c)` (Language.md 11.17).
    texts: HashSet<String>,
    /// The names that a `≔` of the definition computes: declared before, they are no input.
    computed: HashSet<String>,
    syms: HashMap<String, Sym>,
    /// Declared symbols in order (for model values).
    order: Vec<String>,
    links: Vec<Link>,
    opt_links: Vec<Link>,
    unknowns: Vec<String>,
    /// The unknowns were declared before the objective, by a formula that names them (Language.md 8.5).
    early: bool,
    families: HashSet<String>,
    /// `h⁽ᴸ⁾`, the last value of `h` after a block over a set without members, and `h`.
    lasts: HashMap<String, String>,
    mesh_dim: Option<i64>,
    mesh_id: Option<String>,
    /// The group of the whole boundary of the mesh.
    boundary_id: Option<String>,
    /// The start of the interval of `t`.
    starts: Option<f64>,
    /// The spaces and the fields of 8.15, and the coordinates of a point.
    spaces: HashMap<String, fields::Field>,
    fields: HashMap<String, fields::Field>,
    coordinates: Vec<String>,
    model_type: Option<String>,
    constraints: usize,
    equations: usize,
    /// Blocks `∀` over sets without members, numbered as `<Def>_forall_<n>`.
    blocks: usize,
    /// Events `stop when …`, numbered as `<Def>_event_<n>`.
    events: usize,
    /// ODE states in the order of the equations that give their derivative: (symbol, order of the derivative
    /// it stands for), `ẍ = …` giving `x` and `ẋ`.
    states: Vec<(String, usize)>,
    /// Integer unknowns: whether a lower and an upper bound are known (domain, subscript bound or a constraint on
    /// the variable alone), and where they are declared. A CP model needs both (M020).
    int_bounds: Vec<(String, bool, bool, Span)>,
    /// The `Enumeration` of each member a definition of the database has, by set type and member: its id is free
    /// (Language.md 11.5).
    member_ids: HashMap<(String, String), String>,
    /// The changes of coordinates of the definition by name, `T_{a→b}` (Language.md 8.3, D9).
    frames: HashMap<String, Frame>,
    /// The subsets computed by a formula, `R ≔ P ∩ Q`, and the carrier of each (Language.md 8.18, B2).
    subsets: HashMap<String, String>,
    /// The relations computed by a comprehension over a product, `R ≔ {(x, y) ∈ A × B | P}`, and their sets
    /// (Language.md 8.18, B3).
    relations: HashMap<String, Vec<String>>,
}

/// A change of coordinates `T_{a→b}`: its systems, its form and the symbols an application uses (Language.md 8.3).
#[derive(Debug, Clone)]
struct Frame {
    source: String,
    target: String,
    homogeneous: bool,
    /// The linear part `T⃗_{a→b}` (the matrix itself for a linear map) and, for the homogeneous form, the translation
    /// `t_{a→b}` ∈ ℝⁿ.
    linear: String,
    translation: Option<String>,
}

/// A value given by a model.
#[derive(Debug, Clone)]
enum Value {
    Num(f64),
    Array(Vec<f64>),
    /// Complex numbers: the real parts and the imaginary ones.
    Complex(Vec<f64>, Vec<f64>),
    Load {
        location: String,
        manifest: Option<String>,
        /// The tensor of a `.safetensors` file.
        name: Option<String>,
    },
    /// The members of a set without members in the definition (`where J = {a, b}`), in order.
    Set(Vec<String>),
    /// The tuples of a tuple set (`where E = {(a, b), …}`), in order.
    Tuples(Vec<Vec<String>>),
    /// The `CategoryObject` of a role, `where c = "CoInchToCm"` (Language.md 11.17).
    Object(String),
}

#[derive(Debug, Clone, Default)]
struct ModelInfo {
    def: String,
    solving: Option<String>,
    /// Symbol -> value, in the order the model gives them (copied models first).
    values: Vec<(String, Value)>,
    /// The start of an unknown or of a state: a number, or the symbol whose value it takes (Language.md 8.14).
    start: Vec<(String, Result<f64, String>)>,
    /// The set of the examples of a training, `over N`.
    over: Option<String>,
    /// Engine settings of `with` by `parameterDefId` (Language.md 8.6), copied models first.
    settings: Vec<(String, SettingValue, Span)>,
}

/// An operand: a reference to an object, a transformation, a literal or an enumerated option.
#[derive(Debug, Clone, PartialEq)]
enum Opd {
    Trans(String),
    Param(String),
    Vector(String),
    Matrix(String),
    Tensor(String),
    Lit(f64),
    Enum(String),
}

#[derive(Debug, Clone)]
struct Val {
    opd: Opd,
    shape: Vec<Dim>,
    /// Index variables naming the axes (index notation, T3.4).
    axes: Vec<String>,
}

impl Val {
    fn lit(v: f64) -> Self {
        Self {
            opd: Opd::Lit(v),
            shape: Vec::new(),
            axes: Vec::new(),
        }
    }
}

/// An operand to place: a role and either an expression or a fixed operand.
enum Arg<'e> {
    Expr(&'e ExprAst),
    Fixed(Val),
    /// An operation parameter: `ParameterDef` and value.
    Param(String, f64),
    /// An operation parameter that names its `ParameterDef` and has no value: the projection of 11.17.
    Named(String),
    /// An operation parameter given by a scalar of the definition declared without value, read at the run
    /// (Language.md 8.4): `ParameterDef`, the parameter's code, the scalar's name.
    Symbol(String, String, String),
    /// An expression in index notation put on the axes of the operation by these steps, the first one innermost
    /// (Language.md 8.4).
    Aligned(&'e ExprAst, Vec<AlignStep>),
}

/// One operation that puts an operand on the axes of an element-wise operation.
#[derive(Debug, Clone, PartialEq)]
enum AlignStep {
    /// The axes in this order, 0-based.
    Permute(Vec<usize>),
    /// A new axis of length 1 at this position, 0-based.
    Unsqueeze(usize),
    /// The first axes read at these components (0-based) of the tuples of a tuple set, one axis in their place.
    Select(String, Vec<usize>),
}

/// An index, or the indices of a tuple set's tuple, bound by a `∀` or a `Σ` (Language.md 5, 8.10).
struct Bound {
    var: String,
    /// The set it ranges over, when it is a name.
    set: Option<String>,
    span: Span,
}

/// The bindings in force at a point of an expression.
#[derive(Default)]
struct Bindings {
    vars: Vec<Bound>,
    /// The tuple axes, as [`tuple_axis`] names them.
    tuples: Vec<String>,
}

/// A term of a sum after `x W + b` has been recognized as an affine map.
enum Term<'e> {
    Expr(&'e ExprAst),
    Affine(&'e ExprAst, &'e ExprAst, &'e ExprAst),
}

struct Lowerer<'a> {
    file: &'a str,
    vocab: &'a dyn Vocabulary,
    out: Vec<IrRecord>,
    diags: Vec<Diagnostic>,
    defs: HashMap<String, DefInfo>,
    models: HashMap<String, ModelInfo>,
    ir_defs: Vec<String>,
    ir_models: Vec<String>,
    span: Span,
    /// The definition being lowered.
    def: Option<DefInfo>,
    /// `ℓ = v` while unrolling.
    loop_env: Vec<(String, i64)>,
    /// The set of each object that a block `∀` over a set without members repeats, by (field, id) (Language.md 8.7).
    repeated: HashMap<(&'static str, String), String>,
    /// The `reshape(…)` that is the whole right side of the definition being lowered (its address), with the
    /// declared shape of the symbol it defines (Language.md 5).
    reshape: Option<(usize, Vec<Dim>)>,
    /// Above 0 inside an expression that is a value: a comparison there is a boolean, not a relation (2-bis b).
    value_ctx: u32,
    /// The transformation that may be a text projection: the whole right side of `t ≔ Body(c)` (Language.md 11.17).
    text_root: Option<String>,
    /// The tuple axes bound around the expression being lowered (Language.md 8.10), and whether a `∀` binds them: its
    /// relation is one per tuple.
    frames: std::cell::RefCell<Vec<(String, bool)>>,
    /// The transformations (and the symbols they define) whose value is a boolean (Language.md 8.4).
    bools: HashSet<String>,
    /// The purpose of the statement being defined, for the arrays a set expression defines on its way (8.18, B3).
    purpose_now: String,
    /// The transformations and the tensors whose value is complex (Language.md 8.4).
    complexes: HashSet<String>,
    /// The `ParameterDef`s a shape of the operation being lowered was computed from, found given by a scalar without
    /// value (Language.md 8.4): refused once the shapes are known.
    shape_read: std::rc::Rc<RefCell<Vec<String>>>,
    /// The definitions of the database the text uses as components (Language.md 11.11).
    components: HashMap<String, StoredDefinition>,
    /// The occurrences of components of the database already copied in the definition being lowered, with their
    /// computed symbols.
    copies: HashMap<String, Vec<(String, String, String, bool)>>,
    /// The occurrences whose records are still to copy, at the end of the definition: component, occurrence, names.
    pending: Vec<(String, String, Vec<(String, ExprAst)>, Vec<(String, String)>)>,
}

type Attrs = Vec<(&'static str, String)>;

/// `x_{premium}`: the vector, the member's `Enumeration` id, and whether the set is without members (S1).
type MemberAccess = (String, String, bool);

impl<'a> Lowerer<'a> {
    // ----------------------------------------------------------------- records

    fn push(&mut self, entity: &str, id: &str, attrs: Attrs) -> usize {
        self.out.push(IrRecord {
            entity: entity.to_string(),
            attrs: attrs.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            id: id.to_string(),
            span: self.span,
        });
        self.out.len() - 1
    }

    fn set_attr(&mut self, idx: usize, key: &str, value: String) {
        let rec = &mut self.out[idx];
        if let Some(slot) = rec.attrs.iter_mut().find(|(k, _)| k == key) {
            slot.1 = value;
        } else {
            rec.attrs.push((key.to_string(), value));
        }
    }

    fn error(&mut self, code: &'static str, msg: impl Into<Text>) {
        self.diags.push(Diagnostic::new(code, self.file, self.span, msg));
    }

    /// A line that explains the last diagnostic (Language.md 6.2).
    fn note(&mut self, note: Text) {
        if let Some(d) = self.diags.last_mut() {
            d.notes.push(note);
        }
    }

    fn enum_name(&mut self, enum_type: &str, name: &str) -> Option<String> {
        match resolve_enum_name(self.vocab, enum_type, name) {
            Ok(id) => Some(id),
            Err(c) if c.is_empty() => {
                self.error(
                    codes::UNKNOWN_OPERATION,
                    format!("`{name}` is not an enumeration of `{enum_type}`"),
                );
                None
            }
            Err(c) => {
                self.error(
                    codes::UNKNOWN_OPERATION,
                    format!("`{name}` is ambiguous among `{enum_type}`: {}", c.join(", ")),
                );
                None
            }
        }
    }

    fn uom(&mut self, unit: &str) -> Option<(String, String)> {
        let abbr = unit_abbreviation(unit);
        match self.vocab.uom_by_abbreviation(&abbr) {
            Some(u) => Some((u.uom_id.clone(), u.uom_type_enum_id.clone())),
            None => {
                self.error(
                    codes::INCOMPATIBLE_UNIT,
                    format!("unit `{unit}` has no Uom with abbreviation `{abbr}`"),
                );
                None
            }
        }
    }

    // ----------------------------------------------------------------- definitions

    fn d(&self) -> &DefInfo {
        self.def.as_ref().expect("inside a definition")
    }

    fn dm(&mut self) -> &mut DefInfo {
        self.def.as_mut().expect("inside a definition")
    }

    /// The bill of `def`: one record for each occurrence of a component (Language.md 11.10).
    fn bill(&mut self, def: &DefinitionAst) {
        for (k, c) in def.composition.iter().enumerate() {
            self.span = c.span;
            let cid = format!("{}_{}", def.name, transliterate_ascii(&c.occurrence));
            self.push(
                "moqui.math.MathModelDefComposition",
                &cid,
                vec![
                    ("mathModelDefCompositionId", cid.clone()),
                    ("mathModelDefId", def.name.clone()),
                    ("toMathModelDefId", c.component.clone()),
                    ("compositionTypeEnumId", "MdctComponent".to_string()),
                    ("occurrenceName", c.occurrence.clone()),
                    ("sequenceNum", (k + 1).to_string()),
                ],
            );
        }
        self.span = def.span;
    }

    fn definition(&mut self, def: &DefinitionAst) {
        self.span = def.span;
        PI_DECLARED.with(|d| d.set(false));
        IM_DECLARED.with(|d| d.set(false));
        let id = def.name.clone();
        let mut info = DefInfo {
            id: id.clone(),
            ..Default::default()
        };
        collect_families(&def.body, &mut info.families);
        for s in def.body.iter().flat_map(|b| match b {
            DefBodyItem::Section { stmts, .. } => stmts.iter().collect::<Vec<_>>(),
            DefBodyItem::Stmt(s) => vec![s],
        }) {
            if let StmtAst::Define { lhs: DefineLhs::Single(n), .. } = s {
                info.computed.insert(n.clone());
            }
            if let StmtAst::Define { lhs: DefineLhs::Multi(ns), .. } = s {
                info.computed.extend(ns.iter().cloned());
            }
            if let StmtAst::Stored { outputs, .. } = s {
                info.computed.extend(outputs.iter().map(|(n, _)| n.clone()));
            }
        }
        info.model_type = Some(def.model_type.clone());
        self.def = Some(info);
        self.copies.clear();

        let mtype = self.enum_name("MathModelType", &def.model_type);
        // a component may have no use (Language.md 11.10)
        let usage = if def.usage_context.is_empty() {
            None
        } else {
            self.enum_name("MathModelUsageContext", &def.usage_context)
        };
        let mut a: Attrs = vec![("mathModelDefId", id.clone())];
        if let Some(l) = &def.label {
            a.push(("modelName", l.clone()));
        }
        a.extend(mtype.map(|m| ("modelTypeEnumId", m)));
        a.extend(usage.map(|u| ("usageContextEnumId", u)));
        self.push("moqui.math.MathModelDef", &id, a);
        self.bill(def);
        self.span = def.span;
        let start = self.out.len();

        for item in &def.body {
            match item {
                DefBodyItem::Section { heading, stmts, span } => {
                    self.span = *span;
                    let purpose = self.section_purpose(heading);
                    let unknowns = heading.trim().eq_ignore_ascii_case("unknowns");
                    for s in stmts {
                        self.unknowns_named_before(&def.body, s);
                        self.stmt(s, &purpose, unknowns);
                    }
                }
                DefBodyItem::Stmt(s) => {
                    self.unknowns_named_before(&def.body, s);
                    self.stmt(s, "PpMathModel", false);
                }
            }
        }
        for c in &def.composition {
            self.bound_inputs(c);
        }
        let copied = !self.pending.is_empty();
        self.copy_pending();
        if copied {
            self.order_by_references(start);
        }
        let info = self.def.take().expect("definition");
        // Preserve the signature even for unused parameters and empty index sets.
        let mut roots: Vec<Link> = info.links.iter().chain(&info.opt_links).cloned().collect();
        for r in &self.out[start..] {
            let (field, kind) = match r.entity.as_str() {
                "moqui.math.Parameter" if r.attrs.iter().any(|(k,_)| k == "parameterAlias") =>
                    ("parameterId", "MmdtParameter"),
                "moqui.basic.EnumerationType" => ("indexEnumTypeId", "MmdtIndexType"),
                "moqui.math.Tensor" if r.attrs.iter().any(|(k,v)| k == "purposeEnumId" && v == "TpTupleSet") =>
                    ("tensorId", "MmdtTensor"),
                _ => continue,
            };
            if !roots.iter().any(|l| l.field == field && l.id.as_ref() == Some(&r.id)) {
                roots.push(Link { field, data_type: Some(kind.into()), id: Some(r.id.clone()),
                    purpose: None, uom: None, mesh_group: None, space: None });
            }
        }
        self.data_links("mathModelDefId", &id, &roots);
        self.ir_defs.push(id.clone());
        self.defs.insert(id, info);
    }

    /// `Physical properties` -> `PpPhysical` (Language.md 8.2).
    fn section_purpose(&self, heading: &str) -> String {
        let mut words: Vec<String> = heading
            .split_whitespace()
            .map(|w| {
                let mut c = w.chars();
                match c.next() {
                    Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
                    None => String::new(),
                }
            })
            .collect();
        while !words.is_empty() {
            let joined = words.concat();
            if let Ok(id) = resolve_enum_name(self.vocab, "ParameterPurpose", &joined) {
                return id;
            }
            let last = words.last().cloned().unwrap_or_default();
            if let Some(singular) = last.strip_suffix('s') {
                let mut w = words.clone();
                *w.last_mut().expect("word") = singular.to_string();
                if let Ok(id) = resolve_enum_name(self.vocab, "ParameterPurpose", &w.concat()) {
                    return id;
                }
            }
            words.pop();
        }
        "PpMathModel".to_string()
    }

    /// A statement; an error in a formula copied from a component says which occurrence it was copied for (Language.md
    /// 6.2): the computed name is `b1.inner.y` there.
    fn stmt(&mut self, s: &StmtAst, purpose: &str, unknowns: bool) {
        let before = self.diags.len();
        self.stmt_of(s, purpose, unknowns);
        let occurrence = match s {
            StmtAst::Define { lhs: DefineLhs::Single(n) | DefineLhs::Function { name: n, .. }, .. } => n.rsplit_once('.').map(|(o, _)| o.to_string()),
            _ => None,
        };
        if let Some(occurrence) = occurrence {
            let composite = self.d().id.clone();
            for d in &mut self.diags[before..] {
                d.notes.push(text!("in the occurrence ${occurrence} of ${composite}", occurrence = occurrence.as_str(), composite = composite.as_str()));
            }
        }
    }

    fn stmt_of(&mut self, s: &StmtAst, purpose: &str, unknowns: bool) {
        match s {
            StmtAst::Let {
                decls,
                quantifier,
                span,
            } => {
                self.span = *span;
                match quantifier {
                    Some(q) if self.run_set(&q.set).is_some() => {
                        let (_, set) = self.run_set(&q.set).expect("just seen");
                        let mark = self.out.len();
                        for d in decls {
                            self.decl(d, purpose, unknowns);
                        }
                        self.repeat_objects(mark, &set);
                    }
                    Some(q) => {
                        let values = self.set_values(&q.set);
                        for v in values {
                            self.loop_env.push((q.var.clone(), v));
                            for d in decls {
                                self.decl(d, purpose, unknowns);
                            }
                            self.loop_env.pop();
                        }
                    }
                    None => {
                        for d in decls {
                            self.decl(d, purpose, unknowns);
                        }
                    }
                }
            }
            StmtAst::LetBe { names, kind, space: declared_space, span } => {
                self.span = *span;
                if let Some(BeKind::Set { ordered }) = BeKind::of(kind) {
                    // the set exists, its members are data of each model or run (Language.md 3.1)
                    for n in names {
                        let tid = self.obj_id(n);
                        self.push(
                            "moqui.basic.EnumerationType",
                            &tid,
                            vec![("enumTypeId", tid.clone()), ("description", n.clone())],
                        );
                        self.add_sym(
                            n,
                            Sym::new(
                                Kind::Set {
                                    type_id: tid.clone(),
                                    members: Vec::new(),
                                    free: true,
                                    ordered,
                                },
                                tid,
                            ),
                        );
                    }
                } else if BeKind::of(kind) == Some(BeKind::Object) {
                    // the object of each model is a CategoryObject, read at the run (Language.md 11.17)
                    for n in names {
                        let id = self.obj_id(n);
                        let code = self.local_id(n);
                        self.scalar_records(n, &id, &code, "PtCategoryObject", "PpMathModel", None, None, None, None);
                        if let Some(sym) = self.dm().syms.get_mut(n) {
                            sym.kind = Kind::Object;
                        }
                    }
                } else if BeKind::of(kind) == Some(BeKind::Coordinates) {
                    // the space is declared, never taken from a matrix (Language.md 8.3, M046)
                    let listed = names.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ");
                    let dim: Option<Option<i64>> = match declared_space {
                        None => {
                            self.error(
                                codes::COORDINATE_SPACE,
                                format!("the coordinate systems {listed} need their space: write `in ℝ²`, `in ℝ³` or `in ℝ^n`"),
                            );
                            None
                        }
                        Some(d) if matches!(d.kind, DomainKind::Real) && d.shape.len() == 1 => {
                            match self.dims(&d.shape).first() {
                                Some(Dim::N(n)) if *n >= 1 => Some(Some(*n)),
                                Some(Dim::P { .. }) => Some(None),
                                _ => {
                                    self.error(
                                        codes::COORDINATE_SPACE,
                                        format!("the space of {listed} must be ℝⁿ with n a whole number of 1 or more or a scalar"),
                                    );
                                    None
                                }
                            }
                        }
                        Some(_) => {
                            self.error(
                                codes::COORDINATE_SPACE,
                                format!("the space of {listed} must be ℝⁿ: `in ℝ²`, `in ℝ³` or `in ℝ^n`"),
                            );
                            None
                        }
                    };
                    for n in names {
                        let id = self.obj_id(n);
                        let rec = self.push(
                            "moqui.math.CoordinateSystem",
                            &id,
                            vec![
                                ("coordinateSystemId", id.clone()),
                                ("name", n.clone()),
                                ("symbol", n.clone()),
                                ("coordinateSystemTypeEnumId", "CstCartesian".into()),
                            ]
                            .into_iter()
                            .chain(dim.map(|d| ("vectorSpaceEnumId", space(d.unwrap_or(0)).to_string())))
                            .collect(),
                        );
                        self.add_sym(n, Sym::new(Kind::Coord { record: rec, dim: dim.flatten() }, id));
                    }
                }
            }
            StmtAst::Define { lhs, expr, label, span } => {
                self.span = *span;
                // `t ≔ Body(c)`: a text read from a record, a result of the run (Language.md 11.17)
                let text = match (lhs, expr) {
                    (DefineLhs::Single(name), ExprAst::Call { callee, .. }) if self.text_projection(callee) => {
                        Some(name.clone())
                    }
                    _ => None,
                };
                self.text_root = text.as_ref().map(|n| self.obj_id(n));
                self.define(lhs, expr, label.as_deref(), purpose);
                self.text_root = None;
                if let Some(name) = text {
                    let id = self.obj_id(&name);
                    if let Some(i) = self.out.iter().position(|r| r.entity == "moqui.math.ParameterDef" && r.id == id) {
                        self.set_attr(i, "parameterTypeEnumId", "PtTextLong".into());
                    }
                    self.dm().texts.insert(name);
                }
            }
            StmtAst::Objective {
                maximize,
                find,
                unknowns: unk,
                expr,
                span,
            } => {
                self.span = *span;
                self.objective(*maximize, *find, unk, expr);
            }
            StmtAst::Constraints { items, span } => {
                self.span = *span;
                for c in items {
                    self.span = c.span;
                    self.constraint(c);
                }
            }
            StmtAst::Forall {
                var,
                set_name,
                body,
                span,
            } => {
                self.span = *span;
                let set = ExprAst::Ident {
                    name: set_name.clone(),
                    span: *span,
                };
                if self.run_set(&set).is_some() {
                    self.repeated_block(&set, body, purpose, unknowns);
                    return;
                }
                for v in self.set_values(&set) {
                    self.loop_env.push((var.clone(), v));
                    for s in body {
                        self.stmt(s, purpose, unknowns);
                    }
                    self.loop_env.pop();
                }
            }
            StmtAst::Equation {
                relations,
                domain,
                quantifier,
                span,
            } => {
                self.span = *span;
                if let Some(q) = quantifier {
                    self.test_functions(q);
                }
                for r in relations {
                    let n = {
                        let d = self.dm();
                        d.equations += 1;
                        d.equations
                    };
                    let id = format!("{}_equation_{n}", self.d().id);
                    if let Some((base, order)) = derivative_of(r) {
                        for k in 0..order {
                            if !self.d().states.iter().any(|(b, o)| *b == base && *o == k) {
                                self.dm().states.push((base.clone(), k));
                            }
                        }
                    }
                    let (_, idx) = self.node(r, &id, None);
                    if let Some(i) = idx {
                        self.set_attr(i, "purposeEnumId", "TpEquation".into());
                        if let Some(dom) = domain {
                            self.set_attr(i, "description", format!("in {}", print_expr(dom)));
                        }
                    }
                    self.dm().links.push(Link::trans(&id, None));
                }
            }
            StmtAst::Event { relation, span } => {
                self.span = *span;
                let n = {
                    let d = self.dm();
                    d.events += 1;
                    d.events
                };
                let id = format!("{}_event_{n}", self.d().id);
                let (_, idx) = self.node(relation, &id, None);
                if let Some(i) = idx {
                    self.set_attr(i, "purposeEnumId", "TpPredicate".into());
                }
                self.dm()
                    .links
                    .push(Link::purposed("MmdtTransformation", "MmdpEvent", "transformationId", &id));
            }
            StmtAst::PatchConditions { conditions, span } => {
                self.span = *span;
                for c in conditions {
                    self.patch_condition(c);
                }
            }
            StmtAst::Opaque {
                name,
                domain,
                codomain,
                formal: true,
                units,
                span,
                ..
            } => {
                self.span = *span;
                self.formal(name, domain, codomain, units, *span, purpose);
            }
            StmtAst::Opaque {
                name,
                domain,
                codomain,
                location,
                content_type,
                span,
                ..
            } => {
                self.span = *span;
                let id = self.obj_id(name);
                let ctype = content_type
                    .as_deref()
                    .and_then(|t| self.enum_name("MathModelDefContentType", t));
                let def_id = self.d().id.clone();
                let mut a: Attrs = vec![("mathModelDefContentId", id.clone()), ("mathModelDefId", def_id)];
                a.extend(ctype.map(|c| ("contentTypeEnumId", c)));
                a.push(("contentLocation", location.clone()));
                a.push((
                    "description",
                    format!("{name} : {} → {}", print_domain(domain), print_domain(codomain)),
                ));
                self.push("moqui.math.MathModelDefContent", &id, a);
                let cod = self.dims(&codomain.shape);
                self.add_sym(
                    name,
                    Sym::new(
                        Kind::Opaque {
                            content_id: id.clone(),
                            codomain: cod,
                        },
                        id,
                    ),
                );
            }
            // taken away by the expansion of the components (Language.md 11.10)
            StmtAst::Stored {
                component,
                occurrence,
                names,
                outputs,
                applications,
                span,
            } => {
                self.span = *span;
                self.copy_component(component, occurrence, names, outputs, applications);
            }
            StmtAst::Uses { .. } | StmtAst::Bind { .. } => {}
        }
    }

    /// `F : D → C` without `implemented by` (Language.md 11.13): a `TtOperatorFormal` of the variable `F.x` in `D`, whose
    /// result `F.y` is in `C`; `F(e)` is then the value of a function, as for a function with a rule (8.11).
    fn formal(&mut self, name: &str, domain: &DomainAst, codomain: &DomainAst, units: &(Option<String>, Option<String>), span: Span, purpose: &str) {
        let (x, y) = (format!("{name}.x"), format!("{name}.y"));
        for (n, d, u) in [(&x, domain, &units.0), (&y, codomain, &units.1)] {
            let decl = StmtAst::Let {
                decls: vec![DeclAst::Domain {
                    names: vec![n.clone()],
                    domain: d.clone(),
                    unit: u.clone(),
                    aliases: Vec::new(),
                    span,
                }],
                quantifier: None,
                span,
            };
            self.stmt(&decl, purpose, false);
        }
        let (Some(xv), Some(yv)) = (self.ident(&x), self.ident(&y)) else { return };
        let id = self.obj_id(name);
        let mark = self.out.len();
        let shape = yv.shape.clone();
        let (_, idx) = self.finish_op(mark, &id, None, "TtOperatorFormal", vec![("TotFormalVariable", xv)], shape.clone());
        let result = match &yv.opd {
            Opd::Tensor(t) => ("resultTensorId", t.clone()),
            Opd::Matrix(t) => ("resultMatrixId", t.clone()),
            Opd::Vector(t) => ("resultVectorId", t.clone()),
            Opd::Param(t) => ("resultParameterId", t.clone()),
            _ => ("", String::new()),
        };
        self.top_attrs(idx, name, None, result);
        let mut sym = Sym::new(Kind::Function, id.clone());
        sym.trans = Some(id.clone());
        (sym.shape, sym.variables, sym.of_scalars) = (shape, vec![x], false);
        self.add_sym(name, sym);
        self.dm().links.push(Link::trans(&id, None));
    }

    fn add_sym(&mut self, name: &str, sym: Sym) {
        if matches!(name, "π" | "pi") {
            PI_DECLARED.with(|d| d.set(true));
        }
        if name == "im" {
            IM_DECLARED.with(|d| d.set(true));
        }
        let d = self.dm();
        if !d.syms.contains_key(name) {
            d.order.push(name.to_string());
        }
        d.syms.insert(name.to_string(), sym);
    }

    /// The symbol as it stands in the current iteration: `W_q⁽ˡ⁾` with ℓ = 0 is `W_q⁽⁰⁾`.
    fn subst(&self, name: &str) -> String {
        let mut s = name.to_string();
        for (var, v) in &self.loop_env {
            let sup = match var.as_str() {
                "ℓ" | "l" => "ˡ",
                _ => continue,
            };
            s = s
                .replace(&format!("⁽{sup}⁺¹⁾"), &format!("⁽{}⁾", superscript(v + 1)))
                .replace(&format!("⁽{sup}⁾"), &format!("⁽{}⁾", superscript(*v)));
        }
        s
    }

    /// `<Def>_<ascii symbol>`; a member of a family is `<Def>_<base>_<ℓ>`.
    fn obj_id(&self, name: &str) -> String {
        format!("{}_{}", self.d().id, self.local_id(name))
    }

    fn local_id(&self, name: &str) -> String {
        let name = self.subst(name);
        // the object a block repeats, its next and its last value (Language.md 8.7)
        for (ending, word) in [("⁽ˡ⁾", "each"), ("⁽ˡ⁺¹⁾", "next")] {
            if let Some(base) = name.strip_suffix(ending) {
                return format!("{}_{word}", transliterate_ascii(base));
            }
        }
        if let Some(base) = self.d().lasts.get(&name) {
            return format!("{}_last", transliterate_ascii(base));
        }
        if let Some(open) = name.find('⁽')
            && name.ends_with('⁾')
        {
            let base = &name[..open];
            let inner = &name[open + '⁽'.len_utf8()..name.len() - '⁾'.len_utf8()];
            if self.d().families.contains(base) {
                return format!("{}_{}", transliterate_ascii(base), transliterate_ascii(inner));
            }
        }
        transliterate_ascii(&name)
    }

    /// The name and the type of an ordered set whose members come with the run (Language.md 8.7).
    fn run_set(&self, set: &ExprAst) -> Option<(String, String)> {
        let ExprAst::Ident { name, .. } = set else { return None };
        match &self.d().syms.get(name)?.kind {
            Kind::Set { type_id, free: true, ordered: true, .. } => Some((name.clone(), type_id.clone())),
            _ => None,
        }
    }

    /// The objects written since `mark` are repeated over the set: one record for all of them.
    fn repeat_objects(&mut self, mark: usize, set: &str) {
        for r in &self.out[mark..] {
            let (field, symbol) = match r.entity.as_str() {
                "moqui.math.Parameter" => ("parameterId", "parameterAlias"),
                "moqui.math.Vector" => ("vectorId", "symbol"),
                "moqui.math.Matrix" => ("matrixId", "symbol"),
                "moqui.math.Tensor" => ("tensorId", "symbol"),
                "moqui.math.Transformation" => ("transformationId", "symbol"),
                _ => continue,
            };
            if r.get(symbol).is_some_and(|s| s.contains("⁽ˡ")) {
                self.repeated.insert((field, r.id.clone()), set.to_string());
            }
        }
    }

    /// A block `∀ ℓ ∈ L:` over a set whose members come with the run: its records once, under a `TtForAll`, and the
    /// last value of what it steps (Language.md 8.7).
    fn repeated_block(&mut self, set: &ExprAst, body: &[StmtAst], purpose: &str, unknowns: bool) {
        let (set_name, set_type) = self.run_set(set).expect("a set of the run");
        let mut stepped: Vec<String> = Vec::new();
        for s in body {
            let (names, used, span) = match s {
                StmtAst::Let { decls, quantifier: None, span } => {
                    let names = decls.iter().flat_map(|d| match d {
                        DeclAst::Domain { names, .. } => names.clone(),
                        DeclAst::Value { name, .. } => vec![name.clone()],
                        DeclAst::Tuples { names, .. } => names.clone(),
                    });
                    (names.collect::<Vec<_>>(), Vec::new(), *span)
                }
                StmtAst::Define { lhs, expr, span, .. } => {
                    let names = match lhs {
                        DefineLhs::Single(n) => vec![n.clone()],
                        DefineLhs::Function { name, .. } => vec![name.clone()],
                        DefineLhs::Multi(names) => names.clone(),
                        DefineLhs::Tucker { core, factors } => {
                            std::iter::once(core.clone()).chain(factors.iter().cloned()).collect()
                        }
                    };
                    let mut used = Vec::new();
                    idents_of(expr, &mut used);
                    (names, used, *span)
                }
                other => {
                    self.span = stmt_span(other);
                    self.error(
                        codes::UNORDERED_FORALL,
                        text!("a block ∀ over ${set}, whose members come with the run, has `let` and `≔` only", set = &set_name),
                    );
                    return;
                }
            };
            self.span = span;
            if let Some(n) = names.iter().find(|n| !n.ends_with("⁽ˡ⁾") && !n.ends_with("⁽ˡ⁺¹⁾")) {
                self.error(
                    codes::UNORDERED_FORALL,
                    text!("`${name}` in a block ∀ is one object for each ℓ: write `${name}⁽ˡ⁾`", name = n),
                );
                return;
            }
            if used.iter().any(|n| n == "ℓ" || n == "l") {
                self.error(
                    codes::UNORDERED_FORALL,
                    text!("the members of ${set} come with the run: `ℓ` stands in the superscripts `⁽ˡ⁾` and `⁽ˡ⁺¹⁾` only", set = &set_name),
                );
                return;
            }
            stepped.extend(names.iter().filter_map(|n| n.strip_suffix("⁽ˡ⁺¹⁾")).map(str::to_string));
        }

        let mark = self.out.len();
        // what the block steps is read at ⁽ˡ⁾ too: like its start
        let mut shapes: Vec<(String, Vec<Dim>)> = Vec::new();
        for base in &stepped {
            let start = self.d().order.iter().find_map(|n| {
                let inner = n.strip_prefix(base.as_str())?.strip_prefix('⁽')?.strip_suffix('⁾')?;
                let digits = !inner.is_empty() && inner.chars().all(|c| "⁰¹²³⁴⁵⁶⁷⁸⁹".contains(c));
                digits.then(|| self.d().syms.get(n).cloned())?
            });
            let Some(start) = start else {
                self.error(
                    codes::UNORDERED_FORALL,
                    text!("`${name}⁽ˡ⁺¹⁾` in a block ∀ needs a start before it: `${name}⁽⁰⁾ ≔ …`", name = base),
                );
                return;
            };
            let name = format!("{base}⁽ˡ⁾");
            match start.kind {
                Kind::Scalar => {
                    let (id, code) = (self.obj_id(&name), self.local_id(&name));
                    self.scalar_records(&name, &id, &code, "PtNumberDecimal", purpose, None, None, None, None);
                }
                _ => self.array_decl(&name, start.shape.clone(), start.elem, None, None, None, false),
            }
            shapes.push((base.clone(), start.shape));
        }
        let block = {
            let d = self.dm();
            d.blocks += 1;
            format!("{}_forall_{}", d.id, d.blocks)
        };
        self.push(
            "moqui.math.Transformation",
            &block,
            vec![
                ("transformationId", block.clone()),
                ("symbol", "ℓ".into()),
                ("transformationTypeEnumId", "TtForAll".into()),
            ],
        );
        self.repeated.insert(("transformationId", block.clone()), set_type.clone());
        let first = self.out.len();
        self.dm().links.push(Link::trans(&block, None));
        for s in body {
            self.stmt(s, purpose, unknowns);
        }
        for i in first..self.out.len() {
            if self.out[i].entity == "moqui.math.Transformation" && self.out[i].get("parentTransformationId").is_none() {
                self.set_attr(i, "parentTransformationId", block.clone());
            }
        }
        self.repeat_objects(mark, &set_type);
        for (base, shape) in shapes {
            let next = format!("{base}⁽ˡ⁺¹⁾");
            let Some(sym) = self.d().syms.get(&next).cloned() else { continue };
            if sym.shape != shape {
                let label = |s: &[Dim]| format!("[{}]", s.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
                self.error(
                    codes::SHAPE_MISMATCH,
                    text!(
                        "`${next}` has shape ${given} and its start ${want}: a block ∀ keeps the shape",
                        next = &next,
                        given = label(&sym.shape),
                        want = label(&shape)
                    ),
                );
                return;
            }
            let last = format!("{base}⁽{}⁾", raised(&set_name));
            self.dm().lasts.insert(last.clone(), base);
            let value = ExprAst::Ident { name: next, span: self.span };
            self.define_single(&last, &value, None, purpose);
        }
    }

    fn set_values(&mut self, set: &ExprAst) -> Vec<i64> {
        if let ExprAst::Ident { name, .. } = set
            && let Some(Sym {
                kind: Kind::Set {
                    members, free: false, ..
                },
                ..
            }) = self.d().syms.get(name)
        {
            return members.iter().filter_map(|m| m.parse().ok()).collect();
        }
        if let ExprAst::Ident { name, .. } = set
            && let Some(Sym {
                kind: Kind::Set { free: true, .. },
                ..
            }) = self.d().syms.get(name)
        {
            self.error(
                codes::UNORDERED_FORALL,
                text!("`∀` requires an ordered set, but `${set}` is unordered: `let ${set} be an ordered set`", set = name),
            );
            return Vec::new();
        }
        self.error(
            codes::UNORDERED_FORALL,
            "∀ needs an ordered set of integers fixed in the definition",
        );
        Vec::new()
    }

    /// A dimension is a whole number of 0 or more below 2⁵³, never cut to one (Language.md 8.3, A6): `M047`.
    fn whole_dim(&mut self, label: &str, v: f64) -> Dim {
        const LIMIT: f64 = 9_007_199_254_740_992.0;
        if v.is_finite() && v.fract() == 0.0 && (0.0..LIMIT).contains(&v) {
            return Dim::N(v as i64);
        }
        self.error(
            codes::DIMENSION,
            format!("the dimension `{label}` is {}: a dimension is a whole number of 0 or more below 2⁵³", fmt_num(v)),
        );
        Dim::N(0)
    }

    fn dims(&mut self, shape: &[String]) -> Vec<Dim> {
        let mut out = Vec::new();
        for s in shape {
            if let Ok(n) = s.parse::<i64>() {
                out.push(self.whole_dim(s, n as f64));
                continue;
            }
            if let Ok(v) = s.parse::<f64>() {
                out.push(self.whole_dim(s, v));
                continue;
            }
            let sym = self.d().syms.get(s).cloned();
            match sym {
                Some(Sym { kind: Kind::Set { .. }, .. }) => out.extend(self.set_dim(s)),
                Some(Sym {
                    kind: Kind::Tuples { over, tuples, free },
                    id,
                    ..
                }) => out.push(Dim::T {
                    label: s.clone(),
                    tensor_id: id,
                    arity: over.len(),
                    size: if free { -1 } else { tuples.len() as i64 },
                }),
                Some(Sym {
                    kind: Kind::Scalar,
                    value: Some(v),
                    ..
                }) => out.push(self.whole_dim(s, v)),
                Some(Sym {
                    kind: Kind::Scalar, id, ..
                }) => out.push(Dim::P {
                    param_id: id,
                    label: s.clone(),
                }),
                // a subset computed by the run is not an axis: its members are known at the run (B222)
                _ if self.d().subsets.contains_key(s.as_str()) => {
                    let carrier = self.d().subsets[s.as_str()].clone();
                    self.error(
                        codes::QUANTIFIER,
                        text!(
                            "${set} is a subset of ${carrier} computed by the run, not an axis: declare the data over ${carrier} and read them on ${set}, as `Σ_{x ∈ ${set}} w_x` (Language.md 8.18)",
                            set = s.as_str(),
                            carrier = carrier.as_str()
                        ),
                    );
                    out.push(Dim::N(0));
                }
                _ => {
                    self.error(codes::UNDECLARED_SYMBOL, format!("undeclared dimension `{s}`"));
                    out.push(Dim::N(0));
                }
            }
        }
        out
    }

    fn decl(&mut self, d: &DeclAst, purpose: &str, unknowns: bool) {
        match d {
            DeclAst::Domain {
                names,
                domain,
                unit,
                aliases,
                span,
            } => {
                self.span = *span;
                if self.field_or_point(names, domain, unit.as_deref(), purpose) {
                    return;
                }
                for (i, n) in names.iter().enumerate() {
                    let n = self.subst(n);
                    if domain.shape.is_empty() && !matches!(domain.kind, DomainKind::Complex) {
                        self.scalar_decl(&n, domain, unit.as_deref(), aliases.get(i), purpose, None);
                    } else {
                        let shape = self.dims(&domain.shape);
                        let elem = elem_of(&domain.kind);
                        // computed later by a `≔`, it is an output there, not an input
                        let link_purpose = match (unknowns, self.d().computed.contains(&n)) {
                            (true, _) => Some("MmdpModelOutputs"),
                            (false, true) => None,
                            (false, false) => Some("MmdpModelInputs"),
                        };
                        self.array_decl(&n, shape, elem, None, link_purpose, unit.as_deref(), unknowns);
                    }
                }
            }
            DeclAst::Tuples {
                names,
                over,
                members,
                span,
            } => {
                self.span = *span;
                for n in names {
                    self.tuples_decl(n, over, members.as_ref());
                }
            }
            DeclAst::Value { name, expr, span } => {
                self.span = *span;
                let name = self.subst(name);
                self.value_decl(&name, expr, purpose);
            }
        }
    }

    fn scalar_decl(
        &mut self,
        name: &str,
        domain: &DomainAst,
        unit: Option<&str>,
        alias: Option<&String>,
        purpose: &str,
        value: Option<f64>,
    ) {
        let id = self.obj_id(name);
        let code = alias.cloned().unwrap_or_else(|| self.local_id(name));
        let (ptype, min, max) = match &domain.kind {
            DomainKind::Real => ("PtNumberDecimal", None, None),
            DomainKind::RealPos => ("PtNumberDecimal", Some(0.0), None),
            DomainKind::Int => ("PtNumberInteger", None, None),
            DomainKind::Nat => ("PtNumberInteger", Some(0.0), None),
            DomainKind::Bool => ("PtTextIndicator", None, None),
            DomainKind::Interval(lo, hi) => ("PtNumberDecimal", const_num(lo), const_num(hi)),
            _ => ("PtNumberDecimal", None, None),
        };
        let u = unit.and_then(|u| self.uom(u));
        if name == "t" && matches!(domain.kind, DomainKind::Interval(..)) {
            self.dm().starts = min;
        }
        self.scalar_records(name, &id, &code, ptype, purpose, min, max, u, value);
    }

    #[allow(clippy::too_many_arguments)]
    fn scalar_records(
        &mut self,
        name: &str,
        id: &str,
        code: &str,
        ptype: &str,
        purpose: &str,
        min: Option<f64>,
        max: Option<f64>,
        u: Option<(String, String)>,
        value: Option<f64>,
    ) {
        let mut a: Attrs = vec![
            ("parameterDefId", id.to_string()),
            ("parameterTypeEnumId", ptype.into()),
            ("purposeEnumId", purpose.into()),
            ("parameterCode", code.into()),
            ("parameterName", name.into()),
        ];
        a.extend(min.map(|m| ("minValue", fmt_num(m))));
        a.extend(max.map(|m| ("maxValue", fmt_num(m))));
        a.extend(u.as_ref().map(|(_, t)| ("uomTypeEnumId", t.clone())));
        self.push("moqui.math.ParameterDef", id, a);
        let mut p: Attrs = vec![
            ("parameterId", id.to_string()),
            ("parameterDefId", id.to_string()),
            ("parameterAlias", name.into()),
        ];
        p.extend(value.map(|v| ("numericValue", fmt_num(v))));
        p.extend(u.as_ref().map(|(i, _)| ("parameterUomId", i.clone())));
        self.push("moqui.math.Parameter", id, p);
        let mut sym = Sym::new(Kind::Scalar, id.to_string());
        sym.def_id = Some(id.to_string());
        sym.code = Some(code.to_string());
        sym.uom = u.map(|(i, _)| i);
        sym.value = value;
        // a boolean where the operation takes booleans (Language.md 8.18, data declared in 𝔹)
        if ptype == "PtTextIndicator" {
            sym.elem = Elem::Bool;
        }
        self.add_sym(name, sym);
    }

    /// Declares a vector, matrix or tensor (Language.md 8.3) and links it.
    #[allow(clippy::too_many_arguments)]
    fn array_decl(
        &mut self,
        name: &str,
        shape: Vec<Dim>,
        elem: Elem,
        values: Option<Vec<Vec<f64>>>,
        link_purpose: Option<&str>,
        unit: Option<&str>,
        field: bool,
    ) {
        let id = self.obj_id(name);
        let uom = unit.and_then(|u| self.uom(u)).map(|(i, _)| i);
        let kind = array_kind(&shape, elem);
        let mut sym = Sym::new(kind.clone(), id.clone());
        sym.shape = shape.clone();
        sym.elem = elem;
        sym.valued = values.is_some();
        if elem == Elem::Complex {
            self.complexes.insert(id.clone());
        }
        // an array computed later by a `≔` gets its record and its link there, as the output of its computation,
        // with the unit declared here
        let computed = values.is_none() && link_purpose.is_none() && self.d().computed.contains(name);
        if computed {
            sym.uom = uom;
            self.add_sym(name, sym);
            return;
        }
        match kind {
            Kind::Vector => {
                let mut a: Attrs = vec![
                    ("vectorId", id.clone()),
                    ("symbol", name.into()),
                    ("dimension", shape[0].size().to_string()),
                ];
                if field && let Some(dim) = self.d().mesh_dim {
                    a.push(("vectorSpaceEnumId", space(dim).into()));
                }
                self.push("moqui.math.Vector", &id, a);
                if let Some(v) = &values {
                    self.vector_components(&id, &v[0]);
                }
            }
            Kind::Matrix => {
                let purpose = if values.is_some() { "MpOriginal" } else { "MpInput" };
                self.matrix_record(
                    &id,
                    Some(name),
                    shape[0].size(),
                    shape[1].size(),
                    "MtDense",
                    Some(purpose),
                );
                if let Some(v) = &values {
                    self.matrix_components(&id, v);
                }
            }
            _ => {
                self.tensor_record(&id, Some(name), &shape, elem, None);
                if let Some(v) = &values {
                    let flat: Vec<f64> = v.iter().flatten().copied().collect();
                    self.tensor_elements(&id, &shape, &flat);
                }
            }
        }
        let purpose = if values.is_some() {
            Some("MmdpModelCoefficients")
        } else {
            link_purpose
        };
        let (dt, f) = data_field(&sym.kind);
        self.dm().links.push(Link {
            data_type: Some(dt.into()),
            purpose: purpose.map(str::to_string),
            field: f,
            id: Some(id),
            uom,
            mesh_group: None, space: None,
        });
        self.add_sym(name, sym);
    }

    fn matrix_record(
        &mut self,
        id: &str,
        symbol: Option<&str>,
        rows: i64,
        cols: i64,
        mtype: &str,
        purpose: Option<&str>,
    ) {
        let mut a: Attrs = vec![("matrixId", id.to_string())];
        a.extend(symbol.map(|s| ("symbol", s.to_string())));
        a.push(("rows", rows.to_string()));
        a.push(("cols", cols.to_string()));
        a.push(("matrixTypeEnumId", mtype.into()));
        a.extend(purpose.map(|p| ("purposeEnumId", p.to_string())));
        // no space from the size: a 3 × 3 is not a 3-D space unless it changes coordinates (Language.md 8.3)
        self.push("moqui.math.Matrix", id, a);
    }

    fn matrix_components(&mut self, id: &str, rows: &[Vec<f64>]) {
        for (i, row) in rows.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                let cid = format!("{id}_{i}_{j}");
                self.push(
                    "moqui.math.MatrixComponent",
                    &cid,
                    vec![
                        ("matrixComponentId", cid.clone()),
                        ("matrixId", id.into()),
                        ("rowIndex", i.to_string()),
                        ("colIndex", j.to_string()),
                        ("componentTypeEnumId", "MctCanonical".into()),
                        ("realValue", fmt_num(*v)),
                    ],
                );
            }
        }
    }

    fn vector_components(&mut self, id: &str, values: &[f64]) {
        for (i, v) in values.iter().enumerate() {
            let cid = format!("{id}_{i}");
            self.push(
                "moqui.math.VectorComponent",
                &cid,
                vec![
                    ("vectorComponentId", cid.clone()),
                    ("vectorId", id.into()),
                    ("dimensionIndex", i.to_string()),
                    ("componentTypeEnumId", "VctCanonical".into()),
                    ("realValue", fmt_num(*v)),
                ],
            );
        }
    }

    /// A vector whose components are symbols or numbers.
    fn mixed_vector(
        &mut self,
        id: &str,
        name: &str,
        symbol: Option<&str>,
        comps: &[Result<f64, String>],
        vspace: Option<&str>,
    ) {
        let mut a: Attrs = vec![("vectorId", id.to_string())];
        if !name.is_empty() {
            a.push(("name", name.into()));
        }
        a.extend(symbol.map(|s| ("symbol", s.to_string())));
        a.push(("dimension", comps.len().to_string()));
        a.extend(vspace.map(|s| ("vectorSpaceEnumId", s.to_string())));
        self.push("moqui.math.Vector", id, a);
        for (i, c) in comps.iter().enumerate() {
            let cid = format!("{id}_{i}");
            let mut a: Attrs = vec![
                ("vectorComponentId", cid.clone()),
                ("vectorId", id.into()),
                ("dimensionIndex", i.to_string()),
            ];
            match c {
                Ok(v) => {
                    a.push(("componentTypeEnumId", "VctCanonical".into()));
                    a.push(("realValue", fmt_num(*v)));
                }
                Err(s) => {
                    a.push(("componentTypeEnumId", "VctSymbolic".into()));
                    a.push(("symbolicValue", s.clone()));
                }
            }
            self.push("moqui.math.VectorComponent", &cid, a);
        }
    }

    fn tensor_record(&mut self, id: &str, symbol: Option<&str>, shape: &[Dim], elem: Elem, parent: Option<&str>) {
        let mut a: Attrs = vec![("tensorId", id.to_string())];
        a.extend(parent.map(|p| ("parentTensorId", p.to_string())));
        a.extend(symbol.map(|s| ("symbol", s.to_string())));
        a.push(("rank", shape.len().to_string()));
        a.push((
            "shape",
            format!("[{}]", shape.iter().map(Dim::label).collect::<Vec<_>>().join(",")),
        ));
        a.push((
            "dataTypeEnumId",
            match elem {
                Elem::Real => "DtFloat64",
                Elem::Int => "DtInt64",
                Elem::Bool => "DtBool",
                Elem::Complex => "DtComplex128",
            }
            .into(),
        ));
        a.extend(self.indexing_system(id, shape).map(|cs| ("coordinateSystemId", cs)));
        self.push("moqui.math.Tensor", id, a);
        self.axis_records(id, shape, "TatDense");
    }

    /// `let E ⊆ I × J`, `let E = {(a, b), …} ⊆ I × J` (Language.md 8.10).
    fn tuples_decl(&mut self, name: &str, over: &[String], members: Option<&ExprAst>) {
        for s in over {
            match self.d().syms.get(s).map(|s| &s.kind) {
                Some(Kind::Set { .. }) => {}
                Some(_) => {
                    self.error(
                        codes::TUPLE_SET,
                        text!("the tuple set ${name} is over sets: ${set} is not a set", name, set = s),
                    );
                    return;
                }
                None => {
                    self.error(codes::UNDECLARED_SYMBOL, format!("undeclared symbol `{s}`"));
                    return;
                }
            }
        }
        let mut tuples = Vec::new();
        if let Some(e) = members {
            let mut sets = Vec::new();
            for s in over {
                match self.d().syms.get(s).map(|s| s.kind.clone()) {
                    Some(Kind::Set {
                        members, free: false, ..
                    }) => sets.push(members),
                    _ => {
                        self.error(
                            codes::SET_WITHOUT_MEMBERS,
                            text!(
                                "${name} has its tuples in the definition but ${set} has no members there: give the tuples in the where",
                                name,
                                set = s
                            ),
                        );
                        return;
                    }
                }
            }
            match self.read_tuples(name, over, &sets, e) {
                Some(t) => tuples = t,
                None => return,
            }
        }
        let id = self.obj_id(name);
        let shape = self.dims(over);
        let at = members.map(|_| self.tuple_positions(over, &tuples, &|s| self.fixed_members(s)));
        self.tuple_record(&id, Some(name), None, &shape, at.as_deref());
        self.add_sym(
            name,
            Sym::new(
                Kind::Tuples {
                    over: over.to_vec(),
                    tuples,
                    free: members.is_none(),
                },
                id,
            ),
        );
    }

    fn fixed_members(&self, set: &str) -> Vec<String> {
        match self.def.as_ref().and_then(|d| d.syms.get(set)).map(|s| &s.kind) {
            Some(Kind::Set { members, .. }) => members.clone(),
            _ => Vec::new(),
        }
    }

    /// The tuples written as `{(a, b), …}`, checked against the members of their sets (Language.md 8.10); `None` after
    /// an error.
    fn read_tuples(&mut self, name: &str, over: &[String], sets: &[Vec<String>], e: &ExprAst) -> Option<Vec<Vec<String>>> {
        let items = match e {
            ExprAst::SetLit { items, .. } => items,
            _ => {
                self.error(
                    codes::SYNTAX_ERROR,
                    text!("`${set}` is a tuple set: its tuples go in braces, `${set} = {(a, b), (a, c)}`", set = name),
                );
                return None;
            }
        };
        let mut out: Vec<Vec<String>> = Vec::new();
        for item in items {
            let parts = match item {
                ExprAst::Tuple { items, .. } => items.as_slice(),
                other => std::slice::from_ref(other),
            };
            self.span = item.span();
            if parts.len() != over.len() {
                self.error(
                    codes::TUPLE_SET,
                    text!(
                        "${set}: ${tuple} has ${given} names, a tuple of ${set} has ${want}",
                        set = name,
                        tuple = tuple_text(&parts.iter().map(print_expr).collect::<Vec<_>>()),
                        given = parts.len(),
                        want = over.len()
                    ),
                );
                return None;
            }
            let mut tuple = Vec::new();
            for (k, p) in parts.iter().enumerate() {
                let m = match p {
                    ExprAst::Ident { name, .. } => name.clone(),
                    ExprAst::Number { unit: None, .. } => print_expr(p),
                    _ => {
                        self.error(
                            codes::SYNTAX_ERROR,
                            text!("`${set}`: `${member}` is not a member name", set = name, member = print_expr(p)),
                        );
                        return None;
                    }
                };
                if !sets[k].contains(&m) {
                    self.not_a_member(name, &m, &over[k], &sets[k]);
                    return None;
                }
                tuple.push(m);
            }
            if out.contains(&tuple) {
                self.error(
                    codes::DUPLICATE_SYMBOL,
                    text!("${set}: ${member} repeated", set = name, member = tuple_text(&tuple)),
                );
                return None;
            }
            out.push(tuple);
        }
        if out.is_empty() {
            self.error(codes::SET_WITHOUT_MEMBERS, text!("set ${set} is empty", set = name));
            return None;
        }
        Some(out)
    }

    fn not_a_member(&mut self, tuples: &str, member: &str, set: &str, members: &[String]) {
        self.error(
            codes::INVALID_INDEX,
            text!(
                "${tuples}: ${member} is not a member of ${set} (${members})",
                tuples,
                member,
                set,
                members = members.join(", ")
            ),
        );
    }

    /// The 0-based positions of the members of each tuple in their sets.
    fn tuple_positions(&self, over: &[String], tuples: &[Vec<String>], members: &dyn Fn(&str) -> Vec<String>) -> Vec<Vec<usize>> {
        let sets: Vec<Vec<String>> = over.iter().map(|s| members(s)).collect();
        tuples
            .iter()
            .map(|t| t.iter().zip(&sets).filter_map(|(m, s)| s.iter().position(|x| x == m)).collect())
            .collect()
    }

    /// A tuple set as a sparse tensor: one axis per set, one element per tuple holding its position in the list, from 1
    /// (Language.md 8.10).
    fn tuple_record(&mut self, id: &str, symbol: Option<&str>, parent: Option<&str>, shape: &[Dim], tuples: Option<&[Vec<usize>]>) {
        let mut a: Attrs = vec![("tensorId", id.to_string())];
        a.extend(parent.map(|p| ("parentTensorId", p.to_string())));
        a.push(("purposeEnumId", "TpTupleSet".into()));
        a.extend(symbol.map(|s| ("symbol", s.to_string())));
        a.push(("rank", shape.len().to_string()));
        a.push((
            "shape",
            format!("[{}]", shape.iter().map(Dim::label).collect::<Vec<_>>().join(",")),
        ));
        a.push(("dataTypeEnumId", "DtInt64".into()));
        a.extend(tuples.map(|t| ("nnz", t.len().to_string())));
        a.extend(self.indexing_system(id, shape).map(|cs| ("coordinateSystemId", cs)));
        self.push("moqui.math.Tensor", id, a);
        self.axis_records(id, shape, "TatSparse");
        for (n, at) in tuples.unwrap_or_default().iter().enumerate() {
            let li = at.iter().zip(shape).fold(0i64, |li, (i, d)| li * d.size() + *i as i64);
            let eid = format!("{id}_{li}");
            self.push(
                "moqui.math.TensorElement",
                &eid,
                vec![
                    ("tensorElementId", eid.clone()),
                    ("tensorId", id.into()),
                    ("elementTypeEnumId", "TctSparse".into()),
                    ("linearIndex", li.to_string()),
                    ("realValue", (n + 1).to_string()),
                ],
            );
            for (k, i) in at.iter().enumerate() {
                self.push(
                    "moqui.math.TensorElementIndex",
                    &format!("{eid}#{k}"),
                    vec![
                        ("tensorElementId", eid.clone()),
                        ("axisIndex", k.to_string()),
                        ("dimensionValue", i.to_string()),
                    ],
                );
            }
        }
    }

    fn axis_records(&mut self, id: &str, shape: &[Dim], axis_type: &str) {
        for (k, dim) in shape.iter().enumerate() {
            let tail = &shape[k + 1..];
            let stride = if tail.iter().any(|d| d.size() < 0) {
                -1
            } else {
                tail.iter().map(Dim::size).product::<i64>()
            };
            let mut a: Attrs = vec![
                ("tensorId", id.to_string()),
                ("axisIndex", k.to_string()),
                ("axisSize", dim.size().to_string()),
                ("axisStride", stride.to_string()),
                ("axisTypeEnumId", axis_type.into()),
            ];
            match dim {
                Dim::N(_) => a.push(("purposeEnumId", "TapFeature".into())),
                Dim::S { label, .. } => {
                    // which set, tuples or scalar is the array's indexing system's (8.3); the axis keeps its layout,
                    // its purpose and the symbol to show
                    a.push(("purposeEnumId", "TapIndexSet".into()));
                    a.push(("label", label.clone()));
                }
                Dim::T { label, .. } => {
                    a.push(("purposeEnumId", "TapIndexSet".into()));
                    a.push(("label", label.clone()));
                }
                Dim::P { label, .. } => {
                    a.push(("purposeEnumId", "TapParameter".into()));
                    a.push(("label", label.clone()));
                }
            }
            self.push("moqui.math.TensorAxis", &format!("{id}#{k}"), a);
        }
    }

    /// The indexing system of an array with an axis over a set, tuples or a scalar (Language.md 8.3): one per array,
    /// `CstIndexed`, with one `CoordinateSystemAxis` per axis, written before the array that names it; an array of
    /// fixed sizes only has none.
    fn indexing_system(&mut self, id: &str, shape: &[Dim]) -> Option<String> {
        if shape.iter().all(|d| matches!(d, Dim::N(_))) {
            return None;
        }
        let cs = crate::ids::fit_moqui_id(&format!("{id}_ix"));
        self.push(
            "moqui.math.CoordinateSystem",
            &cs,
            vec![
                ("coordinateSystemId", cs.clone()),
                ("coordinateSystemTypeEnumId", "CstIndexed".into()),
                ("name", format!("axes of {id}")),
            ],
        );
        for (k, dim) in shape.iter().enumerate() {
            let mut a: Attrs = vec![("coordinateSystemId", cs.clone()), ("axisIndex", k.to_string())];
            match dim {
                Dim::N(_) => a.push(("axisTypeEnumId", "CsatPositional".into())),
                Dim::S { type_id, group, .. } => {
                    a.push(("axisTypeEnumId", "CsatSet".into()));
                    a.push(("indexEnumTypeId", type_id.clone()));
                    a.extend(group.as_ref().map(|g| ("indexEnumGroupId", g.clone())));
                }
                Dim::T { tensor_id, .. } => {
                    a.push(("axisTypeEnumId", "CsatTuples".into()));
                    a.push(("tupleTensorId", tensor_id.clone()));
                }
                Dim::P { param_id, .. } => {
                    a.push(("axisTypeEnumId", "CsatParameter".into()));
                    a.push(("parameterId", param_id.clone()));
                }
            }
            self.push("moqui.math.CoordinateSystemAxis", &format!("{cs}#{k}"), a);
        }
        Some(cs)
    }

    fn tensor_elements(&mut self, id: &str, shape: &[Dim], flat: &[f64]) {
        let sizes: Vec<i64> = shape.iter().map(Dim::size).collect();
        for (li, v) in flat.iter().enumerate() {
            let mut rest = li as i64;
            let mut idx = vec![0i64; sizes.len()];
            for k in (0..sizes.len()).rev() {
                let s = sizes[k].max(1);
                idx[k] = rest % s;
                rest /= s;
            }
            let eid = format!("{id}_{li}");
            self.push(
                "moqui.math.TensorElement",
                &eid,
                vec![
                    ("tensorElementId", eid.clone()),
                    ("tensorId", id.into()),
                    ("elementTypeEnumId", "TctDense".into()),
                    ("linearIndex", li.to_string()),
                    ("realValue", fmt_num(*v)),
                ],
            );
        }
    }

    /// The imaginary parts of the elements just written, the last records.
    fn imaginary_parts(&mut self, parts: &[f64]) {
        let from = self.out.len() - parts.len();
        for (r, v) in self.out[from..].iter_mut().zip(parts).filter(|(_, v)| **v != 0.0) {
            r.attrs.push(("imaginaryValue".into(), fmt_num(*v)));
        }
    }

    /// A complex number of the text as a `Tensor` of rank 0 (Language.md 8.4).
    fn complex_literal(&mut self, id: &str, (re, im): (f64, f64)) -> Val {
        self.tensor_record(id, None, &[], Elem::Complex, None);
        self.tensor_elements(id, &[], &[re]);
        self.imaginary_parts(&[im]);
        self.complexes.insert(id.to_string());
        Val { opd: Opd::Tensor(id.to_string()), shape: Vec::new(), axes: Vec::new() }
    }

    /// `2 A` reads as 2 amperes; when a name of the unit is also a symbol of the definition the literal could be the
    /// product as well, so it is refused (§2.3).
    fn unit_is_symbol(&mut self, value: f64, unit: &str, at: Span) -> bool {
        let clash = unit
            .split(['·', '/'])
            .map(|p| p.split('^').next().unwrap_or(p).trim_end_matches(['²', '³']))
            .find(|n| self.d().syms.contains_key(*n))
            .map(str::to_string);
        if let Some(name) = &clash {
            // at the literal, not at the start of its line (NotationPlan N1.7)
            let line = std::mem::replace(&mut self.span, at);
            self.error(
                codes::UNIT_IS_SYMBOL,
                text!(
                    "`${value} ${unit}` reads as ${value} with the unit `${unit}`, but `${name}` is also a symbol of the definition: write `${value} · ${name}` for the product, or rename the symbol",
                    value = fmt_num(value),
                    unit,
                    name
                ),
            );
            self.span = line;
        }
        clash.is_some()
    }

    fn value_decl(&mut self, name: &str, expr: &ExprAst, purpose: &str) {
        match expr {
            ExprAst::Number { value, unit, span } if unit.as_deref().is_some_and(|u| self.unit_is_symbol(*value, u, *span)) => {}
            ExprAst::Number { value, unit, .. } => {
                let ptype = if value.fract() == 0.0 {
                    "PtNumberInteger"
                } else {
                    "PtNumberDecimal"
                };
                let id = self.obj_id(name);
                let code = self.local_id(name);
                let u = unit.as_deref().and_then(|u| self.uom(u));
                self.scalar_records(name, &id, &code, ptype, purpose, None, None, u, Some(*value));
            }
            // `let b = −3`, `let q = 1/2`
            e if const_num(e).is_some() => {
                let value = const_num(e).expect("a number");
                let ptype = if value.fract() == 0.0 { "PtNumberInteger" } else { "PtNumberDecimal" };
                let (id, code) = (self.obj_id(name), self.local_id(name));
                self.scalar_records(name, &id, &code, ptype, purpose, None, None, None, Some(value));
            }
            // `let v = (1, 2)` of a name used as a value (Language.md 2.5)
            ExprAst::Call { callee, data_args, .. } if callee == "vector" => {
                let values: Vec<f64> = data_args.iter().filter_map(|a| const_num(&a.value)).collect();
                self.array_decl(name, vec![Dim::N(values.len() as i64)], Elem::Real, Some(vec![values]), None, None, false);
            }
            ExprAst::SetLit { items, .. } | ExprAst::Tuple { items, .. } | ExprAst::OrderedLit { items, .. } => {
                let tid = self.obj_id(name);
                let members: Vec<String> = items.iter().map(print_expr).collect();
                // a set lists each member once (Language.md 8.18, B210); a tuple `(1, 1)` may repeat its values
                if !matches!(expr, ExprAst::Tuple { .. })
                    && let Some(twice) = members.iter().enumerate().find(|(i, m)| members[..*i].contains(m)).map(|(_, m)| m.clone()) {
                    self.error(
                        codes::DUPLICATE_SYMBOL,
                        text!("${member} is written twice in ${set}: a set lists each member once", member = twice, set = name),
                    );
                }
                self.push(
                    "moqui.basic.EnumerationType",
                    &tid,
                    vec![("enumTypeId", tid.clone()), ("description", name.into())],
                );
                for (i, m) in members.iter().enumerate() {
                    let eid = format!("{tid}_{}", transliterate_ascii(m));
                    self.push(
                        "moqui.basic.Enumeration",
                        &eid,
                        vec![
                            ("enumId", eid.clone()),
                            ("enumTypeId", tid.clone()),
                            ("enumCode", m.clone()),
                            ("description", m.clone()),
                            ("sequenceNum", (i + 1).to_string()),
                        ],
                    );
                }
                // `let J = ∅`: a group of the set's type with no member says "declared, with no members"; a set
                // declared without members has no group (Language.md 8.18, B0.1)
                if members.is_empty() {
                    let group = format!("{tid}_Members");
                    self.push(
                        "moqui.basic.Enumeration",
                        &group,
                        vec![
                            ("enumId", group.clone()),
                            ("enumTypeId", "EnumGroup".into()),
                            ("relatedEnumTypeId", tid.clone()),
                            ("description", format!("{name}: declared with no members")),
                        ],
                    );
                }
                self.add_sym(
                    name,
                    Sym::new(
                        Kind::Set {
                            type_id: tid.clone(),
                            members,
                            free: false,
                            ordered: matches!(expr, ExprAst::Tuple { .. } | ExprAst::OrderedLit { .. }),
                        },
                        tid,
                    ),
                );
            }
            // `let C = A ∩ B`, `let C = {x ∈ A | x mod 2 = 0}`: a set whose members the text fixes (Language.md 8.18, B2)
            e if !matches!(e, ExprAst::Ident { .. }) && self.is_set_expr(e) => match self.fold(e) {
                Some(members) => {
                    let lit = ExprAst::SetLit { items: members.iter().map(|m| ExprAst::Number { value: *m, unit: None, span: self.span }).collect(), span: self.span };
                    self.value_decl(name, &lit, purpose);
                }
                None => self.error(
                    codes::QUANTIFIER,
                    text!(
                        "`let ${name} = …` declares a set whose members the text fixes; these depend on data or on the model: compute the subset with `${name} ≔ …` (Language.md 8.18)",
                        name = name
                    ),
                ),
            },
            ExprAst::MatrixLit { rows, .. } => {
                if let Some(e) = rows.iter().flatten().find(|e| const_complex(e).is_none()) {
                    self.error(
                        codes::SYNTAX_ERROR,
                        text!("`${element}` in the matrix `${name}` is not a number", element = print_expr(e), name),
                    );
                }
                let of = |part: fn((f64, f64)) -> f64| -> Vec<Vec<f64>> {
                    rows.iter().map(|r| r.iter().map(|e| const_complex(e).map_or(0.0, part)).collect()).collect()
                };
                let vals = of(|z| z.0);
                let shape = vec![
                    Dim::N(vals.len() as i64),
                    Dim::N(vals.first().map_or(0, |r| r.len()) as i64),
                ];
                let complex = rows.iter().flatten().any(is_complex_number);
                let elem = if complex { Elem::Complex } else { Elem::Real };
                self.array_decl(name, shape, elem, Some(vals), None, None, false);
                if complex {
                    self.imaginary_parts(&of(|z| z.1).concat());
                }
            }
            e if is_complex_number(e) => {
                let (re, im) = const_complex(e).expect("a number");
                self.array_decl(name, Vec::new(), Elem::Complex, Some(vec![vec![re]]), None, None, false);
                self.imaginary_parts(&[im]);
            }
            ExprAst::Binary { op: BinOp::Cross, .. } if crosses_intervals(expr) => {
                // A box `[a, b] × [c, d] × …`: the vectors of its corners.
                let mut factors = Vec::new();
                flatten_cross(expr, &mut factors);
                let mut low = Vec::new();
                let mut high = Vec::new();
                for f in &factors {
                    if let ExprAst::Interval { low: l, high: h, .. } = f {
                        low.push(print_expr(l));
                        high.push(print_expr(h));
                    }
                }
                self.region_box(name, low, high);
            }
            ExprAst::Call {
                callee,
                data_args,
                role_args,
                ..
            } if callee == "hex" => self.mesh(name, data_args, role_args),
            ExprAst::Binary { op: BinOp::Union, .. } => {
                let mut patches = Vec::new();
                flatten_union(expr, &mut patches);
                let mesh = self.d().mesh_id.clone();
                for p in patches {
                    // a part declared with its condition (Language.md 8.15)
                    if self.d().syms.contains_key(&p) {
                        continue;
                    }
                    let id = self.obj_id(&p);
                    let mut a: Attrs = vec![("meshGroupId", id.clone())];
                    a.extend(mesh.clone().map(|m| ("meshId", m)));
                    a.push(("purposeEnumId", "MgpBoundaryCondition".into()));
                    a.push(("groupName", p.clone()));
                    self.push("moqui.math.MeshGroup", &id, a);
                    self.add_sym(&p, Sym::new(Kind::Patch, id));
                }
            }
            e if self.mesh_or_space(name, e) => {}
            _ => {
                let id = self.obj_id(name);
                self.error(
                    codes::SYNTAX_ERROR,
                    format!("`let {name} = …` has a value the translator does not map ({id})"),
                );
            }
        }
    }

    /// The records of the box with these corners, one text for each axis.
    fn region_box(&mut self, name: &str, low: Vec<String>, high: Vec<String>) {
        let n = low.len() as i64;
        self.dm().mesh_dim = Some(n);
        let base = self.obj_id(name);
        let lo: Vec<Result<f64, String>> = low.iter().map(|s| Err(s.clone())).collect();
        let hi: Vec<Result<f64, String>> = high.iter().map(|s| Err(s.clone())).collect();
        self.mixed_vector(
            &format!("{base}_min"),
            &format!("{name} min"),
            None,
            &lo,
            Some(space(n)),
        );
        self.mixed_vector(
            &format!("{base}_max"),
            &format!("{name} max"),
            None,
            &hi,
            Some(space(n)),
        );
        self.add_sym(name, Sym::new(Kind::Box { low, high }, base));
    }

    fn mesh(&mut self, name: &str, data_args: &[CallArg], role_args: &[CallArg]) {
        let domain = data_args.first().map(|a| print_expr(&a.value)).unwrap_or_default();
        let mut topo = format!("{{\"generator\":\"hex\",\"domain\":{}", json_str(&domain));
        for a in role_args {
            if let Some(n) = &a.name {
                let items: Vec<String> = match &a.value {
                    ExprAst::Tuple { items, .. } => items.iter().map(json_value).collect(),
                    other => vec![json_value(other)],
                };
                topo.push_str(&format!(",{}:[{}]", json_str(n), items.join(",")));
            }
        }
        topo.push('}');
        let purpose = self
            .d()
            .model_type
            .clone()
            .and_then(|t| resolve_enum_name(self.vocab, "MeshPurpose", &t).ok());
        self.mesh_record(name, "MtHexahedral", purpose, Some(&domain), topo);
    }

    fn mesh_record(&mut self, name: &str, mesh_type: &str, purpose: Option<String>, domain: Option<&str>, topo: String) {
        let id = self.obj_id(name);
        self.push(
            "moqui.math.Graph",
            &id,
            vec![("graphId", id.clone()), ("name", name.into())],
        );
        let boxed = domain.and_then(|d| self.d().syms.get(d)).filter(|s| matches!(s.kind, Kind::Box { .. })).map(|s| s.id.clone());
        let mut a: Attrs = vec![
            ("meshId", id.clone()),
            ("graphId", id.clone()),
            ("meshTypeEnumId", mesh_type.into()),
        ];
        a.extend(purpose.map(|p| ("purposeEnumId", p)));
        a.push(("name", name.into()));
        if let Some(b) = boxed {
            a.push(("boundingBoxMinVectorId", format!("{b}_min")));
            a.push(("boundingBoxMaxVectorId", format!("{b}_max")));
        }
        a.push(("topology", topo));
        self.push("moqui.math.Mesh", &id, a);
        self.dm().mesh_id = Some(id.clone());
        self.add_sym(name, Sym::new(Kind::Mesh, id));
    }

    fn patch_condition(&mut self, c: &PatchConditionAst) {
        self.span = c.span;
        if let (Some(time), Some(relation)) = (&c.time, &c.relation) {
            return self.start_of_field(relation, time);
        }
        let group = match self.d().syms.get(&c.patch) {
            Some(s) => s.id.clone(),
            None => {
                self.error(codes::UNDECLARED_SYMBOL, format!("undeclared patch `{}`", c.patch));
                return;
            }
        };
        let Some(rel) = &c.relation else {
            self.dm().links.push(Link {
                data_type: None,
                purpose: Some("MmdpBcEmpty".into()),
                field: "",
                id: None,
                uom: None,
                mesh_group: Some(group), space: None,
            });
            return;
        };
        if self.given_on(rel, &c.patch, &group) {
            return;
        }
        let ExprAst::Binary {
            op: BinOp::Eq,
            left,
            right,
            ..
        } = rel
        else {
            self.error(codes::SYNTAX_ERROR, "a boundary condition is `field = value on Γ`");
            return;
        };
        let ExprAst::Ident { name: field, .. } = left.as_ref() else {
            self.error(codes::SYNTAX_ERROR, "a boundary condition sets a field");
            return;
        };
        let Some(fsym) = self.d().syms.get(field).cloned() else {
            self.error(codes::UNDECLARED_SYMBOL, format!("undeclared field `{field}`"));
            return;
        };
        let dim = fsym.shape.first().map_or(1, Dim::size) as usize;
        let comps: Vec<Result<f64, String>> = match right.as_ref() {
            ExprAst::Tuple { items, .. } => items
                .iter()
                .map(|e| const_num(e).ok_or_else(|| print_expr(e)))
                .collect(),
            e => {
                let c = const_num(e).ok_or_else(|| print_expr(e));
                vec![c; dim]
            }
        };
        let id = format!("{}_{}", fsym.id, self.local_id(&c.patch));
        let vspace = self.d().mesh_dim.map(space);
        self.mixed_vector(&id, "", Some(field), &comps, vspace);
        self.dm().links.push(Link {
            data_type: Some("MmdtVector".into()),
            purpose: Some("MmdpBcDirichlet".into()),
            field: "vectorId",
            id: Some(id),
            uom: None,
            mesh_group: Some(group), space: None,
        });
    }

    // ----------------------------------------------------------------- ≔

    fn define(&mut self, lhs: &DefineLhs, expr: &ExprAst, label: Option<&str>, purpose: &str) {
        self.purpose_now = purpose.to_string();
        // `R ≔ {(x, y) ∈ A × B | P}`: a relation computed by the run, its matrix in 𝔹 (Language.md 8.18, B3)
        if let DefineLhs::Single(name) = lhs
            && let Some((vars, sets, condition)) = self.product_comprehension(expr)
        {
            let name = self.subst(name);
            self.define_relation(&name, &vars, &sets, &condition, label, purpose);
            return;
        }
        // `L ≔ P` of a relation: the same relation under another name
        if let DefineLhs::Single(name) = lhs
            && let ExprAst::Ident { name: of, .. } = expr
            && let Some(sets) = self.d().relations.get(of).cloned()
        {
            let name = self.subst(name);
            self.define_value(lhs, expr, label, purpose);
            self.mark_relation(&name, &sets);
            return;
        }
        // `R ≔ P ∩ Q`, `S ≔ {x ∈ A | v_x > 0}`: a subset computed by the run, its characteristic function over the
        // carrier, marked as a subset (Language.md 8.18, B2)
        if let DefineLhs::Single(name) = lhs
            && self.is_set_expr(expr)
        {
            let name = self.subst(name);
            let Some(k) = self.carrier(expr) else {
                self.error(codes::QUANTIFIER, text!("the parts of ${set} are over two carriers (Language.md 8.18)", set = print_expr(expr)));
                return;
            };
            let array = match self.chi(expr, &k).and_then(|c| self.as_array(c, &k)) {
                Ok(a) => a,
                Err(t) => {
                    self.error(codes::QUANTIFIER, t);
                    return;
                }
            };
            self.define_value(&DefineLhs::Single(name.clone()), &array, label, purpose);
            let id = self.obj_id(&name);
            for i in 0..self.out.len() {
                let r = &self.out[i];
                let tensor = r.entity == "moqui.math.Tensor";
                if (tensor || r.entity == "moqui.math.Vector") && r.id == id {
                    self.set_attr(i, "purposeEnumId", "TpSubset".into());
                    if tensor {
                        self.set_attr(i, "dataTypeEnumId", "DtBool".into());
                    }
                }
            }
            if let Some(mut sym) = self.d().syms.get(name.as_str()).cloned() {
                sym.elem = Elem::Bool;
                self.add_sym(&name, sym);
            }
            self.dm().subsets.insert(name, k);
            return;
        }
        self.define_value(lhs, expr, label, purpose);
    }

    /// `≔` of a value: a scalar, an array, a function (Language.md 5).
    fn define_value(&mut self, lhs: &DefineLhs, expr: &ExprAst, label: Option<&str>, purpose: &str) {
        let applied = self.apply_frames(expr);
        let applied = self.apply_quantifiers(&applied);
        let expr = &applied;
        // the indices that its sums bind are those of the axes; a free one is of the elements that the line defines
        let before = self.diags.len();
        self.check_indices(expr, None, &Text::from(""));
        let found = self.diags.split_off(before);
        self.diags.extend(found.into_iter().filter(|d| matches!(d.code, codes::INDEX_AXIS_MISMATCH | codes::INDEX_BOUND_TWICE)));
        match lhs {
            DefineLhs::Single(name) if is_decomposition_call(expr) => {
                let name = self.subst(name);
                self.define_decomposition(&[name], expr);
            }
            DefineLhs::Single(name) => {
                let name = self.subst(name);
                let Some(name) = self.defined_by_elements(name, expr) else { return };
                self.define_single(&name, expr, label, purpose);
            }
            DefineLhs::Function { name, args } => {
                let id = self.obj_id(name);
                let shape = self.shape_of(expr);
                // `t(x) ≔ (x, 1)` is a vector at each x: it is not applied element by element
                let of_scalars = shape.is_empty() && self.of_scalars(args, expr);
                // the rule, then its signature: the variables in order (Language.md 8.4)
                let (v, idx) = self.node(expr, &id, None);
                let idx = idx.or_else(|| self.value_of(&id, v));
                self.top_attrs(idx, name, label, ("", String::new()));
                let of_rule = |r: &&IrRecord| r.entity == "moqui.math.TransformationOperand" && r.get("transformationId") == Some(id.as_str());
                let first = self.out.iter().filter(of_rule).count();
                for (k, variable) in args.iter().enumerate() {
                    if let Some(v) = self.ident(variable) {
                        self.place(&id, first + k, "TotFormalVariable", &v);
                    }
                }
                let mut sym = Sym::new(Kind::Function, id.clone());
                sym.trans = Some(id.clone());
                (sym.shape, sym.variables, sym.of_scalars) = (shape, args.clone(), of_scalars);
                self.add_sym(name, sym);
                self.dm().links.push(Link::trans(&id, None));
            }
            DefineLhs::Multi(names) if matches!(expr, ExprAst::Call { callee, .. } if callee == "split") => {
                self.define_split(names, expr, purpose)
            }
            DefineLhs::Multi(names) if matches!(expr, ExprAst::Call { callee, .. } if callee == "meshgrid") => {
                self.define_meshgrid(names, expr, purpose)
            }
            DefineLhs::Multi(names) if self.tested(expr) => self.define_test(names, expr, purpose),
            DefineLhs::Multi(names) => self.define_decomposition(names, expr),
            DefineLhs::Tucker { core, factors } => self.define_tucker(core, factors, expr),
        }
    }

    /// The array that `name ≔ e` defines when `e` has free indices: `F` for `F_{ij} ≔ …`, whose indices are the axes of
    /// `F` in their order (Language.md 8.4); `name` itself otherwise. `None` after an error.
    fn defined_by_elements(&mut self, name: String, e: &ExprAst) -> Option<String> {
        let axes = self.axes_of(e);
        if axes.is_empty() {
            return Some(name);
        }
        let free: Vec<String> = axes
            .iter()
            .flat_map(|a| match tuple_letters(a) {
                t if t.is_empty() => vec![a.clone()],
                t => t.into_iter().map(str::to_string).collect(),
            })
            .collect();
        let declared = self.index_notation(&name).map(|(base, indices)| (base, indices.concat()));
        let written = declared.clone().or_else(|| {
            let (base, suffix) = name.rsplit_once('_')?;
            let indices: Vec<String> = suffix.chars().filter(|c| !matches!(c, '{' | '}' | ',')).map(String::from).collect();
            // `K_p` of an undeclared `K` is a name unless its letters are the free indices
            let same = indices.len() == free.len() && indices.iter().all(|i| free.contains(i));
            (same && !base.is_empty()).then(|| (base.to_string(), indices))
        });
        let name = match written {
            Some((_, indices)) if indices != free => {
                self.error(
                    codes::FREE_INDEX,
                    text!(
                        "`${name}`: its indices are ${left}, and the right side gives its elements by ${right}: the two are the same, in the same order",
                        name,
                        left = indices.join(", "),
                        right = free.join(", ")
                    ),
                );
                return None;
            }
            Some((base, _)) => base,
            None => name,
        };
        let shape = self.shape_of_elements(e, &axes);
        if let Some(s) = self.d().syms.get(&name)
            && s.trans.is_none()
            && !shape.is_empty()
            && s.shape != shape
        {
            let wanted = shape_text(&s.shape);
            self.error(
                codes::SHAPE_MISMATCH,
                text!("`${name}` is declared in ${wanted}, and its elements are in ${given}", name, wanted, given = shape_text(&shape)),
            );
            return None;
        }
        Some(name)
    }

    /// The shape of the elements of `e` by its free indices `axes`: each runs over the set of an axis it is written on.
    /// Empty when one has no set.
    fn shape_of_elements(&self, e: &ExprAst, axes: &[String]) -> Vec<Dim> {
        let mut names = Vec::new();
        idents_of(e, &mut names);
        let mut over: HashMap<String, Dim> = HashMap::new();
        for n in &names {
            let Some((base, indices)) = self.index_notation(n) else { continue };
            for (d, i) in self.d().syms[&base].shape.iter().zip(indices) {
                if let Dim::T { label, .. } = d {
                    over.insert(tuple_axis(label, &i), d.clone());
                    for (letter, set) in i.iter().zip(self.tuples_over(label)) {
                        if let Some(d) = self.set_dim(&set) {
                            over.entry(letter.clone()).or_insert(d);
                        }
                    }
                } else {
                    over.insert(i.concat(), d.clone());
                }
            }
        }
        axes.iter().map(|a| over.get(a).cloned()).collect::<Option<Vec<_>>>().unwrap_or_default()
    }

    /// `b ≔ s`, a right side that is a name or a number alone: the value of that operand (Language.md 8.11).
    fn value_of(&mut self, id: &str, v: Val) -> Option<usize> {
        let (mark, shape) = (self.out.len(), v.shape.clone());
        self.finish_op(mark, id, None, "TtFunctionValue", vec![("TotSingle", v)], shape).1
    }

    /// Whether the rule `e` of a function of `variables` has scalars alone, so that the function is also applied
    /// element by element (Language.md 8.11).
    fn of_scalars(&self, variables: &[String], e: &ExprAst) -> bool {
        let mut names = variables.to_vec();
        idents_of(e, &mut names);
        // a derivative with respect to an array is not the one of each element apart
        if names.iter().any(|n| is_array_derivative(n)) {
            return false;
        }
        names.iter().all(|n| match self.d().syms.get(&self.subst(n)) {
            Some(s) if matches!(s.kind, Kind::Function) => s.of_scalars,
            Some(s) => s.shape.is_empty(),
            None => self.index_notation(n).is_none(),
        })
    }

    /// The function a call is of, and its name.
    fn function_of(&self, callee: &str, subscript: Option<&str>) -> Option<(String, Sym)> {
        let names = match subscript {
            Some(s) => vec![format!("{callee}_{s}"), format!("{callee}_{{{s}}}")],
            None => vec![callee.to_string()],
        };
        names.into_iter().find_map(|n| {
            let n = self.subst(&n);
            let s = self.d().syms.get(&n).filter(|s| matches!(s.kind, Kind::Function))?.clone();
            Some((n, s))
        })
    }

    /// The function whose value a call gives, what is evaluated (the function, or a derivative of it) and the
    /// arguments: `f(a, b)`, `TtFunctionValue(TtDerivative(f, x), a)`.
    fn application<'e>(&self, e: &'e ExprAst) -> Option<(String, Sym, Option<&'e ExprAst>, Vec<&'e ExprAst>)> {
        let ExprAst::Call {
            callee,
            subscript,
            data_args,
            role_args,
            ..
        } = e
        else {
            return None;
        };
        if !role_args.is_empty() {
            return None;
        }
        let args = data_args.iter().map(|a| &a.value);
        if callee == "TtFunctionValue" {
            let derivative = &data_args.first()?.value;
            let ExprAst::Call { callee: ty, data_args: of, .. } = derivative else { return None };
            let ExprAst::Ident { name, .. } = &of.first()?.value else { return None };
            let (name, mut f) = self.function_of(name, None)?;
            if is_array_derivative(ty) {
                (f.shape, f.of_scalars) = (self.shape_of(derivative), false);
            }
            return Some((name, f, Some(derivative), args.skip(1).collect()));
        }
        let (name, f) = self.function_of(callee, subscript.as_deref())?;
        Some((name, f, None, args.collect()))
    }

    /// `f(a, b)` (Language.md 8.11): the rule itself when the arguments are the function's own variables.
    fn apply(
        &mut self,
        (name, f, derivative, args): (String, Sym, Option<&ExprAst>, Vec<&ExprAst>),
        id: &str,
        parent: Option<&str>,
    ) -> (Val, Option<usize>) {
        let own = f.variables.len() == args.len()
            && f.variables.iter().zip(&args).all(|(v, a)| matches!(a, ExprAst::Ident { name, .. } if name == v));
        if own && derivative.is_none() {
            return (self.sym_val(&f, Vec::new()), None);
        }
        let mut variables = Vec::new();
        for (v, a) in f.variables.iter().zip(&args) {
            let Some(value) = self.ident(v) else {
                self.error(codes::UNDECLARED_SYMBOL, format!("undeclared symbol `{v}`"));
                return (Val::lit(0.0), None);
            };
            let given = self.shape_of(a);
            if !f.of_scalars && given != value.shape {
                self.error(
                    codes::SHAPE_MISMATCH,
                    text!(
                        "`${argument}` for `${variable}` of `${function}` is in ${given}, not in ${wanted}: only a function of scalars alone is applied element by element",
                        argument = print_expr(a),
                        variable = v,
                        function = name,
                        given = shape_text(&given),
                        wanted = shape_text(&value.shape)
                    ),
                );
                return (Val::lit(0.0), None);
            }
            variables.push(value);
        }
        let operands: Vec<(&'static str, &ExprAst)> = args.iter().map(|a| ("TotArgument", *a)).collect();
        let what = match derivative {
            Some(d) => Arg::Expr(d),
            None => Arg::Fixed(self.sym_val(&f, Vec::new())),
        };
        let mut vals = vec![("TotSingle", what)];
        for (v, a) in variables.into_iter().zip(self.in_step(&operands, false, false)) {
            vals.push(("TotVariable", Arg::Fixed(v)));
            vals.push(a);
        }
        let mark = self.out.len();
        let vals = self.operand_values(id, vals);
        let shape = if f.of_scalars {
            vals.iter()
                .filter(|(r, _)| *r == "TotArgument")
                .fold(Vec::new(), |acc, (_, v)| broadcast(&acc, &v.shape))
        } else {
            f.shape.clone()
        };
        self.finish_op(mark, id, parent, "TtFunctionValue", vals, shape)
    }

    /// `TtDerivative(f, x, …)`, which `derivative::resolve` put in the place of `df/dx` (Language.md 8.11).
    fn derivative(&mut self, data_args: &[CallArg], id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let mut args = Vec::new();
        for (i, a) in data_args.iter().enumerate() {
            let ExprAst::Ident { name, .. } = &a.value else { continue };
            let found = if i == 0 {
                self.function_of(name, None).map(|(_, f)| self.sym_val(&f, Vec::new()))
            } else {
                self.ident(name)
            };
            let Some(v) = found else {
                self.error(codes::UNDECLARED_SYMBOL, format!("undeclared symbol `{name}`"));
                return (Val::lit(0.0), None);
            };
            if i > 0 && !v.shape.is_empty() {
                self.error(
                    codes::FUNCTION,
                    text!("the derivative is with respect to a scalar: `${variable}` is not one", variable = name),
                );
                return (Val::lit(0.0), None);
            }
            args.push((if i == 0 { "TotSingle" } else { "TotVariable" }, Arg::Fixed(v)));
        }
        self.op(id, parent, "TtDerivative", args)
    }

    /// `TtGradient(f, x)`, `TtJvp(f, x, v)`, … (Language.md 8.11, M8).
    fn array_derivative(&mut self, e: &ExprAst, id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let ExprAst::Call { callee, data_args, .. } = e else { unreachable!() };
        let (name, ty) = crate::derivative::OF_ARRAYS
            .iter()
            .find(|(_, t, ..)| t == callee)
            .map(|(n, t, ..)| (*n, *t))
            .unwrap_or_default();
        let function = match &data_args[0].value {
            ExprAst::Ident { name, .. } => self.function_of(name, None).map(|(_, f)| f),
            _ => None,
        };
        let variable = match &data_args[1].value {
            ExprAst::Ident { name, .. } => self.ident(name),
            _ => None,
        };
        let (Some(f), Some(x)) = (function, variable) else {
            let missing = data_args[..2].iter().map(|a| print_expr(&a.value)).collect::<Vec<_>>().join(", ");
            self.error(codes::UNDECLARED_SYMBOL, format!("undeclared symbol `{missing}`"));
            return (Val::lit(0.0), None);
        };
        if matches!(ty, "TtGradient" | "TtHessian") && !f.shape.is_empty() {
            self.error(
                codes::SHAPE_MISMATCH,
                text!(
                    "`${operation}` takes a function whose value is a scalar: `${function}` is in ${given}; `jacobian` takes any",
                    operation = name,
                    function = print_expr(&data_args[0].value),
                    given = shape_text(&f.shape)
                ),
            );
            return (Val::lit(0.0), None);
        }
        let wanted = match ty {
            "TtJvp" => Some(x.shape.clone()),
            "TtVjp" => Some(f.shape.clone()),
            _ => None,
        };
        let given = data_args.get(2).map(|a| self.shape_of(&a.value));
        if let (Some(wanted), Some(given)) = (wanted, given)
            && wanted != given
        {
            self.error(
                codes::SHAPE_MISMATCH,
                text!(
                    "`${argument}` of `${operation}` is in ${given}, not in ${wanted}",
                    argument = print_expr(&data_args[2].value),
                    operation = name,
                    given = shape_text(&given),
                    wanted = shape_text(&wanted)
                ),
            );
            return (Val::lit(0.0), None);
        }
        let shape = self.shape_of(e);
        let mut args = vec![("TotSingle", Arg::Fixed(self.sym_val(&f, Vec::new()))), ("TotVariable", Arg::Fixed(x))];
        args.extend(data_args.get(2).map(|a| ("TotArgument", Arg::Expr(&a.value))));
        let mark = self.out.len();
        let vals = self.operand_values(id, args);
        self.finish_op(mark, id, parent, ty, vals, shape)
    }

    /// `∫_a^b e dx; tol = …` (Language.md 8.12): integrand, variable, lower and upper limit, then the options.
    fn integral(
        &mut self,
        data_args: &[CallArg],
        role_args: &[CallArg],
        id: &str,
        parent: Option<&str>,
    ) -> (Val, Option<usize>) {
        let roles = ["TotSingle", "TotVariable", "TotLowerLimit", "TotUpperLimit"];
        let mut args = Vec::new();
        for (role, a) in roles.iter().zip(data_args) {
            let shape = self.shape_of(&a.value);
            if !shape.is_empty() {
                self.span = a.value.span();
                self.error(
                    codes::SHAPE_MISMATCH,
                    text!(
                        "`${expression}` is in ${given}: the integrand, the variable and the limits of an integral are scalars",
                        expression = print_expr(&a.value),
                        given = shape_text(&shape)
                    ),
                );
                return (Val::lit(0.0), None);
            }
            let infinite = match &a.value {
                ExprAst::Ident { name, .. } if name == "+∞" => Some(f64::INFINITY),
                ExprAst::Ident { name, .. } if name == "−∞" => Some(f64::NEG_INFINITY),
                _ => None,
            };
            args.push((*role, match infinite {
                Some(x) => Arg::Param("PdGenericDecimal".into(), x),
                None => Arg::Expr(&a.value),
            }));
        }
        for a in role_args {
            match resolve_named_or_homonymous(self.vocab, "TtIntegral", a.name.as_deref(), None, self.file, a.span) {
                Ok(RoleOrParamMatch::Param(p)) => {
                    let value = match &a.value {
                        ExprAst::Ident { name, .. } => self.d().syms.get(name).and_then(|s| s.value),
                        other => const_num(other),
                    };
                    match (value, self.unvalued_scalar(&a.value)) {
                        (Some(v), _) => args.push(("TotParameter", Arg::Param(p.parameter_def_id.clone(), v))),
                        // a tolerance or a count of subdivisions read at the run (Language.md 8.4)
                        (None, Some(name)) => {
                            args.push(("TotParameter", Arg::Symbol(p.parameter_def_id.clone(), p.code.clone(), name)))
                        }
                        (None, None) => {
                            self.span = a.span;
                            self.error(
                                codes::UNKNOWN_ROLE,
                                text!("`${parameter}` needs a value known in the definition", parameter = p.code),
                            );
                        }
                    }
                }
                Ok(RoleOrParamMatch::Role(_)) => {}
                Err(d) => self.diags.push(d),
            }
        }
        let mark = self.out.len();
        let vals = self.operand_values(id, args);
        self.finish_op(mark, id, parent, "TtIntegral", vals, Vec::new())
    }

    /// `Σ_{k=a}^b e`, `Π_{k=a}^b e` (Language.md 8.13): the term, the variable and the limits.
    fn range(&mut self, callee: &str, data_args: &[CallArg], id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let sum = callee == "range_sum";
        let ttype = match callee {
            "range_sum" => "TtRangeSum",
            "range_prod" => "TtRangeProd",
            "range_max" => "TtRangeMax",
            "range_min" => "TtRangeMin",
            "interval_max" => "TtIntervalMax",
            _ => "TtIntervalMin",
        };
        let roles = ["TotSingle", "TotVariable", "TotLowerLimit", "TotUpperLimit"];
        // a term without operations is still computed for each number
        let shape = self.shape_of(&data_args[0].value);
        for (k, a) in data_args.iter().enumerate() {
            let given = self.shape_of(&a.value);
            if !given.is_empty() && (k > 0 || !sum) {
                self.span = a.value.span();
                self.error(
                    codes::SHAPE_MISMATCH,
                    text!(
                        "`${expression}` is in ${given}: the limits of a sum and the factors of a product are scalars",
                        expression = print_expr(&a.value),
                        given = shape_text(&given)
                    ),
                );
                return (Val::lit(0.0), None);
            }
        }
        let args = roles.iter().zip(data_args).map(|(r, a)| (*r, Arg::Expr(&a.value))).collect();
        let mark = self.out.len();
        let vals = self.operand_values(id, args);
        self.finish_op(mark, id, parent, ttype, vals, shape)
    }

    fn top_attrs(&mut self, idx: Option<usize>, symbol: &str, label: Option<&str>, result: (&'static str, String)) {
        if let Some(i) = idx {
            let rec = &mut self.out[i];
            // symbol right after the id, then name and result
            rec.attrs.insert(1, ("symbol".into(), symbol.into()));
            if let Some(l) = label {
                rec.attrs.push(("name".into(), l.into()));
            }
            if !result.0.is_empty() {
                rec.attrs.push((result.0.into(), result.1));
            }
        }
    }

    fn define_single(&mut self, name: &str, expr: &ExprAst, label: Option<&str>, purpose: &str) {
        let id = self.obj_id(name);
        // T_{a→b} ≔ A; T_{b→a} ≔ T_{a→b}⁻¹, T_{a→c} ≔ T_{b→c} T_{a→b}: a matrix computed first (Language.md 8.3)
        if let Some((a, b)) = coord_pair(name) {
            match expr {
                ExprAst::Ident { name: m, .. } if !self.d().frames.contains_key(m) => self.coord_transform(&id, name, &a, &b, m),
                _ => self.computed_coord_transform(&id, name, &a, &b, expr, label, purpose),
            }
            return;
        }
        // Structured results and extractions: their records are real matrices
        let of_complex = match expr {
            ExprAst::Call { callee, data_args, .. } if matches!(callee.as_str(), "diag" | "triu" | "tril" | "band") => {
                let complex = data_args.first().is_some_and(|a| self.is_complex_expr(&a.value));
                if complex {
                    self.refuse_complex(callee);
                    return;
                }
                false
            }
            ExprAst::Index { target, .. } => self.is_complex_expr(target),
            _ => false,
        };
        if !of_complex && let Some(()) = self.extraction(&id, name, expr, label) {
            return;
        }
        // `s ≔ reshape(e)`: the shape is the declared one of `s` (M025 when there is none)
        if let ExprAst::Call { callee, .. } = expr
            && callee == "reshape"
        {
            let declared = self
                .d()
                .syms
                .get(name)
                .filter(|s| matches!(s.kind, Kind::Vector | Kind::Matrix | Kind::Tensor) && s.trans.is_none())
                .map(|s| s.shape.clone());
            match declared {
                Some(shape) => self.reshape = Some((expr as *const ExprAst as usize, shape)),
                None => {
                    self.error(
                        codes::RESHAPE_TARGET,
                        text!(
                            "`${name}` is not declared as a vector, matrix or tensor: `reshape` gives it its declared shape (`let ${name} ∈ ℝ^{…}`)",
                            name
                        ),
                    );
                    return;
                }
            }
        }
        let shape = match &self.reshape {
            Some((at, shape)) if *at == expr as *const ExprAst as usize => shape.clone(),
            _ => match self.axes_of(expr) {
                axes if axes.is_empty() => self.shape_of(expr),
                axes => self.shape_of_elements(expr, &axes),
            },
        };
        // a shape declared by a `let` is the result's: another one is refused, never silently replaced
        if let Some(s) = self.d().syms.get(name)
            && s.trans.is_none()
            && matches!(s.kind, Kind::Vector | Kind::Matrix | Kind::Tensor)
            && !shape.is_empty()
            // a size the compiler does not know (−1, as the factors of a decomposition) contradicts nothing
            && !shape.iter().any(|d| matches!(d, Dim::N(n) if *n < 0))
            && s.shape != shape
        {
            let wanted = shape_text(&s.shape);
            self.error(
                codes::SHAPE_MISMATCH,
                text!("`${name}` is declared in ${wanted}, and its right side is in ${given}", name, wanted, given = shape_text(&shape)),
            );
            return;
        }
        let mut sym;
        let result: (&'static str, String);
        let mut out_link = None;
        // the unit of an array declared by a `let` before (a scalar keeps its own in its records)
        let declared_uom = self.d().syms.get(name).filter(|s| s.kind != Kind::Scalar).and_then(|s| s.uom.clone());
        // a boolean result is a `Tensor` of `DtBool`, of rank 0 for one value (Language.md 8.4, booleans)
        let boolean = self.is_bool_expr(expr);
        // and a complex one a `Tensor` of `DtComplex128`
        let complex = !boolean && self.is_complex_expr(expr);
        let kind = if boolean || complex {
            Kind::Tensor
        } else if shape.is_empty() {
            Kind::Scalar
        } else {
            array_kind(&shape, Elem::Real)
        };
        match kind {
            Kind::Scalar => {
                let code = self.local_id(name);
                // the unit and the type of its `let` stay the result's
                let declared = self.d().syms.get(name).map(|s| s.uom.clone());
                let mut kept = ("PtNumberDecimal", None);
                if let Some(uom) = declared
                    && let Some(def) = self.out.iter().rev().find(|r| r.entity == "moqui.math.ParameterDef" && r.id == id)
                {
                    let of = |field: &str| def.attrs.iter().find(|(k, _)| *k == field).map(|(_, v)| v.clone());
                    if of("parameterTypeEnumId").as_deref() == Some("PtNumberInteger") {
                        kept.0 = "PtNumberInteger";
                    }
                    kept.1 = uom.zip(of("uomTypeEnumId"));
                }
                self.scalar_records(name, &id, &code, kept.0, purpose, None, None, kept.1, None);
                sym = self.d().syms.get(name).cloned().expect("scalar");
                result = ("resultParameterId", id.clone());
            }
            Kind::Vector => {
                self.push(
                    "moqui.math.Vector",
                    &id,
                    vec![
                        ("vectorId", id.clone()),
                        ("symbol", name.into()),
                        ("dimension", shape[0].size().to_string()),
                    ],
                );
                sym = Sym::new(Kind::Vector, id.clone());
                result = ("resultVectorId", id.clone());
                out_link = Some(("MmdtVector", "vectorId"));
            }
            Kind::Matrix => {
                self.matrix_record(
                    &id,
                    Some(name),
                    shape[0].size(),
                    shape[1].size(),
                    "MtDense",
                    Some("MpOutput"),
                );
                sym = Sym::new(Kind::Matrix, id.clone());
                result = ("resultMatrixId", id.clone());
                out_link = Some(("MmdtMatrix", "matrixId"));
            }
            _ => {
                let elem = match (boolean, complex) {
                    (true, _) => Elem::Bool,
                    (_, true) => Elem::Complex,
                    _ => Elem::Real,
                };
                self.tensor_record(&id, Some(name), &shape, elem, None);
                sym = Sym::new(Kind::Tensor, id.clone());
                sym.elem = elem;
                result = ("resultTensorId", id.clone());
                out_link = Some(("MmdtTensor", "tensorId"));
            }
        }
        // the right side of `≔` is a value: a comparison there is a boolean
        self.value_ctx += 1;
        // a number of the text is the operand of the value, not the value
        let (v, idx) = match const_complex(expr).filter(|_| complex) {
            Some(z) => (self.complex_literal(&format!("{id}_Op_0"), z), None),
            None => self.node(expr, &id, None),
        };
        self.value_ctx -= 1;
        let idx = idx.or_else(|| self.value_of(&id, v));
        self.top_attrs(idx, name, label, result);
        sym.shape = shape;
        sym.trans = Some(id.clone());
        self.add_sym(name, sym);
        self.dm().links.push(Link::trans(&id, None));
        if let Some((dt, f)) = out_link {
            self.dm().links.push(Link {
                data_type: Some(dt.into()),
                purpose: Some("MmdpModelOutputs".into()),
                field: f,
                id: Some(id),
                uom: declared_uom,
                mesh_group: None, space: None,
            });
        }
    }

    fn coord_transform(&mut self, id: &str, name: &str, a: &str, b: &str, m: &str) {
        let (Some(sa), Some(sb), Some(sm)) = (
            self.d().syms.get(a).cloned(),
            self.d().syms.get(b).cloned(),
            self.d().syms.get(m).cloned(),
        ) else {
            self.error(
                codes::UNDECLARED_SYMBOL,
                format!("`{name}` needs two coordinate systems and a matrix"),
            );
            return;
        };
        // the spaces of a change of coordinates are those of its two coordinate systems, never the size of its matrix;
        // they are the transformation's, not the matrix's (Language.md 8.3)
        let system = |s: &Sym| match s.kind {
            Kind::Coord { record, dim } => Some((
                self.out[record].attrs.iter().find(|(k, _)| k == "vectorSpaceEnumId").map(|(_, v)| v.clone()),
                dim,
            )),
            _ => None,
        };
        let (Some((domain, da)), Some((codomain, db))) = (system(&sa), system(&sb)) else {
            self.error(
                codes::UNDECLARED_SYMBOL,
                format!("`{name}` needs two coordinate systems and a matrix"),
            );
            return;
        };
        if domain != codomain || (da.is_some() && db.is_some() && da != db) {
            let shown = |d: Option<i64>| d.map_or("ℝⁿ".to_string(), |n| format!("ℝ{}", superscript(n)));
            self.error(
                codes::COORDINATE_SPACE,
                format!(
                    "`{name}` changes coordinates between `{a}` in {} and `{b}` in {}: they must be in the same space",
                    shown(da),
                    shown(db)
                ),
            );
        }
        // both n must have a value (A11): one system in ℝ⁵ says nothing of the n of the other in ℝⁿ, though both are
        // in EngNDEuclideanSpace; equal values were checked above, so the two n are one
        let unknown: Vec<&str> = [(a, da), (b, db)].into_iter().filter(|(_, d)| d.is_none()).map(|(s, _)| s).collect();
        if domain.is_some() && !unknown.is_empty() {
            self.error(
                codes::COORDINATE_SPACE,
                format!(
                    "`{name}`: the n of ℝⁿ of `{}` must have a value in the text: without it `{m}` could be a linear map \
                     of ℝⁿ or the homogeneous form of one of ℝⁿ⁻¹, and `{a}` and `{b}` might not be in the same space",
                    unknown.join("` and `")
                ),
            );
            return;
        }
        let n = if da == db { da } else { None };
        // n × n is a linear map, (n + 1) × (n + 1) the homogeneous form of an affine one, linear on the homogeneous
        // coordinates: the size against the space tells which; a size not known is not checked
        let (r, c) = (sm.shape.first().map_or(-1, Dim::size), sm.shape.get(1).map_or(-1, Dim::size));
        if let Some(n) = n
            && r >= 0
            && c >= 0
            && !(r == c && (r == n || r == n + 1))
        {
            self.error(
                codes::COORDINATE_SPACE,
                format!(
                    "`{name}`: `{m}` is {r} × {c}; between systems in ℝ{} it must be {n} × {n} or {} × {}",
                    superscript(n),
                    n + 1,
                    n + 1
                ),
            );
        }
        // the form is written, so that the records alone give n again (D9): rows for a linear map, rows − 1 for the
        // homogeneous form; with n or the size not known nothing is guessed (A5): the same 5 × 5 is homogeneous in
        // ℝ⁴, linear in ℝ⁵ and wrong in ℝ⁶
        if n.is_some() && (r < 0 || c < 0) {
            self.error(
                codes::COORDINATE_SPACE,
                format!("`{name}`: the size of `{m}` must be known in the text to tell a linear map from a homogeneous form"),
            );
            return;
        }
        let homogeneous = n.is_some_and(|n| r == n + 1 && c == n + 1);
        // a change of coordinates can be undone: its linear part is not singular (A7); with its values in the text.
        // Singular and singular at the working precision are told apart (A13); a value is always finite here
        if r == c
            && r >= 1
            && let Some(values) = self.literal_values(&sm.id, r, c)
            && let Some((part, k)) = math_ir::frames::linear_part(&values, r as usize, homogeneous)
        {
            use math_ir::frames::Invertibility;
            let why = match math_ir::frames::invertibility(&part, k) {
                Invertibility::Invertible => None,
                Invertibility::NumericallySingular => Some("singular at the working precision (binary64), its inverse cannot be trusted"),
                Invertibility::NotFinite => Some("not finite"),
                Invertibility::Singular | Invertibility::Shape => Some("singular"),
            };
            if let Some(why) = why {
                self.error(
                    codes::COORDINATE_SPACE,
                    format!(
                        "`{name}`: the linear part of `{m}` is {why}, so it cannot change coordinates (it cannot be undone); \
                         a singular linear map is written as a product, not as `T_{{a→b}}`"
                    ),
                );
            }
        }
        if homogeneous && let Some(row) = self.literal_last_row(&sm.id, r, c) {
            let unit = (0..c).map(|k| if k == c - 1 { 1.0 } else { 0.0 });
            if row.iter().zip(unit).any(|(x, u)| (*x - u).abs() > 0.0) {
                self.error(
                    codes::COORDINATE_SPACE,
                    format!(
                        "`{name}`: `{m}` is the homogeneous form of a map of ℝ{}, its last row must be (0, …, 0, 1), not ({})",
                        superscript(n.unwrap_or_default()),
                        row.iter().map(|x| fmt_num(*x)).collect::<Vec<_>>().join(", ")
                    ),
                );
            }
        }
        self.push(
            "moqui.math.Transformation",
            id,
            vec![
                ("transformationId", id.into()),
                ("symbol", name.into()),
                ("purposeEnumId", "TpCoordTransform".into()),
                ("transformationTypeEnumId", if homogeneous { "TtHomogeneousMap" } else { "TtLinearMap" }.into()),
            ]
            .into_iter()
            .chain(domain.map(|v| ("domainSpaceEnumId", v)))
            .chain(codomain.map(|v| ("codomainSpaceEnumId", v)))
            .collect(),
        );
        self.operand_record(id, 0, "TotSingle", &Opd::Matrix(sm.id.clone()));
        self.push(
            "moqui.math.CoordinateSystemTransformation",
            id,
            vec![
                ("transformationId", id.into()),
                ("sourceCoordinateSystemId", sa.id.clone()),
                ("targetCoordinateSystemId", sb.id.clone()),
                ("matrixId", sm.id.clone()),
            ],
        );
        // in a formula `T_{a→b}` is its matrix (an inverse, a product); applied to a point or a vector it is the map
        self.add_sym(name, sm.clone());
        self.dm().links.push(Link::trans(id, None));
        let mut frame = Frame {
            source: a.into(),
            target: b.into(),
            homogeneous,
            linear: m.into(),
            translation: None,
        };
        if homogeneous && let Some(n) = n {
            // H = [R t; 0 1] split once: T⃗ = H[1:n, 1:n], τ = H[1:n, n+1:n+1] and t = τ as a vector of ℝⁿ
            let systems = &name["T_".len()..];
            let (linear, column, translation) = (
                format!("T\u{20D7}_{systems}"),
                format!("τ_{systems}"),
                format!("t_{systems}"),
            );
            let span = self.span;
            let num = |v: i64| ExprAst::Number { value: v as f64, unit: None, span };
            let block = |rows: (i64, i64), cols: (i64, i64)| ExprAst::Index {
                target: Box::new(ExprAst::Ident { name: m.into(), span }),
                indices: vec![
                    IndexSlice { start: num(rows.0), end: Some(num(rows.1)), whole: false },
                    IndexSlice { start: num(cols.0), end: Some(num(cols.1)), whole: false },
                ],
                span,
            };
            let (linear_block, column_block) = (block((1, n), (1, n)), block((1, n), (n + 1, n + 1)));
            let start = self.out.len();
            self.define_single(&linear, &linear_block, None, "MpOutput");
            self.define_single(&column, &column_block, None, "MpOutput");
            // the two blocks are cut from the map, not from its matrix: whatever uses them runs the map, and so its
            // check of the last row (E046), also on a matrix given by the run
            for r in &mut self.out[start..] {
                if r.entity == "moqui.math.TransformationOperand" {
                    for (k, v) in &mut r.attrs {
                        if k == "operandMatrixId" && *v == sm.id {
                            (*k, *v) = ("operandTransformationId".into(), id.into());
                        }
                    }
                }
            }
            self.dm().computed.insert(translation.clone());
            self.array_decl(&translation, vec![Dim::N(n)], Elem::Real, None, None, None, false);
            let reshaped = ExprAst::Call {
                callee: "reshape".into(),
                subscript: None,
                data_args: vec![CallArg { name: None, value: ExprAst::Ident { name: column, span }, span }],
                role_args: Vec::new(),
                span,
            };
            self.define_single(&translation, &reshaped, None, "MpOutput");
            (frame.linear, frame.translation) = (linear, Some(translation));
        } else {
            // a linear map is its own linear part: `T⃗_{a→b}` names the map, so an application reads the map and not
            // its matrix, and runs its check (E046), also with the outputs of the run narrowed (A7)
            let linear = format!("T\u{20D7}_{}", &name["T_".len()..]);
            let mut alias = sm.clone();
            alias.trans = Some(id.into());
            self.add_sym(&linear, alias);
            frame.linear = linear;
        }
        self.dm().frames.insert(name.into(), frame);
    }

    /// `T_{b→a} ≔ T_{a→b}⁻¹`, `T_{a→c} ≔ T_{b→c} T_{a→b}`: the systems of the right side chain to those of the left,
    /// in one form; the matrix `M_{a→b}` is computed as any other, and the change of coordinates names it (8.3).
    #[allow(clippy::too_many_arguments)]
    fn computed_coord_transform(&mut self, id: &str, name: &str, a: &str, b: &str, expr: &ExprAst, label: Option<&str>, purpose: &str) {
        let chained = self.frame_chain(expr);
        match chained {
            Ok((from, to, _)) if from == a && to == b => {}
            Ok((from, to, _)) => {
                self.error(
                    codes::COORDINATE_SPACE,
                    format!("`{name}` changes `{a}` into `{b}`, and its right side changes `{from}` into `{to}`"),
                );
                return;
            }
            Err(problem) => {
                self.error(codes::COORDINATE_SPACE, format!("`{name}`: {problem}"));
                return;
            }
        }
        let matrix = format!("M_{}", &name["T_".len()..]);
        // `∘` of two changes of coordinates is the product of their matrices
        fn as_products(e: &mut ExprAst) {
            if let ExprAst::Binary { op: op @ BinOp::Compose, .. } = e {
                *op = BinOp::Mul;
            }
            for child in crate::derivative::children(e) {
                as_products(child);
            }
        }
        let mut product = expr.clone();
        as_products(&mut product);
        self.define_single(&matrix, &product, label, purpose);
        self.coord_transform(id, name, a, b, &matrix);
    }

    /// The systems a formula of changes of coordinates goes between, and its form: a change, its inverse, a product
    /// (or `∘`) of changes whose systems chain.
    fn frame_chain(&self, e: &ExprAst) -> Result<(String, String, bool), String> {
        match e {
            ExprAst::Ident { name, .. } => self
                .d()
                .frames
                .get(name)
                .map(|f| (f.source.clone(), f.target.clone(), f.homogeneous))
                .ok_or_else(|| format!("`{name}` is not a change of coordinates")),
            ExprAst::Postfix { op: PostfixOp::Inverse, expr, .. } => {
                self.frame_chain(expr).map(|(from, to, h)| (to, from, h))
            }
            ExprAst::Binary { op: BinOp::Mul | BinOp::Compose, left, right, .. } => {
                let (x, y, h1) = self.frame_chain(right)?;
                let (y2, z, h2) = self.frame_chain(left)?;
                if y != y2 {
                    return Err(format!("the change after the one into `{y}` starts from `{y2}`"));
                }
                if h1 != h2 {
                    return Err("a linear map and a homogeneous form do not compose".to_string());
                }
                Ok((x, z, h1))
            }
            _ => Err("its right side is a change of coordinates, its inverse or a product of them".to_string()),
        }
    }

    /// The components of a matrix written in the text, as (row, column, value), 0-based (D12); `None` when one of
    /// them is not a whole index or a number. Only records the text made are read: nothing is allocated by the size.
    fn literal_components(&self, matrix: &str) -> Option<Vec<(u64, u64, f64)>> {
        self.out
            .iter()
            .filter(|r| r.entity == "moqui.math.MatrixComponent" && r.get("matrixId") == Some(matrix))
            .map(|r| Some((r.get("rowIndex")?.parse().ok()?, r.get("colIndex")?.parse().ok()?, r.get("realValue")?.parse().ok()?)))
            .collect()
    }

    /// Every value of a matrix written in the text, row-major, when all are there and the matrix is small enough for
    /// the compile-time check (A12): the components are counted before anything of `rows × cols` is made, so a matrix
    /// only declared, however large, costs nothing here; past FRAME_CHECK_MAX the check is left to the engines.
    fn literal_values(&self, matrix: &str, rows: i64, cols: i64) -> Option<Vec<f64>> {
        let (rows, cols) = (u64::try_from(rows).ok().filter(|r| *r >= 1)?, u64::try_from(cols).ok().filter(|c| *c >= 1)?);
        if rows.max(cols) > FRAME_CHECK_MAX {
            return None;
        }
        let components = self.literal_components(matrix)?;
        let total = usize::try_from(rows.checked_mul(cols)?).ok()?;
        if components.len() != total {
            return None;
        }
        let mut values = vec![None; total];
        for (i, j, v) in components {
            if i >= rows || j >= cols {
                return None;
            }
            values[usize::try_from(i * cols + j).ok()?] = Some(v);
        }
        values.into_iter().collect()
    }

    /// The last row of a matrix whose values the text gives, all of them numbers; `None` otherwise. Its components
    /// are found first, so a declared size is never allocated (A12).
    fn literal_last_row(&self, matrix: &str, rows: i64, cols: i64) -> Option<Vec<f64>> {
        let (rows, cols) = (u64::try_from(rows).ok().filter(|r| *r >= 1)?, u64::try_from(cols).ok().filter(|c| *c >= 1)?);
        let last: Vec<(u64, f64)> =
            self.literal_components(matrix)?.into_iter().filter(|(i, _, _)| *i == rows - 1).map(|(_, j, v)| (j, v)).collect();
        if u64::try_from(last.len()).ok()? != cols {
            return None;
        }
        let mut row = vec![None; last.len()];
        for (j, v) in last {
            *row.get_mut(usize::try_from(j).ok()?)? = Some(v);
        }
        row.into_iter().collect()
    }

    /// `T_{a→b}(p)`, `T⃗_{a→b}(v)` (and `lin(T_{a→b})(v)`) written with the products and sums they are: `H p`, or
    /// `T⃗ p + t` for the homogeneous form; `T⃗ v` (Language.md 8.3, D9).
    /// `∀`, `∃`, `∃!` over finite sets written with what every engine has (Language.md 8.18): `∀ x ∈ S: P` is
    /// `¬∃ x ∈ S: ¬P` and `∃! x ∈ S: P` is `Σ_{x∈S} 𝟙(P) = 1`, so only `∃` remains, an `any` along the axis of S
    /// (`node`). Inside a body, `x` alone is the member as a number, `ι_S_x` (the vector of the members of S, fixed
    /// numbers of the text); `x ∈ B` and `x ∉ B` are the characteristic function of B on S (`χ`).
    fn apply_quantifiers(&mut self, e: &ExprAst) -> ExprAst {
        let mut out = e.clone();
        self.rewrite_quantifiers(&mut out, &mut Vec::new());
        out
    }

    fn rewrite_quantifiers(&mut self, e: &mut ExprAst, bound: &mut Vec<String>) {
        // `3 ∈ E` of a number written in the text and a set expression or a computed subset: `∃ x ∈ E: x = 3`, which
        // is over the members by value or at the run (Language.md 8.18, B2)
        if let ExprAst::Binary { op: op @ (BinOp::In | BinOp::NotIn), left, right, span } = &*e
            && matches!(left.as_ref(), ExprAst::Number { .. })
            && self.is_set_expr(right)
            && !matches!(right.as_ref(), ExprAst::Ident { name, .. } if matches!(self.d().syms.get(name).map(|s| &s.kind), Some(Kind::Set { .. })))
        {
            let taken = |c: &str| self.d().syms.contains_key(c) || self.d().subsets.contains_key(c) || bound.iter().any(|b| b == c);
            let var = ["ξ", "ζ", "η", "ϑ", "ϰ", "ϖ"].into_iter().find(|c| !taken(c)).unwrap_or("ξ").to_string();
            let at = *span;
            let exists = ExprAst::BigOp {
                op: BigOpKind::Exists,
                var: var.clone(),
                tuple: Vec::new(),
                summed: Vec::new(),
                set: right.clone(),
                body: Box::new(ExprAst::Binary { op: BinOp::Eq, left: Box::new(ExprAst::Ident { name: var, span: at }), right: left.clone(), span: at }),
                span: at,
            };
            *e = if *op == BinOp::In { exists } else { ExprAst::Unary { op: UnOp::Not, expr: Box::new(exists), span: at } };
        }
        // `|S|`, `S ⊆ T`, `S ⊂ T`, `S = T`, `S ≠ T` between sets (Language.md 8.18, B2)
        let relation = match &*e {
            // `|R|` of a relation in 𝔹: the number of its pairs (Language.md 8.18, B3)
            ExprAst::Abs { expr, span } if matches!(expr.as_ref(), ExprAst::Ident { name, .. } if self.d().relations.contains_key(name)) => {
                let ExprAst::Ident { name, .. } = expr.as_ref() else { unreachable!("matched above") };
                let (name, at) = (name.clone(), *span);
                let taken = |c: &str| self.d().syms.contains_key(c) || bound.iter().any(|b| b == c);
                let vars: Vec<String> = ["ξ", "ζ", "η", "ϑ", "ϰ", "ϖ"].into_iter().filter(|c| !taken(c)).map(String::from).collect();
                let arity = self.d().relations[&name].len();
                self.span = at;
                Some(match vars.len() >= arity {
                    true => self
                        .quantify_pairs(BigOpKind::Sum, &vars[..arity], &name, None),
                    false => Err(text!("`|${set}|`: no free letter is left for its pairs", set = name)),
                })
            }
            ExprAst::Abs { expr, .. } if self.is_set_expr(expr) => Some(self.cardinality(&expr.clone())),
            ExprAst::Call { callee, data_args, role_args, .. }
                if (callee == crate::forms::SUBSET_EQ || callee == crate::forms::PROPER_SUBSET) && data_args.len() == 2 && role_args.is_empty() =>
            {
                let (a, b, c) = (callee.clone(), data_args[0].value.clone(), data_args[1].value.clone());
                if self.is_set_expr(&b) && self.is_set_expr(&c) {
                    Some(self.set_relation(&a, &b, &c))
                } else {
                    Some(Err(text!("`${relation}` is a relation between sets: ${s} and ${t} are not both sets of the definition", relation = a, s = print_expr(&b), t = print_expr(&c))))
                }
            }
            ExprAst::Binary { op: op @ (BinOp::Eq | BinOp::Ne), left, right, .. } if self.is_set_expr(left) && self.is_set_expr(right) => {
                let (r, l, rt) = (if *op == BinOp::Eq { "=" } else { "≠" }, (**left).clone(), (**right).clone());
                Some(self.set_relation(r, &l, &rt))
            }
            _ => None,
        };
        if let Some(result) = relation {
            *e = match result {
                Ok(x) => x,
                Err(t) => {
                    self.error(codes::QUANTIFIER, t);
                    ExprAst::Number { value: 0.0, unit: None, span: e.span() }
                }
            };
            for c in crate::derivative::children(e) {
                self.rewrite_quantifiers(c, bound);
            }
            return;
        }
        // `∀ (x, y) ∈ R: P` over a relation in 𝔹: nested over its sets with the membership written in (Language.md 8.18, B3)
        if let ExprAst::BigOp { op, tuple, set, body, span, .. } = &*e
            && !tuple.is_empty()
            && let ExprAst::Ident { name, .. } = set.as_ref()
            && !matches!(self.d().syms.get(name).map(|s| &s.kind), Some(Kind::Tuples { .. }))
        {
            let (op, vars, name, body, span) = (*op, tuple.clone(), name.clone(), (**body).clone(), *span);
            self.span = span;
            *e = match self.quantify_pairs(op, &vars, &name, Some(&body)) {
                Ok(x) => x,
                Err(t) => {
                    self.error(codes::QUANTIFIER, t);
                    ExprAst::Number { value: 0.0, unit: None, span }
                }
            };
            self.rewrite_quantifiers(e, bound);
            return;
        }
        // a quantifier or a sum over a set expression: over its members when the text fixes them, else on the positions
        // of its members computed by the run
        if let ExprAst::BigOp { op, var, tuple, set, body, span, .. } = &mut *e
            && tuple.is_empty()
            && !matches!(set.as_ref(), ExprAst::Ident { name, .. } if matches!(self.d().syms.get(name).map(|s| &s.kind), Some(Kind::Set { .. })))
            && self.is_set_expr(set)
        {
            self.span = *span;
            if let Some(members) = self.fold(set) {
                let name = self.fixed_set(&members);
                **set = ExprAst::Ident { name, span: *span };
            } else {
                let (op, var, set, body, span) = (*op, var.clone(), (**set).clone(), (**body).clone(), *span);
                *e = match self.quantify_computed(op, &var, &set, &body) {
                    Ok(x) => x,
                    // a body with a quantifier or an array of two indices: over the carrier with the membership
                    // written in, when it is defined everywhere (B3)
                    Err(t) => match self.quantify_masked(op, &var, &set, &body) {
                        Some(mut x) => {
                            self.rewrite_quantifiers(&mut x, bound);
                            *e = x;
                            return;
                        }
                        None => {
                            self.error(codes::QUANTIFIER, t);
                            ExprAst::Number { value: 0.0, unit: None, span }
                        }
                    },
                };
                for c in crate::derivative::children(e) {
                    self.rewrite_quantifiers(c, bound);
                }
                return;
            }
        }
        let ExprAst::BigOp { op, var, tuple, set, body, span, .. } = e else {
            for c in crate::derivative::children(e) {
                self.rewrite_quantifiers(c, bound);
            }
            return;
        };
        if !op.is_quantifier() {
            // Σ_{x ∈ S} f(x): a bare member x of a set of numbers is its value, as in a quantifier (B0.2); v_x is left as it is.
            if *op == BigOpKind::Sum && tuple.is_empty() {
                if let ExprAst::Ident { name, .. } = set.as_ref() {
                    if matches!(self.d().syms.get(name).map(|s| &s.kind), Some(Kind::Set { .. })) {
                        let (var, name) = (var.clone(), name.clone());
                        self.bind_member(body, &var, &name);
                    }
                }
            }
            for c in crate::derivative::children(e) {
                self.rewrite_quantifiers(c, bound);
            }
            return;
        }
        let (op, var, span) = (*op, var.clone(), *span);
        self.span = span;
        let written = format!("{} {var} ∈ {}", match op { BigOpKind::Forall => "∀", BigOpKind::ExistsOne => "∃!", _ => "∃" }, print_expr(set));
        let set_name = match set.as_ref() {
            ExprAst::Ident { name, .. } if matches!(self.d().syms.get(name).map(|s| &s.kind), Some(Kind::Set { .. })) => name.clone(),
            other => {
                self.error(
                    codes::QUANTIFIER,
                    text!(
                        "`${quantifier}`: ${set} is not a finite set of the definition; a quantifier is computed over the members of one (Language.md 8.18), over ℝ or ℤ it is a statement for a prover",
                        quantifier = written,
                        set = print_expr(other)
                    ),
                );
                *e = ExprAst::Number { value: 0.0, unit: None, span };
                return;
            }
        };
        if op == BigOpKind::ExistsOne && !tuple.is_empty() {
            self.error(
                codes::QUANTIFIER,
                text!("`∃!` over the tuples of a tuple set is their count: written `Σ_{(i, j) ∈ E} 𝟙(P) = 1` (Language.md 8.10, 8.18)"),
            );
            *e = ExprAst::Number { value: 0.0, unit: None, span };
            return;
        }
        if !tuple.is_empty() || var.chars().count() != 1 || !var.chars().all(char::is_alphabetic) {
            self.error(
                codes::QUANTIFIER,
                text!("`${var}`: the variable of a quantifier is one letter, as in `∀ x ∈ ${set}: P(x)`", var = var, set = set_name),
            );
            *e = ExprAst::Number { value: 0.0, unit: None, span };
            return;
        }
        if bound.contains(&var) || self.d().syms.contains_key(&var) {
            self.error(
                codes::INDEX_BOUND_TWICE,
                text!("`${var}` is bound twice: a quantifier inside another, or over a name of the definition, takes another letter", var = var),
            );
            *e = ExprAst::Number { value: 0.0, unit: None, span };
            return;
        }
        let mut inner = (**body).clone();
        self.bind_member(&mut inner, &var, &set_name);
        bound.push(var.clone());
        self.rewrite_quantifiers(&mut inner, bound);
        bound.pop();
        // a body without x (B2.0.4): `∃ x ∈ S: P` is `|S| > 0 ∧ P`, `∀` is `|S| = 0 ∨ P`, `∃!` is `|S| = 1 ∧ P`, written
        // as P ∧ x ∈ S, which the counts of the arrays give; over ∅ the body is not even read
        if !self.axes_of(&inner).contains(&var)
            && let Some(members) = self.member_values(&set_name)
        {
            let mut test = ExprAst::Binary {
                op: BinOp::In,
                left: Box::new(ExprAst::Ident { name: var.clone(), span }),
                right: Box::new(ExprAst::Ident { name: set_name.clone(), span }),
                span,
            };
            self.bind_member(&mut test, &var, &set_name);
            inner = if members.is_empty() {
                test
            } else {
                ExprAst::Binary { op: BinOp::And, left: Box::new(inner), right: Box::new(test), span }
            };
        }
        let ident = |name: &str| ExprAst::Ident { name: name.to_string(), span };
        let exists = |body: ExprAst| ExprAst::BigOp {
            op: BigOpKind::Exists,
            var: var.clone(),
            tuple: Vec::new(),
            summed: Vec::new(),
            set: Box::new(ident(&set_name)),
            body: Box::new(body),
            span,
        };
        let not = |x: ExprAst| ExprAst::Unary { op: UnOp::Not, expr: Box::new(x), span };
        *e = match op {
            BigOpKind::Forall => not(exists(not(inner))),
            BigOpKind::ExistsOne => ExprAst::Binary {
                op: BinOp::Eq,
                left: Box::new(ExprAst::BigOp {
                    op: BigOpKind::Sum,
                    var: var.clone(),
                    tuple: Vec::new(),
                    summed: Vec::new(),
                    set: Box::new(ident(&set_name)),
                    body: Box::new(ExprAst::Call {
                        callee: "𝟙".into(),
                        subscript: None,
                        data_args: vec![CallArg { name: None, value: inner, span }],
                        role_args: Vec::new(),
                        span,
                    }),
                    span,
                }),
                right: Box::new(ExprAst::Number { value: 1.0, unit: None, span }),
                span,
            },
            _ => exists(inner),
        };
    }

    /// In the body of a quantifier over `set`, `var` alone is the member as a number (`ι_set_var`), and `var ∈ B`,
    /// `var ∉ B` the characteristic function of B on `set` (Language.md 8.18, B0.3): both only where the members are
    /// numbers fixed in the text, matched by value; anything else is M048. A quantifier inside binds its own letter.
    fn bind_member(&mut self, e: &mut ExprAst, var: &str, set: &str) {
        match e {
            ExprAst::Ident { name, span } if name == var => {
                let span = *span;
                match self.member_values(set) {
                    Some(_) => *name = format!("{}_{var}", self.inclusion(set)),
                    None => {
                        self.span = span;
                        self.error(
                            codes::QUANTIFIER,
                            text!(
                                "`${var}` is a member of ${set}, which is a number only when the members of ${set} are numbers fixed in the text; here it indexes the data over ${set} (`v_${var}`)",
                                var = var,
                                set = set
                            ),
                        );
                    }
                }
            }
            ExprAst::Binary { op: op @ (BinOp::In | BinOp::NotIn), left, right, span }
                if matches!(left.as_ref(), ExprAst::Ident { name, .. } if name == var) =>
            {
                let (negated, span, right) = (*op == BinOp::NotIn, *span, (**right).clone());
                let refuse = |me: &mut Self| {
                    me.span = span;
                    me.error(
                        codes::QUANTIFIER,
                        text!(
                            "`${var} ∈ …`: membership of a member of ${set} is computed against a set whose members are numbers fixed in the text, as those of ${set}, or a subset of ${set}; the members of two other sets are never matched by their names (Language.md 8.18)",
                            var = var,
                            set = set
                        ),
                    );
                };
                if !self.is_set_expr(&right) {
                    refuse(self);
                    return;
                }
                // a set the text fixes: its characteristic function by value, a constant of the translation
                if let (Some(of), Some(on)) = (self.fold(&right), self.member_values(set)) {
                    let label = match &right {
                        ExprAst::Ident { name, .. } => name.clone(),
                        _ => self.fixed_set(&of),
                    };
                    let name = format!("χ⟨{label},{set}⟩");
                    if !self.d().syms.contains_key(&name) {
                        let dim = self.set_dim(set).expect("a set");
                        let values = on.iter().map(|x| if of.contains(x) { 1.0 } else { 0.0 }).collect();
                        self.array_decl(&name, vec![dim], Elem::Real, Some(vec![values]), None, None, false);
                    }
                    *e = ExprAst::Binary {
                        op: if negated { BinOp::Eq } else { BinOp::Ne },
                        left: Box::new(ExprAst::Ident { name: format!("{name}_{var}"), span }),
                        right: Box::new(ExprAst::Number { value: 0.0, unit: None, span }),
                        span,
                    };
                    return;
                }
                // a subset computed by the run, or made of one: x ∈ B ∪ C is x ∈ B ∨ x ∈ C, x ∈ {y ∈ D | P(y)} is
                // x ∈ D ∧ P(x)
                let member = |of: ExprAst| ExprAst::Binary {
                    op: BinOp::In,
                    left: Box::new(ExprAst::Ident { name: var.to_string(), span }),
                    right: Box::new(of),
                    span,
                };
                let mut expanded = match &right {
                    ExprAst::Ident { name, .. } if name == set => {
                        // the whole quantified set: a constant true
                        ExprAst::Binary {
                            op: BinOp::Eq,
                            left: Box::new(ExprAst::Number { value: 0.0, unit: None, span }),
                            right: Box::new(ExprAst::Number { value: 0.0, unit: None, span }),
                            span,
                        }
                    }
                    ExprAst::Ident { name, .. } if self.d().subsets.get(name).is_some_and(|k| k == set) => {
                        ExprAst::Ident { name: format!("{name}_{var}"), span }
                    }
                    ExprAst::Binary { op: o @ (BinOp::Union | BinOp::Inter | BinOp::SetDiff), left: l, right: r, .. } => {
                        let (l, r) = (member((**l).clone()), member((**r).clone()));
                        match o {
                            BinOp::Union => ExprAst::Binary { op: BinOp::Or, left: Box::new(l), right: Box::new(r), span },
                            BinOp::Inter => ExprAst::Binary { op: BinOp::And, left: Box::new(l), right: Box::new(r), span },
                            _ => ExprAst::Binary {
                                op: BinOp::And,
                                left: Box::new(l),
                                right: Box::new(ExprAst::Unary { op: UnOp::Not, expr: Box::new(r), span }),
                                span,
                            },
                        }
                    }
                    other => match sets_comprehension(other) {
                        Some((y, domain, condition)) => {
                            let mut c = condition.clone();
                            rename_member(&mut c, y, var);
                            ExprAst::Binary { op: BinOp::And, left: Box::new(member(domain.clone())), right: Box::new(c), span }
                        }
                        None => {
                            refuse(self);
                            return;
                        }
                    },
                };
                self.bind_member(&mut expanded, var, set);
                *e = if negated { ExprAst::Unary { op: UnOp::Not, expr: Box::new(expanded), span } } else { expanded };
            }
            // an inner quantifier of the same letter is told by `rewrite_quantifiers`
            ExprAst::BigOp { var: inner, .. } if inner == var => {}
            _ => {
                for c in crate::derivative::children(e) {
                    self.bind_member(c, var, set);
                }
            }
        }
    }

    /// The members of a set fixed in the text, as numbers, when they all are.
    fn member_values(&self, set: &str) -> Option<Vec<f64>> {
        match self.d().syms.get(set).map(|s| &s.kind) {
            Some(Kind::Set { members, free: false, .. }) => members.iter().map(|m| m.parse::<f64>().ok()).collect(),
            _ => None,
        }
    }

    /// `ι_S`, the members of `set` as numbers (the inclusion of S in ℝ): a vector over S, declared once.
    fn inclusion(&mut self, set: &str) -> String {
        let name = format!("ι⟨{set}⟩");
        if !self.d().syms.contains_key(&name)
            && let (Some(values), Some(dim)) = (self.member_values(set), self.set_dim(set))
        {
            self.array_decl(&name, vec![dim], Elem::Real, Some(vec![values]), None, None, false);
        }
        name
    }

    fn apply_frames(&mut self, e: &ExprAst) -> ExprAst {
        if self.d().frames.is_empty() {
            return e.clone();
        }
        let mut out = e.clone();
        self.rewrite_applications(&mut out);
        out
    }

    fn rewrite_applications(&mut self, e: &mut ExprAst) {
        let span = self.span;
        if let ExprAst::Call { callee, data_args, role_args, .. } = e {
            let (frame, linear_only) = match self.d().frames.get(callee.as_str()) {
                Some(f) => (Some(f.clone()), false),
                None => (
                    self.d()
                        .frames
                        .iter()
                        .find(|(name, _)| crate::parser::linear_part_name(name).as_deref() == Some(callee.as_str()))
                        .map(|(_, f)| f.clone()),
                    true,
                ),
            };
            if let Some(frame) = frame {
                if data_args.len() != 1 || !role_args.is_empty() {
                    self.error(
                        codes::COORDINATE_SPACE,
                        format!("`{callee}` is applied to one point or vector, not to {}", data_args.len() + role_args.len()),
                    );
                    return;
                }
                let mut arg = data_args.remove(0).value;
                self.rewrite_applications(&mut arg);
                let ident = |name: &str| Box::new(ExprAst::Ident { name: name.to_string(), span });
                let product = ExprAst::Binary { op: BinOp::Mul, left: ident(&frame.linear), right: Box::new(arg), span };
                *e = match (&frame.translation, linear_only) {
                    (Some(t), false) => ExprAst::Binary { op: BinOp::Add, left: Box::new(product), right: ident(t), span },
                    _ => product,
                };
                return;
            }
        }
        for child in crate::derivative::children(e) {
            self.rewrite_applications(child);
        }
    }

    /// `diag`, `triu`, `band`, `A[r₁:r₂, c₁:c₂]`, `‖A‖`: extractions with their own record.
    fn extraction(&mut self, id: &str, name: &str, expr: &ExprAst, label: Option<&str>) -> Option<()> {
        let (ttype, src, shape, mtype, extra): (&str, &ExprAst, Vec<Dim>, &str, (&str, Attrs)) = match expr {
            ExprAst::Call {
                callee,
                subscript,
                data_args,
                ..
            } if matches!(callee.as_str(), "diag" | "triu" | "tril" | "band") && data_args.len() == 1 => {
                let src = &data_args[0].value;
                let s = self.shape_of(src);
                let (r, c) = (s.first().map_or(0, Dim::size), s.get(1).map_or(0, Dim::size));
                match callee.as_str() {
                    "diag" => (
                        "TtDiagExtract",
                        src,
                        vec![Dim::N(r.min(c))],
                        "",
                        ("moqui.math.DiagonalExtraction", vec![("axisOffset", "0".into())]),
                    ),
                    "triu" | "tril" => (
                        if callee == "triu" {
                            "TtMatrixUpperTriang"
                        } else {
                            "TtMatrixLowerTriang"
                        },
                        src,
                        s.clone(),
                        "MtTriangular",
                        (
                            "moqui.math.TriangularExtraction",
                            vec![
                                (
                                    "extractionTypeEnumId",
                                    if callee == "triu" { "TetUpper" } else { "TetLower" }.into(),
                                ),
                                ("extractionOffset", "0".into()),
                            ],
                        ),
                    ),
                    _ => {
                        let (lo, up) = band_widths(subscript.as_deref().unwrap_or("0,0"));
                        (
                            "TtMatrixBandExtract",
                            src,
                            s.clone(),
                            "MtDense",
                            (
                                "moqui.math.BandExtraction",
                                vec![("lowerBand", lo.to_string()), ("upperBand", up.to_string())],
                            ),
                        )
                    }
                }
            }
            ExprAst::Index { target, indices, .. }
                if indices.len() == 2
                    && indices.iter().all(|i| i.end.is_some() && !i.whole)
                    && self.shape_of(target).len() <= 2 =>
            {
                let b = |e: &ExprAst| index_base::one_to_zero(const_num(e).unwrap_or(1.0) as i64);
                let (r0, r1) = (b(&indices[0].start), b(indices[0].end.as_ref().expect("end")));
                let (c0, c1) = (b(&indices[1].start), b(indices[1].end.as_ref().expect("end")));
                (
                    "TtBlockMatrixExtr",
                    target.as_ref(),
                    vec![Dim::N(r1 - r0 + 1), Dim::N(c1 - c0 + 1)],
                    "MtDense",
                    (
                        "moqui.math.BlockMatrixExtraction",
                        vec![
                            ("startRowBlock", r0.to_string()),
                            ("endRowBlock", r1.to_string()),
                            ("startColBlock", c0.to_string()),
                            ("endColBlock", c1.to_string()),
                        ],
                    ),
                )
            }
            _ => return None,
        };
        let result = if shape.len() == 1 {
            self.push(
                "moqui.math.Vector",
                id,
                vec![
                    ("vectorId", id.into()),
                    ("symbol", name.into()),
                    ("dimension", shape[0].size().to_string()),
                ],
            );
            ("resultVectorId", ("MmdtVector", "vectorId"), Kind::Vector)
        } else {
            self.matrix_record(
                id,
                Some(name),
                shape[0].size(),
                shape[1].size(),
                mtype,
                Some("MpOutput"),
            );
            ("resultMatrixId", ("MmdtMatrix", "matrixId"), Kind::Matrix)
        };
        let mut a: Attrs = vec![
            ("transformationId", id.into()),
            ("symbol", name.into()),
            ("transformationTypeEnumId", ttype.into()),
        ];
        a.extend(label.map(|l| ("name", l.to_string())));
        a.push((result.0, id.into()));
        self.push("moqui.math.Transformation", id, a);
        let v = self.leaf(src, &format!("{id}_Op_0"), id);
        self.place(id, 0, "TotSingle", &v);
        let mut ea: Attrs = vec![("transformationId", id.into())];
        ea.extend(extra.1);
        self.push(extra.0, id, ea);
        let mut sym = Sym::new(result.2, id.into());
        sym.shape = shape;
        sym.trans = Some(id.into());
        self.add_sym(name, sym);
        self.dm().links.push(Link::trans(id, None));
        self.dm().links.push(Link {
            data_type: Some((result.1).0.into()),
            purpose: Some("MmdpModelOutputs".into()),
            field: (result.1).1,
            id: Some(id.into()),
            uom: None,
            mesh_group: None, space: None,
        });
        Some(())
    }

    /// `U Σ Vᵀ ≔ svd_k(A)`, `L U ≔ lu(A)`, `Q R ≔ qr(A)`, `L ≔ chol(A)`, `L D ≔ ldl(A)`, `Λ V ≔ eigh(A)` (Language.md
    /// 8.4): a transformation, one matrix per result and the `MatrixDecomposition` that links them.
    fn define_decomposition(&mut self, names: &[String], expr: &ExprAst) {
        let ExprAst::Call { callee, data_args, .. } = expr else {
            self.error(codes::SYNTAX_ERROR, "several results need a decomposition call");
            return;
        };
        let (base, rank) = split_subscript_number(callee);
        let Some(&(_, ttype, results, square)) = DECOMPOSITIONS
            .iter()
            .find(|(b, _, r, _)| *b == base && r.len() == names.len())
            .filter(|_| data_args.len() == 1 && (rank.is_none() || base == "svd"))
        else {
            self.error(
                codes::UNKNOWN_OPERATION,
                format!("`{callee}` with {} results is not supported", names.len()),
            );
            return;
        };
        let src = &data_args[0].value;
        // the factors of a complex matrix are complex, but for the real ones (Language.md 8.4, Of a complex matrix)
        let complex = self.is_complex_expr(src);
        let s = self.shape_of(src);
        let (m, n) = (s.first().map_or(0, Dim::size), s.get(1).map_or(0, Dim::size));
        if square && m != n {
            self.error(
                codes::SHAPE_MISMATCH,
                text!(
                    "`${operation}` takes a square matrix: `${operand}` is ${rows} × ${cols}",
                    operation = base.to_string(),
                    operand = print_expr(src),
                    rows = m,
                    cols = n
                ),
            );
            return;
        }
        let k = rank.unwrap_or(m.min(n));
        let ttype = if base == "svd" && rank.is_none() { "TtSvd" } else { ttype };
        let id = format!(
            "{}_{}",
            self.d().id,
            names.iter().map(|n| self.local_id(n)).collect::<Vec<_>>().join("_")
        );
        let mut fields: Vec<(&'static str, String)> = Vec::new();
        let mut ids = Vec::new();
        for (nm, &(field, purpose, mt, rows, cols)) in names.iter().zip(results.iter()) {
            let size = |d: Side| match d {
                Side::M => m,
                Side::N => n,
                Side::K => k,
            };
            let (r, c) = (size(rows), size(cols));
            let oid = self.obj_id(nm);
            self.matrix_record(&oid, Some(nm), r, c, mt, Some(purpose));
            if complex && !math_ir::complex::real_factor(ttype, field) {
                self.complexes.insert(oid.clone());
            }
            let mut sym = Sym::new(Kind::Matrix, oid.clone());
            sym.shape = vec![Dim::N(r), Dim::N(c)];
            self.add_sym(nm, sym);
            fields.push((field, oid.clone()));
            ids.push(oid);
        }
        self.push(
            "moqui.math.Transformation",
            &id,
            vec![
                ("transformationId", id.clone()),
                ("symbol", names.join(" ")),
                ("transformationTypeEnumId", ttype.into()),
            ],
        );
        let v = self.leaf(src, &format!("{id}_Op_0"), &id);
        self.place(&id, 0, "TotSingle", &v);
        let mut a: Attrs = vec![("transformationId", id.clone())];
        for field in ["leftMatrixId", "diagMatrixId", "rightMatrixId"] {
            if let Some((_, oid)) = fields.iter().find(|(f, _)| *f == field) {
                a.push((field, oid.clone()));
            }
        }
        a.extend(rank.map(|r| ("rankApproximation", r.to_string())));
        self.push("moqui.math.MatrixDecomposition", &id, a);
        self.dm().links.push(Link::trans(&id, None));
        for oid in ids {
            self.dm().links.push(Link::output("MmdtMatrix", "matrixId", &oid));
        }
    }

    fn define_tucker(&mut self, core: &str, factors: &[String], expr: &ExprAst) {
        let ExprAst::Call { callee, data_args, .. } = expr else {
            self.error(codes::SYNTAX_ERROR, "a Tucker result needs `tucker(𝒯)`");
            return;
        };
        if callee != "tucker" || data_args.len() != 1 {
            self.error(
                codes::UNKNOWN_OPERATION,
                format!("`{callee}` cannot give a core and factors"),
            );
            return;
        }
        let src = &data_args[0].value;
        let shape = self.shape_of(src);
        let id = format!(
            "{}_{}_{}",
            self.d().id,
            self.local_id(core),
            factors.iter().map(|n| self.local_id(n)).collect::<Vec<_>>().join("_")
        );
        let core_id = self.obj_id(core);
        self.tensor_record(&core_id, Some(core), &shape, Elem::Real, None);
        let mut sym = Sym::new(Kind::Tensor, core_id.clone());
        sym.shape = shape.clone();
        self.add_sym(core, sym);
        let mut fids = Vec::new();
        for (k, f) in factors.iter().enumerate() {
            let n = shape.get(k).map_or(0, Dim::size);
            let fid = self.obj_id(f);
            self.matrix_record(&fid, Some(f), n, n, "MtDense", Some("MpOutput"));
            let mut sym = Sym::new(Kind::Matrix, fid.clone());
            sym.shape = vec![Dim::N(n), Dim::N(n)];
            self.add_sym(f, sym);
            fids.push(fid);
        }
        self.push(
            "moqui.math.Transformation",
            &id,
            vec![
                ("transformationId", id.clone()),
                ("symbol", format!("{core}; {}", factors.join(", "))),
                ("transformationTypeEnumId", "TtTensorDecomp".into()),
            ],
        );
        let v = self.leaf(src, &format!("{id}_Op_0"), &id);
        self.place(&id, 0, "TotSingle", &v);
        let src_id = match &v.opd {
            Opd::Tensor(t) => t.clone(),
            _ => String::new(),
        };
        self.push(
            "moqui.math.TensorDecomposition",
            &id,
            vec![
                ("transformationId", id.clone()),
                ("decompositionMethodEnumId", "TdmTucker".into()),
                ("coreTensorId", core_id.clone()),
                ("sourceTensorId", src_id),
            ],
        );
        for (k, fid) in fids.iter().enumerate() {
            self.push(
                "moqui.math.TensorDecompositionFactor",
                &format!("{id}#{k}"),
                vec![
                    ("transformationId", id.clone()),
                    ("modeIndex", k.to_string()),
                    ("factorMatrixId", fid.clone()),
                ],
            );
        }
        self.dm().links.push(Link::trans(&id, None));
        self.dm().links.push(Link::output("MmdtTensor", "tensorId", &core_id));
        for fid in fids {
            self.dm().links.push(Link::output("MmdtMatrix", "matrixId", &fid));
        }
    }

    // ----------------------------------------------------------------- optimization

    /// Declares the unknowns of the objective before a formula that names them (Language.md 8.5). Where no formula does,
    /// they are declared with the objective.
    fn unknowns_named_before(&mut self, body: &[DefBodyItem], s: &StmtAst) {
        if !self.d().unknowns.is_empty() {
            return;
        }
        if let Some((maximize, unknowns)) = unknowns_of(body, s, &|n| self.d().syms.contains_key(n)) {
            self.declare_unknowns(maximize, unknowns);
            self.dm().early = true;
        }
    }

    fn declare_unknowns(&mut self, maximize: bool, unknowns: &[UnknownAst]) {
        let mut declared = Vec::new();
        for u in unknowns {
            self.span = u.span;
            if matches!(u.domain.kind, DomainKind::Complex) {
                self.refuse_complex(if maximize { "max" } else { "min" });
            }
            for n in &u.names {
                declared.push(n.clone());
                let seq = declared.len();
                let id = self.obj_id(n);
                let elem = elem_of(&u.domain.kind);
                if u.domain.shape.is_empty() {
                    self.push(
                        "moqui.math.Parameter",
                        &id,
                        vec![
                            ("parameterId", id.clone()),
                            ("parameterDefId", "OptimizationVariable".into()),
                            ("parameterAlias", n.clone()),
                            ("sequenceNum", seq.to_string()),
                        ],
                    );
                    self.add_sym(n, Sym::new(Kind::Scalar, id.clone()));
                } else {
                    let shape = self.dims(&u.domain.shape);
                    self.tensor_record(&id, Some(n), &shape, elem, None);
                    let mut sym = Sym::new(Kind::Tensor, id.clone());
                    sym.shape = shape;
                    sym.elem = elem;
                    self.add_sym(n, sym);
                }
                if matches!(u.domain.kind, DomainKind::Int | DomainKind::Nat) {
                    let (lo, hi) = match &u.domain.kind {
                        DomainKind::Nat => (true, false),
                        _ => (false, false),
                    };
                    self.dm().int_bounds.push((n.clone(), lo, hi, u.span));
                }
            }
        }
        self.dm().unknowns = declared;
    }

    fn objective(&mut self, maximize: bool, find: bool, unknowns: &[UnknownAst], expr: &ExprAst) {
        let def = self.d().id.clone();
        let mut names = Vec::new();
        let mut bounds: Vec<(Result<f64, String>, Result<f64, String>)> = Vec::new();
        let mut domains = Vec::new();
        let mut bound_exprs = Vec::new();
        if !std::mem::take(&mut self.dm().early) {
            self.declare_unknowns(maximize, unknowns);
        }
        for u in unknowns {
            self.span = u.span;
            for n in &u.names {
                names.push(n.clone());
                let inf = |s: &str| Err::<f64, String>(s.to_string());
                bounds.push(match &u.domain.kind {
                    DomainKind::RealPos | DomainKind::Nat => (Ok(0.0), inf("+∞")),
                    DomainKind::Bool => (Ok(0.0), Ok(1.0)),
                    DomainKind::Interval(lo, hi) => (
                        const_num(lo).ok_or_else(|| print_expr(lo)),
                        const_num(hi).ok_or_else(|| print_expr(hi)),
                    ),
                    _ => (inf("−∞"), inf("+∞")),
                });
                domains.push(match u.domain.kind {
                    DomainKind::Bool => "VdBinary",
                    DomainKind::Int | DomainKind::Nat => "VdInteger",
                    _ => "VdContinuous",
                });
            }
            // each bound to the first unknown of the group it names, else to the first of the group (Language.md 8.5)
            for b in &u.bounds {
                let mut used = Vec::new();
                idents_of(b, &mut used);
                let owner = u
                    .names
                    .iter()
                    .find(|n| used.contains(n))
                    .or(u.names.first())
                    .cloned()
                    .unwrap_or_default();
                bound_exprs.push((owner, b));
            }
        }
        for (_, b) in &bound_exprs {
            self.note_bounds(b);
        }
        let nv = names.len() as i64;
        let dv = format!("{def}_DecisionVars");
        let syms: Vec<Result<f64, String>> = names.iter().map(|n| Err(n.clone())).collect();
        self.mixed_vector(&dv, "Decision Variables", None, &syms, None);
        let vb = format!("{def}_VarBounds");
        self.matrix_record_named(&vb, "Variable Bounds", 2, nv, "MtRectangular");
        for (j, (lo, hi)) in bounds.iter().enumerate() {
            for (i, v) in [lo, hi].iter().enumerate() {
                let cid = format!("{vb}_{i}_{j}");
                let mut a: Attrs = vec![
                    ("matrixComponentId", cid.clone()),
                    ("matrixId", vb.clone()),
                    ("rowIndex", i.to_string()),
                    ("colIndex", j.to_string()),
                ];
                match v {
                    Ok(x) => {
                        a.push(("componentTypeEnumId", "MctCanonical".into()));
                        a.push(("realValue", fmt_num(*x)));
                    }
                    Err(s) => {
                        a.push(("componentTypeEnumId", "MctSymbolic".into()));
                        a.push(("symbolicValue", s.clone()));
                    }
                }
                self.push("moqui.math.MatrixComponent", &cid, a);
            }
        }
        let mut links = vec![
            Link::purposed("MmdtVector", "MmdpDecisionVars", "vectorId", &dv),
            Link::purposed("MmdtMatrix", "MmdpVarBounds", "matrixId", &vb),
        ];
        let mut seen: Vec<String> = Vec::new();
        for (n, b) in bound_exprs {
            let k = seen.iter().filter(|s| **s == n).count();
            seen.push(n.clone());
            let id = match k {
                0 => format!("{}_bounds", self.obj_id(&n)),
                k => format!("{}_bounds_{}", self.obj_id(&n), k + 1),
            };
            let (_, idx) = self.node(b, &id, None);
            if let Some(i) = idx {
                self.out[i]
                    .attrs
                    .insert(1, ("purposeEnumId".into(), "TpConstraint".into()));
            }
            links.push(Link::purposed(
                "MmdtTransformation",
                "MmdpVarBounds",
                "transformationId",
                &id,
            ));
        }
        if domains.iter().any(|d| *d != "VdContinuous") {
            let vd = format!("{def}_VariableDomain");
            let comps: Vec<Result<f64, String>> = domains.iter().map(|d| Err(d.to_string())).collect();
            self.mixed_vector(&vd, "Variable Domain", None, &comps, None);
            links.push(Link::purposed("MmdtVector", "MmdpVariableDomain", "vectorId", &vd));
        }
        let oid = format!("{def}_objective");
        self.push(
            "moqui.math.Transformation",
            &oid,
            vec![
                ("transformationId", oid.clone()),
                (
                    "transformationTypeEnumId",
                    if find { "TtFind" } else if maximize { "TtMaximize" } else { "TtMinimize" }.into(),
                ),
            ],
        );
        // `find` has no expression: the relations are the problem (Language.md 8.5)
        if !find {
            self.check_indices(expr, None, &text!("in the objective"));
            let v = self.leaf(expr, &format!("{oid}_Op_0"), &oid);
            if self.is_complex(&v) {
                self.refuse_complex(if maximize { "max" } else { "min" });
            }
            self.place(&oid, 0, "TotSingle", &v);
        }
        links.push(Link::purposed(
            "MmdtTransformation",
            "MmdpObjective",
            "transformationId",
            &oid,
        ));
        self.dm().opt_links.extend(links);
    }

    fn matrix_record_named(&mut self, id: &str, name: &str, rows: i64, cols: i64, mtype: &str) {
        self.push(
            "moqui.math.Matrix",
            id,
            vec![
                ("matrixId", id.into()),
                ("name", name.into()),
                ("rows", rows.to_string()),
                ("cols", cols.to_string()),
                ("matrixTypeEnumId", mtype.into()),
            ],
        );
    }

    fn constraint(&mut self, c: &ConstraintAst) {
        let n = {
            let d = self.dm();
            d.constraints += 1;
            d.constraints
        };
        let id = match &c.label {
            Some(l) => self.obj_id(l),
            None => format!("{}_constraint_{n}", self.d().id),
        };
        self.note_bounds(&c.relation);
        let what = match &c.label {
            Some(l) => text!("in the constraint ${constraint}", constraint = l),
            None => text!("in the constraint ${constraint}", constraint = n),
        };
        let before = self.diags.len();
        self.check_indices(&c.relation, c.quantifier.as_ref(), &what);
        let sound = self.diags.len() == before;
        // `∀ i ∈ I` keeps the relation element-wise and adds no record; `∀ (i, j) ∈ E` puts it on the tuples
        let tuples: Vec<String> = c
            .quantifier
            .iter()
            .flat_map(|q| q.binders())
            .filter_map(|q| self.tuple_axis(&q.set, &q.tuple))
            .collect();
        self.frames.borrow_mut().extend(tuples.iter().map(|t| (t.clone(), true)));
        if sound {
            self.check_tuple_relation(&c.relation, &tuples);
        }
        let (_, idx) = self.node(&c.relation, &id, None);
        self.frames.borrow_mut().clear();
        if let Some(i) = idx {
            let rec = &mut self.out[i];
            let mut pos = 1;
            if let Some(l) = &c.label {
                rec.attrs.insert(pos, ("symbol".into(), l.clone()));
                pos += 1;
            }
            rec.attrs.insert(pos, ("purposeEnumId".into(), "TpConstraint".into()));
        }
        let purpose = if matches!(c.relation, ExprAst::Binary { op: BinOp::Eq, .. }) {
            "MmdpEquality"
        } else if matches!(c.relation, ExprAst::Call { .. }) {
            // a global constraint, `cumulative(…)`: neither an equality nor an inequality
            "MmdpConstraint"
        } else {
            "MmdpInequality"
        };
        self.dm()
            .opt_links
            .push(Link::purposed("MmdtTransformation", purpose, "transformationId", &id));
    }

    // ----------------------------------------------------------------- expressions

    /// A symbol as an operand; `a_ij` is the array `a` with axes `i`, `j`.
    fn ident(&mut self, raw: &str) -> Option<Val> {
        let name = self.subst(raw);
        if let Some(s) = self.d().syms.get(&name).cloned() {
            // a role and a text are read only as a whole (Language.md 11.17)
            if s.kind == Kind::Object {
                self.error(
                    codes::OBJECT_INPUT,
                    text!("`${role}` is a role: it is read only through a projection, as `Body(${role})`", role = name),
                );
                return Some(Val::lit(0.0));
            }
            if self.d().texts.contains(&name) {
                self.error(
                    codes::OBJECT_INPUT,
                    text!("`${name}` is a text read from a record: no operation of the language takes text yet", name),
                );
                return Some(Val::lit(0.0));
            }
            return Some(self.sym_val(&s, Vec::new()));
        }
        // index notation: <base>_<indices>
        let (base, _) = self.index_notation(raw)?;
        let s = self.d().syms.get(&base).cloned()?;
        Some(self.sym_val(&s, self.axes_of_name(raw)))
    }

    fn sym_val(&self, s: &Sym, axes: Vec<String>) -> Val {
        let opd = if let Some(t) = &s.trans {
            Opd::Trans(t.clone())
        } else {
            match s.kind {
                Kind::Scalar => Opd::Param(s.id.clone()),
                Kind::Vector => Opd::Vector(s.id.clone()),
                Kind::Matrix => Opd::Matrix(s.id.clone()),
                _ => Opd::Tensor(s.id.clone()),
            }
        };
        Val {
            opd,
            shape: s.shape.clone(),
            axes,
        }
    }

    /// Lowers `e` as the operand with id `id` of transformation `parent`: a leaf is returned as is,
    /// anything else becomes the transformation `id`.
    fn leaf(&mut self, e: &ExprAst, id: &str, parent: &str) -> Val {
        self.node(e, id, Some(parent)).0
    }

    /// Lowers `e` to the transformation `id` (or a leaf operand). Returns the operand and, when a
    /// transformation was created, the index of its record.
    /// An expression: the operands of anything but a relation or a clause are values, where a comparison is a
    /// boolean (Language.md 8.4, booleans).
    fn node(&mut self, e: &ExprAst, id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let logic = is_logic_node(e);
        if !logic {
            self.value_ctx += 1;
        }
        let r = self.node_inner(e, id, parent);
        if !logic {
            self.value_ctx -= 1;
        }
        r
    }

    fn node_inner(&mut self, e: &ExprAst, id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        // `A − λI`: the identity of the shape of the square matrix (Language.md 2.5)
        if let ExprAst::Binary { op: op @ (BinOp::Add | BinOp::Sub), left, right, span } = e {
            let rewritten = match (self.is_square(left), self.is_square(right)) {
                (true, _) if let Some(r) = self.with_identity(right, left) => Some(((**left).clone(), r)),
                (_, true) if let Some(l) = self.with_identity(left, right) => Some((l, (**right).clone())),
                _ => None,
            };
            if let Some((left, right)) = rewritten {
                let e = ExprAst::Binary { op: *op, left: Box::new(left), right: Box::new(right), span: *span };
                return self.node(&e, id, parent);
            }
        }
        if let Some(product) = self.as_product(e) {
            return self.node(&product, id, parent);
        }
        if let Some(application) = self.application(e) {
            return self.apply(application, id, parent);
        }
        if is_complex_number(e) {
            return (self.complex_literal(id, const_complex(e).expect("a number")), None);
        }
        match e {
            ExprAst::Number { value, unit, span } => {
                if let Some(u) = unit {
                    self.unit_is_symbol(*value, u, *span);
                }
                (Val::lit(*value), None)
            }
            ExprAst::Unary {
                op: UnOp::Neg, expr, ..
            } if const_num(expr).is_some() => (Val::lit(-const_num(expr).unwrap_or(0.0)), None),
            ExprAst::Ident { name, .. } => {
                if let Some(v) = self.ident(name) {
                    return (v, None);
                }
                if let Some(base) = name.strip_suffix('ᵀ') {
                    let inner = ExprAst::Ident {
                        name: base.to_string(),
                        span: e.span(),
                    };
                    return self.op(id, parent, "TtMatrixTranspose", vec![("TotSingle", Arg::Expr(&inner))]);
                }
                match self.element_of_set(name) {
                    Some(Err((code, msg))) => {
                        self.diags.push(Diagnostic::new(code, self.file, e.span(), msg));
                        return (Val::lit(0.0), None);
                    }
                    // the element of `x` at a member: the vector and the member as an enumerated operand
                    Some(Ok((base, member, free))) => {
                        if free
                            && !self
                                .out
                                .iter()
                                .any(|r| r.entity == "moqui.basic.Enumeration" && r.id == member)
                        {
                            let (type_id, code) = {
                                let k = name.rfind('_').unwrap_or(0);
                                let set = match self.d().syms.get(&base).map(|s| s.shape.as_slice()) {
                                    Some([Dim::S { type_id, .. }]) => type_id.clone(),
                                    _ => String::new(),
                                };
                                (set, name[k + 1..].trim_matches(|c| c == '{' || c == '}').to_string())
                            };
                            // the set's type is the universe of the members ever used: the definition names this one
                            self.push(
                                "moqui.basic.Enumeration",
                                &member,
                                vec![
                                    ("enumId", member.clone()),
                                    ("enumTypeId", type_id),
                                    ("enumCode", code.clone()),
                                    ("description", code),
                                ],
                            );
                        }
                        let vector = ExprAst::Ident {
                            name: base,
                            span: e.span(),
                        };
                        let index = Val {
                            opd: Opd::Enum(member),
                            shape: Vec::new(),
                            axes: Vec::new(),
                        };
                        return self.op(
                            id,
                            parent,
                            "TtTensorElement",
                            vec![("TotSingle", Arg::Expr(&vector)), ("TotIndex", Arg::Fixed(index))],
                        );
                    }
                    None => {}
                }
                // the constant π, when the definition does not declare the name (Language.md 4)
                if is_pi_constant(name) {
                    return (Val::lit(std::f64::consts::PI), None);
                }
                if name == "I" || name.starts_with("I_") {
                    self.span = e.span();
                    self.error(
                        codes::UNDECLARED_SYMBOL,
                        text!(
                            "`${name}` is the identity where it is added to a square matrix or subtracted from it; elsewhere declare it",
                            name = name.clone()
                        ),
                    );
                    return (Val::lit(0.0), None);
                }
                self.error(codes::UNDECLARED_SYMBOL, format!("undeclared symbol `{name}`"));
                (Val::lit(0.0), None)
            }
            ExprAst::Binary { op, left, right, .. } => self.binary(*op, left, right, e, id, parent),
            ExprAst::Unary { op, expr, .. } => {
                let t = match op {
                    UnOp::Neg => "TtTensorNeg",
                    UnOp::Not if self.value_ctx > 0 => "TtTensorLogicalNot",
                    UnOp::Not => "TtNot",
                    UnOp::Nabla => "TtGradient",
                    UnOp::Laplacian => "TtLaplacian",
                };
                self.op(id, parent, t, vec![("TotSingle", Arg::Expr(expr))])
            }
            ExprAst::Postfix { op: op @ (PostfixOp::Closure | PostfixOp::ReflexiveClosure), expr, .. } => {
                if !(self.is_bool_relation(expr) && self.is_square(expr)) {
                    self.error(
                        codes::BOOLEAN_TYPE,
                        text!(
                            "`${closure}` is the closure of a square relation in 𝔹 (`let R ∈ 𝔹^{V×V}`); `${operand}` is not one, and the pseudoinverse of a matrix is `${pinv}`",
                            closure = print_expr(e),
                            operand = print_expr(expr),
                            pinv = format!("{}†", print_at(expr, 8))
                        ),
                    );
                    return (Val::lit(0.0), None);
                }
                let t = match op {
                    PostfixOp::Closure => "TtRelationClosure",
                    _ => "TtRelationReflexiveClosure",
                };
                self.op(id, parent, t, vec![("TotSingle", Arg::Expr(expr))])
            }
            ExprAst::Postfix { op: PostfixOp::Inverse, expr, .. } if self.is_bool_relation(expr) => {
                self.error(
                    codes::BOOLEAN_TYPE,
                    text!(
                        "`${inverse}`: a relation in 𝔹 has no inverse; its converse is `${converse}`",
                        inverse = print_expr(e),
                        converse = format!("{}ᵀ", print_at(expr, 8))
                    ),
                );
                (Val::lit(0.0), None)
            }
            ExprAst::Postfix { op, expr, .. } => {
                let t = match op {
                    PostfixOp::Closure | PostfixOp::ReflexiveClosure => unreachable!("lowered above"),
                    PostfixOp::Transpose => "TtMatrixTranspose",
                    PostfixOp::Adjoint => "TtMatrixAdjoint",
                    PostfixOp::Inverse => "TtMatrixInverse",
                    PostfixOp::PseudoInv => "TtMatrixPseudoInverse",
                    PostfixOp::Factorial => "TtFactorial",
                };
                self.op(id, parent, t, vec![("TotSingle", Arg::Expr(expr))])
            }
            ExprAst::Sqrt { expr, .. } => self.op(id, parent, "TtTensorSqrt", vec![("TotSingle", Arg::Expr(expr))]),
            // `|A|` of a square matrix is its determinant, as in a book (Language.md 2.5)
            ExprAst::Abs { expr, .. } if self.is_square(expr) => {
                self.op(id, parent, "TtMatrixDeterminant", vec![("TotSingle", Arg::Expr(expr))])
            }
            ExprAst::Abs { expr, .. } => self.op(id, parent, "TtTensorAbs", vec![("TotSingle", Arg::Expr(expr))]),
            ExprAst::Norm { expr, kind, .. } => {
                let mut args = vec![("TotSingle", Arg::Expr(expr.as_ref()))];
                if let Some(k) = kind {
                    match self.norm_order(k, self.shape_of(expr).len()) {
                        Some(en) => args.push((
                            "TotEnumValue",
                            Arg::Fixed(Val {
                                opd: Opd::Enum(en),
                                shape: Vec::new(),
                                axes: Vec::new(),
                            }),
                        )),
                        None => self.error(codes::UNKNOWN_OPERATION, format!("no norm `{k}` in NormOrder")),
                    }
                }
                self.op(id, parent, "TtNorm", args)
            }
            ExprAst::SetLit { items, .. } | ExprAst::Tuple { items, .. } if items.len() == 1 => {
                self.node(&items[0], id, parent)
            }
            // `(a, b, …)`: the vector of the items' elements, in order (Language.md 8.4)
            ExprAst::Tuple { items, .. } => {
                if let Some(m) = items.iter().find(|i| self.shape_of(i).len() > 1) {
                    self.error(
                        codes::SHAPE_MISMATCH,
                        format!(
                            "`{}` in a tuple: the items of a vector are scalars or vectors",
                            print_expr(m)
                        ),
                    );
                }
                let args = items.iter().map(|i| ("TotSingle", Arg::Expr(i))).collect();
                self.op(id, parent, "TtTensorConcat", args)
            }
            ExprAst::Call { .. } => self.call(e, id, parent),
            ExprAst::Index { target, indices, .. } if is_tensor_slice(indices, self.shape_of(target).len()) => {
                self.slice(target, indices, id, parent)
            }
            ExprAst::Index { target, indices, .. } if self.index_of_unknowns(indices) => self.op(
                id,
                parent,
                "TtTensorElement",
                vec![
                    ("TotSingle", Arg::Expr(target.as_ref())),
                    ("TotIndex", Arg::Expr(&indices[0].start)),
                ],
            ),
            // `x[k]`, `A[i, j]` at scalars of data: the element at that position, 1-based (Language.md 8.4)
            ExprAst::Index { target, indices, .. } if self.scalar_index(target, indices) => self.op(
                id,
                parent,
                "TtTensorElement",
                std::iter::once(("TotSingle", Arg::Expr(target.as_ref())))
                    .chain(indices.iter().map(|i| ("TotIndex", Arg::Expr(&i.start))))
                    .collect(),
            ),
            ExprAst::Index { target, indices, .. } if indices.len() == 1 && indices[0].end.is_none() => self.op(
                id,
                parent,
                "TtEmbedding",
                vec![
                    ("TotKernel", Arg::Expr(target.as_ref())),
                    ("TotSingle", Arg::Expr(&indices[0].start)),
                ],
            ),
            // `∃ x ∈ S: P`, what remains of the quantifiers after `apply_quantifiers` (Language.md 8.18)
            ExprAst::BigOp { op: BigOpKind::Exists, var, body, .. } => self.exists(var, body, id, parent),
            ExprAst::BigOp {
                op: BigOpKind::Sum,
                var,
                tuple,
                summed,
                set,
                body,
                ..
            } => {
                let over_tuples = matches!(set.as_ref(), ExprAst::Ident { name, .. }
                    if self.d().syms.get(name).is_some_and(|s| matches!(s.kind, Kind::Tuples { .. })));
                if tuple.is_empty() && !over_tuples {
                    return self.sum(var, body, id, parent);
                }
                let Some(axis) = self.tuple_axis(set, tuple) else {
                    // M032, told here where no index check comes first: the right side of a `≔`
                    let from = self.diags.len();
                    self.bind(&mut Bindings::default(), var, tuple, summed, set, e.span());
                    let told = self.diags[..from].iter().any(|d| self.diags[from..].contains(d));
                    if told {
                        self.diags.truncate(from);
                    }
                    return (Val::lit(0.0), None);
                };
                self.frames.borrow_mut().push((axis.clone(), false));
                let r = self.tuple_sum(&axis, summed, body, id, parent);
                self.frames.borrow_mut().pop();
                r
            }
            _ => {
                self.error(
                    codes::UNKNOWN_OPERATION,
                    format!("the expression `{}` has no translation", print_expr(e)),
                );
                (Val::lit(0.0), None)
            }
        }
    }

    fn norm_order(&self, kind: &str, rank: usize) -> Option<String> {
        // `‖x‖₁` is of a vector or of a matrix, two norms
        let of = if rank == 2 { "NoMat" } else { "NoVec" };
        match kind {
            "1" | "2" => return Some(format!("{of}{kind}")),
            "∞" | "inf" => return Some(format!("{of}Inf")),
            _ => {}
        }
        let all = self.vocab.enums_of_type("NormOrder");
        all.iter()
            .find(|e| e.enum_code.as_deref() == Some(kind))
            .or_else(|| {
                all.iter().find(|e| {
                    e.description
                        .as_deref()
                        .is_some_and(|d| d.ends_with(&format!("‖A‖_{kind}")))
                })
            })
            .map(|e| e.enum_id.clone())
    }

    fn binary(
        &mut self,
        op: BinOp,
        left: &ExprAst,
        right: &ExprAst,
        whole: &ExprAst,
        id: &str,
        parent: Option<&str>,
    ) -> (Val, Option<usize>) {
        let rel = |t: &'static str| Some(t);
        let relation = match op {
            BinOp::Eq => rel("TtEquality"),
            BinOp::Le => rel("TtLessEqual"),
            BinOp::Ge => rel("TtGreaterEqual"),
            BinOp::Lt => rel("TtLessThan"),
            BinOp::Gt => rel("TtGreaterThan"),
            BinOp::Ne => rel("TtNotEqual"),
            _ => None,
        };
        // A ⪰ B, and A ⪯ B as B ⪰ A (Language.md 8.4)
        let psd = |x: &ExprAst| matches!(x, ExprAst::Binary { op: BinOp::PsdGe | BinOp::PsdLe, .. });
        let chained = |x: &ExprAst| matches!(x, ExprAst::Binary { op, .. } if is_relation(*op));
        if relation.is_some() && psd(left)
            || matches!(op, BinOp::PsdGe | BinOp::PsdLe) && (chained(left) || chained(right))
        {
            self.error(codes::SYNTAX_ERROR, text!("`⪰` and `⪯` take no chain"));
            return (Val::lit(0.0), None);
        }
        // a ∈ T: a row of a table; a ∉ T: ¬ of it (Language.md 8.5)
        if op == BinOp::In {
            return self.op(
                id,
                parent,
                "TtMembership",
                vec![("TotLeft", Arg::Expr(left)), ("TotRight", Arg::Expr(right))],
            );
        }
        if op == BinOp::NotIn {
            let member = ExprAst::Binary {
                op: BinOp::In,
                left: Box::new(left.clone()),
                right: Box::new(right.clone()),
                span: whole.span(),
            };
            return self.op(id, parent, "TtNot", vec![("TotSingle", Arg::Expr(&member))]);
        }
        if let BinOp::PsdGe | BinOp::PsdLe = op {
            let (big, small) = if op == BinOp::PsdGe { (left, right) } else { (right, left) };
            return self.op(
                id,
                parent,
                "TtPsdGreaterEqual",
                vec![("TotLeft", Arg::Expr(big)), ("TotRight", Arg::Expr(small))],
            );
        }
        // inside a value a comparison is a boolean, element by element (Language.md 8.4, booleans)
        let relation = match relation {
            Some(_) if self.value_ctx > 0 => {
                let t = match op {
                    BinOp::Eq => "TtTensorEq",
                    BinOp::Le => "TtTensorLe",
                    BinOp::Ge => "TtTensorGe",
                    BinOp::Lt => "TtTensorLt",
                    BinOp::Gt => "TtTensorGt",
                    _ => "TtTensorNe",
                };
                if let ExprAst::Binary {
                    op: lop, right: mid, ..
                } = left
                    && is_relation(*lop)
                {
                    let second = ExprAst::Binary {
                        op,
                        left: mid.clone(),
                        right: Box::new(right.clone()),
                        span: whole.span(),
                    };
                    return self.op(
                        id,
                        parent,
                        "TtTensorLogicalAnd",
                        vec![("TotLeft", Arg::Expr(left)), ("TotRight", Arg::Expr(&second))],
                    );
                }
                let args = self.in_step(&[("TotLeft", left), ("TotRight", right)], true, false);
                return self.op(id, parent, t, args);
            }
            r => r,
        };
        if let Some(t) = relation {
            // a chain `a ≤ x ≤ b` is the conjunction of its two relations
            if let ExprAst::Binary {
                op: lop, right: mid, ..
            } = left
                && is_relation(*lop)
            {
                let second = ExprAst::Binary {
                    op,
                    left: mid.clone(),
                    right: Box::new(right.clone()),
                    span: whole.span(),
                };
                return self.op(
                    id,
                    parent,
                    "TtAnd",
                    vec![("TotLeft", Arg::Expr(left)), ("TotRight", Arg::Expr(&second))],
                );
            }
            // the sides of a relation are values
            self.value_ctx += 1;
            let args = self.in_step(&[("TotLeft", left), ("TotRight", right)], true, true);
            let r = self.op(id, parent, t, args);
            self.value_ctx -= 1;
            return r;
        }
        match op {
            BinOp::Add => {
                let mut terms = Vec::new();
                flatten_add(whole, &mut terms);
                let terms = self.affine_terms(&terms);
                self.add_terms(&terms, id, parent)
            }
            BinOp::Sub => {
                let args = self.pair(left, right);
                self.op(id, parent, "TtTensorSub", args)
            }
            BinOp::Mul | BinOp::Hadamard => {
                let t = if op == BinOp::Hadamard {
                    "TtTensorMul"
                } else {
                    self.mul_type(left, right)
                };
                let args = self.pair(left, right);
                let r = self.op(id, parent, t, args);
                if op == BinOp::Mul
                    && (self.is_bool_expr(left) || self.is_bool_expr(right))
                    && self.diags.last().is_some_and(|d| d.code == codes::BOOLEAN_TYPE && d.notes.is_empty())
                {
                    self.note(text!(
                        "read as the product of the elements of `${left}` and `${right}`",
                        left = print_expr(left),
                        right = print_expr(right)
                    ));
                }
                r
            }
            BinOp::Solve => {
                let args = vec![("TotLeft", Arg::Expr(left)), ("TotRight", Arg::Expr(right))];
                match self.shape_of(left).as_slice() {
                    [Dim::T { label, .. }] => self.sparse_solve(&label.clone(), args, id, parent),
                    _ => self.op(id, parent, "TtTensorSolve", args),
                }
            }
            BinOp::Div => {
                let args = self.pair(left, right);
                self.op(id, parent, "TtTensorDiv", args)
            }
            // in index notation `a_j · x_j` is the product of two elements
            BinOp::Dot if !self.axes_of(whole).is_empty() => {
                let args = self.pair(left, right);
                self.op(id, parent, "TtTensorMul", args)
            }
            // `R · S` of two relations in 𝔹 is their composition (Language.md 8.19)
            BinOp::Dot if self.mul_type(left, right) == "TtRelationProduct" => {
                let args = self.pair(left, right);
                self.op(id, parent, "TtRelationProduct", args)
            }
            BinOp::Dot => self.op(
                id,
                parent,
                if self.shape_of(left).is_empty() || self.shape_of(right).is_empty() {
                    "TtTensorMul"
                } else {
                    "TtVectorDot"
                },
                vec![("TotLeft", Arg::Expr(left)), ("TotRight", Arg::Expr(right))],
            ),
            BinOp::Cross => self.op(
                id,
                parent,
                "TtVectorCross",
                vec![("TotLeft", Arg::Expr(left)), ("TotRight", Arg::Expr(right))],
            ),
            BinOp::Outer => self.op(
                id,
                parent,
                "TtTensorOuter",
                vec![("TotLeft", Arg::Expr(left)), ("TotRight", Arg::Expr(right))],
            ),
            BinOp::Conv => self.op(
                id,
                parent,
                "TtFilter2D",
                vec![("TotKernel", Arg::Expr(left)), ("TotSingle", Arg::Expr(right))],
            ),
            BinOp::And if self.value_ctx > 0 => {
                let args = self.pair(left, right);
                self.op(id, parent, "TtTensorLogicalAnd", args)
            }
            BinOp::And => self.op(
                id,
                parent,
                "TtAnd",
                vec![("TotLeft", Arg::Expr(left)), ("TotRight", Arg::Expr(right))],
            ),
            BinOp::Or if self.value_ctx > 0 => {
                let args = self.pair(left, right);
                self.op(id, parent, "TtTensorLogicalOr", args)
            }
            BinOp::Or => self.op(
                id,
                parent,
                "TtOr",
                vec![("TotLeft", Arg::Expr(left)), ("TotRight", Arg::Expr(right))],
            ),
            BinOp::Pow => {
                if matches!(left, ExprAst::Ident { name, .. } if name == "e" && !self.d().syms.contains_key("e")) {
                    // e^A of a square matrix is the exponential of the matrix, as on paper; `exp(A)` that of its elements
                    // (Language.md 2.5): by the declared axes, never by how many members two sets have
                    let ttype = match self.shape_of(right).as_slice() {
                        [rows, columns] if rows.same_axis(columns) && self.axes_of(right).is_empty() => "TtMatrixExp",
                        _ => "TtTensorExp",
                    };
                    return self.op(id, parent, ttype, vec![("TotSingle", Arg::Expr(right))]);
                }
                // `x^{0.5}`: the exponent in braces is the number it holds, as `x²` (Language.md 8.4)
                let exponent = match right {
                    ExprAst::SetLit { items, .. } if items.len() == 1 => &items[0],
                    _ => right,
                };
                // `A²` of a square matrix is `A A`, as in a book (Language.md 2.5)
                if self.is_square(left) {
                    let power = const_num(exponent).filter(|p| p.fract() == 0.0 && p.abs() <= 16.0);
                    let Some(power) = power else {
                        self.error(
                            codes::SHAPE_MISMATCH,
                            text!(
                                "`${power}`: the power of a square matrix has a known whole exponent from −16 to 16; `${elements}` is the power of each element",
                                power = print_expr(whole),
                                elements = format!("{} ⊙ …", print_expr(left))
                            ),
                        );
                        return (Val::lit(0.0), None);
                    };
                    let span = whole.span();
                    if power == 0.0 {
                        return self.op(id, parent, "TtMatrixIdentity", vec![("TotSingle", Arg::Expr(left))]);
                    }
                    let factor = match power < 0.0 {
                        true => ExprAst::Postfix { op: PostfixOp::Inverse, expr: Box::new(left.clone()), span },
                        false => left.clone(),
                    };
                    let product = (1..power.abs() as usize).fold(factor.clone(), |acc, _| ExprAst::Binary {
                        op: BinOp::Mul,
                        left: Box::new(acc),
                        right: Box::new(factor.clone()),
                        span,
                    });
                    return self.node(&product, id, parent);
                }
                match const_num(exponent) {
                    Some(p) => self.op(
                        id,
                        parent,
                        "TtTensorPow",
                        vec![
                            ("TotSingle", Arg::Expr(left)),
                            ("TotParameter", Arg::Param("PowExponent".into(), p)),
                        ],
                    ),
                    None => {
                        let args = self.pair(left, right);
                        self.op(id, parent, "TtTensorPow", args)
                    }
                }
            }
            _ => {
                self.error(
                    codes::UNKNOWN_OPERATION,
                    format!("the operator in `{}` has no translation", print_expr(whole)),
                );
                (Val::lit(0.0), None)
            }
        }
    }

    /// The axes of a sum of terms, in index notation.
    fn axes_of_terms(&self, terms: &[Term<'_>]) -> Vec<String> {
        terms.iter().fold(Vec::new(), |acc, t| match t {
            Term::Expr(e) => self.merged(&acc, &self.axes_of(e)),
            Term::Affine(..) => acc,
        })
    }

    /// The axes of an element-wise operation on operands with these axes: [`merged_axes`], where two indices of one
    /// tuple bound around it are its tuple axis, so that a product of data over the sets is computed for the tuples
    /// only (Language.md 8.10).
    fn merged(&self, left: &[String], right: &[String]) -> Vec<String> {
        if left.is_empty() || right.is_empty() {
            return [left, right].concat();
        }
        self.absorbed(merged_axes(&self.absorbed(left.to_vec()), &self.absorbed(right.to_vec())))
    }

    fn absorbed(&self, axes: Vec<String>) -> Vec<String> {
        self.frames.borrow().iter().rev().fold(axes, |axes, (t, _)| {
            let covered = axes.iter().filter(|a| covers(t, a)).count();
            if covered > 1 { on_tuples(axes, t) } else { axes }
        })
    }

    /// The axes of a relation: under `∀ (i, j) ∈ E` those of `E` in the place of `i` and of `j` (Language.md 8.10).
    fn relation_axes(&self, left: &[String], right: &[String]) -> Vec<String> {
        let axes = self.merged(left, right);
        self.frames
            .borrow()
            .iter()
            .filter(|(_, forall)| *forall)
            .fold(axes, |axes, (t, _)| on_tuples(axes, t))
    }

    /// The operands of an element-wise operation or of a relation, aligned by the names of their indices
    /// (Language.md 8.4).
    fn pair<'e>(&self, left: &'e ExprAst, right: &'e ExprAst) -> Vec<(&'static str, Arg<'e>)> {
        self.in_step(&[("TotLeft", left), ("TotRight", right)], false, false)
    }

    /// `relation`: the sides of a relation, not of a comparison that is a value (`comparison` alone).
    fn in_step<'e>(
        &self,
        operands: &[(&'static str, &'e ExprAst)],
        comparison: bool,
        relation: bool,
    ) -> Vec<(&'static str, Arg<'e>)> {
        let axes: Vec<Vec<String>> = operands.iter().map(|(_, e)| self.axes_of(e)).collect();
        let mut target = axes.iter().fold(Vec::new(), |acc, a| self.merged(&acc, a));
        if comparison {
            target = self.relation_axes(&target, &[]);
        }
        // the sides of a relation have one rank, unless they are on the same axes or one has none
        let full = relation && axes.iter().any(|a| !a.is_empty() && *a != target);
        operands
            .iter()
            .zip(&axes)
            .map(|((role, e), own)| {
                let steps = alignment(own, &target, full);
                (*role, if steps.is_empty() { Arg::Expr(e) } else { Arg::Aligned(e, steps) })
            })
            .collect()
    }

    /// What `base` gives for the operand `id` of `parent`, put on other axes by `steps`.
    fn aligned(
        &mut self,
        steps: &[AlignStep],
        id: &str,
        parent: &str,
        base: &mut dyn FnMut(&mut Self, &str, &str) -> Val,
    ) -> Val {
        let Some((last, inner)) = steps.split_last() else {
            return base(self, id, parent);
        };
        let mark = self.out.len();
        let v = self.aligned(inner, &format!("{id}_Op_0"), id, base);
        let mut vals = vec![("TotSingle", v.clone())];
        let (ttype, def, values, shape) = match last {
            AlignStep::Select(set, components) => {
                let tuples = self.tuples_operand(set);
                let mut shape = tuples.shape.clone();
                shape.extend(v.shape.iter().skip(components.len()).cloned());
                vals.push(("TotIndex", tuples));
                ("TtTupleSelect", "TupleAxis", components.clone(), shape)
            }
            AlignStep::Permute(order) => (
                "TtTensorPermute",
                "PermuteAxis",
                order.clone(),
                order.iter().filter_map(|k| v.shape.get(*k).cloned()).collect::<Vec<Dim>>(),
            ),
            AlignStep::Unsqueeze(at) => {
                let mut shape = v.shape.clone();
                shape.insert((*at).min(shape.len()), Dim::N(1));
                ("TtTensorUnsqueeze", "UnsqueezeDim", vec![*at], shape)
            }
        };
        for value in values {
            let oid = format!("{id}_Op_{}", vals.len());
            vals.push(("TotParameter", self.parameter(&oid, def, value as f64)));
        }
        self.finish_op(mark, id, Some(parent), ttype, vals, shape).0
    }

    /// The `Parameter` of an operation, as its operand.
    fn parameter(&mut self, id: &str, def: &str, value: f64) -> Val {
        self.push(
            "moqui.math.Parameter",
            id,
            vec![
                ("parameterId", id.to_string()),
                ("parameterDefId", def.to_string()),
                match value {
                    f64::INFINITY => ("symbolicValue", "+∞".to_string()),
                    f64::NEG_INFINITY => ("symbolicValue", "−∞".to_string()),
                    _ => ("numericValue", fmt_num(value)),
                },
            ],
        );
        Val {
            opd: Opd::Param(id.to_string()),
            shape: Vec::new(),
            axes: vec!["#param".into()],
        }
    }

    /// The `Parameter` of an operation given by a scalar of the definition (Language.md 8.4): it names the scalar,
    /// whose value the run takes.
    fn symbol_parameter(&mut self, id: &str, def: &str, name: &str) -> Val {
        self.push(
            "moqui.math.Parameter",
            id,
            vec![
                ("parameterId", id.to_string()),
                ("parameterDefId", def.to_string()),
                ("symbolicValue", name.to_string()),
            ],
        );
        Val {
            opd: Opd::Param(id.to_string()),
            shape: Vec::new(),
            axes: vec!["#param".into()],
        }
    }

    /// The name of the scalar a setting reads when it is a scalar of the definition declared without value and not
    /// computed (`let e ∈ ℝ`, then `eps = e`; Language.md 8.4).
    fn unvalued_scalar(&self, e: &ExprAst) -> Option<String> {
        let ExprAst::Ident { name, .. } = e else {
            return None;
        };
        self.d()
            .syms
            .get(name)
            .filter(|s| matches!(s.kind, Kind::Scalar) && s.value.is_none() && !s.valued && s.trans.is_none() && s.def_id.is_some())
            .map(|_| name.clone())
    }

    /// Refuses each setting given by a scalar without value that `read` says a shape was computed from
    /// (Language.md 8.4): a shape is decided at the translation, never from a default in its place.
    fn shape_settings(&mut self, args: &[(&str, Arg<'_>)], callee: &str) {
        let read = self.shape_read.take();
        let mut said = Vec::new();
        for (_, a) in args {
            if let Arg::Symbol(def, code, name) = a
                && read.contains(def)
                && !said.contains(def)
            {
                said.push(def.clone());
                self.error(
                    codes::UNKNOWN_ROLE,
                    text!(
                        "`${parameter} = ${name}` decides the shape of the result of `${operation}`: it needs a number known in the definition",
                        parameter = code,
                        name = name,
                        operation = callee
                    ),
                );
            }
        }
    }

    /// Juxtaposition: element-wise for index notation and scalars, matrix product otherwise.
    fn mul_type(&self, left: &ExprAst, right: &ExprAst) -> &'static str {
        let (la, ra) = (self.axes_of(left), self.axes_of(right));
        if !la.is_empty() || !ra.is_empty() {
            return "TtTensorMul";
        }
        let (l, r) = (self.shape_of(left).len(), self.shape_of(right).len());
        if l == 0 || r == 0 {
            "TtTensorMul"
        } else if l == 1 && r == 1 && !self.is_row(left) && self.is_row(right) {
            "TtTensorOuter"
        } else if (l, r) != (1, 1) && self.is_bool_relation(left) && self.is_bool_relation(right) {
            // the semiring is the declared type's (Language.md 8.19)
            "TtRelationProduct"
        } else {
            "TtMatrixProduct"
        }
    }

    /// Whether `e` is a relation or a subset in 𝔹, an operand of the boolean product (Language.md 8.19): a 𝔹 datum
    /// that is not an unknown, or a boolean the formula computes; a vector or a matrix, with no index.
    fn is_bool_relation(&self, e: &ExprAst) -> bool {
        if !matches!(self.shape_of(e).len(), 1 | 2) || !self.axes_of(e).is_empty() {
            return false;
        }
        match e {
            ExprAst::Ident { name, .. } => {
                self.is_bool_expr(e)
                    || self.d().syms.get(name).is_some_and(|s| {
                        matches!(s.elem, Elem::Bool)
                            && matches!(s.kind, Kind::Vector | Kind::Matrix | Kind::Tensor)
                            && !self.d().unknowns.contains(name)
                    })
            }
            ExprAst::Postfix { op: PostfixOp::Transpose, expr, .. } => self.is_bool_relation(expr),
            _ => self.is_bool_expr(e),
        }
    }

    /// Whether a vector is written as a row, `vᵀ`, `vᵀ A`, `2 vᵀ`: `u vᵀ` is then the matrix of the products of their
    /// elements (Language.md 5).
    fn is_row(&self, e: &ExprAst) -> bool {
        let vector = |e: &ExprAst| self.shape_of(e).len() == 1;
        match e {
            ExprAst::Postfix { op: PostfixOp::Transpose | PostfixOp::Adjoint, expr, .. } => vector(expr) && !self.is_row(expr),
            ExprAst::Postfix { .. } => false,
            ExprAst::Unary { op: UnOp::Neg, expr, .. } => self.is_row(expr),
            ExprAst::Binary { op: BinOp::Add | BinOp::Sub, left, right, .. } => self.is_row(left) || self.is_row(right),
            ExprAst::Binary { op: BinOp::Div, left, .. } => self.is_row(left),
            ExprAst::Binary { op: BinOp::Mul | BinOp::Dot, left, right, .. } => match vector(e) {
                true if self.shape_of(left).is_empty() => self.is_row(right),
                true => self.is_row(left),
                false => false,
            },
            _ => false,
        }
    }

    /// `x W + b` in a sum is an affine map (plan, Appendix B).
    fn affine_terms<'e>(&self, terms: &[&'e ExprAst]) -> Vec<Term<'e>> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < terms.len() {
            if i + 1 < terms.len()
                && let ExprAst::Binary {
                    op: BinOp::Mul,
                    left,
                    right,
                    ..
                } = terms[i]
                && self.mul_type(left, right) == "TtMatrixProduct"
                && self.shape_of(terms[i + 1]).len() == 1
            {
                out.push(Term::Affine(left, right, terms[i + 1]));
                i += 2;
                continue;
            }
            out.push(Term::Expr(terms[i]));
            i += 1;
        }
        out
    }

    fn add_terms(&mut self, terms: &[Term<'_>], id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        match terms {
            [] => (Val::lit(0.0), None),
            [Term::Expr(e)] => self.node(e, id, parent),
            [Term::Affine(x, w, b)] => self.op(
                id,
                parent,
                "TtAffine",
                vec![
                    ("TotSingle", Arg::Expr(x)),
                    ("TotKernel", Arg::Expr(w)),
                    ("TotBias", Arg::Expr(b)),
                ],
            ),
            [init @ .., last] => {
                let mark = self.out.len();
                let lid = format!("{id}_Op_0");
                let rid = format!("{id}_Op_1");
                let (la, ra) = (self.axes_of_terms(init), self.axes_of_terms(std::slice::from_ref(last)));
                let target = self.merged(&la, &ra);
                let lv = self.aligned(&alignment(&la, &target, false), &lid, id, &mut |s, id, parent| {
                    s.add_terms(init, id, Some(parent)).0
                });
                let rv = self.aligned(&alignment(&ra, &target, false), &rid, id, &mut |s, id, parent| {
                    s.add_terms(std::slice::from_ref(last), id, Some(parent)).0
                });
                let shape = broadcast(&lv.shape, &rv.shape);
                self.finish_op(
                    mark,
                    id,
                    parent,
                    "TtTensorAdd",
                    vec![("TotLeft", lv), ("TotRight", rv)],
                    shape,
                )
            }
        }
    }

    /// `x (W)` and `x (W)ᵀ` with `x` a declared value: the parser reads an application, the language a product
    /// (§5), the postfix on the factor in parentheses: `x · Wᵀ`.
    fn as_product(&self, e: &ExprAst) -> Option<ExprAst> {
        match e {
            ExprAst::Call {
                callee,
                subscript,
                data_args,
                role_args,
                span,
            } if role_args.is_empty() && self.vocab.transformation(callee).is_none() && !crate::parser::is_frame_application(callee) => {
                let [only] = data_args.as_slice() else { return None };
                if only.name.is_some() {
                    return None;
                }
                let full = match subscript {
                    Some(s) => format!("{callee}_{s}"),
                    None => callee.clone(),
                };
                let value = match self.d().syms.get(&self.subst(&full)) {
                    Some(s) => matches!(s.kind, Kind::Scalar | Kind::Vector | Kind::Matrix | Kind::Tensor),
                    // `g_n (a − b)`: an element times the parentheses
                    None => is_imaginary_unit(&full) || self.index_notation(&full).is_some(),
                };
                value.then(|| ExprAst::Binary {
                    op: BinOp::Mul,
                    left: Box::new(ExprAst::Ident { name: full, span: *span }),
                    right: Box::new(only.value.clone()),
                    span: *span,
                })
            }
            ExprAst::Postfix { op, expr, span } => match self.as_product(expr)? {
                ExprAst::Binary { left, right, .. } => Some(ExprAst::Binary {
                    op: BinOp::Mul,
                    left,
                    right: Box::new(ExprAst::Postfix {
                        op: *op,
                        expr: right,
                        span: *span,
                    }),
                    span: *span,
                }),
                _ => None,
            },
            // `P (1 + i)^n`: the power of the factor in parentheses
            ExprAst::Binary { op: BinOp::Pow, left, right, span } if self.application(left).is_none() => {
                match self.as_product(left)? {
                    ExprAst::Binary { left, right: base, .. } => Some(ExprAst::Binary {
                        op: BinOp::Mul,
                        left,
                        right: Box::new(ExprAst::Binary { op: BinOp::Pow, left: base, right: right.clone(), span: *span }),
                        span: *span,
                    }),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The `ParameterDef` of class `PcObjectProjection` named `name` (Language.md 11.17).
    fn projection_def(&self, name: &str) -> Option<crate::vocab::ParamDef> {
        if self.d().syms.contains_key(name) {
            return None;
        }
        self.vocab
            .parameter_def(name)
            .filter(|d| d.class_enum_id.as_deref() == Some("PcObjectProjection"))
            .cloned()
    }

    /// Whether `name` is a projection that reads a text.
    fn text_projection(&self, name: &str) -> bool {
        self.projection_def(name).is_some_and(|d| self.type_under(&d.param_type_enum_id, "PtText"))
    }

    /// Whether the `ParameterType` `ty` is `root` or under it, by the parents of the vocabulary; by its name when the
    /// vocabulary does not have it.
    fn type_under(&self, ty: &str, root: &str) -> bool {
        let mut at = Some(ty.to_string());
        for _ in 0..8 {
            let Some(t) = at else { break };
            if t == root {
                return true;
            }
            match self.vocab.enum_info(&t) {
                Some(info) => at = info.parent_enum_id.clone(),
                None => return t.starts_with(root),
            }
        }
        false
    }

    /// `Body(c)`: a `TtObjectProjection` of the role's `Parameter` and a `Parameter` of the projection's
    /// `ParameterDef`, without value (Language.md 11.17).
    fn projection(&mut self, e: &ExprAst, id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let ExprAst::Call { callee, data_args, role_args, .. } = e else { unreachable!() };
        let def = self.projection_def(callee).expect("a projection");
        let role = match (data_args.as_slice(), role_args.is_empty()) {
            ([a], true) => match &a.value {
                ExprAst::Ident { name, .. } => self.d().syms.get(name).filter(|s| s.kind == Kind::Object).cloned(),
                _ => None,
            },
            _ => None,
        };
        let Some(role) = role else {
            self.error(
                codes::OBJECT_INPUT,
                text!(
                    "`${call}`: a projection takes one role, declared by `let c be an object`",
                    call = print_expr(e)
                ),
            );
            return (Val::lit(0.0), None);
        };
        if self.type_under(&def.param_type_enum_id, "PtText")
            && !(parent.is_none() && self.text_root.as_deref() == Some(id))
        {
            self.error(
                codes::OBJECT_INPUT,
                text!(
                    "`${call}` reads a text: it is only the whole right side of a symbol, `t ≔ ${call}`, since no operation of the language takes text yet",
                    call = print_expr(e)
                ),
            );
            return (Val::lit(0.0), None);
        }
        let role_val = Val { opd: Opd::Param(role.id.clone()), shape: Vec::new(), axes: vec!["#param".into()] };
        self.op(
            id,
            parent,
            "TtObjectProjection",
            vec![("TotSingle", Arg::Fixed(role_val)), ("TotParameter", Arg::Named(def.parameter_def_id.clone()))],
        )
    }

    fn call(&mut self, e: &ExprAst, id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let ExprAst::Call {
            callee,
            subscript: _,
            data_args,
            role_args,
            ..
        } = e
        else {
            unreachable!()
        };
        if let Some(form) = self.form_call(e, id, parent) {
            return form;
        }
        match callee.as_str() {
            // `max(x)`, `min(a, b, …)`: each argument a TotSingle, in order (Language.md 8.4)
            "max" | "min" if role_args.is_empty() => {
                let t = if callee == "max" { "TtTensorMax" } else { "TtTensorMin" };
                let args = data_args.iter().map(|a| ("TotSingle", Arg::Expr(&a.value))).collect();
                return self.op(id, parent, t, args);
            }
            IDENTITY => return self.op(id, parent, "TtMatrixIdentity", vec![("TotSingle", Arg::Expr(&data_args[0].value))]),
            "integral" if data_args.len() == 4 => return self.integral(data_args, role_args, id, parent),
            "range_sum" | "range_prod" | "range_max" | "range_min" | "interval_max" | "interval_min" if data_args.len() == 4 => {
                return self.range(callee, data_args, id, parent);
            }
            "cross" if data_args.len() == 2 && role_args.is_empty() => {
                let args = vec![("TotLeft", Arg::Expr(&data_args[0].value)), ("TotRight", Arg::Expr(&data_args[1].value))];
                return self.op(id, parent, "TtVectorCross", args);
            }
            "vector" => {
                let args = data_args.iter().map(|a| ("TotSingle", Arg::Expr(&a.value))).collect();
                return self.op(id, parent, "TtTensorConcat", args);
            }
            "TtDerivative" => return self.derivative(data_args, id, parent),
            ty if is_array_derivative(ty) => return self.array_derivative(e, id, parent),
            "cat" => return self.cat(data_args, role_args, id, parent),
            "stack" => return self.stack(data_args, role_args, id, parent),
            // arrays of numbers known in the definition, and the grids of vectors (Language.md 8.4, 2-bis d)
            "zeros" | "ones" | "full" => return self.full(callee, e.span(), data_args, role_args, id, parent),
            "arange" => return self.arange(data_args, role_args, id, parent),
            "meshgrid" => return self.meshgrid(data_args, role_args, id, parent),
            // `split` gives several results: only `a b ≔ split(…)` (Language.md 8.4, 2-bis d)
            "split" => {
                self.error(
                    codes::SECOND_DATA_ARGUMENT,
                    text!("`split` gives one result per size: write it as `a b ≔ split(x; sizes = (2, 3))`"),
                );
                return (Val::lit(0.0), None);
            }
            "TtTimeDerivative" | "div" => {
                let t = if callee == "div" {
                    "TtDivergence"
                } else {
                    "TtTimeDerivative"
                };
                let args = data_args.iter().map(|a| ("TotSingle", Arg::Expr(&a.value))).collect();
                return self.op(id, parent, t, args);
            }
            _ => {}
        }
        if callee == "reshape" || callee == "permute" {
            return self.reshape_or_permute(e, id, parent);
        }
        // a function implemented by a content
        if let Some(Sym {
            kind: Kind::Opaque { content_id, codomain },
            ..
        }) = self.d().syms.get(callee).cloned()
        {
            let args = data_args.iter().map(|a| ("TotSingle", Arg::Expr(&a.value))).collect();
            let (v, idx) = self.op(id, parent, "TtOpaqueFunction", args);
            if let Some(i) = idx {
                self.set_attr(i, "name", callee.clone());
                self.set_attr(i, "mathModelDefContentId", content_id);
            }
            return (Val { shape: codomain, ..v }, idx);
        }
        // `Body(c)`: a projection of the record of a role (Language.md 11.17)
        if self.projection_def(callee).is_some() {
            return self.projection(e, id, parent);
        }
        // `max(x; dim = k)`: one operand and the parameters of a reduction, as `amax` (Language.md 8.4, 2-bis c)
        let lookup = match callee.as_str() {
            "max" => "amax",
            "min" => "amin",
            other => other,
        };
        let Some(info) = self.vocab.transformation(lookup).cloned() else {
            self.error(codes::UNKNOWN_OPERATION, text!("unknown operation `${name}`", name = callee));
            if !matches!(self.d().syms.get(callee).map(|s| &s.kind), Some(Kind::Function)) {
                self.note(text!(
                    "read as a function or an operation: no value, function or operation of the catalog is named `${name}`",
                    name = callee
                ));
            }
            return (Val::lit(0.0), None);
        };
        let mut ttype = info.enum_id.clone();
        // `mean(x; weights = w)` and `var(x; weights = w)` are operations of their own (Language.md 8.4, M4)
        if role_args.iter().any(|a| a.name.as_deref() == Some("weights")) {
            ttype = match ttype.as_str() {
                "TtTensorMean" => "TtWeightedMean".into(),
                "TtTensorVar" => "TtWeightedVar".into(),
                _ => ttype,
            };
        }
        // `atan2(y, x)`, `fmod(a, b)`, `where(c, a, b)`, …: operands in the order of the function (Language.md 8.4)
        if let Some(roles) = in_order_roles(&ttype) {
            if data_args.len() != roles.len() || data_args.iter().any(|a| a.name.is_some()) || !role_args.is_empty() {
                let message = if roles.len() == 3 {
                    text!("`${operation}` takes three operands, as `${operation}(c, a, b)`", operation = callee)
                } else {
                    text!("`${operation}` takes two operands, as `${operation}(a, b)`", operation = callee)
                };
                self.error(codes::SECOND_DATA_ARGUMENT, message);
                return (Val::lit(0.0), None);
            }
            let operands: Vec<(&'static str, &ExprAst)> = roles.iter().copied().zip(data_args.iter().map(|a| &a.value)).collect();
            let args = self.in_step(&operands, false, false);
            return self.op(id, parent, &ttype, args);
        }
        let mut args: Vec<(&str, Arg<'_>)> = Vec::new();
        // one data argument before `;`, its TotSingle: the others would be more TotSingle operands, read by none
        let mut unnamed: Vec<&CallArg> = data_args.iter().filter(|a| a.name.is_none()).collect();
        // `cdist(x, y; p = 2)`: its two operands in order, the second TotRight (2-bis e)
        let mut second_operand = None;
        if (two_operands(&ttype) || matches!(ttype.as_str(), "TtTTest" | "TtWilcoxon")) && unnamed.len() == 2 {
            second_operand = unnamed.pop();
        }
        // `anova(a, b, c)`: one TotSingle for each sample; one alone needs the group of its values
        let mut samples: Vec<&CallArg> = Vec::new();
        if OF_GROUPS.contains(&ttype.as_str()) {
            let grouped = role_args.iter().any(|a| a.name.as_deref() == Some("groups") || matches!(&a.value, ExprAst::Ident { name, .. } if a.name.is_none() && name == "groups"));
            if grouped != (unnamed.len() == 1) {
                self.error(
                    codes::SECOND_DATA_ARGUMENT,
                    text!("`${operation}` takes two or more samples, `${operation}(a, b)`, or one with the group of each value, `${operation}(y; groups = g)`", operation = callee),
                );
                return (Val::lit(0.0), None);
            }
            samples = unnamed.drain(1..).collect();
        }
        // `interp(x, y, p)`, `integrate(x, y, a, b)`: the samples and what is asked of them, in order
        let mut sample_operands: Vec<(&'static str, &CallArg)> = Vec::new();
        if let Some((roles, example)) = sample_roles(&ttype, unnamed.len()) {
            if roles.len() != unnamed.len() {
                self.error(
                    codes::SECOND_DATA_ARGUMENT,
                    text!("`${operation}` takes its operands in order before `;`, as `${example}`", operation = callee, example),
                );
                return (Val::lit(0.0), None);
            }
            sample_operands = roles.iter().copied().zip(unnamed.drain(..)).skip(1).collect();
            unnamed = data_args.iter().filter(|a| a.name.is_none()).take(1).collect();
        }
        if let [first, second, rest @ ..] = unnamed.as_slice() {
            self.span = second.span;
            let others: Vec<String> = std::iter::once(second).chain(rest).map(|a| print_expr(&a.value)).collect();
            self.error(
                codes::SECOND_DATA_ARGUMENT,
                text!(
                    "`${operation}` takes one data argument before `;`: give the others by role after it, as `${example}`",
                    operation = callee,
                    example = format!("{callee}({}; {})", print_expr(&first.value), others.join(", "))
                ),
            );
        }
        let first = unnamed.first().copied();
        // the operand's shape, for a `dim` (1-based as written, Language.md 8.4, 2-bis c) and the result's shape
        let input_shape = first.map(|f| self.shape_of(&f.value)).unwrap_or_default();
        let mut axis_args: (Option<f64>, bool, Option<f64>) = (None, false, None);
        // the new axis of `unsqueeze` is one of rank + 1 positions (2-bis d)
        let dim_rank = input_shape.len() + usize::from(ttype == "TtTensorUnsqueeze");
        for a in data_args.iter().filter(|a| a.name.is_some() || first.is_some_and(|f| std::ptr::eq(*a, f))) {
            if let Some(name) = &a.name {
                // a name before `;` would be dropped: roles and parameters follow the `;`
                self.span = a.span;
                self.error(
                    codes::UNKNOWN_ROLE,
                    format!("`{name} = …` is a role or parameter: write it after `;`, as `{callee}(…; {name} = …)`"),
                );
                continue;
            }
            args.push(("TotSingle", Arg::Expr(&a.value)));
        }
        if let Some(y) = second_operand {
            args.push(("TotRight", Arg::Expr(&y.value)));
        } else if two_operands(&ttype) {
            self.error(codes::SECOND_DATA_ARGUMENT, text!("`${operation}` takes two operands, as `${operation}(a, b)`", operation = callee));
        }
        args.extend(sample_operands.iter().map(|(role, a)| (*role, Arg::Expr(&a.value))));
        args.extend(samples.iter().map(|a| ("TotSingle", Arg::Expr(&a.value))));
        // Sobel_x / Sobel_y: the direction is the operation's parameters
        if let Some(dir) = callee.strip_prefix("Sobel_") {
            let (dx, dy) = if dir == "x" { (1.0, 0.0) } else { (0.0, 1.0) };
            args.push(("TotParameter", Arg::Param("SobelDx".into(), dx)));
            args.push(("TotParameter", Arg::Param("SobelDy".into(), dy)));
        }
        let mut roles: Vec<(String, Arg<'_>)> = Vec::new();
        // the shape of a shape function is checked only when its parameters were read without error (2-bis d)
        let diagnosed = self.diags.len();
        // a role or parameter given twice would keep one of the two values: an error (M006)
        let mut given: Vec<String> = Vec::new();
        // roles are kept apart so their names outlive `args`
        for a in role_args {
            // `distribution = normal(μ, σ)`: its enumeration, and its parameters in order (Language.md 8.4, M4)
            if a.name.as_deref() == Some("distribution") && DISTRIBUTED.contains(&ttype.as_str()) {
                let known = match &a.value {
                    ExprAst::Call { callee, data_args, role_args, .. } if role_args.is_empty() => DISTRIBUTIONS
                        .iter()
                        .find(|(n, _, p)| n == callee && p.len() == data_args.len() && data_args.iter().all(|a| a.name.is_none()))
                        .map(|(_, kind, _)| (*kind, data_args)),
                    _ => None,
                };
                let Some((kind, parameters)) = known else {
                    self.span = a.span;
                    let names: Vec<String> = DISTRIBUTIONS.iter().map(|(n, _, p)| format!("{n}({})", p.join(", "))).collect();
                    self.error(
                        codes::UNKNOWN_ROLE,
                        text!(
                            "`distribution` of `${operation}` is one of ${distributions}",
                            operation = callee,
                            distributions = names.join(", ")
                        ),
                    );
                    continue;
                };
                roles.push((
                    "TotEnumValue".into(),
                    Arg::Fixed(Val {
                        opd: Opd::Enum(kind.into()),
                        shape: Vec::new(),
                        axes: Vec::new(),
                    }),
                ));
                roles.extend(parameters.iter().map(|p| ("TotDistributionParameter".to_string(), Arg::Expr(&p.value))));
                continue;
            }
            // `reduce = "amax"`, `mode = "bilinear"`: an enumeration operand (Language.md 8.4, 2-bis d and e)
            if let Some((_, code, choices)) =
                STRING_CHOICES.iter().find(|(t, c, _)| *t == ttype && a.name.as_deref() == Some(*c))
            {
                let kind = match &a.value {
                    ExprAst::StringLit { value, .. } => choices.iter().find(|(n, _)| n == value).map(|(_, e)| *e),
                    _ => None,
                };
                match kind {
                    Some(k) => roles.push((
                        "TotEnumValue".into(),
                        Arg::Fixed(Val {
                            opd: Opd::Enum(k.into()),
                            shape: Vec::new(),
                            axes: Vec::new(),
                        }),
                    )),
                    None => {
                        self.span = a.span;
                        let names: Vec<String> = choices.iter().map(|(n, _)| format!("\"{n}\"")).collect();
                        let (last, rest) = names.split_last().unwrap_or((&names[0], &[]));
                        self.error(
                            codes::UNKNOWN_ROLE,
                            text!(
                                "`${parameter}` of `${operation}` is ${choices}",
                                parameter = *code,
                                operation = callee,
                                choices = format!("{} or {last}", rest.join(", "))
                            ),
                        );
                    }
                }
                continue;
            }
            let sym_name = match &a.value {
                ExprAst::Ident { name, .. } => Some(name.as_str()),
                _ => None,
            };
            let found = resolve_named_or_homonymous(self.vocab, &ttype, a.name.as_deref(), sym_name, self.file, a.span);
            let key = match &found {
                Ok(RoleOrParamMatch::Role(r)) => Some(r.enum_id.clone()),
                Ok(RoleOrParamMatch::Param(p)) => Some(p.parameter_def_id.clone()),
                Err(_) => None,
            };
            if let Some(k) = key {
                if given.contains(&k) {
                    let shown = a
                        .name
                        .clone()
                        .or(sym_name.map(str::to_string))
                        .unwrap_or_else(|| k.clone());
                    self.diags.push(Diagnostic::new(
                        codes::UNKNOWN_ROLE,
                        self.file,
                        a.span,
                        text!(
                            "role `${role}` repeated in `${operation}`: each role or parameter is given once",
                            role = shown,
                            operation = callee
                        ),
                    ));
                    continue;
                }
                given.push(k);
            }
            match found {
                // `indices = (I₁, I₂)`: one TotIndex per axis, in order (2-bis d)
                Ok(RoleOrParamMatch::Role(r)) if r.enum_id == "TotIndex" && ttype == "TtTensorIndexPut" => {
                    match &a.value {
                        ExprAst::Tuple { items, .. } => {
                            roles.extend(items.iter().map(|i| ("TotIndex".to_string(), Arg::Expr(i))))
                        }
                        other => roles.push(("TotIndex".into(), Arg::Expr(other))),
                    }
                }
                Ok(RoleOrParamMatch::Role(r)) => roles.push((r.enum_id.clone(), Arg::Expr(&a.value))),
                // `shape = (…)`, `repeats`, `dims`, `pad`: one TotParameter per element, in order (2-bis d)
                Ok(RoleOrParamMatch::Param(p)) if LIST_PARAMETERS.contains(&p.code.as_str()) => {
                    let items: Vec<&ExprAst> = match &a.value {
                        ExprAst::Tuple { items, .. } => items.iter().collect(),
                        other => vec![other],
                    };
                    for item in items {
                        // a scale factor may be a fraction (2-bis e)
                        let x = if p.code == "scale_factor" {
                            match item {
                                ExprAst::Ident { name, .. } => self.d().syms.get(name).and_then(|s| s.value),
                                other => const_num(other),
                            }
                        } else {
                            self.int_value(item).map(|x| x as f64)
                        };
                        let Some(x) = x else {
                            self.span = a.span;
                            self.error(
                                codes::UNKNOWN_ROLE,
                                text!("`${parameter}` takes whole numbers known in the definition", parameter = p.code),
                            );
                            break;
                        };
                        let x = match (p.code.as_str(), axis_of(x, input_shape.len())) {
                            ("dims", Some(_)) if x < 0.0 => x,
                            ("dims", Some(axis)) => axis as f64,
                            ("dims", None) => {
                                self.span = a.span;
                                self.error(
                                    codes::INVALID_INDEX,
                                    text!(
                                        "`dims` holds ${dim}, which is not an axis of the operand of `${operation}`: its ${rank} axes are 1 to ${rank}, or −1 back from the last",
                                        dim = x,
                                        operation = callee,
                                        rank = input_shape.len()
                                    ),
                                );
                                continue;
                            }
                            _ => x,
                        };
                        roles.push(("TotParameter".into(), Arg::Param(p.parameter_def_id.clone(), x)));
                    }
                }
                Ok(RoleOrParamMatch::Param(p)) => {
                    let v = match &a.value {
                        ExprAst::Ident { name, .. } => self.d().syms.get(name).and_then(|s| s.value),
                        other => const_num(other),
                    };
                    let v = match (v, p.code.as_str()) {
                        // a position of select_scatter and slice_scatter: from 1, held 0-based, `end` excluded (2-bis d)
                        (Some(p), code @ ("index" | "start" | "end"))
                            if matches!(ttype.as_str(), "TtTensorSelectScatter" | "TtTensorSliceScatter") =>
                        {
                            if p < 1.0 || p.fract() != 0.0 {
                                self.span = a.span;
                                self.error(
                                    codes::INVALID_INDEX,
                                    text!(
                                        "`${parameter} = ${value}` in `${operation}` is a position, a whole number from 1 to the length of the axis",
                                        parameter = code,
                                        value = p,
                                        operation = callee
                                    ),
                                );
                                continue;
                            }
                            Some(if code == "end" { p } else { p - 1.0 })
                        }
                        (Some(d), code @ ("dim" | "dim1" | "dim2")) => {
                            if code == "dim" {
                                axis_args.0 = Some(d);
                            }
                            match axis_of(d, dim_rank) {
                                // held 0-based, as torch: a negative one counts from the last and stays
                                Some(_) if d < 0.0 => Some(d),
                                Some(axis) => Some(axis as f64),
                                None => {
                                    self.span = a.span;
                                    self.error(
                                        codes::INVALID_INDEX,
                                        text!(
                                            "`dim = ${dim}` is not an axis of the operand of `${operation}`: its ${rank} axes are 1 to ${rank}, or −1 back from the last",
                                            dim = d,
                                            operation = callee,
                                            rank = dim_rank
                                        ),
                                    );
                                    continue;
                                }
                            }
                        }
                        (Some(x), "keepdim") => {
                            axis_args.1 = x != 0.0;
                            Some(x)
                        }
                        (Some(k), "k") => {
                            axis_args.2 = Some(k);
                            Some(k)
                        }
                        (v, _) => v,
                    };
                    // an axis, `keepdim` and `k` place the result at the translation; any other setting may read a
                    // scalar of the definition that has its value at the run (Language.md 8.4)
                    let placing = matches!(p.code.as_str(), "dim" | "dim1" | "dim2" | "keepdim" | "k");
                    match (v, self.unvalued_scalar(&a.value)) {
                        (Some(v), _) => roles.push(("TotParameter".into(), Arg::Param(p.parameter_def_id.clone(), v))),
                        (None, Some(name)) if !placing => roles.push((
                            "TotParameter".into(),
                            Arg::Symbol(p.parameter_def_id.clone(), p.code.clone(), name),
                        )),
                        (None, _) => {
                            self.error(
                                codes::UNKNOWN_ROLE,
                                text!("`${parameter}` needs a value known in the definition", parameter = p.code),
                            )
                        }
                    }
                }
                Err(d) => self.diags.push(d),
            }
        }
        args.extend(
            roles
                .iter_mut()
                .map(|(r, a)| (r.as_str(), std::mem::replace(a, Arg::Param(String::new(), 0.0)))),
        );
        if ttype == "TtTensorTopK" {
            self.top_k_fits(callee, &input_shape, axis_args);
        }
        // `to_dtype` names its type (Language.md 8.4, 2-bis d)
        if ttype == "TtTensorToDtype" && !args.iter().any(|(r, _)| *r == "TotEnumValue") {
            self.error(codes::SECOND_DATA_ARGUMENT, text!("`to_dtype` needs `dtype`, as `to_dtype(x; dtype = \"F32\")`"));
            return (Val::lit(0.0), None);
        }
        // the slopes of PReLU: one for every element, or one for each channel (Language.md 8.4)
        if ttype == "TtTensorPRelu" {
            let slopes = args.iter().find_map(|(r, a)| match a {
                Arg::Expr(e) if r.starts_with("TotKernel") => Some(*e),
                _ => None,
            });
            match slopes.map(|e| self.shape_of(e)) {
                None => {
                    self.error(codes::SECOND_DATA_ARGUMENT, text!("`${operation}` needs `weight`, as `${operation}(x; weight = a)`", operation = callee));
                    return (Val::lit(0.0), None);
                }
                Some(a) => {
                    let n: i64 = a.iter().map(Dim::size).product();
                    let channels = input_shape.get(usize::from(input_shape.len() > 1)).map(Dim::size);
                    let unknown = a.iter().any(|d| d.size() < 0) || channels.is_some_and(|c| c < 0);
                    if !unknown && a.len() > 1 || !unknown && n != 1 && Some(n) != channels {
                        let shown = format!("({})", a.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
                        self.error(
                            codes::SHAPE_MISMATCH,
                            text!(
                                "`${operation}`: weight of shape ${shape}: one slope, or one for each channel (${channels})",
                                operation = callee,
                                shape = shown,
                                channels = channels.map_or("—".to_string(), |c| c.to_string())
                            ),
                        );
                        return (Val::lit(0.0), None);
                    }
                }
            }
        }
        // what a filter lets through: the record always says it, and it has its number of frequencies (Language.md 8.4)
        if FILTERS[..3].contains(&ttype.as_str()) {
            let count = args.iter().filter(|(r, _)| *r == "TotFrequency").count();
            let kind = args.iter().find_map(|(_, a)| match a {
                Arg::Fixed(Val { opd: Opd::Enum(k), .. }) if k.starts_with("Fk") => Some(k.clone()),
                _ => None,
            });
            match &kind {
                Some(k) if (count == 2) != matches!(k.as_str(), "FkBandpass" | "FkBandstop") => {
                    self.error(
                        codes::SECOND_DATA_ARGUMENT,
                        text!("`${operation}`: a lowpass or a highpass has one frequency, a band has its two ends, not ${count}", operation = callee, count),
                    );
                    return (Val::lit(0.0), None);
                }
                None => args.push((
                    "TotEnumValue",
                    Arg::Fixed(Val {
                        opd: Opd::Enum(if count == 2 { "FkBandpass" } else { "FkLowpass" }.into()),
                        shape: Vec::new(),
                        axes: Vec::new(),
                    }),
                )),
                _ => {}
            }
        }
        // classes or numbers: the record always says which (Language.md 8.4)
        if matches!(ttype.as_str(), "TtDecisionTree" | "TtRandomForest" | "TtGradientBoosting")
            && !args.iter().any(|(r, _)| *r == "TotEnumValue")
        {
            let classes = second_operand.is_some_and(|y| {
                matches!(&y.value, ExprAst::Ident { name, .. }
                    if self.ident_base(name).is_some_and(|s| matches!(s.elem, Elem::Int | Elem::Bool)))
            });
            let (of_classes, of_numbers) = match ttype.as_str() {
                "TtGradientBoosting" => ("BlLogLoss", "BlSquaredError"),
                _ => ("TcGini", "TcSquaredError"),
            };
            args.push((
                "TotEnumValue",
                Arg::Fixed(Val {
                    opd: Opd::Enum(if classes { of_classes } else { of_numbers }.into()),
                    shape: Vec::new(),
                    axes: Vec::new(),
                }),
            ));
        }
        self.shape_read.take();
        let read = self.shape_read.clone();
        let values = |def: &str| -> Vec<i64> {
            args.iter()
                .filter_map(|(r, a)| match a {
                    Arg::Param(d, v) if *r == "TotParameter" && d == def => Some(*v as i64),
                    Arg::Symbol(d, ..) if d == def => {
                        read.borrow_mut().push(def.to_string());
                        None
                    }
                    _ => None,
                })
                .collect()
        };
        let reshaped = match shape_rule(callee, &ttype, &input_shape, &values) {
            Ok(shape) => shape,
            Err(_) if self.diags.len() > diagnosed => None,
            // a setting given by a scalar without value: `shape_settings` says so, not that it is missing
            Err(_) if !self.shape_read.borrow().is_empty() => None,
            Err(message) => {
                self.error(codes::INVALID_INDEX, message);
                None
            }
        };
        let indexed = self.index_function(callee, &ttype, &input_shape, &args, self.diags.len() == diagnosed);
        let spatial = self.spatial_function(callee, &ttype, &input_shape, &args, self.diags.len() == diagnosed);
        let sampled = self.sampling_function(callee, &ttype, &input_shape, &args, self.diags.len() == diagnosed);
        let statistic = self.statistic_function(callee, &ttype, &input_shape, &args, axis_args.0, self.diags.len() == diagnosed);
        let signal = self.signal_function(callee, &ttype, &input_shape, &args, &values, self.diags.len() == diagnosed);
        let of_loss = self.loss_function(callee, &ttype, &input_shape, &args, self.diags.len() == diagnosed);
        let of_matrix = match matrix_rule(callee, &ttype, &input_shape) {
            Ok(shape) => shape,
            Err(problem) => {
                if self.diags.len() == diagnosed {
                    self.error(codes::SHAPE_MISMATCH, problem);
                }
                None
            }
        };
        self.shape_settings(&args, callee);
        let (mut v, idx) = self.op(id, parent, &ttype, args);
        if let Some(shape) = axis_shape(&ttype, &input_shape, axis_args).or(of_matrix).or(of_loss).or(signal).or(reshaped).or(indexed).or(spatial).or(sampled).or(statistic) {
            v.shape = shape;
        }
        (v, idx)
    }

    /// The roles and parameters an indexing function needs (`M024`, `M007`) and its result's shape when it is not
    /// the one of `x` (Language.md 8.4, 2-bis d).
    /// The roles and parameters a convolution or a pooling needs (`M024`, `M007`) and its result's shape (Language.md
    /// 8.4, 2-bis e).
    fn spatial_function(
        &mut self,
        callee: &str,
        ttype: &str,
        shape: &[Dim],
        args: &[(&str, Arg<'_>)],
        check: bool,
    ) -> Option<Vec<Dim>> {
        let family = [
            "TtConv",
            "TtConvTranspose",
            "TtMaxPool",
            "TtAvgPool",
            "TtAdaptiveAvgPool",
            "TtAdaptiveMaxPool",
        ]
        .into_iter()
        .find(|f| {
            ttype
                .strip_prefix(f)
                .is_some_and(|rest| matches!(rest, "1d" | "2d" | "3d"))
        })?;
        let k = ttype[family.len()..family.len() + 1].parse::<usize>().ok()?;
        let read = self.shape_read.clone();
        let values = |def: &str| -> Vec<i64> {
            args.iter()
                .filter_map(|(r, a)| match a {
                    Arg::Param(d, v) if *r == "TotParameter" && d == def => Some(*v as i64),
                    Arg::Symbol(d, ..) if d == def => {
                        read.borrow_mut().push(def.to_string());
                        None
                    }
                    _ => None,
                })
                .collect()
        };
        let kernel = args.iter().find_map(|(r, a)| match a {
            Arg::Expr(e) if *r == "TotKernel" => Some(*e),
            _ => None,
        });
        let bias = args.iter().find_map(|(r, a)| match a {
            Arg::Expr(e) if *r == "TotBias" => Some(*e),
            _ => None,
        });
        let kernel_shape = kernel.map(|e| self.shape_of(e));
        let bias_shape = bias.map(|e| self.shape_of(e));
        let rule = spatial_rule(
            callee,
            family,
            k,
            shape,
            kernel_shape.as_deref(),
            bias_shape.as_deref(),
            &values,
        );
        match rule {
            Ok(out) => Some(out),
            Err((code, message)) => {
                if check && self.shape_read.borrow().is_empty() {
                    self.error(code, message);
                }
                None
            }
        }
    }

    /// What a normalization, an interpolation or a grid sampling needs (`M024`, `M007`) and its result's shape
    /// (Language.md 8.4, 2-bis e).
    fn sampling_function(
        &mut self,
        callee: &str,
        ttype: &str,
        shape: &[Dim],
        args: &[(&str, Arg<'_>)],
        check: bool,
    ) -> Option<Vec<Dim>> {
        if !matches!(
            ttype,
            "TtBatchNorm"
                | "TtGroupNorm"
                | "TtInstanceNorm"
                | "TtUpsample"
                | "TtGridSample"
                | "TtUnfold"
                | "TtFold"
                | "TtEmbeddingBag"
                | "TtCdist"
                | "TtPdist"
                | "TtLstm"
                | "TtGru"
                | "TtGumbelSoftmax"
                | "TtGatedDeltaNet"
                | "TtDecisionTree"
                | "TtRandomForest"
                | "TtTreePredict"
                | "TtTreeProbability"
                | "TtGradientBoosting"
                | "TtTreeImportance"
                | "TtKMeans"
                | "TtSampledValue"
                | "TtSampledIntegral"
                | "TtSampledDerivative"
                | "TtSampledSmooth"
        ) && !HYPOTHESIS_TESTS.contains(&ttype)
            && !FILTERS.contains(&ttype)
        {
            return None;
        }
        let read = self.shape_read.clone();
        let values = |def: &str| -> Vec<f64> {
            // the order of a filter, or the number of its coefficients, where the text says it
            if def == BAND {
                return vec![args.iter().filter(|(r, _)| *r == "TotFrequency").count() as f64];
            }
            if def == ORDER {
                let n = args.iter().find_map(|(r, a)| match a {
                    Arg::Expr(e) if *r == "TotSingle" => self.int_value(e),
                    _ => None,
                });
                return n.map(|n| n as f64).into_iter().collect();
            }
            // how many samples a test has
            if def == SAMPLES {
                return vec![args.iter().filter(|(r, _)| *r == "TotSingle").count() as f64];
            }
            args.iter()
                .filter_map(|(r, a)| match a {
                    Arg::Param(d, v) if *r == "TotParameter" && d == def => Some(*v),
                    Arg::Symbol(d, ..) if d == def => {
                        read.borrow_mut().push(def.to_string());
                        None
                    }
                    _ => None,
                })
                .collect()
        };
        let role_shape = |this: &Self, role: &str| {
            args.iter().find_map(|(r, a)| match a {
                Arg::Expr(e) if r.starts_with(role) => Some(this.shape_of(e)),
                _ => None,
            })
        };
        let choice = args.iter().find_map(|(r, a)| match a {
            Arg::Fixed(Val { opd: Opd::Enum(e), .. }) if *r == "TotEnumValue" && (e.starts_with("Um") || e.starts_with("Ro")) => Some(e.clone()),
            _ => None,
        });
        let roles: Vec<(String, Option<Vec<Dim>>)> =
            [
                "TotKernel",
                "TotBias",
                "TotRunningMean",
                "TotRunningVar",
                "TotGrid",
                "TotPerSampleWeights",
                "TotRight",
                "TotLowerLimit",
                "TotUpperLimit",
                "TotStart",
                "TotGroups",
                "TotSecondGroups",
                "TotExpected",
                "TotRate",
                "TotFrequency",
                "TotRecurrentKernel",
                "TotRecurrentBias",
                "TotInitialHidden",
                "TotInitialCell",
                "TotSeed",
                "TotKeyTensor",
                "TotValueTensor",
                "TotDeltaBeta",
                "TotDeltaAlpha",
                "TotDeltaTimeBias",
                "TotDecayRate",
                "TotGate",
                "TotInitialState",
            ]
            .iter()
            .map(|r| (r.to_string(), role_shape(self, r)))
            .collect();
        let of = |role: &str| roles.iter().find(|(r, _)| r == role).and_then(|(_, s)| s.clone());
        match sampling_rule(callee, ttype, shape, &of, choice.as_deref(), &values) {
            Ok(out) => Some(out),
            Err((code, message)) => {
                if check {
                    self.error(code, message);
                }
                None
            }
        }
    }

    fn index_function(
        &mut self,
        callee: &str,
        ttype: &str,
        shape: &[Dim],
        args: &[(&str, Arg<'_>)],
        check: bool,
    ) -> Option<Vec<Dim>> {
        let has = |role: &str| args.iter().any(|(r, _)| *r == role);
        let read = self.shape_read.clone();
        let param = |def: &str| {
            args.iter().find_map(|(r, a)| match a {
                Arg::Param(d, v) if *r == "TotParameter" && d == def => Some(*v),
                Arg::Symbol(d, ..) if d == def => {
                    read.borrow_mut().push(def.to_string());
                    None
                }
                _ => None,
            })
        };
        let expr_of = |role: &str| {
            args.iter().find_map(|(r, a)| match a {
                Arg::Expr(e) if *r == role => Some(*e),
                _ => None,
            })
        };
        let (index, source, dim, value): (bool, bool, Option<&str>, Option<&str>) = match ttype {
            "TtTensorGather" => (true, false, Some("GatherDim"), None),
            "TtTensorIndexSelect" => (true, false, Some("IndexDim"), None),
            "TtTensorIndexAdd" | "TtTensorIndexCopy" => (true, true, Some("IndexDim"), None),
            "TtTensorIndexFill" => (true, false, Some("IndexDim"), Some("IndexFillValue")),
            "TtTensorScatter" => (true, !has("TotParameter") || param("ScatterValue").is_none(), Some("ScatterDim"), None),
            "TtTensorScatterAdd" | "TtTensorScatterReduce" => (true, true, Some("ScatterDim"), None),
            "TtTensorIndexPut" => (true, true, None, None),
            "TtTensorSelectScatter" => (false, true, Some("SelectDim"), Some("SelectIndex")),
            "TtTensorSliceScatter" | "TtTensorDiagonalScatter" => (false, true, None, None),
            "TtTensorNonzero" => return Some(vec![Dim::N(-1), Dim::N(shape.len() as i64)]),
            _ => return None,
        };
        let needs = |parameter: &str, example: &str| {
            text!("`${operation}` needs `${parameter}`, as `${example}`", operation = callee, parameter, example)
        };
        let example = match ttype {
            "TtTensorGather" | "TtTensorIndexSelect" => format!("{callee}(x; dim = 1, index = I)"),
            "TtTensorIndexFill" => format!("{callee}(x; dim = 1, index = v, value = 0)"),
            "TtTensorIndexPut" => format!("{callee}(x; indices = (I, J), values = V)"),
            "TtTensorSelectScatter" => format!("{callee}(x; src = S, dim = 1, index = 1)"),
            "TtTensorSliceScatter" => format!("{callee}(x; src = S, dim = 1, start = 1, end = 2)"),
            "TtTensorDiagonalScatter" => format!("{callee}(x; src = s)"),
            _ => format!("{callee}(x; dim = 1, index = I, src = S)"),
        };
        // after an error in the roles or parameters, only the shape (2-bis d)
        if !check {
        } else if index && !has("TotIndex") {
            self.error(codes::SECOND_DATA_ARGUMENT, needs("index", &example));
        }
        if check && source && !has("TotSource") {
            self.error(codes::SECOND_DATA_ARGUMENT, needs("src", &example));
        }
        if check && ttype == "TtTensorScatter" && has("TotSource") && param("ScatterValue").is_some() {
            self.error(
                codes::SECOND_DATA_ARGUMENT,
                text!("`scatter` writes `src = S` or `value = c`, not both"),
            );
        }
        if check && ttype == "TtTensorScatterReduce" && !has("TotEnumValue") {
            self.error(codes::SECOND_DATA_ARGUMENT, needs("reduce", "scatter_reduce(x; dim = 1, index = I, src = S, reduce = \"sum\")"));
        }
        for (def, code) in [(dim, "dim"), (value, if ttype == "TtTensorSelectScatter" { "index" } else { "value" })] {
            if let Some(def) = def
                && check
                && param(def).is_none()
            {
                self.error(codes::INVALID_INDEX, needs(code, &example));
            }
        }
        match ttype {
            "TtTensorGather" => expr_of("TotIndex").map(|e| self.shape_of(e)),
            "TtTensorIndexSelect" => {
                let length = expr_of("TotIndex").map(|e| self.shape_of(e)).and_then(|s| s.first().cloned());
                let axis = param("IndexDim").map(|d| if d < 0.0 { shape.len() as f64 + d } else { d } as usize);
                let mut out = shape.to_vec();
                if let (Some(axis), Some(length)) = (axis, length)
                    && axis < out.len()
                {
                    out[axis] = length;
                }
                Some(out)
            }
            _ => None,
        }
    }

    /// What an operation on a signal needs (`M024`, `M007`), and the shape of its result (Language.md 8.4, M5).
    fn signal_function(
        &mut self,
        callee: &str,
        ttype: &str,
        shape: &[Dim],
        args: &[(&str, Arg<'_>)],
        values: &dyn Fn(&str) -> Vec<i64>,
        check: bool,
    ) -> Option<Vec<Dim>> {
        let expr = |role: &str| {
            args.iter().find_map(|(r, a)| match a {
                Arg::Expr(e) if *r == role => Some(self.shape_of(e)),
                _ => None,
            })
        };
        let choice = args.iter().find_map(|(_, a)| match a {
            Arg::Fixed(Val { opd: Opd::Enum(k), .. }) => Some(k.clone()),
            _ => None,
        });
        let out = signal_rule(callee, ttype, shape, expr("TotRight").as_deref(), choice.as_deref(), values);
        let (at, step) = (expr("TotAbscissas"), expr("TotStep"));
        let axis = values("FourierDim").first().copied().unwrap_or(-1);
        let axis = if axis < 0 { shape.len() as i64 + axis } else { axis } as usize;
        let size = shape.get(axis).map_or(-1, Dim::size);
        let problem = match (&out, &at) {
            (Err(e), _) => Some(e.clone()),
            (_, Some(t)) if t.len() != 1 || size >= 0 && t[0].size() >= 0 && t[0].size() != size => Some((
                codes::INVALID_INDEX,
                text!(
                    "`${operation}`: `at` is a vector with the abscissa of each of the ${size} samples",
                    operation = callee,
                    size = shape.get(axis).map_or_else(|| "0".into(), Dim::label)
                ),
            )),
            _ if ttype == "TtPowerSpectrum" && at.is_some() == step.is_some() => Some((
                codes::SECOND_DATA_ARGUMENT,
                text!("`psd` takes the abscissas of the samples or the step between two, one of them: `psd(x; at = t)`, `psd(x; step = Δ)`"),
            )),
            _ => None,
        };
        if let Some((code, message)) = problem
            && check
        {
            self.error(code, message);
        }
        out.ok().flatten()
    }

    /// The shape of a function of a distribution: that of `x` with its parameters, or the one of the draws.
    fn distribution_shape(&self, ttype: &str, x: &[Dim], drawn: &[i64], parameters: &[&ExprAst]) -> Vec<Dim> {
        if ttype == "TtRandom" && !drawn.is_empty() {
            return drawn.iter().map(|n| Dim::N(*n)).collect();
        }
        // a seed is one number, whose shape is not the one of the draws
        let x = if ttype == "TtRandom" { &[] } else { x };
        parameters.iter().fold(x.to_vec(), |shape, p| broadcast(&shape, &self.shape_of(p)))
    }

    /// What a statistic needs (`M024`, `M007`) and the shape of a result that is not a reduction's (Language.md 8.4, M4).
    /// The result's shape of a loss, its operands checked (Language.md 8.4).
    fn loss_function(
        &mut self,
        callee: &str,
        ttype: &str,
        shape: &[Dim],
        args: &[(&str, Arg<'_>)],
        check: bool,
    ) -> Option<Vec<Dim>> {
        let shape_of = |role: &str| {
            args.iter().find_map(|(r, a)| match a {
                Arg::Expr(e) if *r == role => Some(self.shape_of(e)),
                _ => None,
            })
        };
        let each = args.iter().any(|(_, a)| matches!(a, Arg::Fixed(Val { opd: Opd::Enum(k), .. }) if k == "LrNone"));
        match loss_rule(callee, ttype, shape, shape_of("TotRight").as_deref(), shape_of("TotWeights").as_deref(), each) {
            Ok(out) => out,
            Err(message) => {
                if check {
                    self.error(codes::SHAPE_MISMATCH, message);
                }
                None
            }
        }
    }

    fn statistic_function(
        &mut self,
        callee: &str,
        ttype: &str,
        shape: &[Dim],
        args: &[(&str, Arg<'_>)],
        dim: Option<f64>,
        check: bool,
    ) -> Option<Vec<Dim>> {
        const STATISTICS: [&str; 8] = [
            "TtWeightedMean",
            "TtWeightedVar",
            "TtTensorQuantile",
            "TtTensorMoment",
            "TtCovariance",
            "TtCorrelation",
            "TtHistogram",
            "TtTensorWindows",
        ];
        if DISTRIBUTED.contains(&ttype) {
            if check && !args.iter().any(|(r, _)| *r == "TotSingle") {
                self.error(
                    codes::SECOND_DATA_ARGUMENT,
                    text!("`${operation}` takes one data argument before `;`", operation = callee),
                );
            } else if check && !args.iter().any(|(r, _)| *r == "TotEnumValue") {
                self.error(
                    codes::SECOND_DATA_ARGUMENT,
                    text!(
                        "`${operation}` needs `${parameter}`, as `${example}`",
                        operation = callee,
                        parameter = "distribution",
                        example = format!("{callee}(x; distribution = normal(0, 1))")
                    ),
                );
            }
            let parameters: Vec<&ExprAst> = args
                .iter()
                .filter_map(|(r, a)| match a {
                    Arg::Expr(e) if *r == "TotDistributionParameter" => Some(*e),
                    _ => None,
                })
                .collect();
            let drawn: Vec<i64> = args
                .iter()
                .filter_map(|(_, a)| match a {
                    Arg::Param(d, v) if d == "RandomShape" => Some(*v as i64),
                    _ => None,
                })
                .collect();
            return Some(self.distribution_shape(ttype, shape, &drawn, &parameters));
        }
        if !STATISTICS.contains(&ttype) {
            return None;
        }
        let read = self.shape_read.clone();
        let param = |def: &str| {
            args.iter().find_map(|(r, a)| match a {
                Arg::Param(d, v) if *r == "TotParameter" && d == def => Some(*v),
                Arg::Symbol(d, ..) if d == def => {
                    read.borrow_mut().push(def.to_string());
                    None
                }
                _ => None,
            })
        };
        let role_shape = |this: &Self, role: &str| {
            args.iter().find_map(|(r, a)| match a {
                Arg::Expr(e) if *r == role => Some(this.shape_of(e)),
                _ => None,
            })
        };
        let (weights, edges) = (role_shape(self, "TotWeights"), role_shape(self, "TotEdges"));
        let values = |def: &str| param(def).map(|v| v as i64).into_iter().collect::<Vec<i64>>();
        let out = statistic_rule(callee, ttype, shape, edges.as_deref(), &values);
        let fits = |a: &[Dim], b: &[Dim]| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.size() < 0 || b.size() < 0 || a.size() == b.size())
        };
        let matrix = matches!(ttype, "TtCovariance" | "TtCorrelation");
        let axis = match matrix {
            true => Some(param("ObservationDim").map_or(0, |d| if d < 0.0 { d + 2.0 } else { d } as usize)),
            false => dim.and_then(|d| axis_of(d, shape.len())),
        };
        let lane = axis.and_then(|a| shape.get(a)).cloned();
        let misfit = weights.filter(|w| !(!matrix && fits(w, shape) || lane.is_some_and(|n| fits(w, &[n]))));
        let problem = match (&out, misfit) {
            (Err(e), _) => Some(e.clone()),
            (_, Some(w)) => Some((
                codes::INVALID_INDEX,
                text!(
                    "`${operation}`: `weights` of shape ${weights} for an operand of shape ${shape}: one weight for each observation",
                    operation = callee,
                    weights = format!("({})", w.iter().map(Dim::label).collect::<Vec<_>>().join(", ")),
                    shape = format!("({})", shape.iter().map(Dim::label).collect::<Vec<_>>().join(", "))
                ),
            )),
            _ => None,
        };
        if let Some((code, message)) = problem
            && check
        {
            self.error(code, message);
        }
        out.ok().flatten()
    }

    /// `cat(a, b, …; dim = k)`: the operands in order along an axis, the first when left out (Language.md 8.4, 2-bis d).
    fn cat(&mut self, data_args: &[CallArg], role_args: &[CallArg], id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let mut dim = 1.0;
        for a in role_args {
            match (a.name.as_deref(), self.int_value(&a.value)) {
                (Some("dim"), Some(d)) => dim = d as f64,
                _ => {
                    self.span = a.span;
                    self.error(codes::UNKNOWN_ROLE, text!("`cat` takes only `dim = k`, an axis known in the definition"));
                }
            }
        }
        if let Some(named) = data_args.iter().find(|a| a.name.is_some()) {
            self.span = named.span;
            self.error(codes::UNKNOWN_ROLE, text!("`cat` takes its operands in order, and `dim = k` after `;`"));
            return (Val::lit(0.0), None);
        }
        let shapes: Vec<Vec<Dim>> = data_args.iter().map(|a| self.shape_of(&a.value)).collect();
        let rank = shapes.first().map_or(0, Vec::len);
        let Some(axis) = axis_of(dim, rank) else {
            self.error(
                codes::INVALID_INDEX,
                text!(
                    "`dim = ${dim}` is not an axis of the operand of `${operation}`: its ${rank} axes are 1 to ${rank}, or −1 back from the last",
                    dim,
                    operation = "cat",
                    rank
                ),
            );
            return (Val::lit(0.0), None);
        };
        let mut out = shapes[0].clone();
        let mut total = Some(0);
        for (k, s) in shapes.iter().enumerate() {
            if s.len() != rank {
                self.error(
                    codes::INVALID_INDEX,
                    text!(
                        "`cat`: operand ${operand} has ${count} axes, the first ${rank}: the operands have one rank",
                        operand = k + 1,
                        count = s.len(),
                        rank
                    ),
                );
                return (Val::lit(0.0), None);
            }
            for (i, (x, y)) in s.iter().zip(&shapes[0]).enumerate() {
                if i != axis && x.size() >= 0 && y.size() >= 0 && x.size() != y.size() {
                    self.error(
                        codes::INVALID_INDEX,
                        text!(
                            "`cat`: operand ${operand} has length ${length} on axis ${axis}, the first ${first}: only axis ${dim} differs",
                            operand = k + 1,
                            length = x.size(),
                            axis = i + 1,
                            first = y.size(),
                            dim = axis + 1
                        ),
                    );
                    return (Val::lit(0.0), None);
                }
            }
            total = total.zip(Some(s[axis].size()).filter(|n| *n >= 0)).map(|(t, n)| t + n);
        }
        out[axis] = Dim::N(total.unwrap_or(-1));
        let stored = if dim < 0.0 { dim } else { axis as f64 };
        let mut args: Vec<(&str, Arg<'_>)> = data_args.iter().map(|a| ("TotSingle", Arg::Expr(&a.value))).collect();
        args.push(("TotParameter", Arg::Param("CatDim".into(), stored)));
        let (mut v, idx) = self.op(id, parent, "TtTensorConcat", args);
        v.shape = out;
        (v, idx)
    }

    /// `stack(a, b, …; dim = k)`: the operands, of one shape, along a new axis at position k (Language.md 8.4, 2-bis d).
    fn stack(&mut self, data_args: &[CallArg], role_args: &[CallArg], id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let mut dim = 1.0;
        for a in role_args {
            match (a.name.as_deref(), self.int_value(&a.value)) {
                (Some("dim"), Some(d)) => dim = d as f64,
                _ => {
                    self.span = a.span;
                    self.error(codes::UNKNOWN_ROLE, text!("`stack` takes only `dim = k`, an axis known in the definition"));
                }
            }
        }
        if let Some(named) = data_args.iter().find(|a| a.name.is_some()) {
            self.span = named.span;
            self.error(codes::UNKNOWN_ROLE, text!("`stack` takes its operands in order, and `dim = k` after `;`"));
            return (Val::lit(0.0), None);
        }
        let shapes: Vec<Vec<Dim>> = data_args.iter().map(|a| self.shape_of(&a.value)).collect();
        let rank = shapes.first().map_or(0, Vec::len);
        let Some(axis) = axis_of(dim, rank + 1) else {
            self.error(
                codes::INVALID_INDEX,
                text!(
                    "`dim = ${dim}` is not a position of the new axis of `stack`: it is 1 to ${count}, or −1 back from the last",
                    dim,
                    count = rank + 1
                ),
            );
            return (Val::lit(0.0), None);
        };
        for (k, s) in shapes.iter().enumerate() {
            let same = s.len() == rank
                && s.iter().zip(&shapes[0]).all(|(x, y)| x.size() < 0 || y.size() < 0 || x.size() == y.size());
            if !same {
                let shown = |s: &[Dim]| format!("({})", s.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
                self.error(
                    codes::SHAPE_MISMATCH,
                    text!(
                        "`stack`: operand ${operand} has shape ${shape}, the first ${first}: the operands have one shape",
                        operand = k + 1,
                        shape = shown(s),
                        first = shown(&shapes[0])
                    ),
                );
                return (Val::lit(0.0), None);
            }
        }
        let mut out = shapes.first().cloned().unwrap_or_default();
        out.insert(axis, Dim::N(data_args.len() as i64));
        let stored = if dim < 0.0 { dim } else { axis as f64 };
        let mut args: Vec<(&str, Arg<'_>)> = data_args.iter().map(|a| ("TotSingle", Arg::Expr(&a.value))).collect();
        args.push(("TotParameter", Arg::Param("StackDim".into(), stored)));
        let (mut v, idx) = self.op(id, parent, "TtTensorStack", args);
        v.shape = out;
        (v, idx)
    }

    /// A number known in the definition: a literal, arithmetic of literals, or a declared scalar with a value.
    fn known_number(&self, e: &ExprAst) -> Option<f64> {
        match e {
            ExprAst::Ident { name, .. } if !is_pi_constant(name) => self.d().syms.get(&self.subst(name)).and_then(|s| s.value),
            other => const_num(other),
        }
    }

    /// The lengths of `zeros(n₁, …)`, `ones(n₁, …)` and `full(c; shape = (n₁, …))`, and the number it fills with.
    fn full_parts<'e>(&self, callee: &str, data_args: &'e [CallArg], role_args: &'e [CallArg]) -> Option<(Option<&'e ExprAst>, Vec<Option<i64>>)> {
        let lengths = |items: Vec<&ExprAst>| items.into_iter().map(|e| self.int_value(e)).collect::<Vec<_>>();
        if callee == "full" {
            let [fill] = data_args else { return None };
            let [shape] = role_args else { return None };
            if fill.name.is_some() || shape.name.as_deref() != Some("shape") {
                return None;
            }
            let items = match &shape.value {
                ExprAst::Tuple { items, .. } => items.iter().collect(),
                other => vec![other],
            };
            Some((Some(&fill.value), lengths(items)))
        } else {
            if !role_args.is_empty() || data_args.is_empty() || data_args.iter().any(|a| a.name.is_some()) {
                return None;
            }
            Some((None, lengths(data_args.iter().map(|a| &a.value).collect())))
        }
    }

    /// `full(c; shape = (n₁, …))`, `zeros(n₁, …)`, `ones(n₁, …)`: an array of one number (Language.md 8.4, 2-bis d).
    fn full(&mut self, callee: &str, span: Span, data_args: &[CallArg], role_args: &[CallArg], id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let Some((fill, lengths)) = self.full_parts(callee, data_args, role_args) else {
            let message = match callee {
                "full" => text!("`full` takes one number and the shape it fills, as `full(c; shape = (2, 3))`"),
                _ => text!("`${operation}` takes the lengths of its axes, as `${operation}(2, 3)`", operation = callee),
            };
            self.error(codes::SECOND_DATA_ARGUMENT, message);
            return (Val::lit(0.0), None);
        };
        let Some(lengths) = lengths.into_iter().map(|n| n.filter(|n| *n >= 1)).collect::<Option<Vec<i64>>>() else {
            self.error(
                codes::INVALID_INDEX,
                text!("`${operation}`: the lengths of its axes are whole numbers from 1, known in the definition", operation = callee),
            );
            return (Val::lit(0.0), None);
        };
        let number = ExprAst::Number {
            value: if callee == "ones" { 1.0 } else { 0.0 },
            unit: None,
            span,
        };
        let fill = fill.unwrap_or(&number);
        let shape = self.shape_of(fill);
        if !shape.is_empty() {
            self.error(
                codes::SHAPE_MISMATCH,
                text!(
                    "`full` fills with one number: its operand has shape (${shape})",
                    shape = shape.iter().map(Dim::label).collect::<Vec<_>>().join(", ")
                ),
            );
            return (Val::lit(0.0), None);
        }
        let mut args: Vec<(&str, Arg<'_>)> = vec![("TotSingle", Arg::Expr(fill))];
        args.extend(lengths.iter().map(|n| ("TotParameter", Arg::Param("FullShape".into(), *n as f64))));
        let (mut v, idx) = self.op(id, parent, "TtTensorFull", args);
        v.shape = lengths.into_iter().map(Dim::N).collect();
        (v, idx)
    }

    /// a, b and h of `arange(a, b; step = h)`, numbers known in the definition, and its number of elements.
    fn arange_parts(&self, data_args: &[CallArg], role_args: &[CallArg]) -> Result<(f64, f64, f64, i64), Text> {
        let form = || text!("`arange` takes its first number and the bound left out, and `step = h` after `;`, as `arange(0, 10; step = 2)`");
        let [a, b] = data_args else { return Err(form()) };
        if a.name.is_some() || b.name.is_some() || role_args.iter().any(|r| r.name.as_deref() != Some("step")) || role_args.len() > 1 {
            return Err(form());
        }
        let step = role_args.first().map(|r| self.known_number(&r.value));
        let (Some(start), Some(end), Some(step)) = (self.known_number(&a.value), self.known_number(&b.value), step.unwrap_or(Some(1.0))) else {
            return Err(text!("`arange`: its numbers are known in the definition"));
        };
        let count = ((end - start) / step).ceil();
        if step == 0.0 || !count.is_finite() || count < 1.0 {
            return Err(text!(
                "`arange(${start}, ${end}; step = ${step})` has no number before its bound: the step is not 0 and goes toward the bound",
                start,
                end,
                step
            ));
        }
        Ok((start, end, step, count as i64))
    }

    /// `arange(a, b; step = h)`: a, a + h, … before b (Language.md 8.4, 2-bis d).
    fn arange(&mut self, data_args: &[CallArg], role_args: &[CallArg], id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let (start, end, step, count) = match self.arange_parts(data_args, role_args) {
            Ok(parts) => parts,
            Err(message) => {
                self.error(codes::INVALID_INDEX, message);
                return (Val::lit(0.0), None);
            }
        };
        let args: Vec<(&str, Arg<'_>)> = vec![
            ("TotParameter", Arg::Param("ArangeStart".into(), start)),
            ("TotParameter", Arg::Param("ArangeEnd".into(), end)),
            ("TotParameter", Arg::Param("ArangeStep".into(), step)),
        ];
        let (mut v, idx) = self.op(id, parent, "TtTensorArange", args);
        v.shape = vec![Dim::N(count)];
        (v, idx)
    }

    /// The shape of the grids of `meshgrid(x₁, …; indexing = "ij")`, and the enumeration of its indexing.
    fn grid_shape(&self, data_args: &[CallArg], role_args: &[CallArg]) -> (Vec<Dim>, &'static str) {
        let indexing = role_args
            .iter()
            .find(|a| a.name.as_deref() == Some("indexing"))
            .and_then(|a| match &a.value {
                ExprAst::StringLit { value, .. } if value == "xy" => Some("MgiXy"),
                _ => None,
            })
            .unwrap_or("MgiIj");
        let mut out: Vec<Dim> = data_args.iter().map(|a| self.shape_of(&a.value).first().cloned().unwrap_or(Dim::N(1))).collect();
        if indexing == "MgiXy" && out.len() >= 2 {
            out.swap(0, 1);
        }
        (out, indexing)
    }

    /// One grid of `X₁ X₂ … ≔ meshgrid(x₁, x₂, …)`, the one of `MESHGRID_OUTPUT` (Language.md 8.4, 2-bis d).
    fn meshgrid(&mut self, data_args: &[CallArg], role_args: &[CallArg], id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let output = role_args.iter().find(|a| a.name.as_deref() == Some(MESHGRID_OUTPUT)).and_then(|a| const_num(&a.value));
        let Some(output) = output else {
            self.error(
                codes::SECOND_DATA_ARGUMENT,
                text!("`meshgrid` gives one grid for each vector: write it as `X Y ≔ meshgrid(x, y)`"),
            );
            return (Val::lit(0.0), None);
        };
        for a in role_args.iter().filter(|a| !matches!(a.name.as_deref(), Some(MESHGRID_OUTPUT))) {
            let known = a.name.as_deref() == Some("indexing") && matches!(&a.value, ExprAst::StringLit { value, .. } if value == "ij" || value == "xy");
            if !known {
                self.span = a.span;
                self.error(codes::UNKNOWN_ROLE, text!("`meshgrid` takes only `indexing = \"ij\"` or `indexing = \"xy\"`"));
                return (Val::lit(0.0), None);
            }
        }
        for (k, a) in data_args.iter().enumerate() {
            let shape = self.shape_of(&a.value);
            if a.name.is_some() || shape.len() != 1 {
                self.error(
                    codes::SHAPE_MISMATCH,
                    text!(
                        "`meshgrid` takes vectors: operand ${operand} has shape (${shape})",
                        operand = k + 1,
                        shape = shape.iter().map(Dim::label).collect::<Vec<_>>().join(", ")
                    ),
                );
                return (Val::lit(0.0), None);
            }
        }
        let (shape, indexing) = self.grid_shape(data_args, role_args);
        let mut args: Vec<(&str, Arg<'_>)> = data_args.iter().map(|a| ("TotSingle", Arg::Expr(&a.value))).collect();
        args.push(("TotParameter", Arg::Param("MeshgridOutput".into(), output)));
        args.push((
            "TotEnumValue",
            Arg::Fixed(Val {
                opd: Opd::Enum(indexing.into()),
                shape: Vec::new(),
                axes: Vec::new(),
            }),
        ));
        let (mut v, idx) = self.op(id, parent, "TtTensorMeshgrid", args);
        v.shape = shape;
        (v, idx)
    }

    /// `X₁ X₂ … ≔ meshgrid(x₁, x₂, …)`: each name the grid of its place (Language.md 8.4, 2-bis d).
    fn define_meshgrid(&mut self, names: &[String], expr: &ExprAst, purpose: &str) {
        let ExprAst::Call {
            callee,
            subscript,
            data_args,
            role_args,
            span,
        } = expr
        else {
            return;
        };
        if names.len() != data_args.len() {
            self.error(
                codes::INVALID_INDEX,
                text!(
                    "`meshgrid` of ${vectors} vectors has as many names on its left, not ${names}",
                    vectors = data_args.len(),
                    names = names.len()
                ),
            );
            return;
        }
        // the vectors are checked once, not once for each name
        for (k, a) in data_args.iter().enumerate() {
            let shape = self.shape_of(&a.value);
            if a.name.is_some() || shape.len() != 1 {
                self.error(
                    codes::SHAPE_MISMATCH,
                    text!(
                        "`meshgrid` takes vectors: operand ${operand} has shape (${shape})",
                        operand = k + 1,
                        shape = shape.iter().map(Dim::label).collect::<Vec<_>>().join(", ")
                    ),
                );
                return;
            }
        }
        for (k, name) in names.iter().enumerate() {
            let mut roles = role_args.clone();
            roles.push(CallArg {
                name: Some(MESHGRID_OUTPUT.into()),
                value: ExprAst::Number { value: k as f64, unit: None, span: *span },
                span: *span,
            });
            let grid = ExprAst::Call {
                callee: callee.clone(),
                subscript: subscript.clone(),
                data_args: data_args.clone(),
                role_args: roles,
                span: *span,
            };
            let name = self.subst(name);
            self.define_single(&name, &grid, None, purpose);
        }
    }

    /// `a b … ≔ split(x; sizes = (n₁, …), dim = k)`: each name the slice of its piece (Language.md 8.4, 2-bis d).
    fn define_split(&mut self, names: &[String], expr: &ExprAst, purpose: &str) {
        let ExprAst::Call {
            data_args,
            role_args,
            span,
            ..
        } = expr
        else {
            return;
        };
        let [source] = data_args.as_slice() else {
            self.error(
                codes::SECOND_DATA_ARGUMENT,
                text!("`split` takes one operand, as `a b ≔ split(x; sizes = (2, 3))`"),
            );
            return;
        };
        let shape = self.shape_of(&source.value);
        let (mut sizes, mut dim) = (Vec::new(), 1.0);
        for a in role_args {
            let items: Vec<&ExprAst> = match &a.value {
                ExprAst::Tuple { items, .. } => items.iter().collect(),
                other => vec![other],
            };
            let values: Option<Vec<i64>> = items.iter().map(|i| self.int_value(i)).collect();
            match (a.name.as_deref(), values) {
                (Some("sizes"), Some(v)) => sizes = v,
                (Some("dim"), Some(v)) if v.len() == 1 => dim = v[0] as f64,
                _ => {
                    self.span = a.span;
                    self.error(
                        codes::UNKNOWN_ROLE,
                        text!("`split` takes `sizes = (…)` and `dim = k`, whole numbers known in the definition"),
                    );
                    return;
                }
            }
        }
        let Some(axis) = axis_of(dim, shape.len()) else {
            self.error(
                codes::INVALID_INDEX,
                text!(
                    "`dim = ${dim}` is not an axis of the operand of `${operation}`: its ${rank} axes are 1 to ${rank}, or −1 back from the last",
                    dim,
                    operation = "split",
                    rank = shape.len()
                ),
            );
            return;
        };
        let length = shape[axis].size();
        let sum: i64 = sizes.iter().sum();
        if sizes.len() != names.len() || sizes.iter().any(|n| *n < 1) || (length >= 0 && sum != length) {
            self.error(
                codes::INVALID_INDEX,
                text!(
                    "`split` into ${names} names takes as many sizes, each at least 1, that sum to the length ${length} of axis ${axis}: ${sizes}",
                    names = names.len(),
                    length = shape[axis].label(),
                    axis = axis + 1,
                    sizes = format!("{sizes:?}")
                ),
            );
            return;
        }
        let number = |value: i64| ExprAst::Number {
            value: value as f64,
            unit: None,
            span: *span,
        };
        let mut start = 1;
        for (name, size) in names.iter().zip(&sizes) {
            let indices = (0..shape.len())
                .map(|i| match i == axis {
                    true => IndexSlice {
                        start: number(start),
                        end: Some(number(start + size - 1)),
                        whole: false,
                    },
                    false => IndexSlice {
                        start: number(1),
                        end: None,
                        whole: true,
                    },
                })
                .collect();
            let piece = ExprAst::Index {
                target: Box::new(source.value.clone()),
                indices,
                span: *span,
            };
            let name = self.subst(name);
            self.define_single(&name, &piece, None, purpose);
            start += size;
        }
    }

    /// `expr` is a hypothesis test (Language.md 8.4).
    fn tested(&self, expr: &ExprAst) -> bool {
        matches!(expr, ExprAst::Call { callee, .. }
            if self.vocab.transformation(callee).is_some_and(|t| HYPOTHESIS_TESTS.contains(&t.enum_id.as_str())))
    }

    /// `t p ≔ t_test(x, y)`: the vector of the test, computed once, and each name the element at its place
    /// (Language.md 8.4).
    fn define_test(&mut self, names: &[String], expr: &ExprAst, purpose: &str) {
        let ExprAst::Call { callee, span, .. } = expr else { return };
        let shape = self.shape_of(expr);
        // a vector gives its elements; the table of anova2 its rows, the intervals of Tukey their two ends
        let by_rows = self.vocab.transformation(callee).is_some_and(|t| matches!(t.enum_id.as_str(), "TtTwoWayAnova" | "TtTukeyInterval"));
        let (Some(Dim::N(count)), true) = (shape.first().cloned(), shape.len() == 1 || by_rows) else {
            self.error(
                codes::SECOND_DATA_ARGUMENT,
                text!("`${operation}` gives one array: write it as `P ≔ ${operation}(…)`", operation = callee),
            );
            return;
        };
        if count >= 0 && names.len() as i64 > count || count < 0 {
            self.error(
                codes::SECOND_DATA_ARGUMENT,
                text!("`${operation}` gives ${count} results, not ${names}", operation = callee, count, names = names.len()),
            );
            return;
        }
        let whole = names.join(" ");
        let links = self.dm().links.len();
        self.define_single(&whole, expr, None, purpose);
        // the vector is a step of the calculation, as an operand is: the names are the results
        self.dm().links.truncate(links);
        for (k, name) in names.iter().enumerate() {
            let mut indices = vec![IndexSlice {
                start: ExprAst::Number { value: (k + 1) as f64, unit: None, span: *span },
                end: None,
                whole: false,
            }];
            indices.extend((1..shape.len()).map(|_| IndexSlice {
                start: ExprAst::Number { value: 1.0, unit: None, span: *span },
                end: None,
                whole: true,
            }));
            let mut element = ExprAst::Index {
                target: Box::new(ExprAst::Ident { name: whole.clone(), span: *span }),
                indices,
                span: *span,
            };
            // a slice keeps its axis: the part is without it
            if shape.len() > 1 {
                element = ExprAst::Call {
                    callee: "squeeze".into(),
                    subscript: None,
                    data_args: vec![CallArg { name: None, value: element, span: *span }],
                    role_args: vec![CallArg {
                        name: Some("dim".into()),
                        value: ExprAst::Number { value: 1.0, unit: None, span: *span },
                        span: *span,
                    }],
                    span: *span,
                };
            }
            let name = self.subst(name);
            self.define_single(&name, &element, None, purpose);
        }
    }

    /// `topk(x; k = n)`: `k` given, from 1 to the length of the axis when it is known (Language.md 8.4, 2-bis c).
    fn top_k_fits(&mut self, callee: &str, shape: &[Dim], (dim, _, k): (Option<f64>, bool, Option<f64>)) {
        let Some(k) = k else {
            self.error(
                codes::INVALID_INDEX,
                text!("`${operation}` needs `k`, how many elements it keeps, as `${operation}(x; k = 3)`", operation = callee),
            );
            return;
        };
        let length = axis_of(dim.unwrap_or(-1.0), shape.len()).and_then(|a| match shape.get(a) {
            Some(Dim::N(n)) if *n >= 0 => Some(*n as f64),
            _ => None,
        });
        if k < 1.0 || k.fract() != 0.0 || length.is_some_and(|n| k > n) {
            self.error(
                codes::INVALID_INDEX,
                text!(
                    "`k = ${k}` in `${operation}`: it keeps a whole number of elements, from 1 to the length of the axis",
                    k = k,
                    operation = callee
                ),
            );
        }
    }

    /// `Σ_{j∈J} e` (T3.4).
    /// `∃ x ∈ S: P`: `any` of the boolean P along the axis of x (Language.md 8.18). Over the empty set the axis has
    /// size 0 and the answer is false, with nothing of P computed.
    fn exists(&mut self, var: &str, body: &ExprAst, id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let axes = self.axes_of(body);
        let Some(dim) = axes.iter().position(|a| a == var) else {
            self.error(
                codes::QUANTIFIER,
                text!(
                    "`∃ ${index} ∈ …`: its body does not depend on ${index}; write the body with ${index}, or without the quantifier",
                    index = var
                ),
            );
            return (Val::lit(0.0), None);
        };
        let (mut v, idx) = self.op(
            id,
            parent,
            "TtTensorAny",
            vec![("TotSingle", Arg::Expr(body)), ("TotParameter", Arg::Param("ReductionDim".into(), dim as f64))],
        );
        v.axes = self.axes_of_sum(var, body);
        (v, idx)
    }

    fn sum(&mut self, var: &str, body: &ExprAst, id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let res = (|| {
            if let ExprAst::Binary {
                op: BinOp::Mul | BinOp::Dot,
                left,
                right,
                ..
            } = body
            {
                let (la, ra) = (self.axes_of(left), self.axes_of(right));
                if la == [var] && ra == [var] {
                    return self.op(
                        id,
                        parent,
                        "TtVectorDot",
                        vec![("TotLeft", Arg::Expr(left)), ("TotRight", Arg::Expr(right))],
                    );
                }
                if la.len() == 2 && la[1] == var && ra == [var] {
                    return self.op(
                        id,
                        parent,
                        "TtMatrixProduct",
                        vec![("TotLeft", Arg::Expr(left)), ("TotRight", Arg::Expr(right))],
                    );
                }
            }
            let axes = self.axes_of(body);
            let Some(dim) = axes.iter().position(|a| a == var) else {
                self.error(
                    codes::FREE_INDEX,
                    text!(
                        "`Σ_{${index} ∈ …}`: no element of its expression is at the index ${index}, so there is nothing to sum over it",
                        index = var
                    ),
                );
                return (Val::lit(0.0), None);
            };
            self.op(
                id,
                parent,
                "TtTensorSum",
                vec![
                    ("TotSingle", Arg::Expr(body)),
                    ("TotParameter", Arg::Param("ReductionDim".into(), dim as f64)),
                ],
            )
        })();
        let (mut v, idx) = res;
        v.axes = self.axes_of_sum(var, body);
        (v, idx)
    }

    /// `Σ_{(i, j) ∈ E} e` and `Σ_{j : (i, j) ∈ E} e` (Language.md 8.10), with `axis` the tuple axis of `E(i,j)`, the last
    /// of the frames.
    fn tuple_sum(&mut self, axis: &str, summed: &[String], body: &ExprAst, id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let own = self.axes_of(body);
        let on_axis = own.iter().any(|a| a == axis);
        if !on_axis && !own.iter().any(|a| covers(axis, a)) {
            self.error(
                codes::FREE_INDEX,
                text!(
                    "`Σ_{${index} ∈ …}`: no element of its expression is at the index ${index}, so there is nothing to sum over it",
                    index = summed.first().cloned().unwrap_or_else(|| tuple_letters(axis).join(","))
                ),
            );
            return (Val::lit(0.0), None);
        }
        self.check_shared_index(&own);
        let kept = kept_components(axis, summed);
        if kept.is_empty() && on_axis {
            return self.sum(axis, body, id, parent);
        }
        let axes = self.axes_of_tuple_sum(axis, summed, body);
        // the tuples first, then the other axes of the expression
        let mut target = vec![axis.to_string()];
        target.extend(axes[kept.len()..].iter().cloned());
        let steps = alignment(&own, &target, false);
        let single = if steps.is_empty() { Arg::Expr(body) } else { Arg::Aligned(body, steps) };
        let (mut v, idx) = if kept.is_empty() {
            self.op(
                id,
                parent,
                "TtTensorSum",
                vec![("TotSingle", single), ("TotParameter", Arg::Param("ReductionDim".into(), 0.0))],
            )
        } else {
            let mut args = vec![("TotSingle", single), ("TotIndex", Arg::Fixed(self.tuples_operand(axis)))];
            args.extend(kept.iter().map(|k| ("TotParameter", Arg::Param("TupleAxis".into(), *k as f64))));
            let mark = self.out.len();
            let vals = self.operand_values(id, args);
            let over = match self.d().syms.get(tuple_set_of(axis)).map(|s| s.kind.clone()) {
                Some(Kind::Tuples { over, .. }) => kept.iter().map(|k| over[*k].clone()).collect(),
                _ => Vec::new(),
            };
            let mut shape = self.dims(&over);
            shape.extend(vals[0].1.shape.iter().skip(1).cloned());
            self.finish_op(mark, id, parent, "TtTupleSum", vals, shape)
        };
        v.axes = axes;
        (v, idx)
    }

    /// `K \ b` with K over the pairs of `set`, a sparse matrix (Language.md 8.10).
    fn sparse_solve<'e>(
        &mut self,
        set: &str,
        mut args: Vec<(&'static str, Arg<'e>)>,
        id: &str,
        parent: Option<&str>,
    ) -> (Val, Option<usize>) {
        let over = self.tuples_over(set);
        let sizes = self.dims(&over);
        let pairs = Val {
            opd: Opd::Tensor(self.d().syms.get(set).map(|s| s.id.clone()).unwrap_or_default()),
            shape: self.dims(&[set.to_string()]),
            axes: Vec::new(),
        };
        args.push(("TotIndex", Arg::Fixed(pairs)));
        let mark = self.out.len();
        let vals = self.operand_values(id, args);
        let b = vals.iter().find(|(r, _)| *r == "TotRight").map(|(_, v)| v.shape.clone()).unwrap_or_default();
        let differ = |x: &Dim, y: &Dim| x.size() >= 0 && y.size() >= 0 && x.size() != y.size();
        let problem = match (sizes.as_slice(), b.as_slice()) {
            ([rows, columns], _) if differ(rows, columns) => Some(text!(
                "`${set}` gives a matrix of ${rows} × ${cols}: a sparse system is square",
                set,
                rows = rows.size(),
                cols = columns.size()
            )),
            ([rows, _], [r] | [r, _]) if differ(rows, r) => Some(text!(
                "`\\` needs as many rows on both sides: A has ${rows}, B ${b_rows}",
                rows = rows.size(),
                b_rows = r.size()
            )),
            ([_, _], [_] | [_, _]) => None,
            ([_, _], _) => Some(text!("the right side of `\\` is a vector or a matrix")),
            _ => Some(text!("a sparse matrix is over a set of pairs: `${set}` is of tuples of ${count}", set, count = sizes.len())),
        };
        if let Some(problem) = problem {
            self.error(codes::SHAPE_MISMATCH, problem);
        }
        let shape = sizes.get(1).into_iter().chain(b.get(1)).cloned().collect();
        self.finish_op(mark, id, parent, "TtTensorSolve", vals, shape)
    }

    /// The axis of a set.
    fn set_dim(&self, set: &str) -> Option<Dim> {
        match self.d().syms.get(set).map(|s| &s.kind) {
            Some(Kind::Set { type_id, members, free, .. }) => Some(Dim::S {
                label: set.to_string(),
                type_id: type_id.clone(),
                size: if *free { -1 } else { members.len() as i64 },
                group: None,
            }),
            _ => None,
        }
    }

    /// The sets of the components of a tuple set.
    fn tuples_over(&self, set: &str) -> Vec<String> {
        match self.d().syms.get(set).map(|s| &s.kind) {
            Some(Kind::Tuples { over, .. }) => over.clone(),
            _ => Vec::new(),
        }
    }

    /// The axes of a sum over tuples: the indices it keeps, in the order of the tuple, then the others of its
    /// expression. The tuple axis is the last of the frames.
    fn axes_of_tuple_sum(&self, axis: &str, summed: &[String], body: &ExprAst) -> Vec<String> {
        let letters = tuple_letters(axis);
        kept_components(axis, summed)
            .into_iter()
            .map(|k| letters[k].to_string())
            .chain(self.axes_of(body).into_iter().filter(|a| a != axis && !covers(axis, a)))
            .collect()
    }

    /// The axis of `tuple ∈ set`, `E(i,j)`; `None` when they do not match, which `walk_indices` tells.
    fn tuple_axis(&self, set: &ExprAst, tuple: &[String]) -> Option<String> {
        let ExprAst::Ident { name, .. } = set else { return None };
        match self.d().syms.get(name).map(|s| &s.kind) {
            Some(Kind::Tuples { over, .. }) if !tuple.is_empty() && over.len() == tuple.len() => {
                Some(tuple_axis(name, tuple))
            }
            _ => None,
        }
    }

    /// The tuple set of an axis, as an operand.
    fn tuples_operand(&mut self, axis: &str) -> Val {
        let set = tuple_set_of(axis).to_string();
        Val {
            opd: Opd::Tensor(self.d().syms.get(&set).map(|s| s.id.clone()).unwrap_or_default()),
            shape: self.dims(&[set]),
            axes: Vec::new(),
        }
    }

    /// M032: data over two tuple sets with an index in common, in one element-wise expression.
    fn check_shared_index(&mut self, axes: &[String]) {
        for (n, a) in axes.iter().enumerate() {
            for b in &axes[n + 1..] {
                if let Some(shared) = tuple_letters(a).into_iter().find(|l| covers(b, l)) {
                    self.error(
                        codes::TUPLE_SET,
                        text!(
                            "elements over ${left} and over ${right} with the index ${index} in common are in one product or sum: take the ones that do not depend on the summed index out of it",
                            left = tuple_set_of(a),
                            right = tuple_set_of(b),
                            index = shared
                        ),
                    );
                    return;
                }
            }
        }
    }

    /// A relation under `∀ (i, j) ∈ E` is one per tuple: an operation that does not work element by element keeps its
    /// indices from being read at the tuples (M032).
    fn check_tuple_relation(&mut self, relation: &ExprAst, tuples: &[String]) {
        if tuples.is_empty() {
            return;
        }
        let axes = self.axes_of(relation);
        self.check_shared_index(&axes);
        let mut names = Vec::new();
        idents_of(relation, &mut names);
        for t in tuples {
            let used = names.iter().any(|n| {
                self.index_notation(n)
                    .is_some_and(|(_, axes)| axes.iter().flatten().any(|i| covers(t, i)))
            });
            if used && !axes.contains(t) {
                self.error(
                    codes::TUPLE_SET,
                    text!(
                        "this relation under `∀ (${indices}) ∈ ${set}` has no translation: only comparisons of elements, with ∧ and ∨ between them",
                        indices = tuple_letters(t).join(", "),
                        set = tuple_set_of(t)
                    ),
                );
            }
        }
    }

    /// `x[k]`, `A[i, j]` with one scalar index for each axis (data: an index of the unknowns is checked before).
    fn scalar_index(&self, target: &ExprAst, indices: &[IndexSlice]) -> bool {
        !indices.is_empty()
            && indices.iter().all(|i| i.end.is_none() && !i.whole && self.shape_of(&i.start).is_empty())
            && self.shape_of(target).len() == indices.len()
    }

    fn axes_of_sum(&self, var: &str, body: &ExprAst) -> Vec<String> {
        self.axes_of(body).into_iter().filter(|a| a != var).collect()
    }

    /// The axes of `a_ij` in index notation: an index, or the tuple axis of data over a tuple set.
    fn axes_of_name(&self, raw: &str) -> Vec<String> {
        let Some((base, indices)) = self.index_notation(raw) else {
            return Vec::new();
        };
        self.d().syms[&base]
            .shape
            .iter()
            .zip(indices)
            .map(|(d, i)| match d {
                Dim::T { label, .. } => tuple_axis(label, &i),
                _ => i.concat(),
            })
            .collect()
    }

    /// `a_ij` as index notation: the symbol `a` and the indices of each axis, single letters: one, or those of a tuple
    /// for an axis over a tuple set.
    fn index_notation(&self, raw: &str) -> Option<(String, Vec<Vec<String>>)> {
        let name = self.subst(raw);
        if self.d().syms.contains_key(&name) {
            return None;
        }
        let mut cut = name.len();
        while let Some(k) = name[..cut].rfind('_') {
            let base = &name[..k];
            let suffix: String = name[k + 1..]
                .chars()
                .filter(|c| !matches!(c, '{' | '}' | ','))
                .collect();
            if let Some(s) = self.d().syms.get(base)
                && !suffix.is_empty()
                && s.shape.iter().map(Dim::arity).sum::<usize>() == suffix.chars().count()
                && suffix.chars().all(char::is_alphabetic)
            {
                let mut letters = suffix.chars().map(|c| c.to_string());
                let axes = s.shape.iter().map(|d| letters.by_ref().take(d.arity()).collect()).collect();
                return Some((base.to_string(), axes));
            }
            cut = k;
        }
        None
    }

    /// `x_{premium}`, the element of a vector indexed by a set: the vector and the member's `Enumeration`. A name
    /// that is not a member of a set with fixed members is M007 (1.3); the members of a set without members are
    /// known at the run, which checks them (E005).
    fn element_of_set(&self, name: &str) -> Option<Result<MemberAccess, (&'static str, Text)>> {
        let k = name.rfind('_')?;
        let (base, elem) = (&name[..k], name[k + 1..].trim_matches(|c| c == '{' || c == '}'));
        let sym = self.d().syms.get(base)?;
        let [Dim::S { label, .. }] = sym.shape.as_slice() else {
            return None;
        };
        let Kind::Set {
            type_id, members, free, ..
        } = &self.d().syms.get(label)?.kind
        else {
            return None;
        };
        if elem.is_empty() || elem.contains(',') {
            return None;
        }
        Some(if *free || members.iter().any(|m| m == elem) {
            Ok((
                base.to_string(),
                format!("{type_id}_{}", transliterate_ascii(elem)),
                *free,
            ))
        } else {
            Err((
                codes::INVALID_INDEX,
                text!(
                    "${symbol}_{${member}}: ${member} is not a member of ${set} (${members})",
                    symbol = base,
                    member = elem,
                    set = label,
                    members = members.join(", ")
                ),
            ))
        })
    }

    /// F1 (Language.md 5): every index of index notation in `e` is bound by an enclosing `Σ`/`Π` or by the line's
    /// `∀` (M017), only once (M018), and to the set of the axis it indexes (M019).
    fn check_indices(&mut self, e: &ExprAst, quantifier: Option<&QuantifierAst>, what: &Text) {
        let mut bound = Bindings::default();
        for q in quantifier.iter().flat_map(|q| q.binders()) {
            self.bind(&mut bound, &q.var, &q.tuple, &[], &q.set, q.span);
        }
        let from = self.diags.len();
        self.walk_indices(e, &mut bound, what);
        // one error per free index of the line, at its first use
        let mut seen = std::collections::HashSet::new();
        let mut k = from;
        while k < self.diags.len() {
            let d = &self.diags[k];
            if d.code == codes::FREE_INDEX && !seen.insert(d.message.clone()) {
                self.diags.remove(k);
            } else {
                k += 1;
            }
        }
    }

    /// The indices that `i ∈ I`, `(i, j) ∈ E` or `j : (i, j) ∈ E` binds (Language.md 5, 8.10).
    fn bind(&mut self, bound: &mut Bindings, var: &str, tuple: &[String], summed: &[String], set: &ExprAst, span: Span) {
        let name = match set {
            ExprAst::Ident { name, .. } => Some(name.clone()),
            _ => None,
        };
        let over = match name.as_ref().and_then(|n| self.d().syms.get(n)).map(|s| &s.kind) {
            Some(Kind::Tuples { over, .. }) => Some(over.clone()),
            _ => None,
        };
        let set_text = name.clone().unwrap_or_else(|| print_expr(set));
        let wrong = match (&over, tuple.is_empty()) {
            (None, true) => {
                self.bind_index(bound, var, name, span);
                return;
            }
            (None, false) => text!("${set} is not a tuple set: its members have one index, `i ∈ ${set}`", set = set_text),
            (Some(over), _) if over.len() != tuple.len() => text!(
                "${set} is a tuple set over ${sets}: its tuples have ${want} indices, `(i, j, …) ∈ ${set}`, not ${given}",
                set = set_text,
                sets = over.join(" × "),
                want = over.len(),
                given = tuple.len().max(1)
            ),
            (Some(over), _) => {
                if let Some(i) = summed.iter().find(|i| !tuple.contains(i)) {
                    text!(
                        "the summed index ${index} is not one of the tuple (${tuple}) of ${set}",
                        index = i,
                        tuple = tuple.join(", "),
                        set = set_text
                    )
                } else {
                    for (k, i) in tuple.iter().enumerate() {
                        if summed.is_empty() || summed.contains(i) {
                            self.bind_index(bound, i, Some(over[k].clone()), span);
                            continue;
                        }
                        let outside = bound.vars.iter().find(|b| &b.var == i).map(|b| b.set.clone());
                        match outside {
                            None => {
                                self.diags.push(Diagnostic::new(
                                    codes::TUPLE_SET,
                                    self.file,
                                    span,
                                    text!(
                                        "the index ${index} of (${tuple}) ∈ ${set} is not summed and nothing outside binds it: put it before the `:`, or add ∀ ${index} ∈ ${over}",
                                        index = i,
                                        tuple = tuple.join(", "),
                                        set = set_text.clone(),
                                        over = over[k].clone()
                                    ),
                                ));
                                // one error for the binder, none for its uses
                                bound.vars.push(Bound { var: i.clone(), set: None, span });
                            }
                            Some(Some(s)) if s != over[k] => self.diags.push(Diagnostic::new(
                                codes::INDEX_AXIS_MISMATCH,
                                self.file,
                                span,
                                text!(
                                    "${symbol}: axis ${axis} is indexed by ${axis_set}, not by ${set}",
                                    symbol = set_text.clone(),
                                    axis = k + 1,
                                    axis_set = over[k].clone(),
                                    set = s
                                ),
                            )),
                            _ => {}
                        }
                    }
                    bound.tuples.push(tuple_axis(&set_text, tuple));
                    return;
                }
            }
        };
        self.diags.push(Diagnostic::new(codes::TUPLE_SET, self.file, span, wrong));
        // bound all the same, to no set: one error for the binder, none for its uses
        for i in std::iter::once(var).filter(|v| !v.is_empty()).chain(tuple.iter().map(String::as_str)) {
            if !bound.vars.iter().any(|b| b.var == i) {
                bound.vars.push(Bound { var: i.to_string(), set: None, span });
            }
        }
        bound.tuples.push(String::new());
    }

    fn bind_index(&mut self, bound: &mut Bindings, var: &str, set: Option<String>, span: Span) {
        if let Some(at) = bound.vars.iter().find(|b| b.var == var).map(|b| b.span) {
            let msg = text!("index ${index} already bound at line ${line}, column ${column}", index = var, line = at.line, column = at.col);
            self.diags
                .push(Diagnostic::new(codes::INDEX_BOUND_TWICE, self.file, span, msg));
        }
        bound.vars.push(Bound {
            var: var.to_string(),
            set,
            span,
        });
    }

    fn walk_indices(&mut self, e: &ExprAst, bound: &mut Bindings, what: &Text) {
        match e {
            ExprAst::Ident { name, span } => {
                let Some((base, axes)) = self.index_notation(name) else {
                    return;
                };
                let sets: Vec<Option<String>> = self.d().syms[&base]
                    .shape
                    .iter()
                    .map(|d| match d {
                        Dim::S { label, .. } => Some(label.clone()),
                        _ => None,
                    })
                    .collect();
                for (k, group) in axes.iter().enumerate() {
                    // data over a tuple set: at the tuple bound, no other (Language.md 8.10)
                    if let Dim::T { label, .. } = &self.d().syms[&base].shape[k]
                        && group.iter().all(|i| bound.vars.iter().any(|b| &b.var == i))
                    {
                        let label = label.clone();
                        // an empty name: a binder already refused
                        if !bound.tuples.iter().any(|t| t.is_empty() || *t == tuple_axis(&label, group)) {
                            let msg = text!(
                                "${symbol} has values at the tuples of ${set} only, and no `(${tuple}) ∈ ${set}` is bound here: that tuple may not be in ${set}",
                                symbol = base,
                                set = label,
                                tuple = group.join(", ")
                            );
                            self.diags.push(Diagnostic::new(codes::TUPLE_SET, self.file, *span, msg));
                            return;
                        }
                        continue;
                    }
                    for ax in group {
                    match bound.vars.iter().rev().find(|b| &b.var == ax).map(|b| b.set.clone()) {
                        None => {
                            let msg = text!(
                                "index ${index} not bound ${where}: add ∀ ${index} ∈ … or Σ_{${index}∈…}",
                                index = ax,
                                where = @what.clone()
                            );
                            self.diags
                                .push(Diagnostic::new(codes::FREE_INDEX, self.file, *span, msg));
                        }
                        Some(Some(set)) => {
                            if let (None, Dim::N(n)) = (&sets[k], &self.d().syms[&base].shape[k])
                                && let Some(Kind::Set { members, free: false, .. }) = self.d().syms.get(&set).map(|s| &s.kind)
                                && *n > 0
                                && (members.len() as i64 != *n
                                    || members.iter().all(|m| m.parse::<i64>().is_ok())
                                        && (1..=*n).any(|i| !members.contains(&i.to_string())))
                            {
                                let msg = text!(
                                    "${symbol}: axis ${axis} has ${length} positions, and the members of ${set} are {${members}}: declare the axis over the set, `ℝ^${set}`, or use the numbers of the positions",
                                    symbol = base,
                                    axis = k + 1,
                                    length = n,
                                    members = members.join(", "),
                                    set
                                );
                                self.diags
                                    .push(Diagnostic::new(codes::INDEX_AXIS_MISMATCH, self.file, *span, msg));
                                return;
                            }
                            if let Some(axis_set) = &sets[k]
                                && *axis_set != set
                            {
                                let msg = text!(
                                    "${symbol}: axis ${axis} is indexed by ${axis_set}, not by ${set}",
                                    symbol = base,
                                    axis = k + 1,
                                    axis_set,
                                    set
                                );
                                self.diags
                                    .push(Diagnostic::new(codes::INDEX_AXIS_MISMATCH, self.file, *span, msg));
                                // one error per use: the first axis that does not match
                                return;
                            }
                        }
                        Some(None) => {}
                    }
                    }
                }
            }
            ExprAst::BigOp {
                var,
                tuple,
                summed,
                set,
                body,
                span,
                ..
            } => {
                self.walk_indices(set, bound, what);
                let (vars, tuples) = (bound.vars.len(), bound.tuples.len());
                self.bind(bound, var, tuple, summed, set, *span);
                self.walk_indices(body, bound, what);
                bound.vars.truncate(vars);
                bound.tuples.truncate(tuples);
            }
            ExprAst::Binary { left, right, .. } => {
                self.walk_indices(left, bound, what);
                self.walk_indices(right, bound, what);
            }
            ExprAst::Unary { expr, .. }
            | ExprAst::Postfix { expr, .. }
            | ExprAst::Norm { expr, .. }
            | ExprAst::Abs { expr, .. }
            | ExprAst::Sqrt { expr, .. } => self.walk_indices(expr, bound, what),
            ExprAst::Tuple { items, .. } | ExprAst::SetLit { items, .. } | ExprAst::OrderedLit { items, .. } => {
                for i in items {
                    self.walk_indices(i, bound, what);
                }
            }
            ExprAst::MatrixLit { rows, .. } => {
                for i in rows.iter().flatten() {
                    self.walk_indices(i, bound, what);
                }
            }
            ExprAst::Interval { low, high, .. } => {
                self.walk_indices(low, bound, what);
                self.walk_indices(high, bound, what);
            }
            ExprAst::Call {
                data_args, role_args, ..
            } => {
                for a in data_args.iter().chain(role_args) {
                    self.walk_indices(&a.value, bound, what);
                }
            }
            ExprAst::Index { target, .. } => self.walk_indices(target, bound, what),
            ExprAst::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.walk_indices(cond, bound, what);
                self.walk_indices(then_branch, bound, what);
                self.walk_indices(else_branch, bound, what);
            }
            ExprAst::Number { .. } | ExprAst::StringLit { .. } => {}
        }
    }

    /// The bounds that the relations of `e` give to an integer unknown alone: `1 ≤ q ≤ 8`, `0 ≤ x`, `x ≤ H`, `x = 3`
    /// (the other side free of unknowns). Recorded in `int_bounds`.
    fn note_bounds(&mut self, e: &ExprAst) {
        let ExprAst::Binary { op, left, right, .. } = e else {
            return;
        };
        if !is_relation(*op) {
            return;
        }
        // a chain `a ≤ x ≤ b`: its two relations
        if let ExprAst::Binary {
            op: lop, right: mid, ..
        } = left.as_ref()
            && is_relation(*lop)
        {
            self.note_bounds(left);
            let second = ExprAst::Binary {
                op: *op,
                left: mid.clone(),
                right: right.clone(),
                span: e.span(),
            };
            self.note_bounds(&second);
            return;
        }
        let unknowns = self.d().unknowns.clone();
        let free = |x: &ExprAst| {
            let mut names = Vec::new();
            idents_of(x, &mut names);
            names.iter().all(|n| !unknowns.contains(n))
        };
        let alone = |x: &ExprAst| match x {
            ExprAst::Ident { name, .. } if unknowns.contains(name) => Some(name.clone()),
            _ => None,
        };
        // (unknown, gives a lower bound, gives an upper bound)
        let found = match (alone(left), alone(right)) {
            (Some(n), None) if free(right) => match op {
                BinOp::Le | BinOp::Lt => Some((n, false, true)),
                BinOp::Ge | BinOp::Gt => Some((n, true, false)),
                BinOp::Eq => Some((n, true, true)),
                _ => None,
            },
            (None, Some(n)) if free(left) => match op {
                BinOp::Le | BinOp::Lt => Some((n, true, false)),
                BinOp::Ge | BinOp::Gt => Some((n, false, true)),
                BinOp::Eq => Some((n, true, true)),
                _ => None,
            },
            _ => None,
        };
        if let Some((n, lo, hi)) = found
            && let Some(b) = self.dm().int_bounds.iter_mut().find(|b| b.0 == n)
        {
            b.1 |= lo;
            b.2 |= hi;
        }
    }

    /// The index variables naming the axes of an expression in index notation.
    fn axes_of(&self, e: &ExprAst) -> Vec<String> {
        if let Some(product) = self.as_product(e) {
            return self.axes_of(&product);
        }
        if self.form_shape(e).is_some() {
            return Vec::new();
        }
        if let Some((_, f, _, args)) = self.application(e) {
            if !f.of_scalars {
                return Vec::new();
            }
            return args.iter().fold(Vec::new(), |acc, a| self.merged(&acc, &self.axes_of(a)));
        }
        match e {
            ExprAst::Ident { name, .. } => {
                self.axes_of_name(name)
            }
            // in the order of its terms, as `add_terms` puts them
            ExprAst::Binary { op: BinOp::Add, .. } => {
                let mut terms = Vec::new();
                flatten_add(e, &mut terms);
                terms
                    .iter()
                    .fold(Vec::new(), |acc, t| self.merged(&acc, &self.axes_of(t)))
            }
            ExprAst::Binary { op, left, right, .. } if is_relation(*op) => {
                self.relation_axes(&self.axes_of(left), &self.axes_of(right))
            }
            ExprAst::Binary { left, right, .. } => self.merged(&self.axes_of(left), &self.axes_of(right)),
            // a function applied element by element: `exp(x_{ij})`, `maximum(a_i, b_i)`
            ExprAst::Call {
                callee,
                data_args,
                role_args,
                ..
            } if role_args.is_empty()
                && self.vocab.transformation(callee).is_some_and(|t| {
                    ELEMENT_WISE.contains(&t.enum_id.as_str()) || in_order_roles(&t.enum_id).is_some()
                }) =>
            {
                data_args
                    .iter()
                    .fold(Vec::new(), |acc, a| self.merged(&acc, &self.axes_of(&a.value)))
            }
            ExprAst::Unary { expr, .. } | ExprAst::Sqrt { expr, .. } | ExprAst::Abs { expr, .. } => self.axes_of(expr),
            ExprAst::SetLit { items, .. } | ExprAst::Tuple { items, .. } if items.len() == 1 => self.axes_of(&items[0]),
            ExprAst::BigOp {
                var,
                tuple,
                summed,
                set,
                body,
                ..
            } => {
                if tuple.is_empty() {
                    return self.axes_of_sum(var, body);
                }
                let Some(axis) = self.tuple_axis(set, tuple) else {
                    return Vec::new();
                };
                self.frames.borrow_mut().push((axis.clone(), false));
                let axes = self.axes_of_tuple_sum(&axis, summed, body);
                self.frames.borrow_mut().pop();
                axes
            }
            _ => Vec::new(),
        }
    }

    /// `e` with the identity `I` of the shape of `square`, where `I` is a term or a factor and the definition does not declare it.
    fn with_identity(&mut self, e: &ExprAst, square: &ExprAst) -> Option<ExprAst> {
        match e {
            ExprAst::Ident { name, span } => {
                let size = name.strip_prefix("I_").or((name == "I").then_some(""))?;
                if self.d().syms.contains_key(name) || self.d().syms.contains_key("I") {
                    return None;
                }
                if let (Ok(n), [Dim::N(k), _]) = (size.parse::<i64>(), self.shape_of(square).as_slice())
                    && n != *k
                {
                    self.span = *span;
                    self.error(
                        codes::SHAPE_MISMATCH,
                        text!(
                            "`${identity}` is added to `${matrix}` of ${rows} rows",
                            identity = name.clone(),
                            matrix = print_expr(square),
                            rows = k.to_string()
                        ),
                    );
                }
                let arg = CallArg { name: None, value: square.clone(), span: *span };
                Some(ExprAst::Call { callee: IDENTITY.into(), subscript: None, data_args: vec![arg], role_args: Vec::new(), span: *span })
            }
            ExprAst::Binary { op: op @ (BinOp::Mul | BinOp::Dot | BinOp::Div), left, right, span } => {
                let (l, r) = match self.with_identity(left, square) {
                    Some(l) => (l, (**right).clone()),
                    None if *op != BinOp::Div => ((**left).clone(), self.with_identity(right, square)?),
                    None => return None,
                };
                Some(ExprAst::Binary { op: *op, left: Box::new(l), right: Box::new(r), span: *span })
            }
            ExprAst::Unary { op: UnOp::Neg, expr, span } => {
                Some(ExprAst::Unary { op: UnOp::Neg, expr: Box::new(self.with_identity(expr, square)?), span: *span })
            }
            ExprAst::Tuple { items, span } if items.len() == 1 => {
                Some(ExprAst::Tuple { items: vec![self.with_identity(&items[0], square)?], span: *span })
            }
            _ => None,
        }
    }

    /// Whether `e` is a square matrix: two axes of the same declared length, or over the same set (Language.md 2.5).
    fn is_square(&self, e: &ExprAst) -> bool {
        matches!(self.shape_of(e).as_slice(), [r, c] if r.same_axis(c) && *r != Dim::N(-1)) && self.axes_of(e).is_empty()
    }

    /// Creates the transformation `id` with these operands.
    fn op(&mut self, id: &str, parent: Option<&str>, ttype: &str, args: Vec<(&str, Arg<'_>)>) -> (Val, Option<usize>) {
        let mark = self.out.len();
        let vals = self.operand_values(id, args);
        let shape = self.result_shape(ttype, &vals);
        self.finish_op(mark, id, parent, ttype, vals, shape)
    }

    fn operand_values<'r>(&mut self, id: &str, args: Vec<(&'r str, Arg<'_>)>) -> Vec<(&'r str, Val)> {
        let mut vals = Vec::new();
        for (i, (role, arg)) in args.into_iter().enumerate() {
            let oid = format!("{id}_Op_{i}");
            let v = match arg {
                Arg::Expr(e) => self.leaf(e, &oid, id),
                Arg::Aligned(e, steps) => self.aligned(&steps, &oid, id, &mut |s, id, parent| s.leaf(e, id, parent)),
                Arg::Fixed(v) => v,
                Arg::Param(def, value) => self.parameter(&oid, &def, value),
                Arg::Named(def) => {
                    self.push(
                        "moqui.math.Parameter",
                        &oid,
                        vec![("parameterId", oid.clone()), ("parameterDefId", def)],
                    );
                    Val { opd: Opd::Param(oid.clone()), shape: Vec::new(), axes: vec!["#param".into()] }
                }
                Arg::Symbol(def, _, name) => self.symbol_parameter(&oid, &def, &name),
            };
            vals.push((role, v));
        }
        vals
    }

    /// Two arrays element by element whose axes, matched from the last, are over two different sets: an element of
    /// one set is not an element of the other, so the pairing by position is refused (Language.md 5, NotationPlan N1.6).
    fn same_sets(&mut self, l: &[Dim], r: &[Dim]) {
        // not a second error where the line has one already (an index against its axis, M019)
        if self.diags.iter().any(|d| d.line == self.span.line && d.file == self.file) {
            return;
        }
        for (a, b) in l.iter().rev().zip(r.iter().rev()) {
            if let (Dim::S { label: x, .. }, Dim::S { label: y, .. }) = (a, b)
                && x != y
            {
                self.error(
                    codes::SHAPE_MISMATCH,
                    text!(
                        "an array over `${left}` and one over `${right}` element by element: a member of `${left}` is not a member of `${right}`; declare both over the same set, or bind one set to the other",
                        left = x,
                        right = y
                    ),
                );
                return;
            }
        }
    }

    /// The symbols bound to the inputs of a component of the text against the sets those inputs are declared over, as
    /// [`Self::bound_sets`] does for a component of the database: a set of the definition is that set, a set the use
    /// leaves free (`o.A`) is the set of the first argument over it, and an argument over another set is M004
    /// (Language.md 5). The expansion drops the declaration of a bound input, so the formulas alone would not see it.
    fn bound_inputs(&mut self, c: &CompositionAst) {
        let mut set_of: HashMap<String, String> = HashMap::new();
        // an error already said in a formula copied for this occurrence is the same fault: said once
        let occurrence = c.occurrence.as_str();
        let composite = self.d().id.clone();
        let said = self.diags.iter().flat_map(|d| &d.notes).any(|n| {
            n.template.starts_with("in the occurrence ")
                && n.values.iter().any(|(k, v)| k == "composite" && matches!(v, math_text::Value::Plain(c) if *c == composite))
                && n.values.iter().any(|(k, v)| {
                    k == "occurrence"
                        && matches!(v, math_text::Value::Plain(o) if o == occurrence || o.starts_with(&format!("{occurrence}.")))
                })
        });
        if said {
            return;
        }
        for b in &c.bound {
            if self.diags.iter().any(|d| d.line == b.span.line && d.file == self.file) {
                continue;
            }
            let got = self.shape_of(&ExprAst::Ident { name: b.argument.clone(), span: b.span });
            for (axis, dim) in b.axes.iter().rev().zip(got.iter().rev()) {
                let Dim::S { label, .. } = dim else { continue };
                let want = if c.free.contains(axis) {
                    set_of.entry(axis.clone()).or_insert_with(|| label.clone()).clone()
                } else if let Some(Dim::S { label: set, .. }) = self.set_dim(axis) {
                    set
                } else {
                    continue;
                };
                if &want != label {
                    self.span = b.span;
                    self.error(
                        codes::SHAPE_MISMATCH,
                        text!(
                            "`${o}: ${x} = ${a}`: `${x}` is declared over `${want}` and `${a}` is over `${got}`: a member of `${got}` is not a member of `${want}`; declare `${a}` over `${want}`, or bind one set to the other",
                            o = c.occurrence.as_str(),
                            x = b.input.as_str(),
                            a = b.argument.as_str(),
                            want = want.as_str(),
                            got = label.as_str()
                        ),
                    );
                    break;
                }
            }
        }
    }

    fn finish_op(
        &mut self,
        mark: usize,
        id: &str,
        parent: Option<&str>,
        ttype: &str,
        vals: Vec<(&str, Val)>,
        shape: Vec<Dim>,
    ) -> (Val, Option<usize>) {
        let errors = self.diags.len();
        if matches!(ttype, "TtTensorAdd" | "TtTensorSub" | "TtTensorMul" | "TtTensorDiv")
            && let [(_, l), (_, r)] = vals.as_slice()
        {
            self.same_sets(&l.shape, &r.shape);
        } else if matches!(ttype, "TtMatrixProduct" | "TtRelationProduct" | "TtTensorSolve")
            && let [(_, l), (_, r)] = vals.as_slice()
            && !l.shape.is_empty()
            && !r.shape.is_empty()
        {
            // the axes a product sums over, or that a solve pairs: the last of the left and the first of a vector or
            // the next to last of a matrix on the right; the rows of A and of B in `A \ B`
            let (a, b) = match ttype {
                "TtTensorSolve" => (l.shape.first(), r.shape.first()),
                _ => (l.shape.last(), r.shape.get(r.shape.len().saturating_sub(2))),
            };
            if let (Some(Dim::S { label: x, .. }), Some(Dim::S { label: y, .. })) = (a, b)
                && x != y
                && !self.diags.iter().any(|d| d.line == self.span.line && d.file == self.file)
            {
                self.error(
                    codes::SHAPE_MISMATCH,
                    text!(
                        "a product or a solve pairs an axis over `${left}` with one over `${right}`: a member of `${left}` is not a member of `${right}`; declare both over the same set, or bind one set to the other",
                        left = x.as_str(),
                        right = y.as_str()
                    ),
                );
            }
        } else if ttype == "TtVectorDot"
            && let [(_, l), (_, r)] = vals.as_slice()
        {
            self.same_sets(&l.shape, &r.shape);
        } else if in_order_roles(ttype).is_some() || BOOLEAN_OPS.contains(&ttype) || ttype == "TtTensorPow" {
            // the other operations element by element (comparisons, ∧ ∨ ⊕, max, min, …): every array against the first
            let arrays: Vec<&Val> = vals.iter().map(|(_, v)| v).filter(|v| !v.shape.is_empty()).collect();
            for v in arrays.iter().skip(1) {
                self.same_sets(&arrays[0].shape, &v.shape);
            }
        }
        if self.boolean_types(ttype, &vals) {
            self.bools.insert(id.to_string());
        }
        match math_ir::complex::value(ttype, vals.iter().map(|(r, v)| (*r, self.is_complex(v)))) {
            Some(true) => {
                self.complexes.insert(id.to_string());
            }
            Some(false) => {}
            // not a second time for a number where a boolean is wanted
            None if self.diags.len() > errors => {}
            None => self.refuse_complex(ttype),
        }
        let mut a: Attrs = vec![("transformationId", id.into())];
        a.extend(parent.map(|p| ("parentTransformationId", p.to_string())));
        a.push(("transformationTypeEnumId", ttype.into()));
        let rec = IrRecord {
            entity: "moqui.math.Transformation".into(),
            attrs: a.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            id: id.into(),
            span: self.span,
        };
        // the transformation before its children, its operands after them
        self.out.insert(mark, rec);
        for (i, (role, v)) in vals.iter().enumerate() {
            self.place(id, i, role, v);
        }
        (
            Val {
                opd: Opd::Trans(id.into()),
                shape,
                axes: Vec::new(),
            },
            Some(mark),
        )
    }

    /// Whether the right side of `≔` is a boolean, read from its form before it is lowered (Language.md 8.4).
    fn is_bool_expr(&self, e: &ExprAst) -> bool {
        if let Some((_, f, None, _)) = self.application(e) {
            return f.trans.is_some_and(|t| self.bools.contains(&t));
        }
        match e {
            // a product of relations and a power of one are relations (Language.md 8.19)
            ExprAst::Binary { op: BinOp::Mul | BinOp::Dot, left, right, .. }
                if self.mul_type(left, right) == "TtRelationProduct" =>
            {
                true
            }
            ExprAst::Binary { op: BinOp::Pow, left, .. } if self.is_bool_relation(left) && self.is_square(left) => true,
            ExprAst::Binary { op, .. } => {
                (is_relation(*op) && !matches!(op, BinOp::PsdGe | BinOp::PsdLe | BinOp::In | BinOp::NotIn))
                    || matches!(op, BinOp::And | BinOp::Or)
            }
            ExprAst::Unary { op: UnOp::Not, .. } => true,
            // a quantifier is a boolean (Language.md 8.18)
            ExprAst::BigOp { op, .. } if op.is_quantifier() => true,
            ExprAst::Postfix { op: PostfixOp::Closure | PostfixOp::ReflexiveClosure, .. } => true,
            ExprAst::Postfix { op: PostfixOp::Transpose, expr, .. } => {
                matches!(self.shape_of(expr).len(), 1 | 2) && self.is_bool_expr(expr)
            }
            ExprAst::Ident { name, .. } => self.d().syms.get(name).and_then(|s| s.trans.as_ref()).is_some_and(|t| self.bools.contains(t)),
            ExprAst::Call { callee, data_args, .. } => {
                let Some(info) = self.vocab.transformation(callee) else {
                    return false;
                };
                match info.enum_id.as_str() {
                    "TtTensorLogicalAnd" | "TtTensorLogicalOr" | "TtTensorLogicalNot" | "TtTensorLogicalXor"
                    | "TtTensorIsNan" | "TtTensorIsInf" | "TtTensorAny" => true,
                    "TtTensorWhere" => data_args.get(1).is_some_and(|a| self.is_bool_expr(&a.value)),
                    t if t.starts_with("TtTensorBitwise") => {
                        data_args.first().is_some_and(|a| self.is_bool_expr(&a.value))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn refuse_complex(&mut self, operation: &str) {
        self.error(
            codes::COMPLEX_TYPE,
            text!(
                "${operation} takes real numbers, not complex ones: `real(z)`, `imag(z)` and `|z|` are the real numbers of a complex `z`",
                operation
            ),
        );
    }

    /// Whether a value is complex (Language.md 8.4, complex numbers).
    fn is_complex(&self, v: &Val) -> bool {
        match &v.opd {
            // a vector or a matrix is complex as a factor of a complex decomposition
            Opd::Trans(t) | Opd::Tensor(t) | Opd::Vector(t) | Opd::Matrix(t) => self.complexes.contains(t),
            _ => false,
        }
    }

    /// Whether the right side of `≔` is complex, read from its form before it is lowered (Language.md 8.4).
    fn is_complex_expr(&self, e: &ExprAst) -> bool {
        if is_complex_number(e) {
            return true;
        }
        if let Some((_, f, None, _)) = self.application(e) {
            return f.trans.is_some_and(|t| self.complexes.contains(&t));
        }
        if let Some(product) = self.as_product(e) {
            return self.is_complex_expr(&product);
        }
        match e {
            ExprAst::Ident { name, .. } => self.ident_base(name).is_some_and(|s| self.complexes.contains(&s.id)),
            ExprAst::Binary { op, left, right, .. } => {
                !is_relation(*op) && (self.is_complex_expr(left) || self.is_complex_expr(right))
            }
            ExprAst::Unary { expr, .. } | ExprAst::Postfix { expr, .. } | ExprAst::Sqrt { expr, .. } => self.is_complex_expr(expr),
            ExprAst::Index { target, .. } => self.is_complex_expr(target),
            ExprAst::SetLit { items, .. } | ExprAst::Tuple { items, .. } => items.iter().any(|i| self.is_complex_expr(i)),
            ExprAst::BigOp { body, .. } => self.is_complex_expr(body),
            ExprAst::Call { callee, data_args, .. } => {
                let ty = self.vocab.transformation(callee).map_or("", |i| i.enum_id.as_str());
                let complex = data_args.iter().any(|a| self.is_complex_expr(&a.value));
                math_ir::complex::value(ty, [("TotSingle", complex)]).unwrap_or(false)
            }
            _ => false,
        }
    }

    /// The symbol a name reads: itself, its base in index notation, or the one it transposes.
    fn ident_base(&self, raw: &str) -> Option<&Sym> {
        let syms = &self.d().syms;
        syms.get(&self.subst(raw))
            .or_else(|| syms.get(raw.strip_suffix('ᵀ')?))
            .or_else(|| syms.get(&self.index_notation(raw)?.0))
    }

    /// Whether a value is a boolean (Language.md 8.4, booleans).
    fn is_bool(&self, v: &Val) -> bool {
        match &v.opd {
            Opd::Trans(t) | Opd::Vector(t) | Opd::Matrix(t) | Opd::Tensor(t) => self.bools.contains(t),
            _ => false,
        }
    }

    /// Whether a value is a datum declared in 𝔹 (`let b ∈ 𝔹`, `let b ∈ 𝔹^A`): its elements 0 and 1 are numbers in
    /// arithmetic, as the binary unknowns of a problem, and booleans where the operation takes booleans (Language.md
    /// 8.4, 8.18).
    fn is_declared_bool(&self, v: &Val) -> bool {
        match &v.opd {
            Opd::Param(t) | Opd::Vector(t) | Opd::Matrix(t) | Opd::Tensor(t) => {
                self.d().syms.values().any(|s| s.trans.is_none() && &s.id == t && matches!(s.elem, Elem::Bool))
            }
            _ => false,
        }
    }

    /// The types of an operation's operands (`M030` when one is of the wrong type), and whether its value is a boolean
    /// (Language.md 8.4, booleans).
    fn boolean_types(&mut self, ttype: &str, vals: &[(&str, Val)]) -> bool {
        let types: Vec<(&str, bool)> = vals.iter().map(|(r, v)| (*r, self.is_bool(v))).collect();
        let lax: Vec<(&str, bool)> = vals.iter().map(|(r, v)| (*r, self.is_bool(v) || self.is_declared_bool(v))).collect();
        let numbers = |s: &mut Self| {
            if types.iter().any(|(_, b)| *b) {
                s.error(
                    codes::BOOLEAN_TYPE,
                    text!(
                        "${operation} takes numbers, not a boolean: `𝟙(m)` is the number of a boolean `m`",
                        operation = ttype
                    ),
                );
            }
        };
        let booleans = |s: &mut Self, of: &[(&str, bool)]| {
            if of.iter().any(|(_, b)| !*b) {
                s.error(
                    codes::BOOLEAN_TYPE,
                    text!(
                        "${operation} takes booleans, not a number: `x ≠ 0` is the boolean of a number `x`",
                        operation = ttype
                    ),
                );
            }
        };
        let alike = |s: &mut Self, of: &[(&str, bool)]| -> bool {
            let first = of.first().is_some_and(|(_, b)| *b);
            if of.iter().any(|(_, b)| *b != first) {
                s.error(
                    codes::BOOLEAN_TYPE,
                    text!(
                        "${operation} takes two booleans or two numbers, not one of each",
                        operation = ttype
                    ),
                );
            }
            first
        };
        match ttype {
            "TtTensorEq" | "TtTensorNe" | "TtTensorLt" | "TtTensorLe" | "TtTensorGt" | "TtTensorGe"
            | "TtTensorIsNan" | "TtTensorIsInf" => {
                numbers(self);
                true
            }
            "TtTensorLogicalAnd" | "TtTensorLogicalOr" | "TtTensorLogicalNot" | "TtTensorLogicalXor" => {
                booleans(self, &lax);
                true
            }
            "TtTensorBitwiseAnd" | "TtTensorBitwiseOr" | "TtTensorBitwiseXor" | "TtTensorBitwiseNot" => {
                alike(self, &types)
            }
            "TtTensorWhere" => {
                let (_, sides): (Vec<_>, Vec<_>) = types.iter().partition(|(r, _)| *r == "TotCondition");
                let (cond, _): (Vec<_>, Vec<_>) = lax.iter().partition(|(r, _)| *r == "TotCondition");
                booleans(self, &cond);
                alike(self, &sides)
            }
            "TtTensorIndicator" => {
                booleans(self, &lax);
                false
            }
            // the same elements on other axes keep their type
            "TtTensorPermute" | "TtTensorUnsqueeze" | "TtTupleSelect" | "TtFunctionValue" | "TtMatrixTranspose" => {
                types.first().is_some_and(|(_, b)| *b)
            }
            // the positions of the elements that are not 0, or true (2-bis d)
            "TtTensorNonzero" => false,
            // relations and subsets in 𝔹: booleans of the formula or 𝔹 data (Language.md 8.19)
            "TtRelationProduct" | "TtRelationClosure" | "TtRelationReflexiveClosure" => true,
            "TtTensorAny" => {
                let (single, _): (Vec<_>, Vec<_>) = types.iter().partition(|(r, _)| *r == "TotSingle");
                booleans(self, &single);
                true
            }
            // a clause reads its operands as a statement does (2-ter f)
            "TtAnd" | "TtOr" | "TtNot" | "TtMembership" => false,
            _ => {
                numbers(self);
                false
            }
        }
    }

    fn result_shape(&self, ttype: &str, vals: &[(&str, Val)]) -> Vec<Dim> {
        let first = vals.first().map(|(_, v)| v.shape.clone()).unwrap_or_default();
        match ttype {
            "TtMatrixProduct" | "TtRelationProduct" => {
                let l = &vals[0].1.shape;
                let r = &vals[1].1.shape;
                matmul_shape(l, r)
            }
            "TtRelationClosure" | "TtRelationReflexiveClosure" => first,
            // the axes the other way round, as [`Self::shape_of`] reads `Aᵀ`, `Aᴴ` and `A†`
            "TtMatrixTranspose" | "TtMatrixAdjoint" | "TtMatrixPseudoInverse" => first.into_iter().rev().collect(),
            "TtTensorAdd" | "TtTensorSub" | "TtTensorMul" | "TtTensorDiv" => {
                broadcast(&vals[0].1.shape, &vals[1].1.shape)
            }
            t if in_order_roles(t).is_some() || BOOLEAN_OPS.contains(&t) => {
                vals.iter().fold(Vec::new(), |acc, (_, v)| broadcast(&acc, &v.shape))
            }
            "TtFilter2D" => vals[1].1.shape.clone(),
            // `E[ids]`: a row of the table for each index, the axes of the indices then the rest of the table's
            "TtEmbedding" => [vals[1].1.shape.clone(), vals[0].1.shape.iter().skip(1).cloned().collect()].concat(),
            "TtTensorOuter" => [vals[0].1.shape.clone(), vals[1].1.shape.clone()].concat(),
            "TtVectorDot" | "TtNorm" | "TtTensorSum" | "TtTensorElement" | "TtTensorMax" | "TtTensorMin" | "TtMatrixDeterminant"
            | "TtMatrixTrace" => Vec::new(),
            // `(a, b, …)`: as many elements as the items hold, when they are all known
            "TtTensorConcat" => {
                let mut n = 0;
                for (_, v) in vals {
                    match v.shape.as_slice() {
                        [] => n += 1,
                        [Dim::N(k)] => n += k,
                        _ => return vec![Dim::N(-1)],
                    }
                }
                vec![Dim::N(n)]
            }
            _ => first,
        }
    }

    /// Writes operand `i` of `tid` (and the `Parameter` of a literal).
    fn place(&mut self, tid: &str, i: usize, role: &str, v: &Val) {
        let oid = format!("{tid}_Op_{i}");
        let opd = match &v.opd {
            Opd::Lit(x) => {
                self.push(
                    "moqui.math.Parameter",
                    &oid,
                    vec![
                        ("parameterId", oid.clone()),
                        ("parameterDefId", "PdGenericDecimal".into()),
                        ("numericValue", fmt_num(*x)),
                    ],
                );
                Opd::Param(oid.clone())
            }
            other => other.clone(),
        };
        let role = self.typed_role(role, &opd);
        self.operand_record(tid, i, &role, &opd);
    }

    fn operand_record(&mut self, tid: &str, i: usize, role: &str, opd: &Opd) {
        let (field, value) = match opd {
            Opd::Trans(x) => ("operandTransformationId", x),
            Opd::Param(x) => ("operandParameterId", x),
            Opd::Vector(x) => ("operandVectorId", x),
            Opd::Matrix(x) => ("operandMatrixId", x),
            Opd::Tensor(x) => ("operandTensorId", x),
            Opd::Enum(x) => ("operandEnumId", x),
            Opd::Lit(_) => unreachable!("literals are placed as parameters"),
        };
        self.push(
            "moqui.math.TransformationOperand",
            &format!("{tid}#{i}"),
            vec![
                ("transformationId", tid.into()),
                ("operandIndex", i.to_string()),
                ("operandTypeEnumId", role.into()),
                (field, value.clone()),
            ],
        );
    }

    /// A role takes its typed variant (`TotLeftMatrix`) when the operand is an array and the seed
    /// has one; its generic one otherwise (Language.md 8.4).
    fn typed_role(&self, role: &str, opd: &Opd) -> String {
        let mut base = role.to_string();
        if let Some(info) = self.vocab.enum_info(role)
            && let Some(p) = &info.parent_enum_id
        {
            for k in ["Matrix", "Vector", "Tensor"] {
                if role == format!("{p}{k}") {
                    base = p.clone();
                }
            }
        }
        let kind = match opd {
            Opd::Matrix(_) => "Matrix",
            Opd::Vector(_) => "Vector",
            Opd::Tensor(_) => "Tensor",
            _ => return base,
        };
        let typed = format!("{base}{kind}");
        if self.vocab.enum_info(&typed).is_some() {
            typed
        } else if base != role && self.vocab.enum_info(role).is_some() && role.ends_with(kind) {
            role.to_string()
        } else {
            base
        }
    }

    // ----------------------------------------------------------------- reshape, permute, slices

    /// A whole number known in the definition: a literal, a declared scalar, a loop variable, and `+`, `−` and
    /// products of them (`D+1`, `2D`).
    fn int_value(&self, e: &ExprAst) -> Option<i64> {
        let v = match e {
            ExprAst::Number { value, .. } => *value,
            ExprAst::Ident { name, .. } => {
                if let Some((_, v)) = self.loop_env.iter().find(|(var, _)| var == name) {
                    return Some(*v);
                }
                self.d().syms.get(&self.subst(name)).and_then(|s| s.value)?
            }
            ExprAst::Unary {
                op: UnOp::Neg, expr, ..
            } => return self.int_value(expr).map(|v| -v),
            ExprAst::Binary { op, left, right, .. } => {
                let (a, b) = (self.int_value(left)?, self.int_value(right)?);
                return match op {
                    BinOp::Add => Some(a + b),
                    BinOp::Sub => Some(a - b),
                    BinOp::Mul | BinOp::Dot => Some(a * b),
                    _ => None,
                };
            }
            ExprAst::SetLit { items, .. } | ExprAst::Tuple { items, .. } if items.len() == 1 => {
                return self.int_value(&items[0]);
            }
            _ => return None,
        };
        (v.fract() == 0.0).then_some(v as i64)
    }

    /// The axes of `permute(e; axes = (…))`, 0-based, when they are each axis once.
    fn permute_axes(&self, e: &ExprAst) -> Option<Vec<usize>> {
        let ExprAst::Call { role_args, .. } = e else { return None };
        let given = role_args.iter().find(|a| a.name.as_deref() == Some("axes"))?;
        let items: Vec<&ExprAst> = match &given.value {
            ExprAst::Tuple { items, .. } => items.iter().collect(),
            other => vec![other],
        };
        let axes: Vec<i64> = items.iter().map(|i| self.int_value(i)).collect::<Option<_>>()?;
        let n = axes.len() as i64;
        let mut sorted = axes.clone();
        sorted.sort();
        (sorted == (1..=n).collect::<Vec<_>>()).then(|| axes.iter().map(|a| (*a - 1) as usize).collect())
    }

    /// `reshape(e)` (the whole right side of a declared symbol's definition) and `permute(e; axes = (…))`.
    fn reshape_or_permute(&mut self, e: &ExprAst, id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let ExprAst::Call {
            callee,
            data_args,
            role_args,
            ..
        } = e
        else {
            unreachable!()
        };
        let Some(source) = data_args.iter().find(|a| a.name.is_none()) else {
            self.error(codes::SYNTAX_ERROR, text!("`${operation}` needs the tensor it changes", operation = callee));
            return (Val::lit(0.0), None);
        };
        if data_args.len() > 1 {
            self.error(
                codes::SECOND_DATA_ARGUMENT,
                text!("`${operation}` takes one data argument before `;`", operation = callee),
            );
        }
        if callee == "reshape" {
            let at = e as *const ExprAst as usize;
            let Some((_, shape)) = self.reshape.take().filter(|(p, _)| *p == at) else {
                self.error(
                    codes::RESHAPE_TARGET,
                    text!("`reshape(…)` is the whole right side of `s ≔ reshape(…)`, with `s` declared: its shape is that of `s`"),
                );
                return (Val::lit(0.0), None);
            };
            if let Some(other) = role_args.first() {
                self.span = other.span;
                self.error(codes::UNKNOWN_ROLE, text!("`reshape` takes no role or parameter: its shape is the declared one"));
            }
            let (mut v, idx) = self.op(id, parent, "TtTensorReshape", vec![("TotSingle", Arg::Expr(&source.value))]);
            v.shape = shape;
            return (v, idx);
        }
        let rank = self.shape_of(&source.value).len();
        let Some(axes) = self.permute_axes(e) else {
            let given = role_args
                .iter()
                .find(|a| a.name.as_deref() == Some("axes"))
                .map_or_else(|| "nothing".to_string(), |a| print_expr(&a.value));
            self.error(
                codes::PERMUTE_AXES,
                text!(
                    "`permute` takes `axes = (…)` with each axis from 1 to their number once, as `axes = (1, 3, 2, 4)`: given ${given}",
                    given
                ),
            );
            return (Val::lit(0.0), None);
        };
        if let Some(other) = role_args.iter().find(|a| a.name.as_deref() != Some("axes")) {
            self.span = other.span;
            self.error(codes::UNKNOWN_ROLE, text!("`permute` takes only `axes = (…)`"));
        }
        if rank > 0 && rank != axes.len() {
            self.error(
                codes::PERMUTE_AXES,
                text!(
                    "`permute` of `${source}`, which has ${rank} axes, takes ${rank} axes, not ${count}",
                    source = print_expr(&source.value),
                    rank,
                    count = axes.len()
                ),
            );
        }
        let mut args: Vec<(&str, Arg<'_>)> = vec![("TotSingle", Arg::Expr(&source.value))];
        args.extend(axes.iter().map(|a| ("TotParameter", Arg::Param("PermuteAxis".into(), *a as f64))));
        let source_shape = self.shape_of(&source.value);
        let (mut v, idx) = self.op(id, parent, "TtTensorPermute", args);
        if source_shape.len() == axes.len() {
            v.shape = axes.iter().map(|a| source_shape[*a].clone()).collect();
        }
        (v, idx)
    }

    /// The bounds of each axis of a tensor slice, 0-based with the end excluded; `None` for a whole axis or a bound
    /// not known in the definition.
    fn slice_bounds(&self, indices: &[IndexSlice]) -> Vec<Option<(i64, i64)>> {
        indices
            .iter()
            .map(|i| {
                if i.whole {
                    return None;
                }
                let start = self.int_value(&i.start)?;
                let end = match &i.end {
                    Some(e) => self.int_value(e)?,
                    None => start,
                };
                Some((index_base::one_to_zero(start), end))
            })
            .collect()
    }

    /// `x[:, :, a:b]`: `TtTensorSplit` with a `TensorSlice` (Language.md 8.4).
    fn slice(&mut self, target: &ExprAst, indices: &[IndexSlice], id: &str, parent: Option<&str>) -> (Val, Option<usize>) {
        let shape = self.shape_of(target);
        let bounds = self.slice_bounds(indices);
        let mut cuts = Vec::new();
        for (axis, (i, b)) in indices.iter().zip(&bounds).enumerate() {
            if i.whole {
                continue;
            }
            let Some((start, end)) = *b else {
                let bound = match &i.end {
                    Some(end) => format!("{}:{}", print_expr(&i.start), print_expr(end)),
                    None => print_expr(&i.start),
                };
                self.error(
                    codes::SLICE_BOUND,
                    text!("the bound `${bound}` of a slice is not a whole number known in the definition", bound),
                );
                continue;
            };
            let size = shape.get(axis).map_or(-1, Dim::size);
            if start < 0 || end <= start || (size >= 0 && end > size) {
                self.error(
                    codes::INVALID_INDEX,
                    text!(
                        "slice ${from}:${to} outside axis ${axis} of `${target}` (1 to ${size})",
                        from = start + 1,
                        to = end,
                        axis = axis + 1,
                        target = print_expr(target),
                        size
                    ),
                );
                continue;
            }
            cuts.push(format!("{{\"axis\":{axis},\"start\":{start},\"end\":{end}}}"));
        }
        let (mut v, idx) = self.op(id, parent, "TtTensorSplit", vec![("TotSingle", Arg::Expr(target))]);
        for (axis, b) in bounds.iter().enumerate() {
            if let (Some((start, end)), Some(d)) = (b, v.shape.get_mut(axis)) {
                *d = Dim::N(end - start);
            }
        }
        self.push(
            "moqui.math.TensorSlice",
            id,
            vec![
                ("transformationId", id.into()),
                ("sliceDefinitionJson", format!("[{}]", cuts.join(","))),
            ],
        );
        (v, idx)
    }

    // ----------------------------------------------------------------- shapes

    /// `c[a]` with one index that holds an unknown of the definition: an element, not a lookup of data ids.
    fn index_of_unknowns(&self, indices: &[IndexSlice]) -> bool {
        let [only] = indices else { return false };
        if only.end.is_some() || only.whole {
            return false;
        }
        let mut names = Vec::new();
        idents_of(&only.start, &mut names);
        names.iter().any(|n| self.d().unknowns.contains(n))
    }

    /// The outputs of `gated_delta_net`, of the shape of its values, or with `output = "state"` the state after the last
    /// token, `H_v × D × D` (Language.md 8.4, 2-bis e).
    #[inline(never)]
    fn delta_rule_shape(&self, shape: &[Dim], role_args: &[CallArg]) -> Vec<Dim> {
        let v = role_args.iter().find(|a| match (&a.name, &a.value) {
            (Some(n), _) => n == "value",
            (None, ExprAst::Ident { name, .. }) => crate::catalog::homonymy_base(name) == "V",
            _ => false,
        });
        let state = role_args
            .iter()
            .any(|a| a.name.as_deref() == Some("output") && matches!(&a.value, ExprAst::StringLit { value, .. } if value == "state"));
        let v = v.map(|a| self.shape_of(&a.value)).unwrap_or_else(|| shape.to_vec());
        match (state, v.as_slice()) {
            (true, [_, heads, width]) => vec![heads.clone(), width.clone(), width.clone()],
            _ => v,
        }
    }

    /// The states of every step of `lstm` and `gru`: x with its features replaced by the H columns of U (Language.md
    /// 8.4, 2-bis e). Apart from `shape_of`, which recurs: its frame stays small.
    #[inline(never)]
    fn recurrent_shape(&self, shape: &[Dim], role_args: &[CallArg]) -> Vec<Dim> {
        let u = role_args.iter().find(|a| match (&a.name, &a.value) {
            (Some(n), _) => n == "recurrent",
            (None, ExprAst::Ident { name, .. }) => crate::catalog::homonymy_base(name) == "U",
            _ => false,
        });
        let mut out = shape.to_vec();
        if let (Some(last), Some(u)) = (out.last_mut(), u.map(|a| self.shape_of(&a.value))) {
            *last = u.get(1).cloned().unwrap_or(Dim::N(-1));
        }
        out
    }

    fn shape_of(&self, e: &ExprAst) -> Vec<Dim> {
        if let Some(product) = self.as_product(e) {
            return self.shape_of(&product);
        }
        if let Some(shape) = self.form_shape(e) {
            return shape;
        }
        if let Some((_, f, _, args)) = self.application(e) {
            if !f.of_scalars {
                return f.shape;
            }
            return args.iter().fold(Vec::new(), |acc, a| broadcast(&acc, &self.shape_of(a)));
        }
        if let ExprAst::Call { callee, data_args, .. } = e
            && callee == "TtDerivative"
        {
            return data_args.first().map(|f| self.shape_of(&f.value)).unwrap_or_default();
        }
        if let ExprAst::Call { callee, data_args, .. } = e
            && is_array_derivative(callee)
        {
            let of = |k: usize| data_args.get(k).map(|a| self.shape_of(&a.value)).unwrap_or_default();
            return match callee.as_str() {
                "TtGradient" | "TtVjp" => of(1),
                "TtJvp" => of(0),
                "TtJacobian" => [of(0), of(1)].concat(),
                _ => [of(1), of(1)].concat(),
            };
        }
        if let ExprAst::Call { callee, data_args, .. } = e {
            match callee.as_str() {
                "integral" | "range_prod" | "det" | "tr" => return Vec::new(),
                "range_sum" => return data_args.first().map(|a| self.shape_of(&a.value)).unwrap_or_default(),
                "vector" => return vec![Dim::N(data_args.len() as i64)],
                _ => {}
            }
        }
        match e {
            ExprAst::Number { .. } => Vec::new(),
            ExprAst::Ident { name, .. } => {
                let n = self.subst(name);
                if let Some(s) = self.d().syms.get(&n) {
                    return s.shape.clone();
                }
                if let Some(base) = n.strip_suffix('ᵀ')
                    && let Some(s) = self.d().syms.get(base)
                {
                    let mut sh = s.shape.clone();
                    sh.reverse();
                    return sh;
                }
                Vec::new()
            }
            ExprAst::Binary { op, left, right, .. } => {
                let (l, r) = (self.shape_of(left), self.shape_of(right));
                match op {
                    BinOp::Mul => {
                        if l.is_empty() || r.is_empty() || !self.axes_of(e).is_empty() {
                            broadcast(&l, &r)
                        } else if l.len() == 1 && r.len() == 1 && self.mul_type(left, right) == "TtTensorOuter" {
                            [l, r].concat()
                        } else {
                            matmul_shape(&l, &r)
                        }
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Hadamard | BinOp::Div => broadcast(&l, &r),
                    BinOp::Conv => r,
                    // e^A has the axes of A
                    BinOp::Pow => broadcast(&l, &r),
                    // A \ B: A's columns, then B's (Language.md 8.4)
                    BinOp::Solve => {
                        let rows = match l.as_slice() {
                            [Dim::T { label, .. }] => self.tuples_over(label).get(1).and_then(|s| self.set_dim(s)),
                            _ => l.get(1).cloned(),
                        };
                        rows.into_iter().chain(r.get(1).cloned()).collect()
                    }
                    BinOp::Outer => [l, r].concat(),
                    BinOp::Cross => l,
                    // `2 · x` is each element times the number, as the record says
                    BinOp::Dot if l.is_empty() || r.is_empty() => broadcast(&l, &r),
                    // a comparison or a conjunction of values: element by element (Language.md 8.4, booleans)
                    BinOp::Eq | BinOp::Ne | BinOp::Le | BinOp::Ge | BinOp::Lt | BinOp::Gt | BinOp::And | BinOp::Or => {
                        broadcast(&l, &r)
                    }
                    _ => Vec::new(),
                }
            }
            ExprAst::Unary { op, expr, .. } => match op {
                UnOp::Nabla if self.shape_of(expr).is_empty() => {
                    vec![Dim::N(self.d().mesh_dim.unwrap_or(3))]
                }
                _ => self.shape_of(expr),
            },
            ExprAst::Postfix {
                op: PostfixOp::Transpose | PostfixOp::Adjoint,
                expr,
                ..
            } => {
                let mut s = self.shape_of(expr);
                s.reverse();
                s
            }
            ExprAst::Postfix {
                op: PostfixOp::PseudoInv,
                expr,
                ..
            } => {
                let mut s = self.shape_of(expr);
                s.reverse();
                s
            }
            ExprAst::Abs { expr, .. } if self.is_square(expr) => Vec::new(),
            ExprAst::Postfix { expr, .. } | ExprAst::Sqrt { expr, .. } | ExprAst::Abs { expr, .. } => {
                self.shape_of(expr)
            }
            ExprAst::SetLit { items, .. } | ExprAst::Tuple { items, .. } if items.len() == 1 => {
                self.shape_of(&items[0])
            }
            ExprAst::Tuple { items, .. } => {
                let mut n = 0;
                for i in items {
                    match self.shape_of(i).as_slice() {
                        [] => n += 1,
                        [Dim::N(k)] => n += k,
                        _ => return vec![Dim::N(-1)],
                    }
                }
                vec![Dim::N(n)]
            }
            ExprAst::Call {
                callee,
                data_args,
                role_args,
                ..
            } => {
                if let Some(Sym {
                    kind: Kind::Opaque { codomain, .. },
                    ..
                }) = self.d().syms.get(callee)
                {
                    return codomain.clone();
                }
                let given = |name: &str| {
                    role_args.iter().find(|a| a.name.as_deref() == Some(name)).and_then(|a| match &a.value {
                        ExprAst::Ident { name, .. } => self.d().syms.get(name).and_then(|s| s.value),
                        other => const_num(other),
                    })
                };
                let axis_args = (given("dim"), given("keepdim").is_some_and(|x| x != 0.0), given("k"));
                if callee == IDENTITY {
                    return data_args.first().map_or_else(Vec::new, |a| self.shape_of(&a.value));
                }
                // 2-bis d: arrays of numbers known in the definition, and grids
                match callee.as_str() {
                    "zeros" | "ones" | "full" => {
                        return self
                            .full_parts(callee, data_args, role_args)
                            .map(|(_, lengths)| lengths.into_iter().map(|n| Dim::N(n.unwrap_or(-1))).collect())
                            .unwrap_or_default();
                    }
                    "arange" => return vec![Dim::N(self.arange_parts(data_args, role_args).map_or(-1, |p| p.3))],
                    "meshgrid" => return self.grid_shape(data_args, role_args).0,
                    _ => {}
                }
                if matches!(callee.as_str(), "max" | "min") && role_args.is_empty() || callee == "div" {
                    return Vec::new();
                }
                let lookup = match callee.as_str() {
                    "max" => "amax",
                    "min" => "amin",
                    other => other,
                };
                if let Some(info) = self.vocab.transformation(lookup)
                    && let Some(first) = data_args.first()
                    && let Some(shape) = axis_shape(&info.enum_id, &self.shape_of(&first.value), axis_args)
                {
                    return shape;
                }
                if let Some(info) = self.vocab.transformation(callee)
                    && in_order_roles(&info.enum_id).is_some_and(|r| r.len() == data_args.len())
                {
                    return data_args.iter().fold(Vec::new(), |acc, a| broadcast(&acc, &self.shape_of(&a.value)));
                }
                let shape = data_args.first().map(|a| self.shape_of(&a.value)).unwrap_or_default();
                // 2-bis d: the indexing functions whose result is not of the shape of `x`
                let role = |name: &str| role_args.iter().find(|a| a.name.as_deref() == Some(name)).map(|a| &a.value);
                match callee.as_str() {
                    "gather" => return role("index").map(|e| self.shape_of(e)).unwrap_or_default(),
                    "nonzero" => return vec![Dim::N(-1), Dim::N(shape.len() as i64)],
                    // the states of every step: x with its features replaced by the H columns of U (2-bis e)
                    "lstm" | "gru" => return self.recurrent_shape(&shape, role_args),
                    "gated_delta_net" => return self.delta_rule_shape(&shape, role_args),
                    "index_select" => {
                        let mut out = shape.clone();
                        if let Some(axis) = given("dim").and_then(|d| axis_of(d, shape.len()))
                            && let Some(length) = role("index").and_then(|e| self.shape_of(e).first().cloned())
                        {
                            out[axis] = length;
                        }
                        return out;
                    }
                    _ => {}
                }
                // 2-bis d: `cat` along its axis, and the shape functions from their parameters as written
                if callee == "cat" {
                    let axis = axis_of(given("dim").unwrap_or(1.0), shape.len());
                    let mut out = shape.clone();
                    if let Some(axis) = axis {
                        let lengths: Option<i64> = data_args
                            .iter()
                            .map(|a| self.shape_of(&a.value).get(axis).map(Dim::size).filter(|n| *n >= 0))
                            .sum();
                        out[axis] = Dim::N(lengths.unwrap_or(-1));
                    }
                    return out;
                }
                if let Some(info) = self.vocab.transformation(callee) {
                    let rank = shape.len();
                    let list = |code: &str| -> Vec<i64> {
                        role_args
                            .iter()
                            .filter(|a| a.name.as_deref() == Some(code))
                            .flat_map(|a| match &a.value {
                                ExprAst::Tuple { items, .. } => items.iter().collect::<Vec<_>>(),
                                other => vec![other],
                            })
                            .filter_map(|i| self.int_value(i))
                            .collect()
                    };
                    let at = |d: i64, rank: usize| match axis_of(d as f64, rank) {
                        Some(_) if d < 0 => d,
                        Some(axis) => axis as i64,
                        None => d,
                    };
                    let values = |def: &str| -> Vec<i64> {
                        match def {
                            "SqueezeDim" => list("dim").into_iter().map(|d| at(d, rank)).collect(),
                            "UnsqueezeDim" => list("dim").into_iter().map(|d| at(d, rank + 1)).collect(),
                            "ExpandSize" => list("shape"),
                            "RepeatCount" => list("repeats"),
                            "FlipDim" => list("dims"),
                            "PadWidth" => list("pad"),
                            "ObservationDim" | "WindowsDim" => list("dim").into_iter().map(|d| at(d, rank)).collect(),
                            "WindowsLength" => list("length"),
                            "WindowsStep" => list("step"),
                            "MomentOrder" => list("order"),
                            "FourierDim" => list("dim").into_iter().map(|d| at(d, rank)).collect(),
                            "FourierLength" | "FrequenciesLength" | "SpectrumLength" => list("length"),
                            "SpectrumOverlap" => list("overlap"),
                            "AutocorrelationLags" => list("lags"),
                            _ => Vec::new(),
                        }
                    };
                    if let Ok(Some(out)) = shape_rule(callee, &info.enum_id, &shape, &values) {
                        return out;
                    }
                    if DISTRIBUTED.contains(&info.enum_id.as_str()) {
                        let parameters: Vec<&ExprAst> = match role("distribution") {
                            Some(ExprAst::Call { data_args, .. }) => data_args.iter().map(|a| &a.value).collect(),
                            _ => Vec::new(),
                        };
                        return self.distribution_shape(&info.enum_id, &shape, &list("shape"), &parameters);
                    }
                    let second = data_args.get(1).map(|a| self.shape_of(&a.value));
                    let mode = match role("mode") {
                        Some(ExprAst::StringLit { value, .. }) => STRING_CHOICES
                            .iter()
                            .find(|(t, _, _)| *t == info.enum_id)
                            .and_then(|(_, _, c)| c.iter().find(|(n, _)| n == value))
                            .map(|(_, k)| *k),
                        _ => None,
                    };
                    if let Ok(Some(out)) = matrix_rule(callee, &info.enum_id, &shape) {
                        return out;
                    }
                    if let Ok(Some(out)) = signal_rule(callee, &info.enum_id, &shape, second.as_deref(), mode, &values) {
                        return out;
                    }
                    // an interpolation, samples, patches, distances: the operands in order or by name, as their rule reads them
                    if SHAPED_BY_SAMPLING.contains(&info.enum_id.as_str()) || HYPOTHESIS_TESTS.contains(&info.enum_id.as_str()) || FILTERS.contains(&info.enum_id.as_str()) {
                        let order = sample_roles(&info.enum_id, data_args.len()).map_or(&["TotSingle", "TotRight"][..], |r| r.0);
                        let of = |r: &str| {
                            let named = match r {
                                "TotGrid" => role("grid"),
                                "TotKernel" => role("weight"),
                                "TotStart" => role("start"),
                                "TotGroups" => role("groups"),
                                "TotExpected" => role("expected"),
                                "TotRate" => role("rate"),
                                _ => None,
                            };
                            let at = order.iter().position(|o| *o == r).and_then(|i| data_args.get(i)).map(|a| &a.value);
                            at.or(named).map(|e| self.shape_of(e))
                        };
                        let numbers = |def: &str| -> Vec<f64> {
                            let code = match def {
                                "UpsampleSize" => "size",
                                "UpsampleScale" => "scale_factor",
                                "FoldKernelSize" => "kernel_size",
                                "FoldDilation" => "dilation",
                                "FoldPadding" => "padding",
                                "FoldStride" => "stride",
                                "FoldOutputSize" => "output_size",
                                "KMeansClusters" => "k",
                                "AnovaInteraction" => "interaction",
                                SAMPLES => return vec![data_args.len() as f64],
                                BAND => return vec![data_args.len().saturating_sub(1) as f64],
                                "FilterRipple" => "ripple",
                                ORDER => {
                                    let n = data_args.first().and_then(|a| self.int_value(&a.value));
                                    return n.map(|n| n as f64).into_iter().collect();
                                }
                                _ => return Vec::new(),
                            };
                            role_args
                                .iter()
                                .filter(|a| a.name.as_deref() == Some(code))
                                .flat_map(|a| match &a.value {
                                    ExprAst::Tuple { items, .. } => items.iter().collect::<Vec<_>>(),
                                    other => vec![other],
                                })
                                .filter_map(|i| const_num(i).or_else(|| self.int_value(i).map(|v| v as f64)))
                                .collect()
                        };
                        if let Ok(out) = sampling_rule(callee, &info.enum_id, &shape, &of, None, &numbers) {
                            return out;
                        }
                    }
                    let each = matches!(role("reduction"), Some(ExprAst::StringLit { value, .. }) if value == "none");
                    if let Ok(Some(out)) = loss_rule(callee, &info.enum_id, &shape, second.as_deref(), None, each) {
                        return out;
                    }
                    let edges = role("edges").map(|e| self.shape_of(e));
                    if let Ok(Some(out)) = statistic_rule(callee, &info.enum_id, &shape, edges.as_deref(), &values) {
                        return out;
                    }
                }
                if callee == "permute"
                    && let Some(axes) = self.permute_axes(e)
                    && axes.len() == shape.len()
                {
                    return axes.iter().map(|a| shape[*a].clone()).collect();
                }
                shape
            }
            ExprAst::Index { target, indices, .. } if is_tensor_slice(indices, self.shape_of(target).len()) => {
                let mut shape = self.shape_of(target);
                for (axis, b) in self.slice_bounds(indices).into_iter().enumerate() {
                    if let (Some((start, end)), Some(d)) = (b, shape.get_mut(axis)) {
                        *d = Dim::N(end - start);
                    }
                }
                shape
            }
            // `c[a]` at an index of the unknowns: one element (Language.md 8.4)
            ExprAst::Index { indices, .. } if self.index_of_unknowns(indices) => Vec::new(),
            ExprAst::Index { target, indices, .. } if self.scalar_index(target, indices) => Vec::new(),
            ExprAst::Index { target, indices, .. } if indices.len() == 1 && indices[0].end.is_none() => {
                let w = self.shape_of(target);
                let mut s = self.shape_of(&indices[0].start);
                s.extend(w.last().cloned());
                s
            }
            _ => Vec::new(),
        }
    }

    // ----------------------------------------------------------------- models

    /// The choices of a `PtEnumeration` setting: the enumerations of the type of its `defaultEnumId`, by `enumCode`.
    fn setting_choices(&self, def: &crate::vocab::ParamDef) -> Vec<(String, String)> {
        def.default_enum_id
            .as_deref()
            .and_then(|d| self.vocab.enum_info(d))
            .map(|d| {
                self.vocab
                    .enums_of_type(&d.enum_type_id)
                    .into_iter()
                    .map(|e| (e.enum_code.clone().unwrap_or_else(|| e.enum_id.clone()), e.enum_id.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// What is wrong with the value of setting `name`, if anything (Language.md 8.6).
    fn setting_value_problem(&self, name: &str, def: &crate::vocab::ParamDef, value: &SettingValue) -> Option<Text> {
        let name = name.to_string();
        if def.param_type_enum_id == "PtEnumeration" {
            let choices = self.setting_choices(def);
            let list = choices.iter().map(|c| c.0.as_str()).collect::<Vec<_>>().join(", ");
            return match value {
                SettingValue::Name(n) if choices.iter().any(|c| &c.0 == n) => None,
                SettingValue::Name(n) => Some(text!("the engine setting `${name}` takes one of ${choices}: given ${value}", name, choices = list, value = n.clone())),
                SettingValue::Number(v) => Some(text!("the engine setting `${name}` takes one of ${choices}: given ${value}", name, choices = list, value = fmt_num(*v))),
            };
        }
        if !matches!(def.param_type_enum_id.as_str(), "PtNumberInteger" | "PtNumberDecimal") {
            return Some(text!("the engine setting `${name}` does not take a number", name));
        }
        let v = match value {
            SettingValue::Number(v) => *v,
            SettingValue::Name(n) => {
                return Some(text!("the engine setting `${name}` takes a number: given ${value}", name, value = n.clone()));
            }
        };
        if def.param_type_enum_id == "PtNumberInteger" && v.fract() != 0.0 {
            Some(text!("the engine setting `${name}` takes a whole number: given ${value}", name, value = fmt_num(v)))
        } else if let Some(lo) = def.min_value.filter(|lo| v < *lo) {
            Some(text!("the engine setting `${name}` is ${value}, below its minimum ${min}", name, value = fmt_num(v), min = fmt_num(lo)))
        } else if let Some(hi) = def.max_value.filter(|hi| v > *hi) {
            Some(text!("the engine setting `${name}` is ${value}, above its maximum ${max}", name, value = fmt_num(v), max = fmt_num(hi)))
        } else {
            None
        }
    }

    /// M029: each setting of `with` is an engine setting of the model's engine, a number within its bounds or one of
    /// its choices.
    fn check_settings(&mut self, info: &ModelInfo) {
        let method = info.solving.as_deref().or_else(|| self.vocab.default_method()).unwrap_or_default().to_string();
        let method_engine = self.vocab.engine_of_method(&method).map(str::to_string);
        let method_trains = self
            .vocab
            .enum_info(&method)
            .is_some_and(|e| e.option_value.as_deref() == Some("training"));
        for (name, value, span) in &info.settings {
            let is_training_alias = crate::vocab::canonical_training_setting(name).is_some()
                && (method_trains || method_engine.as_deref().is_some_and(|e| self.vocab.engine_trains(e)));
            let problem = match self.vocab.parameter_def(name) {
                None => Some(text!("`${name}` is not an engine setting of the seed", name)),
                Some(def) => match setting_engine(self.vocab, def) {
                    None => Some(text!("`${name}` is not an engine setting: its class is not PcEngine nor under it", name)),
                    Some(engine) => self.setting_value_problem(name, def, value).or_else(|| match (engine, &method_engine) {
                        (Some(e), Some(me)) if &e != me && !is_training_alias => Some(text!(
                            "`${name}` is a setting of ${engine}, the method ${method} runs on ${method_engine}",
                            name,
                            engine = e,
                            method = method.clone(),
                            method_engine = me.clone()
                        )),
                        _ => None,
                    }),
                },
            };
            if let Some(msg) = problem {
                self.diags.push(Diagnostic::new(codes::SETTING, self.file, *span, msg));
            }
        }
        // F3: detect conflicts between shared Engine* training settings and historical LibTorch* aliases
        for (name, _, span) in &info.settings {
            if let Some(alias) = crate::vocab::training_setting_alias(name)
                && info.settings.iter().any(|(n, _, _)| n == alias)
            {
                self.diags.push(Diagnostic::new(
                    codes::SETTING,
                    self.file,
                    *span,
                    text!("`${name}` and its alias `${alias}` cannot both be set on the same model", name, alias),
                ));
            }
        }
    }

    fn model(&mut self, m: &ModelAst) {
        self.span = m.span;
        let mut info = if let Some(base) = self.models.get(&m.target) {
            base.clone()
        } else if self.defs.contains_key(&m.target) {
            ModelInfo {
                def: m.target.clone(),
                ..Default::default()
            }
        } else {
            self.error(
                codes::UNDECLARED_SYMBOL,
                format!("`{}` is neither a definition nor a model", m.target),
            );
            return;
        };
        if let Some(s) = &m.solving_method {
            info.solving = self.enum_name("MathModelSolvingMethod", s);
            info.over = None;
        }
        // a setting kept from the copied model is checked at this model's line
        for s in info.settings.iter_mut() {
            s.2 = m.span;
        }
        let mut given: Vec<&str> = Vec::new();
        for (name, v, span) in &m.settings {
            if given.contains(&name.as_str()) {
                self.diags.push(Diagnostic::new(
                    codes::SETTING,
                    self.file,
                    *span,
                    text!("the engine setting `${name}` is given twice", name),
                ));
                continue;
            }
            given.push(name);
            info.settings.retain(|(n, _, _)| n != name);
            info.settings.push((name.clone(), v.clone(), *span));
        }
        self.check_settings(&info);
        let def = self.defs.get(&info.def).cloned().expect("definition");
        PI_DECLARED.with(|d| d.set(def.syms.contains_key("π") || def.syms.contains_key("pi")));
        IM_DECLARED.with(|d| d.set(def.syms.contains_key("im")));
        if let Some((set, span)) = &m.over {
            let trains = info
                .solving
                .as_deref()
                .and_then(|method| self.vocab.enum_info(method))
                .is_some_and(|method| method.option_value.as_deref() == Some("training"));
            let is_set = matches!(def.syms.get(set).map(|s| &s.kind), Some(Kind::Set { .. }));
            let axis_of = |s: &Sym| s.trans.is_none() && s.shape.iter().any(|d| matches!(d, Dim::S { label, .. } if label == set));
            let has_data = def.syms.iter().any(|(n, s)| !def.unknowns.contains(n) && axis_of(s));
            let in_unknown = def.unknowns.iter().any(|n| def.syms.get(n).is_some_and(axis_of));
            let problem = if !trains {
                Some(text!("`over ${set}` requires a training method", set))
            } else if !is_set {
                Some(text!("`${set}` after `over` is not a set of the definition", set))
            } else if !has_data || in_unknown {
                Some(text!("`over ${set}`: the examples are an axis of the data and of no unknown", set))
            } else {
                None
            };
            match problem {
                Some(msg) => self.diags.push(Diagnostic::new(codes::TRAINING, self.file, *span, msg)),
                None => info.over = Some(set.clone()),
            }
        }
        // M020: a CP solver takes finite domains only, so every integer unknown needs both bounds
        // the methods of the CP engine: ConstraintProgramming, and the engine named as the method (`solved by Pumpkin`)
        let cp = info.solving.as_deref().is_some_and(|m| {
            m == "MmsmConstraintProgramming" || self.vocab.engine_of_method(m) == Some("MmsmPumpkin")
        });
        if cp {
            for (n, lo, hi, span) in &def.int_bounds {
                if !(*lo && *hi) {
                    let missing = match (lo, hi) {
                        (false, false) => "a lower and an upper bound",
                        (false, true) => "a lower bound",
                        _ => "an upper bound",
                    };
                    let msg = text!(
                        "the integer unknown `${name}` lacks ${missing}: a constraint model (ConstraintProgramming) wants them finite, for instance `0 ≤ ${name} ≤ H` in the subscript or a constraint on `${name}` alone",
                        name = n,
                        missing = @text!(missing)
                    );
                    self.diags
                        .push(Diagnostic::new(codes::CP_UNBOUNDED, self.file, *span, msg));
                }
            }
        }
        for inst in &m.instances {
            match inst {
                InstanceAst::Where { bindings, span } => {
                    self.span = *span;
                    for b in bindings {
                        self.binding(&def, b, &mut info.values);
                    }
                }
                InstanceAst::WhereIn {
                    dir,
                    verified_by,
                    loads,
                    span,
                } => {
                    self.span = *span;
                    // M009: data are under data-root; a path that could leave it is refused here, before the run
                    for p in std::iter::once(dir.as_str()).chain(verified_by.iter().map(String::as_str)) {
                        if escapes_data_root(p) {
                            self.error(
                                codes::PATH_OUTSIDE_ROOT,
                                text!("path `${path}` outside data-root: use a relative path without `..`", path = p),
                            );
                        }
                    }
                    for line in loads {
                        for (_, f, name) in &line.loads {
                            if f.ends_with(".safetensors") != name.is_some() {
                                self.span = line.span;
                                self.error(
                                    codes::SAFETENSORS_NAME,
                                    if name.is_some() {
                                        text!(
                                            "`${file}` is not a .safetensors file: a tensor name in brackets is only for one",
                                            file = f
                                        )
                                    } else {
                                        text!(
                                            "`${file}` holds several tensors: name the one to load, as `\"${file}\"[\"name\"]`",
                                            file = f
                                        )
                                    },
                                );
                            }
                            if escapes_data_root(f) {
                                self.span = line.span;
                                self.error(
                                    codes::PATH_OUTSIDE_ROOT,
                                    text!("path `${path}` outside data-root: use a relative path without `..`", path = f),
                                );
                            }
                        }
                    }
                    self.span = *span;
                    let key = verified_by.as_ref().map(|v| format!("{dir}{v}"));
                    let mut plain = Vec::new();
                    let mut family = Vec::new();
                    for line in loads {
                        if let Some((s, ..)) = line.loads.iter().find(|(s, ..)| def.syms.contains_key(s) && s.contains("⁽ˡ")) {
                            self.span = line.span;
                            self.error(codes::UNORDERED_FORALL, family_data(s));
                            continue;
                        }
                        for (s, f, n) in line.loads.iter().filter(|(_, f, _)| !escapes_data_root(f)) {
                            if line.quantifier.is_some() && s.contains('⁽') {
                                family.push((s.clone(), f.clone(), n.clone(), line.quantifier.clone()));
                            } else {
                                plain.push((s.clone(), f.clone(), n.clone()));
                            }
                        }
                    }
                    for (s, f, name) in plain {
                        set_value(
                            &mut info.values,
                            s,
                            Value::Load {
                                location: format!("{dir}{f}"),
                                manifest: key.clone(),
                                name,
                            },
                        );
                    }
                    if let Some((_, _, _, Some(q))) = family.first() {
                        let values = match def.syms.get(&match &q.set {
                            ExprAst::Ident { name, .. } => name.clone(),
                            _ => String::new(),
                        }) {
                            Some(Sym {
                                kind: Kind::Set { members, .. },
                                ..
                            }) => members.iter().filter_map(|m| m.parse::<i64>().ok()).collect(),
                            _ => Vec::new(),
                        };
                        for v in values {
                            for (s, f, n, _) in &family {
                                let sym = s.replace("⁽ˡ⁾", &format!("⁽{}⁾", superscript(v)));
                                let of = |t: &str| t.replace("{ℓ}", &v.to_string()).replace("{l}", &v.to_string());
                                set_value(
                                    &mut info.values,
                                    sym,
                                    Value::Load {
                                        location: format!("{dir}{}", of(f)),
                                        manifest: key.clone(),
                                        name: n.as_deref().map(of),
                                    },
                                );
                            }
                        }
                    }
                }
                InstanceAst::StartingFrom { bindings, span } => {
                    self.span = *span;
                    for b in bindings {
                        let start = match (const_num(&b.value), &b.value) {
                            (Some(v), _) => Some(Ok(v)),
                            (None, ExprAst::Ident { name, .. })
                                if def.syms.get(name).is_some_and(|s| {
                                    matches!(s.kind, Kind::Scalar | Kind::Vector | Kind::Matrix | Kind::Tensor)
                                }) && !def.unknowns.contains(name)
                                    && b.targets.iter().all(|t| def.unknowns.contains(t)) =>
                            {
                                Some(Err(name.clone()))
                            }
                            _ => None,
                        };
                        match start {
                            Some(start) => {
                                for t in &b.targets {
                                    info.start.retain(|(n, _)| n != t);
                                    info.start.push((t.clone(), start.clone()));
                                }
                            }
                            None => {
                                let names = b.targets.join(", ");
                                self.diags.push(Diagnostic::new(
                                    codes::TRAINING,
                                    self.file,
                                    b.span,
                                    text!("`starting from ${names}` takes a number or, for an unknown, a symbol of the definition that has a value", names),
                                ));
                            }
                        }
                    }
                }
            }
        }
        self.emit_model(&m.name, &def, &info);
        self.ir_models.push(m.name.clone());
        self.models.insert(m.name.clone(), info);
    }

    fn binding(&mut self, def: &DefInfo, b: &BindingAst, values: &mut Vec<(String, Value)>) {
        self.span = b.span;
        if let Some(t) = b.targets.iter().find(|t| t.contains("⁽ˡ") && def.syms.contains_key(*t)) {
            self.error(codes::UNORDERED_FORALL, family_data(t));
            return;
        }
        // (a, b) = (1, 2)
        if b.targets.len() > 1 {
            if let ExprAst::Tuple { items, .. } = &b.value {
                for (t, e) in b.targets.iter().zip(items) {
                    if let Some(v) = const_num(e) {
                        set_value(values, t.clone(), Value::Num(v));
                    }
                }
            }
            return;
        }
        let target = &b.targets[0];
        let Some(sym) = def.syms.get(target) else {
            self.error(
                codes::UNDECLARED_SYMBOL,
                format!("`{target}` is not declared in `{}`", def.id),
            );
            return;
        };
        match (&sym.kind, &b.value) {
            // the object of a role: the id of a CategoryObject, read at the run (Language.md 11.17)
            (Kind::Object, ExprAst::StringLit { value, .. }) => {
                set_value(values, target.clone(), Value::Object(value.clone()));
            }
            (Kind::Object, _) => self.error(
                codes::OBJECT_INPUT,
                text!("`${role}` is a role: give the id of its CategoryObject, `${role} = \"…\"`", role = target),
            ),
            (Kind::Set { free: false, .. } | Kind::Tuples { free: false, .. }, _) => self.error(
                codes::FIXED_SET_REDEFINED,
                text!("`${set}` has fixed members in the definition: the where does not change them", set = target),
            ),
            (
                Kind::Set { free: true, .. },
                ExprAst::SetLit { items, .. } | ExprAst::Tuple { items, .. } | ExprAst::OrderedLit { items, .. },
            ) => {
                let mut members: Vec<String> = Vec::new();
                for e in items {
                    let m = match e {
                        ExprAst::Ident { name, .. } => name.clone(),
                        ExprAst::Number { unit: None, .. } => print_expr(e),
                        _ => {
                            self.error(
                                codes::SYNTAX_ERROR,
                                text!("`${set}`: `${member}` is not a member name", set = target, member = print_expr(e)),
                            );
                            return;
                        }
                    };
                    if members.contains(&m) {
                        self.error(codes::DUPLICATE_SYMBOL, text!("${set}: ${member} repeated", set = target, member = m));
                        return;
                    }
                    members.push(m);
                }
                // `where J = ∅`: the model's group with no members, a binding (Language.md 8.18, B0.1)
                set_value(values, target.clone(), Value::Set(members));
            }
            (Kind::Tuples { over, .. }, e) => {
                let mut sets = Vec::new();
                for s in over {
                    match members_of(def, values, s) {
                        Some(m) => sets.push(m),
                        None => {
                            self.error(
                                codes::SET_WITHOUT_MEMBERS,
                                text!(
                                    "`${name}` is over ${set}, whose members this where does not give: write `${set} = {…}` before `${name}`",
                                    name = target,
                                    set = s
                                ),
                            );
                            return;
                        }
                    }
                }
                if let Some(tuples) = self.read_tuples(target, over, &sets, e) {
                    set_value(values, target.clone(), Value::Tuples(tuples));
                }
            }
            (Kind::Set { .. }, _) => self.error(
                codes::SYNTAX_ERROR,
                text!("`${set}` is a set: its members go in braces, `${set} = {a, b}`", set = target),
            ),
            (Kind::Box { low, high }, e) => {
                let mut factors = Vec::new();
                flatten_cross(e, &mut factors);
                for (k, f) in factors.iter().enumerate() {
                    if let ExprAst::Interval { low: l, high: h, .. } = f {
                        if let (Some(n), Some(v)) = (low.get(k), const_num(l)) {
                            set_value(values, n.clone(), Value::Num(v));
                        }
                        if let (Some(n), Some(v)) = (high.get(k), const_num(h)) {
                            set_value(values, n.clone(), Value::Num(v));
                        }
                    }
                }
            }
            (Kind::Scalar, e) => match const_num(e) {
                Some(v) => set_value(values, target.clone(), Value::Num(v)),
                None => self.error(codes::SYNTAX_ERROR, format!("`{target}` needs a number")),
            },
            // one complex number, as an array of one
            (_, e) if matches!(e, ExprAst::Tuple { .. } | ExprAst::MatrixLit { .. })
                || sym.elem == Elem::Complex && const_complex(e).is_some() =>
            {
                let items: Vec<&ExprAst> = match &b.value {
                    ExprAst::MatrixLit { rows, .. } => rows.iter().flatten().collect(),
                    ExprAst::Tuple { items, .. } => items.iter().collect(),
                    e => vec![e],
                };
                let complex = sym.elem == Elem::Complex;
                // a value that is not a number is an error, never a 0
                // a set without members in the definition takes them from the same where
                let shape = model_shape(&sym.shape, values, None);
                if let Some(Dim::S { label, .. } | Dim::T { label, .. }) =
                    shape.iter().find(|d| matches!(d, Dim::S { size: -1, .. } | Dim::T { size: -1, .. }))
                {
                    self.error(
                        codes::SET_WITHOUT_MEMBERS,
                        text!(
                            "`${name}` is over ${set}, whose members this where does not give: write `${set} = {…}` before `${name}`",
                            name = target,
                            set = label
                        ),
                    );
                    return;
                }
                match items
                    .iter()
                    .map(|e| const_complex(e).filter(|z| complex || z.1 == 0.0 && !is_complex_number(e)).ok_or_else(|| print_expr(e)))
                    .collect::<Result<Vec<(f64, f64)>, _>>()
                {
                    // M004: as many values as the shape has elements, never truncated or wrapped round
                    Ok(v)
                        if shape.iter().all(|d| d.size() >= 0)
                            && shape.iter().map(|d| d.size()).product::<i64>() != v.len() as i64 =>
                    {
                        let dims: Vec<String> = shape.iter().map(|d| d.size().to_string()).collect();
                        let want: i64 = shape.iter().map(|d| d.size()).product();
                        self.span = b.span;
                        self.error(
                            codes::SHAPE_MISMATCH,
                            text!(
                                "`${name}` has ${given} values but its shape [${shape}] wants ${want}",
                                name = target,
                                given = v.len(),
                                shape = dims.join(", "),
                                want
                            ),
                        );
                    }
                    Ok(v) if complex => {
                        let (re, im) = v.into_iter().unzip();
                        set_value(values, target.clone(), Value::Complex(re, im));
                    }
                    Ok(v) => set_value(values, target.clone(), Value::Array(v.into_iter().map(|z| z.0).collect())),
                    Err(bad) => self.error(codes::SYNTAX_ERROR, text!("`${name}`: `${value}` is not a number", name = target, value = bad)),
                }
            }
            _ => self.error(
                codes::SYNTAX_ERROR,
                format!("`{target}` has a value the translator does not map"),
            ),
        }
    }

    fn emit_model(&mut self, name: &str, def: &DefInfo, info: &ModelInfo) {
        let mut a: Attrs = vec![("mathModelId", name.into()), ("mathModelDefId", def.id.clone())];
        a.extend(info.solving.clone().map(|s| ("solvingMethodEnumId", s)));
        self.push("moqui.math.MathModel", name, a);
        // the engine settings of `with` (Language.md 8.6)
        for (def_id, v, _) in &info.settings {
            let pid = format!("{name}.{def_id}");
            let value = match v {
                SettingValue::Number(v) => ("numericValue", fmt_num(*v)),
                SettingValue::Name(n) => {
                    let id = self
                        .vocab
                        .parameter_def(def_id)
                        .map(|d| self.setting_choices(d))
                        .and_then(|c| c.into_iter().find(|c| &c.0 == n))
                        .map_or_else(|| n.clone(), |c| c.1);
                    ("parameterEnumId", id)
                }
            };
            self.push(
                "moqui.math.Parameter",
                &pid,
                vec![
                    ("parameterId", pid.clone()),
                    ("parameterDefId", def_id.clone()),
                    ("mathModelId", name.into()),
                    value,
                ],
            );
        }
        // S3: each set of the model is a group of members, reached through the space ℝ^J it indexes
        let mut links: Vec<Link> = Vec::new();
        for set in &def.order {
            let Some(Sym {
                kind: Kind::Set {
                    type_id, members, free, ..
                },
                ..
            }) = def.syms.get(set)
            else {
                continue;
            };
            let members = if *free {
                match info.values.iter().find(|(n, _)| n == set) {
                    Some((_, Value::Set(m))) => m.clone(),
                    _ => continue,
                }
            } else {
                members.clone()
            };
            let group = format!("{name}_{}", transliterate_ascii(set));
            if *free {
                for m in &members {
                    let eid = def.member_id(type_id, m);
                    // the set's type is the universe of the members ever used: one record per member
                    if !self
                        .out
                        .iter()
                        .any(|r| r.entity == "moqui.basic.Enumeration" && r.id == eid)
                    {
                        self.push(
                            "moqui.basic.Enumeration",
                            &eid,
                            vec![
                                ("enumId", eid.clone()),
                                ("enumTypeId", type_id.clone()),
                                ("enumCode", m.clone()),
                                ("description", m.clone()),
                            ],
                        );
                    }
                }
            }
            self.push(
                "moqui.basic.Enumeration",
                &group,
                vec![
                    ("enumId", group.clone()),
                    ("enumTypeId", "EnumGroup".into()),
                    ("relatedEnumTypeId", type_id.clone()),
                    ("description", format!("{set} of {name}")),
                ],
            );
            for (k, m) in members.iter().enumerate() {
                let eid = def.member_id(type_id, m);
                self.push(
                    "moqui.basic.EnumGroupMember",
                    &format!("{group}#{eid}"),
                    vec![
                        ("enumGroupEnumId", group.clone()),
                        ("enumId", eid),
                        ("sequenceNum", (k + 1).to_string()),
                    ],
                );
            }
            self.push(
                "moqui.math.Vector",
                &group,
                vec![
                    ("vectorId", group.clone()),
                    ("symbol", set.clone()),
                    ("dimension", members.len().to_string()),
                    ("vectorSpaceEnumId", group.clone()),
                ],
            );
            links.push(Link::purposed("MmdtVector", "MmdpIndexSet", "vectorId", &group));
        }
        // the tuple sets of the model, after the sets they are over (Language.md 8.10)
        for set in &def.order {
            let Some(Sym {
                kind: Kind::Tuples { over, tuples, free },
                id: parent,
                ..
            }) = def.syms.get(set)
            else {
                continue;
            };
            let tuples = match info.values.iter().find(|(n, _)| n == set) {
                Some((_, Value::Tuples(t))) if *free => t,
                _ if *free => continue,
                _ => tuples,
            };
            // a model made from another can give other members to the sets: the tuples are checked again
            let mut sets = Vec::new();
            for (k, s) in over.iter().enumerate() {
                let members = members_of(def, &info.values, s).unwrap_or_default();
                if let Some(m) = tuples.iter().map(|t| &t[k]).find(|m| !members.contains(m)) {
                    self.not_a_member(set, m, s, &members);
                }
                sets.push(Dim::S {
                    label: s.clone(),
                    type_id: def.syms.get(s).map(|s| s.id.clone()).unwrap_or_default(),
                    size: members.len() as i64,
                    group: Some(format!("{name}_{}", transliterate_ascii(s))),
                });
            }
            let at = self.tuple_positions(over, tuples, &|s| members_of(def, &info.values, s).unwrap_or_default());
            if at.iter().any(|t| t.len() != over.len()) {
                continue;
            }
            let tid = format!("{name}_{}", transliterate_ascii(set));
            self.tuple_record(&tid, None, Some(parent), &sets, Some(&at));
            links.push(Link::purposed("MmdtTensor", "MmdpIndexSet", "tensorId", &tid));
        }

        for (sym_name, value) in &info.values {
            let Some(sym) = def.syms.get(sym_name) else { continue };
            match (value, &sym.kind) {
                (Value::Set(_) | Value::Tuples(_), _) => {}
                (Value::Object(object), Kind::Object) => {
                    let code = sym.code.clone().unwrap_or_default();
                    let pid = format!("{name}.{code}");
                    self.push(
                        "moqui.math.Parameter",
                        &pid,
                        vec![
                            ("parameterId", pid.clone()),
                            ("parameterDefId", sym.def_id.clone().unwrap_or_default()),
                            ("parameterAlias", sym_name.clone()),
                            ("mathModelId", name.into()),
                            ("categoryObjectId", object.clone()),
                        ],
                    );
                }
                (Value::Num(v), Kind::Scalar) => {
                    let code = sym.code.clone().unwrap_or_default();
                    let pid = format!("{name}.{code}");
                    let mut a: Attrs = vec![
                        ("parameterId", pid.clone()),
                        ("parameterDefId", sym.def_id.clone().unwrap_or_default()),
                        ("parameterAlias", sym_name.clone()),
                        ("mathModelId", name.into()),
                        ("numericValue", fmt_num(*v)),
                    ];
                    a.extend(sym.uom.clone().map(|u| ("parameterUomId", u)));
                    self.push("moqui.math.Parameter", &pid, a);
                }
                (v, kind) => {
                    let local = transliterate_ascii(&sym_name.replace('⁽', "_"));
                    let oid = format!("{name}_{local}");
                    let (dt, field) = data_field(kind);
                    match kind {
                        Kind::Vector => {
                            self.push(
                                "moqui.math.Vector",
                                &oid,
                                vec![
                                    ("vectorId", oid.clone()),
                                    ("parentVectorId", sym.id.clone()),
                                    ("dimension", sym.shape[0].size().to_string()),
                                ],
                            );
                            if let Value::Array(xs) = v {
                                self.vector_components(&oid, xs);
                            }
                        }
                        Kind::Matrix => {
                            let (r, c) = (sym.shape[0].size(), sym.shape[1].size());
                            let mut a: Attrs = vec![
                                ("matrixId", oid.clone()),
                                ("rows", r.to_string()),
                                ("cols", c.to_string()),
                                ("matrixTypeEnumId", "MtDense".into()),
                            ];
                            a.push(("parentMatrixId", sym.id.clone()));
                            self.push("moqui.math.Matrix", &oid, a);
                            if let Value::Array(xs) = v {
                                let rows: Vec<Vec<f64>> = xs.chunks(c.max(1) as usize).map(|r| r.to_vec()).collect();
                                self.matrix_components(&oid, &rows);
                            }
                        }
                        _ => {
                            // the model's own tensor: sizes and members from the model's groups
                            let shape = model_shape(&sym.shape, &info.values, Some(name));
                            self.tensor_record(&oid, None, &shape, sym.elem, Some(&sym.id));
                            if let Value::Array(xs) | Value::Complex(xs, _) = v {
                                self.tensor_elements(&oid, &shape, xs);
                            }
                            if let Value::Complex(_, im) = v {
                                self.imaginary_parts(im);
                            }
                        }
                    }
                    if let Value::Load { location, manifest, name } = v {
                        let (entity, cid_field, obj_field) = match kind {
                            Kind::Vector => ("moqui.math.VectorContent", "vectorContentId", "vectorId"),
                            Kind::Matrix => ("moqui.math.MatrixContent", "matrixContentId", "matrixId"),
                            _ => ("moqui.math.TensorContent", "tensorContentId", "tensorId"),
                        };
                        let ext = location.rsplit('.').next().unwrap_or_default();
                        let mut cap = ext.to_string();
                        if let Some(f) = cap.get_mut(0..1) {
                            f.make_ascii_uppercase();
                        }
                        let ctype = match ext {
                            "safetensors" => Some("TCntSafTen".to_string()),
                            // a boolean buffer of docs/BooleanBufferContract.md, for a symbol of 𝔹 only (BM5)
                            "bits" => {
                                if !matches!(sym.elem, Elem::Bool) {
                                    self.error(
                                        codes::SAFETENSORS_NAME,
                                        text!(
                                            "`${file}` is a boolean buffer: it is for a symbol of 𝔹, and `${symbol}` is not one",
                                            file = location,
                                            symbol = sym_name
                                        ),
                                    );
                                }
                                Some("TCntBoolBitmap".to_string())
                            }
                            _ => self.enum_name("TensorContentType", &cap),
                        };
                        let mut a: Attrs = vec![
                            (cid_field, oid.clone()),
                            (obj_field, oid.clone()),
                            ("contentLocation", location.clone()),
                        ];
                        a.extend(name.clone().map(|n| ("contentKey", n)));
                        a.extend(manifest.clone().map(|k| ("manifestLocation", k)));
                        if ext == "bits" {
                            a.push(("arrayEncodingEnumId", "TaeBoolPacked".to_string()));
                        }
                        a.extend(ctype.map(|c| ("contentTypeEnumId", c)));
                        self.push(entity, &oid, a);
                    }
                    links.push(Link::purposed(dt, "MmdpModelParams", field, &oid));
                }
            }
        }
        if !info.start.is_empty() {
            let vid = format!("{name}_InitialPoint");
            // the names of `starting from` that no `ẋ = …` differentiates: algebraic variables (Language.md 8.6)
            let is_state = |n: &str| {
                let (o, b) = crate::parser::split_time_derivative(n).unwrap_or((0, n.to_string()));
                def.states.iter().any(|(sb, so)| *sb == b && *so == o)
            };
            let algebraic: Vec<String> = if def.unknowns.is_empty() && !def.states.is_empty() {
                info.start.iter().map(|(n, _)| n.clone()).filter(|n| !is_state(n)).collect()
            } else {
                Vec::new()
            };
            for a in &algebraic {
                if !def.syms.contains_key(a) {
                    self.error(
                        codes::UNDECLARED_SYMBOL,
                        text!("`${name}` of `starting from` is neither a state nor a symbol of the definition", name = a.clone()),
                    );
                }
            }
            if !algebraic.is_empty() {
                let aid = format!("{name}_AlgebraicVars");
                let comps: Vec<Result<f64, String>> = algebraic.iter().map(|a| Err(a.clone())).collect();
                self.mixed_vector(&aid, "Algebraic Variables", None, &comps, None);
                links.push(Link::purposed("MmdtVector", "MmdpAlgebraicVars", "vectorId", &aid));
            }
            // over the unknowns; with none, over the ODE states in the order of their equations, then the
            // algebraic variables
            let keys: Vec<(String, usize)> = if def.unknowns.is_empty() {
                def.states.iter().cloned().chain(algebraic.iter().map(|a| (a.clone(), 0))).collect()
            } else {
                def.unknowns.iter().map(|u| (u.clone(), 0)).collect()
            };
            let comps: Vec<Result<f64, String>> = keys
                .iter()
                .map(|(u, o)| {
                    info.start
                        .iter()
                        .find(|(n, _)| {
                            crate::parser::split_time_derivative(n).unwrap_or((0, n.clone())) == (*o, u.clone())
                        })
                        .map_or_else(|| Err(u.clone()), |(_, v)| v.clone())
                })
                .collect();
            self.mixed_vector(&vid, "Initial Point", None, &comps, None);
            links.push(Link::purposed("MmdtVector", "MmdpInitialCondition", "vectorId", &vid));
        }
        // the examples of a training (Language.md 8.14)
        if let Some(Kind::Set { type_id, .. }) = info.over.as_ref().and_then(|s| def.syms.get(s)).map(|s| &s.kind) {
            links.push(Link::purposed("MmdtIndexType", "MmdpTrainingData", "indexEnumTypeId", type_id));
        }
        self.data_links("mathModelId", name, &links);
    }

    fn data_links(&mut self, owner: &'static str, name: &str, links: &[Link]) {
        let tag = if owner == "mathModelId" { "Data" } else { "DefData" };
        for (n, l) in links.iter().enumerate() {
            let did = format!("{name}_{tag}_{}", n + 1);
            let mut a: Attrs = vec![
                ("mathModelDataId", did.clone()),
                (owner, name.into()),
                ("sequenceNum", (n + 1).to_string()),
            ];
            a.extend(l.data_type.clone().map(|d| ("dataTypeEnumId", d)));
            a.extend(l.purpose.clone().map(|p| ("purposeEnumId", p)));
            if let Some(id) = &l.id {
                a.push((l.field, id.clone()));
                a.extend(self.repeated.get(&(l.field, id.clone())).map(|set| ("indexEnumTypeId", set.clone())));
            }
            a.extend(l.uom.clone().map(|u| ("uomId", u)));
            a.extend(l.space.clone().map(|t| ("transformationId", t)));
            a.extend(l.mesh_group.clone().map(|g| ("meshGroupId", g)));
            self.push("moqui.math.MathModelData", &did, a);
        }
    }

    // ----------------------------------------------------------------- graphs, categories

    fn graph(&mut self, g: &GraphAst) {
        self.span = g.span;
        let gid = g.name.clone();
        let mut a: Attrs = vec![("graphId", gid.clone())];
        a.extend(g.label.clone().map(|l| ("name", l)));
        let directed = g.edges.iter().filter(|e| e.directed).count();
        match g.edges.len() {
            0 => {}
            n if n == directed => a.push(("graphTypeEnumId", "GtDirected".into())),
            _ if directed == 0 => a.push(("graphTypeEnumId", "GtUndirected".into())),
            _ => a.push(("graphTypeEnumId", "GtMixed".into())),
        }
        if !g.edges.is_empty() && g.edges.iter().all(|e| e.weight.is_some()) {
            a.push(("isWeighted", "Y".into()));
        }
        self.push("moqui.math.Graph", &gid, a);
        let vid = |v: &str| format!("{gid}_{}", transliterate_ascii(v));
        let mut declared = HashSet::new();
        for (v, label, span) in &g.vertices {
            self.span = *span;
            let id = vid(v);
            if !declared.insert(id.clone()) {
                self.error(codes::DUPLICATE_SYMBOL, text!("${set}: ${member} repeated", set = "V", member = v));
                continue;
            }
            self.push(
                "moqui.math.GraphVertex",
                &id,
                vec![
                    ("graphVertexId", id.clone()),
                    ("graphId", gid.clone()),
                    ("label", label.clone().unwrap_or_else(|| v.clone())),
                ],
            );
        }
        let vertex = |lw: &mut Self, v: &String| {
            if !declared.contains(&vid(v)) {
                lw.error(codes::UNDECLARED_SYMBOL, text!("`${vertex}` is not a vertex of `${graph}`", vertex = v, graph = &gid));
            }
        };
        let mut joined = HashSet::new();
        for e in &g.edges {
            self.span = e.span;
            vertex(self, &e.from);
            vertex(self, &e.to);
            let id = format!(
                "{gid}_{}_{}_{}",
                transliterate_ascii(&e.from),
                transliterate_ascii(&e.label),
                transliterate_ascii(&e.to)
            );
            if !joined.insert(id.clone()) {
                self.error(
                    codes::DUPLICATE_SYMBOL,
                    text!(
                        "two edges `${label}` from `${from}` to `${to}`: parallel edges have different labels",
                        label = &e.label,
                        from = &e.from,
                        to = &e.to
                    ),
                );
            }
            let (kind, flag) = if e.directed { ("GetDirected", "Y") } else { ("GetUndirected", "N") };
            let mut edge = vec![
                ("graphEdgeId", id.clone()),
                ("graphId", gid.clone()),
                ("edgeTypeEnumId", kind.into()),
                ("fromVertexId", vid(&e.from)),
                ("toVertexId", vid(&e.to)),
                ("isDirected", flag.into()),
                ("label", e.label.clone()),
            ];
            edge.extend(e.weight.map(|w| ("weight", fmt_num(w))));
            self.push("moqui.math.GraphEdge", &id, edge);
        }
        let mut seen = HashSet::new();
        for (f, v, value, span) in &g.attributes {
            self.span = *span;
            vertex(self, v);
            let def_id = format!("{gid}_{}", transliterate_ascii(f));
            if seen.insert(f.clone()) {
                self.push(
                    "moqui.math.ParameterDef",
                    &def_id,
                    vec![
                        ("parameterDefId", def_id.clone()),
                        ("parameterTypeEnumId", "PtText".into()),
                        ("purposeEnumId", "PpMathModel".into()),
                        ("parameterCode", f.clone()),
                        ("parameterName", f.clone()),
                    ],
                );
            }
            let pid = format!("{}.{f}", vid(v));
            let text = match value {
                ExprAst::StringLit { value, .. } => value.clone(),
                other => print_expr(other),
            };
            self.push(
                "moqui.math.Parameter",
                &pid,
                vec![
                    ("parameterId", pid.clone()),
                    ("parameterDefId", def_id),
                    ("parameterAlias", f.clone()),
                    ("graphVertexId", vid(v)),
                    ("textValue", text),
                ],
            );
        }
    }

    fn category(&mut self, c: &CategoryAst) {
        self.span = c.span;
        let cid = c.name.clone();
        let ctype = self.enum_name("CategoryType", &c.cat_type);
        let mut a: Attrs = vec![("categoryId", cid.clone())];
        a.extend(c.label.clone().map(|l| ("categoryName", l)));
        a.extend(ctype.map(|t| ("categoryTypeEnumId", t)));
        self.push("moqui.math.ct.Category", &cid, a);
        let oid = |o: &str| format!("{cid}_{}", transliterate_ascii(o));
        for (o, label, span) in &c.objects {
            self.span = *span;
            let id = oid(o);
            let mut a: Attrs = vec![
                ("categoryObjectId", id.clone()),
                ("categoryId", cid.clone()),
                ("objectName", transliterate_ascii(o)),
                ("objectSymbol", o.clone()),
            ];
            a.extend(label.clone().map(|l| ("description", l)));
            self.push("moqui.math.ct.CategoryObject", &id, a);
        }
        for (p, factors, span) in &c.products {
            self.span = *span;
            let pid = oid(p);
            let pname = transliterate_ascii(p);
            self.push(
                "moqui.math.ct.CategoryObject",
                &pid,
                vec![
                    ("categoryObjectId", pid.clone()),
                    ("categoryId", cid.clone()),
                    ("objectName", pname.clone()),
                    ("objectSymbol", p.clone()),
                ],
            );
            let shape = format!("{pid}_Shape");
            self.push(
                "moqui.math.ct.Category",
                &shape,
                vec![
                    ("categoryId", shape.clone()),
                    ("categoryName", format!("{pname} product shape")),
                    ("categoryTypeEnumId", "CtDiscrete".into()),
                ],
            );
            for i in 0..factors.len() {
                let so = format!("{shape}_{i}");
                self.push(
                    "moqui.math.ct.CategoryObject",
                    &so,
                    vec![
                        ("categoryObjectId", so.clone()),
                        ("categoryId", shape.clone()),
                        ("objectName", i.to_string()),
                    ],
                );
            }
            let fid = format!("{pid}_Diagram");
            self.push(
                "moqui.math.ct.Functor",
                &fid,
                vec![
                    ("functorId", fid.clone()),
                    ("functorTypeEnumId", "FtDiagram".into()),
                    ("functorName", format!("{pname} product diagram")),
                    ("sourceCategoryId", shape.clone()),
                    ("targetCategoryId", cid.clone()),
                ],
            );
            for (i, f) in factors.iter().enumerate() {
                self.push(
                    "moqui.math.ct.FunctorObjectMapping",
                    &format!("{fid}#{i}"),
                    vec![
                        ("functorId", fid.clone()),
                        ("sourceObjectId", format!("{shape}_{i}")),
                        ("targetObjectId", oid(f)),
                    ],
                );
            }
            self.push(
                "moqui.math.ct.UniversalConstruction",
                &pid,
                vec![
                    ("universalConstructionId", pid.clone()),
                    ("categoryId", cid.clone()),
                    ("constructionTypeEnumId", "UcProduct".into()),
                    ("diagramFunctorId", fid.clone()),
                    ("universalObjectId", pid.clone()),
                ],
            );
        }
        let mut ends: HashMap<String, (String, String)> = HashMap::new();
        for (f, src, tgt, service, span) in &c.morphisms {
            self.span = *span;
            let id = oid(f);
            let mut a: Attrs = vec![
                ("morphismId", id.clone()),
                ("categoryId", cid.clone()),
                ("sourceObjectId", oid(src)),
                ("targetObjectId", oid(tgt)),
                ("morphismName", transliterate_ascii(f)),
                ("morphismSymbol", f.clone()),
            ];
            a.extend(service.clone().map(|s| ("serviceName", s)));
            self.push("moqui.math.ct.Morphism", &id, a);
            ends.insert(f.clone(), (oid(src), oid(tgt)));
        }
        for (g, parts, span) in &c.compositions {
            self.span = *span;
            let id = oid(g);
            // application order: right to left
            let applied: Vec<&String> = parts.iter().rev().collect();
            let src = applied.first().and_then(|f| ends.get(*f)).map(|e| e.0.clone());
            let tgt = applied.last().and_then(|f| ends.get(*f)).map(|e| e.1.clone());
            let mut a: Attrs = vec![("morphismId", id.clone()), ("categoryId", cid.clone())];
            a.extend(src.clone().map(|s| ("sourceObjectId", s)));
            a.extend(tgt.clone().map(|t| ("targetObjectId", t)));
            a.push(("morphismName", transliterate_ascii(g)));
            a.push(("morphismSymbol", g.clone()));
            self.push("moqui.math.ct.Morphism", &id, a);
            if let (Some(s), Some(t)) = (src, tgt) {
                ends.insert(g.clone(), (s, t));
            }
            self.push(
                "moqui.math.ct.MorphismComposition",
                &id,
                vec![
                    ("morphismId", id.clone()),
                    (
                        "compositionTypeEnumId",
                        if parts.len() == 2 { "McBinary" } else { "McNary" }.into(),
                    ),
                ],
            );
            for (k, f) in applied.iter().enumerate() {
                self.push(
                    "moqui.math.ct.MorphismCompositionComponent",
                    &format!("{id}#{k}"),
                    vec![
                        ("morphismId", id.clone()),
                        ("componentSeqId", format!("{:02}", k + 1)),
                        ("componentMorphismId", oid(f)),
                        ("sequenceNum", (k + 1).to_string()),
                    ],
                );
            }
        }
    }
}

impl Link {
    fn trans(id: &str, purpose: Option<&str>) -> Self {
        Self {
            data_type: Some("MmdtTransformation".into()),
            purpose: purpose.map(str::to_string),
            field: "transformationId",
            id: Some(id.into()),
            uom: None,
            mesh_group: None, space: None,
        }
    }
    fn output(dt: &'static str, field: &'static str, id: &str) -> Self {
        Self::purposed(dt, "MmdpModelOutputs", field, id)
    }
    fn purposed(dt: &'static str, purpose: &str, field: &'static str, id: &str) -> Self {
        Self {
            data_type: Some(dt.into()),
            purpose: Some(purpose.into()),
            field,
            id: Some(id.into()),
            uom: None,
            mesh_group: None, space: None,
        }
    }
}

/// The shape of an array in a model: a set without members takes the size the model's where gives it, -1 when
/// it gives none; with `model`, set axes point at the model's group of the set.
fn model_shape(shape: &[Dim], values: &[(String, Value)], model: Option<&str>) -> Vec<Dim> {
    shape
        .iter()
        .map(|d| match d {
            Dim::S {
                label, type_id, size, ..
            } => {
                let given = values.iter().find_map(|(n, v)| match v {
                    Value::Set(m) if n == label => Some(m.len() as i64),
                    _ => None,
                });
                let size = if *size < 0 { given.unwrap_or(-1) } else { *size };
                let group = model
                    .filter(|_| size >= 0)
                    .map(|name| format!("{name}_{}", transliterate_ascii(label)));
                Dim::S {
                    label: label.clone(),
                    type_id: type_id.clone(),
                    size,
                    group,
                }
            }
            Dim::T {
                label,
                tensor_id,
                arity,
                size,
            } => {
                let given = values.iter().find_map(|(n, v)| match v {
                    Value::Tuples(t) if n == label => Some(t.len() as i64),
                    _ => None,
                });
                let size = if *size < 0 { given.unwrap_or(-1) } else { *size };
                Dim::T {
                    label: label.clone(),
                    tensor_id: model
                        .filter(|_| size >= 0)
                        .map_or_else(|| tensor_id.clone(), |name| format!("{name}_{}", transliterate_ascii(label))),
                    arity: *arity,
                    size,
                }
            }
            other => other.clone(),
        })
        .collect()
}

/// The members of a set: the definition's fixed ones, else those of the where.
fn members_of(def: &DefInfo, values: &[(String, Value)], set: &str) -> Option<Vec<String>> {
    match def.syms.get(set).map(|s| &s.kind) {
        Some(Kind::Set {
            members, free: false, ..
        }) => Some(members.clone()),
        _ => values.iter().find_map(|(n, v)| match v {
            Value::Set(m) if n == set => Some(m.clone()),
            _ => None,
        }),
    }
}

fn set_value(values: &mut Vec<(String, Value)>, name: String, v: Value) {
    values.retain(|(n, _)| *n != name);
    values.push((name, v));
}

fn data_field(kind: &Kind) -> (&'static str, &'static str) {
    match kind {
        Kind::Vector => ("MmdtVector", "vectorId"),
        Kind::Matrix => ("MmdtMatrix", "matrixId"),
        _ => ("MmdtTensor", "tensorId"),
    }
}

/// Rank 1 is a vector, rank 2 a matrix; a tensor for rank ≥ 3, integer or boolean elements, or an
/// axis given by a set or by a scalar without value.
fn array_kind(shape: &[Dim], elem: Elem) -> Kind {
    let plain = shape.iter().all(|d| matches!(d, Dim::N(_))) && elem == Elem::Real;
    match shape.len() {
        1 if plain => Kind::Vector,
        2 if plain => Kind::Matrix,
        _ => Kind::Tensor,
    }
}

fn elem_of(kind: &DomainKind) -> Elem {
    match kind {
        DomainKind::Int | DomainKind::Nat => Elem::Int,
        DomainKind::Bool => Elem::Bool,
        DomainKind::Complex => Elem::Complex,
        _ => Elem::Real,
    }
}

fn is_relation(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Eq
            | BinOp::Le
            | BinOp::Ge
            | BinOp::Lt
            | BinOp::Gt
            | BinOp::Ne
            | BinOp::PsdGe
            | BinOp::PsdLe
            | BinOp::In
            | BinOp::NotIn
    )
}

/// `x[…]` that is a slice of a tensor: an axis taken whole (`:`), or ranges on a target that is not a matrix.
fn is_tensor_slice(indices: &[IndexSlice], rank: usize) -> bool {
    indices.iter().any(|i| i.whole) || (indices.iter().any(|i| i.end.is_some()) && rank != 2)
}

/// The element-wise functions of two operands written in order, `atan2(y, x)` (Language.md 8.4).
/// The operations whose operands are written in order, without roles, and their roles (Language.md 8.4).
/// The 0-based axis of a `dim` written 1-based (D12), a negative one back from the last, among `rank` axes.
/// The result's shape of a shape function (Language.md 8.4, 2-bis d), its parameters checked (M007).
fn shape_rule(callee: &str, ttype: &str, shape: &[Dim], values: &dyn Fn(&str) -> Vec<i64>) -> Result<Option<Vec<Dim>>, Text> {
    let rank = shape.len();
    let needs = |parameter: &str, example: &str| {
        text!("`${operation}` needs `${parameter}`, as `${example}`", operation = callee, parameter, example)
    };
    let message = match ttype {
        "TtTensorSqueeze" => {
            let mut out = shape.to_vec();
            match values("SqueezeDim").first() {
                Some(&d) => {
                    let axis = if d < 0 { rank as i64 + d } else { d } as usize;
                    if out.get(axis).is_some_and(|x| x.size() == 1) {
                        out.remove(axis);
                    }
                }
                None => out.retain(|x| x.size() != 1),
            }
            return Ok(Some(out));
        }
        "TtTensorUnsqueeze" => match values("UnsqueezeDim").first() {
            Some(&d) => {
                let axis = if d < 0 { rank as i64 + 1 + d } else { d } as usize;
                let mut out = shape.to_vec();
                out.insert(axis.min(rank), Dim::N(1));
                return Ok(Some(out));
            }
            None => needs("dim", "unsqueeze(x; dim = 1)"),
        },
        "TtTensorExpand" => {
            let sizes = values("ExpandSize");
            if sizes.is_empty() {
                needs("shape", "expand(x; shape = (3, 4))")
            } else if sizes.len() < rank {
                text!(
                    "`expand` of an operand with ${rank} axes takes at least ${rank} lengths, not ${count}",
                    rank,
                    count = sizes.len()
                )
            } else {
                let lead = sizes.len() - rank;
                let mut out = Vec::new();
                let mut wrong = None;
                for (i, &n) in sizes.iter().enumerate() {
                    if i < lead {
                        if n < 0 {
                            wrong = Some(text!("`expand`: a new leading axis needs its length, not ${length}", length = n));
                        }
                        out.push(Dim::N(n));
                        continue;
                    }
                    let have = &shape[i - lead];
                    if n == -1 {
                        out.push(have.clone());
                    } else if n >= 0 && (have.size() == n || have.size() == 1 || have.size() < 0) {
                        out.push(Dim::N(n));
                    } else {
                        wrong = Some(text!(
                            "`expand` cannot make axis ${axis}, of length ${have}, of length ${length}: only an axis of length 1 is repeated",
                            axis = i - lead + 1,
                            have = have.label(),
                            length = n
                        ));
                    }
                }
                match wrong {
                    None => return Ok(Some(out)),
                    Some(m) => m,
                }
            }
        }
        "TtTensorRepeat" => {
            let counts = values("RepeatCount");
            if counts.is_empty() {
                needs("repeats", "repeat(x; repeats = (2, 1))")
            } else if counts.len() < rank || counts.iter().any(|c| *c < 0) {
                text!(
                    "`repeat` of an operand with ${rank} axes takes at least ${rank} counts from 0, not ${counts}",
                    rank,
                    counts = format!("{counts:?}")
                )
            } else {
                let lead = counts.len() - rank;
                return Ok(Some(
                    counts
                        .iter()
                        .enumerate()
                        .map(|(i, &c)| match i.checked_sub(lead).map(|j| shape[j].size()) {
                            None => Dim::N(c),
                            Some(h) if h < 0 => Dim::N(-1),
                            Some(h) => Dim::N(h * c),
                        })
                        .collect(),
                ));
            }
        }
        "TtTensorRoll" => {
            let (shifts, dims) = (values("RollShift"), values("RollDim"));
            if shifts.is_empty() {
                needs("shifts", "roll(x; shifts = 1)")
            } else if dims.is_empty() && shifts.len() != 1 || !dims.is_empty() && dims.len() != shifts.len() {
                text!(
                    "`roll` takes one shift for each axis of `dims`, or one shift without `dims`: ${shifts} shifts and ${dims} axes",
                    shifts = shifts.len(),
                    dims = dims.len()
                )
            } else {
                return Ok(Some(shape.to_vec()));
            }
        }
        "TtTensorOneHot" => match values("OneHotClasses").first() {
            Some(&c) => {
                let mut out = shape.to_vec();
                out.push(Dim::N(c));
                return Ok(Some(out));
            }
            None => needs("classes", "one_hot(y; classes = 3)"),
        },
        "TtTensorSwiGlu" => match shape.last().map(Dim::size) {
            None => text!("`swiglu` cuts the last axis of its operand in two: an operand without axes has none"),
            Some(n) if n >= 0 && n % 2 == 1 => text!(
                "`swiglu` cuts the last axis of its operand in two halves: its length ${length} is odd",
                length = n
            ),
            Some(n) => {
                let mut out = shape.to_vec();
                out[rank - 1] = Dim::N(if n < 0 { -1 } else { n / 2 });
                return Ok(Some(out));
            }
        },
        "TtTensorFlip" if values("FlipDim").is_empty() => needs("dims", "flip(x; dims = 1)"),
        "TtTensorFlip" => return Ok(Some(shape.to_vec())),
        "TtTensorPad" | "TtTensorReflectionPad" | "TtTensorReplicationPad" | "TtTensorCircularPad" => {
            let widths = values("PadWidth");
            if widths.is_empty() || widths.len() % 2 == 1 || widths.len() / 2 > rank {
                text!(
                    "`${operation}` takes pairs of widths (before, after), one pair for each of the last axes: ${count} widths for an operand with ${rank} axes",
                    operation = callee,
                    count = widths.len(),
                    rank
                )
            } else {
                let mut out = shape.to_vec();
                let mut wrong = None;
                for (k, pair) in widths.chunks(2).enumerate() {
                    let axis = rank - 1 - k;
                    let (n, l, r) = (out[axis].size(), pair[0], pair[1]);
                    let fits = match ttype {
                        "TtTensorPad" => n < 0 || n + l + r >= 0,
                        "TtTensorReflectionPad" => l >= 0 && r >= 0 && (n < 0 || (l < n && r < n)),
                        "TtTensorCircularPad" => l >= 0 && r >= 0 && (n < 0 || (l <= n && r <= n)),
                        _ => l >= 0 && r >= 0,
                    };
                    if !fits {
                        wrong = Some(text!(
                            "`${operation}`: the widths ${before} and ${after} do not fit axis ${axis}, of length ${length}",
                            operation = callee,
                            before = l,
                            after = r,
                            axis = axis + 1,
                            length = out[axis].label()
                        ));
                    }
                    out[axis] = Dim::N(if n < 0 { -1 } else { n + l + r });
                }
                match wrong {
                    None => return Ok(Some(out)),
                    Some(m) => m,
                }
            }
        }
        _ => return Ok(None),
    };
    Err(message)
}

/// The parameters that take a tuple, one `TotParameter` per element (Language.md 8.4, 2-bis d).
/// The result's shape of a convolution or a pooling of `family` (`TtConv`, `TtMaxPool`, …) with `k` spatial axes, or
/// the code and message of what does not fit (Language.md 8.4, 2-bis e).
fn spatial_rule(
    callee: &str,
    family: &str,
    k: usize,
    shape: &[Dim],
    kernel: Option<&[Dim]>,
    bias: Option<&[Dim]>,
    values: &dyn Fn(&str) -> Vec<i64>,
) -> Result<Vec<Dim>, (&'static str, Text)> {
    let fit = |m: Text| (codes::INVALID_INDEX, m);
    let needs = |parameter: &str, example: &str| {
        (
            codes::SECOND_DATA_ARGUMENT,
            text!(
                "`${operation}` needs `${parameter}`, as `${example}`",
                operation = callee,
                parameter,
                example
            ),
        )
    };
    let rank = shape.len();
    if rank != k + 1 && rank != k + 2 {
        return Err(fit(text!(
            "`${operation}` takes an operand with ${k} spatial axes after its channels, and a batch axis before them or none: ${a} or ${b} axes, not ${rank}",
            operation = callee,
            k,
            a = k + 1,
            b = k + 2,
            rank
        )));
    }
    // one value for every spatial axis, or one per axis
    let per_axis = |def: &str, code: &str, default: Option<i64>| -> Result<Option<Vec<i64>>, (&'static str, Text)> {
        let v = values(def);
        match v.len() {
            0 => Ok(default.map(|d| vec![d; k])),
            1 => Ok(Some(vec![v[0]; k])),
            n if n == k => Ok(Some(v)),
            n => Err(fit(text!(
                "`${parameter}` of `${operation}` takes one value or ${k}, one per spatial axis, not ${count}",
                parameter = code,
                operation = callee,
                k,
                count = n
            ))),
        }
    };
    let lead = &shape[..rank - k];
    let lengths: Vec<i64> = shape[rank - k..].iter().map(Dim::size).collect();
    let mut out: Vec<Dim> = lead.to_vec();
    let channel = out.len() - 1;
    let window = |kernel: &[i64], stride: &[i64], padding: &[i64], dilation: &[i64], ceil: bool| {
        let mut o = Vec::new();
        for j in 0..k {
            let l = lengths[j];
            if l < 0 {
                o.push(Dim::N(-1));
                continue;
            }
            let span = l + 2 * padding[j] - dilation[j] * (kernel[j] - 1) - 1;
            let mut n = if span < 0 {
                0
            } else if ceil {
                (span + stride[j] - 1) / stride[j] + 1
            } else {
                span / stride[j] + 1
            };
            if ceil && n > 0 && (n - 1) * stride[j] >= l + padding[j] {
                n -= 1;
            }
            if n < 1 {
                return Err(fit(text!(
                    "`${operation}`: the window does not fit axis ${axis}, of length ${length} with padding ${padding}",
                    operation = callee,
                    axis = rank - k + j + 1,
                    length = l,
                    padding = padding[j]
                )));
            }
            o.push(Dim::N(n));
        }
        Ok(o)
    };
    match family {
        "TtConv" => {
            let w = kernel.ok_or_else(|| needs("weight", &format!("{callee}(x; weight = K, bias = c)")))?;
            if w.len() != k + 2 {
                return Err(fit(text!(
                    "`${operation}`: the kernel has ${rank} axes, not ${want} (kernels × channels × ${k} spatial)",
                    operation = callee,
                    rank = w.len(),
                    want = k + 2,
                    k
                )));
            }
            let groups = values("ConvGroups").first().copied().unwrap_or(1).max(1);
            let (count, inputs, channels) = (w[0].size(), w[1].size(), shape[channel].size());
            if count >= 0 && count % groups != 0 {
                return Err(fit(text!(
                    "`${operation}`: `groups = ${groups}` does not divide the ${count} kernels",
                    operation = callee,
                    groups,
                    count
                )));
            }
            if inputs >= 0 && channels >= 0 && inputs * groups != channels {
                return Err(fit(text!(
                    "`${operation}`: the kernel takes ${need} input channels with `groups = ${groups}`, the operand has ${channels}",
                    operation = callee,
                    need = inputs * groups,
                    groups,
                    channels
                )));
            }
            if let Some(b) = bias
                && (b.len() != 1 || (count >= 0 && b[0].size() >= 0 && b[0].size() != count))
            {
                return Err(fit(text!(
                    "`${operation}`: the bias has shape ${shape}, not one value per kernel (${count})",
                    operation = callee,
                    shape = format!("({})", b.iter().map(Dim::label).collect::<Vec<_>>().join(", ")),
                    count = w[0].label()
                )));
            }
            let sizes: Vec<i64> = w[2..].iter().map(Dim::size).collect();
            let stride = per_axis("ConvStride", "stride", Some(1))?.unwrap_or_default();
            let padding = per_axis("ConvPadding", "padding", Some(0))?.unwrap_or_default();
            let dilation = per_axis("ConvDilation", "dilation", Some(1))?.unwrap_or_default();
            out[channel] = w[0].clone();
            if sizes.iter().all(|s| *s >= 0) {
                out.extend(window(&sizes, &stride, &padding, &dilation, false)?);
            } else {
                out.extend((0..k).map(|_| Dim::N(-1)));
            }
            Ok(out)
        }
        "TtConvTranspose" => {
            let w = kernel.ok_or_else(|| needs("weight", &format!("{callee}(x; weight = K, bias = c)")))?;
            if w.len() != k + 2 {
                return Err(fit(text!(
                    "`${operation}`: the kernel has ${rank} axes, not ${want} (input channels × outputs × ${k} spatial)",
                    operation = callee,
                    rank = w.len(),
                    want = k + 2,
                    k
                )));
            }
            let groups = values("ConvGroups").first().copied().unwrap_or(1).max(1);
            let (inputs, per_group, channels) = (w[0].size(), w[1].size(), shape[channel].size());
            if inputs >= 0 && channels >= 0 && inputs != channels || channels >= 0 && channels % groups != 0 {
                return Err(fit(text!(
                    "`${operation}`: the kernel has ${kernels} kernels for the ${channels} input channels, divided by `groups = ${groups}`",
                    operation = callee,
                    kernels = w[0].label(),
                    channels = shape[channel].label(),
                    groups
                )));
            }
            let count = if per_group >= 0 { per_group * groups } else { -1 };
            if let Some(b) = bias
                && (b.len() != 1 || (count >= 0 && b[0].size() >= 0 && b[0].size() != count))
            {
                return Err(fit(text!(
                    "`${operation}`: the bias has shape ${shape}, not one value per kernel (${count})",
                    operation = callee,
                    shape = format!("({})", b.iter().map(Dim::label).collect::<Vec<_>>().join(", ")),
                    count
                )));
            }
            let sizes: Vec<i64> = w[2..].iter().map(Dim::size).collect();
            let stride = per_axis("ConvStride", "stride", Some(1))?.unwrap_or_default();
            let padding = per_axis("ConvPadding", "padding", Some(0))?.unwrap_or_default();
            let extra = per_axis("ConvOutputPadding", "output_padding", Some(0))?.unwrap_or_default();
            let dilation = per_axis("ConvDilation", "dilation", Some(1))?.unwrap_or_default();
            out[channel] = Dim::N(count);
            for j in 0..k {
                if extra[j] >= stride[j] && extra[j] >= dilation[j] {
                    return Err(fit(text!(
                        "`${operation}`: `output_padding = ${extra}` is not less than the stride ${stride} or the dilation ${dilation} of axis ${axis}",
                        operation = callee,
                        extra = extra[j],
                        stride = stride[j],
                        dilation = dilation[j],
                        axis = rank - k + j + 1
                    )));
                }
                let (l, size) = (lengths[j], sizes[j]);
                if l < 0 || size < 0 {
                    out.push(Dim::N(-1));
                    continue;
                }
                let o = (l - 1) * stride[j] - 2 * padding[j] + dilation[j] * (size - 1) + extra[j] + 1;
                if o < 1 {
                    return Err(fit(text!(
                        "`${operation}`: the output of axis ${axis} would have ${length} elements",
                        operation = callee,
                        axis = rank - k + j + 1,
                        length = o
                    )));
                }
                out.push(Dim::N(o));
            }
            Ok(out)
        }
        "TtMaxPool" | "TtAvgPool" => {
            let example = format!("{callee}(x; kernel_size = 2)");
            let kernel =
                per_axis("PoolKernelSize", "kernel_size", None)?.ok_or_else(|| needs("kernel_size", &example))?;
            let stride = per_axis("PoolStride", "stride", None)?.unwrap_or_else(|| kernel.clone());
            let padding = per_axis("PoolPadding", "padding", Some(0))?.unwrap_or_default();
            let dilation = per_axis("PoolDilation", "dilation", Some(1))?.unwrap_or_default();
            for j in 0..k {
                if padding[j] * 2 > kernel[j] {
                    return Err(fit(text!(
                        "`${operation}`: the padding ${padding} is more than half the kernel ${kernel}",
                        operation = callee,
                        padding = padding[j],
                        kernel = kernel[j]
                    )));
                }
            }
            let ceil = values("PoolCeilMode").first().is_some_and(|c| *c != 0);
            out.extend(window(&kernel, &stride, &padding, &dilation, ceil)?);
            Ok(out)
        }
        _ => {
            let sizes = per_axis("AdaptiveOutputSize", "output_size", None)?
                .ok_or_else(|| needs("output_size", &format!("{callee}(x; output_size = 4)")))?;
            out.extend(sizes.into_iter().map(Dim::N));
            Ok(out)
        }
    }
}

/// The functions of a distribution (Language.md 8.4, M4).
pub(crate) const DISTRIBUTED: [&str; 4] = ["TtProbabilityDensity", "TtCumulativeProbability", "TtInverseProbability", "TtRandom"];

/// The distributions as they are written, with their parameters (Language.md 8.4, M4).
/// The largest side of a matrix written in the text whose linear part is checked for singularity while translating
/// (A12): the LU is O(n³), so past this side the check is the engines' at run time (E046), never skipped there.
const FRAME_CHECK_MAX: u64 = 512;

const DISTRIBUTIONS: &[(&str, &str, &[&str])] = &[
    ("normal", "DkNormal", &["μ", "σ"]),
    ("lognormal", "DkLognormal", &["μ", "σ"]),
    ("uniform", "DkUniform", &["a", "b"]),
    ("exponential", "DkExponential", &["λ"]),
    ("gamma", "DkGamma", &["k", "θ"]),
    ("weibull", "DkWeibull", &["k", "θ"]),
    ("beta", "DkBeta", &["a", "b"]),
    ("chi_squared", "DkChiSquared", &["ν"]),
    ("student", "DkStudent", &["ν"]),
    ("fisher", "DkFisher", &["ν₁", "ν₂"]),
    ("binomial", "DkBinomial", &["n", "p"]),
    ("poisson", "DkPoisson", &["λ"]),
    ("uniform_integer", "DkUniformInteger", &["a", "b"]),
];

/// The shape of a function of a matrix, or why its operand is not one (Language.md 8.4, M7).
fn matrix_rule(callee: &str, ttype: &str, shape: &[Dim]) -> Result<Option<Vec<Dim>>, Text> {
    if !matches!(ttype, "TtMatrixRank" | "TtMatrixCondition" | "TtEigenvalues" | "TtEigenvectors" | "TtMatrixExp") {
        return Ok(None);
    }
    let [rows, columns] = shape else {
        let shown = format!("({})", shape.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
        return Err(text!("`${operation}` takes a matrix, not an operand of shape ${shape}", operation = callee, shape = shown));
    };
    Ok(Some(match ttype {
        "TtMatrixRank" | "TtMatrixCondition" => Vec::new(),
        _ if rows.size() >= 0 && columns.size() >= 0 && rows.size() != columns.size() => {
            return Err(text!(
                "`${operation}` takes a square matrix, not one of ${rows} × ${cols}",
                operation = callee,
                rows = rows.size(),
                cols = columns.size()
            ));
        }
        "TtEigenvalues" => vec![columns.clone()],
        _ => vec![rows.clone(), columns.clone()],
    }))
}

/// The shape of an operation on a signal, or the code and message of what it misses (Language.md 8.4, M5).
fn signal_rule(
    callee: &str,
    ttype: &str,
    shape: &[Dim],
    second: Option<&[Dim]>,
    choice: Option<&str>,
    values: &dyn Fn(&str) -> Vec<i64>,
) -> Result<Option<Vec<Dim>>, (&'static str, Text)> {
    const SIGNALS: [&str; 9] = [
        "TtFourier",
        "TtInverseFourier",
        "TtRealFourier",
        "TtInverseRealFourier",
        "TtFrequencies",
        "TtTaper",
        "TtPowerSpectrum",
        "TtConvolution",
        "TtAutocorrelation",
    ];
    if !SIGNALS.contains(&ttype) {
        return Ok(None);
    }
    let needs = |parameter: &str, example: &str| {
        (
            codes::SECOND_DATA_ARGUMENT,
            text!("`${operation}` needs `${parameter}`, as `${example}`", operation = callee, parameter, example),
        )
    };
    let one = |def: &str| values(def).first().copied();
    // a size known only at the run stays so
    let known = |n: i64, f: &dyn Fn(i64) -> i64| Dim::N(if n < 0 { -1 } else { f(n) });
    let vector = matches!(ttype, "TtFrequencies" | "TtPowerSpectrum" | "TtConvolution" | "TtAutocorrelation");
    if shape.is_empty() || vector && (shape.len() != 1 || second.is_some_and(|s| s.len() != 1)) {
        let shown = format!("({})", shape.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
        return Err((
            codes::INVALID_INDEX,
            match vector {
                true => text!("`${operation}` takes a vector, not an operand of shape ${shape}", operation = callee, shape = shown),
                false => text!("`${operation}` takes an array, not an operand of shape ${shape}", operation = callee, shape = shown),
            },
        ));
    }
    let d = one("FourierDim").unwrap_or(-1);
    let axis = if vector { 0 } else { (if d < 0 { shape.len() as i64 + d } else { d }) as usize };
    let Some(size) = shape.get(axis).map(Dim::size) else { return Ok(None) };
    let along = |n: Dim| {
        let mut out = shape.to_vec();
        out[axis] = n;
        Ok(Some(out))
    };
    let misfit = |what: &str, given: i64| {
        Err((
            codes::INVALID_INDEX,
            text!(
                "`${operation}`: `${parameter} = ${value}` does not fit an axis of length ${size}",
                operation = callee,
                parameter = what,
                value = given,
                size
            ),
        ))
    };
    match ttype {
        "TtRealFourier" => along(known(size, &|n| n / 2 + 1)),
        "TtInverseRealFourier" => {
            let n = one("FourierLength").ok_or_else(|| needs("length", "irfft(X; length = 8)"))?;
            if n < 1 || size >= 0 && size != n / 2 + 1 {
                return misfit("length", n);
            }
            along(Dim::N(n))
        }
        "TtFrequencies" => match one("FrequenciesLength") {
            Some(n) if n < 1 => misfit("length", n),
            n => along(known(n.unwrap_or(size), &|n| n / 2 + 1)),
        },
        "TtTaper" if choice.is_none() => Err(needs("window", "taper(x; window = \"hann\")")),
        "TtPowerSpectrum" => {
            let (n, overlap) = (one("SpectrumLength").unwrap_or(size), one("SpectrumOverlap").unwrap_or(0));
            if n == 0 || size >= 0 && n > size {
                return misfit("length", n);
            }
            if overlap < 0 || n >= 0 && overlap >= n {
                return misfit("overlap", overlap);
            }
            along(known(n, &|n| n / 2 + 1))
        }
        "TtConvolution" => {
            let m = second.and_then(|s| s.first()).map_or(-1, Dim::size);
            along(Dim::N(match (size, m) {
                (n, m) if n < 0 || m < 0 => -1,
                (n, m) => match choice {
                    Some("CmSame") => n.max(m),
                    Some("CmValid") => (n - m).abs() + 1,
                    _ => n + m - 1,
                },
            }))
        }
        "TtAutocorrelation" => {
            let k = one("AutocorrelationLags").ok_or_else(|| needs("lags", "autocorr(x; lags = 10)"))?;
            if k < 0 || size >= 0 && k >= size {
                return misfit("lags", k);
            }
            along(Dim::N(k + 1))
        }
        _ => Ok(Some(shape.to_vec())),
    }
}

/// The shape of a statistic that is not a reduction, or the code and message of what it misses (Language.md 8.4, M4).
fn statistic_rule(
    callee: &str,
    ttype: &str,
    shape: &[Dim],
    edges: Option<&[Dim]>,
    values: &dyn Fn(&str) -> Vec<i64>,
) -> Result<Option<Vec<Dim>>, (&'static str, Text)> {
    let rank = shape.len();
    let needs = |parameter: &str, example: &str| {
        (
            codes::SECOND_DATA_ARGUMENT,
            text!("`${operation}` needs `${parameter}`, as `${example}`", operation = callee, parameter, example),
        )
    };
    let one = |def: &str| values(def).first().copied();
    match ttype {
        "TtTensorMoment" if one("MomentOrder").is_none() => Err(needs("order", "moment(x; order = 3)")),
        "TtCovariance" | "TtCorrelation" => {
            if rank != 2 {
                return Err((
                    codes::INVALID_INDEX,
                    text!(
                        "`${operation}` takes a matrix, one observation for each position of the axis `dim`, not an operand with ${rank} axes",
                        operation = callee,
                        rank
                    ),
                ));
            }
            let variables = match one("ObservationDim") {
                Some(1 | -1) => &shape[0],
                _ => &shape[1],
            };
            Ok(Some(vec![variables.clone(), variables.clone()]))
        }
        "TtHistogram" => {
            let edges = edges.ok_or_else(|| needs("edges", "histogram(x; edges = (0, 1, 2))"))?;
            let [n] = edges else {
                return Err((codes::INVALID_INDEX, text!("the edges of `histogram` are a vector, two or more increasing numbers")));
            };
            Ok(Some(vec![Dim::N(if n.size() < 0 { -1 } else { n.size() - 1 })]))
        }
        "TtTensorWindows" => {
            let length = one("WindowsLength").ok_or_else(|| needs("length", "windows(x; length = 5)"))?;
            let step = one("WindowsStep").unwrap_or(1);
            let d = one("WindowsDim").unwrap_or(-1);
            let axis = if d < 0 { rank as i64 + d } else { d } as usize;
            let size = shape.get(axis).map_or(0, Dim::size);
            if length < 1 || step < 1 || size >= 0 && length > size {
                return Err((
                    codes::INVALID_INDEX,
                    text!(
                        "`windows` of ${length} elements, one every ${step}, do not fit an axis of length ${size}",
                        length,
                        step,
                        size = shape.get(axis).map_or_else(|| "0".into(), Dim::label)
                    ),
                ));
            }
            let mut out = shape.to_vec();
            out[axis] = Dim::N(if size < 0 { -1 } else { (size - length) / step + 1 });
            out.push(Dim::N(length));
            Ok(Some(out))
        }
        _ => Ok(None),
    }
}

/// The operations whose two operands stand in order before `;`, the second `TotRight`.
fn two_operands(ttype: &str) -> bool {
    matches!(
        ttype,
        "TtCdist" | "TtConvolution" | "TtLossMse" | "TtLossL1" | "TtLossBceWithLogits" | "TtLossCrossEntropy"
            | "TtLossNll" | "TtLossHuber" | "TtDecisionTree" | "TtRandomForest" | "TtTreePredict" | "TtTreeProbability"
            | "TtGradientBoosting" | "TtTreeImportance"
            | "TtMannWhitney" | "TtKolmogorovSmirnov" | "TtCorrelationTest"
    )
}

/// The hypothesis tests of Language.md 8.4.
const HYPOTHESIS_TESTS: &[&str] = &[
    "TtTTest",
    "TtAnova",
    "TtLevene",
    "TtKruskalWallis",
    "TtMannWhitney",
    "TtWilcoxon",
    "TtKolmogorovSmirnov",
    "TtChiSquareTest",
    "TtFisherExact",
    "TtShapiroWilk",
    "TtJarqueBera",
    "TtNormalTest",
    "TtCorrelationTest",
    "TtTukey",
    "TtTukeyInterval",
    "TtTwoWayAnova",
    "TtPValueAdjust",
];

/// Those that take any number of samples, or one with the group of each value.
const OF_GROUPS: &[&str] = &["TtAnova", "TtLevene", "TtKruskalWallis", "TtTukey", "TtTukeyInterval"];

/// The filters of Language.md 8.4: their designs, then what takes one.
const FILTERS: &[&str] = &["TtButterworth", "TtChebyshev1", "TtFirDesign", "TtFilterOnce", "TtFilterBothWays", "TtFilterResponse"];

/// What `filter_rule` asks for the first operand of a design, which is no parameter.
const ORDER: &str = "#order";
/// And for the number of its frequencies, 1 or 2 with 2 for a kind that has a band.
const BAND: &str = "#band";

/// The result's shape of a filter, of what it gives of a signal or of its response (Language.md 8.4), or the code and
/// message of what does not fit.
fn filter_rule(
    callee: &str,
    ttype: &str,
    shape: &[Dim],
    role: &dyn Fn(&str) -> Option<Vec<Dim>>,
    values: &dyn Fn(&str) -> Vec<f64>,
) -> Result<Vec<Dim>, (&'static str, Text)> {
    let needs = |parameter: &str| {
        let example = sample_roles(ttype, 2).map_or("", |r| r.1);
        (
            codes::SECOND_DATA_ARGUMENT,
            text!("`${operation}` needs `${parameter}`, as `${example}`", operation = callee, parameter, example),
        )
    };
    let shown = |s: &[Dim]| format!("({})", s.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
    let one = |s: &[Dim]| match s.is_empty() {
        true => Ok(()),
        false => Err((
            codes::INVALID_INDEX,
            text!("`${operation}` takes numbers, not an operand of shape ${shape}", operation = callee, shape = shown(s)),
        )),
    };
    if !matches!(ttype, "TtFilterOnce" | "TtFilterBothWays") {
        one(&role("TotRate").ok_or_else(|| needs("rate"))?)?;
    }
    if matches!(ttype, "TtButterworth" | "TtChebyshev1" | "TtFirDesign") {
        one(shape)?;
        one(&role("TotFrequency").unwrap_or_default())?;
        if ttype == "TtChebyshev1" && values("FilterRipple").is_empty() {
            return Err(needs("ripple"));
        }
        // a band has two sections of order 2 where a lowpass has one
        let band = values(BAND).first() == Some(&2.0);
        let count = |n: f64| if band { n as i64 } else { (n as i64 + 1) / 2 };
        let n = values(ORDER).first().copied();
        return Ok(match ttype {
            "TtFirDesign" => vec![Dim::N(n.map_or(-1, |n| n as i64))],
            _ => vec![Dim::N(n.map_or(-1, count)), Dim::N(6)],
        });
    }
    let filter = match shape {
        [_] => true,
        [_, columns] => columns.size() < 0 || columns.size() == 6,
        _ => false,
    };
    if !filter {
        return Err((
            codes::INVALID_INDEX,
            text!(
                "`${operation}`: an operand of shape ${shape} is not a filter: sections in rows of 6, or a vector of coefficients",
                operation = callee,
                shape = shown(shape)
            ),
        ));
    }
    let x = role("TotRight").unwrap_or_default();
    if x.is_empty() && ttype != "TtFilterResponse" {
        return Err((
            codes::INVALID_INDEX,
            text!("`${operation}` takes an array, not an operand of shape ${shape}", operation = callee, shape = shown(&x)),
        ));
    }
    Ok(x)
}

/// What `test_rule` asks for the number of samples, which is no parameter.
const SAMPLES: &str = "#samples";

/// The result's shape of a hypothesis test (Language.md 8.4), or the code and message of what does not fit.
fn test_rule(
    callee: &str,
    ttype: &str,
    shape: &[Dim],
    role: &dyn Fn(&str) -> Option<Vec<Dim>>,
    values: &dyn Fn(&str) -> Vec<f64>,
) -> Result<Vec<Dim>, (&'static str, Text)> {
    let shown = |s: &[Dim]| format!("({})", s.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
    let axes = |s: &[Dim], count: usize| match s.len() == count {
        true => Ok(()),
        false => Err((
            codes::INVALID_INDEX,
            text!("`${operation}` takes an operand of ${count} axes, not ${rank}", operation = callee, count, rank = s.len()),
        )),
    };
    match (ttype, shape.len()) {
        ("TtChiSquareTest", 2) | ("TtFisherExact", _) => {
            axes(shape, 2)?;
            let two = |d: &Dim| d.size() < 0 || d.size() == 2;
            if ttype == "TtFisherExact" && !shape.iter().all(two) {
                return Err((
                    codes::INVALID_INDEX,
                    text!("`${operation}` takes a 2 × 2 table of counts, not one of shape ${shape}", operation = callee, shape = shown(shape)),
                ));
            }
        }
        _ => axes(shape, 1)?,
    }
    for r in ["TotRight", "TotGroups", "TotSecondGroups", "TotExpected"] {
        let Some(s) = role(r) else { continue };
        axes(&s, 1)?;
        // a value of each for each of the first, where they are pairs
        let pairs = r != "TotRight" || matches!(ttype, "TtWilcoxon" | "TtCorrelationTest");
        if pairs && (shape.len() != 1 || shape[0].size() >= 0 && s[0].size() >= 0 && shape[0].size() != s[0].size()) {
            return Err((
                codes::INVALID_INDEX,
                text!(
                    "`${operation}`: operands of shapes ${a} and ${b}, where each value of the first has one of the second",
                    operation = callee,
                    a = shown(shape),
                    b = shown(&s)
                ),
            ));
        }
    }
    let count = match ttype {
        "TtTTest" => 5,
        "TtAnova" | "TtLevene" => 4,
        "TtKruskalWallis" | "TtChiSquareTest" => 3,
        "TtPValueAdjust" => return Ok(shape.to_vec()),
        "TtTukey" => {
            let k = match values(SAMPLES).first() {
                Some(k) if *k > 1.0 => *k as i64,
                _ => -1,
            };
            return Ok(vec![Dim::N(k), Dim::N(k)]);
        }
        "TtTukeyInterval" => {
            let k = match values(SAMPLES).first() {
                Some(k) if *k > 1.0 => *k as i64,
                _ => -1,
            };
            return Ok(vec![Dim::N(2), Dim::N(k), Dim::N(k)]);
        }
        // a row for each factor, for their interaction unless left out, and for the residual
        "TtTwoWayAnova" => {
            let interaction = values("AnovaInteraction").first().is_none_or(|v| *v != 0.0);
            return Ok(vec![Dim::N(if interaction { 4 } else { 3 }), Dim::N(5)]);
        }
        _ => 2,
    };
    Ok(vec![Dim::N(count)])
}

/// The result's shape of a loss (Language.md 8.4): a number, or with `each` one term for each element or example. What
/// does not fit is a message.
fn loss_rule(
    callee: &str,
    ttype: &str,
    said: &[Dim],
    target: Option<&[Dim]>,
    weights: Option<&[Dim]>,
    each: bool,
) -> Result<Option<Vec<Dim>>, Text> {
    let fits = |a: &[Dim], b: &[Dim]| {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.size() < 0 || b.size() < 0 || a.size() == b.size())
    };
    let shown = |s: &[Dim]| format!("({})", s.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
    let terms = match ttype {
        "TtLossMse" | "TtLossL1" | "TtLossBceWithLogits" | "TtLossHuber" => {
            if let Some(y) = target.filter(|y| !fits(said, y)) {
                return Err(text!(
                    "`${operation}`: shapes ${a} and ${b} are not the same: one target for each value",
                    operation = callee,
                    a = shown(said),
                    b = shown(y)
                ));
            }
            said.to_vec()
        }
        "TtLossCrossEntropy" => {
            if said.is_empty() {
                return Err(text!("`cross_entropy` takes the score of each class: an operand without axes has none"));
            }
            let mut rest = said.to_vec();
            let classes = rest.remove(usize::from(said.len() > 1));
            if let Some(y) = target.filter(|y| !fits(&rest, y) && !fits(said, y)) {
                return Err(text!(
                    "`cross_entropy`: a target of shape ${target} for scores of shape ${scores}: it has the shape ${rest}, the position of each class, or that of the scores, their probabilities",
                    target = shown(y),
                    scores = shown(said),
                    rest = shown(&rest)
                ));
            }
            if let Some(w) = weights.filter(|w| !fits(w, std::slice::from_ref(&classes))) {
                return Err(text!(
                    "`cross_entropy`: weights of shape ${weights} for ${count} classes: one for each class",
                    weights = shown(w),
                    count = classes.label()
                ));
            }
            rest
        }
        "TtLossNll" => {
            if said.is_empty() {
                return Err(text!("`nll_loss` takes the log-probability of each class: an operand without axes has none"));
            }
            let mut rest = said.to_vec();
            let classes = rest.remove(usize::from(said.len() > 1));
            if let Some(y) = target.filter(|y| !fits(&rest, y)) {
                return Err(text!(
                    "`nll_loss`: a target of shape ${target} for log-probabilities of shape ${scores}: it has the shape ${rest}, the position of each class",
                    target = shown(y),
                    scores = shown(said),
                    rest = shown(&rest)
                ));
            }
            if let Some(w) = weights.filter(|w| !fits(w, std::slice::from_ref(&classes))) {
                return Err(text!(
                    "`${operation}`: weights of shape ${weights} for ${count} classes: one for each class",
                    operation = callee,
                    weights = shown(w),
                    count = classes.label()
                ));
            }
            rest
        }
        _ => return Ok(None),
    };
    Ok(Some(if each { terms } else { Vec::new() }))
}

/// The functions of `sampling_rule` whose result has not the shape of their first operand.
const SHAPED_BY_SAMPLING: &[&str] = &[
    "TtUpsample",
    "TtGridSample",
    "TtUnfold",
    "TtFold",
    "TtEmbeddingBag",
    "TtCdist",
    "TtPdist",
    "TtDecisionTree",
    "TtRandomForest",
    "TtTreePredict",
    "TtTreeProbability",
    "TtGradientBoosting",
    "TtTreeImportance",
    "TtKMeans",
    "TtSampledValue",
    "TtSampledIntegral",
    "TtSampledDerivative",
    "TtSampledSmooth",
];

/// The result's shape of a normalization, an interpolation or a grid sampling, or the code and message of what does
/// not fit (Language.md 8.4, 2-bis e).
fn sampling_rule(
    callee: &str,
    ttype: &str,
    shape: &[Dim],
    role: &dyn Fn(&str) -> Option<Vec<Dim>>,
    mode: Option<&str>,
    values: &dyn Fn(&str) -> Vec<f64>,
) -> Result<Vec<Dim>, (&'static str, Text)> {
    let fit = |m: Text| (codes::INVALID_INDEX, m);
    let needs = |parameter: &str, example: &str| {
        (
            codes::SECOND_DATA_ARGUMENT,
            text!("`${operation}` needs `${parameter}`, as `${example}`", operation = callee, parameter, example),
        )
    };
    let rank = shape.len();
    if ttype == "TtGatedDeltaNet" {
        return delta_rule(callee, shape, role, mode, values);
    }
    if matches!(ttype, "TtLstm" | "TtGru" | "TtGumbelSoftmax") {
        return recurrent_rule(callee, ttype, shape, role, mode, values);
    }
    if matches!(ttype, "TtUnfold" | "TtFold" | "TtEmbeddingBag" | "TtCdist" | "TtPdist") {
        return patch_rule(callee, ttype, shape, role, values);
    }
    if ttype.starts_with("TtSampled") {
        return sample_rule(callee, ttype, shape, role);
    }
    if matches!(
        ttype,
        "TtDecisionTree" | "TtRandomForest" | "TtGradientBoosting" | "TtTreePredict" | "TtTreeProbability" | "TtTreeImportance"
            | "TtKMeans"
    ) {
        return learning_rule(callee, ttype, shape, role, values);
    }
    if FILTERS.contains(&ttype) {
        return filter_rule(callee, ttype, shape, role, values);
    }
    if HYPOTHESIS_TESTS.contains(&ttype) {
        return test_rule(callee, ttype, shape, role, values);
    }
    let least = match ttype {
        "TtInstanceNorm" | "TtUpsample" => 3,
        "TtGridSample" => 4,
        _ => 2,
    };
    let most = match ttype {
        "TtUpsample" => 5,
        "TtGridSample" => 4,
        _ => usize::MAX,
    };
    if rank < least && most == usize::MAX {
        return Err(fit(text!(
            "`${operation}` takes an operand with a batch axis, a channel axis and the spatial axes: at least ${least} axes, not ${rank}",
            operation = callee,
            least,
            rank
        )));
    }
    if rank < least || rank > most {
        return Err(fit(text!(
            "`${operation}` takes an operand with a batch axis, a channel axis and the spatial axes: ${least} to ${most} axes, not ${rank}",
            operation = callee,
            least,
            most,
            rank
        )));
    }
    let channels = shape[1].size();
    match ttype {
        "TtBatchNorm" | "TtGroupNorm" | "TtInstanceNorm" => {
            for (r, code) in [("TotKernel", "γ"), ("TotBias", "β"), ("TotRunningMean", "mean"), ("TotRunningVar", "var")] {
                if let Some(s) = role(r)
                    && (s.len() != 1 || (channels >= 0 && s[0].size() >= 0 && s[0].size() != channels))
                {
                    return Err(fit(text!(
                        "`${operation}`: `${role}` has shape ${shape}, not one value per channel (${count})",
                        operation = callee,
                        role = code,
                        shape = format!("({})", s.iter().map(Dim::label).collect::<Vec<_>>().join(", ")),
                        count = shape[1].label()
                    )));
                }
            }
            if role("TotRunningMean").is_some() != role("TotRunningVar").is_some() {
                return Err(fit(text!("`${operation}` takes `mean` and `var` both or neither", operation = callee)));
            }
            if ttype == "TtGroupNorm" {
                let groups = values("GroupNormGroups").first().copied().ok_or_else(|| needs("groups", "GroupNorm(x; γ, β, groups = 2)"))?;
                if groups < 1.0 || (channels >= 0 && channels % groups as i64 != 0) {
                    return Err(fit(text!(
                        "`${operation}`: `groups = ${groups}` does not divide the ${count} channels",
                        operation = callee,
                        groups,
                        count = shape[1].label()
                    )));
                }
            }
            Ok(shape.to_vec())
        }
        "TtUpsample" => {
            let k = rank - 2;
            let wants = match mode {
                Some("UmLinear") => Some(1),
                Some("UmBilinear") | Some("UmBicubic") => Some(2),
                Some("UmTrilinear") => Some(3),
                _ => None,
            };
            if let Some(w) = wants
                && w != k
            {
                return Err(fit(text!(
                    "`${operation}`: this mode resamples ${want} spatial axes, the operand has ${k}",
                    operation = callee,
                    want = w,
                    k
                )));
            }
            let (size, scale) = (values("UpsampleSize"), values("UpsampleScale"));
            let per_axis = |v: Vec<f64>, code: &str| -> Result<Vec<f64>, (&'static str, Text)> {
                match v.len() {
                    1 => Ok(vec![v[0]; k]),
                    n if n == k => Ok(v),
                    n => Err(fit(text!(
                        "`${parameter}` of `${operation}` takes one value or ${k}, one per spatial axis, not ${count}",
                        parameter = code,
                        operation = callee,
                        k,
                        count = n
                    ))),
                }
            };
            let mut out = shape[..2].to_vec();
            match (size.is_empty(), scale.is_empty()) {
                (false, true) => out.extend(per_axis(size, "size")?.into_iter().map(|n| Dim::N(n as i64))),
                (true, false) => {
                    for (j, s) in per_axis(scale, "scale_factor")?.into_iter().enumerate() {
                        let l = shape[2 + j].size();
                        out.push(Dim::N(if l < 0 { -1 } else { (l as f64 * s).floor() as i64 }));
                    }
                }
                _ => {
                    return Err(fit(text!(
                        "`${operation}` takes `size` or `scale_factor`, exactly one of the two",
                        operation = callee
                    )));
                }
            }
            if let Some(j) = out[2..].iter().position(|d| d.size() == 0) {
                return Err(fit(text!(
                    "`${operation}`: axis ${axis} would have no element",
                    operation = callee,
                    axis = j + 3
                )));
            }
            Ok(out)
        }
        _ => {
            let grid = role("TotGrid").ok_or_else(|| needs("grid", "grid_sample(x; grid = G)"))?;
            let fits = grid.len() == 4
                && grid[3].size() == 2
                && (grid[0].size() < 0 || shape[0].size() < 0 || grid[0].size() == shape[0].size());
            if !fits {
                return Err(fit(text!(
                    "`${operation}`: the grid has shape ${shape}, not N × H × W × 2 with the batch of the operand",
                    operation = callee,
                    shape = format!("({})", grid.iter().map(Dim::label).collect::<Vec<_>>().join(", "))
                )));
            }
            Ok(vec![shape[0].clone(), shape[1].clone(), grid[1].clone(), grid[2].clone()])
        }
    }
}

/// The result's shape of a tree, a forest, what they predict, or centres (Language.md 8.4), or the code and message of
/// what does not fit: the rows of a table and the classes are known at the run.
fn learning_rule(
    callee: &str,
    ttype: &str,
    shape: &[Dim],
    role: &dyn Fn(&str) -> Option<Vec<Dim>>,
    values: &dyn Fn(&str) -> Vec<f64>,
) -> Result<Vec<Dim>, (&'static str, Text)> {
    let same = |a: &Dim, b: &Dim| a.size() < 0 || b.size() < 0 || a.size() == b.size();
    let shown = |s: &[Dim]| format!("({})", s.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
    let unknown = || Dim::N(-1);
    if shape.len() != 2 {
        return Err((
            codes::INVALID_INDEX,
            text!("`${operation}` takes an operand of ${count} axes, not ${rank}", operation = callee, count = 2, rank = shape.len()),
        ));
    }
    match ttype {
        "TtKMeans" => {
            let Some(k) = values("KMeansClusters").first().copied() else {
                return Err((
                    codes::SECOND_DATA_ARGUMENT,
                    text!(
                        "`${operation}` needs `${parameter}`, as `${example}`",
                        operation = callee,
                        parameter = "k",
                        example = format!("{callee}(X; k = 3)")
                    ),
                ));
            };
            let out = vec![Dim::N(k as i64), shape[1].clone()];
            match role("TotStart") {
                Some(s) if s.len() != 2 || !same(&s[0], &out[0]) || !same(&s[1], &out[1]) => Err((
                    codes::INVALID_INDEX,
                    text!(
                        "`${operation}`: first centres of shape ${given}, not ${shape}: one row for each cluster",
                        operation = callee,
                        given = shown(&s),
                        shape = shown(&out)
                    ),
                )),
                _ => Ok(out),
            }
        }
        "TtDecisionTree" | "TtRandomForest" | "TtGradientBoosting" => match role("TotRight") {
            Some(y) if y.len() != 1 || !same(&y[0], &shape[0]) => Err((
                codes::INVALID_INDEX,
                text!(
                    "`${operation}`: values of shape ${given} for rows of shape ${shape}: one value for each row",
                    operation = callee,
                    given = shown(&y),
                    shape = shown(shape)
                ),
            )),
            _ => Ok(vec![unknown(), unknown()]),
        },
        _ => {
            let Some(rows) = role("TotRight") else { return Ok(vec![unknown()]) };
            if rows.len() != 2 {
                return Err((
                    codes::INVALID_INDEX,
                    text!("`${operation}` takes an operand of ${count} axes, not ${rank}", operation = callee, count = 2, rank = rows.len()),
                ));
            }
            // the importance of each column of the rows
            if ttype == "TtTreeImportance" {
                return Ok(vec![rows[1].clone()]);
            }
            let mut out = vec![rows[0].clone()];
            if ttype == "TtTreeProbability" {
                out.push(unknown());
            }
            Ok(out)
        }
    }
}

/// The result's shape of `gated_delta_net`, or the code and message of what does not fit (Language.md 8.4, 2-bis e).
fn delta_rule(
    callee: &str,
    shape: &[Dim],
    role: &dyn Fn(&str) -> Option<Vec<Dim>>,
    output: Option<&str>,
    values: &dyn Fn(&str) -> Vec<f64>,
) -> Result<Vec<Dim>, (&'static str, Text)> {
    let fit = |m: Text| (codes::INVALID_INDEX, m);
    let shown = |s: &[Dim]| format!("({})", s.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
    let example = "gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = w)";
    let mut got: [Vec<Dim>; 8] = Default::default();
    let roles = [
        ("TotKeyTensor", "key"),
        ("TotValueTensor", "value"),
        ("TotDeltaBeta", "beta"),
        ("TotDeltaAlpha", "alpha"),
        ("TotDeltaTimeBias", "dt_bias"),
        ("TotDecayRate", "decay"),
        ("TotGate", "gate"),
        ("TotKernel", "weight"),
    ];
    for (slot, (r, name)) in got.iter_mut().zip(roles) {
        *slot = role(r).ok_or_else(|| {
            (
                codes::SECOND_DATA_ARGUMENT,
                text!("`${operation}` needs `${parameter}`, as `${example}`", operation = callee, parameter = name, example),
            )
        })?;
    }
    let [k, v, b, a, d, decay, z, w] = got;
    for def in ["GatedDeltaEps", "GatedDeltaScale"] {
        if let Some(x) = values(def).first()
            && *x <= 0.0
        {
            return Err(fit(text!("`${operation}`: `${name} = ${value}` is not greater than 0", operation = callee, name = if def == "GatedDeltaEps" { "eps" } else { "scale" }, value = x)));
        }
    }
    if output == Some("RoCell") {
        return Err(fit(text!("`${operation}` has no cell state: `output = \"cell\"` is only for `lstm`", operation = callee)));
    }
    let known = |d: &Dim| (d.size() >= 0).then(|| d.size());
    let same = |a: &Dim, b: &Dim| match (known(a), known(b)) {
        (Some(x), Some(y)) => x == y,
        _ => true,
    };
    let wrong = |name: &str, given: &[Dim], want: String| {
        fit(text!("`${operation}`: `${name}` has shape ${given}, not ${want}", operation = callee, name, given = shown(given), want))
    };
    if shape.len() != 3 {
        return Err(wrong("q", shape, "(T, H_k, D)".into()));
    }
    let (t, hk, width) = (&shape[0], &shape[1], &shape[2]);
    if k.len() != 3 || !k.iter().zip(shape).all(|(x, y)| same(x, y)) {
        return Err(wrong("key", &k, shown(shape)));
    }
    if v.len() != 3 || !same(&v[0], t) || !same(&v[2], width) {
        return Err(wrong("value", &v, "(T, H_v, D)".into()));
    }
    let hv = &v[1];
    if let (Some(x), Some(y)) = (known(hv), known(hk))
        && (y == 0 || x % y != 0)
    {
        return Err(fit(text!(
            "`${operation}`: ${values} value heads are not a multiple of ${keys} key heads",
            operation = callee,
            values = x,
            keys = y
        )));
    }
    for (name, s) in [("gate", &z)] {
        if s.len() != 3 || !s.iter().zip(&v).all(|(x, y)| same(x, y)) {
            return Err(wrong(name, s, shown(&v)));
        }
    }
    for (name, s) in [("beta", &b), ("alpha", &a)] {
        if s.len() != 2 || !same(&s[0], t) || !same(&s[1], hv) {
            return Err(wrong(name, s, format!("({}, {})", t.label(), hv.label())));
        }
    }
    for (name, s) in [("dt_bias", &d), ("decay", &decay)] {
        if s.len() != 1 || !same(&s[0], hv) {
            return Err(wrong(name, s, format!("({})", hv.label())));
        }
    }
    if w.len() != 1 || !same(&w[0], width) {
        return Err(wrong("weight", &w, format!("({})", width.label())));
    }
    if let Some(s0) = role("TotInitialState")
        && (s0.len() != 3 || !same(&s0[0], hv) || !same(&s0[1], width) || !same(&s0[2], width))
    {
        return Err(wrong("state", &s0, format!("({}, {}, {})", hv.label(), width.label(), width.label())));
    }
    Ok(if output == Some("RoState") { vec![hv.clone(), width.clone(), width.clone()] } else { v.clone() })
}

/// The result's shape of `lstm` and `gru`, the states of every step, and what `gumbel_softmax` needs, or the code and
/// message of what does not fit (Language.md 8.4, 2-bis e; 8.4, M4).
fn recurrent_rule(
    callee: &str,
    ttype: &str,
    shape: &[Dim],
    role: &dyn Fn(&str) -> Option<Vec<Dim>>,
    output: Option<&str>,
    values: &dyn Fn(&str) -> Vec<f64>,
) -> Result<Vec<Dim>, (&'static str, Text)> {
    let fit = |m: Text| (codes::INVALID_INDEX, m);
    let needs = |parameter: &str, example: &str| {
        (
            codes::SECOND_DATA_ARGUMENT,
            text!("`${operation}` needs `${parameter}`, as `${example}`", operation = callee, parameter, example),
        )
    };
    let shown = |s: &[Dim]| format!("({})", s.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
    let rank = shape.len();
    if ttype == "TtGumbelSoftmax" {
        if role("TotSeed").is_none() {
            return Err(needs("seed", "gumbel_softmax(x; seed = s)"));
        }
        if let Some(t) = values("GumbelTemperature").first()
            && *t <= 0.0
        {
            return Err(fit(text!("`${operation}`: `temperature = ${value}` is not greater than 0", operation = callee, value = t)));
        }
        return Ok(shape.to_vec());
    }
    let example = format!("{callee}(x; W, U)");
    let w = role("TotKernel").ok_or_else(|| needs("weight", &example))?;
    let u = role("TotRecurrentKernel").ok_or_else(|| needs("recurrent", &example))?;
    if !(2..=3).contains(&rank) {
        return Err(fit(text!(
            "`${operation}` takes an operand of ${least} to ${most} axes, not ${rank}",
            operation = callee,
            least = 2,
            most = 3,
            rank
        )));
    }
    if ttype == "TtGru" && output == Some("RoCell") {
        return Err(fit(text!("`${operation}` has no cell state: `output = \"cell\"` is only for `lstm`", operation = callee)));
    }
    let gates: i64 = if ttype == "TtLstm" { 4 } else { 3 };
    let known = |d: &Dim| (d.size() >= 0).then(|| d.size());
    // H from U, the gates times H rows of W and U, the I columns of W
    let hidden = u.get(1).and_then(known);
    let input = known(&shape[rank - 1]);
    let wrong = |name: &str, given: &[Dim], want: String| {
        fit(text!("`${operation}`: `${name}` has shape ${given}, not ${want}", operation = callee, name, given = shown(given), want))
    };
    let h = hidden.map_or("H".to_string(), |h| h.to_string());
    let rows = hidden.map_or(format!("{gates}H"), |h| (gates * h).to_string());
    let fits = |d: Option<&Dim>, n: Option<i64>| match (d.and_then(known), n) {
        (Some(a), Some(b)) => a == b,
        (None, _) => d.is_some(),
        _ => true,
    };
    if u.len() != 2 || !fits(u.first(), hidden.map(|h| gates * h)) {
        return Err(wrong("U", &u, format!("({rows}, {h})")));
    }
    let i = input.map_or("I".to_string(), |i| i.to_string());
    if w.len() != 2 || !fits(w.first(), hidden.map(|h| gates * h)) || !fits(w.get(1), input) {
        return Err(wrong("W", &w, format!("({rows}, {i})")));
    }
    for (r, name) in [("TotBias", "b"), ("TotRecurrentBias", "b_U")] {
        if let Some(b) = role(r)
            && (b.len() != 1 || !fits(b.first(), hidden.map(|h| gates * h)))
        {
            return Err(wrong(name, &b, format!("({rows})")));
        }
    }
    for (r, name) in [("TotInitialHidden", "h₀"), ("TotInitialCell", "c₀")] {
        let Some(st) = role(r) else { continue };
        if r == "TotInitialCell" && ttype == "TtGru" {
            return Err(fit(text!("`${operation}` has no cell state: `output = \"cell\"` is only for `lstm`", operation = callee)));
        }
        let batch = (rank == 3).then(|| shape[0].clone());
        let fine = match (st.len(), &batch) {
            (1, _) => fits(st.first(), hidden),
            (2, Some(n)) => fits(st.first(), known(n)) && fits(st.get(1), hidden),
            _ => false,
        };
        if !fine {
            let want = match &batch {
                Some(n) => format!("({h}) or ({}, {h})", n.label()),
                None => format!("({h})"),
            };
            return Err(wrong(name, &st, want));
        }
    }
    let mut out = shape.to_vec();
    out[rank - 1] = u.get(1).cloned().unwrap_or(Dim::N(-1));
    Ok(out)
}

/// The result's shape of unfold, fold, embedding_bag, cdist or pdist, or the code and message of what does not fit
/// (Language.md 8.4, 2-bis e).
fn patch_rule(
    callee: &str,
    ttype: &str,
    shape: &[Dim],
    role: &dyn Fn(&str) -> Option<Vec<Dim>>,
    values: &dyn Fn(&str) -> Vec<f64>,
) -> Result<Vec<Dim>, (&'static str, Text)> {
    let fit = |m: Text| (codes::INVALID_INDEX, m);
    let needs = |parameter: &str, example: &str| {
        (
            codes::SECOND_DATA_ARGUMENT,
            text!("`${operation}` needs `${parameter}`, as `${example}`", operation = callee, parameter, example),
        )
    };
    let rank = shape.len();
    let shown = |s: &[Dim]| format!("({})", s.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
    let wrong_rank = |least: usize, most: usize| {
        if least == most {
            fit(text!("`${operation}` takes an operand of ${count} axes, not ${rank}", operation = callee, count = least, rank))
        } else {
            fit(text!(
                "`${operation}` takes an operand of ${least} to ${most} axes, not ${rank}",
                operation = callee,
                least,
                most,
                rank
            ))
        }
    };
    match ttype {
        "TtUnfold" | "TtFold" => {
            let two = |def: &str, code: &str, default: Option<f64>| -> Result<Option<[i64; 2]>, (&'static str, Text)> {
                let v = values(def);
                match v.len() {
                    0 => Ok(default.map(|d| [d as i64; 2])),
                    1 => Ok(Some([v[0] as i64; 2])),
                    2 => Ok(Some([v[0] as i64, v[1] as i64])),
                    n => Err(fit(text!(
                        "`${parameter}` of `${operation}` takes one value or ${k}, one per spatial axis, not ${count}",
                        parameter = code,
                        operation = callee,
                        k = 2,
                        count = n
                    ))),
                }
            };
            let example = if ttype == "TtFold" { "fold(x; output_size = (4, 5), kernel_size = 2)" } else { "unfold(x; kernel_size = 2)" };
            let k = two("FoldKernelSize", "kernel_size", None)?.ok_or_else(|| needs("kernel_size", example))?;
            let d = two("FoldDilation", "dilation", Some(1.0))?.unwrap_or([1, 1]);
            let p = two("FoldPadding", "padding", Some(0.0))?.unwrap_or([0, 0]);
            let st = two("FoldStride", "stride", Some(1.0))?.unwrap_or([1, 1]);
            let windows = |l: [i64; 2]| -> Result<Vec<i64>, (&'static str, Text)> {
                (0..2)
                    .map(|j| {
                        let span = l[j] + 2 * p[j] - d[j] * (k[j] - 1) - 1;
                        if l[j] < 0 {
                            Ok(-1)
                        } else if span < 0 || st[j] < 1 {
                            Err(fit(text!(
                                "`${operation}`: the window does not fit axis ${axis}, of length ${length} with padding ${padding}",
                                operation = callee,
                                axis = j + 1,
                                length = l[j],
                                padding = p[j]
                            )))
                        } else {
                            Ok(span / st[j] + 1)
                        }
                    })
                    .collect()
            };
            let patch = k[0] * k[1];
            if ttype == "TtUnfold" {
                if rank != 3 && rank != 4 {
                    return Err(wrong_rank(3, 4));
                }
                let w = windows([shape[rank - 2].size(), shape[rank - 1].size()])?;
                let c = shape[rank - 3].size();
                let mut out = shape[..rank - 3].to_vec();
                out.push(Dim::N(if c < 0 { -1 } else { c * patch }));
                out.push(Dim::N(if w.contains(&-1) { -1 } else { w[0] * w[1] }));
                return Ok(out);
            }
            if rank != 2 && rank != 3 {
                return Err(wrong_rank(2, 3));
            }
            let o = two("FoldOutputSize", "output_size", None)?.ok_or_else(|| needs("output_size", example))?;
            let w = windows(o)?;
            let (rows, cols) = (shape[rank - 2].size(), shape[rank - 1].size());
            if (rows >= 0 && rows % patch != 0) || (cols >= 0 && cols != w[0] * w[1]) {
                return Err(fit(text!(
                    "`${operation}`: an operand of shape ${shape} is not C × ${patch} rows by ${count} windows",
                    operation = callee,
                    shape = shown(shape),
                    patch,
                    count = w[0] * w[1]
                )));
            }
            let mut out = shape[..rank - 2].to_vec();
            out.push(Dim::N(if rows < 0 { -1 } else { rows / patch }));
            out.push(Dim::N(o[0]));
            out.push(Dim::N(o[1]));
            Ok(out)
        }
        "TtEmbeddingBag" => {
            if rank != 2 {
                return Err(wrong_rank(2, 2));
            }
            let w = role("TotKernel").ok_or_else(|| needs("weight", "embedding_bag(I; weight = W)"))?;
            if w.len() != 2 {
                return Err(fit(text!(
                    "`${operation}`: the weight has shape ${shape}, not rows × columns",
                    operation = callee,
                    shape = shown(&w)
                )));
            }
            if let Some(ws) = role("TotPerSampleWeights")
                && (ws.len() != 2 || ws.iter().zip(shape).any(|(a, b)| a.size() >= 0 && b.size() >= 0 && a.size() != b.size()))
            {
                return Err(fit(text!(
                    "`${operation}`: `per_sample_weights` has shape ${given}, not the shape ${shape} of the ids",
                    operation = callee,
                    given = shown(&ws),
                    shape = shown(shape)
                )));
            }
            Ok(vec![shape[0].clone(), w[1].clone()])
        }
        "TtCdist" => {
            let Some(y) = role("TotRight") else { return Ok(shape.to_vec()) };
            let fits = rank >= 2
                && y.len() == rank
                && shape[..rank - 2].iter().zip(&y[..rank - 2]).all(|(a, b)| a.size() < 0 || b.size() < 0 || a.size() == b.size())
                && (shape[rank - 1].size() < 0 || y[rank - 1].size() < 0 || shape[rank - 1].size() == y[rank - 1].size());
            if !fits {
                return Err(fit(text!(
                    "`${operation}`: shapes ${a} and ${b} are not … × P × M and … × R × M",
                    operation = callee,
                    a = shown(shape),
                    b = shown(&y)
                )));
            }
            let mut out = shape[..rank - 1].to_vec();
            out.push(y[rank - 2].clone());
            Ok(out)
        }
        _ => {
            if rank != 2 {
                return Err(wrong_rank(2, 2));
            }
            let n = shape[0].size();
            Ok(vec![Dim::N(if n < 0 { -1 } else { n * (n - 1) / 2 })])
        }
    }
}

/// The roles of the operands of a calculus on samples, in their order, and how it is written (Language.md 8.4).
fn sample_roles(ttype: &str, given: usize) -> Option<(&'static [&'static str], &'static str)> {
    Some(match ttype {
        "TtSampledValue" => (&["TotSingle", "TotRight", "TotGrid"], "interp(x, y, p)"),
        "TtSampledIntegral" if given == 2 => (&["TotSingle", "TotRight"], "integrate(x, y)"),
        "TtSampledIntegral" => (
            &["TotSingle", "TotRight", "TotLowerLimit", "TotUpperLimit"],
            "integrate(x, y, a, b)",
        ),
        "TtSampledDerivative" => (&["TotSingle", "TotRight"], "differentiate(x, y; order = 1)"),
        "TtSampledSmooth" => (&["TotSingle", "TotRight"], "smooth(x, y; window = 5)"),
        "TtButterworth" | "TtChebyshev1" | "TtFirDesign" => (
            match given {
                3 => &["TotSingle", "TotFrequency", "TotFrequency"],
                _ => &["TotSingle", "TotFrequency"],
            },
            match ttype {
                "TtButterworth" => "butter(4, 10; rate = 100)",
                "TtChebyshev1" => "cheby1(4, 10; rate = 100, ripple = 1)",
                _ => "firwin(51, 10; rate = 100)",
            },
        ),
        "TtFilterOnce" => (&["TotSingle", "TotRight"], "filter(s, x)"),
        "TtFilterBothWays" => (&["TotSingle", "TotRight"], "filtfilt(s, x)"),
        "TtFilterResponse" => (&["TotSingle", "TotRight"], "freqz(s, f; rate = 100)"),
        "TtTwoWayAnova" => (&["TotSingle", "TotGroups", "TotSecondGroups"], "anova2(y, g, h)"),
        _ => return None,
    })
}

/// The result's shape of a calculus on samples: the abscissas a vector, a value for each, the limits numbers.
fn sample_rule(
    callee: &str,
    ttype: &str,
    x: &[Dim],
    role: &dyn Fn(&str) -> Option<Vec<Dim>>,
) -> Result<Vec<Dim>, (&'static str, Text)> {
    let shown = |s: &[Dim]| format!("({})", s.iter().map(Dim::label).collect::<Vec<_>>().join(", "));
    let y = role("TotRight").unwrap_or_default();
    let fits = x.len() == 1 && !y.is_empty() && (x[0].size() < 0 || y[0].size() < 0 || x[0].size() == y[0].size());
    if !fits {
        return Err((
            codes::INVALID_INDEX,
            text!(
                "`${operation}`: shapes ${a} and ${b} are not N abscissas and N values, one for each",
                operation = callee,
                a = shown(x),
                b = shown(&y)
            ),
        ));
    }
    for limit in ["TotLowerLimit", "TotUpperLimit"] {
        if let Some(s) = role(limit)
            && !s.is_empty()
        {
            return Err((
                codes::INVALID_INDEX,
                text!("`${operation}`: a limit of shape ${shape} is not a number", operation = callee, shape = shown(&s)),
            ));
        }
    }
    Ok(match ttype {
        "TtSampledValue" => role("TotGrid").unwrap_or_default().into_iter().chain(y[1..].iter().cloned()).collect(),
        "TtSampledIntegral" => y[1..].to_vec(),
        _ => y,
    })
}

/// The interpolations of `interp` and `integrate` that are computed, as the services name them.
const SAMPLE_MODES: &[(&str, &str)] =
    &[("linear", "AfiLinearPath"), ("cubic_spline", "AfiInterpCubicSplinesPath"), ("catmull_rom", "AfiCatmullRomSpline")];

/// The grid that a result of `meshgrid` is: a role the text cannot write, added for each name on the left.
const MESHGRID_OUTPUT: &str = "meshgrid output";

/// The names a setting takes as a string, each the enumeration it is held as (Language.md 8.4, 2-bis d and e).
pub(crate) const STRING_CHOICES: &[(&str, &str, &[(&str, &str)])] = &[
    (
        "TtTensorScatterReduce",
        "reduce",
        &[("sum", "SrkSum"), ("prod", "SrkProd"), ("mean", "SrkMean"), ("amax", "SrkAmax"), ("amin", "SrkAmin")],
    ),
    (
        "TtUpsample",
        "mode",
        &[
            ("nearest", "UmNearest"),
            ("nearest-exact", "UmNearestExact"),
            ("linear", "UmLinear"),
            ("bilinear", "UmBilinear"),
            ("bicubic", "UmBicubic"),
            ("trilinear", "UmTrilinear"),
        ],
    ),
    ("TtGridSample", "mode", &[("bilinear", "GsmBilinear"), ("nearest", "GsmNearest"), ("bicubic", "GsmBicubic")]),
    ("TtTensorMeshgrid", "indexing", &[("ij", "MgiIj"), ("xy", "MgiXy")]),
    (
        "TtTensorToDtype",
        "dtype",
        &[
            ("F64", "TdtF64"),
            ("F32", "TdtF32"),
            ("F16", "TdtF16"),
            ("BF16", "TdtBF16"),
            ("I64", "TdtI64"),
            ("I32", "TdtI32"),
            ("U32", "TdtU32"),
            ("U8", "TdtU8"),
        ],
    ),
    ("TtGridSample", "padding_mode", &[("zeros", "GpmZeros"), ("border", "GpmBorder"), ("reflection", "GpmReflection")]),
    ("TtSampledValue", "mode", SAMPLE_MODES),
    ("TtSampledIntegral", "mode", SAMPLE_MODES),
    (
        "TtTensorQuantile",
        "method",
        &[
            ("linear", "QmLinear"),
            ("hazen", "QmHazen"),
            ("weibull", "QmWeibull"),
            ("median_unbiased", "QmMedianUnbiased"),
            ("lower", "QmLower"),
            ("higher", "QmHigher"),
            ("midpoint", "QmMidpoint"),
            ("inverted_cdf", "QmInvertedCdf"),
        ],
    ),
    ("TtFourier", "norm", FOURIER_NORMS),
    ("TtInverseFourier", "norm", FOURIER_NORMS),
    ("TtRealFourier", "norm", FOURIER_NORMS),
    ("TtInverseRealFourier", "norm", FOURIER_NORMS),
    ("TtTaper", "window", WINDOWS),
    ("TtPowerSpectrum", "window", WINDOWS),
    ("TtConvolution", "mode", &[("full", "CmFull"), ("same", "CmSame"), ("valid", "CmValid")]),
    ("TtLossMse", "reduction", LOSS_REDUCTIONS),
    ("TtLossL1", "reduction", LOSS_REDUCTIONS),
    ("TtLossBceWithLogits", "reduction", LOSS_REDUCTIONS),
    ("TtLossCrossEntropy", "reduction", LOSS_REDUCTIONS),
    ("TtLossNll", "reduction", LOSS_REDUCTIONS),
    ("TtLossHuber", "reduction", LOSS_REDUCTIONS),
    ("TtEmbeddingBag", "mode", &[("sum", "EbmSum"), ("mean", "EbmMean"), ("max", "EbmMax")]),
    ("TtLstm", "output", &[("hidden", "RoHidden"), ("cell", "RoCell")]),
    ("TtGru", "output", &[("hidden", "RoHidden"), ("cell", "RoCell")]),
    ("TtGatedDeltaNet", "output", &[("hidden", "RoHidden"), ("state", "RoState"), ("cell", "RoCell")]),
    ("TtGatedDeltaNet", "gate_activation", &[("silu", "GdgSilu"), ("sigmoid", "GdgSigmoid")]),
    ("TtDecisionTree", "criterion", TREE_CRITERIA),
    ("TtRandomForest", "criterion", TREE_CRITERIA),
    ("TtGradientBoosting", "loss", &[("squared_error", "BlSquaredError"), ("log_loss", "BlLogLoss")]),
    ("TtButterworth", "kind", FILTER_KINDS),
    ("TtChebyshev1", "kind", FILTER_KINDS),
    ("TtFirDesign", "kind", FILTER_KINDS),
    ("TtFirDesign", "window", WINDOWS),
    ("TtTTest", "alternative", ALTERNATIVES),
    ("TtMannWhitney", "alternative", ALTERNATIVES),
    ("TtWilcoxon", "alternative", ALTERNATIVES),
    ("TtKolmogorovSmirnov", "alternative", ALTERNATIVES),
    ("TtFisherExact", "alternative", ALTERNATIVES),
    ("TtCorrelationTest", "method", &[("pearson", "CmtPearson"), ("spearman", "CmtSpearman"), ("kendall", "CmtKendall")]),
    (
        "TtPValueAdjust",
        "method",
        &[
            ("holm", "PamHolm"),
            ("bonferroni", "PamBonferroni"),
            ("hochberg", "PamHochberg"),
            ("hommel", "PamHommel"),
            ("fdr_bh", "PamFdrBh"),
            ("fdr_by", "PamFdrBy"),
        ],
    ),
];

const FILTER_KINDS: &[(&str, &str)] =
    &[("lowpass", "FkLowpass"), ("highpass", "FkHighpass"), ("bandpass", "FkBandpass"), ("bandstop", "FkBandstop")];
const ALTERNATIVES: &[(&str, &str)] = &[("two-sided", "TaTwoSided"), ("less", "TaLess"), ("greater", "TaGreater")];

const TREE_CRITERIA: &[(&str, &str)] = &[("gini", "TcGini"), ("entropy", "TcEntropy"), ("squared_error", "TcSquaredError")];

const LOSS_REDUCTIONS: &[(&str, &str)] = &[("mean", "LrMean"), ("sum", "LrSum"), ("none", "LrNone")];
const FOURIER_NORMS: &[(&str, &str)] = &[("backward", "FnBackward"), ("forward", "FnForward"), ("ortho", "FnOrtho")];
const WINDOWS: &[(&str, &str)] =
    &[("boxcar", "WkBoxcar"), ("hann", "WkHann"), ("hamming", "WkHamming"), ("blackman", "WkBlackman")];

const LIST_PARAMETERS: &[&str] =
    &["shape", "repeats", "dims", "shifts", "pad", "stride", "padding", "output_padding", "dilation", "kernel_size", "output_size", "size", "scale_factor"];

fn axis_of(dim: f64, rank: usize) -> Option<usize> {
    let r = rank as f64;
    match dim {
        d if d.fract() != 0.0 => None,
        d if d >= 1.0 && d <= r => Some(d as usize - 1),
        d if d <= -1.0 && d >= -r => Some((r + d) as usize),
        _ => None,
    }
}

/// The result's shape of a reduction or of an operation along an axis (Language.md 8.4, 2-bis c), from its operand's
/// shape and its `dim` (as written), `keepdim` and `k`.
fn axis_shape(ttype: &str, shape: &[Dim], (dim, keepdim, k): (Option<f64>, bool, Option<f64>)) -> Option<Vec<Dim>> {
    match ttype {
        "TtTensorSum" | "TtTensorMean" | "TtTensorProd" | "TtTensorVar" | "TtTensorMax" | "TtTensorMin"
        | "TtWeightedMean" | "TtWeightedVar" | "TtTensorQuantile" | "TtTensorMoment" | "TtTensorArgMax" | "TtTensorArgMin" | "TtTensorAny" | "TtTensorLogSumExp" => Some(match dim.map(|d| axis_of(d, shape.len())) {
            None if keepdim => vec![Dim::N(1); shape.len()],
            None => Vec::new(),
            Some(None) => shape.to_vec(),
            Some(Some(axis)) => {
                let mut out = shape.to_vec();
                if keepdim {
                    out[axis] = Dim::N(1);
                } else {
                    out.remove(axis);
                }
                out
            }
        }),
        "TtTensorCumSum" | "TtTensorSort" | "TtTensorArgSort" | "TtTensorLogSoftmax" | "TtTensorSoftmax" => Some(shape.to_vec()),
        "TtTensorTopK" => {
            let mut out = shape.to_vec();
            if let (Some(axis), Some(k)) = (axis_of(dim.unwrap_or(-1.0), shape.len()), k) {
                out[axis] = Dim::N(k as i64);
            }
            Some(out)
        }
        _ => None,
    }
}

fn in_order_roles(ttype: &str) -> Option<&'static [&'static str]> {
    const TWO: &[&str] = &["TotLeft", "TotRight"];
    if BINARY_IN_ORDER.contains(&ttype)
        || matches!(
            ttype,
            "TtTensorLogicalAnd"
                | "TtTensorLogicalOr"
                | "TtTensorLogicalXor"
                | "TtTensorBitwiseAnd"
                | "TtTensorBitwiseOr"
                | "TtTensorBitwiseXor"
        )
    {
        Some(TWO)
    } else if ttype == "TtTensorWhere" {
        Some(&["TotCondition", "TotLeft", "TotRight"])
    } else {
        None
    }
}

/// Whether an expression is a relation or a clause: its operands keep the statement's reading (Language.md 8.4).
fn is_logic_node(e: &ExprAst) -> bool {
    match e {
        ExprAst::Binary { op, .. } => is_relation(*op) || matches!(op, BinOp::And | BinOp::Or),
        ExprAst::Unary { op: UnOp::Not, .. } => true,
        _ => false,
    }
}

/// The element-wise operations on booleans or giving one (Language.md 8.4, booleans).
const BOOLEAN_OPS: [&str; 18] = [
    "TtTensorEq",
    "TtTensorNe",
    "TtTensorLt",
    "TtTensorLe",
    "TtTensorGt",
    "TtTensorGe",
    "TtTensorLogicalAnd",
    "TtTensorLogicalOr",
    "TtTensorLogicalNot",
    "TtTensorLogicalXor",
    "TtTensorBitwiseAnd",
    "TtTensorBitwiseOr",
    "TtTensorBitwiseXor",
    "TtTensorBitwiseNot",
    "TtTensorWhere",
    "TtTensorIsNan",
    "TtTensorIsInf",
    "TtTensorIndicator",
];

const BINARY_IN_ORDER: [&str; 5] = [
    "TtTensorAtan2",
    "TtTensorFmod",
    "TtTensorRemainder",
    "TtTensorMaximum",
    "TtTensorMinimum",
];

thread_local! {
    /// Does the definition being lowered (or the definition of the model being lowered) declare `π` or `pi`?
    static PI_DECLARED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static IM_DECLARED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `π` (`pi`) is the constant unless the definition declares the name (Language.md 4).
fn is_pi_constant(name: &str) -> bool {
    matches!(name, "π" | "pi") && !PI_DECLARED.with(|d| d.get())
}

/// `ⅈ` (`im`), the imaginary unit, unless the definition declares the name (Language.md 4).
fn is_imaginary_unit(name: &str) -> bool {
    name == "ⅈ" || name == "im" && !IM_DECLARED.with(|d| d.get())
}

/// Arithmetic of numbers with `ⅈ`: the parts of a complex number, of a real one too.
fn const_complex(e: &ExprAst) -> Option<(f64, f64)> {
    if let Some(v) = const_num(e) {
        return Some((v, 0.0));
    }
    match e {
        ExprAst::Ident { name, .. } if is_imaginary_unit(name) => Some((0.0, 1.0)),
        ExprAst::Unary { op: UnOp::Neg, expr, .. } => const_complex(expr).map(|(a, b)| (-a, -b)),
        ExprAst::SetLit { items, .. } | ExprAst::Tuple { items, .. } if items.len() == 1 => const_complex(&items[0]),
        ExprAst::Binary { op, left, right, .. } => {
            let ((a, b), (c, d)) = (const_complex(left)?, const_complex(right)?);
            match op {
                BinOp::Add => Some((a + c, b + d)),
                BinOp::Sub => Some((a - c, b - d)),
                BinOp::Mul | BinOp::Dot => Some((a * c - b * d, a * d + b * c)),
                BinOp::Div if d == 0.0 && c != 0.0 => Some((a / c, b / c)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether an expression is a number written with `ⅈ`.
fn is_complex_number(e: &ExprAst) -> bool {
    const_num(e).is_none() && const_complex(e).is_some()
}

/// The call that `I` becomes, where it is the identity (Language.md 2.5): no name of a file is written so.
const IDENTITY: &str = "𝕀 identity";

pub(crate) fn const_num(e: &ExprAst) -> Option<f64> {
    match e {
        ExprAst::Number { value, .. } => Some(*value),
        ExprAst::Ident { name, .. } if is_pi_constant(name) => Some(std::f64::consts::PI),
        ExprAst::Unary {
            op: UnOp::Neg, expr, ..
        } => const_num(expr).map(|v| -v),
        // `10¹¹`, `3·10⁷`, `1/2`: arithmetic of numbers is a number
        ExprAst::Binary { op, left, right, .. } => {
            let (a, b) = (const_num(left)?, const_num(right)?);
            match op {
                BinOp::Add => Some(a + b),
                BinOp::Sub => Some(a - b),
                BinOp::Mul | BinOp::Dot => Some(a * b),
                BinOp::Div if b != 0.0 => Some(a / b),
                BinOp::Pow => Some(a.powf(b)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The functions that act element by element on one operand: its axes are the result's (Language.md 8.4).
const ELEMENT_WISE: [&str; 43] = [
    "TtTensorSelu",
    "TtTensorMish",
    "TtTensorHardSigmoid",
    "TtTensorReal",
    "TtTensorImag",
    "TtTensorArg",
    "TtTensorConj",
    "TtTensorExp",
    "TtTensorLog",
    "TtTensorSqrt",
    "TtTensorAbs",
    "TtTensorNeg",
    "TtTensorCos",
    "TtTensorSin",
    "TtTensorTan",
    "TtTensorTanh",
    "TtTensorSinh",
    "TtTensorCosh",
    "TtTensorAcos",
    "TtTensorAsin",
    "TtTensorAtan",
    "TtTensorAcosh",
    "TtTensorAsinh",
    "TtTensorAtanh",
    "TtTensorErf",
    "TtTensorExpm1",
    "TtTensorLog1p",
    "TtTensorLog2",
    "TtTensorLog10",
    "TtTensorCeil",
    "TtTensorFloor",
    "TtTensorTrunc",
    "TtTensorRound",
    "TtTensorSign",
    "TtTensorReciprocal",
    "TtTensorRsqrt",
    "TtTensorReLu",
    "TtTensorGelu",
    "TtTensorSilu",
    "TtTensorSigmoid",
    "TtTensorIndicator",
    "TtTensorIsNan",
    "TtTensorIsInf",
];

/// The axes of an element-wise operation in index notation: those of the operand that has all the indices, else the
/// left one's and the right one's that are new (Language.md 8.4).
fn merged_axes(left: &[String], right: &[String]) -> Vec<String> {
    // an index read at the tuples of the other operand is on their axis
    let off = |axes: &[String], other: &[String]| -> Vec<String> {
        axes.iter().filter(|a| !other.iter().any(|t| covers(t, a))).cloned().collect()
    };
    let (left, right) = (off(left, right), off(right, left));
    if left.iter().all(|a| right.contains(a)) && right.len() > left.len() {
        return right;
    }
    let new = right.iter().filter(|a| !left.contains(a));
    left.iter().chain(new).cloned().collect()
}

/// The name of the axis over the tuples `(i, j)` of `E`: `E(i,j)`. An index is a single letter, so no index has this form.
fn tuple_axis(set: &str, indices: &[String]) -> String {
    format!("{set}({})", indices.join(","))
}

/// `E` of `E(i,j)`.
fn tuple_set_of(axis: &str) -> &str {
    axis.split('(').next().unwrap_or_default()
}

/// `i`, `j` of `E(i,j)`; none for an index.
fn tuple_letters(axis: &str) -> Vec<&str> {
    match axis.split_once('(') {
        Some((_, rest)) => rest.trim_end_matches(')').split(',').collect(),
        None => Vec::new(),
    }
}

/// Whether `index` is one of the indices of the tuple axis `axis`.
fn covers(axis: &str, index: &str) -> bool {
    tuple_letters(axis).contains(&index)
}

/// The components of the tuple that a sum over the indices `summed` keeps, all of them summed when it names none.
fn kept_components(axis: &str, summed: &[String]) -> Vec<usize> {
    tuple_letters(axis)
        .iter()
        .enumerate()
        .filter(|(_, i)| !summed.is_empty() && !summed.iter().any(|s| s == *i))
        .map(|(k, _)| k)
        .collect()
}

/// `axes` with the tuple axis `t` in the place of the first of its indices, and without the others.
fn on_tuples(axes: Vec<String>, t: &str) -> Vec<String> {
    let mut there = axes.iter().any(|a| a == t);
    let mut out = Vec::new();
    for a in axes {
        if !covers(t, &a) {
            out.push(a);
        } else if !there {
            there = true;
            out.push(t.to_string());
        }
    }
    out
}

/// A tuple as it is written, `(a, b)`.
fn tuple_text(names: &[String]) -> String {
    format!("({})", names.join(", "))
}

/// The steps that put an operand with the axes `own` on the axes `target`: nothing when they are already the last
/// ones of `target` in their order, or when it has none; with `full`, every axis of `target` is there at the end.
fn alignment(own: &[String], target: &[String], full: bool) -> Vec<AlignStep> {
    if own.is_empty() {
        return Vec::new();
    }
    let mut steps = Vec::new();
    let mut own = own.to_vec();
    // the axes that the target has as one tuple axis: first, then read at the tuples
    for t in target.iter().filter(|t| !own.contains(t)).cloned().collect::<Vec<_>>() {
        let (first, rest): (Vec<usize>, Vec<usize>) = (0..own.len()).partition(|k| covers(&t, &own[*k]));
        if first.is_empty() {
            continue;
        }
        let letters = tuple_letters(&t);
        let components = first
            .iter()
            .filter_map(|k| letters.iter().position(|l| *l == own[*k]))
            .collect();
        let order = [first.clone(), rest.clone()].concat();
        if order.iter().enumerate().any(|(i, k)| i != *k) {
            steps.push(AlignStep::Permute(order));
        }
        steps.push(AlignStep::Select(t.clone(), components));
        own = std::iter::once(t.clone()).chain(rest.iter().map(|k| own[*k].clone())).collect();
    }
    if (!full && target.ends_with(&own)) || own == target {
        return steps;
    }
    let place = |a: &String| target.iter().position(|t| t == a).unwrap_or(0);
    let mut order: Vec<usize> = (0..own.len()).collect();
    order.sort_by_key(|k| place(&own[*k]));
    if order.iter().enumerate().any(|(i, k)| i != *k) {
        steps.push(AlignStep::Permute(order.clone()));
    }
    let first = if full { 0 } else { place(&own[order[0]]) };
    for (k, t) in target.iter().enumerate().skip(first) {
        if !own.contains(t) {
            steps.push(AlignStep::Unsqueeze(k - first));
        }
    }
    steps
}

/// The shape of an element-wise operation (Language.md 5): the axes aligned from the last, an axis of length 1 takes
/// the length of the other, the longer shape gives the leading axes. G×1×G with G×G×G is G×G×G.
fn broadcast(l: &[Dim], r: &[Dim]) -> Vec<Dim> {
    let n = l.len().max(r.len());
    let at = |s: &[Dim], k: usize| (k + s.len()).checked_sub(n).map(|i| s[i].clone());
    (0..n)
        .map(|k| match (at(l, k), at(r, k)) {
            (Some(Dim::N(1)), Some(y)) => y,
            (Some(x), _) => x,
            (None, Some(y)) => y,
            (None, None) => Dim::N(1),
        })
        .collect()
}

fn matmul_shape(l: &[Dim], r: &[Dim]) -> Vec<Dim> {
    if l.is_empty() || r.is_empty() {
        return broadcast(l, r);
    }
    let mut s = l[..l.len() - 1].to_vec();
    if r.len() >= 2 {
        s.push(r[r.len() - 1].clone());
    }
    s
}

fn flatten_add<'e>(e: &'e ExprAst, out: &mut Vec<&'e ExprAst>) {
    match e {
        ExprAst::Binary {
            op: BinOp::Add,
            left,
            right,
            ..
        } => {
            flatten_add(left, out);
            out.push(right);
        }
        other => out.push(other),
    }
}

/// Whether every factor of a product `×` is an interval: a box, and not a domain of the plane along a height.
fn crosses_intervals(e: &ExprAst) -> bool {
    let mut factors = Vec::new();
    flatten_cross(e, &mut factors);
    factors.iter().all(|f| matches!(f, ExprAst::Interval { .. }))
}

fn flatten_cross<'e>(e: &'e ExprAst, out: &mut Vec<&'e ExprAst>) {
    match e {
        ExprAst::Binary {
            op: BinOp::Cross,
            left,
            right,
            ..
        } => {
            flatten_cross(left, out);
            flatten_cross(right, out);
        }
        other => out.push(other),
    }
}

/// The variable, the domain and the condition of `{x ∈ D | P}` (or `{x ∈ D : P}`, Language.md 8.18).
fn sets_comprehension(e: &ExprAst) -> Option<(&str, &ExprAst, &ExprAst)> {
    match e {
        ExprAst::Call { callee, data_args, role_args, .. }
            if (callee == crate::forms::COMPREHENSION || callee == crate::forms::PART) && data_args.len() == 3 && role_args.is_empty() =>
        {
            match &data_args[0].value {
                ExprAst::Ident { name, .. } => Some((name.as_str(), &data_args[1].value, &data_args[2].value)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// `y` renamed `x` in a condition: alone, and as the index of `v_y`; an inner binder of `y` keeps its own.
fn rename_member(e: &mut ExprAst, y: &str, x: &str) {
    match e {
        ExprAst::Ident { name, .. } if name == y => *name = x.to_string(),
        ExprAst::Ident { name, .. } => {
            if let Some(base) = name.strip_suffix(&format!("_{y}")) {
                *name = format!("{base}_{x}");
            }
        }
        ExprAst::BigOp { var, .. } if var == y => {}
        _ => {
            for c in crate::derivative::children(e) {
                rename_member(c, y, x);
            }
        }
    }
}

fn flatten_union(e: &ExprAst, out: &mut Vec<String>) {
    match e {
        ExprAst::Binary {
            op: BinOp::Union,
            left,
            right,
            ..
        } => {
            flatten_union(left, out);
            flatten_union(right, out);
        }
        ExprAst::Ident { name, .. } => out.push(name.clone()),
        _ => {}
    }
}

fn stmt_span(s: &StmtAst) -> Span {
    match s {
        StmtAst::Let { span, .. }
        | StmtAst::LetBe { span, .. }
        | StmtAst::Define { span, .. }
        | StmtAst::Objective { span, .. }
        | StmtAst::Constraints { span, .. }
        | StmtAst::Forall { span, .. }
        | StmtAst::Equation { span, .. }
        | StmtAst::Event { span, .. }
        | StmtAst::PatchConditions { span, .. }
        | StmtAst::Opaque { span, .. }
        | StmtAst::Uses { span, .. }
        | StmtAst::Bind { span, .. }
        | StmtAst::Stored { span, .. } => *span,
    }
}

/// The `where` of a family over a set whose members come with the run (Language.md 8.7).
fn family_data(name: &str) -> Text {
    text!("`${name}` has one value for each member of a set that comes with the run: give it in the inputs", name)
}

/// A name as a superscript, `L` as `ᴸ`, where each of its letters has one.
fn raised(name: &str) -> String {
    const LETTERS: &str = "AᴬBᴮDᴰEᴱGᴳHᴴIᴵJᴶKᴷLᴸMᴹNᴺOᴼPᴾRᴿTᵀUᵁVⱽWᵂ";
    let one = |c: char| LETTERS.chars().step_by(2).zip(LETTERS.chars().skip(1).step_by(2)).find(|(l, _)| *l == c);
    let raised: Option<String> = name.chars().map(|c| one(c).map(|(_, r)| r)).collect();
    raised.unwrap_or_else(|| name.to_string())
}

/// The families of a definition: bases of symbols declared `∀ ℓ` or used with `⁽ˡ⁾` in a block.
fn collect_families(body: &[DefBodyItem], out: &mut HashSet<String>) {
    fn from_name(n: &str, out: &mut HashSet<String>) {
        if let Some(i) = n.find("⁽ˡ") {
            out.insert(n[..i].to_string());
        }
    }
    fn expr(e: &ExprAst, out: &mut HashSet<String>) {
        match e {
            ExprAst::Ident { name, .. } => from_name(name, out),
            ExprAst::Binary { left, right, .. } => {
                expr(left, out);
                expr(right, out);
            }
            ExprAst::Unary { expr: x, .. }
            | ExprAst::Postfix { expr: x, .. }
            | ExprAst::Sqrt { expr: x, .. }
            | ExprAst::Abs { expr: x, .. }
            | ExprAst::Norm { expr: x, .. } => expr(x, out),
            ExprAst::Call {
                data_args, role_args, ..
            } => {
                for a in data_args.iter().chain(role_args) {
                    expr(&a.value, out);
                }
            }
            ExprAst::Index { target, .. } => expr(target, out),
            _ => {}
        }
    }
    fn stmt(s: &StmtAst, out: &mut HashSet<String>) {
        match s {
            StmtAst::Let { decls, .. } => {
                for d in decls {
                    if let DeclAst::Domain { names, .. } = d {
                        for n in names {
                            from_name(n, out);
                        }
                    }
                }
            }
            StmtAst::Define { lhs, expr: e, .. } => {
                if let DefineLhs::Single(n) = lhs {
                    from_name(n, out);
                }
                expr(e, out);
            }
            StmtAst::Forall { body, .. } => {
                for s in body {
                    stmt(s, out);
                }
            }
            _ => {}
        }
    }
    for item in body {
        match item {
            DefBodyItem::Section { stmts, .. } => {
                for s in stmts {
                    stmt(s, out);
                }
            }
            DefBodyItem::Stmt(s) => stmt(s, out),
        }
    }
}

/// `T_{world→tcp}` -> (`world`, `tcp`).
fn coord_pair(name: &str) -> Option<(String, String)> {
    let inner = name.strip_prefix("T_{")?.strip_suffix('}')?;
    let (a, b) = inner.split_once('→')?;
    Some((a.trim().to_string(), b.trim().to_string()))
}

/// The sense and the unknowns of the objective of `body` when formula `s` names one that is not `known` yet: `r ≔ X w + b − y`,
/// then `min_{w, b} mean(r ⊙ r)` (Language.md 8.5).
pub(crate) fn unknowns_of<'b>(
    body: &'b [DefBodyItem],
    s: &StmtAst,
    known: &dyn Fn(&str) -> bool,
) -> Option<(bool, &'b [UnknownAst])> {
    fn names(s: &StmtAst, out: &mut Vec<String>) {
        match s {
            StmtAst::Define { expr, .. } => idents_of(expr, out),
            StmtAst::Forall { body, .. } => body.iter().for_each(|s| names(s, out)),
            _ => {}
        }
    }
    let mut used = Vec::new();
    names(s, &mut used);
    used.retain(|n| !known(n));
    if used.is_empty() {
        return None;
    }
    let stmts = body.iter().flat_map(|i| match i {
        DefBodyItem::Section { stmts, .. } => stmts.as_slice(),
        DefBodyItem::Stmt(s) => std::slice::from_ref(s),
    });
    stmts.into_iter().find_map(|s| match s {
        StmtAst::Objective { maximize, unknowns, .. } if unknowns.iter().any(|u| u.names.iter().any(|n| used.contains(n))) => {
            Some((*maximize, unknowns.as_slice()))
        }
        _ => None,
    })
}

/// `svd₄` -> (`svd`, Some(4)).
/// The identifiers an expression uses.
pub(crate) fn idents_of(e: &ExprAst, out: &mut Vec<String>) {
    match e {
        ExprAst::Ident { name, .. } => out.push(name.clone()),
        ExprAst::Binary { left, right, .. } => {
            idents_of(left, out);
            idents_of(right, out);
        }
        ExprAst::Unary { expr, .. }
        | ExprAst::Postfix { expr, .. }
        | ExprAst::Norm { expr, .. }
        | ExprAst::Abs { expr, .. }
        | ExprAst::Sqrt { expr, .. } => idents_of(expr, out),
        ExprAst::BigOp { set, body, .. } => {
            idents_of(set, out);
            idents_of(body, out);
        }
        ExprAst::Tuple { items, .. } | ExprAst::SetLit { items, .. } | ExprAst::OrderedLit { items, .. } => {
            items.iter().for_each(|i| idents_of(i, out))
        }
        ExprAst::MatrixLit { rows, .. } => rows.iter().flatten().for_each(|i| idents_of(i, out)),
        ExprAst::Interval { low, high, .. } => {
            idents_of(low, out);
            idents_of(high, out);
        }
        ExprAst::Call {
            callee,
            data_args,
            role_args,
            ..
        } => {
            // `x (W)` is a product when `x` is a value (§5)
            out.push(callee.clone());
            data_args.iter().chain(role_args).for_each(|a| idents_of(&a.value, out))
        }
        ExprAst::Index { target, .. } => idents_of(target, out),
        ExprAst::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            idents_of(cond, out);
            idents_of(then_branch, out);
            idents_of(else_branch, out);
        }
        ExprAst::Number { .. } | ExprAst::StringLit { .. } => {}
    }
}

/// A path that is absolute, starts from the home directory, or climbs with `..`: it could leave data-root.
fn escapes_data_root(p: &str) -> bool {
    let p = p.replace('\\', "/");
    p.starts_with('/') || p.starts_with('~') || p.get(1..2) == Some(":") || p.split('/').any(|c| c == "..")
}

fn split_subscript_number(callee: &str) -> (String, Option<i64>) {
    let mut base = String::new();
    let mut digits = String::new();
    for c in callee.chars() {
        match c {
            '₀'..='₉' => digits.push((b'0' + (c as u32 - '₀' as u32) as u8) as char),
            _ if digits.is_empty() => base.push(c),
            _ => {}
        }
    }
    let base = base.trim_end_matches('_').to_string();
    (base, digits.parse().ok())
}

/// `band_{−l,u}` subscript `-1,1` -> (1, 1).
fn band_widths(sub: &str) -> (i64, i64) {
    let mut it = sub
        .split(',')
        .map(|s| s.trim().replace('−', "-").parse::<i64>().unwrap_or(0));
    let l = it.next().unwrap_or(0).abs();
    let u = it.next().unwrap_or(0).abs();
    (l, u)
}

fn json_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn json_value(e: &ExprAst) -> String {
    match const_num(e) {
        Some(v) => fmt_num(v),
        None => json_str(&print_expr(e)),
    }
}

pub(crate) fn print_domain(d: &DomainAst) -> String {
    let base = match &d.kind {
        DomainKind::Real => "ℝ".to_string(),
        DomainKind::RealPos => "ℝ₊".to_string(),
        DomainKind::Int => "ℤ".to_string(),
        DomainKind::Nat => "ℕ".to_string(),
        DomainKind::Point(region) => region.clone(),
        DomainKind::Bool => "𝔹".to_string(),
        DomainKind::Complex => "ℂ".to_string(),
        DomainKind::Interval(a, b) => format!("[{}, {}]", print_expr(a), print_expr(b)),
        DomainKind::Product(ds) => ds.iter().map(print_domain).collect::<Vec<_>>().join(" × "),
        DomainKind::SetExpr(e) => print_expr(e),
    };
    if d.shape.is_empty() {
        base
    } else {
        format!("{base}^{{{}}}", d.shape.join("×"))
    }
}

/// The source form of an expression (domains, set members, symbols in values, the factors a message names).
pub fn print_expr(e: &ExprAst) -> String {
    match e {
        ExprAst::Number { value, unit, .. } => match unit {
            Some(u) => format!("{} {u}", fmt_num(*value)),
            None => fmt_num(*value),
        },
        ExprAst::Ident { name, .. } => name.clone(),
        ExprAst::StringLit { value, .. } => value.clone(),
        ExprAst::Interval {
            low,
            high,
            low_closed,
            high_closed,
            ..
        } => format!(
            "{}{}, {}{}",
            if *low_closed { '[' } else { '(' },
            print_expr(low),
            print_expr(high),
            if *high_closed { ']' } else { ')' }
        ),
        ExprAst::Binary { op, left, right, .. } => {
            let level = binding(e);
            // an exponent that is an expression is written in braces
            let right = match (op, right.as_ref()) {
                (BinOp::Pow, r) => match r {
                    ExprAst::Number { .. } | ExprAst::Ident { .. } => print_expr(r),
                    ExprAst::SetLit { .. } => print_expr(r),
                    r => format!("{{{}}}", print_expr(r)),
                },
                (_, r) => print_at(r, level + 1),
            };
            format!("{}{}{right}", print_at(left, level), operator(*op))
        }
        ExprAst::Unary { op, expr, .. } => {
            let sign = match op {
                UnOp::Neg => "−",
                UnOp::Not => "¬",
                UnOp::Nabla => "∇",
                UnOp::Laplacian => "∇²",
            };
            format!("{sign}{}", print_at(expr, 6))
        }
        ExprAst::Postfix { op, expr, .. } => {
            let mark = match op {
                PostfixOp::Transpose => "ᵀ",
                PostfixOp::Adjoint => "ᴴ",
                PostfixOp::Inverse => "⁻¹",
                PostfixOp::PseudoInv => "†",
                PostfixOp::Factorial => "!",
                PostfixOp::Closure => "⁺",
                PostfixOp::ReflexiveClosure => "*",
            };
            format!("{}{mark}", print_at(expr, 8))
        }
        ExprAst::Tuple { items, .. } | ExprAst::OrderedLit { items, .. } => format!("({})", print_list(items)),
        ExprAst::SetLit { items, .. } => format!("{{{}}}", print_list(items)),
        ExprAst::MatrixLit { rows, .. } => {
            format!("[{}]", rows.iter().map(|r| print_list(r)).collect::<Vec<_>>().join("; "))
        }
        ExprAst::Call {
            callee,
            subscript,
            data_args,
            role_args,
            ..
        } => {
            let args = |args: &[CallArg]| {
                let one = |a: &CallArg| match &a.name {
                    Some(n) => format!("{n} = {}", print_expr(&a.value)),
                    None => print_expr(&a.value),
                };
                args.iter().map(one).collect::<Vec<_>>().join(", ")
            };
            let names: Vec<String> = data_args.iter().map(|a| print_expr(&a.value)).collect();
            match (callee.as_str(), names.as_slice()) {
                ("TtDerivative", [f, variables @ ..]) if !variables.is_empty() => {
                    let below: String = variables
                        .chunk_by(|x, y| x == y)
                        .map(|same| format!("∂{}{}", same[0], crate::derivative::superscript(same.len())))
                        .collect();
                    return format!("∂{}{f}/{below}", crate::derivative::superscript(variables.len()));
                }
                ("TtTimeDerivative", [x]) => return format!("∂{x}/∂t"),
                (ty, names) if is_array_derivative(ty) => {
                    let name = crate::derivative::OF_ARRAYS.iter().find(|(_, t, ..)| *t == ty).map(|(n, ..)| *n);
                    return format!("{}({})", name.unwrap_or(ty), names.join(", "));
                }
                ("TtFunctionValue", [f, args @ ..]) => return format!("({f})({})", args.join(", ")),
                ("vector", items) => return format!("({})", items.join(", ")),
                ("range_sum" | "range_prod", [e, x, a, b]) => {
                    let sign = if callee == "range_sum" { "Σ" } else { "Π" };
                    let high = if b.chars().count() == 1 { b.clone() } else { format!("{{{b}}}") };
                    return format!("{sign}_{{{x}={a}}}^{high} {e}");
                }
                // the forms of a mesh (Language.md 8.15), as they are written
                (crate::forms::OVER, [e, region]) => {
                    let region = if region.chars().count() > 1 { format!("{{{region}}}") } else { region.clone() };
                    return format!("∫_{region} {e}");
                }
                (crate::forms::VALUE, [u]) => return u.clone(),
                (crate::forms::VALUE, [u, at @ ..]) => return format!("{u}({})", at.join(", ")),
                (crate::forms::GRADIENT, [u]) => return format!("∇{u}"),
                (crate::forms::NORMAL, []) => return "n".into(),
                (crate::forms::DOUBLE_DOT, [a, b]) => return format!("{a} : {b}"),
                (crate::forms::PART, [x, region, c]) => return format!("{{{x} ∈ {region} : {c}}}"),
                (crate::forms::COMPREHENSION, [x, set, c]) => return format!("{{{x} ∈ {set} | {c}}}"),
                (crate::forms::SUBSET_EQ | crate::forms::PROPER_SUBSET, [a, b]) => return format!("{a} {callee} {b}"),
                ("integral", [e, x, a, b]) => {
                    let limit = |s: &str| match s.chars().count() {
                        1 => s.to_string(),
                        _ => format!("{{{}}}", s.trim_start_matches('+')),
                    };
                    return format!("∫_{}^{} {e} d{x}", limit(a), limit(b));
                }
                _ => {}
            }
            let name = match subscript {
                Some(s) if s.chars().count() > 1 => format!("{callee}_{{{s}}}"),
                Some(s) => format!("{callee}_{s}"),
                None => callee.clone(),
            };
            match role_args.is_empty() {
                true => format!("{name}({})", args(data_args)),
                false => format!("{name}({}; {})", args(data_args), args(role_args)),
            }
        }
        ExprAst::Index { target, indices, .. } => {
            let one = |i: &IndexSlice| match &i.end {
                _ if i.whole => ":".to_string(),
                Some(end) => format!("{}:{}", print_expr(&i.start), print_expr(end)),
                None => print_expr(&i.start),
            };
            let indices = indices.iter().map(one).collect::<Vec<_>>().join(", ");
            format!("{}[{indices}]", print_at(target, 8))
        }
        ExprAst::Norm { expr, kind, .. } => match kind {
            Some(k) => format!("‖{}‖_{k}", print_expr(expr)),
            None => format!("‖{}‖", print_expr(expr)),
        },
        ExprAst::Abs { expr, .. } => format!("|{}|", print_expr(expr)),
        ExprAst::Sqrt { expr, .. } => format!("√({})", print_expr(expr)),
        ExprAst::BigOp {
            op,
            var,
            tuple,
            summed,
            set,
            body,
            ..
        } => {
            let quantifier = match op {
                BigOpKind::Forall => Some("∀"),
                BigOpKind::Exists => Some("∃"),
                BigOpKind::ExistsOne => Some("∃!"),
                _ => None,
            };
            if let Some(q) = quantifier {
                return format!("{q} {var} ∈ {}: {}", print_expr(set), print_expr(body));
            }
            let sign = if *op == BigOpKind::Sum { 'Σ' } else { 'Π' };
            let set = print_expr(set);
            let bound = match (tuple.is_empty(), summed.is_empty()) {
                (true, _) => format!("{var} ∈ {set}"),
                (false, true) => format!("({}) ∈ {set}", tuple.join(", ")),
                (false, false) => format!("{} : ({}) ∈ {set}", summed.join(", "), tuple.join(", ")),
            };
            format!("{sign}_{{{bound}}} {}", print_at(body, 5))
        }
        ExprAst::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => format!(
            "if {} then {} else {}",
            print_expr(cond),
            print_expr(then_branch),
            print_expr(else_branch)
        ),
    }
}

/// `3`, `2×3`, `1` for a scalar.
/// Whether `ty` is a derivative with respect to an array (Language.md 8.11, M8).
fn is_array_derivative(ty: &str) -> bool {
    crate::derivative::OF_ARRAYS.iter().any(|(_, t, ..)| *t == ty)
}

fn shape_text(shape: &[Dim]) -> String {
    match shape {
        [] => "ℝ".to_string(),
        dims => format!("ℝ^{{{}}}", dims.iter().map(Dim::label).collect::<Vec<_>>().join("×")),
    }
}

fn print_list(items: &[ExprAst]) -> String {
    items.iter().map(print_expr).collect::<Vec<_>>().join(", ")
}

/// `e` where an operator of this level wants it: in parentheses when it binds less.
fn print_at(e: &ExprAst, level: u8) -> String {
    if binding(e) < level {
        format!("({})", print_expr(e))
    } else {
        print_expr(e)
    }
}

/// How tightly an expression holds together (Language.md 4), from 0.
fn binding(e: &ExprAst) -> u8 {
    match e {
        ExprAst::Binary { op, .. } => match op {
            BinOp::Or => 1,
            BinOp::And => 2,
            BinOp::Add | BinOp::Sub | BinOp::Union | BinOp::Inter | BinOp::SetDiff => 4,
            BinOp::Mul
            | BinOp::Div
            | BinOp::Solve
            | BinOp::Dot
            | BinOp::Cross
            | BinOp::Outer
            | BinOp::Hadamard
            | BinOp::Conv
            | BinOp::Compose => 5,
            BinOp::Pow => 7,
            _ => 3,
        },
        ExprAst::BigOp { .. } => 4,
        ExprAst::If { .. } => 0,
        ExprAst::Unary { .. } => 6,
        ExprAst::Number { unit: Some(_), .. } => 5,
        _ => 9,
    }
}

/// An operator between its operands, with the spaces around it.
fn operator(op: BinOp) -> &'static str {
    match op {
        BinOp::Or => " ∨ ",
        BinOp::And => " ∧ ",
        BinOp::Eq => " = ",
        BinOp::Le => " ≤ ",
        BinOp::Ge => " ≥ ",
        BinOp::PsdGe => " ⪰ ",
        BinOp::PsdLe => " ⪯ ",
        BinOp::In => " ∈ ",
        BinOp::NotIn => " ∉ ",
        BinOp::Lt => " < ",
        BinOp::Gt => " > ",
        BinOp::Ne => " ≠ ",
        BinOp::Add => " + ",
        BinOp::Sub => " − ",
        BinOp::Mul => " ",
        BinOp::Div => " / ",
        BinOp::Solve => " \\ ",
        BinOp::Dot => " · ",
        BinOp::Cross => " × ",
        BinOp::Outer => " ⊗ ",
        BinOp::Hadamard => " ⊙ ",
        BinOp::Conv => " ∗ ",
        BinOp::Pow => "^",
        BinOp::Union => " ∪ ",
        BinOp::Inter => " ∩ ",
        BinOp::SetDiff => " ∖ ",
        BinOp::Compose => " ∘ ",
    }
}

/// `ẋ = …`: the symbol whose time derivative is the left side of an equation, and the order of the derivative.
fn derivative_of(relation: &ExprAst) -> Option<(String, usize)> {
    let ExprAst::Binary {
        op: BinOp::Eq, left, ..
    } = relation
    else {
        return None;
    };
    let mut e: &ExprAst = left;
    let mut order = 0;
    while let ExprAst::Call { callee, data_args, .. } = e {
        if callee != "TtTimeDerivative" || data_args.len() != 1 {
            return None;
        }
        order += 1;
        e = &data_args[0].value;
    }
    match e {
        ExprAst::Ident { name, .. } if order > 0 => Some((name.clone(), order)),
        _ => None,
    }
}

/// A size of a decomposition's result: the rows (m) or columns (n) of the operand, or k = min(m, n) (the rank of a
/// truncated SVD).
#[derive(Clone, Copy)]
enum Side {
    M,
    N,
    K,
}

/// One result of a decomposition: its `MatrixDecomposition` field, `MatrixPurpose`, `MatrixType`, rows, columns.
type DecompResult = (&'static str, &'static str, &'static str, Side, Side);

/// The decompositions of Language.md 8.4: call, type, results in the order written, whether the operand is square.
const DECOMPOSITIONS: &[(&str, &str, &[DecompResult], bool)] = &[
    (
        "svd",
        "TtSvdTruncated",
        &[
            ("leftMatrixId", "MpSvdU", "MtDense", Side::M, Side::K),
            ("diagMatrixId", "MpSvdSigma", "MtDiagonal", Side::K, Side::K),
            ("rightMatrixId", "MpSvdV", "MtDense", Side::K, Side::N),
        ],
        false,
    ),
    (
        "lu",
        "TtLuDecomp",
        &[
            ("leftMatrixId", "MpLuL", "MtDense", Side::N, Side::N),
            ("rightMatrixId", "MpLuU", "MtDense", Side::N, Side::N),
        ],
        true,
    ),
    (
        "qr",
        "TtQrDecomp",
        &[
            ("leftMatrixId", "MpQrQ", "MtDense", Side::M, Side::K),
            ("rightMatrixId", "MpQrR", "MtDense", Side::K, Side::N),
        ],
        false,
    ),
    ("chol", "TtCholeskyDecomp", &[("leftMatrixId", "MpCholL", "MtDense", Side::N, Side::N)], true),
    (
        "ldl",
        "TtLDLDecomp",
        &[
            ("leftMatrixId", "MpLdlL", "MtDense", Side::N, Side::N),
            ("diagMatrixId", "MpLdlD", "MtDiagonal", Side::N, Side::N),
        ],
        true,
    ),
    (
        "qrp",
        "TtQrPivotDecomp",
        &[
            ("leftMatrixId", "MpQrQ", "MtDense", Side::M, Side::K),
            ("diagMatrixId", "MpQrR", "MtDense", Side::K, Side::N),
            ("rightMatrixId", "MpQrP", "MtPermutation", Side::N, Side::N),
        ],
        false,
    ),
    (
        "ldlp",
        "TtLDLPivotDecomp",
        &[
            ("leftMatrixId", "MpLdlL", "MtDense", Side::N, Side::N),
            ("diagMatrixId", "MpLdlD", "MtDense", Side::N, Side::N),
        ],
        true,
    ),
    (
        "eigh",
        "TtEigh",
        &[
            ("diagMatrixId", "MpEigValues", "MtDiagonal", Side::N, Side::N),
            ("leftMatrixId", "MpEigVectors", "MtDense", Side::N, Side::N),
        ],
        true,
    ),
];

/// `L ≔ chol(A)`: a single result that is a decomposition, not an operation of an expression.
fn is_decomposition_call(expr: &ExprAst) -> bool {
    matches!(expr, ExprAst::Call { callee, data_args, .. }
        if data_args.len() == 1 && DECOMPOSITIONS.iter().any(|(b, _, r, _)| r.len() == 1 && b == callee))
}
