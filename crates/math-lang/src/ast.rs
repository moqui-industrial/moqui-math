//! AST definitions for `.math` with source spans on every node.

use crate::diag::Span;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileAst {
    pub items: Vec<TopItem>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TopItem {
    Definition(DefinitionAst),
    Model(ModelAst),
    Graph(GraphAst),
    Category(CategoryAst),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DefinitionAst {
    pub name: String,
    pub label: Option<String>,
    pub model_type: String,
    pub usage_context: String,
    pub body: Vec<DefBodyItem>,
    pub span: Span,
    /// The occurrences of components the definition uses, in the order written (Language.md 11.10): its bill.
    #[serde(default)]
    pub composition: Vec<CompositionAst>,
}

/// One occurrence of a component (Language.md 11.10).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositionAst {
    pub occurrence: String,
    pub component: String,
    pub span: Span,
    /// The inputs of the occurrence bound to a symbol of the definition (Language.md 5, 11.10): the translation checks
    /// the symbol's sets against the sets each input is declared over.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound: Vec<BoundInputAst>,
    /// The sets of the component the occurrence leaves free (`o.A`): the first argument over one gives it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub free: Vec<String>,
}

/// An input of a component bound to a symbol (`o: x = q`), with the axes of its declaration as the expansion renamed
/// them (`ℝ^{O×I}` with `I` bound to `J` is `[O, J]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundInputAst {
    pub input: String,
    pub argument: String,
    pub axes: Vec<String>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DefBodyItem {
    Section {
        heading: String,
        stmts: Vec<StmtAst>,
        span: Span,
    },
    Stmt(StmtAst),
}

/// The value of an engine setting (Language.md 8.6): a number, or the `enumCode` of a choice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SettingValue {
    Number(f64),
    Name(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelAst {
    pub name: String,
    pub target: String,
    pub solving_method: Option<String>,
    /// `solved by LibTorchTraining over N`: the set of the examples, with its span (Language.md 8.14).
    #[serde(default)]
    pub over: Option<(String, Span)>,
    /// `with ClarabelMaxIter = 400, ArgminLineSearch = HagerZhang, …`: engine settings by `parameterDefId`, with their
    /// span.
    #[serde(default)]
    pub settings: Vec<(String, SettingValue, Span)>,
    pub instances: Vec<InstanceAst>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum InstanceAst {
    Where {
        bindings: Vec<BindingAst>,
        span: Span,
    },
    WhereIn {
        dir: String,
        verified_by: Option<String>,
        loads: Vec<LoadLineAst>,
        span: Span,
    },
    StartingFrom {
        bindings: Vec<BindingAst>,
        span: Span,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BindingAst {
    pub targets: Vec<String>,
    pub value: ExprAst,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadLineAst {
    /// `s ← "file"` and `s ← "file.safetensors"["name"]`: the symbol, the file, the name of a tensor in it.
    pub loads: Vec<(String, String, Option<String>)>,
    pub quantifier: Option<QuantifierAst>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantifierAst {
    /// Empty when `tuple` binds the indices.
    pub var: String,
    /// The indices of `∀ (i, j) ∈ E` (Language.md 8.10); empty for one variable over a set.
    #[serde(default)]
    pub tuple: Vec<String>,
    pub set: ExprAst,
    pub span: Span,
    /// The further variables of one `∀`: `∀ i ∈ I, j ∈ J` has `j ∈ J` here.
    #[serde(default)]
    pub also: Vec<QuantifierAst>,
}

impl QuantifierAst {
    /// Every binder of the `∀`, the first included.
    pub fn binders(&self) -> impl Iterator<Item = &QuantifierAst> {
        std::iter::once(self).chain(&self.also)
    }
}

/// What `let a, b be …` declares.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BeKind {
    /// `be coordinate systems`
    Coordinates,
    /// `be sets`, `be a set`, `be an ordered set`, `be ordered sets`: members given by the model or the run.
    Set { ordered: bool },
    /// `be an object`, `be objects`: roles that a `CategoryObject` of each model plays (Language.md 11.17).
    Object,
}

impl BeKind {
    /// The kind named by the words after `be`; `None` for words the language does not define.
    pub fn of(words: &str) -> Option<Self> {
        let w: Vec<&str> = words.split_whitespace().filter(|w| !matches!(*w, "a" | "an")).collect();
        match w.as_slice() {
            ["coordinate", "system" | "systems"] => Some(Self::Coordinates),
            ["set" | "sets"] => Some(Self::Set { ordered: false }),
            ["ordered", "set" | "sets"] => Some(Self::Set { ordered: true }),
            ["object" | "objects"] => Some(Self::Object),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StmtAst {
    Let {
        decls: Vec<DeclAst>,
        quantifier: Option<QuantifierAst>,
        span: Span,
    },
    LetBe {
        names: Vec<String>,
        kind: String,
        /// `in ℝ³` after `be coordinate systems`: the space the systems are in (Language.md 8.3).
        space: Option<DomainAst>,
        span: Span,
    },
    Define {
        lhs: DefineLhs,
        expr: ExprAst,
        label: Option<String>,
        span: Span,
    },
    Objective {
        maximize: bool,
        /// `find x ∈ X such that …` (Language.md 8.5): a point where the relations hold, nothing to minimize; the
        /// expression is then the number 0 and is not lowered.
        #[serde(default)]
        find: bool,
        unknowns: Vec<UnknownAst>,
        expr: ExprAst,
        span: Span,
    },
    Constraints {
        items: Vec<ConstraintAst>,
        span: Span,
    },
    Forall {
        var: String,
        set_name: String,
        body: Vec<StmtAst>,
        span: Span,
    },
    /// `rel, rel [in D]`: equations, with the domain they hold on; `rel ∀ v ∈ V`: a weak form (Language.md 8.15).
    Equation {
        relations: Vec<ExprAst>,
        domain: Option<ExprAst>,
        #[serde(default)]
        quantifier: Option<QuantifierAst>,
        span: Span,
    },
    /// `stop when a = b`: an event that ends the integration (Language.md 8.5).
    Event {
        relation: ExprAst,
        span: Span,
    },
    /// `u = v on Γ_a, u = 0 on Γ_b, Γ_c empty`: one condition per patch.
    PatchConditions {
        conditions: Vec<PatchConditionAst>,
        span: Span,
    },
    Opaque {
        name: String,
        domain: DomainAst,
        codomain: DomainAst,
        location: String,
        content_type: Option<String>,
        /// Written without `implemented by`: an operation that each use of the definition binds (Language.md 11.13).
        #[serde(default)]
        formal: bool,
        /// The units written after the domain and after the codomain (`F : ℝ^X [m] → ℝ^X [N]`).
        #[serde(default)]
        units: (Option<String>, Option<String>),
        span: Span,
    },
    /// `uses D as o₁, o₂`: occurrences of the definition `D` (Language.md 11.10); the expansion takes them away.
    Uses {
        component: String,
        occurrences: Vec<String>,
        /// `, ℓ ∈ L`: the index and the ordered set of occurrences over a set (Language.md 11.10, 4b).
        #[serde(default)]
        over: Option<(String, String)>,
        /// `uses D(A, B) as o`: the operations bound to the formals of `D`, in their order (Language.md 11.13).
        #[serde(default)]
        operations: Vec<String>,
        span: Span,
    },
    /// `o: x = e, y = f`: the inputs of the occurrence `o` that are bound (Language.md 11.10).
    Bind {
        occurrence: String,
        bindings: Vec<(String, ExprAst)>,
        /// `, ℓ ∈ K`: the members whose occurrences the bindings are of (Language.md 11.10, 4b).
        #[serde(default)]
        over: Option<(String, ExprAst)>,
        span: Span,
    },
    /// An occurrence of a component of the database (Language.md 11.11): the expansion writes it in place of the
    /// component's formulas, and the lowering copies the component's records for it.
    Stored {
        component: String,
        /// The occurrence as the definition names it (`a1`, `p.a1` inside another component); empty in the
        /// component's own body, before the expansion.
        occurrence: String,
        /// What each name of the component stands for in the definition: a name or a number.
        names: Vec<(String, ExprAst)>,
        /// The computed symbols as the definition names them, with their domains.
        outputs: Vec<(String, DomainAst)>,
        /// The applications `F(a)` of a formal in this statement's formula (Language.md 11.13): the
        /// `TtFunctionValue` of each, its formal, and its argument as the component names it (empty when it is an
        /// expression); after the expansion, the name of the value that the application reads instead.
        #[serde(default)]
        applications: Vec<(String, String, String)>,
        span: Span,
    },
}

/// A boundary condition: `relation on patch`, or `patch empty` (no relation); or the start of a field, `relation at t = 0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchConditionAst {
    pub relation: Option<ExprAst>,
    pub patch: String,
    /// The time of `u = g at t = 0` (Language.md 8.15), whose patch is empty.
    pub time: Option<ExprAst>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DeclAst {
    Domain {
        names: Vec<String>,
        domain: DomainAst,
        unit: Option<String>,
        aliases: Vec<String>,
        span: Span,
    },
    Value {
        name: String,
        expr: ExprAst,
        span: Span,
    },
    /// `E ⊆ I × J`, `E = {(a, b), …} ⊆ I × J`: tuple sets (Language.md 8.10).
    Tuples {
        names: Vec<String>,
        over: Vec<String>,
        members: Option<ExprAst>,
        span: Span,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DefineLhs {
    Single(String),
    Function { name: String, args: Vec<String> },
    Multi(Vec<String>),
    Tucker { core: String, factors: Vec<String> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnknownAst {
    pub names: Vec<String>,
    pub domain: DomainAst,
    /// The bounds written after the domain, `0 ≤ x ≤ 9, −12 ≤ y ≤ 12`, in order.
    pub bounds: Vec<ExprAst>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstraintAst {
    pub label: Option<String>,
    pub relation: ExprAst,
    pub quantifier: Option<QuantifierAst>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainAst {
    pub kind: DomainKind,
    pub shape: Vec<String>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DomainKind {
    Real,
    RealPos,
    Int,
    Nat,
    Bool,
    Complex,
    Interval(Box<ExprAst>, Box<ExprAst>),
    Product(Vec<DomainAst>),
    SetExpr(Box<ExprAst>),
    /// `(x, y) ∈ Ω`: the coordinates of a point of a region (Language.md 8.15).
    Point(String),
}

/// `from —label:weight→ to`, or `from —label— to` without a direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeAst {
    pub from: String,
    pub label: String,
    pub to: String,
    pub weight: Option<f64>,
    pub directed: bool,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphAst {
    pub name: String,
    pub label: Option<String>,
    pub vertices: Vec<(String, Option<String>, Span)>,
    pub edges: Vec<EdgeAst>,
    pub attributes: Vec<(String, String, ExprAst, Span)>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryAst {
    pub name: String,
    pub label: Option<String>,
    pub cat_type: String,
    pub objects: Vec<(String, Option<String>, Span)>,
    pub products: Vec<(String, Vec<String>, Span)>,
    pub morphisms: Vec<(String, String, String, Option<String>, Span)>,
    pub compositions: Vec<(String, Vec<String>, Span)>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExprAst {
    Number {
        value: f64,
        unit: Option<String>,
        span: Span,
    },
    Ident {
        name: String,
        span: Span,
    },
    StringLit {
        value: String,
        span: Span,
    },
    Tuple {
        items: Vec<ExprAst>,
        span: Span,
    },
    SetLit {
        items: Vec<ExprAst>,
        span: Span,
    },
    OrderedLit {
        items: Vec<ExprAst>,
        span: Span,
    },
    MatrixLit {
        rows: Vec<Vec<ExprAst>>,
        span: Span,
    },
    Interval {
        low: Box<ExprAst>,
        high: Box<ExprAst>,
        low_closed: bool,
        high_closed: bool,
        span: Span,
    },
    Call {
        callee: String,
        subscript: Option<String>,
        data_args: Vec<CallArg>,
        role_args: Vec<CallArg>,
        span: Span,
    },
    Index {
        target: Box<ExprAst>,
        indices: Vec<IndexSlice>,
        span: Span,
    },
    Norm {
        expr: Box<ExprAst>,
        kind: Option<String>,
        span: Span,
    },
    Abs {
        expr: Box<ExprAst>,
        span: Span,
    },
    Sqrt {
        expr: Box<ExprAst>,
        span: Span,
    },
    BigOp {
        op: BigOpKind,
        /// Empty when `tuple` binds the indices.
        var: String,
        /// The indices of `(i, j) ∈ E` (Language.md 8.10); empty for one variable over a set.
        #[serde(default)]
        tuple: Vec<String>,
        /// Those before the `:` of `Σ_{j : (i, j) ∈ E}`; empty when the sum is over all the tuples.
        #[serde(default)]
        summed: Vec<String>,
        set: Box<ExprAst>,
        body: Box<ExprAst>,
        span: Span,
    },
    Binary {
        op: BinOp,
        left: Box<ExprAst>,
        right: Box<ExprAst>,
        span: Span,
    },
    Unary {
        op: UnOp,
        expr: Box<ExprAst>,
        span: Span,
    },
    Postfix {
        op: PostfixOp,
        expr: Box<ExprAst>,
        span: Span,
    },
    If {
        cond: Box<ExprAst>,
        then_branch: Box<ExprAst>,
        else_branch: Box<ExprAst>,
        span: Span,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallArg {
    pub name: Option<String>,
    pub value: ExprAst,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexSlice {
    pub start: ExprAst,
    pub end: Option<ExprAst>,
    /// `:` alone: the whole axis of a tensor slice (`start` is then `1`, unused).
    #[serde(default)]
    pub whole: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BigOpKind {
    Sum,
    Prod,
    /// `∀ x ∈ A: P`, `∃ x ∈ A: P`, `∃! x ∈ A: P` (Language.md 8.18): one bound variable each, nested for more.
    Forall,
    Exists,
    ExistsOne,
}

impl BigOpKind {
    /// Whether this is a quantifier, a boolean of its body over a finite set (Language.md 8.18).
    #[must_use]
    pub fn is_quantifier(self) -> bool {
        matches!(self, Self::Forall | Self::Exists | Self::ExistsOne)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinOp {
    Or,
    And,
    Eq,
    Le,
    Ge,
    PsdGe, // ⪰: the left minus the right is positive semidefinite
    PsdLe, // ⪯
    In,    // ∈ in a constraint: a row of a table (Language.md 8.5)
    NotIn, // ∉
    Lt,
    Gt,
    Ne,
    Add,
    Sub,
    Mul, // juxtaposition or *
    Div,
    Solve,    // \ : `A \ b` solves A x = b
    Dot,      // ·
    Cross,    // ×
    Outer,    // ⊗
    Hadamard, // ⊙
    Conv,     // ∗
    Pow,      // ^
    Union,    // ∪
    Inter,    // ∩
    SetDiff,  // ∖
    Compose,  // ∘
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnOp {
    Neg,
    Not,
    Nabla,
    Laplacian,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PostfixOp {
    Transpose,
    /// The conjugate transpose, `Aᴴ`.
    Adjoint,
    Inverse,
    PseudoInv,
    Factorial,
    /// `R⁺`, the transitive closure of a relation in 𝔹 (Language.md 8.19).
    Closure,
    /// `R*`, the reflexive and transitive closure (Language.md 8.19).
    ReflexiveClosure,
}

impl ExprAst {
    pub fn span(&self) -> Span {
        match self {
            ExprAst::Number { span, .. }
            | ExprAst::Ident { span, .. }
            | ExprAst::StringLit { span, .. }
            | ExprAst::Tuple { span, .. }
            | ExprAst::SetLit { span, .. }
            | ExprAst::OrderedLit { span, .. }
            | ExprAst::MatrixLit { span, .. }
            | ExprAst::Interval { span, .. }
            | ExprAst::Call { span, .. }
            | ExprAst::Index { span, .. }
            | ExprAst::Norm { span, .. }
            | ExprAst::Abs { span, .. }
            | ExprAst::Sqrt { span, .. }
            | ExprAst::BigOp { span, .. }
            | ExprAst::Binary { span, .. }
            | ExprAst::Unary { span, .. }
            | ExprAst::Postfix { span, .. }
            | ExprAst::If { span, .. } => *span,
        }
    }
}
