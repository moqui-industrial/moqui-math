# `.math` Language Specification (`moqui-math`)

## 1. Overview & Separation Principle (D1)

A `.math` file is **purely declarative** (AMPL `.mod` / `.dat` separation):
- `definition` blocks declare abstract symbols, domains, sets, equations, objectives, constraints, and opaque signatures (`MathModelDef`).
- `model` blocks bind concrete values, initial guesses, external tensor weights, and solving methods (`MathModel`).
- `graph` and `category` blocks declare finite graphs and category presentations as structured data.

No imperative loops (`for`, `while`), imperative conditionals (`if ... { ... }`), repeated assignments to the same symbol, service calls, entity declarations, or embedded code are permitted.

---

## 2. Lexical Specification

### 2.1 Identifiers & Unicode Categories
- Identifiers follow Unicode XID (`unicode-ident`: `XID_Start` followed by `XID_Continue`), plus mathematical Greek/script letters commonly used in notation (`ℝ`, `ℤ`, `ℕ`, `𝔹`, `𝒢`, `𝒯`, `𝓜`, `Γ`, `Ω`, `Σ`, `Π`, `γ`, `β`, `ζ`, `ω`, `ν`, `ρ`, `ℓ`, `Δ`, `∇`, `∂`).
- **Subscripts and superscripts** are normalized to canonical base + index/exponent forms:
  - Unicode subscript digits `₀..₉` and letters (`ᵢ`, `ⱼ`, `ₙ`, `ₗ`, etc.) normalize to `_...`.
  - Unicode superscripts `⁰..⁹`, `⁽`, `⁾`, `ˡ`, `⁺`, `⁻` normalize to `^(...)` or `^{...}`.
  - Postfix operators `ᵀ`, `⁻¹`, `†` normalize to transpose, inverse, pseudoinverse.
  - Time derivatives `ẋ`, `ẍ` normalize to `dot(x)`, `ddot(x)`.

### 2.2 Comments & Layout
- Line comments begin with `%` and run to end of line.
- Significant indentation (`INDENT` / `DEDENT` / `NL`) delimits bodies of `definition`, section headings, `model`, `s.t.`/`subject to`, `∀ ...:`, `graph`, and `category`.

### 2.3 Numbers, Units, and Strings
- Numeric literals: integers (`42`), decimals (`0.12`), scientific notation (`1e-5`, `1.5e+3`), and Unicode superscript exponents (`10⁻⁵` ≡ `1e-5`, `10⁻⁶` ≡ `1e-6`).
- Optional SI/Moqui unit suffix after a numeric literal or domain (e.g. `rad/s`, `m`, `s`, `m²/s`, `kg/m³`, `USD`).
- Strings: double-quoted `"..."` with standard escapes (`\"`, `\\`, `\n`).

### 2.4 ASCII Aliases
Canonical formatting uses Unicode; the lexer always accepts these ASCII equivalents:

| Unicode | ASCII | Unicode | ASCII |
| --- | --- | --- | --- |
| `≔` | `:=` | `∈` | `in` |
| `∀` | `forall` | `≤`, `≥`, `≠` | `<=`, `>=`, `!=` |
| `Σ`, `Π` | `sum`, `prod` | `ℝ`, `ℝ₊`, `ℤ`, `ℕ`, `𝔹` | `R`, `R+`, `Z`, `N`, `B` (also `Real`, `Int`, `Nat`, `Bool`) |
| `×` | `x` (in `shape` and `set_expr`) | `ᵀ`, `⁻¹`, `†` | `'` or `^T`, `^-1`, `^+` |
| `‖x‖` | `norm(x)` | `⊗`, `⊙`, `·` | `outer`, `hadamard`, `dot` |
| `←` | `<-` | `ẋ`, `ẍ` | `dot(x)`, `ddot(x)` |
| `∖`, `∪`, `∩` | `minus`, `union`, `inter` | `—r→`, `↦`, `∘` | `-r->`, `\|->`, `o` |

---

## 3. Normative Grammar (EBNF)

```ebnf
file         = { definition | model | graph | category } ;

definition   = "definition" ident [ string ] ":" ident "," ident NL INDENT { section | stmt } DEDENT ;
section      = heading "." NL INDENT { stmt } DEDENT ;
heading      = word { word } ;

model        = "model" ident "≔" ident [ "solved" "by" ident ] NL [ INDENT { instance } DEDENT ] ;
instance     = "where" binding { "," binding } NL { INDENT binding { "," binding } NL DEDENT }
             | "where" "in" string [ "verified" "by" string ] ":" NL INDENT { load_line } DEDENT
             | "starting" "from" binding { "," binding } NL ;
binding      = ( target | tuple_target ) "=" ( expr | matrix_lit | set_lit | domain ) ;
tuple_target = "(" target { "," target } ")" ;
load_line    = target "←" string { "," target "←" string } [ quantifier ] NL ;
target       = ident [ superscript ] ;

stmt         = let | define | objective | constraints | forall | equation | opaque ;
let          = "let" decl { "," decl } [ quantifier ] NL
             | "let" ident_list "be" word { word } NL ;
decl         = ident_list "∈" domain [ unit ] [ "as" ident_list ]
             | ident "=" ( expr | set_lit | ordered_lit | matrix_lit | set_expr ) ;
define       = lhs "≔" expr [ string ] NL ;
lhs          = target [ "(" ident_list ")" ]
             | target target { target }
             | "(" target ";" target { "," target } ")" ;
objective    = ( "max_" | "min_" ) "{" unknown { "," unknown } "}" expr NL ;
unknown      = ident_list "∈" domain [ "," relation ] ;
constraints  = ( "s.t." | "subject" "to" ) NL INDENT { [ ident ":" ] relation [ quantifier ] NL } DEDENT ;
forall       = "∀" ident "∈" ident ":" NL INDENT { stmt } DEDENT ;
equation     = relation { "," relation } [ "in" set_expr ] NL
             | relation "on" ident { "," relation "on" ident } NL
             | ident "empty" NL ;
opaque       = ident ":" domain "→" domain "implemented" "by" string [ "(" ident ")" ] NL ;

graph        = "graph" ident [ string ] NL INDENT { vertex_set | edge_line | attribute } DEDENT ;
vertex_set   = "V" "=" "{" vertex { "," vertex } "}" NL ;
vertex       = ident [ string ] ;
edge_line    = edge { "," edge } NL ;
edge         = ident arrow ident { arrow ident } ;
arrow        = "—" ident "→" ;
attribute    = ident "(" ident ")" "=" ( string | number [ unit ] ) { "," ident "(" ident ")" "=" ( string | number [ unit ] ) } NL ;

category     = "category" ident [ string ] ":" ident NL INDENT { cat_stmt } DEDENT ;
cat_stmt     = "objects" vertex { "," vertex } NL
             | ident "=" ident { "×" ident } NL
             | ident ":" ident "→" ident [ "↦" qualified_name ] NL
             | ident "=" ident { "∘" ident } NL ;

quantifier   = "∀" ident "∈" set_expr ;
domain       = ( "ℝ" | "ℝ₊" | "ℤ" | "ℕ" | "𝔹" ) [ "^" ( dim | "{" dim { "×" dim } "}" ) ]
             | interval { "×" interval } | set_expr ;
interval     = ( "[" | "(" ) expr "," expr ( "]" | ")" ) ;
dim          = number | ident ;
unit         = ident { ( "·" | "/" ) ident } [ superscript ] ;

relation     = expr rel_op expr { rel_op expr } ;
rel_op       = "=" | "≤" | "≥" | "<" | ">" | "≠" ;
atom         = number [ unit ] | target [ subscript ] [ "[" index_list "]" ] [ "(" expr ")" ]
             | "(" expr ")" | tuple_lit | "‖" expr "‖" [ "_" atom ] | "|" expr "|" | "√" atom
             | call | big_op | "if" expr "then" expr "else" expr ;
subscript    = "_" ( ident | number | "{" { any_but_brace } "}" ) ;
call         = ident [ subscript ] "(" arg_list [ ";" arg_list ] ")" ;
arg_list     = arg { "," arg } ;
arg          = ident "=" expr | expr ;
big_op       = ( "Σ" | "Π" ) "_" "{" ident "∈" set_expr "}" atom ;
index_list   = index { "," index } ;
index        = expr [ ":" expr ] ;
set_expr     = ident | set_lit | interval | set_expr ( "∪" | "∩" | "∖" | "×" ) set_expr ;
set_lit      = "{" item { "," item } "}" ;
ordered_lit  = "(" item { "," item } ")" ;
tuple_lit    = "(" expr "," expr { "," expr } ")" ;
matrix_lit   = "[" row { ( ";" | NL ) row } "]" ;
row          = expr { expr } ;
```

---

## 4. Operator Precedence & Associativity

From lowest to highest precedence:
1. Logical OR (`∨`, `or`) — left-associative
2. Logical AND (`∧`, `and`) — left-associative
3. Logical NOT (`¬`, `not`) — prefix
4. Relations (`=`, `≤`, `≥`, `<`, `>`, `≠`) — non-associative (chains allowed only as range bounds `a ≤ x ≤ b`)
5. Addition / subtraction (`+`, `−`) — left-associative
6. Multiplicative (`x W` juxtaposition = matrix/scalar product, `·`, `⊗`, `⊙`, `*`, `/`) — left-associative
7. Unary negation (`−`) — prefix
8. Exponentiation & superscripts (`^`) — right-associative
9. Postfix (`ᵀ`, `⁻¹`, `†`, `!`)
10. Call, subscript, and indexing (`f(...)`, `A[i, j]`)

---

## 5. Type, Shape, Indexing & Role Rules

- **Declaration before use**: Every symbol (variable, matrix, tensor, function, set, coordinate system) must be declared in `let`, objective unknown, or prior `≔` before use.
- **Type-directed parsing**:
  - `A B` is multiplication if `A` and `B` are values.
  - `x(t)` is function application if `x` is a declared function (`ApproximatedFunction`), otherwise multiplication.
  - `Σ` on LHS of `≔` is a declared matrix/symbol; `Σ_{j∈J}` is summation (`TtTensorSum`).
  - `(a, b)` after `let L =` is an ordered set; in expressions or `where` it is a vector.
- **1-based indexing (D12)**: All user-facing indices (`A[1:2, 1:2]`, `x[1]`, `band_{-1,1}`) are 1-based inclusive. Index `0` in 1-based indexing raises `M007`. Lowering converts to 0-based exclusively in `lower::index_base`.
- **Role binding (ADR 0005)**: Arguments after `;` in a catalog call must match by explicit `name = expr` or by symbol homonymy (stripping superscripts/indices, e.g. `W_q⁽ˡ⁾` → `W_q`, `γ₁⁽ˡ⁾` → `γ`). Positional fallback after `;` is forbidden (`M005`).
- **Deterministic IDs (ADR 0008)**: Top-level IDs use `<Definition>_<ASCII_symbol>`, operands `${transformationId}_Op_${i}`, axes `${tensorId}_Axis_${i}`, parameters `${parentKey}.${parameterCode}`, data `${modelId}_Data_${n}`. IDs exceeding 40 chars truncate to `<first 31 chars>_<8 hex chars of sha256(full_id)>`. Collisions emit `M015`.

---

## 6. Diagnostic Error Catalog

| Code | Meaning |
| --- | --- |
| `M001` | Lexical error (unterminated string, invalid character or literal) |
| `M002` | Syntax / parse error |
| `M003` | Undeclared symbol |
| `M004` | Incompatible tensor/matrix shapes or broadcast mismatch |
| `M005` | Positional argument after `;` where named or homonymous role is required |
| `M006` | Unknown or duplicate role / parameter name in catalog call |
| `M007` | Index out of bounds or 0-based index violation (1-based required) |
| `M008` | Incompatible or unknown physical unit |
| `M009` | External file path (`←`) outside configured `data-root` |
| `M010` | `∀` loop over an unordered set (must be ordered `(a, b)`) |
| `M011` | Ambiguous `Σ` usage |
| `M012` | Decision unknown declared outside `max`/`min` subscript |
| `M013` | Imperative / procedural construct (`for`, `while`, statement `if`) forbidden |
| `M014` | Duplicate symbol definition |
| `M015` | Deterministic 40-char ID collision |
| `M016` | Unknown catalog operation or enum ID |

---

## 7. Construct → `MathEntities.xml` Mapping (T2.5)

Every entity and field below matches `entity/MathEntities.xml`:

| `.math` Construct | Entity | Fields |
| --- | --- | --- |
| `definition D "nome" : Tipo, Uso` | `moqui.math.MathModelDef` | `mathModelDefId`, `modelName`, `modelTypeEnumId`, `usageContextEnumId` |
| `.math` source attachment | `moqui.math.MathModelDefContent` | `mathModelDefContentId`, `mathModelDefId`, `contentTypeEnumId` (`MmCntMath`), `contentLocation` |
| `implemented by "m.onnx" (Onnx)` | `moqui.math.MathModelDefContent` | `mathModelDefContentId`, `mathModelDefId`, `contentTypeEnumId` (`MmCntOnnx`), `contentLocation` |
| `model M ≔ D solved by S` | `moqui.math.MathModel` | `mathModelId`, `mathModelDefId`, `solvingMethodEnumId`, `statusId`, `sourceEnumId` |
| `let A ∈ ℝ^{2×3}` / `B = [...]` | `moqui.math.Matrix` / `MatrixComponent` | `matrixId`, `symbol`, `rows`, `cols`, `purposeEnumId`, `domainSpaceEnumId`, `codomainSpaceEnumId`; `matrixComponentId`, `rowIndex`, `colIndex`, `realValue` |
| `let v ∈ ℝ^3` | `moqui.math.Vector` / `VectorComponent` | `vectorId`, `symbol`, `dimensions`; `componentIndex`, `numericValue` |
| `let 𝒯 ∈ ℝ^{10×10×10}` | `moqui.math.Tensor` / `TensorAxis` | `tensorId`, `symbol`, `rank`, `dataTypeEnumId`; `axisIndex`, `axisSize`, `axisPurposeEnumId` |
| `W_te ← "wte.npy"` | `moqui.math.TensorContent` | `tensorContentId`, `tensorId`, `contentLocation`, `contentTypeEnumId`, `arrayChecksum` |
| `let ζ ∈ [0, 1] as damping` | `moqui.math.ParameterDef` | `parameterDefId`, `parameterCode`, `parameterName`, `parameterTypeEnumId`, `purposeEnumId`, `minValue`, `maxValue` |
| `where ζ = 0.12 rad/s` | `moqui.math.Parameter` | `parameterId`, `parameterDefId`, `parameterAlias`, `numericValue`, `parameterUomId` |
| `C ≔ A B` / `ReLU(h)` / `max_{...}` | `moqui.math.Transformation` | `transformationId`, `name`, `symbol`, `transformationTypeEnumId`, `purposeEnumId`, `resultMatrixId`, `resultVectorId`, `resultTensorId`, `resultFunctionId` |
| Operands / roles in call | `moqui.math.TransformationOperand` | `transformationId`, `operandIndex`, `operandTypeEnumId`, `operandMatrixId`, `operandVectorId`, `operandTensorId`, `operandTransformationId`, `operandParameterId` |
| `x(t) ≔ ...` | `moqui.math.ApproximatedFunction` | `approximatedFunctionId`, `symbol`, `vectorSpaceEnumId`, `codomainTypeEnumId`, `dataStorageEnumId` |
| `U Σ Vᵀ ≔ svd₄(A)` | `moqui.math.MatrixDecomposition` | `transformationId`, `decompositionTypeEnumId`, `rankApproximation`, `leftMatrixId`, `diagMatrixId`, `rightMatrixId` |
| `(𝒢; U⁽⁰⁾, ...) ≔ tucker(𝒯)` | `moqui.math.TensorDecomposition` / `TensorDecompositionFactor` | `transformationId`, `decompositionTypeEnumId`, `coreTensorId`; `factorIndex`, `factorMatrixId` |
| `diag(A)`, `triu(A)`, `band_{−1,1}(A)`, `A[1:2, 1:2]` | `DiagonalExtraction`, `TriangularExtraction`, `BandExtraction`, `BlockMatrixExtraction` | `transformationId`, `axisOffset` / `triangleTypeEnumId` / `lowerBand`, `upperBand` / `rowStart`, `rowEnd`, `colStart`, `colEnd` |
| `ν ≔ ‖A‖_F` | `moqui.math.NormResult` | `transformationId`, `targetTypeEnumId`, `normTypeEnumId`, `normValue` |
| `let world, tcp be coordinate systems`, `T_{world→tcp} ≔ A` | `CoordinateSystem`, `CoordinateSystemTransformation` | `coordinateSystemId`, `symbol`; `transformationId`, `sourceSystemId`, `targetSystemId`, `matrixId` |
| `max_{x} ...`, `u = ... on Γ_lid` | `moqui.math.MathModelData` | `mathModelDataId`, `mathModelId`, `dataPurposeEnumId`, `matrixId`, `vectorId`, `parameterId`, `transformationId`, `meshGroupId` |
| `hex(Ω; ...)` / `Γ_lid` | `moqui.math.Mesh` / `MeshGroup` | `meshId`, `meshTypeEnumId`, `purposeEnumId`; `meshGroupId`, `meshId`, `groupName` |
| `graph G` / `V` / `u —r→ v` | `Graph`, `GraphVertex`, `GraphEdge` | `graphId`, `graphName`; `graphVertexId`, `label`; `graphEdgeId`, `fromVertexId`, `toVertexId`, `label` |
| `category C : Small` | `Category`, `CategoryObject`, `Morphism`, `UniversalConstruction` | `categoryId`, `categoryTypeEnumId`; `objectId`, `objectName`; `morphismId`, `domainObjectId`, `codomainObjectId`, `serviceName`; `constructionTypeEnumId` |

---

## 8. Performance

- **T3.8 (`bench_10k_lines_under_one_second`, release)**: A generated 10,000-line `.math` file (`definition BigModel` with 9,998 assignments) translates in **0.06s** (< 1.0s budget).
- **C toolchain check**: `cargo tree -e build -i cc` is empty (`math-lang` has zero C/C++ build dependencies).
