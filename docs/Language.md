# `.math` Language Specification (`moqui-math`)

## 1. Overview & Separation Principle (D1)

A `.math` file is **purely declarative**. It separates the formulation from the data used for each scenario.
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
  - Time derivatives `ẋ`, `ẍ` normalize to `dot(x)`, `ddot(x)`: a name whose first letter carries a dot above
    (precomposed `ẋ`, `ẏ`, …, or U+0307) or, for the second derivative, a diaeresis (`ẍ` or U+0308) is the
    derivative of the name without the mark.

- **`max_` and `min_`** are the optimisation operator only when `{` follows (`max_{x ∈ ℝ₊} …`). Otherwise the
  underscore joins the name: `max_load`, `min_x`, `Diet_min` are identifiers.

### 2.2 Comments & Layout
- Line comments begin with `%` and run to end of line.
- Significant indentation (`INDENT` / `DEDENT` / `NL`) delimits bodies of `definition`, section headings, `model`, `s.t.`/`subject to`, `∀ ...:`, `graph`, and `category`.

### 2.3 Numbers, Units, and Strings
- Numeric literals: integers (`42`), decimals (`0.12`), scientific notation (`1e-5`, `1.5e+3`), and Unicode superscript exponents (`10⁻⁵` ≡ `1e-5`, `10⁻⁶` ≡ `1e-6`), and the printed fractions `½`, `¼`, `¾`, `⅓`, `⅔`.
- Optional SI/Moqui unit suffix after a numeric literal or domain (e.g. `rad/s`, `m`, `s`, `m²/s`, `kg/m³`, `USD`).
  A unit name that is also a symbol of the definition makes the literal ambiguous: with `let A ∈ ℝ^{2×2}`,
  `b ≔ 2 A` could be 2 amperes or twice A, so it is M031. Write `2 · A` (or `2*A`) for the product, or rename
  the symbol.
- Written bare, a unit is made of the names the parser knows as units: `m`, `cm`, `mm`, `km`, `m²`, `m³`, `s`, `ms`,
  `rad`, `deg`, `kg`, `g`, `N`, `Pa`, `J`, `W`, `Hz`, `K`, `V`, `A`, `mol`, `USD`, `EUR`. A bare name is still looked
  up among the `Uom`s by abbreviation, `M008` when none has it. The framework's units lack `rad`, `deg`, `N`, `Hz`, `W`
  (its watt is `w`, written `[w]`) and `V`, so the seed of moqui-math writes them: `ANG_rad` and `ANG_deg` of a new
  type `UT_ANGLE_MEASURE`, `FRC_N` of `UT_FORCE_MEASURE`, `PW_W` (the watt by its SI symbol, beside the framework's
  `PW_w`, with a conversion of factor 1), and `TF_Hz`, `ELEC_V` and `UT_ELECTRIC_POTENTIAL` as mantle-compliance writes
  them, the same rows, so that either component loads them alike. Units are compared by what is written, as `m` and
  `cm` are: `W + w` is `M008` as `m + cm` is. The
  currencies `USD` and `EUR` are rows of the framework's currency data, which the server's vocabulary holds and the
  vocabulary of the files alone (8.0) does not, the one difference between the two (R011, R013). Any other unit of the
  vocabulary (8.0) is written in square brackets, as many books write a unit beside a number: `2 [h]`,
  `let v ∈ ℝ₊ [km/h]`, `where L = 3 [fur]`. Inside the brackets every name is a unit, `in` (the inch) and `min` (the
  minute) too, joined by `/` or `·`, each with a power (`[m²/s]`, `[m^2/s]`); the whole is looked up by abbreviation
  among the `Uom`s, `M008` when none has it. The bare form may be bracketed too (`2 [m]` is `2 m`). Square
  brackets are also the parentheses of a printed formula (`2 [a + b]`, 2.5): after a number they are a unit only
  when they hold unit names and none of them is a symbol of the definition. With `h` declared, `2 [h]` stays the
  product 2·h, as before; to write hours there, rename the symbol.
- Strings: double-quoted `"..."` with standard escapes (`\"`, `\\`, `\n`).
- What a number is to the engines: a binary64 float (`f64`), in the compiler, the engines and the worker alike
  (SemanticFoundations.md §2). A fraction written in decimal (`0.1`) is its nearest binary64 value, as in every
  numerical library. A whole number is exact or refused: up to 2⁵³ every whole number has its binary64 value, past it
  only some do, and the others would silently become a neighbour (9007199254740993 becomes 9007199254740992), which for
  a count, an index, a member or an integer unknown is another value. So a whole number written in digits, with or
  without a decimal point (`9007199254740993`, `9007199254740993.0`), that binary64 cannot hold is `M001` in a
  `.math` text, and the run refuses it, naming the input, in the `inputs` (whether it comes as a 64-bit integer, a
  decimal or a string of digits), in the numbers of a sampled function's service, and as the projection of an
  entity field (11.9). Written with an exponent
  (`9.007199254740993e15`) or given as a float, it is a binary64 value by choice and is taken as its nearest one.
  Whole numbers that binary64 holds exactly are kept, however large (`100000000000000000000` is 10²⁰).
  A whole number of more digits than a 128-bit integer holds is refused even when binary64 happens to hold it, and the
  test is not fooled by the saturating cast back (`170141183460469231731687303715884105727`, the largest 128-bit
  integer, would become 2¹²⁷ and is refused). The guarantee is on the numbers given: the arithmetic is binary64, so a
  result can still round, as `n + 1` with `n = 9007199254740992`, whose exact value 2⁵³ + 1 binary64 does not hold, is
  9007199254740992 (an exact count past 2⁵³ is outside what the engines compute).
  A value that is not finite can be given only as a string (JSON has no NaN or ∞): `"NaN"`, `"inf"`, `"-inf"` and
  `"infinity"` are those binary64 values and are passed on, and each operation that cannot take them refuses them by
  its own code (`E014`, `E023`, `E026`, `E032`, `E034`). ∞ written in the text as a bound (`∫_0^∞`, 8.12) is a limit,
  not a number of the data. The sign of zero carries no meaning: −0 comes back as 0.

### 2.4 ASCII Aliases
Canonical formatting uses Unicode; the lexer always accepts these ASCII equivalents:

| Unicode | ASCII | Unicode | ASCII |
| --- | --- | --- | --- |
| `≔` | `:=` | `∈` | `in` |
| `∀` | `forall` | `≤`, `≥`, `≠` | `<=`, `>=`, `!=` |
| `Σ`, `Π` | `sum`, `prod` | `ℝ`, `ℝ₊`, `ℤ`, `ℕ`, `𝔹`, `ℂ` | `R`, `R+`, `Z`, `N`, `B` (also `Real`, `Int`, `Nat`, `Bool`), `Complex` |
| `×` | `x` (in `shape` and `set_expr`) | `ᵀ`, `⁻¹`, `†`, `⁺` | `'` or `^T` (not after a number set: `ℤ^T` is ℤ over the set `T`), `^-1`, `^+`, `^{+}` (8.19) |
| `Aᴴ` | `adjoint(A)` | `ⅈ` | `im` |
| `‖x‖` | `norm(x)` | `⊗`, `⊙`, `·` | `outer`, `hadamard`, `dot` |
| `←` | `<-` | `ẋ`, `ẍ` | `dot(x)`, `ddot(x)` |
| `⪰`, `⪯` | `>>=`, `<<=` | `∉` | `notin` |
| `∫`, `∞` | `integral`, `inf` (a limit, 8.12) | `⊆` | `subset` (in `let`, 8.10) |
| `∂f/∂x`, `∂²f/∂x∂y` | `partial(f, x)`, `partial(f, x, y)` | `f′(x)` | `f'(x)` |
| `∖`, `∪`, `∩` | `minus`, `union`, `inter` | `—r→`, `↦`, `∘` | `-r->`, `\|->`, `o` |

**Typing them.** `editor/latex-symbols.json` gives each character its command, the one of LaTeX and `unicode-math`
where there is one, else the one of Julia's completion: `\in` is `∈`, `\R` is `ℝ`, `\^2` is `²`, `\_n` is `ₙ`, `x\dot` is
`ẋ`. The extension in `editor/vscode` writes the character at `\in` and Tab (`editor/README.md`). A file holds the
characters or the ASCII equivalents, never the commands: `i \in I` is `M001`, with the character to write. The `\` of
`A \ B` (8.4) takes a space before a name that is also a command.

### 2.5 Formulas as a book prints them

A formula copied from a book needs its symbols declared and `≔` where its `=` defines. The rest is read as it is printed:

| Printed | Read as | Rule |
| --- | --- | --- |
| `4ac`, `πr²`, `xᵀAx`, `Ae^{−kt}` | `4 (a · c)`, `(π · r²)`, `xᵀ A x`, `A e^{−(k · t)}` | A word that is not declared, and is in one way only a sequence of declared names (and `π`), is their product. It holds together: `a/πr` is a/(π r) |
| `sin x`, `cos 2πx`, `ln n`, `det A` | `sin(x)`, `cos(2πx)`, `ln(n)`, `det(A)` | `sin`, `cos`, `tan`, their hyperbolic and inverse functions, `exp`, `ln`, `log`, `det` and `tr` without parentheses take what follows up to the first space |
| `sin² x`, `sin²(x)`, `sin⁻¹ x` | `sin(x)²`, `arcsin(x)` | A power before the argument is of the value; ⁻¹ of a trigonometric or hyperbolic function is the inverse function |
| `ln`, `log_2`, `log₂`, `log₁₀`, `lg` | `log`, `log2`, `log10` | `log` alone is the natural logarithm |
| `e`, `i` | e¹, `ⅈ` | Where the definition does not declare or bind the name; a subscript `x_i` is never the imaginary unit |
| `Σ_{k=1}^n`, `Π_{k=1}^n` | 8.13 | A sum over whole numbers; `∑` and `∏` are the same characters |
| `Σ_i p_i` | `Σ_{i=1}^n p_i` | n is the length of the first array read at `i` in the sum, or `i ∈ J` where that axis is a set |
| `x_1`, `x₁`, `A_{12}`, `x_{k+1}`, `a_{ij}` | `x[1]`, `A[1, 2]`, `x[k+1]`, `A[i, j]` | The element, where the array is declared with numbers as lengths and the name with its subscript is not declared. `a_{ij}` is of the matrix `A` where `a` is not declared |
| `x_k(1 − x_k)`, `a_{ij}(b − c)²` | `x[k] · (1 − x[k])` | An element before parentheses is a factor, the postfix and the power are of the parentheses |
| `Σ_{i ∈ N} y_i` with `N = {1, 3}` | `y[1] + y[3]` | The positions of a set of whole numbers, where the axis has a number as length; `Π` the same |
| `e^A`, `e^{A t}` | `expm(A)`, `expm(A t)` | The exponential of a matrix, where the exponent is a square matrix: two axes of the same declared length, or over the same set. Of any other array it is that of each element; `exp(A)` always is |
| `xⁿ`, `x²ⁿ⁺¹`, `∛x` | `x^{n}`, `x^{2n+1}`, the real cube root | |
| `λ^n (a + b)`, `P^{−k} (1 + r)` | `λ^n · (a + b)` | The parentheses after a power are a factor, unless the exponent is a declared function: `e^f(x)` is e^{f(x)} |
| `a mod n`, `Re(z)`, `Im(z)`, `⟨u, v⟩` | `remainder(a, n)`, `real(z)`, `imag(z)`, `u · v` | |
| `‖x‖₁`, `‖x‖₂`, `‖x‖_∞` | `TtNorm` with `NoVec1`, `NoVec2`, `NoVecInf` | Of a matrix `NoMat1`, `NoMat2` (which no engine runs yet) and `NoMatInf` |
| `∇f(1, 2)`, `∂f/∂x(1, 2)`, `df/dx(2)` | 8.11 | At a point; ∇f of a function of several numbers is the vector of its partial derivatives |
| `min_{x ∈ ℝ^2} e` and `s.t. Ax = b` | 8.5 | Constraints on the line of `s.t.`, with commas between them |
| `u × v`, `|A|`, `1/2 |x|` | `TtVectorCross`, `TtTensorAbs`, a product | A bar or a double bar after a factor opens one, unless one is open |
| `[cos θ −sin θ; sin θ cos θ]` | a matrix of computed elements | A space separates two elements; a sign with a space on both sides is of a difference: `[1 − λ  2; 3  4 − λ]` |
| `1/2 [(a − b)² + c]`, `[f(x)]²` | parentheses | Brackets around one formula with a symbol, that are not an index |
| `let v = (1, 2)` | a vector | When `v` is used as a value and never as a set |
| `A²`, `A³`, `A^{−2}`, `A⁰` | `A A`, `A A A`, `A⁻¹ A⁻¹`, the identity | The power of a square matrix: two axes of the same declared length, or over the same set; the exponent is a known whole number from −16 to 16. The power of each element is `A ⊙ A` |
| `|A|`, `|Σ|^{1/2}` | `det(A)`, `det(Σ)^{1/2}` | The determinant of a square matrix; `abs(A)` is the absolute value of each element. `‖A‖` without index is the Frobenius norm |
| `I`, `I_3`, `I₃`, `A − λI` | the identity matrix | Where the definition does not declare `I`: of the shape of the square matrix it is added to or subtracted from, also as a factor (`λI`); `I_3` must have its length |
| `p ± q`, `a ∓ b` | the vector `(p + q, p − q)` | All signs of the formula change together, the upper ones first: `x ± y ∓ z` is `(x + y − z, x − y + z)` |
| `max_i e`, `min_i e` | the largest, the smallest value of `e` for i = 1 … n | n as in `Σ_i`; `e` is a scalar for each i, the index one letter: `max_i Σ_{j=1}^n |a_{ij}|` |
| `max{f(x) : 0 ≤ x ≤ 1}`, `sup{|f(x)| : x ∈ [a, b]}`, `min`, `inf` | the largest, the smallest value on the interval | `f` continuous on a closed interval of known ends; 2000 equal steps and then the golden section between the steps around the best one, to 10⁻¹² of the interval. Over a set of numbers, `max{f(x) : x ∈ {1, 2, 5}}` is over its members |
| `Π_{j=1, j≠i}^n`, `Σ_{j=1, j≠i}^n` | the factor 1, the term 0 where `j = i` | `where(j ≠ i, e, 1)`, `where(j ≠ i, e, 0)` |
| `I(y_i ≠ ŷ_i)` | `𝟙(y_i ≠ ŷ_i)` | Where the definition does not declare `I` |
| `C(n, k)`, `binom(n, k)` | n(n − 1)⋯(n − k + 1)/k! | k a whole number from 0; n any number. `C` where the definition does not declare it |
| `e₁² + e₂² + ⋯ + e_n²`, `α(α − 1)⋯(α − k + 1)` | `Σ_{k=1}^n e_k²`, `Π_{j=0}^{k−1} (α − j)` | The two terms before the dots differ only in a number that grows by one, and the term after them gives the upper limit; or the three terms are in an arithmetic progression. `…` and `...` are the same as `⋯`; otherwise `M036` |
| `R² ≔ 1 − RSS/TSS`, `S²` | the name `R²` | A name with a power that the definition defines, where the name alone is not declared. `R2` is another name, also allowed |
| `x̄`, `ȳ` | `mean(x)` | Where the definition does not declare `x̄` and declares `x` |
| `Σ_{i=1}^n x_i`, `1/n` | n = the length of `x` | Where the definition does not declare `n`: the length of the arrays read at the index of the sums that end at `n`, the same in all of them |
| `f(x) ≔ x²` | `let x ∈ ℝ` | The argument of a function that no `let` declares is a real number |
| `f_k(x) ≔ …`, `f_3(2)`, `T_k(x)` | `f(k, x) ≔ …`, `f(3, 2)` | A function with a subscript in its definition is a function also of the subscript |

What the print leaves open is an error, `M036`, that shows both ways to write it, never a choice: `1/2πσ` and `4/3πr³` (is the
π above or below the line?), `(f(x + h) − f(x − h))/2h` (h above or below?), `sin ω t` and `cos θ v` (where does the argument end?), `cos 2x/3`. A name that is declared is always itself: with `ab` declared, `ab` is not a product.

Not read: the source of a page (`\frac{a}{b}`, `\binom`), limits (`lim`), `∞` in a sum, integrals on a domain (`∬_D`), recurrences (`x_{k+1} = …`), the derivatives `f_x`, `f⁽ᵏ⁾` (8.11 has `∂f/∂x`), a subscript counted from 0 (`a_0`: positions
are from 1), a result element by element (`r_{ij} ≔ …`, 8.13). `A ⊗ B` of two matrices has four axes, one after the other: the
Kronecker product has the same numbers in another arrangement. `test/textbook/formulas.txt` has the formulas this section was
measured on, with their values.

---

## 3. Normative Grammar (EBNF)

```ebnf
file         = { definition | model | graph | category } ;

definition   = "definition" ident [ string ] ":" ident [ "," ident ] NL INDENT { section | stmt } DEDENT ;
section      = heading "." NL INDENT { stmt } DEDENT ;
heading      = word { word } ;

model        = "model" ident "≔" ident [ "solved" "by" ident [ "over" ident ] [ "with" setting { "," setting } ] ] NL
               [ INDENT { instance } DEDENT ] ;
setting      = ident "=" ( number | ident ) ;
instance     = "where" binding { "," binding } NL { INDENT binding { "," binding } NL DEDENT }
             | "where" "in" string [ "verified" "by" string ] ":" NL INDENT { load_line } DEDENT
             | "starting" "from" binding { "," binding } NL ;
binding      = ( target | tuple_target ) "=" ( expr | matrix_lit | set_lit | domain ) ;
tuple_target = "(" target { "," target } ")" ;
load_line    = load { "," load } [ quantifier ] NL ;
load         = target "←" string [ "[" string "]" ] ;
target       = ident [ superscript ] ;

stmt         = let | define | objective | constraints | forall | equation | event | opaque ;
let          = "let" decl { "," decl } [ quantifier ] NL
             | "let" ident_list "be" be_kind NL ;
be_kind      = "coordinate" ( "system" | "systems" )
             | [ "a" | "an" ] [ "ordered" ] ( "set" | "sets" ) ;   (* other words: M002 *)
decl         = ident_list "∈" domain [ unit ] [ "as" ident_list ]
             | ident "=" ( expr | set_lit | ordered_lit | matrix_lit | set_expr )
             | "(" ident "," ident { "," ident } ")" "∈" ident                  (* the coordinates of a point of a domain, 8.15 *)
             | ident "=" "{" ( ident | "(" ident_list ")" ) "∈" "∂" ident ":" expr "}"   (* a part of a boundary, 8.15 *)
             | ident_list "⊆" ident "×" ident { "×" ident }                (* tuple sets without members, 8.10 *)
             | ident "=" tuple_set "⊆" ident "×" ident { "×" ident } ;      (* a tuple set with fixed members *)
tuple_set    = "{" tuple { "," tuple } "}" ;
tuple        = "(" item "," item { "," item } ")" ;
define       = lhs "≔" expr [ string ] NL ;
lhs          = target [ "(" ident_list ")" ]
             | target target { target }
             | "(" target ";" target { "," target } ")" ;
objective    = ( "max_" | "min_" ) "{" unknown { "," unknown } "}" expr NL
             | "find" unknown { "," unknown } ( NL | "such" "that" NL INDENT { [ ident ":" ] relation [ quantifier ] NL } DEDENT ) ;
unknown      = ident_list "∈" domain { "," relation } ;
constraints  = ( "s.t." | "subject" "to" ) NL INDENT { [ ident ":" ] relation [ quantifier ] NL } DEDENT ;
forall       = "∀" ident "∈" ident ":" NL INDENT { stmt } DEDENT ;
equation     = relation { "," relation } [ "in" set_expr ] NL
             | relation quantifier NL                                      (* a weak form: … = … ∀ v ∈ V, 8.15 *)
             | relation "on" ident { "," relation "on" ident } NL
             | relation "at" "t" "=" number NL                             (* the start of a field, 8.15 *)
             | ident "empty" NL ;
event        = "stop" "when" relation NL ;
opaque       = ident ":" domain "→" domain "implemented" "by" string [ "(" ident ")" ] NL ;

graph        = "graph" ident [ string ] NL INDENT { vertex_set | edge_line | attribute } DEDENT ;
vertex_set   = "V" "=" "{" vertex { "," vertex } "}" NL ;
vertex       = ident [ string ] ;
edge_line    = edge { "," edge } NL ;
edge         = ident arrow ident { arrow ident } ;
arrow        = "—" ident [ ":" [ "-" ] number ] ( "→" | "—" ) ;         (* no spaces inside *)
attribute    = ident "(" ident ")" "=" ( string | number [ unit ] ) { "," ident "(" ident ")" "=" ( string | number [ unit ] ) } NL ;

category     = "category" ident [ string ] ":" ident NL INDENT { cat_stmt } DEDENT ;
cat_stmt     = "objects" vertex { "," vertex } NL
             | ident "=" ident { "×" ident } NL
             | ident ":" ident "→" ident [ "↦" qualified_name ] NL
             | ident "=" ident { "∘" ident } NL ;

quantifier   = "∀" bound_by { "," bound_by } ;                        (* ∀ i ∈ ORIG, j ∈ DEST *)
bound_by     = ident "∈" set_expr | index_tuple "∈" ident ;          (* ∀ (i, j) ∈ E *)
index_tuple  = "(" ident "," ident { "," ident } ")" ;
domain       = ( "ℝ" | "ℝ₊" | "ℤ" | "ℤ₊" | "ℕ" | "𝔹" | "ℂ" ) [ "^" ( dim | "{" dim { "×" dim } "}" ) ]   (* ℤ₊ = ℕ, 0 included *)
             | interval { "×" interval } | set_expr ;
interval     = ( "[" | "(" ) expr "," expr ( "]" | ")" ) ;
dim          = number | ident ;
unit         = unit_words | "[" unit_words "]" ;
unit_words   = ident [ superscript | "^" integer ] { ( "·" | "/" ) ident [ superscript | "^" integer ] } ;  (* bare: the names of 2.3 only *)

relation     = expr rel_op expr { rel_op expr } ;
rel_op       = "=" | "≤" | "≥" | "<" | ">" | "≠" | "⪰" | "⪯" | "∈" | "∉" ;
atom         = number [ unit ] | target [ subscript ] [ "[" index_list "]" ] [ "(" expr ")" ]
             | "(" expr ")" | tuple_lit | "‖" expr "‖" [ "_" atom ] | "|" expr "|" | "√" atom
             | call | derivative | big_op | "if" expr "then" expr "else" expr ;
subscript    = "_" ( ident | number | "{" { any_but_brace } "}" ) ;
call         = ident [ subscript ] "(" arg_list [ ";" arg_list ] ")" ;
derivative   = ident "'" { "'" } "(" arg_list ")"                   (* f'(x), f''(0.5); 8.11 *)
             | "d" [ superscript ] ident "/" "d" ident [ superscript ]   (* df/dx, d²f/dx² *)
             | "∂" [ superscript ] atom "/" "∂" ident [ superscript ] { "∂" ident } ;   (* ∂g/∂x, ∂²g/∂x∂y *)
arg_list     = arg { "," arg } ;
arg          = ident "=" expr | expr ;
big_op       = ( "Σ" | "Π" ) "_" "{" ident "∈" set_expr "}" atom
             | "Σ" "_" "{" [ ident { "," ident } ":" ] index_tuple "∈" ident "}" atom   (* 8.10 *)
             | "∫" "_" limit "^" limit expr differential [ ";" arg_list ] ;      (* ∫_0^T y₁ dt; 8.12 *)
             | "∫" "_" region ( product | expr measure ) ;                  (* ∫_Ω ∇u·∇v; ∫_{Γ} a + b ds; 8.15 *)
region       = ident | "{" [ "∂" ] ident "}" ;
measure      = "dx" | "dA" | "dV" | "dΩ" | "ds" | "dS" | "dΓ" | "dσ" ;
limit        = number | ident | [ "+" | "−" ] "∞" | "{" ( expr | [ "+" | "−" ] "∞" ) "}" ;
differential = "d" ident ;                                  (* one word: `dt` *)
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
4. Relations (`=`, `≤`, `≥`, `<`, `>`, `≠`, `⪰`, `⪯`, `∈`, `∉`) — non-associative (chains allowed only as range bounds `a ≤ x ≤ b`)
5. Addition / subtraction (`+`, `−`) — left-associative
6. Multiplicative (`x W` juxtaposition = matrix/scalar product, `·`, `⊗`, `⊙`, `*`, `/`, `\` left division) — left-associative
7. Unary negation (`−`) — prefix
8. Exponentiation & superscripts (`^`) — right-associative
9. Postfix (`ᵀ`, `⁻¹`, `†`, `!`, `⁺` and `*` of a relation, 8.19)
10. Call, subscript, and indexing (`f(...)`, `A[i, j]`)

---

## 5. Type, Shape, Indexing & Role Rules

- **Declaration before use**: Every symbol (variable, matrix, tensor, function, set, coordinate system) must be declared in `let`, objective unknown, or prior `≔` before use.
  The constants of the language are the imaginary unit `ⅈ` (ASCII `im`, 8.4) and `π` (ASCII `pi`), the number 3.14159…, written as a number wherever a
  number goes, a bound of a domain included (`θ ∈ [0, 2π]` has the upper bound 6.28318…); a definition that
  declares `π`, `pi` or `im` uses its own symbol instead.
- **One definition for a name**: in a definition a name is given its value once, by `let y = …`, by `y ≔ …` or by a
  function `f(x) ≔ …`. A second one (`y ≔ x + 1`, then `y ≔ x + 2`; `let y = 3`, then `y ≔ …`; `f ≔ x`, then
  `f(x) ≔ x³`) is `M014`, with the line of the first: on paper the second line would be read as a new fact about
  the same y, here it would silently replace the first. A `let` without value followed by one `≔` is one definition
  (8.3). An index of a sum is not a definition: a sum inside another may have the same `k` (8.13).
- **`≔` and `=`**: `≔` gives a name its value. `=` is read by where it stands: in `let L = …` a value or a set, in
  `where` and `with` a binding or a setting of the model, in `Σ_{k=1}` the start of an index, and on a line of its
  own, after `s.t.` or in a weak form a relation between values (`TtEquality`, 8.8): it gives no value and runs no
  solver by itself. An equation whose left side is a name that nothing declares (`y = x + 1`) is `M003` with both
  readings: `y ≔ x + 1` to define y, or a `let` for y to keep the equation.
- **Arrays over sets, element by element**: `a + b`, `a − b`, `a ⊙ b`, `a / b`, the comparisons (`a < b`, `a = b`, …),
  `∧`, `∨`, `xor`, `a^b`, `atan2(a, b)` and `where(c, a, b)` of two arrays pair their elements by
  position, the axes matched from the last. Two matched axes over two different sets (`a ∈ ℝ^J`, `b ∈ ℝ^I`) are
  `M004`, even when the sets have as many members: a member of J is not a member of I, and the pairing by position
  would depend on the order the members were loaded in. Declare both over the same set, or bind one set to the other
  (`o: I = J` in a use, 11.10); an index does not pair them either (`M019`). Axes whose length is a number or a scalar
  keep the pairing by position. The engines that hold a comparison as bits (docs/BooleanAlgebra.md) see only the
  lengths, so the rule is the compiler's, from the text and from a component alike: an argument bound to an input of a
  component, of the text (11.10) or of the database (11.11), has the sets that input is declared over, those of its
  sets the use binds (`A = I`) or the definition also declares, or, for a set the use leaves free (`o.A`), the set of
  the first argument over it; an argument over another set is `M004` (`m: x = q`: `x` is declared over `I` and `q` is
  over `J`). The same holds where a product meets two axes: `A x` and `A B` sum the last axis of A against the first
  of x or the next to last of B, `xᵀ A` the axis of x against the first of A, `R · S` of two relations in 𝔹 (8.19)
  likewise, `a · b` pairs the elements of a and b, and `A \ B` the rows of A and of B. Two such axes over different
  sets are `M004`: `M q` with `M ∈ ℝ^{O×I}` and `q ∈ ℝ^J` would sum over the pairs of the i-th member of I and the
  i-th of J. `Aᵀ`, `Aᴴ` and `A†` have the axes of A the other way round. `E[ids]` (a row of the table for each index) has the axes of `ids`, then those of `E` after the first.
- **Type-directed parsing**:
  - `A B` is multiplication if `A` and `B` are values.
  - `x(t)` is function application if `x` is a declared function, otherwise multiplication.
    A postfix after the parentheses belongs to the factor in them: `x (W)ᵀ` is `x Wᵀ`, as `x⁽ˡ⁾ (W_q⁽ˡ⁾)ᵀ` in a
    block.
  - `Σ` on LHS of `≔` is a declared matrix/symbol; `Σ_{j∈J}` is summation (`TtTensorSum`).
  - `(a, b)` after `let L =` is an ordered set; in expressions or `where` it is a vector.
- **Indices (F1)**: an *index* is a single letter in index notation, `x_j`, `a_{ij}` (as many letters as the
  symbol's axes). It is *bound* by an enclosing `Σ_{j∈J}` / `Π_{j∈J}`, or by the `∀` at the end of the line, which
  can bind several, `∀ i ∈ ORIG, j ∈ DEST`. A free index is `M017` (not `M003`), an index bound twice `M018`, an
  index on an axis of another set `M019`. A subscript that is not an index, `x_1` or `x_{premium}`, is an element:
  with fixed members it must be one of them (`M007`); in a set without members the run checks it (`E005`).
  On the right of `≔` an index may stay free: the result is then an array with an axis for each free index, over its
  set, in the order in which they are met: `F ≔ Σ_{k∈K} P_{wk} G_{kb}` is in `ℝ^{W×B}`. `F_{wb} ≔ …` is the same and
  says the order; indices that are not those of the right side, or in another order, are `M017`, and an `F` declared
  with another shape is `M004`.
  The same holds for any `s ≔ e` whose `s` a `let` declared as a vector, matrix or tensor: the shape of `e` is the
  declared one, `M004` otherwise (`let Y ∈ ℝ^{G×G}` with `Y ≔ unsqueeze(M; dim = 3) + unsqueeze(M; dim = 1)`, of
  shape G×G×G, is refused; the declaration is never silently replaced by the shape of the expression). A side
  whose size the compiler does not know, as the factors of a decomposition (`P ≔ V Λ Vᵀ` after `Λ V ≔ eigh(C)`),
  contradicts nothing: its shape is the declared one.
- **Sets without members (F2)**: `let J, I be sets` (order not significant) and `let L be an ordered set` declare
  sets whose members are data of each model (`where J = {a, b}`) or of each run (`inputs`); `let K = {a, b}` keeps
  its members fixed. A set without members is used as any set: dimensions (`ℝ^J`, `ℝ^{I×J}`), `Σ_{j∈J}`,
  `∀ i ∈ I`. A `where` value on data over such a set needs the set's members in the same `where`, before it (`M021`),
  and `where J = ∅` (or `{}`) gives it no member, the empty set (8.18); a `where` cannot change the members of a fixed set (`M022`), nor repeat a
  member (`M014`). A block
  `∀ ℓ ∈ L:` on it needs `ordered` (`M010`) and is unrolled by each run (8.7).
- **Loading data**: `s ← "file"` is written only in a model's `where in "dir" verified by "manifest":`; in a
  definition it is `M002`. `W ← "model.safetensors"["h.0.attn.c_attn.weight"]` is the tensor of that name in a
  `.safetensors` file; a `.safetensors` file without the name in brackets, or a name after a file of another kind,
  is `M028`.
- **Reshape, permutation and slices of tensors**: `reshape(e)` gives `e` the shape of the symbol it defines, which
  is declared with it (`let q ∈ ℝ^{B×T×H×K}` and `q ≔ reshape(x W_qᵀ)`); anywhere else, or for a symbol not
  declared as an array, it is `M025`. `permute(e; axes = (1, 3, 2, 4))` puts axis 1 of `e` first, its axis 3
  second, and so on: the axes are each number from 1 to the rank once (`M026`, also when the rank of `e` is known
  and is another). `x[:, :, 1:D]` is the part of a tensor between two bounds on an axis, both included, `:` the
  whole axis; a bound is a whole number known in the definition (a literal, a declared scalar, or `+`, `−` and
  products of them: `D+1:2D`), else `M027`; outside the axis it is `M007`. A vector's range is a slice too: `b[1:D]`
  (GPT-2's fused bias). A slice with two ranges of a matrix is `A[r₁:r₂, c₁:c₂]` as before. The number of elements of a `reshape`, the rank of a `permute` and the bounds of a
  slice not known when translating are checked at the run (`E014`).
- **1-based indexing (D12)**: All user-facing indices (`A[1:2, 1:2]`, `x[1]`, `band_{-1,1}`) are 1-based inclusive. Index `0` in 1-based indexing raises `M007`. Lowering converts to 0-based exclusively in `lower::index_base`.
- **Role binding (ADR 0005)**: Arguments after `;` in a catalog call must match by explicit `name = expr` or by symbol homonymy (stripping superscripts/indices, e.g. `W_q⁽ˡ⁾` → `W_q`, `γ₁⁽ˡ⁾` → `γ`). Positional fallback after `;` is forbidden (`M005`). Before the `;` a catalog call has one data argument, its `TotSingle`: a second one (`Attention(Q, K, V)`) is `M024`, and the others are written after the `;` by role (`Attention(Q; K, V)`). The five binary element-wise functions (`atan2`, `fmod`, `remainder`, `maximum`, `minimum`, 8.4) take exactly two, in order. A function declared `implemented by` takes its arguments in order, without roles.
- **Deterministic IDs (ADR 0008)**: Top-level IDs use `<Definition>_<ASCII_symbol>`, operands `${transformationId}_Op_${i}`, axes `${tensorId}_Axis_${i}`, parameters `${parentKey}.${parameterCode}`, data `${modelId}_Data_${n}`. IDs exceeding 40 chars truncate to `<first 31 chars>_<8 hex chars of sha256(full_id)>`. Collisions emit `M015`.

---

## 6. Diagnostic Error Catalog

| Code | Meaning |
| --- | --- |
| `M001` | Lexical error (unterminated string, invalid character or literal) |
| `M002` | Syntax / parse error |
| `M003` | Undeclared symbol |
| `M004` | Incompatible tensor/matrix shapes or broadcast mismatch (also `A \ B` with B not of A's rows or A with fewer rows than columns, a decomposition of a matrix that is not square, a `⪰` or `⪯` of operands that are not square matrices of one order); a matrix literal whose rows have different numbers of elements; a `where` value with another number of elements than the members of its sets, which for a set without members are those the same `where` gives |
| `M005` | Positional argument after `;` where named or homonymous role is required |
| `M006` | Unknown role / parameter name in a catalog call, or a role / parameter given twice (`LN(x; γ = a, γ = b)`) |
| `M007` | Index out of bounds, 0-based index (1-based required), or element not in a set with fixed members (`x_{premium}` with `J = {standard}`) |
| `M008` | Incompatible or unknown physical unit |
| `M009` | A path of `where in "dir" verified by "manifest": s ← "file"` that could leave `data-root`: absolute, from `~`, or with a `..` component (checked when translating; the run checks it again under `data-root`) |
| `M010` | `∀` loop over an unordered set (must be ordered `(a, b)`), or over an ordered set without members a block that 8.7 does not take: a statement other than `let` and `≔`, `ℓ` outside a superscript, `h⁽ˡ⁺¹⁾` without a start, data of the family in a `where` |
| `M011` | `Σ` or `Π` without `_{j∈J}` where no symbol of that name is declared: neither a sum nor a symbol |
| `M012` | `max` / `min` without the subscript that declares the unknowns (`max 3x + 4y`); the undeclared unknowns are not reported again as `M003` |
| `M013` | Imperative / procedural construct (`for`, `while`, statement `if`) forbidden |
| `M014` | Duplicate symbol definition: a name given its value twice in one definition (5), two `≔` or a `let … =` and a `≔`, with the line of the first; a member repeated in `where J = {a, a}` or in `let J = {1, 1}`; two definitions, or two models, of one name in a text, with the line of the first (their records would share their keys, and the second would silently overwrite the first when loaded) |
| `M015` | Deterministic 40-char ID collision |
| `M016` | Unknown catalog operation or enum ID |
| `M017` | Free index: an index of index notation bound neither by an enclosing `Σ`/`Π` nor by the line's `∀` (once per index and line); or the index of a `Σ` that its expression does not use |
| `M018` | Index bound twice: a `Σ_{i∈…}` inside a line already quantified by `∀ i ∈ …`, or two nested `Σ` over sets with the same index |
| `M019` | Index on the wrong axis: `a ∈ ℝ^{I×J}` used as `a_{ji}` with `j ∈ J` (one error per use, at the first axis that does not match). Also a set of fixed members over an axis with a number as length, when they are not as many, or are numbers other than 1 to that length |
| `M020` | An integer unknown of a model `solved by ConstraintProgramming` (or another method of the CP engine, `Pumpkin`) without a finite lower and upper bound: from its domain (𝔹; ℕ gives the lower one), a bound in the subscript (`0 ≤ x ≤ H`), or a constraint on the variable alone (`1 ≤ q ≤ 8`); a CP solver takes finite domains only |
| `M021` | A set without members has none in the model: a `where` value on data over `J` without `J = {a, b}` before it in the same `where`, or a tuple set given without tuples; `where J = ∅` (or `{}`) is the empty set, a valid binding (8.18) |
| `M022` | A `where` that gives members to a set with fixed members in the definition (`let J = {a, b}` … `where J = {a, c}`) |
| `M023` | A definition's name longer than the Moqui id width of 40 characters, or its title longer than the 255 characters of `modelName` |
| `M024` | A catalog call with more than one data argument before the `;` (`Attention(Q, K, V)`): only the first is its `TotSingle`; the others are given by role after the `;` (`Attention(Q; K, V)`) |
| `M025` | `reshape(e)` that is not the whole right side of `s ≔` with `s` declared as a vector, matrix or tensor: the shape it gives is the declared one of `s` |
| `M026` | `permute(e; axes = (…))` whose axes are not each number from 1 to the rank once, or are not as many as the axes of `e` |
| `M027` | A bound of a tensor slice (`x[:, :, a:b]`) that is not a whole number known in the definition |
| `M028` | A `.safetensors` file loaded without the name of its tensor (`W ← "model.safetensors"["name"]`), or a tensor name after a file that is not `.safetensors` |
| `M029` | A setting of `with` that is not an engine setting (a `ParameterDef` of class `PcEngine` or under it), that belongs to another engine than the one of the model's method, that is given twice, that is not a number for a numeric setting, not a whole number for an integer one, or outside its `minValue`/`maxValue`, or that is not one of the choices of a `PtEnumeration` setting |
| `M030` | A boolean where a number is wanted (`x · (x > 0)`, `exp(m)`, `where` with a boolean on one side and a number on the other) or a number where a boolean is wanted (`where(x, a, b)`, `¬x` inside an expression, `logical_and(x, y)`): a boolean is a type of its own (2-bis b); `𝟙(m)` makes a number of it, `x ≠ 0` a boolean of a number. Also `A⁺` or `A*` of a matrix that is not a square relation in 𝔹, and `R⁻¹` of a relation (8.19) |
| `M031` | A number's unit is also a symbol of the definition (`b ≔ 2 A` with `A` declared): it could be the unit or the product; write `2 · A` for the product, or rename the symbol |
| `M032` | A tuple set used against its declaration (8.10): a tuple of another length than its sets, `∀ i ∈ E` with one index, data over it read at another tuple than the one bound (`x_{ji}` under `(i, j) ∈ E`), an index after the `:` of `Σ_{j : (i, j) ∈ E}` that nothing outside binds, data over two tuple sets with an index in common in one product, or a relation under `∀ (i, j) ∈ E` that does not compare elements |
| `M033` | A declared function, or a derivative, used against its declaration (8.11): a function given another number of arguments than its variables, `df/dx` where `d` is also a declared symbol, the derivative of what is not a declared function or with respect to what is not one of its variables, of an order above 170, or `f'` without its point |
| `M034` | An integral against its form (8.12): without limits, with a differential that is not the variable of its integrand, or with a variable already bound; `∞` outside the limits of an integral |
| `M037` | A training against its form (8.14): `over` with a method that does not train, or with a name that is not a set of the data; `starting from x = s` with `s` not a symbol of the definition that has a value, or of a state of `ẋ = …` |
| `M038` | A weak form against its rules (8.15): a region that is not a domain or a part of its boundary, a space on something that is not a mesh, a form without `∀ v ∈ V`, an integrand that is not a number, `∇` of something that is not a field, a second mesh |
| `M036` | A formula of a book that can be read in two ways (2.5): `1/2πσ`, `sin ω t`, `cos 2x/3`, dots without a general term; the message shows both |
| `W039` | A warning, not an error: a component of the database in a status of `component-warned-statuses` (11.12), taken; given in the result's `diagnostics` |
| `W042` | A note, not an error: the implementation a design pattern in a `uses` (11.16) was realized by; given in the result's `diagnostics` |
| `M039` | A definition used as a component against its rules (11.10): a component that is neither in the text nor in the database (11.11), has an objective, constraints, equations, functions or sums over its own index, or uses itself; an occurrence written twice or with the name of a symbol; a binding of an unknown occurrence, of a name that is not an input, or of an input twice; occurrences over a set without order or without members, or a member out of the set (11.10, 4b); a limit of the expansion passed |
| `M040` | An operation left open by a definition (a formal, 11.13) against its rules: a formal that a use does not bind, or binds twice (`uses D(A)` and `o: F = A`); more operations in `uses D(A, B)` than formals; a binding that is not an operation, or that would make a definition apply itself; an operation of the language for a formal from one domain to another; `F.W` when `F` is bound to an operation without inputs; a definition with no input, or several, in the domain of the formal, or several outputs that could be the value, without `L(x ↦ y)`; a named argument that is not an input or a value that is not an output; a declared value not in the codomain |
| `M041` | Arrows composed in a definition (11.14) against their rules: an arrow applied to a pair where it takes a value, or to a value where it takes a pair; a composition whose result is a pair; a name that is not an arrow; an arrow read without being applied, applied to more than one argument or to an expression; an arrow defined through itself |
| `M042` | A design pattern in a `uses` (11.16) that no implementation fits, or that more than one fits: the names of the implementations, so that the text names the one wanted |
| `M043` | A record of Moqui as an input (11.17) against its rules: a role (`let c be an object`) outside a projection, a projection of a symbol that is not a role or with other than one argument, a text projection inside an expression, or a text symbol used in one |
| `M045` | An optimisation problem against its form (8.5): a second `min` or `max` in a definition, an unknown that nothing reads, bounds known in the text whose lower is above the upper |
| `M046` | A coordinate system (8.3) without its space (`let a, b be coordinate systems` without `in ℝ²`, `in ℝ³`, `in ℝ^n`), a space that is not ℝⁿ, a change of coordinates `T_{a→b} ≔ A` between systems of two spaces, or with a matrix neither n × n nor (n + 1) × (n + 1) for systems in ℝⁿ; a homogeneous matrix whose last row is not (0 … 0 1); an inverse or composition whose systems do not chain to those of the left side, or that mixes a linear and a homogeneous form; a change of coordinates applied with other than one argument; a change of coordinates whose n (of either system) or matrix size is not known in the text, or whose linear part is singular, or singular at the working precision, with its values in the text |
| `M047` | A dimension that is not a whole number of 0 or more below 2⁵³: `let n = 3.7` (or a negative, infinite or too large `n`) used in `ℝ^n`, `ℝ^{n×m}`, a tensor's shape or a coordinate space; never cut to a whole number |
| `M048` | A finite set or a quantifier (8.18) that is not computed: a `let` of a set whose members depend on data, parts over two carriers; over a name that is not a finite set of the definition (`∀ x ∈ ℝ`, over a scalar), with a variable that is not one letter, `∃!` of several variables (B3), a body that does not depend on the variable; a bound member used as a number when the members of its set come with the model; `x ∈ B` against a set whose members are not numbers fixed in the text, as those of the set of x (members of two sets are never matched by name) |
| `M035` | A complex number where a real one is wanted (8.4): an order (`z < 1`), an operation that does not take it, an objective, a bound |

### 6.1 Messages and their language

- Every message (the diagnostics `M0xx`, the run errors `E0xx`, the services' own errors) is written in English, as
  a template whose varying parts are places `${name}`: `${element}: ${member} is not a member of ${set} (${members})`.
- The services give it in the user's locale: the template is the `original` of a `moqui.basic.LocalizedMessage` (at
  most 255 characters), whose `localized` text for that locale takes its place, and then the places are filled. A
  template with no translation is given in English. A place's value is a name, a number or a shape, never
  translated; a value that is a phrase of its own (`in the objective`) is a template too, translated the same way.
- What is stored stays in English: `MathModelRun.errors` and `messages`. The code, the record and the place in the
  `.math` text are the same in every language.
- The Italian translations are data of mr-l10n (`data/it/ItMoquiMath.xml`, load type `it`).

### 6.2 Notes: how a juxtaposition was read

Two factors side by side have three readings, chosen by the declared types (section 5). An error that comes from one
of them carries *notes*, which say which reading was taken and why, and how to write another one:

| Written | Read as | When |
| --- | --- | --- |
| `A B`, `A x`, `A (B)` | the matrix product | neither factor is a scalar or in index notation |
| `2 x`, `a_{ij} x_j`, `s (v)` | the product of the elements | a factor is a scalar, or the line is in index notation |
| `f(t)` | the function `f` at `t` | `f` is a declared function, or not declared at all |

```
M004 4:8 incompatible shapes for matrix product: (2x3) * (2x3)
  read as a matrix product: `A` (2×3, declared at line 3) and `C` (2×3, declared at line 3)
  for the product of the elements write `A ⊙ C`
M003 5:8 undeclared symbol `q`
  read as a product: `x` is the value declared at line 3, not a function
  for a function write `x(…) ≔ …` in the place of its declaration
```

- A factor that is not a declared name is given with its shape alone: `A Bᵀ` (2×2).
- The product of the elements is proposed only when it exists: the two shapes are the same.
- An error in a formula copied from a component (11.10) is at the line of the component, where the formula is
  written, and has the note `in the occurrence b1.inner of Net`: the uses, from the outer, that led there. The same
  line may translate on its own and fail in one occurrence only, with the inputs that occurrence binds
  (NotationPlan N1.7).
- One place has at most one diagnostic of a code: a second of the same code at the same line and column is a
  consequence of the first (a map given the wrong number of parameters is then also a function given the wrong
  number of arguments, 11.18) and is not given.
- A note is a template of its own, translated as a message (6.1). `check#Math` and the other services give the notes of
  a diagnostic in its `notes`, a list of texts, empty for most; where a service fails with the diagnostics in its
  error message, the notes follow theirs in parentheses.

---

## 7. Construct → `MathEntities.xml` Mapping (T2.5)

Every entity and field below exists in `entity/MathEntities.xml` (checked by the test
`language_doc_cites_only_existing_fields`). Section 8 says how each construct is filled in; the goldens
`test/math/*.expected.xml` are its worked examples.

| `.math` Construct | Entity | Fields |
| --- | --- | --- |
| `definition D "name" : Type, Use` (`, Use` may be left out, as by a component of 11.10: then no `usageContextEnumId`) | `moqui.math.MathModelDef` | `mathModelDefId`, `modelName`, `modelTypeEnumId`, `usageContextEnumId` |
| `f : … implemented by "m.onnx" (Onnx)` | `moqui.math.MathModelDefContent` | `mathModelDefContentId`, `mathModelDefId`, `contentTypeEnumId`, `contentLocation` |
| `model M ≔ D solved by S` | `moqui.math.MathModel` | `mathModelId`, `mathModelDefId`, `solvingMethodEnumId` |
| `solved by S with ClarabelMaxIter = 400` | `moqui.math.Parameter` | `parameterId`, `parameterDefId`, `mathModelId`, `numericValue` (`parameterEnumId` for a choice) |
| shared declarations and instance data | `moqui.math.MathModelData` | `mathModelDataId`, `mathModelDefId` or `mathModelId`, `parameterId`, `indexEnumTypeId`, `sequenceNum`, `dataTypeEnumId`, `purposeEnumId`, `vectorId`, `matrixId`, `tensorId`, `transformationId`, `approximatedFunctionId`, `meshGroupId` |
| `let s ∈ [a, b] u as code` (scalar) | `moqui.math.ParameterDef`, `moqui.math.Parameter` | `parameterDefId`, `parameterTypeEnumId`, `parameterCode`, `parameterName`, `purposeEnumId`, `minValue`, `maxValue`, `uomTypeEnumId`; `parameterId`, `parameterDefId`, `parameterAlias`, `parameterUomId`, `numericValue` |
| `where s = 0.12 u` | `moqui.math.Parameter` | `parameterId`, `parameterDefId`, `parameterAlias`, `mathModelId`, `numericValue`, `parameterUomId` |
| unknowns of `max_{…}` / `min_{…}` | `moqui.math.Parameter`, `moqui.math.Vector`, `moqui.math.VectorComponent`, `moqui.math.Matrix`, `moqui.math.MatrixComponent` | `parameterId`, `parameterDefId`, `parameterAlias`; `vectorId`, `dimension`; `vectorComponentId`, `dimensionIndex`, `componentTypeEnumId`, `symbolicValue`; `matrixId`, `rows`, `cols`; `matrixComponentId`, `rowIndex`, `colIndex`, `realValue`, `symbolicValue` |
| `𝓣 = triangles(Ω; …)`, `Γ = {… ∈ ∂Ω : …}`, `V = P₂(𝓣)`, `u ∈ V`, `∫_Ω e`, `u = g on Γ` (8.15) | `moqui.math.Mesh`, `moqui.math.MeshGroup`, `moqui.math.Transformation`, `moqui.math.MathModelData` | `meshId`, `topology`, `boundingBoxMinVectorId`, `boundingBoxMaxVectorId`; `meshGroupId`, `groupName`; `transformationTypeEnumId`, `purposeEnumId`; `transformationId`, `meshGroupId`, `purposeEnumId` |
| `let J = {a, b}`, `let L = (0, 1)` | `moqui.basic.EnumerationType`, `moqui.basic.Enumeration` | `enumTypeId`, `description`; `enumId`, `enumTypeId`, `enumCode`, `sequenceNum`, `description` |
| `let v ∈ ℝ^3` | `moqui.math.Vector` / `VectorComponent` | `vectorId`, `symbol`, `dimension`; `vectorComponentId`, `vectorId`, `dimensionIndex`, `realValue` |
| `let A ∈ ℝ^{2×3}` / `B = [...]` | `moqui.math.Matrix` / `MatrixComponent` | `matrixId`, `symbol`, `rows`, `cols`, `matrixTypeEnumId`, `purposeEnumId`, `vectorSpaceEnumId`; `matrixComponentId`, `matrixId`, `rowIndex`, `colIndex`, `componentTypeEnumId`, `realValue` |
| `let 𝒯 ∈ ℝ^{10×10×10}`, `let c ∈ ℝ^J` | `moqui.math.Tensor` / `TensorAxis` / `TensorElement` | `tensorId`, `symbol`, `rank`, `shape`, `dataTypeEnumId`, `parentTensorId`; `tensorId`, `axisIndex`, `axisSize`, `axisStride`, `axisTypeEnumId`, `purposeEnumId`, `label`; `tensorElementId`, `tensorId`, `linearIndex`, `realValue` |
| `W_te ← "wte.npy"` | `moqui.math.TensorContent` | `tensorContentId`, `tensorId`, `contentLocation`, `manifestLocation`, `contentTypeEnumId` |
| `W ← "model.safetensors"["wte.weight"]` | `moqui.math.TensorContent` | `tensorContentId`, `tensorId`, `contentLocation`, `contentKey`, `manifestLocation`, `contentTypeEnumId` |
| `C ≔ A B`, `ReLU(h)`, `max_{…} f`, `c₀: …` | `moqui.math.Transformation` | `transformationId`, `parentTransformationId`, `transformationTypeEnumId`, `purposeEnumId`, `name`, `symbol`, `resultVectorId`, `resultMatrixId`, `resultTensorId`, `resultFunctionId`, `resultParameterId` |
| operands, roles and parameters of an operation | `moqui.math.TransformationOperand` | `transformationId`, `operandIndex`, `operandTypeEnumId`, `operandVectorId`, `operandMatrixId`, `operandTensorId`, `operandEnumId`, `operandTransformationId`, `operandParameterId` |
| `x(t) ≔ …` | `moqui.math.TransformationOperand` | `transformationId`, `operandIndex`, `operandTypeEnumId`, `operandParameterId` |
| `U Σ Vᵀ ≔ svd₄(A)` | `moqui.math.MatrixDecomposition` | `transformationId`, `leftMatrixId`, `diagMatrixId`, `rightMatrixId`, `rankApproximation` |
| `L U ≔ lu(A)`, `Q R ≔ qr(A)`, `L ≔ chol(A)`, `L D ≔ ldl(A)`, `Q R P ≔ qrp(A)`, `L D ≔ ldlp(A)`, `Λ V ≔ eigh(A)` | `moqui.math.MatrixDecomposition` | `transformationId`, `leftMatrixId`, `diagMatrixId`, `rightMatrixId` |
| `(𝒢; U⁽⁰⁾, …) ≔ tucker(𝒯)` | `moqui.math.TensorDecomposition` / `TensorDecompositionFactor` | `transformationId`, `decompositionMethodEnumId`, `coreTensorId`, `sourceTensorId`; `transformationId`, `modeIndex`, `factorMatrixId` |
| `diag(A)`, `triu(A)`, `band_{−1,1}(A)`, `A[1:2, 1:2]` | `moqui.math.DiagonalExtraction`, `TriangularExtraction`, `BandExtraction`, `BlockMatrixExtraction` | `transformationId`, `axisOffset`; `transformationId`, `extractionTypeEnumId`; `transformationId`, `lowerBand`, `upperBand`; `transformationId`, `startRowBlock`, `endRowBlock`, `startColBlock`, `endColBlock` |
| `let world, tcp be coordinate systems in ℝ³`, `T_{world→tcp} ≔ A` | `moqui.math.CoordinateSystem`, `moqui.math.CoordinateSystemTransformation` | `coordinateSystemId`, `name`, `symbol`, `vectorSpaceEnumId`, `coordinateSystemTypeEnumId`; `transformationId`, `sourceCoordinateSystemId`, `targetCoordinateSystemId`, `matrixId` |
| `Mesh.` section, `Γ_lid`, `u = … on Γ_lid` | `moqui.math.Graph`, `moqui.math.Mesh`, `moqui.math.MeshGroup`, `moqui.math.MathModelData` | `graphId`; `meshId`, `graphId`, `meshTypeEnumId`, `name`; `meshGroupId`, `meshId`, `groupName`; `purposeEnumId`, `meshGroupId`, `transformationId` |
| `graph G` / `V` / `u —r:w→ v`, `u —r:w— v` / `a(v) = "…"` | `moqui.math.Graph`, `GraphVertex`, `GraphEdge`, `moqui.math.Parameter` | `graphId`, `name`, `graphTypeEnumId`, `isWeighted`; `graphVertexId`, `graphId`, `label`; `graphEdgeId`, `graphId`, `fromVertexId`, `toVertexId`, `label`, `isDirected`, `weight`; `parameterId`, `parameterDefId`, `graphVertexId`, `textValue` |
| `category C : Small` | `moqui.math.ct.Category`, `CategoryObject`, `Morphism`, `UniversalConstruction`, `MorphismComposition`, `MorphismCompositionComponent` | `categoryId`, `categoryName`, `categoryTypeEnumId`; `categoryObjectId`, `categoryId`, `objectName`, `objectSymbol`, `description`; `morphismId`, `categoryId`, `sourceObjectId`, `targetObjectId`, `morphismName`, `serviceName`; `universalConstructionId`, `constructionTypeEnumId`, `universalObjectId`; `morphismId`, `compositionTypeEnumId`; `componentSeqId`, `componentMorphismId`, `sequenceNum` |

---

## 8. Translation rules

These rules are what the translator does and what a golden is checked against. A golden
(`test/math/<name>.expected.xml`) is written by hand from them and from the entities; it is never regenerated
from the translator's output. The test compares the set of records in canonical form (order of records and of
attributes, and comments, do not count).

### 8.0 The vocabulary

The translator and the engines know the enumerations, the units and the `ParameterDef`s through the *vocabulary*: the
`moqui.basic.Enumeration`, `moqui.basic.EnumGroupMember`, `moqui.math.ParameterDef` and `moqui.basic.Uom` rows, and the
solving methods of `MoquiConf.xml` (8.6).

- *On the server* the rows come from the database, through the entity cache, at each translation and each run. A row
  that another component or a user writes (a unit, an enumeration, a `ParameterDef`) is known at the next call, without
  a restart; a row changed is read changed; a row deleted is no longer known, and a text that names it is refused as it
  would be if it had never existed (`M008` for a unit, for instance).
- *Which rows:* every `ParameterDef` and every `Uom`; the `Enumeration`s of the types the moqui-math seed holds, of
  `UomType` and of the types of the `defaultEnumId`s of the `ParameterDef`s (so a setting that another component adds
  with choices of a new type is known with its choices); the `EnumGroupMember`s of the groups among those
  enumerations. The other
  enumerations of the database (the ERP's) are not read.
- *Units.* A `Uom` of any abbreviation is written in square brackets (2.3), so a unit written in the database is
  usable at once whatever its name.
- *Order.* The order of the enumerations of a type (the choices a message lists, 8.6) and, between two units of the
  same abbreviation, the one meant are those of the seed files for the rows they hold; the rows the files do not hold
  come after, by `sequenceNum` and then by key. With the seed loaded and nothing added, the vocabulary of the database
  is the vocabulary of the files, and a text translates the same with both.
- *Without a server* (the `dump` tool, the tests of the crates) the rows come from the seed files: `entity/MathEntities.xml`,
  the framework's `entity/BasicEntities.xml` and `data/UnitData.xml`, then `data/*.xml` by file name.
- *What a later change of the vocabulary changes.* What the translator resolves through the vocabulary (an
  enumeration named by its code, a unit, a setting written with `with`) is written in the records, and a later change
  of the vocabulary does not change it: a model in the database runs as it was written. The default of a
  `ParameterDef` that a model does not set is read at the run from the vocabulary of that moment (ADR 0007); the run
  records in its `parameters` the digest of the defaults it was given (the key "defaultsHash"), so that two runs given other
  defaults can be told apart. To keep a value whatever the vocabulary becomes, write it with `with`.
- *The settings a run used.* A digest tells that two runs had other defaults, not which. An engine that reports the
  settings it read adds them to the `parameters` of a run that completes: "effectiveSettings", each `ParameterDef` it
  read with the value it used, from the model (`with`) or from the vocabulary; and "derivedSettings", the values it
  computed from them that change the numbers, under names of their own. So a run can be read years later, after the
  defaults changed, and replayed by writing those values with `with`. The finite elements report `FemExtraDegree`,
  `FemBoundaryTolerance` and, when they read them, `FemNewtonTolerance`, `FemNewtonSteps`, `FemTimeTolerance` and
  `FemSampleCount`, and derive "quadratureDegree", 2p + `FemExtraDegree` (8.15); the other engines do not report yet.

### 8.1 Identifiers (ADR 0008)
- A definition, a model, a graph and a category keep their name as id. An object declared in a definition is
  `<Def>_<symbol>`, with the symbol written in ASCII (`ζ` → `zeta`, `ω_d` → `omega_d`, `c₀` → `c0`, `Aᵤ` → `A_u`, `gₓ` → `g_x`,
  `Vᵀ` → `V_T`). A script letter keeps the prefix `cal` (`𝒯` → `calT`, `𝓜` → `calM`), so it never meets the plain
  letter; a letter with a tilde, hat, bar or dot adds `_tilde`, `_hat`, `_bar`, `_dot` (`Ĩ` → `I_tilde`). The object
  and the transformation that computes it share the id (they live in different entities).
- A transformation with several targets (`U Σ Vᵀ ≔ …`, `(𝒢; U⁽⁰⁾, …) ≔ …`) is the targets' ASCII symbols joined
  with `_` (`<Def>_U_Sigma_V_T`).
- A member of a family unrolled over `ℓ` is `<Def>_<base>_<ℓ>` (`W_q⁽ˡ⁾`, ℓ = 0 → `NanoGpt_W_q_0`, symbol `W_q⁽⁰⁾`).
- An expression nested at operand `i` of transformation `T` is the transformation `T_Op_i`; a constant or an
  operation parameter there is the `Parameter` `T_Op_i`.
- An equation without label is `<Def>_equation_<n>`, a constraint without label `<Def>_constraint_<n>`, an
  explicit bound `<Def>_<x>_bounds`, the value of a field on a patch `<Def>_<field>_<patch>`.
- A value given by a model is `<model>_<symbol>` (vector, matrix, tensor, and its content record) or
  `<model>.<parameterCode>` (scalar `Parameter`); an attribute of a graph vertex is `<vertex>.<attribute>`.
  Definition links use `<def>_DefData_<n>` and instance links use `<model>_Data_<n>`. Each sequence starts at 1.
  Readers follow foreign keys and never parse these generated names.
- An id over 40 characters becomes its first 31 characters, `_` and 8 hex digits of its sha256. Ids are built
  from the full id of their parent and shortened only when written, so the children of a shortened
  transformation stay distinct.

### 8.2 Definition and source
- A name that stands for an enumeration (`LinearProgram`, `Optimisation`, `solved by Simplex`, `(Onnx)`,
  `: Small`, a section heading) is resolved by the vocabulary among the enumerations of its type
  (`MathModelType`, `MathModelUsageContext`, `MathModelSolvingMethod`, `MathModelDefContentType`,
  `CategoryType`, `ParameterPurpose`), in this order: the `enumId`; the `enumCode`; the description without its
  parenthesis and without spaces and punctuation (`Linear Program (LP)` → `LinearProgram` → `MmtLp`,
  `Deep‑Learning Model` → `DeepLearningModel`); a suffix of the `enumId` that starts with a capital letter
  (`Simplex` → `MmsmSimplex`, `Onnx` → `MmCntOnnx`). The first rule that matches exactly one enumeration decides;
  none, or two at the same rule, is the error `M016`. No enum id is built by concatenating a prefix.
- A section heading (`Physical properties.`) gives the `purposeEnumId` of the scalars declared under it: its words
  joined (`PhysicalProperties`), then with the last word singular, then without the last word, until one
  `ParameterPurpose` matches (`Physical properties` → `PpPhysical`, `Boundary conditions` → `PpBoundaryCondition`,
  `Solver control` → `PpSolverControl`, `Mesh` → `PpMesh`). A heading that names none (`Unknowns.`,
  `Equations.`) gives `PpMathModel`, as does a declaration outside any section.
- The `.math` text has no record: what it says is in the records it is translated to. `MathModelDefContent` is for what
  the records cannot say, the implementation of an algorithm or of a function (`implemented by`, 8.3), never for a `.math`.
  A definition without a name string has no `modelName`. Graphs and categories have no `MathModelDef`.
- A model writes `solvingMethodEnumId` only when `solved by` names one (resolved like the model type);
  `statusId` and `sourceEnumId` are not written, since the text does not declare them.

### 8.3 Declarations
- **Scalar** (`let s ∈ D`, no shape): a `ParameterDef` `<Def>_<s>` and a `Parameter` `<Def>_<s>` with
  `parameterAlias` = the symbol. `parameterCode` is the `as` name or the ASCII symbol; `parameterName` the
  symbol; `parameterTypeEnumId` `PtNumberDecimal` for ℝ, ℝ₊ and real intervals, `PtNumberInteger` for ℤ, ℕ and an
  integer constant, `PtTextIndicator` for 𝔹; `minValue`/`maxValue` from the interval (`ℝ₊` and `ℕ` give
  `minValue="0"`); the unit gives `parameterUomId` on the `Parameter` and its `uomTypeEnumId` on the definition
  (the `Uom` is found by abbreviation, superscripts read as digits: `m²/s` → `KVISC_m2_s`); `purposeEnumId` from
  the section (8.2). `let B = 2` is the same with `numericValue` on the definition's `Parameter`. A scalar
  computed by `≔` (`ω_d ≔ …`) is the same pair, without bounds, with the unit of its `let` when it has one and `PtNumberInteger` when that is `∈ ℤ`, and the transformation's `resultParameterId`.
- **Set**: `let J = {a, b}` or `(a, b)` is an `EnumerationType` `<Def>_J` (`description` the symbol) and one
  `Enumeration` `<Def>_J_<item>` per member, with `enumCode` and `description` = the member and `sequenceNum` =
  its position from 1. `let J be a set` (`sets`, `an ordered set`) is the `EnumerationType` alone: the members
  belong to each model (8.6). The set's type is the universe of the members ever used: a member named by the
  definition (`x_{premium}`, 8.4) or by a model is an `Enumeration` `<Def>_J_<item>` of it without `sequenceNum`,
  written once.
- **Array with numeric shape** over ℝ: rank 1 is a `Vector` (`dimension`), rank 2 a `Matrix` (`rows`, `cols`,
  `matrixTypeEnumId="MtDense"`). Its size says how many rows and columns it has, not the space they are in: a 3 × 3
  can be a rotation, the adjacency of three vertices, a confusion table. The spaces a matrix maps between are those
  of the `Transformation` that uses it (`domainSpaceEnumId`, `codomainSpaceEnumId`), only when they are declared or
  follow from the mathematics: the change of coordinates `T_{a→b} ≔ A` (below) maps between the spaces of its
  coordinate systems. A matrix itself has only `vectorSpaceEnumId`, the vector space the matrix belongs to, as for a
  vector and a tensor: an m × n matrix is a vector of a space of matrices of dimension mn, not of the space of its
  rows or columns (a table of points in the plane is not a matrix of the plane), so it is written only when a
  declaration says it. `Matrix` has no `domainSpaceEnumId` or `codomainSpaceEnumId` (removed with B7B). Without
  them the space is not said, and no member stands for "unknown"; the meaning of the rows and the columns, when they
  have one, is the set of each axis, which makes the array a `Tensor` (below). A matrix has `purposeEnumId` `MpInput` when declared without value,
  `MpOriginal` with value, `MpOutput` as the result of `≔`; vectors and tensors have none (their purpose types
  have no input or output value). A dimension may be a constant declared with `let N = …`. An array declared
  without value and computed by `≔` in the same definition (`let v ∈ ℝ^2 m`, then `v ≔ A b`) is that output alone:
  the record and the link of its `≔`, with the unit of its `let`, and no input record or link of its own.
- **Tensor**: rank ≥ 3, or an element domain ℤ, ℕ, 𝔹, ℂ, or any axis given by a set or by a scalar without value.
  `rank`, `shape` (`[2,3]`, `[1,n]`), `dataTypeEnumId` (`DtFloat64`, `DtInt64`, `DtBool`, `DtComplex128`). One `TensorAxis` per
  axis, row-major `axisStride`, `axisTypeEnumId="TatDense"`; an axis given by a set has `purposeEnumId="TapIndexSet"`
  and `label` = the set symbol, shown only (T1.2): which set it is says the array's indexing system (below); a set
  without members gives the axis `axisSize="-1"`, the axes before it `axisStride="-1"` and the
  set symbol in `shape` (`[J]`, `[I,J]`) (S1); an axis given by a scalar without value has `axisSize="-1"` (dynamic, as in ONNX),
  `purposeEnumId="TapParameter"`, `label` = the scalar (the scalar itself is the indexing system's), and every
  stride that depends on it is −1; at the run its size is the value the scalar has there, from the inputs or the
  where of the model (`let w ∈ ℝ^n` with `where n = 3, w = (1, 2, 3)`), a whole number of 0 or more as any
  dimension (`E014` otherwise); a numeric axis has `purposeEnumId="TapFeature"`.
- **A dimension is a whole number** (A6): a literal or a scalar with a value, of 0 or more and below 2⁵³. A scalar
  `let n = 3.7` used as a dimension is `M047`, never cut to 3; so are a negative, an infinite and a too large one.
  0 is an empty axis, allowed where the construct allows it (an axis of an array); a coordinate space needs 1 or more
  (`M046`).
- The element domain ℝ₊ of an array has no field and is checked, not stored. The unit of an array is the
  `uomId` of the `MathModelData` that links it.
- A vector has `vectorSpaceEnumId` only when it lives in the space of the definition's mesh: the corners of
  the box, an unknown field and its boundary values (`Eng3DEuclideanSpace` for a 3-D box). Other vectors
  (decision variables, weights) have none.
- A number is written as a plain decimal, without exponent or trailing zeros (`10⁻⁶` → `0.000001`, `4.0` → `4`).
- Values are written as components (`MatrixComponent`, `VectorComponent` with `MctCanonical`/`VctCanonical`;
  `TensorElement` with `TctDense` and row-major `linearIndex`; a sparse element also has one `TensorElementIndex` per axis) with 0-based indices (D12,
  `lower::index_base`). A component that names a symbol is `MctSymbolic`/`VctSymbolic` with `symbolicValue`.
- `let a, b be coordinate systems in ℝ³` is a `CoordinateSystem` per name (`name`, `symbol`, `CstCartesian`) whose
  `vectorSpaceEnumId` is the declared space: `in ℝ²` `Eng2DEuclideanSpace`, `in ℝ³` `Eng3DEuclideanSpace`, `in ℝ^n`
  (a whole number of 4 or more, or a scalar) `EngNDEuclideanSpace`, the existing group without members; the compiler
  keeps `n` to check the maps, the records do not repeat it. The space is the vector space the frame's coordinates
  are in; the frame is a point of view on it (an origin and a base), not the space itself, and an indexing system
  (below) is neither. `let a, b be coordinate systems` without `in` is refused (`M046`): a system's space is never
  taken from a matrix, so a 4 × 4 is never read as ℝ⁴ when it moves points of ℝ³.
- `T_{a→b} ≔ A` is a change of coordinates: a `Transformation` with `purposeEnumId` `TpCoordTransform`, whose
  `domainSpaceEnumId` and `codomainSpaceEnumId` are the spaces of `a` and `b`, never taken from the size of `A`; `A`
  stays without space. `a` and `b` are in the same space, else `M046` names both. With `a` and `b` in ℝⁿ, `A` is
  n × n, a linear map, or (n + 1) × (n + 1), the homogeneous form of an affine map, rotation and translation
  together; any other size is `M046` with the sizes. The first is `TtLinearMap`, the second `TtHomogeneousMap`
  (below): the homogeneous form is linear on the homogeneous coordinates, and its size against the space of the
  systems says which form it is (`TtAffine` is x W + b, with a kernel and a bias, and no change of coordinates).
  A 4 × 4 matrix that no change of coordinates uses has no space and no geometric meaning.
- **The size must be known** (A5). The same 5 × 5 is the homogeneous form of a map of ℝ⁴, a linear map of ℝ⁵ and an
  error in ℝ⁶, so the compiler chooses the form only when it knows both n and the size of the matrix. Systems
  `in ℝ^n` with `n` a scalar without value are declared, but a change of coordinates between them is `M046` until
  `n` has a value in the text; the same for a matrix whose size is not known in the text (a set without members, a
  scalar without value). Nothing is guessed: before the specialization of a component gives n, a change of
  coordinates is not translated. **Both n are needed** (A11): `a` in ℝⁿ with `n` without value and `b` in ℝ⁵ are
  both `EngNDEuclideanSpace`, but one known n says nothing of the other, so the change is `M046` naming the system
  whose n has no value, in either direction; with `n = 5` it is a change of ℝ⁵, with `n = 4` two spaces.
- **A matrix only declared costs nothing** (A12). To check a matrix written in the text the compiler counts its
  components first and makes a list of rows × cols values only when they are all there, with the product checked;
  a matrix only declared (`let R ∈ ℝ^{N×N}`) is described by its size, however large, and no value list is made.
  The singularity check is an LU, O(n³): it runs at translation for a side of at most 512 and is left to the run
  above that (`E046`), never skipped there.
- **A change of coordinates can be undone** (A7). A frame change between two frames of one space is invertible: its
  linear part, the matrix of a linear map or R of the homogeneous form [R t; 0 1], is not singular. With the values
  in the text the compiler checks it (`M046`); with values given by a model or a run, the run checks it before
  anything uses the change (`E046`). A linear map that is no change of coordinates, a product `A x` with a singular
  `A`, stays valid: only `T_{a→b}` is held to it. Nothing asks the base to be orthonormal: a frame may be oblique.
- **Singular in mathematics, singular in binary64** (A13). A matrix is singular when its determinant is 0, a fact
  about real numbers; a run has binary64 numbers, where it can only see pivots. The check divides the matrix by its
  largest |entry| (so the answer is the same at any scale and a finite matrix cannot overflow in the elimination),
  then runs an LU with partial pivoting, and tells four answers apart, each with its own message: **singular**, a
  pivot exactly 0 (dependent rows, [1 2; 2 4], or all zeros); **singular at the working precision**, a pivot not 0
  but at most n · ε (diag(1, 10⁻¹⁸) has an inverse in exact arithmetic, but not one a run can trust, so it is no
  change of coordinates either; diag(1, 10⁻¹²) is above n · ε and is kept); **not finite**, a NaN or an infinity
  given by a model or a run; **not square** of the size of its space. The check is in `math-ir` (`frames.rs`), shared
  by the compiler and the engines: a small deterministic test, not a linear-algebra library.
- **Which form a change of coordinates is** (D9). The size of the matrix tells the form only against the space of the
  systems, and the records of `ℝⁿ` for n ≥ 4 do not repeat n (`EngNDEuclideanSpace`, above). So a 5 × 5 between
  systems in ℝ⁴ (homogeneous) and a 5 × 5 between systems in ℝ⁵ (linear) gave the same records, and a model read back
  without its text could no longer say whether the last row must be (0 … 0 1). The form is therefore written on the
  transformation: n × n is `TtLinearMap`, (n + 1) × (n + 1) is `TtHomogeneousMap`; from the form and the size the
  records give n again (rows, or rows − 1). Both are children of `TtUnaryLin` (D11): a change of coordinates is one
  operator, fixed by its matrix and applied to one operand (`TotSingle`), so it is unary; the homogeneous form is
  linear on the homogeneous coordinates and affine in the original space. `TtMatrixApply` and `TtMatrixProduct`, the
  product of two operands that may both vary (`A x` with `A` an unknown), stay under `TtBinaryLin`.
- **Applying a change of coordinates** (D9). A frame change moves a **point** and a **free vector** differently, as
  in any book of affine geometry: with `a`, `b` in ℝⁿ and `p`, `v` in ℝⁿ (the coordinates in `a`),
  - `T_{a→b}(p)` is the point in the coordinates of `b`: `H p` for a linear map, `R p + t` for the homogeneous form
    H = [R t; 0 1] (R n × n, t ∈ ℝⁿ);
  - `T⃗_{a→b}(v)` (the arrow above the letter, as for the linear part of an affine map; on a keyboard
    `lin(T_{a→b})(v)`) is the free vector in the coordinates of `b`: `H v` for a linear map, `R v` for the
    homogeneous form, never moved by t;
  - so `T_{a→b}(p + v) = T_{a→b}(p) + T⃗_{a→b}(v)`, and for a linear map `T` and `T⃗` are the same.
  The homogeneous form is split once, where it is defined: `T⃗_{a→b}` is the block `H[1:n, 1:n]`
  (`TtBlockMatrixExtr`) and `t_{a→b}` the last column without its last element: the block `τ_{a→b}` =
  `H[1:n, n+1:n+1]` reshaped to ℝⁿ. The blocks are cut from the change of coordinates, not from its matrix, so whatever
  uses them runs the change of coordinates and its check of the last row; the three names are the model's, for
  reading and for output. A computed change (below) names its matrix `M_{a→b}`. A linear map is its own linear part: its application reads the map, not its matrix, so the check below runs whatever outputs a run asks for (A7). Every application is then a matrix-vector product and a sum, the operators every engine already has. An argument
  that is not in ℝⁿ is `M004`; a change of coordinates applied with two arguments is `M046`.
- **Inverse and composition** (D9). `T_{b→a} ≔ T_{a→b}⁻¹` and `T_{a→c} ≔ T_{b→c} T_{a→b}` (also `T_{b→c} ∘ T_{a→b}`)
  are changes of coordinates whose matrix is computed: the inverse matrix, the product. Both forms compose and invert
  within themselves (the inverse of [R t; 0 1] is [R⁻¹ −R⁻¹t; 0 1], the product of two homogeneous forms is one);
  mixing a linear and a homogeneous form, chaining `T_{b→c}` after a `T_{x→y}` whose `y` is not `b`, or an inverse or
  product whose systems are not those of the left side, is `M046`. A singular matrix has no inverse (`E023` at the run).
- **A homogeneous matrix** has the last row (0 … 0 1): with values in the text the compiler checks it (`M046`, the
  row it found); with values given by a model or a run, the run checks it before anything uses the change of
  coordinates (`E046`). A change of coordinates is a definition: it is translated, stored and run even when nothing applies
  it, and its matrix and the blocks of its homogeneous form are computed by the run.
- **Indexing systems** (CoordinateSystemAxisPlan.md). Which set, tuple set or scalar stands on each axis of an
  array is a property of the array's coordinates, not of a model's use of it and not of its layout: it is an
  **indexing system**, a `CoordinateSystem` with `coordinateSystemTypeEnumId="CstIndexed"` that the array names by its
  `coordinateSystemId`, and one `CoordinateSystemAxis` per axis of the array, `axisIndex` 0 … rank − 1 with no gap.
  An indexing system has no `vectorSpaceEnumId` (it is a product of finite orders, not a frame of a space: two axes of
  3 and 2 members index 6 positions, they are not two base vectors); every other system still needs one. The
  `TensorAxis` rows keep size, stride, layout and purpose, and never a domain. Each `CoordinateSystemAxis` is of one
  kind, `axisTypeEnumId`, and holds that kind's fields only:
  - `CsatPositional`: an axis of numbers 0 … n − 1, with no reference; its length is the array's;
  - `CsatSet`: an ordered set: `indexEnumTypeId` its `EnumerationType` (in a definition, the members not known), and
    in a model's array also `indexEnumGroupId`, the group of members in their order (the model's group, 8.6), whose
    `relatedEnumTypeId` is that type; a stored result names the type only (11.1);
  - `CsatTuples`: a tuple set (8.10), `tupleTensorId` its `Tensor`, never the array itself;
  - `CsatParameter`: a size given by a scalar without value, `parameterId`;
  - `CsatRecords`: records of Moqui, `refEntityName` and the primary key split as `CategoryObject` splits it
    (`refPkPrimaryValue`, `refPkSecondaryValue`, `refPkRestCombinedValue`), `purposeEnumId` the role (which records
    of it), one of the collections the server reads by its own code: `moqui.math.Graph` with `CsapGraphVertices` or
    `CsapGraphEdges`; any other entity or role is `E045`. The language does not write this kind yet, and the order of
    the records is refused (`E045`) while no stored order of them exists: a graph changes, and its order today is not
    the order a stored array was computed in.
  An array with no `coordinateSystemId` has positional axes only and needs no system. The translation writes one
  indexing system for each array with an axis over a set, a tuple set or a scalar, `<array>_ix` (fitted to 40
  characters as every id), before the array that names it; an array of fixed sizes only gets none. A run's stored
  result over sets gets one too, `<result>_ix`, its set axes naming the sets' types (11.1) and the others
  positional. The systems belong to the array: they are in its model's or definition's closure (11.3), deleted and
  written again with it, and a copy of a stored component (11.11) copies the systems of the arrays it copies and not
  of those it leaves out. A `TensorAxis` has seven fields (`tensorId`, `axisIndex`, `axisSize`, `axisStride`,
  `axisTypeEnumId`, `purposeEnumId`, `label`) and no reference: the references, the unit and the bounds it had are gone
  (FrozenRemovalPlan.md B8); the symbol of a set is read from its `EnumerationType`, never from a label. The same numbers read over I × K
  and over K × I are two arrays with two systems: the system is never chosen by the model that uses the array. A
  system is not changed once an array names it. A system that breaks a rule is `E045`, checked by the reader of the
  run, so it holds with the entity rules off: a geometric system without its space, an axis missing, twice or past
  the rank, an axis whose fields are not of its kind or not of exactly one kind, a group that is not an `EnumGroup` or
  is of another type, a tuple set that is the array itself; and the array: a `Tensor` whose `rank` is missing, not a
  whole number from 0 to 64, or not the number of sizes of its `shape` or of its `TensorAxis` rows. The array is named
  by its entity and its id (a `Vector`, a `Matrix` and a `Tensor` may share an id). The members of a set axis are in
  the order of their `sequenceNum`, with the rules of 8.6 (`E006`: a member without a place, two at one place, one
  name under two ids).
- `f : D → C implemented by "file" (Type)` is a `MathModelDefContent` `<Def>_f` of that type, with
  `contentLocation` the file and `description` the signature.

### 8.4 Expressions
- Every operation is a `Transformation` with its `TransformationOperand`s; nothing of the expression is lost.
  A symbol defined by `≔` is used through `operandTransformationId`; a declared symbol through its object
  (`operandMatrixId`, `operandVectorId`, `operandTensorId`, `operandParameterId`); a numeric constant through a
  `Parameter` of `PdGenericDecimal` with `numericValue`. A nested transformation carries
  `parentTransformationId`. The string after a definition (`h ≔ … "Linear layer 1"`) is the `name`.
- `x_{premium}`, the element of a vector indexed by a set at one of its members, is a `TtTensorElement` with
  the vector as `TotSingle` and the member as `TotIndex`, an `operandEnumId` on `<Def>_J_premium`. Its position is
  taken at the run from the members of the model or of the inputs (`E005` when they do not have it).
- `c[a]` whose index holds an unknown (`c` a vector of data, `a` an integer unknown, in a model solved by a CP
  engine) is a `TtTensorElement` with `c` as `TotSingle` and the index expression as `TotIndex`: the element at
  position a, 1-based as every index of the text (D12), so `a` ranges over 1 to the length of `c`. A CP engine
  posts it as its `element` (8.5); another engine refuses it. With an index of data only, `W[ids]` stays
  `TtEmbedding` (below).
- A tuple of expressions `(a, b, …)` (two items or more, in an expression) is the vector of their elements in
  order: `TtTensorConcat` with each item a `TotSingle`, in order. An item is a scalar (one element) or a vector (its
  elements); a matrix or a tensor among them is `M004`. `‖(1 − x, 10 (y − x²))‖²` is the squared norm of the vector
  of the two residuals. Data written as a tuple in a `where` (`v = (1, 2)`) stay data.
- `x[k]` with one index `k` (`A[i, j]` with one for each axis, each a `TotIndex` in order) that is a scalar of data (a number, a scalar symbol or an expression of them) and `x` a
  vector is the element at position `k`, 1-based (D12): `TtTensorElement` with `x` as `TotSingle` and `k` as
  `TotIndex`; a position outside 1 to the length of `x` fails at the run. A vector or tensor of ids, `W[ids]`,
  stays `TtEmbedding` (below).
- `max(x)` and `min(x)` of a vector, `max(a, b, …)` and `min(a, b, …)` of scalars, are `TtTensorMax` and
  `TtTensorMin` with each argument a `TotSingle`, in order: the largest (smallest) of all the elements of the
  arguments. Of known values any engine computes them, of the unknowns a CP engine (8.5) and those that work on
  values (argmin, diffsol); their derivative is the one of the element chosen, the first when several are equal. `max` and `min`
  followed by `_` remain the objective (8.5).
- Roles (ADR 0005): one operand is `TotSingle`; two are left and right; catalog calls bind roles by name or by
  homonymy, never by position (`γ` → weight, `β` → bias, `W_q` → `TotQueryKernel`, `mask` → `TotMaskTensor`).
  Homonymy tries the whole symbol first (`W_q` → `TotQueryKernel`), then its part before `_` (`γ_f` → `γ`); a
  name given with `=` matches the role's or parameter's code, its symbol, or the last word of its code
  (`mask` → `TotMaskTensor`, code attnMask; `heads` → `NumHeads`, code numHeads), and must match exactly one.
  A role takes its typed variant when the operand is a matrix, vector or tensor and the seed has one
  (`TotLeftMatrix`, `TotKernelVector`, …; `TotSingle` has none, the mask role exists only as `TotMaskTensor`),
  and its generic one when the operand is a `Parameter` or a transformation (`TotLeft`, `TotKernel`, …).
  An operation parameter is a `TotParameter` operand whose `Parameter` belongs to the operation's `ParameterDef`
  (`x²` and `x^{2}` → `TtTensorPow` with `PowExponent` = 2; an exponent that is not a number, `a^b` or `2^{n}`,
  makes `TtTensorPow` with the base as `TotLeft` and the exponent as `TotRight`, element-wise with the shapes of
  `TtTensorMul`: with a known exponent the power of each element, as `x²`; when the exponent holds an unknown,
  e^{b ln a}, the base then > 0; `heads = H` → `NumHeads` with the value of `H`; `Sobel_x` →
  `SobelDx` = 1, `SobelDy` = 0); a parameter left out keeps the `defaultValue` of its `ParameterDef` and is not
  written. An enumerated option is a `TotEnumValue` operand (`‖A‖_F` → `TtNorm` with `NoMatFrobenius`).
  A parameter given by a scalar of the definition declared without value (`let e ∈ ℝ`, then `LN(X; eps = e)`) is
  the same `TotParameter`, its `Parameter` holding the name of the scalar as `symbolicValue` and no `numericValue`:
  a service reads it as a stored expression of its in-parameters. The definition is complete without the number;
  the run takes the value the scalar has there (the caller's inputs, the where of the model, or the value a binding
  of 11.10 gives), and a scalar still without value at the run is `E015`. A parameter that decides a shape at the
  translation needs a number known in the definition: an axis (`dim`, `dim1`, `dim2`), `keepdim`, `k`, the tuples
  (`shape`, `sizes`, `repeats`, `dims`, `shifts`, `pad`, `scale_factor`), a position, a length or a size of a kernel,
  a window or a stride. Given by a scalar without value, these are `M006`, naming the parameter and the shape it
  decides; never a default in its place.
- Catalog (plan, Appendix B): juxtaposition or `*` of two matrices is `TtMatrixProduct`; when one side is scalar
  it is `TtTensorMul`; `⊙` is `TtTensorMul`, `/` `TtTensorDiv`, unary `−` `TtTensorNeg`, `√` `TtTensorSqrt`, `e^{…}`
  and `exp` `TtTensorExp` (when `e` is not a declared symbol; `e^A` of a square matrix is `TtMatrixExp`), `GELU(x; approximate = 1)` the tanh approximation
  of `TtTensorGelu` (`GeluApproximate`, GPT-2's `gelu_new`; `GELU(x)` the exact one), `cos`/`sin` `TtTensorCos`/`TtTensorSin`,
  `Aᵀ` `TtMatrixTranspose`, `⊗` `TtTensorOuter`, `∗` `TtFilter2D` (left operand the kernel `TotKernelMatrix`,
  right the input `TotSingle`), `W[ids]` with integer indices `TtEmbedding` (weight `TotKernelMatrix`, input
  `TotSingle`); `{…}` after `^` groups, it is not a set. The values of `ids` are data, token ids as a tokenizer
  gives them: 0-based, the row of `W` they select (D12 is about the index notation of the text, not about data);
  the result has the shape of `ids` followed by the columns of `W`. An id that is not a whole number in
  `[0, rows of W)` is `E019`.
  In a sum, a term `x W` followed by a vector `b` forms `TtAffine` (input `TotSingle`, weight `TotKernel*`, bias
  `TotBias*`), the remaining terms are added left to right (`r + X Wᵀ + b` → `r + TtAffine(X, Wᵀ, b)`).
- **Element-wise functions** (phase 3, 2-bis a; PyTorch's Core ATen). Each is a call, element by element on a
  scalar, vector, matrix or tensor, with the operand as `TotSingle`; the record is `TtTensor<Name>`:

  | Call | Record | Value |
  | --- | --- | --- |
  | `tan`, `sinh`, `cosh` | `TtTensorTan`, `TtTensorSinh`, `TtTensorCosh` | as named (`tanh` is `TtTensorTanh`) |
  | `acos`, `asin`, `atan` (also `arccos`, `arcsin`, `arctan`) | `TtTensorAcos`, `TtTensorAsin`, `TtTensorAtan` | the principal value |
  | `acosh`, `asinh`, `atanh` (also `arcosh`, `arsinh`, `artanh`) | `TtTensorAcosh`, `TtTensorAsinh`, `TtTensorAtanh` | the principal value |
  | `erf` | `TtTensorErf` | the error function |
  | `expm1`, `log1p` | `TtTensorExpm1`, `TtTensorLog1p` | eˣ − 1 and ln(1 + x), exact near 0 |
  | `log2`, `log10` | `TtTensorLog2`, `TtTensorLog10` | the logarithm in base 2, 10 |
  | `ceil`, `floor`, `trunc` | `TtTensorCeil`, `TtTensorFloor`, `TtTensorTrunc` | the integer above, below, toward 0 |
  | `round` | `TtTensorRound` | the nearest integer, a half to the even one (as `torch.round`) |
  | `sign` (also `sgn`) | `TtTensorSign` | −1, 0 or 1 |
  | `reciprocal`, `rsqrt` | `TtTensorReciprocal`, `TtTensorRsqrt` | 1/x and 1/√x |
  | `clamp(x; lower = a, upper = b)` | `TtTensorClamp` (`ClampLower`, `ClampUpper`) | x held in [a, b]; a bound left out is none |
  | `hardtanh(x; lower = a, upper = b)` | `TtTensorHardTanh` (`HardTanhLower` −1, `HardTanhUpper` 1) | x held in [a, b] |
  | `ELU(x; alpha = α)` (also `elu`) | `TtTensorElu` (`EluAlpha` 1) | x for x > 0, α(eˣ − 1) otherwise |
  | `LeakyReLU(x; slope = α)` (also `leaky_relu`) | `TtTensorLeakyReLu` (`LeakyReluNegativeSlope` 0.01) | x for x > 0, αx otherwise |
  | `SELU(x)` (also `selu`) | `TtTensorSelu` | λx for x > 0, λα(eˣ − 1) otherwise, with the constants of the method, λ = 1.0507009873554805 and α = 1.6732632423543772 |
  | `Mish(x)` (also `mish`) | `TtTensorMish` | x tanh(ln(1 + eˣ)) |
  | `hard_sigmoid(x)` (also `hardsigmoid`) | `TtTensorHardSigmoid` | x/6 + 1/2 held in [0, 1] |

  Two more take a second operand by name. `PReLU(x; weight = a)` (also `prelu`) is `TtTensorPRelu`, with `a` as
  `TotKernel`: x for x > 0, aₖ x otherwise, where `a` has one value for all the elements, or one for each channel, the
  second axis of x (the only one of a vector), as torch; another length is `M004`. `swiglu(x)` is `TtTensorSwiGlu`:
  x is cut in two halves a and b along its last axis, and the value is silu(a) ⊙ b, of half the length on that axis; a
  last axis of odd length is `M007`.

  Five take two operands, written in the order of the function (the one exception to roles by name, as
  `max(a, b)`): the first is `TotLeft`, the second `TotRight`, with the shapes of `TtTensorMul`:
  `atan2(y, x)` `TtTensorAtan2` (the angle of the point (x, y), in (−π, π]), `fmod(a, b)` `TtTensorFmod` (a − b
  trunc(a/b), the sign of a), `remainder(a, b)` `TtTensorRemainder` (a − b floor(a/b), the sign of b),
  `maximum(a, b)` and `minimum(a, b)` `TtTensorMaximum`, `TtTensorMinimum` (the larger, the smaller element).
  Another number of operands is `M024`. A derivative (argmin, diffsol) is the function's own; the steps of `ceil`,
  `floor`, `round`, `trunc`, `sign`, `fmod`, `remainder` and the corners of `clamp`, `hardtanh`, `hard_sigmoid`,
  `PReLU`, `maximum`, `minimum` have the derivative of the side the point is on (0 across a step). The reference executor, argmin,
  diffsol, LibTorch and Candle run them; Clarabel and Pumpkin do not (`E013`).
- **Booleans** (phase 3, 2-bis b). A comparison `=`, `≠`, `<`, `≤`, `>`, `≥` (ASCII `=`, `!=`, `<`, `<=`, `>`,
  `>=`) is a relation where it stands as a statement (a constraint, an equation, `stop when`), and a **boolean value**
  where it stands inside an expression: an argument of a function, the right side of `≔`, an operand of another
  boolean operation (`m ≔ x > 0`, `where(x > 0, x, 0.1 x)`). The value is element-wise, with the shapes of
  `TtTensorMul`, and its own records: `TtTensorEq`, `TtTensorNe`, `TtTensorLt`, `TtTensorLe`, `TtTensorGt`,
  `TtTensorGe`, with the left side as `TotLeft` and the right one as `TotRight`; the relations keep `TtEquality`,
  `TtLessEqual`, … (above).
  - A boolean is a type of its own, true or false, not a number. A number where a boolean is wanted, or a boolean where
    a number is wanted (`x · (x > 0)`, `exp(m)`), is `M030`. `𝟙(m)` (ASCII `ind(m)`, the indicator) is the number 1
    where `m` is true and 0 where it is false, `TtTensorIndicator` with `m` as `TotSingle`; `x ≠ 0` is the boolean of
    a number.
  - The domain 𝔹 stays the numbers 0 and 1: a 𝔹 unknown or datum is a number (`Σ_i w_i x_i ≤ c`), and `x ≠ 0` is
    its boolean. At the head of a constraint a clause still reads a 𝔹 unknown as holding when it is not 0 (2-ter f).
  - Logic inside an expression: `a ∧ b` `TtTensorLogicalAnd`, `a ∨ b` `TtTensorLogicalOr` (`TotLeft`, `TotRight`),
    `¬a` `TtTensorLogicalNot` (`TotSingle`), `xor(a, b)` `TtTensorLogicalXor`; `logical_and`, `logical_or`,
    `logical_not` and `logical_xor` are the same functions by name. Their operands are booleans. At the head of a
    constraint `∧`, `∨`, `¬` keep `TtAnd`, `TtOr`, `TtNot` (clauses, 2-ter f).
  - `bitwise_and(a, b)`, `bitwise_or(a, b)`, `bitwise_xor(a, b)`, `bitwise_not(a)`: `TtTensorBitwiseAnd`,
    `TtTensorBitwiseOr`, `TtTensorBitwiseXor`, `TtTensorBitwiseNot`. On booleans they are the logical operations; on
    integer numbers the operations on their bits (two's complement, 64 bits); a value that is not an integer stops
    the run. Both operands are booleans or both numbers.
  - `where(c, a, b)` is `TtTensorWhere`: `a` where `c` is true, `b` where it is false, element by element, with the
    three broadcast together. `c` is a boolean, `TotCondition`; `a` is `TotLeft`, `b` `TotRight`, both numbers or both
    booleans, and the result is of their type. It takes its three operands in order, like the binary functions
    above; another number is `M024`.
  - `isnan(x)` and `isinf(x)` (`TtTensorIsNan`, `TtTensorIsInf`, `TotSingle`) are true where `x` is not a number,
    or infinite.
  - A boolean has no derivative: `where` has the derivative of the side chosen at the point, `𝟙(m)` none.
  - A result of `≔` may be a boolean: its record is a `Tensor` of `DtBool` (a rank-0 one for a single value), and
    the run returns it as every result, in numbers: 1 for true, 0 for false. An objective, a constraint and the
    right side of an equation are numbers: a boolean enters them through `where` or `𝟙`.
  - The reference executor, argmin, diffsol, LibTorch and Candle run them; Clarabel and Pumpkin do not (`E013`).
- **Reductions and sorting** (phase 3, 2-bis c). A function of one operand, `TotSingle`, that reduces it or works
  along one of its axes:

  | Written | Record (parameters) | Result |
  |---|---|---|
  | `sum(x)` | `TtTensorSum` | the sum of the elements (also `Σ`, above); followed by `(`, the ASCII `sum` and `prod` are these functions, not `Σ` and `Π` |
  | `mean(x)` | `TtTensorMean` | their mean |
  | `prod(x)` | `TtTensorProd` | their product; 1 when there is none |
  | `var(x; correction = c)` | `TtTensorVar` (`VarCorrection` 1) | Σ (xᵢ − x̄)² / (N − c): the sample variance with c = 1, the population one with c = 0 |
  | `max(x; dim = k)`, `amax(x)` | `TtTensorMax` | the largest element |
  | `min(x; dim = k)`, `amin(x)` | `TtTensorMin` | the smallest element |
  | `argmax(x)`, `argmin(x)` | `TtTensorArgMax`, `TtTensorArgMin` | the position of the largest (smallest) element, 1-based, the first one on a tie |
  | `any(m)` | `TtTensorAny` | true when an element of the boolean `m` is true (`¬any(¬m)` is "all") |
  | `cumsum(x)` | `TtTensorCumSum` (`AlongDim` −1) | the running sum along an axis, of the shape of `x` |
  | `sort(x; descending = 1)` | `TtTensorSort` (`AlongDim` −1, `SortDescending` 0) | the elements along an axis in increasing (decreasing) order |
  | `topk(x; k = n, largest = 0)` | `TtTensorTopK` (`AlongDim` −1, `TopK`, `TopKLargest` 1) | the n largest (smallest) elements along an axis, the first first |
  | `log_softmax(x)` | `TtTensorLogSoftmax` (`SoftmaxDim` −1) | xᵢ − ln Σⱼ e^{xⱼ} along an axis |
  | `logsumexp(x)` | `TtTensorLogSumExp` | ln Σᵢ e^{xᵢ}, computed as m + ln Σᵢ e^{xᵢ − m} with m the largest element, so that no e^{xᵢ} leaves the range of the numbers; −∞ when every element is −∞ |
  | `argsort(x; descending = 1)` | `TtTensorArgSort` (`AlongDim` −1, `SortDescending` 0) | the positions, 1-based, that `sort` takes the elements from along an axis; equal elements keep their order (a stable sort) |

  - The axis is the parameter `dim`, 1-based as every index of the text (D12): `dim = 1` is the first axis, a
    negative one counts from the last (`dim = −1`); 0 or an axis the operand does not have is `M007`. The record
    holds it 0-based, as torch (`dim = 2` → 1; −1 stays −1). This holds for every `dim` of a call: `softmax(x; dim = k)` too
    normalizes along the axis k (the last one when left out), as `log_softmax`.
  - The reductions (sum, mean, prod, var, max, min, argmax, argmin, any, logsumexp) take `dim` (`ReductionDim`) and
    `keepdim` (`ReductionKeepdim` 0): without `dim` they reduce every element to one value, with it the axis `dim`
    goes away, or stays with length 1 when `keepdim = 1`. `argmax` and `argmin` without `dim` give the position in
    the elements read row by row (row-major). `max` and `min` with several operands remain the largest (smallest)
    of them all (above); with `dim` or `keepdim` they take one.
  - `cumsum`, `sort`, `argsort`, `topk` and `log_softmax` work along the axis `dim`, the last one when it is left out; their
    result keeps the other axes. `topk` needs `k`, from 1 to the length of the axis (`M007` otherwise).
  - `any` takes a boolean and gives a boolean (`M030` otherwise, 2-bis b); `argmax`, `argmin` and `argsort` give whole numbers,
    the others numbers.
  - A derivative (argmin, diffsol) is the function's own for sum, mean, prod, var, cumsum, log_softmax and logsumexp; max, min,
    sort and topk have the derivative of the elements they pick at the point; argmax, argmin and argsort are constant
    there (derivative 0); `any` has none (a boolean).
  - The reference executor, argmin, diffsol, LibTorch and Candle run them; Clarabel takes only `sum` (a linear map);
    Pumpkin takes `sum`, `max` and `min` (with `dim` and `keepdim` too, 2-ter f); the others refuse them (`E013`).
- **Losses and dropout.** A loss compares what a model says with what it should say. Its two operands stand in order before
  `;`, as in torch: what the model says, `TotSingle`, and the target, `TotRight`:

  | Written | Record (parameters) | Each term |
  |---|---|---|
  | `mse_loss(ŷ, y)`, `MSE(ŷ, y)` | `TtLossMse` | (ŷᵢ − yᵢ)² |
  | `l1_loss(ŷ, y)`, `MAE(ŷ, y)` | `TtLossL1` | \|ŷᵢ − yᵢ\| |
  | `cross_entropy(z, y; weights = w, label_smoothing = ε)` | `TtLossCrossEntropy` (`TotWeights`; `LabelSmoothing` 0) | −Σ_c w_c t_c ln softmax(z)_c, one for each example; z are the scores, not the probabilities |
  | `binary_cross_entropy_with_logits(z, y)`, `bce_with_logits(z, y)` | `TtLossBceWithLogits` | ln(1 + e^{zᵢ}) − yᵢ zᵢ: −ln of the probability σ(zᵢ) gives to yᵢ |
  | `nll_loss(p, y; weights = w)` | `TtLossNll` (`TotWeights`) | −w_{yₙ} p_{n, yₙ}, one for each example: p are log-probabilities, as `log_softmax` gives them, with the classes on the second axis; y holds positions as a target of `cross_entropy` |
  | `huber_loss(ŷ, y; delta = δ)` | `TtLossHuber` (`HuberDelta` 1) | ½ (ŷᵢ − yᵢ)² where \|ŷᵢ − yᵢ\| ≤ δ, δ (\|ŷᵢ − yᵢ\| − ½ δ) elsewhere |
  | `Dropout(x; p = 0.5)` | `TtDropout` (`DropoutProbability` 0.5) | in a training each element is 0 with probability p, else xᵢ / (1 − p); in every other run x itself |

  - `reduction` (`TotEnumValue` of `LossReduction`) says what is given of the terms: `"mean"`, also when it is left out, `"sum"`,
    or `"none"`, all of them.
  - The two operands of `mse_loss`, `l1_loss`, `huber_loss` and `binary_cross_entropy_with_logits` have the same shape (`M004`, or `E014` where it is known
    only at the run): torch would stretch `N × 1` against `N` to `N × N`, and the loss would be of pairs that do not exist. The target of
    the last one is a probability, 0 or 1 for a class that is known; it is not checked, as in torch.
  - The classes of `cross_entropy` are the second axis of `z ∈ ℝ^{N×C}` or `ℝ^{N×C×…}`, as in torch, and the only one of a vector.
    The target has one of two forms, told apart by its shape. Without the axis of the classes (`y ∈ ℝ^N`) it holds the position of the class,
    from 1 to C as every index of the text (D12) and as `argmax(z; dim = 2)` gives it: torch counts them from 0. Then t is 1 in that class.
    A target in 𝔹 holds one of two classes, as a `y` in 𝔹 of a tree does (8.4, trees): 0, false, is the first class and 1, true, the second;
    every engine reads it so.
    A value that is not such a position is `E019`. With the shape of `z` it holds the probability of every class, t = y.
  - `nll_loss` reads its target and its weights as `cross_entropy` does with positions, the mean over Σ w_{yₙ}; it
    takes no probabilities and no `label_smoothing`. `cross_entropy(z, y)` is `nll_loss(log_softmax(z; dim = 2), y)`.
    δ of `huber_loss` is > 0 (`E014`).
  - `label_smoothing = ε`, from 0 to 1, takes (1 − ε) t + ε / C in the place of t. `weights = w` has one value for each class. With positions the
    mean is then over Σ w_{y_n}, as torch; with probabilities it is over the number of examples, as torch.
  - `cross_entropy` and `binary_cross_entropy_with_logits` read scores because ln σ(z) and ln softmax(z) keep their digits where the probability is 0 or 1 to the last one.
  - The target and the weights of a loss are data or computed; a derivative goes through the target too when it depends on the
    unknowns, but not through a position, nor through the weights where a position picks them. The derivative of `l1_loss` where the two are equal is 0.
  - `Dropout` draws from `EngineSeed` at each step of a training (8.14), with the generator of LibTorch; the loss before and after and the outputs
    are those of the model without it, as after torch's `model.eval()`. p is from 0 to 1.
  - The reference executor, argmin, diffsol, LibTorch and Candle run the losses; the others refuse them (`E013`). The reference executor,
    LibTorch and Candle run `Dropout`; argmin and diffsol refuse it (`E013`): they have no steps to draw for, and would leave it out in silence.
- **Statistics** (M4). Functions of one operand, `TotSingle`, on a set of observations:

  | Written | Record (operands, parameters) | Result |
  |---|---|---|
  | `mean(x; weights = w)` | `TtWeightedMean` (`TotWeights`) | x̄ = Σ wᵢxᵢ / Σ wᵢ |
  | `var(x; weights = w, correction = c)` | `TtWeightedVar` (`TotWeights`; `WeightedVarCorrection` 1) | Σ wᵢ (xᵢ − x̄)² / (Σ wᵢ − c) |
  | `quantile(x; q = p, method = "linear")`, `median(x)` | `TtTensorQuantile` (`TotEnumValue` of `QuantileMethod`, `TotWeights`; `QuantileProbability` 0.5) | the value below which a part p of the observations lies, p from 0 to 1 |
  | `moment(x; order = k, standardized = 0)` | `TtTensorMoment` (`TotWeights`; `MomentOrder`, `MomentStandardized` 0) | the central moment Σ wᵢ (xᵢ − x̄)ᵏ / Σ wᵢ; with `standardized = 1` over σᵏ: the skewness with k = 3, the kurtosis with k = 4 (3 for a normal, nothing subtracted) |
  | `cov(x; dim = 1, correction = c)` | `TtCovariance` (`TotWeights`; `ObservationDim` 1, `CovarianceCorrection` 1) | of a matrix with one observation per row (`dim = 1`; per column with 2), the matrix Cⱼₖ = Σᵢ wᵢ (xᵢⱼ − x̄ⱼ)(xᵢₖ − x̄ₖ) / (Σ wᵢ − c) of its variables |
  | `corr(x; dim = 1)` | `TtCorrelation` (`TotWeights`; `ObservationDim` 1) | Cⱼₖ / √(Cⱼⱼ Cₖₖ) |
  | `histogram(x; edges = e, density = 0)` | `TtHistogram` (`TotEdges`, `TotWeights`; `HistogramDensity` 0) | from M + 1 increasing edges the M sums of the weights of the elements with eᵢ ≤ x < eᵢ₊₁, the last with its upper edge too; an element outside counts in none; with `density = 1` each over its width and their sum |
  | `windows(x; length = n, step = s, dim = k)` | `TtTensorWindows` (`WindowsLength`, `WindowsStep` 1, `WindowsDim` −1) | the windows of n elements along the axis k, one every s: that axis counts the windows, ⌊(L − n) / s⌋ + 1, and a new last axis holds their elements; what does not fill a window is left out. `mean(windows(x; length = 5); dim = −1)` is a moving average |

  - `mean`, `var`, `quantile`, `median` and `moment` are reductions: `dim` and `keepdim` as above. `√var(x)` is the
    standard deviation.
  - **Weights.** `weights = w` says how many times each observation counts: 1 for all when left out. `w` has the shape of
    `x`, or with `dim` is a vector with one value for each position of that axis; `cov` and `corr` take one for each
    observation. N is Σ wᵢ, in the correction too: weights that are not counts, as 1/σ² of a measure, want
    `correction = 0`. A weight that is negative or not finite is `E014`; so is a fraction in `quantile`, which orders
    the observations.
  - **Missing values.** A value that is not a number is missing, and it is never passed over in silence: the result is
    not a number, and for a `histogram`, which could not place it, the run stops (`E014`). To leave it out, give it the
    weight 0, which drops the observation whatever its value and its place: `mean(x; weights = 𝟙(¬isnan(x)))`. A weight 0
    that moves with an unknown stays, for its derivative. `max`, `min`, `sort`,
    `topk`, `argmax` and `argmin` take a value that is not a number as the largest, and `max` and `min` give it when
    there is one, as torch.
  - **Too few observations.** Where Σ wᵢ is 0, or not above the correction, there is no value: the result is not a
    number. So are the correlation and the standardized moment of a constant, whose variance is exactly 0.
  - **Quantiles.** The ordered observations y₀ … y_{N−1} are read at the position h, between two of them along a straight
    line. A position nearer to a whole number than the rounding is that number. `method`, with the names of numpy:

    | `method` | `QuantileMethod` | h |
    |---|---|---|
    | `"linear"` (when left out) | `QmLinear` | (N − 1) p |
    | `"hazen"` | `QmHazen` | N p − 1/2 |
    | `"weibull"` | `QmWeibull` | (N + 1) p − 1 |
    | `"median_unbiased"` | `QmMedianUnbiased` | (N + 1/3) p − 2/3 |
    | `"lower"`, `"higher"`, `"midpoint"` | `QmLower`, `QmHigher`, `QmMidpoint` | the position of `"linear"`: the element below it, the one above, their mean |
    | `"inverted_cdf"` | `QmInvertedCdf` | ⌈N p⌉ − 1: the least observation that at least a part p does not exceed |

    h is held from 0 to N − 1.
  - **Samples that are not equidistant** have no mean of their own: `mean(y)` counts each once. The mean over the
    abscissa is `integrate(x, y) / (x[N] − x[1])`, or `weights` with the width that each sample stands for.
  - A derivative (argmin, diffsol) goes through all of them, through the weights too; a quantile has the one of the
    elements it reads, the counts of a `histogram` and its edges none.
  - The reference executor, faer, argmin and diffsol run them; LibTorch and Candle run `windows` too, as the
    `unfold` method of torch tensors; the others refuse them (`E013`), also `mean` and `var` with weights.
- **Hypothesis tests.** A test gives a vector: its statistic, its p-value p, then what else the table says, in that order. Names on the
  left of `≔` take its elements from the first on, as many as are wanted: `t p ≔ t_test(x, y)`, `F p ν₁ ν₂ ≔ anova(a, b, c)`; one name
  alone is the vector: `r ≔ t_test(x, y)` and `r[2]`. Of `anova2` and `tukey_interval` they take the parts along the first axis; `tukey` gives one array. The samples `x ∈ ℝ^N`, `y ∈ ℝ^M` stand before `;`:

  | Written | Record (operands, parameters) | Result | Hypothesis that p speaks of |
  |---|---|---|---|
  | `t_test(x; mean = m)` | `TtTTest` (`TotSingle` x; `TTestMean` 0, `TestLevel` 0.95) | t, p, ν, a, b | the mean of x is m; [a, b] is the confidence interval of the mean |
  | `t_test(x, y; equal_var = 1, paired = 0, mean = m)` | `TtTTest` (`TotRight` y; `TestEqualVar` 1, `TTestPaired` 0) | t, p, ν, a, b | the difference of the means, x less y, is m; Welch with `equal_var = 0`; the differences xᵢ − yᵢ with `paired = 1` |
  | `anova(x₁, x₂, …; equal_var = 1)` | `TtAnova` (one `TotSingle` per sample; `TestEqualVar` 1) | F, p, ν₁, ν₂ | the means are equal; Welch with `equal_var = 0` |
  | `levene(x₁, x₂, …)` | `TtLevene` | F, p, ν₁, ν₂ | the variances are equal, by the distances from the median (Brown–Forsythe) |
  | `kruskal(x₁, x₂, …)` | `TtKruskalWallis` | H, p, ν | the samples have one distribution, by the ranks |
  | `mann_whitney(x, y)` | `TtMannWhitney` (`TestCorrection` 1) | U, p | P(X > Y) = P(X < Y); U counts the pairs with xᵢ > yⱼ, half for the equal ones |
  | `wilcoxon(x)`, `wilcoxon(x, y)` | `TtWilcoxon` (`TestCorrection` 1) | W, p | x, or the differences xᵢ − yᵢ, are symmetric about 0; W is the sum of the ranks of those above 0; the zeros are left out |
  | `ks_test(x, y)` | `TtKolmogorovSmirnov` | D, p | the samples have one distribution; D is the largest distance of their cumulative frequencies |
  | `chi2_test(O; correction = 1)` | `TtChiSquareTest` (`TotSingle` O; `TestCorrection` 1) | χ², p, ν | rows and columns of the table of counts O are independent; Yates' correction, of 2 × 2 tables only |
  | `chi2_test(o; expected = e)` | `TtChiSquareTest` (`TotExpected` e) | χ², p, ν | the counts of the vector o come from the expected ones e; all equal without `expected` |
  | `fisher_exact(O)` | `TtFisherExact` | the odds ratio O₁₁ O₂₂ / (O₁₂ O₂₁), p | rows and columns of a 2 × 2 table are independent |
  | `shapiro(x)`, `jarque_bera(x)`, `normal_test(x)` | `TtShapiroWilk`, `TtJarqueBera`, `TtNormalTest` | W, JB or K², p | x is drawn from a normal distribution; `normal_test` is D'Agostino and Pearson's |
  | `corr_test(x, y; method = "pearson")` | `TtCorrelationTest` (`TotEnumValue` of `CorrelationMethod`) | r, p | the correlation is 0; `"spearman"` of the ranks, `"kendall"` τ_b |
  | `tukey(x₁, x₂, …)` | `TtTukey` | the K × K matrix of p | the means of the samples i and j are equal, all the pairs together (Tukey–Kramer) |
  | `tukey_interval(x₁, x₂, …; level = 0.95)` | `TtTukeyInterval` (`TukeyLevel` 0.95) | 2 × K × K: the lower and the upper ends of the interval of the mean of i less that of j, all the pairs together | — |
  | `anova2(y, g, h; interaction = 1, type = 2)` | `TtTwoWayAnova` (`TotSingle` y, `TotGroups` g, `TotSecondGroups` h; `AnovaInteraction` 1, `AnovaSumType` 2) | a row for A, for B, for A × B and for the residual, each F, p, ν, ν_res, SS | the factor, or the interaction, moves no mean |
  | `p_adjust(p; method = "holm")` | `TtPValueAdjust` (`TotEnumValue` of `PValueMethod`) | the p of many tests, corrected: as many | — |

  - **Two factors.** `anova2` reads y with the level of factor A of each value in g and that of factor B in h, whole numbers from 1 to
    the number of levels, every pair of levels with a value. It fits the means by least squares, with the levels coded to add up to
    0, and an effect's SS is what the model loses without it: with `type = 1` A, then B, then A × B, each after those before it
    (R's `aov`); with `type = 2` A and B each after the other, A × B after both (R's `car::Anova`, the default); with `type = 3`
    each after all the others (`car::Anova(type = "III")`). In a design where every pair has as many values the three are one. F is
    the mean square of the effect over that of the residual, p its upper tail with ν and ν_res degrees of freedom. The row of the
    residual holds ν_res and its SS, its F, p and ν_res not a number. `interaction = 0` fits A and B alone, without the row of A × B:
    so with one value for each pair. Names take the rows: `A B AB R ≔ anova2(y, g, h)`.
  - **The intervals of Tukey** are those of `tukey`, Tukey–Kramer, of the level `level`: the difference of the means
    ± q s √((1/nᵢ + 1/nⱼ)/2), q the quantile of the studentized range of K means with N − K degrees of freedom, s² the mean square
    within the samples; on the diagonal ± q s √(1/nᵢ), as scipy's `tukey_hsd(…).confidence_interval(level)`. Names take the two
    ends: `L U ≔ tukey_interval(x₁, x₂, x₃)`.
  - **Samples in one column.** `anova`, `levene`, `kruskal`, `tukey` and `tukey_interval` take several samples, or one vector with the group of each value:
    `anova(y; groups = g)` (`TotGroups`), as a table of the database holds them. The groups are the whole numbers from 1 to K, each with its
    values; another number is `E014`.
  - `alternative` is `"two-sided"` when left out, `"less"` or `"greater"` (`TaTwoSided`, `TaLess`, `TaGreater` of `TestAlternative`), in `t_test`,
    `mann_whitney`, `wilcoxon`, `ks_test` and `fisher_exact`: x is less, or greater, than y or than m; in `ks_test` the
    cumulative frequency of x is. The interval of a one-sided `t_test` has an infinite end.
  - `level` is the confidence of the interval of `t_test`, between 0 and 1.
  - `method` of `p_adjust` is `"holm"` (the default), `"bonferroni"`, `"hochberg"`, `"hommel"`, `"fdr_bh"` or `"fdr_by"` (`PamHolm`, `PamBonferroni`,
    `PamHochberg`, `PamHommel`, `PamFdrBh`, `PamFdrBy`).
  - **Exact or not.** Without equal values, p of `mann_whitney` is counted over all the orders when N M ≤ 10 000, that of `wilcoxon` when at most 300
    differences are not 0; else it is that of the normal distribution, with `correction` of half a rank. p of `ks_test` is exact when N M ≤ 10⁸, equal values
    included. scipy goes over to the normal distribution sooner, and its `ks_2samp` does not see the equal values. p of `"kendall"` is that of the normal distribution always.
  - The defaults are those of scipy: `equal_var = 1`, where R has Welch; but `correction = 1` in `wilcoxon`, as R.
  - A sample too small, a count that is not a whole number from 0, a value that is not finite, samples `paired` of two lengths, expected counts with
    another sum are `E014`; shapes that do not fit `M007`, more names than results `M024`. Where all values are equal a statistic can be 0/0: it is not a number, and so is p.
  - Nothing here has a derivative: an unknown among the operands is `E013`.
  - The reference executor and faer run them (feature `hypothesis`, the crate anofox-statistics); the others refuse them (`E013`).
- **Probability** (M4). Functions of one operand, `TotSingle`, with a distribution:

  | Written | Record (operands, parameters) | Result |
  |---|---|---|
  | `pdf(x; distribution = D, log = 0)` | `TtProbabilityDensity` (`DensityLog` 0) | the density at x, of a discrete distribution the probability of x; its logarithm with `log = 1` |
  | `cdf(x; distribution = D, upper = 0)` | `TtCumulativeProbability` (`CumulativeUpper` 0) | P(X ≤ x); with `upper = 1` P(X > x), computed by itself: 1 − P(X ≤ x) has no digits left in the upper tail |
  | `icdf(p; distribution = D, upper = 0)` | `TtInverseProbability` (`InverseUpper` 0) | the x with P(X ≤ x) = p, of a discrete distribution the least with P(X ≤ x) ≥ p; with `upper = 1` the x with P(X > x) = p (discrete: the least with P(X > x) ≤ p) |
  | `random(s; distribution = D, shape = (n, …), stream = k)` | `TtRandom` (`TotStream`; `RandomShape`, one per axis) | an array of draws from the seed s; without `shape` one for each element of the parameters of D: one number for numbers |

  - **Distributions.** D is a name with its parameters in order, each an expression: the name is the
    `TotEnumValue` of `DistributionKind`, the parameters are operands `TotDistributionParameter`. A parameter is
    one number, or an array that is broadcast with `x` (in `random`, to the `shape`).

    | D | `DistributionKind` | Parameters |
    |---|---|---|
    | `normal(μ, σ)`, `lognormal(μ, σ)` | `DkNormal`, `DkLognormal` | mean and standard deviation σ > 0, of X or of ln X |
    | `uniform(a, b)` | `DkUniform` | a < b |
    | `exponential(λ)` | `DkExponential` | rate λ > 0 |
    | `gamma(k, θ)`, `weibull(k, θ)` | `DkGamma`, `DkWeibull` | shape k > 0, scale θ > 0 |
    | `beta(a, b)` | `DkBeta` | a, b > 0 |
    | `chi_squared(ν)`, `student(ν)`, `fisher(ν₁, ν₂)` | `DkChiSquared`, `DkStudent`, `DkFisher` | degrees of freedom > 0 |
    | `binomial(n, p)` | `DkBinomial` | n whole from 0, p from 0 to 1 |
    | `poisson(λ)` | `DkPoisson` | mean λ > 0 |
    | `uniform_integer(a, b)` | `DkUniformInteger` | the whole numbers from a to b, both included |

  - A parameter outside its range, or a probability outside 0 to 1, is `E014`, never a value; a solver that steps there
    stops too, so write an unknown rate or scale as `e^{x}`. At p = 0 and p = 1 `icdf`
    gives the ends of the distribution, also infinite. Where x is not a number, so is the result.
  - **Random numbers** are the same at every run with the same seed, on every machine: the generator is ChaCha with 20
    rounds (the crate `rand_chacha` 0.9), its key the seed in 8 bytes with zeros after, its stream `stream`; the draws
    are those of the crate `rand_distr` 0.5 in the row-major order of the array, and for `uniform` and
    `uniform_integer` the 53 high bits of each number. The seed and the stream are whole numbers from 0 to 2⁵³; the
    stream is 0 when left out. The run writes generator, versions, seeds and streams in its messages.
  - **Training and held-out rows.** `g ≔ random(s; distribution = binomial(1, q))` with `q ∈ ℝ^N` is 1 for a row that trains
    and 0 for one kept out, for any N, the same at every run. Given as `weights`, it leaves the others out.
  - **Streams.** Each `random` has a generator of its own, so its numbers do not depend on the other operations, nor
    on the order they run in. Two `random` of a run with one seed and one stream would be the same numbers: that is
    `E014`. Give each its `stream`, also the iterations of a block: `random(s; distribution = normal(0, 1),
    shape = (3, 3), stream = ℓ)`.
  - **Gumbel softmax.** `gumbel_softmax(x; seed = s, temperature = τ, dim = k, hard = 0, stream = j)`, record
    `TtGumbelSoftmax` (`TotSingle` x, `TotSeed` s, `TotStream` j; `GumbelTemperature` 1, `SoftmaxDim` −1, `GumbelHard` 0),
    is softmax((x + g) / τ) along the axis k, the last when left out, with gᵢ = −ln Eᵢ and Eᵢ the draws of
    `random(s; distribution = exponential(1), shape = shape of x, stream = j)`, as torch. With `hard = 1` the value is
    1 at the largest element of each slice along k, the first on a tie, and 0 elsewhere, while the derivative stays
    the one of the soft value (torch's "straight through"): the argmax of it is a draw from softmax(x). τ ≤ 0, or a
    `hard` other than 0 and 1, is `M007`; a missing seed is `M024`. A derivative goes through x; the draws stay the
    same. The reference executor, argmin, diffsol, LibTorch and Candle run it; the others refuse it (`E013`).
  - **Resampling** is an index: with `j ≔ random(s; distribution = uniform_integer(1, 8), shape = 8000)` and
    `d ≔ index_select(x; dim = 1, index = j)`, `let S ∈ ℝ^{1000×8}` and `S ≔ reshape(d)`, the
    rows of S are 1000 bootstrap samples of the 8 elements of x. The tests of Student, Fisher and χ², the analysis of variance, an interval of confidence and a bootstrap are models of
    these functions: `test/fixtures/statistics/tests.math`.
  - A derivative (argmin, diffsol) goes through x and the parameters of `normal`, `lognormal`, `uniform`, `exponential`
    and `weibull`; in every `pdf` through x and the parameters that are not a shape, a number of trials or degrees of
    freedom; and through the parameters of a `random` of those five, whose draws stay the same. Any other is `E014`:
    that of p in `icdf` of a `normal` or a `lognormal`, and those of the incomplete gamma and beta functions.
  - **Precision.** `cdf` has a relative error below 1e-9 in both tails for parameters up to 50 000, and it grows with
    them; `icdf` solves the `cdf` of the tail it is in to the last digit.
  - The reference executor, faer, argmin and diffsol run them; LibTorch and Candle run `random` too, with the draws of the
    reference executor and its derivative through the parameters. The others refuse them (`E013`). They need the feature
    `probability` of the crate, on by default.
- **Complex numbers** (M5). `ℂ` is the domain, for one number and for an array (`let z ∈ ℂ`, `let H ∈ ℂ^{N×N}`); `ⅈ` is the
  imaginary unit (ASCII `im`, unless the definition declares that name), written as a factor: `3 − 2 ⅈ`, `[1 ⅈ; −ⅈ (2 + 3ⅈ)]`,
  `e^{−ⅈ ω t}`. A space separates the elements of
  a matrix row, so there `3ⅈ` is one element and `3 ⅈ` two; a sum stands in parentheses.

  | Written | Record | Result |
  |---|---|---|
  | `real(z)`, `imag(z)` | `TtTensorReal`, `TtTensorImag` | the two parts, real |
  | `arg(z)` | `TtTensorArg` | the angle in (−π, π], real; 0 for z = 0 |
  | `|z|` | `TtTensorAbs` | √(a² + b²), real, without overflow on the way |
  | `conj(z)` | `TtTensorConj` | a − b ⅈ |
  | `Aᴴ`, `adjoint(A)` | `TtMatrixAdjoint` | the conjugate transpose; of a real matrix the transpose |

  - **Records.** A value of ℂ is a `Tensor` of `DtComplex128`, of rank 0 for one number, whatever its shape; its
    `TensorElement`s have `realValue` and `imaginaryValue`, an `imaginaryValue` left out is 0. A `Tensor` of `DtComplex64` in
    the seed is computed in double precision. A `Vector` or a `Matrix` of the seed is complex when one of its
    components has an `imaginaryValue` that is not 0.
  - **Operations.** A value is complex when an operand is, but for the functions with a real result above, `‖z‖` = √(Σ |zᵢ|²),
    `=`, `≠`, `isnan` and `isinf`. Complex operands are taken by: `+`, `−`, `·`, `⊙`, `/`, powers, `√`, `e^`, `log`, `sin`, `cos`,
    `tan`, `sinh`, `cosh`, `tanh`; the products of matrices and vectors, `⊗`, `xW + b`; `ᵀ`, `permute`, `reshape`, `squeeze`,
    `unsqueeze`, `expand`, `repeat`, `flip`, `pad`, `cat`, `(a, b, …)`, `x[k]`, slices, `index_select`, `gather`; `sum`, `Σ`,
    `mean`, `prod`, `cumsum`, `where`; `det`, `tr`, and on `MmsmFaer` the dense system `A \ B` (square or least squares),
    `A⁻¹`, `A†`, `expm(A)`, `eigvals`, `eigvecs`, the decompositions (8.4, Of a complex matrix) and `rank` and `cond`,
    whose results are real. Any other is `M035` at the translation and `E013` at the run: an order
    (`<`, `max`, `sort`), an objective, a derivative, a system over a set of pairs.
  - `xᵀ y` and `x · y` do not conjugate; the Hermitian product is `xᴴ y`, with x conjugated.
  - A function at a point, `f(2)`, whose rule is complex is not taken yet (`M035`).
  - `√` and `log` have their cut on the negative real axis, where the angle is π: `√(−1 + 0 ⅈ) = ⅈ`. Of a real operand
    they stay real: `√(−1)` is not a number. `z^n` of a whole n is a product, any other power e^{p log z}. Division by 0 is
    not a number in both parts.
  - **Values from outside.** In `inputs` and in the results a complex value is `{"real": …, "imaginary": …}`, two numbers or two
    lists of one shape; in a file a `.npy` of `<c16`, or of `<c8` for `DtComplex64`. A complex value for a symbol of ℝ
    is `E021`, also when its imaginary part is 0; a real value for a symbol of ℂ is taken, also from a file (`<f8` in a
    `DtComplex128`). A chart, the samples of a function and a `Parameter` take no complex value.
  - The reference executor and faer run them. An engine of real numbers refuses a model with a complex value, before it
    computes (`E013`): no imaginary part is ever left out.
- **Signals** (M5). Transforms of samples taken at equal steps, along the axis `dim`, the last when left out:

  | Written | Record (operands, parameters) | Result |
  |---|---|---|
  | `fft(x; dim = k, norm = "backward")` | `TtFourier` (`TotEnumValue` of `FourierNorm`; `FourierDim` −1) | Xₖ = Σₜ xₜ e^{−2πⅈ k t / N}, k from 0 to N − 1, complex |
  | `ifft(X; …)` | `TtInverseFourier` | xₜ = (1/N) Σₖ Xₖ e^{2πⅈ k t / N}, complex |
  | `rfft(x; …)` | `TtRealFourier` | of a real x the first ⌊N/2⌋ + 1 elements of `fft(x)`: the others are their conjugates |
  | `irfft(X; length = N, …)` | `TtInverseRealFourier` (`FourierLength`) | the real signal of N elements whose `rfft` is X |
  | `frequencies(t; length = n)` | `TtFrequencies` (`FrequenciesLength`) | the frequencies k / (n Δ) of the elements of an `rfft`, for a signal sampled at the abscissas t, Δ apart; n is their number when left out |
  | `taper(x; window = "w", periodic = 1, dim = k)` | `TtTaper` (`TotEnumValue` of `WindowKind`; `TaperPeriodic` 1, `FourierDim` −1) | x times a window along an axis; of an array of ones it is the window itself |
  | `psd(x; at = t, length = n, overlap = m, window = "w", detrend = 0)` | `TtPowerSpectrum` (`TotAbscissas` or `TotStep`, `TotEnumValue` of `WindowKind`; `SpectrumLength`, `SpectrumOverlap` 0, `SpectrumDetrend` 0) | the one-sided density of power of a real vector, ⌊n/2⌋ + 1 elements (Welch) |
  | `convolve(x, y; mode = "full")` | `TtConvolution` (`TotSingle`, `TotRight`, `TotEnumValue` of `ConvolutionMode`) | cₙ = Σₖ xₖ yₙ₋ₖ of two vectors |
  | `autocorr(x; lags = K)` | `TtAutocorrelation` (`AutocorrelationLags`) | rₖ = Σₜ (xₜ − x̄)(xₜ₊ₖ − x̄) / Σₜ (xₜ − x̄)², k from 0 to K, of a vector |

  - **Length.** X of an `rfft` has m elements both for N = 2m − 2 and for N = 2m − 1, so `irfft` always wants the original
    `length` (`M024`), and an X of another size than ⌊N/2⌋ + 1 is an error (`M007`, `E014`). X₀, and X_{N/2} of an even N, are
    real numbers in the transform of a real signal: an imaginary part there above 1e-9 of the largest |Xₖ| is `E014`,
    not left out.
  - **Normalization.** `norm` is where the factor stands, with the names of numpy: `"backward"` 1/N in the inverse,
    `"forward"` 1/N in the transform, `"ortho"` 1/√N in both (`FnBackward`, `FnForward`, `FnOrtho`). An inverse undoes the transform
    written with the same `norm`.
  - **Steps.** A transform has no abscissas: it takes its elements as equally apart. Where the abscissas are there,
    they are checked: `frequencies(t)`, and `at = t` in `fft`, `rfft`, `psd` and `autocorr` (`TotAbscissas`), stop (`E026`)
    when an abscissa is more than a millionth of a step, beside its rounding, from its place. Nothing resamples by itself: the samples at
    equal steps are `interp(t, x, p)` at the points p that the model says. `psd` wants `at = t`, or
    `step = Δ` (`TotStep`), one of the two (`M024`): a density is per unit of frequency.
  - **Windows.** wₜ = a₀ − a₁ cos(2πt/M) + a₂ cos(4πt/M): `"boxcar"` 1; `"hann"` 0.5, 0.5; `"hamming"` 0.54, 0.46; `"blackman"` 0.42,
    0.5, 0.08 (`WkBoxcar`, `WkHann`, `WkHamming`, `WkBlackman`). M is N, as a spectrum wants, or N − 1 with `periodic = 0`, as a filter
    wants.
  - **Density.** `psd` cuts x in segments of n elements (`length`, all of x when left out), each `overlap` elements into the one before;
    what does not fill a segment is left out. The result is the mean over the segments of Δ |Xₖ|² / Σ wₜ², twice that
    for each k but 0 and, when n is even, n/2: these have no conjugate. Its sum over the frequencies times 1/(n Δ) is the
    mean square of the signal (Parseval; with a window, of the windowed one over the mean of w²). `window` is `"hann"` when left
    out; `detrend = 1` takes from each segment its mean.
  - **Spectrogram.** The transform in short windows is a composition: `rfft(taper(windows(x; length = n, step = s)))`, a row
    for each window and a column for each frequency.
  - `convolve` gives the N + M − 1 elements of `"full"`, the max(N, M) central ones of `"same"`, or with `"valid"` the
    |N − M| + 1 where the shorter lies in the longer (`CmFull`, `CmSame`, `CmValid`). It is the sum as written, N M products; a long one is
    `irfft(rfft(a) ⊙ rfft(b); length = L)` with a and b filled with zeros to L ≥ N + M − 1 elements (`pad`).
  - The autocorrelation of a constant is not a number. It is the sum over N − k products, not divided by
    their number: |rₖ| ≤ 1.
  - The reference executor and faer run them; a derivative (argmin, diffsol) goes through `convolve` and `autocorr`, and the others are
    `E013` there. They need the feature `signal` of the crate (RustFFT), on by default.
- **Filters** of a signal sampled at equal steps, `rate` samples in a unit of time (hertz where the time is in seconds):

  | Written | Record (operands, parameters) | Result |
  |---|---|---|
  | `s ≔ butter(n, f; rate = r, kind = "lowpass")` | `TtButterworth` (`TotSingle` n, `TotFrequency` f, `TotRate` r, `TotEnumValue` of `FilterKind`) | the filter of Butterworth of order n: a matrix, a row b₀ b₁ b₂ 1 a₁ a₂ for each section of order 2 |
  | `s ≔ cheby1(n, f; rate = r, ripple = d, kind = "lowpass")` | `TtChebyshev1` (as `butter`, and `FilterRipple`) | the filter of Chebyshev of the first kind, with waves of d decibel in what it lets through |
  | `h ≔ firwin(n, f; rate = r, kind = "lowpass", window = "hamming")` | `TtFirDesign` (as `butter`, `TotEnumValue` of `WindowKind` too) | the n coefficients of the filter hₖ of a finite sum, by a window |
  | `y ≔ filter(s, x)` | `TtFilterOnce` (`TotSingle` s, `TotRight` x) | the filtered signal, each sample from those up to it: the shape of x |
  | `y ≔ filtfilt(s, x)` | `TtFilterBothWays` (as `filter`) | the filter there and back: no delay, twice the attenuation |
  | `H ≔ freqz(s, f; rate = r)` | `TtFilterResponse` (`TotSingle` s, `TotRight` f, `TotRate` r) | the response H(f) ∈ ℂ at each frequency: \|H\| the gain, `arg(H)` the phase |

  - `kind` is `"lowpass"`, `"highpass"` with one frequency, `"bandpass"`, `"bandstop"` with the two ends of the band, `butter(4, 5, 15; rate = 100, kind = "bandpass")`
    (`FkLowpass`, `FkHighpass`, `FkBandpass`, `FkBandstop`). Without it one frequency is a lowpass and two are a bandpass; the record always says which.
    A band of order n has n sections, a lowpass or a highpass ⌈n/2⌉.
  - The frequency of `butter` is where the gain is 1/√2, that of `cheby1` where its waves end, that of `firwin` where the ideal response ends. Each is between 0 and r/2.
  - `s` of `filter`, `filtfilt` and `freqz` is what a design gives: sections (S × 6, as scipy's `sos`), or a vector of coefficients. They are arrays as any other: written, stored, given to a run.
  - x is filtered along its last axis: a matrix holds a signal in each row. Before its first sample it was 0.
  - `filtfilt` goes on beyond each end with the signal turned about it, 3 samples for each coefficient, as scipy: a signal that is not longer is `E014`.
  - A finite sum with an even number of coefficients gives 0 at r/2: a highpass or a bandstop of `firwin` takes an odd one.
  - An order that is not from 1 to 24, a frequency outside its interval, a band that is empty are `E014`; a missing `rate` or `ripple`, another number of
    frequencies `M024`. A derivative (argmin, diffsol) goes through the signal of `filter` and `filtfilt`, not through the filter (`E013`).
  - The reference executor and faer run them (feature `signal`, the crate numeris).
- **Shape** (phase 3, 2-bis d). Functions that move, repeat or add elements without computing new values;
  every position and axis is 1-based, as every index of the text (D12), and is held 0-based in the records, as torch:

  | Written | Record (parameters) | Result |
  |---|---|---|
  | `cat(a, b, …; dim = k)` | `TtTensorConcat` (`CatDim` 1), the operands `TotSingle` in order | the operands one after the other along axis k (the first when left out); they have one rank and the same lengths on the other axes |
  | `a b … ≔ split(x; sizes = (n₁, n₂, …), dim = k)` | one `TtTensorSplit` per result, with its `TensorSlice` | the consecutive pieces of n₁, n₂, … elements along axis k (the first when left out), one per name on the left |
  | `squeeze(x)`, `squeeze(x; dim = k)` | `TtTensorSqueeze` (`SqueezeDim`) | `x` without its axes of length 1 (only axis k with `dim`, unchanged when its length is not 1) |
  | `unsqueeze(x; dim = k)` | `TtTensorUnsqueeze` (`UnsqueezeDim`, required) | `x` with a new axis of length 1 at position k, from 1 to the rank + 1 (−1 after the last) |
  | `expand(x; shape = (n₁, …))` | `TtTensorExpand` (`ExpandSize`, one per axis) | `x` repeated along its axes of length 1, and along new leading axes, to the shape given; −1 keeps the length of `x` |
  | `repeat(x; repeats = (r₁, …))` | `TtTensorRepeat` (`RepeatCount`, one per axis) | `x` tiled rᵢ times along each axis; more counts than axes add leading axes |
  | `flip(x; dims = (k₁, …))` | `TtTensorFlip` (`FlipDim`, one per axis) | `x` with the order of the elements reversed along each axis kᵢ |
  | `pad(x; pad = (l, r, …), value = c)` | `TtTensorPad` (`PadWidth`, `PadValue` 0) | `x` with l elements c before and r after along the last axis, the next pair for the axis before it, and so on (torch's order); a negative width removes elements |
  | `reflection_pad(x; pad = (…))` | `TtTensorReflectionPad` (`PadWidth`) | the same, the new elements the mirror of those inside, the edge not repeated; each width less than the length of its axis |
  | `replication_pad(x; pad = (…))` | `TtTensorReplicationPad` (`PadWidth`) | the same, the new elements copies of the edge |
  | `circular_pad(x; pad = (…))` | `TtTensorCircularPad` (`PadWidth`) | the same, the new elements those of the other end; each width at most the length of its axis |
  | `stack(a, b, …; dim = k)` | `TtTensorStack` (`StackDim` 1), the operands `TotSingle` in order | the operands, of one shape, side by side along a new axis at position k, from 1 to the rank + 1 (−1 after the last) |
  | `roll(x; shifts = (s₁, …), dims = (k₁, …))` | `TtTensorRoll` (`RollShift` and `RollDim`, one per axis) | the elements moved sᵢ places along the axis kᵢ, those that leave one end coming in at the other; a negative shift moves them back; without `dims`, x read row by row is moved and takes its shape again |
  | `one_hot(y; classes = C)` | `TtTensorOneHot` (`OneHotClasses`, required) | the shape of y followed by an axis of C: 1 at the class of each element, 0 elsewhere. The classes are those of a target of `cross_entropy` (Losses, below): from 1 to C, and in 𝔹 0 the first and 1 the second. Another value is `E019` |
  | `full(c; shape = (n₁, …))`, `zeros(n₁, …)`, `ones(n₁, …)` | `TtTensorFull` (`FullShape`, one per axis), c `TotSingle` | an array of the shape given, each element c, a number; `zeros` and `ones` are `full(0; …)` and `full(1; …)` |
  | `arange(a, b; step = h)` | `TtTensorArange` (`ArangeStart`, `ArangeEnd`, `ArangeStep` 1) | the vector a, a + h, a + 2h, … of the ⌈(b − a)/h⌉ numbers before b, b left out (as torch and numpy) |
  | `X₁ X₂ … ≔ meshgrid(x₁, x₂, …; indexing = "ij")` | one `TtTensorMeshgrid` per result (`MeshgridOutput`, `TotEnumValue` of `MeshgridIndexing`), the vectors `TotSingle` in order | the grids of n₁ × n₂ × … elements: the k-th holds xₖ along axis k, the same along the others; with `indexing = "xy"` the first two axes are swapped, as numpy's default |
  | `to_dtype(x; dtype = "F16")` | `TtTensorToDtype` (`TotEnumValue` of `TensorDtype`) | each element rounded to a value of the type: `F64`, `F32`, `F16`, `BF16` to the nearest, ties to even (`F16` and `BF16` from the value already rounded to `F32`, as torch); `I64`, `I32`, `U32`, `U8` toward zero. The result stays an array of real numbers, holding those values |

  - `sizes`, `shape`, `repeats`, `dims`, `shifts` and `pad` take a tuple of whole numbers known in the definition (a
    single number is a tuple of one); each element is a `TotParameter` of its `ParameterDef`, in order. An axis,
    a count or a width that does not fit (an axis the operand does not have, sizes whose sum is not the length of
    the axis, a length of `expand` that is neither the one of `x` nor −1 where it is not 1, fewer `repeats` than
    axes, more pairs of `pad` than axes) is `M007`.
  - `split` has as many names on the left as sizes (`M007` otherwise), and appears only on the right of a `≔`
    with several names; each result is the slice `x[:, …, a:b]` of its piece (§8.4).
  - The derivative (argmin, diffsol) moves with the elements: each result element is an element of `x`, or `c`
    (derivative 0). `one_hot` is constant (derivative 0).
  - `roll` has as many shifts as axes in `dims`, or one shift without `dims` (`M007` otherwise); the operands of `stack`
    have one shape (`M004`).
  - The lengths of `full`, `zeros` and `ones` are whole numbers from 1, known in the definition (`M007` otherwise).
    a, b and h of `arange` are numbers known in the definition, h not 0 and at least one number before b (`M007`
    otherwise); the k-th element is a + (k − 1) h, as torch computes it.
  - `meshgrid` takes vectors (`M004` otherwise), as many as the names on its left (`M007` otherwise), and appears only on
    the right of a `≔` with several names. `"ij"` is the default, as torch's: Xₖ at (i, j, …) is the element of xₖ at
    the k-th of those positions, as the index of a matrix reads.
  - A value of `to_dtype` to an integer type that is not a number or is outside the type (`U8` holds 0 to 255) is
    `E014`. The derivative goes through a floating type as through the identity, as torch's; through an integer type it
    is 0, as that of `trunc`.
  - The derivative of `full` goes through c; `arange` is constant; `meshgrid` moves the elements of its vectors.
  - The reference executor, argmin, diffsol, LibTorch and Candle run them; the others refuse them (`E013`). A tuple
    `(a, b, …)` stays the `TtTensorConcat` of scalars and vectors, without `CatDim` (§8.4).
- **Indexing** (phase 3, 2-bis d). Functions that read or write `x` at positions held in a tensor of indices.
  A position is 1-based, as every index of the text (D12): the tensors of indices hold 1 to the length of the
  axis (an index that is not a whole number in it is an error at the run, `E014`), and an engine passes them less
  one to torch. `argmax` and `argmin` give such positions (2-bis c), so `gather(x; dim = 2, index = argmax(y; dim = 2, keepdim = 1))`
  needs no correction. The operand `x` is the first, `TotSingle`; the others are given by role after `;`:

  | Written | Record (operands, parameters) | Result |
  |---|---|---|
  | `gather(x; dim = k, index = I)` | `TtTensorGather` (`TotIndex`; `GatherDim`) | of the shape of `I`: the element of `x` whose position on axis k is the one in `I`, the others its own |
  | `index_select(x; dim = k, index = v)` | `TtTensorIndexSelect` (`TotIndex`; `IndexDim`) | `x` with the slices of axis k at the positions of the vector `v`, in their order (repeats allowed) |
  | `scatter(x; dim = k, index = I, src = S)` | `TtTensorScatter` (`TotIndex`, `TotSource`; `ScatterDim`) | `x` with the elements of `S` written at the positions of `I` on axis k (`I` and `S` of one shape); with `value = c` instead of `src`, `c` written there (`ScatterValue`) |
  | `scatter_add(x; dim = k, index = I, src = S)` | `TtTensorScatterAdd` (as `scatter`) | the same, the elements of `S` added; a position given twice adds both |
  | `scatter_reduce(x; dim = k, index = I, src = S, reduce = "r", include_self = 1)` | `TtTensorScatterReduce` (as `scatter`, `TotEnumValue` of `ScatterReduceKind`; `ScatterIncludeSelf` 1) | the elements of `S` at a position, with the one of `x` when `include_self = 1`, reduced by `"r"`: `"sum"`, `"prod"`, `"mean"`, `"amax"` or `"amin"`, a string as in torch |
  | `index_add(x; dim = k, index = v, src = S)` | `TtTensorIndexAdd` (`TotIndex`, `TotSource`; `IndexDim`) | `x` with the slice j of `S` added to the slice `vⱼ` of axis k |
  | `index_copy(x; dim = k, index = v, src = S)` | `TtTensorIndexCopy` (as `index_add`) | the same, written instead of added |
  | `index_fill(x; dim = k, index = v, value = c)` | `TtTensorIndexFill` (`TotIndex`; `IndexDim`, `IndexFillValue`) | `x` with `c` in the slices of axis k at the positions of `v` |
  | `index_put(x; indices = (I₁, …, Iₙ), values = V, accumulate = 0)` | `TtTensorIndexPut` (`TotIndex` per axis in order, `TotSource`; `IndexPutAccumulate` 0) | `x` with `V` written (added with `accumulate = 1`) at the positions (I₁, …, Iₙ) of its first n axes, the index tensors broadcast together and `V` to them |
  | `select_scatter(x; src = S, dim = k, index = p)` | `TtTensorSelectScatter` (`TotSource`; `SelectDim`, `SelectIndex`) | `x` with `S` as its slice p of axis k (`S` the shape of `x` without axis k) |
  | `slice_scatter(x; src = S, dim = k, start = a, end = b, step = s)` | `TtTensorSliceScatter` (`TotSource`; `SliceDim`, `SliceStart` 1, `SliceEnd`, `SliceStep` 1) | `x` with `S` as its elements a, a + s, … up to b (included, as `x[a:b]`) of axis k; b is the last when left out |
  | `diagonal_scatter(x; src = s, offset = o, dim1 = i, dim2 = j)` | `TtTensorDiagonalScatter` (`TotSource`; `DiagonalOffset` 0, `DiagonalDim1` 1, `DiagonalDim2` 2) | `x` with `s` as its diagonal o (above the main one for o > 0) of the axes i and j |
  | `nonzero(x)` | `TtTensorNonzero` | the positions of the elements of `x` that are not 0 (true for a boolean), one row each in row-major order: n × rank, n known at the run |

  - `src` and `values` are the same role, `TotSource` (`values` as torch names it in `index_put`); `index` and
    `indices` are `TotIndex`. A missing role or parameter that the function needs, a role of another function,
    `src` and `value` together, or an axis it does not have is `M007` (an axis) or `M024` (a role).
  - The positions of `select_scatter` and `slice_scatter` (`index`, `start`, `end`) are whole numbers from 1 to the
    length of the axis, as written, and held 0-based with `end` excluded (`index = p` → p − 1, `start = a` → a − 1,
    `end = b` → b); 0 or a negative one is `M007`. `dim1` and `dim2` are axes as `dim`.
  - `nonzero` gives whole numbers; a tensor of indices is not differentiated (its derivative is 0). The values move
    with their derivative; `scatter_reduce` with `amax` or `amin` has the derivative of the element it picks at the
    point, with `mean` the one of the mean.
  - The reference executor, argmin, diffsol, LibTorch and Candle run them; the others refuse them (`E013`).
- **Convolution and pooling** (phase 3, 2-bis e). Functions of `x` with k spatial axes after a channel axis,
  and before it, optionally, a batch axis: `x ∈ ℝ^{N×C×L₁×…×L_k}` or `ℝ^{C×L₁×…×L_k}`, k = 1, 2, 3 as the name
  says (`conv2d`: k = 2), as in torch. The operand `x` is the first, `TotSingle`; the others are given by role
  after `;`, the settings by name:

  | Written | Record (operands, parameters) | Result |
  |---|---|---|
  | `conv1d(x; W, b, stride = s, padding = p, dilation = d, groups = g)`, `conv2d`, `conv3d` | `TtConv1d`, `TtConv2d`, `TtConv3d` (`TotKernel` W, `TotBias` b optional; `ConvStride` 1, `ConvPadding` 0, `ConvDilation` 1, `ConvGroups` 1) | the cross-correlation of `x` with the kernels `W ∈ ℝ^{C_out×C/g×K₁×…×K_k}`, plus `bᵢ` on output channel i: `N × C_out × O₁ × … × O_k` |
  | `conv_transpose1d(x; W, b, stride = s, padding = p, output_padding = q, dilation = d, groups = g)`, `conv_transpose2d`, `conv_transpose3d` | `TtConvTranspose1d`, `TtConvTranspose2d`, `TtConvTranspose3d` (`TotKernel` W, `TotBias` b optional; `ConvStride` 1, `ConvPadding` 0, `ConvOutputPadding` 0, `ConvDilation` 1, `ConvGroups` 1) | the transpose of the convolution with the same settings, whose derivative it is: each element of `x` adds W times itself to the output, sⱼ apart along axis j, with the kernels `W ∈ ℝ^{C×C_out/g×K₁×…×K_k}`, plus `bᵢ` on output channel i: `N × C_out × O₁ × … × O_k` |
  | `max_pool1d(x; kernel_size = K, stride = s, padding = p, dilation = d, ceil_mode = 0)`, `max_pool2d`, `max_pool3d` | `TtMaxPool1d`, `TtMaxPool2d`, `TtMaxPool3d` (`PoolKernelSize`, `PoolStride` = K, `PoolPadding` 0, `PoolDilation` 1, `PoolCeilMode` 0) | the largest element of each window, channel by channel |
  | `avg_pool1d(x; kernel_size = K, stride = s, padding = p, ceil_mode = 0, count_include_pad = 1, divisor_override = n)`, `avg_pool2d`, `avg_pool3d` | `TtAvgPool1d`, `TtAvgPool2d`, `TtAvgPool3d` (`PoolKernelSize`, `PoolStride` = K, `PoolPadding` 0, `PoolCeilMode` 0, `PoolCountIncludePad` 1, `PoolDivisor`) | the mean of each window |
  | `adaptive_avg_pool1d(x; output_size = O)`, `adaptive_avg_pool2d`, `adaptive_avg_pool3d` | `TtAdaptiveAvgPool1d`, `TtAdaptiveAvgPool2d`, `TtAdaptiveAvgPool3d` (`AdaptiveOutputSize`) | the mean of window i of axis j, the elements ⌊i Lⱼ/Oⱼ⌋ to ⌈(i+1) Lⱼ/Oⱼ⌉ − 1 (0-based): `N × C × O₁ × … × O_k` |
  | `adaptive_max_pool1d(x; output_size = O)`, `adaptive_max_pool2d`, `adaptive_max_pool3d` | `TtAdaptiveMaxPool1d`, `TtAdaptiveMaxPool2d`, `TtAdaptiveMaxPool3d` (`AdaptiveOutputSize`) | the same windows, their largest element |

  - `stride`, `padding`, `output_padding`, `dilation`, `kernel_size` and `output_size` take one whole number for every spatial axis
    or a tuple of k, one per axis in order (`kernel_size = (3, 2)`), one `TotParameter` per element; known in the
    definition. Along spatial axis j, of length Lⱼ, an output length is
    Oⱼ = ⌊(Lⱼ + 2pⱼ − dⱼ (Kⱼ − 1) − 1) / sⱼ⌋ + 1, with ⌈ ⌉ in place of ⌊ ⌋ when `ceil_mode = 1` (and then one less if
    the last window would start in the right padding), as torch. The padding of a convolution is zeros; of a max
    pool, −∞; of an average pool, zeros counted in the mean when `count_include_pad = 1` (a window that the
    `ceil_mode` takes past the padding counts only up to it), and `divisor_override = n` divides by n instead.
    The stride of a pool is its kernel size when left out.
  - A kernel `W` whose input channels times `groups` are not C, a `groups` that does not divide C_out, a bias not
    of length C_out, an `x` of another rank, a tuple of another length than k, a padding of a pool larger than
    half its kernel, or a window larger than the padded axis is `M007`; a missing `kernel_size`, `output_size` or
    kernel is `M024`. The kernel and the bias are given by homonymy (`W`, `b`) or by torch's names, `weight = K` and
    `bias = c` (the role `weight` is `TotKernel`, the one its kinds `TotKernelMatrix`, … share). The lengths not known when translating are checked at the run (`E014`).
  - A transposed convolution has the output length Oⱼ = (Lⱼ − 1) sⱼ − 2pⱼ + dⱼ (Kⱼ − 1) + qⱼ + 1, as torch: the
    `output_padding` q adds q elements at the end, and is less than the stride or the dilation of its axis; its kernel
    has C kernels, one per input channel, and C_out / g output channels each. A q that is not less than s or d, an
    Oⱼ below 1, a kernel whose first axis is not C or whose C is not divided by `groups` is `M007`, as for a
    convolution.
  - The values move with their derivative; a max pool has the derivative of the element it picks at the point,
    as `max`.
  - The reference executor, argmin, diffsol, LibTorch and Candle run them; the others refuse them (`E013`).
- **Recurrent layers** (2-bis e). Functions of a sequence `x ∈ ℝ^{L×I}`, L steps of I features, or of a batch of
  sequences `x ∈ ℝ^{N×L×I}`, as torch with `batch_first`. The operand `x` is the first, `TotSingle`; the weights are
  given by role after `;`, by homonymy (`W`, `U`, `b`, `b_U`, `h₀`, `c₀`) or by name (`weight`, `recurrent`, `bias`,
  `recurrent_bias`, `hidden`, `cell`):

  | Written | Record (operands, parameters) | Result |
  |---|---|---|
  | `lstm(x; W, U, b, b_U, h₀, c₀, output = "hidden")` | `TtLstm` (`TotKernel` W, `TotRecurrentKernel` U, `TotBias` b, `TotRecurrentBias` b_U, `TotInitialHidden` h₀, `TotInitialCell` c₀, the last four optional; `TotEnumValue` of `RecurrentOutput`) | with `W ∈ ℝ^{4H×I}`, `U ∈ ℝ^{4H×H}`, `b, b_U ∈ ℝ^{4H}`, at step t the four blocks of H rows i, f, g, o of W xₜ + b + U hₜ₋₁ + b_U, in this order, give cₜ = σ(f) ⊙ cₜ₋₁ + σ(i) ⊙ tanh(g) and hₜ = σ(o) ⊙ tanh(cₜ); the hₜ of every step, `L × H` (`N × L × H`), or with `output = "cell"` the cₜ |
  | `gru(x; W, U, b, b_U, h₀, output = "hidden")` | `TtGru` (the same roles but `TotInitialCell`) | with `W ∈ ℝ^{3H×I}`, `U ∈ ℝ^{3H×H}`, `b, b_U ∈ ℝ^{3H}`, the blocks r, z, n: r = σ(W_r xₜ + b_r + U_r hₜ₋₁ + b_Ur), z the same with its block, n = tanh(W_n xₜ + b_n + r ⊙ (U_n hₜ₋₁ + b_Un)), and hₜ = (1 − z) ⊙ n + z ⊙ hₜ₋₁; the hₜ of every step |

  - The blocks are in torch's order, which Candle shares; σ is the logistic function. The states before the first
    step, h₀ and c₀, are zeros when left out, vectors of H elements, or `N × H` for a batch. b and b_U are added in
    the same place except in the n block of `gru`, where b_U is inside the product with r: there they differ.
  - H is the number of columns of U. A W whose rows are not 4H (3H for `gru`) or whose columns are not I, a U that is
    not 4H × H (3H × H), a bias or a state of another length, an `x` of rank other than 2 or 3, or `output = "cell"`
    in `gru` is `M007`; a missing W or U is `M024`.
  - The values move with their derivative, through x, the weights and the states before the first step.
  - The reference executor, argmin, diffsol, LibTorch and Candle run them; the others refuse them (`E013`).
  - **Gated delta rule.** `gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A,
    gate = z, weight = w, state = S₀, eps = ε, scale = s, gate_activation = "silu", output = "hidden")`, record
    `TtGatedDeltaNet` (`TotSingle` q, `TotKeyTensor` k, `TotValueTensor` v, `TotDeltaBeta` b, `TotDeltaAlpha` a,
    `TotDeltaTimeBias` d, `TotDecayRate` A, `TotGate` z, `TotKernel` w, `TotInitialState` S₀ optional;
    `GatedDeltaEps` 1e-6, `GatedDeltaScale`; `TotEnumValue` of `GatedDeltaGate` and of `RecurrentOutput`), is the
    linear attention of Gated DeltaNet (Qwen3-Next) over T tokens. With `q, k ∈ ℝ^{T×H_k×D}`,
    `v, z ∈ ℝ^{T×H_v×D}`, `b, a ∈ ℝ^{T×H_v}`, `d, A ∈ ℝ^{H_v}`, `w ∈ ℝ^D` and `S₀ ∈ ℝ^{H_v×D×D}` (zeros when left
    out), value head h reads key head h mod H_k and keeps a state S ∈ ℝ^{D×D}, which for each token in order
    becomes, with q̂ = q / √(Σ q² + ε) and k̂ the same of k, β = σ(b) and the decay γ = exp(softplus(a + d) · A),
    S ← γ S, then S ← S + k̂ (β (v − Sᵀ k̂))ᵀ; the token's output is o = s · Sᵀ q̂, then
    o / √(mean(o²) + ε) ⊙ w ⊙ g(z), with g the SiLU (`gate_activation = "silu"`, the default) or σ (`"sigmoid"`).
    The result is the outputs, `T × H_v × D`, or with `output = "state"` the state after the last token,
    `H_v × D × D`. s is 1/√D when left out.
  - An H_v that is not a multiple of H_k, an operand of another shape, ε or s not greater than 0, or
    `output = "cell"` is `M007`; a missing role but the state is `M024`. The values move with their derivative
    through every operand. The reference executor, argmin, diffsol, LibTorch and Candle run it; Candle uses its fused
    kernel in a run without derivative in 32 bits, and the operations above otherwise.
- **Fused kernels** (2-bis e). The fork of Candle has kernels that compute a composition in one pass, in 32 bits and
  without a derivative. The language writes the composition, never the kernel: nothing in a `.math` names one, and a
  model gives the same values with any engine. Candle runs the kernel in place of the composition in a run in F32
  that does not train, when no operand carries a derivative and the shapes are the kernel's:

  | Written | Kernel | Taken when |
  |---|---|---|
  | `SiLU(g) ⊙ u`, either side | `silu_mul` | g and u of one shape |
  | `softmax(topk(x; k = n))` | `topk_softmax` | x a matrix, along its rows, the largest, n ≤ 32 |
  | `mean(X ⊙ σ(G); dim = 2)` | `hc_mix` | X and G of rank 3 and one shape |
  | `Attention(Q; K, V)`, with or without `scale` | `flash_attn` | no `mask`; Q, K, V of rank 2 to 4 with the same leading axes, V as wide as Q |

  A product, softmax, mean or attention computed in a symbol of its own is recognized as well (`h ≔ SiLU(g)`, then
  `u ⊙ h`). The values differ from the operations by the rounding of 32 bits; the messages of the run name each kernel
  used (`fused kernels: candle_nn::fused::silu_mul at …`). In any other run the operations run as written. The other
  kernels of the fork, and why each is not used, are in [ProviderCoverage.md](ProviderCoverage.md).
- **Normalization, interpolation and sampling** (phase 3, 2-bis e). Functions of `x ∈ ℝ^{N×C×…}`, a batch axis,
  a channel axis and the spatial ones, as in torch. The operand `x` is the first, `TotSingle`; the others are given by
  role after `;` (`γ`, `β` by homonymy as for `LN`, or `weight =`, `bias =`), the settings by name, and a choice
  among names as a string (`mode = "bilinear"`), held as an enumeration operand (`TotEnumValue`):

  | Written | Record (operands, parameters) | Result |
  |---|---|---|
  | `BatchNorm(x; γ, β, mean = μ, var = v, eps = ε)`, also `batch_norm` | `TtBatchNorm` (`TotKernel` γ, `TotBias` β, `TotRunningMean` μ, `TotRunningVar` v, all optional; `BatchNormEps` 1e-5) | (x − μ_c) / √(v_c + ε) · γ_c + β_c on channel c; without `mean` and `var` the mean and the variance (divided by the count) of channel c over the batch and the spatial axes |
  | `GroupNorm(x; γ, β, groups = G, eps = ε)`, also `group_norm` | `TtGroupNorm` (`TotKernel` γ, `TotBias` β optional; `GroupNormGroups`, `GroupNormEps` 1e-5) | each sample's channels in G groups of C/G, each normalized by its own mean and variance over its channels and the spatial axes, then γ_c, β_c |
  | `InstanceNorm(x; γ, β, eps = ε)`, also `instance_norm` | `TtInstanceNorm` (`TotKernel` γ, `TotBias` β optional; `InstanceNormEps` 1e-5) | each channel of each sample normalized over its spatial axes, then γ_c, β_c |
  | `interpolate(x; size = (O₁, …), scale_factor = (s₁, …), mode = "m", align_corners = 0)` | `TtUpsample` (`TotEnumValue` of `UpsampleMode`; `UpsampleSize` or `UpsampleScale`, `UpsampleAlignCorners` 0) | `x` resampled on its k = rank − 2 spatial axes to the lengths O, or ⌊L · s⌋: `"nearest"` (the default), `"nearest-exact"`, `"linear"` (k = 1), `"bilinear"` or `"bicubic"` (k = 2), `"trilinear"` (k = 3), as torch's `interpolate` |
  | `grid_sample(x; grid = G, mode = "m", padding_mode = "p", align_corners = 0)` | `TtGridSample` (`TotGrid`, `TotEnumValue` of `GridSampleMode` and of `GridPaddingMode`; `GridAlignCorners` 0) | for `x ∈ ℝ^{N×C×H×W}` and `G ∈ ℝ^{N×H_o×W_o×2}`, the value of `x` at each point (u, v) of `G`, −1 to 1 from the first column (row) to the last: `N × C × H_o × W_o`; `mode` `"bilinear"` (the default), `"nearest"` or `"bicubic"`, `padding_mode` `"zeros"` (the default), `"border"` or `"reflection"` |

  - γ and β have one value per channel. `mean` and `var` are given both or neither. `groups` divides C. A scale
    factor may be a fraction; `size` and `scale_factor` take one value for every spatial axis or one per axis, and
    exactly one of the two is given. With a scale factor the source coordinate is o / s (torch's
    `recompute_scale_factor` left out), with `align_corners = 1` it maps the first and last elements onto each
    other. A string that is not one of the names is `M006`; a shape, a missing `groups`, a mode for another number
    of axes, `size` and `scale_factor` together or neither, a grid not `N × H_o × W_o × 2` is `M007` or `M024`, as
    for convolution.
  - The values move with their derivative, also through the mean and the variance; the weights of an
    interpolation and the grid are data (their derivative is not followed).
  - The reference executor, argmin, diffsol, LibTorch and Candle run them; the others refuse them (`E013`).
- **Patches, bags and distances** (phase 3, 2-bis e). The operand `x` is the first, `TotSingle`, as in torch:

  | Written | Record (operands, parameters) | Result |
  |---|---|---|
  | `unfold(x; kernel_size = K, dilation = d, padding = p, stride = s)` | `TtUnfold` (`FoldKernelSize`, `FoldDilation` 1, `FoldPadding` 0, `FoldStride` 1) | for `x ∈ ℝ^{N×C×H×W}` (or without N) the patches of K₁ × K₂ elements, one column each: `N × (C K₁ K₂) × L`, L the number of windows as for a convolution, row c K₁K₂ + i K₂ + j the element (i, j) of channel c (torch's `im2col`) |
  | `fold(x; output_size = (H, W), kernel_size = K, dilation = d, padding = p, stride = s)` | `TtFold` (as `unfold`, `FoldOutputSize`) | the inverse arrangement, the elements of overlapping patches added: `N × C × H × W` from `x ∈ ℝ^{N×(C K₁ K₂)×L}` (torch's `col2im`) |
  | `embedding_bag(I; W, mode = "m", per_sample_weights = w)` | `TtEmbeddingBag` (`TotKernel` W, `TotPerSampleWeights` w optional, `TotEnumValue` of `EmbeddingBagMode`) | for the ids `I ∈ ℝ^{B×n}`, rows of `W`, one bag of n per row: the sum, the mean (the default) or the largest element of the n rows of `W`, `B × D`; with `w` (only with `"sum"`) each row times its weight |
  | `cdist(x, y; p = 2)` | `TtCdist` (`TotSingle` x, `TotRight` y; `DistanceP` 2) | the p-norm distance of each row of `x ∈ ℝ^{…×P×M}` to each row of `y ∈ ℝ^{…×R×M}`: `… × P × R` |
  | `pdist(x; p = 2)` | `TtPdist` (`DistanceP` 2) | the distances between the rows of `x ∈ ℝ^{N×M}`, row i to row j for i < j in that order: N(N − 1)/2 values |

  - `kernel_size`, `dilation`, `padding`, `stride` and `output_size` take one whole number for both spatial axes or
    two; a window that does not fit, an `output_size` whose windows are not the L columns of `x`, or channels
    that are not a multiple of K₁ K₂ is `M007`.
  - The ids of `embedding_bag` are rows of `W` from 0, as the ids of `W[ids]` (they are data, a tokenizer's);
    an id outside the rows is an error at the run (`E019`). `per_sample_weights` has the shape of `I`.
  - `cdist` takes its two operands in order before `;`; the batch axes of `x` and `y` are the same and so is M.
    `p` is a number ≥ 0; p = 0 counts the coordinates that differ.
  - The values move with their derivative; the ids are data.
  - The reference executor, argmin, diffsol, LibTorch and Candle run them; the others refuse them (`E013`).
- **Trees, forests, boosting and clusters**, learnt from the rows of a matrix `X ∈ ℝ^{N×P}`, one observation each:

  | Written | Record (operands, parameters) | Result |
  |---|---|---|
  | `T ≔ tree(X, y; criterion = "c", depth = d, min_samples_leaf = a, min_samples_split = b)` | `TtDecisionTree` (`TotSingle` X, `TotRight` y; `TotEnumValue` of `TreeCriterion`; `TreeDepth`, `TreeMinSamplesLeaf` 1, `TreeMinSamplesSplit` 2) | the tree that tells `y ∈ ℝ^N` from the columns of X: a table, one row per node |
  | `F ≔ forest(X, y; trees = n, max_features = m, seed = s, …)` | `TtRandomForest` (as `tree`, and `ForestTrees` 100, `ForestMaxFeatures`, `ForestSeed` 0) | n trees, each on N rows drawn with repetition and with m columns tried at each node: their tables one after the other |
  | `G ≔ boost(X, y; loss = "l", trees = n, learning_rate = η, depth = d, …)` | `TtGradientBoosting` (`TotSingle` X, `TotRight` y; `TotEnumValue` of `BoostLoss`; `BoostTrees` 100, `BoostLearningRate` 0.1, `BoostDepth` 3, `TreeMinSamplesLeaf` 1, `TreeMinSamplesSplit` 2) | n trees one after the other, each on what those before it left: their sum |
  | `ŷ ≔ predict(T, Z)` | `TtTreePredict` (`TotSingle` T, `TotRight` Z) | for each row of `Z ∈ ℝ^{M×P}` its value, or its class: M |
  | `p ≔ predict_proba(T, Z)` | `TtTreeProbability` (as `predict`) | for each row of Z the probability of each class: M × K |
  | `w ≔ importance(T, X)` | `TtTreeImportance` (`TotSingle` T, `TotRight` X) | the share of each column of X in what the divisions of T take from the impurity: P |
  | `μ ≔ kmeans(X; k = K, start = S, runs = r, seed = s)` | `TtKMeans` (`TotSingle` X, `TotStart` S; `KMeansClusters`, `KMeansRuns` 10, `KMeansSeed` 0) | the K centres with the least sum of squared distances from the rows to the nearest: K × P |

  - **The table of a tree** is an array as any other: it can be an output, be stored, and be given to another model (11.8). It
    has as many rows as nodes, known at the run, and the columns: 1 the number of the tree; 2 the column of X that the node
    reads, 0 for a leaf; 3 its threshold, and for a leaf of classes the lowest class less 1 (0 for classes from 1, −1
    for classes from 0); 4 the row of the table to go to when the element is ≤ the threshold; 5 the
    row when it is greater; 6 the value of a leaf, its class as written or its mean, and for a division what it takes from the
    impurity of the node times its rows (N·i − N_≤·i_≤ − N_>·i_>, i the squares about the mean over N, the Gini index or
    the entropy); for classes, from 7 on, the part of each class in a leaf, 0 elsewhere. Trees, columns, rows and classes
    count from 1. The first row of a tree is its root.
  - **The table of a boosting** has the columns 1 to 6 and a seventh, the class whose score the tree adds, 0 for numbers.
    Its first rows are tree 0, the start, each a leaf alone: for numbers one, the mean of `y`; for K classes one for each
    class in order, `log p_k − mean_j log p_j`, p_k the part of the rows of class k, and for two classes 0 for the first
    and `log(p₂/(1 − p₂))` for the second, whose score alone the trees then move. A table whose first row is of tree 0 is
    a sum: `predict` gives for numbers the start plus the leaves where the row ends, one per tree; for classes it adds
    each leaf to the score of its class, `predict_proba` gives the softmax of the scores and `predict` the class of the
    largest, the first on a tie.
  - **Boosting** grows each tree, as for numbers (squared error), on what the trees before it left, all of whose leaves
    are then multiplied by `learning_rate`: for `loss = "squared_error"` (`BlSquaredError`) `y` less the sum so far, the
    leaf being the mean of its rows; for `"log_loss"` (`BlLogLoss`) with classes 1 to K, the indicator of the class less
    its probability, one tree for each class at each step (one alone for two classes), the leaf being one step of Newton,
    `(K − 1)/K · Σ r / Σ p (1 − p)` over its rows (without the factor for two classes; 0 where the sum below is 0). These are
    scikit-learn's `GradientBoostingRegressor` and `GradientBoostingClassifier` with every row and every column at each
    step, and the parts p_k kept within ε of 0 and 1 as there. Without `loss`, a `y` declared in ℤ or 𝔹 holds classes
    (`"log_loss"`), any other numbers; every class from 1 to K (from 0 to K − 1, as for a tree) needs a row, and two
    classes at least, else `E014`. The leaves of a boosting of classes from 0 have the threshold −1, as a tree's.
  - **The importance** of a column is the share of the column in what the divisions of a tree take from the impurity
    (column 6), all the divisions of a tree together being 1: for a forest the mean over its trees of their shares,
    as scikit-learn's `feature_importances_`; for a boosting the share of all its divisions together, as scikit-learn
    too. A tree of one leaf has no share; with no division at all every share is 0. X gives the number of columns, as
    for `predict`: a division on a column that X does not have is `E014`.
  - A tree knows the columns of X by their place alone: Z has the same ones in the same order. A column that Z does not have is
    `E014`; others, or another order, are not seen.
  - **Classes or numbers.** `criterion` is `"gini"` (`TcGini`) or `"entropy"` (`TcEntropy`) for classes, `"squared_error"`
    (`TcSquaredError`) for numbers. Without it, a `y` declared in ℤ or 𝔹 holds classes (`"gini"`), any other numbers; the
    record always says which. Classes are the whole numbers 1 to K, K the largest in `y` and at most N; or, when a row
    has the class 0 (a `y` in 𝔹: false and true), the whole numbers 0 to K − 1. Another value is `E014`. Inside, the
    classes from 0 are one more, so that they count from 1 as for any other; the table says so (below), and `predict`
    gives each class as it was written: 0 or 1 for 𝔹. The columns of `predict_proba` are the classes in order, the
    first being 0 for classes from 0.
  - `depth` is the number of questions from the root to the farthest leaf; without it a node is divided until its rows
    are alike. Without `max_features` a forest tries ⌊√P⌋ columns for classes and all for numbers, as scikit-learn.
  - A forest gives the mean of its trees; for classes the one with the largest mean probability, the first on a tie.
  - **k-means** starts r times from rows of X drawn by k-means++, and keeps the best; with `start`, K centres K × P, it starts once
    from them. A centre is the mean of the rows nearest to it. The minimum is a local one and the order of the centres has no
    meaning. The cluster of each row is `argmin(cdist(X, μ); dim = 2)`.
  - The results are the same at every run with the same seed. A tie between two divisions with the same gain is resolved
    by the seed (0 for `tree`), where another program may take the other one.
  - Shapes that do not fit are `M007` when translating and `E014` at the run, as is a number that is not finite. Nothing here has a
    derivative: an unknown among the operands is `E013`.
  - The reference executor and faer run them (smartcore for the trees of trees, forests and boosting, linfa for k-means);
    the others refuse them (`E013`).
- **Samples** (calculus on a function known at points, docs/SampledFunctions.md). The abscissas `x ∈ ℝ^N` and the values
  `y ∈ ℝ^N`, or `ℝ^{N×…}` with a value of any shape per sample, are arrays as any other: literals, data of the model
  or the result of another operation. The operands stand in this order before `;`:

  | Written | Record (operands, parameters) | Result |
  |---|---|---|
  | `interp(x, y, p; mode = "m", order = n)` | `TtSampledValue` (`TotSingle` x, `TotRight` y, `TotGrid` p; `TotEnumValue` of `ApproxFuncInterpolation`; `SampledValueOrder` 0) | the curve through the samples, or its derivative of order n, at each point of `p`: the shape of `p`, then that of a value |
  | `integrate(x, y, a, b; mode = "m")` | `TtSampledIntegral` (`TotSingle` x, `TotRight` y, `TotLowerLimit` a, `TotUpperLimit` b, `TotEnumValue`) | ∫ of the curve from a to b; `integrate(x, y)` from the first sample to the last: the shape of a value |
  | `differentiate(x, y; order = n, window = w, degree = d)` | `TtSampledDerivative` (`TotSingle` x, `TotRight` y; `SampledDerivativeOrder` 1, `SampledDerivativeWindow`, `SampledDerivativeDegree`) | the derivative of order n at each sample: the shape of `y` |
  | `smooth(x, y; window = w, degree = d)` | `TtSampledSmooth` (`TotSingle` x, `TotRight` y; `SampledSmoothWindow` 5, `SampledSmoothDegree` 2) | the values with their noise reduced: the shape of `y` |

  - `mode` is `"linear"` (the default, `AfiLinearPath`), `"cubic_spline"` (`AfiInterpCubicSplinesPath`, not-a-knot) or
    `"catmull_rom"` (`AfiCatmullRomSpline`). With straight lines the integral is the trapezoidal rule.
  - `differentiate` and `smooth` fit a polynomial of degree d on w samples around each. Without `window`,
    `differentiate` takes the smallest odd number of samples from n + 2 on, or all if fewer. Without `degree` it takes
    w − 1 on that window and n + 1 on another. These are the formulas of the services, and the same code; the
    settings of `MoquiConf.xml` are for the services and do not change a model.
  - At a sample where the curve has a corner, its derivative is the one on the right, and at the last sample the one on
    the left.
  - The mean over the abscissa is `integrate(x, y) / (b − a)`. A noisy derivative is smoothed by composition,
    `smooth(x, differentiate(x, y))`.
  - Shapes that do not fit are `M007` when translating and `E014` at the run. Abscissas that do not increase, a number
    that is not finite, a point outside the samples (nothing is extrapolated), a window or a degree the samples do not
    allow are `E026`.
  - The results move with the derivative of `y`, of `p`, of `a` and of `b`. The abscissas are data: an unknown among
    them is `E013`.
  - Nothing here finds a rule: a derivative of a function known by its rule is `df/dx` (8.11), and its integral 8.12.
  - The reference executor, faer, argmin and diffsol run them; the others refuse them (`E013`).
- `s ≔ reshape(e)` is `TtTensorReshape` with `e` as `TotSingle` and `s`'s record as its result (`resultTensorId`,
  `resultMatrixId`, `resultVectorId`): the shape is the result's. `permute(e; axes = (a₁, …, aₙ))` is
  `TtTensorPermute` with `e` as `TotSingle` and one `TotParameter` of `PermuteAxis` per axis, in order, 0-based
  (`aᵢ − 1`, D12): axis `i` of the result is axis `aᵢ` of `e`. A parameter takes a tuple there and in the shape functions (2-bis d). `x[…]` on a
  tensor, or with a `:` alone, is `TtTensorSplit` with `x` as `TotSingle` and a `TensorSlice` whose
  `sliceDefinitionJson` lists each axis that is cut, 0-based with the end excluded (`x[:, :, 1:16]` →
  `[{"axis":2,"start":0,"end":16}]`).
- Relations keep their own enum: `=` `TtEquality`, `≤` `TtLessEqual`, `≥` `TtGreaterEqual`, `<` `TtLessThan`,
  `>` `TtGreaterThan`, `≠` `TtNotEqual`; a chain `a ≤ x ≤ b` is `TtAnd` of the two relations. `A ⪰ B` (A − B
  positive semidefinite, the Loewner order) is `TtPsdGreaterEqual` with A as `TotLeft` and B as `TotRight`; `A ⪯ B`
  is the same record with the operands swapped (B as `TotLeft`). Both operands are square matrices of one order
  (`M004` otherwise); a `⪰` or `⪯` takes no chain (`M002`).
- Index notation is vectorized (T3.4): `a_{ij}` is the tensor `a` with its axes named by the sets of `i` and
  `j`. `Σ_{j∈J} u_j v_j` over two rank-1 operands is `TtVectorDot`; `Σ_{j∈J} a_{ij} x_j` with `j` the last axis
  of `a` is `TtMatrixProduct`; a product of operands with the same indices is element-wise `TtTensorMul`; any
  other `Σ_{j∈J} e` is `TtTensorSum` of `e` with `ReductionDim` = the position of `J` among the axes of `e`
  (nested sums from the inside out). `∀ i ∈ I` on a constraint keeps the relation element-wise and adds no record.
- The operands of an element-wise operation or of a relation in index notation are aligned by the **names of their
  indices**, not by their positions: `b_i x_{ij}` multiplies the row `i` of `x` by `b_i`. The axes of the result are
  those of the operand that has all the indices, else the left one's followed by the right one's that are new. An
  operand whose axes are already the last ones of the result, in their order, is written as it is; another one goes
  through `TtTensorPermute` (its axes in the order of the result) and one `TtTensorUnsqueeze` per missing axis after
  its first one, and in a relation before it as well, so that both sides have the same rank. A `Σ_{j∈J}` whose
  expression has no axis `j` the translator can follow is `M017`: it would otherwise sum another axis.
- `x(t) ≔ e` is the transformation of `e`, the rule of the function, with the function's name as `symbol` and, after its
  operands, one `TotFormalVariable` per variable, in the order written: the signature, also of a variable the rule does
  not read (`c(t, s) ≔ 7`). These operands are not read by the operation. No `ApproximatedFunction` is written: that
  entity is for a numerical approximation that was computed or measured (samples, an interpolation, a trajectory), and
  its `modeledTransformationId` is then the rule it approximates. The argument `t` is a declared scalar. The value
  of a function at a point and its derivatives are in 8.11. In an equation, `ẋ` and `∂u/∂t` of an unknown are
  `TtTimeDerivative`; `∇·`,
  `∇²`, `∇` are `TtDivergence`, `TtLaplacian`, `TtGradient`.
- Structured results: `svd_k(A)` is `TtSvdTruncated` with a `MatrixDecomposition` (`leftMatrixId`,
  `diagMatrixId`, `rightMatrixId`, `rankApproximation`; result matrices `MpSvdU`, `MpSvdSigma`, `MpSvdV`), and
  `U Σ Vᵀ ≔ svd(A)` without a rank is `TtSvd` with k = min(m, n); the third name may be `Vᴴ`, as for a complex A (8.4, Of
  a complex matrix), and is then read as one name in the formulas after it, as `Vᵀ` is;
  `tucker(𝒯)` is `TtTensorDecomp` with a `TensorDecomposition` (`TdmTucker`, `coreTensorId`, `sourceTensorId`)
  and one `TensorDecompositionFactor` per mode; `diag`, `triu`, `band_{−l,u}`, `A[r₁:r₂, c₁:c₂]` are
  `TtDiagExtract`/`DiagonalExtraction`, `TtMatrixUpperTriang`/`TriangularExtraction` (`TetUpper`),
  `TtMatrixBandExtract`/`BandExtraction` (`lowerBand` = l, `upperBand` = u), `TtBlockMatrixExtr`/
  `BlockMatrixExtraction` (0-based, ends inclusive). `T_{a→b} ≔ A` is `TtLinearMap`, or `TtHomogeneousMap` for the
  homogeneous form (`TpCoordTransform`), with a `CoordinateSystemTransformation` (8.3). A call of a function declared `implemented by` is `TtOpaqueFunction` with
  `mathModelDefContentId` = its content and `name` = the function; its arguments are `TotSingle` in their order.
- **Matrix decompositions** (phase 3, 2-ter c) are written the same way, the results on the left in the order below,
  each a new matrix with its `MatrixPurpose`, linked to the transformation by its `MatrixDecomposition`; for an
  m × n operand k = min(m, n). `lu`, `chol`, `ldl` and `eigh` take a square matrix (`M004` otherwise):

  | Statement | Type | `leftMatrixId` | `diagMatrixId` | `rightMatrixId` | So that |
  | --- | --- | --- | --- | --- | --- |
  | `L U ≔ lu(A)` | `TtLuDecomp` | L, n × n (`MpLuL`) | — | U, n × n upper triangular (`MpLuU`) | A = L U, L = Pᵀ L₀ holds the row exchanges of partial pivoting (L₀ unit lower triangular) |
  | `Q R ≔ qr(A)` | `TtQrDecomp` | Q, m × k, orthonormal columns (`MpQrQ`) | — | R, k × n upper triangular (`MpQrR`) | A = Q R |
  | `L ≔ chol(A)` | `TtCholeskyDecomp` | L, n × n lower triangular (`MpCholL`) | — | — | A = L Lᵀ, A symmetric positive definite |
  | `L D ≔ ldl(A)` | `TtLDLDecomp` | L, n × n unit lower triangular (`MpLdlL`) | D, n × n diagonal (`MpLdlD`) | — | A = L D Lᵀ, A symmetric, without pivoting |
  | `Q R P ≔ qrp(A)` | `TtQrPivotDecomp` | Q, m × k, orthonormal columns (`MpQrQ`) | R, k × n upper triangular, \|rᵢᵢ\| not increasing (`MpQrR`) | P, n × n permutation (`MpQrP`) | A = Q R P: the columns of A in the order that takes the longest one left each time |
  | `L D ≔ ldlp(A)` | `TtLDLPivotDecomp` | L, n × n, L = Pᵀ L₀ with L₀ unit lower triangular (`MpLdlL`) | D, n × n symmetric, with blocks of 1 × 1 and 2 × 2 on its diagonal (`MpLdlD`) | — | A = L D Lᵀ, A symmetric, also indefinite or singular (Bunch–Kaufman) |
  | `Λ V ≔ eigh(A)` | `TtEigh` | V, n × n, orthonormal eigenvectors in its columns (`MpEigVectors`) | Λ, n × n diagonal, eigenvalues in nondecreasing order (`MpEigValues`) | — | A = V Λ Vᵀ, A symmetric |

  `diagMatrixId` is the factor in the middle: that of `qrp` is triangular. The signs of Q's columns and of the
  eigenvectors are those of faer (as with LAPACK, a column may be the negative of another library's). Only the engine
  `MmsmFaer` computes decompositions (and `MmsmDirect`, the method that runs on it); another engine refuses them (`E013`).
  A matrix that the decomposition cannot take is `E023` at the run: `chol` of a matrix that is not positive definite, `ldl`
  with a zero pivot, `eigh`, `chol`, `ldl` or `ldlp` of a matrix that is not symmetric (|aᵢⱼ − aⱼᵢ| above
  1e-12 · ‖A‖_max), a value that is not finite.
- **Of a complex matrix** (M5). Every decomposition above takes a complex A, with the conjugate transpose in place of the
  transpose: `ᵀ` of the table is `ᴴ` and an orthonormal Q, U, V is unitary (Qᴴ Q = I). A of `chol`, `ldl`, `ldlp` and
  `eigh` is then Hermitian, |aᵢⱼ − āⱼᵢ| up to 1e-12 · ‖A‖_max, its diagonal real within the same bound (`E023`
  otherwise). The factors are complex but for these, which are real: Σ of `svd`, Λ of `eigh`, D of `ldl` and P of
  `qrp`; the matrix on the right of `svd` is Vᴴ, so that A = U Σ Vᴴ. L of `chol` has a real diagonal above 0, so it is
  that of numpy; the phases of the columns of Q, U, V and of the eigenvectors are those of faer (another library's
  column may be the same times a number of modulus 1), and the rows of R and Vᴴ follow them. `rank(A)` and `cond(A)`
  of a complex A are those of its singular values, real numbers; `A†` = V Σ⁺ Uᴴ is complex, with the same tolerance;
  `eigvals(A)` and `eigvecs(A)` of a complex A follow the rules of a real one (8.4, Rank, condition, eigenvalues), so
  `cond(eigvecs(A))` is taken.
- **Linear systems and inverses** (2-ter c): `A \ B` is `TtTensorSolve` with `TotLeft` = A and `TotRight` = B: the X
  of A X = B, B a vector or a matrix with as many rows as A (`M004` otherwise). A square is solved by partial-pivoting
  LU; A with more rows than columns gives the least-squares X (Householder QR); fewer rows than columns is `M004`.
  `det(A)` and `|A|` are `TtMatrixDeterminant`, `tr(A)` `TtMatrixTrace` and `I` beside `A` `TtMatrixIdentity` (its operand `A`) of a square matrix (`E014` otherwise), `u × v`
  `TtVectorCross` of two vectors of 3 elements, `n!` `TtFactorial`, element by element, of whole numbers from 0 to 170.
  `u vᵀ` of two vectors, the second written as a row (`vᵀ`, `vᵀ A`), is the matrix of the products, `TtTensorOuter`; `uᵀ v` is a number.
  `A⁻¹` is `TtMatrixInverse` (square, LU) and `A†` is `TtMatrixPseudoInverse` (thin SVD: the singular values up to
  max(m, n) · ε · σ_max count as 0, as numpy's `pinv`; A† is n × m). Only `MmsmFaer` runs `\`, `⁻¹` and `†` (`E013` elsewhere); at
  the run, a square A with a zero pivot is singular and a least-squares A whose columns are dependent (an rᵢᵢ of R
  up to max(m, n) · ε · max |rⱼⱼ| in size, as numpy's `matrix_rank`) has no unique X: both `E023`, as is a value
  that is not finite in the operand or the result. A or B complex makes the system complex, with the same rules: partial
  pivoting by the modulus, Householder QR for least squares, the X that minimizes ‖A X − B‖₂ (numpy's `solve` and `lstsq`).
  Its condition is estimated as that of a real one, with the complex form of the estimate (Higham 1988, as LAPACK's
  `zlacon`: the signs of the real numbers become the phases yᵢ/|yᵢ|, and Aᵀ becomes Aᴴ).
- **Singular and ill-conditioned systems** (M7). A system that has no unique solution is an error (`E023`): its
  factors have a pivot that is 0. When the rounding leaves a tiny number in its place, the system is solved as the
  ill-conditioned ones are, whose solution the rounding can change much, and the messages of the run say so: they name the
  transformation and the condition of A, κ₁ = ‖A‖₁ ‖A⁻¹‖₁, when it is above 1e10. The relative error of the solution can be
  about κ₁ · 1e-16, so above 1e16 no digit is certain. The condition is an estimate (Hager and Higham), seldom below a third of
  the true one and never above it but for rounding. It is there for `\` with a square A, dense or sparse, and for `A⁻¹`.
- **Rank, condition, eigenvalues** (M7), functions of a matrix of real or complex numbers, on `MmsmFaer`:

  | Written | Type | Result |
  | --- | --- | --- |
  | `rank(A)`, `rank(A; tol = t)` | `TtMatrixRank` (`RankTolerance`) | the number of singular values above t; without it max(m, n) · ε · σ_max, as numpy's `matrix_rank`; of a real or a complex A |
  | `cond(A)` | `TtMatrixCondition` | σ_max / σ_min, the condition in the norm 2, computed and not estimated; infinite when σ_min is 0 |
  | `eigvals(A)` | `TtEigenvalues` | λ ∈ ℂ^n, the eigenvalues of a square A that need not be symmetric, by their real part and then by the imaginary one |
  | `eigvecs(A)` | `TtEigenvectors` | V ∈ ℂ^{n×n}: its column j is an eigenvector of λⱼ, of norm 2 equal to 1, whose element of largest modulus is real and above 0 |
  | `expm(A)` | `TtMatrixExp` | e^A = Σₖ Aᵏ/k! of a square A, real or complex, n × n: the solution of Ẋ = A X with X(0) = I at t = 1, so `expm(A t)` is X(t) |

  The results of `eigvals` and `eigvecs` are always complex; for a symmetric A use `eigh`, which is more accurate and gives real numbers.
  `e^A` and `e^{A t}` of a square matrix are written for `expm(A)` and `expm(A t)`, as a book prints them (2.5): `x ≔ e^{A t} x₀` is
  the state of ẋ = A x at the time t. `exp(A)` is the exponential of each element, of every array; so is `e^{B}` of a B that is not a
  square matrix. An axis over I and one over J are two axes, also when the sets have as many members. It is computed as scipy's `expm` (Higham 2005, scaling and squaring of the diagonal Padé approximants of degree 3,
  5, 7, 9 or 13, the least that the 1-norm of A allows), and of a complex A it is complex. A value that is not finite is
  `E023`; a matrix that is not square `M004`.
  The eigenvectors of a defective matrix are not independent: A V = V diag(λ) holds, and V has no inverse. A complex A is
  taken by each of them (Of a complex matrix, above).

### 8.5 Optimization
- The objective is `<Def>_objective`, `TtMaximize`/`TtMinimize` with the expression as `TotSingle`, or `TtFind` with no
  operand (below).
- **One problem, one objective** (NotationPlan N3). A definition has at most one `min` or `max`: a second one (two
  costs on two lines, a `min` and a `max`) is `M045` at the second, because it would replace the first without a
  word. Several costs are added in the one objective, with the weights the author means when they are not of one
  kind (`min 4 (1 − x) + 10 (1 − y)`): there is no default blend. A cost written as a function (`fallback(c, z) ≔
  c (1 − z)`, then `min fallback(4, x) + fallback(10, y)`) is an expression of the one problem and solves nothing by
  itself: composing the fragments before solving gives 4 where solving A, then B, gives 10 (NotationFirst.md §4.2).
  Solving models one after the other is written as connected models (8.6), on purpose.
- **Finding a solution** (NotationPlan N5.1). `find T, Q₁, Q₂ ∈ ℝ such that`, then the relations indented one per
  line, asks for a point where they hold, with nothing to minimize; `find T, Q₁, Q₂ ∈ ℝ` followed by `s.t.` is the
  same. The unknowns are written as in the subscript of `min` (domains, bounds `0 ≤ x ≤ 1`, names declared before);
  `find`, `such` and `that` are words of this statement only, and `find` alone stays a name. The record is
  `<Def>_objective` of type `TtFind`, with no operand: the intention is what the database keeps and what a reload gives
  back, and each engine solves it as it can (Clarabel, HiGHS and SCIP with a constant 0 to minimize, Pumpkin as a
  satisfaction problem, status `Satisfiable`). The answer is one point: `find` promises neither that it is the only one
  nor which one (x² = 4 may give 2 or −2), and the run has no `objective` output. A definition has one `find`, `min`
  or `max` (`M045` at the second). `min_{…} 0` keeps its meaning: an objective of 0, written as such.
- **What an engine answers, apart.** No solution proved: `Infeasible` (`Unsatisfiable` for a constraint program). A limit
  reached: `IterationLimit`, `TimeLimit`, which prove nothing about a solution. The method could not go on (a numerical
  failure, no progress): `Stalled`. An operation the engine does not run: `E013`, before it solves. Each is a status
  of the run without values, never a value; Clarabel reports them so (`MaxIterations`, `MaxTime`, `NumericalError`,
  `InsufficientProgress`), and so do HiGHS and SCIP for a limit reached with no feasible point: time `TimeLimit`,
  iterations or nodes `IterationLimit`, memory `Stalled`, an interruption or a limit of solutions `Unknown`. A limit reached with a feasible point
  is `Feasible`, with its values; the limit is said in `messages`.
- **Every unknown is read.** An unknown of the subscript that neither the objective, nor a constraint, nor a formula
  of the definition reads, nor a bound shared with another unknown, is `M045`: any point of its domain would be an
  answer, and the one the engine returns means nothing. A name is read as the translator reads it: `x_i` is an
  element of `x` (index notation), but a name the definition declares is that symbol, so `x_ref` declared does not
  read `x`. A statement this check does not read (a formal `g : ℝ → ℝ`, patch conditions) leaves the unknowns
  unjudged, and the bounds below are still checked.
- **Bounds that leave nothing.** Bounds of one unknown known in the text, those of its domain (`[0, 1]`, `ℝ₊`, `𝔹`)
  and its explicit ones (`2 ≤ x ≤ 3`), that leave no value are `M045` with the bounds written: a lower bound above
  the upper one; equal bounds of which one is strict (`1 < x ≤ 1`); for an unknown in ℤ, ℕ or 𝔹, no integer
  between them (`1.2 ≤ x ≤ 1.8`, `1 < x < 2`). At the same number a strict bound is the tighter. Bounds that depend
  on data are the engine's: the status `Infeasible`, without values (11.1).
- A constraint is `<Def>_<label>` (`<Def>_constraint_<n>` without label), `purposeEnumId="TpConstraint"`,
  `symbol` = the label.
- A formula before the objective may name its unknowns, as on paper: `r ≔ X w + b − y`, then `min_{w ∈ ℝ^B, b ∈ ℝ} mean(r ⊙ r)`.
  It is computed with the values that the engine tries, and can be asked for as an output of the solution. The sets and the
  sizes of the unknowns are declared before it.
- Each unknown of the subscript is a `Parameter` of `OptimizationVariable` (scalar, `sequenceNum` its position)
  or a `Tensor` (indexed), listed in order by the `Vector` `<Def>_DecisionVars` (`VctSymbolic` components). Its
  domain gives the `Matrix` `<Def>_VarBounds` (2 × number of unknowns, row 0 lower, row 1 upper; an infinite
  bound is the `MctSymbolic` component `+∞` or `−∞`; 𝔹 is 0 to 1); when an unknown is in ℤ or 𝔹 the `Vector`
  `<Def>_VariableDomain` gives each unknown's `VdContinuous`, `VdInteger` or `VdBinary` as a `VctSymbolic`
  component. An explicit bound `0 ≤ x ≤ u` is the transformation `<Def>_<x>_bounds` (`TtAnd`, `TpConstraint`).
  After a domain any number of bounds may follow, each after a comma (`x, y ∈ ℤ, 0 ≤ x ≤ 9, −12 ≤ y ≤ 12` or
  `x ∈ ℝ, 0 ≤ x, x ≤ 9`), until the next names followed by `∈`. A bound belongs to the first unknown of its group
  that it names (to the first of the group when it names none): the first bound of `x` is `<Def>_<x>_bounds`, the
  next ones `<Def>_<x>_bounds_2`, `_3`, …
- Each model links, after the declarations (8.6), in this order: `MmdpDecisionVars`, `MmdpVarBounds` (matrix,
  then bound transformations), `MmdpVariableDomain`, `MmdpObjective`, then each constraint as `MmdpEquality`
  (for `=`), `MmdpInequality`, or `MmdpConstraint` for a global constraint.
- **Conic constraints** (phase 3, 2-ter d). Besides linear equalities and inequalities, `MmsmClarabel` takes a
  constraint written in one of these forms, where a, b, c, t are affine expressions of the unknowns (degree at most
  1) with one element, E one with any number of elements, and each relation may be written the other way round
  (`t ≥ ‖E‖`). The records are those of the relation as written (8.4: `TtNorm`, `TtTensorExp`, `TtTensorLog`,
  `TtTensorAbs`, `TtTensorPow` inside a `TtLessEqual` or `TtGreaterEqual`); the engine recognizes the form:

  | Form | Cone of Clarabel |
  | --- | --- |
  | `‖E‖ ≤ t` (`‖E‖`, or `‖E‖_F` of a matrix, read as one vector) | second-order: (t, E) |
  | `e^{a} ≤ b` | exponential: (a, 1, b), the set of y e^{x/y} ≤ z |
  | `log(a) ≥ b` | exponential: (b, 1, a) |
  | `\|c\| ≤ a^{α} b^{β}`, α and β numbers above 0 with α + β = 1 | power of α: (a, b, c) |

  The objective stays linear or quadratic: a norm, an exponential or a logarithm to minimize goes into a constraint
  on a new unknown (`min t  s.t.  ‖A x − y‖ ≤ t`). A constraint that holds a norm, `e^`, `log`, an absolute value or a
  power and is none of these forms is `E024` at the run, as is another norm than these in a constraint; the
  other engines refuse these operations (`E013`).
- **Semidefinite constraints** (`A ⪰ B`, `TtPsdGreaterEqual`, 8.4) are in the language but **no engine takes them
  yet**: every engine refuses the record (`E013`). The semidefinite cone of Clarabel needs its `sdp` feature, which
  links a native BLAS and LAPACK, and the engines of the server have no native build dependency (Providers.md). It
  waits for those routines written on faer: neither HiGHS nor SCIP solves semidefinite problems (Decisions.md, V5).
- **Least squares and searched boxes** (phase 3, 2-ter e). A model `solved by GaussNewton` minimizes the squared
  norm of its residuals: its objective is `min ‖E‖²` (`‖E‖_F²` for a matrix of residuals), the records
  `TtTensorPow` of `TtNorm` with the exponent 2, and has no constraints; another objective fails at the run naming
  this form. `solved by ParticleSwarm` searches the box of the unknowns' domains and `solved by Brent` the interval
  of the model's only unknown, a scalar: each bound must be finite (`x ∈ [0, 5]`), and an unknown without both fails
  at the run with its name. These are refusals of the engine, as for a constraint given to argmin, not codes.
- A global constraint is a catalog call on a constraint line: `cumulative(start; duration = d, demand = r,
  capacity = C)` is `TtCumulative` (a `TtRelation`) with the start times as `TotSingle` and the roles
  `TotDuration`, `TotDemand`, `TotCapacity`, each named in the call (phase 2, F5). Only a CP engine takes it.
  `all_different(x)` is `TtAllDifferent` with the unknown `x` as `TotSingle`: its values are pairwise distinct.
  `disjunctive(start; duration = d)` is `TtDisjunctive` with the start times as `TotSingle` and `TotDuration`: no
  two tasks overlap, a task of duration 0 included (phase 3, 2-ter f). As for `cumulative`, the first argument is an
  unknown of the model and the data are known integers ≥ 0, one per task.
- **Integer arithmetic** (phase 3, 2-ter f). In a model of integer unknowns solved by a CP engine a constraint or the
  objective may hold `|e|` (`TtTensorAbs`), the product of two expressions of the unknowns (`x y`, `x²`, an integer
  power), as well as sums and multiples: the engine gives each such term an auxiliary integer of its own, bounded by
  the bounds of the unknowns. It takes in the same way `max(…)` and `min(…)` of expressions of the unknowns
  (Pumpkin's `maximum`, `minimum`) and an element `c[a]` at an index of the unknowns (its `element`, given `a − 1`,
  the 0-based index Pumpkin takes). Another function of the unknowns (`e^`, `√`, a division by one) is refused.
- **Clauses** (phase 3, 2-ter f). In a model solved by a CP engine a constraint may combine relations with `∨`
  (`TtOr`), `∧` (`TtAnd`) and `¬` (`TtNot`), each with its operands as `TotLeft` and `TotRight` (`TotSingle` for
  `¬`): `either: a = 1 ∨ b = 1`, `apart: ¬(x = y ∧ y = z)`. A relation inside one holds or not as a whole: the
  engine gives it a literal true exactly when it holds (it reifies it), and posts the formula on the literals; an
  operand that is no relation, a 𝔹 unknown for instance, holds when its value is not 0. A relation of vectors holds
  when it holds for every element. Only a CP engine takes `TtOr` and `TtNot`; `∧` at the head of a constraint is the
  two constraints, as a chain `a ≤ x ≤ b` is.
- **Tables** (phase 3, 2-ter f). In a constraint `a ∈ T`, with `a` a vector of n expressions of the
  integer unknowns and `T` an m × n matrix of integer data, is `TtMembership` with `a` as `TotLeft` and `T` as
  `TotRight`: `a` is one of the rows of `T`. With `a` one value, `T` is a vector of the values it may take. `a ∉ T`
  (ASCII `notin`) is `TtNot` of that membership: `a` is none of them. A membership is a relation of a CP model, so it
  may stand in a clause (`a ∈ T ∨ s = 0`); only a CP engine takes it. In a domain (`x ∈ ℤ`), a set of an index
  (`∀ t ∈ T`, `Σ_{j∈J}`) or a `let`, `∈` keeps its meaning there. The ASCII `in` is not a membership: after
  equations it names their domain (`rel1, rel2 in D`).
- **All solutions** (phase 3, 2-ter f, Decisions.md V6). A model solved by a CP engine with the setting
  `CpAllSolutions = 1` and no objective (`min_{…} 0`) returns every solution: each unknown has one axis more in
  front, one index per solution in the order the solver finds them (a scalar becomes a vector of k values, an unknown
  of `ℤ^n` a k × n matrix). The status is `AllSolutions` when there are no others, `SomeSolutions` when the run
  stopped at `CpMaxSolutions` solutions or at its time; `Unsatisfiable` when there is none; `Unknown` when it stopped
  at its time before the first. With an objective the
  run refuses `CpAllSolutions = 1`: it lists the solutions of a satisfaction model.

### 8.6 Models
- Each `MathModelData` has exactly one owner. A definition owns shared roots and its signature via
  `mathModelDefId`, including named scalar parameters (`parameterId`), index types (`indexEnumTypeId`),
  declared arrays, transformations, result objects and optimization records. Each model sees these links.
  Its own `mathModelId` links select set members, values of `where` and initial conditions.
  Generated links belong to an instance and carry `generatedByRunId`. Each owner's sequence is local.
  The rule is kept where a link is written, by the service, the entity facade or a seed loaded with its rules on
  (`entity/MathModelData.eecas.xml`, before the record is written): a link with both `mathModelDefId` and
  `mathModelId`, with neither, or with `generatedByRunId` and no `mathModelId` is refused with `E038`, naming the
  link, and nothing is written. A seed loaded with the entity rules turned off is not checked there.
- **Sets of a model (S3)**. Each set of the model is linked through a `Vector`
  `<model>_<J>` of the space it indexes: `symbol` the set, no components, `dimension` = |J|,
  `vectorSpaceEnumId` = the model's group of the members, linked by a `MathModelData` with
  `dataTypeEnumId="MmdtVector"` and `purposeEnumId="MmdpIndexSet"`, in the definition's order of the sets. The
  group is an `Enumeration` `<model>_<J>` with `enumTypeId="EnumGroup"`, `relatedEnumTypeId` = the set's type and
  `description` "J of <model>", and one `EnumGroupMember` per member with `sequenceNum` its position from 1 (the
  order aligns the data to the members, also for sets that are not ordered). A fixed set's group selects all its
  definition members; a set without members has a group only when the model's `where J = {a, b}` gives them
  (the members it adds to the type are written as in 8.3). The axes of the model's own tensors (`<model>_<s>`)
  have the model's sizes, and their indexing systems name the group (`CsatSet` with `indexEnumGroupId`, 8.3).
  The order is what the records say, never guessed: before a run, a member of the model's group without
  `sequenceNum`, two members at the same place, or one name under two `Enumeration` ids is `E006`; the same for two
  members a definition fixes at one place, or with one name. A group edited by hand is so refused rather than ordered
  by code; the members of a set's type without `sequenceNum` are its universe (8.3), not members of the set.
- `where s = v` on a scalar is the `Parameter` `<model>.<code>` with `mathModelId`, the definition's
  `parameterDefId`, `parameterAlias`, `numericValue` and unit. On an array it is a new object `<model>_<s>` with
  `parentVectorId`/`parentMatrixId`/`parentTensorId` = the definition's object, its shape fields (no `symbol`
  or purpose: those are the parent's) and all its components. As many values as the shape has elements
  (`M004` otherwise), each a number (`M002` otherwise): never truncated, wrapped round or set to 0.
  `Ω = [a, b] × …` values the bounds of the box; `(n_x, n_y) = (20, 20)` values each symbol.
- `where in "dir" verified by "manifest": s ← "file"` makes the new object `<model>_<s>` with a content record
  (`VectorContent`, `MatrixContent`, `TensorContent`) of the same id: `contentLocation` = dir + file,
  `contentTypeEnumId` from the extension (`.npy` → `TCntNpy`, `.safetensors` → `TCntSafTen`, `.bits` →
  `TCntBoolBitmap` with `arrayEncodingEnumId="TaeBoolPacked"`), `manifestLocation` = dir + manifest, and for a
  `.safetensors` file `contentKey` = the name of the tensor in it. A `.bits` file is for a symbol of 𝔹 only (`M028`
  otherwise). The translator does not
  read the manifest nor the file: `arrayChecksum` is filled and checked by the server before a run (T7.2).
  `{ℓ}` in a file name or a tensor name is the value of `ℓ`.
- At the run (T7.2), before the engine, the server reads each content record of the model whose object the `inputs` do
  not give (the `inputs` win): the file `contentLocation` under `data-root`, checked by sha256 against the manifest
  `manifestLocation` (a JSON object `{"file": "<sha256 hex>", …}`, or one with that object as its member `checksums`, as the
  groovy-math fixtures have it; the file is named as in the `←`, relative to the directory), and against the record's
  `arrayChecksum` (`sha256:<hex>`) when it has one. A file outside `data-root`, missing, not in its manifest or whose
  sha256 is not the one expected is `E020`, recorded in the `MathModelRun`. A model in the database whose content
  record has no `arrayChecksum` gets it written at its first run. The file's element type must be of the object's
  kind: a floating-point file for ℝ (a `Matrix`, a `Vector`, a `Tensor` of `DtFloat32`/`DtFloat64`), an integer file
  for ℤ and ℕ (`DtInt…`/`DtUInt…`), a boolean file for 𝔹 (`DtBool`), a complex or a floating-point one for ℂ (`DtComplex…`); it may be wider in the declaration, never
  narrower (a `<f4` file for ℝ, held in `float64`, is read; a `<f8` file for a `DtFloat32` tensor is not). Otherwise,
  or for an element type the server does not read, `E021`. The value read is the object's for the run, as an input of
  its symbol; its shape is checked as an input's (`E003`).
- A function `f : D → C implemented by "file.onnx" (Onnx)` (phase 3, section 3) is run by ONNX Runtime, in the
  worker (`solved by Onnx`, `MmsmOnnx`): the rest of the model is evaluated as by the reference executor, and each
  call `f(a, …)` gives its arguments, in order, to the inputs of the ONNX graph, in the graph's order. Their number
  must be the graph's (`E013` otherwise). Each argument is converted to the element type of its input (`float`,
  `double`, `int64`, `int32`, `bool`); an integer input takes an argument whose elements are whole numbers its
  type holds, a boolean input 0 and 1, and a `float` input values that stay finite in 32 bits (`E014` otherwise: a
  value is never saturated or rounded to another). Its shape must fit the input's, a dynamic axis taking any size (`E014`). The call's value is
  the graph's first output, read as `float64`; it takes the shape of `C` when it is that shape with axes of size 1
  added or removed (`[1, k]` for `ℝ^{k}`); another shape, even with as many elements (`[2, 2]` for `ℝ^{4}`, `[0]`
  for `ℝ^{3}`), is `E014`. When an axis of `C` has no size the graph's own shape
  is kept. A NaN or an infinity of the output is kept, as the reference executor keeps it. The file is `contentLocation` under `data-root` (`E020` when it
  cannot be read there, as a data file); its sha256 is checked against the content's `contentHash`
  (`sha256:<hex>`) when it has one, `E020` when it differs, and a definition in the database whose content has
  none gets it written at its first run, as `arrayChecksum` for data files. The server copies the file into the
  run directory with its sha256 (`docs/Worker.md`); the worker checks it again before loading it. The graph runs
  on the CPU, with no network and no custom operators. Another engine does not run `TtOpaqueFunction` (`E013`).
  A `.safetensors` file is checked as a whole, as above (its `arrayChecksum` is the sha256 of the file, the same for
  each tensor read from it), and read once for all its tensors of the run. The value is the tensor named by
  `contentKey`; a name the file does not have is `E020`. Its element type is its `dtype`: `F64`, `F32`, `F16`,
  `BF16` are floating point of 64, 32, 16 and 16 bits, `I64` and `I32` integers; another is `E021`.
  A `.bits` file is a boolean array in the form of docs/BooleanBufferContract.md (BM5): its rows packed LSB0, its
  manifest of that contract the file `<file>.json` beside it. Both files are in the directory's manifest and checked
  by it, as any data file; the file's `arrayChecksum` is the sha256 of the `.bits` file. The buffer is then read by
  the checks of the contract, in their order: version, layout, shape, size within `max-tensor-bytes` before any
  allocation, length, payload checksum, padding, axes. On an axis over a set whose members the run has, given in its
  inputs or else known to the model, the buffer's member digest (of the contract) must be the one of those members in
  their order: another revision of the set, the same members in another order, or an axis without a digest, is
  refused (two masks are never combined because they have the same length). A failure is `E020`
  with the contract's code (`BB001` … `BB008`); a `.bits` file for an object that is not `DtBool`, `E021`. The
  shape is then checked as an input's (`E003`), and the elements are 0 and 1.
  A model run by the worker keeps the values read in its resident plan: the next run of the same model, with the same
  files to read and the same manifests, does not read them again (`docs/Worker.md`, Resident plans).
- `starting from p = 1, e = 1` is the `Vector` `<model>_InitialPoint` over the unknowns in their order; a symbol in the
  place of the number, `U = U₀`, gives an unknown the value of that symbol (8.14). A
  definition without unknowns orders it by the states of its equations `ẋ = …`, in the order of the equations
  (`ẍ = …` gives `x` then `ẋ`), then by its algebraic variables (below).
- **Differential-algebraic equations** (phase 3, 2-ter g). Beside the equations `ẋ = …`, an equation with no time
  derivative in it, `0 = y₁ + y₂ + y₃ − 1` or `a = b` (read `a − b = 0`), is algebraic. Each name of `starting from`
  that no `ẋ = …` differentiates is an algebraic variable, in the order written there: its value is the guess the
  integrator starts from. The model links each one, after the states, as a `MmdpAlgebraicVars` (in that order), and
  the vector `<model>_InitialPoint` lists them after the states. A name of `starting from` that is not a declared
  scalar is `M003`. At the run there must be as many algebraic equations as algebraic variables, and the method must
  be implicit (`OdeBdf`, `OdeSdirk`): the system is `M ẏ = f(y, t)` with the mass M = diag(1, …, 1, 0, …, 0), one 0 per
  algebraic variable; `OdeRungeKutta` refuses it.
  **The start** (NotationPlan N5). The values of `starting from` of the states are the start. Those of the algebraic
  variables are guesses: the integrator starts them where the algebraic equations hold with the states, and when
  that is not the guess the run says so, one message per variable, with the guess and the value it started from.
  `ẋ = −x + z`, `0 = x + z − 3`, `starting from x = 1, z = 3` starts z from 2, and says it. A state is never moved.
- **Events** (phase 3, 2-ter g). In a definition of equations `ẋ = …`, the statement `stop when a = b` (`stop`
  and `when` are words of the statement only) is an event: a `TtEquality` `<Def>_event_<n>` with the purpose
  `TpPredicate`, linked as `MmdpEvent`. The integration stops the first time `a − b` crosses 0; the samples are those of
  the grid up to that time, followed by the time itself when it is not on the grid, and the status is `Stopped`
  instead of `Solved` (a message names the event and the time). Several events stop at the first one met. Only `=`
  is an event: another relation is an operation the engine does not run (`E013`).
- **Sensitivities** (phase 3, 2-ter g). Of a model of equations `ẋ = …`, the output `∂y/∂k` (asked for by name in
  the `outputs` of the run, `∂y₁/∂k₁`) is the derivative of the state `y` with respect to `k`, a scalar symbol with a
  value (a `where` or an input), at each sample: forward sensitivities, `s = ∂y/∂k` with `ṡ = J s + ∂f/∂k` and
  `s(0) = 0`, integrated with the states. A name before `/` that is not a state, or after it that is not such a
  symbol, fails at the run.
- **Integrals** (phase 3, 2-ter g). `J ≔ ∫_0^T y₁ dt` (ASCII `integral_0^T y1 dt`) is `TtIntegral` with the
  integrand as `TotSingle`, the variable as `TotVariable`, and the bounds as `TotLowerLimit` and `TotUpperLimit`.
  A bound is a number or a symbol, or any expression in braces (`∫_{t₀ + 1}^{T}`). The integrand ends at the
  differential, one word `d` and the name of the variable (`dt`), which must be a declared scalar (`M003`
  otherwise); a word beginning with `d` that is followed by another factor (`∫ v dx dt`) is a factor of the
  integrand. In a definition of equations `ẋ = …`, diffsol integrates it with the states: the variable is the
  independent variable `t`, the integrand a scalar of `t`, the states and the data, and `J` is a quadrature state
  `q̇ = e`, `q(t₀) = 0`, so that `J = q(b) − q(a)`. The bounds are data with `t₀ ≤ a ≤ b ≤ t₁` (the interval of `t`);
  another variable or bounds outside it fail at the run. When an event stops the integration before `b`, `J` is the
  integral up to the stop (0 when it stops before `a`). `J` is a scalar output, listed after the states among the
  outputs of a run that names none. An integral over another variable, or inside an expression, is the one of 8.12.
- A model without `solved by` is run as `MmsmDirect`. `solved by` may name an engine (`solved by Clarabel` →
  `MmsmClarabel`): the `<method-engine>` table maps each engine to itself, so the model runs on that engine with its
  default solver: argmin's is L-BFGS (as `QuasiNewton`), diffsol's is BDF (as `OdeBdf`); Pumpkin's models are checked
  as those of `ConstraintProgramming` (`M020`).
- **Engine settings (`with`)**: `solved by S with ClarabelMaxIter = 400, ClarabelTolFeas = 1e-9` sets how the
  engine runs this model. Each setting names a seed `ParameterDef` by its `parameterDefId`, of class `PcEngine` (any
  engine) or of a class under it, `PcEngine<E>`, which belongs to the engine `Mmsm<E>` (`PcEngineClarabel` →
  `MmsmClarabel`). It is the `Parameter` `<model>.<parameterDefId>` with `mathModelId`, the `parameterDefId` and
  `numericValue`, written after the `MathModel`; it has no `parameterAlias` and no `MathModelData`. The engine of the
  method is the one of the component's `<method-engine>` table; a setting of another engine, unknown, repeated, not
  a number, not whole for a `PtNumberInteger` setting or outside `minValue`/`maxValue` is `M029`. At the run the
  model's value replaces the seed default (ADR 0007) for that run only, on the server and in the worker; a setting
  of a `PcEngine<E>` class whose engine is not the one chosen for the run (a `<method-engine>` of the server that
  differs, a model written in the database by hand) is `E022`. `model M2 ≔ M1` keeps the settings of `M1`; a `with`
  of `M2` replaces those it names, and all are checked against the method of `M2`.
- **Choice settings** (phase 3, 2-ter e). A setting whose `ParameterDef` is of type `PtEnumeration` takes a name
  instead of a number: `solved by QuasiNewton with ArgminQuasiNewton = Bfgs, ArgminLineSearch = HagerZhang`. Its
  choices are the enumerations of the type of its `defaultEnumId` (the seed's default), each written by its
  `enumCode`; the `Parameter` has `parameterEnumId` in place of `numericValue`. A name that is not a choice, a number
  for a choice setting or a name for a numeric one is `M029`, which lists the choices. At the run the model's choice
  replaces the seed's `defaultEnumId` as a number replaces `defaultTextValue`.
- `model M2 ≔ M1` shares the definition and copies the instance links and values of `M1` under the new model's ids,
  then applies the `where` of `M2`.

### 8.7 Unrolling
- A family declared with `∀ ℓ ∈ L` and a block `∀ ℓ ∈ L:` over an ordered set `L` fixed in the definition are
  unrolled: one object and one transformation per value of `ℓ`, ℓ outer (all members for ℓ = 0, then ℓ = 1).
  `h⁽ˡ⁺¹⁾` with ℓ = 0 is `h_1`; a use of `h⁽ˡ⁾` refers to the transformation of that iteration.
- Over an ordered set without members (`let L be an ordered set`) the same text is unrolled by each run, when the
  members are known: the records hold the block once, and one model runs at any depth.
  - **Members** are whole numbers that increase, `(0, 1, 2)` as in a definition: from the model's `where L = (0, 1, 2)`
    or the run's `inputs`. Others are `E007`; none given is `E001`, one twice `E006`; given empty, the block has no
    iteration and what follows it reads the start (`h⁽ᴸ⁾` is `h⁽⁰⁾`, 8.18), a value of a step itself (`a⁽ᴸ⁾`) is `E005`.
  - **In the block** there are `let` and `≔`, and `ℓ` is written in the superscripts `⁽ˡ⁾` and `⁽ˡ⁺¹⁾` only. A `≔` of
    `h⁽ˡ⁺¹⁾` needs a start before the block, `h⁽⁰⁾ ≔ …` or `let h⁽⁰⁾ ∈ …`, of the same shape; the members begin with its
    index. Anything else is `M010`.
  - **After the block** `h⁽ᴸ⁾`, the set's name as superscript, is the value that the last iteration gives: with `L = (0, 1, 2)` it is
    `h⁽³⁾`. A name with letters that have no superscript is written as it is, `h⁽Layers⁾`. A number, `h⁽³⁾`, is the
    definition's own symbol or an undeclared one.
  - **Data of the run.** `W⁽ˡ⁾` in the `inputs` is the data of all the members, in order on a first axis:
    `"W⁽ˡ⁾": [[[1, 0], [0, 1]], [[2, 0], [0, 2]]]` for two matrices. `W⁽⁰⁾`, `W⁽¹⁾` give them one by one. A `where` gives
    no data of a family over such a set (`M010`).
  - **Records.** The block is a `Transformation` `<Def>_forall_<n>` of type `TtForAll`, `symbol` the index; its
    `MathModelData` has `transformationId` and the set, `indexEnumTypeId`. The transformations of its body have it as
    `parentTransformationId`. Each object of a family has once its record, `<Def>_<base>_each` for `⁽ˡ⁾` and `<Def>_<base>_next` for `⁽ˡ⁺¹⁾`, with
    the superscript in its symbol, and its `MathModelData` has the set too. `h⁽ᴸ⁾` is a `TtFunctionValue` of
    `h⁽ˡ⁺¹⁾`: outside the block, a record of the block is the one of its last iteration.
  - **The run** replaces the block by its iterations before the engine is chosen: to the engine it is the model with
    the members in its definition, with the same results. The symbols are the same too: `W⁽⁰⁾`, `h⁽¹⁾`. The plans kept by a worker have
    the members in their key. More than `max-unrolled-records` records (moqui-math, 1 000 000) is `E030`. The
    digest of the model that a run records (11.1) stays that of the stored records.

### 8.8 Meshes, boundary conditions and equations
- `𝓜 = hex(Ω; cells = (…), grading = (…))` is a `Graph` and a `Mesh` `<Def>_calM` (`MtHexahedral`; `MpCFD` in a
  CFD definition). The box `Ω` gives the vectors `<Def>_Omega_min` and `<Def>_Omega_max` (`VctSymbolic` bounds) as
  `boundingBoxMinVectorId`/`boundingBoxMaxVectorId`; the generator and its arguments are the mesh `topology`, as
  JSON with the symbols the model values (`{"generator":"hex","domain":"Ω","cells":["n_x",…],"grading":[…]}`).
- `∂Ω = Γ_a ∪ Γ_b` is one `MeshGroup` `<Def>_Gamma_a` per patch (`MgpBoundaryCondition`, `groupName` the symbol).
- `u = v on Γ` is a vector `<Def>_u_Gamma` with the value and a definition-owned `MathModelData` with `meshGroupId`
  and `MmdpBcDirichlet`; `Γ empty` is a `MathModelData` with `meshGroupId` and `MmdpBcEmpty`.
- An equation is a `TtEquality` with `purposeEnumId="TpEquation"`; its `in D` clause is its `description`
  (the executor takes space from the mesh and time from the solver control parameters).

### 8.9 Graphs and categories
- `graph G "name"` is a `Graph`; each vertex a `GraphVertex` `<G>_<v>` with `label` = its string, or its name; each
  arrow `u —r→ v` a `GraphEdge` `<G>_<u>_<r>_<v>` (`GetDirected`, `isDirected="Y"`, `label` r); a chain gives one edge
  per arrow. `f(v) = "…"` is a `ParameterDef` `<G>_f` (`PtText`) and a `Parameter` `<G>_<v>.f` with `graphVertexId` and
  `textValue`.
- `u —r— v` is an edge without a direction (`GetUndirected`, `isDirected="N"`). The graph is `GtDirected` when every edge
  has a direction, `GtUndirected` when none has, `GtMixed` otherwise, and has no type without edges. The form without a
  direction has no ASCII equivalent: `a -r- b` is a subtraction.
- `u —r:4→ v` and `u —r:4— v` give the edge the `weight` 4: the number after the last `:`, with no spaces. What follows
  the `:` and is not a number is part of the label (`rdf:type`). The graph is `isWeighted="Y"` when every edge has a weight.
- Parallel edges have different labels, as `b —road:8→ t` and `b —ferry:9→ t`: two with the same one, or a vertex given
  twice, are `M014`. An end or an attribute of what is not in `V` is `M003`.
- The shortest paths, components, orders, forests and matrices of a stored graph are services (`docs/Graphs.md`).
- `category C "name" : Type` is a `Category`; each object a `CategoryObject` `<C>_<o>` (`objectName` the ASCII
  symbol, `objectSymbol` the symbol, `description` the string); `f : A → B ↦ service` a `Morphism` `<C>_f` with
  `serviceName`. `P = A × B` is the object `P`, a discrete shape `Category` `<C>_P_Shape` with one object per
  factor, a `Functor` `<C>_P_Diagram` (`FtDiagram`) mapping them to the factors, and a `UniversalConstruction`
  `<C>_P` (`UcProduct`). `g = f ∘ h` is a `Morphism` from the source of `h` to the target of `f` with a
  `MorphismComposition` (`McBinary` for two, `McNary` for more) whose components are in application order
  (right to left).

### 8.10 Tuple sets

A **tuple set** lists the combinations of members that exist: the routes between some plants and some customers, the
(job, machine, shift) that are allowed, the edges of a graph. Data and unknowns over it have one value per tuple in
the list, not one per combination of the members.

**Declaration.** `let E ⊆ I × J` (ASCII `let E subset I x J`) is a set of pairs; `let A ⊆ JOB × MACHINE × SHIFT` a set
of triples; any number of sets from two up, the same one more than once (`let E ⊆ V × V`). The sets are declared
before, with or without members. The tuples are given
- by a model, `where E = {(P1, C1), (P1, C2)}`, after the members of its sets (`M021`);
- by a run, in the `inputs`, as a list of lists of names: `"E": [["P1", "C1"], ["P1", "C2"]]`;
- or fixed in the definition, `let E = {(P1, C1), (P1, C2)} ⊆ I × J`, when its sets have fixed members too (`M021`
  otherwise); a `where` cannot change them (`M022`).

In the `inputs` names that are numbers can be given as numbers: `"V": [1, 2, 3]`, `"E": [[1, 2], [2, 3]]`. A
member is the name as it is written, whatever its characters: `"001"`, `"01"` and `"1"` are three members, and a member
given as a number is named as the number is written (`1`, `2.5`). A number past 2⁵³ is not exact, two members could
become one, and it is `E006`. A list of names given to an array that is not a set is its numbers (`"x": ["1.5", "2"]`).

A name that is not a member of its set is `M007` (`E005` at the run), a tuple given twice `M014` (`E006`), a tuple of
another length `M032` (`E003`), a tuple set without tuples `M021` (`E002`). The order in which they are written is the
order of the data and of the results over the set.

**Data and unknowns.** `ℝ^E` (`let c ∈ ℝ^E`, `min_{x ∈ ℝ₊^E}`) has one value per tuple. Its values are a list in the
order of the tuples, `where c = (4, 6, 5, 3)`, or in the `inputs` also a map by name, `{"P1": {"C1": 4, "C2": 6}, …}`.
An element is written with one index per set of the tuple: `c_{ij}`, `x_{jms}`. A tuple set can be one of several axes,
`y ∈ ℝ^{E×K}`, with the element `y_{ijk}`.

**Binding the indices.** There are three forms.

| Written | Meaning |
| --- | --- |
| `… ∀ (i, j) ∈ E` | one relation per tuple of `E` |
| `Σ_{(i, j) ∈ E} e` | the sum over all the tuples; it binds `i` and `j` |
| `Σ_{j : (i, j) ∈ E} e` | the sum over the `j` such that `(i, j)` is in `E`; it binds `j`, and `i` is bound outside |

In the third form the indices before the `:` are summed, the others of the tuple come from outside, by a `∀ i ∈ I` or
an enclosing `Σ_{i ∈ I}`: `Σ_{m, s : (j, m, s) ∈ A} x_{jms} = 1  ∀ j ∈ JOB`. A sum that no tuple matches is 0, as in
mathematics: a relation left without unknowns is then checked as it is (`0 = 20` makes the model infeasible).
`Σ_{(i, j) ∈ E}` under a `∀ i ∈ I` is `M018`: `i` would be bound twice, and the third form says which is meant.

Under `(i, j) ∈ E`, data over `E` are read at the bound tuple only: `x_{ij}`, not `x_{ji}` (`M032`), since `(j, i)` may
not be in `E`. Data over the sets are read at the tuple's members: `u_i`, or `a_{ij}` of `a ∈ ℝ^{I×J}`. The outer indices
of the third form can come from another tuple set: `x_{ij} ≤ Σ_{k : (j, k) ∈ F} y_{jk}  ∀ (i, j) ∈ E`.

One product or sum of elements takes data over one tuple set for each index: in `Σ_{k : (i, j, k) ∈ A} z_{ijk} x_{ij}`, with
`x` over `E`, the index `i` would come from both (`M032`); write `x_{ij} Σ_{k : (i, j, k) ∈ A} z_{ijk}`, where the sum is read
at the tuples of `E`.

```
% the shortest path from s to t: 8, by s → b → a → t
definition ShortestPath "Shortest path" : LinearProgram, Optimisation

  let V be a set                       % places
  let E ⊆ V × V                        % roads
  let c ∈ ℝ₊^E,  b ∈ ℝ^V               % length; 1 at the start, −1 at the end, 0 elsewhere

  min_{x ∈ ℝ₊^E}  Σ_{(i,j) ∈ E} c_{ij} x_{ij}
  s.t.
    Flow:  Σ_{j : (i,j) ∈ E} x_{ij} − Σ_{j : (j,i) ∈ E} x_{ji} = b_i   ∀ i ∈ V

model small_town ≔ ShortestPath solved by Simplex
  where V = {s, a, b, t},
        E = {(s,a), (s,b), (b,a), (a,t), (b,t)},
        c = (4, 1, 2, 5, 8),  b = (1, 0, 0, −1)
```

```
% each job once, on an allowed machine and shift, no two jobs on the same machine and shift: 21
definition ShiftAssignment "Jobs to machines and shifts" : MixedIntegerLinearProgram, Optimisation

  let JOB, MACHINE, SHIFT be sets
  let A ⊆ JOB × MACHINE × SHIFT        % the allowed combinations
  let c ∈ ℝ₊^A

  min_{x ∈ 𝔹^A}  Σ_{(j,m,s) ∈ A} c_{jms} x_{jms}
  s.t.
    Once:  Σ_{m,s : (j,m,s) ∈ A} x_{jms} = 1   ∀ j ∈ JOB
    Free:  Σ_{j : (j,m,s) ∈ A} x_{jms} ≤ 1     ∀ m ∈ MACHINE, s ∈ SHIFT

model two_machines ≔ ShiftAssignment solved by BranchAndBound
  where JOB = {j1, j2, j3},  MACHINE = {m1, m2},  SHIFT = {day, night},
        A = {(j1,m1,day), (j1,m2,night), (j2,m1,day), (j2,m1,night), (j3,m2,night), (j3,m2,day)},
        c = (10, 6, 7, 9, 5, 8)
```

**A sparse matrix** (M7) is an array over a set of pairs: with `E ⊆ I × J`, `K ∈ ℝ^E` is a matrix with a row for each member
of I and a column for each of J, whose element is 0 at every pair that is not in E. There is no other form to learn, and
nothing of the size I × J is ever made.

```
definition Grid "A network of conductances" : LinearAlgebra, Analysis
  let V be a set                       % nodes
  let E ⊆ V × V                        % pairs with a conductance, the diagonal too
  let K ∈ ℝ^E,  b ∈ ℝ^V
  x ≔ K \ b                            % x ∈ ℝ^V
```

- `K \ b` is the `TtTensorSolve` of 8.4 with the tuple set as `TotIndex`; b is over I, or over I and other columns,
  and the result over J. I and J have as many members (`M004`, `E014` at the run). It is solved by a sparse LU with
  partial pivoting and an order of the columns that keeps it sparse (faer, only on `MmsmFaer`).
- A pair given twice is an error, as for any tuple set: nothing is added up. An element of E that is 0 is a 0 like the
  others and changes only the time. The order of the pairs does not matter.
- A matrix with an empty row or column, or with rows that depend on each other, is singular (`E023`, with the limit
  said in 8.4); one that is only ill-conditioned is said in the messages.

**A matrix or a tensor of the database kept sparse.** A `Matrix` or a `Tensor` that a service or a person writes, not
the text, says how its elements are kept; nothing is read sparse unless it says so:

- `matrixTypeEnumId="MtSparse"` on the `Matrix`, `tensorTypeEnumId="TtSparse"` on the `Tensor`: the records
  (`MatrixComponent`, `TensorElement`) are the elements that are not 0, and an element without a record is 0, `false`
  in 𝔹, 0 + 0i for a complex. A sparse matrix without records is the zero matrix of its `rows` and `cols`; a sparse
  tensor without records the zero tensor of its `shape`. The elements may come in any order. Over ℝ, ℤ, ℂ and 𝔹 alike.
- Another type, or none: every element has its record, and one without is `E015`, as for the matrices the text writes
  (`MtDense`). `matrixTypeEnumId` says how the elements are kept, and only that: whether a matrix is symmetric or
  positive definite is not declared, the operations that need it check it (`E023`).
- In both: an element given twice, an index outside the size, negative or not a whole number, a `TensorElementIndex`
  that does not cover the axes of its tensor or does not give its `linearIndex`, an `nnz` other than the number of
  records of a sparse tensor: `E047`. An element with a record and no `realValue` (a symbolic component) is not a 0: it
  has no value (`E015`).
- A sparse tensor keeps its elements in `TensorElement` (`storageTypeEnumId` `TstRowElement` or none). The forms that
  keep them in one field (`TstSparseCOO`, `TstSparseCSR`, `TstSparseCSC`, `TstSparseBSR`, `TstSparseBSC`,
  `TstSparseNested`) are not read, nor a `fillValueReal` other than 0 or a `fillValueSymbolic`: `E047`, not a value
  guessed.
- The engines receive every element: a sparse record saves rows of the database, not memory in the run, which
  `max-tensor-bytes` bounds before anything is made (8.6). A matrix that stays sparse in the run is the form above,
  `K ∈ ℝ^E`. `run#Transformation` (11.6) writes into a sparse record only its elements that are not 0.
- Changing a record from one form to the other, or taking away one of its records, changes the computational identity of
  the model (11.2): the results of the runs before are not read again (`E031`).
- K x is a sum over the pairs, `Σ_{j : (i, j) ∈ E} K_{ij} x_j`, in a constraint or an expression over i. `K⁻¹`, `K†` and the
  decompositions are of dense matrices.
- The memory is that of the pairs and of the factors. For a matrix in bands it grows as the number of rows; a matrix whose
  factors fill can still take much more than its elements.

**Records.** No entity changes.
- The tuple set is a sparse `Tensor` `<Def>_E` (`symbol`, `rank` = the number of sets, `dataTypeEnumId="DtInt64"`,
  `purposeEnumId="TpTupleSet"`, new in the seed) with one `TensorAxis` per set (`TatSparse`, `TapIndexSet`, the set as
  in 8.3). Each tuple is a `TensorElement` `TctSparse` whose `realValue` is its position in the list, from 1, with a
  `TensorElementIndex` per axis, the 0-based position of the member in its set; `nnz` is the number of tuples. A
  combination without an element is not in the set. `linearIndex` is the row-major position among all the combinations,
  as for any element; the position in `realValue` keeps the order of the data, which `linearIndex` does not.
- A model's tuples, those of its `where` or the definition's fixed ones, are a `Tensor` `<model>_E` with
  `parentTensorId` the definition's, linked by a `MathModelData` `MmdpIndexSet` after its other sets (8.6). When a run gives other members to a set, the stored tuples are read by
  the names of their members, not by their positions.
- An array over `E` is a `Tensor` with one axis for it: `TapIndexSet`, `label="E"`, and in its indexing system a
  `CsatTuples` axis with `tupleTensorId="<Def>_E"`; in the arrays of a model, `<model>_E`, as for the sets.
- `Σ_{(i, j) ∈ E}` is `TtVectorDot` or `TtTensorSum` as for any set (8.4). `Σ_{j : (i, j) ∈ E} e` is `TtTupleSum`, new in
  the seed: `e` as `TotSingle`, the tuple set as `TotIndex`, and one `TotParameter` `TupleAxis` per index that stays,
  in the order of the result's axes, 0-based. Data over the sets read at the tuples (`u_i`) are `TtTupleSelect`, with the
  same roles: each `TupleAxis` is the component of the tuple that gives the position on one of the first axes of `TotSingle`;
  the result has one axis for the tuples in their place, then the other axes.

**Engines.** The reference executor, Clarabel, HiGHS, SCIP, argmin and Pumpkin run them; the others refuse them
(`E013`). The members and the tuples that a run gives reach the engines of the worker too (`docs/Worker.md`).

The models of the corpus are `shortest_path.math`, `shift_assignment.math` and `route_transport.math` (a tuple set with fixed
tuples, data over the sets read at the tuples).

**Not in this version:** `Π` over a tuple set, a condition other than membership, operations between tuple sets (`E ∪ F`),
a tuple set as one of the sets of another, and a block `∀ (i, j) ∈ E:`.

### 8.11 Functions and their derivatives

```
definition Potential "A function, its value at a point, its derivatives" : LinearAlgebra, Analysis

  let x ∈ [0, 1],  y ∈ ℝ
  f(x)    ≔ x² sin(x)
  g(x, y) ≔ x² y + e^{x y}

  a ≔ 3 f(0.5)             % the value of f at a point
  f₁(x) ≔ df/dx            % = f'(x) = ∂f/∂x
  f₂(x) ≔ d²f/dx²          % = f''(x)
  gₓ(x, y)  ≔ ∂g/∂x
  g_xy(x, y) ≔ ∂²g/∂x∂y
  v ≔ f'(0.5)              % the derivative at a point
```

**Functions.** `f(x, y) ≔ e` declares a function whose variables `x`, `y` are symbols declared before. Its rule may use
any other symbol of the definition; a variable keeps its meaning of symbol outside the rule.
- `f(a, b)` is the value of `f` with `a` for `x` and `b` for `y`: as many arguments as variables (`M033`). An argument
  has the shape of its variable (`M004`). A function of scalars alone (every symbol of its rule is a scalar, and every
  function it uses is of scalars alone) is also applied element by element: `f(v)` with `v ∈ ℝ^J` is a vector over `J`,
  and `Σ_{j∈J} f(v_j)` the sum of its elements.
- `f(x, y)` with its own variables in their order is the rule itself: `h(x) ≔ 2 f(x)` reads the same `x`.

**Derivatives.** Of a declared function, with respect to one of its variables, a scalar:

| Written | Is | For |
| --- | --- | --- |
| `df/dx`, `d²f/dx²`, `d³f/dx³`, … | the derivative of each order | functions of one variable |
| `f'(x)`, `f''(x)`, `f'''(x)`, `f'(0.5)` | the same, at the point in parentheses | functions of one variable |
| `ẋ(t)`, `ẋ(0)`, `ẍ(t)` | the same, for a function `x(t) ≔ …` | functions of one variable |
| `∂g/∂x`, `∂²g/∂x²`, `∂²g/∂x∂y`, `∂³g/∂x²∂y` | the partial derivatives | any number of variables |

- `df/dx` and `∂g/∂x` are at the variables themselves: at another point they need a name (`gₓ(x, y) ≔ ∂g/∂x`, then
  `gₓ(1, 2)`).
- **The letter `d`.** `df/dx` is a derivative when `f` is a declared function, `x` its variable, and neither `df` nor
  `dx` is declared (they would be the two sides of an ordinary quotient). When `d` is declared too, `df/dx` is refused
  (`M033`): write `∂f/∂x` or `f'(x)`.
- **The apostrophe.** `f'(x)` is a derivative when `f` is a declared function; with `A` a value, `A'(B)` is `Aᵀ B`. The
  transpose of a function's value is written with `ᵀ`. `f'` without its point is `M033`, but for `h ≔ f'` alone, which
  declares the function `h` with the variables of `f`.
- `∂u/∂t` of an unknown of an equation stays its time derivative (8.4, 8.8); `∂u/∂x` with `u` a value is `M033`.
- The order is any up to 170, counted through the functions: the derivative of `f₂(x) ≔ f''(x)` is of order 3. Above it
  the factorial of the order is not an `f64`, and the derivative is `M033`. A high derivative is written in one step
  (`d⁸f/dx⁸`) rather than as eight functions, each the derivative of the one before (`docs/Providers.md`, Orders): a
  run carries at most `moqui-math@derivative-coefficients` coefficients per value, and refuses the derivative above.
  A function `implemented by` a content has no rule to derive (`M033`).
- The derivatives are exact, computed by automatic differentiation when the model runs: no symbolic result is written
  and no finite difference is taken. Where an operation has no derivative at the point, its value is the one of
  `docs/Providers.md` (0 for `|x|` at 0, and for a step).

**Derivatives with respect to an array** (M8). With x ∈ ℝ^n a variable of `f`, of any shape or a scalar:

| Written | Type | Value | Shape |
| --- | --- | --- | --- |
| `gradient(f, x)`, `∇f` | `TtGradient` | ∂f/∂xᵢ, f a scalar | that of x |
| `jacobian(f, x)` | `TtJacobian` | Jᵢⱼ = ∂fᵢ/∂xⱼ | the axes of f, then those of x |
| `hessian(f, x)` | `TtHessian` | Hᵢⱼ = ∂²f/∂xᵢ∂xⱼ, f a scalar | the axes of x twice |
| `jvp(f, x, v)` | `TtJvp` | J v, v of the shape of x | that of f |
| `vjp(f, x, w)` | `TtVjp` | Jᵀ w, w of the shape of f | that of x |

- They are at the variables themselves, as `df/dx`; at another point they need a name: `G(x) ≔ gradient(f, x)`, then `G(p)`.
  `∇f` is for a function of one variable, and `∇f(p)` is its gradient at p; of several numbers, `∇f` is the vector of the partial
  derivatives. `∇u` of the unknown of an equation stays the
  operator of 8.8.
- The other variables of `f` are held. The first two arguments are names: a declared function and one of its variables (`M033`).
  A declared function with one of these names takes its place.
- The order of derivation is 1, and 2 for `hessian`; it counts as above when functions derive each other.
- A `jvp`, a `gradient` or a `vjp` costs about as much as f whatever n is; a `jacobian` or a `hessian` as much again for each
  element of x (`docs/Providers.md`, Functions and their derivatives). `J v` and `Jᵀ w` never make J.

**Records.**
- A function is its rule, a `Transformation` with a `TotFormalVariable` per variable (8.4).
- The value of a function is a `TtFunctionValue`: `TotSingle` the function's transformation, then for each variable, in
  order, `TotVariable` the variable's record and `TotArgument` its value.
- A derivative is a `TtDerivative`: `TotSingle` the function's transformation, then a `TotVariable` per order of
  derivation (`∂²g/∂x∂y` has two, `x` then `y`). At a point it is the `TotSingle` of a `TtFunctionValue`.
- `TtGradient`, `TtJacobian`, `TtHessian`, `TtJvp` and `TtVjp` of a function: `TotSingle` the function's transformation,
  `TotVariable` the variable, and for the last two `TotArgument` the array v or w. At a point each is the `TotSingle` of a
  `TtFunctionValue`, as a derivative is.
- `f(x, y)` with its own variables adds no record: the operand is the function's transformation.
- `b ≔ s`, a right side that is a name or a number alone, is a `TtFunctionValue` with that operand as `TotSingle` and no
  variable.

**Runs.** A function is an output like any other symbol, when its variables have a value (a `where` or the `inputs`);
at a list of points it is applied to a vector, `y ≔ f(v)`. In a run that names no outputs, a function with a variable without a value is left out.
A derivative inside a problem that an engine derives by itself (the gradient of argmin, the Jacobian of an implicit
method of diffsol) adds to the order: there a first derivative is allowed, a second one is `E013`. In a linear or
quadratic problem the argument of a function may hold the unknowns (its rule is read through), the point of a derivative
may not.

### 8.12 Integrals over an interval

```
definition Areas "Definite integrals" : LinearAlgebra, Analysis

  let x, y, t ∈ ℝ,  a ∈ ℝ₊
  f(t) ≔ e^{−t²}

  A ≔ ∫_0^π sin(x) dx                              % 2
  B ≔ ∫_0^1 ∫_0^y x y dx dy                        % the inner limits read the outer variable
  C ≔ ∫_0^∞ f(t) dt                                % √π/2
  F(y) ≔ ∫_0^y f(t) dt                             % a function: F'(y) is f(y)
  D ≔ ∫_0^1 √x dx; tol = 10⁻¹², subdivisions = 80
```

**Form.** `∫_a^b e dx` (ASCII `integral_0^1 x^2 dx`) is the integral of the scalar `e` over `x` from `a` to `b`. A limit is a
number or a symbol, or any expression in braces (`∫_{a + 1}^{2 a}`), also a number with its unit (`∫_0^{10 s}`); `∞`, `+∞` and `−∞` (ASCII `inf`, `-inf`) are written
only there (`M034`). An integral is definite: `∫ f(x) dx` without limits is `M034`.
- The integrand goes up to its differential, one word `d` and the name of the variable: after an `∫` it is the
  differential, also when a symbol `d` is declared. A word beginning with `d` followed by another factor is a factor of
  the integrand. Of nested integrals the innermost differential closes the innermost integral.
- **The variable** is a declared scalar (`M003`). Inside the integrand it is the variable of integration, as an argument
  inside its function (8.11); outside, and in the limits, the symbol keeps its meaning. A variable bound by an integral
  around this one, or by the function being defined, is not bound again (`M034`): `F(x) ≔ ∫_0^x f(t) dt`.
- An integrand that does not read its variable but holds a function at its own variable, `∫_0^1 f(t) dx`, is a wrong
  differential (`M034`). A constant integrand is right: `∫_0^1 ∫_0^y 1 dx dy` is an area.
- The limits and the integrand are scalars (`M004`); a limit with a unit has the one of the variable (`M008`).
- After the differential, `; tol = …, tolAbs = …, subdivisions = …` sets how it is computed. On nested integrals they hold
  for each one that has none of its own.

**Record.** `TtIntegral`: the integrand as `TotSingle`, the variable as `TotVariable`, the limits as `TotLowerLimit` and
`TotUpperLimit`, then the options as `TotParameter` (`IntegralTolRel`, `IntegralTolAbs`, `IntegralSubdivisions`). An infinite
limit is a `Parameter` of `PdGenericDecimal` with `symbolicValue` `+∞` or `−∞` and no `numericValue`.

**Run.** In a definition of equations `ẋ = …`, an integral over the independent variable is integrated with the states
(8.6). Every other one is computed by adaptive Gauss–Kronrod quadrature (7 and 15 points):
- The interval with the largest estimated error is halved until, with I the value, the error is at most
  `max(tolAbs, tol · |I|)`. Nothing is asked below the rounding of the sum, 50 ε ∫|e|. The defaults are in the seed.
- When `subdivisions` intervals are not enough, or the integrand has no finite value at a point, the run fails with
  `E025`: the message gives the value reached and its estimated error. A value that did not converge is never a result.
- With an infinite limit the variable is `x = a + u/(1 − u)`, `u ∈ [0, 1]` (`x = b − u/(1 − u)` from −∞); from −∞ to ∞ it is
  split at 0.
- The derivative of an integral (8.11, or taken by an engine) is the one of its quadrature, with respect to what the
  integrand and the limits read. In a linear, quadratic or constraint model an integral is a number of the data: one
  that reads an unknown is `E013`.

### 8.13 Sums and products over whole numbers

```
definition Sums "Sums of a book" : LinearAlgebra, Analysis

  let x, y ∈ ℝ^3,  n ∈ ℕ
  B ≔ Σ_{k=1}^n 1/k²
  d ≔ Σ_{i=1}^3 x_i y_i
  q ≔ Σ_{i=1}^3 Σ_{j=1}^3 (x_i − x_j)²
  W ≔ Π_{k=1}^{100} 4k²/(4k² − 1)
  s ≔ Σ_{i=1}^2 (x_i y_{i+1} − x_{i+1} y_i)
```

- `Σ_{k=a}^b e` adds the values of `e` for k = a, a + 1, …, b; `Π` multiplies them. A limit is a number, a name, or an
  expression in braces. The limits are computed at the run: whole numbers (`E014`), and where b < a the sum is 0 and the
  product 1. `∞` is not a limit (`M034`): the rest after a finite b is for the author to judge.
- Inside `e`, `k` is a number: `1/k`, `x^k` and `(−1)^k` read it, and `x_k`, `x_{k+1}`, `x[2k]` are elements, with positions from 1 (D12).
  `a_{ij}` of a matrix takes both its indices from such sums. Outside, a symbol with the same name keeps its meaning. `k` needs no declaration; a name that is a set, or an
  index over a set in the same definition, cannot be one (`M018`). A sum inside another may have the same `k`: it is its own.
- `e` may be a vector or a matrix for `Σ` (all the terms of one shape), and is a number for `Π`.
- It reaches, as every `Σ`, over the product that follows: `Σ_{k=1}^n 1/k − ln n` is the sum minus the logarithm.
- The record is `TtRangeSum` or `TtRangeProd`: `e` as `TotSingle`, the variable as `TotVariable`, the limits as
  `TotLowerLimit` and `TotUpperLimit`. `max_i e`, `min_i e` (2.5) are `TtRangeMax`, `TtRangeMin` with the same operands, and
  `max{e : a ≤ x ≤ b}`, `min{…}` over an interval `TtIntervalMax`, `TtIntervalMin`, `x` the variable. The derivative is that of the terms; unknowns stand in `e`, not in the limits. The sum over a set (`Σ_{j∈J}`)
  remains the one for data with named members, and the faster: here `e` is computed once for each k.

### 8.14 Training

A network, or any model with many coefficients, is trained by minimizing a loss. It is written as every minimum (8.5):
the coefficients are the unknowns, the loss is the objective. `solved by LibTorchTraining` finds them with the gradient
of LibTorch and the steps of an optimizer.

```
definition Net "Two layers and the probability of a class" : DeepLearningModel, Training

  let N, B, H, C be sets
  let X ∈ ℝ^{N×B},  Y ∈ ℝ^{N×C}                     % Y is 1 in the class of the row, 0 elsewhere
  let U₀ ∈ ℝ^{B×H},  V₀ ∈ ℝ^{H×C}
  score ≔ ReLU(X U + u) V + v
  min_{U ∈ ℝ^{B×H}, u ∈ ℝ^H, V ∈ ℝ^{H×C}, v ∈ ℝ^C}  cross_entropy(score, Y)

model net ≔ Net solved by LibTorchTraining over N with EngineLearningRate = 0.01, EngineEpochs = 50, EngineBatchSize = 32
  starting from U = U₀, V = V₀
```

- **The examples, `over N`.** `N` is the set of the examples. An epoch takes all its members once, in batches of
  `EngineBatchSize`; the last batch holds what is left. Each batch is one step: the loss and its gradient are those of
  the model with the batch in the place of `N`, so every datum with an axis over `N` is cut to it. A mean over `N` is
  then the mean over the batch; a sum is the sum over the batch, and its size follows that of the batch.
  Without `over` every step takes all the data, and a step is an epoch.
  A mean or a variance of the data over `N` in the model is the batch's too: standardize the columns in a model of its own,
  as 11.8 does. An element at a fixed member of `N` is `E005`.
- **Their order.** Each epoch takes the members in a new order, drawn by LibTorch from `EngineSeed`, the one
  `torch.manual_seed(seed)` and one `torch.randperm` an epoch give. `LibTorchShuffle = 0` keeps the order of the data.
- **The loss** is a function of 8.4 (`mse_loss`, `l1_loss`, `cross_entropy`, `binary_cross_entropy_with_logits`) or any formula: a
  penalty of the coefficients, `cross_entropy(score, Y) + λ sum(U ⊙ U)`, is written as it reads.
- **Dropout.** `score ≔ Dropout(ReLU(X U + u); p = 0.2) V + v` drops elements at each step. The draws follow those of the order of the examples in the
  generator of `EngineSeed`, in the order in which the model is computed. A name that is read twice (`h ≔ Dropout(…)`) is drawn once a step.
- **The optimizer** is `LibTorchOptimizer`: `Adam` (the default), `AdamW` or `Sgd`, those of LibTorch. They read
  `EngineLearningRate` and `EngineWeightDecay`; Adam and AdamW `EngineBeta1`, `EngineBeta2`, `EngineEps`; Sgd
  `LibTorchMomentum`.
- **The learning rate over the epochs** is `LibTorchLrSchedule`. With η = `EngineLearningRate`, E = `EngineEpochs` and the
  epochs e = 1 … E, every step of epoch e takes η_e:

  | `LibTorchLrSchedule` | η_e | PyTorch, one `scheduler.step()` after each epoch |
  | --- | --- | --- |
  | `Constant` (the default) | η | no scheduler |
  | `Step` | η γ^⌊(e − 1)/s⌋ | `StepLR(step_size = s, gamma = γ)` |
  | `Exponential` | η γ^(e − 1) | `ExponentialLR(gamma = γ)` |
  | `Cosine` | η_min + (η − η_min)(1 + cos(π (e − 1)/E))/2 | `CosineAnnealingLR(T_max = E, eta_min = η_min)` |
  | `Plateau` | η, times γ after more than p epochs whose loss is not below (1 − θ) times the least so far, never below η_min | `ReduceLROnPlateau(factor = γ, patience = p, threshold = θ, cooldown = c, min_lr = η_min)`, `step(loss)` after each epoch |
  | `OneCycle` | by step: from η/d up to η in the first fraction f of the steps, then down to η/(d d_f), each half a cosine | `OneCycleLR(max_lr = η, total_steps = E × steps of an epoch, pct_start = f, div_factor = d, final_div_factor = d_f)`, `step()` after each step |

  s is `LibTorchLrStepSize` (1), γ `LibTorchLrGamma` (0.1), η_min `LibTorchLrMin` (0). A setting that the chosen schedule does not read
  is left as it is. The moments of Adam and the momentum of Sgd do not start again when the rate changes.
  - `Plateau` reads the loss on all the data after each epoch, that of the curve, and counts p = `LibTorchLrPatience` (10)
    epochs, θ = `LibTorchLrThreshold` (1e-4), and after a cut rests c = `LibTorchLrCooldown` (0) epochs, whose losses do not
    count. A cut smaller than 1e-8 is not made, as in PyTorch.
  - `OneCycle` changes the rate at every step, numbered k = 0 … K − 1 over all the epochs: up to the step f K − 1 the rate
    goes from η/d to η, after it from η to η/(d d_f), as `η_end + (η_start − η_end)(1 + cos(π t))/2`, t the fraction of the
    part gone. f is `LibTorchLrPctStart` (0.3), d `LibTorchLrDivFactor` (25), d_f `LibTorchLrFinalDivFactor` (1e4).
    The momentum goes the other way, from m_max = `LibTorchMaxMomentum` (0.95) down to m_min = `LibTorchBaseMomentum`
    (0.85) and back, by the same cosines: the β₁ of Adam and AdamW, the momentum of Sgd, in the place of `EngineBeta1` and
    `LibTorchMomentum`; `LibTorchCycleMomentum = 0` leaves them as they are. This is PyTorch's default of two parts and
    cosines, `cycle_momentum = True`.
  - In the curve, η_e is the rate of the last step of epoch e.
- **Clipping.** Before each step the gradient is held: with `LibTorchClipValue` = v > 0 each element within [−v, v], as
  `clip_grad_value_`; then with `LibTorchClipNorm` = g > 0 all of it, as one vector, to a norm of at most g, times
  g/(‖∇‖ + 10⁻⁶) when that is below 1, as `clip_grad_norm_`. 0, the default of both, holds nothing.
- **The start.** `starting from U = U₀` gives an unknown the value of a symbol of its shape: an input, a datum of the
  model, or one that is computed (`U₀ ≔ random(seed; distribution = normal(0, 0.1), shape = (4, 8))`). A number is the
  value of every element. An unknown that is not named starts from 0, as for every engine (8.6), and the messages of the
  run name it: the layers of a network that all start from 0 stay equal to one another. The symbol is computed once, by the
  reference executor, and it reads no unknown. This start is for the unknowns of every engine, not for the
  states of `ẋ = …` (`M037`).
- **To go on with a training**, take the start from the earlier run (11.8): `U₀: { mathModelRunId: "…", symbol: "U" }`.
  The moments of Adam and the momentum start again from 0.
- **The result** is the unknowns after the last epoch, `objective`, the loss on all the data with them, and the computed
  symbols asked for, with the same coefficients. The status is `Solved`: all the epochs were made, as for a method that
  always makes all its moves, and it does not say that the loss is at its minimum. The messages give epochs, steps, and
  the loss before and after. Judge the model on rows that did not train it (11.8).
- **The curve.** After each epoch the loss is computed again on all the data, without dropout, as `objective` is: the loss
  of the coefficients the epoch ends with, not the mean of the losses of its batches. That pass holds all the data at
  once, as `objective` does, and keeps no graph of the derivative. It is not split in batches: that is right only for
  a loss that is a sum or a mean over independent examples, which the language does not yet tell apart. In a training
  of Candle in batches its memory is estimated before the first step, from the same pass on one batch scaled to all
  the examples (the coefficients and the data without an axis of examples counted once), and beyond `max-tensor-bytes`
  the run is refused (`E013`). A recorded run keeps it as an
  `ApproximatedFunction` (`purposeEnumId` `AfpTrainingCurve`), linked as its outputs are: a `MathModelData` of the model with
  `generatedByRunId` the run, `dataTypeEnumId` `MmdtApproxFunc`, `purposeEnumId` `MmdpModelOutputs`, and
  `MathModelRun.approximatedFunctionId` names it. One sample
  for each epoch, whose vector is (e, the loss after epoch e, η_e). Its last loss is `objective`. Another model reads it
  as any sampled function (the `inputs` of 10): `{approximatedFunctionId: "…", part: "values"}` is the matrix of the losses and the
  rates, one row an epoch, and `part: "abscissas"` the epochs. A run that is not recorded gives no curve.
- **What it does not take.** A constraint, or a bound of an unknown (`E013`): write the bound in the mathematics
  (`σ = e^s`) or in the loss. An unknown in ℤ or 𝔹 (`E013`). A loss on which an unknown has no effect through
  operations that have a gradient, and a loss that is not finite at a step, are `E032`, with the epoch: nothing is given back.
- **Records.** `over N` is a `MathModelData` of the model with `indexEnumTypeId` = the set and `purposeEnumId` =
  `MmdpTrainingData`. `U = U₀` is the component of `<model>_InitialPoint` with `symbolicValue` `U₀`. The optimizer and its
  numbers are engine settings (8.6). Nothing of it is in the definition: the same loss can be solved by another engine.
- `over` with another method, with a name that is not a set of the definition, or with a set that is no axis of its
  data, is `M037`.

### 8.15 Partial differential equations: weak forms on a mesh

An equation of a field on a domain is written as a book on finite elements writes it: the domain, its mesh, the space of the
functions that are polynomials on each cell, and the weak form for every test function. `solved by Fem` finds the field.

```
definition HeatedPlate "Heat in a plate: a source inside, a flux from one side, the others at zero" : PDEs, Analysis

  let r ∈ ℕ,  k, q ∈ ℝ
  let Ω = [0, 1] × [0, 2],  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; cells = (r, 2 r))
  let V = P₂(𝓣),  u ∈ V
  let Γ_q = {(x, y) ∈ ∂Ω : x = 1},  Γ_0 = {(x, y) ∈ ∂Ω : x = 0 ∨ y = 0 ∨ y = 2}
  f(x, y) ≔ 10 sin(π x)

  ∫_Ω k ∇u·∇v = ∫_Ω f v + ∫_{Γ_q} q v   ∀ v ∈ V
  u = 0 on Γ_0

  c ≔ u(0.5, 1)                                  % the temperature at a point
  Φ ≔ ∫_{Γ_0} k ∇u·n                             % the heat that leaves
  X ≔ nodes(V)                                   % where the values of u are

model plate ≔ HeatedPlate solved by Fem
  where r = 16, k = 2, q = 5
```

**The domain and its mesh.**

| Written | Is |
| --- | --- |
| `let Ω = [a, b]`, `[a, b] × [c, d]`, `[a, b] × [c, d] × [e, f]` | an interval, a rectangle, a box; an end is a number or the name of a scalar |
| `let (x, y) ∈ Ω`, `let x ∈ Ω` in one dimension | the coordinates of a point of Ω, for functions and integrands |
| `𝓣 = segments(Ω; cells = a)` | a equal segments |
| `𝓣 = triangles(Ω; cells = (a, b))` | a × b equal rectangles, each cut in two triangles by the diagonal from its lowest corner to its highest |
| `𝓣 = tetrahedra(Ω; cells = (a, b, c))` | a × b × c equal boxes, each cut in the six tetrahedra around that diagonal |
| `Ω = polygon((0, 0), (2, 0), (2, 1), (0, 2))` | the inside of a polygon, from its corners in order; `polygon(X)` with `X ∈ ℝ^{N×2}` its corners as data |
| `D = disk((a, b), R)` | the disk of centre (a, b) and radius R |
| `Ω = [0, 4] × [0, 1] ∖ D` | a rectangle, a polygon or a disk without others inside it: its holes. `∖ D ∖ E` and `∖ (D ∪ E)` are the same |
| `𝓣 = triangles(Ω; size = h)` | triangles of any domain of the plane, none larger than an equilateral one of side h |
| `Ω = S × [a, b]` | a solid of a domain S of the plane, rectangle, polygon or disk with or without holes, from height a to b: a plate with holes, a bar of any section |
| `𝓣 = tetrahedra(Ω; size = h)` | of such a solid: the triangles of S with `size = h`, in ⌈(b − a)/h⌉ equal layers, each prism cut in three tetrahedra |
| `Ω = mesh(X, C)` | a mesh given by data: `X ∈ ℝ^{N×d}` the points, `C ∈ ℤ^{M×(d+1)}` the points of each cell, counted from 1. It is a domain and its mesh at once: `V = P₁(Ω)` |

- A number of cells is a number, or a product of a number and a scalar (`2 r`; not `2 m`, which is two metres, nor `2 n`, since `n` is the normal). A definition has one mesh.
- `V = P₁(𝓣)`, `V = P₂(𝓣)` are the continuous functions that are polynomials of degree 1 or 2 on each cell; `P₁(𝓣)^2` those with 2
  components. `let u, w ∈ V` are functions of the space (*fields*).
- `size` is a number, a scalar or a product of the two. The triangles are a constrained Delaunay triangulation, refined where the area is too large or an angle is below 25°
  (corners of the domain that are narrower stay). The same domain and size give the same mesh. A circle is the polygon with its corners on it and sides
  not longer than h, sixteen or more: its area is short by a part in h². A hole is inside the domain and touches neither its boundary nor another hole (`E033`).
- A solid `S × [a, b]` has the coordinates `(x, y, z) ∈ Ω`, z along the height. A prism is cut so that each of its three sides
  has the diagonal from its vertex that comes first in the numbering of the points, the vertices of the triangles of S layer
  after layer: two prisms then cut the side they share alike, and the tetrahedra fill the solid with no gap. With
  `S = Q ∖ D`, `∂D` is the side of the hole along the height and `∂Q` the outer one; the bottom and the top are
  `{(x, y, z) ∈ ∂Ω : z = a}` and `z = b`. A solid that is not a domain of the plane drawn along a height is a mesh by data.
- `∂Ω` is the boundary: the sides of one cell only. With `Ω = Q ∖ D`, `∂D` is the part around the hole and `∂Q` the outer one. `Γ = {(x, y) ∈ ∂Ω : c}` is a part of it: the sides whose vertices and centre all satisfy `c`.
  An equality in `c` holds within `FemBoundaryTolerance` (10⁻⁸) of the size of the mesh, for points of a file.

**The form.** `∫_Ω e` and `∫_{Γ} e` are integrals over the domain and over a part of its boundary (`∫_{∂Ω}`: all of it). They hold a
product: `∫_Ω a b + ∫_Ω c`. A sum goes in parentheses, or before a measure (`dx`, ` dA`, ` dV`, `dΩ`, and `ds`, ` dS`, `dΓ` on a boundary):
`∫_Ω (a + b)` and `∫_Ω a + b dx` are the same. Under them:

- `u` is the value of the field at the point, `∇u` its gradient: `(∂u/∂x, ∂u/∂y)`, and for a field with components the matrix with
  `∂uᵢ/∂xⱼ` in row i and column j. `∇·u` is its trace and `∂u/∂x` the derivative of a field without components.
- `A : B` is `Σᵢⱼ Aᵢⱼ Bᵢⱼ`.
- `f` alone, a function of the coordinates, is `f(x, y)`.
- `n`, when the definition has no symbol of that name, is the outward unit normal of a boundary.
- A function of a field is written out where it is used: with `w ∈ V`, `ε(w) ≔ (∇w + (∇w)ᵀ)/2` makes `ε(u) : ε(v)` readable.
- `∇²u` is not a value of a function of these spaces (`M038`): integrate by parts, as the weak form does.

**The equation.** `… = … ∀ v ∈ V` holds for each v of V that is 0 where u is given. Every term has v, or its gradient, once. More test functions, `∀ v ∈ V, q ∈ Q`, or more
equations, make a system with an unknown for each: a fluid with its pressure (P₂ and P₁). An unknown pairs with the test function of the same space, in
order.

**Equations that are not linear.** The unknowns may stand in a term in any way that has a derivative: a product of fields
(`∫_Ω u² v`, `∫_Ω (1 + u²) ∇u·∇v`), a power, a function (`e^u`, `√(1 + ∇u·∇u)`), a division by them. The test function stays
linear: once in each term, as a factor, never inside a function, a power or a denominator (`E033`).
- The fields are found by Newton's method. The first values u₀ are those given on the boundary, and 0 elsewhere. Each step
  solves the equation made linear at uₖ, with its derivative computed exactly from the form, for a correction δ that is 0 where
  u is given, and uₖ₊₁ = uₖ + λ δ. λ is 1, or half of it as long as the residual, the square root of the sum of the squares of
  the equations at the values that are not given, does not fall to (1 − 10⁻⁴ λ) times the one at uₖ (a line search, as
  PETSc's): from a start far from the solution a whole step can make it worse. After 20 halvings without it, the step is `E034`.
- It stops when max |δ| ≤ `FemNewtonTolerance` (10⁻¹⁰) · max(1, max |uₖ₊₁|). Not reaching it within `FemNewtonSteps` (50)
  steps is `E034`, with the last correction in the message; so is a value that is not finite. Near a solution the correction is
  about the square of the one before, so a few steps are enough. The messages of the run say how many steps it took.
- A form that is linear is solved in one step, as before, without Newton.
- The integrals are sums over the points of the same rules as a linear form (How it is computed), which are not exact for a
  function that is not a polynomial: the error that they add falls as fast as that of the cells.
- In time (`∂u/∂t`), a form that is not linear is `E033`: not here yet.

**What is given.** `u = g on Γ`, with `g` a number, a function of the coordinates or a vector, sets the values of u at the nodes of Γ; `u₁ = 0 on Γ` one
component. Where two parts meet, the condition written last holds. What is not given is natural: the flux that the
form leaves on the boundary is zero. A datum on a side is that flux as the form reads it: integrating ∫ k ∇u·∇v by parts
leaves ∫_Γ k ∇u·n v, so `∫_{Γ_1} g v` on the right gives k ∇u·n = g there, with `n` outward. The heat that leaves is
its opposite, q = −k ∇u·n: on [0, 1] with u(0) = 0 and g = 1, u = x and q = −1; written g = −1, the same text gives
u = −x and q = +1 (checked in `crates/math-engines/tests/fem_notation.rs`). A field given in the `inputs`, by its values at the nodes (the `u` of another run, 11.8), is a datum and not an unknown.

**After it.** A definition reads the solution as any array: `u` alone is the vector of its values at the nodes (a matrix, a row for each node, when it has components), `max(u)` its largest.
- `u(a, b)` is its value at a point (with one argument and a field in it, `p (∇·v)`, it is a product); with vectors a and b of the same length, at each point. A point outside the mesh is `E033`.
- An integral outside an equation is a number: `E ≔ ½ ∫_Ω k ∇u·∇u`, `e ≔ √∫_Ω (u − g)²`.
- `nodes(V)` is the matrix of the coordinates of the nodes, a row each: the vertices, then for P₂ the midpoints of the edges. `cells(𝓣)` is
  the matrix of the vertices of each cell, counted from 1.

**Time.** With `let t ∈ [t₀, t₁]` a field changes with the time when its derivative `∂u/∂t` is in the weak form, and has its value at the start:

```
  let t ∈ [0, 0.5]
  ∫_Ω (∂u/∂t) v + ∫_Ω k ∇u·∇v = ∫_Ω f v   ∀ v ∈ V
  u = 0 on ∂Ω
  u = g at t = 0
```

- `∂²u/∂t²` is a wave or a body that moves: it asks for `∂u/∂t = w at t = 0` too. Higher derivatives are `E033`. The derivatives stand under an integral of the equation only.
- `t` is a number anywhere: in a source, in a value given on the boundary, in a coefficient. A function of the coordinates and of `t`, in that order, `f(x, y, t) ≔ …`, is `f` alone too.
- A field whose derivative is not in the equations, as the pressure of a fluid, follows the others at every time, and has no value at the start. It is less exact: its error
  falls as the step, the one of the others as its cube.
- `t = 0` after `at` is the start of the interval of `t`; the value is a number, a vector or a function of the coordinates. On a part of the boundary where u is given, that value holds from the start.
- The results are at `FemSampleCount` (21) times equally spaced, start and end included: `t` is their list, and `u` has a first axis for them, `u[i]` the values at the nodes at the time `t[i]`. What is computed from u or from t, `c ≔ u(0.5, 1)`, `E ≔ ∫_Ω u`, has one value for each time.
- The method is a diagonally implicit Runge–Kutta of order 3, stable for fields that decay fast (L-stable). Each step is done once whole and once in two halves: their difference is the error of the
  step, held under `FemTimeTolerance` (10⁻⁵) of the largest size (mean square over the nodes) that the field has had. The matrix is factored again only when the step or the coefficients change. The error of the cells is apart: it is that of a form without time.

**How it is computed.** Lagrange elements on straight cells. The integrals are the sums of Gauss–Jacobi rules exact for polynomials of degree 2p + `FemExtraDegree` (2), with p the degree
of the highest space: a form with constant or linear coefficients is integrated exactly. The system is solved by faer: the sparse Cholesky factor when it is
symmetric and positive definite, as for heat and elasticity, otherwise the sparse LU (8.10). One that is singular (no value given anywhere, or a condition beyond
1/ε) is `E023`; a pressure known but for a constant is one too: add `10⁻¹⁰ ∫_Ω p q`, or leave a side free. The error of u falls as h^{p+1}, with h the size of the cells, when the solution is smooth: solve with r cells and 2 r, and compare.

**Records.** No table is added.
- `Ω`, `𝓣` and the parts of the boundary are those of 8.8. The mesh is its generator, in `topology`: its cells are made at the run. With `size` it has the lines too:
  `{"generator":"triangles","domain":"Ω","outline":{"box":[["0","4"],["0","1"]]},"holes":[{"name":"D","disk":[1,0.5,"R"]}],"size":"h"}`, or `"polygon"` with
  the corners or the name of their matrix. A solid `S × [a, b]` is `"generator":"tetrahedra"` with the lines of S and
  `"height":["a","b"]`; its mesh is `MtTetrahedral`. `∂D` is a `MeshGroup` `<Def>_D_boundary` with that `groupName`; in the id of `u = 0 on ∂D`, `<Def>_u_u2202D`, `∂` is its code, as every
  character without letters for it.
- `V` is a `TtFunctionSpace` (`purposeEnumId` `TpFunctionSpace`) with the parameters `FemDegree` and, with components, `FemComponents`. A field is a
  `Vector`, or a `Matrix`, whose `MathModelData` has also the `transformationId` of its space; a test function has the purpose `MmdpTestFunction`.
- A coordinate is a `Parameter` with the purpose `MmdpCoordinate`, and its number in `sequenceNum` order.
- `∫_Ω e` is a `TtDomainIntegral` of e. On a part of the boundary, a `MathModelData` with the purpose `MmdpRegion` has its `transformationId`
  and the `meshGroupId`. The condition `c` of a part is a `TpPredicate` linked in the same way.
- Under it `u` is `TtFieldValue(u)`, `∇u` `TtFieldGradient(u)`, `n` `TtBoundaryNormal`; `u(a, b)` is `TtFieldValue(u, a, b)`.
- `u = g on Γ` is a `TtEquality` of u and g, linked with `MmdpBcDirichlet` and the `meshGroupId`; `u = g at t = 0` one linked with `MmdpInitialCondition`, `<Def>_u_start`, and `<Def>_u_rate_start`
  for `∂u/∂t = w at t = 0`, whose left side is `TtTimeDerivative(TtFieldValue(u))`, as `∂u/∂t` in a form.
- What does not fit is `M038`.

**Not here yet:** equations that are not linear in time, curved cells, solids that are neither a box nor a domain of the plane
along a height but by data, degrees above 2.

### 8.16 The oriented incidence of a mesh

*Decided on 26 December 2026 (NotationPlan N4, 6.1).* A mesh stored as records, `MeshKCell` and `MeshKCellIncidence`,
is an oriented cell complex: its cells of each dimension k and, for each k-cell, the (k−1)-cells of its boundary with a
sign. The matrices of that complex are given by the service `get#MeshMatrix` (docs/Meshes.md), and a definition reads
them as data: nothing here is new syntax, and no operator is of one discipline.

- **The sign.** `orientation` `Y` is +1: the lower cell agrees with the orientation that the higher cell induces on it;
  `N` is −1. For a segment from `u` to `v`, `N` at `u` and `Y` at `v`, ∂[u, v] = v − u; for a volume cell, `Y` at a face
  whose normal points out of it, the outward normal of finite volumes. An empty orientation is unknown, and refused
  where the oriented matrix is asked for, naming the pair of cells.
- **The matrices.** The boundary ∂_k has a row for each (k−1)-cell and a column for each k-cell, in the order of the
  ids; the coboundary δ_{k−1} = ∂_kᵀ is its transpose. An incidence whose lower cell is of another dimension than k − 1,
  or is not a cell of the mesh, is refused with the pair. A group of the mesh (`meshGroupId`) keeps its members and the
  incidences between two of them.
- **The identities they keep.** ∂_{k−1} ∂_k = 0, the boundary of a boundary is zero, and so δ_k δ_{k−1} = 0: the
  discrete forms of rot grad = 0 and div rot = 0. A complex where one incidence alone is reversed breaks them; a cell
  reversed in all its incidences keeps them.
- **The topology only.** The matrices hold before any physical problem: a face on the boundary needs no boundary
  condition to be a column of ∂. Whether every boundary face has its condition is checked by the formulation that needs
  it (8.15), not here.
- **A graph is a mesh of dimension 1.** For a directed edge from `u` to `v` the incidence of `get#GraphMatrix` is −1 at
  `u` and +1 at `v`: the boundary ∂_1 of the 1-cells, once the cells are matched to the vertices and edges
  (`MeshKCellVertex`, `MeshKCellEdge`) and their orders.
- **Size.** The matrix is kept as its elements, a few for each cell: `format=elements` gives them as `[row, column,
  value]` for any size, and the dense rows are made only when they fit in `max-tensor-bytes`, checked before.

A balance over finite volumes is then a formula over the matrix. With the coboundary B of two cells and three faces
(left boundary, internal, right boundary), rows (−1, 1, 0) and (0, −1, 1):

```
definition Balance "storage + outward flux − source, by cell" : LinearAlgebra
  let C, F be sets
  let B ∈ ℝ^{C×F}, q ∈ ℝ^F, m ∈ ℝ^C, s ∈ ℝ^C
  r ≔ m + B q − s
```

q = (2, 2, 2) gives B q = (0, 0); 2.25 on the internal face gives (0.25, −0.25), whose sum is still 0, so only the
balance of each cell sees it. Reversing the internal face's column and its flux together gives the same residuals;
reversing only the column gives (−4, 4).

### 8.17 Subsystems joined by physical laws (NotationPlan N5)

Two bodies that exchange heat through a junction are not a function and its caller: neither computes the other. Each
gives a law, and the junction gives what they share. The model is the equations of all of them, solved together:
the same one problem of 8.5, with no word of its own.

- **What a connection is.** The ends joined at a junction have one **potential**, the same name (the temperature `T`
  of the junction, read by every law that touches it), and their **flows** add up to 0, one balance per junction:
  `Q₁ + Q₂ + Q₃ = 0`. A flow is signed: here, what enters the junction is positive. A junction of three ends has
  that one balance, not one per pair: `Q₁ + Q₂ = 0` with `Q₂ + Q₃ = 0` says that each pair is balanced on its own,
  which is another physics and here has no solution.
- **Writing it.** The laws and the balance are equations of the unknowns, and nothing is chosen among the solutions:
  `find T, Q₁, Q₂ ∈ ℝ such that` then `Q₁ = G₁ (T₁ − T)`, `Q₂ = G₂ (T₂ − T)`, `Q₁ + Q₂ = 0` (8.5). With T₁ = 100,
  T₂ = 40, G₁ = 2, G₂ = 1 the junction is at T = 80, Q₁ = 40, Q₂ = −40, in one solve. `min_{T, Q₁, Q₂ ∈ ℝ} 0` with the
  same relations in `s.t.` gives the same point.
- **Reusable laws.** A law written once is a component (11.10) that gives its flow as a formula:
  `definition Conductor` with `let G, Ta, Tb ∈ ℝ` and `Q ≔ G (Ta − Tb)`. Each use binds its ends; binding the same
  name `T` to the end of two uses is the equal potential, and the balance is written by the model that joins them:
  `uses Conductor as c1, c2`, `c1: G = 2, Ta = 100, Tb = T`, `c2: G = 1, Ta = 40, Tb = T`, `Balance: c1.Q + c2.Q = 0`.
  A component gives formulas, not equations (11.10), so the balance stays where the junction is drawn.
- **Orientation.** A law written the other way round, `c1: Ta = T, Tb = 100`, gives the flow that leaves the
  junction; the balance then takes it with a minus, `−c1.Q + c2.Q = 0`, and the solution is the same. The order of
  the uses and of the equations changes nothing, and a balance written twice is the same balance.
- **Loops.** The laws and the balance read each other, `T` through the `Q`s and the `Q`s through `T`: an algebraic
  loop, legitimate because the equations are solved together. Formulas (`≔`) are not equations: each defines its
  name from names already there, so a loop of formulas (`Q ≔ G (100 − T)`, `T ≔ Q / G`) is `M003` at the first name
  read before its formula, with the reading to write it as equations. A component that uses itself, directly or
  through others, is `M039` with the chain (11.10).
- **What the solve says.** Laws that do not fix the unknowns, or contradict each other, are the engine's: with
  G₂ = −2 the two laws give 2 (100 − T) − 2 (40 − T) = 120 for the balance whatever T is, and the status is
  `Infeasible`. A system with as many equations as unknowns can still have no solution, or many: `find` gives one.
- **Not here.** A connector word that writes the potential and the balance from a declared interface: the
  equations above are what it would expand to, and it waits for examples that need it. Equations that are not
  linear in the unknowns: the same text, on an engine for them. Laws in time: 8.6 (`ẋ = …` with algebraic equations).

### 8.18 Finite sets, predicates and quantifiers (block B, review of 6ad12d3)

On paper a law of a finite structure is one line, `∀ a, b, c ∈ G: (a ⊕ b) ⊕ c = a ⊕ (b ⊕ c)`; in `finite_magma.math`
it is five lines of `unsqueeze`, `gather` and `¬any`. This section is how the line of the paper is read, and what
it becomes. Nothing here is a new record: every construct is translated to the arrays over sets (8.3, indexing
systems) and the operators every engine already runs (`TtAnd`, `TtOr`, `TtNot`, comparisons, `TtTensorAny`, sums,
gathers). The source line is kept as the `description` of the transformation that gives its value, so a model read
back says which law a value is; the records alone run it (no source is read again).

**The one idea: a subset is its characteristic function.** A subset B of a finite carrier A is the function
χ_B : A → 𝔹, true on the members of B: an array `𝔹^A` (a `Vector` over the indexing system of A). Every operation
of this section is then an operation on such arrays:

| Paper | Meaning | Array over the carrier |
|---|---|---|
| `B = {x ∈ A \| P(x)}` | comprehension over a finite domain | χ_B = P evaluated on every member of A |
| `x ∈ B`, `x ∉ B` (x bound in A) | membership | χ_B(x), ¬χ_B(x) |
| `B ∪ C`, `B ∩ C`, `B ∖ C` | union, intersection, difference | χ_B ∨ χ_C, χ_B ∧ χ_C, χ_B ∧ ¬χ_C |
| `B ⊆ C`, `B ⊂ C`, `B = C` | inclusion, strict, extensional equality | ¬any(χ_B ∧ ¬χ_C); and any(χ_C ∧ ¬χ_B); ¬any(χ_B ≠ χ_C) |
| `\|B\|` | cardinality | Σ 𝟙(χ_B) |
| `∀ x ∈ B: P(x)` | universal | ¬any(χ_B ∧ ¬P) |
| `∃ x ∈ B: P(x)` | existential | any(χ_B ∧ P) |
| `∃! x ∈ B: P(x)` | exactly one | Σ 𝟙(χ_B ∧ P) = 1 |
| `A × B`, `∀ a ∈ A, b ∈ B` | product, nested quantifiers | one axis per bound variable, the predicate broadcast over them |
| `P ⇒ Q`, `P ⇔ Q` | implication, equivalence | ¬P ∨ Q, P = Q (booleans) |

The quantifier over the whole carrier is the same with χ_A all true, and is written without the mask.

**1. The empty set is declared, not missing** (B0.1). `let J = ∅` (ASCII `let J = {}`) is a set with fixed members,
none: its `EnumerationType` and a group of that type, an `Enumeration` of type `EnumGroup` whose `relatedEnumTypeId`
is the set's type, without `EnumGroupMember`. The group says "declared, with no members"; no member stands for the
empty set and no field says it. A set declared with `let J be a set` has no group in the definition: its members come
with each model (`where J = (…)`, the model's group), and a model or a run that gives none is `E001`, not an empty
set; `where J = ∅` (or `J: []` in the inputs) gives the model's group with no members, a valid binding. `{∅}` and
`{0}` have one member each. So: declared empty, cardinality 0; declared without members, unknown until the model;
undeclared, `M003`; `{0}` and `{∅}`, cardinality 1. Zero elements is a size (0), an unknown size is no size: an
array over an empty set has an axis of size 0, and `ℝ^{3×J}` with J empty is a 3 × 0 matrix (the product of a 3 × 0
by a 0 × 4 is the 4-column zero matrix 0₃ₓ₄, every engine). The distinction holds in the compiler, the records, the
closure of a model, PostgreSQL and the engines. On the empty set, as in every book: `|∅| = 0`; `∀ x ∈ ∅: P(x)` is
true; `∃ x ∈ ∅: P(x)` and `∃! x ∈ ∅: P(x)` are false; `∅ ⊆ A`; `A ∪ ∅ = A`, `A ∩ ∅ = ∅`, `A × ∅ = ∅`;
`Σ_{x∈∅} f(x) = 0`, `Π_{x∈∅} f(x) = 1`. The body of a quantifier over ∅ is not computed (its symbols and types are
still checked): nothing in it can fail, since nothing is evaluated.

**The domain of a quantifier is the domain of its body** (B0.2). `Σ_{x∈B} f(x)` and `∀ x ∈ B: P(x)` evaluate f and P
on the members of B only: with A = {0, 1, 2} and B = {1, 2}, `Σ_{x∈B} 1/x` is 1.5, `∀ x ∈ B: 1/x > 0` is true and
`∃ x ∈ B: log(x) = 0` is true, and no 1/0 or log(0) is ever computed. So a subset is not applied as `χ_B · f` over
the carrier (0 · 1/0 is NaN): the members of B are selected first (their values, or a gather of the positions where χ_B
is true) and f is evaluated on them alone. A guard after both branches are computed (`where`, `if … then … else` of
arrays) is not a domain: an expression defined by cases evaluates each case where it holds, and the gradient of a
case that does not hold is 0, not NaN.

**Which members are the same** (B0.3). Operations between subsets of one carrier use their characteristic functions
directly. Between two sets whose members are fixed numbers in the text (`A = {1, 2, 3, 4}`, `B = {3, 4, 5}`), the
compiler takes their union as the common carrier (by value: 3 of A is 3 of B), so `A ∩ B = {3, 4}`, `A ∪ B = {1, …, 5}`,
`A ∖ B = {1, 2}` need no declared universe (B2). Members of different sets are never matched by their labels: `z0` of
G and `z0` of H are not the same member unless one set is declared a subset of the other. The equality of two sets
does not depend on the order of their members; the order of an ordered set is the order of the axes over it.

**Bound variables** (B0.4). A variable bound by `∀`, `∃`, `∃!`, a comprehension, `Σ` or `Π` exists from its binder
to the end of the body: `∀ x ∈ A: P(x)` and `∀ y ∈ A: P(y)` are the same law, a name bound inside another binder of
the same name is `M018`, and a bound name that is also a symbol of the definition hides it inside the body only
(`M018` too when that would hide data the body reads). The records never depend on the bound name or on a generated
id: renaming a bound variable gives the same records. Inside a component (`uses`), the bound names are the
component's own.

**Limits** (B0.5). The size of the array of a quantifier, the product of the sizes of its sets, is computed with
checked arithmetic and checked before anything is made: in the text when the sets are fixed (`max-unrolled-records`
is not involved, since nothing is written as records), at the run against the run's budget for enumerations (R041),
`E030` past it. No combination of a product is ever a record. A run can be stopped while it evaluates. The strategy
is the engine's: the whole array (this version), in blocks, or a search for a counterexample, since
`∀ x ∈ A: P(x)` is `¬∃ x ∈ A: ¬P(x)` and that is a `find` (Pumpkin); the text does not change with it.

**The law can be read from the records** (B0.6). The transformation that gives the value of a quantifier is a
`TtTensorAny` (∃), a `TtNot` over a `TtTensorAny` of a `TtNot` (∀) or an equality of a count with 1 (∃!), and the
arrays it reads name their sets through their indexing systems: from the records, without the `description`, a
reader finds which sets are quantified and the predicate under them. The `description` keeps the line of the paper
for people; nothing reads it to run or to rebuild the structure.

**Bits are the engine's business** (B0.7). A characteristic function is a bitset; whether an engine keeps its booleans
as bytes, as 64-bit words or as compressed sets is its choice, behind the same records and the same text: no entity,
no field and no syntax says it, `math-ir` does not depend on a bitset crate, and a fingerprint never changes with the
representation. The representation is chosen where a benchmark shows a gain (sizes 0, 1, 63, 64, 65, 127–129, 10³ to
10⁶; densities 0 to 100 %), checked against the plain boolean arrays as the oracle, with the padding bits cleared and
the complement taken within the carrier.

**2. What a bound variable can be used for.** `x` bound by a quantifier or a comprehension over A is a member of A:
it indexes the data over A (`v_x`, `M_{x,y}`), and it is compared and computed with as a number when the members of
A are numbers fixed in the text (`A = {1, 2, 3, 4}`: `x mod 2 = 0`, `x > 0`), the vector of those numbers being a
constant of the translation. A member of a set whose members come with the model is not a number: using it as one
is an error. A value of a table over G that is a position in G indexes G again: with `M ∈ ℤ^{G×G}` the table of ⊕ by
positions (as in `finite_magma.math`), `M_{M_{a,b},c}` is (a ⊕ b) ⊕ c, a gather, and a position outside 1..|G| is the
closure failure of that file (`E014` at the lookup, `closed` false), never read as another member.

**3. Witnesses and counterexamples.** `witnesses(x ∈ A: P(x))` is the set of members where P holds, as positions
(`nonzero(P)`, 1-based), and `counterexamples(a, b, c ∈ G: L = R)` the tuples where the law fails: the
`counterexamples` output of `finite_magma.math`, from the line of the law. A quantifier that is false names its
first counterexample in the run's message only when asked by the output; the value of a law is the boolean.

**4. Sums and products indexed by a set.** `Σ_{x∈B} f(x)` over a subset is `Σ_{x∈A} 𝟙(χ_B(x)) f(x)`, and
`Π_{x∈B} f(x)` is `Π_{x∈A} (if χ_B(x) then f(x) else 1)`; over ∅ they are 0 and 1 (item 1).

**5. Composition of transformations.** `∘` of changes of coordinates is 8.3; a linear map and a homogeneous form
compose by the lift `[A 0; 0 1]` of the linear one, so a chain of rotations and moves is one homogeneous matrix.

**What it costs.** A quantifier over k sets visits |A₁| · … · |A_k| combinations: the broadcast array has that many
elements, and nothing is written as records but the operators (the pairs of a causal mask
`C = {(i, j) ∈ I × I | j ≤ i}` are an array of booleans the run computes from the positions, never one record per
pair). Before the array is made, its size is checked against the run's budget for enumerations (R041) and refused
past it. A quantifier is not shortcut: ∀ over a million combinations evaluates them all.

**Examples (expected values).** With A = {1, 2, 3, 4}, B = {3, 4, 5}: A ∩ B = {3, 4}, A ∪ B = {1, 2, 3, 4, 5},
A ∖ B = {1, 2}, |A ∩ B| = 2; `∀ x ∈ A: x > 0` true, `∃ x ∈ A: x mod 2 = 0` true, `{x ∈ A | x mod 2 = 0}` = {2, 4}.
G = {0, 1, 2} with a ⊕ b = (a + b) mod 3: associative, commutative, 0 the identity; with 1 ⊕ 1 = 0 associativity
fails on 4 of the 27 triples, and `(1 ⊕ 1) ⊕ 2 = 2 ≠ 1 = 1 ⊕ (1 ⊕ 2)` is one of them (the oracle of
`finite_magma.math`). F₂² has its laws on the same tables. In compliance, `Applicable(h) ≔ {r ∈ R | applies(r, h)}`
is a column of the applicability relation `applies ∈ 𝔹^{R×H}`, and `Candidates(P) ≔ ⋃_{h ∈ Hooks(P)} Applicable(h)` is
`any` over the hooks of P of that relation: χ(r) = ∃ h ∈ Hooks(P): applies(r, h).

**B1 as built.** `∅` and `{}` are the empty set of item 1. `∀ x ∈ S: P`, `∃ x ∈ S: P` and `∃! x ∈ S: P` are read
with one or more variables (`∀ x ∈ A, y ∈ B: …`, nested as written) over a finite set S of the definition, and
translated before the formula: `∃` is a `TtTensorAny` along the axis of x (`ReductionDim`), `∀ x ∈ S: P` is
`¬∃ x ∈ S: ¬P`, `∃! x ∈ S: P` is `Σ_{x∈S} 𝟙(P) = 1`. A bare x is the value of the member: a constant vector `ιS` over S
with the members' numbers (`ιS_x`); `x ∈ B` and `x ∉ B` are a constant vector `χBS` over S, 1 on the members of S that
are members of B by value (`χBS_x ≠ 0`, `= 0`). The same reading of a bare member holds in `Σ_{x∈S} f(x)`, so
`Σ_{x∈C} 1/x` with C = {1, 2} is 3/2 and `Σ_{x∈A} 𝟙(x ∈ B)` is |A ∩ B|. Over ∅ the arrays have an axis of size 0: ∃ is
false, ∀ true, ∃! and Σ give 0, and nothing in the body is evaluated; an engine broadcasts a size-1 axis against a
size-0 one to size 0 (as NumPy), and Candle's `any` is a count capped at 1, so the empty axis gives false where its max
refuses. A block `∀ ℓ ∈ L:` whose L is given empty has no iteration: what follows it reads its start (`h⁽ᴸ⁾` is
`h⁽⁰⁾`, the composition of no step being the identity). Errors: `M048` (the quantifier is not computed: not a finite set, `ℝ` included, a variable of more than one
letter, ∃! of several variables, a body without the variable, a member of a set of the model used as a number, `x ∈ B`
against a set without fixed numbers) and `M018` (a letter bound twice, or the name of a symbol). Tests:
`math-lang` `set_tests` (records of ∅, the refusals, renaming), `math-engines` `empty_sets` and `quantifiers`
(21 laws on Reference, Faer and Candle, each alone and all together).

**B2: sets made of sets.** A set can be written with `∪`, `∩`, `∖` and the comprehension `{x ∈ A | P(x)}` (also
`{x ∈ A : P(x)}`), as the domain of a quantifier or of `Σ`, on the right of `x ∈`, inside `|·|`, on both sides of
`⊆` (ASCII `subset`), `⊂`, `=` and `≠`, on the right of `let C = …` and of `R ≔ …`. The principle is
𝒫(K) ≅ 𝔹^K: a subset of a finite carrier K is its characteristic function χ : K → 𝔹. Two declarations, two meanings.

- *`let` declares a set.* `let C = A ∩ B` names a set whose members the text fixes: every set in the expression has
  numbers fixed in the text and every condition is made of those numbers and the bound member (arithmetic, `mod`,
  comparisons, `∧ ∨ ¬`). The translation computes the members by value, as if `let C = {3, 4}` had been written
  (its `EnumerationType`, `Enumeration`s and group); the order is that of the first operand (then of the second, for
  `∪`), and a comprehension keeps the order of its domain. A `let` whose members depend on data (`v_x > 0`, or
  `x > k` with `let k = 2`, which a model can change) is `M048`: such a subset is computed, with `≔`. `let J be a set`
  keeps its meaning, a set whose members come with the model.
- *`≔` computes a subset.* `R ≔ P ∩ Q`, `S ≔ {x ∈ A | v_x > 0}`: the value is the characteristic function over the
  carrier, a boolean array over K, computed by the run (an expression fixed by the text may be folded, its formula
  kept). The result `Tensor` has `purposeEnumId="TpSubset"` (as a tuple set has `TpTupleSet`): read back from the
  records, without the source, it is a subset of the set of its axis, not a vector of booleans like `let b ∈ 𝔹^K`.
  A run makes no `Enumeration` or group for it. R is then a set: `x ∈ R` is `R_x`, `|R|`, `∀ x ∈ R`, `R ⊆ S`,
  `{x ∈ R | …}`.
- *The carrier.* Parts of one expression are subsets of one carrier: the set every part is over (A for
  `{x ∈ A | v_x > 0} ∩ {x ∈ A | v_x < 3}`), or, for sets of fixed numbers only, their union by value, declared once
  under its members as name (`{1, 2, 3, 4, 5}`). `x ∈ B ∪ C` is `x ∈ B ∨ x ∈ C`, `∩` is `∧`, `∖` is `∧ ¬`. Two masks
  are never combined because they have the same length: parts over two different carriers are `M048`, and so are
  members of a set of the model matched with numbers.
- *The domain is the subset's, also at the run.* Over a set the text fixes (a `let`, or an expression written inline,
  declared once under its members as name), the quantifier is over its members. Over a subset computed by the run,
  the run first takes the positions of its members (`nonzero` of χ), then the values of the body's arrays at those
  positions only (`index_select`), and evaluates the body on them: with A = {1, …, 5}, v = (−2, 0, 1, 2, 4) and
  S ≔ {x ∈ A | v_x > 0}, `Σ_{x∈S} 1/v_x` is 1 + 1/2 + 1/4 = 1.75 and 1/0 is never computed. `∃` is `any` of the body
  on them, `∀` is `¬any(¬…)`, `∃!` is a count equal to 1, `Σ` their sum; with no member, `∃` is false, `∀` true and
  `Σ` 0. A comprehension over a computed subset, `{x ∈ R | Q(x)}`, evaluates Q on the members of R only and writes
  its χ back over K. In this version the body over a computed subset reads x alone (arrays over K at x, the member
  x, `x ∈ …`): another bound variable in it is `M048`, until the products of sets (B3).
- *Values are computed.* `|S|` is the count of χ over K, `S ⊆ T` is `¬any(χ_S ∧ ¬χ_T)`, `S = T` is
  `S ⊆ T ∧ T ⊆ S`, `S ⊂ T` is `S ⊆ T ∧ any(χ_T ∧ ¬χ_S)`, `S ≠ T` is `¬(S = T)`: booleans and counts of the run.
  `|J|` of a set whose members come with the model, with no data over it to count, is not a value of this version
  (`M048`).
- *A number before `∈`.* `3 ∈ E`, with E a set expression or a computed subset, is `∃ x ∈ E: x = 3`, by value when
  the text fixes the members of E, at the run otherwise; `3 ∉ E` is its negation.
- *A computed subset is not an axis.* Its members are known only at the run, so data are declared over its carrier
  and read on it: `let w ∈ ℝ^J` and `Σ_{x ∈ S} w_x`, not `let w ∈ ℝ^S` (`M048`, B222). A component that computes a
  subset gives it to the definition that uses it as a subset of the same carrier: its record keeps `TpSubset`, read
  back from the database without the source.

**B2.0, corrections to B1.** The names the translation makes for the vector of the members (`ι⟨A⟩`) and for a
characteristic function by value (`χ⟨B,A⟩`) are written with `⟨ ⟩` and a comma, which no name of the text has: two
pairs of sets never share one, and a name written in the text never meets one. A whole number without an exact binary64
value is refused where it is written (`M001`, 2.3): 9007199254740993 never becomes a member read as 9007199254740992,
while 9007199254740991 and 9007199254740992 are exact, and the members matched by value are the numbers written. A
member written twice in a set is `M014`. The variable of a quantifier is one letter of any alphabet (`∀ θ ∈ Θ: θ > 0`). `∃! x, y ∈ A`
is the uniqueness of a pair, refused until B3; `∃! x ∈ A: ∃! y ∈ A: P`, written nested, is computed. A body without
the variable is read with the counts of the set: `∃ x ∈ S: P` is `|S| > 0 ∧ P`, `∀ x ∈ S: P` is `|S| = 0 ∨ P`,
`∃! x ∈ S: P` is `|S| = 1 ∧ P`, and over ∅ P is not evaluated.

With A = {1, 2, 3, 4} and B = {3, 4, 5}: `let C = A ∩ B` is {3, 4}, A ∪ B = {1, 2, 3, 4, 5}, A ∖ B = {1, 2},
`|A ∩ B| = 2`, `|A ∪ B| = 5`, `|A ∖ B| = 2`, `|∅| = 0`, `{x ∈ A | x mod 2 = 0} = {2, 4}`, `A ∩ B ⊆ A` true,
`A ⊆ B` false, `A ∩ B ⊂ B` true, `A ∩ B = B ∩ A` true, `A ∪ ∅ = A` true, `A ∩ ∅ = ∅` true, `∅ ⊆ A` true. With
A = {1, …, 6}: P ≔ {x ∈ A | x mod 2 = 0} is (0, 1, 0, 1, 0, 1), Q ≔ {x ∈ A | x > 3} is (0, 0, 0, 1, 1, 1),
R ≔ P ∩ Q is (0, 0, 0, 1, 0, 1), |R| = 2. Tests: `math-lang` `set_tests` (records, folds, refusals, names),
`math-engines` `set_algebra` (values on Reference, Faer and Candle, the exhaustive oracle over the 32 subsets of a
five-member set), the register B201–B245.

**B3: products of sets and quantifiers inside quantifiers.** What B2 refused as "the products of sets" is read
as on paper:

- *A quantifier inside another, or an array of two indices, over a computed subset.* `∀ x ∈ S: ∃ y ∈ A: v_x > v_y`
  with S ≔ {x ∈ A | v_x > 0}, and `∃ x ∈ X: Q_{x,y}`, are the same quantifiers over the carrier K of the subset with
  the membership written in: `∃ x ∈ S: P` is `∃ x ∈ K: x ∈ S ∧ P`, `∀ x ∈ S: P` is `∀ x ∈ K: x ∉ S ∨ P`,
  `∃! x ∈ S: P` counts the x ∈ K with x ∈ S ∧ P. P is then computed at every member of K, so this reading is taken only
  when P is total, defined at every member: arithmetic without a division, comparisons, `∧ ∨ ¬`, `mod`, the arrays
  of the definition and their elements, inner quantifiers. A body with a division, `log`, `√`, a power that is not a
  whole number of 0 or more, an inverse or a function of the text, over a computed subset and with a second bound
  variable, is `M048`: written with x alone it is computed at the members only, as in B2.
- *A comprehension whose condition has a quantifier or an array of two indices.* `{y ∈ V | ∃ x ∈ X: Q_{x,y}}`, the
  members of V reached from X through Q (with `Q ≔ R*`, 8.19), is computed as the array of its condition over V,
  `χ_y ≔ ∃ x ∈ X: Q_{x,y}`, by the translation; the condition depends on y.
- *`∃!` of several variables.* `∃! x, y ∈ A: P` is one pair: `Σ_{x∈A} Σ_{y∈A} 𝟙(P) = 1`.
- *Products.* `∀ (x, y) ∈ A × B: P` is `∀ x ∈ A: ∀ y ∈ B: P`, and `∃`, `∃!` likewise. `{(x, y) ∈ A × B | P}` (or
  `: P`) is a relation R ⊆ A × B computed by the run: its matrix in 𝔹^{A×B}, `R_{x,y} ≔ P`, a boolean `Tensor` with
  `purposeEnumId="TpSubset"`, read back as a subset of A × B. It is a relation of 8.19 (`R · S`, `R⁺`, `R*`, `R_{x,y}`),
  `|R|` is the number of its pairs, and `∀ (x, y) ∈ R: P` is `∀ x ∈ A: ∀ y ∈ B: ¬R_{x,y} ∨ P`, with P total. P
  depends on both variables. The colon form keeps its meaning for a part of a boundary, `{(x, y) ∈ ∂Ω : x = 0}`
  (8.15): it is a relation only when the domain is a product of sets. `L ≔ P` of a relation is the same relation
  under another name.
- *Data declared in 𝔹.* A datum `let b ∈ 𝔹`, `let b ∈ 𝔹^A` or `let R ∈ 𝔹^{A×B}` is a boolean where the operation takes booleans
  (`¬ ∧ ∨`, `𝟙`, a quantifier, the condition of a choice) and its 0 and 1 are numbers in arithmetic, as the binary
  unknowns of a problem are. `{x ∈ A | b_x}` is the subset of its true members, read by `|·|`, `∩ ∪ ∖` and the
  quantifiers as any other. In the run `inputs` such a datum is given as 0 and 1, or as `false` and `true`, which are
  0 and 1 in every numeric input (𝔹 fits ℤ and ℝ without loss). A string such as `"Y"`, `"N"`, `"true"` or the
  empty string is not a number and is refused by the input's name, as any other: a boolean is never guessed from a
  string.

With A = {1, 2, 3, 4} and v = (−1, 2, 0, 3): S ≔ {x ∈ A | v_x > 0} = {2, 4}; `∀ x ∈ S: ∃ y ∈ A: v_x > v_y` is true;
`∃ x ∈ S: ∀ y ∈ A: v_x ≥ v_y` is true (x = 4); `∃! x, y ∈ A: v_x + v_y = 5` is false, since (2, 4) and (4, 2) are
two pairs, and `∃! x, y ∈ A: v_x + v_y = 5 ∧ x < y` is true. With V = {1, 2, 3, 4}, edges
1 → 2, 2 → 3, 4 → 4 and X ≔ {x ∈ V | x = 1}: `{y ∈ V | ∃ x ∈ X: R*_{x,y}}`, written with Q ≔ R*, is {1, 2, 3}.
`{(x, y) ∈ A × A | v_x < v_y}` has the 6 pairs (1, 2), (1, 3), (1, 4), (2, 4), (3, 2), (3, 4).

**Order of the work.** B1 the empty set, ∈ ∉ on bound members, and the quantifiers ∀ ∃ ∃! over sets with fixed
members and over carriers of a model (the arrays above); B2 comprehension, ∪ ∩ ∖ ⊆ ⊂ = and |·| on subsets of one
carrier; B3 products, nested quantifiers and tables by positions (`M_{M_{a,b},c}`); B4 ⇒ ⇔, witnesses and
counterexamples; B5 indexed sums and products over subsets and the composition of linear and affine maps. Each
part with the paper form, the `.math`, the records, the AST and the expected value in a test; standalone, stored in
PostgreSQL and run again from the model id alone. Set operations between subsets of two different carriers, a set
of sets, and a quantifier over a set that is not finite (ℝ, ℤ) are not in this version: the first two are
refused with the reading to write the carrier, the third is a statement for a prover, not a computation.

### 8.19 Relations: the boolean product and the closures (BM3, decided 30 Dec 2026)

A relation R ⊆ A × B is its matrix in 𝔹, `let R ∈ 𝔹^{A×B}`: R_{a,b} true when a is in relation with b. Three
operations of the boolean semiring (∨, ∧) are written as in a book on relations and graphs; the representation as
bits is the engine's (8.18, item 1, B0.7).

**The product follows the declared type.** `R · S`, or `R S`, of two operands in 𝔹 is the product of the boolean
semiring, the composition of the relations:

  (R · S)_{a,c} = ⋁_{k ∈ K} R_{a,k} ∧ S_{k,c},   R ∈ 𝔹^{A×K}, S ∈ 𝔹^{K×C},   R · S ∈ 𝔹^{A×C}

(first R, then S, as a path a → k → c). The semiring is chosen by the declaration, never by the values: a product
with an operand in ℝ, ℤ or ℕ stays the product of numbers (`TtMatrixProduct`), where a 𝔹 datum counts as 0 or 1
(8.4, booleans), so `M · W` with `M ∈ 𝔹^{A×K}` and `W ∈ ℝ^{K×C}` sums the rows of W that M selects, as before. An
operand in 𝔹 is a 𝔹 datum (`let R ∈ 𝔹^{A×B}`) or a boolean the formula computes: a relation (`A > 0`), a logical
operation, a product of relations, a closure, a subset computed with `≔` (8.18, B2). The unknowns of `min`, `max`
and `find` stay numbers (8.4): a product of two 𝔹 unknowns is the product of numbers. A vector in 𝔹 is a subset:
`v · R`, with v written as a row (`vᵀ R`), is the image of v, {b | ∃ a: v_a ∧ R_{a,b}}, and `R v` the set of the a
that reach v. `R²` of a square relation is `R R`, the pairs joined by a path of two steps, and `Rⁿ` by n steps;
`R⁰` is the identity. `R⁻¹` of a relation is refused: the converse is `Rᵀ`. `⊙` stays the product of the elements
(`R ⊙ S` is R ∧ S element by element).

**The closures.** For R ∈ 𝔹^{V×V}, a square relation over one set:

  R⁺ = R ∨ R² ∨ ⋯ ∨ R^{|V|}   (transitive closure: a path of one step or more)
  R* = I ∨ R⁺                  (reflexive and transitive closure: a path of zero steps or more)

`R⁺` and `R*` are written after the operand, as `ᵀ`, and bind as tight: `(R S)⁺`, `Rᵀ*`. In an ASCII file they are
`R^{+}` and `R*` (`R^+` stays the pseudoinverse, 2.4). The `*` of the closure follows its operand with no space and
is followed by the end of the line, `)`, `]`, `}`, `,`, `;`, or a space and no operand: `Q ≔ R*`, `(R*)ᵀ`; `a*b` and
`a * b` stay products. On a matrix that is not a square relation in 𝔹, `A⁺` and `A*` are `M030`, with the reading:
the pseudoinverse is `A†`. Over V = ∅ the closures are the empty relation; with |V| = 1, R⁺ = R and R* = [1].

**Records.** `R · S` is `TtRelationProduct` (`TotLeft`, `TotRight`), `R⁺` is `TtRelationClosure` and `R*` is
`TtRelationReflexiveClosure` (`TotSingle`), three values of `TransformationType` in the seed (`TtBinaryNonLin`,
`TtUnaryNonLin`): no entity, no field. The result is a boolean `Tensor` (`DtBool`) over the axes of the product or
of the operand. Read back from the records without the source, the type of the transformation says the semiring.

**Reachability.** The set reached from X ⊆ V is written with the comprehension over a named closure,
`Q ≔ R*` then `{y ∈ V | ∃ x ∈ X: Q_{x,y}}` (B3); `R*_{x,y}` written without the name is not read yet. The image of X
is also `χ_Xᵀ R*`, with X a subset computed with `≔` (8.18, B2).

**Engines.** Reference and Faer compute the three operations with the kernel (rows of 64-bit words: the product by
rows, R⁺ by Warshall on packed rows, docs/BooleanAlgebra.md); Candle with its tensors (the product of numbers
compared with 0; R⁺ by squaring, C ← C ∨ C · C, ⌈log₂ |V|⌉ times: after k steps C holds the paths of 1 to 2ᵏ
steps, and no value is read back to the host). An engine
that does not compute them refuses the model at the check, as for any type it does not know.

**Examples (expected values).** With V = {1, 2, 3, 4} and the edges 1 → 2, 2 → 3, 4 → 4: R² has 1 → 3 and 4 → 4;
R⁺ has 1 → 2, 1 → 3, 2 → 3, 4 → 4; R* has those and 1 → 1, 2 → 2, 3 → 3. With the products P = {plc, contactor,
supply}, the hooks H = {safety, ethernet, power} and the rules {r1, r2, r3, r4}, B ∈ 𝔹^{P×H} with plc → safety,
ethernet; contactor → safety, power; supply → power, and C ∈ 𝔹^{H×R} with safety → r1, r2; ethernet → r2, r3;
power → r4: B · C gives plc → r1, r2, r3; contactor → r1, r2, r4; supply → r4.

**Two planes: what is known to hold and what is known not to (BM, for a consumer such as mantle-compliance).** A
classification known only in part is two relations over the same sets, Y and N in 𝔹^{K×R}: Y_{k,r} when k is known to
lead to r, N_{k,r} when k is known not to; neither is unknown, and both is a contradiction the consumer has to find.
For the occurrences P of a bill of materials, each one a member of P even when two are of the same product, and
H ∈ 𝔹^{P×K} their classification:

```
let P, K, R be sets
let H ∈ 𝔹^{P×K}
let Y, N ∈ 𝔹^{K×R}
C ≔ H · Y          # some feature of p leads to r
E ≔ H · N          # some feature of p is known not to lead to r
both ≔ C ∧ E
open ≔ ¬C ∧ ¬E
```

The four results are relations in 𝔹^{P×R}, computed for all the occurrences at once by products of the semiring: no
solver runs. What they mean is the consumer's, not moqui-math's: a candidate is decided by the conditions of its
rule, `E` is not an exclusion by itself, `both` is to be resolved, and `open` stays unknown. With the products above
as occurrences, Y = C of the example and N with power → r1 and ethernet → r4: C is as above; E has plc → r4,
contactor → r1 and supply → r1; both has contactor → r1; open has contactor → r3 and supply → r2, r3.

## 9. Performance

- **T3.8 (`bench_10k_lines_under_one_second`, release)**: A generated 10,000-line `.math` file (`definition BigModel` with 9,998 assignments) translates in **0.06s** (< 1.0s budget).
- **C toolchain check**: `cargo tree -e build -i cc` is empty (`math-lang` has zero C/C++ build dependencies).

## 10. Run errors (E0xx)

Checked when the model is bound to the run's data, before the engine solves; each stops the run and names the set
and the data.

**Format.** The code is a field of the engine's error (`MathError.code`); the text of the error always reads

```
[run <runId>: ]<file>:<line>:<col>: E005: x_{premium}: premium is not a member of J (standard, deluxe)
```

the code right after the `.math` position (the position is missing when the error names no record), then `: ` and
the message. `run <runId>: ` comes first when the run record already exists. `run#MathModel` keeps its contract: a
failed run is a service error with this text. When the run exists, `MathModelRun.errors` is the JSON
`{"code": "E005", "message": "x_{premium}: …", "at": "<file>:<line>:<col>"}` (`at` omitted without a position);
an error without a code is stored as its text. A test checks the format for every code.

| Code | Meaning | Example |
| --- | --- | --- |
| `E001` | A set without members in the `where` and in the `inputs` | `E001 set J has no members: give them in the where or in the inputs` |
| `E002` | A tuple set given without tuples (8.10); an empty set is a valid binding (8.18) | `E002 set J is empty` |
| `E003` | Data of a size other than the members of their set (also the `where`'s data when the `inputs` give other members) | `E003 c has 2 values but J has 3 members (standard, premium, deluxe)` |
| `E004` | Data by member name whose names are not the members | `E004 c: deluxe is missing; premiun is not a member of J` |
| `E005` | An element `x_{m}` at a member the run's set does not have | `E005 x_{premium}: premium is not a member of J (standard, deluxe)` |
| `E006` | A member repeated in the `inputs`, a member of no name there (the empty string), or given as a number past 2⁵³, which is not exact; in the stored order of a set (8.6), a member without a place, two members at one place, or one name under two ids | `E006 J: standard repeated`, `E006 J: pressure and flow are both at place 2` |
| `E007` | The members given to a set with a block `∀` (8.7) that are not whole numbers that increase | `E007 L: the members of a block ∀ are whole numbers that increase, not 2, 1` |
| `E010` | A role the operation's type needs is missing (table below), or the parameter it reads by `ParameterDef` (`PowExponent`) | `E010 Transformation MatrixAlgebra_C (TtMatrixProduct): the role TotRight… is missing` |
| `E011` | An operand, or a link of the model's `MathModelData`, names a record that is not there | `E011 TransformationOperand MatrixAlgebra_C/1: the Matrix X does not exist` |
| `E012` | A cycle in the DAG, with its path | `E012 cycle: LpModel_c0_Op_0 → LpModel_c0 → LpModel_c0_Op_0` |
| `E013` | An operation the chosen engine does not run, or not where it stands (an objective that is not `TtMinimize` or `TtMaximize`, a constraint that is not a relation), or of a degree it does not solve (a non-linear constraint for Clarabel, a polynomial of degree above 2); an array of the model, given or computed, that would hold more than `max-tensor-bytes`, checked from the shapes after the inputs are bound and before anything is computed, by the reference executor, Faer and Candle (the other engines do not check it yet) | `E013 engine MmsmClarabel does not run TtSobel (Transformation Vision_edges, docs/Providers.md)` |
| `E014` | Shapes that do not fit the operation, a `ReductionDim` that is not an axis of its operand (also a fraction), or an objective that is not a scalar | `E014 Transformation MatrixAlgebra_C (TtMatrixProduct): shapes [2, 3] and [2, 2] do not fit the matrix product` |
| `E015` | A parameter, vector, matrix or tensor with no value that is not an unknown: not in the `inputs`, the model or the definition; an operation left open (a formal, 11.13) in the model that runs | `E015 Parameter LpModel_c0_Op_1 has no value` |
| `E016` | A `mathModelId` or `transformationId` that is not in the database | `E016 mathModelId no_such_model not found` |
| `E017` | A role repeated, or a role the operation's type does not have | `E017 Transformation MatrixAlgebra_C (TtMatrixProduct): role TotLeft repeated` |
| `E018` | A record computed by more than one transformation (`resultParameterId`, `resultVectorId`, `resultMatrixId`, `resultTensorId`, `resultFunctionId`): which one gives its value is not said | `E018 Parameter Plan_total is computed by 2 transformations: Plan_a, Plan_b` |
| `E019` | An id of `W[ids]` (`TtEmbedding`) that is not a whole number in `[0, rows of W)`; a target of `cross_entropy` that is not the position of a class, from 1 (from 0 for a target in 𝔹) | `E019 Transformation NanoGpt_h_0_Op_0 (TtEmbedding): id 24 is not a row of W_te (0 to 23)` |
| `E020` | A data file of `where in "dir" verified by "manifest"` that cannot be trusted: outside `data-root`, missing, not in its manifest, whose sha256 is not the manifest's or the record's `arrayChecksum`, not a `.npy` or `.safetensors` that can be read, or a `.safetensors` without the tensor named; an ONNX graph of a function (`implemented by "m.onnx" (Onnx)`) outside `data-root`, missing, whose sha256 is not its `contentHash`, or that ONNX Runtime does not load | `E020 nanogpt_W_te: models/decoders/gpt_small/wte.npy has sha256 9f2c…, its manifest models/decoders/gpt_small/config.json says b0cf…` |
| `E021` | A data file whose element type is not of its object's kind, is narrower than its `Tensor`'s `dataTypeEnumId`, or is one the server does not read; a complex value given to a symbol of ℝ | `E021 nanogpt_ids: models/decoders/gpt_small/input_ids.npy holds float64, ids is int64` |
| `E022` | A setting of the model (a `Parameter` with `mathModelId` of a `ParameterDef` of class `PcEngine<E>`) for another engine than the one chosen for the run | `E022 planner.ArgminMaxIters: ArgminMaxIters is a setting of MmsmArgmin, the model runs on MmsmClarabel` |
| `E023` | A matrix that its decomposition cannot take: not positive definite for `chol`, a zero pivot for `ldl`, not symmetric for `eigh`, `chol`, `ldl` or `ldlp`, a value that is not finite; a singular A of `A \ B` or `A⁻¹`, or dependent columns of a least-squares `A \ B` | `E023 Indef_G: TtCholeskyDecomp: the matrix is not positive definite` |
| `E024` | A constraint that holds a norm, `e^`, `log`, an absolute value or a power and is not one of the conic forms of Clarabel (8.5), or a norm other than the 2-norm or Frobenius in one | `E024 Fit_misfit: a norm NoMatNuclear is not a cone Clarabel takes: only the 2-norm (Frobenius for a matrix)` |
| `E025` | An integral (8.12) that does not reach its tolerance within its subdivisions, or whose integrand has no finite value at a point | `E025 Areas_A (TtIntegral): the integral does not reach its tolerance: 20.03 with an estimated error of 1.4 after 200 subdivisions; …` |
| `E026` | Samples that `interp`, `integrate`, `differentiate` or `smooth` cannot take: abscissas that do not increase, a number that is not finite, a point outside them, a window or a degree they do not allow; abscissas at unequal steps for a transform | `E026 Transformation Axis_p (TtSampledValue): 2.5 is outside the samples, from 0 to 2: a sampled function is not extrapolated` |
| `E027` | A `MathModelConnection` (11.7) whose two symbols do not fit: one not there, an input that is computed, a source that is given, another unit, a type that would lose digits, another size | `E027 minimum_variance.C ← return_covariance.S: the model return_covariance has no symbol S` |
| `E028` | Connected models that wait for one another, with the path | `E028 cycle of models: a → b → a` |
| `E029` | A connected model that ended without a complete answer, so that the models after it did not run | `E029 the model dispatch ended as Infeasible: the models that read it did not run` |
| `E030` | A block `∀` (8.7) that would give more records than `max-unrolled-records` | `E030 the block ∀ ℓ ∈ L with 1000000 members gives 12000000 records, beyond max-unrolled-records (1000000)` |
| `E031` | An input `{mathModelRunId, symbol}` (11.8) that does not fit: no such run, a run that did not end well or with a complete answer, not one of its results, a model changed after the run, another unit or type, other members of a set or another order, or members that the run or this model does not know | `E031 inputs.w ← run 100012, w: the member 1 of B was load and is speed: the members are to be the same, in the same order` |
| `E032` | A training (8.14) whose loss is not finite, or does not depend on an unknown | `E032 the loss is not finite at step 12 of epoch 3: a smaller EngineLearningRate may help` |
| `E033` | A weak form (8.15) that is not linear in its test functions, nor in its unknowns in time, has a term without a test function or an unknown without one; a mesh with a flat cell or a point that is not there; a part of the boundary with no side; a point outside the mesh | `E033 no side of the mesh is in the part Γ of the boundary: its condition holds on none` |
| `E034` | Newton's method of a weak form that is not linear (8.15) did not reach `FemNewtonTolerance` within `FemNewtonSteps` steps, or met a value that is not finite | `E034 Newton's method did not converge in 50 steps: the last correction is 3.2e-2 of the field` |
| `E035` | A `MathModelDefComposition` (11.9) that breaks a rule: a definition that is not there or is the same one, a pattern used as a component or a component used as a pattern, a cycle of components, two components of one definition with the same role at the same time | `E035 cycle of definitions: Siamese → Encoder → Siamese` |
| `E036` | A component of the database (11.11) replaced or deleted between the translation and the write of the composite that uses it | `E036 the component Norm changed while the text was translated: translate it again` |
| `E037` | The object of a role (11.17) that cannot be read: no object given, an input for a role, no such `CategoryObject`, a source that does not admit its entity or the projection, a user without the source's permission, no record, a projection of other than one field, or not a finite number for a numeric projection; the value is never named | `E037 Converted.c: the CategoryObject CoInchToCm cannot be read through Factor: the user has no permission MATH_MODEL_RUN` |
| `E038` | A `MathModelData` link without exactly one owner (8.6): both a definition and a model, neither, or a run's result owned by a definition | `E038 MathModelData bad_1: it has both mathModelDefId NamedAxes and mathModelId first_order: a link has exactly one owner` |
| `E039` | Retired with the frozen orders of members (FrozenRemovalPlan.md): no longer given, and never given another meaning | — |
| `E044` | `get#GraphMatrix` with `persist=true` on a graph that names a `Matrix` that is not this matrix: another symbol, values not as components, not square for an adjacency, degree or Laplacian (docs/Graphs.md) | `E044 Graph G: its adjacencyMatrixId names the Matrix G, which is not its adjacency: it has no symbol A` |
| `E045` | An indexing system (8.3) that breaks a rule: a system that is not `CstIndexed` without `vectorSpaceEnumId`, an axis missing, repeated past the rank of its array, with fields not of its kind or of more than one kind, a group that is not an `EnumGroup` of the axis's type, a tuple set that is the array itself, records of a collection the server does not read or with no stored order; a `Tensor` rank missing, not a whole number to 64, or not that of its shape or of its `TensorAxis` | `E045 CoordinateSystem first_order_A_Axes: axis 1 is missing; the array A has rank 2` |
| `E046` | A change of coordinates (`TtLinearMap`, `TtHomogeneousMap`, 8.3) whose matrix, given by a model or a run, has a singular linear part, or, for the homogeneous form, does not end with the row (0 … 0 1) | `E046 Frames_T_a_to_b: the last row of the homogeneous matrix is (0, 0, 0.5), not (0, 0, 1)`; `E046 Frames_T_a_to_b: the linear part of the change of coordinates is singular, it cannot be undone`; `… is singular at the working precision, its inverse cannot be trusted`; `… has a value that is not finite`; `… is not square of the size of its space` |
| `E047` | The records of a vector, matrix or tensor of the database that break a rule (8.10, a sparse matrix): an element given twice, an index outside the size, negative or not a whole number, a `TensorElementIndex` that does not cover the axes or does not give the `linearIndex`, an `nnz` other than the records of a sparse tensor, a sparse tensor kept in a field or with a fill value other than 0 | `E047 Matrix K: the element (0, 4) is outside its 3 × 3` |

**The model's structure (`E010`–`E018`).** Before the engine, every run checks the records it runs, from text and
from the database alike, in this order: operands and links that name a record not there (`E011`), a record computed
twice (`E018`), the roles of each `Transformation` (`E017`, then `E010`) and the DAG (`E012`); then the engine's
operations (`E013`). Shapes (`E014`) and values (`E015`) are checked as the engine reads them. A
translation never fails them (a test runs the checks on every file of the corpus): they are for records written or
changed by hand (11.5). An operand of an enumeration (`TotEnumValue`, `TotIndex`) is checked by its operation, not
by `E011`: a norm's kind is a seed record, a member is `E005`.

The roles of each operation; a role written `TotLeft…` is any of `TotLeft`, `TotLeftTensor`, `TotLeftMatrix`,
`TotLeftVector` (and so `TotRight…`, `TotKernel…`, `TotBias…`), and two of one family are a repeated role (`E017`).
`TotParameter` may be repeated: the parameters of an operation are told apart by their `ParameterDef`. An
operation not in the table is checked by its engine only.

| Operations | Needed (`E010`) | Also allowed |
| --- | --- | --- |
| `TtTensorAdd`, `TtTensorSub`, `TtTensorMul`, `TtTensorDiv`, `TtMatrixProduct`, `TtVectorDot`, `TtTensorOuter`, `TtLessEqual`, `TtLessThan`, `TtGreaterEqual`, `TtGreaterThan`, `TtEquality`, `TtNotEqual`, `TtAnd` | `TotLeft…`, `TotRight…` | `TotParameter` for `TtEquality` (`u₁ = 0 on Γ`, 8.15) |
| `TtTensorNeg`, `TtTensorSqrt`, `TtTensorExp`, `TtTensorLog`, `TtTensorCos`, `TtTensorSin`, `TtTensorTanh`, `TtTensorAbs`, `TtMatrixTranspose`, `TtDiagExtract`, `TtMatrixUpperTriang`, `TtMatrixBandExtract`, `TtBlockMatrixExtr`, the decompositions of 8.4, `TtMatrixCondition`, `TtEigenvalues`, `TtEigenvectors`, `TtMinimize`, `TtMaximize`, `TtTimeDerivative` | `TotSingle` | — |
| `TtFind` | — | — |
| `TtTensorPow` | `TotSingle`, `TotParameter`; with a `TotLeft…`: `TotLeft…`, `TotRight…` | — |
| `TtTensorConcat` | `TotSingle` (one or more) | — |
| `TtTensorTan`, `TtTensorSinh`, `TtTensorCosh`, `TtTensorAcos`, `TtTensorAsin`, `TtTensorAtan`, `TtTensorAcosh`, `TtTensorAsinh`, `TtTensorAtanh`, `TtTensorErf`, `TtTensorExpm1`, `TtTensorLog1p`, `TtTensorLog2`, `TtTensorLog10`, `TtTensorCeil`, `TtTensorFloor`, `TtTensorTrunc`, `TtTensorRound`, `TtTensorSign`, `TtTensorReciprocal`, `TtTensorRsqrt`, `TtTensorSelu`, `TtTensorMish`, `TtTensorHardSigmoid`, `TtTensorSwiGlu` | `TotSingle` | — |
| `TtTensorPRelu` | `TotSingle`, `TotKernel` | — |
| `TtTensorLogSumExp`, `TtTensorArgSort`, `TtTensorRoll`, `TtTensorOneHot` | `TotSingle` | `TotParameter` |
| `TtTensorStack` | `TotSingle` (one or more) | `TotParameter` |
| `TtTensorFull` | `TotSingle` | `TotParameter` |
| `TtTensorArange` | `TotParameter` | — |
| `TtTensorMeshgrid` | `TotSingle` (one or more), `TotParameter` | `TotEnumValue` |
| `TtTensorToDtype` | `TotSingle`, `TotEnumValue` | — |
| `TtTensorClamp`, `TtTensorHardTanh`, `TtTensorElu`, `TtTensorLeakyReLu` | `TotSingle` | `TotParameter` |
| `TtTensorAtan2`, `TtTensorFmod`, `TtTensorRemainder`, `TtTensorMaximum`, `TtTensorMinimum` | `TotLeft…`, `TotRight…` | — |
| `TtTensorSum`, `TtTensorReLu`, `TtTensorGelu`, `TtTensorSilu`, `TtTensorSigmoid`, `TtTensorSoftmax`, `TtPositionalEncoding`, `TtRotaryEmbedding`, `TtSvdTruncated`, `TtTensorDecomp`, `TtDivergence`, `TtLaplacian`, `TtLinearMap`, `TtOpaqueFunction`, `TtGaussianBlur`, `TtSobel` | `TotSingle` | `TotParameter` |
| `TtTensorElement` | `TotSingle`, `TotIndex` | — |
| `TtTupleSum`, `TtTupleSelect` | `TotSingle`, `TotIndex`, `TotParameter` (`TupleAxis`, one or more) | — |
| `TtTensorMax`, `TtTensorMin` | `TotSingle` (one or more) | — |
| `TtNorm` | `TotSingle` | `TotEnumValue` |
| `TtAffine` | `TotSingle`, `TotKernel…` | `TotBias…` |
| `TtEmbedding`, `TtFilter2D` | `TotSingle`, `TotKernel…` | `TotParameter` |
| `TtConv1d`, `TtConv2d`, `TtConv3d` | `TotSingle`, `TotKernel` | `TotBias`, `TotParameter` |
| `TtConvTranspose1d`, `TtConvTranspose2d`, `TtConvTranspose3d` | `TotSingle`, `TotKernel` | `TotBias`, `TotParameter` |
| `TtLstm` | `TotSingle`, `TotKernel`, `TotRecurrentKernel` | `TotBias`, `TotRecurrentBias`, `TotInitialHidden`, `TotInitialCell`, `TotEnumValue` |
| `TtGru` | `TotSingle`, `TotKernel`, `TotRecurrentKernel` | `TotBias`, `TotRecurrentBias`, `TotInitialHidden`, `TotEnumValue` |
| `TtGumbelSoftmax` | `TotSingle`, `TotSeed` | `TotStream`, `TotParameter` |
| `TtGatedDeltaNet` | `TotSingle`, `TotKeyTensor`, `TotValueTensor`, `TotDeltaBeta`, `TotDeltaAlpha`, `TotDeltaTimeBias`, `TotDecayRate`, `TotGate`, `TotKernel` | `TotInitialState`, `TotEnumValue`, `TotParameter` |
| `TtBatchNorm` | `TotSingle` | `TotKernel…`, `TotBias…`, `TotRunningMean`, `TotRunningVar`, `TotParameter` |
| `TtGroupNorm`, `TtInstanceNorm` | `TotSingle` | `TotKernel…`, `TotBias…`, `TotParameter` |
| `TtUpsample` | `TotSingle` | `TotEnumValue`, `TotParameter` |
| `TtUnfold`, `TtFold`, `TtPdist` | `TotSingle` | `TotParameter` |
| `TtEmbeddingBag` | `TotSingle`, `TotKernel` | `TotPerSampleWeights`, `TotEnumValue` |
| `TtCdist` | `TotSingle`, `TotRight` | `TotParameter` |
| `TtButterworth`, `TtChebyshev1`, `TtFirDesign` | `TotSingle`, `TotFrequency` (one or two), `TotRate`, `TotEnumValue` (two of `TtFirDesign`) | `TotParameter` of `TtChebyshev1` |
| `TtFilterOnce`, `TtFilterBothWays` | `TotSingle`, `TotRight` | — |
| `TtFilterResponse` | `TotSingle`, `TotRight`, `TotRate` | — |
| `TtTTest`, `TtWilcoxon` | `TotSingle` | `TotRight`, `TotEnumValue`, `TotParameter` |
| `TtMannWhitney` | `TotSingle`, `TotRight` | `TotEnumValue`, `TotParameter` |
| `TtKolmogorovSmirnov`, `TtCorrelationTest` | `TotSingle`, `TotRight` | `TotEnumValue` |
| `TtAnova`, `TtLevene`, `TtKruskalWallis`, `TtTukey` | `TotSingle` (one or more) | `TotGroups`; `TotParameter` of `TtAnova` |
| `TtChiSquareTest` | `TotSingle` | `TotExpected`, `TotParameter` |
| `TtFisherExact`, `TtPValueAdjust` | `TotSingle` | `TotEnumValue` |
| `TtShapiroWilk`, `TtJarqueBera`, `TtNormalTest` | `TotSingle` | — |
| `TtLossMse`, `TtLossL1`, `TtLossBceWithLogits` | `TotSingle`, `TotRight` | `TotEnumValue` |
| `TtLossCrossEntropy` | `TotSingle`, `TotRight` | `TotWeights`, `TotEnumValue`, `TotParameter` |
| `TtLossNll` | `TotSingle`, `TotRight` | `TotWeights`, `TotEnumValue` |
| `TtLossHuber` | `TotSingle`, `TotRight` | `TotEnumValue`, `TotParameter` |
| `TtFunctionSpace` | `TotParameter` | — |
| `TtDomainIntegral`, `TtFieldGradient`, `TtMeshNodes` | `TotSingle` | — |
| `TtFieldValue` | `TotSingle` | `TotArgument` (one for each coordinate) |
| `TtBoundaryNormal`, `TtMeshCells` | — | — |
| `TtDropout` | `TotSingle` | `TotParameter` |
| `TtSampledValue` | `TotSingle`, `TotRight`, `TotGrid` | `TotEnumValue`, `TotParameter` |
| `TtSampledIntegral` | `TotSingle`, `TotRight` | `TotLowerLimit` and `TotUpperLimit` together, `TotEnumValue` |
| `TtSampledDerivative`, `TtSampledSmooth` | `TotSingle`, `TotRight` | `TotParameter` |
| `TtFourier`, `TtRealFourier` | `TotSingle` | `TotAbscissas`, `TotEnumValue`, `TotParameter` |
| `TtInverseFourier`, `TtInverseRealFourier`, `TtTaper` | `TotSingle` | `TotEnumValue`, `TotParameter` |
| `TtFrequencies` | `TotSingle` | `TotParameter` |
| `TtPowerSpectrum` | `TotSingle`, `TotAbscissas` or `TotStep` | `TotEnumValue`, `TotParameter` |
| `TtConvolution` | `TotSingle`, `TotRight` | `TotEnumValue` |
| `TtAutocorrelation` | `TotSingle` | `TotAbscissas`, `TotParameter` |
| `TtGridSample` | `TotSingle`, `TotGrid` | `TotEnumValue` (two), `TotParameter` |
| `TtMaxPool1d`, `TtMaxPool2d`, `TtMaxPool3d`, `TtAvgPool1d`, `TtAvgPool2d`, `TtAvgPool3d`, `TtAdaptiveAvgPool1d`, `TtAdaptiveAvgPool2d`, `TtAdaptiveAvgPool3d`, `TtAdaptiveMaxPool1d`, `TtAdaptiveMaxPool2d`, `TtAdaptiveMaxPool3d` | `TotSingle` | `TotParameter` |
| `TtLayerNorm`, `TtRMSNorm` | `TotSingle` | `TotKernel…`, `TotBias…`, `TotParameter` |
| `TtMultiHeadAttention` | `TotSingle`, `TotQueryKernel`, `TotKeyKernel`, `TotValueKernel`, `TotOutputKernel` | `TotQueryBias`, `TotKeyBias`, `TotValueBias`, `TotOutputBias`, `TotMaskTensor`, `TotParameter` |
| `TtScaledDotProductAttention` | `TotSingle`, `TotKeyTensor`, `TotValueTensor` | `TotQueryTensor`, `TotMaskTensor`, `TotParameter` |
| `TtCumulative` | `TotSingle`, `TotDuration`, `TotDemand`, `TotCapacity` | — |
| `TtAllDifferent` | `TotSingle` | — |
| `TtDisjunctive` | `TotSingle`, `TotDuration` | — |
| `TtIntegral` | `TotSingle`, `TotVariable`, `TotLowerLimit`, `TotUpperLimit` | `TotParameter` |
| `TtDerivative` | `TotSingle`, `TotVariable` (one per order) | — |
| `TtGradient` | `TotSingle` | `TotVariable`, none for the unknown of an equation; `TotParameter` |
| `TtJacobian`, `TtHessian` | `TotSingle`, `TotVariable` | — |
| `TtJvp`, `TtVjp` | `TotSingle`, `TotVariable`, `TotArgument` | — |
| `TtFunctionValue` | `TotSingle` | `TotVariable`, `TotArgument` (one of each per variable, in order) |

The DAG of `E012` has an edge from a transformation to each one it reads: an operand that is a `Transformation`, or a
`Parameter`, `Vector`, `Matrix` or `Tensor` that a transformation computes (`resultParameterId`, …).

In the `inputs` a set is a list of names (its order is `sequenceNum`) and a tuple set a list of lists of names (8.10); data on sets are a list aligned to the
members (a list of lists for a matrix) or a map by member name (a map of maps), which does not depend on the order
of the keys. The `inputs` win over the `where` and are never written to the database. An array takes the samples of
an `ApproximatedFunction` as `{approximatedFunctionId, part}`, `part` being `"abscissas"` or `"values"`. A stored
model says the same with a `MathModelData` that names the array (`vectorId`, `matrixId` or `tensorId`) and the
function (`approximatedFunctionId`), with the purpose `MmdpSampleAbscissas` or `MmdpSampleValues`. The samples are read
at every run; an array with a value of its own besides is an error. The text has no form for this link.

## 11. Persistence (`persist`, `replace`)

### 11.1 What is written

| Call | Database | `MathModelRun` | Results |
| --- | --- | --- | --- |
| `run#MathModel` from text, `persist` absent or `false` | nothing | none | in the response only; large ones under `run-root/tmp-<uuid>/`, with their `location` |
| `run#MathModel` from text, `persist=true` | definition and model (11.3) | yes | response, and a `MathModelData` per result with `generatedByRunId` |
| `run#MathModel` with `mathModelId` | the run and its results only | yes | as above (11.5) |
| `run#ConnectedMathModels` | the runs and their results only | yes: one for the call, one for each model (11.7) | as above |
| `run#Transformation` | nothing; with `persist=true` the value in the record it is computed for (11.6) | none | in the response |
| `load#Math`, `persist=true` | definition and model | — | — |
| `load#Math`, `persist=false` | nothing: translation checked, ids returned | — | — |

A recorded run ends with one closing event, whatever fails. Its start (`MathModelRun` and `MmetStart`) is committed
first, so that a failed attempt stays on record. Its results (their records, below, with a `MathModelData` each) and its closing (`endDate`, `results`, `MmetCompleted`) are then written in **one transaction**, the
`.npy` files of the large ones first: when that fails, none of them stays, the files are removed and the run closes
as failed (`MmetDiverged`) with `the results could not be stored: <reason>`. A run directory that cannot be made
closes it the same way.

The status of the solver is a field of the run, `solverStatusEnumId`, of the type `MathSolverStatus`; a run that only
evaluates has none. The members, as the engines give them:

| Status | Meaning | Complete (11.7, 11.8) |
| --- | --- | --- |
| `MssSolved` | solved within the tolerances of the method | yes |
| `MssOptimal` | proved optimal (a constraint program) | yes |
| `MssAllSolutions` | every solution of a constraint program | yes |
| `MssStopped` | an ODE ended at its event | yes |
| `MssSatisfiable` | a solution, not proved optimal | yes without an objective, else no |
| `MssAlmostSolved` | solved within a looser tolerance (Clarabel) | no |
| `MssFeasible` | a feasible point when a limit stopped the solver | no |
| `MssSomeSolutions` | some solutions of a constraint program, not all | no |
| `MssIterationLimit`, `MssTimeLimit` | stopped at the limit of the iterations, of the time | no |
| `MssStalled` | the method could not go on | no |
| `MssInfeasible`, `MssUnbounded`, `MssInfeasibleOrUnbounded`, `MssUnsatisfiable` | no solution | no |
| `MssUnknown` | the solver could not tell | no |

`messages` also says it, as text for a person; a program reads the field. A run with an objective and no status is
not complete.

A result is stored as what it is, and its `MathModelData` says which:

| Result | Record | `dataTypeEnumId`, field of the `MathModelData` |
| --- | --- | --- |
| a number, the objective's value too | `Parameter`: `numericValue`, `parameterAlias` the symbol, its unit | `MmdtParameter`, `parameterId` |
| an array of one axis | `Vector` with `VectorComponent`s | `MmdtVector`, `vectorId` |
| an array of two axes | `Matrix` with `MatrixComponent`s | `MmdtMatrix`, `matrixId` |
| what the model declares as a `Tensor` (data on sets, a boolean), an array of more axes, the points of a chart | `Tensor` with `TensorElement`s | `MmdtTensor`, `tensorId` |

A state over the time of a run has one axis more than its declaration: a number gives a `Vector`, a vector a `Matrix`.

**The axes of a result.** A result declared as a `Tensor` over sets names the sets of its rows and columns. Its
`Tensor` has one `TensorAxis` per axis (as in 8.3: `axisSize`, row-major `axisStride`, `TatDense`) and an indexing
system `<result>_ix` (8.3). It names its declaration by its `symbol` and the model of its `MathModelData`, not by
`parentTensorId`. An axis over a set is a `CsatSet` axis of that system, with `purposeEnumId="TapIndexSet"` and
`label` the set symbol on its `TensorAxis`:

- `indexEnumTypeId` is the set's `EnumerationType`, and the axis names no group: while the run's `modelHash` is its
  model's, the members are those of the model's own group (8.6); members the run was given (an input, 11.8) are
  those of its recorded inputs (`MathModelRun.parameters`). No set, member or order is copied for a result, and the
  result promises nothing more;
- a model written again without its members (its `where` taken out, a member less) is not held by its past results,
  which name no group: they only become unusable (below).

An axis is positional (`CsatPositional`, a `TapFeature` `TensorAxis`) when it has no set, when its set is derived by
the run (the frequencies of a spectrum) or its members are not known to the run, and when its length is not the number
of members.

**Mathematical data, model evolution and result validity.** Moqui Math treats mathematical models as versioned
engineering assets. A numerical result is meaningful within the mathematical definitions, input data, indexing
conventions and coordinate systems under which it was computed. Changing those dependencies may invalidate
previously computed results; historical reproducibility requires retaining the corresponding model revision and its
relevant inputs. Moqui Math does not automatically duplicate mathematical sets, domain records or coordinate systems
to preserve the validity of results after their originating definitions have changed: model lifecycle management,
explicit revision control and dependency validation provide the foundation for reproducibility, and numerical
containers remain lightweight and reusable. In practice:

- every run records the `modelHash` of its model (above). The model written again with the members in another order,
  with a member more or less, with other sizes or another algorithm has another hash;
- a result of a run whose model changed afterwards is refused wherever it would be used again (`E031`, 11.8:
  `the model … was changed after the run`), and it is never read in the new order: the model's group, rewritten in
  place by the `replace`, has the new order, and the earlier result stays as its run wrote it, unusable;
- to keep a result reproducible, keep its model: a released definition is never replaced (11.3), and a change is
  another definition, whose `parentModelDefId` names the released one;
- a `replace` whose new definition no longer has a set that stored results name is refused by the database's keys,
  naming those records, and nothing changes (11.3). The results are deleted, or the model kept, by a choice of
  whoever owns them, never by the replace.

A description written better, or the name of a definition (the quoted text of its header), is not part of the
computation: changing it alone leaves the earlier results usable (`modelHashVersion` 2, 11.2).
Above `inline-result-bytes` (64 KiB by default, measured in the engine’s f64 buffer), the values are a `.npy` file named by a `VectorContent`, `MatrixContent` or `TensorContent`; a result of 𝔹 (`DtBool`) is a `.bits` file of docs/BooleanBufferContract.md instead, with its manifest `<file>.json` beside it, `contentTypeEnumId="TCntBoolBitmap"`, `arrayEncodingEnumId="TaeBoolPacked"` and `manifestLocation` the `.json`, its axes over sets carrying the member digest of their members (BM5): 8 elements a byte instead of one. These records are
the run's own (`<runId>_Out_<n>`): no record of the model names them, nor do they name one that a `replace` deletes.
`MathModelRun.results` has for each symbol that field with the id, and the `shape` (for a `.bits` file also its
`manifest` location and `dtype` `bool`). Runs recorded before this rule have a
`Tensor` for every result, and stay as they are.

File-backed tensors retain the declared type in the record, response and NPY header. The writer supports
Bool, Int8, UInt8, Int32, Int64, Float16, Float32 and Float64. A nonintegral or out-of-range integer,
a boolean other than 0 or 1, floating overflow or an unsupported file type fails publication. Float16 and
Float32 round to their declared precision. Engine and worker buffers remain f64.

A run from text without `persist` writes nothing because `MathModelRun.mathModelId` is a foreign key on a stored
`MathModel`: there is no run record without the model, and no placeholder record stands in for it. Its errors read
as in section 10 without `run <runId>: `.

Writing needs `MATH_MODEL_EDIT` besides `MATH_MODEL_RUN`, as on `load#Math`: `persist=true` asks for it on both
services. `replace=true` without `persist=true` is an error (there is nothing to replace in a call that writes nothing).

Every `MathModelRun` records in its `parameters` the `modelHash` of the records it ran (`"modelHash": "sha256:…"`)
and the way it was computed (`"modelHashVersion": 2`). Version 2 is the digest of their **computational identity**:
their canonical form (11.5) without the fields that are documentation only, each listed by entity and field
(`math_ir::DOCUMENTARY`): the `description` of every moqui-math entity, and `MathModelDef.modelName`, which only titles
a chart. A field is listed only once no reader of the language or of an engine is found to read it; never by its name
alone: `EnumerationType.description` is the symbol of a set and `Enumeration.description` a member's name when it has
no `enumCode`, and both stay in. A run without a version (before 28 December 2026) has version 1, the digest of the
whole canonical form, and is checked by that way, its hash never written again. Only the absence of the field means version 1: a version that is there but is neither the number 1 nor the number 2 (a later one, a text, a fraction) is refused when a result of the run is reused (`the run's modelHashVersion … is not known`), never read as the current one. The hash lets a run made before a `replace`, or before a record was changed by hand,
say which model it ran. They are the records of that model alone, its closure (11.3), the same for a run from
the text and from the database: another model of the same text does not change it. A run from `text` or `location` also records the hash of that text
(`"sourceHash": "sha256:…"`).

A text may define several models. `modelName` (with `text` or `location`) names the one to run, as written after
`model` (`modelName=piano_notturno`); without it a text of one model runs that model, and a text of several is an
error that lists them. `persist=true` still writes every model of the text. With `mathModelId` it is an error
(`modelName goes with text or location: mathModelId names the model already`); a name that is not a model of the
text is an error that lists those it has.

### 11.2 The closure of a model

The records of a model are those reached from its `MathModel` by these links, and no others:

1. the `MathModelDef`, its contents and its own `MathModelData` links through `mathModelDefId`.
   These include unused named parameters and index types. Multiple definitions are isolated by reachability.
2. the model's `MathModelData` without `generatedByRunId` (a run's results are history, not the model), its
   `Parameter`s and `MeshGroup`s with its `mathModelId`;
3. from any record reached, each field that names a record of the model's kinds: `…VectorId`, `…MatrixId`,
   `…TensorId`, `…TransformationId`, `…ParameterId`, `parameterDefId`, `meshId`, `meshGroupId`, `graphId`,
   `…VertexId`, `graphEdgeId`, `approximatedFunctionId`, `parentFunctionId`, `parentPathId`,
   `…CoordinateSystemId`, `parentSystemId`. The name chooses the field; what it names is the entity
   definitions': a field whose relationship names another kind is not followed (`Monad.unitNaturalTransformationId`
   names a `ct.NaturalTransformation`, not a `Transformation`), and one that names a specialization sharing its key
   names its base (`Trajectory` → `ApproximatedFunction`, `TensorDecomposition` → `Transformation`);
4. the records that belong to one reached: the components and contents of a `Vector` or `Matrix`; the axes,
   elements and content of a `Tensor`; the operands, child transformations and decomposition or extraction
   records of a `Transformation` and, in a model, the `ApproximatedFunction`s that approximate it (`modeledTransformationId`);
   the samples of an `ApproximatedFunction`, its path and trajectory and their points;
   the `MeshGroup`s of a `Mesh`; the vertices and edges of a `Graph`;
   the base vectors of a `CoordinateSystem` (`CoordinateSystemBaseVector`, in the order of `baseIndex`) and its
   `CoordinateSystemMetric`, with the Gram matrix; a system is read with its origin (`originVectorId`), its parent and
   the transformation to it (`transformationToParentSystemId`), since coordinates mean nothing without them;
5. sets: the `EnumerationType` or the group `Enumeration` an axis with `TapIndexSet` points at, the group of a
   `Vector`'s `vectorSpaceEnumId` when it is an `EnumGroup`, the member of a `TotIndex` operand; a group's
   `EnumGroupMember`s, their `Enumeration`s and its `relatedEnumTypeId`; a set type's `Enumeration`s.

Seed records (the component's data: `PdGenericDecimal`, `OptimizationVariable`, the seed's enumerations) are never
part of a closure, even when a field names them. Every record the translator writes for a model is in its closure
(phase 2, 5.2): a record that is not would never be read back.

### 11.3 Writing, and a model already there

- `persist=true` writes the whole translation, and for a run the `MathModelRun`, in **one transaction**: all of it
  or none of it. The run itself runs after that transaction, outside it.
- If a `MathModelDef` or `MathModel` of the text is already in the database: error
  `MathModelDef ProductionPlanning, MathModel production_plan already exists: use replace=true to replace it`.
- A sampled function that a `MathModelData` names is read by the model, not made by it: `replace=true` leaves it, with
  its samples. The link goes with the model's other links, and the text does not write it again.
- A coordinate system is shared: devices, vectors and other models name it. A model reads it whole (11.2, rule 4), and
  `replace=true` never deletes the base vectors, the metric, the origin or the parent of one. It deletes a system only
  when the old text made it, the new text does not, and it has none of these, which a text cannot write. A system that
  the new text makes again keeps its record and its geometry. An indexing system (8.3) that an array outside the
  model names (a vector, a matrix or a tensor of another model or written by hand) is shared the same way: the
  `replace` keeps it with its axes, also when the new text no longer needs it.
- `replace=true` (a parameter of `load#Math` and `run#MathModel`) deletes the closure of each definition and model of the text
  that is in the database, **except its `MathModel` and `MathModelDef` records**, which keep their ids (runs point at
  the first, the first at the second) and are rewritten; then writes the new translation, in the same transaction.
  A constraint taken out of the `.math` is then no longer in the database, and no longer run.
  The `Enumeration`s and `EnumerationType`s of the closure that the new translation writes again (the set types,
  their members, the model's groups) are rewritten in place instead: deleting an `Enumeration` makes the database
  check every table that can point at one. Those the new text no longer has are deleted.
- A definition used by a `MathModel` the text does not define is not replaced: error listing those models.
- A released definition (`releaseStatusId` `MathModelApproved`, `MathModelProduction`, `MathModelDeprecated` or
  `MathModelRetired`) is not replaced either, so that what past runs used stays readable: a change is a definition with
  another name, whose `parentModelDefId` can name the released one. Changes of a `MathModelDef` are in the audit log. A
  change made around the services (a matrix edited in the database) is not refused, but the `modelHash` of a run
  (11.1) then differs from that of the runs before it.
- Past runs (`MathModelRun`, `MathModelEvent`) and their results (`MathModelData` with `generatedByRunId` and the
  objects they point at) are never deleted. If a record of the closure cannot be deleted because something else
  points at it, the replace fails naming the kind of record, the ids deleted together with it and the database's
  reason, and nothing is changed.
- Graphs and categories have no model: `persist=true` writes or updates them, `replace` does not apply.

### 11.4 Models on a definition already in the database

- Each `definition` creates a `MathModelDef` in the translation. A file can contain several definitions.
  `persist=true` writes those records. A graph or category alone has no implicit model.
  `model B ≔ A` uses a local definition or model first. Otherwise the server reads definition A by ID
  and follows its owned links. It can instantiate B without any earlier model or source file.
  A missing target or a legacy header lacking owned links is diagnosed before translation.
- Who may read a definition of the database, for `model B ≔ A`, for a component (11.11) or for a run: whoever may
  call the service. `check#Math`, `load#Math`, `run#MathModel` and the others need `MATH_MODEL_RUN` (writing also
  `MATH_MODEL_EDIT`) and the service authorization of `moqui.math.MathServices.*`; inside the service the records
  of the definitions are read with no further check. There is no rule of access for each definition: every user
  who may run models reads every definition. A rule for each definition, if one is wanted, is a change of the
  entities and holds for every service at once, not for the composition alone.
- The permissions of the services, checked one by one (`MathVocabulary.spec.js`):

  | Service | Needs |
  |---|---|
  | `check#Math`, `read#MathModel`, `compare#MathVocabulary`, `get#ProviderStatus` | `MATH_MODEL_RUN` |
  | `run#MathModel`, `run#Transformation`, the services of graphs and approximated functions | `MATH_MODEL_RUN`; with `persist=true` (records of the model or of the results) also `MATH_MODEL_EDIT` |
  | `run#ConnectedMathModels` | `MATH_MODEL_RUN`: it writes no model records |
  | `load#Math` | `MATH_MODEL_RUN`; with `persist=true` also `MATH_MODEL_EDIT` |
  | `translate#Math` | `MATH_MODEL_EDIT`: it writes nothing, but its result is the seed to load, the work of who edits models |

  `MATH_CATALOG_VIEW` and `MATH_CATALOG_EDIT` are the permissions of the catalog's screen and services.
- For existing databases see [Definition ownership and migration](DefinitionOwnership.md).
- The bounds of the integer unknowns of such a definition (`M020`) are checked by the CP engine at the run, not here.
- `persist=true` also keeps a copy of the text, for who wants to edit it again, under `definition-sources` (default `dbresource://math/defs/<Def>.math`)
  (the resource facade's `DbResource`/`DbResourceFile`), a new version at each write, in the persist transaction. No
  record points at it and nothing reads it: without it every service gives the same results.
- Such a definition is not written again: `persist` writes the models only, "already there" (11.3) looks at the
  models only, and `replace=true` deletes the closure of the models but for the records of the definition (those
  the translation of its block gives). Many models, in many files, can so share one definition.


### 11.5 Running a model from the database (`mathModelId`)

- `run#MathModel` with `mathModelId` (one of `text`, `location`, `mathModelId`) runs the model as the database has
  it: the records of its closure (11.2), read at every call. The component keeps no IR by `mathModelId`, so a record
  changed by hand is what the next run runs. `inputs` and `outputs` are those of a run from text.
- The run is always recorded (11.1): a `MathModelRun` and its results, with `MATH_MODEL_RUN` only. `persist` does not
  apply; `replace=true` is an error (`replace=true with mathModelId: there is no text to write`). The run's
  `parameters` have `"source": {"mathModelId": "<id>"}` and the `modelHash`.
- A `mathModelId` not in the database is `E016`. The records of a closure have no `.math` place: an error names its
  record in its stead, `[run <runId>: ]<record>: E0xx: <message>`, and `MathModelRun.errors` has `"record"` in place
  of `"at"`.
- The structure is checked before the engine (`E010`–`E018`, section 10): a model with a missing or dangling
  operand, a record computed twice, a cycle, an operation its engine does not run, shapes that do not fit or a
  parameter without value is an error naming the record, never a panic, a loop or a number. A test mutates the models of the corpus at random
  (an operand taken out, a type changed, an operand pointing at nothing, a cycle) and checks that each run ends, in
  less than a second, with a result or with one of these codes.
- **The ids are free.** The id rule (8.1) is the translator's, not a condition on the records: a model written as seed
  data, or by a service, with other ids runs the same. What a record is follows from its fields and links, inside the
  closure: a symbol of the definition is a `Parameter` with a `parameterAlias` and no `mathModelId`, a `Vector`,
  `Matrix` or `Tensor` with a `symbol` and no `parentVectorId`, `parentMatrixId`, `parentTensorId` (the
  vector a model links as `MmdpIndexSet` is the space of a set, not a symbol), an `EnumerationType` by its `description`, a `Transformation` with a `symbol` and no `purposeEnumId`; the model's value
  of an array is the one that names it as its parent and that a `MathModelData` of the model links. Multi-model texts use the same reachability rules. A test gives other ids to
  every record of the corpus and checks that each model has the same symbols and the same results.
- `read#MathModel` gives a stored model's closure as seed XML (`xmlText`), each record after the ones it names, so that
  a database that has none of them loads it, and in canonical form (`canonical`);
  `load#Math` gives the canonical form of the translation it wrote (`canonical`, with the definitions it took from
  the database), so what is written and what is read back are compared without translating again. A test loads
  every model of the corpus with `persist=true` and checks that the two are the same, and every oracle gives the
  same results from its text and from its `mathModelId`.
- The canonical form (`MathIr::canonical_json`) is the same for two IRs that mean the same: it leaves out what the
  database adds or keeps in its own way, and nothing else:
  - `lastUpdatedStamp` and `createdStamp`, which the entity facade writes;
  - the fields whose default the database fills at the write (`userId`, `contentDate`, `fromDate`, `startTime`,
    `eventTimestamp`, `observedDate`), always;
  - a field equal to its entity's literal default (`sequenceNum` 1, `axis1` 0, `axis2` 1, `axisOffset`,
    `extractionOffset`, `lowerBand`, `upperBand` 0, the indicators `N`), as if absent;
  - numbers, written once (`7`, `7.0`, `007` and `7.000` are `7`), as text, so that two different numbers never
    read as one, in the fields that the entities declare as numbers (`number-…`) and in no other: a name or a code
    (`Enumeration.enumCode` `007`) stays as it is written;
  - the order of records and fields, which the IR already sorts.

### 11.6 Running a `Transformation` alone (`transformationId`)

`run#Transformation` computes one expression of the database: a `Transformation`, its operands and what they read. It
needs no `MathModel` and no `MathModelDef`, and it makes none.

- It reads the records reached from the `Transformation` by rules 3–5 of 11.2, at every call. `parentTransformationId` is
  not followed upwards: a part of an expression runs without the rest. A `transformationId` not in the database is `E016`.
- The expression is the record's operation on its operands, whatever its `purposeEnumId`. An equation `a = b` (a
  `TtEquality`, of an equation or a constraint) gives its **residual** `a − b`, 0 where it holds, and solves nothing.
  The time derivative of a state, `ẋ` in an equation of 8.6, is then a value like the others, given in `inputs` as
  `dot(x)` (the form `ẋ` is read as, 2.1): `ẋ = −x + z` at x = 1, z = 2, `dot(x)` = 1 gives 0, and with z = 3 gives
  −1. Another relation (`≤`, `<`) is not run alone (`E013`).
- The values are those of the records it reads. The values of a model (its `where`, its sets) belong to that model and are
  not read: what has none is given in `inputs`, by symbol, as for a model (3.4, 3.5), or is `E015`. A symbol given or
  computed here that several of those records have is an error, since no definition keeps them apart.
- The engine is the one of `solvingMethodEnumId`, without it of `MmsmDirect` (8.6). Only the engines of the server run a
  `Transformation` alone; one of the worker needs a model. The structure is checked first (`E010`–`E018`), and an error
  names its record, as in 11.5.
- `results` has the value under the `symbol` of the `Transformation`, else of the record it computes
  (`resultVectorId`, `resultMatrixId`, `resultTensorId`, `resultParameterId`), else under its `transformationId`. A
  matrix decomposition gives its factors (`leftMatrixId`, `diagMatrixId`, `rightMatrixId`), each under its symbol or
  its id.
- There is no `MathModelRun`, which belongs to a model. `persist=true`, which needs `MATH_MODEL_EDIT`, writes each value
  in the record it is computed for: the `numericValue` of a `Parameter`, or the components of a `Vector`, `Matrix` or
  `Tensor` in place of those it has, all of them in one transaction. It is an error, and the record stays as it was, when
  the `Transformation` names no record, when the shapes differ, when a value is not finite, when the record's values
  are in a data file, or exceed `inline-result-bytes`.

### 11.7 Models that take their inputs from other models (`run#ConnectedMathModels`)

A `MathModelConnection` says that an input of a stored model is an output of another stored model:

| Field | Meaning |
| --- | --- |
| `mathModelId`, `inputSymbol` (the key) | the model that reads, and its symbol that takes the value |
| `sourceModelId`, `sourceSymbol` | the model that computes, and its symbol that gives the value |

It is the **plan**, the same at every run; it holds symbols, not ids of records, since a `replace=true` writes the
records again and an id used twice could then bind other data. One symbol can feed several inputs; an input has one
source, by the key. `replace=true` leaves the connections: after it, a symbol that is gone is `E027` at the next run.
The text has no form for a connection.

`run#MathModel` runs one model alone and reads no connection: its inputs are the caller's. `run#ConnectedMathModels`
with the `mathModelId` of the last model runs that model and every model it needs, through any number of connections:

1. **The plan is checked before any computation**, and nothing is recorded when it fails:
   - a model that is not there is `E016`; models that wait for one another are `E028`, with the path;
   - each model's own structure (`E010`–`E018`) and the engine of its method;
   - `inputSymbol` is a scalar or an array of its model that is not computed there, `sourceSymbol` one that is
     computed or found (or `objective`); else `E027`;
   - the **unit** of the two symbols is the same: nothing is converted, and a unit on one side only is not the same;
   - the **type** of the source fits the input's without loss: `𝔹` into `ℤ` into `ℝ` into `ℂ`, a narrow type into a wide one.
     A symbol without a type is `ℝ`. A `ℝ` into an `ℤ` is `E027`, whatever its value would be;
   - the **sizes**, when the sets of the call and the definitions give both: another number of axes, or another size,
     is `E027`. The others, with those of a source on MmsmDiffsol or MmsmPumpkin (a state over the time, a list of
     solutions), are checked by the model that reads them, when it runs (`E003`, `E014`);
   - the **members**: an axis over a set, on both sides, has the same members in the same order, compared by their
     names. A position is a member: a value is never realigned, by name, by a sort or by the size, so `A` over
     J = (pressure, temperature, flow) into an input over J = (flow, pressure, temperature), or over another set of
     three members, is `E027` with the first member that differs, as an input from a run (11.8, `E031`). The members
     compared are those known before the run, from the models and the call; an axis without a set on one side (the
     frequencies of a spectrum, a `Matrix` of numbered rows) is positional, as before, and a set whose members a run
     derives is not compared here. A positional axis is never a checked meaning: the answer of the call and the
     `parameters` of its `MathModelRun` give, for each connection, `axes`, one word per axis: `named` when its members
     were compared by name, `positional` when only its place was. A number has no axes;
   - the input has no value of its own, from the model, its files or samples;
   - the caller gives no value for an input that has a connection: which one it takes would not be said.
2. The models run one after the other, each after those it reads, each once also when several read it. The `inputs` of
   the call are by `mathModelId`, then by symbol as for `run#MathModel`; the `outputs` are those of the last model.
   A set is given to each model that has it. The values go from one model to the next in memory, exactly as computed, and are
   never the result of an earlier run; a caller who wants one names it (11.8).
3. A model gives its values on only when it ends with a **complete** answer (the table of 11.1): no status for an
   evaluation without an objective, `Solved`, `Optimal`, `AllSolutions`, `Stopped` (an ODE at its event), or
   `Satisfiable` for a model without an objective. An
   error stops the call with that error, and any other status (`Infeasible`, `IterationLimit`, `Feasible`, …) with
   `E029`: what comes after does not run. The last model's status is the call's, whatever it is.

**Records.** The call is a `MathModelRun` of the last model, with its start and one closing event, as in 11.1. Each model that
ran is a `MathModelRun` of its own, the last model too, with its results (of a model that others read, the symbols they read), and its `parentRunId` is the call's run. The
call's `results` has the run of each model by `mathModelId`, and its `parameters` the connections it used. The runs of
a call that stopped stay: those that ended well with their results, the one that failed with its error; a model that
did not run has no run. No transaction is open while an engine works, and two calls at once share nothing.

### 11.8 A value of an earlier run as an input

What a model learned is the result of a run, recorded apart from the definitions that compute it. Another model takes it
from there, in the same process or after a restart: in the `inputs` of `run#MathModel`, of `run#Transformation` and of
each model of `run#ConnectedMathModels`, an input can be

```
{ mathModelRunId: "…", symbol: "w" }
```

`symbol` is a result recorded by that run, and the input's own name when left out. The run is the one that computed the
value: of `run#ConnectedMathModels` the run of the model (its `runs`), not that of the call. The value is the recorded
one, digit for digit, from the components or from the file of the result. It wins over a value of the model, as every
input does. What does not fit is `E031` before any computation, and it is never replaced by another run:

- there is no such run, it did not end well, or it ended with a status that is not a complete answer (11.7, point 3);
- the symbol is not one of its results, or its values are not there any more or differ from their checksum;
- the model of the run was changed afterwards: what its symbols mean would not be known. Train again;
- unit, type and sizes do not fit, as for a connection (11.7, point 1);
- an axis of both is over a set with members, in the run and in this call, and they are not the same members in the same
  order: a coefficient would go to another feature. When only one of the two has members, the sizes alone are checked.

The run is not changed. The new run writes in its `parameters` which run each such input came from.

A model is measured on rows that did not train it: draw the split (8.4, training and held-out rows), give it as the
`weights` of the training and its complement to the model that measures. `test/fixtures/learning/learning.math` does
this for a regression, a classifier and principal components.

### 11.9 Definitions made of definitions (`MathModelDefComposition`)

A `MathModelDefComposition` says that a definition is made of, or stands for, another definition, as a `ProductAssoc`
says it of two products. It is the bill of a definition: which definitions it uses, how many times, in which role.

| Field | Meaning |
| --- | --- |
| `mathModelDefCompositionId` (the key) | the record; a seed gives it a fixed id |
| `mathModelDefId`, `toMathModelDefId` | the definition that is made of, or stands for, the other one |
| `compositionTypeEnumId` | what the link says (below), of the type `MathModelDefCompositionType` |
| `occurrenceName` | the role of the component in the definition (`encoder`, `head`): one record for each time a component is used, so that the same definition can be used twice, as the two encoders of a siamese network |
| `sequenceNum` | the order of the components, as the definition reads them |
| `fromDate`, `thruDate` | when the link holds |
| `description` | why |

The types:

| `compositionTypeEnumId` | The definition … the other one |
| --- | --- |
| `MdctComponent` | uses it as a part, once for each record with its `occurrenceName` |
| `MdctImplements` | is one of the forms of a design pattern (below) |
| `MdctVariant` | is a variant of it: the same problem, another formulation |
| `MdctAlternative` | can stand in its place: the same inputs and outputs |
| `MdctReplacement` | replaces it: a new version, with another name since a released definition is not changed (11.3) |

**Design patterns.** A design pattern is a definition of the type `MmtDesignPattern` (`MathModelType`): a template with
a name and a description (and, when its user wants, components that are not patterns), which no model instances and no
engine runs. The seed has a catalog of
them (grey box, encoder–decoder, residual block, ensemble, state estimator, model predictive control, surrogate,
pipeline, identification); a definition says which one it follows with `MdctImplements`, and a user adds patterns as
records.

The rules, checked by `store#MathModelDefComposition`, which writes a link, and `get#MathModelDefComposition`, which
reads them (both `E035` when a rule fails, and nothing is written):

1. Both definitions exist, and they are not the same one.
2. A component is not a pattern, and a pattern is only the target of `MdctImplements`; the source of `MdctImplements`
   is not itself a pattern.
3. A definition does not contain itself through any number of components at any time: a cycle is `E035`, with the
   path. The links are checked over the times they hold, from their `fromDate` (now when it is left out) to their
   `thruDate`: two links that make a cycle from tomorrow are refused today, and two that never hold at the same time
   make none.
4. Two components of one definition do not have the same `occurrenceName` at any time both hold.
5. The links from a released definition (11.3) are not written or changed, its components as its other links: a model
   approved with a bill keeps it. The change is a new definition with another name, linked to the released one with
   `MdctReplacement`. A link to a released definition, from one that is not, is written as any other.

`get#MathModelDefComposition` with `mathModelDefId` gives the bill: each component with its depth, its role, the path of
roles from the top (`siamese/encoder₁`) and its type, through any number of levels, and the patterns the definition
follows. With `toMathModelDefId` it gives where the definition is used: every definition that contains it, at any
depth, and every definition that implements it. A link is read only while it holds (`fromDate`, `thruDate`). A cycle
written in the database by other means than the service, which the reading meets, is `E035` with its path, not a
reading without end.

A composition says what a definition is made of; it does not run. The models of a composite are instances of its
components, joined by `MathModelConnection` (11.7): each occurrence is a `MathModel` of its component definition. The
text has no form for a composition. `replace` of a definition leaves its compositions, as it leaves its connections.

### 11.10 Definitions that use definitions in their formulas

A definition uses other definitions in its formulas, and the whole is one `MathModel` and one run: 11.9 made
executable. The component's formulas are copied into the composite when the text is translated (*expansion at
translation*, decided on 23 December 2026). `run#ConnectedMathModels` (11.7) stays as it is, for pipelines of models
that run on their own. Explicit occurrences, components that use components and occurrences over a set (4b) are
implemented.

**1. A component.** Any definition without `min`/`max` and without `solved by` can be used as a component. Its
interface is what it declares:

| Of the component | Is |
| --- | --- |
| a set, an array or a scalar declared without value and not computed | an *input*: data, or a coefficient to train |
| a symbol computed by `≔` | an *output* |
| a constant (`let L = 4`), a declared function, its other formulas | its body, copied with it |

A definition with an objective or a method is refused as a component (a new error, `M0xx`): the composite owns the
objective, the unknowns and the method.

**2. The bill.** `uses D as o₁, o₂` in a definition writes one `MathModelDefComposition` of type `MdctComponent` for
each occurrence, with `occurrenceName` `o₁`, `o₂` and `sequenceNum` in the order written. The rules of 11.9 apply
unchanged: no cycle, one role once, the bill of a released definition frozen. Where a component is used is then
`get#MathModelDefComposition` with `toMathModelDefId`, before a new version of it is released.

**3. The identity of shared data.** The occurrence `o` of `D` is bound by `o: x = e, W = p.W`:

- An input bound to a symbol of the composite (`x = a`) or of another occurrence (`W = p.W`) **is that record**: no copy,
  no second record. Two occurrences bound to the same weight share it; a training changes it once.
- An input that is not bound is a symbol of the composite named `o.x`, record `<Composite>_<o>.<x>`: its own data or its
  own coefficient, one per occurrence.
- The outputs of `o` are symbols `o.y` of the composite, record `<Composite>_<o>.<y>`: the composite reads them in its
  formulas, and a run can ask for them as for any output.
- An input bound to an expression (`a: c = 4, z = x + 1`) is one formula of the composite, `a.z ≔ x + 1`, which the
  component reads wherever it reads the input: computed once, however many times it is read, so a random draw bound
  to an input read twice is one draw (NotationPlan N11). Read as a factor before parentheses (`c (1 − z)`, §5) it is
  that product, `4 · (1 − x)`. An input may be bound to an unknown
  of the composite's objective (`z = x`): the component's formulas are then formulas of the one problem, and the whole
  is one solve (8.5).
- A set of the component with the same name as a set of the composite is that set, unless it is bound otherwise
  (`o: D = H`); the shapes are checked as in any formula (`M004`).

**4. The text.**

```
definition Dense "One layer" : DeepLearningModel
  let I, O be sets
  let x ∈ ℝ^I, W ∈ ℝ^{O×I}, c ∈ ℝ^O
  y ≔ tanh(W x + c)

definition Siamese "Two inputs through the same layer" : DeepLearningModel, Training
  let I, O be sets
  let a ∈ ℝ^I, b ∈ ℝ^I, t ∈ ℝ
  uses Dense as left, right
  left:  x = a
  right: x = b, W = left.W, c = left.c        % the weights of left, shared
  d ≔ ‖left.y − right.y‖²
  min_{left.W, left.c} (d − t)²
model s ≔ Siamese solved by CandleTraining
```

A repeated component, such as the blocks of a transformer, is written once over an ordered set whose members the
definition fixes:

```
  let L = (1, 2, 3)
  uses TransformerBlock as block_ℓ, ℓ ∈ L
  block_1: X = X₀
  block_ℓ: X = block_{ℓ−1}.Y, ℓ ∈ L ∖ {1}
  block_ℓ: W = block_1.W, ℓ ∈ L ∖ {1}      % one weight for all the blocks, when wanted
  logits ≔ RMSNorm(block_3.Y; g) Eᵀ
```

**4b. Occurrences over a set.**

- `uses D as o_ℓ, ℓ ∈ L` writes one occurrence for each member `m` of `L`, in the order of `L`, named `o_m`
  (`block_1`, `block_2`, `block_3`); each is an occurrence as if written, with its own inputs (`block_2.W`).
- `L` is an ordered set fixed in the definition, `let L = (1, 2, 3)`: whole numbers that increase (8.7). A set
  without order (`{1, 2, 3}`), one without members (`let L be an ordered set`), a member that is not a whole number
  or that does not increase are refused (`M039`): the order of the occurrences would not be known. `let L = (1,)` has
  one member, `let L = ()` none, which writes no occurrence.
- The occurrence name ends with `_` and the index (`o_ℓ`); the occurrences count in `composition-max-occurrences`.
- `o_ℓ: x = e, …, ℓ ∈ K` binds the inputs of the occurrence of each member `m` of `K`: `K` is `L`, or `L ∖ {a, b}`
  with members of `L`. In `e`, a name with `_ℓ` before its dot reads the occurrence of `m` (`block_ℓ.Y`), and one
  with `_{ℓ−k}` or `_{ℓ+k}` the occurrence of the member `m − k` or `m + k` (`block_{ℓ−1}.Y`): a member that is
  not in `L` is refused (`M039`). A binding of `o_ℓ` without `, ℓ ∈ K` is refused (`M039`): it would not say which
  members.
- An occurrence of a member is named as written: `block_1: X = X₀`, `block_3.Y`.

**4a. The rules of the text.**

- A definition meant only as a component may leave out its use: `definition Feed : DeepLearningModel`.
- `uses D as o₁, o₂, …` is a statement of the body, anywhere, as often as wanted. `D` is a definition of the same
  text, or one of the database (11.11); one that is in neither is refused (`M039`). The occurrence names are written once in a definition and are
  not names of its symbols.
- `o: x = e, y = f, …` binds inputs of `o`; it may come in several statements, each input once. `x` must be an input
  of the component (a set, an array or a scalar declared without value); an output, a constant or a name the
  component does not declare is refused (`M039`).
- `e` is any expression of the composite. A number or a name (`H`, `p.W`) takes the place of the input in the
  component's formulas, so `eps = 1e-5` reaches `LN` as the number it needs. Any other expression is computed once,
  as the composite's symbol `o.x ≔ e`, and the input reads it.
- `o.y` reads a symbol of the occurrence: an output, an input that is not bound, or a constant. `o.x` of a bound
  input is what it is bound to (`right.W` above is `left.W`). There is no space around the dot: `o.y` is one name.
- A set of the component that is not bound is the composite's symbol of the same name, a set or a whole number
  (`let T = 4`) that gives a size; when the composite has none, it is the composite's set `o.T`. An array or a scalar
  that is not bound is the composite's input `o.x`, with its domain written over the composite's sets.
- The formulas of `o` enter the composite where the last statement that names `o` (its `uses` or its last binding)
  is: a formula of the composite that reads `o.y` comes after it, as any formula comes after the symbols it reads
  (`M003`).
- A component has only declarations (`let`), formulas (`≔`) and, itself, `uses` and bindings. A component with an
  objective, constraints, equations, `∀`, a declared or opaque function, a formula of a function, or a sum or
  product over its own index (`Σ`, `Π`, a name with a subscript of a component's symbol) is refused (`M039`): the
  composite owns the objective, the unknowns and the method, and indexed components come with the occurrences over
  a set.
- A component that uses itself, directly or through others, is refused (`M039`). The expansion stops at the limits
  of `MoquiConf.xml` (`moqui.math` settings `composition-max-depth`, `composition-max-occurrences`,
  `composition-max-statements`, defaults 8, 1000 and 100000): beyond them the text is refused (`M039`), never cut.
- Errors name the file, the statement, the occurrence and the symbol; a text refused writes no record.

**5. The seed.** The translation writes, besides the composite's own records (the lines of `Siamese` above):

```xml
<!-- Dense, used only as a component, is written in full as any definition: its MathModelDef, symbols, formulas -->
<moqui.math.MathModelDef mathModelDefId="Dense" modelName="One layer" modelTypeEnumId="MmtDlModel"/>
<!-- … Dense's own Tensor, Transformation, TransformationOperand and MathModelData records -->
<!-- the bill: one record for each occurrence -->
<moqui.math.MathModelDefComposition mathModelDefCompositionId="Siamese_left" mathModelDefId="Siamese"
    toMathModelDefId="Dense" compositionTypeEnumId="MdctComponent" occurrenceName="left" sequenceNum="1"/>
<moqui.math.MathModelDefComposition mathModelDefCompositionId="Siamese_right" mathModelDefId="Siamese"
    toMathModelDefId="Dense" compositionTypeEnumId="MdctComponent" occurrenceName="right" sequenceNum="2"/>
<!-- the inputs of left that are not bound are symbols of Siamese; right has none, its W and c are left's -->
<moqui.math.Tensor tensorId="Siamese_left.W" symbol="left.W" rank="2" shape="[O,I]" dataTypeEnumId="DtFloat64"/>
<moqui.math.Tensor tensorId="Siamese_left.c" symbol="left.c" rank="1" shape="[O]" dataTypeEnumId="DtFloat64"/>
<!-- the body of each occurrence: Dense's transformations, copied with its inputs bound -->
<moqui.math.Transformation transformationId="Siamese_left.y_Op_0" parentTransformationId="Siamese_left.y" transformationTypeEnumId="TtAffine"/>
<moqui.math.TransformationOperand transformationId="Siamese_left.y_Op_0" operandIndex="0" operandTypeEnumId="TotSingle" operandTensorId="Siamese_left.W"/>
<moqui.math.TransformationOperand transformationId="Siamese_left.y_Op_0" operandIndex="1" operandTypeEnumId="TotKernelTensor" operandTensorId="Siamese_a"/>
<moqui.math.Transformation transformationId="Siamese_right.y_Op_0" parentTransformationId="Siamese_right.y" transformationTypeEnumId="TtAffine"/>
<moqui.math.TransformationOperand transformationId="Siamese_right.y_Op_0" operandIndex="0" operandTypeEnumId="TotSingle" operandTensorId="Siamese_left.W"/>
<moqui.math.TransformationOperand transformationId="Siamese_right.y_Op_0" operandIndex="1" operandTypeEnumId="TotKernelTensor" operandTensorId="Siamese_b"/>
<!-- … tanh and the bias for each, then d and the objective as in any definition -->
```

A symbol of an occurrence keeps its dot in its id (`Siamese_left.W`), so `u_v.W` and `u.v_W` are two records. Each
definition of the text, component or not, is written in full: its sets, arrays, scalars, transformations and
`MathModelData`, as any definition, whether or not a model of the text runs it. A setting that reads an input of the
component (`eps = e` in a layer norm) is the `Parameter` of 8.4 that names `e`: the component is a complete
definition, loaded, read and rebuilt from the database on its own, and run with `e` in the inputs or the where. In
the copies of a composite the binding has already put the number (`eps = 1e-12`), so the composite needs nothing of
the component at the run.

The composite is complete in its own records: it is loaded, run and rebuilt from the database without the text and
without reading `Dense` again. Its `modelHash` (11.2) covers the copies, so a model whose component changed has
another hash.

**6. The formulas after the expansion.** The composite reads as if it were written without components:

```
  left.y  ≔ tanh(left.W a + left.c)
  right.y ≔ tanh(left.W b + left.c)
  d ≔ ‖left.y − right.y‖²
  min_{left.W, left.c} (d − t)²
```

Each formula of the component appears once for each occurrence, with its symbols renamed by the bindings and the
rest prefixed by the occurrence. Nothing else changes: the checks of shapes, units and roles (sections 5, 8.4) see
these formulas.

**7. The plan.** One `MathModel` of the composite, one `MathModelRun`, one plan: the transformations of all the
occurrences and of the composite in one order of dependencies, on the one engine the model names. An output of an
occurrence is computed once even when several formulas read it. The run's messages name the occurrences.

**8. Derivatives with respect to a shared variable.** A shared weight is one unknown. Its derivative is the sum of
its derivatives through each occurrence that uses it (the chain rule over the expanded formulas): here
∂L/∂left.W = ∂L/∂left.y · ∂left.y/∂left.W + ∂L/∂right.y · ∂right.y/∂left.W. The engines derive the expanded
formulas as they derive any other, so no engine changes. The checks to write first:

- the derivative of the siamese loss against one computed by hand, and against finite differences;
- shared against not shared: with `W`, `c` bound in `right`, the gradient of `left.W` equals the sum of the two
  gradients the unshared model gives for `left.W` and `right.W` at the same values;
- the same model on `MmsmReference`, Candle and LibTorch: the same values and gradients.

**Why expansion at translation.** It copies the body of the component into the composite when the text is translated
(*expansion at translation*). The other way is to keep only the bill and the bindings in the database and expand when
the model is loaded (*expansion at load*): one copy of each component, and a change of a component seen by every
composite at once; but it needs records for the bindings that the model has not today (a field or an entity), and a
released composite would run differently when a component it uses changes, unless the component is pinned. Expansion
at translation needs no new entity or field, keeps a released composite exactly as it was approved, and leaves the
impact of a new component version to the where-used reading of the bill.

### 11.11 Components from the database

*Approved by the orchestrator on 24 December 2026; implemented for points 1–2 and 6.1–6.5 (P2.2, P2.3). Points 4
and 5 are completed in 11.12.*

**1. What is written.** The text names a component that is not in it:

```
definition TinyBert : DeepLearningModel
  let B, T, D, F, N, P be sets
  …
  uses Tokens as tok
  uses Norm as init, n1, m1, n2, m2
  uses Heads as a1, a2
  uses Feed as f1, f2
  init: X = tok.Y, e = 1e-12
  …
```

`Norm`, `Heads`, `Feed` and `Tokens` were loaded before, each alone, with `persist=true` (`Norm.math`, …). The
compiler finds a component as `model B ≔ A` finds `A` (11.4): a definition of the text first, then the
`MathModelDef` of that id in the database, with its owned records (`definition_closure`), read once however many
occurrences name it. One the database does not have is `M039`, naming the component and the occurrence; nothing is
written.

**2. How: the interface from the records, the body copied as records.** A stored component is already complete
(8.4, 11.10): its declarations, its transformations, its `MathModelData`. The compiler does not rebuild its text.

- *The interface* comes from the component's `MathModelData`: its sets (`MmdtIndexType`, the name is the
  `EnumerationType` description), its inputs (`MmdpModelInputs`, and the `MmdtParameter` scalars without a value),
  its constants (scalars with a value), and its computed symbols (`MmdtTransformation`, the name is the
  transformation's `symbol`, the domain that of its result). The bindings are checked against it with the checks and
  the messages of 11.10: an input, not an output; each once. An unbound input becomes the composite's input `o.x`, a
  set the composite's set of the same name or `o.S`, as in the text.
- *The body* is the records of the computed symbols, each copied once per occurrence: the transformations, their
  operands, their results with their axes, and the records only they point at. The inputs, the constants and the
  sets are not copied: what points at them points at what the occurrence binds them to.
- *The ids.* Each copied record takes a new id, `<composite>_<o>.<rest>`, where `<rest>` is the old id without the
  component's prefix when it has one, the whole old id otherwise. The text of an id is not read for anything else:
  the copy keeps an explicit map from each old id to its new one (or to the composite's record it stands for), and
  rewrites every field of every copied record that points at a record (`TransformationOperand.operandTensorId`,
  `Transformation.resultTensorId`, `CoordinateSystemAxis.tupleTensorId`, …: the reference fields of the closure, 11.4)
  through that map. A component whose ids are sequence numbers (`100001`) is copied as one whose ids name it.
- *The symbols.* A copied record's `symbol` becomes `o.symbol`; a `symbolicValue` that names an input bound to a
  number takes the number (`eps = e` with `e = 1e-12`), one bound to a name takes the name; a `TensorAxis.label`
  becomes the name of the composite's set.
- *Components of components.* A stored component that uses components holds their copies already (11.10): they are
  copied with it, under the occurrence's prefix. Its bill stays its own; the composite's bill has a record for each
  of its own occurrences, as in the text.
- *The result* is the computation of the same text with the components written in it: the same records up to their
  ids, which the tests compare by a declared bijection (6.1).

**3. What does not change.** One `MathModel`, one `MathModelRun`, one plan (11.10, 7). The copies are made at the
translation, so a released composite keeps the body its components had when it was translated; its `modelHash`
covers the copies. A new version of a component is a new definition (`parentModelDefId`, 11.3); the where-used of
the bill (11.9) lists the composites to translate again.

**4. Which component.** The id names it, as for `model B ≔ A`. Its `releaseStatusId` decides whether it is taken
(11.12): with the defaults a cancelled or retired component is refused (`M039`), a deprecated one is taken with a
warning, any other status is taken.

**5. One coherent revision.** The components are read before the translation and the composite written after it.
A component replaced in between must not leave the composite with half of each version:

- Each component read is kept with the digest of its records (sha256 of the records in a canonical order).
- With `persist=true`, the transaction that writes the composite first locks the `MathModelDef` row of each
  component, in the order of their ids (`for update`), reads its records again and compares the digest. A difference,
  or a component gone, is `E036` ("the component … changed while the text was translated: translate it again"), and
  nothing is written. A replace of a definition locks its own `MathModelDef` row first, so the two wait for each
  other: the composite holds the old version whole, or the new one whole, or the call fails, never a mix.
- Without `persist`, the same check runs in a short transaction of its own, before any numerical work; its locks are
  released before the run starts.
- The authorization of the reads is the service's (11.4).

**Not used**, and why: the copy of the text under `definition-sources` (11.4), which no record points at, nothing
reads and may differ from the records; and a text rebuilt from the records, which would need an inverse for every
operation of the catalog.

**6. The tests.**

1. The four blocks of the proof loaded alone with `persist=true`; then `TinyBert.math` and `TinyGpt.math` with only
   their `uses` and bindings, translated with the components from the database: the same records as the compact
   texts with the blocks in them (311 and 304), each as many times, and the same bill.
2. The same through the server after a restart, the block files out of the way: the 15 values of each model against
   the fixture of Hugging Face within 1e-10 on Candle; one model and one run each.
3. Both models' bills name the same four `MathModelDef`s (`Tokens`, `Norm`, `Heads`, `Feed`), and the where-used of
   `Norm` lists both.
4. A component that is not in the database, cancelled or retired: `M039` naming it, nothing written.
5. A component in the text and one of the same id in the database: the text's is used.
6. The corpus with the vocabulary of the database and with that of the files: the same translations.
7. A component whose ids are sequence numbers: the same composite as with named ids, through the declared
   bijection; a component of the database that uses components; Unicode names; the bindings refused as in the text.
8. Two transactions at once, one replacing `Norm` and one writing a composite that uses it: the composite holds one
   version of `Norm` whole, or the call fails with `E036`; a failure in the middle of the write leaves nothing, seen
   from another connection.

### 11.12 The life of a composite

A composite is a definition (11.3) and moves through the statuses of `MathModelStatusFlow`. Its components decide
two things, both configurable on the `moqui-math` element of `MoquiConf.xml`:

| Setting | Default | What it decides |
|---|---|---|
| `component-refused-statuses` | `MathModelCancelled,MathModelRetired` | A component in one of these is refused at the translation (`M039`). |
| `component-warned-statuses` | `MathModelDeprecated` | A component in one of these is taken, with a warning in the result's `diagnostics`. |
| `approval-statuses` | `MathModelApproved,MathModelProduction` | Entering one of these needs every component in `component-release-statuses`. |
| `component-release-statuses` | `MathModelApproved,MathModelProduction` | The statuses a component of an approved composite may have. |
| `released-statuses` | `MathModelApproved,MathModelProduction,MathModelDeprecated,MathModelRetired` | A released definition is not replaced and its bill does not change (11.3, 11.9). |

- A status changes with `update#MathModelDefStatus` (`mathModelDefId`, `releaseStatusId`; `MATH_MODEL_EDIT`): the
  change needs a `StatusFlowTransition` of `MathModelStatusFlow` from the old status to the new one (a definition
  without a status may take any status of the flow). Writing `releaseStatusId` by other means is not checked.
- Entering a status of `approval-statuses` (`Tested → Approved`, `Approved → Production`, and `Tested → Production`
  directly) walks the bill (11.9) at every depth: every `MdctComponent` link that has not ended, those that start
  later included, must name a definition in `component-release-statuses`. A component without a status does not
  qualify. A refusal is `E035` and lists each component with its path and its status.
- A definition with nothing to compute, without `MathModelData` of its own (a reference that holds only links to
  documentation, `MmCntDocs`), does not enter a status of `approval-statuses` (`E035`): documentation does not promote
  a definition by itself.
- An experimental composite (a status outside `approval-statuses`, or none) may use components in any status but
  those refused.
- An approved composite keeps the copies made when it was translated (11.11.3): a later status of a component does
  not change it. The where-used of the bill (11.9) finds the composites to review when a component is deprecated or
  recalled.

### 11.13 Operations as inputs of a definition (higher order)

*Decided on 25 December 2026; implemented for the definitions of one text (the first slice of HigherOrderPlan.md D1,
H01–H02, and of CompositionPlan.md P1), and for a component with a formal stored in the database and used from there
(11.11) since 26 December 2026.*

A component may leave an operation open, as a residual block leaves open the layer it wraps: `y = x + F(x)` for any
`F` from `ℝ^X` to `ℝ^X`. The use says which operation `F` is. The composite is still expanded at translation (11.10):
after the binding, `F(x)` is ordinary formulas, and the run, the derivatives and the engines see nothing new.

**1. The formal.** In a component, a signature without `implemented by` declares an operation that the use gives:

```
definition Residual "x + F(x)" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X
  F : ℝ^X → ℝ^X
  y ≔ x + F(x)
```

- `F : D → C` is written as the signature of an opaque function (8.11, `opaque`), with the domains of section 3 over
  the sets of the definition, and units where the domains have them: `F : ℝ^X [m] → ℝ^X [N]`, a unit after a
  domain as after the domain of a `let` (2.3). Without `implemented by` it is a *formal*: an input of the component,
  as a set or an array without value is, that each use binds.
- The units of a formal are those of its variable `F.x` and its value `F.y`. Bound to a definition `L`, the unit of
  its argument is the unit of `D` and, when `L` declares its value, the unit of the value is the unit of `C`: a unit
  on one side and another unit, or none, on the other is refused (`M040`), never converted. An operation of the
  language binds a formal only when `D` and `C` have the same unit, or none; a function of the composite, when its
  variable has the unit of `D`.
- `F(e)` applies it. `e` has the domain `D` and the value has the domain `C` (`M004` otherwise). `F` is not a value:
  it is read only applied.
- A definition with a formal is a complete definition (11.10, 5): it is written, loaded and read back from the
  database on its own. A model of it alone does not run: `F` has no realization, and the check before computing
  refuses it with `E015`, as an input without value, naming `F`.

**2. The binding.** `r: F = A` binds the formal of the occurrence `r`, with the bindings of 11.10, 3. `A` is one of:

| `A` | `F(e)` becomes |
| --- | --- |
| an operation of the language that keeps the shape of its operand (`tanh`, `ReLU`, `σ`, `exp`, `SiLU`, …), when `D` and `C` are the same domain | that operation of `e` |
| a function of the composite with a rule (`g(z) ≔ W z`, 8.11) with one variable of domain `D` and a value of domain `C` | `g(e)`, a `TtFunctionValue` |
| a definition `L` of the text or of the database (11.11) | the formulas of `L`, copied with its argument bound to `e` |

- The *argument* of a definition `L` is its one input whose domain is `D`, once the sets of `L` in it are matched
  to those of `D` in order: the same kind of number, the same number of axes, and a set of `L` on an axis only where
  it is one of the sets `L` takes (`let X be a set`), never one it fixes (`let Z = {p, q, s}`). Its *value* is its one
  output that no other formula of `L` reads. When `L` declares its value (`let y ∈ ℝ^Z` and `y ≔ …`), that domain is
  matched to `C` with the same sets; when it does not, the shape of the value is checked where `F(e)` is read, as
  any shape (`M004`). When `L` has no input in `D`, or several, or several outputs that could be the value, the use
  names them: `r: F = Linear(x ↦ y)`. A name alone never decides: the domains do, or the use says.
- The other inputs of `L` are inputs of the operation, bound as those of an occurrence: `r: F.W = W` reads the
  composite's `W`; one that is not bound is the composite's input `r.F.W`. They are one record for every application
  of `F` in the component: `F` is one operation, and a training changes `r.F.W` once.
- A component of the database (11.11) with a formal is read from its records, never from a text: its
  `TtOperatorFormal` is the formal `F`, with `D` and `C` the domains of `F.x` and `F.y`, and each `TtFunctionValue`
  whose `TotSingle` is that formal is an application of `F`. An application whose argument is an input of the
  component, one of its formulas (`u ≔ 2 x` and `y ≔ F(u)`), or a number (`F(2) + F(3)`), is copied as the text
  copies it: with `A` a
  definition, its formulas with the argument bound to what the component's name stands for, and the application reads
  the value of the copy (`r.F.y`, or `r.F_1.y` and `r.F_2.y` with several); the records are those of the text. With
  `A` an operation of the language or a function of the composite, the application is the formula `r.F.y ≔ A(a)` of
  the definition (`r.F_1.y`, … with several): the same values as the text, with one formula more. An application
  whose argument is the application of another formal (`F(G(z))`, as `R ≔ F ∘ G` and `R(z)` give, 11.14) is
  copied after the inner one: `G(z)` first, its value `r.G.y`, then `F` applied to that value, `r.F.y`, the
  application of a function the text would write in one formula written as two. An application whose argument is
  another expression (`F(2 x)`) has no name to bind: in a component of the database it is refused (`M040`), and the
  component is written with the expression as a formula of its own.
- `uses Residual(Linear) as r` is short for `uses Residual as r` and `r: F = Linear`; with several formals the
  definitions are given in the order the formals are declared.
- A formal that a use does not bind, an `A` whose domains do not match (`D`, `C`, their units), a value of another
  shape (three numbers where `C` has two), a definition `L` with an objective (11.10, 4a), and a binding that would
  make a definition apply itself through its formals are refused (`M040`).

**3. The text and what it becomes.**

```
definition Linear "W x" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X, W ∈ ℝ^{X×X}
  y ≔ W x

definition Block "a residual layer" : DeepLearningModel, Inference
  let X be a set
  let a ∈ ℝ^X, M ∈ ℝ^{X×X}
  uses Residual(Linear) as r
  r: x = a, F.W = M
  out ≔ r.y
model b ≔ Block solved by Candle
```

After the expansion `Block` reads as if written by hand: `r.F.y ≔ M a`, `r.y ≔ a + r.F.y`, `out ≔ r.y`. The `x` of
`Linear` and the `x` of `Residual` never meet: each is renamed by its occurrence (`r.F`, `r`) before it is read, so a
formal cannot capture a name of the composite. With `F` applied twice in the component, the copies are `r.F_1` and
`r.F_2`, both reading `r.F.W`.

**4. The records.**

- In `Residual` alone: the formal is a `Transformation` `Residual_F` of type `TtOperatorFormal` (a new value of the
  `TransformationType` enumeration, no new field), `symbol` `F`, with a `TotFormalVariable` operand that is the
  `Tensor` `F.x` of domain `D` and a `resultTensorId` that is the `Tensor` `F.y` of domain `C`. `F(e)` is a `TtFunctionValue`, as the value of
  a declared function (8.11): `TotSingle` the formal, `TotVariable` its variable, `TotArgument` `e`. The signature is
  typed records, never a text to evaluate.
- In the composite: the copies of `Residual` and `Linear` as in 11.10, 5, with no formal left. The bill has one
  `MathModelDefComposition` for `r` (to `Residual`) and one for `r.F` (to `Linear`, `occurrenceName` `r.F`): which
  operation filled which formal of which occurrence is in the bill, and the where-used of `Linear` (11.9) finds
  `Block`.
- No new entity and no new field. A new one would need a text whose two different meanings give the same records.

**5. The checks of the first slice** (HigherOrderPlan.md D1), the numbers by hand (with units: `F : ℝ^X [m] → ℝ^X [m]`
bound to a `Linear` whose `x` is in metres and whose declared value is in metres translates; its `x` in seconds, its
value in seconds, `tanh` from metres to newtons, and a function whose variable has no unit are `M040`):

- `x = (1, 2)`, `W = diag(2, 3)`: `F(x) = (2, 6)` and `y = (3, 8)`; with `W` the identity, `y = (2, 4)`.
- the same with `F = tanh`, and with `F = g`, `g(z) ≔ W z`, a function of the composite: the same values for `g`.
- refused: a `Linear` whose value has three components where `X` has two; a formal not bound; a component whose formal
  is bound to the composite itself; `Linear` with two inputs of domain `ℝ^X` without `(x ↦ y)`.
- a symbol `x` inside `Linear` and one in `Block`: the values above, unchanged.
- a weight shared by two applications: the loss `½ (2w + 3w)²` at `w = 1` has the gradient 25, the sum of the 10 and 15
  of two separate copies; one SGD step of rate 0.01 gives `w = 0.75`.
- the composite loaded, the text taken away, run again from the database: the same values; `Residual` and `Linear`
  stored alone and used from the database (11.11): the same records as from the text, also with `F` applied twice
  (`r.F_1`, `r.F_2` reading one `r.F.W`) and applied to a formula of the component; `F = tanh` from the database: the
  values of the text; `F(2 x)` in a component of the database: `M040`.

**Left for later slices.** Ordered families of operations (`uses Expert as f_e, e ∈ E`, applied as `f_{I_j}(x)`),
the choice of a layer by cases: HigherOrderPlan.md D2–D4 and G3. Each comes with its own rule here before its code.
The routing of each token to `k` experts and recurrences with a state are written with the operations of the
language (11.15). The categorical form is 11.14.

### 11.14 Arrows composed in a definition (the categorical form)

*Decided on 26 December 2026 (CompositionPlan.md A1, the third authoring form of MC04).*

The same operation can be written with its argument (`y ≔ x + F(x)`) or as a composition of arrows, without it, as a
diagram is drawn: `R ≔ add ∘ (id × F) ∘ duplicate`, then `y ≔ R(x)`. The second form is notation: each application
of an arrow is rewritten into the formula with its argument before the expansion of 11.10, and gives the records of
that formula. A diagram has no records of its own, and nothing of it needs a new entity or field.

**1. The arrows.**

| Arrow | Takes | Gives |
| --- | --- | --- |
| `id` | a value `v` | `v` |
| `duplicate` | a value `v` | the pair `(v, v)` |
| `add`, `sub`, `mul` | a pair `(p, q)` | `p + q`, `p − q`, `p ⊙ q` |
| `A × B` | a pair `(p, q)` | the pair `(A(p), B(q))` |
| `A ∘ B` | what `B` takes | `A` of what `B` gives: `B` is applied first |
| an operation of the language of one operand (`tanh`, `ReLU`, `exp`, `σ`, …), a formal (11.13), a function of the definition with a rule (8.11), or another arrow of the definition | a value `v` | its value at `v` |

- `R ≔ A ∘ B ∘ …`, a formula whose right side is a composition, defines the arrow `R` of the definition; so does
  `R ≔ A × B` when neither side is a value of the definition (with two values, `a × b` is the cross product). `R` is not a
  value: it is read only applied, `R(e)`, with one argument; `e` is a name or a number, as the argument of a formal
  in a component of the database (11.13), so that `duplicate` never computes an expression twice.
- The names `id`, `duplicate`, `add`, `sub` and `mul` are the arrows of this table inside a composition; a name the
  definition declares as a value is not an arrow there. `×` between arrows is the product of the table, never the cross
  product of two vectors.
- The domains are those of the formula it becomes: `add` of two values of different shapes is the `M004` of the
  expression `p + q`.

**2. The text and what it becomes.**

```
definition Residual "x + F(x)" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X
  F : ℝ^X → ℝ^X
  R ≔ add ∘ (id × F) ∘ duplicate
  y ≔ R(x)
```

`R(x)`: `duplicate` gives `(x, x)`, `id × F` gives `(x, F(x))`, `add` gives `x + F(x)`. `Residual` is then the
`Residual` of 11.13, record for record, and every use of 11.10, 11.11 and 11.13 holds for it.

**3. Refused** (`M041`): an arrow applied to a pair where it takes a value (`tanh` after `duplicate`), or to a value
where it takes a pair (`add` alone); a composition whose result is a pair; an arrow that is not one of the table or
is a value of the definition; `R` read without being applied, or applied to two arguments or to an expression; an
arrow defined through itself.

**4. The checks.** `Residual` above and the one of 11.13 give the same records, alone and in `Block`, and the values
of 11.13, 5: (2, 6), (3, 8), (2, 4) with the identity; `R ≔ tanh ∘ add ∘ duplicate` gives `tanh(x + x)`; each refusal
of 3.

### 11.15 Routing and recurrence with the operations of the language

*Checked on 26 December 2026 (CompositionPlan.md A3, MC08–MC12).* Two patterns of the newer architectures need no
operator of their own: they are written with the operations that already exist, so a scientist changes the policy
in the text and no Rust changes. Nothing here needs a new entity, field or `Transformation` type.

**1. Routing to experts.** The router chooses, for each token, `k` of the experts and their weights; the choice is
data, so the same records choose other experts for another token. After the scores `s` and the outputs `Y` of the
experts:

```
R ≔ argsort(s; descending = 1)          % the experts, the best first; a tie keeps the first (a stable order)
I ≔ R[1:2]                              % k = 2
w ≔ gather(s; dim = 1, index = I)       % their scores, in the order of I
p ≔ w / sum(w)                          % Qwen: normalized; DeepSeek: 2 w / sum(w), and argsort(s + b) for the choice only
y ≔ sum(p ⊙ gather(Y; dim = 1, index = I)) + σ(0) h
```

Indices are 1-based, as everywhere in the text (2-bis c): an index read from a table (`let I ∈ ℤ^2`) is the
position of the expert, not a token id. This form computes every expert, as the dense reference does; a sparse plan
that skips the experts not chosen is a task of the provider and does not change the text.

**2. Recurrence with a state.** A state carried from step to step is a block `∀ ℓ ∈ L:` with `S⁽ˡ⁺¹⁾` (8.7): the
gated delta rule of HigherOrderPlan.md D3 is

```
let L = (0, 1)
let q⁽ˡ⁾, v⁽ˡ⁾, g⁽ˡ⁾ ∈ ℝ ∀ ℓ ∈ L
S⁽⁰⁾ ≔ 0
∀ ℓ ∈ L:
  D⁽ˡ⁾ ≔ exp(g⁽ˡ⁾) S⁽ˡ⁾
  S⁽ˡ⁺¹⁾ ≔ D⁽ˡ⁾ + k β (v⁽ˡ⁾ − k D⁽ˡ⁾)
  y⁽ˡ⁾ ≔ q⁽ˡ⁾ S⁽ˡ⁺¹⁾
```

**3. A state per use, a weight shared.** A component used with `uses` has no block `∀` and no family (`M039`, 11.10):
a recurrence over a component is written as an ordered family of occurrences of its step (11.10, 4b), each chain
with its own state and every step bound to one weight:

```
uses Step as a_ℓ, ℓ ∈ L
a_1: S = s₀, β = w
a_ℓ: S = a_{ℓ−1}.y, β = w, ℓ ∈ L ∖ {1}
```

A block `∀` inside a component (its names qualified with their superscripts, `a.S⁽ˡ⁺¹⁾`) is left for a later slice.

**4. Checks** (worked by hand, HigherOrderPlan.md D2 and D3), on the reference provider and on Candle:

- scores (0.6, 0.3, 0.1), experts (2, 4, 8), shared output 6: Qwen chooses (1, 2) with (2/3, 1/3) and gives 17/3;
  DeepSeek, with the correction (0, 0, 0.4) for the choice only and scale 2, chooses (1, 3) with 12/7 and 2/7 and gives
  82/7; the table (2, 3) gives 1.5, 0.5 and 16.
- the same records for the scores (0.05, 0.25, 0.70) choose (3, 2) with 14/19 and 5/19, 189/19; equal scores choose
  the first.
- S⁽⁰⁾ = 0, k = 1, β = ½, (q, v, g) = (1, 4, 0) then (2, 5, log ½): the state 2 then 3, the outputs 2 and 6; the
  control that forgets the state at step two gives 5.
- two chains of a step sharing w = ½: (4, 5) gives 2 then 3.5, (2, 2) gives 1 then 1.5, and one record for the weight.
- three blocks over `L = (1, 2, 3)` from the database: the records of the text, the occurrences `b_1`, `b_2`, `b_3`
  in the order of `L`.

### 11.16 A design pattern in a use

*Decided on 26 December 2026 (CompositionPlan.md A2, MC13–MC14).* A design pattern of the catalog (a `MathModelDef`
of type `MmtDesignPattern`, such as `PatternResidualBlock`) names a structure, not a computation: it has no records
of its own. Its implementations say that they follow it with a `MathModelDefComposition` of type `MdctImplements`
(11.9). A use may name the pattern, and the translation chooses the implementation:

```
uses PatternResidualBlock(Linear) as r
r: x = a, F.W = M
```

**1. The choice.** For a pattern of the database named in a `uses`, the server reads the definitions that implement
it at the time of the translation (an `MdctImplements` row whose `fromDate` is not after now and whose `thruDate`, if
any, is after now). The translation keeps those that fit the use, its contract:

- the use gives one operation for each formal of the implementation (11.13), and none when it has none;
- every name the use binds (`x`, and `F` of `F.W`) is an input or a formal of the implementation;
- the status of the implementation is one a component may have (11.12, `component-refused-statuses`).

One left is used in the place of the pattern, as if the text named it: its records are copied (11.11), the bill has
the row `MdctComponent` from the composite to the implementation, role the occurrence, never to the pattern, and the
translation says which one it took (the note `W042`). None left, or more than one, is `M042`, with the names: the
text then names the implementation itself, `uses ResidualLinear as r`. The first row found is never taken.

**2. A pattern is not a component.** A pattern written alone in the text, or read alone from the database, is not
expanded: `uses` of a pattern without implementations is `M042`; `store#MathModelDefComposition` refuses a row
`MdctComponent` to a pattern (11.9).

**3. What a run keeps.** The model's records hold the implementation, so the run is that of the implementation the
translation took: a later implementation of the same pattern changes nothing in a model already written. A new
translation of the same text may take another one, and says so in its note.

**4. Where it is used.** `get#MathModelDefComposition` with `toMathModelDefId` gives where a definition is used;
`get#MathPatternImplementations` gives the implementations of a pattern; with the implementation chosen above, the
composite is among the `usedBy` of the implementation, and the implementation among those of the pattern.

**5. Checks.** Three implementations of `PatternResidualBlock` in the database: `ResidualLinear` (the input `x`,
a formal `F`), `ResidualTanh` (`x`; `y ≔ x + tanh(x)`) and `ResidualGated` (`x`, `g`).
`uses PatternResidualBlock(Linear) as r` with `r: x = a, F.W = M` takes `ResidualLinear`, the only one with a formal,
and gives the records of `uses ResidualLinear(Linear) as r`; `uses PatternResidualBlock as r` with `r: x = a, g = c`
takes `ResidualGated`; with `r: x = a` alone `ResidualTanh` and `ResidualGated` both fit and it is `M042` naming both;
an implementation whose status is refused (11.12) is never taken; a pattern with no implementation is `M042`; the
bill names the implementation, never the pattern.

### 11.17 A record of Moqui as an input (`let c be an object`, `Body(c)`)

*Decided on 26 December 2026 (CompositionPlan.md B5, MC31; NotationFirst.md §9).* A model can read a value of a
record that another component owns: the title or the body of an article, the factor of a unit conversion. The text
names a *role*, the model says which object plays it, and a *projection* says what is read from its record:

```
definition Converted "A length through a conversion of the database" : LinearAlgebra
  let c be an object
  let x ∈ ℝ
  y ≔ Factor(c) x + Offset(c)

model inches ≔ Converted
  where c = "CoInchToCm", x = 2
```

Three facts stay apart, as in NotationFirst.md §9: the object (a `moqui.math.ct.CategoryObject`, which identifies
the record), the projection (what is read from it) and the value actually read at a run.

**1. The role.** `let c be an object` (`let a, b be objects`) declares a role: a `ParameterDef` `<Def>_c` of type
`PtCategoryObject` and a `Parameter` `<Def>_c` with `parameterAlias` `c` and no value. A role is no number: it is
written only as the argument of a projection; anywhere else it is `M043`.

**2. The object.** A model gives it in its where, by the id of the `CategoryObject`: `where c = "CoInchToCm"` is
a `Parameter` `<model>.c` of the role's `ParameterDef`, with `mathModelId` and `categoryObjectId`. The translation
does not read the object: whether it is there, and what it may read, is decided at each run (point 4). A model that
gives no object to a role it uses is `E037` at the run. A run's `inputs` do not give objects yet: an input for a role
is `E037`.

**3. The projection.** `Body(c)` names a `ParameterDef` of class `PcObjectProjection` by its `parameterDefId`
(`Body`); its `parameterCode` (`body`) is the name of a projection that the source of the object admits
(`moqui-math/object-source`, docs/CategoryObjects.md §1). The seed of moqui-math has `Title`, `Body`, `Factor` and
`Offset`; a component adds its own as data, known at the next translation (the vocabulary, section 5). Its record is
a `Transformation` of type `TtObjectProjection` with two operands: `TotSingle`, the role's `Parameter`, and
`TotParameter`, a `Parameter` of the projection's `ParameterDef` with no value. The type of the `ParameterDef` says
what is read:

- a number (`PtNumber` and the types under it): a scalar, used as any other;
- a text (`PtText` and the types under it): only the whole right side of a named symbol, `t ≔ Body(c)`, whose
  `ParameterDef` is then `PtTextLong`; the text is a result of the run. No operation of the language takes text yet
  (the tokenizers of NotationPlan.md N6): `t` in an expression, or a text projection inside one, is `M043`.

A projection of a symbol that is not a role, or with other than one argument, is `M043`.

**4. The run.** Before the engine, the server reads each projection through `resolve#CategoryObject`
(docs/CategoryObjects.md §3) with the user of the run: the object must be there, its source must admit its entity
and the projection, the user must have the source's permission, the record must be there and the projection must
give one field. A numeric projection must give a finite number. Anything else is `E037`, naming the symbol, the
role and the object, and never the value; nothing is computed. The engine then sees the number in the place of the
projection, as a constant (`TtFunctionValue` of a `Parameter` with `numericValue`); a text goes to the `results` of
the call without the engine, and is not written in the run's `results`: the text of a record stays where its
component keeps it, under its rules. The run's `parameters` keep, for each projection, `"objects"`: the role, the
`categoryObjectId`, its `categoryId` and entity, the projection and a SHA-256 of the value read, so that two runs of
the same record before and after a change of it tell which value each one read. The `modelHash` is that of the
model's records, not of the values read: a changed record is a new value, not a new model.

**5. What stays apart in the database** (CompositionPlan.md B5). Read back from the records alone, without the text:

| Pair | Where they differ |
|---|---|
| The title and the body of one article | the `ParameterDef` of the projection's second operand |
| Two objects in the two places of `Factor(a) − Factor(b)` | the order of the operands of the subtraction |
| Two models of one definition, other objects or other weights | the `Parameter`s of each model |
| One record read before and after a change | the SHA-256 in the `parameters` of each run |
| One record in two categories | two `CategoryObject`s, two ids in the models; `resolve#CategoryObject` checks the category |
| One function applied to two projections, its weights shared | the operands of the two applications, one weight |

**6. Checks.** `test/MathObjectInput.spec.js`, with two `UomConversion`s of the test (factor 2 and offset 1;
factor 3 and offset 5), a `CategoryObject` of each and one of the first in a second category:

- `Converted` with `x = 2` gives 5 for the first and 11 for the second, from the text and from `mathModelId` alone;
  the closure read back has the object, the two projections and their `ParameterDef`s;
- `d ≔ Factor(a) − Factor(b)` gives −1, and 1 with the objects swapped;
- `Title(article)` and `Body(article)` of one `AgreementItem` (admitted by mantle-compliance) give its title and its
  body in the results, and neither text is in the run's record;
- a change of the factor between two runs gives 9 in the place of 5, another SHA-256 for `Factor` and the same for
  `Offset`; the object of the second category gives 5 and its own `categoryId`; `g(v) ≔ w v` applied to
  `Factor(a)` and `Factor(b)` with `w = 10` gives 50;
- an object not in the database, a projection its source does not admit (`Factor` of an article), an object with no
  record and an input for a role are `E037`, with no number and without the text of the record;
- a role in an expression, a text in an expression and a projection of a number are `M043`
  (`crates/math-lang/tests/objects.rs` checks the records one by one).

The permission is that of the source, checked by `resolve#CategoryObject` with the user of the run
(docs/CategoryObjects.md §3, `test/CategoryObjectQuery.spec.js`).

### 11.18 A map chosen by its parameters (`Linear(W, b)(x)`)

*Decided on 26 December 2026 (NotationPlan N2, NotationFirst.md §4); one text.*

A book writes `f_θ(x)` or `Linear(W, b)(x) = W x + b`: the first parentheses choose the map, the second apply it.
The language reads that form as one function of all its variables, parameters first, as it reads `f_k(x)` (2.5):

```
definition Lin : LinearAlgebra
  let W, A ∈ ℝ^{2×2},  b, c, x, z ∈ ℝ^2
  Linear(A, c)(z) ≔ A z + c
  L ≔ Linear(W, b)
  y ≔ L(x)
  r ≔ x + L(x)
```

1. **The definition.** `Linear(A, c)(z) ≔ e` is the function `Linear(A, c, z) ≔ e` (8.11): the same records, a
   `TtFunctionValue` named `Linear` with its rule. Its variables take their domains from the `let`s, as those of
   any function. The two groups are what the declaration says: `(A, c)` the parameters, `(z)` the argument.
2. **The application.** `Linear(W, b)(x)` is `Linear(W, b, x)`. The flat spelling is allowed and gives the same
   records. The first parentheses hold as many items as the parameters, the second as many as the arguments.
3. **The specialization.** `L ≔ Linear(W, b)`, the parameters alone, names the map they choose: it is the function
   `L(z) ≔ Linear(W, b, z)`, with the argument names of `Linear`. `L(x)` applies it, and `L` binds a formal of a
   use as any function of the composite with a rule (`r: F = L`, 11.13). `L` is not a value: it is read applied.
4. **What is refused** (`M033`, with the form to write): the parameters with another count (`Linear(W)(x)`), the map
   with its parameters left neither applied nor named (`y ≔ Linear(W, b) + x`). Two parentheses after a name that
   the definition does not declare that way are never an application of a map: `g(x)(y)` with `g(z) ≔ …` keeps its
   reading of 2.5, the product `g(x) · (y)`.

Expressions are the same after the rewriting: the run, the derivatives and the engines see the function of 8.11.
With W = diag(2, 3), b = (1, −1) and x = (1, 2), `y` is (3, 5) and `r` is (4, 7) (NotationPlan N2, checks).
