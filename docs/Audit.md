# Audit work log (AuditPlan.md)

The evidence record of [AuditPlan.md](AuditPlan.md), read after [SemanticFoundations.md](SemanticFoundations.md). Each
delivery says what was checked, on which revision, what changed and what is still open. The fresh statuses are in
[release-checks.csv](release-checks.csv), column `ReleaseStatus`; the historical columns are left as they came.

## Delivery A · R0 and R1 (26 December 2026, night)

### R0 · Pins

| Item | Value |
|---|---|
| moqui-math | branch `mr-moqui`, base `10f8785` (the plan's pin), changes of this delivery on top |
| MR Moqui framework | `moqui-industrial/mr-moqui` branch `codex-workbench` at `48f4f7820`. The plan pins `moqui/mr-moqui` master `10d5d67`, which is not in this checkout: the cited sources were read at the local revision, and the lines below are local |
| Database | PostgreSQL through the test runner (`moq test … `), a fresh database for each suite; the shared installation is never used |
| Dialect types (MoquiDefaultConf.xml, `database name="postgres"`) | `number-integer` → `BIGINT`, `number-float` → `FLOAT8`; `number-decimal` and `number-rate` keep the dictionary defaults `NUMERIC(26,6)` and `NUMERIC(28,12)` |
| Crate tests | default features and `--features fem`, never `--all-features` |

The live DDL was not read from the database: the column types above are those of the configuration, and the type
ledger says which values reach a provider, which is what decides a loss.

### Answers to the design check (AuditPlan.md §0)

1. **2⁵³ + 1.** PostgreSQL keeps it (`BIGINT`), the Rust host keeps it (`Value::I64`), the Oxide bridge refuses to
   give it to JS as a number (an unsafe integer), so a JS caller can only pass it as a string. Every engine computes
   in binary64, so the loss was at the one place that turns host values into engine numbers, `to_f64` in
   `src/services.rs`, which cast `I64` and parsed decimals and strings as `f64`: 9007199254740993 became
   9007199254740992 without a word, and so did the literal in a `.math` text (the lexer parses with `f64`). No stage
   between the caller and the engine knows whether a role is exact: the declared domain (ℤ, a set, a count) is known to
   the model view, after the conversion. So the rule is by the number, not by the role: a whole number that binary64
   holds is kept, one it does not hold is refused (Language.md 2.3). Set members given as numbers were already safe:
   the model refuses any member at or past 2⁵³ (`E006`, `member_names` in `model.rs`).
2. **Without the `.math` text** the records stay: `MathModelDef`; `Transformation` with its ordered
   `TransformationOperand`s (the operation and its operands, `parentTransformationId` for the tree);
   `ParameterDef`/`Parameter`, `Vector`/`Matrix`/`Tensor` and their components; the sets as an `Enumeration` of type
   `EnumGroup` with ordered `EnumGroupMember`s, named by a component-free `Vector`; and `MathModelData`, one owner per
   row (a definition or an instance) with its purpose. Generated results are rows of the instance with
   `generatedByRunId`. A run is a `MathModelRun` with its `parameters` (inputs, effective settings). That the closure
   reloads alone is checked by the source-free reruns (`MathFind.spec.js`, `MathStoredComponents.spec.js`).
3. **A frame change** is `CoordinateSystemTransformation` (source frame, target frame, the matrix), exercised by
   `test/MathFrames.spec.js`. **A change of storage order** is another order of the members of an index set
   (`EnumGroupMember.sequenceNum`), with the values permuted alike; the values by member are the same. R2 checks the
   second with the matrices of AuditPlan.md §3.2.
4. **A universal decision over a finite mask** is `¬any(¬m)` (`TtTensorAny`, `TtNot`, the table of Language.md 8.4): one
   boolean. `∀` (`TtForAll`) repeats a block over an ordered set and gives one result per member; it reduces nothing,
   so it certifies nothing by itself.
5. **To disprove associativity** without touching the approved example: a second model of the same definition with
   the mutated table as its own data (or a copy of the definition), run on its own. The approved records are not
   edited. R3 builds it.
6. **After the source mesh changes**: a result of a model run keeps its `generatedByRunId` and the run its inputs;
   a matrix saved by `get#MeshMatrix` alone keeps only its values and symbol. Which of mesh, group, k, row 1 and
   column 1 can be recovered in each case is R2's experiment 3, not assumed here.

### R1 · Type ledger

| Path | Comes as | Reaches the engine as | Policy (after this delivery) |
|---|---|---|---|
| `.math` literal | text | `f64` (lexer) | whole number in digits: exact or `M001`; fraction: nearest `f64`; exponent: nearest `f64` |
| run `inputs` scalar, list, map by member | `I32`, `I64`, `F64`, `Decimal`, `String` | `f64` (`to_f64`) | whole (`I64`, integral decimal, integral digit string): exact or refused naming `inputs.<name>`; `F64` and exponent strings as given |
| run `inputs` set members | strings, or numbers | names | numbers at or past 2⁵³: `E006` (unchanged) |
| entity projection (11.9) | field `Value` | `f64` | as the inputs, refused with the role and the object |
| sampled function services (`count`, `number`, `points`) | parameter `Value` | `f64` | as the inputs, refused by name |
| `get#MeshMatrix higherDimension`, `get#GraphMatrix` weight field | parameter / field | `f64` | as the inputs, refused with the mesh or graph |
| stored components and parameters (`realValue`, `numericValue`, `dimension`, …) | `FLOAT8` / `BIGINT` | `f64` | `stored_f64`: an inexact whole number is no number, so the reader refuses the record instead of using a neighbour; `whole()` of `sampled.rs` reads `I32`/`I64` directly |
| engine buffers, worker JSON | `f64` | `f64` | unchanged |

Decimals with a fraction (0.10 + 0.20) have no exact path: every engine computes in binary64, and the documented
contract is the nearest value (Language.md 2.3 and 11.1: "Engine and worker buffers remain f64"). NaN and infinities in
the inputs are passed on by design; each operation that cannot take them refuses them by its own code (`E014`, `E023`,
`E026`, `E032`, `E034`), and the probability functions give NaN where x is not a number (Language.md 8.4, Probability). Arithmetic agrees between the
reference engine and Candle on −1 mod 3 = 2, fmod(−1, 3) = −1, 7 mod −3 = −2, x + y, A B, A ⊙ A and 2 · A + 1
(`tests/numbers.rs`).

### Changes

- `src/services.rs`: `to_f64(v, name)` gives `None` for a non-number and an error for an inexact whole number;
  `stored_f64` for fields of stored records. Callers in `services.rs`, `sampled.rs`, `objects.rs`, `graph.rs`,
  `mesh.rs`, `learned.rs` updated.
- `crates/math-lang/src/lexer.rs`: `M001` for an inexact whole literal; the token stays so the text is still checked.
- Language.md 2.3: the rule. mr-l10n: the Italian of the new message.

### Evidence

- `src/services.rs` test `a_whole_number_is_exact_or_refused`: 2⁵³, −(2⁵³ − 1), 2⁶⁰, `i64::MIN`, `i32::MAX`, 0.10,
  `"00017"`, `"9.007199254740993e15"`, 10²⁰ kept bit for bit; 2⁵³ + 1 (`I64`, decimal, decimal with scale, digit
  string, negative), `i64::MAX` and a 42-digit string refused by name; a list input refused before the engine.
  Mutation: the old cast of `I64` back in makes it fail; restored.
- `crates/math-lang/src/lexer.rs` test `a_whole_number_binary64_cannot_hold_is_refused`.
- `crates/math-engines/tests/numbers.rs` on `MmsmReference` and `MmsmCandle`.

### Open in R0–R1

- R002: an upgrade of a database that already has the seed was not run; every suite loads a fresh one.
- R003: the inventory of entities, readers and writers (next).
- R007: the JS side of the integer edges was read in the framework source, not run.
- R009: identifiers such as `"00017"` are kept as names in sets and read as numbers in numeric inputs (Language.md
  8.10); `text-indicator` Y/N against booleans and solver 0/1 not probed yet.
- R011: units in the offline vocabulary (the watt is missing there) — known gap, not probed again.
- R013: `compare#MathVocabulary` with a new test unit not rerun at this revision.
