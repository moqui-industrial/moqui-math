# Moqui Math | What a model means

**Required reading for the implementer • 26 December 2026**  
Read this first, then [the execution plan](AuditPlan.md) and [the verification register](release-checks.csv). This is a design decision record and a guide to the existing code. Proposals here are not parser promises.

Reviewed on GitHub through the connector. MR Moqui master `10d5d676d460081d208bf6ebc63a0bda18532636` and moqui-math mr-moqui `10f8785ed817b19ac0479da905903edc68723b0a` are independent reference points. Their joint deployment has not been tested here. Pin the actual compatible workspace before changing anything.

## 1. Why revisit the design now?

A request to save the boundary matrix of a mesh exposed three different questions. Which calculation produced these numbers? What does column 37 mean? Which scientific model used them? A previous proposal answered all three by extending the matrix and coordinate-system schema. The same questions can often be answered by the existing model context, ordered sets and run history. The first job is to find the smallest example that actually loses information.

Consider five reactors built to the same drawing. One reusable law describes the dynamics. Each installed reactor has its own identified coefficients and operating conditions. The next identification campaign may reorder the sensors and recalibrate one channel. A later engineer needs the coefficient, the physical variable it referred to, the active revision and the experiment that produced it. A correctly reloaded rectangle of numbers answers only the first question.

The analogy with SQL concerns the separation between a declarative request and its realization. A .math author writes an equation, a composition or a problem. The compiler emits the same logical entity records that a Moqui seed import can describe. Calculation may stay in memory. Persisted work must survive a restart and remain interpretable without the source text. An engine such as Candle can implement the numerical work while the model remains intelligible outside that engine. Neither a database write per arithmetic operation nor generation of procedural scripts is a design goal.

## 2. Start with the types MR Moqui already supplies

Read source references S01–S10 below. The type vocabulary has several distinct jobs.

| Layer | What it establishes | What the agent must preserve |
|---|---|---|
| mr-common-types.xsd | XML object names including Integer, Float, BigDecimal, Boolean, String and temporal types | Accepted XML spellings and where they apply |
| mr-entity-definition.xsd | Includes the common XSD and defines field-type-options such as number-integer, number-decimal, number-rate and number-float | Entity metadata, required fields, keys and relationships |
| MoquiDefaultConf.xml and active dialect | Configured storage and overrides. PostgreSQL explicitly maps number-integer to BIGINT and number-float to FLOAT8. Dictionary defaults for decimal and rate are NUMERIC(26,6) and NUMERIC(28,12) | Verify live DDL, precision, scale, nullability and driver conversion |
| Rust host and JS bridge | Host values include I32, I64, F64 and Decimal. In the reviewed Oxide conversion an unsafe I64 is rejected and Decimal is exposed as a host object | Preserve safe range, checked decimal operations and useful failure messages. Verify the active backend |
| Entity instances | Typed tuples with identity, relationships, authorization and business constraints | A population of records can supply a finite carrier after selecting a scope and data version |
| .math | Meaning of a symbol, domain, axes, physical units, role and requested operation | Reuse existing operations. Bind implementation and numeric policy when planning execution |
| Provider | Finite representation and implementation including solver tolerances | Reject unsupported semantics or document approximation explicitly |

A language can denote the mathematical real line. A machine float represents a finite set of values plus special values. A fixed-scale decimal can be exact for specified quantities within range. A Java or Groovy type name in legacy configuration is not evidence that the MR runtime executes that language. A database column name is insufficient evidence of the value reaching a provider.

**Reuse arithmetic at the implementation layer.** Addition already exists. The expression x+y still needs an AST node if a user wants to inspect, differentiate or rerun it. That record identifies the operation and its operands. There is no reason to create a second addition library, a MathModelDef per primitive or an enumeration of real numbers. Conversely, an explicitly supplied finite addition table or addition modulo three gives a genuinely different operation. Bind it through existing expressions, lookup or a registered provider.

A concrete discrepancy warrants testing. The Oxide bridge checks I64 precision. The helper to_f64 in services.rs casts I64 and parses Decimal and String as f64. The adjacent integers 9007199254740992 and 9007199254740993 can then coincide. This is a source-level risk, not proof that every endpoint accepts those values. An identifier, decision index or exact coefficient cannot silently change. A declared approximate observation may have a documented conversion. Trace consumers before modifying a shared helper.

The current Parameter.numericValue and several component realValue fields use number-float. Prove an exact path exists before claiming exact decimal or large-integer round trips. Where no exact path exists, reject the unsupported case early and report the gap. A string field that happens to hold digits is not a substitute for a numeric contract.

## 3. What owns what?

| Question | Existing home | Boundary |
|---|---|---|
| What exists? | Product, Device, Graph, Mesh, CategoryObject and ordinary entity records | Import, CRUD, browsing and structural inspection can stand alone |
| What does this operation mean? | Transformation and ordered TransformationOperand records, specialized entities | A small calculation can stand alone. An AST may refer to a registered implementation |
| Which laws, carriers and operations go together? | MathModelDef linked through MathModelData | Definition-level declarations are reusable. Model type and catalog tags describe, but cannot prove, a law |
| What was bound here? | MathModel, its meshId or graphId and its MathModelData | Concrete values, ordered members and physical context are instance choices |
| What happened? | MathModelRun and generatedByRunId for outputs | Separate completion, satisfaction, solver status, diagnostic and scientific result |
| What is reused? | MathModelDefComposition, occurrence names, component bindings and design patterns | Shared definition does not imply shared state. A template, its occurrences and its data have separate identities |
| Which systems can be composed? | CategoryObject, Morphism and the existing composition records | Typed interfaces can hide implementations. A service arrow remains a separately authorized integration point |

The architectural policy for this release is that scientific behavior defined over structural assets belongs under a model. A model can be ephemeral. An imported graph needs no dummy model. A Kirchhoff analysis binds the graph to a model which owns the law, assumptions and results. The same mesh may participate in heat, elasticity and electromagnetic studies.

MathModelData is the fact table that associates an object with an owner and purpose. The schema describes exactly one of mathModelDefId and mathModelId per row. Generated values belong to instances. Verify actual enforcement including direct seed loading. A matrix may exist independently and be consumed by several instances. A later use does not establish original authorship.

MathModelDefContent remains available for an implementation or artifact where a provider is insufficient. A .math composition should remain reconstructible through the entity records. Avoid author-defined database queries, entity definitions, arbitrary JS and procedural control flow in the mathematical language.

## 4. Sets, order, coordinates and provenance

The set mechanism already carries substantial information. A declaration uses an EnumerationType, associated as MmdtIndexType. For an instantiated ordinary set, Language.md §8.6 describes a component-free Vector with vectorSpaceEnumId pointing to an Enumeration of type EnumGroup. MathModelData links that vector as MmdpIndexSet. EnumGroupMember.sequenceNum starts at one for this path. Tuple sets have a tensor path. A group is an Enumeration record here. Do not invent an EnumGroup table.

Set membership and storage order answer different questions. When I={temperature, pressure}, permuting both the members and values leaves the observation unchanged. Permuting only the values changes it. Two axes of length two need not have the same members. For an explicitly ordered time domain a permutation can change the scientific result.

The seed comment at S16 mentions sequenceNum but the reviewed Eng2DEuclideanSpace, Eng3DEuclideanSpace and EngSpaceTime memberships omit it. BasicEntities makes this field optional. Check effective loading, ties and readers before supplying a migration. CoordinateSystemBaseVector examples use zero-based baseIndex. Mesh sparse triples also start at zero. Keep each convention local and verify conversions.

Three cases must remain separate.

1. An observation matrix is a family indexed by two finite sets. Sensor IDs are not necessarily geometric coordinates.
2. A linear map depends on a domain basis and a codomain basis. The existing space enum IDs may describe kinds of spaces without recording every actual member. An unlabelled positional matrix is still useful.
3. A change of geometric frame already has CoordinateSystemTransformation with sourceCoordinateSystemId, targetCoordinateSystemId and matrixId. This covers a change of frame. It does not settle every possible map between two abstract bases.

**Decision superseding MatrixBases.md for this review.** Freeze operandMeshId, operandMeshGroupId, domainCoordinateSystemId, codomainCoordinateSystemId, CoordinateSystemElement and Transformation.sourceHash. Freeze their associated new enum proposals too. Preserve the existing standalone get#MeshMatrix call and persist behavior during the audit. A standalone materialized matrix is a structural export. Only claim scientific lineage when the evidence survives reload. Do not silently reject current callers or create synthetic owners to make a test pass.

A MeshGroup currently selects MeshKCell records within one required meshId. Its members have an optional sequenceNum. The current matrix service returns IDs in ID order. A group’s membership order is not automatically the exported matrix order. For two coupled meshes first test two named model contexts and an explicit transfer. A parent mesh alone does not encode interpolation weights. Never join unrelated meshes by relaxing the same-mesh check.

## 5. What it takes to define an algebra

A carrier tells us which elements exist. A signature gives typed operation symbols and constants. Laws constrain their interpretations. A theory packages the signature and the laws. A concrete interpretation becomes a model of that theory when it satisfies those laws. In ordinary mathematics no database entity is mandatory. In Moqui Math, MathModelDef is a useful home for the reusable, inspectable specification and MathModel for a candidate realization.

S16 already distinguishes the taxonomy AlgebraicStructureType from the laws. AsAbelianGroup, AsZ3Group, AsField, AsModule and AsVectorSpace are useful labels. A parentEnumId navigation path cannot encode all inherited laws. MmtAlgebraic currently means algebraic equations. MmtDesignPattern is abstract and cannot be instantiated directly. Keep abstract catalog patterns separate from executable definitions. Reuse MdctImplements for pattern relationships and MdctComponent for bound occurrences where their contracts apply.

An expression P(a,b) = [a ⊕ b = b ⊕ a] is a predicate with free variables. Quantifying both variables makes a proposition. A model may assume it, require it, test it as an invariant or refute it with a witness. A theorem requires evidence for its stated scope. A successful finite check says exactly which carrier and operations were checked. It does not prove a theorem for every group.

Look first at TtEquality, TtMembership, logical operators, TpPredicate, TpConstraint, TpEquation and MmdpSymbolic. The last is a symbolic rule under constraints. Do not relabel an assumption as an established result. A purpose belongs on the owner link when the same predicate has different roles in two definitions. First demonstrate this with existing roles. Do not rely on descriptions, aliases or name prefixes for execution.

TtForAll currently describes repetition over an ordered set. Universal truth additionally needs conjunction of the predicate results. Existential truth needs a witness or disjunction. An empty universal statement is true and an empty existential statement is false. An empty carrier fails a separate group requirement for an identity. A time limit is inconclusive. A counterexample definitively refutes the checked property.

A useful existing entry point is find. Ask for a pair that violates commutativity. A returned pair must be rechecked under the same operation. Failure to find a pair proves the law only if the formulation covers the entire finite domain and the solver or enumeration establishes that no such pair exists. Numerical failure and relaxed tolerances cannot certify exact algebra.

### Worked example A · Addition modulo three

Use IDs z0, z1, z2 and explicitly associate them with values 0,1,2. Never infer numeric values from their spelling. A lookup table is sufficient. The following is data, not a new grammar.

| ⊕ | z0 | z1 | z2 |
|---|---:|---:|---:|
| z0 | z0 | z1 | z2 |
| z1 | z1 | z2 | z0 |
| z2 | z2 | z0 | z1 |

Designate z0 as identity and inverses (z0,z2,z1). Verify closure and commutativity on nine ordered pairs, both identities and inverse sides on three elements, and associativity on all 27 triples. For an isolated commutativity failure use the left projection a⊕b=a. It is closed and associative but fails commutativity for (z0,z1) and has no two-sided identity. For isolated associativity testing change only z1⊕z1 to z0 in the original table. At (z1,z1,z2) the left result is z2 and the right is z1. Report the other failing laws too.

### Worked example B · A two-dimensional space over two scalars

Use K={0,1} with addition modulo two and ordinary multiplication. Use V={(0,0),(0,1),(1,0),(1,1)} with componentwise addition modulo two. Multiplication by zero returns the zero vector and multiplication by one preserves v. Check the field first, then the additive group of V, then the action. The 64 vector triples test only additive associativity. Also check the 8 scalar-vector pairs for closure, 32 combinations for distribution over vector addition, 16 for distribution over scalar addition, 16 for compatibility and 4 for the scalar identity. The two unit vectors generate all four points uniquely.

Reuse the additive law definition with distinct bindings for K and V. If multiplication by zero is changed to return v, distribution over scalar addition fails for 0+0 and any nonzero v. An engine can compute this example with small integers or table lookup. There is no justification to materialize every vector of a large space.

### Categorical reading

For a commutative operation μ, the two maps μ and μ composed with the swap of the two arguments agree. An explicit diagram may use two parallel Morphisms and a MorphismEquation when the category and products are present. Storing an equation records the intended equality. It is not a proof engine. EndofunctorAlgebra is specialized and is not a catch-all for every classical algebra. A template is not automatically a functor. Ordinary mathematical authors may use formulas or component composition without populating categorical records for every element.

## 6. What success looks like

A reader can answer which model used a value, how it was encoded, what the axes meant, which operation was interpreted, which law was checked and what evidence exists. If an answer disappears after serialization, identify the first boundary that lost it. Preserve all supported cases. A minimal extension is the last option.

## 7. Pinned source map

The links identify observations from source inspection. They do not claim new runtime test results.

- S01 [mr-common-types.xsd · 67–77](https://github.com/moqui/mr-moqui/blob/10d5d676d460081d208bf6ebc63a0bda18532636/runtime/components/base/framework/xsd/mr-common-types.xsd#L67-L77)
- S02 [mr-entity-definition.xsd · 16–72](https://github.com/moqui/mr-moqui/blob/10d5d676d460081d208bf6ebc63a0bda18532636/runtime/components/base/framework/xsd/mr-entity-definition.xsd#L16-L72)
- S03 [BasicEntities.xml · 45–116](https://github.com/moqui/mr-moqui/blob/10d5d676d460081d208bf6ebc63a0bda18532636/runtime/components/base/framework/entity/BasicEntities.xml#L45-L116)
- S04 [MoquiDefaultConf.xml · 2457–2460](https://github.com/moqui/mr-moqui/blob/10d5d676d460081d208bf6ebc63a0bda18532636/runtime/components/base/framework/conf/MoquiDefaultConf.xml#L2457-L2460)
- S05 [MoquiDefaultConf.xml · 2715–2731](https://github.com/moqui/mr-moqui/blob/10d5d676d460081d208bf6ebc63a0bda18532636/runtime/components/base/framework/conf/MoquiDefaultConf.xml#L2715-L2731)
- S06 [object.rs · 54–66](https://github.com/moqui/mr-moqui/blob/10d5d676d460081d208bf6ebc63a0bda18532636/crates/moqui-lib/src/object.rs#L54-L66)
- S07 [convert.rs · 148–162](https://github.com/moqui/mr-moqui/blob/10d5d676d460081d208bf6ebc63a0bda18532636/crates/moqui-core/src/script/oxide/convert.rs#L148-L162)
- S08 [decimal.rs · 15–27](https://github.com/moqui/mr-moqui/blob/10d5d676d460081d208bf6ebc63a0bda18532636/crates/moqui-core/src/script/oxide/decimal.rs#L15-L27)
- S09 [services.rs · 441–451](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/src/services.rs#L441-L451)
- S10 [MathEntities.xml · 258–270](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/entity/MathEntities.xml#L258-L270)
- S11 [MathEntities.xml · 1225–1396](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/entity/MathEntities.xml#L1225-L1396)
- S12 [MathEntities.xml · 1653–1671](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/entity/MathEntities.xml#L1653-L1671)
- S13 [MathEntities.xml · 1876–1925](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/entity/MathEntities.xml#L1876-L1925)
- S14 [MathEntities.xml · 2492–2570](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/entity/MathEntities.xml#L2492-L2570)
- S15 [MathEntities.xml · 3904–3987](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/entity/MathEntities.xml#L3904-L3987)
- S16 [MathData.xml · 1129–1245](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/data/MathData.xml#L1129-L1245)
- S17 [Language.md · 1575–1586](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/docs/Language.md#L1575-L1586)
- S18 [Language.md · 1708–1716](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/docs/Language.md#L1708-L1716)
- S19 [lower.rs · 8562–8607](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/crates/math-lang/src/lower.rs#L8562-L8607)
- S20 [model.rs · 1078–1116](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/crates/math-engines/src/model.rs#L1078-L1116)
- S21 [MathServices.xml · 655–687](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/service/moqui/math/MathServices.xml#L655-L687)
- S22 [MatrixBases.md · 1–77](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/docs/MatrixBases.md#L1-L77)
- S23 [MathRunSettings.spec.js · 34–68](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/test/MathRunSettings.spec.js#L34-L68)
- S24 [clarabel_provider.rs · 235–266](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/crates/math-engines/src/clarabel_provider.rs#L235-L266)
- S25 [find.rs · 116–139](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/crates/math-engines/tests/find.rs#L116-L139)
- S26 [notation-verification.csv · 1–54](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/docs/notation-verification.csv#L1-L54)
- S27 [composition-verification.csv · 1–64](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/docs/composition-verification.csv#L1-L64)
