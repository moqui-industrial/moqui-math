# MathModelDef Navigable Catalog

## Overview

The `MathModelDef` catalog adds multi-axis taxonomy navigation and search over mathematical model definitions without altering existing model types, `.math` compilation, execution semantics, or composition links.

- **Schema** (`entity/MathEntities.xml`):
  - `moqui.math.MathModelDefCategory` (`use="configuration"`, `cache="never"`, `enable-audit-log="true"`)
  - `moqui.math.MathModelDefCategoryRollup` (temporal DAG edge with `[fromDate, thruDate)` validity, unique index `MMDCATR_EDGE_START`)
  - `moqui.math.MathModelDefCategoryMember` (temporal membership linking a category to a `MathModelDef`, unique index `MMDCATM_DEF_CAT_ST`)
  - Inverse relationship `categoryMembers` added to `MathModelDef` (existing fields untouched).
- **Seed data** (`data/MathModelDefCategoryData.xml`):
  - 1 `EnumerationType` (`MathModelDefCategoryType`)
  - 6 classification axes (`MdctyDiscipline`, `MdctyDesignPattern`, `MdctyArchitecture`, `MdctyTask`, `MdctyApplication`, `MdctyCollection`)
  - 52 categories, 47 rollup edges, 27 memberships reusing the 9 existing `MmtDesignPattern` definitions in `data/MathData.xml` (133 records total).
  - Static validator: `scripts/verify_math_catalog.py`.
- **Security** (`data/MathSecurityData.xml`):
  - Permissions: `MATH_CATALOG_VIEW`, `MATH_CATALOG_EDIT` (granted to `ADMIN`).
  - Artifact group `MOQUI_MATH_CATALOG_APP` for `component://moqui-math/screen/MathCatalog.xml`.
  - Services inherit `MOQUI_MATH_SERVICES` authz and enforce `MATH_CATALOG_VIEW` / `MATH_CATALOG_EDIT` server-side in `Catalog.js`.
- **Configuration** (`MoquiConf.xml`):
  - `catalog-page-size="50"`
  - `catalog-max-page-size="200"`
  - `catalog-max-nodes="5000"`
  - `catalog-max-paths="500"`
  - `catalog-max-depth="16"`
  - Screen mounted at `/qapps/MathCatalog` via `<screen-facade>` under `component://webroot/screen/webroot/apps.xml`.

## Services (`service/moqui/math/MathServices.xml`, implemented in `Catalog.js`)

| Service | Permission | Purpose |
|---|---|---|
| `store#MathModelDefCategory` | `MATH_CATALOG_EDIT` | Create or update a category (`categoryTypeEnumId` immutable after creation). |
| `store#MathModelDefCategoryRollup` | `MATH_CATALOG_EDIT` | Create or update a rollup edge with axis `forUpdate` lock, overlap check, and temporal cycle check. |
| `close#MathModelDefCategoryRollup` | `MATH_CATALOG_EDIT` | Close an open rollup edge by setting `thruDate` without deleting history. |
| `store#MathModelDefCategoryMember` | `MATH_CATALOG_EDIT` | Create or update a membership with axis lock and overlap check. |
| `close#MathModelDefCategoryMember` | `MATH_CATALOG_EDIT` | Close an open membership by setting `thruDate`. |
| `validate#MathCatalog` | `MATH_CATALOG_VIEW` | Scan all categories, rollups, and memberships for invalid types, missing FKs, cross-axis edges, overlaps, and temporal cycles. |
| `get#MathCatalogRoots` | `MATH_CATALOG_VIEW` | Return active root categories (no active parent in the same axis) at `asOf`. |
| `get#MathCategoryChildren` | `MATH_CATALOG_VIEW` | Return direct active children with batch-computed `hasChildren` flag. |
| `get#MathModelDefCategories` | `MATH_CATALOG_VIEW` | Return direct active categories and optional root-to-category paths (preserving diamond paths). |
| `find#MathModelDefsByCategory` | `MATH_CATALOG_VIEW` | Multi-axis search (union within axis, intersection across axes) with descendant expansion, deduplication before pagination, and explicit `E043` limit checks. |
| `get#MathPatternImplementations` | `MATH_CATALOG_VIEW` | Return direct `MdctImplements` definitions for a `MmtDesignPattern` at `asOf`. |

### Error Codes

- `E040`: Missing permission (`MATH_CATALOG_VIEW` / `MATH_CATALOG_EDIT`) or invalid/empty required input.
- `E041`: Rule violation (invalid axis enum, missing FK, immutable field change, self-loop, cross-axis edge, overlapping interval, already closed edge/membership, non-pattern target).
- `E042`: Temporal cycle detected (including future intervals, diamonds, or DB-injected cycles detected by `validate#MathCatalog` / `expandDescendants`).
- `E043`: Configured traversal limit exceeded (`catalog-max-nodes`, `catalog-max-paths`, `catalog-max-depth`).

## Existing `MathModelDef` Field Usage (Preserved Unchanged)

Observed via `git grep` prior to any deprecation decision:

- `modelTypeEnumId`: Core discriminator referenced by `crates/math-lang/src/parser.rs`, `crates/math-lang/src/lower.rs`, `data/MathData.xml` (9 `MmtDesignPattern` rows), `test/math/*.expected.xml`, and `Catalog.js` (`MmtDesignPattern` check).
- `usageContextEnumId`: Parsed and lowered by `crates/math-lang/src/parser.rs` and `lower.rs`; present in `test/math/*.expected.xml` and transformer fixtures.
- `parentModelDefId`: Revision lineage field defined in `entity/MathEntities.xml` (`MathModelDef`, L1896–L1912) for `replace=true` semantics.
- `domainEnumId`: Present on `MathModelDef` (`entity/MathEntities.xml` L1900) and `NormResult` (L1621).

None of these fields were modified or removed.

## Verification Matrix (C01–C26)

Test spec: `test/MathCatalog.spec.js` (15/15 features passed on isolated `--db fresh` PostgreSQL run). Static validator: `scripts/verify_math_catalog.py` (`PASS`). XML/JS check: `moqui check runtime/components/addon/moqui-math` (`0 errors, 0 warnings`). Regression: `test/MathComposition.spec.js` (10/10 features passed). Combined run: **`25 features: 25 passed, 0 failed, 0 ignored, 0 skipped` (exit code 0, zero data-file load errors)**.

| Case | Status | Notes |
|---|---|---|
| C01 | PARTIAL | Seed counts (6 axes, 52 categories, 47 rollups, 27 memberships) and `validate#MathCatalog` pass; second load + restart record-by-record diff not yet automated. |
| C02 | STATIC ONLY | No Mantle dependency (`component.xml` unchanged); upgrade over a pre-populated DB not yet automated. |
| C03 | PASS | Empty name (`E040`), invalid axis (`E041`), missing def (`E041`). |
| C04 | PASS | Self-loop (`E041`), 3-node cycle (`E042`), cross-axis edge (`E041`). |
| C05 | PASS | Adjacent reversal `[1,5)` + `[5,9)` allowed; at `5` only second edge active. |
| C06 | PASS | Future overlapping cycle `[1,10)`, `[4,8)`, `[6,12)` rejected (`E042`). |
| C07 | PASS | Non-overlapping cycle `[1,4)`, `[3,6)`, `[5,8)` allowed. |
| C08 | PASS | Diamond future cycle rejected regardless of traversal order (`E042`). |
| C09 | PASS | Overlap rejected (`E041`), adjacent intervals allowed. |
| C10 | PASS | Reopen after close allowed; closing an already closed record rejected (`E041`). |
| C11 | PASS | DB-injected cycle caught by both `validate#MathCatalog` and `expandDescendants` (`E042`). |
| C12 | PASS | `MdcEstimation` diamond produces >= 2 paths for `PatternStateEstimator`. |
| C13 | PASS | 9 patterns under `MdcPatterns`: 5 structural, 2 behavioral, 1 creational, 1 numerical, 0 direct on root. |
| C14 | PASS | Multi-page DB pagination (`pageSize` 1, 2, 5) produces disjoint, identical order, complete sets; exact sorted ID assertions verified for `MdcStructural` (5), `MdcBehavioral` (2), union (7), `MdcBehavioral`∩`MdcEstimate` (`PatternStateEstimator`), `MdcStructural`∩`MdcEstimate` (`[]`), `MdcDisciplines`∩`MdcBehavioral` (2), `MdcCreational`∩`MdcIdentify` (`PatternIdentification`). |
| C15 | PASS | `MdctImplements` vs `MdctComponent` separation verified via `get#MathPatternImplementations` and `usedBy`. |
| C16 | NOT RUN | Automated end-to-end run against approved definition + execution run not yet added to spec. |
| C17 | PASS | `MdctReplacement` revision isolation: closing `RevA` membership leaves `RevB` intact. |
| C18 | NOT RUN | Multi-transaction barrier concurrency test not executed in single-session spec runner. |
| C19 | NOT RUN | Disjoint-edge concurrent cycle test (`A->B` + `C->D`) pending multi-session harness. |
| C20 | PARTIAL | Curator, reader, and no-access server-side permissions verified in `MathCatalog.spec.js`; partial-visibility and UI row filtering not run. |
| C21 | PARTIAL | Custom axis and Unicode homonym categories created without code changes in service layer; UI renders dynamic axes from roots/children inside `canView` (browser proof pending C24). |
| C22 | NOT RUN | 1,000/10,000 and 10,000/100,000 performance benchmarks not run. |
| C23 | PASS (DAG depth) | `expandDescendants()` computes exact longest path in Kahn's topological sort (`A->B->C->D` + shortcut `A->C` with `maxDepth=2` raises `E043`; `maxDepth=3` passes). |
| C24 | NOT RUN | Interactive browser navigation proof on `/qapps/MathCatalog` pending live server run. |
| C25 | NOT RUN | Mid-import rollback fault injection pending isolated DB import script. |
| C26 | PARTIAL | `MathComposition.spec.js` 10/10 passed on clean rebuilt DB; full Rust compiler regression suite not re-run. |

### Review Follow-up (After `8e7eef4`)

- **P0 DAG longest-path depth (`expandDescendants`)**: Integrated longest-path distance `d(v) = max(d(v), d(u) + 1)` into Kahn's topological sort with an index-pointer queue (no `Array.shift()`). Added regression test for `A->B->C->D` + shortcut `A->C` (`maxDepth=2` => `E043`, `maxDepth=3` => 4 nodes).
- **P1 unified timestamp parsing (`CatalogTime.js`)**: Extracted shared `millis()` helper used by both `Catalog.js` and `Composition.js`, verified against `2026-12-24T10:15:30.500Z`, `2026-12-24T11:15:30.500+01:00`, and `2026-12-24T05:15:30.500-05:00`.
- **P1 UI access guard, lazy category loading, and filter propagation**: Moved category loading inside `<if condition="canView">`, replaced the unbounded `allCategoryList` query with roots + direct children of the selected category, and propagated `categoryIds`, `categoryTypeEnumId`, `includeDescendants`, `searchText`, `modelTypeEnumId`, `releaseStatusId`, `asOf`, and `pageSize` on all navigation links.
- **P1 exact `C14` ID sets**: Added exact sorted ID assertions for all 5/2/7/2 sets in `test/MathCatalog.spec.js`.
