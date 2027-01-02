# Dimensional analytics in Moqui Math

**Plan for future releases · User guide and implementation contract**

A monthly revenue report, a forecast and an inventory constraint should be able to use the same approved series. The analyst needs to know what a number measures, which period it covers and what can be summed. Knowing the join path from a credit note to its accounting entries belongs to the source owner.

This plan covers the mathematical layer. The worked extraction examples below belong **only in documentation**. They install no job, service, seed, schema or dependency on an ERP. The [language specification](../docs/Language.md), [record definitions](../entity/MathEntities.xml) and [consumer contract](../docs/RelationsForConsumers.md) describe the existing runtime. The BI patterns, execution planning and cross-provider acceptance tests here are prospective.

## 1. Decisions and boundaries

- An application developer owns DDL, approved views, permissions, source selection, period closure, dimensions and unit policy. An analyst chooses a published dataset and composes named formulas. SQL remains a useful independent reference for checking the result.
- Use existing MR Moqui ServiceJob scheduling to call application services after daily or period close. A schedule is a wake-up time. Eligibility depends on the source's release or posting state and the agreed cutoff. Leave DataFeed and DataDocument unchanged. Neither participates in this baseline.
- Keep ERP semantics at the boundary. Publish generic vectors, matrices, tensors, tuple sets and graphs under an explicit contract. Reuse an existing fact table where it is authoritative. A new fact entity for every measure is unnecessary.
- Keep TensorAxis structural. CoordinateSystemAxis describes indexing. The business meaning, time policy, source lineage and aggregation rules belong to the approved model and dataset contract. No generic entity keys on TensorAxis, no cloned ordered member groups per run.
- Use the existing model catalog for reusable patterns, composition and revisions. Use declarative Transformation expressions for the computation. A new entity, operator or provider requires an example the current model cannot represent.
- Keep the analyst's expression independent of storage and hardware. SQL delegation is an optimization for eligible stored rows. Engines can also run on CPU. GPU execution depends on provider capabilities and the cost of moving data.

```mermaid
flowchart TD
    A["Business close"] --> B["ServiceJob"]
    B --> C["Application extraction service"]
    D["Approved ERP records"] --> C
    C --> E["Validate and reconcile"]
    E -->|pass| F["Published dataset revision"]
    E -->|fail| G["Diagnostics and previous revision"]
    F --> H["Named arrays and relations"]
    H --> I[".math expressions"]
    I --> J["Report"]
    I --> K["Forecast"]
    I --> L["Optimization"]
```

**Read the diagram from the middle.** A model reads a complete revision. A failed refresh leaves the previous revision available with its actual cutoff. The report must show that cutoff. A user who needs today's figures can see when yesterday's results are stale.

## 2. A worked example for analysts

A manufacturer invoices four lines over two months. All values in this example are net of tax, in EUR, in one operating organization. An event is one posted invoice line identified by its complete source key. Two events can land in one cell.

| Event | Customer | Product | Period | Units | Net EUR |
|---|---|---|---|---:|---:|
| e1 | North | A | January | 2 | 100 |
| e2 | North | A | January | 3 | 150 |
| e3 | South | B | January | 4 | 320 |
| e4 | South | A | February | 1 | 60 |

The event representation preserves all four records. Define ordered sets E, C, P and T for events, customers, products and periods. Let v be the revenue vector over E. Each event has a customer, a product and a month. Call the three membership relations U, V and W. The revenue cube is

$$
R_{cpt}=\sum_{e\in E}v_e\,\mathbf{1}(U_{ec})\,\mathbf{1}(V_{ep})\,\mathbf{1}(W_{et}).
$$

This equation specifies a result. An implementation can group the four event keys directly. It should never allocate the Cartesian product of events and dimensions just to evaluate a sum. Preserve an event reference for drill-through when authorized.

For January, North/A is 250 EUR and South/B is 320 EUR. January totals 570 EUR. February totals 60 EUR. The grand total is 630 EUR on ten units. The overall price per unit is 63 EUR. Averaging the four line prices would give 60 EUR and answer a different question.

### From SQL to a model

Here closed_lines is an illustrative, approved relation. Its invoice and credit policy has already been applied. This is the independent SQL oracle for the product-by-period result.

```sql
SELECT product_key, period_key, SUM(net_eur) AS revenue
FROM closed_lines
WHERE publication_id = :publication
GROUP BY product_key, period_key
```

The same reduction in model notation follows. This is the target binding of a published cube to existing mathematical notation. The dataset name is supplied by the caller, with the members of C, P and T and a compatible R. No ERP query is embedded in the text.

```text
definition MonthlyRevenue : LinearAlgebra, Analysis
  let C, P, T be ordered sets
  let R ∈ ℝ^{C×P×T}
  S_{pt} ≔ Σ_{c∈C} R_{cpt}

model monthly_revenue ≔ MonthlyRevenue solved by Direct
```

For P = (A, B) and T = (January, February) the expected result, under an explicit zero-for-no-sales policy, is

| EUR | January | February |
|---|---:|---:|
| A | 250 | 60 |
| B | 320 | 0 |

A missing extract is unknown. A confirmed period without sales is zero. SQL returns no B/February row here. Apply the agreed completion policy before comparing arrays. In a notebook the numerical reduction on a dense array with the same axis order is `R.sum(axis=0)`. A named dimension reduces the risk of summing the wrong axis after reordering.

## 3. Materializing stable data in an application

### Publication contract

Before the first run, agree on the following information. Keep it in the application's existing configuration, model metadata and versioned manifests where possible. These are logical requirements, not proposed table columns.

| Contract | Example | Validation |
|---|---|---|
| Identity and access | Organization, dataset, permitted role | Authorize extraction and subsequent reads independently |
| Grain | One posted line, then one cell per customer/product/month | Complete keys, no duplicate event after a join |
| Time | Business zone, half-open period [start,end), close timestamp, correction cutoff | Explicit zone and boundary tests, including daylight saving |
| Inclusion | Approved source types, states, signed returns and credit policy | Exclude drafts and intercompany traffic if specified by the owner |
| Measures | Net EUR in exact cents, units by product | No mixed units or currencies without recorded conversion |
| Coordinates | Ordered keys, dimension role, effective version | Reject collisions, unmatched keys and unexplained permutations |
| Validity | Observed, known zero, unknown, inapplicable | Separate masks where necessary |
| Reproducibility | Source revision, selection parameters, extraction version, control totals, hashes, model revision | Rerun and reconcile to an independent control total |

The service account may see records the analyst cannot. A materialized result must retain its organizational and access boundaries. Check the same restrictions on raw content, exports, cached results and drill-through. Avoid copying personal details into labels or public examples.

### Example A · Net sales after close

This is illustrative application pseudocode. Replace status names, keys, joins, ownership rules and currency policy with those of the installed application. The helpers below describe responsibilities. They are not new MR Moqui APIs.

```text
buildClosedSales(organization, period, cutoff, sourceRevision)
  require an authorized job identity and a confirmed close
  open a consistent source snapshot or use the approved close export
  read qualifying Invoice headers and InvoiceItem rows with their complete keys
  resolve Product, party, currency and category versions effective for each event
  retain each source line once, applying signed amounts and the agreed tax policy
  map original keys to ordered coordinates and validate every membership
  stage separate revenue and quantity arrays with a shared coordinate contract
  compare event count, currency subtotals and exact totals with independent SQL
  publish the complete revision atomically or discard the staging reference
```

The following XML shows how the owning application might register the job. The service name is illustrative. Keep the example paused. The deployer checks scheduler time zone, organization scope and actual posting window before enabling it. Calculate the last **closed** period inside the service.

```xml
<entity-facade-xml>
  <moqui.service.job.ServiceJob jobName="ExampleClosedSales"
      serviceName="example.analytics.SnapshotServices.build#ClosedSales"
      cronExpression="0 15 2 * * ?" paused="Y"/>
  <moqui.service.job.ServiceJobParameter jobName="ExampleClosedSales"
      parameterName="organizationPartyId" parameterValue="EXAMPLE_ORG"/>
</entity-facade-xml>
```

### Example B · Daily inventory

Schedule a separate application service after the inventory cutoff. Select the authoritative closing balance per product, warehouse and day, or reconstruct from a verified opening balance and signed movements. Never sum every historical closing balance. A missing count and a stockout must be distinguishable. Publish quantity, validity and cutoff together. Check opening + receipts − issues ± adjustments = closing for each eligible product and warehouse.

### Example C · Manufacturing milestones

At the end of a shift, select released order lines and qualifying workflow events up to the cutoff. Record the permitted occurrence of each milestone under an explicit first, last or attempt policy. Publish a time matrix and a reached mask. Preserve the event history when rework can revisit a milestone. A shipment that has not happened has no duration.

### Retry, correction and retention

1. Use a logical publication key derived from dataset, organization, source cutoff and contract revision. Acquire the application lock for this scope. The same key and identical source digest reuse one publication. A changed input requires a new revision or an explicit conflict.
2. Stage partitioned content outside the active revision. Check the shape, coordinate order, checksums and business totals. Recheck the close token before the short transaction that switches the active reference. A concurrent reader sees one complete version.
3. On failure retain the previous reference. Clean only unreferenced staging artifacts owned by the job. On retry resume verified partitions or rebuild deterministically.
4. A late credit of 20 EUR in January produces January 550 and total 610 under a restatement policy. Under a current-period adjustment policy the original January stays 570. Do not mix the two policies. A withdrawn or replaced source invalidates dependent current results.
5. Keep historical outputs interpretable only with their matching model and publication. If the matching sources are unavailable, label them non-reproducible and require a rebuild. Never silently reinterpret values under new axes. No new frozen-order subsystem.

## 4. Kimball patterns as reusable mathematical structures

Grain comes first. A measure is a function over the chosen grain. Different units generally warrant separate arrays with aligned axes. A common length alone never establishes a common dimension.

| Pattern | Representation | Question and invariant |
|---|---|---|
| Transaction fact | Event set E, measure vectors and relations to dimensions | Which line contributed? Keep e1 and e2 distinct. |
| Periodic snapshot | Inventory I over product × warehouse × day | What was held at close? Sum sites at one instant, select or average over time. |
| Accumulating snapshot | Order × milestone time matrix with a Boolean mask | How long between start and finish? Both endpoints must be present. |
| Factless fact | Boolean relation over finite sets | Which combinations occurred? Repeated events need a separate count. |
| Conformed dimension | Shared ordered domain and effective revision | Can sales and production align on product and time? |
| Role-playing dimension | One date domain used on different axes | Order date and ship date remain distinct roles. |
| Slowly changing dimension type 1 | Latest approved attribute mapping | Rebuild affected reports under a declared current-state policy. |
| Slowly changing dimension type 2 | Versioned member keys with effective intervals | Map at event time and reject overlapping assignments. |
| Degenerate dimension | Source identifier carried on the event | Drill through to the invoice without a new descriptive dimension. |
| Junk dimension | Valid tuples of small categorical flags | Enumerate admitted combinations only. |
| Bridge | Boolean or weighted relation | For allocation, weights sum to one per source. For membership, overlapping groups can double count. |
| Hierarchy | Parent relation, optionally a graph with reachability | Check cycles and multiple paths. A descendant contributes once per chosen ancestor unless explicitly allocated. |
| Aggregate fact | Reduction at a new declared grain | Retain links to the lower grain. A sum cannot be inverted. |
| Non-additive measure | Numerator and denominator reduced separately | Compute ratios after aggregation and define the zero-denominator outcome. |
| Drill-across | Independent reductions to conformed axes | Join totals by keys only after each process reaches the common grain. |

```mermaid
flowchart TD
    E["Invoice line events"] --> S["Revenue by customer, product, month"]
    P["Product keys"] --> S
    P --> Q["Output by product, machine, month"]
    T["Calendar"] --> S
    T --> Q
    S --> A["Reduce customers"]
    Q --> B["Reduce machines"]
    A --> C["Align product and month"]
    B --> C
    C --> D["Report or model input"]
```

**Worked drill-across.** Two sales rows of 2 and 3 units and two production rows of 4 and 6 units refer to the same product and month. Joining raw rows produces four pairs and incorrect totals 10 and 20. Reduce independently to 5 sold and 10 produced. A stock balance compares quantities under compatible units. Revenue cannot be subtracted from production volume.

## 5. Relational algebra and OLAP

### Replacing a reporting query at the analyst boundary

An application keeps the approved extraction and control query. The analyst starts with a published event domain. This diagram follows one query through two implementations. Compare keys, validity and totals at the same grain.

```mermaid
flowchart TD
    A["Closed invoice lines"] --> B["SQL control query"]
    A --> C["Published event measures"]
    B --> D["WHERE and JOIN"]
    C --> E["Filter mask and key alignment"]
    D --> F["GROUP BY product and month"]
    E --> G["Reduce the event axis"]
    F --> H["Compare product-month cells"]
    G --> H
    H -->|equal| I["Release report"]
    H -->|different| J["Inspect keys, units and missing data"]
```

### Membership and multiplicity

```mermaid
flowchart TD
    A["Two sales of product A"] --> B["Event 1 · EUR 100"]
    A --> C["Event 2 · EUR 150"]
    B --> D["Customer bought A"]
    C --> D
    B --> E["Revenue for A"]
    C --> E
    D --> F["Boolean OR · true"]
    E --> G["Numeric sum · EUR 250"]
```

A Boolean join can drop repeated witnesses. A monetary total must count both sales exactly once. Preserve the event key until reduction.


Treat a finite relation as a set of tuples or a characteristic array. A SQL bag needs multiplicities or an event axis. A Boolean product states existence. It discards the number of matching paths. A numeric contraction can preserve counts or weighted amounts. Translate only after the distinction is explicit.

| Query or BI operation | Proposed lowering | Check before delegating |
|---|---|---|
| WHERE, slice and dice | Predicate, mask, restricted domain, gather | Distinguish filtering rows from writing zeros |
| SELECT, projection | Choose measures or eliminate coordinates | Preserve duplicate rows where promised, use existential reduction for set projection |
| Rename, pivot | Bind a new role or permute axes | Move shape, labels, validity and coordinate roles together |
| GROUP BY and HAVING | Partition by key, reduce, then filter groups | Empty groups, nulls and distinct counts |
| JOIN | Match tuples on shared keys, then project | Cardinality, unmatched keys and the selected join type |
| EXISTS and NOT EXISTS | Boolean product, existential test and complement over a known universe | Unknown coverage is not negative evidence |
| UNION, INTERSECT, EXCEPT | Union, intersection and difference over aligned sets | SQL ALL variants need multiplicities |
| ORDER BY and LIMIT | Stable sort and gather | Provide an explicit secondary key for ties |
| Window | Ordered slices and reduction | Gaps, boundaries, incomplete windows and actual elapsed time |
| Roll-up | Hierarchy membership or weight matrix times measures | Reconcile child and parent totals under the chosen policy |
| Drill-down | Read a finer published level | Require provenance and authorization |
| Graph traversal | Boolean powers or transitive closure | Choose reflexive or positive closure explicitly |

For a membership matrix A indexed by category and product, sales per category and month are
$Y_{kt}=\sum_p \mathbf{1}(A_{kp})S_{pt}$. For a weighted bridge replace the indicator with the allocation weight. With 250 EUR allocated 60/40 the outputs are 150 and 100. A Boolean bridge with two memberships reports 250 in both groups. Only the weighted result can be summed across categories here.

A second example is qualification. With workers × skills H and skills × machines R, the Boolean product H · R finds at least one match. A requirement for **all** skills needs $\forall k: R_{km}\Rightarrow H_{ok}$. Flag a machine with no declared requirements for review if completeness is unknown. An empty set and missing input have different meanings.

## 6. Storage and execution

```mermaid
flowchart TD
    A[".math formula"] --> B["Typed Transformation tree"]
    B --> C{"Eligible physical plan?"}
    C -->|Stored rows| D["Approved Entity Engine query"]
    C -->|Array content| E["CPU engine"]
    C -->|Supported resident data| F["GPU provider"]
    C -->|Boolean relations| G["Packed bit operations"]
    D --> H["Same result contract"]
    E --> H
    F --> H
    G --> H
```

This is the target planner. Today's operators and providers have different coverage. Do not promise that every diagram edge exists in the current release.

- **Records.** VectorComponent, MatrixComponent, TensorElement and TensorElementIndex enable inspection and supported relational operations. Audit [MathViewEntities.xml](../entity/MathViewEntities.xml). Retain structural views. For computed views verify shape, stride, index origin, complex values and missing rows. A 2 × 3 transpose must expose a 3 × 2 result. Trace requires a declared contract for rectangular inputs. A view over component rows cannot read a binary file by itself.
- **Content.** Use existing VectorContent, MatrixContent or TensorContent and provider readers. Validate digest, shape, dtype, ordered members and encoding. Avoid per-element expansion of a binary tensor for a query. Use the existing [Boolean buffer contract](../docs/BooleanBufferContract.md) for eligible masks. Keep ERP extraction independent of GPU choice.
- **Density.** A 100,000 × 50,000 × 365 cube uses 14.6 TB for one dense Float64 measure. Preserve the observed event tuples and partition by period before reducing. Check allocation bounds before materializing any dense result. Decline an unsupported physical plan with a clear reason.
- **Missingness.** Today missing MatrixComponent or TensorElement input rows in the dense contract are errors (E015). Preserve this. Evaluate explicit sparse storage, nnz and fill fields before adding schema. Define bounds, duplicate coordinate policy and sorted round-trip. Unknowns require validity information separate from a value. Never change legacy meaning by guessing sparsity.
- **Axes.** Keep ordinal storage in TensorAxis. Resolve identity through the indexing system and approved keys. Verify support for real ERP record domains before promising automatic binding. Never fabricate an Enumeration per transaction. A revision mismatch requires explicit rebind or rebuild. Supported alignment is key-based and authorized, never silent positional fallback.
- **Precision.** Reconcile currency in the authoritative decimal representation or bounded exact minor units. Check overflow before conversion. Record rounding and conversion policies. Fail an exact calculation if its provider cannot preserve the required range. Approximate ML tensors should retain a link to the reconciled source.
- **Planning.** Start with a conservative capability table. Check access, semantics, precision, supported shape and cost of movement before choosing a backend. Preserve a forced reference path for tests. Record which fragments ran where. Independent math-ir builds must not depend on the MR database runtime.

## 7. Implementation order and acceptance register

These are future milestones, without committed release dates. Each step produces evidence in the owning repository. Reuse existing operators before proposing a new one. An example in this file never becomes a startup job of moqui-math.

| ID | Deliverable and rationale | Acceptance test |
|---|---|---|
| K0 | Map the patterns above to a grain, additivity rule, key domain, time policy and invalid cases. | An analyst can distinguish two sales at identical coordinates, a zero balance and a missing period. |
| K1 | Inventory entities, view consumers, seeds, compiler lowering, provider support and existing catalog categories. | Every proposed operation maps to implemented, partial or missing functionality with file and test. Verify transpose, trace and tensor unfolding on asymmetric fixtures. |
| K2 | Implement the missing validity and explicit sparse semantics where a fixture demonstrates the need. | Dense omission still fails. Test zero, unknown, nonzero fill, duplicates, huge shape and sparse round-trip against a tiny dense oracle. |
| K3 | Prove conformed dimensions, role-playing keys, tuples and effective member versions. | Equal-length disjoint axes fail. A permuted dimension is rejected until explicitly aligned. Two versions of a product select the correct event-time member. |
| K4 | Write application-side extraction recipes and documentation-only ServiceJob examples. | Use synthetic closed records in an isolated application harness. Test draft exclusion, boundary times, rerun, concurrent refresh, late credit and failure before publication. No new job or extraction service installed by moqui-math. |
| K5 | Catalog reusable mathematical patterns through MathModelDef and the existing category, rollup and member structures where appropriate. | Find a pattern by task and grain. Reuse it for two domains without ERP entity names inside the definition. Verify seed reload and model execution by ID. |
| K6 | Add missing relational and OLAP expressions through the smallest set of typed composable operators. | Compare with independent SQL on duplicates, empty sets, joins, multi-membership, partial windows, roll-up and drill-across. Confirm expansion and persistence preserve the result. |
| K7 | Delegate eligible row operations via approved views or Entity Engine. | Prove the executed query path, no unauthorized cross-organization reads and no full extraction for a supported selective filter. Run the same case with delegation off. |
| K8 | Choose row, content, packed and device paths behind one result contract. | Assert member order, dtype, validity, units and provenance across representations. Unknown encodings and stale content fail before execution. |
| K9 | Build a reproducible equivalence and cost report. | Use exact comparison for keys, masks, counts and reconciled cents. Predeclare numeric tolerances. Include CPU, Faer, Candle and LibTorch where supported. GPU unavailable means NOT RUN. Report load, transfer, compute, peak memory and output separately. |
| K10 | Demonstrate a closed sales period through BI, demand forecast, inventory balance and capacity-constrained production. | Reconcile 630 EUR and 10 units, then the 610 EUR restatement. Train only on dates before the forecast cutoff. Compare with a baseline, verify balance and capacity independently, then reload by model ID and repeat. |

**Verification loop.** Record the source SHA, definition and data revision, method, provider, feature flags, commands, observed output and independent oracle. Reproduce failures before the fix. Repeat the relevant adjacent cases, then the full affected suites on one revision. Keep PASS, PARTIAL, FAIL and NOT RUN distinct. A demo, a generated file or a speedup alone does not establish equivalence.

**Completion.** A reader can follow one source line through two publications, see its contribution to a report, explain which training window included it and reproduce the affected planning result. No production ERP access or hardware is required for the reference demonstration. The application-specific extraction service remains outside this component.

## References

- [Kimball Group, dimensional modeling techniques](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/) · [Periodic snapshots](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/periodic-snapshot-fact-table/) · [Tracking history](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/timespan-fact-table/)
- [MR Moqui job definitions](https://github.com/moqui/mr-moqui/blob/0b9ac9158ef12a9fe02d805404f149f5f2e6aabe/runtime/components/base/framework/entity/ServiceEntities.xml) · [Scheduling examples](https://github.com/moqui/mr-moqui/blob/0b9ac9158ef12a9fe02d805404f149f5f2e6aabe/runtime/components/base/framework/data/MoquiSetupData.xml)
- [Model architecture](../docs/Architecture.md) · [Running a model](../docs/Usage.md) · [Catalog](../docs/Catalog.md) · [Approved projections](../docs/CategoryObjects.md)
