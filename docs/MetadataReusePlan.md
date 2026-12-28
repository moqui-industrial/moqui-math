# R6 — Declarative metadata reuse and standalone execution

> Proposta dell'orchestratore del 28 dicembre 2026, riportata nella sostanza. Va eseguita prima del congelamento
> definitivo dell'architettura (ReleaseRoadmap.md §6). Non si separa ancora fisicamente il repository.

## 1. Lo stato attuale

`math-ir` dipende solo da `quick-xml`, `serde` e `serde_json`: non da `moqui-core`, `moqui-lib`, PostgreSQL,
EntityFacade o ExecutionContext. Anche `math-lang` è indipendente dal runtime MR Moqui nelle sue dipendenze
ordinarie. La separazione logica esiste già.

`MathIr` è una rappresentazione in memoria di record Moqui (entity → id → attributi), con `from_seed_xml`,
`from_records`, `to_seed_xml`, `canonical_json`: nessun modello matematico parallelo.

```mermaid
flowchart TD
    L[File .math] --> C[math-lang]
    C --> XML[Entity Facade Seed XML]
    XML --> IR[math-ir]
    DB[(Database MR Moqui)] --> EF[EntityFacade]
    EF --> IR
    IR --> E[math-engines]
    E --> A[Faer]
    E --> B[Candle]
    E --> D[LibTorch]
    E --> F[Clarabel]
    E --> G[Altri provider]
```

## 2. Gli XSD e le definizioni sono sfruttati solo in parte

| Artefatto | Responsabilità |
|---|---|
| `mr-common-types.xsd` | Tipi e costrutti XML comuni |
| `mr-entity-definition.xsd` | Linguaggio di definizione delle entity (include `mr-common-types.xsd`) |
| `MathEntities.xml` | Modello dati matematico concreto |
| `MathData.xml` | Vocabolario matematico e seed data |
| `entity-facade-xml` | Istanze concrete delle entity |
| `.math` | Linguaggio matematico dichiarativo |

Conoscenze del modello oggi cablate in Rust, già presenti nelle definizioni:

1. **Chiavi primarie**: `primary_id_for` in `math-ir/src/lib.rs` elenca a mano le chiavi composte
   (`ApproximatedFunctionSample`, `ParametricPathPoint`, `TrajectoryPoint`, `ParametricPath`, `Trajectory`, …), che
   `MathEntities.xml` dichiara con `is-pk="true"`.
2. **Campi numerici**: `math-ir/src/numeric_fields.rs`, una tabella che un test confronta con `MathEntities.xml` (è il
   test che fallì quando `CoordinateSystemAxis.axisIndex` mancava).
3. **Relazioni e dipendenze**: l'ordine di importazione, le dipendenze e parte delle chiavi esterne si possono ricavare
   da `<relationship type="one">` e `<key-map>`. Le regole matematiche di appartenenza e proprietà restano semantiche:
   una FK da sola non dice il ciclo di vita dell'oggetto referenziato.

`MathEntities.xml` dichiara ancora `xsi:noNamespaceSchemaLocation="http://moqui.org/xsd/entity-definition-3.xsd"`:
verificare compatibilità ed effettivo uso degli XSD MR Moqui correnti prima di cambiare il riferimento, e licenze,
versione e distribuzione degli artefatti Moqui eventualmente inclusi in un pacchetto standalone.

## 3. Architettura proposta

```mermaid
flowchart TD
    X1[mr-common-types.xsd] --> X2[mr-entity-definition.xsd]
    X2 --> ME[MathEntities.xml]
    X2 --> BE[BasicEntities.xml]
    ME --> MD[Metadati delle entity]
    BE --> MD
    SD[MathData.xml] --> VOC[Vocabolario matematico]
    MD --> IR[math-ir]
    VOC --> ML[math-lang]
    ML --> IR
    SEED[Seed XML] --> IR
    MR[MR Moqui EntityFacade] --> IR
    IR --> ENG[math-engines]
    IR --> EXP[Seed XML Export]
```

- **A — generazione in compilazione**: un `build.rs` legge le definizioni XML e genera i metadati Rust
  (`EntityMetadata { name, fields, primary_keys, relationships }`, `FieldMetadata { name, field_type, is_pk,
  not_null }`): nessuna lettura a ogni esecuzione, nessun database, tabelle manuali eliminate, eseguibile autonomo;
  le estensioni dinamiche richiedono una rigenerazione o un meccanismo integrativo.
- **B — lettura dinamica**: `trait EntityMetadataProvider { fn entity(&self, name: &str) -> Option<&EntityMetadata>; }`
  con `XmlMetadataProvider` (standalone) e `MoquiMetadataProvider` (i metadati già risolti dall'Entity Engine, con le
  estensioni degli altri componenti).
- **Preferenza**: ibrido, verificando prima se MR Moqui ha già un modulo Rust abbastanza indipendente per leggere e
  risolvere questi metadati. **Non costruire una seconda Entity Engine dentro moqui-math.**

## 4. Tre modalità d'uso obiettivo

| Funzionalità | Standalone | MR Moqui |
|---|:---:|:---:|
| Linguaggio `.math` | ✅ | ✅ |
| XML delle entity, XSD Moqui, seed data | ✅ | ✅ |
| AST Transformation, calcolo numerico, provider compatibili | ✅ | ✅ |
| Persistenza Entity Engine, lifecycle completo, autorizzazioni | — | ✅ |
| Integrazione con Product, Device, Agreement | Limitata | ✅ |

1. MR Moqui integrato. 2. CLI standalone (`moqui-math run reactor.math`, `moqui-math compile reactor.math --format
seed-xml`). 3. Libreria Rust embedded.

## 5. Passi R6

1. Censire tutte le informazioni delle entity duplicate nel codice Rust.
2. Verificare quali moduli di MR Moqui siano già riutilizzabili autonomamente.
3. Allineare gli XSD utilizzati.
4. Generare o caricare i metadati delle entity direttamente dagli XML.
5. Eliminare progressivamente le tabelle manuali delle chiavi primarie e dei tipi numerici.
6. Riutilizzare le relationship dichiarate per le dipendenze strutturali.
7. Conservare separatamente le regole semantiche matematiche.
8. Verificare la parità fra esecuzione standalone e integrata.
9. Verificare il round-trip `.math → seed XML → MathIr → seed XML`.
10. Dimostrare la compilazione e l'esecuzione senza checkout completo di MR Moqui.

**L'opportunità è rendere il modello dati dichiarativo di Moqui un linguaggio universale di rappresentazione della
matematica computazionale, indipendente dal server che lo esegue.**

## 6. Census (passi 1–2, 28 dicembre 2026)

### Structural metadata written by hand in Rust

| Where | What | In the definitions as | Kind |
|---|---|---|---|
| `math-ir/src/lib.rs` `primary_id_for` | the own-id rule (`<entity>Id`), 13 composite keys (`TransformationOperand`, `TensorAxis`, `CoordinateSystemAxis`, `TensorElementIndex`, `TensorDecompositionFactor`, `FunctorObjectMapping`, `MorphismCompositionComponent`, the 8 extractions keyed by `transformationId`), the keys of samples within their function | `is-pk="true"` | structural |
| `math-ir/src/numeric_fields.rs` | 308 (entity, field) pairs that hold numbers | `type="number-*"` | structural, already checked by a test against `MathEntities.xml` |
| `math-ir/src/lib.rs` `DB_FILLED`, `LITERAL_DEFAULTS` | defaults the database fills | `default="…"` | structural, checked by a test |
| `math-ir/src/closure.rs` `own_field`, `target_of` | the field that is a record's id; about 25 rules from a field name to the entity it names | `is-pk`; `<relationship type="one">` with `<key-map>` | structural |
| `math-ir/src/closure.rs` `children` | which records belong to which (rule 4) | `<relationship type="many">` gives the candidates | **semantic**: a foreign key does not say that the child belongs to the parent's model |
| `math-lang/src/lib.rs` | about 25 (field → entity) pairs for the rewriting of ids | `<relationship type="one">` | structural |
| `math-lang/src/lower/copy.rs` `CHILDREN`, `OWN` | 9 child records copied with their record; 7 entities never copied | relationships; — | `CHILDREN` structural, `OWN` semantic |
| `src/persist.rs` `DELETE_ORDER`, child key fields | the order of 36 entities for a delete; the field a child points back by | the foreign-key graph, its topological order | structural |
| `math-ir/src/complex.rs` and the operand contracts of `math-engines/src/check.rs` | which transformations take complex numbers, which operands each one has | — | **mathematical**: stays in Rust |
| tests in `math-ir/src/lib.rs` | three ad-hoc readers of `MathEntities.xml` (split on `<`) to check the tables above | — | to be replaced by the one reader |

### Reusable framework crates

`moqui-db` has the reader of the definitions (`EntityModel::load_paths`, `EntityDefinition`, `FieldDefinition`,
relationships, `extend-entity`), with no database driver in its own dependencies. It depends on `moqui-lib`, which
brings tokio, reqwest, rustls, html5ever and about 35 more crates: right for the server, wrong for a standalone
`math-ir` (today `quick-xml`, `serde`, `serde_json`). `moqui-entity` and `moqui-core` are heavier still.

### Proposal for the next steps

- **Standalone**: a `build.rs` in `math-ir` reads `entity/MathEntities.xml` with `quick-xml`, already a
  dependency, and generates the primary keys, the numeric fields, the defaults and the one-relationships (field →
  entity) as Rust tables. The tables written by hand go one at a time, each behind its test. The few `moqui.basic`
  entities the IR needs (`Enumeration`, `EnumerationType`, `EnumGroupMember`) are read from the framework's
  definitions when the checkout has them, else from a small copy of their keys in the component.
- **Integrated**: the server keeps reading the definitions through the EntityFacade (already the case for the
  vocabulary). A test checks that the generated tables match what the EntityFacade has, other components'
  `extend-entity` included.
- The semantic rules (`children`, `OWN`, the operand contracts, `complex.rs`) stay written in Rust, named as such.
- No second Entity Engine: generated tables only, no runtime model of entities in moqui-math.
