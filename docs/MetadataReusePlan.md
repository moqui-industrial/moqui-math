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
