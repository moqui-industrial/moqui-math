# Moqui-math — Revisione architetturale, eliminazione frozen.rs e completamento CoordinateSystemAxis

> Piano dell'orchestratore del 28 dicembre 2026, copiato com'è. Registro: `docs/coordinate-axis-checks.csv`, righe
> F01–F49. Stato delle verifiche: `docs/Audit.md`, sezione "Frozen orders removed".

## 1. Decisione architetturale definitiva

Abbiamo rivalutato la necessità della funzionalità introdotta con R020 per congelare gli ordinamenti degli insiemi utilizzati dai risultati delle run.

**La funzionalità deve essere eliminata integralmente.**

Non deve essere ottimizzata, sostituita con una nuova entity, un manifest, uno snapshot JSON, un contenuto binario o un altro meccanismo equivalente.

L'obiettivo è mantenere moqui-math leggero, coerente con la filosofia del framework Moqui, evitando duplicazioni dei dati e funzionalità di versionamento sovrapposte a quelle già disponibili.

La riproducibilità storica appartiene al ciclo di vita del modello matematico.

### 1.1 Principio matematico

Consideriamo \(A\in\mathbb R^{I\times J}\) con \(I=(a,b)\), \(J=(pressure,temperature,flow)\) e

\[
A=\begin{bmatrix}120&80&35\\130&85&40\end{bmatrix}
\]

Se il matematico modifica la definizione di \(J\) in \(J'=(flow,pressure,temperature)\) il risultato precedentemente calcolato non può essere considerato automaticamente valido rispetto al nuovo modello.

Occorre ricalcolarlo oppure applicare una trasformazione esplicita che permuti correttamente i valori.

Non è responsabilità del framework creare una copia privata dell'insieme originale per mantenere automaticamente valido qualsiasi risultato storico.

### 1.2 Principio di Model Lifecycle Management

```mermaid
flowchart TD
    D1[MathModelDef revision 1] --> M1[MathModel 1]
    M1 --> R1[MathModelRun 1]
    M1 --> R2[MathModelRun 2]
    R1 --> T1[Tensor result 1]
    R2 --> T2[Tensor result 2]
    T1 --> CS1[CoordinateSystem A]
    T2 --> CS1
    CS1 --> J1[Original ordered set]

    D1 -->|Replacement| D2[MathModelDef revision 2]
    D2 --> M2[MathModel 2]
    M2 --> R3[MathModelRun 3]
    R3 --> T3[Tensor result 3]
    T3 --> CS2[CoordinateSystem B]
    CS2 --> J2[Modified ordered set]
```

Una revisione conservata può mantenere i propri risultati e le proprie dipendenze.

Una modifica distruttiva di un modello comporta l'invalidazione dei risultati dipendenti.

La conservazione delle vecchie revisioni deve essere una scelta esplicita dell'utente o del processo applicativo.

### 1.3 Responsabilità delle entity

| Entity | Responsabilità |
|---|---|
| `MathModelDef` | Definizione e revisione del modello |
| `MathModelDefContent` | Implementazione algoritmica e contenuti |
| `MathModelDefComposition` | Composizione dei modelli |
| `MathModel` | Istanza concreta |
| `MathModelRun` | Esecuzione del modello |
| `MathModelData` | Associazione fra modello, dati, operazioni e risultati |
| `Vector`, `Matrix`, `Tensor` | Contenitori matematici |
| `TensorAxis` | Struttura del tensore |
| `CoordinateSystem` | Sistema di rappresentazione |
| `CoordinateSystemAxis` | Interpretazione degli assi |
| `Transformation` | Operazioni e relazioni matematiche |
| `Graph` | Strutture matematiche discrete esplicite |

Non introdurre ulteriori livelli di persistenza per compensare la modifica di un modello.

---

# 2. B0 — Inventario completo della funzionalità frozen

Prima di modificare il codice, effettuare un inventario completo delle dipendenze introdotte con R020.

Controllare almeno: `src/frozen.rs`, `src/services.rs`, `src/results.rs`, `src/persist.rs`, `src/connected.rs`, `src/learned.rs`, `crates/math-engines/src/model.rs`, `crates/math-engines/src/indexing.rs`, `MathModelData.eecas.xml`, `MathResultAxes.spec.js`, `MathLearning.spec.js`, `Language.md`, `Verification.md`, `Audit.md`, `coordinate-axis-checks.csv`, registri di collaudo precedenti, traduzioni in mr-l10n, eventuali riferimenti nelle skill.

Ricercare anche: `MathSet_`, `frozen`, `frozen::order`, `order_id`, `E039`, `indexEnumGroupId`, `indexEnumTypeId`.

Distinguere gli utilizzi propri della funzionalità frozen da quelli legittimi del resto del componente.

### Verifiche

- **F01** — Identificare tutte le dipendenze dirette e indirette.
- **F02** — Identificare tutte le entity create esclusivamente per il congelamento.
- **F03** — Identificare tutte le ECA introdotte per proteggere gli ordinamenti congelati.
- **F04** — Documentare le funzionalità che devono rimanere invariate.
- **F05** — Rilevare tempi, numero di record e operazioni DB del test con 10.000 membri prima della rimozione.

Non modificare il `Cargo.lock` pubblicato.

---

# 3. B1 — Eliminazione completa di frozen.rs

Rimuovere: il modulo `frozen.rs`; la sua registrazione nel crate; la generazione degli identificativi `MathSet_`; il calcolo dell'impronta dedicata alla duplicazione degli insiemi; la creazione automatica di `EnumerationType` congelati; la creazione automatica delle relative `Enumeration`; la duplicazione dei record `EnumGroupMember`; le verifiche di immutabilità specifiche degli insiemi congelati; le query di verifica dei gruppi congelati; le ECA applicabili esclusivamente a questa funzionalità; le dipendenze e i messaggi di errore rimasti inutilizzati.

Non eliminare le funzionalità generali relative a: impronte dei modelli; verifica di integrità dei risultati; checksum dei contenuti; identificazione delle revisioni; controllo della compatibilità degli assi; validazione degli ordinamenti; proprietario unico di `MathModelData`.

Non riutilizzare arbitrariamente il codice `E039` per un nuovo significato.

### Verifiche

- **F06** — Nessuna nuova run crea gruppi `MathSet_`.
- **F07** — Nessuna duplicazione automatica delle Enumeration di dominio.
- **F08** — Nessuna creazione di EnumGroupMember utilizzata esclusivamente per conservare risultati.
- **F09** — Nessuna nuova entity o contenuto sostitutivo di frozen.
- **F10** — I modelli esistenti continuano a produrre gli stessi risultati numerici.
- **F11** — Restano funzionanti i controlli di integrità indipendenti da frozen.

---

# 4. B2 — Associazione dei risultati ai sistemi di coordinate esistenti

Quando una run produce un risultato, utilizzare i riferimenti del modello e dei dati effettivamente utilizzati.

Se abbiamo \(A\in\mathbb R^{I\times J}\), \(B\in\mathbb R^{J\times K}\), \(C=AB\), allora \(C\in\mathbb R^{I\times K}\).

Il risultato deve riferirsi agli insiemi \(I\) e \(K\) già presenti nel modello, quando persistenti.

```mermaid
flowchart TD
    A[Matrix A] --> IJ[CoordinateSystem IJ]
    B[Matrix B] --> JK[CoordinateSystem JK]
    C[Matrix C] --> IK[CoordinateSystem IK]

    IJ --> I[Set I]
    IJ --> J[Set J]
    JK --> J
    JK --> K[Set K]
    IK --> I
    IK --> K
```

È ammessa la creazione di un nuovo `CoordinateSystem` per una combinazione di assi risultante da una trasformazione matematica.

Non è ammessa la duplicazione automatica degli insiemi referenziati per proteggerli da modifiche future.

### 4.1 Insiemi dinamici

Se l'insieme viene fornito soltanto durante l'esecuzione:

- con `persist=false` deve rimanere in memoria;
- con persistenza esplicita degli input deve essere utilizzata la rappresentazione ordinaria degli input del modello;
- se la sorgente non viene conservata, il risultato può mantenere i propri valori numerici, ma non deve promettere una ricostruibilità semantica che non possiede.

Non trasformare automaticamente ogni osservazione di un dataset in una `Enumeration`.

Un risultato che richiede indici nominati non può essere riutilizzato silenziosamente come risultato semanticamente verificato se tali indici sono diventati indisponibili.

### Verifiche

- **F12** — Moltiplicazione A×B con propagazione corretta di I×K.
- **F13** — Trasposizione con inversione degli assi.
- **F14** — Riduzione con eliminazione dei soli assi ridotti.
- **F15** — Due run dello stesso modello non duplicano gli insiemi.
- **F16** — Un sistema di coordinate può essere condiviso da più contenitori.
- **F17** — `persist=false` non lascia record residui.
- **F18** — Gli input dinamici non generano copie storiche automatiche.
- **F19** — Una sorgente non più disponibile non produce un falso esito di compatibilità.

---

# 5. B3 — Invalidazione dei risultati dopo la modifica del modello

Questo è il sostituto funzionale della precedente richiesta R020.

Utilizzare prioritariamente le funzionalità già esistenti di identificazione, fingerprint, revisione e validazione.

Prima di proporre nuovi campi verificare: `MathModelDef`; `MathModel`; `MathModelRun`; `MathModelData`; gli hash già calcolati dal componente; gli errori di compatibilità esistenti, in particolare `E031`; i meccanismi di stato e revisione di Moqui.

Un risultato può rimanere archiviato come risultato della run originale senza essere utilizzabile nel modello corrente.

### 5.1 Comportamenti richiesti

| Operazione | Comportamento |
|---|---|
| Riesecuzione senza modifiche | Risultato precedente compatibile |
| Cambio dell'ordine dei membri | Risultato precedente incompatibile con il nuovo ordine |
| Aggiunta o rimozione di membri | Risultato precedente incompatibile |
| Modifica delle dimensioni | Risultato precedente incompatibile |
| Modifica dell'algoritmo rilevante | Rivalutare compatibilità tramite identità e revisione |
| Modifica delle sole descrizioni | Nessuna invalidazione numerica ingiustificata |
| Nuova revisione indipendente | Conservazione della precedente, se mantenuta |
| Sostituzione distruttiva | Invalidazione delle dipendenze interessate |
| Trasformazione esplicita di riallineamento | Nuovo risultato con semantica dichiarata |

Non introdurre cancellazioni automatiche indiscriminate dei risultati precedenti.

Non aggirare le FK di Moqui. Se la sostituzione di un modello viene impedita da un risultato ancora referenziante i suoi dati, gestire esplicitamente il ciclo di vita delle dipendenze.

### Verifiche

- **F20** — Rilevare una permutazione a cardinalità invariata.
- **F21** — Rilevare la sostituzione di un membro con un altro.
- **F22** — Rilevare la modifica delle dimensioni.
- **F23** — Rifiutare il riutilizzo automatico di risultati incompatibili.
- **F24** — Conservare risultati validi appartenenti a revisioni indipendenti.
- **F25** — Nessun riallineamento implicito dei valori.
- **F26** — Nessuna invalidazione causata esclusivamente da modifiche descrittive estranee al calcolo.
- **F27** — Verificare rollback e consistenza in caso di errore durante `replace`.
- **F28** — Verificare il comportamento dopo riavvio del server e senza cache.

---

# 6. B4 — Revisione dei casi CS07 e CS08

Il requisito di CS07 deve essere modificato.

La precedente richiesta di ricostruire automaticamente l'ordine storico di una collezione successivamente modificata viene ritirata.

Si richiede invece la corretta identificazione della validità della matrice rispetto al grafo sorgente.

## 6.1 Esempio

Dato un grafo \(G=(V,E)\) con \(V=(v_3,v_1,v_2)\), \(E=(e_2,e_1)\), la matrice di incidenza è:

\[
B=\begin{bmatrix}1&0\\0&-1\\-1&1\end{bmatrix}
\]

Se il grafo cambia:

- la vecchia matrice non deve essere considerata automaticamente applicabile al nuovo grafo;
- il servizio deve poter generare la nuova matrice;
- l'eventuale riproduzione storica presuppone che sia stata conservata la relativa versione del grafo o la sorgente originale.

Non introdurre: `CoordinateSystemAxisMember`; `GraphVertex.sequenceNum` esclusivamente per questo problema; `CategoryObject.sequenceNum`; gruppi congelati; manifest automatici di congelamento.

Il servizio che materializza la matrice deve applicare una convenzione di ordinamento esplicita, deterministica e documentata. Il risultato deve mantenere le informazioni necessarie per riconoscere una sorgente incompatibile, sfruttando i metadati esistenti.

### Verifiche

- **F29** — Stesso grafo e stessa convenzione producono la stessa matrice.
- **F30** — La modifica dell'ordine fisico dei record nel DB non altera il risultato.
- **F31** — Una modifica topologica significativa rende incompatibile la vecchia matrice.
- **F32** — La rigenerazione produce una matrice corretta.
- **F33** — Supporto alle chiavi primarie composte attraverso il meccanismo Moqui esistente.
- **F34** — Verifica delle autorizzazioni e della visibilità parziale delle collezioni.
- **F35** — Nessuna nuova entity per conservare gli ordinamenti storici.

Se il modello non consente di rilevare una modifica rilevante della sorgente, documentare precisamente il controesempio e rifiutare il riutilizzo non verificabile. Non introdurre automaticamente nuovo schema.

---

# 7. B5 — Ripristino delle prestazioni

La regressione sui 10.000 membri deve essere risolta prima della prosecuzione della release.

Non aumentare il budget di 165 secondi.

Eseguire prove separate con:

| Osservazioni | Colonne |
|---:|---:|
| 100 | 4 |
| 1.000 | 4 |
| 10.000 | 4 |
| 100.000 | 4 |

Misurare separatamente: preparazione degli input; traduzione e caricamento del modello; esecuzione numerica; scrittura del contenuto numerico; scrittura dei metadati; verifica e rilettura; numero di query; numero di insert e update; memoria utilizzata.

Eseguire almeno tre ripetizioni per ciascun caso sullo stesso ambiente, distinguendo la prima esecuzione dalle successive.

### Verifiche

- **F36** — Nessuna crescita del numero delle Enumeration dovuta esclusivamente alla persistenza degli ordinamenti.
- **F37** — Nessuna query N+1 introdotta dalla gestione degli assi.
- **F38** — Confronto con il tempo storico di 0,3 secondi sul test interessato.
- **F39** — Suite completa entro il budget esistente di 165 secondi.
- **F40** — Nessuna riduzione della copertura dei test per raggiungere il budget.
- **F41** — Conservazione delle verifiche di integrità dei file `.npy` e dei relativi checksum.

---

# 8. B6 — Completamento della revisione CoordinateSystemAxis

Una volta eliminato frozen, proseguire con il piano già concordato.

## 8.1 CS05 — Condivisione dei sistemi

Verificare che due o più contenitori possano condividere lo stesso sistema di coordinate.

Non imporre deduplicazione automatica globale.

Verificare che la cancellazione o sostituzione di un modello non elimini sistemi utilizzati da altri modelli.

## 8.2 CS11 — Traiettorie

Confermata la soluzione basata su: `Trajectory`; `TrajectoryPoint`; `ParametricPath`; `ApproximatedFunction`; `ApproximatedFunctionSample`; `CoordinateSystem`.

Non introdurre `CsatFrame` o `frameSystemId`.

Completare le prove con: `ApproximatedFunction.sampleTensorId`; trasformazione geometrica mediante provider; confronto con risultato analitico indipendente; modifica del riferimento geometrico e conseguente verifica della compatibilità.

## 8.3 CS12 — Tuple e dimensioni parametriche

Verificare che: una dimensione parametrica venga materializzata con la dimensione concreta corretta; le tuple conservino la propria interpretazione finché la sorgente è valida; una modifica incompatibile venga rilevata; non siano introdotte copie storiche automatiche delle tuple.

## 8.4 Lettori legacy

Eliminare progressivamente ogni recupero implicito tramite: `refPkPrimaryValue` di TensorAxis; `refEntityName` di TensorAxis; `label`; identificativi costruiti per convenzione; nomi dei simboli usati come chiavi implicite.

Un sistema di indicizzazione invalido deve restituire un errore esplicito, senza essere interpretato come sistema assente.

---

# 9. B7 — Migrazione degli spazi matematici

Confermata la decisione precedente.

### Vector

Conservare `vectorSpaceEnumId`, `coordinateSystemId`.

### Matrix

Aggiungere:

```xml
<field name="vectorSpaceEnumId" type="id"/>
```

Conservare `coordinateSystemId`.

Trasferire, quando semanticamente giustificato, i seguenti campi sulla `Transformation`: `domainSpaceEnumId`, `codomainSpaceEnumId`.

### Tensor

Conservare `vectorSpaceEnumId`, `coordinateSystemId`.

### Transformation

Aggiungere:

```xml
<field name="domainSpaceEnumId" type="id"/>
<field name="codomainSpaceEnumId" type="id"/>
```

Creare le relative relationship tipizzate verso `Enumeration`.

Verificare in `MathData.xml` la distinzione tra: `AlgebraicStructureType`; `EnumGroup`; spazi euclidei; spazi quaternionici; gruppi ordinati di dimensioni.

Correggere eventuali commenti, validazioni e riferimenti incoerenti.

Non dedurre automaticamente lo spazio vettoriale dalle dimensioni di una matrice o di un tensore.

Non modificare il blocco `MatrixContent` oggetto di modifiche locali dell'utente.

Prima della rimozione dei vecchi campi da Matrix verificare i consumatori esterni, incluso mantle-compliance, esclusivamente in lettura. Coordinare eventuali incompatibilità con l'altro agente.

---

# 10. B8 — Rimozione definitiva dei campi TensorAxis

Soltanto dopo il completamento delle verifiche precedenti, rimuovere: `refEntityName`, `refPkPrimaryValue`, `refPkSecondaryValue`, `domainMin`, `domainMax`, `uomId`.

La struttura definitiva deve conservare:

```xml
<field name="tensorId" type="id" is-pk="true"/>
<field name="axisIndex" type="number-integer" is-pk="true"/>
<field name="axisSize" type="number-integer" not-null="true"/>
<field name="axisStride" type="number-integer" not-null="true"/>
<field name="axisTypeEnumId" type="id" not-null="true"/>
<field name="purposeEnumId" type="id" not-null="true"/>
<field name="label" type="text-short"/>
```

Rimuovere anche indici, relationship, codice Rust, seed, documentazione e fixture dipendenti dai campi eliminati.

Mantenere invariati gli altri attributi strutturali.

## 10.1 Gestione dei database preesistenti

La rimozione di frozen riguarda la funzionalità futura. Non autorizza la cancellazione indiscriminata dei record preesistenti.

Per gli ordinamenti congelati già presenti:

1. Inventariare tutti i riferimenti entranti.
2. Ricondurre i risultati alle sorgenti originali soltanto se la corrispondenza è dimostrabile.
3. Segnalare le dipendenze non ricostruibili.
4. Invalidare il riutilizzo dei risultati incompatibili.
5. Prevedere una procedura separata di pulizia degli orfani.
6. Verificare la procedura su un clone del database.
7. Non eseguire cancellazioni distruttive su installazioni condivise.

### Verifiche

- **F42** — Schema definitivo di TensorAxis con sette campi.
- **F43** — Nessun lettore legacy residuo nel percorso produttivo.
- **F44** — Nessuna dipendenza residua da frozen.
- **F45** — Caricamento completo dei seed su database nuovo.
- **F46** — Upgrade verificato su database preesistente.
- **F47** — Idempotenza della migrazione.
- **F48** — Rollback verificato.
- **F49** — Nessuna perdita silenziosa dei dati storici.

---

# 11. B9 — Aggiornamento del piano e prosecuzione dell'audit

Aggiornare i documenti del componente in inglese: `Language.md`; `Verification.md`; `Audit.md`; `CoordinateSystemAxisPlan.md`; `coordinate-axis-checks.csv`; documentazione architetturale; registri dei precedenti audit; handoff.

Le verifiche precedenti che richiedevano esplicitamente il congelamento degli insiemi devono essere contrassegnate come **SUPERSEDED**, indicando la nuova decisione architetturale e le verifiche sostitutive.

In particolare rivalutare: R020; AX23; AX24; AX25; AX26; CS07; CS12.

Non trasformare automaticamente una verifica superata dalla nuova decisione in PASS.

Aggiungere al registro le verifiche F01–F49.

Riprendere successivamente le attività ancora aperte del piano generale.

| Priorità | Attività |
|---|---|
| 1 | Completamento R014–R021 |
| 2 | R022–R029, Graph, Mesh, matrici sparse |
| 3 | R030–R041, strutture algebriche finite |
| 4 | R042–R052, riproducibilità, autorizzazioni e transazioni |
| 5 | R053–R055, verifica finale del componente |

---

# 12. Ciclo obbligatorio di verifica

Per ciascuna fase:

1. Leggere il codice effettivo e aggiornare l'inventario.
2. Riprodurre il problema.
3. Scrivere il test di regressione.
4. Dimostrare che il test intercetta il comportamento precedente.
5. Applicare la modifica minima necessaria.
6. Eseguire i test mirati.
7. Eseguire i test delle funzionalità correlate.
8. Eseguire la verifica completa prima della pubblicazione.
9. Aggiornare documentazione e registri.
10. Pubblicare modifiche coerenti e separabili.

Verificare sempre: compilazione con `--locked`; invariabilità dei lockfile non interessati; test Rust; worker; compilazione del server; `moqui check`; suite completa moqui-math; integrazione con mantle-compliance su ambiente isolato; ComputePrep, distinguendo i fallimenti preesistenti; tempi di esecuzione; assenza di modifiche estranee.

Non modificare gli altri componenti sui quali stanno lavorando agenti paralleli.

Non fermare le attività indipendenti per decisioni progettuali ancora aperte.

---

# 13. Principio architetturale da inserire nella documentazione

> **Mathematical data, model evolution and result validity**
>
> Moqui Math treats mathematical models as versioned engineering assets. A numerical result is meaningful within the mathematical definitions, input data, indexing conventions and coordinate systems under which it was computed.
>
> Changing those dependencies may invalidate previously computed results. Historical reproducibility requires retaining the corresponding model revision and its relevant inputs.
>
> Moqui Math does not automatically duplicate mathematical sets, domain records or coordinate systems to preserve the validity of results after their originating definitions have changed.
>
> Model lifecycle management, explicit revision control and dependency validation provide the foundation for reproducibility.
>
> Numerical containers remain lightweight and reusable. The framework persists the mathematical information required by the application while avoiding redundant representations of the same data.

---

**Decisione conclusiva: eliminare `frozen.rs`, conservare il significato matematico degli oggetti tramite le strutture esistenti, affidare la riproducibilità storica al ciclo di vita dei modelli e proseguire con il completamento del componente.**
