# Moqui-math — Tabella di marcia della prima release consolidata

> Riepilogo dell'orchestratore del 28 dicembre 2026, copiato com'è nella sostanza (le percentuali sono stime
> qualitative dell'orchestratore). La fase R6 è in [MetadataReusePlan.md](MetadataReusePlan.md). Registri:
> `release-checks.csv` (R001–R055), `coordinate-axis-checks.csv` (AX, CS, F), `notation-verification.csv` (N01–N53),
> `composition-verification.csv` (MC01–MC63).

## 1. Tre piani sovrapposti

Durante l'audit generale sono emersi i problemi di `TensorAxis` e successivamente di `frozen.rs`: l'audit R001–R055,
il piano CoordinateSystemAxis (AX, CS) e la rimozione di frozen (F01–F49). I conteggi non vanno sommati: molti
controlli si sovrappongono e alcuni sono stati superati dalle ultime decisioni.

## 2. Piano immediato (FrozenRemovalPlan.md)

B0 inventario · B1 eliminazione frozen.rs ed ECA · B2 riutilizzo degli insiemi del modello · B3 invalidazione dei
risultati e F26 · B4 validità delle matrici dei grafi · B5 prestazioni · B6 completamento CoordinateSystemAxis ·
B7 spazi da Matrix a Transformation · B8 eliminazione dei sei campi TensorAxis · B9 documentazione e verifica.

## 3. Dopo questo intervento

### Fase 1 — Consolidamento del modello dati

Invalidazione dei risultati; condivisione dei sistemi di coordinate; assi su record Moqui; tuple e dimensioni
parametriche; dominio e codominio sulle Transformation; Vector, Matrix e Tensor uniformi; TensorAxis a sette campi;
installazione pulita e migrazione. Al termine **il modello dati si congela**, salvo nuovi difetti dimostrati.

### Fase 2 — Graph, Mesh e matematica discreta (R022–R029)

R022 matrici delle mesh standalone e nei modelli · R023 indipendenza dall'ordine degli identificativi · R024
orientamento e incidenza di grafi, triangoli e tetraedri · R025 invalidazione dopo modifiche topologiche · R026
rotazioni e sistemi di riferimento · R027 trasferimento fra mesh differenti · R028 memoria per matrici dense e sparse ·
R029 percorso completo delle matrici sparse. Importante per mantle-compliance, FEM e CFD.

### Fase 3 — Strutture algebriche (R030–R041)

Restano R031 quantificatori e insiemi vuoti · R032 controesempi mediante `find` · R040 classificazione delle
strutture nel catalogo · R041 limiti computazionali di enumerazioni e tuple. Nessuna entity nuova salvo necessità
dimostrate.

### Fase 4 — Esecuzione, affidabilità e riproducibilità (R042–R052)

Traduzione, persistenza e riesecuzione senza sorgente; `find` e ottimizzazione; stati dei solver; chiamate effettive
ai solver; sistemi impliciti, DAE e residui; NaN, dimensioni errate e ONNX; riproducibilità FEM e di tutti i
provider; autorizzazioni; transazioni, rollback e concorrenza; ripartenza dei training tramite job.

### Fase 5 — Chiusura delle verifiche precedenti (R053–R055)

N01–N53 (notazione: restano N6, N7, alcuni parziali, Stokes e solver esterni subordinati a un'engine qualificata) e
MC01–MC63 (composizione, pattern, categorie): le 116 verifiche da riconfermare sulla revisione finale.

### Fase 6 — Verifiche iniziali ancora aperte

XSD, tipi Rust e colonne PostgreSQL; limiti dei tipi numerici; precisione decimale; zero, stringhe, booleani e
identificativi; unità di misura e differenze di temperatura; vocabolario online e offline; upgrade di database
preesistenti.

## 4. Hugging Face, Transformers, Diffusers

Piano evolutivo successivo al consolidamento, da non confondere con la chiusura dell'audit: Candle e LibTorch
implementati; training da consolidare; `uses` implementato; catalogo da qualificare; composizione categoriale da
completare; TinyBERT e TinyGPT prototipi; tokenizers, importazione di configurazioni e pesi, catalogo delle
architetture da completare; MoE e Diffusers successivi.

## 5. Stima dell'orchestratore

Modello dati 90% · linguaggio fondamentale 85–90% · provider 80–85% · persistenza e lifecycle 80% · Graph e Mesh
70–80% · consolidamento della release 40–50% · ecosistema AI paragonabile a Python 25–35%. Prima release consolidata:
75–80% complessivo.

## 6. Ordine definitivo

1. Terminare B0–B9.
2. Congelare lo schema dati (dopo R6, MetadataReusePlan.md).
3. Chiudere Graph e Mesh, anche per mantle-compliance.
4. Chiudere le strutture algebriche.
5. Completare affidabilità, sicurezza e riproducibilità.
6. Riconciliare tutti i registri di collaudo.
7. Verifica finale di release.
8. Riprendere il porting delle architetture Hugging Face.

Nessun nuovo fronte architetturale: il rischio maggiore è perfezionare indefinitamente il modello matematico.

## 7. Ordine aggiornato (orchestratore, 28 dicembre 2026)

Sostituisce la sezione 6. mantle-compliance non ferma moqui-math, salvo le incompatibilità di schema effettive.

| Fase | Attività | Dipendenza da mantle-compliance |
|---|---|---|
| 1 | B4 e B8 | Nessuna |
| 2 | B7A: `Matrix.vectorSpaceEnumId`, dominio e codominio su `Transformation`; i due campi di `Matrix` restano, deprecati, mai più scritti da moqui-math | Nessuna (la suite di compliance fa parte della verifica) |
| 3 | Spazio dichiarato dei sistemi di riferimento: `let world, tcp be coordinate systems in ℝ³` | Nessuna |
| 4 | R6, riuso dei metadati XML/XSD di MR Moqui (MetadataReusePlan.md §7) — **fatto** (29 dicembre 2026) | Nessuna |
| 5 | Graph e Mesh (R022–R029) | Parziale: l'invalidazione di `adjacencyMatrixId` sui grafi di compliance dopo C4.1 |
| 6 | Strutture algebriche e quantificatori finiti | Nessuna |
| 7 | Affidabilità e riproducibilità delle engine | Nessuna |
| 8 | Controllo, statistica, apprendimento | Nessuna |
| 9 | Composizione categoriale e pattern | Nessuna per il nucleo matematico |
| 10 | B7B: rimozione dei due campi deprecati di `Matrix` e delle loro relazioni — **fatto** (`a515743`, 29 dicembre 2026) | C4.1 pubblicato (`bf73307`) e verificato con tutta la suite di mantle-compliance, 110/110 |
| 11 | Verifica definitiva della release | Integrazione finale |

Prestazioni: gli scenari lenti restano nella suite finché il confronto con la revisione da 53,2 s (almeno tre
esecuzioni per revisione, stesse condizioni) non dice da dove viene il tempo in più. Il budget di 165 s non si alza.
