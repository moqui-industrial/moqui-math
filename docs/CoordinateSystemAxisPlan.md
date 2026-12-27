# Moqui Math | Ripresa da A3 con CoordinateSystemAxis

Piano operativo per l’agente implementatore · 27 dicembre 2026 · ramo `mr-moqui` · revisione pubblica controllata [9990dd3](https://github.com/moqui-industrial/moqui-math/tree/9990dd379c97324ef12fea8395a2498b77247cd5).

**Mandato.** Riparti dal test locale di A3. Implementa prima la prova che il modello persistito distingue gli assi, poi la migrazione. Conserva il lavoro locale su Audit, test e registro. Questo documento sostituisce le scelte di memorizzazione incompatibili del piano TensorAxis, in particolare il veto sulle modifiche esterne a TensorAxis. Mantiene i controlli precedenti con le modifiche esplicite del CSV allegato. Le modifiche locali riferite dall’agente non sono nella revisione esaminata. Verificale sul posto. Nessun lavoro su compliance, nessun aggiornamento di database condivisi.

## 1. Decisione e motivazione

Un valore numerico può avere coordinate proprie anche fuori da un modello. Un servizio può creare una matrice di incidenza, due modelli possono riutilizzarla e un grafico può presentarne le coordinate. La fact table MathModelData conserva il fatto che un modello usa un dato in un certo ruolo. L’ordine interno del dato si raggiunge dal suo sistema di coordinate. Il significato di un’operazione tra spazi si raggiunge dalla Transformation.

| Oggetto | Responsabilità | Regola |
|---|---|---|
| Vector, Matrix, Tensor | Valori, forma e riferimenti opzionali allo spazio di appartenenza e al sistema | A parità di numeri, coordinate differenti possono richiedere identità distinte. Nessuna deduzione euclidea dalla dimensione |
| TensorAxis | Disposizione del tensore | Tag descrittivi conservati. Nessuna chiave di dominio nascosta |
| CoordinateSystemAxis | Fattore ordinato di un sistema di indicizzazione | Una riga per asse dichiarato nel sistema, mai una riga per elemento numerico |
| CoordinateSystemBaseVector | Vettori espliciti della base | Invariata. La base canonica di un insieme finito può restare implicita |
| Transformation | Dominio e codominio di una specifica applicazione | Opzionali. Una matrice può essere usata da più operazioni |
| MathModelData | Proprietà e ruolo nel modello o nella run | Grana, proprietario unico, ripetizioni ∀ e ordinamento dei legami invariati |
| CategoryObject | Oggetto nella categoria | Si riusa la convenzione di riferimento a record. Nessun obbligo di creare categorie o morfismi |

Non introdurre MathModelDataAxis, CoordinateSystemCoordinate, tabelle di membri, colonne per Product/Device o campi di posizione su CategoryObject. Non riscrivere la sintassi .math, non cambiare provider né convertire automaticamente i tensori di rango 1 e 2 in Vector e Matrix. Il codice applicativo decide il ciclo di vita del valore. Non imporre deduplicazione globale.

```mermaid
flowchart TD
  M[MathModelData] --> V[Vector]
  M --> A[Matrix]
  M --> T[Tensor]
  T --> S[TensorAxis]
  V --> C[CoordinateSystem]
  A --> C
  T --> C
  C --> X[CoordinateSystemAxis]
  C --> B[CoordinateSystemBaseVector]
  X --> D[Insieme o parametro]
  X --> R[Record di dominio e ruolo]
  X --> O[Ordine materializzato se necessario]
  F[Transformation] --> P[Spazi di partenza e arrivo]
  F --> A
```

Le frecce indicano percorsi concettuali. Usare TransformationOperand per gli ingressi e i campi risultato esistenti per le uscite. Un sistema indicizzato con due assi di lunghezze 3 e 2 identifica sei posizioni. Le due righe di CoordinateSystemAxis non sono due vettori di una base di dimensione sei. Un vettore cartesiano di tre componenti ha rango uno e può avere tre vettori di base. Mantenere separati rango, lunghezza, dimensione geometrica e numero dei membri.

## 2. A0–A3 | Prima prova, prima di cambiare i writer

1. Registra SHA effettivi di componente, framework e dipendenze, stato Git, modifiche locali, feature, binari e DB isolato. Confronta con la revisione indicata. Non fare reset, checkout distruttivi o staging di file altrui. Conserva il test negativo locale in `crates/math-lang/src/axis_tests.rs` come dimostrazione storica controllata. Aggiungi un test positivo separato sul nuovo percorso.
2. Leggi `docs/Audit.md`, `docs/Language.md`, i piani e i registri locali, `entity/MathEntities.xml`, i seed interni ed esterni. Riesegui AX01–AX04. Riproduci la baseline su DB nuovo e salva un export con definizione, istanza, run, risultati congelati, componenti riusabili e un frame geometrico. Rileva versioni dello schema fisico, inclusi NOT NULL residui.
3. Includi nel censimento definizioni XML, extend-entity, view, indici, servizi, ECA, JS, Rust, XML di test, output attesi, serializzazione, hash e componenti consumatori in sola lettura. Conferma o correggi il precedente conteggio locale di due writer, sette lettori e 14 fixture. Per ogni uso annota semantica, fase, sostituto e prova.
4. Su record temporanei costruisci il grafo di riferimenti proposto, serializzalo e rileggilo senza testo, cache, descrizioni o parsing di ID. Fai fallire il test rimuovendo un asse obbligatorio. Un test che prova soltanto l’ambiguità vecchia non chiude AX08.

### Oracolo AX08 aggiornato

Con I=(a,b), K=(c,d) e valori [[1,2],[3,4]], verifica tutte le celle con indice a base zero.

| Posizione | Valore | CS_IK | CS_KI |
|---|---:|---|---|
| 0,0 | 1 | a,c | c,a |
| 0,1 | 2 | a,d | c,b |
| 1,0 | 3 | b,c | d,a |
| 1,1 | 4 | b,d | d,b |

Stessi numeri, due sistemi e due record contenitore distinti. Non richiedere che il medesimo tensorId cambi interpretazione secondo il proprietario. Se si condivide storage immutabile, dimostrarne l’isolamento. Il passaggio da IK a KI qui è una reinterpretazione degli stessi numeri. Una trasposizione vera deve dare [[1,3],[2,4]] e scambiare gli assi. Un solo dato già condiviso con interpretazioni incompatibili va scisso esplicitamente o segnalato in migrazione.

### Prova decisiva della collezione ordinata

Costruisci G con vertici in ordine (v3,v1,v2) e archi (e2,e1), dove e2 va da v2 a v3 ed e1 da v1 a v2. Con −1 in uscita e +1 in ingresso, attendi B=[[1,0],[0,−1],[−1,1]]. Verifica B·(5,2)=(5,−2,−3) e somma zero per colonna. Controlla l’oracolo a mano anche se il servizio produce un ordine iniziale diverso, applicando la permutazione esplicita nella fixture.

I due assi puntano allo stesso Graph con ruoli distinti Vertices ed Edges. Il ruolo dice quali membri leggere. L’ordine richiede una prova separata. Dopo salvataggio, cambia l’ordine corrente, aggiungi un vertice e rimuovi una relazione nella sorgente di prova. Dopo riavvio il dato storico deve ancora restituire gli identificativi originali nelle posizioni originali, oppure il sistema deve avere impedito la modifica della versione referenziata. Un hash da solo segnala una differenza ma non ricostruisce l’ordine.

Provare in sequenza una sorgente già versionata, immutabile e ordinata, poi un gruppo congelato o una rappresentazione di tuple già supportata, solo se preserva le PK complete senza perdita. Escludere join per label, ordinamento DB implicito, conversione di PK in float e creazione automatica di una Enumeration per ogni record aziendale. Una sorgente viva ordinata oggi non basta per una run storica. Se nessuna strada funziona, mantenere il riferimento generico descrittivo e rifiutare l’esecuzione o persistenza che prometta tale ordine. Segnare il caso BLOCKED con controesempio e costo. Proseguire con i casi tipizzati indipendenti. Nessuna nuova tabella automatica e nessuna dichiarazione di copertura generale.

## 3. Schema additivo da provare

### CoordinateSystem

Nella revisione pubblicata `vectorSpaceEnumId` e `name` sono obbligatori. I tipi sono nei seed interni di MathEntities.xml. Verificare collisioni e aggiungere, se manca un equivalente, un solo tipo di indicizzazione, proposto `CstIndexed`. Conservare il nome obbligatorio come descrizione. Rendere lo spazio facoltativo per l’indicizzazione senza spazio dichiarato, con vincolo condizionale per i sistemi geometrici preesistenti, applicato anche alla lettura. Adeguare il NOT NULL fisico in upgrade controllato. Vietati spazi fittizi, origini o metriche inventate. Un indice numerico puro non obbliga a creare un sistema.

Provare anche un array di punti espresso in un frame geometrico già assegnato e indicizzato dal tempo. Preservare il singolo coordinateSystemId e i riferimenti geometrici. Valutare righe di indicizzazione sullo stesso sistema specifico del valore senza alterare sistemi condivisi. Se occorre specializzare il sistema, dimostrare che identità del frame, origine, base, metrica e trasformazioni restano risolvibili. Non usare parentSystemId per simulare una relazione estranea. Se la coesistenza è ambigua, bloccare la conversione di quel caso e presentare un delta minimo separato.

### CoordinateSystemAxis

Contratto proposto per `moqui.math`. Verificare i tipi effettivi nell’XSD e nelle entità referenziate. Creare le relazioni e il percorso inverso dal sistema. Nessun collegamento obbligatorio con TensorAxis.

| Campo | Vincolo e uso |
|---|---|
| coordinateSystemId, axisIndex | PK composta, FK verso CoordinateSystem, intero da 0 a rango−1 |
| axisTypeEnumId | Discriminante obbligatorio per i modi sotto indicati. Riutilizzare seed solo se semanticamente equivalenti |
| purposeEnumId | Ruolo della collezione, obbligatorio se necessario per disambiguare |
| indexEnumTypeId | FK EnumerationType per il dominio simbolico |
| indexEnumGroupId | FK Enumeration per un gruppo concreto o congelato. Controllare tipo e compatibilità |
| tupleTensorId | FK Tensor per dominio di tuple. Validare arità e ordine, evitare autoriferimenti circolari |
| parameterId | FK Parameter per una dimensione simbolica. Il valore concreto deve essere intero valido |
| refEntityName, refPkPrimaryValue, refPkSecondaryValue, refPkRestCombinedValue | Convenzione di CategoryObject e EntityAuditLog, text-medium alla baseline. Verificare lunghezze e codec Moqui prima di fissare i nomi |

Per i riferimenti generici usare la stessa scomposizione delle PK di CategoryObject, inclusa la parte residua oltre la seconda chiave. Non incollare stringhe con delimitatori arbitrari. Riutilizzare il codec del framework ove disponibile. Non copiare categoryId, identità categoriale o logica dei morfismi.

| Modo | Dati ammessi | Controllo |
|---|---|---|
| N posizionale | Nessun riferimento | Lunghezza dalla forma del contenitore. Per I×3×J registrare esplicitamente l’asse 1 nel sistema completo |
| S insieme | Tipo astratto, gruppo concreto o coppia coerente | Distinguere dichiarazione, binding e snapshot. Supportare il gruppo congelato senza FK fragile alla definizione |
| T tuple | tupleTensorId | Preservare ordine delle tuple e dei componenti |
| P parametrico | parameterId | Risolvere nel contesto corretto. Per un risultato concreto conservare l’estensione senza dipendenza mutabile |
| R dominio | Entity, PK completa e ruolo deterministico | Eventuale gruppo o tuple solo come snapshot validato dello stesso asse, mai seconda sorgente concorrente |

Usare un solo modo primario per riga. Verificare che due sistemi parziali non vengano confusi con uno completo. Se esistono righe, esigerne una per posizione, senza buchi. Per N verificare compatibilità quando si riusa il sistema, senza duplicare size e stride. Un sistema geometrico senza righe resta valido secondo le regole precedenti. Distinguere dati posizionali da perdita di tutti i record di un sistema indicizzato. In assenza di prova di completezza rifiutare la degradazione. Usare errori esistenti coerenti o messaggi localizzati nuovi dopo verifica del catalogo.

## 4. A4–A5 | Dal compilatore al database

Lavorare in modifiche isolate e reversibili. Per ogni passaggio eseguire il test mirato, poi l’intero gruppo correlato. Registrare un fallimento riproducibile prima del rimedio quando si corregge un difetto. Non aggiornare output attesi per far passare il confronto senza un oracolo separato.

| Punto di ingresso alla baseline | Azione e prova |
|---|---|
| `crates/math-lang/src/lower.rs` | Seguire Dim N/S/T/P dalla dichiarazione alla concretizzazione. Emettere il sistema nella stessa rappresentazione di record usata dai seed. Testare le incognite senza MathModelData proprio, ∀ e uses annidati |
| `crates/math-engines/src/model.rs` | Centralizzare una risoluzione per valore e posizione, con tipo, ordine, provenienza e stato di verifica. Eliminare i due recuperi da label segnalati dall’agente. Nessuna semantica ricavata da shape, symbol o prefisso ID |
| `src/persist.rs` e lettori di componenti salvati, incluso `stored.rs` | Estendere raccolta della chiusura, caricamento a lotti, rinomina e canonicalizzazione. Rileggere template dal DB senza .math. Evitare scansioni per membro, ricorsioni infinite e cancellazione di sistemi condivisi |
| `src/services.rs`, `src/frozen.rs`, `src/results.rs` | Scrivere sistemi storici risolti con gruppi congelati e dati immutabili. Nessun parentTensorId verso un template riscrivibile. Mantenere il simbolo tramite MathModelData del run |
| `src/connected.rs`, `src/learned.rs` | Confrontare tipo di dominio, membri e ordine. Per differenze esplicite E027 prima del calcolo. Assi solo posizionali o dinamici irrisolti dichiarati come tali. Preservare pesi condivisi, non duplicare le variabili addestrabili |
| Servizi di grafi, mesh, geometria e chart | Separare ruolo, ordine e presentazione. Ricontrollare E044, previousMatrixId e il percorso di salvataggio senza modello. Non creare geometria dalla dimensione della curva di training |

1. Costruire il lettore nuovo e un convertitore legacy separato. Durante il confronto sul clone esigere equivalenza tra vecchio e nuovo a livello di domini e valori. Se entrambi presenti e discordanti, fallire con proprietario, dato e posizione. A regime nessun fallback al vecchio schema.
2. Rendere esplicito il ciclo di vita. Il template conserva tipi e parametri. L’istanza risolve gruppi e dimensioni. La run conserva l’ordine effettivo indipendentemente da modifiche successive. Non modificare in place un sistema condiviso. Testare il riuso dello stesso sistema tra due modelli, la riscrittura di uno solo e due run concorrenti.
3. Per transpose permutare i domini, per riduzione rimuovere soltanto gli assi ridotti, per contrazione verificare gli indici comuni, per reshape non trasportare nomi se manca una corrispondenza definita. Verificare broadcast, selezione, assi ripetuti, input sparsi, uscite generate a runtime e conservazione dell’ordine dei valori. Nessun riallineamento silenzioso.
4. Per riferimenti generici accettare soltanto collezioni e ruoli risolti da codice registrato. Usare EntityFacade e autorizzazioni dell’utente. Vietare espressioni, query e nomi di servizio eseguibili presi dai record. Se una parte della collezione è invisibile, impedire che il cambiamento di cardinalità passi per un ordine valido. Provare utente autorizzato, permessi parziali e negati. Usare MoquiConf.xml per soglie e comportamenti configurabili.
5. Inserire sistema, righe e risultato nella stessa transazione. Forzare errore dopo la prima riga e verificare assenza di residui. Con persist=false non creare alcun record persistente. Validare anche con ECA disabilitate. Verificare cache dopo commit, rollback e riavvio. Non trattare un ordine dinamico sconosciuto come posizionale verificato.

## 5. Migrazione separata degli spazi

Aggiungere `Matrix.vectorSpaceEnumId` come su Vector e Tensor. Aggiungere `Transformation.domainSpaceEnumId` e `Transformation.codomainSpaceEnumId` opzionali con relazioni distinte a Enumeration. Validare il dominio di valori ammesso dai seed. Il primo campo della Matrix identifica lo spazio della matrice stessa. Non copiarvi il dominio, il codominio o una deduzione m×n.

Per ogni Matrix inventariare riferimenti come operando, risultato, metrica, grafo e CoordinateSystemTransformation. Classificare la funzione matematica prima di trasferire dati. Una trasformazione che calcola un’inversa o una norma non eredita automaticamente il dominio della mappa rappresentata dalla matrice. Per un cambio da a a b, il dominio è lo spazio sorgente e il codominio quello destinazione. Due frame distinti possono avere lo stesso spazio. Conservare entrambi i frame. Per y=A u con A di forma 3×2 verificare due ingressi e tre uscite. La semplice presenza di A in una formula non autorizza il trasferimento.

| Dato preesistente | Migrazione |
|---|---|
| Campi nulli | Nessuna inferenza |
| Mappa esplicita e univoca | Copiare sui campi corretti dell’operazione, verificare direzione e conflitti |
| Più utilizzi | Analizzare separatamente ciascuna operazione. Evitare propagazione indiscriminata |
| Attribuzione automatica storica dimostrata | Registrare origine e decisione. Nessuna rimozione sulla sola coincidenza della dimensione |
| Matrice standalone con dichiarazione esplicita senza destinazione, origine incerta o conflitto | Conservare vecchi dati, segnalare ID e bloccare la rimozione interessata. Non creare Transformation fittizie |

La rimozione dei due campi da Matrix è indipendente dalla rimozione dei sei da TensorAxis. Se un componente esterno scrive ancora i campi, documentare chiamata e fixture, mantenere la compatibilità necessaria e non dichiarare completato il taglio. Nessuna modifica a compliance.

## 6. A6 | Migrazione e rimozione

- Produrre prima un dry-run con conteggi per modo, campi valorizzati, PK, sistemi condivisi, orfani, conflitti, unità e limiti. Conservare esportazione ripristinabile. Applicare sul clone con scritture concorrenti escluse o controllo di versione. Eseguire due volte, verificare idempotenza e ripristino.
- Riconoscere i riferimenti preesistenti a EnumerationType, Enumeration congelata, Tensor di tuple e Parameter tramite metadati reali. Non scambiare tipo e gruppo. Non trasformare un riferimento sconosciuto in record generico solo perché i nomi dei campi coincidono. Campi uomId, domainMin, domainMax o PK secondaria valorizzati richiedono destinazione verificata o blocco con dati integri.
- Confrontare prima e dopo valori, rango, tipo, ordine per chiave completa, unità dichiarate, geometria, ruoli e risultati. Tenere separati confronto semantico e hash fisico. Se cambia la serializzazione, documentare versione e confronto storico. Non riscrivere le impronte delle run per nascondere divergenze. Preservare E031 per incompatibilità effettive ed E039 per gruppi congelati.
- Solo dopo il confronto positivo rimuovere da TensorAxis `uomId`, `domainMin`, `domainMax`, `refEntityName`, `refPkPrimaryValue`, `refPkSecondaryValue`, la relazione Uom e gli indici TENSAXIS_ENTPKPR e TENSAXIS_PKPRIM. Conservare TENSAXIS_AXISPURP, relazioni valide, seed, PK e nullabilità originali. Restano `tensorId`, `axisIndex`, `axisSize`, `axisStride`, `axisTypeEnumId`, `purposeEnumId`, `label`. I due tag sono obbligatori alla baseline. Nessuna duplicazione dei riferimenti a dominio nei tag.
- Preparare l’upgrade fisico secondo le convenzioni del framework. Verificare separatamente database nuovo e database aggiornato, inclusi vincoli residui sui campi Matrix e CoordinateSystem. Non supporre che cambiare XML rimuova colonne o NOT NULL. Provare il runtime senza accesso alle colonne ritirate. Fornire procedura inversa provata su clone. Non eseguire DROP su installazioni condivise.

## 7. A7–A8 | Criteri di consegna e ripartenza

Usare il CSV associato come registro della nuova esecuzione. Conservare separatamente le evidenze vecchie. AX08 ora accetta contenitori distinti a parità di contenuto. AX34 segue il trasferimento degli spazi. AX35 ammette solo il delta qui documentato. CS01–CS18 completano i casi nuovi. Non aspettare A7 per eseguire i test di una fase.

| Passaggio | Condizione per avanzare |
|---|---|
| A3 → A4 | AX07–AX15 e CS01–CS05 dimostrati su record provvisori per il percorso tipizzato. Riferimenti R eseguibili solo dopo CS06–CS09 |
| A4 → A5 | Letture coerenti senza label o ID sintetici. Gli errori intenzionali falliscono nel punto previsto |
| A5 → A6 | Ordini storici, risultati, transazioni e permessi provati per ogni percorso abilitato. Migrazione a secco senza perdite per il perimetro da rimuovere |
| A6 → A7 | Doppia conversione, rollback, cold read e controlli dello schema riusciti. Nessun consumatore attivo dei campi rimossi |
| A7 → A8 | Suite completa e documentazione allineata. Separare esplicitamente eventuali blocchi residui dalla ripresa delle attività indipendenti |

Per ogni riga salvare SHA, comando ripetibile, risultato osservato ed evidenza. Stati ammessi NOT RUN, PASS, FAIL, PARTIAL, BLOCKED, SKIPPED. PASS richiede l’oracolo indicato. Un provider sostitutivo non dimostra quello richiesto. Per un errore riprodurre, ridurre a fixture, correggere, rilanciare il gruppo e poi la suite. Nessun numero ereditato dal vecchio handoff vale come esito corrente.

Eseguire dal workspace MR Moqui i comandi validati in `docs/Verification.md` o nella documentazione equivalente del checkout. Ricompilare worker e server interessati. Eseguire `moqui check runtime/components/addon/moqui-math` e la suite `moqui test moqui-math --db fresh` solo dopo aver verificato isolamento e sintassi locale. Includere crate, worker, Reference, Candle, Faer, persistenza, grafi, connessioni, FEM, algebra, ONNX e training disponibili. Distinguere verifiche CPU e GPU. Nessuna modifica agli altri componenti. Segnalare le incompatibilità con test di contratto locali.

Dopo A7 riprendere R022–R029 su mesh, matrici e sparsità, R030–R041 sulle leggi finite, R042–R052 su riproducibilità, transazioni e permessi, R053–R055 per la chiusura. Riconciliare R014–R021 con il nuovo registro. Il completamento degli assi non equivale alla release completa.

Consegnare modifiche separate per test, schema additivo e seed, lettori, writer, migrazione, rimozioni e documentazione. Aggiornare in inglese Language.md, Audit.md, Verification, documentazione geometrica e handoff. Riportare casi non migrabili, test realmente eseguiti, conteggi, commit e blocchi. Non pubblicare fixture private, dati aziendali o modifiche altrui.

### Riferimenti alla revisione esaminata

- [Entità e seed geometrici](https://github.com/moqui-industrial/moqui-math/blob/9990dd379c97324ef12fea8395a2498b77247cd5/entity/MathEntities.xml)
- [Contratto del linguaggio](https://github.com/moqui-industrial/moqui-math/blob/9990dd379c97324ef12fea8395a2498b77247cd5/docs/Language.md)
- [Registro di audit](https://github.com/moqui-industrial/moqui-math/blob/9990dd379c97324ef12fea8395a2498b77247cd5/docs/Audit.md)

