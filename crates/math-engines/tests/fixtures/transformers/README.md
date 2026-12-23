# Due Transformer componibili in Moqui Math

Prova di fattibilità basata su [Language §11.10](https://github.com/moqui-industrial/moqui-math/blob/2800b3aed43c8b2113707748fb63a536bfccc478/docs/Language.md) e sulle implementazioni [BERT](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/bert/modeling_bert.py) e [GPT-2](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/gpt2/modeling_gpt2.py) di Hugging Face Transformers 4.57.1. Formule riscritte per questa prova. Nessun checkpoint distribuito.

- `blocks/` e `models/` usano la sintassi proposta. Ciascuna radice usa quattro definizioni in dieci occorrenze. I due strati sono espliciti. Le dimensioni sono fissate dalla radice. H, e e mode sono costanti specializzate in compilazione.
- `expand.py` implementa solo queste forme a un livello con sostituzione testuale, un risultato Y per blocco, ordine già risolto e nomi scelti senza collisioni. In Rust serviranno AST e identità qualificate. La concatenazione a1Wq è una convenzione locale del test.
- `expanded/` contiene i file accettati dal traduttore Rust precompilato disponibile, di revisione precedente non identificata. `seed/` contiene i record ricostruiti dal confronto canonico del traduttore con XML vuoto, poi ricontrollati con compare_translations. Il nome temporaneo zztryprobe in native.log identifica il file passato al comparatore. Ordine di importazione, valori predefiniti e vincoli DB restano da verificare. I pesi sono input esterni.
- `bill/` illustra separatamente la distinta attesa. Richiede le definizioni registrate dei blocchi. Esclusa dal confronto nativo e dalla prova numerica.
- `fixtures/` contiene ingressi e valori attesi FP64 per 15 uscite per modello. BERT restituisce m2Y senza pooler. GPT-2 restituisce logits su tutti i token con E condivisa. Batch 1, sequenza 4, vocabolario 13, due teste, dimensione 8, intermedio 16. Inferenza senza dropout o cache. Indici token e posizione a base zero.

## Riproduzione

Da questa directory con Python 3.10+, NumPy e SciPy, senza opzione -O, eseguire su una copia di lavoro

```sh
sha256sum -c SHA256SUMS
python verify.py
```

verify.py rigenera espansioni, distinte e fixture. Controlla l'espansione contro la copia precedente, esegue i nodi XML in NumPy e confronta con una seconda formulazione a teste separate. I seed sono fissi. Dopo modifiche alle formule rigenerarli col compilatore Moqui ed eseguire il confronto nativo. Il test locale non collega dinamicamente il compilatore Rust. Per ripetere il confronto sui modelli originali Hugging Face, in un ambiente con PyTorch CPU e transformers==4.57.1 eseguire

```sh
python check_hf.py
```

Questo secondo script usa solo configurazioni locali e pesi sintetici. È stato controllato sintatticamente, resta da eseguire. Nessun test qui certifica provider, caricamento DB o addestramento. Python è esclusivamente strumentazione della prova.
