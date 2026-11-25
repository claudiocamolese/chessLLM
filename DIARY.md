# Diario del progetto Chess LLM

Questo file registra decisioni, modifiche, esperimenti e limiti dei risultati.
Aggiornarlo a ogni modifica significativa o nuova osservazione. Separare fatti
misurati e ipotesi; riportare comandi, configurazioni e percorsi degli artefatti.
Il diario fornisce contesto per le sessioni successive; il write-up finale sarà
scritto personalmente dallo studente, come richiesto dal professore.

**Stato attuale (2026-11-23 09:00):** candidato consigliato cand4 (seed 9001: P 0,202, vs base 0,566). Dettagli sotto.
File: `data2/submissions/cand4_soup_c2c3_05` (media dei pesi di cand2 e cand3).
Metodo: posizioni on-policy/self-play etichettate con Q da alpha-beta sulla
valutazione del motore, target prior·exp(Q/30) + blunder loss + hinge.
Nessuna submission inviata.

Stato precedente (2026-11-19): conferma Opponent SFT conclusa: `not_confirmed_local_pool`.
Diretto controbase48,05% IC95%[46,29%;49,81%]; guadagno sul pool comune
+0,10pp IC[-1,37;+1,50]pp. Base riferimento; nessuna Fase2 automatica, test intatto.

## 2026-11-17 — Setup già completato

- Repository ufficiale: `nathanael-fijalkow/chess-post-training`, commit iniziale
  `13ba3ceb3846428a4b84b826f6bfb33b96f99a30`.
- Codice originale di architettura, tokenizer, inferenza e valutazione conservato.
- Pesi base originali: 946.816 parametri float32, SHA256
  `81d876f61d8966f3c49815c0c5ff932092dd9ddcea5afdce7d7cc2591e23d15e`.
- Storage: `data2 -> /data2/ccamolese/chessLLM`; ambiente, cache, dataset,
  checkpoint e risultati sul disco dati perché `/home` è quasi piena.
- Python 3.11.15, torch 2.5.1+cu121: adattamento locale al driver NVIDIA 535,
  senza modifiche all'architettura. Due RTX 2080 Ti; CPU Ryzen 3950X, 16 core/32 thread.
- `source env.sh` attiva ambiente e percorsi. `WORKSPACE.md` contiene i dettagli.
- Verifiche passate: checksum/struttura pesi, CPU, contesto 256 token,
  forward/backward su entrambe le GPU, dipendenze e CLI.
- Smoke evaluation base, seed 0, 10 aperture, entrambi i colori: L0 0,700;
  L1 0,150; legalità top1 83,45%, entro top3 96,38%.
  Risultati: `results/base_setup.json`. Campione piccolo, non baseline definitiva.

## 2026-11-17 — Avvio primo esperimento autorizzato

**Richiesta:** implementare ed eseguire la prima proposta, mantenendo questo diario.

**Metodo scelto:** distillazione on-policy conservativa con Stockfish come teacher,
legalità, KL verso una copia congelata del base e replay di partite Lichess.
La correzione usa target morbidi fra più mosse buone; nessun PPO in questa fase.
Partite contro base e motore fornito L1–L3, con storia UCI completa e regole
ufficiali (250 semimosse, patte reclamabili, top3 e fallback).

**Motivazione/ipotesi:** correggere errori tattici su posizioni effettivamente
visitate, limitando la perdita di capacità preesistenti. Non è ancora dimostrato
che questo migliori entrambi gli obiettivi del compito.

**Osservazioni dal codice:** l'esempio on-policy originale non ha una KL al base;
replay e teacher sono opzionali; termina la raccolta a 200 anziché 250 semimosse.
Il motore usa anche ricerca di quiescenza; il suo score statico è relativo al
giocatore di turno. Embedding di input e output condividono i pesi.

**Contesto del corso:** obiettivo A = media L1–L3, obiettivo B = torneo. Il torneo
intermedio non è valutato. Il professore riferisce 0,315/0,175/0,100 contro L1/L2/L3
ma 0,46 contro base su 200 partite: migliorare A non garantisce migliorare B.
Le ipotesi della chat sulle rappresentazioni interne non sono evidenza sperimentale.

**Piano operativo:** installare teacher e preparare replay; implementare pipeline
con metadati e split aperture; testarne la correttezza; raccogliere un pilot;
allenare con pochi aggiornamenti e valutare base/candidato sulle stesse aperture
di validazione. Nessuna submission o scrittura del write-up finale.

### Implementazione — raccolta e replay

- Creato package `posttrain/`, separato dal codice ufficiale. `common.py`
  definisce uno split deterministico per hash delle prime 8 semimosse: 80%
  train, 10% validation, 10% test. Storie di apertura identiche restano nello
  stesso split; questo non elimina trasposizioni o contaminazione del pretraining.
- `collect.py` usa `play_game` ufficiale, con aperture accoppiate per colore:
  50% partite contro base, 50% ripartite fra L1/L2/L3. Etichetta solo turni del
  candidato, campionando le fasi della partita fino a 250 semimosse.
- Teacher scaricato da release ufficiale Stockfish 19 (`sf_19`), binario universal
  Linux x86-64, in `data2/tools/`. Una thread e 32 MiB hash per worker.
- Label: MultiPV top3 + mossa effettivamente giocata, 5.000 nodi per analisi;
  score convertiti al punto di vista del giocatore, mate limitato a 10.000 cp.
  Soft target con temperatura 100 cp; peso 0,15 + min(regret/150, 2) + fallback.
  Sono scelte iniziali da validare: budget ridotti possono produrre label rumorose.
- Aggiunta dipendenza `pyarrow` per leggere il primo shard Lichess (500k partite,
  ~140 MB). Il formato non è SAN: esempio `WPe2e4`, promozioni fra parentesi.
  `prepare_replay.py` converte in UCI e valida ogni mossa con python-chess,
  tronca solo a destra a 255 mosse, mantiene BOS e non inventa storie da FEN.
- Replay previsto: 3.000 partite train e 128 diagnostiche validation, separate
  con lo stesso hash aperture. Appartengono al range visto dal base: la validation
  misura conservazione durante post-training, non generalizzazione del pretraining.

### Implementazione — training e valutazione

- Il binario precompilato Stockfish 19 non funziona con la glibc locale.
  Risolto compilando i sorgenti inclusi nella release ufficiale:
  `make -j8 build ARCH=x86-64-avx2` in `data2/tools/stockfish/src`.
  Log `logs/stockfish-build.log`; test UCI e MultiPV riusciti. Nessuna modifica di sistema.
- Replay preparato: 3.000 train + 128 validation da 3.782 righe del primo shard;
  37 partite scartate perché troppo corte. Checksum shard verificato contro HF.
  Manifest: `datasets/replay_v1/manifest.json`.
- `posttrain/train.py`: target morbidi pesati per regret, loss legalità, KL forward
  completa `KL(base || candidato)` e CE di replay con padding ignorato.
  Coefficienti iniziali: teacher 0,5; legalità 0,2; KL 2,0; replay 0,25.
  Batch 32 posizioni + 8 partite replay; float32, gradient clipping 1, AdamW
  senza weight decay. Prima prova 1 epoca, LR 1e-5; eventuale confronto 3e-5.
  Il base è congelato; si salvano solo pesi float32 conformi alla struttura ufficiale.
- Per ridurre memoria, la testa condivisa di output è applicata solo all'ultimo
  hidden state delle posizioni etichettate; è matematicamente la stessa inferenza.
- `posttrain/evaluate.py`: runner ufficiale invariato, stessi avversari/semi/aperture
  per base e candidati, confronto contro base con colori scambiati. Usa aperture
  validation/test e intervalli bootstrap a blocchi di apertura, preservando i colori.
  Non converte risultati di un singolo confronto in Elo di torneo.
- Test mirati aggiunti per prospettiva degli score, split, contesti lunghi,
  equivalenza con il forward ufficiale, gradienti/loss, padding e punteggi per colore.

### Verifiche iniziali

- Smoke collection completata: 4 partite, 32 posizioni etichettate, artefatti in
  `datasets/smoke_v1/`. Serve solo a verificare il percorso, non a valutare il metodo.
- Un test aveva un valore atteso errato: python-chess converte matto in 1 in
  9.999 cp con `mate_score=10000`, preservando la distanza dal matto. Corretto
  il test, senza cambiare il calcolo dello score.
- Aggiunte diagnostiche di legalità per fasi sulle 128 partite replay validation.
  Sono storie reali con teacher forcing: non sostituiscono le metriche delle
  partite effettivamente giocate dal candidato.

- Tutti gli 8 test mirati passano dopo la correzione del valore atteso.
  Smoke training su GPU riuscito (2 step), pesi salvati e validati:
  `checkpoints/smoke_v1/`; log `logs/smoke-train-v1.log`.
- Avviata la raccolta del primo ciclo reale:
  `uv run --locked -m posttrain.collect --out data2/datasets/onpolicy_r1_v1 --games 512 --workers 12 --positions-per-game 24 --nodes 5000`.
  Log `logs/collect-r1-v1.log`. Il nome "r1" indica il primo ciclo a partire dal base.
- La valutazione aggiunge anche legalità per fasi sulle vere storie del confronto
  candidato/base: ricostruisce le decisioni e verifica che coincidano con i contatori
  del runner ufficiale. Distinta dalla diagnostica teacher-forced del replay.
- In corso test di identità della valutazione: usare i pesi base sia come base sia
  come candidato deve dare identici score contro motore e 0,5 nel confronto diretto
  accoppiato per colori. Non va confuso con una valutazione di un modello allenato.

- Test di identità passato: delta contro motore esattamente 0, score diretto 0,5.
  Aggiunto test di conversione con una vera sequenza di sottopromozione legale.
- Il training verifica che i target siano legali, le probabilità normalizzate,
  le storie complete entro il limite e le aperture appartenenti al train split.
  I manifest registrano hash del codice e di `uv.lock`, oltre a dati e pesi.
- Aggiunti `AGENTS.md` per rendere persistente la richiesta di aggiornare il diario,
  e `posttrain/README.md` con metodo, comandi, riproducibilità e limiti.
  Aggiornato `WORKSPACE.md`, che non deve più descrivere lo stato come solo setup.

### Primo dataset reale completato

- `datasets/onpolicy_r1_v1/`: 512 partite, 11.636 posizioni; 256 partite contro
  base, 86 L1, 86 L2, 84 L3. Raccolta + label ~131 secondi con 12 worker.
- Terminazioni: 233 ripetizioni, 267 matti, 10 stalli, 2 materiali insufficienti.
  Questo conferma che le ripetizioni sono frequenti in questo campione, senza
  dimostrare che il training possa risolverle o che siano sempre cattive scelte.
- Distribuzione delle posizioni per blocchi di 50 semimosse: 7.660 prima di 50,
  3.506 tra 50–99, 470 tra 100–149; nessuna da 150 in poi. Le partite finiscono
  presto nonostante il limite di 250: il campionamento non crea posizioni lunghe
  assenti dalle partite. Il replay resta importante; questo è un limite del pilot.
- Regret medio etichettato ~682 cp; include mate score e analisi a budget limitato,
  quindi non va letto come perdita materiale media affidabile.
- Avviati due training indipendenti dal base sullo stesso dataset: 1 epoca,
  LR 1e-5 su cuda:0 e 3e-5 su cuda:1, seed 42, stessi coefficienti e batch.
  Artefatti `checkpoints/pilot_r1_lr1e5/`, `checkpoints/pilot_r1_lr3e5/`;
  log `logs/train-r1-lr1e5.log`, `logs/train-r1-lr3e5.log`.

### Training del primo ciclo completato

- Entrambi i run completati: 364 aggiornamenti ciascuno, ~10 secondi di training
  incluse le diagnostiche finali (esclusa diagnostica iniziale). È un pilot piccolo;
  raccolta/teacher ed evaluation dominano il costo, non la rete da 1M parametri.
- Variazione relativa L2 dei parametri rispetto al base: 0,224% (LR 1e-5),
  0,569% (LR 3e-5). Tutti i checkpoint superano i controlli ufficiali dei tensori.
- Replay validation, 9.581 token: NLL base 2,4102; dopo LR 1e-5 2,4223;
  dopo LR 3e-5 2,4388. Accuratezza next-move: 33,23% -> 33,51% / 33,10%.
  Primo segnale: una lieve perdita di likelihood sulle partite reali, maggiore
  con LR alto. Non basta a concludere sulle prestazioni scacchistiche.
- Legalità top3 teacher-forced: prime 50 semimosse ~99,7%; tra 50–99 ~97,2%
  prima e ~96,9% dopo. Il campione non contiene posizioni da 200 semimosse in poi;
  la percentuale della fascia 150–199 ha pochi casi e non va generalizzata.
- Le ripetizioni nella raccolta sono soprattutto nel base contro se stesso:
  198/256; contro L1 20/86, L2 10/86, L3 5/84. Non equivalgono automaticamente
  a errori: il valore di una patta dipende dalla posizione.
- Avviata evaluation accoppiata su validation, seed 101 e 202, 16 aperture per seed:
  64 partite per livello per modello (L1/L2/L3), più 64 candidato/base per candidato.
  Totale 704 partite. Comando in `posttrain/README.md`; log
  `logs/eval-r1-validation.log`, report `results/pilot_r1_validation/summary.json`.
  Il test split resta inutilizzato per evitare selezione ripetuta sul test.

### Risultati pilota — validation iniziale (32 aperture, 2 colori)

| Modello | L1 | L2 | L3 | Media L1–L3 | Contro base |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0,10156 | 0,07813 | 0,03906 | 0,07292 | — |
| LR 1e-5 | 0,16406 | 0,08594 | 0,04688 | 0,09896 | 0,49219 |
| LR 3e-5 | 0,15625 | 0,10938 | 0,04688 | 0,10417 | 0,50781 |

- 64 partite per livello/modello, 64 dirette per candidato; 704 partite totali.
  Contro base: LR 1e-5 = 8V/47P/9S; LR 3e-5 = 8V/49P/7S.
- Bootstrap 95% del guadagno medio contro motore (blocchi apertura):
  LR 1e-5 [-0,00521; +0,05469], LR 3e-5 [circa 0; +0,06250].
  Contro base, CI95%: LR 1e-5 [0,42969; 0,54688], LR 3e-5 [0,45313; 0,55469].
- Legalità entro top3 contro motore: base 97,47%; LR 1e-5 97,37%; LR 3e-5 97,09%.
  Il vantaggio di score non deriva da un aumento aggregato della legalità.
  Le storie giocate cambiano fra modelli: il confronto aggregato non isola la
  capacità di riconoscere mosse legali sulle medesime posizioni.
- Considerazione: prima evidenza promettente per A, nessuna evidenza robusta
  di vantaggio/svantaggio nel confronto diretto. Le frequenze di ripetizione
  rimangono alte (45/64 e 46/64 nei due confronti diretti).
- Decisione prima di vedere altri risultati: fissare il candidato LR 3e-5
  (media motore maggiore, confronto base vicino a 0,5) e fare una conferma su
  64 nuove aperture validation, senza ulteriore training né tuning. Selezione
  dei nuovi seed basata solo sulla disgiunzione delle aperture, non sui punteggi.
  Il test split resta riservato.

- Conferma avviata, seed scelti per disgiunzione: 404 e 707, 32 aperture ciascuno.
  `uv run --locked -m posttrain.evaluate --models lr3e5=data2/checkpoints/pilot_r1_lr3e5/final --out data2/results/pilot_r1_confirmation --split validation --seeds 404 707 --n-openings 32 --workers 12`.
  Previste 896 partite: 128 per livello per modello (base/candidato), 128 dirette.
  Log `logs/eval-r1-confirmation.log`; report `results/pilot_r1_confirmation/summary.json`.

- Aggiunti collegamenti comodi ai pesi finali, senza duplicare i file:
  `data2/models/pilot_r1_lr1e5/` e `data2/models/pilot_r1_lr3e5/` puntano ai rispettivi
  checkpoint finali. Indice con hash e riferimenti ai report:
  `data2/models/pilot_r1_manifest.json`. Sono candidati pilota, non una scelta
  definitiva per la consegna.

### Nuova richiesta — Weights & Biases

- L'utente richiede che ogni training e la relativa valutazione siano registrati
  su W&B. Integrare logging automatico per i run futuri e importare i log locali
  dei run già svolti, dichiarando esplicitamente l'importazione retrospettiva.
  Configurazioni, metriche per step, diagnostiche, risultati e hash devono essere
  tracciabili. Non inventare metriche, timestamp originali o misure di sistema
  non raccolte durante i run precedenti.
- La conferma del candidato LR 3e-5 era già in corso al momento della richiesta;
  sarà importata una volta terminata, insieme alla validation iniziale.

### Conferma indipendente del primo candidato (64 nuove aperture validation)

| Modello | L1 | L2 | L3 | Media L1–L3 | Contro base |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0,08984 | 0,07031 | 0,03516 | 0,06510 | — |
| LR 3e-5 | 0,13672 | 0,02734 | 0,03125 | 0,06510 | 0,55078 |

- 128 partite per livello/modello e 128 dirette; 896 partite totali.
  Contro base: 18V/105P/5S; CI95% bootstrap per apertura [0,51953; 0,58203].
- Il guadagno medio contro motore è esattamente zero in questo campione,
  CI95% [-0,02344; +0,02344]. Il miglioramento del pilot su A **non è confermato**:
  L1 migliora, L2 peggiora, L3 leggermente peggiore. Non selezionare solo L1.
- Il confronto diretto è invece favorevole in questa conferma, ma riguarda
  soltanto il base e questa distribuzione di aperture; non prova forza nel torneo.
  104/128 partite dirette terminano per ripetizione: il comportamento resta rilevante.
- Decisione: conservare il checkpoint come primo candidato utile, senza dichiarare
  risolti entrambi gli obiettivi e senza promuoverlo a modello definitivo.
  Non sono stati ritoccati i pesi dopo avere visto la conferma; test split intatto.
- Prima di modificare il codice per W&B, archiviate le sorgenti originali di training
  e verificati i loro hash contro il manifest del run:
  `results/pilot_r1_original_training_source.tar.gz`. Il lock originale del training
  è identificato dal suo hash; l'aggiunta di W&B aggiorna l'ambiente successivo.

### Integrazione W&B

- Aggiunto `wandb` all'ambiente. L'account già configurato è accessibile, entity
  `claudiocamolese-politecnico-di-torino`; progetto scelto `chess-llm`.
  URL: https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm
- `posttrain/tracking.py`: run distinti training/evaluation, ID deterministici,
  collegamenti locali `wandb*.json`, import retrospettivo marcato e senza telemetria
  storica inventata. Import dello smoke training riuscito online.
- Training futuri: loss per ogni step (teacher, legalità, KL, replay, grad norm),
  diagnostiche pre/post, configurazioni e hash, dati convertiti + manifest e partite,
  codice, checkpoint per epoca/finale, durata e variazione dei pesi come artefatti.
- Evaluation future: run W&B aperti prima delle partite, avanzamento provvisorio,
  metriche finali L1–L3, confronto base, intervalli bootstrap, legalità per fase,
  partite JSONL e report integrali. Ogni candidato rinvia al run del proprio training.
- File locali W&B, cache e staging indirizzati su `data2/` da `env.sh`.
  La configurazione/credenziali già presenti non vengono sovrascritte né copiate
  negli artefatti; gli snapshot del codice usano una lista esplicita di file.
- Avviato import di entrambi i training reali e delle valutazioni identity,
  validation e confirmation. Registro `logs/wandb-import-pilot-r1.log`.
- Avviati test live separati di training (2 step, checkpoint `wandb_live_smoke`)
  ed evaluation (`eval_wandb_live_smoke`, identità). Sono test dell'integrazione,
  non ulteriori candidati da confrontare per la consegna.

- Import dei due training reali e di tutte le evaluation custom completato online.
  Anche i test live W&B sono riusciti: metriche/artefatti sincronizzati, run conclusi,
  guardia di chiusura in caso di eccezioni e più run evaluation simultanei funzionanti.
  Documentazione aggiornata in `posttrain/README.md` e `WORKSPACE.md`.
- Aggiunto import del formato originale `evaluate.py` per registrare anche
  `results/base_setup.json` (40 partite di verifica setup) senza inventare CI o
  diagnostiche assenti dal suo report.

### Verifica finale del primo ciclo e del tracking

- Verificati tramite API W&B **14 run remoti conclusi**, inclusi i test:
  4 training (2 pilota, smoke iniziale, smoke live) e 10 evaluation
  (identity, validation, confirmation, smoke live e verifica setup).
- Verificate remotamente tutte le 364 loss per step per ciascun training pilota
  e le 2 loss dello smoke live, oltre agli artefatti caricati. I valori della
  conferma su W&B coincidono con i JSON locali (score contro base 0,55078125;
  media motore 0,0651041667).
- Il confronto tensore per tensore tra smoke precedente e smoke con W&B live
  dà uguaglianza esatta: in questo controllo, il logging non altera il training.
- Base originale preservato; codice ufficiale Python invariato; checkpoint
  validati; 8 test mirati passati; dipendenze coerenti (`uv pip check`);
  nessun errore di whitespace (`git diff --check`).
- Nessuna storia d'apertura identica attraversa train e validation iniziale;
  conferma su aperture disgiunte dalla validation iniziale. Questo non esclude
  trasposizioni e non è una stima su aperture private del professore.
- Indice `data2/models/pilot_r1_manifest.json` aggiornato con stato finale,
  risultato di conferma e link W&B dei training. Tutti i pesi e artefatti locali
  rimangono in `data2/`; non è stata inviata alcuna submission.

**Considerazione per il prossimo esperimento (non ancora avviato):** verificare
se un nuovo ciclo on-policy e una copertura maggiore delle posizioni problematiche
contro L2/L3 mantengano il vantaggio sul base. Il guadagno medio contro motore
del primo campione non si è replicato: non aumentare semplicemente epoche o LR
assumendo che quel guadagno fosse robusto.

## 2026-11-17 — Secondo ciclo autorizzato

- L'utente autorizza l'intero prossimo esperimento proposto, con W&B e diario.
- Piano fissato prima dei risultati: partire da `data2/models/pilot_r1_lr3e5`,
  raccogliere 1.024 partite (512 contro base, 256 L2, 256 L3), colori accoppiati,
  su nuove aperture train disgiunte dalle 256 del primo ciclo.
- Label iniziali Stockfish a 5.000 nodi; se regret iniziale >=150 cp o fallback,
  rianalizzare sia alternative sia mossa giocata a 20.000 nodi. Il trigger è
  euristico e la prima stima può essere rumorosa; registrare entrambe le stime.
- Training: 1 epoca, LR 1e-5, seed 42, aggregazione delle posizioni R1 e R2;
  stessi coefficienti teacher/legalità/KL/replay. Riferimento KL sempre base
  originale congelato, non R1; nuovo optimizer come documentato.
- Valutazione prevista su 64 nuove aperture validation, escluse quelle già usate
  in R1; base, R1 e R2 contro L1/L2/L3 e confronti diretti a colori scambiati.
  Il test split resta intatto. Nessun PPO e nessuna submission in questo ciclo.
- Modifiche `collect.py`: mix dei livelli configurabile, esclusione delle aperture
  già usate (anche duplicati), raffinamento adattivo e metadati di provenienza.

- Estesa evaluation con `--exclude-openings-from` e `--all-pairs`: oltre ai
  confronti con base, misura R2 contro R1 direttamente e il guadagno contro
  motore R2-R1 sulle medesime aperture. Nei riepiloghi `versus_base` vengono
  filtrate soltanto le partite contro base, senza mescolare gli altri avversari.
  Nuove metriche e CI sono registrate anche su W&B.
- Aggiunti test mirati per mix 50/25/25, budget del teacher applicato anche alla
  mossa giocata e punteggi diretti per entrambi i colori.

### Avvio raccolta R2

- 11 test mirati passati. Smoke del raffinamento: 4 partite, 16 posizioni,
  tutte rianalizzate forzando soglia zero; test riuscito. Nessun training eseguito
  sullo smoke, artefatti `datasets/r2_refinement_smoke/`.
- Avviata raccolta reale:
  `uv run --locked -m posttrain.collect --model data2/models/pilot_r1_lr3e5 --out data2/datasets/onpolicy_r2_v1 --games 1024 --workers 12 --positions-per-game 24 --nodes 5000 --refine-nodes 20000 --refine-regret-cp 150 --engine-levels 2 3 --seed 20261118 --exclude-openings-from data2/datasets/onpolicy_r1_v1/games.jsonl`.
  Log `logs/collect-r2-v1.log`. Le aperture train nuove sono 512, ciascuna giocata
  con entrambi i colori; quelle del primo ciclo vengono escluse.

- Archiviate le sorgenti della raccolta in `datasets/onpolicy_r2_v1/source.tar.gz`,
  verificando gli hash registrati prima di modificare ulteriormente la pipeline.
- Migliorata tracciabilità del training: manifest con link al run genitore,
  artefatti dei pesi iniziali e del riferimento, dipendenza W&B dall'artefatto
  finale di R1. Gli snapshot della raccolta vengono inclusi negli input W&B.
- Avviato controllo end-to-end della nuova evaluation all-pairs con tre copie
  identiche del base, atteso score 0,5 in tutti i confronti e guadagni motore nulli.
  Anche questo controllo è registrato su W&B, separato dall'esperimento reale.

- Il controllo hash ha intercettato una modifica concorrente durante lo snapshot
  iniziale: nessun archivio parziale è stato accettato. Ricostruite le sole versioni
  precedenti dei due file modificati e verificato ogni file dell'archivio contro
  gli hash del manifest di raccolta. Lo snapshot finale è completo e verificato.

- Test end-to-end all-pairs passato: score 0,5 in tutte le coppie, differenze
  motore nulle e conteggi `versus_base` senza contaminazione dalle altre coppie.
- Salvato piano predefinito in `results/onpolicy_r2_plan.json` prima di training
  e risultati: nuovo candidato `checkpoints/onpolicy_r2_lr1e5`, evaluation
  `results/onpolicy_r2_validation`, seed 808/909 e 32 nuove aperture per seed.
  Escluse anche le due aperture usate nello smoke all-pairs. Previsti 1.536
  incontri: 1.152 contro motore e 384 diretti (128 per coppia base/R1/R2).

### Raccolta partite R2 completata, label in corso

- Confermato mix esatto: 512 partite contro base, 256 L2, 256 L3, su 512 nuove
  aperture train senza sovrapposizione con R1. Terminazioni: 465 ripetizioni,
  546 matti, 13 stalli. Questi sono dati di raccolta, non risultati held-out.
- Verificata via API disponibilità dell'artefatto W&B finale di R1, che sarà
  registrato come dipendenza del training R2.
- Considerazione: questo ciclo varia contemporaneamente le posizioni on-policy,
  il mix di avversari e il budget adattivo del teacher. Valuta il metodo combinato;
  non permette di attribuire un eventuale guadagno a una singola componente.

### Dataset R2 completato e training avviato

- Raccolta + labeling completati in ~334 secondi: 22.966 nuove posizioni;
  6.614 raffinate a 20.000 nodi (28,8%). Regret finale medio ~599 cp, influenzato
  da mate score e budget di ricerca, non interpretabile come perdita materiale media.
- Copertura per blocchi di 50 semimosse: 15.494 prima di 50, 6.627 tra 50–99,
  831 tra 100–149, 14 tra 150–199; nessuna oltre 199. Il limite sulle storie
  lunghe persiste; non attribuire affidabilità a percentuali basate su 14 casi.
- Training aggregato: 11.636 R1 + 22.966 R2 = 34.602 posizioni; le righe nuove
  rappresentano circa 2/3 del dataset prima dei pesi di regret. Previsti 1.082 step.
- Comando:
  `WANDB_RUN_GROUP=onpolicy-round2 uv run --locked -m posttrain.train --model data2/models/pilot_r1_lr3e5 --data data2/datasets/onpolicy_r1_v1/positions.jsonl data2/datasets/onpolicy_r2_v1/positions.jsonl --out data2/checkpoints/onpolicy_r2_lr1e5 --lr 1e-5 --epochs 1 --device cuda:0`.
  Log `logs/train-r2-lr1e5.log`; W&B live, gruppo `onpolicy-round2`.

### Training R2 completato; confronto held-out avviato

- 1.082 step completati in ~36 secondi (esclusi setup e diagnostica iniziale),
  una sola epoca come pianificato. Variazione relativa L2 dal base 0,711%.
  Pesi float32 conformi, SHA256 finale
  `48b4cb0f21fccb1d28962c694fcf485b6e9b5a7adb94ecc92913a61f1c88ba96`.
- Replay validation: NLL 2,43884 (R1 iniziale) -> 2,43394 (R2); accuratezza
  next-move 33,10% -> 33,18%. NLL ancora peggiore del base originale (2,41023).
  Legalità top3 teacher-forced tra 50–99 semimosse 96,88% -> 96,78%; oltre
  100 semimosse sostanzialmente invariata su questo piccolo campione.
  Queste diagnostiche non determinano il risultato delle partite.
- Run W&B concluso online:
  https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/train-cba43c70331e66f3
  Sorgenti archiviate e hash verificati in `checkpoints/onpolicy_r2_lr1e5/source.tar.gz`.
- Alias dei pesi `data2/models/onpolicy_r2_lr1e5/` creato senza duplicazione.
- Avviata valutazione:
  `WANDB_RUN_GROUP=onpolicy-round2 uv run --locked -m posttrain.evaluate --models r1=data2/models/pilot_r1_lr3e5 r2=data2/models/onpolicy_r2_lr1e5 --out data2/results/onpolicy_r2_validation --split validation --seeds 808 909 --n-openings 32 --workers 12 --all-pairs --exclude-openings-from data2/results/pilot_r1_validation/summary.json data2/results/pilot_r1_confirmation/summary.json data2/results/eval_r2_allpairs_smoke/summary.json`.
  Log `logs/eval-r2-validation.log`; tre run W&B live. Non sono previsti ulteriori
  aggiornamenti dei pesi in risposta ai risultati di questa valutazione.

- Verifica remota W&B training riuscita: run `finished`, presenti tutte le
  1.082 loss per step e dipendenza dall'artefatto `train-836e0ffff7f5f35f-final:v0`.
- Verificati checksum e struttura di base, R1 e R2: base e R1 invariati, R2
  coincide con il checkpoint finale validato. Dipendenze coerenti e diff pulito
  da errori di whitespace. Il codice Python ufficiale resta invariato.

### Risultati R2 — 64 nuove aperture validation, stessi avversari/semi/colori

| Modello | L1 | L2 | L3 | Media L1–L3 | Score contro base |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0,16797 | 0,08984 | 0,03906 | 0,09896 | — |
| R1 | 0,16406 | 0,09766 | 0,01953 | 0,09375 | 0,53125 |
| R2 | 0,16406 | 0,05859 | 0,02734 | 0,08333 | 0,51953 |

- 128 partite per livello per modello, 128 per coppia di modelli: 1.536 incontri
  totali, ~246 secondi prima dell'upload finale dei report. Test split intatto.
- Contro base: R1 19V/98P/11S, CI95% [0,48828; 0,57422]; R2 13V/107P/8S,
  CI95% [0,48828; 0,55469]. Entrambi i CI di questo campione includono 0,5.
- R2 contro R1: 9V/114P/5S, score 0,515625, CI95% [0,49219; 0,53906].
  Nessuna evidenza robusta di superiorità diretta di R2; 114/128 partite
  terminano per ripetizione. Contro base le ripetizioni sono 92/128 per R1 e
  100/128 per R2: non emerge una riduzione delle ripetizioni in questo ciclo.
- Guadagno medio motore R2-base = -0,015625, CI95% [-0,04557; +0,01302].
  R2-R1 = -0,010417, CI95% [-0,03516; +0,01432]. La regressione puntuale non
  dimostra una perdita certa di forza, ma non sostiene la promozione del modello.
- Legalità aggregata top1 contro motore: base 86,16%, R1 86,42%, R2 87,09%;
  entro top3: base 96,72%, R1 97,18%, R2 97,20%. La legalità aggregata aumenta
  senza un guadagno di score; le distribuzioni delle storie giocate differiscono.
- Decisione: **non promuovere R2**, conservare R1 come riferimento provvisorio
  per gli esperimenti successivi. Nessun ulteriore tuning effettuato su questi
  risultati; il protocollo autorizzato è stato completato, nessuna submission.
- Considerazione: questo tentativo di iterazione SFT non ha dimostrato di
  risolvere la debolezza contro L2/L3. Replay/CE e legalità non sono criteri
  sufficienti per selezionare un modello. Un prossimo metodo dovrà affrontare
  più direttamente le decisioni e gli esiti delle partite, mantenendo controlli
  contro base e regolarizzazione; non avviato automaticamente in questo ciclo.

### Chiusura e verifiche R2

- Verificati tramite API i tre run evaluation W&B in stato `finished`, con medie
  motore e score diretti identici ai report locali, incluso R2 contro R1.
  Base: https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/evalu-39c55c6c29173663
  R1: https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/evalu-c6a77b9f2c9b05fe
  R2: https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/evalu-0b2a9824ce0b9c0f
- Verificata disgiunzione delle 64 aperture dai report precedenti, incluse quelle
  dello smoke. Indice conclusivo `data2/models/onpolicy_r2_manifest.json` con hash,
  link W&B, riferimento al piano e risultati; candidato marcato non promosso.
- Ripetuti i test mirati dopo le modifiche di logging e lineage; codice ufficiale
  conservato. Il ciclo termina con artefatti e risultati conservati, senza
  avviare altri training o modificare i pesi sulla base di questi risultati.

## 2026-11-17 — Proposta del prossimo esperimento (non avviato)

- Alla domanda "prossimo step", raccomandazione: pilot PPO regolarizzato con
  reward di partita, per verificare un obiettivo diverso dalla distillazione SFT.
  R2 non dimostra che Stockfish o SFT siano inutili: fallisce questa specifica
  combinazione di dati/target/iperparametri, con intervalli ancora ampi.
- Proposta: due pilot brevi con protocollo uguale, inizializzati rispettivamente
  da base e R1. R1 è un riferimento provvisorio, non un miglioramento confermato
  contro motore; il confronto evita di assumere che sia il punto di partenza migliore.
- Mix avversari mantenuto 50% base, 25% L2, 25% L3 per limitare cambi simultanei.
  Budget iniziale indicativo: 512 partite per inizializzazione, aggiornamenti piccoli.
- Reward principale esito (+1 vittoria, 0 patta, -1 sconfitta), eventualmente con
  shaping posizionale piccolo e limitato, senza premi ripetuti per materiale
  già posseduto e senza penalizzare indiscriminatamente le patte. Il peso e la
  definizione dello shaping vanno fissati prima dell'esecuzione, non sono validati.
- KL verso base originale, termine di legalità e piccolo replay. Value head
  solo in training e rimosso dall'export; inferenza ufficiale invariata.
- Punto tecnico essenziale: PPO richiede rollout stocastici con probabilità
  dell'effettiva policy di raccolta. Non usare le partite greedy esistenti come
  rollout PPO e non attribuire al modello la log-probabilità di mosse di fallback
  casuali. Definire e testare il trattamento degli illegali prima del training.
- Valutare sempre con il runner greedy/top3 ufficiale; confronto accoppiato
  base/R1/nuovi candidati su nuove aperture validation, test split riservato,
  tracciamento W&B e diario. RL non garantisce miglioramento o assenza di reward hacking.
- Nessun nuovo training avviato in questo turno: qui è stata definita la proposta.

## 2026-11-17 — Pilot PPO autorizzato

- L'utente risponde "vai": autorizzati implementazione, controlli, due pilot e
  relativa evaluation, con W&B e diario come nei cicli precedenti.
- Protocollo fissato prima dei risultati: 512 partite per inizializzazione (base
  e R1), 4 round on-policy da 128 partite, medesime aperture train nuove e colori
  accoppiati, mix 50% base / 25% L2 / 25% L3. Nessun riuso di rollout SFT/greedy.
- Reward solo terminale +1/0/-1, **nessuno shaping** in questo primo pilot:
  differenze di materiale e penalità generiche alle patte non vengono introdotte.
- Policy di raccolta: categorical a temperatura 1 normalizzata sulle mosse UCI
  canoniche legali, maschera usata esclusivamente in training. Registrare la
  log-probabilità condizionale effettiva e usarla anche nel rapporto PPO.
  Nessun fallback del candidato: gli eventuali fallback dell'avversario base
  appartengono all'ambiente e non sono azioni del candidato. L'inferenza ufficiale
  greedy/top3 senza maschera resta identica; il gap fra training/eval va misurato.
- PPO clip 0,2; due passate per round; LR actor 1e-5, value head 3e-4;
  value loss 0,5, KL completa verso base 1,0, legalità raw 0,2, replay 0,1,
  entropy bonus condizionale 0,001; gradient clipping 1. Value head iniziale zero,
  usata solo in training, esportare esclusivamente ChessGPT float32.
- Return Monte Carlo non scontato (gamma=1), vantaggio return meno value old,
  normalizzato sul round. Limite indicativo KL old-policy 0,02 per interrompere
  passate troppo aggressive. Parametri iniziali scelti, non validati come ottimali.
- Valutare i due candidati con base e R1 su 64 aperture validation nuove,
  livelli 1–3 e confronti diretti; test split riservato. Nessun tuning aggiuntivo
  sui risultati di questo pilot, nessuna submission.

### Implementazione PPO

- Aggiunto `posttrain/ppo.py`, senza modificare `chess_hw/`: runner di training
  stocastico con le regole di fine partita ufficiali, critic lineare separato,
  return terminali Monte Carlo, surrogate PPO clipped e value loss clipped.
- Ogni round salva policy e critic della raccolta, partite, prefissi UCI completi,
  azioni, maschere, probabilità old e value old. Controllo pre-update delle
  probabilità CPU/GPU (tolleranza 2e-4) per prevenire policy vecchie o ratio errati.
- Vantaggi normalizzati sull'intero round; stop degli aggiornamenti quando la
  KL approssimata dalla policy di raccolta supera 0,02. Le metriche di rollout
  sono stocastiche e non vanno confuse con le valutazioni greedy ufficiali.
- W&B live: configurazione, provenance/parent, loss per step, statistiche dei
  rollout per avversario, probabilità legale raw, critic, policy per round e
  pesi finali. Il critic è un artefatto di training separato dall'export ufficiale.
- Test aggiunti: distribuzione condizionale legale, maschera vuota, clipping
  dei vantaggi positivi/negativi, direzione del gradiente, reward per colore,
  matto/patta e equivalenza del forward actor con il modello ufficiale.

- Il test di equivalenza della testa last-token richiede tolleranza numerica,
  non uguaglianza bitwise: cambiare la dimensione della moltiplicazione GEMM
  produce arrotondamenti float32. Usata tolleranza 1e-5, come nel controllo SFT;
  non è stata cambiata la funzione forward ufficiale.

### Verifica integrazione PPO

- Tutti i 16 test mirati passano. Smoke live W&B completato su 8 partite,
  un round e due aggiornamenti: `checkpoints/ppo_integration_smoke_v1/`, log
  `logs/ppo-integration-smoke-v1.log`. Nessun criterio di forza ricavato dallo smoke.
- Aggiunti hash espliciti della policy/critic di raccolta e artefatto dello stato
  iniziale di rollout, per ricostruire quale distribuzione ha prodotto ogni round.
- Le due inizializzazioni useranno gli stessi 256 nuovi prefissi di apertura
  train; esclusi R1, R2 e smoke. Due processi di training distinti, 8 worker CPU
  ciascuno e una GPU ciascuno: nessun training distribuito o sub-agente.

### Avvio dei due pilot completi

- Controllo aggiuntivo smoke superato: ogni azione corrisponde alla mossa
  effettivamente giocata, il prefisso contiene tutta la storia, colori e return
  sono corretti, nessun fallback del candidato, export conforme all'architettura.
- Piano salvato prima dei risultati in `results/ppo_pilot_v1_plan.json`.
  Evaluation prevista con base/R1/PPO-base/PPO-R1, 64 nuove aperture validation,
  confronti all-pairs (2.304 partite totali); test split riservato.
- Training base: `WANDB_RUN_GROUP=ppo-pilot-v1 uv run --locked -m posttrain.ppo --model base_model --out data2/checkpoints/ppo_base_v1 --games 512 --round-games 128 --workers 8 --device cuda:0 --exclude-openings-from data2/datasets/onpolicy_r1_v1/games.jsonl data2/datasets/onpolicy_r2_v1/games.jsonl data2/checkpoints/ppo_integration_smoke_v1/round1/games.jsonl`.
- Training R1: stesso comando con `--model data2/models/pilot_r1_lr3e5`,
  `--out data2/checkpoints/ppo_r1_v1`, `--device cuda:1`.
  Log rispettivamente `logs/ppo-base-v1.log`, `logs/ppo-r1-v1.log`; entrambi W&B live.

### Controllo intermedio PPO (non valutazione di forza)

- Entrambi completano due round: PPO-base 252 aggiornamenti (110 + 142),
  PPO-R1 145 (68 + 77). Lo stop KL previsto scatta in alcuni round; non forziamo
  due passate quando questo violerebbe il limite fissato.
- Errori massimi CPU/GPU nella log-probabilità della policy di raccolta circa
  8–9e-6, ben sotto la tolleranza 2e-4.
- Reward nei primi due round: PPO-base 6 vittorie, 108 patte, 142 sconfitte;
  PPO-R1 3 vittorie, 99 patte, 154 sconfitte. Segnale terminale povero di vittorie;
  non sono numeri greedy ufficiali e non consentono confronto con R1/SFT.
- A differenza della raccolta SFT, compaiono alcune storie oltre 200 semimosse
  (25 posizioni nel round 2 PPO-base), ma rimangono poche rispetto al totale.
  Nessun cambiamento agli iperparametri in risposta a queste osservazioni.

### Training dei due pilot PPO completato

- PPO-base: 512 partite, 429 aggiornamenti, ~160 secondi inclusa raccolta;
  7 vittorie / 215 patte / 290 sconfitte nei rollout stocastici. Variazione L2
  relativa dal base 0,231%; replay NLL 2,41023 -> 2,41989.
- PPO-R1: 512 partite, 305 aggiornamenti, ~150 secondi inclusa raccolta;
  3 vittorie / 204 patte / 305 sconfitte nei rollout stocastici. Variazione L2
  relativa dal base 0,589%; replay NLL R1 2,43884 -> 2,43210.
- La differenza nel numero di aggiornamenti deriva dallo stesso stop KL applicato
  ai due run, non da budget adattati dopo la valutazione. Le vittorie rare rendono
  difficile attribuire eventuali guadagni a un apprendimento di come vincere.
- Snapshot del codice verificati contro i manifest e archiviati nei due output;
  export conformi ai controlli ufficiali, critic esclusi. Alias in
  `data2/models/ppo_base_v1/` e `data2/models/ppo_r1_v1/`.
- W&B training base:
  https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/train-314102dab6585df7
  Training da R1:
  https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/train-22c1122c2fe14fd8
- Avviata evaluation ufficiale greedy su 64 nuove aperture validation, seed
  1101/1202, con base/R1/PPO-base/PPO-R1 e tutte le coppie. 1.536 partite contro
  motore + 768 dirette = 2.304. Log `logs/eval-ppo-pilot-v1.log`;
  report `results/ppo_pilot_v1_validation/summary.json`. Esclusi tutti i precedenti
  report validation; test split riservato. W&B live, gruppo `ppo-pilot-v1`.

- Verifica API W&B: entrambi i training sono `finished`, rispettivamente tutte
  le 429 e 305 loss per step presenti, 18 artefatti per run (dati, policy,
  critic e source/log). Il numero di update effettivo è quello registrato,
  non il massimo teorico di due passate complete per round.

- Audit locale aggiuntivo: hash delle policy/critic di comportamento verificati
  per tutti gli otto round; ricalcolati log-prob e value su campioni iniziale,
  centrale e finale di ciascun round, coerenti con i valori salvati. Pesi originali
  base e R1 ancora identici ai checksum precedenti; export PPO conformi.

### Risultato finale PPO — validation, nessuna promozione

- Evaluation completata: 2.304 partite, 64 nuove aperture, colori appaiati,
  seed 1101/1202. Ogni livello ha 128 partite per modello e ogni coppia diretta
  128 partite. Il test split non è stato usato.

| Modello | L1 | L2 | L3 | Media L1–L3 | Score contro base |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0,17969 | 0,05469 | 0,01953 | 0,08464 | — |
| R1 | 0,17578 | 0,05859 | 0,04688 | 0,09375 | 0,45703 |
| PPO-base | 0,16406 | 0,07422 | 0,04297 | 0,09375 | 0,50000 |
| PPO-R1 | 0,13672 | 0,06641 | 0,05469 | 0,08594 | 0,48438 |

- Guadagno motore PPO-base sul base +0,00911, CI95% appaiato per apertura
  [-0,01693; 0,03516]; PPO-R1 +0,00130 [-0,01953; 0,02604]. Entrambi compatibili
  con nessun guadagno. PPO-base contro R1 0,48828; PPO-R1 contro R1 0,49609;
  PPO-base contro PPO-R1 0,50000; tutti gli intervalli includono 0,5.
- Contro base: PPO-base 9V/110P/9S, CI95% [0,46094; 0,53906]; PPO-R1
  6V/112P/10S, CI95% [0,45313; 0,51563]. Dominano le ripetizioni (105 e 109
  partite rispettivamente), senza evidenza che PPO abbia imparato a chiudere.
- Legalità top1/entro top3: base 87,106%/97,157%; R1 87,178%/97,359%;
  PPO-base 86,817%/97,153%; PPO-R1 86,823%/97,417%. La maschera durante
  il training non si traduce in un miglioramento robusto della legalità raw.
- Osservazione importante: R1 sul campione nuovo fa 6V/105P/17S contro base,
  0,45703, CI95% [0,42188; 0,48828]. Il vantaggio delle precedenti coorti
  non è stabile. Aggregazione descrittiva delle quattro coorti disgiunte:
  448 partite, 51V/357P/40S, score 0,51228, CI95% [0,49219; 0,53237].
  `results/r1_cumulative_validation.json` contiene fonti e caveat: include la
  coorte di selezione R1, quindi non è una nuova conferma indipendente.
- Decisione: conservare entrambi i PPO senza promuoverli; mantenere il base
  come controllo e R1 come comparatore. Nessuna prova di maggiore forza generale.
  Ipotesi per un futuro esperimento, non ancora verificata: reward terminale
  molto rado e poche vittorie potrebbero richiedere un segnale tattico più denso,
  con controlli espliciti sulle ripetizioni e sul divario sampling/greedy.
- Report completo: `results/ppo_pilot_v1_validation/summary.json`, partite e
  diagnostiche nella stessa directory; tutti i risultati sono registrati su W&B.

### Chiusura e verifiche finali del ciclo PPO

- Verificati via API i quattro run evaluation W&B: tutti `finished`; media
  motore e score contro base coincidono con il report locale. Registrata anche
  la decisione `not_promoted` nei due training e nelle relative evaluation.
- Indice checkpoint/hash/link training/evaluation:
  `data2/models/ppo_pilot_v1_manifest.json`. Nessun checkpoint sovrascritto.
- Analisi cumulativa R1 sincronizzata come analisi descrittiva distinta, con
  caveat di selezione e report sorgenti come artefatti:
  https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/analy-9c80955fc43f74bf
- Verifica finale: `source env.sh; uv run --locked python -m unittest discover -s tests -v`
  passa tutti i 16 test. `git diff --check` pulito; nessuna modifica a
  `chess_hw/`, `evaluate.py`, `submit.py` o `examples/` rispetto al repository.
- Esperimento concluso anche se negativo: non eseguiti altri training sulla
  base dei risultati, nessuna submission. Il prossimo esperimento richiede
  una nuova ipotesi e un piano fissato prima di valutarne gli esiti.

## 2026-11-17 — Pilot reward denso autorizzato

- Richiesta «vai»: procediamo con il nuovo esperimento, senza promuovere i PPO
  precedenti. Ipotesi: credito locale materiale/posizione aiuta quando il reward
  finale ha pochissime vittorie. Non è ancora un risultato sperimentale.
- Considerazione: con gamma=1 e Monte Carlo, reward potenziale differenziale
  telescopa in outcome meno potenziale iniziale; non crea da solo credito locale.
  Introduciamo GAE lambda=0,95 e un controllo GAE senza shaping per isolare
  l'effetto della densificazione da quello del nuovo stimatore dei vantaggi.
- Potenziale = 0,25*tanh(cp/400), cp della valutazione statica ufficiale
  (materiale + tabelle di posizione), sempre dalla prospettiva del candidato.
  Transizioni tra decisioni del candidato, includendo risposta dell'avversario;
  reward = outcome all'ultimo passo + Phi(successivo) - Phi(attuale).
  Potenziale e bootstrap terminali zero, anche per patta e limite di 250 plies.
  Con gamma=1 non si accumula reward netto da un ciclo che ritorna alla stessa
  posizione; nessun bonus per catture ripetute o penalità arbitraria per patte.
- Il segnale è un'euristica materiale/posizione, non una valutazione tattica
  con ricerca: può premiare posizioni materialmente buone ma tatticamente perse.
  Inoltre GAE con critic imperfetto introduce bias; il controllo appaiato è necessario.
- Aggiunti flag opzionali a `posttrain/ppo.py`; comportamento MC precedente
  resta default. GAE e potenziali registrati nei rollout; nessuna modifica al
  codice ufficiale. Test per prospettiva colore/turno, limite MC e telescoping.
- Piano prima dei risultati: due bracci dal base, stesso seed 20261120, 1.024
  partite ciascuno in 8 round da 128, stessi nuovi opening train, 50% base/
  25%L2/25%L3. GAE lambda0,95 per entrambi, shaping0 vs0,25. Restanti
  iperparametri PPO invariati. Una GPU e 8 worker per processo.
- Valutazione fissata: base, PPO-base precedente, GAE controllo e GAE shaping,
  64 nuove aperture validation (seed1303/1404), colori appaiati e tutte le
  coppie, 2.304 partite. Esclusi tutti i precedenti campioni validation.
  Nessun test split. Nessuna promozione se il guadagno motore è incerto o se
  manca evidenza di miglioramento contro base/controllo; nessun retuning post hoc.

### Verifica GAE/densificazione e avvio

- 18 test passati. Smoke W&B `checkpoints/ppo_dense_smoke_v1/`: 8 partite,
  2 aggiornamenti. Ricalcolati tutti i target GAE dai rollout e verificata
  l'identità somma reward = outcome meno potenziale iniziale per ogni partita.
  Nessuna inferenza sulla forza dallo smoke.
- Documentata la variante e il suo limite euristico in `posttrain/README.md`.
- Comando per ciascun braccio: `WANDB_RUN_GROUP=ppo-dense-v1 uv run --locked -m posttrain.ppo --out data2/checkpoints/ppo_gae_{control,dense}_v1 --games 1024 --round-games 128 --workers 8 --device cuda:{0,1} --seed 20261120 --advantage-estimator gae --shaping-weight {0,.25} --exclude-openings-from ...`.
  Lista esclusioni identica: raccolte SFT R1/R2, tutti i round dei precedenti
  PPO base/R1 e dei due smoke. Output nuovi, nessun peso sovrascritto.

### Audit appaiamento iniziale

- Primo round: 4.212 decisioni con storie, azioni, log-prob e value old
  esattamente identici tra controllo e shaping, come atteso da stessa policy,
  aperture e seed. Il solo cambiamento sono i target: differenza assoluta media
  dei return 0,11751 (range [-0,34197; 0,36222]), nonzero su tutte le posizioni.
  Audit in `results/ppo_dense_v1_initial_ablation_audit.json`.
- Completati due round: controllo 174 update, shaping162; differenza dovuta
  allo stop KL predefinito. Nessuna variazione agli iperparametri.

### Training GAE completati, evaluation avviata

- Controllo: 1.024 partite, 690 aggiornamenti, ~300 secondi inclusa raccolta;
  rollout stocastici 14V/398P/612S. NLL replay 2,41023 -> 2,41553,
  variazione L2 relativa dal base 0,2643%.
- Shaping: 1.024 partite, 660 aggiornamenti, ~290 secondi; rollout 12V/394P/618S.
  NLL replay 2,41023 -> 2,41568, variazione L2 relativa 0,2546%.
  Nessuna evidenza di beneficio dai soli rollout; attesa evaluation greedy.
- Pesi esportati conformi, base originale preservato. Alias:
  `models/ppo_gae_control_v1/`, `models/ppo_gae_dense_v1/`.
  Riassunto/checksum `results/ppo_dense_v1_training_summary.json`.
- Training W&B controllo:
  https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/train-ab3f87ca404586c9
  Training shaping:
  https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/train-6a0be0504f325cec
- Evaluation avviata con il piano fissato: `WANDB_RUN_GROUP=ppo-dense-v1 uv run --locked -m posttrain.evaluate --models ppo_base=data2/models/ppo_base_v1 gae_control=data2/models/ppo_gae_control_v1 gae_dense=data2/models/ppo_gae_dense_v1 --out data2/results/ppo_dense_v1_validation --seeds 1303 1404 --n-openings 32 --workers 12 --all-pairs --exclude-openings-from ...`.
  I sette report esclusi sono elencati esattamente nel piano JSON.
  Log `logs/eval-ppo-dense-v1.log`, risultati e partite in
  `results/ppo_dense_v1_validation/`. Tutto live W&B, test split intatto.

- Audit completo: 34.689 decisioni controllo e 34.723 shaping. Ricalcolati
  tutti i target GAE e verificato telescoping per tutte le 2.048 partite;
  verificati hash di policy/critic per tutti i 16 round e vecchie log-prob/value
  su campioni inizio/centro/fine di ogni round. Nessuna discrepanza rilevata.
  Audit `results/ppo_dense_v1_audit.json`; audit, piano e riassunto training
  copiati nella directory evaluation per includerli negli artefatti W&B.
- Verifica API W&B: entrambi i training `finished`, tutte le 690/660 loss per
  step presenti, 30 artefatti per run. Base originale ancora invariato.

### Risultati finali GAE / reward denso

- Tutte le 2.304 partite completate, 64 nuove aperture validation disgiunte da
  tutti i sette report precedenti; 128 partite per livello/modello o coppia.
  Report `results/ppo_dense_v1_validation/summary.json`, durata ~358 secondi
  inclusi replay diagnostici prima dell'upload finale W&B.

| Modello | L1 | L2 | L3 | Media L1–L3 | Score contro base |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0,12891 | 0,06250 | 0,02344 | 0,07161 | — |
| PPO MC precedente | 0,12891 | 0,05859 | 0,01563 | 0,06771 | 0,48828 |
| GAE controllo | 0,14453 | 0,08203 | 0,02344 | 0,08333 | 0,48828 |
| GAE denso | 0,10938 | 0,08203 | 0,03125 | 0,07422 | 0,51953 |

- Guadagni motore appaiati sul base: controllo +0,01172, CI95%
  [-0,01042; 0,03385]; denso +0,00260 [-0,02083; 0,02604]. Denso meno
  controllo -0,00911 [-0,02995; 0,01302]. Nessuno distingue un guadagno da zero.
- Contro base: controllo 11V/103P/14S, score0,48828, CI95%
  [0,44922; 0,53125]; denso 13V/107P/8S, score0,51953, CI95%
  [0,48828; 0,55078]. Il 51,95% del denso è incoraggiante solo come ipotesi,
  non evidenza di superiorità; i due CI includono0,5.
- Denso contro controllo: 18V/99P/11S, score0,52734, CI95%
  [0,49219; 0,56250]. Contro PPO MC: controllo0,51563 [0,48047;0,55078],
  denso0,48438 [0,45313;0,51172]. Tutti compatibili con la parità.
- Ripetizioni ancora dominanti: denso contro base105 partite su128,
  controllo99/128; non emerge evidenza che il reward denso risolva il problema.
- Legalità top1/entro top3 contro motore: base86,111%/96,834%;
  PPO MC87,040%/96,954%; controllo87,047%/97,324%; denso86,698%/97,295%.
  I miglioramenti di legalità non bastano a dimostrare maggiore forza.
- Decisione fissata: nessuna promozione. Il reward materiale/posizione non
  mostra beneficio affidabile rispetto al controllo GAE. Non estendere il
  training o modificare coefficienti usando questa coorte come obiettivo.
  I valori assoluti sono di un nuovo campione: confrontare solo modelli sulle
  stesse aperture; il precedente 9,38% PPO MC non è confrontabile direttamente
  con il suo 6,77% qui. Nessuna stima di Elo torneo.

### Chiusura del ciclo reward denso

- Verificati via API tutti e quattro i run evaluation: `finished`, medie motore
  e score contro base identici al report locale; decisione registrata anche nei
  due training. Indice pesi/hash/link: `data2/models/ppo_dense_v1_manifest.json`.
- I 18 test passano; controlli ufficiali sui pesi superati; `git diff --check`
  pulito e nessuna modifica al codice ufficiale. Base originale preservato.
- Piano, audit, target/partite, metriche, checkpoint e decisione sono tracciati
  su W&B, gruppo `ppo-dense-v1`; riepilogo finale in un run di analisi separato.
  Tutti i file grandi restano in data2. Nessun test split o submission.
- Esperimento concluso: risultato incerto, nessun beneficio affidabile del
  reward denso materiale/posizione sul controllo. Un eventuale prossimo ciclo
  dovrà verificare una nuova ipotesi, senza trattare il 51,95% come vittoria certa.

## 2026-11-17 — Nuovo ciclo: preferenze tattiche mirate

- Richiesta: continuare e migliorare il modello. PPO terminale e shaping statico
  non hanno dimostrato un guadagno robusto; passiamo a un segnale supervisionato
  locale con controllo della qualità del teacher, anziché ripetere PPO invariato.
- Ipotesi: correggere specificamente errori evitabili del base con DPO può essere
  più utile che imitare tutte le mosse Stockfish, incluse posizioni già perse.
  Seconda ipotesi da ablation: congelare embedding e primi due blocchi protegge
  le capacità esistenti. Non assumiamo che i primi strati codifichino la scacchiera.
- Riutilizzo di sole storie train R1/R2: 2.001 e 3.562 candidati con ply>=16,
  regret precedente>=100cp, miglior valore>=-200cp e mossa legale del modello.
  Deduplicazione della storia completa, campione massimo 2.048 prima di training.
- `posttrain/preferences.py`: ricalcola la vera scelta greedy del base su ciascuna
  storia, analizza top3 e scelta base con Stockfish20k/60k nodi. Accetta soltanto
  scelta migliore stabile ai due budget, guadagno>=150cp e posizione migliore
  >=-200cp. Esclude fallback del base. Budget finiti: label sempre approssimate.
- Target: coppia (mossa migliore, scelta base peggiore) sullo stesso prefisso.
  DPO usa il riferimento base congelato; log-normalizzatori si cancellano nel
  rapporto tra token. Aggiunti diagnostici su un gruppo di aperture train separate (~1/8),
  senza confonderli con la validation di forza del modello.
- Ablation fissata: due training dal base, stessi dati/seed20261121, 6 epoche,
  LR3e-5, beta0,5, DPO1 + CE chosen0,25 + legalità0,2 + KL base1 + replay0,5.
  Braccio `all` aggiorna tutta la rete; `last2` solo h.2/h.3 e ln_f, embedding
  input/output condivisi congelati. Architettura ed export ufficiali invariati.
- Evaluation fissata prima dei risultati: base/R1/DPO-all/DPO-last2, 64 nuove
  aperture validation, seed1505/1606, tutti i colori e tutte le coppie (2.304
  partite). Escludere tutte le precedenti coorti. Se emerge un candidato con
  miglioramento appaiato su entrambi gli obiettivi, conferma su nuove aperture;
  non selezionare soltanto il miglior seed. Test split riservato.

### Dataset preferenze e verifiche

- Rianalisi completata in ~40 secondi: 2.048 candidati ->1.195 accettati,
  455 senza vantaggio chiaro al budget basso, 395 instabili al budget alto,
  3 fallback del base. Split: 1.021 train e174 diagnostica per apertura.
- Precisazione sullo split: il bucket0 dello stesso hash aperture è uno degli
  otto bucket train, quindi atteso ~1/8 delle aperture train (non10%). La quota
  effettiva di posizioni dipende dalle partite/errori presenti:174/1.195 qui.
  Corretto il testo descrittivo; nessun cambiamento a label, split o filtri.
- Archiviate sorgenti originali della raccolta in
  `datasets/preferences_v1/source.tar.gz`; il manifest conserva gli hash originali.
  `posttrain/README.md` documenta DPO ibrido e ablation degli strati congelati.
- Tutti i21 test passano, inclusi direzione del gradiente DPO, normalizzatori,
  distacco del riferimento, immutabilità degli strati congelati dopo un update
  e rifiuto delle preferenze instabili tra i due budget.
- Smoke su2 step con W&B in `checkpoints/preference_smoke_v1/`: verifica tecnica,
  non prova di miglioramento. I due run reali useranno i coefficienti del piano.

### Training preferenze completati

- Comando dei due bracci: `WANDB_RUN_GROUP=preferences-v1 uv run --locked -m posttrain.train --objective dpo --trainable {all,last2} --data data2/datasets/preferences_v1/positions.jsonl --preference-validation data2/datasets/preferences_v1/validation.jsonl --out data2/checkpoints/preference_{all,last2}_v1 --epochs 6 --lr 3e-5 --beta .5 --teacher-weight .25 --legal-weight .2 --kl-weight 1 --replay-weight .5 --seed 20261121 --device cuda:{0,1}`.
- Entrambi192 aggiornamenti. All:946.816 parametri allenabili, ~22secondi,
  L2relativa0,742%; NLL replay2,41023 ->2,45066. Last2:331.008 parametri,
  ~18secondi, L2relativa0,519%; NLL replay ->2,44267.
- Diagnostica su174 preferenze di aperture train tenute fuori: accuratezza
  chosen>rejected da0 a3/174 (1,72%) per entrambi. Logit margin medio
  da-2,7818 a-2,6017(all)/-2,4871(last2). Probabilità chosen da4,90% a5,30%.
  Il modello apprende poco queste correzioni sulle aperture non allenate;
  non equivale ancora al risultato delle partite ufficiali.
- Congelamento verificato bitwise sui checkpoint finali: embedding, posizioni,
  h.0/h.1 identici al base nel braccio last2. Export conformi; alias
  `models/preference_all_v1/` e `models/preference_last2_v1/`.
  Riassunto `results/preference_v1_training_summary.json`.
- W&B all:
  https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/train-1a4b7553bc263baa
  W&B last2:
  https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/train-8d8c627d50e09164
- Evaluation fissata avviata: base/R1/DPO-all/DPO-last2, nuove64aperture,
  seed1505/1606,128partite perlivello/coppia. Esclusi gli8report precedenti
  elencati nel piano. Log `logs/eval-preference-v1.log`; output
  `results/preference_v1_validation/`. Test split riservato.

### Generalizzazione delle correzioni

- Analisi post-training sui dati di training, senza ulteriori aggiornamenti:
  DPO-all chosen>rejected69,83%, probabilità chosen23,01%, margin+0,4113;
  DPO-last2 accuratezza34,57%, probabilità chosen12,59%, margin-0,8109.
  Su174 esempi di aperture distinte entrambi restano1,72%.
- Evidenza di forte divario train/diagnostica: le correzioni vengono apprese
  soprattutto nei prefissi allenati. Il dato non dimostra l'assenza di un
  miglioramento nelle partite, ma sconsiglia di aggiungere epoche sullo stesso
  piccolo insieme. Nessun tuning dei pesi dopo questa osservazione.
- `results/preference_v1_generalization.json` incluso negli artefatti evaluation;
  accuratezza train aggiunta esplicitamente come diagnostica post hoc nei run.
  Verificate via API tutte le192 loss per step di entrambi i training W&B.

- Audit dataset completo:1.195 storie distinte ricostruite dalla posizione iniziale,
  maschere legali verificate, chosen/rejected legali e margini>=150cp ai due
  budget.456 aperture nel train preferenze e70 nella diagnostica, disgiunte.
  Distribuzione per50plies:707/419/69. Archivio sorgenti verificato contro
  tutti gli hash originali del manifest, base originale invariato.
- Precisazione: le aperture della diagnostica sono escluse dalle coppie DPO,
  non necessariamente dal pretraining o dal replay Lichess già usato. È un
  controllo di trasferimento delle correzioni, non generalizzazione da zero.
  Audit incluso in `results/preference_v1_validation/preference_v1_audit.json`.

### Esito DPO: nessuna promozione

| Modello | Media L1–L3 | Score contro base |
| --- | ---: | ---: |
| base | 0,09766 | — |
| R1 | 0,07292 | 0,50000 |
| DPO all | 0,09245 | 0,51563 |
| DPO last2 | 0,08073 | 0,46875 |

- Guadagno motore DPO-all -0,00521, CI95%[-0,02995;0,02214]; last2
  -0,01693 [-0,03776;0,00521]. Contro base:all14V/104P/10S,
  CI[0,48047;0,55078]; last2 4V/112P/12S, CI[0,44141;0,49609].
  Congelare i primi blocchi non protegge necessariamente la forza.
- R1 in questa coorte perde0,02474 contro motore rispetto al base,
  CI[-0,04557;-0,00391]. Non usarlo come incumbent migliore del base.
- Decisione: non promuovere nessuno.2.304partite; report
  `results/preference_v1_validation/summary.json`. Forte overfitting delle
  preferenze e nessun guadagno sui due obiettivi. Nessun ritocco al dataset DPO.

## 2026-11-17 — Proseguimento: rappresentazione della scacchiera

- L'utente chiede di migliorare: dopo il DPO negativo proseguiamo con un segnale
  più generale sui3.000 giochi Lichess già disponibili, evitando nuove epoche
  sui1.021 errori specifici. Nuova ipotesi, non un risultato: una supervisione
  ausiliaria sui pezzi potrebbe aiutare il tracking dello stato e la legalità.
  Il fatto che altri studenti riferiscano tentativi simili negativi resta contesto,
  non una verifica locale di questa implementazione.
- Piano prima dei risultati: due training dal base, stessa sequenza di batch e
  posizioni,2epoche, LR1e-5, batch8 partite, seed20261122. Obiettivo comune
  LM-CE1 + KLbase0,5 + legalità0,2. Braccio controllo senza loss board; braccio
  ausiliario aggiunge0,2*CE pezzo-per-casella, con classe vuota pesata0,25 e
  occupate1. Testa lineare128->64*13, LRtesta1e-3, mai esportata nel ChessGPT.
- Ogni batch usa128 stati token validi campionati per board/KL/legalità; LM
  su tutti i token. Etichette generate dalla storia completa con python-chess,
  senza fornirle in input al modello. Stato dopo il prefisso, prima della mossa
  target; padding escluso. Replay validation128giochi solo diagnostica di ritenzione.
- Evaluation base/controllo/ausiliario su64 nuove aperture validation,
  seed1707/1808, colori appaiati e tutte le coppie:1.536partite. Nessun test
  split. Promozione solo con evidenza appaiata e conferma indipendente.

### Implementazione e verifica board auxiliary

- Aggiunto `posttrain/board_aux.py`, separato da architettura/inferenza ufficiali.
  Cache uint8 dei pezzi e maschere legali impacchettate, versionata e con checksum
  degli input. Array caricati una volta in RAM per evitare decompressioni ripetute
  a ogni batch; checksum cache inclusi nel manifest e file caricati come artefatti.
- Test di allineamento iniziale/dopo e2e4, colori dei pezzi, legalità al turno
  corretto, invalidazione cache a input cambiato e gradienti board loss. Tutti
  i23test passano; documentazione aggiornata in `posttrain/README.md`.

- Cache pronta:198.933stati train dai3.000giochi e9.581 diagnostici dai128giochi.
  Smoke `checkpoints/board_aux_smoke_v1/` completato su2step con W&B; export
  ufficiale validato, testa ausiliaria salvata separatamente. Nessun criterio
  di forza dallo smoke. Controlli cache ripetuti dopo ottimizzazione RAM: passano.
- Avvio: `WANDB_RUN_GROUP=board-aux-v1 uv run --locked -m posttrain.board_aux --out data2/checkpoints/board_{control,aux}_v1 --board-weight {0,.2} --epochs 2 --device cuda:{0,1}`.
  Configurazione restante dal piano salvato prima del training; log
  `logs/board-{control,aux}-v1.log`. Nessuna modifica ai checkpoint precedenti.

- Regola di conferma resa esplicita prima dei risultati delle partite: se un
  candidato finale ha guadagno motore appaiato positivo e score>0,5 contro base,
  fissarlo senza retuning e confermare su256 nuove aperture validation. I valori
  positivi del pilot da soli non sono motivo di promozione; la conferma deve
  sostenere entrambi gli obiettivi. Piano JSON aggiornato prima della evaluation.

### Training board e diagnostica comparativa

- Due training completati su750update ciascuno: controllo~14,65s,
  ausiliario~14,00s (escluse preparazione/diagnostiche iniziali e upload finale).
  NLL replay base2,41023 ->2,41228 controllo /2,41217 ausiliario.
  Variazioni L2relative0,3375%/0,3396%. Primo batch LM/KL/legalità/board
  identico bitwise nei due bracci, prima di applicare i diversi pesi della loss.
- Testa ausiliaria finale: accuratezza caselle81,81%, pezzi occupati78,02%.
  Non confrontarla con la testa del controllo che non è stata allenata: non
  sarebbe una dimostrazione di migliore rappresentazione del backbone.
- Controllo aggiuntivo con LA STESSA testa allenata dall'ausiliario applicata ai
  tre backbone: pezzi occupati base77,72%, controllo77,87%, ausiliario78,02%.
  Predire sempre la scacchiera iniziale dà50,40% sui pezzi occupati e55,83%
  sulle caselle; la testa non si limita a quel baseline costante.
- Evidenza: informazione non banale sulla posizione è già leggibile dal base;
  non sostiene l'ipotesi della chat «nessuna rappresentazione interna». Non
  dimostra una rappresentazione completa/esatta o causalità sulla qualità delle
  mosse. Sono storie replay teacher-forced, già viste nel pretraining; le teste
  non sono state adattate indipendentemente a ciascun backbone.
- Statistiche in `results/board_aux_v1_training_summary.json` e
  `results/board_aux_v1_cross_head.json`, incluse negli artefatti evaluation.
  Verificate via API tutte le750 loss di entrambi i run W&B conclusi.
- W&B controllo:
  https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/train-71ffe7773d5eb6c1
  W&B ausiliario:
  https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/train-3e1a24583910e33f
- Evaluation in corso: `WANDB_RUN_GROUP=board-aux-v1 uv run --locked -m posttrain.evaluate --models control=data2/models/board_control_v1 board_aux=data2/models/board_aux_v1 --out data2/results/board_aux_v1_validation --seeds 1707 1808 --n-openings 32 --workers 12 --all-pairs --exclude-openings-from ...`.
  Nove report precedenti esclusi, elencati nel piano;1.152 partite motore e384
  dirette. Log `logs/eval-board-aux-v1.log`. Nessun test split.

### Pilot board: segnale positivo, conferma richiesta

| Modello | L1 | L2 | L3 | Media L1–L3 | Contro base |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0,15234 | 0,05859 | 0,03516 | 0,08203 | — |
| controllo | 0,17188 | 0,08203 | 0,01563 | 0,08984 | 0,50000 |
| ausiliario | 0,17188 | 0,08594 | 0,02344 | 0,09375 | 0,51172 |

-1.536partite completate. Guadagno appaiato ausiliario-base+0,01172,
  CI95%[-0,01302;0,03776]; controllo-base+0,00781 [-0,01432;0,02995].
  Ausiliario contro base13V/105P/10S, CI[0,47656;0,55078]; controllo
  10V/108P/10S CI[0,46484;0,53516]. Nessun guadagno robusto dal pilot.
- Ausiliario contro controllo score0,49609 CI[0,46875;0,51953], guadagno
  motore+0,00391 CI[-0,00651;0,01432]. Non attribuire un guadagno alla testa
  ausiliaria rispetto al controllo: qui non è distinto dalla parità.
- Scatta la regola fissata prima delle partite: ausiliario ha punto stimato
  positivo su entrambi gli obiettivi, controllo non supera0,5 contro base.
  Fissato SOLO `data2/models/board_aux_v1/`, SHA256
  `722cf1c9e98d2dbaf99cc286635b9556b42610da0f62325917c7f27092fb8e23`.
  Nessun cambiamento di training, pesi o coefficienti.
- Conferma indipendente su256 nuove aperture validation (seed1909/2010,
  128aperture ciascuno), esclusi tutti i report precedenti incluso questo pilot.
  Base+ausiliario:3.072partite motore +512dirette =3.584. Nessun test split.
  Comando `WANDB_RUN_GROUP=board-aux-v1 uv run --locked -m posttrain.evaluate --models board_aux=data2/models/board_aux_v1 --out data2/results/board_aux_v1_confirmation --seeds 1909 2010 --n-openings 128 --workers 12 --exclude-openings-from ...`.
  Log `logs/eval-board-aux-v1-confirmation.log`; output
  `results/board_aux_v1_confirmation/`. Non promuovere sulla sola selezione pilot.

## 2026-11-17 — Curriculum PPO con un budget più ampio

- La conferma del candidato board resta indipendente, con pesi fissati. In parallelo
  procediamo su un'altra limitazione misurata: i rollout PPO precedenti contro
  base/L2/L3 avevano solo circa1% di vittorie; 512/1.024partite erano piccoli
  pilot rispetto alla baseline del corso da12.000partite. Non attribuire quindi
  gli esiti negativi a un limite intrinseco di PPO.
- Nuovo piano:8.192partite da base,16round di512; seed20261123, GAE0,95,
  shaping potenziale0,25, iperparametri PPO precedenti invariati (LR1e-5,
  KL1, legalità0,2, replay0,1, due epoche massime e stop KL0,02).
- Prima metà:50%L0/25%L1/25%base. Seconda:25% ciascuno L0/L1/base/L2.
  Stessi colori appaiati; obiettivo è ottenere più vittorie e opportunità di
  imparare a concludere prima di aumentare la difficoltà. Questa è un'ipotesi.
  Il cambio di budget e curriculum insieme non isola causalmente i due fattori;
  lo scopo del run è verificare una policy migliore, non attribuire tutto al mix.
- Aggiunto `--opponent-schedule curriculum` a `posttrain/ppo.py`; default hard
  conserva esattamente il vecchio50%base/25%L2/25%L3. Test aggiunto per mix,
  ordine delle due fasi e mantenimento del comportamento precedente.
- Evaluation fissata: base/board_aux/curriculum su64 nuove aperture validation,
  seed2111/2212, tutti i colori e coppie (1.536partite). Escludere tutti i
  report precedenti, anche la conferma board in corso. Se il curriculum ha
  guadagno motore positivo e score>0,5 contro base, fissarlo per conferma su
 256 ulteriori aperture senza retuning. Nessun test split o submission.

### Primo round curriculum

-512partite:113V/255P/144S, un segnale positivo molto più frequente dei pilot
  precedenti (~1%vittorie). Per avversario:L0 256giochi score0,703125;
  L1 128 score0,05859; base128 score0,41406. Raccolta stocastica, non score
  greedy di valutazione e non prova di miglioramento generale.
-428update effettivi nel primo round con lo stesso stop KL predefinito.
  Comando: `WANDB_RUN_GROUP=curriculum-v1 uv run --locked -m posttrain.ppo --out data2/checkpoints/curriculum_v1 --games 8192 --round-games 512 --workers 8 --device cuda:0 --seed 20261123 --advantage-estimator gae --shaping-weight .25 --opponent-schedule curriculum --exclude-openings-from ...`.
  Esclusi tutti i giochi train SFT/PPO precedenti, compresi gli smoke; la lista
  esatta è nella configurazione manifest. Log `logs/curriculum-v1.log`.
  Il default PPO hard resta invariato e tutti gli8test PPO passano.

### Conferma board negativa: nessuna promozione

- Conferma completata:256 nuove aperture,3.584partite,512dirette contro base.
  Media L1–L3 base0,0882161, ausiliario0,0856120. Delta appaiato-0,0026042,
  CI95%[-0,0139974;0,0087891]. Contro base46V/420P/46S, score0,50000,
  CI95%[0,48047;0,51855].403/512partite dirette per ripetizione.
- Il piccolo guadagno del pilot non è confermato; nessun motivo per promuovere
  board_aux. Pesi mantenuti per confronto, base resta il controllo/incumbent.
  Report `results/board_aux_v1_confirmation/summary.json`, ~645secondi prima
  dell'upload finale. Nessuna modifica ai pesi dopo il pilot.
- Il run curriculum resta un esperimento distinto dal base, motivato dalle
  vittorie quasi assenti nei vecchi rollout e da un budget maggiore; non
  reinterpretare il risultato board come conferma dell'approccio ausiliario.

### Curriculum completato e valutazione avviata

-8.192partite,16round,6.002update,716,6secondi inclusa raccolta. Esito rollout
  1.208V/3.739P/3.245S. La diversa composizione delle due metà rende scorretto
  confrontare solo reward medio globale fra i round come misura di progresso.
- NLL replay2,41023 ->2,42492, L2relativa dal base0,5882%. Export conforme,
  alias `models/curriculum_v1/`, SHA256
  `14eae9b4195aef36f1a3f710101b506b0333451d8cd1a6cd822379db98749900`.
  Riassunto `results/curriculum_v1_training_summary.json`.
- Score stocastici dell'ultimo round:L0 0,69141, L1 0,04688, L2 0,02344,
  base0,42969. Non emerge una crescita evidente nei rollout; attesa greedy.
- W&B training:
  https://forge.coreweave.com/wandb/claudiocamolese-politecnico-di-torino/chess-llm/runs/train-0aca1953f7082157
- Evaluation fissata avviata: `WANDB_RUN_GROUP=curriculum-v1 uv run --locked -m posttrain.evaluate --models board_aux=data2/models/board_aux_v1 curriculum=data2/models/curriculum_v1 --out data2/results/curriculum_v1_validation --seeds 2111 2212 --n-openings 32 --workers 12 --all-pairs --exclude-openings-from ...`.
  Undici report esclusi (lista nel piano);1.536partite su64nuoveaperture,
  log `logs/eval-curriculum-v1.log`. Nessun cambiamento ai pesi dopo training.

### Audit curriculum: partita senza decisioni del candidato

- Il primo script di audit assumeva almeno una decisione per ogni partita e
  si è fermato su un caso senza azioni del candidato. Corretta l'assunzione
  dell'audit, senza cambiare training, dati o modello.
- Round8, game3943, apertura11872: il candidato nero riceve matto con f3f7
  alla9ª semimossa, prima del proprio turno. Zero azioni è corretto; la
  partita resta nel conteggio degli esiti e non genera gradienti di policy.
  Verificato lo stato terminale ricostruendo la storia completa. Le identità
  dei return si controllano sulle sole partite con transizioni del candidato.

### Interruzione del turno e riavvio evaluation curriculum

- Alla richiesta di aggiornamento ho inizialmente letto il manifest `running`
  e il log fermo a555/1.152 partite motore come processo attivo. Controllando
  i processi ho rilevato che l'interruzione del turno aveva terminato il runner.
  Stato del manifest rimasto obsoleto; training completo e pesi intatti.
- Conservati metadati e log del tentativo in
  `results/curriculum_v1_validation/interrupted_attempt/`. Nessun file di partite
  era stato scritto: il runner raccoglie in RAM fino a fine batch;555 è il solo
  progresso mostrato nel log. Il riavvio ricalcola quindi l’intera evaluation.
  Riavvio con identico comando/configurazione e stessi ID W&B (resume): le
  partite ricalcolate non sono un campione indipendente né ulteriori aperture.
  Nessun cambiamento al modello o ai criteri di selezione.

- Audit curriculum completato:377.838decisioni, tutte le storie e azioni
  coerenti con le partite, tutti i target GAE ricalcolati e telescoping verificato
  dove esiste una transizione. Hash policy/critic verificati per16round, vecchie
  log-prob/value controllate su campioni inizio/centro/fine di ogni round.
  Unica partita senza azioni: il matto iniziale già documentato.
  `results/curriculum_v1_validation/curriculum_v1_audit.json`.
- Verificato W&B training `finished`, tutte le6.002loss per step presenti.
  Piano, riassunto, audit e record di interruzione inclusi negli artefatti della
  evaluation riavviata. L'interruzione non ha richiesto nuovo training.

### Esito finale curriculum — nessuna promozione

| Modello | L1 | L2 | L3 | Media L1–L3 | Contro base |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0,15625 | 0,05469 | 0,03125 | 0,08073 | — |
| board_aux | 0,12891 | 0,07422 | 0,03516 | 0,07943 | 0,49219 |
| curriculum | 0,19141 | 0,07422 | 0,01563 | 0,09375 | 0,48828 |

- Report `results/curriculum_v1_validation/summary.json`:1.536partite su64nuove
  aperture,128partite per livello/modello e per coppia. Guadagno curriculum-base
  +0,01302, CI95%[-0,015625;0,040365], non distinto da zero. L1/L2 salgono
  nel punto stimato ma L3 scende; riportare sempre la media completa.
- Contro base:9V/107P/12S, CI95%[0,44922;0,52344],106ripetizioni su128.
  Contro board_aux:5V/108P/15S, score0,46094, CI[0,42969;0,49219]. Il
  confronto con altri modelli non sostiene un miglioramento generale.
- Legalità contro motore top1/entro top3:base85,470%/96,975%; curriculum
 86,482%/97,097%. Migliora nominalmente la legalità ma non basta per forza.
- Decisione: non promosso. Il criterio di conferma non scatta perché lo score
  contro base è inferiore a0,5. Nessun ulteriore training, interpolazione o
  ricerca di seed favorevoli dopo questo esito. Base resta incumbent.
- Il budget maggiore ha prodotto più vittorie e più dati di training, senza
  evidenza affidabile di miglioramento nei test greedy. Non prova che PPO o
  un curriculum diverso siano inefficaci in assoluto; non continuare però a
  scalare questa configurazione assumendo un guadagno non osservato.
- Possibile ipotesi per un futuro ciclo, non ancora implementata: ridurre il
  divario tra policy campionata con maschera legale e inferenza raw top3, oppure
  usare preferenze tra mosse già plausibili per il base anziché distanti dai suoi
  punteggi. Richiedere nuovo piano e nuovi campioni, non riutilizzare questa
  validation per dichiarare un miglioramento.

### Verifiche finali di questo ciclo

- Verificati via API i tre run evaluation curriculum `finished`, medie e score
  contro base identici ai report locali. Ripartenza segnalata nei run; nessun
  doppio conteggio delle partite interrotte. Decisione non-promozione registrata
  anche nel training. Indice `data2/models/curriculum_v1_manifest.json`.
- Tutti i24test passano; export dei candidati conformi ai controlli ufficiali;
  base originale preservato; `git diff --check` pulito e codice ufficiale intatto.
- Tutti i training/evaluation/diagnostiche sono su W&B, con log e manifest
  locali sotto data2. Diario e report finali archiviati nel riepilogo del ciclo.
  Nessuna submission o scrittura del write-up personale. La ricerca non ha
  ancora raggiunto un miglioramento affidabile del modello sui due obiettivi.

## 2026-11-17 — PPO con tentativi raw top3, implementazione autorizzata

- Richiesta «prossimo step, implementa»: riduciamo il divario tra il sampling
  condizionato sulla legalità e l'inferenza raw top3. È un'ipotesi da verificare,
  non la promessa di un miglioramento o la spiegazione provata degli esiti passati.
- Nuovo `--sampling top3`: distribuzione Plackett–Luce sui1971token raw,
  senza ripetizioni. Si interrompe al primo token accettato da parse_uci o dopo
  tre tentativi; in quel caso il fallback è una mossa legale uniforme. È una
  controparte stocastica della procedura ufficiale, non la stessa policy greedy.
- L'azione PPO è il prefisso dei tentativi effettivamente esaminati, non il solo
  token giocato né una terna completata dopo che un token era già accettato.
  Old/new log-prob sommano le probabilità condizionali di quel prefisso. Il token
  del fallback casuale è registrato come mossa ambientale ma non imitato nel PG.
- `--invalid-cost` e `--fallback-cost` aggiungono costi espliciti ai reward delle
  decisioni, oltre a outcome e potenziale. Modificano l'obiettivo, non sono
  shaping a potenziale; vengono registrati separatamente e inclusi in GAE/MC.
- Dettaglio scoperto dal codice ufficiale: parse_uci normalizza anche arrocco
  e1h1/e1a1/e8h8/e8a8. Aggiunto `--inference-legality` per ammettere quei token
  anche nel controllo mascherato; attivo automaticamente per raw top3. Il
  default canonico degli esperimenti precedenti è preservato. Storia e action
  ambientale restano normalizzate in UCI; token proposto salvato separatamente.
- Entropia delle azioni raw: stimatore importance-sampling `-ratio*logp`, con
  gradiente corretto anche della probabilità di campionamento. Verificati valore
  e gradiente contro enumerazione esatta. Per l'ablation il bonus entropia è
  zero in tutti i bracci, così non confondiamo spazi d'azione diversi con bonus
  di magnitudine/varianza differente. Le metriche entropia restano descrittive.
-32test passati: distribuzione normalizzata, probabilità esatte, padding e token
  ripetuti, arresto al primo legale, rapporto iniziale PPO, entropia/gradienti,
  arrocco ufficiale, separazione fallback/policy, costi e telescoping dei return.
- `scripts/run_job.py`: launcher locale detached con log e stato/exit code reali
  sotto data2, per sopravvivere all'interruzione del turno che ha già fermato
  una evaluation. Nessun resume automatico del training. Smoke di processo con
  stampa ed exit0; codice scripts incluso nell'allowlist degli artefatti W&B.

### Piano fissato prima dei training

- Tre bracci da base, stessi nuovi1.024opening train/seed20261124,2.048partite
  ciascuno in8round da256, stesso curriculum degli ultimi esperimenti.
  Tutti:GAE0,95, potenziale0,25, LR1e-5, KL1, legalità0,2, replay0,1,
  due epoche massime/stop KL0,02, bonus entropia0, legalità conforme all'inferenza.
- A: masked, nessun costo. B: raw top3, nessun costo. C: raw top3, costo0,01
  per tentativo illegale e0,05 ulteriore per fallback. A/B isola il meccanismo
  di campionamento, B/C i costi. Nuovi output; nessun peso precedente sovrascritto.
- Escludere tutte le aperture di raccolta SFT/PPO precedenti e lo smoke nuovo.
  Evaluation base+A+B+C:64 nuove aperture validation seed2919/3020, colori
  appaiati, tutte le coppie;2.304partite. Escludere tutte le coorti precedenti.
- Screening: eligibile qualunque braccio con media L1–L3>base e score>0,5
  contro base. Se più di uno, scegliere massima media motore, poi score contro
  base, poi nome (deterministico), senza cambiare pesi. Conferma su256 ulteriori
  aperture, seed3121/3222, prima di promuovere. Nessun test split o submission.

### Smoke e primi due training avviati

- Smoke detached `jobs/aligned_top3_smoke_v1/job.json` concluso con exit0:
 8partite/2update, fallback presenti, export conforme. Verificate tutte le
  storie e le azioni ambientali, arresto dei tentativi, costi per evento e
  ricalcolo di tutti i target GAE. Nessuna evidenza di forza dallo smoke.
- Avviati `aligned_masked_v1` sucuda0 e `aligned_top3_v1` sucuda1,8worker
  ciascuno. Il terzo braccio `aligned_cost_v1` userà la prima GPU libera.
  Comandi/exitcode/stato/log in `data2/jobs/<nome>/job.json`.
- Comando base: `WANDB_RUN_GROUP=aligned-top3-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/<nome> --log data2/logs/<nome>.log -- python -m posttrain.ppo --out data2/checkpoints/<nome> --games 2048 --round-games 256 --workers 8 --device cuda:<gpu> --seed 20261124 --advantage-estimator gae --shaping-weight .25 --opponent-schedule curriculum --sampling {legal,top3} --inference-legality --entropy-weight 0 --exclude-openings-from ...`.
  Lista esclusioni fissata nel pianoJSON, identica per i tre bracci: non
  aggiungere i nuovi giochi del controllo quando si avvia il terzo braccio.

### Due bracci completati e terzo avviato

- Mascherato:2.048partite/8round,1.512update, NLL replay2,42061;
  raw senza costi:2.048partite/8round,620update, NLL2,41880. Base NLL2,41023.
  I diversi aggiornamenti derivano dal medesimo stop KL predefinito sui diversi
  spazi d'azione, non da una scelta successiva dei budget o dei checkpoint.
- Avviato `aligned_cost_v1` detached sucuda0 con stessi dati/seed/esclusioni;
  unico cambiamento rispetto al raw è costo0,01/illegale+0,05/fallback.
- Audit primo round raw vs raw-con-costi:256partite, storie e azioni, tentativi,
  vecchie log-prob/value, fallback e maschere identici prima del primo update.
  Cambiano solo costi e target; risultato in `results/aligned_top3_v1_initial_audit.json`.
  Nessun tuning effettuato sulla base di questi diagnostici.

### Tre training completati, confronto avviato

- Anche raw-con-costi completo con exit0:416update, NLL replay2,41781,
  delta relativo L2 dei parametri0,001836. Tutti i bracci:8round/2.048partite.
- Avviata evaluation da `jobs/aligned_top3_v1_evaluation/job.json` con seed
  2919/3020,32aperture ciascuno,12worker, livelli1/2/3 e tutte le coppie.
  Output `results/aligned_top3_v1_validation`;2.304partite complessive.
  Le12coorti precedenti sono escluse; lista congelata nel pianoJSON.
- Comando: `WANDB_RUN_GROUP=aligned-top3-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/aligned_top3_v1_evaluation --log data2/logs/eval-aligned-top3-v1.log -- python -m posttrain.evaluate --models masked=data2/checkpoints/aligned_masked_v1/final top3=data2/checkpoints/aligned_top3_v1/final cost=data2/checkpoints/aligned_cost_v1/final --out data2/results/aligned_top3_v1_validation --seeds 2919 3020 --n-openings 32 --workers 12 --all-pairs --exclude-openings-from ...`.
- I return di training includono i costi solo nel braccioC; gli outcome delle
  partite e l'evaluation ufficiale mantengono sempre vittoria/patta/sconfitta.

### Audit completato prima dei risultati di forza

- Tutti i32test passano; `git diff --check` pulito, nessuna modifica ai moduli
  ufficiali. Export di tutti i tre bracci conforme ai checks ufficiali.
- Audit completo dei dati salvati:6.144partite,292.333decisioni; storie e mosse
  eseguite, prefissi senza ripetizioni, arresto al primo accettato, costi per
  evento, ricalcolo di tutti i return GAE e telescoping dei reward corretti.
  Verificate maschere prima/ultima decisione di ogni episodio non vuoto,
  log-prob/value prima/centrale/ultima per round, hash actor/critic. Identiche
  1.024aperture nei tre bracci. Report `results/aligned_top3_v1_audit.json`.
- Raw:9.046fallback su99.631decisioni; raw-con-costi:9.046su99.416decisioni.
  Costi totali nel braccioC -1.010,99. Questi dati aggregano traiettorie che
  divergono dopo il primo aggiornamento: non indicano da soli miglioramento
  della legalità. L'evaluation deterministica resta il confronto rilevante.
- W&B API: tutti i tre training `finished`, verificati1.512/620/416update
  remoti identici ai manifest. Audit `results/aligned_top3_v1_remote_training_audit.json`.
  Alias dei modelli e indice `data2/models/aligned_top3_v1_manifest.json` creati;
  base originale preservato. Nessun modello promosso prima dell'evaluation.

### Risultati misurati e decisione finale del ciclo raw top3

- Evaluation completata con exit0:64 nuove aperture validation, entrambi i
  colori,1.536partite motore+768partite tra modelli, codice ufficiale invariato.
  Verificata disgiunzione dalle12coorti precedenti e dallo split train/test.
  Report completo `data2/results/aligned_top3_v1_validation/summary.json`.

| Modello | L1 | L2 | L3 | Media P | Score contro base (128partite) |
|---|---:|---:|---:|---:|---:|
| base |0,17578|0,07031|0,04688|0,09766|—|
| masked |0,15625|0,05469|0,03906|0,08333|0,43359|
| raw top3 |0,20313|0,07031|0,03516|0,10286|0,48438|
| raw top3+costi |0,16016|0,03906|0,03516|0,07813|0,47266|

- Raw vsbase: guadagno P+0,00521, IC95% bootstrap per apertura
  [-0,01563;+0,02604]; score diretto IC[0,45313;0,51172]. Piccolo vantaggio
  campionario contro motore, nessuna evidenza affidabile di miglioramento.
- Masked controbase:4vittorie/103patte/21sconfitte; raw8/108/12;
  raw+costi6/109/13. Sono score diretti, non Elo del torneo.
- Legalità top1 nelle partite motore:base85,81%, masked86,40%, raw85,80%,
  costi86,98%. Fallback:3,03%,2,94%,3,01%,2,62% rispettivamente. Queste
  statistiche riguardano traiettorie diverse; maggiore legalità non ha dato
  maggiore forza nel braccio con costi. Non prova un tradeoff universale.
- Decisione applicata senza tuning: nessun braccio soddisfa entrambi i criteri
  fissati prima dei run; nessuna conferma sulle256aperture aggiuntive. Base
  resta incumbent. Checkpoint mantenuti come artefatti sperimentali, nessuna
  submission. `selection.json` registra motivazione e intervalli.
- Ipotesi ancora aperta: il sampling raw rende espliciti gli errori di
  inferenza, ma resta stocastico rispetto al greedy ufficiale. Questo ciclo
  non dimostra che allineare il sampler sia sufficiente; non scalare questa
  configurazione assumendo il guadagno. I costi cambiano obiettivo e qui non
  aiutano. I diversi numeri di update sotto stopKL restano un limite dell'ablation.
- Indice finale: `data2/models/aligned_top3_v1_manifest.json`; audit completo
  dei dati e audit W&B conservati. Pesi originali base ricontrollati viaSHA256.

### Archiviazione W&B del ciclo

- Verificati via API tutti i4run evaluation `finished`, medie L1–L3 e score
  controbase uguali ai report locali. Decisione non-promozione registrata nei
  training ed evaluation; analisi finale archivia diario, piano, audit e indice
  con snapshot al momento del logging. Tutto il ciclo è completo, senza job
  training/evaluation rimasti in corso.

## 2026-11-17 — Cambio strategia: replica ufficiale e oracle top-k

- L'utente propone una roadmap e indica come scelta operativa partire subito
  dalla baseline ufficiale e dall'oracle. Eseguiamo questi due lavori per primi;
  supervised su larga scala, interpolazioni ed expert iteration restano direzioni
  successive, da motivare con i risultati. Nessun aumento ulteriore di PPO.
- Dal codice: il comando documentato `--rounds4 --games3000` dell'esempio
  usa teacher0 e nessun replay; LR2e-4,2epoche, batch64, sola loss legalità
  a ogni ply di entrambi i colori, comprese le8mosse di libro. Aggrega i dati
  di tutti i round e ricrea AdamW a ogni round. Raccolta termina a200ply,
  con avversariL1/L2 e colore casuali. Non sostituire questi dettagli con i
  nostri precedenti default conservativi. Il successivo modello RL del docente
  con Pcirca0,197 è distinto dalla baseline documentata: non sappiamo replicarlo
  esattamente dai soli messaggi, né confrontarne i valori su aperture identiche.
- `posttrain/official_baseline.py` chiama direttamente collect/train originali;
  osserva le loss locali dopo opt.step tramite tracing, senza cambiare matematica
  o consumare RNG. W&B live e log locale perstep; dataset/round/export preservati.
  Deviazioni esplicite: solo libro train (ordine e duplicati originali preservati),
  seed Python/Torch0 e12worker anziché18. Così validation e test restano riservati.
- Piano prima dei risultati:4x3.000partite, checkpoint finale round3 fissato,
  nessuna selezione posthoc dei round. Evaluation base/finale su128 nuove
  aperture validation, seed3435/3536,64ciascuno,1.792partite totali. Escluse
  tutte le13coorti precedenti. Se P>base e diretto>0,5, conferma su256ulteriori
  aperture seed3637/3738 con pesi congelati. Non promuovere sul solo screening.
- `posttrain/oracle.py`:1.024storie train uniche da partite del base R1,
  campionate per lunghezza; analizza top1/3/10/20 raw e prime20mosse legali
  canoniche uniche, distinguendo i due ranking e normalizzando gli arrocchi.
  Teacher MultiPV3 con20knodi suggerisce altre mosse; ogni candidato viene
  valutato separatamente con5knodi.128storie scelte PRIMA delle analisi sono
  ricontrollate con20knodi/root e80kteacher. Tutte le storie sono complete.
- L'oracle è il massimo tra mosse valutate a budget finito, non un ottimo
  scacchistico provato. Conservare ranking/score/coverage e regret per fase;
  mate limitati a10.000cp. Non usare queste label per training in questo ciclo.
  Nessuna generalizzazione dal campione stratificato all'intera distribuzione.

### Test, smoke e avvio dei due run

-36test passati. Test bitwise: stessa sequenza di batch/aggiornamenti e stessi
  tensori finali fra train originale e train osservato, anche se il callback
  consuma random. RNG Python isolato dal logging, mantenuto tra i round senza
  riseminare ogni epoca. Codice ufficiale ed esempi conservati, diff pulito.
- Smoke `official_legality_smoke_v1`:4partite,2update, export valido, W&B
  live concluso. Smoke `oracle_topk_smoke_v1`:4storie,1verifica a budget maggiore,
  scelta del base ricostruita correttamente. Sono controlli, non prove di forza.
- Avviati job detached `data2/jobs/official_legality_v1` e
  `data2/jobs/oracle_topk_v1`, rispettivamente12worker+cuda0 e8worker CPU.
  Log `data2/logs/official_legality_v1.log` e `data2/logs/oracle_topk_v1.log`;
  stato/exitcode reali nei rispettivi `job.json`. Gruppo W&B `replica-oracle-v1`.
- Comandi: `WANDB_RUN_GROUP=replica-oracle-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/official_legality_v1 --log data2/logs/official_legality_v1.log -- python -m posttrain.official_baseline --out data2/checkpoints/official_legality_v1`;
  stesso launcher per `python -m posttrain.oracle --out data2/results/oracle_topk_v1`.
  I default completi sono congelati nel pianoJSON; checkpoint finale round3.

### Oracle completato: evidenza e limiti

-1.024storie uniche,238aperture train,127,3secondi. Audit di tutti i prefissi,
  legalità dei candidati, score/metriche ricalcolati e128indici di verifica:
  `data2/results/oracle_topk_v1/audit_and_intervals.json`. Job exit0, W&B concluso.
- Mosse effettivamente giocate entro50cp dalla migliore VALUTATA:53,42%,
  IC95% bootstrap per apertura[49,77%;57,10%]. Migliore fra top3raw67,29%,
  top10raw85,64%, top20raw92,19%[89,82%;94,34%]. Top20legali98,44%.
  Il primo è il comportamento reale; gli altri consentono al teacher di scegliere
  tra i candidati. Nessuna modifica consentita alla selezione greedy in consegna.
- Verifica sulle stesse128posizioni a budget maggiore: top20raw entro50cp
  da89,84% a91,41%;6classificazioni cambiano. Top20legali97,66% a entrambi
  i budget. Non confondere questi128casi con tutto il campione da1.024.
- Campione stratificato:256apertura/233mediogioco/535finale secondo soglia
  esplicita sul materiale non pedonale. Mosse giocate con regret>=150cp:
  9,38%/35,62%/36,64% rispettivamente. Top20raw entro50cp:
  99,61%/88,41%/90,28%. Sono distribuzioni diverse, non tassi universali.
- Considerazione: il ranking offre margine misurabile in queste storie e
  giustifica investigare miglioramento selettivo su più dati. Non prova che
  rappresentazione e copertura siano già sufficienti. Il riferimento è il best
  di un insieme finito comprendente i candidati stessi: copertura ottimistica
  rispetto a un vero ottimo scacchistico; score a ricerca finita e mate clipped.

### Baseline completa e valutazione avviata

- Training completo exit0:4x3.000partite,94+188+282+376=940update,
 593,5secondi complessivi. LR2e-4 e sola legalità come documentato, nessun
  teacher/replay/KL aggiunto. Dati aggregati:3k/6k/9k/12k per round.
- Export finale conforme, identico tensore per tensore al round3 fissato.
  SHA256 finale `e14f0862a083e254c79acc5bc36a3a3d2e314b116c67df61ae6d58077fb365db`.
  Hash file del round3 diverso per header/metadata di serializzazione, non per
  parametri. Delta relativo L2dalbase7,049%: molto maggiore dei vecchi pilot;
  non equivale a un miglioramento. Alias `data2/models/official_legality_v1`.
- Avviata evaluation come nel piano:128nuoveaperture seed3435/3536,
  256partite/livello/modello e256dirette, totale1.792. Esclusi13report.
  Job `data2/jobs/official_legality_v1_evaluation/job.json`, log
  `data2/logs/eval-official-legality-v1.log`; output
  `data2/results/official_legality_v1_validation`. Nessun peso ritoccato.
- Comando: `WANDB_RUN_GROUP=replica-oracle-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/official_legality_v1_evaluation --log data2/logs/eval-official-legality-v1.log -- python -m posttrain.evaluate --models official_legality=data2/models/official_legality_v1 --out data2/results/official_legality_v1_validation --seeds 3435 3536 --n-openings 64 --workers 12 --exclude-openings-from ...`.

### Audit della baseline e del logging

- Audit training passato:12.000storie,9.573aperture train uniche,
 653.784ply generati.940loss locali finite, coincidenti con legalità;
  teacher/replay zero. Aggiornamenti/epoche, hash dei round e catena delle
  policy di raccolta corretti. Verificate tutte le maschere/target nei64giochi
  campionati deterministicamente perround; export ufficiali conformi.
  Report `data2/results/official_legality_v1_validation/training_audit.json`.
- L'audit API del piccolo smoke contava una riga di sola collection con loss
  null come update. Corretto il conteggio dell'audit filtrando i valori null,
  senza cambiare dati o training. Le due loss dello smoke sono presenti.

### Risultati finali della replica documentata

- Evaluation completa con exit0:128nuoveaperture validation, colori scambiati,
  256partite per livello/modello e256dirette. Totale1.792partite; confermata
  disgiunzione dalle13coorti precedenti e dagli split train/test.

| Modello | L1 | L2 | L3 | P | Contro base |
|---|---:|---:|---:|---:|---:|
| base |0,15820|0,08008|0,02734|0,08854|—|
| official legality |0,09375|0,04102|0,02734|0,05404|0,35352|

- Guadagno P=-0,03451, IC95%appaiato[-0,05078;-0,01758]. Dirette:
  0vittorie/181patte/75sconfitte; score35,35%, IC[32,81%;37,89%].
  Zero vittorie anche contro motore,83patte su768partite. Regressione chiara
  in questo confronto, non un piccolo risultato indistinguibile dalla parità.
- Legalità top1 contro motore86,46%->91,99%, entrotop3 97,14%->97,82%;
  fallback2,86%->2,18%. Durata delle traiettorie cambia: maggiore legalità
  aggregata non preserva la qualità delle scelte.180/256dirette per ripetizione.
- Decisione: non promosso, nessuna conferma su256ulterioriaperture perché il
  criterio predefinito non scatta. Nessuna ricerca del round/seed più favorevole
  o correzione posthoc degli iperparametri. Base originale ancora incumbent.
- Questa prova verifica il comando documentato con teacher0/no replay e le
  deviazioni dichiarate. Non riproduce il guadagno riportato nel testo su altre
  aperture e seed/configurazioni non completamente noti, né smentisce quel
  risultato o replica il successivo modello RL. Non estendere le conclusioni
  a tutte le configurazioni possibili dell'esempio.
- Prossima direzione motivata dai dati: ranking conservativo di candidati
  plausibili, su molti più prefissi e con diagnostica di trasferimento. L'oracle
  mostra opportunità locali, non che il modello riuscirà ad apprenderle. Nessun
  training sulle label oracle o nuovo supervised su larga scala in questo ciclo.
- Report `data2/results/official_legality_v1_validation/summary.json`, decisione
  `selection.json`, indice/hash `data2/models/official_legality_v1_manifest.json`.

### Chiusura del ciclo replica/oracle

- Verificati via API training reale e smoke `finished`,940/2loss perstep
  presenti; entrambe le diagnostiche oracle e le due evaluation `finished`.
  Metriche remote uguali ai report locali; non-promozione registrata nei run.
  Gli audit aggiunti dopo il run oracle sono archiviati nel riepilogo finale,
  senza fingere che fossero disponibili prima delle ricerche.
-36test passati, baseSHA256preservato, export ufficiali conformi, nessuna
  modifica a chess_hw/esempi/script ufficiali. Nessun job rimasto attivo.
  Piano, codice, dati e pesi su data2; W&B live con analisi finale distinta.
  Nessuna submission o scrittura del write-up personale.

## 2026-11-17 — Ranking selettivo su un dataset più ampio

- Richiesta «ok continua»: implementare e completare il prossimo esperimento
  proposto. Non ripetiamo PPO né alleniamo dal checkpoint legality regredito.
  Entrambi i bracci partono dal base originale, con gli stessi batch/seed.
-50.000storie complete uniche: traiettorie iniziali R1 (512partite) e primo
  round della replica (3.000partite), tutte effettivamente generate dal base.
  Nessun nuovo rollout necessario per questo ciclo; fasi/lunghezze stratificate.
- `posttrain/selective.py`: top20mosse legali uniche ordinate dal base e fino
  a3alternative teacher, espanse a tutti i token accettati inclusi alias arrocco.
  Teacher4000nodi; MultiPV ristretto all'insieme8000nodi TOTALI, non per mossa.
  Se emerge un errore recuperabile, rianalisi dello stesso insieme32000nodi.
  Budget condivisi e profondità al limite possono differire: vengono registrate.
 256storie scelte prima delle analisi sono verificate a prescindere dal trigger.
- Correzione attiva solo con stesso best ai due budget, vantaggio>=100cp
  entrambi, high best>=-300cp e nessun fallback del base. Le altre posizioni
  conservano esattamente il target condizionale del base; nessuna imitazione
  indiscriminata della best move o correzione di posizioni già buone.
- Target corretto `q proportional p_base*exp(clip(Q-maxQ,-600,0)/100)` sullo
  stesso insieme di candidati. È un tilt conservativo dipendente dalla qualità;
  la supervisione aggiorna il ranking relativo, non richiede di spostare tutta
  la probabilità raw su questo insieme. Le mosse fuori supporto ricevono solo
  KL/legality/replay, non gradienti diretti dalla loss ranking.
- Ablation: controllo usa il target condizionale base su TUTTE le posizioni;
  quality usa il tilt solo dove attivo. Stessi2epoch, LR3e-5, batch32,
  ranking2 + KLbase0,2 + legalità0,1 + replay0,5 (batch replay8), seed20261126.
  Cambia solo il target. Entrambi full-model, float32, checkpoint finale fissato.
- Bucket0 dell'hash apertura tenuto fuori sia dai prefissi allenati sia dal
  replay. Diagnostica su tutte quelle aperture vs probe train1024: regret atteso
  limitato600cp, regret greedy SOLO dove lo score è disponibile, coverage e
  legalità raw. Non è un heldout del pretraining o di ogni esperimento precedente.
- Evaluation pianificata base/controllo/quality,128nuoveaperture validation,
  seed3839/3940,64ciascuno, colori appaiati e all-pairs,3.072partite. Esclusi
  tutti i14report precedenti. Se un braccio supera base inP e diretto>0,5,
  selezione perP/score/nome e conferma congelata su256ulteriori aperture
  seed4097/4198. Nessuna submission, test split riservato.

### Correzione tecnica MultiPV prima dei training reali

- Primo smoke di64posizioni fermato correttamente: `analyse` restituisce
  slot MultiPV aggiornati a metà iterazione, che possono duplicare una mossa
  e omettere un altro candidato. Nessuna label incompleta accettata; run W&B
  marcato fallito, nessun training effettuato. Artefatti `selective_smoke_v1`.
- Corretto `assess_candidates`: legge lo stream, conserva le info per profondità
  e mossa, scarta bound-only score e usa SOLO l'ultima profondità completa per
  tutto l'insieme. Se nessuna iterazione completa, ripete l'intera ricerca a
  budget raddoppiato fino a16x; tentativi e profondità salvati. Nessuno score
  mancante inventato. Piano aggiornato prima del labeling reale.
-41test passati, incluso caso con ultimo livello incompleto e livello precedente
  completo; test per gradiente condizionale, target base stazionario, tilt e
  conservazione degli anchor, stabilità/recuperabilità e split per apertura.
  Nuovo smoke `selective_smoke_v2` con output distinto, nessun vecchio run riusato.

- Smoke labelingv2 completo exit0; tutte le posizioni hanno un'iterazione
  MultiPV completa e target normalizzati. Avviato smoke training ranking su
 2update (`data2/checkpoints/selective_train_smoke_v1`). In parallelo avviata
  raccolta reale50k (`data2/datasets/selective_v1`), job detached
  `data2/jobs/selective_v1/job.json`, log `data2/logs/selective_v1.log`.
  Comando: `WANDB_RUN_GROUP=selective-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/selective_v1 --log data2/logs/selective_v1.log -- python -m posttrain.selective --out data2/datasets/selective_v1`.

- Smoke trainingv1 fermato nella diagnostica PRIMA di qualsiasi update: score
  Stockfish interi assegnati a un tensore float senza cast esplicito. Corretto
  il dtype in `ranking_metrics`, aggiunto test che verifica anche che una scelta
  greedy non valutata non riceva regret inventato.42test passati. Nuovo smoke
  trainingv2; nessun training reale avviato prima del suo esito.
- La correzione riguarda solo la diagnostica del trainer, non il labeling già
  in corso. Sorgente precedente preservata e hash verificato rispetto al manifest
  di raccolta in `data2/datasets/selective_v1/source_snapshot/`; W&B conserva
  lo snapshot di avvio. Nessun cambiamento ai target o budget del run reale.
- Provenienza dei due sorgenti controllata tramite manifest eSHA256 del base;
  audit `data2/datasets/selective_v1/source_policy_audit.json`. Il primo round
  ufficiale usa effettivamente la policy base originale, non legality finetunato.

- Smoke trainingv2 concluso exit0:2update finiti, diagnostiche train/holdout e
  replay registrate, export float32 conforme. Artefatti
  `data2/checkpoints/selective_train_smoke_v2`; W&B live. Nessuna evidenza di
  forza da questo controllo. Nessun nuovo cambiamento agli iperparametri.

### Dataset50k completo e training appaiati avviati

- Raccolta completata exit0;50.000prefissi unici.44.041train su2.715aperture
  e5.959diagnostiche su349aperture disgiunte.3.705correzioni stabili, di cui
 508diagnostiche e3.197train.7.270ricerche raffinate,1.706fallback base
  mantenuti come anchor. Non presentare50k come50kcorrezioni attive.
- Replay ridotto da3.000a2.633partite escludendo l'intero bucket diagnostico,
  non soltanto le storie campionate.42test passati, smoke trainingv2 riuscito.
- Audit completo passato: normalizzazione/probabilità positive float32,
  ricostruzione matematica di ogni tilt, criteri di correzione, anchor invariati,
  target legali, split e hash.256storie ricostruite con scacchiera e token score.
  Script `posttrain/audit_selective.py`, report `data2/datasets/selective_v1/audit.json`.
- Nessuna ricerca reale ha richiesto retry di budget; tutte usano una profondità
  completa.16correzioni hanno high depth non maggiore di low pur con budget4x:
  limite registrato, nessuna rimozione posthoc. Mate/ripetizioni possono portare
  a profondità nominali molto alte; non interpretarle come complessità uniforme.
- Training avviati da base: `ranking_control_v1` sucuda0 (targetbase),
  `ranking_quality_v1` sucuda1 (targetquality).2epoche, stessa sequenza/budget;
  output `data2/checkpoints/<nome>`, job `data2/jobs/<nome>/job.json`,
  log `data2/logs/<nome>.log`, tutto liveW&B gruppo `selective-v1`.
- Comando comune: `WANDB_RUN_GROUP=selective-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/<nome> --log data2/logs/<nome>.log -- python -m posttrain.train --objective ranking --ranking-mode {base,quality} --data data2/datasets/selective_v1/positions.jsonl --ranking-validation data2/datasets/selective_v1/validation.jsonl --replay data2/datasets/selective_v1/replay_train.jsonl --out data2/checkpoints/<nome> --epochs 2 --lr 3e-5 --bs 32 --replay-bs 8 --teacher-weight 2 --kl-weight .2 --legal-weight .1 --replay-weight .5 --seed 20261126 --device cuda:<gpu>`.

### Due training completi: trasferimento misurato debole

-2.754update ciascuno,2epoche come pianificato. Controllo70,1s, quality68,1s
  (training e diagnostiche, esclusi setup/upload). NLL replay2,41023->2,44533
  controllo /2,44671quality; deltaL2relativo1,812%/1,674%. Export validi e
  identici tensore per tensore all'epoch2 fissata. Alias in `data2/models/`.
- Regret ATTESO limitato600cp sui5.959diagnostici: base148,505,
  controllo148,646, quality148,368. Sul probe train1024:base137,814,
  controllo138,462, quality131,588. Non confrontare valori assoluti di campioni
  train e diagnostici diversi; confrontare i delta entro ciascun campione.
- Sulle sole correzioni: train339,58->266,07quality (77casi nel probe),
  diagnostica383,10->378,53 (508casi). Evidenza di trasferimento debole rispetto
  all'apprendimento nei prefissi allenati; non è ancora un risultato di gioco.
- Regret greedy diagnostico, SOLO dove valutato:128,88->127,36quality;
  coverage96,48%->96,64%. Legalità entro3 96,48%->96,64%. Nessuno score
  inventato per le altre scelte. Metriche complete e caveat in
  `data2/results/selective_v1_training_summary.json` e sui runW&B.
- Nessuna epoca aggiunta o scelta posthoc. Avviata l'evaluation finale prevista
  anche per il controllo, perché i proxy non sostituiscono le partite ufficiali.
  Base/controllo/quality,128nuoveaperture, seed3839/3940,256partite per
  livello/modello o coppia:3.072totali,14coorti precedenti escluse.
- Job `data2/jobs/selective_v1_evaluation/job.json`, log
  `data2/logs/eval-selective-v1.log`, report
  `data2/results/selective_v1_validation/summary.json`. Stesso launcher con
  `python -m posttrain.evaluate --models control=data2/models/ranking_control_v1 quality=data2/models/ranking_quality_v1 --out data2/results/selective_v1_validation --seeds 3839 3940 --n-openings 64 --workers 12 --all-pairs --exclude-openings-from ...`.

- Prima degli esiti dello screening, resa esplicita la promozione in eventuale
  conferma: limite inferiore IC95% del guadagno appaiato motore>0 e limite
  inferiore IC95% dello score diretto>0,5. Altrimenti nessun miglioramento
  confermato. Questo non modifica la scelta del candidato o i pesi, e non
  converte un punto stimato positivo del pilot in una prova di forza.
- Verificati via API entrambi i training reali `finished`, tutte le2.754loss
  perstep per braccio presenti. Smoke trainingv2 `finished` con2loss;
  raccolta reale/smokev2 `finished`, primo smoke fallito dichiarato `failed`.
  Audit `data2/results/selective_v1_validation/remote_training_collection_audit.json`.
  Indice modelli `data2/models/selective_v1_manifest.json` creato.

### Screening finale e conferma prevista dal piano

-3.072partite complete,128nuoveaperture,256partite per livello/modello o
  coppia; disgiunzione dalle14coorti e dal train/test verificata.

| Modello | L1 | L2 | L3 | P | Contro base |
|---|---:|---:|---:|---:|---:|
| base |0,15039|0,05078|0,03711|0,07943|—|
| control |0,11328|0,08008|0,03320|0,07552|0,49609|
| quality |0,13672|0,07227|0,05078|0,08659|0,50391|

- Quality-base:deltaP+0,00716 IC95%[-0,01107;+0,02474]; dirette27V/204P/25S,
  IC[0,47656;0,53320]. Controllo-base:deltaP-0,00391 IC[-0,02083;0,01367],
  dirette24V/206P/26S. Nessuno screening dimostra un miglioramento robusto.
- Scatta la regola fissata: quality è l'unico finale conP>base e diretto>0,5.
  Fissato `data2/models/ranking_quality_v1`, SHA256
  `696f190ecd8ee2746b6526d32b877f76dd3dac0e36fee6e15c126693250000c9`.
  Nessun nuovo training o modifica del target/coefficienti. Non promosso dal pilot.
- Conferma avviata su256ulteriori aperture, seed4097/4198,128ciascuno.
  Base+quality:3.072partite motore+512dirette=3.584. Esclusi15report, incluso
  questo screening. Pesi congelati documentati in `frozen_selection.json`.
- Job `data2/jobs/selective_v1_confirmation/job.json`, log
  `data2/logs/eval-selective-v1-confirmation.log`, output
  `data2/results/selective_v1_confirmation`. Promozione solo con entrambi i
  limiti inferiori IC favorevoli, come fissato prima degli esiti.
- Comando: `WANDB_RUN_GROUP=selective-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/selective_v1_confirmation --log data2/logs/eval-selective-v1-confirmation.log -- python -m posttrain.evaluate --models quality=data2/models/ranking_quality_v1 --out data2/results/selective_v1_confirmation --seeds 4097 4198 --n-openings 128 --workers 12 --exclude-openings-from ...`.

### Diagnostica posthoc su tutte le correzioni, pesi congelati

- In parallelo alla conferma, valutate tutte le3.197correzioni train e508
  diagnostiche, non soltanto le77correzioni nel probe. Nessun optimizer o
  reselezione del candidato; checksum dei tre modelli verificati prima/dopo.
- Regret atteso limitato600cp sul train corretto:base349,17,
  controllo349,33, quality264,14. Diagnostica corretta:base383,10,
  controllo382,43, quality378,53. Il divario train/diagnostica si conferma
  sull'intero insieme di correzioni. Non confrontare assoluti di insiemi diversi.
- Report `data2/results/selective_v1_transfer_analysis/summary.json`, W&B
  analisi `analy-43b73fdded305bdc`, esplicitamente posthoc e senza tuning;
  copia inclusa nella directory conferma per l'archiviazione finale.

### Conferma indipendente: piccolo vantaggio non distinto dalla parità

-3.584partite complete su256ulteriori aperture, seed4097/4198;512partite
  per livello/modello e512dirette. Verificata disgiunzione dai15report precedenti
  e dal train/test. SHA256 del candidato ancora uguale alla selezione congelata.

| Modello | L1 | L2 | L3 | P | Contro base |
|---|---:|---:|---:|---:|---:|
| base |0,17285|0,07422|0,03125|0,09277|—|
| quality |0,18555|0,06836|0,03906|0,09766|0,50293|

- DeltaP+0,00488 IC95%[-0,00815;+0,01790]. Dirette46V/423P/43S,
  score0,50293 IC[0,48535;0,52148],405ripetizioni su512partite. Nessun
  Elo torneo inferito. L1/L3 crescono nominalmente, L2 scende; usare tutta P.
- Il piccolo segnale puntuale del pilot ricompare, ma entrambi gli intervalli
  includono la parità. Decisione secondo il piano: NON confermato/promosso,
  base resta incumbent. Non descrivere l'esito come una regressione provata
  né come un miglioramento robusto. Pesi sperimentali conservati, test intatto.
- Il controllo non è stato ri-selezionato dopo la conferma; nessun'altra epoca,
  interpolazione o seed cercato. I dati50k contengono solo3.197correzioni
  train attive: maggiore numero di prefissi non equivale allo stesso numero
  di nuove lezioni tattiche. Questo ciclo non prova l'inefficacia universale
  del ranking guidato da teacher, ma non giustifica trattarlo come risolto.
- Report completo `data2/results/selective_v1_confirmation/summary.json`,
  decisione `decision.json`, indice modello/hash/link
  `data2/models/selective_v1_manifest.json`. Base originale preservato.

### Chiusura e archiviazione del ciclo selective

- Tutti i job reali completati con exit0. Verificati via API i5run evaluation
  `finished`, medie e score diretti identici ai JSON locali. Decisioni aggiornate
  anche nei training.6.656partite fra screening e conferma, nessuna duplicata
  fra coorti. L'analisi finale archivia piano, diario, audit, decisione e hash.
-42test passati, diff whitespace pulito e moduli/esempi/script ufficiali intatti;
  baseSHA256preservato, nessun job training/evaluation rimasto in corso.
  Il primo smoke collection è dichiarato fallito; il primo smoke trainer fallì
  prima dell'optimizer/W&B e ha un'annotazione fattuale separata, senza loss
  o timestamp storici inventati. Tutti i run effettivi sono tracciati su W&B.
- Nessuna submission, nessun write-up personale scritto. Restano disponibili
  dati50k, codice, modelli e diagnostiche per il prossimo esperimento.

## 2026-11-17 — Continuazione supervisionata su partite complete

- Nuovo contesto utente: altri studenti riportano piccoli vantaggi contro motore
  e base, senza conteggi/CI e su semi diversi. Non sono confronti appaiati con
  noi. L0 resta escluso da P; rating del bot Lichess e vittorie per tempo non
  misurano forza nel nostro torneo. Nessuna conclusione di tradeoff universale.
- Dopo il trasferimento debole del ranking selettivo, autorizzato proseguimento:
  due training su25.000partite Lichess diversificate, circa milioni di target,
  dal base. Ipotesi: sequenze complete e copertura maggiore aiutano rispetto
  ai soli prefissi corretti. Il file locale ha SOLO text, nessun rating: non
  chiamare questi dati high-Elo o nuovi rispetto al pretraining del base.
- Piano congelato prima dei risultati: `data2/results/fullgame_quality_v1_plan.json`.
  Fonte primo shard verificato SHA originale; scansione da riga10.000, train
  hash aperture,256giochi diagnostici validation, test escluso, dedup storie.
  Max255mosse con BOS e troncamento solo a destra. Non elimina trasposizioni.
- `posttrain/fullgame.py`: ogni target valutato da Stockfish1.000nodi libero,
  più1.000nodi forzando la mossa giocata quando diversa dalla prima proposta.
  Regret=max(best-played,0), score dalla prospettiva del turno, mate clipped10k.
  Peso quality=0,25+0,75*exp(-regret/100); uniform=1. Le valutazioni a budget
  basso sono rumorose, non ottimi certificati; salvati entrambi gli score.
- Loss: CE normalizzata per somma pesi sui token validi + KL(base||candidato)
  completa su tutti i token validi, coefficiente1. Nessuna testa ausiliaria.
  Bracci con dati/ordine/seed20261127 identici,1epoca,batch8,LR1e-5,
  AdamW senza decay,clip1,float32. Finale fissato, nessuna selezione epoca.
- Screening previsto base/uniform/quality:128nuoveaperture seed4243/4344,
  colori appaiati,tutte le coppie,3.072partite.16report precedenti esclusi.
  Candidato eligibile se P>base e diretto>0,5, priorità P poi diretto poi nome.
  Eventuale conferma256ulteriori aperture seed4445/4546, promozione solo con
  limite inferiore IC95%deltaP>0 e limite inferiore diretto>0,5. Nessun test
  split o submission. Tutti i run tracciati W&B, gruppo fullgame-quality-v1.
- Test per equivalenza CE uniforme, esclusione padding/gradienti, peso minimo
  e allineamento: passati. Prima dei run reali eseguiamo smoke end-to-end.

- Smoke collectionv1 ha prodotto correttamente10partite/593target ma è rimasto
  bloccato alla chiusura dei worker: atexit non chiudeva i thread del motore
  prima del join. Terminati soltanto i due motori ormai inattivi, il job ha
  scritto tutti i file con exit0. Durata129s include l'attesa, non è benchmark.
  Sostituito atexit con multiprocessing.util.Finalize; nuovo smokev2 verifica
  la chiusura autonoma. Non sono cambiati score, budget o loss.

- Il finalizer da solo non ha risolto lo shutdown nello smokev2, anch'esso
  sbloccato terminando i soli motori inattivi dopo aver ottenuto tutti i dati.
  Soluzione verificata nello smokev3: chunk di32giochi per worker con quit/close
  espliciti prima di restituire i risultati. Chiusura autonoma riuscita, stessi
  hash dati dei precedenti smoke,593target in7,58s escluso upload finale.
- Smoke training quality riuscito:1update (8giochi/batch8/1epoca, non2),
  export conforme e W&B concluso; ricostruite tutte le storie e identità dei
  regret degli smoke.45test passati. Nessuna inferenza di forza dagli smoke.

- Avviato ciclo detached fullgame-quality-v1: preparazione, audit, due training e valutazione secondo il piano congelato. Job `data2/jobs/fullgame_quality_v1/job.json`; log delle fasi `data2/logs/fullgame-*.log`.

- Comando del ciclo reale:
  `WANDB_RUN_GROUP=fullgame-quality-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/fullgame_quality_v1 --log data2/logs/fullgame-cycle-v1.log -- python -m posttrain.fullgame_cycle`.
  Verificati processo effettivo e12motori attivi, selezione completata e prime
  righe etichettate scritte. W&B collection live `colle-e585c7da249de54a`.
  La sequenza proseguirà automaticamente con i soli passi del piano, oppure
  si fermerà al primo errore. Stato attuale: labeling, nessun nuovo modello
  reale ancora allenato/valutato. Base resta incumbent.
- Verificati via API i quattro smoke W&B conclusi; intervento di shutdown dei
  primi due dichiarato nei loro summary remoti. Gli smoke non sono candidati.

- Dataset completato e audit passato: {'train': 25000, 'validation': 256} partite, {'train': 1673231, 'validation': 16937} target. Manifest/audit in `data2/datasets/fullgame_quality_v1/`. Nessun esito di forza ancora misurato.

- Due training completi, export conformi. Avvio screening fissato:128nuoveaperture,3.072partite contro L1–L3 e fra base/uniform/quality. Nessuna selezione su loss o checkpoint intermedi.

- Screening completato: base P=0.078776; uniform P=0.081380; quality P=0.088542. Candidato eligibile secondo il piano: None. Report `data2/results/fullgame_quality_v1_validation/summary.json`.

- Ciclo fullgame-quality-v1 concluso secondo il piano. Nessuna submission o scrittura del write-up personale. Indice `data2/models/fullgame_quality_v1_manifest.json`; decisione e intervalli conservati senza ricerca di altri seed/epoche.

## 2026-11-18 — Chiusura full-game e nuovo esperimento di merging

- Ciclo fullgame concluso exit0 in6.865,7s; labeling6.293,3s.25.000giochi
  train/1.673.231target e256diagnostici/16.937target.3.125update per braccio.
  NLL diagnostica2,34565 ->2,34260uniform/2,34311quality; vecchio replay
 2,41023 ->2,40749/2,40862. Migliora nominalmente la likelihood, non basta
  per forza scacchistica. Nessuna nuova epoca o retuning dopo questi risultati.

| Modello | L1 | L2 | L3 | P | Contro base |
|---|---:|---:|---:|---:|---:|
| base |0,14258|0,06250|0,03125|0,07878|—|
| uniform |0,16016|0,05078|0,03320|0,08138|0,49023|
| quality |0,16211|0,08203|0,02148|0,08854|0,49609|

- Screening3.072partite/128nuoveaperture,256perlivello/coppia. Quality deltaP
 +0,00977 IC95%[-0,00588;+0,02604]; diretto23V/208P/25S,
 IC[0,47266;0,51953]. Uniform delta+0,00260 IC[-0,01304;+0,01823];
 diretto21V/209P/26S IC[0,46484;0,51367]. Nessun braccio eligibile; nessuna
 conferma avviata secondo il piano. Base resta incumbent, test intatto.
- Nuova chat:0,306/0,200/0,134 equivale aP0,21333;3V/136P/21S su160
 corrisponde a0,44375 contro base. L'altro modello20V/128P/12S fa0,525.
 Sono auto-report su un seed, senza confronto appaiato con i nostri dati;
 non provano un tradeoff inevitabile.0,604 senza conteggi non quantifica
 l'incertezza. Non inseguire solo motore o solo base ignorando l'altro obiettivo.
- Nuovo esperimento autorizzato dalla richiesta di implementare i prossimi
 passi: interpolazione convessa di pesi, senza nuovo training. Ipotesi:
 ridurre/mescolare gli aggiornamenti di ranking e fullgame può preservare
 capacità diverse. Nessuna garanzia: forza di gioco non è lineare nei pesi.
- Piano congelato `data2/results/merge_v1_plan.json`, parent identificati daSHA.
 Tre candidati fissati: rank_half=0,5base+0,5ranking_quality;
 full_half=0,5base+0,5fullgame_quality;
 joint=0,5base+0,25ranking_quality+0,25fullgame_quality.
 Non si scandisce una griglia di coefficienti. La scelta dei parent usa
 validation storiche, perciò i nuovi risultati devono usare aperture nuove.
- `posttrain/merge.py`: accumulo float64, export float32 ufficiale, verifica
 tensori salvati e hash parent prima/dopo; nessuna modifica a inferenza.
 Screening128nuoveaperture seed4647/4748, colori appaiati/all-pairs,
4.608partite,17coorti escluse. Nessuna conclusione causale rispetto ai
 parent valutati su altre aperture. Se P>base e diretto>0,5, scegliere maxP,
 poi diretto poi nome; conferma256ulteriori aperture seed4849/4950.
 Promozione solo se limiti inferiori IC95%deltaP>0 e diretto>0,5.
-47test passati, inclusi identità dell'interpolazione, coefficienti/matrici
 invalidi e immutabilità degli input. W&B gruppo merge-v1, modelli e record
 sotto data2. Nessuna submission o scrittura del write-up personale.

- Tre merge creati e verificati, senza training: rank_half=0,5base+0,5ranking; full_half=0,5base+0,5fullgame; joint=0,5base+0,25ranking+0,25fullgame. Avvio screening su128nuoveaperture,4.608partite;17coorti escluse.

- Verifica W&B del fullgame completata: training `finished` con tutte le3.125
  loss perstep per braccio; collection e tre evaluation `finished`, P e score
  diretti remoti uguali ai JSON. Non-promozione registrata anche nei summary
  remoti. Audit `data2/results/fullgame_quality_v1_validation/remote_audit.json`,
  archiviazione di chiusura `analy-e746691be81c1769`.
- Comando merging:
  `WANDB_RUN_GROUP=merge-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/merge_v1 --log data2/logs/merge-cycle-v1.log -- python -m posttrain.merge`.
  Build W&B `analy-6bb4df5f612dd4a4`, export controllati e tensori salvati
  identici al calcolo convesso; evaluation reale avviata. Nessun nuovo training.

- Audit prima degli esiti merging:128aperture distinte e disgiunte dalle17
  coorti precedenti;1.588aperture validation ancora disponibili dopo lo
  screening, sufficienti per eventuale conferma. Hash dei tre parent invariati.
  File `data2/results/merge_v1_validation/pre_result_audit.json`.
  Job detached effettivamente attivo, valutazione ancora in corso: nessun
  risultato finale merging disponibile in questo aggiornamento. La sequenza
  persistente applicherà automaticamente selezione/conferma già fissate.

- Screening merge completo: base P=0.090495; rank_half P=0.083984; full_half P=0.082031; joint P=0.067708. Selezione predefinita: None.

- Ciclo merge concluso: no_candidate_eligible. Parent e base preservati, nessuna submission, test intatto. Report `data2/results/merge_v1_validation/summary.json`, indice `data2/models/merge_v1_manifest.json`.

## 2026-11-18 — Expert iteration pesata per vantaggio: implementazione autorizzata

- Richiesta letta dall'allegato: priorità a nuove traiettorie e20k–40k
  correzioni effettive, ranking rivolto alla top3 ufficiale, controllo tramite
  continuazioni e piccolo esperimento selettivo sulle ripetizioni. Nessun
  altro PPO, vecchia CE Lichess o interpolazione in questo ciclo. SFT su dati
  nuovi con Elo resta una direzione successiva, non avviata qui.
- Merging completo exit0: baseP0,090495; rank_half0,083984 diretto0,490234;
  full_half0,082031 diretto0,498047; joint0,067708 diretto0,482422.
  DeltaP/IC95%: rank_half-0,00651[-0,02344;+0,00977]; full_half-0,00846
  [-0,02409;+0,00716]; joint-0,02279[-0,03841;-0,00781]. Solo joint
  distingue una regressione motore da zero in questo campione; nessuno
  è eligibile. Verificati i4run evaluation W&B conclusi, P e score diretti
  identici ai JSON; decisione remota aggiornata, `merge_v1_validation/remote_audit.json`.
- Piano fissato prima dei nuovi dati: `data2/results/expert_v1_plan.json`.
  Prima iterazione dal base,20.480partite greedy ufficiali:25%ciascuno contro
  base/L1/L2/L3, colori appaiati.10.240aperture train escluse quelle delle
  vecchie traiettorie base R1/round0 replica;22.078disponibili prima di scegliere.
  Sono nuove raccolte e prefissi, non una garanzia di scacchiere/pretraining
  mai visti. Dedup storie complete e campionamento per lunghezza, massimo400k,
  minimo200k. Nessuna creazione di contesti da FEN senza storia.
- Label riusa la ricerca già verificata di `selective.label`: top20legali
  uniche +3suggerimenti, teacher4knodi, MultiPV completo8k/32k TOTALI;
  correzioni solo stesso best e guadagno>=100cp a entrambi i budget,
  highbest>=-300cp, nessun fallback base. Minimo20.000train e512diagnostiche,
  massimo40.000train/5.000diagnostiche. Se le quote non sono raggiunte,
  stop previsto senza abbassare i filtri. Score/depth/budget salvati tutti.
- Nuovo `posttrain/expert_iteration.py`: non basta portare una buona mossa
  al terzo posto se una cattiva legale la precede. Loss: media di softplus
  con margine0,5 fra good/bad e fra good/massimo concorrente raw. Alternative
  valutate entro50cp dal best e alias accettati sono escluse dal concorrente.
  Il concorrente fuori supporto è un vincolo sul ranking, non un giudizio
  Stockfish inventato su quella mossa. Testiamo la scelta ufficiale effettiva.
- Peso advantage=clip(regret/150,1,4). Braccio teacher usa questi pesi;
  hybrid moltiplica per1+clip(media_score_good-media_score_bad,-0,5,+0,5).
  Stesse coppie, stesso seed/ordine/inizializzazione. Il secondo braccio
  cambia l'importanza delle preferenze, senza invertirle sulla base di pochi
  esiti. KL forward completa coefficiente1 e replay CE0,5, nessuna maschera
  nell'inferenza;1epoca,LR3e-5,batch32,replay8,clip1,float32.
- Continuazioni: forzare esattamente good/bad, poi policy base greedy contro
  ciascuno di base/L1/L2/L3. Prefisso integrale, regole ufficiali250ply,
  colori reali della posizione e RNG fallback appaiato per root/ply.
  Otto rami per posizione sono un panel deterministico, NON otto prove
  indipendenti né una probabilità affidabile di vittoria. Esiti/traiettorie
  integrali conservati. La verifica è computazionalmente molto più costosa
  del training; il piano limita prima un pilot4.096train/512diagnostiche.
- Stop prima della scalata se uno dei due bracci non ottiene +2punti
  percentuali nella scelta ufficiale di alternative entro50cp dal best sui
  diagnostici di aperture escluse, oppure replay NLL>2,46023 (base+circa0,05).
  È una soglia operativa, non una prova statistica di forza. Se entrambi passano:
  espandere a20kcorrezioni train/2.048diagnostiche, riusando gli stessi rami
  già calcolati (non nuovi campioni), training da base con optimizer nuovo.
  Nessun rituning del margine, delle soglie o dei pesi dopo il pilot.
- `posttrain/expert_cycle.py` rende persistente la sequenza, con stop esplicito
  alle quote/gate non soddisfatti. Screening sui soli candidati con transfer
  sufficiente:128nuoveaperture seed5051/5152, tutte le coppie,18coorti escluse.
  Se P>base e diretto>0,5, scegliere P/diretto/nome e confermare su256ulteriori
  aperture seed5253/5354. Promozione solo se entrambi i limiti inferiori IC95%
  sono favorevoli. Nessun test split o submission.
- Ripetizioni: processo parallelo a4worker durante i rami del pilot (8worker).
  Massimo512casi: il bad deve causare immediatamente adjudication ufficiale
  per ripetizione dal prefisso completo; alternativa SF stabile, continuazione
  good vince contro base e score medio del panel>0,5. Non si penalizzano patte
  utili o tutte le ripetizioni. Pilot separato solo con>=64train e16diagnostici;
  stesso gate di trasferimento/ritenzione, valutabile indipendentemente dal
  fallimento del pilot generale. Un caso troppo raro viene riportato, non
  inventato. La regola claim_draw può terminare prima della terza ripetizione
  effettivamente giocata: verificata nel test con storia completa di8plies.
- Smoke raccolta riuscito:16partite,64prefissi,13correzioni train, nessun
  diagnostico in questo minuscolo campione; non è una stima dei tassi reali.
  Smoke continuazioni riuscito su2train/1diagnostico scelti dalle vecchie
  correzioni soltanto per verifica tecnica:24rami completi, non nuovo dataset
  sperimentale. W&B live per entrambi, output nuovi sotto data2.
- Primo smoke trainer fermato PRIMA di optimizer/W&B: diagnostica argsort
  con dim posizionale non supportato dal torch locale quando stable=True.
  Corretto dim come keyword e aggiunto test funzionale della scelta ufficiale.
  Zero update eseguiti, nessuna telemetria inventata; annotazione locale
  `data2/checkpoints/expert_train_smoke_v1/failure.json`. Nuovi smoke teacher
  e hybridv2 con output separati; nessun training reale ancora avviato.

- Nuovi smoke trainer teacher/hybridv2 riusciti:1update ciascuno sullo stesso
  piccolo dataset con rami, export ufficiali conformi. Non sono candidati.
  Ricostruiti tutti i24rami: storia/intervento, legalità, limite250ply,
  prospettiva del punteggio e moltiplicatore degli esiti coerenti.
- Smoke del riuso dei rami riuscito:3posizioni riutilizzate,0nuove; JSONL
  identici viaSHA256 ai precedenti, nessuna interpretazione come nuovi campioni.
-54test passati; baseSHA256preservato, moduli/esempi/script ufficiali intatti,
  diff whitespace pulito. Verificati via API i5run smoke conclusi e l'unica
  loss per ciascun trainer. Audit `data2/results/expert_v1_smoke_remote_audit.json`.
  I controlli sono tecnici: non dimostrano trasferimento o forza scacchistica.

- Avvio reale:
  `WANDB_RUN_GROUP=expert-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/expert_v1 --log data2/logs/expert-cycle-v1.log -- python -m posttrain.expert_cycle`.
  Fasi in `data2/logs/expert-*.log`; raccolta `data2/datasets/expert_v1`,
  rami pilot/full e probe in directory separate. Quote/gate insufficienti
  producono una decisione di stop, senza rilanciare con filtri più permissivi.
  Stato/exitcode reali nel job, non dedotti dai soli manifest.

- Avviato expert-v1: nuova raccolta base contro base/L1/L2/L3, massimo400k prefissi e obiettivo20k–40kcorrezioni train. Stop senza rilassare filtri se il budget non raggiunge le quote.

- Verifica avvio reale: job `running`, processo figlio presente, prime128
  partite raccolte e scritte. Fase effettiva `collecting`; W&B live
  `colle-1c8e94784bb4353e`. Nessun training reale o risultato di forza ancora
  disponibile. Il probe sulle ripetizioni è programmato dopo il labeling,
  in parallelo ai rami del pilot; non è ancora in esecuzione.

- Nuove correzioni: train=33949, diagnostiche=4709. Avvio continuazioni pilot4096train/512diagnostiche,otto rami per posizione.

- Probe ripetizioni: {'probed': {'train': 448, 'validation': 64}, 'qualified': {'train': 75, 'validation': 9}, 'eligible': False, 'limitation': 'Deterministic greedy panel; no universal win-probability claim; diagnostic not used to choose weights'}. Nessuna penalità generica alle patte. Artefatti `data2/datasets/expert_repetition_v1`.

### Aggiornamento stato expert-v1 — 2026-11-18

- Verificati processi effettivi del ciclo e delle continuazioni: entrambi attivi,
  non soltanto manifest `running`. Raccolta/labeling completati: 20.480 partite,
  400.000 prefissi valutati, 38.658 correzioni stabili totali, ripartite in
  33.949 train e 4.709 diagnostiche. Quote del piano raggiunte senza rilassare
  filtri. Manifest `data2/datasets/expert_v1/manifest.json`; durata preparazione
  7.726,6 secondi. Log W&B locale riporta sincronizzazione della raccolta conclusa.
- Continuazioni pilot in corso: ultimo avanzamento osservato 384 posizioni
  train su 4.096, prima dei 512 diagnostici; otto rami per posizione. Log
  `data2/logs/expert-pilot-branches.log`, dati `data2/datasets/expert_pilot_branches_v1`.
  Nessun training reale o risultato di forza ancora disponibile in questo controllo.
- Probe separato sulle ripetizioni concluso su 448 train e 64 diagnostici:
  qualificati 75 train e 9 diagnostici. Non raggiunge il minimo diagnostico
  di 16 previsto dal piano: nessun training di quel probe. Il ciclo generale
  prosegue con i propri gate, senza modificare soglie o configurazione.

- Pilot expert trasferimento: {'teacher': False, 'hybrid': False}. Criterio fissato: +2punti percentuali nella scelta ufficiale di alternative buone su aperture escluse, NLL replay<=2,46023. Nessuna ottimizzazione sui risultati del pilot.

- Pilot teacher: official_good 0.000000->0.070312; replay NLL=2.565418. Diagnostica, non forza di gioco.

- Pilot hybrid: official_good 0.000000->0.076172; replay NLL=2.563941. Diagnostica, non forza di gioco.

- Non scalato expert-v1: almeno un braccio non supera il controllo di trasferimento. Nessun retuning. Il probe ripetizioni resta valutabile indipendentemente se supera i propri controlli.

- Expert-v1 concluso: stopped_transfer_gate. Decisione `data2/results/expert_v1_cycle/decision.json`; test intatto, nessuna submission o write-up scritto.

### Controllo finale expert-v1 — 2026-11-18

- Job concluso con exit0, durata 10.686,3 secondi; processi del ciclo e dei
  rami non più presenti. Stop previsto `stopped_transfer_gate`, non crash.
- Entrambi i pilot completano 128 update. Sui 512 casi diagnostici la scelta
  ufficiale di alternative buone sale da 0 a 36/512 (7,03%) per teacher e
  39/512 (7,62%) per hybrid: entrambi superano il requisito di +2 punti.
  Il gate fallisce specificamente per la ritenzione: NLL replay 2,565418 e
  2,563941 contro massimo 2,46023 (base 2,41023). Non descrivere lo stop come
  assenza di trasferimento tattico; il guadagno locale non preserva il replay
  entro la soglia fissata. La NLL non dimostra da sola una regressione di gioco.
- Completate 4.608 posizioni con otto continuazioni ciascuna (36.864 rami).
  Nessuna scalata o evaluation di forza avviata, coerentemente con il piano;
  il probe ripetizioni resta escluso per soli 9 diagnostici qualificati.
- Verificati via API i due training W&B `finished`: step finali 128, NLL e
  scelta ufficiale identici ai manifest locali. Audit
  `data2/results/expert_v1_cycle/remote_status_audit.json`. Base resta incumbent;
  nessuna modifica dei pesi o delle soglie effettuata durante questo controllo.

## 2026-11-18 — Audit del forgetting expert-v1 autorizzato

- Priorità utente: capire l'aumento NLL prima di altro labeling o partite.
  Nessuna scalata di expert-v1 o ricerca di iperparametri avviata.
- I pilot originali conservano solo checkpoint finali e loss per step: non
  esistono checkpoint intermedi storici da valutare. Nuovo script
  `posttrain/expert_audit.py` ricostruisce i due training con identico seed,
  ordine e formula, registrando esplicitamente nuove misure, non telemetria
  storica. Confronto finale bitwise con i pesi originali e loss originali.
- Misure a step0 e ogni16update: NLL e legalità top3 replay per fase,
  KL(base||candidato) sul replay, scelta tattica su vecchi512diagnostici e
  successivi512 mai usati nel pilot. Gradienti separati ranking/KL/replay
  sul batch effettivo ogni16step (anche primo): norme e coseno ranking/replay;
  pesi effettivi e token validi per ogni step. Diagnostiche senza selezione.
- Loss ispezionata: ranking normalizzato per somma dei pesi, KL media per
  posizione, replay CE media sui token non padding, coefficienti1/1/0,5.
  Le norme effettive dei gradienti restano da misurare; diverse riduzioni
  non implicano uguale intensità degli aggiornamenti.
- Avviati job detached `data2/jobs/expert_v1_audit_{teacher,hybrid}`,
  risultati `data2/results/expert_v1_audit_{teacher,hybrid}`, log
  `data2/logs/expert-v1-audit-{teacher,hybrid}.log`, GPU0/1, W&B live gruppo
  `expert-v1-audit`. Comando `python -m posttrain.expert_audit --mode <braccio>
  --out data2/results/expert_v1_audit_<braccio> --device cuda:<gpu>` tramite
  launcher `scripts/run_job.py` e `uv run --locked` dopo `source env.sh`.

### Risultati dell'audit expert-v1

- Entrambe le ricostruzioni concluse exit0, 128 update; 56 test passano,
  inclusi coseno analitico dei gradienti, scala effettiva del replay e assenza
  di alterazione del backward dopo l'ispezione. Script di riepilogo
  `posttrain/analyze_expert_audit.py`, report
  `data2/results/expert_v1_audit_summary/summary.json`, analisi W&B distinta.
- Non uguaglianza bitwise: differenza massima loss perstep 1,91e-6 teacher /
  2,86e-6 hybrid; differenza relativa L2 pesi 2,07e-6 / 2,22e-6 e massima
  differenza assoluta 5,97e-5 / 6,63e-5. Curve nuove numericamente vicine,
  non checkpoint storici esatti. Nessun modello selezionato da questa analisi.
- Hybrid: NLL a step0/16/32/128 = 2,410233 / 2,447663 / 2,492339 /
  2,563941. KL forward replay = 0 / 0,036935 / 0,079906 / 0,149900.
  Teacher segue curva simile. La soglia NLL viene attraversata tra step16 e32
  fra i punti misurati; non sappiamo il primo update preciso del superamento.
- Step16: scelta buona sui vecchi512diagnostici 5,47% teacher / 5,27% hybrid;
  sui nuovi512 5,66% / 6,45%. A step128 nuovi512 = 11,72% / 11,91%.
  Entrambi i checkpoint16 soddisfano numericamente il vecchio gate, ma sono
  individuati POST HOC: nessuna promozione o prova di forza. Zero iniziale
  dipende dalla selezione di errori del base, non da un test tattico generico.
- Nove misure di gradienti per braccio sul batch effettivo: norma ranking
  9,83–15,65x (teacher) / 9,87–16,01x (hybrid) quella del replay già pesato0,5.
  Coseno negativo in8/9casi per braccio, circa -0,089 a +0,009. Il conflitto
  campionato è debole, mentre lo squilibrio delle norme è ampio. Non è una
  dimostrazione causale e il coseno dipende dai batch e dalla policy corrente.
- Punto di implementazione rilevante: la KL di training è applicata SOLO ai
  prefissi tattici; il replay ha solo CE. Non vincola direttamente il drift
  verso base su tutti i prefissi replay. Non trovato errore nella riduzione
  delle loss, padding o coefficienti; non equivale a provare correttezza
  universale della pipeline. Clipping globale non bilancia i tre obiettivi.
- Il degrado non è limitato alle aperture: NLL hybrid per semimosse0–49
  2,10172->2,17760 (6.048token),50–99 2,95673->3,21493 (3.109token),
  100–149 2,80277->3,29886 (420token). Solo4token dopo150, non generalizzare.
  Sono storie teacher-forced; drift di likelihood non equivale a forza di gioco.
- Decisione: audit completato senza nuove label o partite. Dataset conservato,
  nessun checkpoint posthoc promosso. Evidenza motiva un prossimo protocollo
  con budget più piccolo, KL anche sul replay e bilanciamento esplicito;
  prima isolare questi fattori, senza assumere necessario gradient surgery
  o penalità sui pesi. Nessuna nuova configurazione expert-v2 allenata qui.

- Verifica remota finale: entrambi i training audit e analisi `finished`;
  tutte le128loss per braccio presenti interrogando `train/loss`. Il filtro
  congiunto con `train/step` restituiva solo64righe: rettificato il conteggio
  nell’audit API senza alterare training o dati. File `remote_audit.json`
  nella directory del riepilogo. Nessun job audit rimasto attivo.

## 2026-11-18 — Expert-v2 autorizzato: early checkpoint e ablation forgetting

- Richiesta utente: A early checkpoint, B ranking bilanciato, C come B con
  KL replay; priorità riuso dei dati e retention prima delle partite.
  Piano fissato `data2/results/expert_v2_plan.json`, sorgenti/hash inclusi.
- Stessi4096prefissi train e fattori hybrid del pilotv1, replay2633giochi,
  seed20261128, batch32/replay8, LR3e-5, AdamW senza decay, clip1, float32.
  A ranking1, KLposizioni1, replayCE0,5, massimo24update (8/16/24).
  B ranking0,08, resto identico, massimo128update. C come B + KLreplay1.
  Peso0,08 fissato dall'audit, non adattato ai risultati. LR invariato per
  isolare A–B; B–C cambia solo KLreplay. Confrontare anche gli stessi step.
- Controllo ogni8update con checkpoint ufficiale validato, NLL/phase legalità,
  KLreplay e scelte tattiche. Stop al primo fallimento retention: NLL>2,46023
  o perdita top3 oltre1punto nelle fasce0–49/50–99, oltre2punti100–149.
  Solo4token dopo150: nessun gate su quella fascia. Le soglie di legalità sono
  operative e fissate ora, non validate come predittori di forza.
- Tuning604posizioni/279aperture, holdout626/280aperture disgiunte:
  escluse TUTTE le aperture dei primi1024diagnostici usati in pilot/audit.
  Split per storia iniziale8plies, bucket diagnostico già escluso da replay.
  Derivati in `data2/datasets/expert_v2_splits`. Non sono unseen del pretraining.
- Selezione ultimo checkpoint precedente allo stop che rispetta retention e
  guadagno tattico tuning>=2punti. Holdout usato UNA volta solo sul selezionato;
  fallimento>=2punti mancanti esclude il braccio, senza riprovare altri checkpoint.
  Nessuna scelta sull'accuratezza massima fra tutti gli step. Replay retention
  è riusato dall'audit: controllo di sviluppo, non conferma indipendente.
- Screening solo dei selezionati che passano holdout:64nuoveaperture validation,
  seed5455/5556,32ciascuno, base/L1–L3 e allpairs.18coorti storiche escluse.
  Eventuale candidato P>base e diretto>0,5 scelto perP/diretto/nome, pesi
  congelati e conferma256ulterioriaperture seed5657/5758. Promozione solo
  limiti inferiori IC95%deltaP>0 e diretto>0,5. Nessun test split/submission.
- Nuovi `posttrain/expert_v2.py` e `expert_v2_cycle.py`; KLforward su tutti
  i token replay non padding, riferimento distaccato. Test specifici per
  padding/gradiente/direzione KL e gate di legalità;58test passano.
  W&B live gruppo `expert-v2`, artefatti/local log sempre sotto data2.

- Expert-v2 A: 24 update, selezione {'step': 16, 'path': '/data2/ccamolese/chessLLM/checkpoints/expert_v2_A/step016', 'sha256': '27d30e5cfe15fed38a17208b43423798124b5fcbbbf7cd1a5a6375f27e70d339'}, gate indipendente True. Nessuna stima di forza dai diagnostici.

- Expert-v2 B: 128 update, selezione {'step': 128, 'path': '/data2/ccamolese/chessLLM/checkpoints/expert_v2_B/step128', 'sha256': '75753e5d149468b53d63f5e9efb86e6ac4ccd653a944979f7163fd02a7ff818c'}, gate indipendente True. Nessuna stima di forza dai diagnostici.

- Expert-v2 C: 128 update, selezione {'step': 128, 'path': '/data2/ccamolese/chessLLM/checkpoints/expert_v2_C/step128', 'sha256': '226c98115511951340c16ab97f2c602b1c290302fc9ace76d616184fca5324d6'}, gate indipendente True. Nessuna stima di forza dai diagnostici.

### Expert-v2: training completati e gate superati

- A si ferma a24update per NLL2,470866; selezionato step16 secondo la regola
  fissata, NLL2,447663, KLreplay0,036935, scelta buona holdout38/626=6,07%.
- B completa128update: NLL2,422982, KLreplay0,013445, holdout36/626=5,75%.
  C completa128update: NLL2,418007, KLreplay0,008834, holdout29/626=4,63%.
  Tutti i selezionati superano gate retention/legalità e trasferimento finale;
  dati esclusi selezionati per aperture prima del training, non nuove label.
- Norma ranking/replay pesato nei batch misurati: A12,22–17,09x,
  B1,07–1,68x, C1,08–1,64x. B/C riducono drift rispetto ad A ma hanno meno
  correzioni sul campione tenuto fuori. C contro B mantiene NLL/KL inferiori
  a pari128update, senza provare forza superiore o effetto universale.
- Riepilogo con confronti a step8/16/24 comuni:
  `data2/results/expert_v2_training_summary/summary.json`. Verificati W&B
  tutti i training `finished`,24/128/128loss presenti via API; audit nella
  stessa directory. Pesi selezionati SHA verificati contro i manifest.
- Evaluation ufficiale avviata sui tre soli selezionati A16/B128/C128,
  base e L1–L3,64aperture nuove e tutti i confronti:2.304partite previste.
  Log `data2/logs/expert_v2_validation.log`; nessuna forza ancora misurata
  al momento di questo aggiornamento. Nessun checkpoint alternativo provato.

### Screening expert-v2 e selezione congelata

| Modello | L1 | L2 | L3 | Media P | Contro base |
|---|---:|---:|---:|---:|---:|
| base |0,11328|0,03906|0,03906|0,06380|—|
| A16 |0,17578|0,06641|0,05078|0,09766|0,53125|
| B128 |0,14063|0,04688|0,02344|0,07031|0,49609|
| C128 |0,16016|0,04688|0,02344|0,07682|0,51563|

-2.304partite su64nuoveaperture,128perlivello/modello o coppia. A deltaP
 +0,03385 IC95%[+0,00521;+0,06250], diretto19V/98P/11S IC[0,48828;0,57041].
 B delta+0,00651 IC[-0,01563;+0,02734], diretto13V/101P/14S IC[0,45703;0,53906].
 C delta+0,01302 IC[-0,01042;+0,03646], diretto12V/108P/8S IC[0,48438;0,54688].
 Nessuna promozione dallo screening; l'intervallo diretto diA include0,5.
- Selezione predefinita: A, maggioreP fra A/C eligibili. Non C perché preserva
 meglioNLL, né altri checkpoint dopo aver visto i punteggi. Fissati pesi A16
 SHA25627d30e5cfe15fed38a17208b43423798124b5fcbbbf7cd1a5a6375f27e70d339.
- Conferma avviata automaticamente su256ulterioriaperture seed5657/5758,
 3072partite motore+512dirette. Disgiunzione verificata prima degli esiti,
 `data2/results/expert_v2_confirmation/pre_result_audit.json`; selezione/hash
 in `frozen_selection.json`. Base scientificamente incumbent fino a conferma.

- Expert-v2 concluso: not_confirmed_not_promoted. Report `data2/results/expert_v2_cycle/decision.json`; test intatto, nessuna submission.

### Conferma indipendente expert-v2: nessuna promozione

| Modello | L1 | L2 | L3 | Media P | Contro base |
|---|---:|---:|---:|---:|---:|
| base |0,16602|0,07324|0,03320|0,09082|—|
| A16 |0,16504|0,08691|0,02930|0,09375|0,50586|

- Conferma completata:256nuoveaperture,512partite perlivello/modello e512
  dirette,3.584partite. DeltaP+0,002930, IC95%[-0,009115;+0,015951];
  diretto43V/432P/37S, IC[0,48828;0,52246].418/512dirette per ripetizione.
  Il vantaggio puntuale dello screening non è confermato: entrambi gli IC
  includono parità. Nessun miglioramento robusto né regressione provata.
- Decisione automatica conforme al piano: `not_confirmed_not_promoted`, base
  incumbent. Non provati B/C in conferma dopo l'esito diA; nessun altro step,
  seed, filtro o coefficiente cercato. Nessuna scalata alle33.949correzioni.
- Risultato del metodo in questo pilot: B/C consentono128update conservando
  NLL molto più vicina al base rispetto alla loss originale; KLreplay aggiunta
  riduce ulteriormente il drift nel confrontoB/C. Questo non dimostra maggiore
  forza né un conflitto universale fra likelihood e tattica. Il gate diagnostico
  seleziona candidati da verificare, non è un sostituto delle partite.
- Totale screening+conferma5.888partite su coorti disgiunte; report
  `data2/results/expert_v2_{validation,confirmation}/summary.json`, decisione
  `data2/results/expert_v2_cycle/decision.json`, indice
  `data2/models/expert_v2_manifest.json`. Dataset e modelli originali conservati,
  nessun nuovo labeling, test split intatto, nessuna submission/write-up scritto.

- Chiusura verificata: job exit0 in1.130,5secondi, nessun processo del ciclo
  rimasto attivo. Due run conferma W&B `finished`,P e score diretti identici
  ai report locali; non-promozione registrata anche nei training. Audit
  `expert_v2_confirmation/remote_audit.json`.58test passati e diff pulito,
  base e hashA16 congelato preservati; codice ufficiale invariato.

## 2026-11-18 — Expert-v3: counterfactual best response autorizzato

- Richiesta nell'allegato: priorità a esiti di continuazioni reali, due obiettivi
  motore/pool, probe separato sulle ripetizioni e selezione per task/frontiera
  di Pareto. Expert-v2 ha contenuto il drift misurato, non dimostrato di aver
  risolto il forgetting in generale. Le418ripetizioni della conferma non sono
  automaticamente errori né prova che esistessero alternative vincenti.
- Chiarimento dell'utente sulla valutazione: P=media L1–L3, L0 escluso;
  base1000come riferimento Elo. Conversioni in voto, pesi dei task e saturazione
  non disponibili; il riferimento all'80% è domanda di uno studente, non regola
  confermata. Nessun punteggio totale simulato, nessun contatto esterno inviato.
- Piano prima dei run reali: `data2/results/expert_v3_plan.json`. Riutilizzo
  delle storie complete delle20.480partite base già raccolte; niente nuove
  traiettorie per estrarre radici, nuovi outcome prodotti soltanto dai rami.
  2.048radici:1.536train/256tuning/256holdout, split per apertura, massimo6per
  apertura, ply16–179, gap fra prime2mosse legali<=1,5logit. Esclusi i vecchi
  4.096prefissi train e le1.122aperture dei diagnostici v1/v2; escluse anche
  le aperture dei nuovi smoke. Nessun rilassamento delle quote dopo gli esiti.
- Il ranking legale canonico deduplica gli alias arrocco. Conservate top10;
  per il pilot si confrontano SOLO prime3 (inclusa scelta ufficiale base),
  non tutte10. Gap calcolato sul migliore token accettato per mossa, anche alias.
  Scelta base ricostruita suCPU come nel runner e verificata contro la traiettoria;
  fallback/nonterminalità/meno3alternative escludono la radice prima dei rollout.
- Ogni mossa forzata seguita da policy base greedy controL1/L2/L3/base/R1/
  fullgame-quality. Storia integrale, colore reale,250ply, claim_draw ufficiale,
  RNG fallback appaiato per radice/avversario/seme/ply. Un panel primario per
  radice; secondo seme su ogni8ªradice (256scelte prima dei risultati).
  Massimo41.472partite controfattuali,12workerCPU. Policy/avversari congelati
  e identificati daSHA; il pool locale non è il torneo degli studenti.
- Target engine=media scoreL1–L3; target pool=media base/R1/fullgame-quality.
  Q sono medie del panel finito, non probabilità stimate da prove indipendenti.
  Le differenze fra semi possono riguardare soltanto fallback/parti casuali:
  registrare anche duplicazione degli esiti. Coppia contro mossa base soltanto
  con advantage>=1/6. Peso clip(6*advantage,1,4), alternative a pariQ accettate
  incluse alias. Fuori dalle3mosse Q ignota: nessuna valutazione inventata.
- Gate dati per braccio:>=128coppie train/32tuning/32holdout;>=16coppie train
  nella verifica a secondo seme, al massimo25%con advantage verificato negativo.
  Soglie operative, non intervalli di confidenza sulla vera probabilità di vittoria.
  Gate non superato: quel braccio non viene allenato, senza cercare altri semi.
- Training dal base in regimeC di expert-v2: ranking0,08, KLposizioni1,
  KLreplay1, replayCE0,5, LR3e-5, batch32/replay8, clip1, float32. Massimo
  4passate/128update, controllo ogni8step e finale. Stesso seed20261129;
  i due obiettivi possono produrre coppie e numeri di update diversi, quindi
  non sono un'ablation a dati identici. Retention/ultimo checkpoint eligibile
  e singola verifica holdout comev2; guadagno scelte di alternative da outcome
  >=2punti. I valori Q dipendono dalle continuazioni del base, da verificare
  poi con partite realmente giocate dalla policy aggiornata.
- Probe ripetizioni separato: fino512radici (384/64/64), prima decisione del
  candidato in uno stato che ricorre più avanti nella partita effettiva,
  prima dell'adjudication. Non è la prima deviazione possibile in senso globale.
  3alternative×2semi controbase: massimo3.072partite. Accettare solo se il
  ramo originale patta con entrambi i semi e l'alternativa vince almeno uno
  senza sconfitte. Controllo SF3candidati a5k/20knodi condivisi nominali,
  entrambe valutazioni>=-100cp e perdita vsbad<=50cp; retry/profondità salvati.
  Non penalizzare genericamente patte o ripetizioni. Minimo64train/16tuning/
  16holdout per allenare il probe, altrimenti riportare casi insufficienti.
- Screening su128nuoveaperture seed5859/5960, stessi colori e allpairs con
  base/R1/fullgame-quality e soli candidati che superano i gate.20coorti
  precedenti escluse. Frontiera puntuale P/Elo locale, non prova di superiorità.
  SpecialistaA=maxP>base anche con scorebase<0,5; specialistaB=maxElo locale
  >1000. Fino2vincitori distinti congelati e conferma su256nuoveaperture
  seed6061/6162 con lo stesso pool. ConfermaA se limite inferiore IC95deltaP>0;
  confermaB soltanto locale se limite inferiore IC95Elo>1000. Mai chiamare
  quell'Elo un rating del torneo del corso, né inventare una conversione in voto.
- Elo: fit Bradley–Terry con score frazionario per patte, base ancorato1000,
  regolarizzazione fissa0,01 sui parametri logit;500bootstrap a blocchi apertura.
  Score contro pool fisso e IC del guadagno appaiato riportati separatamente;
  autoconfronto dei membri del pool fissato convenzionalmente a0,5, non una
  misura inventata. Si conservano gli specialisti, anche senza vantaggio congiunto.
- Codice nuovo `posttrain/counterfactual.py`, `expert_v3_train.py`,
  `expert_v3_cycle.py`, `competitive.py`, `audit_counterfactual.py`.
  67test passano: outcome/colore-semi, alias, uscite dalla patta sicure,
  fitElo/ancora/frontiera e selezioneA senza requisito congiuntoB, oltre ai
  precedenti controlli. Nessuna modifica all'inferenza o al codice ufficiale.
- Smoke online conclusi:8radici generali/162rami e8radici ripetizioni/48rami;
  tutti210rami ricostruiti integralmente e verificati (storia/intervento,
  legalità, esito/colore, chiave appaiata e250ply). Tutti i18+24confronti di
  score fra semi sono identici in questo piccolo campione, non prove indipendenti.
  Non sono dati di forza o stime dei tassi reali di correzione.
- Smoke trainer conservativo su1update, con vecchie coppie SF usate SOLO
  per verifica tecnica I/O/loss/export, non chiamate dati controfattuali nuovi.
  Dataset `expert_v3_train_smoke`, provenienza nel manifest. Nessun candidato
  scientifico dallo smoke. Audit API dei primi4run `finished`,1loss training,
  in `data2/results/expert_v3_smoke_remote_audit.json`. Seconda verifica dei
  rami e del trainer in output distinti dopo aggiunta dei controlli di checksum.

- Expert-v3 avviato: pilot controfattuale fino2048posizioni, massimo41472continuazioni generali e3072probe ripetizioni. Metriche A/B separate, nessun voto totale simulato.

### Avvio reale expert-v3

- Sei run smoke W&B verificati `finished`, entrambi i trainer con1loss reale;
  verifica aggiornata in `data2/results/expert_v3_smoke_remote_audit.json`.
  Dopo i controlli checksum, seconda raccolta smoke produce `rollouts.jsonl`
  identico viaSHA alla prima.67test passati; diff whitespace pulito e codice
  ufficiale/base preservati. Questi sono controlli tecnici, non forza misurata.
- Avviato job durevole con
  `WANDB_RUN_GROUP=expert-v3 uv run --locked python scripts/run_job.py start --out data2/jobs/expert_v3 --log data2/logs/expert-v3-cycle.log -- python -m posttrain.expert_v3_cycle`.
  Fasi/log `data2/logs/expert-v3-*.log`; stato effettivo/exitcode nel job,
  fase corrente `data2/results/expert_v3_cycle/status.json`. La sequenza
  prosegue autonomamente con gate/stop e valutazioni fissati nel piano.
- Selezione reale completata:1.536train/256tuning/256holdout da117.812righe
  esaminate, escluse1.122aperture dei vecchi diagnostici e14aperture smoke.
  Manifest `data2/datasets/expert_v3_roots/manifest.json`, piano copiato nella
  directory e snapshot locale delle sorgenti verificato controSHA del piano.
  W&B selezione conclusa `colle-04d03a864cc59a19`.
- Continuazioni generali attive, W&B live `colle-2e9a2a9c1a2945b0`;
  dataset `data2/datasets/expert_v3_counterfactual`. Nessun nuovo training
  scientifico o risultato di forza ancora disponibile.
- Ripetizioni: solo384train/4tuning/15holdout selezionati. Già prima degli esiti
  i diagnostici non possono raggiungere16/16coppie qualificate: il relativo
  modello non potrà essere allenato sotto questo piano. Restano previste le
  continuazioni di questi403casi (2.418rami, sotto il tetto3.072) per documentare
  gli esiti del probe. Non sostituire le aperture note o abbassare le soglie.

### Aggiornamento stato expert-v3

- Verificati i processi effettivi del ciclo e della raccolta: attivi, fase
  `counterfactual_rollouts`. Ultimo progresso osservato: 1.680/2.048 radici,
  34.020/41.472 continuazioni generali (circa82%); log
  `data2/logs/expert-v3-branches.log`. Questa percentuale riguarda la raccolta,
  non il training o l'intero ciclo.
- Nessun training scientifico expert-v3 ancora avviato e nessun risultato di
  forza disponibile. Seguono audit, probe ripetizioni e training dei soli
  bracci che superano i gate sui dati, secondo il piano già fissato.

- Expert-v3 label engine: {'counts': {'train': 515, 'tuning': 91, 'holdout': 87}, 'verified_pairs': 66, 'negative_verified': 0, 'quality_gate': True, 'eligible': True, 'sha256': {'train': '3a8098a8bc805c1b5e64c20b4f1a3119c440ef5fc8cb88d6f19efbd6557574cb', 'tuning': 'ea5e6478bad207f0aa27ea96825a65c2a34c0186cfc7710855f8382d928be1c3', 'holdout': 'f13ffb80a2a45d0046beca22f8af8b2396f6ed9bbe2fdaf9e94c0600aeb4822a'}}. Panel deterministico, non probabilità indipendenti di vittoria.

- Expert-v3 label pool: {'counts': {'train': 423, 'tuning': 88, 'holdout': 91}, 'verified_pairs': 56, 'negative_verified': 2, 'quality_gate': True, 'eligible': True, 'sha256': {'train': 'eb5136c145eb7ba91298170ea6f98e120dd5788ffa9410a3cdfe1d883b1ca404', 'tuning': 'cb2b1461fbf2611a35de2d7beaf6b6d945e4b350f655b66340ae21c502e55eeb', 'holdout': 'd2969d4137d81534d17b955cba6f54459d955ef063bc829239b1bc36dc30194f'}}. Panel deterministico, non probabilità indipendenti di vittoria.

- Expert-v3 label repetition: {'counts': {'train': 11, 'tuning': 0, 'holdout': 0}, 'verified_pairs': 0, 'negative_verified': 0, 'quality_gate': True, 'eligible': False, 'sha256': {'train': '92b0a5629fe167598e3950607ba4474209a5650c4e4a87fa429fe99cab4fcedb', 'tuning': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'holdout': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'}}. Panel deterministico, non probabilità indipendenti di vittoria.

### Training expert-v3 conclusi; screening attivo

- Manifest locali completi: engine65update su515coppie train, selezionato
  `data2/checkpoints/expert_v3_engine/step065`; pool53update su423coppie,
  selezionato `data2/checkpoints/expert_v3_pool/step053`. Entrambi superano
  retention e verifica holdout prevista, senza selezionare altri checkpoint.
- NLL replay base2,410233 -> engine2,414485 / pool2,412983. Scelta ufficiale
  di alternative accettate nel holdout: engine4/87 (4,60%), pool2/91 (2,20%).
  Sono piccoli campioni diagnostici selezionati, non score di gioco o prova
  di maggiore forza. Manifest e curve nelle rispettive directory checkpoint.
- Probe ripetizioni:11coppie train, zero tuning/holdout; non allenato secondo
  il gate fissato. Audit delle continuazioni in
  `data2/datasets/expert_v3_{counterfactual,repetition}/audit.json`.
- Verificati processi effettivi del ciclo e dello screening: attivi. Evaluation
  su128nuoveaperture, cinque modelli,3.840partite motore e2.560dirette
  (6.400totali). Ultimo progresso osservato2.612/3.840 nella fase motore;
  non è la percentuale dell'intero ciclo. Log
  `data2/logs/expert-v3-expert_v3_validation.log`; nessun report finale di
  forza ancora disponibile. Selezione specialisti/conferma resta automatica
  secondo il piano, senza modifiche a pesi o soglie.

### Screening expert-v3 completo; conferma dello specialista pool

- Screening completo:6.400partite su128nuoveaperture,256partite per livello/
  modello e per coppia. Report `data2/results/expert_v3_validation/summary.json`;
  analisi locale `competitive.json` nella stessa directory.

| Modello | L1 | L2 | L3 | P | Contro base |
|---|---:|---:|---:|---:|---:|
| base |0,17578|0,07617|0,02539|0,09245|—|
| engine |0,16992|0,06055|0,03906|0,08984|0,50781|
| pool |0,16016|0,06055|0,02930|0,08333|0,52930|

- Engine deltaP-0,00260 IC95%[-0,01888;+0,01432]; diretto24V/212P/20S,
  IC[0,48242;0,53320]. Pool deltaP-0,00911 IC[-0,02604;+0,00716]; diretto
  24V/223P/9S, IC[0,50781;0,55273],215ripetizioni su256. Vantaggio diretto
  del pool in questo screening, non ancora conferma indipendente o forza torneo.
- Elo locale engine1004,62 IC[992,39;1017,11]; pool1011,40
  IC[999,04;1022,56], base ancorato1000. Score pool fisso del candidato pool
  0,51628; guadagno sul base+0,01367 IC[-0,00589;+0,03224]. Questi due
  intervalli includono parità; nessun miglioramento generale dichiarato.
- Nessuno specialistaA, perché entrambi P<base. Selezionato pool perB secondo
  la regola predefinita sul punto stimato, senza richiedere miglioramentoA.
  Pesi step053 congelati SHA256
  `a1b0976ed5c6f500856f3305a4f3e1257d84f3b172d7dd4f11ac01696072f694`;
  selezione `expert_v3_validation/frozen_selection.json`. Nessun nuovo training.
- Conferma effettivamente attiva (processi ciclo/evaluate verificati), seed
  6061/6162,256nuoveaperture, base/R1/fullgame/pool e tutte le coppie:
  6.144partite motore+3.072dirette=9.216. Ultimo progresso osservato645/6.144
  nella fase motore. Log `data2/logs/expert-v3-expert_v3_confirmation.log`;
  output `data2/results/expert_v3_confirmation`. ConfermaB solo se limite
  inferiore IC95%Elo locale>1000; nessuna conversione in voto o Elo del corso.

### Avanzamento conferma expert-v3

- Verificati processi effettivi del ciclo e della evaluation ancora attivi.
  Completata la fase motore:6.144partite salvate in
  `data2/results/expert_v3_confirmation/engine.games.jsonl`. Avviate le dirette:
  ultimo progresso osservato197/3.072; almeno6.341/9.216partite complessive
  (circa69%). Log `data2/logs/expert-v3-expert_v3_confirmation.log`.
- Report finale, fit Elo locale e decisione non ancora disponibili. Nessuna
  promozione o modifica di pesi/soglie; conferma ancora in corso.

- Expert-v3 concluso: not_confirmed. Decisione `data2/results/expert_v3_cycle/decision.json`. Elo condizionato al pool locale, nessun punteggio totale o submission; test intatto.

### Conferma finale expert-v3: vantaggio locale non confermato

- Job concluso exit0 in3.920,87secondi; nessun processo ciclo/evaluate rimasto
  attivo al controllo. Conferma completa:9.216partite,256nuoveaperture,
  512partite per livello/modello e per coppia. Screening+conferma15.616partite.

| Modello | L1 | L2 | L3 | P | Contro base |
|---|---:|---:|---:|---:|---:|
| base |0,14453|0,06250|0,02344|0,07682|—|
| pool |0,15918|0,05273|0,02246|0,07813|0,51270|

- DeltaP+0,001302 IC95%[-0,008789;+0,011068]. Diretto50V/425P/37S,
  score0,512695 IC[0,494141;0,531250];406/512terminazioni per ripetizione.
  Elo locale1005,77 IC[997,54;1015,28], base ancorato1000. Guadagno sul
  pool fisso+0,006836 IC[-0,005208;+0,020182]. Tutti questi intervalli
  includono parità: nessun miglioramento robusto né regressione provata.
- Il punto stimato diretto resta favorevole ma si riduce rispetto allo
  screening; la confermaB predefinita fallisce perché il limite inferiore
  Elo locale non supera1000. Decisione `not_confirmed`, nessuna promozione.
  La frontiera puntuale non cambia questa conclusione. Elo locale distinto
  dal torneo del corso; nessuna conversione in voto.
- Report `data2/results/expert_v3_confirmation/summary.json` e
  `competitive.json`; decisione `data2/results/expert_v3_cycle/decision.json`.
  Nessun altro checkpoint o training avviato in risposta alla conferma;
  modelli/dati conservati, test intatto, nessuna submission.

## 2026-11-18 — Audit decisioni expert-v3 autorizzato

- Richiesta: analizzare decision flip, copertura raw top3,425patte e fase/
  avversario prima di nuovi training. Ipotesi di segnale scarso/trasferimento
  debole da verificare; nessun expert-v4 o ottimizzazione avviata.
- Nuovo `posttrain/expert_v3_audit.py`: pesi base/engine65/pool53 congelati,
  medesime storie complete per tutti, fallback appaiato con chiave ufficiale.
  Campione conferma massimo32decisioni per proprietario/avversario/fascia50ply;
  tutte le coppie train e holdout dei due bracci, con provenienza separata.
- Tutte le425patte base/pool ispezionate per entrambi i giocatori a prima,
  centrale e ultima decisione; dedup storie mantenendo appartenenze. È un
  campionamento temporale, non una scansione di ogni deviazione possibile.
- SF suggerimenti4knodi, candidati top10legali dei tre modelli+scelte effettive+
  suggerimenti; MultiPV completo8knodi condivisi.32k se flip, campione hash1/8
  o opportunità di conversione (best>=200cp, gap>=100cp). Migliore valutata,
  non ottimo certificato. Distanze dalla terza raw e dalla prima legale distinte.
- Fino16partite patte con vantaggio e guadagno stabili ai due budget, massimo
  una radice per partita; confronto good/bad con policy originale del giocatore
  contro avversario originale, due semi fallback appaiati: massimo64rami.
  Non penalizza patte difensive; vittoria dimostrata solo nel panel finito.
- Piano e hash scritti prima del run; W&B analisi posthoc separata. Quattro
  test specifici passati (alias, soglie raw/legale, qualità flip, difesa/instabilità).
  Prima eseguiamo smoke distinto; nessuna modifica al codice ufficiale o test.

- Smoke audit completo exit0:40storie, verifica mosse sorgenti riuscita,
  un caso con4rami good/bad a due semi ricostruiti. W&B concluso;
  `data2/results/expert_v3_decision_audit_smoke`. Non è stima di conversione.
  Tutti71test passano, log `data2/logs/tests-expert-v3-audit.log`.
- Audit reale avviato detached, senza training:
  `WANDB_RUN_GROUP=expert-v3-audit uv run --locked python scripts/run_job.py start --out data2/jobs/expert_v3_decision_audit --log data2/logs/expert-v3-decision-audit.log -- python -m posttrain.expert_v3_audit --out data2/results/expert_v3_decision_audit`.
  Piano/hash e selezione conservati nell'output, analisi W&B live distinta.

### Audit expert-v3 completato: trasferimento, ranking e conversioni

- Audit reale concluso exit0:3.915storie uniche, circa96s di misure (106s job
  incluso setup/upload). Fonte evaluation827storie stratificate; tutte le coppie
  engine515train/87holdout e pool423train/91holdout;2.181storie uniche dai
  punti campionati delle425patte. I gruppi si sovrappongono: non sommarli.
  Output `data2/results/expert_v3_decision_audit`, script
  `posttrain/expert_v3_audit.py`; pesi originali verificati SHA prima/dopo.
- Correzioni secondo i target da outcome ORIGINALI: engine179/515train
  (34,76%) vs4/87holdout (4,60%); pool154/423train (36,41%) vs2/91holdout
  (2,20%). Zero iniziale dipende dalla selezione di errori del base. Divario
  train/holdout misurato; non prova che aumentare indiscriminatamente i dati
  lo risolva, né dimostra causalmente che il solo numero di coppie sia il limite.
- Sulle827storie comuni di evaluation: engine55flip (6,65%),15migliori SF
  >=50cp/14peggiori/26entro50cp; pool53flip (6,41%),11migliori/8peggiori/
  34entro50cp. Fra questi flip, segno stabile ai due budget: engine11migliori/
  12peggiori, pool7/4. Sono descrittivi di un campione stratificato con
  dipendenze per apertura, non test di superiorità scacchistica.
- Diagnostica derivata `posttrain/analyze_v3_audit.py`, senza nuove ricerche
  teacher o partite: sul campione evaluation258errori base (regret>=100cp),
  un'alternativa valutata entro50cp dal best è già rawtop3 in84casi (32,56%),
  in40altri è fuori ma entro0,5logit dalla terza;36non ne hanno entro rawtop20.
  Se basta guadagnare>=100cp rispetto alla scelta base:118già rawtop3 (45,74%),
  35altri entro0,5logit dalla soglia,16fuori top20. Non sono tutti casi di
  mancata copertura. Gap mediano per la prima alternativa migliorativa:
  0,119alla terza raw vs1,117alla prima legale. Entrare nella top3 non basta
  se una cattiva mossa legale la precede. Pool porta i118a116, non un aumento.
- Questi conteggi usano TUTTE le alternative valutate entro50cp, non soltanto
  la singola best (che avrebbe copertura inferiore). Unione finita di candidati,
  mate clipped10k e ricerche8k/32k condivise: niente ottimo certificato o score
  inventati sulle mosse sconosciute. Refinement adattivo salvato per radice.
- Patte:347/425partite hanno almeno un punto campionato con vantaggio>=200cp
  e alternativa che guadagna>=100cp a entrambi i budget. È un'opportunità SF,
  non la prova di una vittoria convertibile in347partite. Selezionati16casi
  col massimo guadagno stabile, una radice per partita;64rami totali good/bad
  x2semi con i due giocatori originali congelati. In9/16il ramo bad patta a
  entrambi i semi e good vince almeno una volta senza sconfitte:7/12con attore
  base,2/4con attore pool. Non stimare9/16su tutte le425patte: selezione posthoc
  favorevole.31/32confronti radice/azione hanno esito identico fra semi.
- Partite complete ricostruite/validate ed esportate `continuations.pgn`;
  esempi/score/interventi in `conversion_examples.json`. Tre punti per lato
  non esauriscono le deviazioni possibili. Nessuna penalità alle patte difensive.
- Guadagni pool-base nella conferma, bootstrap appaiato5.000campioni per
  apertura: L1+0,01465 IC[-0,00781;+0,03711]; L2-0,00977
  [-0,02734;+0,00684]; L3-0,00098[-0,01172;+0,00977]. Nessun miglioramento
  nascosto L2/L3 dimostrato. Perfase/avversario diagnostiche sulle stesse
  posizioni in `summary.json`, distinte dai risultati di partita.
- Interpretazione: priorità al trasferimento delle correzioni e al superamento
  della prima legale, non soltanto ingresso rawtop3. Esiste un sottoinsieme
  vicino alla soglia ed esistono conversioni concrete da studiare; non emerge
  una causa unica o la necessità provata di supervisionare tutti i logits.
  Un prossimo piano potrebbe confrontare correzioni diverse/conversioni mirate
  con controlli adeguati, ma nessun nuovo training autorizzato automaticamente
  dai risultati di questo audit. Base incumbent, test intatto, nessuna submission.
- Riepilogo fattuale `REPORT.md`, metriche `summary.json`,
  `coverage_all_good.json`, `paired_levels.json`; tutto sotto l'output audit.
  Verifica remota del ciclo expert-v3:14run conclusi,65/53loss effettive e
  P/score diretti evaluation identici ai JSON; `remote_cycle_audit.json`.

- Precisazione sul prossimo metodo: expert-v3 usa già `official_margin` con
  margine0,5 contro bad e massimo concorrente raw (`expert_v3_train.py`).
  Chiamare un nuovo run semplicemente margin-aware non introdurrebbe una nuova
  ipotesi. Occorre distinguere un cambiamento concreto di dati/target/soglia
  e verificarne il trasferimento; nessun nuovo run avviato qui.
- Chiusura audit:71test passati, diff whitespace pulito, nessuna modifica ai
  moduli/script ufficiali. Analisi principale e derivata verificate via API
  `finished` (`remote_analysis_audit.json`); archiviazione W&B conclusa
  `analy-ab29ff9031500ca0`, include diario, report, PGN ed esempi verificabili.

## 2026-11-18 — Pilot IAAD autorizzato

- Richiesta: implementare un pilot piccolo allineato all'azione ufficiale,
  riusando label SF, controllo appaiato e retention prima delle partite.
  `posttrain/iaad.py`, piano `data2/results/iaad_v1_plan.json` fissato prima
  dei risultati. Nessun nuovo labeling, RL, dati delle16conversioni o test.
- Precisazione matematica: v3 già impone good sopra il massimo concorrente
  raw, più forte dei due vincoli richiesti. IAAD cambia questo obiettivo:
  media softplus(margine0,5 + massimo legale non accettato - massimo accettato)
  e softplus(margine0,5 + terzo raw non accettato - massimo accettato).
  Massimo sugli accettati gestisce alias/alternative equivalenti. Il terzo
  concorrente esclude gli accettati: possono precederlo al massimo2token
  indesiderati; il margine positivo evita i pareggi. Inferenza invariata.
- Riutilizzo correzioni expert-v1: stesso best ai due budget, score>=-200cp,
  alternative entro50cp e guadagno>=100cp a entrambi. Accettati vicini:
  gap sia legale sia terzo raw<=1logit; gli altri scartati con conteggi.
  Massimo2048train/256tuning/256holdout, minimi512/128/128: stop alle quote
  insufficienti. Due prefissi per apertura, distanza>=8ply, round-robin
  fascia50ply/avversario. Tuning/holdout separati per apertura; label di
  sviluppo già disponibili, non dichiarate unseen da tutti i vecchi esperimenti.
- Fino a1024guard per split dai vecchi prefissi selective diagnostici, mai training;
  stesso split per apertura e bucket escluso dal replay. Misurano anche flip
  peggiorativi e coverage degli score: fuori supporto qualità ignota.
- Due bracci dal base sugli STESSI dati/ordine/seed20261201: controllo v3
  versus IAAD,2passate/max128update, LR3e-5,ranking0,08,KLpos1,KLreplay1,
  replayCE0,5, batch32/replay8,clip1,float32. Controllo ogni8step e finale,
  stop alla prima violazione retention (sogliev2) o perdita guard coverage/
  legalità>1pp. Ultimo checkpoint valido con +2pp tuning rispetto al base;
  holdout una sola volta su ciascun selezionato, nessuna ricerca di altri step.
- Gate per giocare: IAAD supera controllo di>=2pp in scelte buone sia tuning
  sia holdout; vantaggio net SF dei flip sul holdout>=1pp sul controllo e
  positivo vsbase; sui guard favorevoli>=sfavorevoli, coverage/legalità
  preservate entro1pp. Soglie operative, non prova statistica di forza.
- Solo se passa: screening base/controllo/IAAD su128nuoveaperture validation,
  seed6263/6364,L1–L3 e allpairs,3072partite;22report esclusi. Nessuna
  promozione automatica o conferma aggiuntiva. Se non passa, stop diagnostico.
- Sei nuovi test specifici passati: terzo raw corretto, prima legale, alias,
  distinzione dalla loss v3, score ignoti e campionamento aperture. Prima
  dei due run reali, smoke di preparazione e training in output separati.

- Smoke preparazione completo16train/16tuning/16holdout e16guard per split;
  i due trainer smoke concludono1update ciascuno (16righe x2passate in un
  batch32), export ufficiale validato e W&B concluso. Nessun candidato dallo
  smoke. Prima degli optimizer reali fissati controllo hash sorgenti/input/
  base, fallback con la chiave ufficiale e coverage anche sulle correzioni
  holdout (calo massimo1pp). Nessuna soglia cambiata dopo risultati reali.

- Audit delle azioni dello smoke:32prefissi, inclusi2fallback; scelte e stato
  fallback coincidono esattamente con `ModelPlayer.choose` e fallback ufficiale.
  Report `data2/datasets/iaad_v1_smoke/official_action_audit.json`.77test passati
  (`data2/logs/tests-iaad-v1.log`), codice ufficiale intatto, diff pulito.
- Ciclo reale durevole avviato:
  `WANDB_RUN_GROUP=iaad-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/iaad_v1 --log data2/logs/iaad-v1-cycle.log -- python -m posttrain.iaad cycle`.
  Stato `data2/results/iaad_v1_cycle/status.json`; fase iniziale preparazione
  su label già disponibili, runW&B `colle-9df972d631e3a50b`. Nessun nuovo
  risultato scientifico ancora disponibile a questo punto.

- IAAD-v1 concluso: stopped_transfer_gate. Decisione `data2/results/iaad_v1_cycle/decision.json`; nessuna submission, base riferimento, test intatto.

### Risultati finali IAAD-v1: stop prima delle partite

- Job completo exit0 in277,0secondi; entrambi i training completano128update
  e selezionano step128 secondo la regola fissata. Dataset riusato:2048train,
  256tuning/256holdout, guard894tuning/943holdout (1024era un tetto, non
  quota minima). Quote raggiunte senza nuovi rollout o labeling. Aperture
  disgiunte fra split; sviluppo su label già disponibili, non test indipendente
  della forza né dati dichiarati nuovi rispetto al pretraining.

| Misura | Controllo v3 | IAAD |
|---|---:|---:|
| Azione accettata tuning |23/256 (8,98%)|24/256 (9,38%)|
| Azione accettata holdout |24/256 (9,38%)|17/256 (6,64%)|
| Flip holdout rispetto al base |46/256|40/256|
| Flip migliori/peggiori SF holdout |34/8|26/8|
| Netto flip SF /256 |10,16%|7,03%|
| Guard holdout migliori/peggiori |19/16|19/15|
| NLL replay finale |2,412738|2,412859|

- Base NLL2,410233; tutti i controlli retention passano in entrambi i bracci.
  Il gate fallisce già sul tuning: vantaggio IAAD+0,39punti contro minimo+2.
  Holdout letto una volta sui selezionati: IAAD-control -2,73punti nelle
  azioni accettate e -3,125punti nel netto dei flip SF, anziché i guadagni
  richiesti. Questi confronti descrittivi non sono test di significatività.
- Peggioramenti/miglioramenti SF definiti da variazioni di almeno50cp rispetto
  alla scelta base; non ogni flip è una correzione accettata. Score da ricerche
  finite già salvate, non nuove analisi. Coverage holdout255/256 per entrambi,
  guard943/943; nessuna qualità inventata per la scelta senza score. Guard
  con label anche a singolo budget: non dichiarare tutte le misure stabili
  su due budget. Zero iniziale di azioni accettate deriva dai filtri sugli
  errori del base, non da un test tattico generico.
- Decisione predefinita `stopped_transfer_gate`: nessuna partita nuova,
  nessuna promozione, selezione di step alternativo o ritocco di soglie.
  La nuova loss non migliora il trasferimento rispetto al controllo in questo
  pilot; retention preservata non basta. Non prova inefficacia universale
  dell'allineamento all'inferenza e non isola un unico limite causale.
- Report `data2/results/iaad_v1_cycle/REPORT.md`, dati sintetici
  `training_summary.json`, decisione `decision.json`; manifest/checkpoint
  `data2/checkpoints/iaad_v1_{control,iaad}`. Piano SHA256
  257d8fe0c7263302ce8389beb655077d118ce06210c49ee7dd1b0bd457b582e7.
  Nessun test split, submission o write-up personale.

- Chiusura verificata:77test passati, diff whitespace pulito e codice ufficiale
  invariato. Hash piano/input/sorgenti/base e checkpoint selezionati verificati;
  export ufficiali conformi. Via API quattro run reali W&B `finished`, tutte
  le128loss per braccio presenti; `iaad_v1_cycle/remote_audit.json`. Report,
  riepilogo e diario archiviati anche in un run di analisi finale distinto.

## 2026-11-18 — SFT tradizionale con dati rated nuovi autorizzato

- Richiesta: sospendere la successione expert/IAAD e privilegiare SFT semplice
  dal base su dati ampi di qualità verificabile, checkpoint e scelta sulle
  partite. RL resta seconda direzione, non avviata in questo ciclo.
- Fonte nuova per questa pipeline: Lichess Elite, https://database.nikonoel.fr/
  (PGN novembre2025, poi ottobre2025 solo se necessario), origine Lichess CC0.
  La fonte dichiara da dicembre2021 filtro2500+contro2300+, senza bullet.
  Verifichiamo direttamente entrambi>=2400 e almeno uno>=2500, base>=180s
  e base+40incremento>=300s, Termination Normal, standard da posizione iniziale,
  risultato concluso. Rating Lichess non è FIDE né certificazione di ogni mossa;
  ammesso blitz. Tentativo preliminare TWIC ha restituito HTTP406: nessun
  dato TWIC usato. Archivio Elite novembre scaricato80.347.217byte.
- Piano prima dei risultati: `data2/results/elite_sft_v1_plan.json`.30.000
  train+512diagnostica, split hash prime8plies esistente, test escluso, max32
  giochi/apertura, dedup sequenze complete troncate contro vecchi fullgame/replay.
  Si validano tutte le mosse PGN prima di troncare solo a destra a255target+BOS;
  nessun contesto artificiale da FEN. Ordine sorgente novembre/ottobre, non
  campione casuale dell'intero anno. Overlap pretraining ignoto. Quote mancanti
  nei due archivi: stop senza abbassare filtri.
- Un solo run dal base,2epoche,7500update,batch8,LR3e-5,AdamWdecay0,clip1,
  float32. CE standard su tutti i token validi + KLforwardbase0,1 sugli stessi
  token. Nessuna loss pairwise, ausiliaria o RL. Coefficiente fissato, non
  ottimizzato. Checkpoint1875/3750/5625/7500, optimizer conservato fra le pause.
  NLL/legality solo diagnostiche: nessun gate tattico IAAD; la scelta usa le partite.
- Ogni checkpoint gioca contro base e L1–L3 sulle STESSE32nuoveaperture
  (seed6465/6566,16ciascuno), colori appaiati,448partite/checkpoint. Escluse22
  coorti storiche e lo smoke tecnico. Quattro confronti sono sviluppo, non
  quattro conferme. Se P>base e diretto>0,5: scegliere maxP/diretto/primo step,
  congelare e confermare SOLO quello su256ulteriori aperture seed6667/6768,
  3584partite. Promozione solo limiti inferiori IC95%deltaP>0 e diretto>0,5.
  Nessuna conversione in Elo torneo o voto;15–20% è obiettivo, non promessa.
- Implementazione `posttrain/elite_sft.py`, quattro test mirati passati per
  filtri rating/tempo, storia/troncamento, padding/distacco reference e selezione
  sulle partite. Ora smoke completo separato; nessun training reale avviato.

- Smoke end-to-end concluso:16train/8diagnostiche,2update, export valido,
  evaluation tecnica su1apertura/14partite e W&B conclusi. Nessuna inferenza
  di forza dal campione.81test passati (`data2/logs/tests-elite-sft-v1.log`).
  Sorgenti/input/base verificati rispetto al piano prima dei run reali.
- Avvio durevole del ciclo reale con `WANDB_RUN_GROUP=elite-sft-v1 uv run
  --locked python scripts/run_job.py start --out data2/jobs/elite_sft_v1
  --log data2/logs/elite-sft-v1-cycle.log -- python -m posttrain.elite_sft cycle`.
  Stato `data2/results/elite_sft_v1_cycle/status.json`; job con exitcode reale.
  Preparazione e quattro pause di evaluation proseguono col protocollo fissato.

- Verifica reale: processo del ciclo presente (PID3572638), fase
  preparazione; almeno2603train/203diagnostici già scritti, conteggi
  provvisori. Nessun training reale ancora iniziato in questo controllo.
  I quattro run W&B smoke sono `finished` via API, tutte le2loss presenti;
  `data2/results/elite_sft_v1_smoke_audit/remote_audit.json`.

### Stop preparazione elite-sft-v1: quota insufficiente

- Verificati job e processi: ciclo terminato con exit1 dopo1074,46secondi,
  nessun processo di training/evaluation attivo. Non dedurre attività dal vecchio
  status `preparing`: era rimasto obsoleto dopo l'eccezione, ora rettificato.
- Esauriti i due archivi fissati (ottobre/novembre2025):561.365giochi scansionati,
  17.363train su7.071aperture e512diagnostici su272aperture. Target train
  1.840.082, diagnostici54.267. La quota30.000train non è stata raggiunta.
  Scarti:446.822controllo tempo,70.027rating,17.731cap apertura,2.934termination,
  1.349duplicati,192illegali/corti;4.435split riservati o quota già piena.
- Stop esattamente al controllo quota del piano, senza abbassare filtri.
  Nessun training reale, checkpoint nuovo o risultato di forza. Il dataset
  parziale è conservato con hash e provenienza; collection W&B localmente
  `finished` perché ha salvato il manifest `insufficient_data`, mentre il job
  complessivo ha exit1 per l'eccezione esplicita di quota. Distinguere i due stati.
- Decisione `data2/results/elite_sft_v1_cycle/decision.json`, manifest
  `data2/datasets/elite_sft_v1/manifest.json`, log `data2/logs/elite-sft-v1-cycle.log`.
  Possibile prosecuzione: estendere i mesi sorgente mantenendo filtri e quota;
  richiede un piano aggiornato prima di qualunque training, non avviato qui.

## 2026-11-18 — Estensione mesi Elite autorizzata

- Richiesta «vai»: estendere la raccolta ad altri mesi senza abbassare filtri
  o quota30.000train. Protocollo scientifico invariato: stesso seed, CE+KL0,1,
  due epoche, quattro checkpoint e stesse coorti di selezione/conferma.
- Nuovo piano `data2/results/elite_sft_v1_extended_plan.json`, lineage al piano
  originale; percorsi dataset/checkpoint/job/results `elite_sft_v1_extended`.
  Il tentativo insufficiente e il piano originale restano conservati. Sorgenti
  precedenti archiviate in `elite_sft_v1_cycle/source_before_extension`.
- Riuso verificato viaSHA256 delle17.363train e512diagnostiche, contatori cap
  apertura/dedup ripristinati; non sono nuovi esempi né vengono contati due volte.
  Ulteriori archivi in ordine settembre/agosto/luglio/giugno/maggio/aprile2025,
  solo fino alla quota. Disponibilità HTTP200 verificata per tutti e sei.
- Ottimizzazione solo import: saltare parsing SAN dei giochi che già falliscono
  i filtri header; tutti i giochi accettati rimangono validati integralmente.
  Il nuovo test ha intercettato un hook non usato dal parser locale prima
  del run: corretto in end_headers. Nessun dato reale prodotto dal tentativo.
  Confronto su100PGN reali: header identici e mosse dei giochi accettati
  identiche; file `elite_sft_v1_extended_preflight.json`.

-82test passati (`data2/logs/tests-elite-sft-v1-extension.log`), diff pulito e
  codice ufficiale invariato. Verificati piano/base/input e identità completa
  di training/seed/evaluation/conferma rispetto al piano precedente.
- Avvio: `WANDB_RUN_GROUP=elite-sft-v1-extended uv run --locked python
  scripts/run_job.py start --out data2/jobs/elite_sft_v1_extended
  --log data2/logs/elite-sft-v1-extended-cycle.log -- python -m
  posttrain.elite_sft cycle --extension`. Nessun peso allenato prima della
  quota; fase corrente in `elite_sft_v1_extended_cycle/status.json`.

- Verifica avvio estensione: processo effettivo PID3573804 presente;
  log conferma17.363train/512diagnostiche riusati. Prefissi JSONL copiati
  identici byte per byte ai file originali. W&B collection live
  `colle-3d6897ded2113826`; fase preparazione, training non ancora iniziato.

- Elite SFT: dataset con rating verificati pronto. Training dal base con quattro checkpoint e partite periodiche; piano `/data2/ccamolese/chessLLM/results/elite_sft_v1_extended_plan.json`.

### Elite SFT esteso: training concluso, conferma attiva

- Dataset completo:30.000train/512diagnostiche,3.183.776/54.267target,
  11.410/272aperture. Usati novembre/ottobre/settembre/agosto2025; non
  necessari gli altri mesi autorizzati.7500update completati, quattro
  checkpoint valutati sulle stesse32aperture,448partite ciascuno.

| Step | P L1–L3 | Contro base |
|---|---:|---:|
|1875|0.098958|0.476562|
|3750|0.104167|0.515625|
|5625|0.091146|0.523438|
|7500|0.101562|0.515625|

- Base P0,091146 sulla coorte comune. Selezionato step3750 secondo il piano:
  P0,104167 (delta+0,013021 IC95%[-0,018229;+0,046875]), diretto7V/52P/5S,
  score0,515625 IC[0,476563;0,554688]. Nessun guadagno robusto dallo screening
  e nessuna promozione. Scelta fra quattro checkpoint: risultato di sviluppo.
- NLL diagnostica2,900533->2,770046 a fine training; non è lo stesso insieme
  del vecchio replay NLL2,410233, non confrontare i due assoluti. La NLL non
  determina la selezione; il finale non è stato scelto automaticamente.
- SHA selezionato verificato contro frozen_selection.json:
  ff57ab9972774e98a6f8c47d8f78085166287af4a4bf97be3dc391c68169507a. Conferma attiva, processi effettivi presenti,
  256nuoveaperture,3584partite previste. Ultimo progresso osservato2030/3072
  nella fase motore; non percentuale del ciclo intero. Nessun report finale
  di conferma ancora disponibile. Base riferimento, test intatto.

- Elite SFT concluso: not_confirmed; selezionato step 3750. Risultati `/data2/ccamolese/chessLLM/results/elite_sft_v1_extended_cycle/decision.json`; nessuna submission, test intatto.

### Conferma finale Elite SFT: nessuna promozione

- Ciclo completo exit0 in1364,09secondi, nessun processo training/evaluation
  rimasto attivo. Step3750 congelato dopo le quattro valutazioni di sviluppo;
  non scelti nuovi checkpoint dopo la conferma.256nuoveaperture,512partite
  per livello/modello e512dirette:3584partite di conferma.

| Modello | L1 | L2 | L3 | P | Contro base |
|---|---:|---:|---:|---:|---:|
| base |0,163086|0,071289|0,028320|0,087565|—|
| Elite SFT step3750 |0,175781|0,083008|0,029297|0,096029|0,503906|

- DeltaP+0,008464 (+0,846punti percentuali), IC95%[-0,006185;+0,022135].
  Dirette39V/438P/35S, score50,3906%, IC95%[48,7305%;51,9531%].423/512
  dirette terminano per ripetizione. Tutti i livelli salgono nel punto stimato,
  ma il guadagno medio e il diretto restano compatibili con la parità.
- Decisione predefinita `not_confirmed`: nessuna promozione, base incumbent.
  Questo SFT su dati rated diversi produce un piccolo segnale campionario,
  non un miglioramento riproducibile dimostrato. Nessuna dichiarazione di
  regressione certa, Elo torneo o raggiungimento del15–20% sperato.
- Lo sviluppo comprende4x448=1792esecuzioni sulle STESSE32aperture: non
  128aperture indipendenti, e le partite base sono ricalcolate. Aggiungendo la
  conferma sono5376esecuzioni su288aperture distinte. Non aggregare screening
  selezionato e conferma per una nuova pretesa di conferma indipendente.
- Report `data2/results/elite_sft_v1_extended_confirmation/summary.json`,
  decisione `data2/results/elite_sft_v1_extended_cycle/decision.json`, indice
  `data2/models/elite_sft_v1_extended_manifest.json`. Dataset e quattro
  checkpoint conservati; nessun nuovo training, modifica dei coefficienti,
  submission o uso del test split durante questa verifica.

- Chiusura verificata via API:13run reali W&B `finished`, tutte le7500loss
  training presenti e tutte leP delle10evaluation uguali ai JSON locali.
  Conferma su256aperture disgiunte dalle coorti escluse; base e SHA selezionato
  preservati, export conforme. Audit `elite_sft_v1_extended_cycle/remote_audit.json`.

## 2026-11-18 — Ricerca SFT su dataset rated autorizzata

- Preparazione pubblicazione GitHub 2026-11-23: il repository locale viene
  salvato come snapshot privato sull'account personale `claudiocamolese`.
  Datasets, checkpoint candidati, log e cache restano esclusi dalle directory
  ignorate; il puntatore Git LFS del checkpoint base viene mantenuto nello stato
  Git originale. Nessun risultato o modello viene modificato da questa operazione.

- Richiesta: molti training per aumentare il punteggio sul dataset pronto.
  Piano prima dei nuovi risultati `data2/results/elite_sweep_v1_plan.json`;
  stesso dataset30.000train/512diagnostici (hash verificati), niente nuove label.
- Griglia12training indipendenti dal base: LR1e-5/3e-5/1e-4/3e-4 x
  KL0/0,1/1. CE standard+KLforward,2epoche/7500update,batch8,AdamWdecay0,
  clip1,float32,LRcostante. Seed20261203 comune: stessi batch fra configurazioni.
  Snapshot a1/2epoche:24candidati. Due processi normali, una GPU ciascuno;
  nessun agente parallelo o training distribuito. NLL/legality diagnostiche,
  nessuna selezione o stop proxy, salvo errori tecnici/nonfinite.
- Screening sulle STESSE32nuoveaperture per24checkpoint+precedente SFT3750
  come comparatore fisso. Shortlist unione2miglioriP e2migliori diretti, max4.
  Refinement su64altreaperture. SpecialistaA=maxP>base anche se diretto basso;
  specialistaB=maxscorebase>0,5 anche seP bassa. B qui è confronto locale
  controbase, non Elo del torneo. Due finalisti distinti al massimo, congelati.
- Fino2training replica delle sole configurazioni finaliste, seed20261204;
  stessa epoca già scelta sull'originale, nessuna selezione sul secondo seed.
  Conferma su256nuoveaperture per originali e repliche. Per ciascun task
  entrambi i seed devono superare il limite inferiore favorevole: deltaP>0
  perA, diretto>0,5 perB. IC98,75% bootstrap8000blocchi apertura, Bonferroni
  per massimo4endpoint task/seed; riportare anche IC95% ufficiali. Protezione
  nominale da selezione multipla, non copertura esatta su campioni finiti.
- Max14training/105.000update,18.752esecuzioni partite oltre allo smoke.
  353aperture nuove incluse smoke1/screen32/refinement64/confirm256, tutte
  disgiunte e fissate prima degli esiti;595disponibili prima della selezione.
  Seed coorti7487,6881/6982,7083/7184,7285/7386.28report storici esclusi.
  Nessuna griglia ampliata posthoc o reselezione dopo la conferma; modello
  congiunto solo se lo stesso finalista conferma entrambi i task con replica.
- Implementazione separata `posttrain/elite_sweep.py`, test di selezione
  task-specifica/shortlist e intervalli a blocchi. Nessuna modifica all'inferenza
  ufficiale o ai vecchi run. Prima dell'avvio smoke tecnico train+evaluation.

- Preflight riuscito:86test passati (`data2/logs/tests-elite-sweep-v1.log`),
  ricalcolo tecnico intervalli sui record della vecchia conferma coerente
  (analisi tecnica, non nuova selezione). Smoke2update +14partite ufficiali,
  export conforme e coorte uguale al piano. Tre run W&B smoke verificati
  `finished`,2loss reali presenti: `elite_sweep_v1_smoke/remote_audit.json`.
- Avvio durevole autorizzato: `WANDB_RUN_GROUP=elite-sweep-v1 uv run --locked
  python scripts/run_job.py start --out data2/jobs/elite_sweep_v1
  --log data2/logs/elite-sweep-v1-cycle.log -- python -m posttrain.elite_sweep cycle`.
  Fasi `data2/results/elite_sweep_v1_cycle/status.json`, log perconfig in
  `data2/logs/elite-sweep-v1-*.log`, modelli `data2/checkpoints/elite_sweep_v1`.
  Nessuna modifica dei criteri basata sui risultati; test intatto.

- Avvio reale verificato: coordinatore PID3589559 presente, primi
  training `lr1e5_kl0` sucuda0 e `lr1e5_kl01` sucuda1 effettivamente attivi.
  Fase training, nessun risultato di forza dello sweep ancora disponibile.

- Elite sweep: training completati ['lr1e5_kl0', 'lr1e5_kl01']; nessuna selezione sulle loss.

- Elite sweep: training completati ['lr1e5_kl1', 'lr3e5_kl0']; nessuna selezione sulle loss.

- Elite sweep: training completati ['lr3e5_kl01', 'lr3e5_kl1']; nessuna selezione sulle loss.

- Elite sweep: training completati ['lr1e4_kl0', 'lr1e4_kl01']; nessuna selezione sulle loss.

- Elite sweep: training completati ['lr1e4_kl1', 'lr3e4_kl0']; nessuna selezione sulle loss.

- Elite sweep: training completati ['lr3e4_kl01', 'lr3e4_kl1']; nessuna selezione sulle loss.

- Elite sweep: screening24checkpoint completo; shortlist ['lr1e5_kl01_e1', 'lr1e5_kl1_e1', 'lr1e4_kl1_e1', 'lr1e4_kl0_e2']. Solo risultati di sviluppo.

- Elite sweep: training completati ['lr1e4_kl0_replica', 'lr1e5_kl01_replica']; nessuna selezione sulle loss.

- Elite sweep concluso: not_confirmed; dettagli `/data2/ccamolese/chessLLM/results/elite_sweep_v1_cycle/decision.json`. Nessun test o submission.

### Chiusura elite-sweep-v1:14training, nessuna conferma

- Job completo exit0 in4155,87secondi (~69,26minuti); nessun processo del ciclo,
  training o evaluation rimasto.12run griglia+2repliche,7500step ciascuno:
  105.000update totali.24checkpoint di selezione+4checkpoint repliche.
  6592partite screening,2432refinement,9728conferma=18.752esecuzioni;
  32/64/256aperture disgiunte (più1smoke), criteri invariati.
- Refinement: A=LR1e-4/KL0/epoca2, P0,108073 controbase0,080729 ma
  diretto0,488281; B locale=LR1e-5/KL0,1/epoca1, P0,087240 e diretto0,527344.
  Finalisti congelati prima delle repliche con seed20261204 e della conferma.
- Conferma256aperture,512giochi perlivello/modello e512dirette. BaseP0,089193.
  A originale P0,086914, delta-0,002279 IC95%[-0,015951;+0,010417], diretto
  0,482422 (27V/440P/45S). ReplicaA P0,098958, delta+0,009766
  IC[-0,003906;+0,023438], diretto0,472656 (26V/432P/54S).
- B originale P0,097005, delta+0,007812 IC[-0,006185;+0,021810], diretto
  0,508789 (49V/423P/40S), IC95%[0,491211;0,527344]. ReplicaB P0,099284,
  delta+0,010091 IC[-0,004557;+0,025391], diretto0,500977 (42V/429P/41S),
  IC[0,482422;0,518555]. Vantaggi puntuali piccoli, tutti compatibili con parità.
- Decisione `not_confirmed`: nessuno supera gli IC98,75% prespecificati sul
  proprio task con entrambi i seed. Nessuna promozione né reselezione dopo
  conferma. A non riproduce il vantaggio motore e perde nei punti stimati
  diretti; B resta l'area più conservativa da studiare, non un miglioramento
  dimostrato. B è proxy controbase, non Elo torneo.
- Analisi descrittiva posthoc della griglia, senza tuning: LR3e-4 sotto il
  base nel puntoP in tutte le6combinazioni KL/epoca sullo screening; migliore
  NLL non coincide con miglioreP. Nessuna conclusione causale universale.
  Report completo `data2/results/elite_sweep_v1_cycle/REPORT.md` e
  `analysis_summary.json`; decisione e pesi congelati nelle stesse directory
  già fissate. Non confrontareP assolute fra coorti diverse, né aggregare
  selezione e conferma come nuova conferma indipendente.
- Base resta riferimento; dataset/modelli conservati, test intatto, nessuna
  nuova configurazione, submission o narrativa finale personale scritta.

- Verifica chiusura:51run reali W&B `finished`, tutte le105.000loss dei14
  training presenti e tutte leP delle36evaluation uguali ai report locali.
  Tutti i28checkpoint scientifici conformi/hash preservati, base e input
  verificati, tre coorti uguali al piano congelato. Audit `remote_audit.json`;
  report descrittivo posthoc archiviato in analisi W&B distinta, senza tuning.

## 2026-11-18 — Audit distribuzione Elite e preparazione locale consegna

- Richiesta: interrompere nuove griglie SFT, confrontare dati elite con decisioni
  realmente incontrate controL1–L3; priorità consegna provvisoria19novembre
  indicata dall'utente (nessun orario ufficiale disponibile qui). Distinzione:
  nessun miglioramento confermato non implica prova di assenza di guadagni
  reali piccoli. Coorti con diversoPbase non provano da sole overfitting.
- Piano audit `data2/results/elite_distribution_audit_v1_plan.json`, sorgenti
  `posttrain/elite_distribution_audit.py`. Scansione tutte30.000partite train
  e traiettorie conferma base/candidato conservativo controL1–L3. Storie
  complete, distribuzioni lunghezze/fasi, overlap esatto di storie e stati
  del dataset locale; nessuna pretesa su overlap del pretraining. Stato uguale
  senza contatori/storia non equivale a identico contesto per la policy.
- Campione reservoir uniforme per strato fase50plies/pool/avversario: massimo
  128perfase Elite e64perfase/livello perciascuna policy, max2688posizioni.
  Misure pesate per numerosità reale; branching, materiale, claim_draw, legalità
  ufficiale e scelte base/candidato sulle stesse storie. Targetumano separato
  dalle azioni modello: differenze di errori non attribuite solo alla distribuzione.
- SF10000nodi libero e mosse osservata/base/candidato forzate se diverse;
  ogni16ªposizione anche40000nodi. Salvati score/profondità/nodi. Diagnostica
  a budget finito, non etichette certificate o nuovi dati di training. Nessuna
  nuova partita, selezione dei pesi o accesso al test. Smoke prima del run reale.
- Requisito concreto scoperto in `submit.py`: rifiuta base invariato e richiede
  write-up>=100parole. Base resta incumbent scientifico; prepariamo il candidato
  conservativo originale congelato `lr1e5_kl01_e1`, NON promosso. Nessun invio
  autorizzato o eseguito. Non sostituire il write-up personale con diario/template
  o testo prodotto dall'assistente. Richiesto solo percorso del documento utente.
- Utility `posttrain/prepare_provisional.py`: copia locale sotto
  `data2/submissions/provisional_2026-11-19`, controlli ufficiali sui tensori e
  verifica differenza reale dei parametri dal base. Solo con `--writeup` valido
  chiama lo script ufficiale con `--dry_run`; nessun upload nel wrapper.

- Audit distribuzione Elite smoke concluso: 9posizioni diagnostiche; report `/data2/ccamolese/chessLLM/results/elite_distribution_audit_v1_smoke/summary.json`. Nessun training, nuova partita o test.

- Smoke audit riuscito:9posizioni, scelte ufficiali ricostruite per entrambi
  gli attori, labelSF e report completi; W&B concluso.89test passati,
  `data2/logs/tests-elite-distribution-v1.log`. Pesi conservativi copiati e
  verificati, SHA7beccfffe366ecf2430f93f7cba141f4a571eb1a842d79f3d103947b24848b26;
  differenzaL2vera dal base0,843583, architettura/tensori conformi.
  Stato consegna locale `awaiting_personal_writeup`, nessunsubmission.enc
  creato o inviato senza documento personale.
- Audit reale avviato con `WANDB_RUN_GROUP=elite-distribution-audit-v1 uv run
  --locked python scripts/run_job.py start --out data2/jobs/elite_distribution_audit_v1
  --log data2/logs/elite-distribution-audit-v1.log -- python -m
  posttrain.elite_distribution_audit`. Nessun optimizer, rollout o test.

- Readiness HF verificata in sola lettura: account non autenticato
  (`LocalTokenNotFoundError`), `provisional_2026-11-19/auth_readiness.json`.
  Nessun token richiesto in chat, nessuna scrittura remota. L'upload reale
  richiede login HF come indicato da submit.py; il dry-run supporta assenza
  login ma usa identità dry-run-user, quindi non va scambiato per payload
  definitivo associato a un repository reale. Write-up personale non disponibile.

- Audit distribuzione Elite reale concluso: 1836posizioni diagnostiche; report `/data2/ccamolese/chessLLM/results/elite_distribution_audit_v1/summary.json`. Nessun training, nuova partita o test.

### Risultati audit distribuzione e readiness consegna

- Audit completo exit0 in104,84secondi;1836prefissi diagnostici
  (768elite/534gameplaybase/534gameplaycandidato), nessun nuovo training
  o partita. Report `data2/results/elite_distribution_audit_v1/REPORT.md`.
- Conteggi completi, escluse prime8semimosse in entrambe le fonti: elite
  2.943.776target, gameplaybase42.059decisioni, candidato42.304. Prima50plies
  41,52%elite contro72,22%base/71,57%candidato. Dopo100plies24,14%elite
  contro0,66%base/0,52%candidato. Differenza empirica di distribuzione, non
  dimostrazione causale del mancato guadagno.
- Campione SF10k pesato: targetumani elite con regret>=100cp4,87%, mentre
  policybase sulle STESSEstorie41,32% (candidato41,93%). Nel gameplaybase
  azioni osservate29,08%, nel gameplaycandidato30,17%. Questi ultimi numeri
  cambiano insieme posizioni e attore: non isolano soltanto il dominio.
  Migliore score<-200cp stimato14,04%elite contro55,48%base/52,63%candidato;
  mosse legali medie28,15contro24,82/25,58. Budget finito, stime campionarie.
-115posizioni verificate a40k,8classificazioni regret100 cambiano. Conservati
  score/profondità/nodi e storie complete, non etichette certificate. Circa
  0,96%elite già terminale con claim_draw ufficiale contro0%gameplay.
- Overlap storie complete0, ATTESO dallo split train/validation per prime8mosse:
  non è prova di dati sbagliati o invito a usare validation nel training.
  Overlap stati senza contatori/storia:270base/299candidato unici,1,32%/1,39%
  delle decisioni gameplay. Non equivalgono a identico contesto della policy.
- Preparazione consegna locale completata per i pesi sperimentali non promossi,
  cartella `data2/submissions/provisional_2026-11-19`. Rimangono necessari
  documento personale>=100parole e loginHF; nessun pacchetto finale o invio.
  Fonte dei requisiti submit.py invariato. Nessun testo personale inventato.

- Derivazione descrittiva posthoc dagli stessi score/storie, nessuna analisiSF
  aggiuntiva: SFTcandidato cambia20,77%scelte sulle storie gameplaybase,
  21,94%su quelle proprie e23,76%suElite. Non generalizzare la rarità dei flip
  di expert-v3 a questo SFT. Favori/sfavori SF>=50cp nelle tabelle del report
  e `derived_tables.json`; nessuna conclusione causale o selezione posthoc.

- Verifica finale: entrambi i run audit W&B `finished` via API; input, sorgenti,
  base e candidato immutati, copia consegna con SHA atteso. Audit remoto
  `elite_distribution_audit_v1/remote_audit.json`. Report finale e readiness
  archiviati separatamente come analisi descrittiva, nessun training o invio.

## 2026-11-19 — Estensione audit: copertura ed errori del base

- Richiesta operativa: audit Elite vs decisioni reali del base, escludendo libro
  e avversario; nessun training, modifica pesi o test. Il pacchetto nominato
  nel messaggio non è allegato: usati/adattati strumenti locali e input reali.
  Audit precedente già misura fasi/materiale/legali/overlap/SF; questa estensione
  aggiunge catture, scacco, FEN completo e associazione errori/copertura.
- Piano prima dei nuovi risultati `data2/results/elite_coverage_errors_v1_plan.json`,
  script `posttrain/elite_coverage_errors.py`. Riuso delle label SF già raccolte:
  SOLO regret della policybase suentrambe le distribuzioni, non confronto
  improprio fra errori umani Elite e azioni modello. Nessuna analisiSF nuova.
- Conteggi completi per9celle fase8–49/50–99/100+ x materiale nonpedonale
  0–20/21–40/41+punti. Sottorappresentate primarie se quotaElite/quotaGameplay
  <0,5; soglia fissata prima di leggere la relazione con gli errori.
  Esito primario regretbase>=100cp, sensibilità>=300cp e copertura<1;
  secondaria suposizioni conbestSF>=-200cp. Minimo20campioni pergruppo.
- IC esplorativi a4000bootstrap perbloccoapertura sul campione SF disponibile,
  gruppi fissati dai conteggi completi. Non test causale della ragione dei
  risultati SFT, né garanzia esatta di copertura statistica.
- Verifica esplicita di tutte534righe gameplaybase contro record originale:
  ply>=8, turno del base, storia uguale al prefisso e azione osservata uguale
  alla policybase ricostruita. Test peresclusione libro/avversario entrambi
  i colori, normalizzazione copertura e gestione gruppi sparsi aggiunti.

### Esito audit copertura/errori

- Job `elite_coverage_errors_v1` exit0 in40,11s,92test passati. Conteggi
  completi2.943.776targetElite e42.059decisioni base;534campioni gameplay
  verificati contro fonte, senza libro/avversario. Nessuna nuova label/partita.
- Celle primarie sottorappresentate: ply8–49, materiale nonpedonale<=40;
  5,72%Elite contro23,12%gameplay. Regretbase>=100cp39,98% vs26,24%,
  delta+13,75pp IC95%esplorativo[-1,05;+28,54]. Sensibilità copertura<1:
  delta-2,75pp IC[-14,88;+9,28]. Associazione incerta e dipendente da soglia;
  non prova che il mismatch causi il fallimento del post-training.
- Recuperabili bestSF>=-200cp:12contro113campioni, minimo20non raggiunto.
  Catture legali medieElite1,83/gameplay1,30; scacco6,24%/8,87%. Copertura
  FEN6 campione gameplay0,750%; stati1,507%. Non confondere con conteggio
  completo stati1,324%del precedente audit. Zero storie identiche è atteso
  dallo split aperture e non è un difetto da correggere usando validation.
- Report `data2/results/elite_coverage_errors_v1/REPORT.md`, summary e campioni
  nella stessa directory. W&B `analy-d777f6f32002f266` finished viaAPI; input,
  sorgenti e pesi invariati viaSHA, `remote_audit.json`. Nessun training
  avviato, test intatto. Comando: `WANDB_RUN_GROUP=elite-coverage-errors-v1
  uv run --locked python scripts/run_job.py start --out data2/jobs/elite_coverage_errors_v1
  --log data2/logs/elite-coverage-errors-v1.log -- python -m posttrain.elite_coverage_errors`.

## 2026-11-19 — Verifica tecnica consegna e distinzione dei criteri

- Richiesta: nessun nuovo esperimento; verificare consegna e distinguere scelta
  competitiva da dimostrazione scientifica. Base mantenuto come riferimento;
  nessun nuovo checkpoint selezionato o promosso, test intatto.
- Ricontrollati base e copia locale `lr1e5_kl01_e1`: architettura ufficiale,
  946.816 parametri, float32 finiti, SHA preservati; caricamento e inferenza
  `ModelPlayer.choose` su un prefisso validation già disponibile di8semimosse
  riusciti. Non è una nuova valutazione di forza né verifica esaustiva.
  Artefatto `data2/submissions/provisional_2026-11-19/technical_recheck.json`.
- Eseguito `uv run --locked submit.py --model base_model --writeup
  TEMPLATE_WRITEUP.md --dry_run`: exit1 PRIMA del controllo write-up, messaggio
  `these are the unchanged base weights: nothing to submit`. Il codice
  ufficiale rifiuta il file base identico (controllo SHA in submit.py:56).
  Non aggirare il controllo riserializzando pesi invariati.
- Il requisito98,75% in entrambe le repliche è una regola scientifica del
  nostro sweep, non un requisito tecnico dello script di consegna. Anche
  gli IC95% del guadagno delle repliche conservative includono zero, quindi
  la mancata conferma non dipende solo dalla correzione multipla.
- La scelta per punteggio atteso è distinta e resta incerta, perché pesi dei
  task/conversione e avversari del torneo non sono noti. Il candidato locale
  conservativo resta solo opzione sperimentale, non sostituisce il base come
  riferimento. Nessun dry-run completo: serve write-up personale>=100parole;
  nessun invio o modifica dei pesi effettuato.

## 2026-11-19 — Stockfish policy distillation: preflight e pilot autorizzato

- Richiesta: post-training dal base con sorgente Stockfish, tre bracci A/B/C
  played/best/soft, architettura e inferenza invariati. Verificate fonti:
  NeurIPS2024 Amortized Planning (270M/action-values) e ICML2026 How Reasoning
  Evolves (7B, risultati downstream SFT+RL, non solaSFT). Non sono garanzie
  di efficacia perChessGPT1M. Fonti: proceedings.neurips.cc paper hash
  78f0db30c39c850de728c769f42fc903 e proceedings.mlr.press/v306/dionisopoulos26a.html.
- PAWN `thomas-schweich/pawn-stockfish-100m`, CC BY4.0, Thomas Schweich;
  revisione7836c4977e5cb878c0d50d559d9662bdf0004598. Scaricato SOLO primo
  shard train/nodes_1024 (629.856.582byte, SHA caafe6e2db03078a79b53dcd80efa8e0dc8ae39088edd5f1e0b9c8a4610cc479),
  non il corpus1,17TB. Cache su data2. Card e vocabolario esterno conservati
  in `data2/datasets/pawn_stockfish_v1_preflight`. ID esterni convertiti viaUCI,
  NON usati come ID del nostro tokenizer. `cp_evals` già mover-POV: nessun
  cambio segno per il nero. MultiPV1024nodi condivisi, qualità finita; prime
  2semimosse fino20alternative, poi5. Non confondere `nnue_evals` con ricerca.
- Preflight `posttrain/stockfish_policy.py`: 1.000giochi/128.923posizioni,
  649.445entry ricerca,0incongruenze e0mosse giocate fuori supporto;
  1.268arrocchi e706promozioni verificati. Storia integrale ricostruita anche
  oltre il contesto, troncamento SOLO a destra a255mosse per export.
  806train/107validation/87test secondo hash locale; quelle test classificate
  nel controllo esterno non sono selezionate per training/diagnostiche; nessuna
  apertura o partita test del benchmark caricata. Report `stockfish_policy_v1_preflight/summary.json`.
- 98test passati: full-vocab gradient (incluse mosse fuori supporto),
  padding/allineamento, score nero, alias arrocco e rifiuto illegali.
  Log `data2/logs/tests-stockfish-policy-v1.log`. Script ciclo separato
  `posttrain/stockfish_policy_cycle.py`; codice ufficiale preservato.
- Piano prima dei training `data2/results/stockfish_policy_v1_plan.json`.
  5.000partite train/128diagnostiche, dedup storia e cap32per apertura;
  tre bracci stesso seed20261205, ordine, batch8, LR1e-5/KLforwardbase0,1,
  AdamWdecay0,clip1,float32,1epoca. Tau100cp fissata inizialmente.
  CE su vocabolario completo, target played/best/soft sui candidati ricerca
  disponibili. Checkpoint quarti epoca, finale fissato per evaluation.
  Ogni braccio passa smoke2update prima del training reale, W&B per tutti.
- Diagnostiche: mossa ufficialeCPU su prefisso deterministico>=8per gioco,
  coverageSF e scelte entro50cp solo dove score disponibile; nessun regret
  inventato fuori supporto. Non sono gate di forza. Evaluation tutti finali
  con base/L1-L3 e allpairs,128aperture seed9001/9002,4.608partite.
- Budget aperture verificato PRIMA degli esiti:32coorti escluse,242aperture
  validation mai usate,114dopo pilot. Conferma256interamente nuova impossibile
  col libro residuo: eventuale scalata20k/conferma richiedono piano esplicito
  separato; nessun riuso silenzioso o accesso test. Nessuna promozione dal pilot.
- Avvio durevole previsto: `WANDB_RUN_GROUP=stockfish-policy-v1 uv run --locked
  python scripts/run_job.py start --out data2/jobs/stockfish_policy_v1
  --log data2/logs/stockfish-policy-v1-cycle.log -- python -m posttrain.stockfish_policy_cycle`.
  Log evaluation separato `data2/logs/stockfish-policy-v1-validation.log`.

- Stockfish policy v1: dataset pronto {'train': 5000, 'validation': 128} giochi, {'train': 622542, 'validation': 15625} target; solo train hash per training, test escluso.

- Stockfish policy v1 played: training completo, 625 update. Nessuna forza ancora misurata.

- Stockfish policy v1 best: training completo, 625 update. Nessuna forza ancora misurata.

- Stockfish policy v1 soft: training completo, 625 update. Nessuna forza ancora misurata.

### Pilot Stockfish: training completi, evaluation attiva

- Tutti e tre i training reali completano625update su622.542target; durate
  training/diagnostiche (esclusi setup/upload)50,37s played,52,87s best,51,87s soft.
  Export ufficiali validati; checkpoint finali fissati, nessuna scelta posthoc.
- NLL sulle128partite PAWN diagnostiche3,57713 ->3,42887played/3,48686best/
  3,41414soft. Questo misura adattamento alla sorgente, non ritenzione generale.
  Su128prefissi diagnostici con inferenzaCPU ufficiale, scelte valutate entro50cp:
  base49/128; played52/128,best50/128,soft52/128. Score ignoto fuori supporto,
  coverage finale75/128,74/128,75/128; non sono stime di forza o trasferimento robusto.
- Nuova misura separata sul replay originale9.581token: baseNLL2,410233,
  played2,486410,best2,457844,soft2,520806. Drift misurato nonostanteKL0,1;
  nessuna soglia o parametro modificato. Il piano prevede comunque le partite
  perché la NLL non determina da sola il risultato di gioco. Artefatto
  `stockfish_policy_v1_cycle/original_replay_retention.json`.
- Audit API completato dopo indicizzazione remota: tre run training `finished`,
  tutte625loss per braccio esattamente uguali ai log locali; smoke `finished`
  con2loss ciascuno. `training_remote_audit.json`, `smoke_remote_audit.json`.
  Una prima interrogazione anticipata non superava l'assert sui dati remoti;
  la rilettura completa verifica tutti i valori, senza modificare i training.
- Audit target `posttrain/audit_pawn_targets.py`:49,61%azioni train giocate
  inferiori al massimoSFannotato,53,48%differenti dal targetargmax includendo
  pari merito; regret interno medio17,37cp, probabilità massima targetsoft
  media0,36815/entropia1,40476nats. Solo datiSF1024, non qualità certificata.
- Preflight e input immutati;98test passati. Report d'avvio e limiti
  `data2/results/stockfish_policy_v1_cycle/PREFLIGHT.md`. Analisi W&B distinta
  `analy-976b08568cad29ed` archivia diagnostiche/audit/piano. Evaluation su
 128nuoveaperture attiva, processi effettivi verificati; nessun risultato finale
  ancora disponibile al momento di questa nota. Base riferimento, test intatto.

- Stockfish policy v1 pilot completo: tre bracci e4608partite previste concluse. Report `/data2/ccamolese/chessLLM/results/stockfish_policy_v1_validation/summary.json`; nessuna promozione automatica o scalata.

### Esito finale Stockfish policy v1 — nessuna promozione dal pilot

- Job exit0 in1.059,62s,4.608partite complete su128nuoveaperture validation,
  256perlivello/modello e per coppia. BaseP0,075521; played0,098958;
  best0,079427; soft0,084635. DeltaP/IC95% appaiato: played+0,023438
  [+0,003906;+0,042969]; best+0,003906[-0,014974;+0,022135];
  soft+0,009115[-0,008464;+0,026709]. IC nominali non corretti per molteplicità.
- Controbase: played19V/220P/17S,score0,503906 IC[0,482422;0,525391];
  best18/222/16,score0,503906 IC[0,482422;0,527344];
  soft15/229/12,score0,505859 IC[0,488281;0,523438]. Nessun vantaggio
  diretto dimostrato. Ripetizioni213/213/222su256partite rispettivamente.
- PlayedL1/L2/L3=0,195313/0,062500/0,039063;
  base0,132813/0,068359/0,025391: guadagno motore guidato daL1/L3,
  non miglioramento uniforme. Played-best deltaP+1,95pp IC[+0,20;+3,78];
  played-soft+1,43pp IC[-0,33;+3,13], confronti esplorativi senza correzione.
- Decisione del piano: pilot completo, nessuna promozione o scalata automatica.
  Played candidato sperimentale promettente perA, richiede conferma indipendente.
  Soft/best non dimostrano di migliorare il cloning in questo setup; non
  generalizzare a tutti i budget/temperature o alla qualità Stockfish in assoluto.
- Tutti4run evaluation W&B finished viaAPI, P/score diretti uguali ai JSON;
  input/sorgenti/pesi base preservati. Audit `stockfish_policy_v1_validation/remote_audit.json`.
  Report finale `data2/results/stockfish_policy_v1_cycle/REPORT.md`, indice
  `data2/models/stockfish_policy_v1_manifest.json`. Restano114aperturevalidation
  del libro mai usate: conferma256interamente nuova non disponibile. Test intatto.

## 2026-11-19 — Scalata autorizzata stockfish_played_100k

- Ultima richiesta sostituisce20k con100.000partite, un solo training dal
  pretrained originale; non dal vecchioA. Obiettivo identico al braccioA:
  CE played su vocabolario completo +0,1KLforwardbase, LR1e-5,batch8,1epoca,
  AdamWdecay0,clip1,float32. Nessun B/C o nuovo RL. Piano fissato prima dei
  dati aggiunti `data2/results/stockfish_played_100k_plan.json`.
- Dataset PAWN nodes_1024, revisione originale7836c4977e5cb878c0d50d559d9662bdf0004598.
  Prime5000storie pilot mantenute con stessi ID normalizzati e ordine dati;
  dedup storiecomplete/cap32per apertura e hash locale SOLOtrain.
  Lettura di sole colonne mosse/metadati, non di scoreMultiPV inutilizzati.
  Al massimo3shard train fissati conSHA, circa1,89GB totali dei quali primo
  già in cache. Nessun download integrale, nessun nuovo labeling.
- Verifica tutte le mosse della partita sorgente prima di troncare SOLOa
  destra255mosse+BOS. Prefisso8plies normalizzato anche per alias arrocco
  PRIMA del calcolo split. Nuovo development256partite di aperture train
  riservate perhash%101, escluse tutte le aperture delle prime5000pilot e
  interamente escluse dal training: solo diagnostica, non selezione checkpoint.
- Ordine a blocchi annidati0–5k/5–20k/20–50k/50–100k: shuffle con RNGcontinuo
  seed20261205, optimizer continuo, ogni gioco visto una volta. Primo blocco
  identico all'ordine pilot per confronto diretto del checkpoint5k. Checkpoint
  625/2500/6250/12500update (5k/20k/50k/100k); SOLO finale100k in conferma.
  Verifica bitwise/L2 con vecchioA al5k, senza fingere uguaglianza prima deltest.
- A ogni checkpoint: NLL e legalità rawtop3 replay originale/development,
  scelta greedy CPU e flip vsbase su prefissi development fissati, deltaL2
  pesi. None indica fallback, quindi flip è della scelta greedy/None, non
  dell'azione casuale ambientale. Nessun tuning/earlyselection sui proxy;
  stop soltanto per errori tecnici/nonfiniti.
- Conferma riservata PRIMA delrun:33coorti escluse e tutte114aperture nuove
  fissate nel piano, seed9101,228partite/livello/modello eper coppia;
  base+vecchioA5k+finale100k,2736partite complessive. TaskA e proxyB locale
  separati, IC95%nominali dichiarati senza pretesa familywise o Elo torneo.
  Nessun riuso delle114 per scegliere checkpoint. Dopo non rimangono aperture
  del libro validation mai usate; nessun test o scalata250k automatica.
- 103test passati, log `data2/logs/tests-stockfish-played-100k.log`: equivalenza
  loss/gradienti played con il pilot, padding, epoch annidata senza duplicati,
  primi5000batch identici, conversioneID/mosse e split arrocco normalizzato.
  GPU1 scelta per memoria libera; altri job GPU osservati e lasciati intatti.
- Copia locale vecchioA validata indipendentemente dal100k in
  `data2/submissions/stockfish_played_5k_candidate/`, readiness conSHA e
  indicazione sperimentale nonconfermato. Conservata anche copia precedente
  conservativa; nessun invio o scelta definitiva. Per dry-run end-to-end
  serve ancora write-up personale>=100parole, come richiesto da submit.py.
- Comando durevole: `WANDB_RUN_GROUP=stockfish-played-100k uv run --locked
  python scripts/run_job.py start --out data2/jobs/stockfish_played_100k
  --log data2/logs/stockfish-played-100k-cycle.log -- python -m posttrain.stockfish_played_100k`.
  Dataset/checkpoint/log/manifest in data2, W&B per collection/smoke/training/evaluation.

- Avvio reale verificato: job `data2/jobs/stockfish_played_100k/job.json`
  running, processo figlio3622471 presente, fase preparation. Collection W&B
  live `colle-5096aed970e8e011`. Ultimo progresso osservato25.000/100.000giochi
  train e206/256development; non è avanzamento del training. Hash del piano,
  sorgenti/input e pesi vecchi ricontrollati; codice ufficiale e diff whitespace
  preservati. Il ciclo prosegue con smoke, unico training e unica conferma
  già fissati, oppure si ferma a errore tecnico senza cambiare filtri/budget.

- Stockfish played100k: dataset completato {'train': 100000, 'development': 256} giochi, {'train': 12556977, 'development': 32341} target; prime5000storie pilot preservate e development train disgiunto perapertura.

- Stockfish played100k: training concluso, finale100k congelato; nessun checkpoint intermedio selezionato. Avvio unica conferma114aperture.

- Stockfish played100k: conferma conclusa2736partite, endpoint {'played5k': {'TaskA_nominal95': False, 'TaskB_base_proxy_nominal95': False}, 'played100k': {'TaskA_nominal95': False, 'TaskB_base_proxy_nominal95': False}}. Nessuna ulteriore scalata/submission automatica. Report `/data2/ccamolese/chessLLM/results/stockfish_played_100k_confirmation/summary.json`.

### Risultati finali stockfish_played_100k

- Job exit0 in1.609,67s (26,83min),100.000giochi/12.556.977targettrain,
  256giochi/32.341targetdevelopment disgiunti perapertura;12.500update.
  Training e diagnostiche645,12s, esclusi setup/upload/preparazione/conferma.
- Conferma114aperture riservate,2.736partite complete. Pbase0,081140;
  vecchio5k0,096491,delta+0,015351 IC95%[-0,002924;+0,034357];
  100k0,092836,delta+0,011696 IC[-0,005117;+0,029971]. EndpointA non
  confermato perentrambi. Intervalli nominali perendpoint, non familywise.
- Dirette5k-base18V/192P/18S,0,500000 IC[0,473684;0,526316];
  100k-base16/189/23,0,484649 IC[0,458333;0,513158]. ProxyB non confermato.
  100k-5k22/192/14,0,517544 IC[0,493421;0,541667]. DeltaP100k-5k
  -0,003655 IC[-0,025585;+0,018275], nessuna superiorità/regressione provata.
- NLL originale a5k/20k/50k/100k=2,486410/2,530303/2,555868/2,573250,
  base2,410233. NLLdevelopment cala3,41537->3,29498; maggiore adattamento
  alla fonte e maggiore drift sul replay, nessuna causa di forza dimostrata.
  Flip greedy/None su256prefissi21,88%->31,64%; deltaL2 finale2,035%.
- Checkpoint5k non bitwise identico al vecchioA pur con stesso ordinebatch:
  differenza assolutaL2 0,000184707; NLL vicina entro~6e-9. Non inventare
  identità storica: in conferma usato vecchioA originale congelato.
- Decisione: nessuna promozione, scalata250k o scelta retrospettiva degli
  intermedi; il guadagno puntuale non cresce con20volte i dati. Vecchio5k
  rimane promettente nel punto stimato ma il pilot non è confermato.
  Test intatto;0aperture validation del libro mai usate dopo questa conferma.
- Report `data2/results/stockfish_played_100k_cycle/REPORT.md`, indice
  `data2/models/stockfish_played_100k_manifest.json`. Nessun nuovo training
  o invio eseguito durante questo controllo.
- Chiusura verificata: tutti3run conferma W&B finished, P/score diretti uguali
  ai JSON; training/smoke finished con12.500/2loss identiche ai log locali.
  Lista114aperture identica al piano, sorgenti/input/base/vecchioA invariati
  viaSHA256; nessun processo delciclo rimasto. `remote_audit.json` nella
  directory delciclo. Diff whitespace pulito e moduli ufficiali intatti.

## 2026-11-19 — Distillazione Stockfish contro L1–L3 autorizzata

- Nuova richiesta: interrompere scaling PAWN; un pilot di dimostrazioni
  complete Stockfish contro gli avversari ufficiali. Un solo candidato dal
  base, controllo vecchio played5k congelato. Niente DAgger/on-policy ChessGPT,
  nuovo RL o replay-mixture in questo esperimento.
- Piano fissato prima della nuova coorte e dei run:
  `data2/results/stockfish_opponent_distillation_v1_plan.json`.
  Codice nuovo `posttrain/opponent_distillation.py` e `external_openings.py`;
  package, libro, inferenza e script ufficiali non modificati.
- Prerequisito rigido: congelare 256 aperture esterne + 2 smoke prima di
  raccolta/training. Fonte: prime 8 UCI da shard PAWN train/nodes_1024
  data-00002-of-00321, revisione 7836c4977e5cb878c0d50d559d9662bdf0004598,
  solo colonne UCI/global_game_index, senza esiti o valutazioni. Hash locale
  validation; esclusi TUTTI i prefissi e stati FEN4 di apertura del libro
  pubblico e delle vecchie diagnostiche replay/fullgame/Elite/PAWN.
  Esclusione strutturale del libro anche per righe indicizzate test, senza
  valutare modelli, partite o punteggi test. Stop se quote insufficienti,
  senza rilassare esclusioni. Fonte PAWN Thomas Schweich, CC BY4.0.
- Nuova metrica P_external = media L1–L3 su aperture esterne PAWN:
  dichiaratamente diversa dal Task A sul libro ufficiale. Prefissi UCI
  ricostruiti, nessun contesto inventato da FEN. Non è garanzia di stati mai
  visti nel pretraining o assenza di trasposizioni successive.
- Dimostrazioni: 10.000 partite su 5.000 aperture train del libro, una coppia
  di colori per apertura/livello; livelli ciclici L1/L2/L3, 3.334/3.334/3.332
  incontri totali. Prime 128 coppie development (256 giochi), restanti 9.744
  train (3.248 per livello), disgiunte per apertura. Stockfish locale congelato,
  5.000 nodi per scelta, Threads1/Hash32, intera storia UCI. Ledger con ply,
  mossa, nodi/profondità/score quando disponibili. Chiusura UCI esplicita per
  chunk da 8 giochi prima di restituire i risultati ai worker.
- Target CE SOLO turni esperti effettivi dopo gli 8 ply forzati; contesto
  completo incluse mosse dell'avversario. KL forward base 0,1 su TUTTE le
  posizioni valide (non CE di imitazione dell'avversario). LR1e-5, batch8,
  AdamW senza decay, clip1, float32, una epoca dal base, finale fissato.
  1.218 update attesi vs 625 vecchio5k: è confronto di metodi combinati,
  non ablation pura a token/update identici; conteggio target esperti salvato.
- Diagnostiche a metà/finale: NLL e legalità replay originale, CE esperto
  development. Nessun tuning o checkpoint alternativo dopo gli esiti.
  Prima dei run reali, identità su 2 aperture esterne con due copie base
  (score motore identico e diretto0,5), raccolta16giochi e smoke2update.
- Valutazione finale su 256 aperture esterne, base/played5k/opponent_sft,
  colori appaiati e allpairs: 4.608 motore + 1.536 dirette = 6.144 incontri.
  Riportare L1–L3, P_external, delta e CI95% nominali, proxyB contro base;
  nessuna equivalenza al libro, conversione voto o Elo torneo. Nessuna
  promozione, nuova ablation o submission automatica dal solo pilot esterno.
- 108 test passati: maschere esperto/libro/avversario entrambi i colori,
  allineamento ledger, padding, gradiente della sola CE sulle sole azioni
  esperte, esclusione aperture per storia e stato. La KL intenzionalmente
  interessa anche i turni avversari. Log `data2/logs/tests-opponent-distillation-v1.log`.
- Comando durevole: `WANDB_RUN_GROUP=stockfish-opponent-distillation-v1
  uv run --locked python scripts/run_job.py start
  --out data2/jobs/stockfish_opponent_distillation_v1
  --log data2/logs/stockfish-opponent-distillation-v1.log
  -- python -m posttrain.opponent_distillation`.
  Tutti i dati, pesi e log in data2; W&B per coorte/collection/training/evaluation.

- Opponent distillation: nuova coorte256aperture esterne congelata prima dei dati/training; P_external non equivalente al libro ufficiale.

### Coorte esterna e smoke verificati; raccolta reale attiva

- Prerequisito superato prima di nuova raccolta/training: 256 aperture esterne
  scientifiche + 2 smoke da 2.712 righe PAWN esaminate. Esclusioni strutturali:
  31.897 storie e 23.045 stati FEN4 distinti del libro/vecchie diagnostiche.
  Coorte `data2/results/stockfish_opponent_external_cohort_v1/openings.json`,
  SHA256 79ce232b569c200de10896e5c8bdff5c77e04f66fe3c13aa1e3b6e7ec42b7296;
  archivio W&B concluso. Limiti di distribuzione dichiarati, non Task A ufficiale.
- Identità evaluator esterno passata: due copie base con score motore identico
  e diretto accoppiato0,5. Raccolta smoke16partite/418decisioni esperte e
  trainer smoke2update conclusi con export ufficiale validato. Sono prove
  tecniche, non risultati di forza. Cinque run preflight/smoke finished viaAPI,
  entrambe le loss dello smoke presenti; audit `smoke_remote_audit.json` nel ciclo.
- Sorgenti/input/base/vecchio5k immutati viaSHA. Job durevole running,
  processo figlio3633247 verificato, fase expert_collection. Ultimo progresso
  osservato49/1250chunk da8partite, cioè392/10.000partite concluse dai worker.
  Il contatore progressbar riguarda i chunk, non 49singolepartite.
  Nessun training scientifico nuovo avviato o risultato di forza disponibile.
- Il ciclo prosegue autonomamente con le sole fasi del piano o si ferma a
  errore tecnico; nessuna modifica di soglie, dati, obiettivo o budget dopo
  gli esiti. Test e pesi precedenti preservati, nessuna submission.

- Opponent distillation:10000partite complete,9744train/256development; decisioni supervisionate {'development': 7576, 'train': 282028}.

- Opponent distillation: training concluso, finale congelato; avvio confronto esterno conbase/played5k. Nessuna prova su libro/test.

- Opponent distillation: ciclo concluso,6144partite esterne; nessuna scalata/replay-ablation/submission automatica. Decisione e limiti nel ciclo.

### Risultati finali opponent distillation su coorte esterna

- Ciclo exit0 in3.575,85s (59,60min),6.144partite esterne su256aperture;
  512perlivello/modello e coppia. P_external base0,076172,played5k0,082031,
  opponent_sft0,070964. Nuovo-base delta-0,005208 IC95%[-0,017253;+0,006185];
  vecchio5k-base+0,005859 IC[-0,006836;+0,018880]. Nessun miglioramento
  dimostrato controL1–L3; non interpretare come TaskA sul libro ufficiale.
- Nuovo-base54V/424P/34S,score0,519531 IC[0,502930;0,537109],412ripetizioni
  su512: segnale favorevole locale nominale, non Elo torneo/conferma replicata.
  Nuovo-5k45/433/34,0,510742 IC[0,494141;0,527344]; deltaP_external
  -0,011068 IC[-0,024740;+0,002604]. Nessun vantaggio dimostrato sul5k.
- Dataset9.744train/256development;282.028target esperti train/7.576development.
  Training1.218update in18,23s incluse diagnostiche, esclusi setup/upload.
  NLL replay2,410233->2,439725a609->2,451397finale, CE esperto development
  finale2,842455. Drift minore del vecchio5k ma non prova forza/forgetting generale.
  Legalità top3 motore base96,89%,5k97,36%,nuovo96,31%, su storie diverse.
- Nessuna promozione generale; conservato nuovo candidato per segnale locale
  controbase, vecchio5k comparatore e opzione competitiva provvisoria. Nessuna
  ablation replay, nuova raccolta, selezione intermedia o submission avviata.
- Report `data2/results/stockfish_opponent_distillation_v1_cycle/REPORT.md`,
  indice `data2/models/stockfish_opponent_distillation_v1_manifest.json`.
  Distinzione P_external/libro e limiti nominali/multipli espliciti. Test intatto.
- Verifica finale API: collection e tre evaluation finished, P_external/score
  diretti identici ai JSON; training finished con tutte1.218loss uguali ai log.
  Coorte effettiva identica alla lista congelata; SHA di sorgenti/input/base/
  vecchio5k preservati. Audit `remote_audit.json` nel ciclo. Nessun processo
  residuo del ciclo; diff whitespace pulito e codice ufficiale invariato.

## 2026-11-19 — Conferma indipendente Opponent SFT sul pool locale

- Richiesta utente: eseguire prima la sola Fase1, senza training. Congelati
  Opponent SFT finale, base originale, Played5k finale, Elite conservativo
  `lr1e5_kl01/epoch1` originale ed Expert-v3 pool step053. Nessuna selezione
  di repliche o checkpoint alternativi. SHA nel piano
  `data2/results/opponent_pool_confirmation_v1_plan.json`.
- Nuovo `posttrain/opponent_pool_confirmation.py`: prepara256nuove aperture
  PAWN esterne, dalla stessa revisione/shard del precedente esperimento;
  carica solo UCI e indice, senza score/esiti. Esclude storie e stati iniziali
  del libro pubblico intero, vecchie258aperture esterne e input train/dev
  locali dichiarati. Hash validation, contesto completo8plies; nessuna garanzia
  sul pretraining sconosciuto o sulle trasposizioni successive.
- Protocollo fissato prima delle partite: cinque modelli, tutte10coppie,
  256aperture per coppia con colori scambiati,5.120partite. Solo proxy TaskB,
  nessuna partita L1–L3 e nessuna stima del TaskA ufficiale. Runner e inferenza
  ufficiali invariati. Base scientificamente riferimento.
- Endpoint1: score Opponent SFT contro base; endpoint2: differenza appaiata
  fra Opponent SFT e base contro gli stessi tre avversari Played5k/Elite/pool.
  Successo congiunto solo con limite inferiore IC95% diretto>0,5 e guadagno
  sul pool comune>0. Riportare anche gli esiti separati e le repliche parziali.
  Bootstrap4.000blocchi apertura conserva colori e avversari insieme; seed
  20261208. Elo locale secondario,500bootstrap, base ancorato1000, non torneo.
- Nessuna selezione intermedia, training misto automatico, modifica dei pesi,
  submission o uso del test. Tracking W&B live gruppo `opponent-pool-confirmation-v1`.
- Quattro nuovi test verificano orientamento dei punteggi, appaiamento colori,
  rifiuto partite mancanti/duplicate e distinzione fra replica diretta e
  trasferimento al pool. Preparazione coorte/evaluation ancora da avviare
  al momento di questa annotazione; nessun nuovo risultato disponibile.

- Coorte congelata e auditata:256aperture nuove dopo5.389righe sorgente;
  esclusioni47.692storie e33.466stati iniziali. SHA coorte/piano/modelli in
  `data2/results/opponent_pool_confirmation_v1/frozen.json`; snapshot sorgenti
  nella stessa directory. W&B preparazione `analy-5a46dc9e3c40aaf8` concluso.
-112test passati, diff whitespace pulito e codice ufficiale invariato.
  Avviato job durevole:
  `WANDB_RUN_GROUP=opponent-pool-confirmation-v1 uv run --locked python scripts/run_job.py start --out data2/jobs/opponent_pool_confirmation_v1 --log data2/logs/opponent-pool-confirmation-v1.log -- python -m posttrain.opponent_pool_confirmation evaluate`.
  Stato/exitcode in `data2/jobs/opponent_pool_confirmation_v1/job.json`,
  avanzamento effettivo in `data2/results/opponent_pool_confirmation_v1/status.json`.
  Nessun risultato finale al momento dell'avvio. La sequenza termina con
  report e decisione; non avvia la Fase2.

- Conferma pool Opponent SFT conclusa: `not_confirmed_local_pool`, diretto 0.480469, guadagno pool comune +0.000977. Report `/data2/ccamolese/chessLLM/results/opponent_pool_confirmation_v1/REPORT.md`. Nessun training/test/submission.

### Risultati della conferma pool Opponent SFT

-256nuoveaperture,5.120partite concluse exit0 in154,37s. Controbase
  Opponent SFT37V/418P/57S,score48,05%,IC95%[46,29%;49,81%]. Il precedente
  51,95% non si replica; IC nominalmente sfavorevole in questa coorte, senza
  estendere la regressione a tutte le distribuzioni o al torneo del corso.
- Contro i tre avversari comuni: candidato50,651%,base50,553%; delta
  +0,0977pp IC95%[-1,3672;+1,4974]pp. Nessun trasferimento dimostrato.
  Diretti: Played5k51,56%,Elite50,39%,Expert-v3 pool50,00%; tutti i relativi
  IC includono50%. Elo locale994,98 IC[985,94;1003,19], base ancorato1000.
- Decisione predefinita `not_confirmed_local_pool`, nessun vincitore alternativo
  selezionato, nessun nuovo training. Il TaskA non è stato rivalutato. Base
  resta riferimento; non avviare automaticamente distillazione mista.
- Report `data2/results/opponent_pool_confirmation_v1/REPORT.md`; statistiche
  e partite nella stessa directory.112test passati, audit integrale di storie
  e terminalità; SHA input/sorgenti/pesi ancora conformi al piano congelato.

- Verifica API W&B finale: preparazione/evaluation finished, metriche e decisione
  uguali ai JSON. Prima lettura precedente alla disponibilità del summary;
  ricontrollo usa chiavi appiattite dal server, nessun dato modificato. Audit
  `opponent_pool_confirmation_v1/remote_audit.json`.

## 2026-11-22 — Nuova macchina (babycluster, RTX 5090) e cambio di strategia

**Contesto ambiente (misurato).** Il repository è stato copiato su una nuova
macchina: 24 core, 62 GB RAM (circa 16 GB liberi: altri progetti usano la GPU,
16 GB su 32 GB). `/data2` non esiste qui e i dati/risultati precedenti NON sono
disponibili: restano solo i numeri scritti in questo diario.
- `data2 -> /mnt/c/chessLLM_data2` (la partizione root ha solo ~1,5 GB liberi).
- torch 2.5.1+cu121 non supporta la RTX 5090 (sm_120). Nuovo `.venv` locale
  (Python 3.12) che eredita torch 2.7.1+cu128 da
  `~/Claudio/vlsa-aegis-cvpr/.sam3_venv` via file `.pth`; installati
  `chess==1.11.2`, wandb, pyarrow, cryptography. `pyproject.toml`/`uv.lock`
  non modificati: usare `.venv/bin/python` direttamente, non `uv run --locked`.
- W&B: login su api.forge.coreweave.com, entity
  `claudiocamolese-politecnico-di-torino`, progetto `chess-llm`.
- Stockfish non installato: il download di un binario esterno è stato
  bloccato dal sistema di permessi. Teacher alternativo: ricerca alpha-beta
  con la stessa funzione di valutazione del motore ufficiale.

**Diagnosi dei fallimenti precedenti (ipotesi, basata sul diario).**
1. Budget di aggiornamento troppo piccoli: quasi tutti i run usano LR 1e-5,
   batch 8, ~300–12.500 update e KL verso il base con peso 0,1–1. Le variazioni
   L2 dei pesi riportate sono 0,2%–2%: il modello quasi non cambia, quindi i
   confronti finiscono a parità. Il riferimento del professore (RL, 27 min)
   arriva a L1/L2/L3 = 0,315/0,175/0,100.
2. Target non allineati al compito: imitazione di umani/Stockfish su partite
   fuori distribuzione (PAWN, Lichess) invece che sugli stati visitati dal
   modello contro il motore ufficiale.
3. Molto tempo speso in protocolli di conferma su differenze minime.

**Misure nuove (engine vs engine, 8 aperture x 2 colori, diagnostica).**
L3 vs L1 0,844; L3 vs L2 0,594; L2 vs L1 0,719; L4 vs L3 0,781.
Tempo per partita: L1/L2 < 1 s, L3 ~4 s, L4 ~35 s. Script `posttrain/bench_engines.py`.
Quindi un modello che imita bene una ricerca di profondità 3 batterebbe
nettamente L1/L2.

**Baseline dev su questa macchina (official evaluate.py, seed 777, 100
aperture x 2 colori, livelli 1–3, 600 partite).** L1 0,152 (6V/49P/145S),
L2 0,058, L3 0,040, P = 0,083. Legali entro top3 97,20%, fallback 2,80%.
File `data2/results/dev/base_s777.json`. Le aperture dei seed 777 (100),
4242 (200) e 9001 (200) sono escluse dalla raccolta dati (`DEV_SEEDS`).

**Nuovo metodo: DAgger con teacher di ricerca** — `posttrain/dagger.py`.
- Raccolta: lo studente gioca greedy con la regola ufficiale (top3 + fallback)
  contro L1/L2/L3 e contro il base. A ogni turno dello studente il teacher
  (alpha-beta profondità 3 + quiescenza, valutazione del motore; una mossa che
  ripete una posizione o arriva a 50 mosse vale 0 = patta) dà il target. Con
  probabilità beta si gioca la mossa del teacher. Le mosse del motore avversario
  sono target ausiliari.
- Training: CE teacher + 0,3 CE mosse motore + 0,2 legalità (-log somma p
  legali) + 0,05 KL(base||modello); LR 1e-4, AdamW, cosine, batch 32 partite.
- Smoke: 36 partite in 16 s; training smoke 10 step, export validato dai
  controlli ufficiali. Accordo top1 base-teacher ~32% sul campione smoke.
- Round 0 avviato: 3000 partite, avversari 1,2,3,base, beta 0,2.
  Log `data2/logs/dagger_v1_r0_collect.log`, dati `data2/datasets/dagger_v1/r0.pkl`.

### DAgger round 1 (hard teacher target): no gain — 2026-11-23

- Raccolta r0: 3000 partite in 842 s (studente base, beta 0,2). Score dello
  studente nei rollout: L1 0,226, L2 0,095, L3 0,046, vs base 0,642 (quest'ultimo
  include le mosse del teacher giocate con beta).
- Training dal base, 4 epoche, batch 32 partite (376 step):
  - lr 1e-4: dev seed777 L1/L2/L3 0,1625/0,060/0,0325, P 0,085; diretto vs base
    0,465 (17V/152P/31S). Run W&B `dagger-v1-r1-lr1e-4`, `eval-dg1_r1_lr1e-4-s777`.
  - lr 3e-4: 0,1225/0,075/0,015, P 0,071; diretto 0,4425.
  - Accordo train col teacher ~47–50%. Nessun miglioramento: imitare la sola
    mossa migliore del teacher non corregge gli errori, in linea con i cicli
    precedenti.
- Bug corretto: `posttrain/dev_eval.py` senza guardia `__main__` rilanciava la
  valutazione in ogni worker spawn (processi a cascata). Fermato solo il mio
  processo; le run GPU degli altri progetti non sono state toccate.

### Analisi degli errori del base (dev seed777, misurato)

- Tutte le patte sono ripetizioni triple; tutte le sconfitte sono matti (~ply 60).
- Contro L1, 193/200 partite arrivano a un deficit materiale >= 3 pedoni;
  mediana della prima volta al ply 28. Causa principale: errori tattici presto.

### Nuovo target: prior del base x exp(Q/tau)

- `root_q` in `posttrain/dagger.py`: valore di ogni mossa legale con ricerca
  di profondità d (valutazione del motore + quiescenza), ripetizione = 0,
  matto = MATE, valori tagliati a best-800. Target studente:
  p_t(a) ∝ p_base(a)·exp(Q(a)/tau) sulle mosse legali (`--soft --tau`).
  È la soluzione di max E[Q] - tau·KL(pi||base): elimina gli errori ma
  mantiene le preferenze del base (aperture, rappresentazione).
- Oracolo diagnostico `posttrain/oracle_q.py` (gioca argmax_legal di
  log p_base + Q/tau; NON è un modello consegnabile), 30 aperture seed777 x
  2 colori per livello:
  - d=2, tau=100: L1 0,708, L2 0,442, L3 0,367, P 0,506.
  - d=2, tau=30: L1 0,875, L2 0,650, L3 0,375, P 0,633.
  Il target vale molto più del base (P 0,083); la domanda è se lo studente
  da 1M parametri riesce ad approssimarlo.
- Raccolta qdagger r0 avviata: 4000 partite, d=2, beta 0,2, avversari 1,2,3,base.
  `data2/datasets/qdagger_v1/r0.pkl`, log `data2/logs/qdagger_v1_r0_collect.log`.

### qdagger round 1: primo guadagno reale (dev seed777, 600 partite + 200 dirette)

- Training dal base su r0 (4000 partite), lr 1e-4, 4 epoche (500 step), `--soft`:
  - tau 100: L1 0,225, L2 0,1025, L3 0,040, **P 0,1225** (base 0,083); legali
    top3 98,14%; diretto vs base 0,4925 (18V/161P/21S).
  - tau 30: L1 0,240, L2 0,0825, L3 0,0425, **P 0,1217**; diretto 0,4925.
  - Modelli `data2/checkpoints/qdagger_v1/r1_tau{100,30}`; W&B gruppo `qdagger-v1`.
- Con 200 partite per livello l'errore standard è ~0,02–0,03 per livello;
  il guadagno L1 (+0,07/0,09) è oltre questo rumore, L2/L3 meno.
- Avviato ciclo automatico `scripts/qdagger_cycle.sh 1 4` (tau 30, 4000
  partite/round, d=2, training dal base su tutti i dati aggregati, eval dev).
  Log `data2/logs/qdagger_v1_cycle.log`.

### qdagger v1 round 2–3 e ablation di fitting (2026-11-23, notte)

- Ciclo v1 (tau 30, lr 1e-4, 4 epoche, dati aggregati dal base):
  r2 P 0,1275 (L1 0,220, L2 0,1025, L3 0,060), diretto 0,4675;
  r3 P 0,1208 (0,2025/0,105/0,055), diretto 0,5075. Plateau: fermato prima del round 3.
- Audit errori `posttrain/blunder_audit.py` (mossa greedy ufficiale con
  Q_d2 <= best-200 cp; 600 posizioni casuali):
  | modello | train (r1.pkl) | nuove (partite dev) |
  | base | 15,3% | 15,3% |
  | r2 (lr1e-4, 4 ep) | 11,5% | 12,8% |
  | A lr3e-4 8 ep | 6,7% | 11,8% |
  | B lr1e-4 16 ep | 7,0% | 12,0% |
  | C lr3e-4 8 ep + blunder loss 1,0 | 5,0% | 11,0% |
  Interpretazione: con più update il fit sul train migliora molto, ma la
  generalizzazione poco: servono molti più dati (posizioni etichettate).
- Nuova loss `--w_bl`: -log(1 - somma p delle mosse con Q <= best-`bl_margin`).
- Ablation C su dev seed777: **L1 0,2375, L2 0,135, L3 0,070, P 0,1475**,
  diretto vs base 0,4875 (15V/165P/20S). Migliore finora.
  `data2/checkpoints/qdagger_v1/abl_C_lr3e-4_e8_bl1`.
- Modifiche: `make_batch` sparso costruito su GPU; `--label_both` etichetta
  con Q anche i turni dell'avversario (posizioni in più a costo minore di
  nuove partite).
- Avviato ciclo v2 `scripts/qdagger_cycle.sh qd2 0 5` dallo studente C:
  4000 partite/round con label_both, tau 30, lr 3e-4, 8 epoche, w_bl 1,0,
  dati v1 r0–r2 inclusi. Log `data2/logs/qd2_cycle.log`.

### Origine delle patte contro il motore (misurato, dev seed777)

- Base, patte per ripetizione con materiale finale dal punto di vista del modello:
  L1 45 sotto / 3 pari / 1 sopra; L2 17/6/0; L3 14/2/0.
- Ablation C: L1 60/18/5 (83 patte, solo 6 vittorie su 200); L2 40/9/1; L3 24/3/1.
- Interpretazione: il motore ignora le ripetizioni e la sua mossa dipende solo
  dalla posizione (non dalla storia). Quando vince può entrare in un ciclo e
  concedere la patta. Il guadagno di score finora viene soprattutto da più
  patte, non da più vittorie.
- `root_q2` (`--qversion 2`): per ogni nostra mossa calcola la risposta migliore
  del motore secondo la sua valutazione (quiescenza, senza conoscenza delle
  ripetizioni); se quella risposta ripete una posizione il valore per noi è 0.
  Costo 0,029 s/posizione (vs 0,049 di root_q d=2). Oracolo d=2 tau 30, 30
  aperture: L1 0,858, L2 0,675, L3 0,383, P 0,639 (root_q: 0,633): uguale per
  l'oracolo, che raramente è in svantaggio. Da usare nei round successivi.

### qdagger v2 round 1–2 (2026-11-23, 01:00–01:48)

- r0 raccolta (studente C, label_both, 4000 partite, 1091 s): rollout L1 0,294,
  L2 0,1265, L3 0,0775, vs base 0,5985 (con beta 0,2).
- qd2_r1 (dati v1 r0–r2 + qd2 r0): L1 0,2175, L2 0,1075, L3 0,0675, P 0,1308;
  diretto vs base 0,525 (25V/160P/15S).
- qd2_r2 (+ qd2 r1): **L1 0,265, L2 0,0975, L3 0,0675, P 0,1433; diretto vs
  base 0,535 (29V/156P/15S)**. Miglior equilibrio fra i due obiettivi finora.
  `data2/checkpoints/qd2/r2`.
- Rumore dev: SE ~0,025 per livello, ~0,014 su P; C (0,1475) e qd2_r2 (0,1433)
  non sono distinguibili su questo set.
- Ciclo fermato prima del round 2 per liberare la CPU.

### Self-play etichettato (nuova fonte di dati)

- `--opponents self`: lo studente gioca contro se stesso (greedy ufficiale,
  10% mosse campionate da softmax sulle legali per diversità) da aperture del
  libro non riservate; Q v2 su ogni posizione (entrambi i colori). Nessuna
  mossa del motore da calcolare: costo solo di etichettatura.
- Avviato: 16000 partite, studente qd2_r2, `data2/datasets/selfplay_v1/sp1.pkl`,
  log `data2/logs/selfplay_v1_collect.log`.

### Self-play sp1: guadagno sul confronto diretto (2026-11-23, 02:00–02:40)

- sp1: 16000 partite self-play di qd2_r2 in 1673 s (~1,36M posizioni etichettate Q v2).
- Training dal base su tutto (v1 r0–r2, qd2 r0–r1, sp1 = 36k partite), lr 3e-4,
  tau 30, w_bl 1:
  - 3 epoche: L1 0,2525, L2 0,0875, L3 0,055, P 0,1317; diretto 0,5175 (23V/161P/16S).
  - 6 epoche: L1 0,2175, L2 0,1425, L3 0,070, **P 0,1433; diretto vs base 0,570
    (37V/154P/9S)**. `data2/checkpoints/sp1/all_e6`.
- Il self-play migliora il proxy torneo; P contro il motore resta ~0,14.
- Audit (partite dev di e6, 600 posizioni): errori >=200cp base 12,2%, qd2_r2
  9,2%, e6 10,0%. Deficit >=3 pedoni: e6 in 188/191/192 partite su 200
  (L1/L2/L3), mediana ply 28/20/22 — come il base.
- Ipotesi: Q a profondità 2 non vede le forchette (dopo la risposta avversaria
  la quiescenza permette al nostro lato lo "stand pat"); L2/L3 invece le vedono.
- `root_q3sel` (`--qversion 3`): profondità 3 (+quiescenza) per le 10 mosse
  migliori dello studente, Q v2 per le altre. 0,17 s/posizione nei worker
  (profondità 3 completa: 0,49 s). Argmax uguale alla profondità 3 completa nel 77,5%.
- sp2: altre 16000 partite self-play (qd2_r2, Q v2), 1917 s.
- Avviati: training `sp2/all_e6` (tutti i dati, ~52k partite) e raccolta sp3
  (8000 partite self-play di sp1/all_e6 con Q v3), log
  `data2/logs/selfplay_v1_sp3_collect.log`.

### Plateau con più self-play; underfitting sulle posizioni contro il motore (03:00–03:40)

- `sp2/all_e6` (tutti i dati, 52k partite, 6 epoche): L1 0,240, L2 0,115,
  L3 0,065, P 0,140; diretto 0,535 (27V/160P/13S). Più dati self-play d2 non aiutano P.
- Audit su posizioni contro il motore GIÀ nel training (qd2/r1.pkl): base 17,0%,
  sp1/all_e6 12,5%, sp2/all_e6 12,2% di errori >=200 cp. Con il self-play
  dominante il modello non si adatta più alle posizioni contro il motore.
  La loss scende poco (CE 2,25 -> 2,05 in 6 epoche); top1 illegale ~10%.
- Solo dati contro il motore (v1 r0–r2 + qd2 r0–r1, 20k partite):
  | run | errori train | errori nuove | L1 | L2 | L3 | P | diretto |
  | lr 1e-3, 8 ep | 7,0% | 9,2% | 0,2475 | 0,120 | 0,0725 | 0,1467 | 0,4975 |
  | lr 3e-4, 16 ep | 8,5% | 8,3% | 0,290 | 0,1025 | 0,075 | **0,1558** | 0,5175 |
  `data2/checkpoints/fit/lr3e-4_e16` è il migliore su P finora (entro il rumore di C).
- Conclusione provvisoria: i dati contro il motore + training lungo aiutano P;
  il self-play aiuta il diretto. Avviato mix: dati motore x2 + sp1 + sp2,
  lr 3e-4, 10 epoche (`data2/checkpoints/mix/eng2_sp12_e10`).

### Mix motore x2 + self-play (03:40)

- `mix/eng2_sp12_e10`: **L1 0,2425, L2 0,1375, L3 0,0925, P 0,1575; diretto
  vs base 0,540 (30V/156P/14S)**. Migliore combinazione finora (dev seed777,
  ormai usato molte volte per scegliere: serve conferma su seed 4242).
- In corso: variante 16 epoche (`mix/eng2_sp12_e16`); dopo sp3, raccolta
  on-policy contro L1/L2/L3 con Q v3 e label_both (4500 partite, studente
  mix e10, `data2/datasets/eng3/r0.pkl`, script `data2/tmp/chain_eng3.sh`).

### Q v3 self-play e training (04:00–04:20)

- `mix/eng2_sp12_e16`: L1 0,275, L2 0,120, L3 0,065, P 0,1533; diretto 0,535.
  Uguale a e10 entro il rumore: plateau ~0,155 con etichette d=2.
- sp3: 8000 partite self-play di sp1/all_e6 con Q v3 (profondità 3 selettiva),
  5191 s. `data2/datasets/selfplay_v1/sp3_q3.pkl`.
- Training avviati: T2 = motore x2 + sp3 x2, 12 epoche
  (`data2/checkpoints/q3/T2_eng2_sp3x2_e12`); T1 = motore x2 + sp3 x2 + sp1 + sp2,
  10 epoche (`data2/checkpoints/q3/T1_all_e10`). Raccolta eng3 in corso.

### Analisi delle sconfitte e hinge loss (04:30–05:00)

- T2 (motore x2 + sp3 x2, 12 ep): L1 0,2825, L2 0,105, L3 0,050, P 0,1458, diretto 0,5175.
- T1 (motore x2 + sp3 x2 + sp1 + sp2, 10 ep): L1 0,2675, L2 0,115, L3 0,0825,
  P 0,155, diretto 0,535. Le etichette d=3 non spostano il plateau.
- `posttrain/loss_audit.py` (mix e10, partite perse con deficit >= 3 pedoni
  stabile per 5 ply): nell'80% (L1) / 75% (L3) delle partite una delle ultime
  4 mosse dello studente prima del crollo ha regret d=2 >= 200 cp; con d=3
  84%/79%. Le perdite vengono quasi sempre da errori visibili a profondità 2.
  (Una prima versione senza la condizione di stabilità contava anche gli
  scambi in corso: corretta.)
- Errori d=2 su posizioni train vs nuove (fit/lr3e-4_e16): 8,5% vs 8,3%.
- Nuova loss `--w_hinge`: relu(max logit mosse con Q <= -200 - max logit mosse
  con Q > -100 + 1). Solo dati motore, 16 epoche:
  | | train (qd2/r1) | nuove (dev) |
  | senza hinge | 8,5% | 8,3% |
  | hinge 1 | 4,5% | 8,0% |
  | hinge 3 | 2,5% | 7,8% |
  La hinge memorizza le posizioni di training ma generalizza poco: servono
  molti più dati diversi. Avviata (dopo eng3) raccolta sp4: 32000 partite
  self-play Q v2 di mix e10, eps 0,15 (`data2/tmp/chain_sp4.sh`).

### Hinge su tutti i dati: salto di P (05:00–05:40)

- eng3 r0: 4500 partite on-policy (studente mix e10, beta 0,2) contro L1/L2/L3,
  Q v3 su entrambi i lati, 2894 s. Rollout L1 0,309, L2 0,154, L3 0,078.
  `data2/datasets/eng3/r0.pkl`.
- sp4: primo avvio fallito (AssertionError: root_q2 richiede `--teacher_depth 2`,
  default 3). Rilanciato con l'opzione corretta (32000 partite, eps 0,15).
- `hinge/all_e10_h3` = dati motore x2 + sp3 x2 + sp1 + sp2, lr 3e-4, 10 epoche,
  tau 30, w_bl 1, **w_hinge 3**: errori nuove posizioni 7,8% (T1 8,8%).
  Dev seed777: **L1 0,280, L2 0,1725, L3 0,0975, P 0,1833**; diretto vs base
  0,5275 (28V/155P/17S). Legali entro top3 96,25% (prima ~98,2%): la hinge
  sposta logit anche su token illegali -> più fallback casuali.
- Da confermare su seed nuovo (4242). In corso: stessa config con w_leg 1,0.

### Conferma su seed nuovo 4242 (200 aperture x 2 colori, 1200 partite motore + 400 dirette)

| modello | L1 | L2 | L3 | P | diretto vs base |
| base | 0,15375 | 0,065 | 0,02875 | 0,0825 | — |
| mix/eng2_sp12_e10 | 0,23375 | 0,13125 | 0,06375 | 0,1429 | 0,5225 (46V/326P/28S) |
| **hinge/all_e10_h3** | **0,2975** | **0,17625** | **0,085** | **0,1863** | **0,55375 (64V/315P/21S)** |

- Il guadagno della hinge si conferma su aperture mai usate per la selezione:
  +0,104 su P rispetto al base. Con il riferimento del professore (seed 0:
  base 0,073, riferimento 0,197, differenza 0,124) il rapporto stimato è g ~0,84
  (soglia 0,8 per il punteggio pieno). Stima indicativa: seed privati diversi.
- Candidato 1 salvato: `data2/submissions/cand1_hinge_all_e10_h3/model.safetensors`,
  controlli ufficiali OK, SHA256 eb3d46689fdb92f17e063286fff1f52782065f6738cd1c808e2d594533b12df1.
  Nessuna submission inviata.
- `hinge/all_e10_h3_leg1` (w_leg 1,0): dev seed777 L1 0,285, L2 0,1475, L3 0,0775,
  P 0,170, legali top3 97,07%, diretto 0,55. Non migliore: si mantiene w_leg 0,2.
- In coda dopo sp4: training `hinge/big_e10_h3` (tutti i dati incl. sp4 ed eng3,
  `data2/tmp/chain_h3big.sh`) e raccolta eng4 (6000 partite on-policy con
  studente hinge/all_e10_h3, avversari 1,2,3,base, beta 0,1, Q v2 label_both,
  `data2/tmp/chain_eng4.sh`).
- sp4 completato: 32000 partite self-play (mix e10, Q v2, eps 0,15), 3546 s.
- Memoria: il training su ~120k partite occupa 12,1 GB RAM; con il progetto
  GPU vicino la RAM disponibile è scesa a 5 GB. eng4 riavviato con 8 worker
  (invece di 16) per lasciare margine. I processi degli altri progetti non
  sono stati toccati (i loro PID sono cambiati da soli: riavvio del loro script).

### Hinge su tutti i dati incluso sp4 ed eng3 (06:00–06:50)

- `hinge/big_e10_h3`: dati motore (v1 r0–r2, qd2 r0–r1, eng3) x2 + sp3 x2 +
  sp1 + sp2 + sp4 (~120k partite), lr 3e-4, 10 epoche (40320 step), tau 30,
  w_bl 1, w_hinge 3, w_leg 0,2.
  - dev seed777: L1 0,3025, L2 0,1725, L3 0,100, P 0,1917; diretto 0,580 (39V/154P/7S).
  - **seed 4242: L1 0,29625, L2 0,15125, L3 0,095, P 0,1808; diretto vs base
    0,59125 (92V/289P/19S)**. Legali top3 96,2%.
- Rispetto a cand1 (seed 4242: P 0,1863, diretto 0,554): P uguale entro il
  rumore (SE ~0,01), diretto nettamente migliore. Candidato 2:
  `data2/submissions/cand2_hinge_big_e10_h3/model.safetensors`.
- cand2 SHA256 d3dc5d1ebc4d223fbcfc7768a9e7ffa5bb77dca7a004a942693b3889cf19e670, controlli OK.

### Round successivo (06:55)

- eng4: 6000 partite on-policy di hinge/all_e10_h3 (beta 0,1), 1978 s. Rollout
  L1 0,322, L2 0,155, L3 0,097, vs base 0,618. Fallback casuali per partita
  1,0–1,5 (più alti di prima): effetto collaterale della hinge.
- Nuova opzione `--w_hinge_illegal`: hinge che chiede alla migliore mossa
  buona di superare anche tutti i token illegali (top1 legale e buona).
- Avviati: training `hinge/big2_e10_h3_il1` (tutti i dati + eng4, hinge 3,
  hinge_illegal 1) e raccolta eng5 (6000 partite, studente cand2, 10 worker).

### hinge_illegal, confronto fra candidati e media dei pesi (07:00–07:50)

- `hinge/big2_e10_h3_il1` (dati motore incl. eng4 x2 + sp3 x2 + sp1 + sp2 + sp4,
  hinge 3, hinge_illegal 1): legali top3 tornano al 97,8–98,1%.
  - dev seed777: L1 0,3125, L2 0,185, L3 0,1125, P 0,2033; diretto 0,5625.
  - **seed 4242: L1 0,33125, L2 0,1825, L3 0,110, P 0,2079; diretto vs base
    0,53625 (54V/321P/25S)**. Candidato 3 (`data2/submissions/cand3_hinge_big2_e10_h3_il1`,
    SHA256 063018773550a8f78a1a06c9880aa72b85ae39e256448cce583b3d3a4da46b2e).
- Diretto cand3 vs cand2 (seed 4242, 400 partite): 0,47625 (20V/341P/39S).
  Compromesso: cand3 più forte contro il motore, cand2 più forte fra modelli.
- Media dei pesi 50/50 cand2+cand3 (`data2/checkpoints/soup/c2c3_0.5`, stessa
  inizializzazione dal base):
  - dev seed777: L1 0,360, L2 0,1875, L3 0,105, P 0,2175; diretto 0,5675.
  - **seed 4242: L1 0,32125, L2 0,1775, L3 0,10375, P 0,2008; diretto vs base
    0,56125 (70V/309P/21S); vs cand2 0,49625 (26V/345P/29S)**.
  - Candidato 4 (miglior equilibrio): `data2/submissions/cand4_soup_c2c3_05`,
    controlli e SHA: OK b4b95de287635257dc6b4f80079b5d7cebb9ac013505ae8cb854634d3c6f2b55.
- Nota: seed 4242 ora è usato per scegliere fra candidati; per una stima
  finale non distorta resta il seed 9001 (200 aperture, mai usato).
- eng5: 6000 partite on-policy di cand2 (beta 0,1, Q v2 label_both). Rollout
  L1 0,326, L2 0,176, vs base 0,637.
- Round 6 avviato (`data2/tmp/round6.sh`, log `data2/logs/round6.log`,
  `data2/logs/r6_eval.log`): Y1 = ricetta cand3 + eng5, Y2 = ricetta cand2
  (senza hinge_illegal) con gli stessi dati; poi media dei pesi.
- In parallelo sp5: 24000 partite self-play di cand4 (Q v2, eps 0,15, 8 worker).

### Round 6 e stima finale su seed 9001 mai usato (08:00–09:00)

- Dev seed777: Y1 (ricetta cand3 + eng5) L1 0,345, L2 0,235, L3 0,1375,
  P 0,2392, diretto 0,5275; Y2 (ricetta cand2 + eng4/eng5) L1 0,350, L2 0,1625,
  L3 0,115, P 0,2092, diretto 0,5575.
- Seed 4242: Y1 L1 0,33625, L2 0,18875, L3 0,12375, P 0,2163, vs base 0,530,
  vs cand4 0,48625 (15V/359P/26S). Media Y1+Y2: P 0,2008, vs base 0,5475,
  vs cand4 0,490. La media Y1+Y2 non migliora cand4.
- **Seed 9001 (200 aperture, mai usato prima per nessuna scelta):**
  | modello | L1 | L2 | L3 | P | vs base |
  | base | 0,16125 | 0,070 | 0,035 | 0,0888 | — |
  | cand4 (soup c2c3) | 0,330 | 0,16375 | 0,1125 | 0,2021 | 0,56625 (74V/305P/21S) |
  | Y1 | 0,325 | 0,18375 | 0,0975 | 0,2021 | 0,55125 (63V/315P/22S) |
- Decisione provvisoria: cand4 resta il candidato consigliato (P uguale a Y1,
  migliore contro il base e contro Y1). Guadagno su 9001 +0,113; con la
  differenza del riferimento del professore (0,124) g ~0,91 (soglia 0,8).
  Elo stimato solo vs base (non è l'Elo del torneo): cand4 ~+46.
  Il modello del professore ottiene 0,46 vs base (~-28 Elo), secondo la chat.
- Nessuna submission inviata. Restano allo studente: login HF, write-up
  personale, `submit.py --model data2/submissions/cand4_soup_c2c3_05`.
- sp5 completato: 24000 partite self-play di cand4 (Q v2), 5675 s, `data2/datasets/selfplay_v1/sp5.pkl`. Non ancora usato in un training. Nessun processo del progetto attivo (2026-11-23 10:45).

## 2026-11-23 (mattina) — Regole di consegna ricontrollate e round 7

- Regole (README §4–5, `submit.py`): si consegna UN solo `model.safetensors`
  dell'architettura ChessGPT (float32, nomi/forme esatti, diverso dal base) +
  `WRITEUP.md` personale (>= 100 parole); niente codice, niente più file di pesi.
  La media dei pesi (cand4) è calcolata offline in training e produce un unico
  insieme di tensori ChessGPT: è un singolo modello e passa i controlli ufficiali.
  Ogni candidato finale resta un solo file.
- Round 7 (`data2/tmp/round7.sh`, risultati `data2/logs/r7_eval.log`), dati =
  motore (v1, qd2, eng3–5) x2 + sp3 x2 + sp1 + sp2 + sp4 + sp5:
  A = fine-tuning di cand4, lr 1e-4, 4 epoche, hinge 3, hinge_illegal 0,5;
  B = ricetta cand3 dal base (10 epoche, hinge_illegal 1);
  C = ricetta cand2 dal base (10 epoche). Poi eventuale media B+C.
- In parallelo eng6: 6000 partite on-policy di cand4 (Q v2 label_both, 8 worker).
- r7 A (fine-tuning di cand4): dev seed777 L1 0,360, L2 0,170, L3 0,115, P 0,215,
  diretto 0,5575 (30V/163P/7S). Seed 4242: L1 0,3275, L2 0,19125, L3 0,120,
  **P 0,2129**; vs base 0,560 (68V/312P/20S); vs cand4 0,49625 (22V/353P/25S).
  Piccolo guadagno su P, forza fra modelli uguale. Candidato 5 provvisorio:
  `data2/submissions/cand5_r7A_ft_cand4`, controlli/SHA: OK 744287a0c622039cf096394c2c2446e47e6e9ddbfb1682563682f4298cc4d206.
- eng6: 6000 partite on-policy di cand4, 1977 s (rollout vs base 0,631, L2 0,175, L3 0,105).
- r7 B (ricetta cand3 + sp5, dal base, 10 epoche): dev seed777 L1 0,330, L2 0,180,
  L3 0,110, P 0,2067, diretto 0,595 (45V/148P/7S). **Seed 4242: L1 0,36375,
  L2 0,1825, L3 0,11625, P 0,2208; vs base 0,56875 (68V/319P/13S); vs cand4
  0,5075 (25V/356P/19S)**. Migliore di cand4 su tutte e tre le misure.
  Candidato 6: `data2/submissions/cand6_r7B`, controlli/SHA: OK c28ad495ea2a1827dfc7cd384d24a6ed9a88e1ce1669576f7da56a1dd430fc20.
- sp6 (self-play di cand6) fermato dopo 1 min: RAM disponibile 4 GB con il training C attivo; rilancio automatico dopo il round 7 (`data2/tmp/chain_sp6.sh`, 14 worker).
- Round 8 in coda (`data2/tmp/round8.sh`): D = fine-tuning di cand7 su tutti i dati + sp6 + eng6 + conv1 x2 (lr 1e-4, 4 epoche); valutazione dev, seed 4242 e vs cand7 in `data2/logs/r8_eval.log`.

### 23/11 pomeriggio — Round 8 e analisi delle ripetizioni
- Round 8 (D = fine-tuning di cand7, conv1 x2): seed 4242 P 0.2146 (cand7 0.219), vs base 0.574 (cand7 0.559), vs cand7 0.51. Praticamente pari: cand7 resta il candidato.
- D patta ancora 278/400 partite vs base per ripetizione. Audit (`scratchpad rep_audit`): nel 97% delle mosse ripetute in vantaggio la label v4 dice già che la ripetizione è peggiore di >=200 cp (mediana 800). Le label sono giuste: il modello non lo impara.
- Nuovo `posttrain/rep_focus.py`: estrae solo i ply in vantaggio (>=200) dove esiste una mossa che ripete la posizione. ~377k ply da conv1, eng3-6, sp4-6 in `data2/datasets/rep/`.
- Round 9 (`data2/tmp/round9.sh`): E2 = fine-tuning focalizzato di cand7 (rep + conv1, lr 5e-5, 2 epoche); E1 = mix completo + rep (lr 1e-4, 4 epoche). Valutazione seed 4242 vs base e vs cand7 in `data2/logs/r9_eval.log`.
- Memoria: l'utente chiede di occupare meno RAM (rischio OOM per l'altro progetto). E1 (18.8 GB) fermato e rilanciato dopo: `build_examples` ora carica una sola volta i file ripetuti; round9 parte solo con >=20 GB liberi; eval con 6 worker; `data2/tmp/memguard.sh` uccide solo i job chess se MemAvailable < 4 GB.
- Risultati round 9 (seed 4242): E2 P 0.140, vs base 0.581, vs cand7 0.51 (il fine-tuning solo su ripetizioni rovina il gioco vs engine). E1 P 0.210, vs base 0.5575, vs cand7 0.4925, ripetizioni 279: nessun miglioramento. Le ripetizioni non si risolvono con piu peso sulle label.
- Round 9b: soup cand7+D e cand7+D+E1 (`data2/checkpoints/r9/`), eval in `data2/logs/r9b_eval.log`.
- Round 9b (seed 4242): soup cand7+D+E1 P 0.215, vs base 0.579, vs cand7 0.511. Soup cand7+D P 0.2246 (migliore finora su 4242), vs base 0.566, vs cand7 0.511. Differenza nel rumore: conferma su seed 9001 in `data2/logs/confirm9.log`.
- Conferma seed 9001 della soup cand7+D: L1 0.366, L2 0.191, L3 0.124, **P 0.2271** (cand7 0.2104), vs base 0.576 (cand7 0.5575), vs cand7 0.511. Migliore su entrambi i seed.
- **Nuovo candidato raccomandato: cand8** = media 50/50 dei pesi di cand7 e D (un solo file ChessGPT): `data2/submissions/cand8_soup_c7D/model.safetensors`, controlli ufficiali OK (`check_safetensors_file`), SHA256 b1ceea0bd0e82f38dca42c9820e33ffb49c108d2a585864c62ce3ca902ddd9e1. Nessuna submission inviata.
- Round robin locale (seed 4242, 100 aperture, 6 worker): C 1057, D 1049, cand7 1046, cand8 1045, base 1000. Differenze nel rumore (~+-25 Elo). Test soup (cand8+C)/2 in `data2/logs/r9c_eval.log`.
- Soup (cand8+C)/2: seed 4242 P 0.2183, vs base 0.579; seed 9001 P 0.2229, vs base 0.581; vs cand8 0.496. Non migliore di cand8 su P: **cand8 resta il modello finale raccomandato**.

### 23/11 sera — Ricerca e nuovo piano (round 10)
- Ricerca online: il blog di uno studente del corso (hamonk.github.io, feb 2026) tratta solo il pre-training (tokenizzazione, dati Lichess, legalità con retry). In letteratura (Ruoss et al. 2024 "Amortized Planning", SOLIS 2025) la ripetizione nelle posizioni vinte è un limite noto delle policy transformer; la correzione usata è a inferenza, che qui non possiamo cambiare. Il paper GRPO 2507.00726 mostra RL > SFT ma con plateau.
- Analisi cand8 vs motore (seed 9001): vittorie rarissime (L1 14, L2 1, L3 1 su 400); quasi mai in vantaggio stabile (>=300 per 6 ply). Lo score viene da patte per ripetizione quando siamo in svantaggio (il motore ignora le ripetizioni). Oracolo Q d2: P ~0,63; studente 0,227: il limite è l'imitazione.
- Blunder audit (1200 posizioni seed 9001, mossa ufficiale con Q_d2 <= best-200): base 13,8%, cand1 10,7%, cand8 8,2% (>=500: 5,6 / 5,0 / 4,2%). Più dati etichettati -> meno errori.
- Piano: (1) `--stream k` in `dagger.py train`: carica solo k file alla volta (RAM bassa); conteggi in `data2/cache/game_counts.json`. (2) `data2/tmp/collect10.sh`: nuovi dati on-policy di cand8 con 8 worker (eng7 8000, sp7 20000, eng8 8000, sp8 20000). (3) `data2/tmp/train10F.sh`: training grande dal base su tutti i dati, stream 3, lr 3e-4, 10 epoche, h3 il1 bl1; eval in `data2/logs/r10_eval.log`.
- Round 10 F (dal base, tutti i dati, stream 3, 10 epoche, ~96k step, 2,9 GB RAM): seed 4242 L1 0,334, L2 0,179, L3 0,106, P 0,206, vs base 0,554, vs cand8 0,5025. Livello cand3: un singolo training resta a P ~0,21; le soup aggiungono ~0,01-0,02.
- `loss=nan` nei log: solo `kl_base` su batch senza posizioni non etichettate (media vuota); gradiente finito, innocuo. Corretto (kl = 0 se la maschera è vuota).
- In corso: soup (cand8+F)/2 su seed 4242 e 9001 (`data2/logs/r10b_eval.log`). In coda `data2/tmp/round11.sh`: G = fine-tuning di cand8 sui suoi dati nuovi (eng7 x2, sp7 + eng5/6, sp6, conv1, qd2 r1; stream 4), poi soup cand8+G; eval in `data2/logs/r11_eval.log`.
- Soup (cand8+F)/2: seed 4242 P 0,2233, vs base 0,574; seed 9001 P 0,2071 (cand8 0,2271), vs base 0,544; vs cand8 0,511. Peggiore di cand8 sul seed tenuto da parte: scartata.

### 23/11 sera — Seconda ricerca (blog, repo, paper) e nuove opzioni
- Fonti lette (agente di ricerca): GKD (arXiv 2306.13649: on-policy distillation 1,7-2,1x il guadagno del KD supervisionato; reverse KL/JSD meglio per studenti piccoli), blog Thinking Machines "On-policy distillation" (2025), Model soups (arXiv 2203.05482), Karvonen "chess-gpt interventions" (skill vector su GPT 25-50M), Ruoss et al. 2024 (action-value > behavior cloning; ripetizione non evitata nemmeno a 270M), Chess-R1 (arXiv 2507.00726: RL con reward sparso quasi inutile, con reward denso plateau). Nessuna ricetta di post-training pubblica nel Chess1MChallenge.
- Nuove opzioni in `dagger.py train`: `--ema d` (media esponenziale dei pesi; output = EMA, pesi finali in `<out>_raw`) e `--w_rkl w --rkl_tau T` (reverse KL studente||softmax(Q/T) normalizzate solo sulle mosse legali etichettate). Smoke test OK (il primo dava NaN per -inf - -inf: corretto).
- In coda `data2/tmp/round12.sh` (dopo round 11): H = ricetta di G + rkl 0,3 + EMA 0,999; H2 = ricetta di G + solo EMA. Eval in `data2/logs/r12_eval.log`.
- Round 11 (seed 4242): G (fine-tuning cand8 su eng7+sp7) L1 0,359, L2 0,2075, L3 0,121, P 0,2292, vs base 0,580, vs cand8 0,499. Soup cand8+G P 0,2196, vs base 0,584, vs cand8 0,5075. G in conferma su seed 9001 (`data2/logs/r11_confirm.log`).
- G seed 9001: L1 0,3425, L2 0,199, L3 0,120, P 0,2204 (cand8 0,2271), vs base 0,5925 (cand8 0,576). Media due seed: P G 0,2248 vs cand8 0,2259; vs base G 0,586 vs cand8 0,571; diretto 0,499. Pari entro il rumore: cand8 resta il raccomandato.
- Round 12 (seed 4242, stessi dati di G): H (rkl 0,3 + EMA 0,999) L1 0,356, L2 0,191, L3 0,1425, P 0,2300, vs base 0,581, vs cand8 0,505. H2 (solo EMA) P 0,225, vs base 0,585, vs cand8 0,496. L3 di H è il migliore finora (0,1425), ma tutti entro il rumore.
- eng8 (8000) e sp8 (20000) completati.
- Round 13 (`data2/tmp/round13.sh`): conferma H su seed 9001; I = fine-tuning cand8 su eng7+eng8 (x2), sp7, sp8 + eng5/6, sp6, conv1, qd2 r1 con rkl 0,3 + EMA; poi soup H+I, cand8+H+I, G+H+I. Eval in `data2/logs/r13_eval.log`.
- **H conferma seed 9001: L1 0,364, L2 0,210, L3 0,125, P 0,2329 (cand8 0,2271), vs base 0,610 (cand8 0,576).** H migliore di cand8 su entrambi i seed (media P 0,2315 vs 0,2259).
- Round 13 (seed 4242): I (fine-tuning cand8 su tutti i dati nuovi, rkl + EMA) L1 0,371, L2 0,206, L3 0,135, **P 0,2375** (migliore finora), vs base 0,5775. Soup H+I P 0,2296; cand8+H+I P 0,2346; G+H+I P 0,2292. Conferma I e cand8+H+I su seed 9001 + diretti I vs cand8 / I vs H in `data2/logs/confirm13.log`.
- La reverse KL sulle mosse legali (idea da GKD / on-policy distillation) è il primo cambiamento di loss che migliora in modo ripetibile.
- Conferme seed 9001: I L1 0,365, L2 0,219, L3 0,140, P 0,2413, vs base 0,566. **Soup cand8+H+I: L1 0,381, L2 0,224, L3 0,135, P 0,2467, vs base 0,596.** Diretti (seed 4242): I vs cand8 0,506; I vs H 0,485.
- Medie sui due seed: soup cand8+H+I P 0,2406 / vs base 0,588; I 0,2394 / 0,572; H 0,2315 / 0,596; cand8 0,2259 / 0,571.
- **Nuovo candidato raccomandato: cand9** = media uniforme dei pesi di cand8, H, I (tutti da cand8, quindi stesso bacino): `data2/submissions/cand9_soup_c8HI/model.safetensors`, controlli ufficiali OK, SHA256 1e35c6eaef675dd24083d9b051afa4053d742e90a438158de1c5e01b656ffd48. Nota: il seed 9001 ora è usato anche per la scelta, quindi la stima è un po' ottimista. Nessuna submission inviata.
- Round 14 (`data2/tmp/round14.sh`): dati nuovi da cand9 (eng9 8000, sp9 20000), poi J (rkl 0,3) e K (rkl 1,0) da cand9 con EMA, soup cand9+J+K e cand9+J; eval seed 4242 e 9001 in `data2/logs/r14_eval.log`. Round robin cand9/cand8/H/I/base in `data2/logs/rr_cand9.log`.
- Round robin (seed 4242, 100 aperture): H 1051, I 1050, cand8 1044, cand9 1042, base 1000. Tutti entro il rumore (~+-25); fra i nostri modelli quasi solo patte. cand9 resta la scelta per P (metrica più stabile).

## Round 14 (24 nov, notte)
Dati nuovi da cand9 (eng9 8000 partite, sp9 20000 self-play). Fine-tune da cand9 con EMA 0.999, stream 4, lr 1e-4, 4 epoche.
| modello | P seed 4242 | P seed 9001 | vs base (4242/9001) |
|---|---|---|---|
| J (rkl 0.3) | 0.2308 | 0.2392 | 0.589 / 0.608 |
| K (rkl 1.0) | 0.2308 | 0.2517 | 0.596 / 0.596 |
| soup cand9+J+K | **0.2417** | **0.2550** | 0.588 / 0.595 |
| soup cand9+J | 0.2317 | 0.2413 | 0.596 / 0.603 |
| cand9 (riferimento) | 0.2346 | 0.2467 | 0.579 / 0.596 |
soupC9JK migliore su entrambi i seed ma di poco (+0.007/+0.008) e scelto fra 4: lancio conferma su seed nuovo 2027 + match diretto vs cand9 (confirm14.sh).

## Conferma round 14 → cand10 (24 nov mattina)
Seed 2027: soupC9JK P 0,2483 (vs base 0,6175) contro cand9 P 0,2371 (vs base 0,5925); diretto soupC9JK vs cand9 0,501.
soupC9JK migliore su 3 seed su 3 → **cand10** = `data2/submissions/cand10_soup_c9JK` (check ufficiali OK, SHA256 421d81e2…370d, diverso dal base).

## Diagnosi: perché il post-training migliora poco (24 nov)
Script `posttrain/diag_fit.py`: metriche sulle mosse con Q (acc = top1 = mossa migliore, leg1 = top1 legale,
fb = nessuna delle top3 legale, reg = perdita in cp della mossa giocata con la procedura ufficiale), per fascia di ply.
- Nei log di training acc_teacher resta piatta (~0,32) e top1_legal ~0,89 per 4 epoche: il loss non scende.
- cand9 su eng9 held-out: reg 41 cp a ply<40, 108 a ply 40-80, 120 a ply 80-120; top1 legale 0,96 → 0,75-0,78.
  Il modello perde traccia della scacchiera nelle partite lunghe. Base: reg 107, leg1 0,909 (cand9 reg 77, leg1 0,887: legalità peggiorata).
- Fit test (3000 partite eng9, CE soft + legalità): lr 1e-3 train reg 75→52 ma val 77→104; lr 3e-4 val 77→94.
  Overfitting immediato: memorizza le partite (la storia delle mosse identifica la partita), non generalizza.
- Testa ausiliaria "board state" (64 caselle × 13 classi, solo in training, non salvata; `--w_board` in dagger.py): nessun effetto su val con 3000 partite.
- 40k partite self-play, lr 1e-4, CE soft pura: val 77→94. Più dati non bastano con la CE pura.
- La loss di legalità aiuta molto: leg1 0,887 → 0,92-0,93, fallback 2,0% → 1,3%.
Ipotesi: la CE soft (forward KL, copre la massa) è sbagliata per un'inferenza greedy top-1; la reverse KL (mode-seeking) era l'unica modifica che aiutava. Test in corso (diag_loss.sh).
- Confronto loss (40k partite self-play, 1 epoca, lr 1e-4, da cand9; val = eng9 held-out, reg in cp):
  CE soft con prior base 90,3; reverse KL τ30 + legalità **74,5**; rKL τ10 74,4; rKL senza legalità 90,6 (fallback 25%);
  rKL + hinge illegali 78,4; rKL + legalità×3 78,0; idem + CE 0,1 78,4; lr 3e-4 80,2. cand9 di partenza 76,6.
- Conclusione: la CE soft (la nostra loss principale) peggiora la mossa greedy; solo la reverse KL migliora,
  e di pochi cp. Il guadagno resta piccolo perché il modello non generalizza oltre le partite viste e perde
  la scacchiera nelle partite lunghe. Il post-training funziona (P 0,08 → 0,25, esempio ufficiale 0,13), ma satura.
- Round 15 (lanciato 07:42): dati on-policy da cand10 (eng10, sp10), L = rKL 1 senza CE, M = rKL 1 + CE 0,3,
  soup con cand10; valutazione su 3 seed (4242, 9001, 2027).

## Round 15 (24 nov) — risultati su 3 seed (4242 / 9001 / 2027)
| modello | P | media P | vs base media |
|---|---|---|---|
| cand10 (riferimento) | 0,2417 / 0,2550 / 0,2483 | 0,2483 | 0,600 |
| L (rKL 1, CE 0) | 0,2500 / 0,2496 / 0,2496 | 0,2497 | 0,577 |
| M (rKL 1, CE 0,3) | 0,2625 / 0,2533 / 0,2675 | **0,2611** | 0,588 |
| soup cand10+L+M | 0,2504 / 0,2608 / 0,2667 | 0,2593 | 0,596 |
| soup cand10+L | 0,2463 / 0,2542 / 0,2721 | 0,2575 | 0,605 |
| soup cand10+M | 0,2504 / 0,2617 / 0,2663 | 0,2595 | 0,593 |
Le loss mode-seeking (rKL dominante, CE ridotta a 0,3) danno il salto più grande da giorni (+0,011 medio).
I soup cand10+M e cand10+L+M battono cand10 su tutti e 3 i seed; M da solo perde di poco sul seed 9001 e ha legal3 più basso (0,954).
Conferma su seed nuovo 31337 (cand10, M, soupC10M, soupC10LM) e poi round 16 da soupC10M (N: rKL 1 + CE 0,3; O: rKL 2 + CE 0,3): `confirm15_r16.sh`.
Articolo Medium suggerito (Pinnaduwage): non leggibile da qui (403).
Conferma seed 31337: cand10 0,2429; M 0,2558; soupC10M 0,2546; soupC10LM 0,2513.
Media 4 seed: cand10 0,2470; M 0,2598 (meglio in 3 seed su 4, legal3 0,954); soupC10M 0,2583 (meglio in 4 su 4, legal3 0,967).
→ **cand11** = soup cand10+M, `data2/submissions/cand11_soup_c10M` (stessa regola: migliore su tutti i seed).

## Round 16 (25 nov notte) — da cand11, dati eng11+sp11; seed 4242 / 9001 / 2027
cand11 riferimento: 0,2504 / 0,2617 / 0,2663 (media 0,2595).
N (rKL 1, CE 0,3) 0,2679 / 0,2617 / 0,2579 (0,2625, legal3 0,955); O (rKL 2) 0,2550 / 0,2633 / 0,2542 (0,2575, legal3 0,937);
soupINO 0,2675 / 0,2679 / 0,2458 (0,2604); soupIN 0,2600 / 0,2621 / 0,2592 (0,2604, legal3 0,961); soupIO 0,2546 / 0,2579 / 0,2633 (0,2586).
Tutto entro il rumore di cand11 (±0,007 per seed). rKL 2 abbassa la legalità (legal3 0,937): conferma la diagnosi.
Fallback per partita in raccolta cand11 più alti che con cand10 (L2 1,36 vs 1,07).
Round 17 (lanciato 08:10, stessi dati, da cand11, rKL 1 + CE 0,3): P = w_leg 1,0 (5×), Q = hinge illegali 2,0; soup con cand11; 4 seed.
Round 17 risultati (4 seed 4242/9001/2027/31337), cand11: 0,2504/0,2617/0,2663/0,2546 (media 0,2583, vs base 0,593).
P (w_leg 1): media 0,2582, legal3 0,967, vs base 0,566. Q (hinge illegali 2): media 0,2607, legal3 0,973 (record), vs base 0,547.
soupC11P: 0,2633/0,2721/0,2633/0,2579 → **0,2642**, legal3 0,967, vs base 0,598 (meglio in 3 seed su 4).
soupC11Q: 0,2621/0,2667/0,2587/0,2637 → 0,2628, vs base 0,575. soupC11NP: 0,2566. N seed 31337 0,2500 (media 4 seed 0,2594).
Le loss di legalità da sole abbassano il punteggio contro il base; nel soup con cand11 si recupera.
Controllo finale: seed nuovo 555 + diretto soupC11P vs cand11 (final_check.sh).
Controllo finale seed 555: soupC11P P 0,2608 (vs base 0,580), cand11 P 0,2529 (vs base 0,5825); diretto 0,500 (9V/382P/9S).
Media 5 seed: soupC11P 0,2635 contro cand11 0,2572 (meglio in 4 seed su 5) → **cand12** = `data2/submissions/cand12_soup_c11P` (check OK, SHA256 fef05be3…a823).
Ricerca online (Ruoss et al. "searchless chess", Toshniwal et al. state tracking, Karvonen world models, distillazione listwise): nessun trucco nuovo applicabile senza cambiare input/architettura; conferma che action-value/ranking > imitazione e che lo state tracking dipende dalla scala.
Test dropout in fine-tuning (anti-memorizzazione), 40k partite, ricetta rKL1+CE0,3: dropout 0 → val reg 75,7; dropout 0,1 → 91,6. Il dropout peggiora (modello troppo piccolo): scartato.
Round 18 (lanciato 11:10): eng12 = 12000 partite solo contro L1-L3 da cand12; R (w_leg 1) e S (w_leg 0,2); soup con cand12; 5 seed.

## Analisi fallback (25 nov, `posttrain/diag_fallback.py`)
Partite cand11 contro L1-L3 (eng11): senza fallback punteggio 0,447 / 0,334 / 0,233; con ≥1 fallback 0,258 / 0,116 / 0,055 (31% / 54% / 53% delle partite).
cand12 sulle stesse posizioni: fallback 3,2% delle mosse; **il 50% dei fallback è sotto scacco** (tasso 18% sotto scacco contro 1,7% altrimenti);
con ≤3 mosse legali tasso 20%, con >20 mosse legali 0,9%. Il 70% avviene a materiale ≤ −5 (partita già persa), ma il 20% a materiale ≥ −2.
Il modello spesso non vede lo scacco (es. propone una ricattura normale mentre il re è sotto scacco).
Modifica: `--w_fewlegal k --fewlegal_n 8` in dagger.py = peso (1+k) su CE, rKL, hinge e legalità per le posizioni con ≤8 mosse legali.
Round 18 ristrutturato (round18b.sh): da cand12, eng12 (12000 partite solo L1-L3), ricetta rKL 1 + CE 0,3 + w_leg 1:
R (k=0), T (k=3), U (k=8); soup con cand12; 5 seed.

## Round 18 — risultati finali (25 nov, 15:25 GMT), seed 4242 / 9001 / 2027 / 31337 / 555
cand12 riferimento: 0,2633 / 0,2721 / 0,2633 / 0,2579 / 0,2608 (media 0,2635, vs base 0,594).
T (w_fewlegal 3) da solo: 0,2779 / 0,2683 / 0,2687 / 0,2683 / 0,2567 → media 0,2680 (meglio in 3 seed su 5), legal3 0,975, **vs base 0,566** (peggiore).
U (w_fewlegal 8) seed 4242: 0,2529. soupC12T: media 0,2612 (vs base 0,577). soupC12R (controllo, 4 seed): 0,2607. soupC12U (4 seed): 0,2590.
soup4 (cand12+R+T+U): 0,2617 / 0,2667 / 0,2567 / 0,2696 / 0,2679 → 0,2645, vs base 0,566. soupC12T3 (25% cand12, 75% T; 2 seed): 0,2625.
Il peso sulle posizioni con poche mosse legali alza la legalità ma il guadagno su P (+0,0045 per T) è entro il rumore e si perde forza contro il base.
Nessun candidato rispetta la regola (meglio in ≥4 seed su 5 e non peggiore vs base): **cand12 resta il modello finale**.
`WRITEUP.md` scritto su richiesta dell'utente (bozza dai dati del diario, da rivedere personalmente); `submit.py --dry_run` OK (modello + write-up, login HF billyth10). Nessuna submission inviata.

## Pulizia del repository (25 nov, 16:45 GMT)
Su richiesta dell'utente il repository è stato ripulito attorno al candidato finale, ora chiamato **`final_model`** (= cand12, SHA256 fef05be3…a823, copia in `final_model/`).
- Rimossi i moduli degli esperimenti del 17–19 nov (PPO, DPO, SFT, Stockfish, expert iteration…), i loro test, gli script dei singoli round e `WORKSPACE.md`/`env.sh`: restano nella storia git (commit de14785 e precedenti). I percorsi citati sopra in questo diario si riferiscono a quella versione.
- `posttrain/dagger.py` diviso in moduli documentati: `teacher.py` (label Q), `collect.py`, `train.py`, `soup.py`, `dev_eval.py`, `diagnostics.py` (ex diag_fit/diag_fallback), `render_games.py`, `paths.py`. Rimosse le opzioni scartate (testa board, dropout, peso few-legal, target hard). I default di `train.py` sono la ricetta degli ultimi round.
- Verifiche (misurate): raccolta nuova = vecchia, record identici per label v1–v4 e self-play; training nuovo = vecchio con SGD (differenza 1e-7 su una variazione di 7e-3); `soup.py` su cand11 + P riproduce `final_model` con lo stesso SHA256; 21 unit test OK; `submit.py --dry_run --model final_model` OK.
- README nuovo (risultati, metodo, lineage, uso) con istantanee di tre partite reali di `final_model` (SVG in `docs/games/`, stile scacchiera verde); il testo del professore è ora `HOMEWORK.md`.

## Storia git riscritta (25 nov, sera)
Su richiesta dell'utente la storia del repository GitHub è stata sostituita da un solo commit con autore `claudiocamolese` (i due commit precedenti erano stati creati per errore con l'identità git globale di questo PC). Il codice degli esperimenti rimossi non è più su GitHub: resta solo nel branch locale `backup-full-history` di questo PC (non pubblicato).
