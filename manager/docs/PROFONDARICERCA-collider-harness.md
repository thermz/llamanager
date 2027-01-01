# Analisi di ProfondaRicerca sulle modalità di integrazione di Collider in llamanager

> **Autore:** ProfondaRicerca (DeepSeek)
> **Data:** 2026-12-29
> **Stato:** Bozza di lavoro per intervista / decisione architetturale — non ancora vincolante
> **Ambito:** nuovo deliverable futuro (dopo D1 e D2); non modifica le specifiche già approvate
> (`manager/SPEC.md`, `manager/SPEC-D2.md`) finché non verrà promosso a specifica ufficiale.

---

## 1. Sintesi esecutiva

llamanager oggi governa **runtime** e **modelli**:

- i *Local Backends* configurano un runtime (`llama.cpp`, `Fermion`);
- i *Profili* associano un runtime a un modello, host/porta e opzioni;
- la *Chat* è un client OpenAI-compatible che parla con il profilo in esecuzione, ma è un
  semplice chatbot senza tool, senza terminale e senza ciclo agente.

L'obiettivo di questa analisi è aggiungere un livello **Harness**: un componente che usa un
runtime già avviato (o un endpoint OpenAI-compatible) per far girare il modello **dentro un
agente** come **Collider** o **Pi**, mantenendo la stessa filosofia dichiarativa, locale e
agent-friendly del resto dell'app.

La proposta esplorata in questa bozza prevede:

1. Una sezione **Harnesses** nelle impostazioni, parallela a **Local Backends**, con CRUD e
   file JSON in `harnesses/<id>.json`.
2. Un contratto **HarnessBackend** (adapter compilati, sul modello di `RuntimeBackend`) con
   capability dichiarate: terminale, lettura/scrittura file, domanda all'utente, skill, MCP,
   approvazioni, streaming eventi.
3. Un **Agent Window** parallelo alla finestra Chat: invece di bolle chatbot, una timeline
   agente con testo, thinking, chiamate tool, output/diff, richieste di conferma e domande
   all'utente, + sidebar con profilo/runtime, harness, workspace, policy tool, skill visibili.
4. Un **harness minimo integrato** ("builtin") come baseline: lettura/scrittura file e
   `question` all'utente, con terminale opzionale; utile sia come fallback senza dipendenze
   esterne sia come terreno di prova del protocollo UI, prima di integrare Collider/Pi.
5. Un **adapter Collider** basato su un bridge strutturato verso Collider v1.0.14 (oggi
   installato come `fermion._collider`, Apache-2.0), con analisi delle alternative
   (processo CLI vs sidecar embedded) e dei relativi rischi.

> **Nota di perimetro:** Collider era esplicitamente escluso da D2 (SPEC-D2 §1.2). Questa
> bozza non riapre D2: propone un nuovo deliverable separato, in cui l'harness è un layer
> sopra il runtime e non sporca il contratto dei runtime backend.

### 1.1 Decisioni non ancora prese (sintesi)

Le scelte che richiedono un'intervista dedicata sono elencate in §12. Le più importanti:

- Collider/Pi sono **processi esterni** o integrazione **embedded/SDK**?
- L'harness è scelto **per sessione agente** o salvato come default nel profilo?
- Il **terminale** è nella baseline o è un'abilitazione opt-in?
- Le sessioni agente sono **effimere** come la chat o persistite?
- Le **skill visibili** sono file locali, prompt modulo, plugin harness o tutte le precedenti?
- Quale livello di **approvazione umana** per comandi e modifiche file (sempre / solo fuori
  workspace / mai)?

---

## 2. Contesto attuale

### 2.1 Cosa c'è già in llamanager

Dal repo (`manager/SPEC.md`, `manager/SPEC-D2.md`, implementazione corrente):

- **Workspace** con file JSON leggibili da agente: `backends/`, `profiles/`,
  `system-prompts/`, `settings.json`; watcher nativo + Refresh manuale; scritture atomiche;
  errori di configurazione non fatali.
- **RuntimeBackend** compilati (`llama.cpp`, `fermion`), con id stabili, VCG, risoluzione
  eseguibile (directory o `PATH`), validazione profili, comando deterministico, parsing
  LaunchSpec, lifecycle (health/stop), discovery/adoption di processi esterni, metriche
  Fermion da `/api/status`.
- **Process supervisor** detachato: un processo per profilo, Start/Stop/Restart, PID/uptime,
  conflitti di porta, processi indipendenti dalla UI.
- **Chat** separata, effimera: sidebar con import system prompt, parametri dichiarati dal
  runtime (llama.cpp sei; Fermion `temperature`/`top_p`/`max_tokens`), streaming SSE,
  thinking collassabile, velocità decode, stop generazione. **Nessun tool, nessun agente,
  nessuna scrittura file, nessun terminale.**
- **System prompt library** riutilizzabile; niente persistenza conversazioni.

### 2.2 Cosa c'è già in Collider (v1.0.14 installato)

L'ambiente corrente ha Collider installato come parte del tool Fermion:

- Launcher: `~/.local/bin/collider` → script Python del tool `fermion-research`;
  `collider --version` = **Fermion Collider v1.0.14 (Apache-2.0)**.
- Descrizione ufficiale: *"the open-source agent interface for Neutrino-2, also for
  OpenAI-compatible servers (`http://127.0.0.1:8000/v1`), with extensible Python tools and
  MCP support."*
- Comandi: `collider cli` (REPL/one-shot agente con tool), `collider chat` (chat streaming
  senza tool locali), `collider tools`, `collider status`, `collider doctor`.
- Collegamento runtime: qualsiasi endpoint OpenAI-compatible; default
  `http://127.0.0.1:8000/v1`, `--api-key` default `fermion-local`, `--model neutrino-2`.
  Se il server non è attivo e `--no-autostart` non è passato, Collider può avviare
  `fermion serve`.
- Tool built-in verificati (`collider tools`): `read_file`, `write_file`, `edit_file`,
  `list_dir`, `search_files`, `terminal`; opzionali (`--all-tools`): `web_fetch`,
  `delete_file`, `move_file`; plugin Python via `--tool-module`; server MCP stdio via
  `--mcp-config`.
- Flag rilevanti: `--base-url`, `--api-key`, `--model`, `--kv`, `--ctx`, `--no-spec`,
  `--no-autostart`, `--effort`, `--temp`, `--max-tokens`, `--max-steps`,
  `--hide-thinking`, `--system`, `--no-tools`, `--all-tools`,
  `--allow-outside-workspace`, `--tool-module`, `--mcp-config`.
- API Python interna (`fermion._collider`): classi `AgentSession`, `ColliderClient`,
  `ToolRegistry`, `MCPServerBridge`, `register_builtin_tools`, `run_agent_session`.
  `AgentSession` è una sessione multi-turno OpenAI tool-calling con `cwd`, system prompt,
  effort, temperatura, max token/step, `confirm` callback
  (`callable(question) -> "y" | "a" | "n"` per modifiche fuori workspace), messaggi e
  `run_turn(...)`; output testuale su stream, non un protocollo eventi strutturato.
- **Non esiste oggi un tool built-in `ask_user`/`question`**: le interazioni umane sono
  conferme per operazioni fuori workspace e comandi slash della REPL. La richiesta di
  "question per l'utente" va quindi progettata come capability comune
  dell'Agent Window, non data per scontata in Collider.
- Collider non è un runtime: non carica pesi né possiede il processo del modello; parla con
  un server HTTP. È esattamente il livello sopra `RuntimeBackend` che questa analisi vuole
  formalizzare.

### 2.3 Pi (secondo harness di riferimento)

Pi è citato come secondo harness target (agente di coding con tool e interfaccia utente).
In questa bozza non si assume una versione/API specifica: Pi serve da **cartina di tornasole**
per verificare che il contratto `HarnessBackend` non sia modellato solo su Collider. In
particolare il contratto deve reggere differenze di:

- protocollo di comunicazione (CLI/PTY vs JSON-RPC/stdio vs SDK/HTTP);
- nomi e semantica dei tool (file, shell, patch, ricerca, browser, skill);
- gestione approvazioni/domande all'utente e formattazione degli eventi;
- packaging/installazione (binario eseguibile, Node/Python/Electron, ecc.);
- persistenza sessione e supporto multi-sessione.

---

## 3. Visione: tre livelli separati

La proposta concettuale è separare nettamente tre livelli, già oggi distinti per runtime e
chat, e estenderli con un quarto:

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│  UI / sessioni                                                              │
│  • Profile list + editor          • ChatWindow (chatbot, già esistente)     │
│  • Settings: Local Backends, Harnesses, Prompt library   • AgentWindow (nuovo)│
└───────────────┬───────────────────────────────────────────────┬─────────────┘
                │ comandi/validazione                           │ eventi sessione
┌───────────────▼──────────────┐                  ┌─────────────▼─────────────┐
│ RuntimeBackend (D1/D2)       │                  │ HarnessBackend (nuovo)    │
│ llama.cpp, Fermion           │                  │ collider, pi, builtin     │
│ processo modello + /health   │                  │ ciclo agente + tool       │
│ HTTP OpenAI-compatible       │◄─────────────────│ client verso base-url     │
└───────────────┬──────────────┘   HTTP /v1/...   └─────────────┬─────────────┘
                │                                               │
        processo modello locale                         processo/sidecar harness
        (supervisor D2)                                 (o loop in-process per builtin)
```

- **RuntimeBackend**: possiede il processo del modello (LLM) e l'endpoint HTTP. Già fatto.
- **HarnessBackend**: possiede il ciclo agente (prompt → LLM → tool calls → osservazioni →
  risposta) e i tool. Non avvia il modello; si collega al profilo in esecuzione tramite
  `host:port` e nome modello.
- **Harness config**: entità persistita in `harnesses/<id>.json`, analoga a
  `backends/<id>.json`, con metadati, risoluzione launcher/versione, policy e opzioni.
- **Agent Window**: interfaccia parallela alla Chat, ma orientata a sessioni agente con
  tool, terminale, file, domande all'utente e skill visibili.

### 3.1 Perché non riusare il backend come harness

- Un runtime può servire sia chat sia agente; non tutte le coppie sono supportate (es.
  modello senza tool calling nativo; endpoint senza tool support; harness che richiede un
  formato specifico).
- Collider e Pi hanno opzioni proprie (effort, max steps, tool policy, MCP, skill, cwd,
  plugin) che non appartengono al profilo runtime.
- La lifecycle è diversa: il processo modello è **detached** e governato da Start/Stop del
  profilo; una sessione harness è tipicamente legata all'interfaccia agente, ha stato
  conversazionale e va fermata/ripresa in modo diverso.
- Separare i livelli mantiene il contratto RuntimeBackend già stabile e consente a un futuro
  runtime vLLM/altro di funzionare con gli stessi harness senza modifiche.

### 3.2 Cosa significa "lanciare i modelli dentro uno specifico harness"

Nella pratica, una sessione agente parte da un **profilo running** e crea un **Harness
session**:

1. il profilo fornisce `base_url = http://host:port/v1`, `api_key` eventuale, `model` id
   (alias del profilo, `served_model_name`, o primo `/v1/models`);
2. l'harness selezionato (Collider, Pi, builtin) avvia la propria sessione con:
   - endpoint del profilo;
   - workspace/cwd della sessione (default root workspace o cartella scelta);
   - policy tool (abilitati/disabilitati, approvazioni, accesso fuori workspace);
   - system prompt/prompt importato e skill visibili;
   - parametri agente (effort, temp, max tokens/step, ecc.);
3. l'Agent Window riceve eventi strutturati e mostra timeline agente + sidebar;
4. l'utente può inviare messaggi, rispondere a domande, approvare/rifiutare tool,
   interrompere un turno, chiudere la sessione.

Il runtime resta Running e supervisionato da llamanager: chiudere la sessione agente **non**
deve fermare il modello (coerente con "lo Stop esplicito è l'unico modo per terminare i
processi"). Viceversa fermare il profilo deve interrompere/bloccare la sessione agente
come già avviene per la chat.

---

## 4. Requisiti funzionali candidati

### 4.1 Harnesses come entità di prima classe

- Nuova cartella workspace `harnesses/` con file `harnesses/<id>.json`.
- Sezione **Harnesses** in Settings, parallela a **Local Backends**:
  - elenco con nome, tipo/adapter, versione rilevata, launcher/percorso, stato di salute,
    eventuale warning non bloccante;
  - CRUD: crea/modifica/elimina/duplica (almeno crea/modifica/elimina);
  - validazione live del launcher e del comando; campi opzionali con fallback `PATH` come
    per i Local Backends;
  - help esplicito su differenza runtime vs harness.
- Harness configurabili:
  - **Collider** (adapter dedicato);
  - **Pi** (adapter dedicato, fase successiva);
  - **Builtin** (harness minimo integrato di llamanager, vedi §5.4);
  - eventualmente **custom** in futuro (non in questa iterazione).
- Ogni harness dichiara capability e versione/VCG; mismatch non bloccante con warning
  giallo, coerente con D2.
- Il workspace accetta file scritti a mano/agente; errori non fatali; nessun installer o
  downloader di harness nell'app (stesso principio di D2: si consuma un'installazione
  esistente o un launcher su `PATH`/directory).

### 4.2 Associazione harness ↔ profilo ↔ sessione

Alternative da valutare (vedi §12):

- **A. Harness scelto per sessione** (raccomandato in bozza): l'Agent Window ha un
  selettore harness; il profilo resta puro runtime+modello. Nessuna modifica ai profili
  esistenti.
- **B. Harness di default nel profilo**: campo opzionale `harness` in
  `profiles/<id>.json` (default per l'Agent Window); richiede tolleranza schema e
  migrazione non forzata. Utile per "apri l'agente di questo profilo" con un click.
- **C. Un harness per Local Backend**: sconsigliato, mischia due responsabilità.
- **D. Harness come "tipo" di profilo**: sconsigliato, duplica profili e complica
  Discovery/LaunchSpec.

In bozza si raccomanda **A**, con eventuale **B** come campo opzionale aggiunto con
`#[serde(default)]` in un secondo momento, senza bumpare `schema_version` oppure con
migrazione leggera discussa.

### 4.3 Modalità di interazione

- **Chat** (esistente): resta invariata per conversazione semplice, parametri campione,
  nessun tool.
- **Agent** (nuova): bottone **Agent** nella runtime bar accanto a Chat (o menu `Chat /
  Agent`), abilitato se:
  - profilo running;
  - runtime backend supporta chat/tool calling (capability da dichiarare);
  - esiste almeno un harness configurato/valido (o builtin sempre disponibile);
  - endpoint raggiungibile.
- La sessione agente è per **un profilo running** + **un harness** + **un workspace/cwd**
  + **una conversazione**; può essere aperta in una finestra separata (`AgentWindow`)
  parallela a `ChatWindow`.
- Possibilità di aprire più sessioni in parallelo? In bozza: almeno una per finestra;
  multi-sessione da valutare in base a complessità UI e carico GPU/modello locale (di
  solito un modello serve una richiesta per volta su Mac; Fermion ha coda/slot).

### 4.4 Capacità minime dell'agente (baseline)

La richiesta esplicita dell'utente è un agente con:

1. **accesso al terminale** (esecuzione comandi shell nella workspace, output streaming,
   exit code, stop/timeout);
2. **harness basico per lettura/scrittura file** (almeno read file, write file, edit/patch,
   list dir; diff/anteprima prima o dopo la scrittura);
3. **question per l'utente** (l'agente pone una domanda strutturata e attende la risposta
   dell'utente in UI, con opzioni/testo libero, senza deadlock e con possibilità di
   annullare);
4. **estensione futura con set di skill visibili** (elenco skill abilitate per sessione,
   iniettate come prompt/moduli o esposte dal harness; l'utente vede quali skill sono
   attive e può abilitarle/disabilitarle).

Queste capacità devono essere **dichiarate dall'harness** (capability matrix) e mostrate
nella UI, non assunte implicitamente: Collider oggi ha file+terminale ma non ha un tool
`question` built-in; Pi potrebbe avere un set diverso.

---

## 5. Architettura proposta

### 5.1 Contratto `HarnessBackend`

Ispirato a `RuntimeBackend` (Adapter), ma con vita e responsabilità diverse. Bozza delle
responsabilità:

| Responsabilità | Dettaglio |
|---|---|
| **Identità** | id stabile dell'harness/adapter (`collider`, `pi`, `builtin`), nome visualizzato, versione rilevata/VCG (Collider 1.0.14; Pi da definire; builtin = versione app). |
| **Risoluzione launcher** | Per harness esterni: directory opzionale nell'Harness config, altrimenti `PATH` (stesso precedente D2: warning giallo non bloccante se non trovato e nessun path diretto configurato; errore rosso se directory diretta rotta). Per builtin: sempre disponibile, nessun launcher. |
| **Validazione config** | schema opzioni specifico dell'harness, campi obbligatori, directory launcher, eventuale compatibilità tra harness e runtime/profilo (es. tool calling richiesto). |
| **Capability** | dichiarazione esplicita: `terminal`, `file_read`, `file_write`, `file_edit`, `list_dir`, `search_files`, `ask_user`, `skills`, `mcp`, `plugins`, `approvals`, `thinking`, `multi_session`; può essere statica per adapter o derivata dalla versione/config. |
| **Schema opzioni** | opzioni comuni/personalizzate mostrate nella form (effort, max steps, temperature, max tokens, policy tool, extra_args, ecc.), validate come per i runtime. |
| **Comando/sessione** | costruzione deterministica di launch/session request: launcher, argv, cwd, env, base URL/model del profilo, API key locale se prevista, opzioni, tool policy, skill. |
| **Protocollo eventi** | canale strutturato (JSON lines su stdio/pipe o bridge) verso la UI: deltas testo/thinking, inizio/fine tool, output, exit code, diff, richiesta approvazione, domanda utente, errore, fine turno, statistiche. |
| **Input utente** | metodi per inviare messaggio, rispondere a domanda, approvare/rifiutare tool, annullare turno, chiudere sessione. |
| **Lifecycle sessione** | start/stop/cancel della sessione agente; gestione crash/timeout; nessun effetto sul processo del modello; coerente con stato profilo running/stopped. |
| **Discovery skill** | per harness che supportano skill: elenco skill disponibili/abilitate, metadati, visibilità in sidebar; per harness senza skill: capability assente. |
| **Versione/VCG** | rilevamento versione launcher (es. `collider --version`), warning non bloccante su mismatch, come D2. |

Il core deve restare Slint-free: la logica di sessione/eventi vive in `core`; la UI è
proiezione. Come per i runtime, si raccomanda di non introdurre plugin dinamici lato app:
gli adapter harness sono compilati; eventuali tool plugin/MCP sono configurazione
dell'harness (Collider `--tool-module`, `--mcp-config`), non plugin della UI.

### 5.2 File di configurazione Harness (proposta)

Nuova directory `harnesses/` nel workspace (aggiunta a `backends/`, `profiles/`,
`system-prompts/`). Esempio Collider:

```json
{
  "schema_version": 1,
  "id": "collider-1-0-14",
  "name": "Collider (v1.0.14)",
  "adapter": "collider",
  "directory": "/Users/riccardo/.local/bin",
  "options": {
    "effort": "low",
    "max_steps": 50,
    "allow_outside_workspace": false,
    "all_tools": false
  },
  "extra_args": []
}
```

Esempio builtin:

```json
{
  "schema_version": 1,
  "id": "builtin",
  "name": "Builtin agent",
  "adapter": "builtin",
  "options": {
    "terminal": true,
    "ask_user": true
  },
  "extra_args": []
}
```

Punti di design da decidere in intervista:

- **schema_version**: 1 per l'entità nuova (indipendente dallo schema dei backends), oppure
  un campo `version` unico; in ogni caso `deny_unknown_fields`, id slug = nome file,
  errori non fatali, scrittura atomica.
- **directory/launcher**: come D2, directory opzionale + fallback PATH; per Collider
  installato in `~/.local/bin` l'utente configura la directory diretta (oppure l'app
  potrebbe in futuro proporre automaticamente directory comuni, ma non è richiesto dalla
  specifica D2).
- **adapter** vs **mapping runtime**: il profilo fornisce l'endpoint; l'harness non
  duplica host/port/model. Un eventuale override `model`/`base_url` nella config harness
  va evitato o reso avanzato.
- **workspace/cwd**: default = root del workspace (o directory di lavoro della sessione);
  possibilità di scegliere una sottocartella per sessione; deve essere validato e
  canonicalizzato.
- **policy tool**: campi tipizzati e non solo stringhe libere (`allow_outside_workspace`,
  `all_tools`, `enabled_tools`, `approval_mode`, `network`); per harness esterni ciò che
  non è esposto va in `extra_args`.
- **skill**: in questa bozza nessuno schema skill persistente; eventuale lista cartelle/
  moduli/abilitazioni da definire quando si affronteranno le "skill visibili".

### 5.3 Relazione con profili, runtime e Chat

- Il profilo resta l'unione runtime + modello + config lancio (nessun campo obbligatorio
  nuovo).
- L'Agent Window si apre da un profilo running; usa lo stesso `base_url`/`model` resolution
  della Chat (alias profilo, `served_model_name` Fermion, fallback `/v1/models`).
- La Chat esistente resta la modalità chatbot; l'Agent Window è una modalità separata (non
  un toggle che rompe la chat). Un eventuale pulsante `Agent` nella runtime bar affianca
  `Chat`; abilitato solo se profilo running e harness compatibile selezionato.
- Fermare il profilo runtime mentre l'Agent Window è aperta interrompe il turno/stream e
  mostra stato non disponibile, come già succede per la Chat.
- Chiudere l'Agent Window non ferma il processo del modello; Stop del profilo non chiude
  necessariamente la finestra ma blocca input finché non torna running.
- Collider/Pi non devono avviare un secondo `fermion serve` quando collegati a un profilo
  llamanager: va passato `--no-autostart` (o base URL esplicito con endpoint già pronto)
  per evitare processi duplicati e conflitti di porta.

### 5.4 Harness minimo integrato ("builtin")

Ipotesi di lavoro: un harness **nativo in Rust nel core**, senza dipendenze esterne, che
parla con l'endpoint OpenAI-compatible del profilo usando tool calling e streaming SSE.
Serve da baseline e da fallback se Collider/Pi non sono installati o non sono compatibili.

Tool minimi proposti:

- `read_file(path, range?)` — lettura file testuale con limiti e protezione binari;
- `write_file(path, content)` — creazione/sovrascrittura controllata;
- `edit_file(path, old, new, replace_all?)` — patch testuale con match univoco;
- `list_dir(path?)` — elenco directory (eventualmente `search_files`);
- `terminal(command, timeout?)` — opzionale: shell nella workspace, stdin chiuso, output
  catturato/troncato, exit code;
- `ask_user(question, options?, allow_free_text?)` — domanda strutturata all'utente:
  il loop si sospende in attesa della risposta dalla UI, con annullamento del turno.

Requisiti del loop builtin:

- jail nella workspace con canonicalizzazione path/symlink e rifiuto di escape;
- approvazioni configurabili per scritture/terminale (almeno policy "chiedi sempre",
  "chiedi solo fuori workspace", "consenti"; default prudente da decidere);
- streaming di testo/thinking e eventi tool tramite lo stesso protocollo
  `HarnessEvent` usato dagli adapter esterni;
- limite step/token/context, gestione stop/cancellazione, cronologia in memoria;
- gestione robusta di modelli che rispondono con tool call testuali o malformati (Collider
  ha già fallback di estrazione; builtin dovrà avere una strategia minima o delegare a
  Collider per i modelli meno affidabili).

Vantaggi: indipendenza esterna, controllo totale su eventi/UI/domande, sandbox e test
unitari; è anche il modo più pulito per definire il protocollo eventi e l'Agent Window
prima di adattare Collider. Rischi: duplicazione parziale di un harness; va tenuto minimale
e dichiarato come "baseline", non come sostituto di Collider/Pi.

### 5.5 Opzioni di integrazione di Collider

#### Opzione A — Processo CLI (`collider cli` / `collider chat`) via pipe/PTY

- Avvio di `collider cli` (o `chat`) con `--base-url http://host:port/v1`, `--model`,
  `--no-autostart`, opzioni mappate e `cwd`; input su stdin, output su stdout/stderr.
- **Pro**: nessuna dipendenza Python/API interna; funziona subito con la v1.0.14 installata;
  processo isolato e killabile; si può offrire come adapter "sperimentale".
- **Contro**: l'output è testo/ANSI pensato per terminale, non eventi strutturati; tool
  call, output, diff e richieste di conferma vanno parsati da stdout con fragilità;
  `confirm` interattivo e domande utente dipendono da prompt testuali; niente `ask_user`
  built-in; difficile mostrare card tool/diff nell'Agent Window; PTY complesso su
  Windows; version drift rompe il parser.
- **Giudizio**: utile per spike/diagnostica o fallback "terminale embedded", ma debole
  come integrazione principale per l'interfaccia agente richiesta.

#### Opzione B — Bridge/sidecar Python strutturato (consigliata come prima integrazione ricca)

- Un piccolo processo sidecar (Python, avviato dall'app usando l'ambiente del tool Fermion
  già installato o un launcher configurato) importa `fermion._collider`
  (`AgentSession`, `ToolRegistry`, `register_builtin_tools`, `ColliderClient`,
  `MCPServerBridge`) e implementa un protocollo JSON-lines su stdio (o HTTP locale) verso
  il core Rust:
  - eventi: `turn_started`, `text_delta`, `thinking_delta`, `tool_call_started`,
    `tool_result` (output/stdout/stderr/exit_code/diff), `approval_request`, `question`,
    `turn_done`, `error`, `stats`;
  - comandi: `user_message`, `answer_question`, `approval_response`, `cancel`, `set_options`,
    `close`.
- `ask_user`: registrare un `ToolSpec` custom nel `ToolRegistry` del sidecar, così il
  modello vede un tool `ask_user` e il sidecar emette `question` verso la UI e attende la
  risposta; mappa perfettamente il requisito "question per l'utente".
- `confirm` di `AgentSession`: collegarlo a `approval_request` (y = allow once, a = always
  for session, n = deny) per approvazioni fuori workspace.
- Eventi di streaming: `AgentSession.run_turn` oggi scrive testo/thinking/tool su stream e
  restituisce il risultato finale; per un vero streaming strutturato il sidecar deve
  avvolgere il client/streaming (o usare `ColliderClient.stream_chat_completion` /
  hooking) oppure si adotta l'Opzione D. In bozza: verificare in uno spike quanto è
  invasiva questa wrappatura senza modificare il pacchetto installato.
- **Pro**: riusa il loop agente, i tool built-in, plugin Python e MCP di Collider; consente
  UI strutturata (tool card, diff, approvazioni, question); isolato in un processo
  controllabile; nessuna modifica al binario Python installato se il bridge vive nel
  sidecar.
- **Contro**: accoppiamento a API interne non pubbliche (`_collider`, prefisso privato);
  richiede Python/venv Fermion presente (già prerequisito per Fermion, ma non per
  llama.cpp puro); va gestito un protocollo e la compatibilità di versione; eventuale
  duplicazione di dipendenze; test più complessi (fake sidecar).

#### Opzione C — Protocollo eventi upstream / modalità JSON di Collider

- Proporre/ottenere da Collider una modalità non interattiva strutturata (es.
  `collider cli --json-events` o API SDK stabile) e consumarla dall'adapter Rust.
- **Pro**: integrazione pulita, stabile e testabile, indipendente da PTY e parsing umano;
  riutilizzabile da Pi se adotta un protocollo simile.
- **Contro**: dipende da modifiche esterne a Collider; non realizzabile in autonomia se non
  come fork/patch; tempi non controllati.
- **Giudizio**: direzione ideale a medio termine; nel frattempo il sidecar (B) può essere
  progettato con lo stesso schema di eventi per rendere sostituibile il trasporto.

#### Opzione D — Loop agente nativo in llamanager

- Implementare il ciclo agente e i tool in Rust (builtin di §5.4) e usare Collider solo
  come riferimento concettuale/tool esterni.
- **Pro**: massimo controllo, nessuna dipendenza Python, UI affidabile, testabile.
- **Contro**: non è "integrazione di Collider"; duplica funzionalità e manutenzione
  (tool call parsing, MCP, skill, plugin); Collider evolve più velocemente.
- **Giudizio**: ottimo come harness builtin, da non confondere con l'adapter Collider.

#### Raccomandazione di bozza

1. Definire subito **`HarnessBackend` + protocollo eventi + Agent Window** con un harness
   **builtin** (§5.4) per validare UX, tool card, terminale, domande e approvazioni.
2. Implementare **adapter Collider** basato su **bridge/sidecar** (Opzione B), con schema
   eventi progettato per un futuro assorbimento upstream (Opzione C); evitare di basare
   l'esperienza su parsing di CLI testuale salvo modalità "raw terminal" separata.
3. Trattare **Pi** come secondo adapter di verifica del contratto; non specializzare il
   core su Collider.
4. Non reintrodurre Collider nel contratto dei runtime: l'harness è sopra l'endpoint del
   profilo.

### 5.6 Adapter Pi (indicazioni)

- Configurazione analoga a Collider ma con launcher/protocollo propri; capability dichiarate
  (probabilmente file/terminale/approvazioni/skill; `ask_user` da verificare).
- Se Pi espone un protocollo eventi/JSONL/API, adattarlo; se solo CLI, valutare un bridge
  analogo o rimandare.
- Il documento non dichiara Pi "supportato" finché non c'è uno spike con la versione
  reale, il VCG e i test corrispondenti.

---

## 6. Interfaccia Agent parallela alla Chat

### 6.1 Principi

- **Parallela, non sostitutiva**: `ChatWindow` e `AgentWindow` condividono codice di
  supporto (controllo running/stopped del profilo, prompt library, sidebar ridimensionabile,
  styling, timer/tick, stop/streaming) ma hanno semantiche diverse.
- **Centralità della timeline agente**: l'utente deve vedere cosa fa l'agente, quale tool
  invoca, con quali argomenti, cosa restituisce, cosa sta per modificare, quando chiede
  permesso o fa una domanda.
- **Niente sorprese**: ogni azione distruttiva/fuori workspace deve essere visibile e
  soggetta alla policy; il terminale non deve sembrare una chat.
- **Effimera di default** (coerente con la Chat): conversazione e stato sessione in
  memoria; chiusura finestra termina la sessione. Persistenza/storico eventualmente in
  iterazione successiva.

### 6.2 Layout proposto

```text
┌──────────────────────────────── AgentWindow ────────────────────────────────┐
│ Header: profilo · harness (selector) · runtime host:port · stato running   │
├──────────────────────────┬─────────────────────────────────────────────────┤
│ Sidebar (resizable)      │ Timeline agente (scroll)                        │
│ • Profilo / runtime      │  [user] richiesta                               │
│ • Harness selector       │  [assistant] thinking (collapsible)             │
│ • Workspace/cwd          │  [assistant] testo                              │
│ • Policy tool            │  ┌─ tool call: terminal ───────────────────┐    │
│   - terminal on/off      │  │ $ pytest -q     [running|ok|error]      │    │
│   - approvazioni         │  │ output (expand/copia) ...               │    │
│   - fuori workspace      │  └─────────────────────────────────────────┘    │
│ • Parametri agente       │  ┌─ tool call: write_file (diff preview) ──┐    │
│   effort/temp/max tokens │  │ + nuova riga / - vecchia ...            │    │
│ • System prompt (import │  └─────────────────────────────────────────┘    │
│   dalla libreria)        │  ┌─ question per l'utente ─────────────────┐    │
│ • Skill visibili         │  │ Domanda ... [opzione A] [opzione B]      │    │
│   (fase successiva)      │  │ [testo libero] [Invia] [Annulla]         │    │
│ • Nuova sessione         │  └─────────────────────────────────────────┘    │
│   / Interrompi / Chiudi  │  [assistant] risposta finale                    │
├──────────────────────────┴─────────────────────────────────────────────────┤
│ Composer (textarea, Invia, Stop/Interrompi) · stato/token/velocità         │
└─────────────────────────────────────────────────────────────────────────────┘
```

Elementi chiave:

- **Selettore harness** in sidebar/header: `builtin`, `Collider`, `Pi` (solo quelli
  configurati/validi); cambio harness consentito a sessione nuova, non a metà turno.
- **Workspace/cwd**: default workspace root; pulsante per scegliere cartella; path
  mostrato sempre; policy fuori workspace esplicita.
- **Policy tool**: terminale, lettura/scrittura file, approvazione (sempre / fuori
  workspace / mai), `all_tools`/tool extra, MCP/plugin se configurati. I controlli non
  supportati dall'harness selezionato sono disabilitati/etichettati.
- **Parametri agente**: effort, temperatura, max tokens, max steps (dipende dall'harness);
  system prompt importabile dalla libreria (stessa UX della Chat) o personalizzato.
- **Skill visibili** (fase successiva): elenco skill attive/disponibili con descrizione e
  toggle per sessione; l'harness le espone o le inietta nel prompt; per harness senza
  supporto la sezione è nascosta.
- **Timeline**:
  - messaggi utente a destra, risposte agente a sinistra (stile coerente con Chat);
  - thinking collassabile, streaming live;
  - **tool card** per ogni chiamata: nome, argomenti compatti, stato
    (pending/running/ok/error/denied), output espandibile con copia, exit code per
    terminale, diff colorato per scritture/modifiche, output troncato con indicazione;
  - **question card** inline (non solo modale, per non perdere contesto): domanda,
    opzioni, input libero se consentito, Invia/Annulla; il turno resta sospeso finché non
    si risponde; stop/annulla sblocca;
  - **approval card** (`Consenti una volta`, `Consenti per la sessione`, `Rifiuta`) per
    comandi/modifiche secondo policy;
  - errori/non disponibilità non fatali; stato profilo stopped/bloccato come in Chat.
- **Composer**: invio messaggio (Cmd/Ctrl+Enter come Chat), pulsante Stop/Interrompi
  durante generazione/tool; possibilità di inviare messaggi solo quando il turno è
  concluso (o accodarli: da decidere).
- **Footer/stato**: turno in corso, step usati/max, token/velocità se disponibili, modello
  e endpoint.

### 6.3 Differenze rispetto alla Chat

| Aspetto | ChatWindow (esistente) | AgentWindow (nuova) |
|---|---|---|
| Modello | chatbot Q&A | ciclo agente multi-step con tool |
| Bubble | testo/thinking | testo/thinking + tool cards + diff + domande/approvazioni |
| Sidebar | prompt import + parametri campione | profilo/harness, workspace, policy tool, parametri agente, skill |
| Persistenza | effimera | effimera in bozza |
| Processi | non avvia/ferma modello | non avvia/ferma modello; sidecar/harness legato alla finestra |
| Stop | stop SSE | interrompe turno/tool in corso e termina processo sessione |

### 6.4 Domande all'utente (`ask_user`)

Formato evento proposto, indipendente dall'harness:

```json
{
  "type": "question",
  "id": "q-3",
  "prompt": "Quale directory di destinazione vuoi usare?",
  "options": ["src/", "tests/"],
  "allow_free_text": true,
  "context": "write_file richiesto fuori dalla workspace"
}
```

Risposta UI: `{ "id": "q-3", "answer": "src/", "cancelled": false }`.

- Se l'harness non ha un tool `question` nativo (Collider v1.0.14), il bridge/sidecar
  registra `ask_user` come `ToolSpec`; il builtin lo implementa nativamente.
- La domanda deve essere visibile nel contesto della timeline, con timeout solo se
  configurato (default nessuno), annullabile dall'utente; l'annullamento termina/blocca il
  turno in modo pulito.

### 6.5 Approvazioni e conferme

- Mappare la `confirm(question) -> y|a|n` di Collider su una card di approvazione:
  - `y`: consenti una volta;
  - `a`: consenti per la sessione (solo se il harness lo supporta; altrimenti memo nella
    UI/bridge con cautela);
  - `n`: rifiuta e restituisci motivo al modello.
- Default prudente: scritture e comandi chiedono conferma, salvo esplicita policy
  "consenti" nella sessione/config harness; fuori workspace negato di default
  (`allow_outside_workspace=false`).
- Le approvazioni non devono mai essere date automaticamente in modo silenzioso.

---

## 7. Sicurezza, workspace e policy

- **Local only**: nessuna telemetria, nessuna dipendenza di rete oltre all'endpoint locale
  del profilo e a eventuali tool espliciti (web/MCP) abilitati dall'utente.
- **Workspace jail**: path risolti con canonicalizzazione (symlink compresi) e confinati
  nella directory di lavoro della sessione; il flag "fuori workspace" resta esplicito e
  soggetto ad approvazione. Riusare le regole Collider (`_is_outside`,
  `allow_outside_workspace`) come riferimento, ma implementarle anche nel builtin.
- **Terminale**: esecuzione in sottoprocesso con stdin chiuso, timeout configurabile,
  output troncato, exit code; approvazione secondo policy; nessun terminale interattivo
  nello stream (eventuale PTY solo per harness esterni che lo richiedono).
- **File**: lettura/scrittura/edit con limiti dimensione, rilevamento binari, diff
  visualizzato prima/dopo, backup o rifiuto per file troppo grandi; errori non fatali.
- **Segreti**: nessuna API key salvata; per Collider l'`--api-key` locale default
  `fermion-local` non è un segreto; eventuali chiavi esterne restano fuori dai file di
  configurazione/harness config.
- **Prompt injection / tool danger**: i contenuti letti da file/terminale non sono
  istruzioni; l'agente può proporre azioni pericolose, quindi approvazione umana per
  comandi/modifiche e niente esecuzione automatica di rete di default; `--all-tools` e
  MCP disattivati di default.
- **Isolamento processo**: sidecar/harness in processo separato con working directory
  controllata; kill su chiusura finestra/cancel; nessun child orfano; non deve mai
  terminare il processo del runtime.
- **Privacy**: sessioni effimere in memoria; eventuali log/audit solo se richiesti in
  futuro e locali.

---

## 8. Lifecycle, processi e interazione con il runtime

### 8.1 Due tipi di processi

- **Processo modello** (runtime): detachato, supervisionato da `Supervisor` (D2), uno per
  profilo, sopravvive alla chiusura dell'app. Governato da Start/Stop/Restart del profilo,
  discovery/adoption D3.
- **Processo sessione harness** (Collider/Pi sidecar): legato all'Agent Window/sessione
  agente, non detachato; viene chiuso quando la sessione viene chiusa/annullata (con
  chiusura pulita del pipe e kill di fallback). Non deve sopravvivere come processo orfano
  e non va confuso con i processi modello nella process list/discovery.
- **Harness builtin**: nessun processo separato; loop nel core/thread di sessione, con
  cancellazione cooperativa e timeout tool.

### 8.2 Avvio sessione

1. L'utente ha un profilo Running (verificato come per Chat).
2. Seleziona l'harness (e cwd/policy se modificabili) e invia il primo messaggio.
3. Il core crea la sessione: per Collider/Pi avvia il launch command con base URL/model del
   profilo e `--no-autostart` (nessun nuovo `fermion serve`), cwd e opzioni; per builtin
   prepara il contesto/tool.
4. La sessione entra in `starting` → `ready` (handshake/versione) → `idle`; al primo
   messaggio `running` (turno) con eventi live; `stopping` su Stop/chiusura; `error` su
   crash/timeout/errore protocollo non recuperabile.
5. Se l'harness non risponde/handshake fallisce: errore non fatale nella finestra con
   dettagli (stderr/log), nessun impatto sul profilo.

### 8.3 Stop, chiusura, crash

- **Interrompi turno**: invia cancel al loop agente/sidecar; per Collider mappa
  Ctrl-C/`_close_interrupted_turn`/chiusura stream; per builtin segnala interruzione al
  prossimo punto sicuro e termina il tool in corso se possibile.
- **Chiudi finestra**: annulla il turno e chiude la sessione (sidecar terminato); **non**
  ferma il profilo runtime.
- **Profilo fermato/riavviato**: la sessione resta aperta ma non disponibile (input
  disabilitato, messaggio chiaro) finché il profilo torna Running; un profilo riavviato con
  stesso host/port/model può riprendere; se l'endpoint cambia, richiedere riavvio sessione.
- **Crash sidecar**: stato `error` con messaggio e opzione "Nuova sessione"; nessun
  processo modello toccato.
- **Adozione**: in questa bozza le sessioni agente **non** vengono scoperte/adottate al
  riavvio app (sono effimere). Eventuale persistenza/ripresa è fuori scope.

### 8.4 Concorrenza e capacità

- Un modello locale può servire una richiesta per volta (salvo slot Fermion/parallel
  llama.cpp): più sessioni agente sono possibili ma vanno gestite code/timeout; in bozza
  si parte con una sessione per finestra, più finestre consentite se il profilo accetta
  richieste (la UI mostra errori del server).
- Il sidecar/agent loop non deve auto-avviare un secondo server; base URL sempre dal
  profilo selezionato.

---

## 9. Persistenza, moduli core e API proposte

### 9.1 Persistenza

- Nuova directory workspace `harnesses/<id>.json`; `schema_version: 1`; loader tollerante
  come per backends/profiles (file invalido → issue non fatale, resta escluso; file validi
  caricati); scrittura atomica; watcher su `harnesses/` come sulle altre directory;
  validazione di id/nome/adapter/executable/options.
- Nessuna persistenza di conversazioni/sessioni in bozza (come Chat). `settings.json`
  può in futuro contenere preferenze (default harness/workspace agente) solo se deciso.
- `profiles/<id>.json`: nessuna rottura; eventuale campo opzionale `harness` (default) da
  decidere in intervista, con `#[serde(default)]` e senza forzare migrazione dei file
  esistenti.
- Catalogo skill (fase successiva): probabile cartella `skills/` o elenco configurabile;
  da specificare separatamente.

### 9.2 Moduli core (proposta)

```text
manager/core/src/
├── harness/
│   ├── mod.rs        HarnessAdapter trait, registry, capability, config validate,
│   │                 launch/session request, eventi e comandi utente
│   ├── builtin.rs    loop agente nativo + tool file/terminale/ask_user + policy
│   ├── collider.rs   adapter Collider: launcher/versione/config/opzioni,
│   │                 bridge sidecar JSONL (o comando raw terminale come fallback)
│   └── pi.rs         adapter Pi (fase successiva)
├── harness_bridge/   (o dentro collider.rs) protocollo con sidecar Python:
│                     spawn, framing JSONL, handshake, cancel, stderr capture
├── agent.rs          sessioni/eventi/tool card model condivisi con UI
└── store.rs          + load/save/validate harnesses, watcher
```

- `core` resta Slint-free; la UI (controller/draft/view) espone `HarnessDraft`, riga
  harness, form opzioni schema-driven, stato sessione e timeline come modelli Slint.
- Nuova finestra Slint `AgentWindow` (o componente condiviso con Chat per sidebar/bubble/
  splitter) + `state.slint`/`actions` dedicati; riuso di prompt library, TextArea,
  selectable text, pensieri collassabili, drag sidebar.
- File sidecar Python (se opzione B): script incluso nel repo o generato/avviato via
  interprete del tool Fermion; protocollo versionato e testabile con un fake sidecar.

### 9.3 Schema eventi candidato (bozza)

```json
{"type":"turn_started","turn":1}
{"type":"text_delta","text":"..."}
{"type":"thinking_delta","text":"..."}
{"type":"tool_call_started","id":"tc-1","name":"read_file","args":{"path":"README.md"}}
{"type":"tool_result","id":"tc-1","ok":true,"output":"...","exit_code":null,"diff":null}
{"type":"approval_request","id":"ap-1","tool":"terminal","command":"rm -rf ...","outside_workspace":false}
{"type":"question","id":"q-1","prompt":"...","options":["..."],"allow_free_text":true}
{"type":"turn_done","ok":true,"steps":3,"stats":{"tokens":123,"speed_tps":12.3}}
{"type":"error","message":"..."}
```

Comandi UI → harness: `user_message`, `answer_question`, `approval_response`, `cancel`,
`set_options` (ove supportato), `close`. Per il builtin lo stesso schema è prodotto in
Rust; per Collider il sidecar traduce da/verso `AgentSession`/`ColliderClient`; per Pi
l'adapter traduce dal protocollo Pi.

---

## 10. Strategia di test (bozza)

### 10.1 Suite automatica (veloce, senza runtime/harness reali obbligatori)

- **Unit core**: config harness (serde, id/file, validazione, directory/PATH con warning
  giallo non bloccante), risoluzione/versione launcher, capability per adapter, schema
  opzioni, costruzione launch request (base URL/model dal profilo, `--no-autostart`),
  parser/protocollo eventi JSONL, mappatura approvazioni `y/a/n`, domande `ask_user`.
- **Builtin harness**: tool file con jail/canonicalizzazione/symlink, limiti dimensione/
  binari, edit/match univoco, terminale con timeout/stdin chiuso/output troncato/
  cancellazione, ask_user sospensione/risposta/annullamento, limite step/context,
  streaming fake server OpenAI (tool calling incluso), errori non fatali.
- **Bridge Collider**: test con fake sidecar JSONL (eventi/tool card/domanda/approvazione/
  cancel/crash); eventuale test di parsing `collider --version`/help senza avviare il
  modello; nessuna dipendenza da pesi/Neutrino-2 nella suite automatica.
- **UI headless**: CRUD Harnesses in Settings (come Local Backends, inclusi warning e
  validazione), apertura AgentWindow da profilo running, selettore harness/workspace/
  policy, timeline con tool card e diff, question card (risposta/annullamento blocca/
  sblocca), approval card (consenti/rifiuta), stop turno, chiusura finestra senza fermare
  il profilo, profilo fermato mentre agente aperto. Usare un fake harness/adapter o fake
  sidecar deterministico; nessun Collider/Pi reale nei test automatici.
- **Regressione**: Chat e D1–D2 restano invariati; legacy llama.cpp continua a funzionare.

### 10.2 Test manuale live (non automatico)

- Con Collider reale installato e Neutrino-2 scaricato (contesto ridotto, es. 8K/32K):
  crea harness Collider con directory diretta, apri profilo running, avvia AgentWindow,
  chiedi di leggere un file, creare/modificare un file temporaneo nella workspace,
  eseguire un comando terminale (es. `echo`/`ls`), verificare card e diff, provare
  `ask_user` (se esposto dal bridge), approvare/rifiutare un'azione fuori workspace,
  interrompere un turno, chiudere la finestra e verificare che il profilo resti running;
  ripetere la verifica anche con Pi quando disponibile.
- Questo test è manuale per la lentezza del caricamento modello, come D2.

---

## 11. Roadmap consigliata (bozza)

1. **Fase 0 — Spike tecnico** (breve): verificare sul Collider 1.0.14 installato:
   - come avvolgere `AgentSession`/`ColliderClient` per emettere eventi strutturati in
     streaming senza patchare il pacchetto;
   - conseguenze di versione/API interne e gestione sidecar Python;
   - fattibilità `ask_user` via `ToolSpec` custom e conferme via `confirm`;
   - osservare Pi reale per il contratto.
2. **Fase 1 — Fondamenta**: entità `harnesses/` + CRUD Settings + `HarnessBackend` trait
   + capabilities + eventi/comandi + Loader/validation/test unitari; definire protocollo
   JSONL e lifecycle sessione.
3. **Fase 2 — Builtin harness + Agent Window**: loop agente minimo con file read/write/edit,
   terminale e `ask_user`, timeline/tool card/approvazioni/domande, stop/chiusura,
   test headless; rende l'Agent Window utilizzabile subito anche senza Collider/Pi.
4. **Fase 3 — Adapter Collider**: bridge sidecar con tool built-in/plugin/MCP di Collider,
   `--no-autostart`, base URL/model dal profilo, approvazioni e domande; test fake sidecar
   + live manuale; eventuale CLI raw come modalità di fallback/terminal.
5. **Fase 4 — Adapter Pi e Skill visibili**: secondo harness come verifica del contratto;
   sezione skill visibili/abilitabili; eventuali MCP/plugin configurabili; valutazione
   persistenza sessioni e default harness nel profilo.

---

## 12. Rischi, punti aperti e domande per l'intervista

### 12.1 Rischi principali

- **API interne Collider instabili**: `fermion._collider` è pacchetto interno del tool
  Fermion; aggiornamenti possono cambiare `AgentSession`/client/tool. Mitigazione: VCG,
  bridge isolato, test di contratto, fallback builtin/CLI raw.
- **Streaming strutturato**: `AgentSession.run_turn` scrive su stream testuali; ottenere
  eventi granulari per tool/diff senza patchare Collider richiede wrappatura o contributo
  upstream. Va validato nello spike.
- **Doppio processo di lancio**: evitare che Collider avvii `fermion serve` quando esiste
  già il profilo; passare sempre `--no-autostart`/endpoint esplicito.
- **Sicurezza dell'agente**: terminale e scrittura file sono potenti; serve policy +
  approvazioni + jail robusto, soprattutto per builtin e harness esterni.
- **Duplicazione builtin/Collider**: mantenere il builtin minimale e dichiarato baseline,
  non farlo crescere a prodotto separato senza decisione.
- **Complessità UI/state**: sessione multi-step, tool card, domande, approvazioni, cancel
  concorrenti con timer runtime/chat; riusare pattern già collaudati (RefCell/controller,
  modelli persistenti, test headless).
- **Pi sconosciuto**: non dichiarare supporto finché non c'è verifica su versione reale.
- **Skill**: formato e visibilità richiedono una specifica propria; non bloccare la
  baseline file/terminale/question.

### 12.2 Domande aperte da sottoporre all'utente

1. **Harness builtin**: vuoi un harness minimo integrato in Rust come baseline
   indipendente (file + terminale + ask_user), oppure l'Agent Window deve funzionare solo
   con harness esterni (Collider/Pi) e rimandare il builtin?
2. **Integrazione Collider**: preferisci partire da bridge sidecar strutturato (ricco ma
   accoppiato a Python/API interne), CLI raw (semplice/robusto ma senza card/diff), o
   attendere un protocollo JSON upstream?
3. **Sessione**: harness scelto per sessione (raccomandato) o salvato come default nel
   profilo? Un solo harness per profilo o selezionabile ogni volta?
4. **Agent Window**: finestra separata parallela alla Chat (raccomandata) o modalità
   dentro la ChatWindow? Si vuole poter aprire Chat e Agent contemporaneamente sullo
   stesso profilo?
5. **Terminale**: abilitato di default con approvazione, disabilitato di default, o solo
   opt-in per harness? Comandi consentiti sempre nella workspace o sempre con conferma?
6. **File**: quali tool minimi nella baseline (`read_file`, `write_file`, `edit_file`,
   `list_dir`, `search_files`)? Diff obbligatorio prima di applicare modifiche o solo
   visualizzazione dopo?
7. **Question per l'utente**: va esposta come tool `ask_user` anche a Collider via
   bridge? Formato domanda: solo testo + opzioni + testo libero? Annullamento consentito?
8. **Skill visibili**: per la prima iterazione basta vederle/abilitarle nella sidebar o
   vuoi già un formato/cartella specifica (prompt/moduli/plugin)? Come si manifestano per
   Collider/Pi?
9. **Persistenza**: sessione agente effimera come Chat (raccomandato) o storico sessioni
   persistito su disco/esportabile?
10. **Multi-sessione/concorrenza**: una sessione agente per finestra o più sessioni
    contemporanee sullo stesso profilo? Cosa fare se il modello è occupato?
11. **Pi**: esiste già un'installazione/versione di Pi da studiare in ambiente, o va
    rimandato a dopo Collider?
12. **Scope D3/harness**: le sessioni harness sono un nuovo deliverable indipendente e
    non vanno scoperte/adottate al riavvio app come i processi modello, giusto?
13. **UI setup**: gli Harnesses vanno in Settings come sezione separata da Local Backends
    (consigliato) o in una finestra/route dedicata? Il launcher usa lo stesso pattern
    directory/PATH con warning giallo di D2?

---

## 13. Criteri di accettazione candidati (bozza, da confermare)

1. Settings → **Harnesses**: CRUD completo, file `harnesses/<id>.json` validato,
   watcher/refresh, warning non bloccante su launcher/versione, nessun installer.
2. `HarnessBackend` registry con builtin + Collider (e Pi quando verificato); capability
   e VCG dichiarati e testati; nessuna modifica al contratto RuntimeBackend.
3. Da un profilo Running si apre **AgentWindow** parallela alla Chat; il modello resta
   nel processo del profilo (nessun auto-start duplicato); chiudere l'agent non ferma il
   profilo; fermare il profilo gestisce la sessione.
4. Sessione agente: invio messaggi, streaming testo/thinking, tool card con esito/output,
   lettura/scrittura/edit file con diff, terminale con comando/output/exit code,
   interruzione turno, errore non fatale.
5. **Question all'utente**: domanda strutturata mostrata in UI, turno sospeso, risposta/
   annullamento funzionanti (builtin e bridge Collider).
6. **Approvazioni**: policy configurabile; approvazione/rifiuto di operazioni fuori
   workspace (y/a/n) visibile e rispettato; default prudente.
7. **Sicurezza**: path jail/canonicalizzazione testati; nessuna scrittura fuori workspace
   senza consenso; output troncato; nessun segreto persistito.
8. Test automatici verdi con fake harness/sidecar/fake server; test live manuale
   Collider+Neutrino-2 ridotto eseguito e documentato; Chat/D1–D2 invariati.
9. Skill visibili (se in scope) elencate e abilitabili per sessione, con capability
   dichiarata dall'harness e fallback nascosto se non supportate.

---

## 14. Riferimenti

- `manager/SPEC.md` — architettura D1 e contratto adapter originale.
- `manager/SPEC-D2.md` — runtime backend generalizzato, VCG, Fermion/Neutrino-2,
  esclusione esplicita di Collider da D2.
- Implementazione corrente: `manager/core/src/adapter/*`, `manager/ui/src/controller.rs`,
  `manager/ui/src/draft.rs`, `manager/ui/src/view.rs`, `manager/ui/ui/*.slint`.
- Collider installato (v1.0.14): `~/.local/bin/collider`,
  `~/.local/share/uv/tools/fermion-research/lib/python3.12/site-packages/fermion/_collider/`
  (`cli.py`, `agent.py`, `client.py`, `tools.py`, `mcp.py`).
- Output `collider tools`: built-in `read_file`, `write_file`, `edit_file`, `list_dir`,
  `search_files`, `terminal`; extra opzionali `web_fetch`, `delete_file`, `move_file`.
- Runtime Fermion / Neutrino-2 e server di prova: vedi SPEC-D2 e `README.md`.

---

*Fine bozza — ProfondaRicerca (DeepSeek), 2026-12-29.*
