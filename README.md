# Reactome Curator Tool — LLM Gene→Pathway Annotation Pipeline

A curator-assist tool that drafts a Reactome annotation for a gene: it finds the relevant
literature, extracts the biochemical reactions from the full text, and converts them into
draft Reactome data-model instances with a QA report telling a human curator exactly what to
fix. **It produces a reviewed draft, not a finished annotation** — see [How to read the
result](#how-to-read-the-result).

The whole pipeline runs from one command:

```bash
conda run -n reactome_ai python run_curator.py "GENE"
```

There is a second way in: a **RESTful service** (`curator_llm/`) that annotates **one paper** (a PubMed ID
or an uploaded PDF), lists what needs a curator's attention, and lets the curator refine the draft by chat.
The curator-tool-frontend uses it, and you can call it directly. See
[Running the REST service](#running-the-rest-service-paper-annotation-and-chat).

---

## Table of contents
- [What it does](#what-it-does)
- [Architecture: the 3 agents](#architecture-the-3-agents)
- [Key Details](#key-details) ← read this
- [Prerequisites](#prerequisites)
- [Install](#install)
- [Configuration (.env)](#configuration-env)
- [Running it](#running-it)
- [Running the REST service](#running-the-rest-service-paper-annotation-and-chat)
- [How to read the result](#how-to-read-the-result)
- [How full-text extraction works (Tool 4)](#how-full-text-extraction-works-tool-4)
- [Repository layout](#repository-layout)
- [Known limitations](#known-limitations)
- [Experimental: dense-retrieval investigation](#experimental-dense-retrieval-investigation-dense_retrieval)

---

## What it does

Given a gene symbol, the pipeline:
1. **Places** the gene into a Reactome pathway (even if the gene has no existing annotation).
2. **Retrieves** the most relevant papers from PubMed (or uses papers you supply).
3. **Extracts** biochemical reactions from those papers' full text.
4. **Converts** the reactions into Reactome data-model instances (entities, complexes, reactions, a pathway).
5. **QA-checks** the draft and emits a per-instance report of what a curator must fix.

Output for each gene lands in `results/`:
- `results/<gene>_curator_instances.json` — the draft annotation
- `results/<gene>_qa_report.json` — the QA findings (overall score + per-instance verdicts)

---

## Architecture: the 3 agents

`run_curator.py` runs three agents **synchronously** (no framework, no event loop). The loop
between the Curator and the Reviewer, and the retry cap, live in `run_curator.py` itself.

```
          ┌─────────────── adjustment (Reviewer's proposed knobs) ───────────────┐
          ▼                                                                       │
  Curator.run(gene, adjustment)  ──▶  Reviewer.review(result)  ──sufficient?──────┤ no
   (deterministic: 4 tools)          (LLM: decide + adjust)                       │
                                              │ yes / give_up / retry-cap hit      │
                                              ▼                                    │
   QA.check: build_instances → schema + Neo4j checks + LLM review → verdict   ◀────┘
```

**Agent 1 — Curator** (`reactome_llm/ReactomeCurator.py`), deterministic, calls four tools:
| Tool | Module | Does |
|---|---|---|
| 1. Pathway placement | `ReactomePathwayPlacement` | Predicts a Reactome pathway from interaction-partner enrichment (LLM-free). |
| 2. Literature retrieval | `ReactomeLiteratureExtractor` | Union keyword query → cross-encoder rerank → LLM judge selects the top papers. |
| 3. Full-text resolver | `ReactomeFullTextResolver` | Maps each selected PMID to a full-text source (local PDF / PMC XML / miss). |
| 4. Full-text analysis | `ReactomeFullTextAnalyzer` | Extracts reactions from the resolved full text (see [Tool 4](#how-full-text-extraction-works-tool-4)). |

Placement is computed **once** and reused by retrieval (as the rerank target), by the Reviewer, and by the instance builder.

**Agent 2 — Reviewer** (`ReactomeReviewer.py`), LLM (or `--no-llm-review` for rules): looks at
the Curator's result and returns `sufficient` / `retry` (with a proposed adjustment, e.g. broaden
the query) / `give_up`. It can only *propose* a retry — `run_curator.py` owns the cap
(`--max-attempts`, default 3).

**Agent 3 — QA** (`ReactomeQA.py`): turns the approved reactions into instances and validates them:
1. `build_instances` (`reaction_to_instances.py`) — LLM converts reactions → Reactome data-model instances.
2. **Deterministic schema check** — required fields (`class`, `displayName`) + referential integrity (every reaction/complex reference resolves to a defined entity — no "dangling" arrows) + optional JSON-schema validation against `resources/reactome_domain_model.json`. Structure, not biology; an invalid schema is a hard fail.
3. **Deterministic Neo4j merge check** — if a generated pathway already exists in Reactome, it's a **merge target**, not a conflict: the check pulls the reactions already curated in that pathway so the extracted ones can be added as *new* reactions rather than duplicating the pathway.
4. **LLM expert review** — one call scoring the whole draft: an overall `qa_score` **plus a per-instance verdict** for every instance that isn't curator-ready (`needs_revision`/`bad`); anything unlisted is `good`. A repair loop re-converts with QA's corrections up to a cap, keeping the best attempt.

---

## Key Details

- **A QA verdict of FAIL / NEEDS_REVISION is normal.** This is a curator-*assist* tool: the
  deliverable is a draft plus a precise fix-list. A `FAIL` means "here's a draft and exactly
  what a human must fix," not "the pipeline broke." A genuinely clean draft is rare for a
  richly-studied gene.

- **The overall `qa_score` hides good instances — so read the per-instance breakdown.** One
  score of `0.41` can be dragged down by a few bad instances while dozens are fine. The
  terminal prints `per-inst : 87 good · 43 needs-revision · 13 bad (of 143)` and names every
  flagged one; `flagged_instances` in the QA report has the same data. **Unlisted = good.**

- **How a PMID is recovered from a PDF (there's no PMID printed on a paper).** For a local PDF
  we read the **DOI off page 1**, then resolve DOI → PMID via NCBI esearch
  (`FullTextResolver.build_index`). Chain: `PDF → page-1 DOI → PMID`. A PDF with no page-1 DOI
  can't be identified and is skipped (logged as "unresolvable").

- **"has-data" vs "cold-start", and the placement gate.** The final `RESULT` block classifies
  the gene: *has-data* = the gene already has curated Reactome pathways (annotated); *cold-start*
  = none yet. The *placement gate* is `pass` when interaction-partner enrichment gives a confident
  pathway, `fail` when it doesn't (reactions, if any, come back unplaced for manual placement).

- **Full-text extraction runs as subprocesses.** Tool 4 (`fulltext_extractor.py`) shells out to
  `run_extraction.py` → `run_merge.py` → `run_review.py` (the tested CLIs). They *look*
  like standalone scripts but are a live part of the pipeline — don't delete them.

- **Two MongoDBs, one server.** MongoDB (`:27017`) holds **two** databases the pipeline uses:
  `PUBMED_MONGO_DB` (cached PubMed abstracts) and `FIS_MONGO_DB` (Reactome functional-interaction
  partners, used for placement). Both must be present.

- **`--papers-only` skips retrieval.** When a curator already has the papers they want, point the
  tool at a folder of PDFs and it annotates those directly (placement + extraction + QA), skipping
  Tool 2. It's a single attempt (nothing to retry without retrieval). See [Running it](#running-it).

---

## Prerequisites

- **Python 3.10** (conda env recommended; on this setup it's `reactome_ai`)
- **Neo4j** with a Reactome graph loaded (Bolt on `:7687`)
- **MongoDB** on `:27017` with two databases (abstracts + functional interactions)
- **API keys:** Anthropic (extraction/merge/convert/QA), OpenAI (`run_review.py` full-text review only), NCBI/PubMed (E-utilities)

---

## Install

Three steps — **all three are required**; the Python install alone will not run the pipeline.

**1. Python environment + dependencies:**
```bash
conda create -n reactome_ai python=3.10
conda activate reactome_ai
pip install -r requirements.txt
```
`requirements.txt` is the **single, authoritative** dependency list — install from it. (There is
deliberately no conda `environment.yaml`: a stale export from another machine caused more confusion
than it solved.) Core libraries: `anthropic`, `openai`, `langchain-*` / `langgraph`, `neo4j`,
`pymongo`, `sentence-transformers` + `flair` + `torch` (cross-encoder rerank), `PyMuPDF` (PDF
parsing), `pandas`/`numpy`/`scipy`, `pydantic`, `jsonschema`.

**2. Services + data** — a Neo4j Reactome graph and two MongoDB databases that live *outside* this
repo. **This is the step people miss.** See [Services & data you must set up](#services--data-you-must-set-up).

**3. `.env`** — API keys + connection strings. See [Configuration (.env)](#configuration-env).

---

## Configuration (.env)

Copy [`.env.example`](.env.example) to `.env` in the repo root (`cp .env.example .env`) and fill in your values (values loaded via `python-dotenv`; the Neo4j/Mongo vars can
alternatively live in your shell or `conda env config vars`):

```env
# --- API keys ---
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...              # used only by run_review.py (full-text cross-model review)
PUBMED_API_KEY=...                 # NCBI E-utilities (raises rate limit to 10/sec)
NCBI_EMAIL=you@example.com         # optional; NCBI politeness (default is hardcoded)
NCBI_TOOL=curator-tool-llm         # optional

# --- Neo4j (Reactome graph) ---
REACTOME_NEO4J_URI=bolt://localhost:7687
REACTOME_NEO4J_USER=neo4j
REACTOME_NEO4J_PWD=your_password
REACTOME_NEO4J_DATABASE=graph.db   # the Reactome graph DB name (NOT "reactome")

# --- MongoDB: PubMed abstract cache ---
PUBMED_MONGO_URI=mongodb://localhost:27017
PUBMED_MONGO_DB=pubmed_cache
PUBMED_MONGO_COLLECTION=abstracts

# --- MongoDB: Reactome functional-interaction partners (for placement) ---
FIS_MONGO_DB=idg_pairwise
FIS_MONGO_GENE_INDEX=...            # collection name for the gene index
FIS_MONGO_RELATIONSHIPS=...         # collection name for the pairwise relationships
```

`run_curator.py` sets `TOKEN_PROFILE=1` itself, so per-gene token/cost accounting is on by default.

### Services & data you must set up

The `pip install` is **not enough** — the pipeline reads a Reactome graph and two Mongo databases
that are not shipped in this repo. This is what silently breaks a fresh setup, so do each explicitly:

**1. Neo4j — the Reactome graph.** Install Neo4j and load a **Reactome graph database** into it
(obtain it from Reactome's data downloads at <https://reactome.org> — the "Reactome Graph Database";
it is *not* in this repo). Point `REACTOME_NEO4J_URI/USER/PWD/DATABASE` at it. On this setup the DB
name is `graph.db` (not `reactome`). Sanity check: `run_curator.py` exits at startup if Bolt `:7687`
is unreachable.

**2. MongoDB — two databases on `:27017`:**
- **`PUBMED_MONGO_DB` (PubMed abstract cache)** This may need to be pre-loaded. See the script for details on how to load: [PubmedHandler.py](https://github.com/reactome-idg/fi-network-ml/blob/master/scripts/nlp/PubmedHandler.py).
- **`FIS_MONGO_DB` = `idg_pairwise` (functional-interaction partners, used for placement) — must be
  loaded separately.** This repo only *reads* it. The data is produced by the Reactome
  `org.reactome.idg.pairwise` Java project (`MainApp`), or copied from a machine that already has it
  (see migration below). **Without this DB, pathway placement finds no interaction partners** and
  cold-start genes can't be placed.

**3. Interaction flat files (`resources/interactions/`)** — BioGRID + IntAct, gitignored (large).
Suggest to download the latest version from the web sites listed in `resources/llm_interactions/README.txt`. However, if there are any parsing errors, use the versions as described in the file. These feed the non-Mongo interaction path (`ProteinProteinInteractionsLoader.load_interactions`).

**Moving the Mongo DBs between machines** (e.g. from a dev box to `curator.reactome.org`):
```bash
mongodump    --db idg_pairwise --out /path/to/backup
mongorestore --db idg_pairwise /path/to/backup/idg_pairwise   # same for the abstract-cache DB
```

### Tracked resource files (shipped in the repo)
- `resources/reactome_domain_model.json` — the Reactome schema QA validates against.
- `resources/ReactomePathwayGenes_Ver_91.txt` — pathway↔gene map for enrichment.

### Local caches (gitignored, auto-created under `data/`)
`fulltext_pdf/` (curator PDFs you point `--papers-dir` at), `fulltext_cache/` (downloaded PMC XML),
`abstract_cache/`, and `user_config.json` (remembers your last `--papers-dir`).

---

## Running it

*Note*: If you have already run conda activate reactome_ai (i.e. your local conda env has been activated) in the terminal, no need to add "conda run -n reactome_ai" before "python" below.

```bash
# One or more genes (full pipeline: retrieval → extraction → QA)
conda run -n reactome_ai python run_curator.py SHANK3
conda run -n reactome_ai python run_curator.py SHANK3 TANC1 CTTNBP2

# Point at a folder of curator PDFs (remembered for next time)
conda run -n reactome_ai python run_curator.py SHANK3 --papers-dir /path/to/pdfs

# Papers-only: skip retrieval, annotate ONLY the PDFs in the folder
conda run -n reactome_ai python run_curator.py SHANK3 --papers-only --papers-dir /path/to/pdfs

# Cheap smoke test (no full text, rule-based reviewer/QA — no LLM cost)
conda run -n reactome_ai python run_curator.py SHANK3 --no-full-text --no-llm-review --no-llm-qa
```

| Flag | Default | Meaning |
|---|---|---|
| `--papers-dir PATH` | prompt/last used | Folder of local full-text PDFs. |
| `--papers-only` | off | Skip retrieval; annotate only the PDFs in `--papers-dir`. Implies full text on; single attempt. |
| `--max-attempts N` | 3 | Curator↔Reviewer retries (full-text mode). |
| `--max-papers N` | 5 | Papers the retrieval judge selects. |
| `--no-full-text` | off | Retrieval + placement only, no extraction. |
| `--no-llm-review` | off | Rule-based Reviewer (free, deterministic) instead of the LLM. |
| `--no-llm-qa` | off | QA's deterministic checks only (skips the LLM expert review + per-instance verdicts). |

Prereqs are checked at startup — Neo4j (`:7687`) and MongoDB (`:27017`) must be reachable or the
run exits with a clear message.

---

## Running the REST service (paper annotation and chat)

`curator_llm/` is a [FastAPI](https://fastapi.tiangolo.com) service for working on **one paper at a time**. It is
separate from the gene-first pipeline above, shares its install and `.env`, and is what the curator-tool-frontend's
Paper2Path page talks to. Given a PubMed ID or a PDF it extracts the reactions, checks every supporting quote against
the paper, resolves identifiers against Reactome and UniProt, and produces a draft as **staged instances**. A curator
can then review the issues it found, ask for changes by chat (edits are only *proposed*; nothing changes until they are
accepted), and load the result into the curator tool.

### Start it

Use [`scripts/run_api.sh`](scripts/run_api.sh). It works from any directory, and uses the active Python environment if
it has uvicorn; otherwise it activates the conda environment `reactome_ai` (see [Install](#install)).

```bash
scripts/run_api.sh                  # local: 127.0.0.1:8000, in the foreground (Ctrl-C to stop)
scripts/run_api.sh --reload         # local, restart on code changes (for editing code)
HOST=0.0.0.0 scripts/run_api.sh     # server: listen on all interfaces
scripts/run_api.sh --daemon         # server: run in the background, log in logs/api.log, pid in logs/api.pid
scripts/run_api.sh --stop           # stop the background service
```

Any other argument is passed to uvicorn (for example `--log-level debug`). Environment variables, all optional:

| Variable | Default | Meaning |
|---|---|---|
| `HOST` | `127.0.0.1` | Address to listen on. |
| `PORT` | `8000` | Port to listen on. |
| `CONDA_ENV` | `reactome_ai` | Conda environment to activate if the active one has no uvicorn. |
| `WORKERS` | `1` | Keep it at 1, see [Running it for real](#running-it-for-real). |

Settings such as `SNAPSHOT_MODE` or `SESSION_STORE` are read from `.env` or the shell, as described below.

The script runs `python -m uvicorn curator_llm.main:app`; [Uvicorn](https://www.uvicorn.org) is the web server and
`curator_llm.main:app` names the module and the app inside it. You can also run that command yourself. Check it is up: open <http://localhost:8000/docs> (it lists every route; it cannot
send the bearer token, so make the calls with `curl` as below), or

```bash
curl -i http://localhost:8000/api/llm/sessions      # 401 Unauthorized: it is running and asking for a token
```

**What must be running first**

| Needs | Why |
|---|---|
| **curator-tool-ws** at `WS_BASE_URL` (default `http://localhost:9090`), with `GET /api/auth/verify` | every request is checked there; with ws down every call is refused |
| **Neo4j** with the Reactome graph | identifier lookups and the check for reactions Reactome already has |
| **Anthropic key** (`ANTHROPIC_API_KEY`) | extraction, the draft, QA and chat |

### Settings

Read from `.env` (the keys in [Configuration](#configuration-env) apply too):

| Variable | Default | Meaning |
|---|---|---|
| `WS_BASE_URL` | `http://localhost:9090` | curator-tool-ws, which verifies tokens and roles. |
| `SESSION_STORE` | `file` | Where sessions (one per annotation) are kept. `file`: one JSON file per session in a folder per user under `SESSION_DIR`, kept across restarts, nothing else needed. `mongo`: in MongoDB at `PUBMED_MONGO_URI`, also kept across restarts. `memory`: lost on restart, for development. |
| `SESSION_DIR` | `data/sessions` | Where the file store keeps sessions: `<SESSION_DIR>/<username>/<session id>.json`. Back it up to back up every curator's annotations. |
| `SNAPSHOT_MODE` | `record` | `record` saves every successful run, `replay` reuses a saved result instead of calling the models, `off` does neither. See [Fast iteration](#fast-iteration-without-calling-the-models). |
| `SNAPSHOT_DIR` | `data/snapshots` | Where saved results go. |
| `LLM_MODEL_<ROLE>` | see below | Model for one step, e.g. `LLM_MODEL_CHAT`. `CHAT_MODEL` still works. |
| `LLM_THINKING_<ROLE>` | per role | `on` or `off`: extended thinking. Off is much faster. |
| `CORS_ORIGINS` | `http://localhost:4200` | Comma-separated browser origins allowed to call the API. |
| `UPLOAD_DIR` | `data/uploads` | Where uploaded PDFs are kept, per user. |
| `LLM_REVIEW` | off | `1` also runs the OpenAI cross-model review (needs `OPENAI_API_KEY`). |

### Which model each step uses

All models are configured in one file, [`curator_llm/model_settings.py`](curator_llm/model_settings.py): edit its
`DEFAULTS`, or override a role with the variables above (roles `extraction`, `sections`, `merge`, `draft`, `chat`,
`gene`, `convert`, `review`). The file's header records what was measured: thinking off is ~4x faster for extraction
with the same quotes verified, Haiku is not a safe duplicate judge, extraction stays on `claude-sonnet-5` because
`claude-sonnet-5-5` finds fewer reactions, and the draft step uses `claude-sonnet-5-5` (about 2.7x faster than 4.6). (The embedding and cross-encoder models for retrieval,
and the scripts under `dense_retrieval/`, are not covered.)

### Authenticate

There is no separate login. Use a **curator-tool-ws** token, which the service verifies with ws on each request. The
account must have the `curator` role: no token or an invalid one gets `401`, a valid token without that role gets `403`.
Tokens are short-lived (about five minutes); the frontend refreshes them for you.

```bash
TOKEN=$(curl -s -X POST http://localhost:9090/api/auth/login \
          -H 'Content-Type: application/json' \
          -d '{"username":"YOUR_USER","password":"YOUR_PASSWORD"}' | tr -d '"')
```

Sessions are private: a session, its job and everything under it are visible only to the curator who started it
(anyone else gets `404`).

### Example: annotate a paper

```bash
API=http://localhost:8000/api/llm
AUTH="Authorization: Bearer $TOKEN"

# 1. Start from a PubMed ID (the paper must be open access in PubMed Central) ...
curl -s -X POST $API/sessions -H "$AUTH" -H 'Content-Type: application/json' \
     -d '{"pmid":"24751536","focus":"PINK1"}'
#    {"sessionId":"3f9c...","jobId":"a81d..."}        "focus" (a gene) is optional
#    ... or upload a PDF (up to 50 MB):
curl -s -X POST $API/sessions/upload -H "$AUTH" -F file=@paper.pdf -F focus=PINK1

# 2. Poll the job. It runs in the background: about 2-3 minutes for a typical paper, longer for a long one.
curl -s $API/jobs/JOB_ID -H "$AUTH"
#    {"id":"a81d...","status":"running","progress":"extracting reactions: 7/20 chunks","error":null}
#    status goes queued -> running -> done (or failed, with the reason in "error")

# 3. What needs a curator's attention
curl -s "$API/sessions/SESSION_ID/issues?status=open" -H "$AUTH"

# 4. The draft as staged instances: the JSON the curator tool's "load staged instances" takes
curl -s $API/sessions/SESSION_ID/export -H "$AUTH" > staged_instances.json

# 5. The quotes behind one instance (use a negative dbId from the export)
curl -s $API/sessions/SESSION_ID/instances/-5/evidence -H "$AUTH"
```

Piping the output through `jq` makes it readable.

### Research papers and review articles (direct evidence)

Reactome annotates from direct evidence, so by default a paper is treated as **research**: only reactions its own
results show are kept. A reaction whose every quote states earlier work ("WEE1 phosphorylates CDK1 on Tyr15
(refs. 1–3)") is left out. The extractor tags each quote `this_paper` or `cited`, and code (not the prompt) applies the
rule, in `curator_llm/services/direct_evidence.py`. What was left out is not lost: it is listed in an info issue
(`cited_only_left_out`) and in `results/<stem>_cited_only.json`. A reaction with at least one quote from the paper's
own data stays.

A **review article** reports cited work by nature, so it keeps those reactions. Which papers are reviews:

- **A PubMed ID**: PubMed's publication type decides ("Review", "Systematic Review", "Scoping Review",
  "Meta-Analysis"), looked up when the annotation starts (`services/paper_kind.py`, one request for all of a session's
  PMIDs). It matched all 8 papers of the ground-truth set; PMC's own article type did not. A PMID found to be a review
  gets an info issue (`paper_is_review`). If PubMed cannot be reached, the paper is treated as research and an info
  issue (`paper_kind_unknown`) says so.
- **A PDF**: research, unless the curator ticks it as a review (the front-end has a "Review" box per PDF; over the API,
  `review_files` in `POST /sessions/upload`, one form field per file name), or it has a PubMed ID (next section), in
  which case PubMed decides as for a PMID.
- **An override for every paper of a request**: `"review": true|false` in `POST /sessions`, `review=true|false` in the
  upload form, `--review` for `scripts/annotate_papers.sh` and `run_extraction.py`.

The session's paper list shows what was decided (`papers[].review`). A review and a research run of the same paper are
saved as different snapshots.

### The PubMed ID of an uploaded PDF

A PDF's reactions can only cite the paper (a LiteratureReference, filled in from PubMed when loaded into the curator
tool) if the paper's PubMed ID is known. The service finds it from the PDF itself (`services/paper_identity.py`): the DOI
on its first two pages, looked up in PubMed and accepted only when PubMed's title for it is printed there (a DOI on page 1
can be a cited paper's); otherwise the title (the largest text on page 1, or the PDF's title field), searched by its
distinctive words and accepted when PubMed's title matches closely. Content beats the file name: a PDF named
`39737163.pdf` may hold another paper. On 25 article PDFs it found every PubMed ID and none wrong; documents that are not
articles gave nothing. Preprints, papers not yet in PubMed and scans without text get no ID.

What is found is only offered; the curator keeps, edits or clears it:

- **Before annotating**: the front-end looks each chosen PDF up (`POST /papers/identify`, the PDF is not kept) and shows
  the ID under it, editable. It goes with the upload as `pdf_pmids` (a JSON object of file name -> PMID); an ID PubMed
  does not know is refused (422). The text still comes from the PDF; the paper, its reactions, their quotes and pathways
  cite the ID, and PubMed decides whether it is a review.
- **Afterwards** (sessions made before, or a paper indexed later): "Set PubMed ID" next to the PDF in the annotation, with
  "Find in PubMed" (`POST /sessions/{id}/papers/identify`, on the stored PDF). Saving (`PUT /sessions/{id}/papers/pmid`,
  `{source, pmid}`; empty removes it) updates the reactions from that PDF and clears the `paper_no_pmid` issue.

### Compartments, from the paper

In Reactome every physical entity sits in a compartment and every reaction lists the compartments it happens in. Papers
rarely say so in a field the extraction can fill (2 of 285 participants on four test papers), so after identifiers are
resolved one more step (`services/compartments.py`) places each participant **in each reaction**, from what the text
says. Code first finds the candidate passages: the sentences that name the participant (by its name, the paper's name,
UniProt synonyms or Reactome's names) together with a location word, ranked for the reaction. The model then only decides
which of those passages place it, and where; the passage is the recorded quote, and a participant with no passage is
never placed. Example: "beta-catenin accumulates in the cytoplasm before translocating to the nucleus where
it partners with TCF/LEF" puts beta-catenin in the nucleoplasm for that binding. Rules:

- Evidence only. Each placement is *stated* (the text says or clearly implies it) or *shown* (an experiment places it),
  with the passage it comes from. Without evidence nothing is set; a likely compartment from general knowledge is
  offered as a suggested fix the curator can accept (it then counts as the curator's assertion), never applied.
- A reaction can span compartments (a membrane receptor and a cytosolic partner, a translocation).
- One molecule placed in different compartments in different reactions becomes separate entities, as in Reactome: the
  reaction that places it elsewhere uses an existing participant of that molecule there ("CTNNB1 nuclear"), or a new one.
- Reactome supplies only the names (its compartments in real use); the existing Reactome instance of a placed molecule is
  then reused (by display name, else accession + compartment).

On by default; `COMPARTMENTS=0` turns it off. About $0.1-0.2 per paper (only the passages are sent). The reaction panel
shows each participant's compartment, how it was found and the passage.

### Checks on every draft

Every draft is checked before a curator sees it, and what the checks find is listed as issues; nothing is removed or
changed without the curator:

- **Automatic checks** (source `checks`, no model): a reaction whose every quote states earlier work (tagged cited, or
  carrying a reference such as "(ref. 43)"; not for review articles), whose quotes stating a result are all negative
  ("negligible", "did not") or all hedged ("may", "suggests"), whose quotes all come from Methods or describe a figure
  panel ("Western blot showing ..."), or that looks like another reaction the merge left apart (same catalyst, mostly
  the same inputs and outputs). For a cited-only or negative-only reaction a suggested fix proposes removing it.
- **The model's QA review** of each reaction (source `qa`), run automatically after the pipeline (`AUTO_QA=1`, the
  default; not for a replayed run; `--no-qa` on the command line). It asks first whether the reaction is a molecular
  reaction at all (a cell-level outcome, a structural contact, a hypothesis, the reason for an experimental step, an
  event of a tool or a negative result is not), then checks the catalyst, states, summation and evidence. It costs one
  model call per reaction, run concurrently (30 reactions: about 30 seconds). `POST /sessions/{id}/qa` runs it again.

### Several papers in one session

A session can take several papers (PubMed IDs and/or PDFs, up to `MAX_PAPERS`, default 10). Each paper is extracted on
its own (`PAPER_WORKERS` at a time, default 2), then the results are merged **within each paper and then across
papers**: a reaction that two papers describe becomes one reaction that cites both (see `run_merge.py` and
`docs/performance-tuning-results.md` for how the cross-paper stage works and what it costs).

**From the command line** no service is needed. `scripts/annotate_papers.sh` runs the same pipeline directly on your
machine (it needs the same `.env`, and Neo4j, as the service) and writes the results as files; there is no login, upload
or polling, and **no limit on the number of papers** (`MAX_PAPERS` belongs to the REST service; `PAPER_WORKERS` still
sets how many papers are read at once):

```bash
scripts/annotate_papers.sh paper1.pdf paper2.pdf --pmid 24751536 --focus PINK1     # one merged draft
scripts/annotate_papers.sh /path/to/pdf_folder --pmids "24751536 29168502"           # a folder plus PubMed IDs
scripts/annotate_papers.sh --pmid-file pmids.txt --name pink1_papers --out results
scripts/annotate_papers.sh /path/to/pdf_folder --separate                           # each paper on its own
```

Per draft, in `--out` (default `./annotations`): `<name>.staged_instances.json` (what the curator tool's "load staged
instances" takes), `<name>.issues.json`, `<name>.suggestions.json` (fixes suggested for some issues, as edits; none is
applied), `<name>.session.json` (papers, counts, tokens used), `<name>.evidence.json` (every quote with its paper, page
and section) and `<name>.annotation.json` (the whole annotation, see below). Finished results are skipped unless you
pass `--force`; `--help` lists everything.

#### Large runs: progress and resuming

A run over many papers can be interrupted (a lost connection, a rate limit, a closed laptop). Run **the same command
again** and it continues where it stopped:

- Each paper's extraction ends with a status next to it (`results/<stem>_extraction.status.json`): `complete`,
  `incomplete` (the model or PubMed Central could not be reached: worth another try) or `no_text` (not open access, or
  no usable text: another try will not change it). A model call that fails is retried (waits `EXTRACT_RETRY_WAITS`,
  default `5,20,60` seconds) before a chunk counts as failed, and a paper with a failed chunk is `incomplete`: it is
  kept out of the draft and reported, instead of being used with reactions missing.
- On the next run, a paper whose extraction is `complete` for the same paper, focus, review setting, model and prompt is
  reused (`[resume]` in the log); the others are extracted. Changing the model or the prompt makes every paper extract
  again. The merge's verdicts are cached too (`data/merge_cache`), so merging again is cheap.
- `<name>.progress.json` in `--out` says how the run ended (`complete`, `partial`: written, but a paper is incomplete
  or the merge failed, or `failed`) and lists each paper with its state and reason. Only a `complete` run is skipped
  next time; the summary line and the exit code (1) say when something is left to do.
- `--force` starts afresh: every paper is extracted again.
- The REST service is not affected: it always extracts afresh. An incomplete run is never saved as a snapshot.

```bash
scripts/annotate_papers.sh --pmid-file pmids.txt --name big_run     # interrupted, or "partial"? run it again
```

#### Papers listed in a spreadsheet

`scripts/annotate_spreadsheet.sh` annotates the papers an `.xlsx` (first sheet, or `--sheet NAME`; no Excel
library needed) or a `.csv` lists; `--where "Tier=Tier 1,Tier 2"` (repeatable) keeps only the rows whose column has one
of those values. Per row: the PDF named in the **PDF File Name** column when there is one (looked for next to the
spreadsheet and in its `pdf/` or `PDF/` folder, or `--pdf-dir`), otherwise the **PMID**, read from PubMed Central. The
PMC full text is downloaded into a `PMC/` folder next to the spreadsheet (`<PMCID>.xml`, from the **PMCID** column or
looked up; `--pmc-dir` to change it) and the workflow reads it from there. A PMCID is no promise of text: PMC gives only the
metadata of many articles ("the publisher does not allow downloading of the full text in XML form"), so the download is
checked for the article body. For a paper without text there, two publishers' text-mining APIs are used when their
keys are in `.env`, from the institution's network (VPN): Elsevier (`ELSEVIER_API_KEY`, also Blood, JBC and JPET, which it
hosts) gives the full text as XML, saved as `<PMID>.xml` in the PMC folder and read by PMID like PMC's own; Wiley
(`WILEY_TDM_TOKEN`, also FASEB J) gives the PDF. Then an open-access copy is looked up by DOI in Unpaywall
(needs `UNPAYWALL_EMAIL` or `NCBI_EMAIL`) and OpenAlex, the published version first, then the accepted manuscript, then a
preprint (`--no-preprints` to skip those); a downloaded PDF is used only when its first pages carry the paper's DOI or
title, and is saved as `<PMID>.pdf` in the PDF folder. PMC's and Europe PMC's web pages are never downloaded (PMC
forbids scripts fetching articles from its website), and most publishers refuse a script, so the rest are listed in
`pdf_to_download.tsv` with the publisher and why each failed. Download those by hand under the name given and run
again; `scripts/download_by_hand.sh pdf_to_download.tsv --pdf-dir pdf` helps: it opens the papers' pages in the browser
10 at a time (`--batch`) and moves each PDF you download (watching `~/Downloads`, `--downloads`) into the PDF folder as
`<PMID>.pdf`, once its DOI or title shows it is one of them. Column names can be changed
(`--pmid-column`, `--pmcid-column`, `--pdf-column`, `--id-column`).

```bash
scripts/annotate_spreadsheet.sh papers.xlsx --list              # what would be done (PDF or PMC per row); changes nothing
scripts/annotate_spreadsheet.sh papers.xlsx --download-only     # just the PMC full text, into PMC/
scripts/annotate_spreadsheet.sh papers.xlsx --rows 1-5 --no-qa  # try a few rows first
scripts/annotate_spreadsheet.sh papers.xlsx --jobs 3            # everything, 3 annotations at a time
scripts/annotate_spreadsheet.sh papers.xlsx --group-by "Drug(s)"   # one merged annotation per drug instead of per paper
```

Results go to `annotations/` next to the spreadsheet (`--out`): each annotation's result files (named
`<row>_pmid<PMID>`, in sheet order) and `summary.tsv`, one line per spreadsheet row: PDF or PMC, whether the full text
came, the annotation, how its run ended (`complete`, `no_reactions`, `partial`, `failed`), the paper's state and the
number of reactions. It resumes like the command line (see above): run the same command again after a stop. `--reuse DIR` (repeatable) takes
papers finished in an earlier run's results folder instead of running them again: matched by PMID (or a PDF named by
it), copied under this run's names, and shown as `(reused)` in the summary, without cost. `--owner
USER` adds each annotation to that curator's annotations for the front-end. PMC sometimes gives only an article's
metadata ("the publisher does not allow downloading of the full text in XML form"): such rows say so in the summary;
add their PDF to the spreadsheet to annotate them.

**Token usage and cost**: `summary.tsv` also has, per annotation, the model calls, input/output/cache-read/cache-write
tokens and an estimated cost in USD (on the first row of an annotation holding several papers), a row for combining
the hierarchy, and a `TOTAL` row. It is rewritten after each annotation finishes, and the log prints `[cost] ... so far
~$X`. Prices are in `curator_llm/pricing.py` (Anthropic list prices; override with `LLM_PRICES`, a JSON object of model
-> `{"input", "output", "cache_write", "cache_read"}` per million tokens). These are estimates: the Anthropic Console
has the bill.

**One pathway hierarchy for the whole spreadsheet** (`--hierarchy`): after annotating each paper, the script also
makes ONE annotation of them all, with a top pathway (`--title`, default the spreadsheet's name), a sub-pathway per
`--group-by` value (say, per drug), and under it a pathway per paper, named by its title (`--title-column`, default
`Title`). It is put together in code from the finished per-paper annotations, so nothing is extracted again: entities
are shared (one BCL2, one venetoclax), and a reaction that several papers of a group report becomes one reaction citing
all of them, listed under each of their pathways (the merge's duplicate judge decides, with its cached verdicts;
`--no-shared` keeps each paper's copy and asks nothing). Papers that ended without reactions, or not complete, are left
out and named. Their quotes, issues and QA results come along. It is written as `<title>.annotation.json` and
`<title>.staged_instances.json` in the results folder (and, with `--owner`, among that curator's annotations).

```bash
scripts/annotate_spreadsheet.sh papers.xlsx --jobs 3 --hierarchy --group-by "Drug(s)" --title "AML drug response"
```

#### Opening command-line results in the front-end

`<name>.annotation.json` is the whole annotation as the service keeps it (draft, quotes, issues, suggested fixes, QA
results, the papers' text), so a command-line run can be opened in Paper2Path like one started there: the reactions with
their issues and suggested fixes, the entities, the general issues, the network, chat and proposed edits. An annotation belongs to one curator, by their
login name. Two ways to give it to one:

1. **While annotating**: add `--owner USER`. The annotation is also saved among that curator's annotations, in the
   service's session folder (`SESSION_DIR` from `.env`, else `data/sessions` of this checkout; `--session-dir DIR` to
   name another).

   ```bash
   scripts/annotate_papers.sh paper.pdf --focus WEE1 --owner wgm
   ```

2. **Later**: add the file to a curator's annotations with `scripts/import_annotation.sh` (several files at once are
   fine). The same file is added only once; `--replace` overwrites it.

   ```bash
   scripts/import_annotation.sh annotations/paper.annotation.json --owner marija
   scripts/import_annotation.sh annotations/*.annotation.json --owner wgm --session-dir /path/to/data/sessions
   ```

Then reload the Paper2Path page, logged in as that curator: it is listed under **Your annotations**. The service reads
the session folder on every request, so no restart is needed.

**On the server** (production: `aws_curator_new`, see "Deploying to a Linux server"), copy the `.annotation.json` file there and add it
from the deployed folder, so it lands in the folder the running service uses:

```bash
scp annotations/paper.annotation.json aws_curator_new:/tmp/
ssh aws_curator_new
cd /usr/local/reactomes/Reactome/production/webbench/curator-tool-llm
.venv/bin/python -m curator_llm.annotation_files /tmp/paper.annotation.json --owner marija
chmod -R g+rwX data/sessions        # several people deploy there: keep the annotations group-writable
```

**In the front-end**, the Paper annotation page has one "Papers to annotate" form: type one or more PubMed IDs and/or add PDFs, then Annotate. Several papers start ONE annotation; its page lists the papers, and each quote says which paper it is from.

**Over the API** (what the front-end sends):

```bash
# several PubMed IDs
curl -s -X POST $API/sessions -H "$AUTH" -H 'Content-Type: application/json' -d '{"pmids":["24751536","29168502"],"focus":"PINK1"}'
# several PDFs, optionally with PubMed IDs
curl -s -X POST $API/sessions/upload -H "$AUTH" -F files=@a.pdf -F files=@b.pdf -F pmids="24751536 29168502" -F focus=PINK1
```

What a multi-paper session looks like:
- `GET /sessions/{id}` has `papers`: each paper's `source` tag (`PMID:24751536`, or the PDF's stored file name), `kind`,
  `pmid` and the `name` to show. `GET /sessions` has `n_papers`.
- Every quote (`evidence`) has `source`, the paper it is from, and `pmid` when the paper has one. A quote that appears
  word for word in two papers is attributed to the first (rare, except for duplicate copies of one paper).
- A reaction's `pmids` list every PubMed paper behind it. A PDF has no PMID, so a PDF-only reaction has none.
- Edits (proposals) may quote any of the session's papers; search and the chat's `search_paper` cover all of them.
- A paper that cannot be read (no open-access text, nothing reaction-like in it) is skipped, and listed in the issues
  (source `pipeline`); the rest still go through. If none can be read the job fails.
- Progress names each paper: `extracting reactions: paper 1: 7/20 chunks · paper 2: waiting`, then the merge stages.
- The per-paper model review (`LLM_REVIEW=1`) is not run for several papers. A request over `MAX_PAPERS` gets `422`;
  a refused upload (not a PDF, too large) leaves nothing saved.

### Example: chat and edits

```bash
# Chat streams its reply as server-sent events (-N stops curl buffering them)
curl -N -X POST $API/sessions/SESSION_ID/chat -H "$AUTH" -H 'Content-Type: application/json' \
     -d '{"message":"Which reactions does Reactome already have?","selectedDbIds":[]}'
#    event: tool       data: {"name":"find_existing_reactome","input":{}}      what it is doing
#    event: text       data: {"delta":"Two of the draft reactions..."}          the reply, in pieces
#    event: proposal   data: {"id":"p-001","summary":[...],"evidence":[...]}    an edit awaiting your decision
#    event: error      data: {"message":"..."}                                  a problem inside the turn
#    event: done       data: {"proposalIds":["p-001"],"usage":{"calls":2,"input_tokens":5878,"output_tokens":48,...}}
#                                                                              ends every turn that ran, with its tokens

# The assistant only PROPOSES edits. You decide:
curl -s $API/sessions/SESSION_ID/proposals?status=pending -H "$AUTH"
curl -s -X POST $API/sessions/SESSION_ID/proposals/p-001/accept -H "$AUTH"      # applies it
curl -s -X POST $API/sessions/SESSION_ID/proposals/p-001/reject -H "$AUTH"

# After accepting edits, export again to get the updated instances
```

A message refused up front (empty, or over 4,000 characters) gets a single `error` event and no `done`.

An edit that changes what a reaction *is* (its inputs, outputs, catalyst or regulators) must carry a quote that is
found in the paper, or be marked as a curator assertion; a quote that is not in the paper is refused.

### All endpoints

Every route is under `/api/llm` and needs the bearer token.

| Method and path | Purpose |
|---|---|
| `GET /whoami` | Who the token belongs to. |
| `POST /sessions` | Start from a PMID, `{"pmid": "...", "focus": "GENE"}`, or from several, `{"pmids": ["...", "..."]}`, merged into ONE draft → `202 {sessionId, jobId}`. |
| `POST /sessions/upload` | Start from PDFs: multipart `file` (one) or `files` (several), optional `pmids` (comma or space separated, to add PubMed papers) and `focus` → `202`. See [Several papers in one session](#several-papers-in-one-session). |
| `GET /sessions` | Your sessions. |
| `GET /sessions/{id}` | One session: status, progress, reactions, counts. |
| `DELETE /sessions/{id}` | Delete one of your sessions for good, with the PDFs uploaded for it → `204`. `409` while it is still queued or running. |
| `GET /jobs/{jobId}` | Progress of the background job. |
| `GET /sessions/{id}/issues` | Everything needing attention (`?status=open\|resolved\|dismissed`). |
| `PATCH /sessions/{id}/issues/{issueId}` | `{"status": "resolved"\|"dismissed"\|"open"}`. |
| `GET /sessions/{id}/export` | The draft as staged-instances JSON. |
| `GET /sessions/{id}/instances/{dbId}/evidence` | The quotes behind one instance. |
| `GET /sessions/{id}/reactions/{key}` | One reaction with its participants and evidence. |
| `GET /sessions/{id}/paper/search` | Search the session's papers (`?q=`, `&section=`, `&limit=`, `&source=` for one paper); each hit says which paper it is from. |
| `GET /sessions/{id}/usage` | Language-model tokens spent, per step (extraction, merge, review, draft, reaction checks, chat) with totals. |
| `GET /sessions/{id}/network` | The reactions and their entities as nodes and edges, for drawing a network. |
| `GET /sessions/{id}/existing`, `POST /sessions/{id}/existing/check` | Draft reactions Reactome already seems to have; recheck. |
| `POST /sessions/{id}/qa/{key}` | Check one reaction (`?llm=false` for the rule checks only). Returns a `priority` (`fix_first`, `fix`, `review`, `ok`), a one-sentence `summary`, and the findings most serious first. |
| `POST /sessions/{id}/qa` | Check every reaction at once (about 15 s for 11 reactions) and return them most urgent first, with the findings recorded as issues. |
| `GET`, `POST /sessions/{id}/proposals` | List, or submit your own edit as an RFC 6902 patch. |
| `POST /sessions/{id}/proposals/{pid}/accept` , `/reject` | Decide a proposed edit. |
| `DELETE /sessions/{id}/reactions/{key}` | Remove a reaction, as the curator's own decision (no quote needed). Recorded as an accepted proposal, so issues, QA, suggestions and other pending proposals (now stale if they no longer apply) follow. |
| `POST /sessions/{id}/suggestions` | Make the suggested fixes for the draft as it is now (also made when the session is created and after each accepted edit); returns the pending ones. They are proposals with actor `suggestions`: nothing changes until one is accepted. |
| `GET`, `POST /sessions/{id}/chat` | Read the conversation; send a message (streams). |

The machine-readable contract is [`docs/openapi.json`](docs/openapi.json); regenerate it after changing the API with
`python scripts/export_openapi.py`.

### Fast iteration without calling the models

Extraction and merging take a minute or two of LLM calls for a typical paper (more for a long one). Every successful run is saved under `data/snapshots/`, and
with `SNAPSHOT_MODE=replay` the service serves a saved result instead of running the pipeline, so a ready session
appears in about a second:

**How to use replay mode**

1. **Record once.** Annotate the paper normally (the default `SNAPSHOT_MODE=record`, see [Example: annotate a
   paper](#example-annotate-a-paper)). When the job is `done`, the result is saved as
   `data/snapshots/pmid-<PMID>__<FOCUS>.json` (or `pdf-<hash>__<FOCUS>.json` for an upload). Check with
   `ls data/snapshots/`.
2. **Start the service in replay mode**, by the environment or in `.env`:

   ```bash
   SNAPSHOT_MODE=replay scripts/run_api.sh
   # or put SNAPSHOT_MODE=replay in .env and start the script as usual
   ```

3. **Make the same start request** as before: the same PMID (or the same PDF file) and the same `focus`. The job
   finishes in about a second, and its progress reads `using the saved result for <key> (replay mode, no models
   called)`. Issues, export, evidence, chat and the other routes then work as on a real session.

The service still needs curator-tool-ws for authentication, and the chat and per-reaction review still call the model.
To go back to real runs, restart without `SNAPSHOT_MODE=replay` (or set `SNAPSHOT_MODE=off` to also stop saving).

A replayed session shows the token usage of the run that was saved (flagged `saved`: nothing was spent on it now),
and anything you do in it afterwards, such as chat, is counted as spent now. `GET /sessions/{id}/usage` gives both.

A snapshot is found by the paper (PMID, or the PDF's content) and the focus gene, so a different focus, or none, is a
different snapshot. If there is none (or the file cannot be read), the pipeline runs as usual and the result is saved
for next time. Snapshots are **not** refreshed when prompts or code improve: delete the
file to extract again. `scripts/make_snapshot.py` builds one from files an earlier run left behind, without any model
call (see the script's header; `--usage extraction=LOG --usage merge=LOG` records those steps' token usage from their logs). Chat and the per-reaction review still call the model.

### Running it for real

- **One worker.** Background jobs (and sessions, with `SESSION_STORE=memory`) live in the process, and the file store
  expects a single writer, so do not start several workers (`--workers`). Restarting the service ends any job still
  running. With the file store (the default) or `SESSION_STORE=mongo`, finished sessions survive a restart. With the
  file store, a session that was still running when the service stopped is marked failed at the next start ("The
  service restarted before this annotation finished"), so the curator knows to start it again. With mongo it keeps
  showing "running": start that paper again.
- **Behind a reverse proxy**, do not let it buffer responses for the chat route, or the live steps arrive in one lump
  (the service already sends `X-Accel-Buffering: no` for nginx), and allow long-running requests.
- **Browsers** may only call it from the origins in `CORS_ORIGINS`.
- Keep it on the same network as curator-tool-ws; every call depends on ws being reachable and fails closed if it is not.
- Use a process manager (systemd, Docker) so it restarts if it stops.

### Deploying to a Linux server

[`scripts/deploy.sh`](scripts/deploy.sh) packages the REST service, copies it with `scp`, and (re)starts it over `ssh`:

```bash
scripts/deploy.sh user@server --dry-run     # build and check the package, change nothing
scripts/deploy.sh user@server               # package, upload, install if needed, restart, health check
scripts/deploy.sh user@server --path /srv/curator-llm --port 8000   # the default path is /usr/local/reactomes/Reactome/production/webbench/curator-tool-llm
```

It sends only what the service uses (`curator_llm/`, the six `reactome_llm` modules it loads, `run_extraction.py`,
`run_merge.py`, `run_review.py`, the domain schema, `scripts/run_api.sh`, `requirements-service.txt`, `.env.example`),
never your `.env`, `data/`, `results/` or tests, and it aborts if anything looks like a secret key. Before uploading it
unpacks the archive and imports everything from the unpacked copy, so a missing file fails on your machine, not on the
server. `--full` adds the gene-first pipeline (it then needs `requirements.txt`), `--with-snapshots` adds saved results.

On the server it keeps the previous code as `previous-code.tar.gz` (undo with `tar -xzf previous-code.tar.gz`), replaces
the code, and leaves `.env`, `data/`, `logs/` and `venv/` alone. The first time it creates `.env` from `.env.example`:
**edit it** (`ANTHROPIC_API_KEY`, `WS_BASE_URL`, `REACTOME_NEO4J_*`, `CORS_ORIGINS`). It builds a venv and installs
`requirements-service.txt` only when that file changed, then runs `scripts/run_api.sh --daemon` and checks the service
answers (HTTP 401 means it is up and asking for a token). Log: `logs/api.log` in the install directory.

**Python on the server.** The script does not install Python. Before it changes anything it checks that it can build an
environment, and stops with a clear message (leaving the running service alone) if it cannot. It uses a venv when the
server has Python 3.10+ with the `venv` module (`--python CMD` to choose the interpreter). Otherwise, or with
`--conda NAME`, it uses conda: it finds `conda` on the PATH or in a usual place (`~/miniconda3`, `~/miniforge3`,
`~/anaconda3`, ...; `--conda-bin PATH` if elsewhere), creates the environment `NAME` (default `curator-llm`, Python 3.10
from conda-forge) if missing, and installs `requirements-service.txt` into it. No root access is needed.

**A server that already has its own setup.** Use the existing venv and the server's own start/stop commands instead:
`--use-venv .venv` (nothing is created or installed; it only checks the venv has what the service imports and names what is
missing), `--stop-cmd` / `--start-cmd` (for example `'../manage-apps.sh stop llm'`), `--port` (for the health check) and
`--group-writable` when several users deploy to the same folder. [`scripts/deploy-production.sh`](scripts/deploy-production.sh)
wraps this for the production webbench server. Before changing anything it also refuses, and says why, when existing files
are not writable by you, when a service you did not start is running from the folder, when the port is taken, or when the
server's `.env` lacks `ANTHROPIC_API_KEY`, `WS_BASE_URL` or `REACTOME_NEO4J_*`.

The server also needs `curl`, and network access to curator-tool-ws, the Reactome Neo4j graph and the Anthropic API. It is not set up as a system service: for restarts on reboot use systemd (see above).

### Tests

```bash
pytest                      # unit and API tests, no services or models needed
```

The suite uses fakes for ws, Neo4j and the models. A few tests run against the real thing and **skip themselves** when it
is not available: the Neo4j graph (`tests/test_neo4j_lookup.py`, `tests/test_existing_events.py`), MongoDB
(`tests/test_sessions_store.py`, which uses a throwaway collection) and a running curator-tool-ws with `WS_USERNAME` /
`WS_PASSWORD` in `.env` (`tests/test_ws_contract.py`).

---

## How to read the result

Each gene ends with a `RESULT` block and a batch summary:

```
======================================================================
RESULT — SHANK3
======================================================================
  Gene type : ANNOTATED (has-data) — already has 7 curated Reactome pathway(s).
  Placement : gate PASS — confident placement under "Neurexins and neuroligins".
  Outcome   : 48 reaction(s) drafted; QA verdict FAIL (qa_score 0.41).
  Status    : DRAFT -> needs curator review before acceptance (see the QA flags above).
  Cost/time : ~$6.45 est (list price) · 1250k in + 180k out tokens · 30.4 min
```

- **Gene type / Placement** — see [Key Details](#key-details).
- **Status** — always a draft; the QA flags above it are the fix-list.
- **Cost/time** — combined token spend (retrieval + convert + QA *and* the full-text extraction
  subprocesses) and wall-clock. It's a list-price estimate (Sonnet-4.6 $3/$15 per Mtok, ignores
  cache discounts), so treat it as an upper-ish bound.

The artifacts are `results/<gene>_curator_instances.json` (the draft) and
`results/<gene>_qa_report.json` (score + `flagged_instances`).

---

## How full-text extraction works (Tool 4)

Tool 4 turns resolved papers into reactions. For each paper, `fulltext_extractor.py` drives three
subprocesses in order:

1. **`run_extraction.py`** — isolates the paper's Results section (deterministic heading match, LLM
   fallback for PDFs; exact JATS (Journal Article Tag Suite) tags for PMC XML), then extracts reactions **chunk by chunk** with
   a LangGraph memory window (2 previous + 1 next chunk) so reactions spanning chunk boundaries are
   still captured.
2. **`run_merge.py`** — a four-stage semantic merge (pairwise LLM judging → conflict-aware
   clustering → whole-cluster validation → subsection consolidation) that deduplicates reactions
   *within a paper*.
3. **`run_review.py`** — a second-opinion quality read from a **different model (OpenAI)**, with an
   automatic missed-reaction sweep when the score is below threshold.

Resolution sources (Tool 3): a curator's **local PDF** (matched by DOI→PMID), **PMC JATS XML**
(fetched + cached for any PMID PMC serves), or a **miss** (falls back to mining the abstract,
labeled so a curator can weight it below full text).

Supporting modules: `PubMedFetcher` (PMID/PMCID → JATS or local PDF), `FullTextPDFSections`
(Results-section isolation), `FullTextPDFPrompts` (prompt templates), `abstract_extractor`
(abstract fallback).

---

## Repository layout

```
run_curator.py                 # ⭐ entry point — the 3-agent pipeline
reaction_to_instances.py       # convert step: reactions → Reactome data-model instances
fulltext_extractor.py          # drives the full-text subprocess pipeline (Tool 4)
run_extraction.py              #   stage 1 — chunk-by-chunk reaction extraction
run_merge.py                   #   stage 2 — four-stage semantic merge/dedup
run_review.py                  #   stage 3 — cross-model (OpenAI) quality review
abstract_extractor.py          # abstract fallback when no full text is available
TextEmbedder.py                # cross-encoder embeddings for retrieval rerank

reactome_llm/
  ReactomeCurator.py           # Agent 1 — deterministic 4-tool orchestration
  ReactomeReviewer.py          # Agent 2 — sufficiency decision + proposed adjustment
  ReactomeQA.py                # Agent 3 — build instances, validate, per-instance verdicts
  ReactomePathwayPlacement.py  # Tool 1 — interaction-partner pathway placement
  ReactomeLiteratureExtractor.py # Tool 2 — retrieval (union query → rerank → LLM judge)
  ReactomeFullTextResolver.py  # Tool 3 — PMID → PDF / PMC XML / miss
  ReactomeFullTextAnalyzer.py  # Tool 4 — reactions from full text (wraps fulltext_extractor)
  GenePathwayAnnotator.py      # gene→accession + embedding/enrichment helpers
  QueryBuilder.py              # builds the retrieval queries + rerank targets
  CuratorRubric.py             # the LLM curator-judge rubric (paper selection)
  ProteinProteinInteractionsLoader.py # functional-interaction partners (Mongo + BioGRID/IntAct)
  ReactomeUtils.py             # placement enrichment (binomial test + FDR)
  FullTextResolver.py          # PDF→DOI→PMID index; PMC XML fetch/cache
  FullTextPDFSections.py       # Results-section isolation (heuristic + LLM fallback)
  FullTextPDFPrompts.py        # full-text extraction/merge prompt templates
  PubMedFetcher.py             # NCBI E-utilities: abstracts, JATS full text, ID conversion
  ReactomeModels.py            # pydantic schemas (incl. QAReport + per-instance verdicts)
  ReactomeNeo4jUtils.py        # Reactome graph queries
  ModelConfig.py               # model settings (claude-sonnet-4-6)
  ReactomePrompts.py, ReactomePubMed.py, ReactomeLLMErrors.py,
  token_profiler.py, logging_config.py   # infra

curator_llm/                   # the REST service (see "Running the REST service")
  api/                         #   FastAPI app: routes, auth dependency
  services/                    #   evidence, draft, resolvers, emitter, sessions, chat, QA, snapshots
  adapters/                    #   Neo4j, UniProt, OLS, ws, Mongo, Anthropic, job runner
  ports/, models/              #   interfaces and pydantic models
  main.py                      #   production wiring: uvicorn curator_llm.main:app
tests/                         # pytest suite for the service (fakes; a few live tests skip themselves)
scripts/                       # export_openapi.py, make_snapshot.py
docs/                          # openapi.json (API contract), implementation-plan.md (design and status)

resources/                     # schema, pathway↔gene map, interaction data (see above)
results/                       # all run outputs (gitignored)
data/                          # local caches: PDFs, PMC XML, abstracts, snapshots, uploads (gitignored)
```

---

## Known limitations

- **Very large annotations may still need batched conversion.** The reactions→instances step is
  one LLM call capped at 64K output tokens (Sonnet-4.6's max). That fits genes up to ~50 reactions;
  a larger gene would need the conversion batched (convert N reactions at a time and stitch). The
  cap was raised from 32K→64K after SHANK3 truncated at 32K.
- **No cross-paper reaction dedup.** Merge deduplicates *within* a paper; the same reaction reported
  in multiple papers can appear more than once in the pooled set.
- **Reaction-level duplicate detection vs. the graph is pathway-name-based.** The Neo4j merge check
  matches whole pathways by name; it does not yet detect that an individual extracted *reaction*
  already exists in Reactome.
- **A local PDF with no page-1 DOI can't be identified** and is skipped.

---

## Experimental: dense-retrieval investigation (`dense_retrieval/`)

Reference code only — **not part of the live pipeline** and not imported by it. These scripts are
the investigation into whether a dense, embedding-based approach could improve on the current
lexical retrieval and on matching extracted reactions to curated Reactome reactions:

- `cosine_retrieval_test.py`, `embedding_benchmark.py`, `cosine_similarity_score.py` — measured the
  ceiling of embedding-only similarity and showed *why* it falls short (two reactions differing only
  in substrate score within ~0.02 of each other, so a wrong match can outrank the right one).
- `pool_match.py` + `ReactionMatcher.py` — the resulting "filter-then-rank" idea: a deterministic
  structural candidate pool (shared input/output/catalyst) → cross-encoder ranking → an LLM that can
  also answer "none".
- `ReactomeFullCacheEmbeddingTest.py`, `check_sections.py` — a bi-encoder positive-control eval and a
  chunk-preview diagnostic.

The written findings (`dense_retrieval_investigation.md`) are kept with the run outputs, outside
version control. These scripts are preserved as a record, not a maintained entry point — running them
as-is would need import fixes (they expect repo-root modules like `TextEmbedder`).
