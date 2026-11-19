# MnemoAI

MnemoAI is a research prototype investigating adaptive selective forgetting. This first increment stores text in memory and retrieves it using semantic embeddings; it does **not** yet implement forgetting, contradiction handling, persistence, a website, or research evaluation.

## How this increment works

1. A Sentence Transformer converts each text into an embedding: a list of numbers representing its meaning.
2. `MemoryStore` retains the text and embedding in RAM. Closing the process clears the store.
3. A query is embedded with the same model. Cosine similarity compares its direction with each stored vector; results are sorted from most to least similar. A similarity score is not a probability or a measure of factual correctness.
4. The embedding interface is separate from storage, so deterministic test vectors can verify the store without pretending to be real semantic embeddings.

The default model is `sentence-transformers/all-MiniLM-L6-v2`, a lightweight pretrained model run on CPU. The first run normally downloads model files and therefore needs internet access; later runs can use the local cache. Model availability and installation depend on Python and package versions. Python 3.11 or 3.12 is a sensible starting point if the default Python encounters dependency compatibility issues.

## Setup

From the project directory, using a compatible Python installation:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Try real semantic retrieval:

```python
from mnemoai.embeddings import SentenceTransformerEmbedder
from mnemoai.memory import MemoryStore

store = MemoryStore(SentenceTransformerEmbedder())
store.add("My favorite drink is green tea.")
store.add("My bicycle is blue.")
for result in store.search("What beverage do I enjoy?"):
    print(result.memory.text, result.similarity)
```

Run unit tests without installing model dependencies (from the project root):

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

After installing dependencies, run the optional real-model smoke test (it may download the model):

```sh
MNEMOAI_REAL_MODEL_TEST=1 python -m unittest discover -s tests -v
```

This smoke test checks one example, not benchmark accuracy. LongMemEval-S integration and experimental comparisons remain future work; no results have been measured.

## Interactive terminal playground

Activate the environment and start the playground from the project folder:

```sh
source .venv/bin/activate
python -m mnemoai.playground
```

Type `add` to enter a memory, `search` to find related memories, `list` to view what you added, and `quit` to exit. The model may take a moment to load. Memories disappear when you exit; this prototype does not yet identify contradictions or update old memories. Search returns the closest stored texts, even if none is a good answer.

## Phase 2: persistent storage and baseline policies

The SQLite-backed `PersistentMemoryStore` and independent retention policies are described in [docs/phase2.md](docs/phase2.md). The original terminal playground still uses the earlier session-only store; it has not yet been connected to SQLite.

Run the fictional policy demonstration with:

```sh
PYTHONPATH=src python experiments/baselines.py
```

It uses fixed illustrative vectors because it demonstrates eviction rather than semantic retrieval; its output is not a benchmark. Use a separate database per policy and supply the same embedding-space identifier and policy settings when reopening it.

## Reproducing the chunked pilot

The tested environment's package versions are captured in `requirements-lock.txt` for this Mac. From an activated environment, install them with `python -m pip install -r requirements-lock.txt`, then install this project with `python -m pip install --no-deps -e .`. The embedding model is pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. First use of that revision may require an internet connection; subsequent cached use can run offline.

With the dataset and split manifests prepared, run:

```sh
HF_HUB_OFFLINE=1 python scripts/chunked_benchmark.py
```

This runs the 10-question pilot and the first five development IDs only. It uses a 20-session capacity, three random seeds, a timestamp cutoff, and a cache keyed by model revision and preprocessing/chunking configuration. Results are written to `data/results/chunked_pilot_dev.json`. Each retained session may have many chunks, so a session capacity does not impose an equal byte budget. See [methodology audit](docs/methodology_audit.md) and [proposed Phase 3 design](docs/phase3_design.md).

## Adaptive memory prototype

`mnemoai.adaptive.AdaptiveMemoryStore` adds adaptive decay and an explicit recall event to the persistent engine. Use a fresh database and the same configuration when reopening it. For a remembered item returned by `store.add(...)`, call `store.reinforce(item.id)` only when an observable earlier recall event occurs. `store.search(...)` does not automatically reinforce: this keeps evaluation questions from affecting retention. The equations, default assumptions, and current limitations are explained in [Phase 3 design](docs/phase3_design.md).

The separate `scripts/phase3_benchmark.py` reproduces the chunked baseline configuration plus adaptive retention and writes `data/results/phase3_pilot_dev.json`. It does not change or overwrite previous results. Its evaluation supplies no pre-test recall events and therefore does not measure reinforcement.

## Phase 4 cognitive prototypes

`AdaptiveConfig(..., ingestion_boost=0.1)` enables an optional boost to similar existing memories as new information arrives; its default is zero. It is separate from `store.reinforce(memory_id)`, which represents an explicit recall event. `store.events()` exposes recorded events for a future visualization.

`mnemoai.temporal.TemporalFactStore` accepts explicitly structured facts with provenance and timezone-aware timestamps. A caller-confirmed update moves a conflicting current fact into history; an unconfirmed conflict stays under review. Use `lookup(subject, attribute, as_of=timestamp)` for an as-of structured query. This is not yet a natural-language question-answering or contradiction classifier. See [Phase 4 notes](docs/phase4.md) for examples, controlled scenarios, and limitations.

Run the Phase 4 real-data development experiment at a chosen capacity with `HF_HUB_OFFLINE=1 python scripts/phase4_benchmark.py --capacity 20 --output data/results/phase4_c20.json`; use a new output path to preserve earlier results. `python experiments/cognitive_scenarios.py` runs the separate fictional controlled scenarios. Never use held-out questions for development choices.

## MnemoAI v2 experiment

V1 remains in `mnemoai.adaptive`; the separate `mnemoai.adaptive_v2` prototype stores short-term activation and long-term strength. `mnemoai.importance` provides a transparent lexical cue estimator. See [Phase 5 design and results](docs/phase5.md) for formulas, ablations, budget definitions and limits. The structured temporal fact store remains unchanged.

## Research-informed experiments

See [research integration plan](docs/research_integration_plan.md), [literature review](docs/literature_review.md), and [development results](docs/research_integration_results.md). `scripts/research_calibration.py` fits a transparent scorer using offline development evidence supervision; its inference features contain no gold labels. `scripts/research_turn_retrieval.py` compares dense, BM25 and hybrid retrieval over source-linked turns. These are separate experiments and do not replace v1 or v2.

## Granularity and reversible consolidation

See [granularity plan](docs/granularity_plan.md) and [development results](docs/granularity_results.md). `mnemoai.granularity` creates source-linked verbatim units; `mnemoai.sleep` generates reversible proposals and searches proposal text only. It does not delete source memories. The three cognitive layers remain a design.

## E0 diagnostic review

The pre-registered comparison, schema audit, corrected per-question analysis and chronology-conditioned results are documented in [E0 report](docs/E0_report.md). `python scripts/e0_conditioned.py` recalculates the conditioned view from existing results without running an experiment or loading the benchmark dataset.

## Stage A representation experiment

The separate source-linked unit and SQLite byte-accounted prototypes are documented in [Stage A plan](docs/stage_a_plan.md) and [results](docs/stage_a_results.md). Stage B reversible forgetting and Stage C adaptive admission remain interface designs only.
