# MnemoAI project context

## Research objective

Investigate whether adaptive selective forgetting improves AI memory accuracy and storage efficiency.

## Proposed architecture

- Adaptive memory decay.
- Associative memory reinforcement.
- Contradiction-aware updating.
- Dynamic Memory Importance Scoring.
- Semantic memory retrieval using embeddings.

These are proposed components; their precise designs and interactions have not yet been decided.

## Experimental plan

- **Dataset:** LongMemEval-S.
- **Memory strategies to compare:** Unlimited memory, first-in, first-out deletion, conventional time-based decay, and the proposed adaptive memory architecture.
- **Evaluation metrics:** Retrieval accuracy, storage consumption, latency, and outdated information retrieval rate.

The precise experimental protocol, metric definitions, and implementation choices remain to be determined. No experiments have been run or results established.

## Progress and decisions

- Project context and development guidance recorded.
- Semantic memory prototype implemented; further components remain to be designed.
- Favor free and local technologies where possible, incremental development, modular and well-documented code, and beginner-friendly explanations.
- Explain important architectural decisions before implementation. Do not fabricate results or claim research novelty without supporting evidence.

## Prototype increment

- Product direction: a local website with a live memory laboratory, interactive AI playground, and research dashboard displaying actual experimental results. Illustrations must be clearly identified.
- Constraints: macOS without a dedicated GPU; favor free, lightweight local models and libraries. Do not train a large language model from scratch.
- First implementation: an in-memory semantic store using a CPU Sentence Transformer and cosine similarity. The embedding interface allows deterministic unit tests without replacing the real model in the application. Memory is not persistent.
- Environment inspected: Apple Silicon, macOS 15.7.4, default Python 3.14.2; sentence-transformers and PyTorch were not installed. Package index access failed in this environment, so dependencies and real model execution could not be verified here. Compatibility with Python 3.14 remains unverified.
- Evaluation: LongMemEval-S should begin with a small subset; dataset loading, baselines, metrics, and an experimental protocol are not implemented. No experimental results have been produced.
- Adaptive decay, associative reinforcement, contradiction-aware updates, and dynamic importance scoring remain proposed and are not implemented.
- The project owner subsequently installed dependencies and ran `MNEMOAI_REAL_MODEL_TEST=1 python -m unittest discover -s tests -v` on the Mac. All five tests passed, including the real Sentence Transformer retrieval smoke test, using Python 3.14. The model downloaded successfully. This single example is a functional check, not an evaluation of research accuracy.
- Added a terminal playground for adding, listing, and semantically searching session-only memories. It uses the real embedding model; it does not yet implement persistence, contradiction handling, or forgetting. Search rankings are similarities, not truth judgments.

## Phase 2: baseline memory management

- Added a separate SQLite-backed store with timestamps, retrieval frequency, salience, retention, status, and embeddings. Physical deletion is used for eviction; SQLite file size may not immediately shrink. The original terminal playground remains session-only.
- Added unlimited, FIFO, and uniform exponential time-decay policies, configurable capacity and a forward-only simulation clock. Retrieval uses cosine similarity independently of the policy. Uniform decay and FIFO have identical eviction ordering under equal starting scores and a shared rate.
- Added a fictional illustrative timeline, persistence and policy tests, and beginner-oriented design notes including unimplemented adaptive scoring options. No adaptive policy, benchmark dataset integration, or experimental performance results are claimed. Future benchmark questions, answers and gold evidence are not inputs to these policies.
- Each experimental condition needs its own database; callers must maintain a consistent embedding-space identifier and reopen with the same policy configuration. The current code does not persist policy configuration.
- Verification: all 11 automated tests passed with the real cached Sentence Transformer enabled in offline mode, including persistence and baseline behavior tests. The fictional demonstration retained three memories under unlimited storage and two under each capacity-two baseline; this illustrates policy behavior, not retrieval accuracy.

## Dataset availability and preparation

- No LongMemEval file was found in the project or Hugging Face cache. Attempted download of the official cleaned S file failed with `curl: (6) Could not resolve host: huggingface.co` in this execution environment. No replacement dataset was generated.
- The official repository lists `longmemeval_s_cleaned.json` as 277 MB; the benchmark documentation describes 500 instances and the expected schema, but the actual downloaded file has not been inspected here.
- Added an inspection and reproducible split script plus a leakage boundary and resource planning notes in `docs/dataset.md`. Actual pilot/development/held-out IDs cannot be generated until the data is present. Splits are question-level and may share history or facts; an overlap audit is required before independence claims.
- Mac inspected: Apple M4, 16 GB RAM, approximately 322 GiB available disk. Runtime and peak memory are not measured.

## Actual LongMemEval-S inspection and initial pilot

- User downloaded the JSON. It parsed successfully: 277,383,467 bytes, SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`, 500 unique instances, 23,867 sessions and 246,750 turns. The file has not been independently compared to the official publisher's checksum.
- Categories: knowledge-update 78; multi-session 133; single-session-assistant 56; single-session-preference 30; single-session-user 70; temporal-reasoning 133. There are 30 IDs marked abstention. All answer fields exist (468 strings, 32 integers). All dates parsed, and session fields aligned; 211 histories were not chronological and must be sorted.
- Generated seed-2027 question-level splits: 10 pilot, 392 development, 98 held-out. Shared conversations/facts have not been audited across splits. No held-out evaluation was run.
- Ran real-model pilot: session-level, top 5, capacity 20, decay 0.01/day, 9 recall-eligible questions (one abstention). Macro evidence-session recall: unlimited 0.7778, FIFO 0.6296, uniform decay 0.6296. The small pilot is not a general performance claim. Results and measurement details are in ignored `data/results/pilot.json` and `docs/dataset.md`.
- Policy input excludes future questions, reference answers, `has_answer`, and evidence IDs until history ingestion and eviction finish; evidence is used only for scoring. Embeddings are cached and reused between policies. Long sessions may be truncated by the model; its revision is not pinned. Existing playground is still separate from this benchmark.

## Phase 2.5 audit (in progress)

- The original pilot is superseded: some listed sessions occur after their question timestamps, and the original runner did not filter them. The revised runner excludes future-dated sessions. This cutoff may exclude labeled evidence and differs from official evaluation; it requires further investigation.
- Integrity audit found 1,327 session IDs and 1,494 exact text hashes shared between development and held-out. Grouping questions by any shared session or exact text makes a single 500-question component. The current held-out partition cannot support claims of independent histories. No held-out performance evaluation was run.
- 18,039 of 18,464 unique session texts exceed the 256-token model limit. SVG exploratory plots, exact-overlap counts, pilot semantic redundancy, environment metadata and a small original-vs-chunked study are in `reports/`. Label-dependent analyses are restricted to pilot/development.
- Added random, salience-only and semantic-redundancy policy implementations, retrieval metric utilities, and a paired bootstrap utility. Salience is currently a crude length proxy; random generator state is not persisted. Definitive, chunked, resource-matched development experiments and defensible uncertainty remain outstanding. The chunking study is exploratory and not connected to the persistent policy runner.
- Git is not initialized and no commit history exists. Model revision is recorded but the existing cache key does not pin revision. See `docs/methodology_audit.md` and `docs/literature_review.md`.

## Chunked Phase 2.5 continuation

- Research vision remains biologically inspired adaptive memory: selective forgetting, adaptive decay, recall and associative reinforcement, importance, contradiction-aware updating, historical/current validity and semantic memory networks. These mechanisms remain proposed, not implemented or claimed novel.
- SQLite supports source session IDs and child chunk embeddings, max-cosine session retrieval, and cascading chunk deletion. The six baselines share this representation; redundancy eviction uses a session centroid. Session-count budgets do not control bytes and max aggregation may favor long sessions.
- The authors' LongMemEval description places the question after all provided sessions, while their history generator includes randomized within-day times. The cause of each future-dated session is unconfirmed. Our strict question-time cutoff is a distinct conservative protocol, with excluded evidence kept in the recall denominator, not the official full-history benchmark.
- Of 1,327 shared development/held-out session IDs, three occur as development evidence for two development questions; 1,324 are not marked development evidence, which does not imply irrelevant content or reveal held-out labels. Consider LoCoMo for independent external validation.
- Chunked pilot and first five development questions completed at capacity 20 with three random seeds. Per-question results are in ignored `data/results/chunked_pilot_dev.json`. Encoding 591 new sessions (6,049 chunks) took 60.58 seconds; cache 51,691,520 bytes. On nine eligible pilot questions, unlimited evidence retention/retrieval recall@5 was 0.944/0.833 and FIFO 0.630/0.519. These are small-sample descriptive results, not superiority claims.
- Model revision pinned in the embedder; chunk cache keys include revision and preprocessing/chunking config. Tested dependency versions saved in `requirements-lock.txt`. No held-out evaluation occurred. All 19 tests passed including real-model smoke test.
- Git initialization attempted, but filesystem policy returned `Operation not permitted` creating `.git`; no commit exists. User-side initialization is needed. The Phase 3 mathematical design is documented in `docs/phase3_design.md` and has not been implemented.

## Phase 3 adaptive-memory increment

- Implemented a separate SQLite-backed `AdaptiveMemoryStore` using bounded dynamic importance, piecewise memory-specific exponential decay, explicit direct recall reinforcement, bounded one-hop associative reinforcement on a persistent cosine-similarity graph, and weakest-strength eviction. It retains the shared chunked semantic retrieval and capacity unit.
- A search does not automatically reinforce. Callers must provide actual observable prior recall events explicitly. The final LongMemEval question never determines earlier importance or reinforcement. Each experiment uses a fresh adaptive store; configuration is persisted and checked on reopen.
- Default parameters are provisional research hypotheses. Semantic links are computational analogies and cosine similarity does not prove a meaningful association. Contradiction detection, validity intervals and current-versus-historical updating remain unimplemented and need their own design.
- Added a separate Phase 3 benchmark script and results path, preserving previous baseline scripts and results. The benchmark contains no earlier recall stream, so it measures adaptive decay and eviction, not the effect of direct or associative reinforcement.
- Git exists at commit `288ad1f` but attempting the first milestone commit failed because `.git/index.lock` could not be created (`Operation not permitted`). User-side Git commands are needed.
- Phase 3 benchmark completed using the preserved chunked pilot/development configuration and no prior reinforcement events. On nine eligible pilot questions, adaptive evidence-retention recall was 0.630 and recall@5 was 0.519, identical to FIFO and uniform decay in this small sample; unlimited was 0.944/0.833. On five development questions, adaptive was 0.247/0.247 and FIFO was 0.207/0.207. These do not establish superiority or evaluate reinforcement. Aggregate results/configuration are in `reports/phase3_pilot_summary.json`; per-question data is locally stored in ignored `data/results/phase3_pilot_dev.json`.
- Verification: 23 automated tests passed, including the real cached Sentence Transformer smoke test. Tests cover adaptive decay, bounded direct and associative reinforcement, explicit search/reinforcement separation, graph cleanup, eviction and persistence.

## Phase 4 implementation in progress

- Added optional ingestion-based associative reinforcement, separate from explicit recall and disabled by default, plus persisted structured adaptive event logs. Ingestion uses only current experience and existing embeddings; no evaluation labels or future question enter the mechanism.
- Added an independent structured temporal-fact store with caller-confirmed supersession, uncertain/potentially contradictory states, validity intervals, provenance, as-of lookup and fact events. It does not perform free-text extraction, automatic contradiction inference or integration into semantic retrieval. Tests cover address, preference, employment and goal updates.
- Replayed pilot decisions: importance observed 0.003–0.500 (median 0.438), rates 0.0155–0.029913/day; 93 of 224 adaptive evictions matched oldest within adaptive state. Equal aggregate recall did not mean identical decisions. See `reports/phase4_diagnostics.json`.
- Added controlled fictional cognitive scenarios and a separate Phase 4 benchmark runner, retaining earlier files. Controlled results are not real benchmark measurements. Details and limitations are in `docs/phase4.md`.
- Completed Phase 4 chunked comparison on 50 development questions (46 recall-eligible) plus 10 pilot questions at capacities 10, 20 and 40; 720 per-question records per capacity are preserved in ignored `data/results/phase4_c{10,20,40}.json` and JSONL checkpoints. Aggregate results/configuration are in `reports/phase4_benchmark_summary.json`. No held-out evaluation and no parameter tuning occurred.
- Development Recall@5 at 10/20/40: adaptive without ingestion 21.6/45.5/71.7%; adaptive with ingestion 21.6/46.6/72.8%; FIFO 20.5/42.0/72.0%; salience-only length proxy 40.4/68.4/81.8%; unlimited 84.0% at all capacities. These are small exploratory comparisons and salience-only retains larger byte footprints. Full baseline, ablation, storage and latency results are documented in `docs/phase4.md` and the JSON summary. Explicit recall is evaluated only in controlled fictional scenarios, not the real benchmark.
- Adaptive event log includes creation, decay, reinforcement, associative activation and eviction; temporal facts emit creation, potential contradiction and historical-update events. `association_links()` exposes graph links. The logs increase adaptive SQLite storage and are not enabled for baseline stores; comparisons should account for instrumentation overhead.
- Final verification: all 30 automated tests passed, including real model smoke test. Git write remains blocked: `.git/index.lock` returned `Operation not permitted`.
- Controlled repeated recall raised target strength from 0.6281 (recall disabled) to 0.8070 before capacity competition, but both conditions eventually evicted it. Controlled related interference retained the target with ingestion reinforcement and evicted it without; these are fictional behavior demonstrations.
