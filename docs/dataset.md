# LongMemEval-S preparation

The official cleaned file is `longmemeval_s_cleaned.json` from https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned. Download it to `data/raw/` and inspect it locally:

```sh
mkdir -p data/raw
curl -fL https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json -o data/raw/longmemeval_s_cleaned.json
python scripts/inspect_longmemeval.py data/raw/longmemeval_s_cleaned.json --splits data/splits/longmemeval_s_seed2027.json
```

The inspector prints a SHA-256 hash to identify exact file contents, counts categories and answer types, checks session alignment and timestamp parsing/order, and writes an ID-only split manifest. It loads the entire file into RAM. The fixed seed gives a 10-question pilot and an 80/20 division of remaining IDs into development and held-out sets. This is a **question-level** split: conversation sessions or facts may overlap between questions, so these are not necessarily independent histories. Audit overlap and consider grouping before making generalization claims. Use pilot and development for design; leave held-out results untouched until choices are frozen. Raw data and generated manifests are ignored by Git.

## Future integration and leakage boundary

For each question, start a fresh store for each policy. Feed only the historical conversation content and its session timestamp, in chronological order, through identical preprocessing and embedding logic. Strip `has_answer` and any evidence markers; do not expose the question, answer, answer-session IDs, future sessions, or evaluation labels to ingestion, salience, retention, or eviction. Freeze the store after the history is ingested. Only then use the question as the search query. Keep gold evidence and reference answers in a separate evaluator, accessible only after retrieval to calculate defined metrics. Disable or isolate retrieval-triggered updates during evaluation so one question cannot affect another. Use the same input, embedding, capacity and clock rules across comparable policies, except for each policy's defined behavior.

The engine currently has no dataset adapter, evidence mapping, answer generator, evaluation metrics, or benchmark runner. In particular, it returns passages, not answers. Timestamp parsing must be checked on the real file before writing an adapter. The baseline store tracks last retrieval; evaluation runs must ensure no earlier evaluation query feeds future policy decisions.

## Resource planning

The host has an Apple M4, 16 GB RAM and approximately 322 GiB free disk at inspection. The S JSON is listed as 277 MB; Python's in-memory JSON objects will require more than the file size, in addition to the model and OS. A cautious planning allowance is several GB free RAM and at least 1–2 GB free disk for the source and small pilot artifacts, but neither peak use nor runtime has been measured. Runtime depends on number and length of text chunks, embedding batching, policy capacity and SQLite writes; the existing engine embeds one text at a time. A 10-question pilot could take minutes to hours; measure it on this Mac before extrapolating. Do not interpret this range as a benchmark result.

## Pilot run

`HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_pilot.py` runs the seed-2027 pilot with session-level memories, top-5 retrieval, capacity 20 for both bounded baselines, and uniform decay rate 0.01/day. The capacity and rate are illustrative initial settings, not tuned or established optimal values. Each history is sorted by timestamp, and each policy starts with its own empty SQLite database. Only session role/content and timestamp enter storage; evidence session IDs are held separately until scoring. The question is embedded for caching in advance but is not passed to the memory store until ingestion and evictions finish. Reference answers and turn-level labels do not enter storage or scoring. Pre-caching questions does not affect the embedding model, which is not trained or adapted.

The macro session recall is the average across eligible questions of `(number of gold evidence session IDs retrieved in top 5) / (number of gold evidence session IDs)`. Micro recall aggregates evidence hits and evidence counts before dividing. Hit rate counts questions with at least one evidence session retrieved. Abstention questions are excluded from evidence recall. None measures answer correctness or outdated information retrieval.

The embedding cache is keyed by model name and exact text hash and shared across policies. It contains derived representations and text and is excluded from Git; it is not a memory store. The model identifier is not a pinned model revision, so pinning a revision and using it in the cache key is required before claiming strict cross-machine reproducibility. The model truncates long sessions, which can hide evidence later in a session. Payload size counts retained text and JSON-encoded embeddings; SQLite file size includes database overhead and possibly free pages. Both exclude the shared embedding cache, raw dataset and model files. Reported query latency uses cached query vectors and includes database work; it does not include question embedding, model loading, or answer generation. Timing is a single small run and is sensitive to hardware and system load.
