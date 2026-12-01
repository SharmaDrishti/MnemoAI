# Competitive validation · recover a bad memory update

**Decision: DIFFERENTIATED for one workflow.** A developer building a local Python agent can restore a prior, durable MnemoAI state using version-checked undo, retain the original record ID and source spans, and safely replay prior keyed writes. The SQLite reference met the scenario's correctness requirements after adding its own audit, receipts, and a compensating write. MnemoAI's measured advantage is less application storage and recovery plumbing. SQLite used less disk and responded faster. Mem0 OSS remains unmeasured.

## Run the incident

From the repository root, use the existing Python environment and cached CPU encoder. Initialize the model once with network access if it is absent.

```bash
source .venv/bin/activate
python -c 'from mnemoai.core import LocalEncoder; LocalEncoder()'
HF_HUB_OFFLINE=1 python examples/memory_recovery_demo.py --output /tmp/mnemo-recovery-demo.json
HF_HUB_OFFLINE=1 python benchmarks/memory_recovery_comparison.py --output /tmp/mnemo-recovery-comparison.json
```

Choose new output paths on subsequent runs. The demo creates and removes only its own temporary directory. The checked-in comparison artifact includes one fictional exemplar per executable backend. No LLM answer is generated. The existing `AgentMemory.ask` callback records the actual serialized context passed to the host application. Downstream prompt construction, model inference, and answer use are outside the observation boundary.

### The incident and the repair

1. Store the mango-tea conversation note.
2. Replace it with the user's ginger-tea correction from `conversation:turn-02`.
3. Simulate a faulty import selecting coffee from `import:row-07`.
4. Ask “What is my preferred drink?” at retrieval depth one. Inspect the returned ID, text, source metadata and native source spans. Find the MnemoAI `memory_creation` event with the same ID and timestamp. Before each replacement, the app explicitly removes the prior retained record reversibly. MnemoAI original text is immutable.
5. Start a fresh Python process against the saved database. Check the recorded state version and undo the recorded search, which wrote history on this workload. Undo the coffee add and the reversible deletion of ginger tea. The three results name their transitions, affected records and new state versions. The repair consists of separate commits.
6. Confirm that retrieval returns the original ginger-tea ID, text, metadata and source. A second fresh process verifies the restored revision before searching. It retries both the valid and erroneous write keys and verifies the historical receipts without a new write or duplicate. A separate scoped fixture still returns rooibos.

The incident evidence, valid and erroneous snapshots, revisions and recovered state are in the JSON. Undo restores the earlier lifecycle view, so the original coffee creation is no longer in the active log after repair. The demo captures its evidence first. The separate undo audit remains available. Native undo is bounded and version-sensitive. An unrelated intervening write, an expired frame, or disabled history can prevent recovery. A search can itself consume a history frame. These are scope and ordering limits of the demonstrated operation.

SQLite uses a stable, scoped preference row. Its host application appends before/after values, metadata and timestamps to an audit table in the same SQL transaction as each update and request receipt. The repair selects the prior text and metadata from that audit and performs a guarded update with a fresh FP32 embedding. The application keeps the bad update and recovery visible together in the audit. This is a working, simpler alternative when restoring a single field is enough.

## Results

Five independent trials per executable backend, each with two scopes, a model-pinned cold process for each of prepare, repair and verification, and 12 warm queries per trial after one untimed warm-up query. Both retrieved only one candidate source for the question above. Each backend received the same text and source identifiers. MnemoAI uses actual durable AgentMemory on each search; SQLite uses its own scoped SQL cosine search. SQLite scores the same `user: ` prefixed note with the same CPU MiniLM encoder. No network, generation or extraction provider was in the timed path. Scoped retrieval passed all trials for both, including original and corrected values, wrong source identification, restart, two durable keyed retries and no cross-scope reads.

| Measurement | MnemoAI | SQLite reference |
|---|---:|---:|
| Recovery and fresh-process verification | 5/5 | 5/5 |
| Warm retrieval p50 / p95, ms (60 each) | 23.98 / 25.90 | 5.40 / 5.97 |
| First retrieval per reopened scope p50 / p95, ms (5 each) | 22.32 / 28.31 | 5.64 / 9.88 |
| Recovery mutations p50 / p95, ms (5 each) | 54.01 / 56.26 | 5.32 / 11.99 |
| Separate warm query embedding p50 / p95, ms (36 each) | 4.93 / 6.06 | 4.83 / 5.55 |
| Cold encoder construction range across three workers | 1.89–2.90 s | 1.92–2.03 s |
| Persisted bytes across all files per two-scope trial | 999,424 | 28,672 |
| Stored vector bytes including any format header | 3,080 | 3,072 |
| Native snapshot image bytes / custom audit payload bytes | 871,424 | 1,221 |
| Request receipt payload or metadata bytes | 878 | 872 |

At-rest storage was measured after restart and validation, before the warm-query loop. The SQLite audit and receipt numbers are logical payload lengths included in its actual file. MnemoAI's history number is retained image bytes, not a byte-for-byte equivalent audit format. It maintains full scope frames and can reverse more than a single field. Neither benchmark had a live journal at measurement time. Model cache and the generated evidence report are outside both store footprints. The p95 of five values is the maximum. Cold encoder ranges are independent process measurements, without a forced OS filesystem cache reset. Whole-worker wall time and adapter constructor time are both in the JSON. The constructor timings are not an equivalent scope-initialization comparison: SQLite's constructor creates its schema, and MnemoAI opens its registry when the initial session is created. Engineer time and adoption were not measured.

Environment: macOS 15.7.4 arm64, Python 3.14.2, SQLite 3.50.4, NumPy 2.5.5, Sentence Transformers 5.7.0 and MnemoAI 0.1.0. Model: `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. MnemoAI used default FP32 storage, duplicate reuse and history bounded at eight frames and 6,400,000 charged bytes per scope. No held-out data was used. [Full aggregate and exemplars](../reports/memory_recovery_comparison.json)

### Native features and application work

| Requirement | MnemoAI | SQLite reference | Mem0 OSS 2.2.1 |
|---|---|---|---|
| Find the record and original source | Native result ID and source span; app supplies source label | App stores ID, metadata and vector; reads its own prefix-free note | Documented scoped result and metadata; adapter uses application source labels |
| Find the change and prior state | Native lifecycle creation event, revision and history-backed undo; app captures prior state and offending event for the incident report | App-defined audit records before/after row, actor, time and revision | Documented `history(id)` provides old/new text and times; adapter captures prior source metadata separately |
| Restore | Native version-checked undo of recorded transitions, with the original record ID | App reads audit and issues a guarded compensating update | Adapter reads native history, then issues a normal `update` using the prior text and captured metadata |
| Retry and scope isolation | Native scoped saved sessions and keyed write receipts | App-enforced scope key, transaction and receipt table | Documented user filters; adapter checks repeat update on same ID, including any new history effect; no measured equivalence to keyed replay |

The measured application adapter sizes were **28 lines for MnemoAI and 80 for SQLite**. These counts exclude blanks and comments and include configuration, schema, inspection and retrieval code in the adapter classes. The separate scenario repair functions were **23 and 12 lines**, respectively. MnemoAI's scenario function has more orchestration because it guards and verifies multiple transitions. SQLite's store class implements the durable functionality itself. Both require one local Python process per active stage and no external service. Both use NumPy and the same local transformer model. SQLite also uses the Python standard library. MnemoAI initialization supplies a registry, scope, reuse policy, and history limits. SQLite initialization supplies a path and bootstraps its application schema. These line counts describe this implementation, not expected development time.

## Mem0 OSS — NOT RUN

A fresh virtual environment could not install `mem0ai==2.2.1` from PyPI. pip returned “No matching distribution found” and a separate request to `https://pypi.org/simple/mem0ai/` returned `curl: (6) Could not resolve host: pypi.org`. No local Ollama executable was available. There was no Mem0 runtime result, so the capability table only describes public APIs and the proposed adapter behavior. The pinned OSS source provides `Memory.from_config`, scoped search, `update`, and `history`. Its native history implementation returns previous and new text, with operation and timestamp fields. [Mem0 OSS overview](https://docs.mem0.ai/open-source/overview) · [Mem0 v2.2.1 source](https://github.com/mem0ai/mem0/blob/v2.2.1/mem0/memory/main.py) · [History schema](https://github.com/mem0ai/mem0/blob/v2.2.1/mem0/memory/storage.py)

On a Mac with network access and a local Ollama installation, run the following from the project root. Start Ollama locally and use a model tag from `ollama list`. The adapter uses local Qdrant files, local history SQLite and the pinned local CPU MiniLM model. It sets `infer=False` for the fictional direct writes and leaves Mem0's search defaults in place apart from the scope and depth.

```bash
python3 -m venv /tmp/mnemo-mem0-comparison
source /tmp/mnemo-mem0-comparison/bin/activate
python -m pip install . 'mem0ai==2.2.1' ollama sentence-transformers
minilm_path=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("sentence-transformers/all-MiniLM-L6-v2", revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"))')
ollama list
HF_HUB_OFFLINE=1 python benchmarks/memory_recovery_comparison.py \
  --backend mem0 --mem0-model-dir "$minilm_path" --ollama-model YOUR_LOCAL_MODEL_TAG \
  --output /tmp/mnemo-mem0-oss-results.json
```

The adapter is included for reproduction and was checked against the tagged API source. Provider setup, exact result metadata and the retry audit effect remain runtime checks. [Mem0 2.2.1 on PyPI](https://pypi.org/project/mem0ai/2.2.1/)

## Studio verification

The **Memory recovery** Playground mode uses the actual saved-session, memory, search, event and history endpoints. It creates a separately named fictional scope. No backend architecture changes were required. Browser verification was blocked by `EPERM` on the FastAPI and Vite listeners and a headless Chrome exit code of 134. The ASGI regression exercises the equivalent calls and the frontend builds. It does not establish rendering or browser behavior.

Start the durable backend using the [Studio instructions](../studio/README.md). If the normal frontend port is occupied, run this from `studio/frontend`:

```bash
npm run dev -- --port 5174 --strictPort
```

1. Open `http://127.0.0.1:5174/#playground/recovery`. Click **Create a saved demo session**. Expect a new name beginning with **Drink recovery**.
2. Store mango tea, replace it with ginger tea and then follow the faulty-write prompts. Before repair, expect one retained coffee record. **Search and inspect the incident** should show the returned coffee text, `import:row-07`, source spans and a matching creation event with a real ID and timestamp.
3. Click **Undo the next recorded step** until the repair is complete. Expect the logged search undo if that search created a frame, followed by add undo and delete undo. **Search after recovery** should return ginger tea from `conversation:turn-02`. Its ID should match the earlier retained ginger-tea record.
4. Reopen the saved scope, inspect it in Memory Studio, then restart FastAPI with the same registry path. Use **Advanced → Saved sessions** to reopen it and verify that the ginger-tea ID and source remain. In DevTools, check for unexpected HTTP errors, stuck controls and stale records.

This evidence supports MnemoAI for local developers who need native, inspectable restoration of bounded scope state and can accept the measured latency and storage overhead. It does not show a speed, space, general retrieval or Mem0 advantage.

## Verification record

- Baseline: 191 Python tests and 3 frontend request tests passed.
- Final: 196 Python tests and 3 frontend request tests passed. The five new tests cover the incident trace and source, repair and scope isolation, stale revisions, disabled history, the Studio HTTP workflow, and SQLite guarded repair and retry. The full Python run includes the existing FastAPI, restart, persistence and concurrency tests.
- Both executable comparison backends completed five trials across fresh subprocesses. The developer demo independently completed repair and a second restart verification using the real cached encoder.
- TypeScript/Vite production build, the Python 0.1.0 wheel build, and all three existing agent integration examples passed.
