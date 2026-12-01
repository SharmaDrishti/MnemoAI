# Evaluate MnemoAI in a local agent

MnemoAI provides durable, scoped memory with source-linked search, retry protection and reversible operations. Start with the Python workflow and measure the budget needed by your own workload. A small SQLite FP32 or FTS5 store may suffice if search is your only requirement. See the [product qualification](product_value_results.md) for measured differences.

## Install and run

From a local checkout, using Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -c 'from mnemoai.core import LocalEncoder; LocalEncoder()'
HF_HUB_OFFLINE=1 python examples/agent_minimal.py
HF_HUB_OFFLINE=1 python examples/agent_chatbot.py
HF_HUB_OFFLINE=1 python examples/agent_multisession.py
```

The encoder initialization downloads the pinned model on first use, if needed. The examples use CPU inference. The chatbot uses a deterministic stand-in for answer generation and the real model for retrieval. The multisession example reopens the durable registry in a new Python process.

## Add memory to an existing agent

Use the [integration guide](agent_integration.md) for the executable add/search example and the host-model callback workflow. Choose a scope using an authenticated application identity. Begin with explicit writes and retry keys before enabling opt-in turn ingestion or a caller-provided filter. Pass the returned source context as untrusted application data. Confirm individual results only when the application has established usefulness.

Choose an active embedding limit and a separate live SQLite limit. If you enable undo, set its count and byte allowance. Use the durable session inventory for actual registry size. Metadata, indexes, and lifecycle events require space even when note payloads are small. Treat a budget rejection as a failed write and let the user decide whether to remove material or start a differently configured scope. On ambiguous completion, retry the same operation with its original key and unchanged payload. Review the [durable session guide](backend_milestone_4.md) for persistence failures and the local authorization boundary.

## Tasks for external developers

1. Install from source in a clean environment and time the first model load. Record Python, OS, CPU and whether the model was cached.
2. Store a note, replay its key, reopen the scope, and verify that exactly one source persists. Create a second scope and verify isolation.
3. Integrate one retrieval call with your own assistant. Check that a returned passage includes enough source information to verify it. Try a query for an unrelated fact and observe the host's behavior.
4. Add enough short and long notes to exceed the active budget and then approach the live-database cap. Inspect which notes become dormant, test a recovery, and note any rejected writes. Compare retained source counts and p95 with a simple SQLite setup.
5. Try metadata update, reversible deletion and undo with history configured. Restart between operations and check the visible state.

Feedback to collect after each task:

- How long did installation and the first successful retrieve take?
- Which code or configuration did you have to write yourself?
- Could you explain why a note was kept, demoted, skipped or rejected?
- Would scoped durability, retry protection or undo remove effort from your application? Which property would affect your choice?
- What minimum recall, p95, and persistent byte cap does your app require?
- Would you choose MnemoAI over your current store for this workload? Which measured tradeoff drives that choice?

This is a test script for future evaluations. No external developer feedback or adoption is claimed.
