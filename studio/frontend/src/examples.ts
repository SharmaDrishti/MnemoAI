export const install = `# Run from the MnemoAI repository root.
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .`

export const quickstart = `from mnemoai import MnemoCore

with MnemoCore() as memory:
    memory_id = memory.add("I prefer mango tea.", {"source": "user note"})
    response = memory.search("What drink do I like?", limit=3)

    for window in response.results:
        print(window.id, window.text, window.source_spans)

    print(memory.inspect(memory_id)["status"])
    print(memory.stats()["total_sqlite_bytes"])`

export const configure = `from mnemoai import MnemoCore

with MnemoCore(
    active_bytes=250_000,
    total_bytes=1_600_000,
    admission="lru",
    archive_policy="fifo",
    compact_dormant=True,
) as memory:
    print(memory.stats())`

export const snapshots = `from pathlib import Path
from tempfile import TemporaryDirectory
from mnemoai import MnemoCore

with TemporaryDirectory() as folder:
    path = Path(folder) / "memory.sqlite"

    with MnemoCore() as memory:
        memory_id = memory.add("The test rig is in room 204.")
        memory.save(path)

    with MnemoCore.load(path, local_files_only=True) as restored:
        print(restored.inspect(memory_id)["text"])`

export const agent = `from mnemoai import MnemoCore

def recall_context(memory, question):
    """Adapt search results to the input your agent expects."""
    response = memory.search(question, limit=3)
    return [
        {"memory_id": window.id, "text": window.text, "spans": window.source_spans}
        for window in response.results
    ]

def record_feedback(memory, memory_id, *, was_useful):
    if was_useful:
        memory.confirm_use(memory_id)

with MnemoCore(reinforcement=True) as memory:
    memory.add("The user prefers morning meetings.", {"source": "user preference"})
    context = recall_context(memory, "When should I schedule meetings?")
    # Pass context to your agent as source material.
    for item in context:
        print(item["memory_id"], item["text"])
    # When feedback arrives, call record_feedback before another search.`

export const runAgent = `# From the repository root. Omit --allow-download if the model is cached.
python examples/local_memory_agent.py --demo --allow-download`
