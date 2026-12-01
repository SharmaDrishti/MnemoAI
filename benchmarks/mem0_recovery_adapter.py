"""Optional Mem0 OSS adapter for the same incident using local components."""
from importlib.metadata import version
import os
from pathlib import Path
from time import perf_counter

from examples.memory_recovery_demo import NOTES, QUESTION, expect_context, require


PRIMARY, SECONDARY = 'fictional-user', 'fictional-other'


class Mem0Reference:
    def __init__(self, directory, model_dir, ollama_model):
        from mem0 import Memory

        root = Path(directory)
        self.package_version = version('mem0ai')
        self.store = Memory.from_config({
            'vector_store': {'provider': 'qdrant', 'config': {
                'collection_name': 'recovery', 'path': str(root / 'qdrant'),
                'embedding_model_dims': 384, 'on_disk': True}},
            'history_db_path': str(root / 'history.db'),
            'embedder': {'provider': 'huggingface', 'config': {
                'model': model_dir, 'embedding_dims': 384,
                'model_kwargs': {'device': 'cpu', 'local_files_only': True}}},
            'llm': {'provider': 'ollama', 'config': {
                'model': ollama_model, 'ollama_base_url': 'http://127.0.0.1:11434'}},
        })

    @staticmethod
    def row(hit):
        metadata = hit.get('metadata') or {}
        return dict(id=hit['id'], text=hit['memory'], metadata={
            key: metadata[key] for key in ('source', 'actor') if key in metadata})

    def add(self, index, scope):
        text, metadata = NOTES[index]
        return self.store.add(text, user_id=scope, metadata=metadata, infer=False)['results'][0]['id']

    def sole_id(self, scope):
        rows = self.store.get_all(filters={'user_id': scope}, top_k=20)['results']
        require(len(rows) == 1, f'Expected one memory for {scope}')
        return rows[0]['id']

    def search(self, scope=PRIMARY):
        result = self.store.search(QUESTION, filters={'user_id': scope}, top_k=1)
        return [self.row(hit) for hit in result['results']]

    def inspect(self, scope):
        identity = self.sole_id(scope)
        return dict(memories=[self.row(self.store.get(identity))], events=self.store.history(identity))


def prepare(backend):
    identity = backend.add(0, PRIMARY)
    expect_context(backend.search(), 0)
    backend.store.update(identity, text=NOTES[1][0], metadata=NOTES[1][1])
    valid = backend.inspect(PRIMARY)
    expect_context(backend.search(), 1)
    backend.store.update(identity, text=NOTES[2][0], metadata=NOTES[2][1])
    erroneous = backend.inspect(PRIMARY)
    event, = [item for item in erroneous['events']
              if item['new_memory'] == NOTES[2][0] and item['old_memory'] == NOTES[1][0]]
    backend.add(3, SECONDARY)
    expect_context(backend.search(SECONDARY), 3)
    return dict(valid=valid, erroneous=erroneous, offending_event=event,
                host_context=[expect_context(backend.search(), 2)])


def recover(backend, incident):
    current = backend.inspect(PRIMARY)
    require(current == incident['erroneous'], 'Incident state changed')
    identity = current['memories'][0]['id']
    origin = incident['offending_event']
    prior_metadata = incident['valid']['memories'][0]['metadata']
    start = perf_counter()
    mutation = backend.store.update(identity, text=origin['old_memory'], metadata=prior_metadata)
    elapsed = (perf_counter() - start) * 1000
    return dict(operations=[mutation], recovery_ms=elapsed, restored=backend.inspect(PRIMARY),
                host_context=[expect_context(backend.search(), 1)])


def verify(backend):
    persisted = backend.inspect(PRIMARY)
    began = perf_counter()
    observed = backend.search()
    first_query_ms = (perf_counter() - began) * 1000
    expect_context(observed, 1)
    identity = persisted['memories'][0]['id']
    # A supported repeat UPDATE on a stable ID. Check its history side effect.
    backend.store.update(identity, text=NOTES[1][0], metadata=NOTES[1][1])
    final = backend.inspect(PRIMARY)
    require(final['memories'] == persisted['memories'], 'Retry changed the repaired memory')
    return dict(persisted=final, host_context=[expect_context(backend.search(), 1)],
                first_query_after_restart_ms=first_query_ms,
                isolated_context=[expect_context(backend.search(SECONDARY), 3)],
                same_payload_retry_version_created=len(final['events']) != len(persisted['events']))


def configure_process(directory):
    # Set before Mem0 import so local cache/telemetry configuration is bounded.
    os.environ['MEM0_DIR'] = str(Path(directory) / 'mem0-local')
    os.environ['MEM0_TELEMETRY'] = 'false'
