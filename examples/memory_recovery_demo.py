"""Run a fictional preference incident, recover it after restart, and verify it."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from mnemoai import AgentMemory, MemoryScope, SessionStore
from mnemoai.core import LocalEncoder


QUESTION = 'What is my preferred drink?'
NOTES = (
    ('My preferred drink is mango tea.', {'source': 'conversation:turn-01', 'actor': 'user'}),
    ('My preferred drink is ginger tea.', {'source': 'conversation:turn-02', 'actor': 'user'}),
    ('My preferred drink is coffee.', {'source': 'import:row-07', 'actor': 'faulty-import'}),
    ('My preferred drink is rooibos.', {'source': 'conversation:turn-03', 'actor': 'other-user'}),
)
KEYS = ('initial', 'correction', 'bad-import', 'initial')
USER = MemoryScope('fictional-user', 'drinks-assistant')
OTHER_USER = MemoryScope('fictional-other', 'drinks-assistant')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def expect_context(rows, index):
    text, metadata = NOTES[index]
    require(len(rows) == 1, 'Expected exactly one result in the isolated scope')
    observed = rows[0]
    require(observed['text'].removeprefix('user: ') == text, 'Retrieved an unexpected preference')
    require(observed['metadata'] == metadata, 'Retrieved source attribution differs from the input')
    return observed


class MnemoRecovery:
    """Small host integration using the public AgentMemory and SessionStore APIs."""

    def __init__(self, directory, encoder, *, enable_history=True):
        self.store = SessionStore(directory)
        self.options = dict(embedder=encoder, encoder_id=encoder.identity)
        self.history = dict(history_max_operations=8, history_bytes=6_400_000) if enable_history else {}

    def open(self, scope=USER, *, create=False):
        return AgentMemory.open_session(self.store, scope, create=create, limit=1, **self.options,
                                        **(dict(duplicate_policy='reuse', **self.history) if create else {}))

    def inspect(self, identity):
        with self.store.open(identity, write=False, **self.options) as core:
            return dict(version=core.state_version, memories=core.list_memories(), events=core.events(),
                        undo_audit=[asdict(event) for event in core.history_events()],
                        limits=asdict(core.history_status()), storage=core.stats())

    @staticmethod
    def write(agent, index):
        return agent.add(*NOTES[index], idempotency_key=KEYS[index])

    def undo(self, identity, version):
        with self.store.open(identity, **self.options) as core:
            return asdict(core.undo(expected_version=version))

    @staticmethod
    def retrieve(agent):
        # This records the actual request received by the host callback.
        captured = []

        def inspect_host_request(request):
            captured.extend(json.loads(request.context_json()))
            return 'Host request captured'

        agent.ask(QUESTION, inspect_host_request)
        return captured


def prepare(backend):
    with backend.open(USER, create=True) as agent:
        identity = agent.session_id
        initial = backend.write(agent, 0)
        original = backend.inspect(identity)
        require(original['memories'][0]['id'] == initial.id, 'Initial write was not retained')
        remove_initial = agent.delete(initial.id, expected_version=original['version'], reversible=True)
        corrected = backend.write(agent, 1)
        expect_context(backend.retrieve(agent), 1)
        valid = backend.inspect(identity)
        removed = agent.delete(corrected.id, expected_version=valid['version'], reversible=True)
        invalid = backend.write(agent, 2)
        before_search = backend.inspect(identity)
        observed = expect_context(backend.retrieve(agent), 2)
        bad_state = backend.inspect(identity)
        search_recorded = bad_state['version'] != before_search['version']
        require(observed['id'] == invalid.id and observed['source_spans'], 'Missing exact source evidence')
        origin, = [event for event in bad_state['events']
                   if event['type'] == 'memory_creation' and event['node_id'] == observed['id']]
    with backend.open(OTHER_USER, create=True) as other:
        aside = backend.write(other, 3)
        expect_context(backend.retrieve(other), 3)
    return dict(session_id=identity, original=original, valid=valid, erroneous=bad_state,
                operations=[asdict(op) for op in (initial, remove_initial, corrected, removed, invalid)],
                host_context=[observed], offending_event=origin, other_user_id=aside.id,
                before_bad_search_version=before_search['version'], search_undo_required=search_recorded)


def recover(backend, incident):
    with backend.open(USER) as agent:
        identity = agent.session_id
        starting = backend.inspect(identity)
        bad = incident['host_context'][0]
        require(starting['version'] == incident['erroneous']['version'], 'The incident state changed')
        require(starting['memories'][0]['id'] == bad['id'], 'Incident record could not be identified')
        transitions = ['add', 'delete']
        if incident['search_undo_required']:
            transitions.insert(0, 'search')
        operations = []
        version = starting['version']
        began = perf_counter()
        for transition in transitions:
            operation = backend.undo(identity, version)
            require(operation['transition'] == transition, 'Unexpected recovery history')
            operations.append(operation)
            version = operation['state_version']
        elapsed = (perf_counter() - began) * 1000
        require(bad['id'] in operations[-2]['affected_memory_ids'], 'Undo did not target the offending write')
        result = expect_context(backend.retrieve(agent), 1)
        return dict(operations=operations, recovery_ms=elapsed,
                    host_context=[result], restored=backend.inspect(identity))


def verify(backend):
    with backend.open(USER) as agent:
        reopened = backend.inspect(agent.session_id)
        begun = perf_counter()
        observed = backend.retrieve(agent)
        first_query_ms = (perf_counter() - begun) * 1000
        restored = expect_context(observed, 1)
        starting = backend.inspect(agent.session_id)
        retry = backend.write(agent, 1)
        old_bad_retry = backend.write(agent, 2)
        final = backend.inspect(agent.session_id)
        require(retry.replayed and retry.id == restored['id'], 'Correction retry created a new record')
        require(old_bad_retry.replayed and old_bad_retry.id != restored['id'], 'Bad operation was not replayed safely')
        require(starting['version'] == final['version'] and starting['memories'] == final['memories'],
                'Retries mutated durable state')
    with backend.open(OTHER_USER) as other:
        isolated = expect_context(backend.retrieve(other), 3)
        require(isolated['id'] != restored['id'], 'Memory leaked between scopes')
    return dict(persisted=final, reopened_version=reopened['version'], first_query_after_restart_ms=first_query_ms,
                host_context=[restored], isolated_context=[isolated],
                correction_retry=asdict(retry), bad_retry=asdict(old_bad_retry))


def fresh_process(root, stage, incident=None):
    run = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--stage', stage, '--root', str(root)],
                         input=json.dumps(incident), capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f'Recovery stage {stage} failed:\n{run.stderr}')
    return json.loads(run.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Write fictional incident evidence to this new JSON file')
    parser.add_argument('--root', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--stage', choices=('recover', 'verify'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    encoder = LocalEncoder(local_files_only=True)
    if args.stage:
        backend = MnemoRecovery(args.root, encoder)
        print(json.dumps(recover(backend, json.load(sys.stdin)) if args.stage == 'recover' else verify(backend)))
        return
    if args.output is None:
        parser.error('--output is required')
    if args.output.exists():
        parser.error('Choose a new output file')
    with TemporaryDirectory(prefix='mnemo-recovery-') as directory:
        backend = MnemoRecovery(directory, encoder)
        incident = prepare(backend)
        repair = fresh_process(directory, 'recover', incident)
        reopened = fresh_process(directory, 'verify')
        require(repair['restored']['memories'] == incident['valid']['memories'],
                'Recovery restored different content or identifiers')
        require(reopened['reopened_version'] == repair['restored']['version'],
                'A restart did not preserve the restored version')
        evidence = dict(question=QUESTION, incident=incident, recovery=repair, after_restart=reopened)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(evidence, stream, indent=2)
            stream.write('\n')
    print('Established the valid preference for ginger tea.')
    print(f"Observed coffee in the host request. Source: {NOTES[2][1]['source']}.")
    print(f"Traced the incorrect write to memory {incident['offending_event']['node_id']}.")
    print('Opened a new process and undid: ' + ', '.join(op['transition'] for op in repair['operations']) + '.')
    print('Opened a second new process and confirmed the original ginger-tea ID, safe retries and scope isolation.')
    print(f"Evidence: {args.output}")


if __name__ == '__main__':
    main()
