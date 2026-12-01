"""Seed two isolated scopes and reopen them from a fresh Python process."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from mnemoai import AgentMemory, MemoryScope, SessionStore
from mnemoai.core import LocalEncoder


NOTES = {'alice': 'I prefer mango tea.', 'bob': 'I prefer roasted coffee.'}


def phase(directory, action):
    encoder = LocalEncoder(local_files_only=True)
    store = SessionStore(directory)
    for user, note in NOTES.items():
        with AgentMemory.open_session(store, MemoryScope(user, 'assistant'), create=action == 'seed',
                                      embedder=encoder, encoder_id=encoder.identity) as agent:
            if action == 'seed':
                stored = agent.add(note, {'source': 'example'}, idempotency_key='preference')
                print(f'{user} stored {stored.id}')
            else:
                context = agent.retrieve('What drink do I prefer?')
                texts = [entry['text'] for entry in context.as_data()]
                assert any(note in text for text in texts)
                assert all(other not in text for other in NOTES.values() if other != note for text in texts)
                print(f'{user} reopened isolated memory: {texts[0]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store')
    parser.add_argument('--phase', choices=['seed', 'read'])
    args = parser.parse_args()
    if args.phase:
        if args.store is None:
            parser.error('--phase requires --store')
        phase(args.store, args.phase)
        return
    target = nullcontext(args.store) if args.store else TemporaryDirectory()
    with target as directory:
        for action in ('seed', 'read'):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--store', directory,
                            '--phase', action], check=True)


if __name__ == '__main__':
    main()
