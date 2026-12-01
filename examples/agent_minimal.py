"""Store and retrieve source data with local memory and no model provider."""
from tempfile import TemporaryDirectory

from mnemoai import AgentMemory, MemoryScope, SessionStore
from mnemoai.core import LocalEncoder


def main():
    encoder = LocalEncoder(local_files_only=True)
    options = dict(embedder=encoder, encoder_id=encoder.identity)
    scope = MemoryScope('demo-user', 'notebook')
    with TemporaryDirectory() as directory:
        with AgentMemory.open_session(SessionStore(directory), scope, create=True, **options) as agent:
            saved = agent.add('I prefer mango tea.', {'source': 'demo note'}, idempotency_key='note-1')
            saved_session_id = agent.session_id
        with AgentMemory.open_session(SessionStore(directory), saved_session_id, **options) as agent:
            context = agent.retrieve('What drink do I prefer?', limit=1)
            assert context.feedback.memory_ids == (saved.id,)
            print('Reopened saved scope. Retrieved source data:')
            print(context.context_json())


if __name__ == '__main__':
    main()
