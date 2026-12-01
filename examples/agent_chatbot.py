"""Add durable memory to a chatbot callback, optionally using local Ollama."""
import argparse
from contextlib import nullcontext
from tempfile import TemporaryDirectory

from mnemoai import AgentMemory, MemoryCandidate, MemoryScope, SessionStore
from mnemoai.core import LocalEncoder

from ollama_memory_agent import invoke_ollama, select_note


def explicit_note(turn):
    selected = select_note(turn.text, None)
    return [MemoryCandidate(selected)] if selected else []


def demo_reply(request):
    """A deterministic stand-in for a chatbot the host already owns."""
    if request.message.lower().startswith('remember:'):
        return 'I saved the note you asked me to remember.'
    hits = request.retrieval.as_data()
    return hits[0]['text'] if hits else 'I have no stored note for this conversation.'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', help='Optional model served by Ollama on localhost')
    parser.add_argument('--store', help='Use a persistent directory instead of a temporary demo directory')
    args = parser.parse_args()
    invoke = (lambda request: invoke_ollama(args.model, request)) if args.model else demo_reply
    target = nullcontext(args.store) if args.store else TemporaryDirectory()
    with target as directory:
        encoder = LocalEncoder(local_files_only=True)
        with AgentMemory.open_session(
            SessionStore(directory), MemoryScope('demo-user', 'chatbot'), create=True,
            ingestion='extracted', extractor=explicit_note, duplicate_policy='reuse', reinforcement=True,
            embedder=encoder, encoder_id=encoder.identity,
        ) as agent:
            saved = agent.ask('Remember: I prefer mango tea.', invoke, idempotency_key='demo-save')
            print(saved.answer)
            turn = agent.ask('What tea do I prefer?', invoke)
            print(turn.answer)
            provided = turn.request.retrieval.feedback.memory_ids
            assert provided, 'The note should be available to the chatbot'
            print('Source provided:', provided[0])
            if not args.model:
                # This deterministic demo returns the exact first source as its answer.
                assert turn.answer == turn.request.retrieval.as_data()[0]['text']
                receipt = agent.confirm(turn.request.retrieval, provided[0],
                                        idempotency_key='demo-used:' + turn.request.retrieval.feedback.search_receipt)
                print('Explicit feedback:', receipt.status)


if __name__ == '__main__':
    main()
