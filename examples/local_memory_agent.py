"""A local retrieval agent using MnemoCore and a free Sentence Transformer.

This is deliberately a small rule-based agent, not an LLM. It chooses whether
to store a user instruction or retrieve relevant context and reports only
source text. Run: python examples/local_memory_agent.py --demo
"""
import argparse
from mnemoai import MnemoCore


class LocalMemoryAgent:
    def __init__(self, memory):
        self.memory = memory

    def respond(self, message):
        message = message.strip()
        if message.lower().startswith('remember '):
            text = message[len('remember '):].strip()
            self.memory.add(text, {'source': 'local-agent'})
            return 'Saved: ' + text
        response = self.memory.search(message, limit=1)
        if not response.results:
            return 'I could not find a stored memory.'
        # Display the source; the caller, not this demo, decides whether it was useful.
        return 'Relevant stored context: ' + response.results[0].text


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--demo',action='store_true')
    parser.add_argument('--allow-download',action='store_true',help='allow first model download')
    args=parser.parse_args()
    with MnemoCore(local_files_only=not args.allow_download) as memory:
        agent=LocalMemoryAgent(memory)
        if args.demo:
            print(agent.respond('Remember I prefer mango tea.'))
            print(agent.respond('What drink do I like?'))
        else:
            print('Type “remember …” or ask a question; type quit to exit.')
            while True:
                try: message=input('You: ').strip()
                except (EOFError,KeyboardInterrupt): break
                if message.lower() in ('quit','exit'): break
                if message:
                    try: print('Agent:',agent.respond(message))
                    except ValueError as exc:print('Agent:',exc)

if __name__=='__main__':main()
