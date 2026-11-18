"""A small terminal playground for exploring semantic memory retrieval."""

from .embeddings import SentenceTransformerEmbedder
from .memory import MemoryStore


def run(store: MemoryStore) -> None:
    """Run an interactive session using the supplied memory store."""
    print("MnemoAI memory playground")
    print("Commands: add, search, list, quit")
    print("Memories live only for this session. Similarity is not a truth score.")
    memories = []
    while True:
        try:
            command = input("\nCommand: ").strip().lower()
            if command in ("quit", "exit"):
                print("Goodbye!")
                return
            if command == "add":
                text = input("Memory: ")
                memory = store.add(text)
                memories.append(memory)
                print(f"Saved memory {memory.id}: {memory.text}")
            elif command == "search":
                query = input("Question or search: ")
                results = store.search(query)
                if not results:
                    print("No memories yet. Add one first.")
                for result in results:
                    print(f"[{result.memory.id}] {result.memory.text} "
                          f"(similarity: {result.similarity:.3f})")
            elif command == "list":
                if not memories:
                    print("No memories yet. Add one first.")
                for memory in memories:
                    print(f"[{memory.id}] {memory.text}")
            else:
                print("Choose add, search, list, or quit.")
        except ValueError as exc:
            print(f"Please try again: {exc}")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return


def main() -> None:
    print("Loading the sentence embedding model on CPU...")
    run(MemoryStore(SentenceTransformerEmbedder()))


if __name__ == "__main__":
    main()
