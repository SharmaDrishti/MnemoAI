"""Illustrative fictional timeline; not an accuracy benchmark."""

from datetime import datetime, timedelta, timezone
from mnemoai.clock import SimulationClock
from mnemoai.persistent import PersistentMemoryStore
from mnemoai.policies import FIFO, UniformDecay, Unlimited


class DemoEmbedder:
    """Fixed vector: this example demonstrates retention, not semantic quality."""
    def embed(self, text):
        return [1.0, 0.0]


def main():
    for name, policy in [("Unlimited", Unlimited()), ("FIFO", FIFO(2)),
                         ("Uniform decay", UniformDecay(2, 0.01))]:
        clock = SimulationClock(datetime(2025, 1, 1, tzinfo=timezone.utc))
        with PersistentMemoryStore(":memory:", DemoEmbedder(), policy, clock,
                                   embedding_space="illustrative-fixed-vector") as store:
            for text in ("Mira likes tea", "Mira adopted a dog", "Mira moved to Miami"):
                store.add(text)
                clock.advance(timedelta(days=30))
            print(f"\n{name} after 90 simulated days:")
            for memory in store.list_memories():
                print(f"  {memory.text}: retention={memory.retention:.3f}")
    print("\nIllustrative fictional timeline; not measured benchmark results.")


if __name__ == "__main__":
    main()
