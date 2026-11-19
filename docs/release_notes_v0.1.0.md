# MnemoAI 0.1.0 — draft release notes

MnemoAI is a local Python memory engine for AI agents. It stores source-linked text and metadata in SQLite snapshots, supports compact dormant memories and confirmed-use reactivation, and exposes events and configurable retention policies. MnemoBench includes paired-checkpoint tools and research scripts. MnemoStudio is planned and is not part of this release.

## Highlights

- `MnemoCore` public API for adding, searching, inspecting, deleting, confirming use, and saving/restoring memories.
- Free CPU Sentence Transformer embeddings, with a local rule-based agent example.
- Configurable budgets, FIFO/LRU/LFU/probation/adaptive admission, and optional research mechanisms.
- 82 automated tests passed locally on Python 3.14.2, including a cached-model smoke test. The GitHub Actions workflow is configured but has not yet run remotely.
- MIT licensed, copyright 2026 Drishti Sharma.

## Preliminary evidence

In a paired comparison of 13 previously examined development histories (12 evidence-eligible), compact dormant embeddings used 43.9% fewer stored embedding bytes, retained 53.0% more dormant sessions on average and produced 25.4% fewer permanent deletion events. Evidence-session retention was 91.7% versus 79.2%, while evidence-session retrieval was 79.2% in both conditions. Mean total SQLite size increased from 1.508 MB to 1.549 MB, and mean search latency increased from 11.2 ms to 105.2 ms, excluding query embedding. Marked-turn partial retrieval was 72.4% versus 74.0%. These are exploratory results, not answer accuracy or a held-out result. The 98 held-out questions remain unused. See `docs/release_validation.md` for the full methodology and limitations.

## Known limits

Snapshots require explicit save; the API is not thread-safe. The total SQLite budget excludes model weights and temporary process memory. Dormant keyword recovery may miss paraphrases. Temporal updates are structured and explicit, and biologically inspired mechanisms remain experimental. A normal clean installation with dependency downloads and the remote CI workflow remain to be verified in a network-enabled environment before publishing.
