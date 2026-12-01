# MnemoAI product readiness audit

## What should stay

MnemoCore already provides explicit active-index and whole-SQLite budgets, local embeddings, source-linked search, event inspection, policy configuration, useful-recall confirmation, deletion, and atomic snapshot replacement. Keep compact versus noncompact as an explicit choice. Keyword fallback and regeneration use retained SQLite content, so recovery can work after demotion without a separate text archive. Keep those semantics, the existing FastAPI response shapes, and all published development artifacts.

## Verified limitations and priorities

| Priority | Finding from the code and existing evidence | Smallest responsible change | Risk / effort |
|---|---|---|---|
| 1 | Search ranks active rows for the fallback overlap check, decodes them again to find the best cosine, then ranks the same rows again when no dormant candidates arrive. When fallback runs, the existing timer includes candidate lookup, source rendering and regeneration together. | Measure the engine and public API separately. Reuse identical active results and scores where safe. Keep candidate count, result packing, regeneration and events fixed. | Low to medium. Test exact windows, ordering, reasons, events and budgets. |
| 2 | The release report attributes about 1.24 seconds over 13 compact queries to regeneration. That is about 95 ms per query averaged across all histories, close to the published 94 ms search gap. This supports regeneration as the main cause in that run. The internal timers do not isolate every remaining cost. | Profile and benchmark complete pairs under the frozen development inputs. Measure matrix work, lexical lookup, rendering, ranking and budget checks. A batching or caching change requires a separate measured justification, including numerical stability and storage accounting. | Low for measurement. Medium or higher for candidate, encoder or cache changes. |
| 3 | The public API serializes the whole SQLite image before operations for rollback, renders source text for search, and fetches state and events separately in Studio. Budget pressure may trigger VACUUM. Public API timings include work outside the research engine timer. | Keep rollback and budget handling. Profile them before replacing transaction boundaries or reshaping the API. | High if changing persistence guarantees. |
| 4 | The example is a rule-based agent. Application developers must currently arrange retrieval, prompt construction, ingestion, persistence and scoped stores themselves. | Optional model-agnostic adapter. Separate retrieved data from instructions, cap context, opt into ingestion via callbacks, persist one store per trusted application identity, and require explicit source feedback. | Medium. Test snapshots, scope isolation, stale feedback, policy behavior and invalid inputs. |
| 5 | The existing development histograms and overlap audit show dependent histories. The release comparison has 13 reused histories, one abstention and 12 evidence-eligible questions. | Keep engineering and retrieval claims sample-specific. Freeze an expanded protocol and use an independent corpus for independent evaluation. | High for an independent benchmark, low for a protocol. |
| 6 | Studio's app-level session and events use real FastAPI responses. The server holds in-memory sessions and runs synchronous engine calls on its event-loop thread. It is a local single-user demonstration. | Improve the teaching flow with two real sessions and explicit measurement labels. Treat authentication, worker concurrency, persistent server sessions and input limits as a separate deployment project. | Medium for live comparison and high for a production service. |

## Compatibility correction

The metadata declared Python 3.10, but rollback and snapshots require sqlite3 serialization methods introduced in Python 3.11. That meant the advertised 3.10 support did not cover working MnemoCore operations. Set the package minimum to 3.11, matching the existing CI matrix. The public method signatures and snapshot format stay compatible. [Python sqlite3 documentation](https://docs.python.org/3.11/library/sqlite3.html#sqlite3.Connection.serialize)

## Risks to investigate separately

- Dormant keyword fallback can miss paraphrases. Changing filtering or adding a vector cache could change retrieval, memory budgets, and reproducibility. The present evidence does not select a replacement.
- The public snapshot is an application-controlled SQLite file. Security controls for hostile uploads, multiple writers, access control and data retention must be specified before exposing it as a service.
- Automatically ingesting full streams may retain transient or sensitive data. Use an application-supplied selection policy and treat any text placed in model context as untrusted. Delimiting it is a useful interface convention with limited security guarantees.
- The existing exact overlap audit found 1,327 session IDs and 1,494 exact-text hashes crossing development and held-out partitions, and one connected component of all 500 questions if either overlap links questions. This is historical audit evidence. The reserved examples will not be inspected or evaluated during this phase. Independence cannot be inferred from unique question IDs.
- Snapshot options and encoder identity are checked on load. Model initialization, FTS5 and SQLite serialization support still need clean-install and supported-platform coverage. Browser verification must run against the actual local frontend.
