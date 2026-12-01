# Product evaluation protocol

## Frozen engineering replay

Use the release slice of 13 development histories (indices 65:78), the same dataset checksum, chronology, input cache, pinned CPU model, 250,000 active-index bytes, 1,600,000 SQLite bytes, FIFO admission, three dormant candidates, and 8,000 output bytes. Replay search three times from identical post-ingestion SQLite images per history and configuration. Compare mean, median and nearest-rank p95 of the per-history medians. Use cProfile separately from latency measurements. Require identical ranked source windows, fallback and regeneration, events, metrics and post-search bytes before accepting an optimization. This replay cannot strengthen generalization claims.

## Expanded evidence

- Freeze corpus checksums, source rendering, chronology, encoder revision, candidate and output budgets, random seeds, thresholds and code revision before scoring. Use development data for engineering and calibration. Keep the 98 reserved questions untouched pending separate owner approval.
- Audit exact normalized text and source session overlap. The current LongMemEval corpus has one overlap component and can support within-corpus dependent evidence. Start with a pinned [LoCoMo release](https://github.com/snap-research/LoCoMo) after checking license and overlap. Its public release has ten conversations, so group by whole conversation and participant where possible and treat it as a limited external check. If there are too few independent conversation groups, use a permissioned separately sourced benchmark and report cluster counts.
- Pair compact and noncompact configurations under fixed pressure and no-pressure budgets with permanent FIFO and a no-recovery ablation. Keep candidate, ranker and output settings common. Track evidence-session retention and retrieval, marked-turn coverage, embedding and SQLite bytes, budget violations, permanent deletion, regeneration and latency with and without query encoding.
- Predeclare one primary quality outcome and paired latency and quality tolerances from independent calibration and application requirements. Use paired whole-conversation cluster bootstrap intervals where independent groups exist. Report descriptive differences when history dependence prevents credible inference. Keep future questions, reference answers and evidence out of retention.
