# Search latency engineering replay

This report supplements the 0.1.0 validation. Its 11.2 ms and 105.2 ms means remain in the original report unchanged. The new replay uses the same 13 reused development histories, one abstention, cached ingestion vectors, pinned local MiniLM, and fixed policies. Each history and configuration gets three unprofiled searches from identical post-ingestion images and one cProfile replay. Query embedding is excluded. Mean, median and nearest-rank p95 summarize the per-history medians. At 13 histories, p95 is the largest observed value and is descriptive. The two version runs occurred sequentially on Apple Silicon with the same Python, libraries and thread settings. Shared CPU conditions and model runtime can vary between runs.

| Configuration | Version | Mean ms | Median ms | p95 ms |
|---|---|---:|---:|---:|
| Noncompact | Original | 9.99 | 9.90 | 12.00 |
| Noncompact | Optimized | 6.41 | 5.20 | 10.00 |
| Compact | Original | 169.47 | 9.89 | 668.40 |
| Compact | Optimized | 167.74 | 5.18 | 649.21 |

The pre/post comparison matched every ranked source window, source offset, retained ID, fallback reason, recovery ID, event-type count, and post-search budget reading. No budget violation occurred. Per-mode results below were identical before and after optimization.

| Metric | Noncompact | Compact |
|---|---:|---:|
| Evidence-session retention | 79.2% | 91.7% |
| Evidence-session retrieval | 79.2% | 79.2% |
| Marked-turn partial coverage | 74.0% | 72.4% |
| Mean embedding bytes | 425,811 | 238,732 |
| Mean SQLite bytes | 1,508,273 | 1,549,863 |
| Regenerations per single pass | 0 | 12 |
| Permanent deletions per single pass | 279 | 208 |

## Where search spent its time

- The original compact route averaged 159.47 ms in model regeneration, about 94% of the measured 169.47 ms mean. The optimized route averaged 160.92 ms in regeneration. Candidate count and encoding were kept fixed. The small observed compact mean and p95 differences do not establish a regeneration or tail improvement.
- The original active phase averaged 5.16 ms noncompact and 5.11 ms compact, including SQLite row loading, source reconstruction, dense scores, initial ranking and fallback gating. Optimized values were 4.82 ms in both modes. Final ranking averaged 4.55 ms originally and 1.42–1.56 ms after reuse.
- The fallback interval averaged 0.13 ms noncompact and about 0.29 ms compact after subtracting regeneration from the original nominal mean phase figures. This interval includes FTS candidate selection, dormant row reconstruction and wrapper overhead. It is not a pure FTS timing. The profile saw dormant fallback candidates on four of 13 histories.
- Across the 13 baseline cProfile calls per mode, SQLite execute calls accounted for about 3 ms noncompact and 5 ms compact. Source rendering took about 6–7 ms cumulative. Active plus final BM25 took about 120–122 ms cumulative, including tokenization and transient counters. Matrix conversion ran 609 times per mode originally and 211 times after reuse. NumPy conversion self-time was about 1 ms across the original profile, so allocation call count is evidence of redundant work, not a measurement of peak heap or Torch memory.
- Budget and event handling averaged under 0.07 ms in each replay. This workload does not show index rebuilding as a bottleneck. Dense vectors are decoded and scored directly against the query. SQLite index maintenance and possible VACUUM are separate budget-pressure concerns, and public snapshot rollback is outside this engine timer.

The optimization reuses active cosine scores and the initial packed ranking when no new dormant candidates arrive. It computes query terms and norm once per scoring pass. When dormant candidates arrive, it recomputes the lexical and fused ranks over the expanded candidate set. It keeps source provenance, ordering, packing, threshold, limits, and recovery behavior. Larger gains would require an independently evaluated encoder batching or candidate strategy. Batch-specific numerical changes, retained vector storage, and quality effects must be measured first.

## Reproduce

Run the same profiling script with the original core checkout at 58a2f5f and then the optimized checkout, sharing the ignored dataset, manifest and ingestion cache. Copy the new profiling script into the original checkout's scripts directory. Use the same Python environment and different previously absent output directories.

```bash
PYTHONHASHSEED=2027 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/profile_search.py data/results/product_search_replay
```

For each mode, take the median of each row's three timing values, then aggregate across histories. Check the stable records for exact equality. Under ignored data/results, the local run produced product_search_baseline and product_search_optimized, each with pairs.jsonl and the two cProfile tables. The portable aggregate is [product_search_profile.json](../reports/product_search_profile.json). The 98 reserved questions were not evaluated.
