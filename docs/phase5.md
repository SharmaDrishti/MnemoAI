# MnemoAI v2 targeted experiment

## Diagnosis of v1

Phase 4 v1 admits every memory at strength 1. Each older memory has usually decayed below 1, so incoming memories have an automatic advantage when a capacity decision occurs. Salience affects how quickly a memory weakens, not its initial score. This is an explicit source of recency bias, though the magnitude depends on ages and rates. `scripts/phase5_diagnostics.py` replays the first 50 development histories using the frozen v1 configuration and reads evidence IDs only after each history has been processed. Never use these labels to set scores or evict.

The retrospective sample contains 41 evicted evidence and 1,197 evicted other sessions, and 57 retained evidence and 919 retained other sessions. Median word counts were 2,174 and 1,533 for evicted evidence and other sessions, versus 2,385 and 1,950 for retained evidence and other sessions. Median chunk counts were 14/9 and 14/12 respectively. Median importance at eviction was 0.50 for evidence and 0.38 for other; median strengths at eviction were 0.91 and 0.92. Median age at eviction was 5.72 and 4.44 days; median age at final snapshot was 1.23 and 1.06 days for retained evidence and other. These groups are imbalanced and eviction-time ages and end-of-history ages are measured at different times. Labels identify benchmark evidence, not objectively important information. Results show a dataset-specific correlation consistent with the length baseline's performance, not causal proof. V1 evicted the oldest memory in its own state in 554 of 1,238 decisions.

## Semantic cue estimator

`importance.py` flags six interpretable categories: preferences, personal facts, commitments, goals, events and temporal cues. Importance is `clip(0.15 + 0.6*(number of categories detected/6) + 0.25*distinctiveness, 0, 1)`. The current experiment holds distinctiveness at the neutral value 0.5 rather than using future information. These are simple lexical patterns over actual session text, not a pretrained semantic classifier or gold labels. They may miss paraphrases, over-count quoted or assistant statements and mistake negation for facts. The score is not calibrated; the dataset comparison includes neutral (0.5) and length-only controls as well as a semantic-cue-only baseline. A future online distinctiveness score could use only existing retained memories, but must not consult future items or benchmark labels.

## V2 equations and ablations

For memory `i`, short activation `a_i` and long strength `l_i` lie in [0,1]. Its fixed online importance `I_i` is the cue score at ingestion; dynamic evidence from observable recall changes the strengths, not the lexical score itself. Defaults are exploratory rather than fitted biological parameters.

- On insertion `a_i=1`; `l_i=0.1+0.9 I_i`; overall eviction score `S_i=0.35 a_i+0.65 l_i`. Thus new items need not all receive score 1.
- Between events, with age interval Δ in days: `a_i <- a_i exp(-0.10 Δ)` and `l_i <- l_i exp(-0.002(1-0.75 I_i) Δ)`. Importance therefore slows long-term decay. If the adaptive-decay switch is off, use `I_i=0` in that rate only.
- An explicit observed recall moves `a_i` toward 1 by 30% of its remaining gap and `l_i` toward 1 by 10% of its remaining gap. Search alone is not a recall event.
- Related experiences boost the long component of up to three existing neighbors using `0.05 * cosine * (1-l_j)` if similarity is at least 0.7; a recall can boost graph neighbors similarly using the configured association weight. No future question or evidence label is used. Neighbor links use session centroids and only past and present content.
- Evict the lowest weighted score at capacity, including the newly arriving item. Parameters and ablation flags are recorded per condition. Switches can turn off adaptive decay, experience/recall consolidation boosts, and associations separately. The no-consolidation ablation retains the long component but disables its event-based boosts; it is not a short-only model.

This is inspired by the idea of memory activation and consolidation, not a neurological model. Mistaken importance cues, generic associations, long-session max pooling, repeated irrelevant experiences and biased feedback can produce false consolidation or premature forgetting. Semantic similarity is not contradiction. Existing conservative temporal facts and confirmation remain unchanged.

## Fact extraction investigation

For a future playground, a small named-entity tagger can propose people, places and organizations, but entities alone are not subject–attribute–value facts and cannot determine an update. For example, the [BERT NER model card](https://huggingface.co/dslim/bert-base-NER) describes entity categories. An NLI cross-encoder such as [nli-distilroberta-base](https://huggingface.co/cross-encoder/nli-distilroberta-base) scores sentence pairs for entailment, neutral and contradiction, but it is not an independently validated temporal update detector. CPU runtime, memory and error rates for these candidates have not been measured on this Mac. A future pipeline could suggest structured candidate facts and ask for confirmation, preserving the existing temporal store; do not auto-supersede on model output.

## Comparison protocol

`scripts/phase5_benchmark.py` compares v1, v2, FIFO, length salience, cue salience and v2 neutral/length controls and ablations on the existing pilot and first 50 development questions, with identical chunk embeddings and timestamp cutoff. The 20-session run is fixed before inspecting results. A separate 1,500,000-byte chunk-embedding-budget run uses a smaller ten-question development sample plus pilot; actual active SQLite and model/cache memory are not byte-matched by this constraint. No held-out questions or evidence labels enter memory decisions. Both experiments are exploratory; no superiority or biological-validity claim follows from them.

## Actual outcomes

The fixed 20-session comparison evaluated 50 development questions (46 eligible for evidence recall), plus the pilot. No held-out evaluation was performed. Average development evidence recall@5 / evidence retention recall:

| Condition | Recall@5 | Evidence retained |
|---|---:|---:|
| FIFO | 42.0% | 44.2% |
| V1 with length importance | 46.6% | 50.6% |
| Length-only salience | 68.4% | 72.4% |
| Semantic-cue-only salience | 52.7% | 55.6% |
| V2, semantic cues | 45.3% | 46.4% |
| V2, neutral importance | 44.2% | 47.1% |
| V2, length importance | 64.9% | 68.1% |
| V2, association disabled | 45.3% | 46.4% |
| V2, event-based consolidation disabled | 45.3% | 46.4% |
| V2, fixed long-decay rate | 45.3% | 46.4% |

The equal 1,500,000-byte chunk-embedding budget experiment used ten development questions (eight eligible) plus the pilot: FIFO/v1 recall@5 19.2%, length-only and cue-only salience each 32.9%, v2 cue or length 30.4%, v2 neutral 19.2%. This is an illustrative small-sample comparison; the budget excludes other SQLite structures, full text, model and cache. Its v2 ablations also gave the same aggregate recall. Detailed per-question results are in ignored `data/results/phase5_c20.json` and `phase5_bytes.json`; aggregate results/configuration are in `reports/phase5_comparison.json`. Both runs were conducted concurrently with other local work, so their timings are not controlled.

The controlled fictional scenarios show the target survived with v2 in all five specified sequences, but it also survived in both no-consolidation and no-association v2 variants. For repeated recall, the score before competition was 0.7430 with event-based consolidation and 0.7251 with consolidation disabled; both survived. Thus the controlled results show a change in strength but do not demonstrate an additional retention benefit attributable to consolidation in these examples. Hand-assigned salience makes these scenarios explanatory, not evidence of generalization. See `reports/phase5_cognitive.json`.
