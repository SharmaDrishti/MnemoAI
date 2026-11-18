"""Session-level retrieval metrics and paired question-level bootstrap intervals."""
import math
import random
from typing import Sequence


def retrieval_metrics(ranked_ids: Sequence[str], evidence: set[str]) -> dict[str, float]:
    if not evidence:
        raise ValueError('Evidence must be nonempty; score abstention separately')
    # Duplicate session IDs count once, preserving first rank.
    ranked = list(dict.fromkeys(ranked_ids))
    rel = [int(x in evidence) for x in ranked]
    recall = lambda k: sum(rel[:k]) / len(evidence)
    reciprocal = next((1 / (i + 1) for i, x in enumerate(rel) if x), 0.0)
    dcg = sum(value / math.log2(i + 2) for i, value in enumerate(rel[:5]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(evidence), 5)))
    return {'recall_at_1': recall(1), 'recall_at_5': recall(5), 'mrr': reciprocal, 'ndcg_at_5': dcg / ideal}


def paired_bootstrap(a: Sequence[float], b: Sequence[float], *, seed: int = 2027, samples: int = 10000) -> dict[str, float]:
    if len(a) != len(b) or len(a) < 2 or samples < 1:
        raise ValueError('Need paired observations and a positive sample count')
    differences = [x-y for x, y in zip(a,b)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(differences) for _ in differences)/len(differences) for _ in range(samples))
    return {'mean_difference':sum(differences)/len(differences), 'lower_2_5_percent':means[int(.025*(samples-1))],
            'upper_97_5_percent':means[int(.975*(samples-1))]}
