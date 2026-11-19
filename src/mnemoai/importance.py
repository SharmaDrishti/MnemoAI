"""Transparent, label-free heuristics for prospective semantic importance.

These detect surface cues, not the truth or lasting importance of statements.
"""
import re

_PATTERNS = {
    'preference': r'\b(?:i (?:prefer|like|love|enjoy|dislike|hate)|my favou?rite)\b',
    'personal_fact': r'\b(?:i (?:am|live|work|study|have|was born)|my (?:name|job|address|birthday))\b',
    'commitment': r'\b(?:i (?:will|promised|must|need to|plan to)|appointment|deadline)\b',
    'goal': r'\b(?:my goal|i (?:want|hope|aim) to|i am trying to)\b',
    'event': r'\b(?:graduated|married|moved|started|diagnosed|hired|retired)\b',
    'temporal': r'\b(?:yesterday|tomorrow|next week|last year|\d{4}|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
}


def importance_features(text: str) -> dict[str, bool]:
    """Flag interpretable lexical cues; ignore labels, questions and gold data."""
    return {name: bool(re.search(pattern, text, flags=re.IGNORECASE)) for name, pattern in _PATTERNS.items()}


def semantic_importance(text: str, distinctiveness: float = 0.5) -> float:
    """Bounded cue coverage plus online distinctiveness, independent of length."""
    if not 0 <= distinctiveness <= 1:
        raise ValueError('Distinctiveness must be between 0 and 1')
    features = importance_features(text)
    return min(1.0, 0.15 + 0.6 * sum(features.values()) / len(features) + 0.25 * distinctiveness)
