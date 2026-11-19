"""Transparent linear scoring with learned, explicitly supplied weights."""
from dataclasses import dataclass
import math
from .importance import importance_features

FEATURES=('preference','personal_fact','commitment','goal','event','temporal','length')

def feature_vector(text: str) -> tuple[float, ...]:
    cues=importance_features(text)
    return tuple(float(cues[k]) for k in FEATURES[:-1])+(min(len(text.split())/2000,1.0),)

@dataclass(frozen=True)
class LearnedImportance:
    weights: tuple[float, ...]
    def __post_init__(self):
        if len(self.weights)!=len(FEATURES) or not all(math.isfinite(w) and w>=0 for w in self.weights) or sum(self.weights)<=0:
            raise ValueError('Need nonnegative finite weights with positive sum')
    def score(self,text: str) -> float:
        return sum(x*w for x,w in zip(feature_vector(text),self.weights))/sum(self.weights)
