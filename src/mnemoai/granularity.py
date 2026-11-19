"""Verbatim memory units with explicit source provenance; no fact inference."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class SourceSpan:
    session_id: str
    turn_index: int
    role: str
    start: int
    end: int
    timestamp: str


@dataclass(frozen=True)
class MemoryUnit:
    unit_id: str
    text: str
    timestamp: str
    spans: tuple[SourceSpan, ...]


def sentence_spans(text: str):
    """Simple extractive sentence boundaries; not a linguistic parser."""
    spans=[]
    for match in re.finditer(r'[^.!?\n]+(?:[.!?]+|(?=\n)|$)', text):
        start,end=match.span();segment=text[start:end]
        start+=len(segment)-len(segment.lstrip());end-=len(segment)-len(segment.rstrip())
        if end>start:spans.append((start,end))
    return spans or ([(0,len(text))] if text else [])


def units(session_id: str, timestamp: str, turns: list, mode: str):
    if mode not in ('session','turn','extractive'):
        raise ValueError('Unknown memory granularity')
    result=[]
    if mode=='session':
        spans=tuple(SourceSpan(session_id,i,t['role'],0,len(t['content']),timestamp) for i,t in enumerate(turns) if t['content'].strip())
        text='\n'.join(f"{t['role']}: {t['content']}" for t in turns if t['content'].strip())
        return [MemoryUnit(session_id,text,timestamp,spans)] if text else []
    for i,turn in enumerate(turns):
        text=turn['content'];role=turn['role']
        if not text.strip():continue
        boundaries=sentence_spans(text) if mode=='extractive' else [(0,len(text))]
        if mode=='extractive' and len(boundaries)>1:boundaries=[boundaries[0],boundaries[-1]]
        for start,end in boundaries:
            span=SourceSpan(session_id,i,role,start,end,timestamp)
            result.append(MemoryUnit(f'{session_id}:{i}:{start}:{end}',text[start:end],timestamp,(span,)))
    return result
