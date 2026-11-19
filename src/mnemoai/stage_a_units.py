"""Separate experimental verbatim units, provenance and charged context.

Passages are character spans selected mechanically, not verified atomic facts.
"""
from dataclasses import dataclass, asdict
import hashlib
from .granularity import sentence_spans


@dataclass(frozen=True)
class Span:
    session_id: str
    occurrence: int
    turn_index: int
    speaker: str
    timestamp: str
    start: int
    end: int
    relation: str


@dataclass(frozen=True)
class Unit:
    memory_id: str
    session_id: str
    occurrence: int
    timestamp: str
    target_text: str
    payload: str
    spans: tuple[Span, ...]

    def metadata(self):
        return {'memory_id':self.memory_id,'session_id':self.session_id,
                'occurrence':self.occurrence,'timestamp':self.timestamp,
                'spans':[asdict(span) for span in self.spans]}


def make_units(namespace: str, session_id: str, occurrence: int, timestamp: str, turns: list, mode: str, *, context_chars: int = 160):
    """Create units with verbatim targets and bounded explicitly sourced context."""
    if mode not in ('session','turn','pair','passage') or context_chars < 0:
        raise ValueError('Invalid unit mode or context size')
    parts=[]
    for t in turns:
        if t.get('role') not in ('user','assistant') or not isinstance(t.get('content'),str):
            raise ValueError('Expected user/assistant turns with string content')
        parts.append((t['role'],t['content']))
    targets=[]
    if mode=='session':targets=[[(i,0,len(text)) for i,(_,text) in enumerate(parts) if text.strip()]]
    elif mode=='turn':targets=[[(i,0,len(text))] for i,(_,text) in enumerate(parts) if text.strip()]
    elif mode=='pair':targets=[[(j,0,len(parts[j][1])) for j in range(i,min(i+2,len(parts))) if parts[j][1].strip()] for i in range(0,len(parts),2)]
    else:
        targets=[[(i,a,b)] for i,(_,text) in enumerate(parts) for a,b in sentence_spans(text) if text[a:b].strip()]
    out=[]
    for seq,target in enumerate(targets):
        if not target:continue
        context=[]; first=target[0][0];last=target[-1][0]
        if mode!='session' and context_chars:
            if first>0:
                t=parts[first-1][1];context.append((first-1,max(0,len(t)-context_chars),len(t),'previous_turn'))
            if last+1<len(parts):
                t=parts[last+1][1];context.append((last+1,0,min(len(t),context_chars),'next_turn'))
        if mode=='passage':
            i,a,b=target[0];bounds=sentence_spans(parts[i][1]);idx=bounds.index((a,b))
            if idx>0:context.append((i,*bounds[idx-1],'previous_sentence'))
            if idx+1<len(bounds):context.append((i,*bounds[idx+1],'next_sentence'))
        spans=[];render=[]
        for i,a,b in target:
            role,text=parts[i];spans.append(Span(session_id,occurrence,i,role,timestamp,a,b,'target'));render.append(f'{role}: {text[a:b]}')
        target_text='\n'.join(render);payload=target_text
        if context:
            extra=[]
            for i,a,b,relation in context:
                role,text=parts[i]
                if b<=a:continue
                spans.append(Span(session_id,occurrence,i,role,timestamp,a,b,relation));extra.append(f'{relation} {role}: {text[a:b]}')
            if extra:payload+='\n[context]\n'+'\n'.join(extra)
        uid=hashlib.sha256(f'{namespace}\0{occurrence}\0{mode}\0{seq}'.encode()).hexdigest()
        out.append(Unit(uid,session_id,occurrence,timestamp,target_text,payload,tuple(spans)))
    return out


def fully_covered(spans, session_id, occurrence, turn_index, content_length):
    """Whether stored spans cover every original character of a labeled turn."""
    intervals=sorted((s['start'],s['end']) for s in spans if s['session_id']==session_id and s['occurrence']==occurrence and s['turn_index']==turn_index)
    covered=0
    for start,end in intervals:
        if start>covered:return False
        covered=max(covered,end)
    return covered>=content_length
