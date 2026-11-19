"""Non-destructive proposal generation. No source store mutation or archive retrieval."""
from dataclasses import dataclass
from .memory import _cosine, _vector


@dataclass(frozen=True)
class SleepSource:
    source_id: str
    text: str
    embedding: tuple[float, ...]
    provenance: dict


def propose(sources, threshold=0.95):
    """Group greedily by representative cosine and emit source-linked verbatim proposals."""
    if not 0 <= threshold <= 1:raise ValueError('threshold must be between 0 and 1')
    groups=[]
    for item in sources:
        _vector(item.embedding)
        for group in groups:
            if _cosine(item.embedding,group[0].embedding)>=threshold:
                group.append(item);break
        else:groups.append([item])
    proposals=[]
    for group in groups:
        representative=group[0]
        # Exact identity is a conservative, deliberately strict content-preservation proxy.
        exact=[x.source_id for x in group if x.text==representative.text]
        proposals.append({'text':representative.text,'source_ids':[x.source_id for x in group],
                          'source_provenance':[x.provenance for x in group],
                          'exactly_preserved_source_ids':exact,
                          'source_text_bytes':sum(len(x.text.encode()) for x in group),
                          'proposal_text_bytes':len(representative.text.encode()),
                          'representative_embedding':representative.embedding})
    return proposals


def retrieve_proposals(query_embedding, proposals, limit=5):
    """Search only proposal text/vectors; does not accept or read original archives."""
    query=_vector(query_embedding)
    return sorted(({'text':p['text'],'source_ids':p['source_ids'],
                    'score':_cosine(query,p['representative_embedding'])} for p in proposals),
                  key=lambda item:item['score'],reverse=True)[:limit]
