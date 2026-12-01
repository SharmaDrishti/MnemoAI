"""Retained-payload subunit packing and exact-offset preservation metrics."""
from collections import Counter
import math,re,struct
import numpy as np


def windows(text, max_bytes=1500):
    """Contiguous UTF-8-safe windows with Python-character offsets."""
    if max_bytes<4:raise ValueError('Window must fit any UTF-8 character')
    raw=text.encode('utf-8');pos=0;char_pos=0;result=[]
    while pos<len(raw):
        piece=raw[pos:pos+max_bytes].decode('utf-8',errors='ignore')
        if not piece:raise ValueError('Cannot split UTF-8 safely')
        length=len(piece.encode('utf-8'));result.append((char_pos,char_pos+len(piece),piece));pos+=length;char_pos+=len(piece)
    return result


def tokens(text):return re.findall(r'[a-z0-9]+',text.casefold())


def bm25(query,docs):
    return _bm25_counts(query, [Counter(tokens(text)) for text in docs])


def _bm25_counts(query, counts):
    df=Counter()
    for c in counts:df.update(c.keys())
    n=len(counts);avg=sum(sum(c.values()) for c in counts)/max(n,1);scores=[]
    query_terms=set(tokens(query))
    for doc in counts:
        total=sum(doc.values());score=0.0
        for term in query_terms:
            frequency=doc[term]
            if frequency:score+=math.log(1+(n-df[term]+.5)/(df[term]+.5))*frequency*2.2/(frequency+1.2*(.25+.75*total/max(avg,1)))
        scores.append(score)
    return scores


def _unit_scores(rows, query_vector):
    """Compute each retained unit's best chunk cosine."""
    if not rows:
        return []
    q = np.asarray(query_vector)
    q_norm = np.linalg.norm(q)
    scores = []
    for row in rows:
        encoded = row['embedding']
        if isinstance(encoded, (bytes, bytearray, memoryview)):
            width = struct.unpack('<I', encoded[:4])[0]
            matrix = np.frombuffer(encoded, dtype='<f4', offset=4).reshape(-1, width).astype(np.float64)
        else:
            matrix = np.asarray(__import__('json').loads(encoded))
        similarity = matrix @ q / np.maximum(np.linalg.norm(matrix, axis=1) * q_norm, 1e-12)
        scores.append(float(np.max(similarity)))
    return scores


def retrieve(rows, query, query_vector, *, limit=5, output_budget=8000, window_bytes=1500):
    """Pack RRF-ranked windows from retained rows and their embeddings."""
    return _rank_windows(rows, query, _unit_scores(rows, query_vector), limit=limit,
                         output_budget=output_budget, window_bytes=window_bytes)


def _prepare_windows(rows, window_bytes=1500):
    return [
        ({'row': row, 'start': start, 'end': end, 'text': text}, Counter(tokens(text)))
        for row in rows for start, end, text in windows(row['payload'], window_bytes)
    ]


def _rank_windows(rows, query, units, *, limit=5, output_budget=8000, window_bytes=1500, prepared=None):
    if prepared is None:
        prepared = _prepare_windows(rows, window_bytes)
    fragments = [fragment for fragment, _ in prepared]
    unit_order=sorted(range(len(rows)),key=lambda i:(-units[i],rows[i]['seq']));rank={rows[i]['memory_id']:r for r,i in enumerate(unit_order,1)}
    sparse=_bm25_counts(query,[counts for _,counts in prepared]);order=sorted(range(len(fragments)),key=lambda i:(-sparse[i],fragments[i]['row']['seq'],fragments[i]['start']))
    sparse_rank={idx:r for r,idx in enumerate(order,1)}
    final=sorted(range(len(fragments)),key=lambda i:(-(1/(60+rank[fragments[i]['row']['memory_id']])+1/(60+sparse_rank[i])),fragments[i]['row']['seq'],fragments[i]['start']))
    chosen=[];used=0
    for i in final:
        fragment=fragments[i];size=len(fragment['text'].encode('utf-8'))
        if used+size<=output_budget:chosen.append(fragment);used+=size
        if len(chosen)>=limit:break
    return chosen,used,len(fragments)


def clipped_spans(fragment):
    """Project a returned payload window onto the stored original-source spans."""
    out=[];a,b=fragment['start'],fragment['end']
    for span in fragment['row']['spans']:
        lo=max(a,span['payload_start']);hi=min(b,span['payload_end'])
        if lo<hi:
            value=dict(span);value['start']=span['start']+lo-span['payload_start'];value['end']=span['start']+hi-span['payload_start'];out.append(value)
    return out


def coverage(text, intervals):
    """Exact source-offset coverage: strict, non-whitespace full and partial.

    Every non-whitespace character—including punctuation, digits and letters—is
    required. This measures preserved characters, not whether an answer is true.
    """
    covered=bytearray(len(text))
    for start,end in intervals:
        if not 0<=start<=end<=len(text):raise ValueError('Source offset outside text')
        covered[start:end]=b'\x01'*(end-start)
    strict=all(covered)
    indices=[i for i,c in enumerate(text) if not c.isspace()]
    if not indices:return {'strict':strict,'normalized':True,'partial':1.0}
    count=sum(covered[i] for i in indices)
    return {'strict':strict,'normalized':count==len(indices),'partial':count/len(indices)}
