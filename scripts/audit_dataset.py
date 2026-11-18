"""Descriptive integrity audit; no held-out questions or labels are used."""
import json, hashlib, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime
from html import escape
import numpy as np
from sentence_transformers import SentenceTransformer

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'scripts'))
from run_pilot import content, parse_date

def stats(xs):
    return {'n':len(xs),'min':min(xs),'median':float(np.median(xs)), 'p90':float(np.percentile(xs,90)), 'max':max(xs)} if xs else {}
def chart(title, values, path):
    if not values: return
    hist, edges=np.histogram(values,bins=12)
    h=max(hist); bars=[]
    for i,n in enumerate(hist):
        height=200*int(n)/h; x=55+i*45
        bars.append(f'<rect x="{x}" y="{245-height:.1f}" width="39" height="{height:.1f}" fill="#527ac8"/><text x="{x}" y="265" font-size="8">{edges[i]:.0f}</text>')
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="650" height="300"><rect width="100%" height="100%" fill="white"/><text x="25" y="30" font-size="18">{escape(title)}</text><text x="25" y="55" font-size="12">12 bins; labels show lower bin edge; max bin count {h}</text>'+''.join(bars)+'</svg>'
    path.write_text(svg)

def main():
    start=time.perf_counter(); raw=(root/'data/raw/longmemeval_s_cleaned.json').read_bytes(); data=json.loads(raw)
    split=json.loads((root/'data/splits/longmemeval_s_seed2027.json').read_text())
    assert hashlib.sha256(raw).hexdigest()==split['source_sha256']
    partition={qid:name for name in ('pilot','development','held_out') for qid in split[name]}
    parents={r['question_id']:r['question_id'] for r in data}
    def find(x):
        while parents[x]!=x:
            parents[x]=parents[parents[x]]; x=parents[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parents[b]=a
    owners=defaultdict(set); hash_owners=defaultdict(set); hashes_by_id=defaultdict(set)
    counts=[]; gaps=[]; turns=[]; token_lengths=[]; ages=[]; cat=Counter(); session_texts={}
    for r in data:
        qid=r['question_id']; sessions=r['haystack_sessions']; counts.append(len(sessions)); turns.extend(len(x) for x in sessions)
        dates=sorted(map(parse_date,r['haystack_dates'])); gaps.extend((b-a).total_seconds()/86400 for a,b in zip(dates,dates[1:]))
        for sid,s in zip(r['haystack_session_ids'],sessions):
            text=content(s); digest=hashlib.sha256(text.encode()).hexdigest()
            owners[sid].add(qid); hash_owners[digest].add(qid); hashes_by_id[sid].add(digest); session_texts.setdefault(digest,text)
        if partition[qid]!='held_out':
            cat[r['question_type']]+=1; question_date=parse_date(r['question_date']); evidence=set(r['answer_session_ids'])
            ages.extend((question_date-parse_date(d)).total_seconds()/86400 for sid,d in zip(r['haystack_session_ids'],r['haystack_dates']) if sid in evidence)
    for groups in (owners,hash_owners):
        for ids in groups.values():
            ids=list(ids)
            for x in ids[1:]: union(ids[0],x)
    sizes=Counter(find(q) for q in parents); cross_id=sum(bool({partition[q] for q in ids}&{'development'}) and bool({partition[q] for q in ids}&{'held_out'}) for ids in owners.values())
    cross_hash=sum(bool({partition[q] for q in ids}&{'development'}) and bool({partition[q] for q in ids}&{'held_out'}) for ids in hash_owners.values())
    signatures=Counter(tuple(sorted(r['haystack_session_ids'])) for r in data)
    exact_cross=0
    sigparts=defaultdict(set)
    for r in data: sigparts[tuple(sorted(r['haystack_session_ids']))].add(partition[r['question_id']])
    exact_cross=sum('development' in x and 'held_out' in x for x in sigparts.values())
    print('Loading tokenizer',flush=True); model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu',local_files_only=True); tok=model.tokenizer
    texts=list(session_texts.values());
    for starti in range(0,len(texts),128):
        enc=tok(texts[starti:starti+128],add_special_tokens=True,truncation=False,return_length=True,verbose=False)
        token_lengths.extend(enc['length'])
    report={'dataset_sha256':split['source_sha256'],'session_counts_per_history':stats(counts),'turns_per_session_occurrence':stats(turns),
        'gap_days_between_adjacent_sessions':stats(gaps),'unique_session_token_lengths':stats(token_lengths),
        'model_max_sequence_length':model.max_seq_length,'unique_sessions':len(texts), 'unique_sessions_over_limit':sum(n>model.max_seq_length for n in token_lengths),
        'pilot_development_question_categories':dict(cat),'pilot_development_evidence_age_days':stats(ages),
        'duplicate_session_ids_across_questions':sum(len(v)>1 for v in owners.values()),'session_ids_with_multiple_contents':sum(len(v)>1 for v in hashes_by_id.values()),
        'dev_heldout_shared_session_ids':cross_id,'dev_heldout_shared_exact_content_hashes':cross_hash,
        'repeated_exact_history_sets':sum(v>1 for v in signatures.values()),'dev_heldout_shared_exact_history_sets':exact_cross,
        'overlap_connected_component_sizes':sorted(sizes.values(),reverse=True)[:20], 'num_overlap_components':len(sizes),
        'semantic_redundancy':'not computed; exact content overlap is not semantic similarity', 'seconds':time.perf_counter()-start}
    out=root/'reports';out.mkdir(exist_ok=True)
    (out/'dataset_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    chart('Sessions per history',counts,out/'session_counts.svg');chart('Tokens per unique session',token_lengths,out/'session_tokens.svg');chart('Evidence age in days: pilot + development',ages,out/'evidence_age.svg');chart('Days between sessions',gaps,out/'session_gaps.svg')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
