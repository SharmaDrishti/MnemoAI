"""Small utilities for reading reproducible paired MnemoBench checkpoints."""
import json
from pathlib import Path
from statistics import mean


def read_pairs(path):
    """Read complete JSONL pairs; reject incomplete or malformed records."""
    pairs=[]
    for number,line in enumerate(Path(path).read_text().splitlines(),1):
        if not line.strip():continue
        record=json.loads(line)
        rows=record.get('pair',[])
        if len(rows)!=2 or {row.get('compact') for row in rows}!={False,True}:
            raise ValueError(f'Incomplete pair on line {number}')
        if any(row.get('question_id')!=record.get('question_id') for row in rows):
            raise ValueError(f'Mismatched question IDs on line {number}')
        pairs.append(record)
    return pairs


def summarize_retrieval(pairs):
    """Macro-average labeled session retrieval for complete eligible pairs."""
    result={}
    for compact,name in ((False,'noncompact'),(True,'compact')):
        rows=[next(row for row in pair['pair'] if row['compact']==compact) for pair in pairs]
        values=[row['session_retrieval'] for row in rows if row.get('eligible') and row.get('session_retrieval') is not None]
        result[name]={'histories':len(rows),'eligible':len(values),'session_retrieval':mean(values) if values else None}
    return result
