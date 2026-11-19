"""Deterministic fictional event sequences; never uses benchmark labels."""
from datetime import datetime, timedelta, timezone
import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mnemoai.reversible import ReversibleConfig, ReversibleMemory
from mnemoai.stage_a_units import make_units
from mnemoai.temporal import TemporalFactStore

T=datetime(2024,1,1,tzinfo=timezone.utc)
def add(store,seq,text,vector,day,importance=.5):
    turns=[{'role':'user','content':text}]
    unit=make_units(str(seq),str(seq),seq,T.isoformat(),turns,'session')[0]
    store.add(seq,unit,[vector],turns,now=T+timedelta(days=day),importance=importance)
    return unit.memory_id

def scenario(mode,reinforcement):
    store=ReversibleMemory(ReversibleConfig(80,500000,mode=mode,reinforcement=reinforcement,fallback_threshold=.9))
    old=add(store,0,'My important medical appointment is in June.',[1,0],0,.95)
    add(store,1,'The office coffee machine is noisy.',[0,1],20,.1)
    row=store.db.execute('SELECT status FROM nodes WHERE node_id=?',(old,)).fetchone()
    old_status=row['status'] if row else 'deleted'
    found=store.search('medical appointment',[1,0])
    recovered=old in found['recovered_ids']
    returned=old in {x['row']['memory_id'] for x in found['results']}
    if returned:store.confirm_use(old)
    after=store.db.execute('SELECT status,recalls,storage_strength FROM nodes WHERE node_id=?',(old,)).fetchone()
    if returned and after:
        store.search('medical appointment',[1,0]);store.confirm_use(old)
    final=store.db.execute('SELECT status,recalls,storage_strength FROM nodes WHERE node_id=?',(old,)).fetchone()
    for i in range(2,6):add(store,i,'irrelevant advertisement number '+str(i),[0,1],20+i,.1)
    last=store.db.execute('SELECT status FROM nodes WHERE node_id=?',(old,)).fetchone()
    result={'old_after_pressure':old_status,'old_returned':returned,'dormant_recovered':recovered,
            'after_confirm':dict(after) if after else None,'after_two_confirms':dict(final) if final else None,
            'old_after_irrelevant_stream':last['status'] if last else 'deleted','sizes':store.sizes(),
            'event_types':[event['type'] for event in store.events()]}
    store.close();return result

def association():
    store=ReversibleMemory(ReversibleConfig(1000,500000))
    a=add(store,0,'I enjoy astronomy.',[1,0],0)
    b=add(store,1,'I own a telescope.',[1,0],0)
    store.associate(a,b,.8)
    before=store.db.execute('SELECT storage_strength FROM nodes WHERE node_id=?',(b,)).fetchone()[0]
    store.search('astronomy',[1,0]);store.confirm_use(a)
    after=store.db.execute('SELECT storage_strength FROM nodes WHERE node_id=?',(b,)).fetchone()[0]
    store.close();return {'neighbor_strength_before':before,'neighbor_strength_after':after}

def temporal():
    store=TemporalFactStore(':memory:')
    store.add('person','city','Miami',valid_from=T,recorded_at=T,provenance='fictional A',confirmed_update=True)
    later=T+timedelta(days=10)
    store.add('person','city','Boston',valid_from=later,recorded_at=later,provenance='fictional B',confirmed_update=True)
    old=[f.value for f in store.lookup('person','city',as_of=T+timedelta(days=1))]
    current=[f.value for f in store.lookup('person','city')]
    store.close();return {'historical':old,'current':current,'integration':'separate existing temporal store, no automatic fact extraction'}

def main():
    output={'kind':'controlled fictional scenarios, not benchmark results',
            'permanent':scenario('permanent',False),'cache':scenario('cache',False),
            'reversible_without_reinforcement':scenario('reversible',False),
            'reversible_with_reinforcement':scenario('reversible',True),
            'associative':association(),'temporal':temporal()}
    path=ROOT/'reports/stage_b_controlled.json';path.write_text(json.dumps(output,indent=2)+'\n');print(path)
if __name__=='__main__':main()
