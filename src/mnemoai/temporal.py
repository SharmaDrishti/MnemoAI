"""Conservative structured temporal facts; no claim of automatic NLP inference."""
from dataclasses import dataclass
from datetime import datetime
import json
import sqlite3
from .clock import utc


@dataclass(frozen=True)
class Fact:
    id: int
    subject: str
    attribute: str
    value: str
    valid_from: str
    valid_until: str | None
    status: str
    provenance: str
    recorded_at: str


def parse_structured_fact(text: str) -> tuple[str, str, str]:
    """Extract exactly `subject | attribute | value`; no free-text inference."""
    if not isinstance(text, str):
        raise ValueError('Expected subject | attribute | value')
    parts = tuple(part.strip() for part in text.split('|'))
    if len(parts) != 3 or any(not part for part in parts):
        raise ValueError('Expected exactly subject | attribute | value')
    return parts


class TemporalFactStore:
    """Explicit single-valued facts. Caller confirms whether an update supersedes.

    Unconfirmed conflicting statements remain potential contradictions and do not
    alter current facts. No inference from text similarity is performed.
    """
    def __init__(self, path: str):
        self.db=sqlite3.connect(path);self.db.row_factory=sqlite3.Row
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY AUTOINCREMENT,
          subject TEXT NOT NULL, attribute TEXT NOT NULL, value TEXT NOT NULL,
          valid_from TEXT NOT NULL, valid_until TEXT, status TEXT NOT NULL,
          provenance TEXT NOT NULL, recorded_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS fact_events (id INTEGER PRIMARY KEY AUTOINCREMENT,
          event_time TEXT NOT NULL, type TEXT NOT NULL, fact_id INTEGER NOT NULL, payload TEXT NOT NULL);
        ''')

    def close(self): self.db.close()
    def __enter__(self): return self
    def __exit__(self,*args): self.close()

    def _event(self, when, kind, fid, **payload):
        self.db.execute('INSERT INTO fact_events(event_time,type,fact_id,payload) VALUES (?,?,?,?)',
                        (when,kind,fid,json.dumps(payload,sort_keys=True)))

    def events(self):
        return [dict(id=r['id'],time=r['event_time'],type=r['type'],fact_id=r['fact_id'],payload=json.loads(r['payload']))
                for r in self.db.execute('SELECT * FROM fact_events ORDER BY id')]

    def add(self, subject: str, attribute: str, value: str, *, valid_from: datetime,
            recorded_at: datetime, provenance: str, confirmed_update: bool = False) -> Fact:
        if any(not isinstance(x,str) or not x.strip() for x in (subject,attribute,value,provenance)):
            raise ValueError('All fact fields and provenance must be nonempty strings')
        if not isinstance(confirmed_update,bool): raise ValueError('confirmed_update must be boolean')
        subject,attribute,value,provenance=[x.strip() for x in (subject,attribute,value,provenance)]
        start=utc(valid_from); recorded=utc(recorded_at)
        if start > recorded: raise ValueError('Future-dated facts are not accepted')
        current=self.db.execute("SELECT * FROM facts WHERE subject=? AND attribute=? AND status='current'",(subject,attribute)).fetchall()
        if len(current)>1: raise ValueError('Multiple current facts require manual resolution')
        old=current[0] if current else None
        if old and start < datetime.fromisoformat(old['valid_from']):
            raise ValueError('Out-of-order updates require manual resolution')
        conflict=bool(old and old['value'].casefold()!=value.casefold())
        if old and start == datetime.fromisoformat(old['valid_from']) and conflict and confirmed_update:
            raise ValueError('Conflicting updates require strictly later validity time')
        status='potentially_contradictory' if conflict and not confirmed_update else ('uncertain' if not confirmed_update and not old else 'current')
        if old and not conflict: status='uncertain'  # duplicate claim requires its own review
        with self.db:
            if conflict and confirmed_update:
                self.db.execute("UPDATE facts SET status='historical', valid_until=? WHERE id=?",(start.isoformat(),old['id']))
                self._event(recorded.isoformat(),'historical_update',old['id'],valid_until=start.isoformat())
            cursor=self.db.execute('INSERT INTO facts(subject,attribute,value,valid_from,status,provenance,recorded_at) VALUES (?,?,?,?,?,?,?)',
                                   (subject,attribute,value,start.isoformat(),status,provenance,recorded.isoformat()))
            fid=cursor.lastrowid
            self._event(recorded.isoformat(),'contradiction_detection' if conflict else 'fact_creation',fid,
                        status=status, prior_fact_id=old['id'] if old else None, confirmed=confirmed_update)
        return self.get(fid)

    def get(self,fid):
        row=self.db.execute('SELECT * FROM facts WHERE id=?',(fid,)).fetchone()
        if not row: raise KeyError(fid)
        return Fact(**dict(row))

    def lookup(self,subject,attribute,*,as_of: datetime | None=None,include_uncertain=False):
        rows=self.db.execute('SELECT * FROM facts WHERE subject=? AND attribute=? ORDER BY valid_from,id',(subject,attribute)).fetchall()
        target=utc(as_of).isoformat() if as_of else None
        return [Fact(**dict(r)) for r in rows if
                ((r['status']=='current' if target is None else r['status'] in ('current','historical') and r['recorded_at']<=target and r['valid_from']<=target and (r['valid_until'] is None or target<r['valid_until']))
                 or (include_uncertain and r['status'] in ('uncertain','potentially_contradictory') and (target is None or (r['valid_from']<=target and r['recorded_at']<=target))))]
