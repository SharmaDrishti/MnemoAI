"""Data types for the optional model-independent AgentMemory adapter."""
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json


@dataclass(frozen=True)
class MemoryScope:
    """Application-provided user and agent identities for a saved scope."""

    user_id: str = field(repr=False)
    agent_id: str = field(default='default', repr=False)

    def __post_init__(self):
        for value in (self.user_id, self.agent_id):
            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                raise ValueError('User and agent identities must be nonblank strings up to 256 characters')
            value.encode('utf-8')

    @property
    def name(self):
        value = json.dumps([self.user_id, self.agent_id], ensure_ascii=True)
        return 'agent:' + hashlib.sha256(value.encode('ascii')).hexdigest()


@dataclass(frozen=True)
class ConversationTurn:
    text: str = field(repr=False)
    role: str = 'user'
    turn_id: str | None = field(default=None, repr=False)
    source: str | None = field(default=None, repr=False)
    timestamp: datetime | None = None
    metadata: dict = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class MemoryCandidate:
    """Application-selected text and optional provenance for one stored note."""

    text: str = field(repr=False)
    metadata: dict = field(default_factory=dict, repr=False)
    occurrence_id: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class FeedbackReceipt:
    """Control data for explicit feedback. No memory text or metadata."""

    session_id: str
    search_receipt: str = field(repr=False)
    memory_ids: tuple[str, ...]


@dataclass(frozen=True)
class MemoryContext:
    """Untrusted source windows ready for an application's data channel."""

    feedback: FeedbackReceipt
    _json: str = field(repr=False)
    fallback: bool
    regeneration_count: int

    def context_json(self):
        return self._json

    def as_data(self):
        # Return a fresh structure so caller edits cannot change feedback membership.
        return json.loads(self._json)

    @classmethod
    def from_search(cls, memory, response, token, session_id, byte_limit, *, limit):
        # Build one highest-ranked source per memory. Each source window stays intact.
        sources, ids = [], []
        for hit in response.results:
            if len(ids) >= limit:
                break
            if hit.id in ids:
                continue
            status = memory.inspect(hit.id)['status']
            entry = {'id': hit.id, 'text': hit.text, 'status': status,
                     'metadata': hit.metadata, 'source_spans': hit.source_spans}
            content = _context_json([*sources, entry])
            if len(content.encode('utf-8')) <= byte_limit:
                sources.append(entry)
                ids.append(hit.id)
        return cls(FeedbackReceipt(session_id, token, tuple(ids)), _context_json(sources),
                   response.fallback, response.regeneration_count)


def _context_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))
