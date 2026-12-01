"""Bounded, scope-local history for exact public memory transitions."""
from dataclasses import dataclass, replace
from datetime import datetime

from .operations import HistoryUnavailableError


_AUDIT_BYTES = 128
_MAX_AUDIT_ENTRIES = 32


@dataclass(frozen=True, slots=True)
class Checkpoint:
    image: bytes
    engine_state: tuple
    last_event: int


@dataclass(frozen=True, slots=True)
class Frame:
    operation: str
    ids: tuple[str, ...]
    before: Checkpoint
    after: Checkpoint

    @property
    def size(self):
        return len(self.before.image) + len(self.after.image) + 256 + sum(64 + len(i) for i in self.ids)


@dataclass(frozen=True, slots=True)
class HistoryAction:
    operation: str
    transition: str
    state_version: str
    timestamp: str


@dataclass(frozen=True, slots=True)
class HistoryStatus:
    state_version: str
    can_undo: bool
    can_redo: bool
    undo_count: int
    redo_count: int
    history_bytes: int
    history_byte_limit: int
    history_operation_limit: int
    audit_count: int
    last_change: str
    sqlite_bytes: int
    sqlite_byte_limit: int
    combined_bytes: int
    combined_byte_limit: int


@dataclass(frozen=True, slots=True)
class MutationResult:
    operation: str
    transition: str
    affected_memory_ids: tuple[str, ...]
    state_version: str
    can_undo: bool
    can_redo: bool
    history_status: str


@dataclass(frozen=True, slots=True)
class Timeline:
    max_operations: int
    max_bytes: int
    revision: int = 0
    undo: tuple[Frame, ...] = ()
    redo: tuple[Frame, ...] = ()
    audit: tuple[HistoryAction, ...] = ()
    last_change: str = 'initial'

    @property
    def audit_limit(self):
        return min(_MAX_AUDIT_ENTRIES, self.max_bytes // 1024)

    @property
    def size(self):
        return sum(f.size for f in self.undo + self.redo) + len(self.audit) * _AUDIT_BYTES

    def record(self, frame, *, required=False):
        if not self.max_operations:
            if required:
                raise HistoryUnavailableError('history_disabled', 'Enable history to delete reversibly')
            return replace(self, revision=self.revision + 1, last_change='disabled')
        frame_limit = self.max_bytes - self.audit_limit * _AUDIT_BYTES
        if frame.size > frame_limit:
            if required:
                raise HistoryUnavailableError('history_capacity', 'This deletion cannot fit in the history budget')
            # The new state cannot be reached from any earlier frame.
            return replace(self, revision=self.revision + 1, undo=(), redo=(), last_change='too_large')
        frames = self.undo[-(self.max_operations - 1):] if self.max_operations > 1 else ()
        remaining = frame_limit - frame.size
        used = sum(f.size for f in frames)
        start = 0
        while used > remaining:
            used -= frames[start].size
            start += 1
        trimmed = len(frames) - start != len(self.undo)
        return replace(self, revision=self.revision + 1, undo=frames[start:] + (frame,), redo=(),
                       last_change='pruned' if trimmed else 'recorded')

    def _audit(self, operation, transition, generation, now: datetime):
        if not self.audit_limit:
            return ()
        item = HistoryAction(operation, transition, f'{generation}:{self.revision + 1}', now.isoformat())
        return (self.audit + (item,))[-self.audit_limit:]

    def erase(self, generation, now):
        return replace(self, revision=self.revision + 1, undo=(), redo=(), last_change='erased',
                       audit=self._audit('erase', 'delete', generation, now))

    def move(self, direction, generation, now):
        source = self.undo if direction == 'undo' else self.redo
        if not source:
            if not self.max_operations:
                raise HistoryUnavailableError('history_disabled', 'Operation history is disabled')
            raise HistoryUnavailableError(f'nothing_to_{direction}', f'No operation is available to {direction}')
        frame = source[-1]
        undo, redo = ((self.undo[:-1], self.redo + (frame,)) if direction == 'undo'
                      else (self.undo + (frame,), self.redo[:-1]))
        timeline = replace(self, revision=self.revision + 1, undo=undo, redo=redo,
                           last_change=direction, audit=self._audit(direction, frame.operation, generation, now))
        return timeline, frame
