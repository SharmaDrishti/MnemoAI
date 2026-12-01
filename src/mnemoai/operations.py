"""Typed outcomes and errors for public memory mutations."""
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Literal


class BudgetError(RuntimeError):
    """The operation cannot fit within the memory budgets."""


class DuplicateMemoryError(ValueError):
    """The selected duplicate policy rejects an already retained memory."""

    def __init__(self, memory_id, *, replayed=False):
        super().__init__('An identical memory already exists')
        self.memory_id = memory_id
        self.replayed = replayed


class IdempotencyConflictError(ValueError):
    """A key was already used for a different payload in this operation."""


class ReceiptCapacityError(RuntimeError):
    """The live scope cannot accept another retry receipt."""


class InvalidConfirmationError(ValueError):
    """The specified search did not return this memory or is no longer current."""


class TransactionError(RuntimeError):
    """A memory operation or restoration could not be completed safely."""


class EncoderError(RuntimeError):
    """The configured encoder failed while processing text."""


class ScopeBusyError(RuntimeError):
    """Another writer owns the scope or the local snapshot has changed."""


class StateVersionError(ValueError):
    """The operation was based on a stale or foreign live scope version."""


class HistoryUnavailableError(RuntimeError):
    """The requested transition is unavailable or cannot fit in history."""

    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


class UpdateUnavailableError(ValueError):
    """A legacy identity does not retain enough context to update safely."""


@dataclass(frozen=True)
class OperationResult:
    """Small immutable operation receipt; contains no source text or metadata."""

    id: str
    status: Literal['created', 'already_exists', 'duplicate_rejected', 'confirmed', 'already_confirmed']
    replayed: bool = False


def fingerprint(value):
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('ascii')).digest()


def retry_slot(operation, key):
    if key is None:
        return None
    if not isinstance(key, str) or re.fullmatch(r'[A-Za-z0-9._:-]{1,128}', key) is None:
        raise ValueError('Idempotency key must contain 1–128 ASCII letters, digits or ._:-')
    return operation, hashlib.sha256(key.encode('ascii')).digest()
