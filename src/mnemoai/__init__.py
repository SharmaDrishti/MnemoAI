"""Building blocks for MnemoAI's local semantic memory prototype."""

from .memory import Memory, MemoryStore, SearchResult
from .core import MnemoCore, MemoryResult, SearchResponse
from .history import HistoryAction, HistoryStatus, MutationResult
from .operations import (
    BudgetError, DuplicateMemoryError, EncoderError, IdempotencyConflictError,
    HistoryUnavailableError, InvalidConfirmationError, OperationResult, ReceiptCapacityError,
    ScopeBusyError, StateVersionError, TransactionError, UpdateUnavailableError,
)

from .sessions import SessionLimitError, SessionNotFoundError, SessionRecoveryError, SessionStore, SessionVersionError

from .agent import AgentMemory
from .agent_context import ConversationTurn, FeedbackReceipt, MemoryCandidate, MemoryContext, MemoryScope

__all__ = [
    "MnemoCore", "BudgetError", "MemoryResult", "SearchResponse", "Memory", "MemoryStore",
    "SearchResult", "OperationResult", "DuplicateMemoryError", "EncoderError",
    "IdempotencyConflictError", "InvalidConfirmationError", "ReceiptCapacityError",
    "ScopeBusyError", "TransactionError", "HistoryUnavailableError", "StateVersionError",
    "UpdateUnavailableError", "HistoryAction", "HistoryStatus", "MutationResult",
    "SessionStore", "SessionRecoveryError", "SessionVersionError", "SessionLimitError", "SessionNotFoundError",
    "AgentMemory", "ConversationTurn", "FeedbackReceipt", "MemoryCandidate", "MemoryContext", "MemoryScope",
]
