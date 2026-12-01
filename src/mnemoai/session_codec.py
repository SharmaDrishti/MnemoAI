"""Versioned data-only representation of a committed MnemoCore session."""
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
import math
import re
import struct

from .core import MnemoCore, RECEIPT_LIMIT, _TRANSIENT_ENGINE_FIELDS
from .history import Checkpoint, Frame, HistoryAction
from .operations import BudgetError, OperationResult


FORMAT_VERSION = 1
MAX_LIVE_BYTES = 32_000_000
MAX_HISTORY_BYTES = 32_000_000
MAX_HISTORY_FRAMES = 512
MAX_METADATA_BYTES = 262_144
MAX_IMAGE_BYTES = MAX_LIVE_BYTES + MAX_HISTORY_BYTES
_OPERATIONS = {'add', 'update', 'delete', 'confirm_use', 'search'}
_RECEIPT_STATUSES = {
    'add': {'created', 'already_exists', 'duplicate_rejected'},
    'confirm_use': {'confirmed', 'already_confirmed'},
}
class UnsupportedCheckpointVersion(ValueError):
    """The session row uses a different checkpoint format."""


_HISTORY_STATES = {'initial', 'disabled', 'recorded', 'pruned', 'too_large', 'undo', 'redo', 'erased'}


def json_bytes(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def _valid(condition):
    if not condition:
        raise ValueError('Invalid durable session checkpoint')


def _integer(value, maximum=2**63 - 1):
    return type(value) is int and 0 <= value <= maximum


def valid_hex(value, length):
    return isinstance(value, str) and len(value) == length and re.fullmatch('[0-9a-f]+', value) is not None


def _time(value):
    time = datetime.fromisoformat(value)
    _valid(time.tzinfo is not None and time.utcoffset() is not None)
    return time


def _dimension(db, expected):
    for value, in db.execute('SELECT value FROM embeddings WHERE length(value)>0'):
        _valid(isinstance(value, bytes) and len(value) > 4)
        width, = struct.unpack_from('<I', value)
        _valid(width > 0 and (len(value) - 4) % (4 * width) == 0)
        _valid(expected is None or width == expected)
        expected = width
    return expected


def _limits(core):
    options = core.options
    if (options['total_bytes'] > MAX_LIVE_BYTES or options['active_bytes'] > options['total_bytes']
            or options['history_bytes'] > MAX_HISTORY_BYTES
            or options['history_max_operations'] > MAX_HISTORY_FRAMES):
        raise BudgetError('Session configuration exceeds durable storage limits')


def encode_session(core, *, new_generation=None):
    _limits(core)
    images = []

    dimension = _dimension(core.db, getattr(core, '_durable_dimension',
                                             getattr(core.embedder, 'dimension', None)))
    checked = set(getattr(core, '_durable_verified_images', ()))

    def checkpoint(item, *, history=False):
        nonlocal dimension
        images.append(item.image)
        digest = hashlib.sha256(item.image).hexdigest()
        if history and digest not in checked:
            with core._image_connection(item.image) as db:
                dimension = _dimension(db, dimension)
            checked.add(digest)
        now, pending, *counters = item.engine_state
        _valid(pending is None)
        return [len(item.image), digest, now.isoformat() if now is not None else None, counters, item.last_event]

    def frame(item):
        return [item.operation, item.ids, checkpoint(item.before, history=True), checkpoint(item.after, history=True)]

    timeline = core._timeline
    if new_generation is not None:
        timeline = replace(timeline, revision=0, undo=(), redo=(), audit=(), last_change='initial')
    live = checkpoint(core._checkpoint())
    undo = [frame(f) for f in timeline.undo]
    redo = [frame(f) for f in timeline.redo]
    receipts = [[operation, key.hex(), payload.hex(), result.id, result.status]
                for (operation, key), (payload, result) in core._receipts.items()]
    manifest = json_bytes({
        'format': FORMAT_VERSION, 'generation': new_generation or core._generation,
        'revision': timeline.revision, 'dimension': dimension,
        'live': live, 'undo': undo, 'redo': redo, 'audit': [asdict(a) for a in timeline.audit],
        'last_change': timeline.last_change, 'receipts': receipts if new_generation is None else [],
        'search': ([core._latest_search, sorted(core._engine.last_result_ids), sorted(core._confirmed)]
                   if new_generation is None else [None, [], []]),
    })
    if len(manifest) > MAX_METADATA_BYTES or sum(map(len, images)) > MAX_IMAGE_BYTES:
        raise BudgetError('Durable session metadata or image budget exceeded')
    return manifest, b''.join(images)


def restore_session(session_id, manifest, images, *, embedder, encoder_id, local_files_only):
    _valid(isinstance(manifest, bytes) and len(manifest) <= MAX_METADATA_BYTES
           and isinstance(images, bytes) and len(images) <= MAX_IMAGE_BYTES)
    data = json.loads(manifest)
    _valid(type(data['format']) is int)
    if data['format'] != FORMAT_VERSION:
        raise UnsupportedCheckpointVersion('Unsupported durable checkpoint format')
    generation, revision, dimension = data['generation'], data['revision'], data['dimension']
    _valid(generation == session_id and valid_hex(generation, 32) and _integer(revision))
    _valid(dimension is None or (_integer(dimension, 1_000_000) and dimension > 0))
    configured = getattr(embedder, 'dimension', None)
    _valid(configured is None or dimension == configured)

    offset = 0

    def checkpoint(entry):
        nonlocal offset
        size, digest, now, counters, last_event = entry
        _valid(_integer(size, MAX_LIVE_BYTES) and size > 0 and offset + size <= len(images))
        image = images[offset:offset + size]
        offset += size
        _valid(hashlib.sha256(image).hexdigest() == digest)
        count, elapsed, peak, candidate = counters
        _valid(_integer(count) and _integer(peak) and _integer(candidate)
               and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0)
        _valid(_integer(last_event))
        return Checkpoint(image, (_time(now) if now is not None else None, None, *counters), last_event)

    live = checkpoint(data['live'])
    core = MnemoCore._load_image(live.image, embedder=embedder, encoder_id=encoder_id,
                                 local_files_only=local_files_only, strict=True)
    try:
        _limits(core)
        configured = getattr(core.embedder, 'dimension', None)
        _valid(configured is None or dimension == configured)
        validated = {data['live'][1]: live.last_event}
        _valid(_dimension(core.db, dimension) == dimension)
        _valid(core.db.execute('SELECT COALESCE(max(id),0) FROM events').fetchone()[0] == live.last_event)

        def validate_checkpoint(entry):
            item = checkpoint(entry)
            digest = entry[1]
            if digest not in validated:
                with core._image_connection(item.image) as db:
                    core._validate_image_db(db, strict=True)
                    _valid(_dimension(db, dimension) == dimension)
                    validated[digest] = db.execute('SELECT COALESCE(max(id),0) FROM events').fetchone()[0]
            _valid(validated[digest] == item.last_event)
            return item

        def read_frame(entry):
            operation, ids, before, after = entry
            _valid(operation in _OPERATIONS and isinstance(ids, list)
                   and all(valid_hex(identity, 64) for identity in ids) and ids == sorted(set(ids)))
            return Frame(operation, tuple(ids), validate_checkpoint(before), validate_checkpoint(after))

        undo, redo = data['undo'], data['redo']
        timeline = core._timeline
        _valid(isinstance(undo, list) and isinstance(redo, list)
               and len(undo) + len(redo) <= timeline.max_operations
               and len(undo) + len(redo) <= revision)
        undo = tuple(map(read_frame, undo))
        redo = tuple(map(read_frame, redo))
        _valid(offset == len(images))
        chain = (*undo, *reversed(redo))
        _valid(all(a.after.image == b.before.image for a, b in zip(chain, chain[1:])))
        _valid(not undo or undo[-1].after.image == live.image)
        _valid(not redo or redo[-1].before.image == live.image)

        previous = 0
        audit = []
        _valid(isinstance(data['audit'], list) and len(data['audit']) <= timeline.audit_limit)
        for item in data['audit']:
            entry = HistoryAction(**item)
            prefix, stamp = entry.state_version.split(':')
            _valid(prefix == generation and stamp.isascii() and stamp.isdecimal()
                   and previous < int(stamp) <= revision and stamp == str(int(stamp)))
            _valid(entry.operation in ('undo', 'redo', 'erase') and entry.transition in _OPERATIONS)
            _time(entry.timestamp)
            previous = int(stamp)
            audit.append(entry)
        _valid(data['last_change'] in _HISTORY_STATES)
        timeline = replace(timeline, revision=revision, undo=undo, redo=redo,
                           audit=tuple(audit), last_change=data['last_change'])
        _valid(timeline.size <= timeline.max_bytes)
        entries = data['receipts']
        _valid(isinstance(entries, list) and len(entries) <= RECEIPT_LIMIT)
        for operation, key, digest, identity, status in entries:
            _valid(operation in _RECEIPT_STATUSES and status in _RECEIPT_STATUSES[operation]
                   and valid_hex(key, 64) and valid_hex(digest, 64) and valid_hex(identity, 64))
            slot = operation, bytes.fromhex(key)
            _valid(slot not in core._receipts)
            core._receipts[slot] = bytes.fromhex(digest), OperationResult(identity, status)
        token, returned, confirmed = data['search']
        _valid(token is None or valid_hex(token, 32))
        for ids in (returned, confirmed):
            _valid(isinstance(ids, list) and len(ids) <= 5 and all(valid_hex(i, 64) for i in ids)
                   and len(ids) == len(set(ids)))
        _valid((token is not None or not returned) and set(confirmed) <= set(returned))
        # Results may have been evicted since the search. Confirmation still checks that the target is retained.
        core._latest_search = token
        core._engine.last_result_ids = set(returned)
        core._confirmed = frozenset(confirmed)
        core._generation = generation
        core._timeline = timeline
        core._durable_dimension = dimension
        core._durable_verified_images = frozenset(validated)
        for name, value in zip(_TRANSIENT_ENGINE_FIELDS, live.engine_state):
            setattr(core._engine, name, value)
        return core
    except BaseException:
        core.close()
        raise
