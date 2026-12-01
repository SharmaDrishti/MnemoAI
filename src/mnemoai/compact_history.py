"""Opt-in saved checkpoints with exact, bounded history block deltas."""

import json
import struct

from .session_codec import (
    FORMAT_VERSION, MAX_HISTORY_FRAMES, MAX_IMAGE_BYTES, MAX_LIVE_BYTES, MAX_METADATA_BYTES,
    _integer, _valid, encode_session, json_bytes, restore_session,
)


COMPACT_HISTORY_VERSION = 2
_BLOCK_BYTES = 1024
_BLOCK_INDEX = struct.Struct('<I')


def _changed_blocks(previous, image):
    changes = bytearray()
    for offset in range(0, len(image), _BLOCK_BYTES):
        block = image[offset:offset + _BLOCK_BYTES]
        if block == previous[offset:offset + len(block)]:
            continue
        changes.extend(_BLOCK_INDEX.pack(offset // _BLOCK_BYTES))
        changes.extend(block)
        if len(changes) >= len(image):
            return image
    return bytes(changes)


def _restore_blocks(previous, encoded, size):
    if len(encoded) == size:
        return encoded
    image = bytearray(previous[:size])
    image.extend(bytes(size - len(image)))
    cursor = 0
    last_index = -1
    while cursor < len(encoded):
        _valid(len(encoded) - cursor >= _BLOCK_INDEX.size)
        index, = _BLOCK_INDEX.unpack_from(encoded, cursor)
        offset = index * _BLOCK_BYTES
        width = min(_BLOCK_BYTES, size - offset)
        cursor += _BLOCK_INDEX.size
        _valid(index > last_index and width > 0 and cursor + width <= len(encoded))
        image[offset:offset + width] = encoded[cursor:cursor + width]
        cursor += width
        last_index = index
    return bytes(image)


def _history_sizes(data):
    undo, redo = data['undo'], data['redo']
    _valid(isinstance(undo, list) and isinstance(redo, list) and len(undo) + len(redo) <= MAX_HISTORY_FRAMES)
    live = data['live'][0]
    sizes = [entry[0] for frame in undo + redo for entry in (frame[2], frame[3])]
    _valid(all(_integer(size, MAX_LIVE_BYTES) and size > 0 for size in (live, *sizes)))
    _valid(live + sum(sizes) <= MAX_IMAGE_BYTES)
    return live, sizes


def encode_compact_session(core, *, new_generation=None):
    manifest, images = encode_session(core, new_generation=new_generation)
    data = json.loads(manifest)
    data['format'] = COMPACT_HISTORY_VERSION
    full_manifest = json_bytes(data)
    live, sizes = _history_sizes(data)
    if not sizes:
        return full_manifest, images

    previous = images[:live]
    parts = [previous]
    offset = live
    for size in sizes:
        image = images[offset:offset + size]
        parts.append(_changed_blocks(previous, image))
        previous = image
        offset += size
    data['history_lengths'] = [len(part) for part in parts[1:]]
    delta_manifest = json_bytes(data)
    if len(delta_manifest) > MAX_METADATA_BYTES or len(delta_manifest) + sum(map(len, parts)) >= (
            len(full_manifest) + len(images)):
        return full_manifest, images
    return delta_manifest, b''.join(parts)


def restore_compact_session(session_id, data, images, **options):
    live, sizes = _history_sizes(data)
    if 'history_lengths' in data:
        lengths = data.pop('history_lengths')
        _valid(isinstance(lengths, list) and len(lengths) == len(sizes))
        _valid(all(_integer(length, size) for length, size in zip(lengths, sizes, strict=True)))
        _valid(live + sum(lengths) == len(images))

        previous = images[:live]
        parts = [previous]
        offset = live
        for length, size in zip(lengths, sizes, strict=True):
            previous = _restore_blocks(previous, images[offset:offset + length], size)
            parts.append(previous)
            offset += length
        images = b''.join(parts)

    # Standard recovery checks every rebuilt image, including its original checksum.
    data['format'] = FORMAT_VERSION
    return restore_session(session_id, json_bytes(data), images, **options)
