"""Experimental registry payload encoding. Standard recovery validates the rebuilt images."""

from contextlib import contextmanager
import json
from struct import Struct
from unittest.mock import patch

from mnemoai import sessions
from mnemoai.session_codec import (
    MAX_HISTORY_FRAMES, MAX_IMAGE_BYTES, MAX_LIVE_BYTES, MAX_METADATA_BYTES,
    encode_session, json_bytes, restore_session,
)


_BLOCK = 1024
_INDEX = Struct('<I')
_LAYOUT = 'history_block_delta_v1'


def block_delta(previous, image):
    """Return changed blocks and their offsets, or the full image when that is smaller."""
    patch_data = bytearray()
    for offset in range(0, len(image), _BLOCK):
        block = image[offset:offset + _BLOCK]
        if block != previous[offset:offset + len(block)]:
            patch_data.extend(_INDEX.pack(offset // _BLOCK))
            patch_data.extend(block)
            if len(patch_data) >= len(image):
                return image
    return bytes(patch_data)


def apply_delta(previous, payload, size):
    if len(payload) == size:
        return payload
    image = bytearray(previous[:size])
    image.extend(bytes(size - len(image)))
    cursor = 0
    last = -1
    while cursor < len(payload):
        if len(payload) - cursor < _INDEX.size:
            raise ValueError('Truncated history block index')
        index, = _INDEX.unpack_from(payload, cursor)
        offset = index * _BLOCK
        length = min(_BLOCK, size - offset)
        cursor += _INDEX.size
        if index <= last or length <= 0 or cursor + length > len(payload):
            raise ValueError('Invalid history block range')
        image[offset:offset + length] = payload[cursor:cursor + length]
        cursor += length
        last = index
    return bytes(image)


def _history_sizes(data):
    frames = data['undo'] + data['redo']
    if len(frames) > MAX_HISTORY_FRAMES:
        raise ValueError('Too many history frames')
    sizes = [data['live'][0]] + [entry[0] for frame in frames for entry in frame[2:4]]
    if any(type(size) is not int or not 0 < size <= MAX_LIVE_BYTES for size in sizes):
        raise ValueError('Invalid history image sizes')
    if sum(sizes) > MAX_IMAGE_BYTES:
        raise ValueError('Restored history exceeds its image limit')
    return sizes


def encode_delta_session(core, *, new_generation=None):
    manifest, images = encode_session(core, new_generation=new_generation)
    data = json.loads(manifest)
    live, *sizes = _history_sizes(data)
    if not sizes:
        return manifest, images
    previous = images[:live]
    chunks = [previous]
    offset = live
    for size in sizes:
        image = images[offset:offset + size]
        chunks.append(block_delta(previous, image))
        previous = image
        offset += size
    data[_LAYOUT] = [len(chunk) for chunk in chunks[1:]]
    updated = json_bytes(data)
    if len(updated) > MAX_METADATA_BYTES or sum(map(len, chunks)) + len(updated) >= len(manifest) + len(images):
        return manifest, images
    return updated, b''.join(chunks)


def restore_delta_session(session_id, manifest, images, **options):
    data = json.loads(manifest)
    if _LAYOUT not in data:
        return restore_session(session_id, manifest, images, **options)
    lengths = data.pop(_LAYOUT)
    live, *sizes = _history_sizes(data)
    if (not isinstance(lengths, list) or len(lengths) != len(sizes)
            or any(type(length) is not int or not 0 <= length <= size
                   for length, size in zip(lengths, sizes))
            or live + sum(lengths) != len(images)):
        raise ValueError('Invalid encoded history block lengths')
    previous = images[:live]
    chunks = [previous]
    offset = live
    for length, size in zip(lengths, sizes, strict=True):
        previous = apply_delta(previous, images[offset:offset + length], size)
        chunks.append(previous)
        offset += length
    return restore_session(session_id, json_bytes(data), b''.join(chunks), **options)


@contextmanager
def experimental_registry(enabled):
    """Use the codec only while running the isolated benchmark registry."""
    if enabled:
        with patch.object(sessions, 'encode_session', encode_delta_session), patch.object(
                sessions, 'restore_session', restore_delta_session):
            yield
    else:
        yield
