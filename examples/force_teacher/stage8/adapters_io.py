"""Local framed arrays for a resident model worker in its original LeRobot source environment."""

import io
import struct

import numpy as np


def write_packet(stream, **arrays):
    """Write one non-pickle archive to the private worker pipe."""
    data = io.BytesIO()
    np.savez(data, **arrays)
    buffer = data.getbuffer()
    stream.write(struct.pack("<I", len(buffer)))
    stream.write(buffer)
    stream.flush()


def read_packet(stream):
    """Read exactly one archive, preserving the association of request and response."""
    header = stream.read(4)
    if not header:
        raise EOFError("Model worker pipe closed")
    if len(header) != 4:
        raise ValueError("Incomplete model packet header")
    size = struct.unpack("<I", header)[0]
    if not 0 < size <= 4_000_000:
        raise ValueError("Invalid model packet length")
    payload = stream.read(size)
    if len(payload) != size:
        raise EOFError("Truncated model packet")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
