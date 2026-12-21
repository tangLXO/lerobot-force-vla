"""Read an inherited supervisor pipe without treating Windows empty messages as EOF."""

from __future__ import annotations

import os

if os.name == "nt":
    import _winapi
    import msvcrt


def connected_after_empty_read():
    """Only a successful probe of a still-connected Windows pipe permits another read."""
    if os.name != "nt":
        return False
    try:
        _winapi.PeekNamedPipe(msvcrt.get_osfhandle(0), 0)
    except BrokenPipeError:
        return False
    return True


def supervisor_read(size):
    """Keep every real command. Any disconnection or unexpected I/O error terminates supervision."""
    while True:
        data = os.read(0, size)
        if data or not connected_after_empty_read():
            return data
