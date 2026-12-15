"""glTF 2.0 buffer view layout with automatic 4-byte alignment.

All vertex attributes and indices are stored in a single binary buffer. Each
bufferView is a (byteOffset, byteLength) pair into that buffer. glTF requires
each view's offset to be aligned to the component size, so 4-byte alignment
covers every case we need (float32 and uint32).
"""

from __future__ import annotations

# bufferView `target` values per spec §3.6.2.4
TARGET_ARRAY_BUFFER = 34962           # vertex attributes
TARGET_ELEMENT_ARRAY_BUFFER = 34963   # index buffer


class BufferBuilder:
    """Accumulates buffer views while tracking offsets and alignment."""

    def __init__(self) -> None:
        self._data = bytearray()
        self._views: list[dict] = []

    def add(self, payload: bytes, *, target: int | None = None) -> int:
        """Append ``payload`` and register a bufferView. Returns its index."""
        pad = (4 - len(self._data) % 4) % 4
        if pad:
            self._data.extend(b"\x00" * pad)
        offset = len(self._data)
        self._data.extend(payload)
        view: dict = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(payload),
        }
        if target is not None:
            view["target"] = target
        self._views.append(view)
        return len(self._views) - 1

    @property
    def views(self) -> list[dict]:
        return self._views

    def finalize(self) -> bytearray:
        """Return the padded binary buffer.

        Returns the internal ``bytearray`` without copying. Call once, at the
        very end of building — further calls to :meth:`add` after ``finalize``
        would mutate the returned buffer in place.
        """
        pad = (4 - len(self._data) % 4) % 4
        if pad:
            self._data.extend(b"\x00" * pad)
        return self._data