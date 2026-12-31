"""The files a media-generating sampler returns in a ``generate`` result.

A sampling job that generates media (speech from a text-to-speech model, images or video) returns each file as an item
of the result's ``media`` list: its ``type`` (``"audio"``, ``"image"``, ``"video"``), its ``format`` (``"wav"``,
``"png"``, ``"mp4"``) and its bytes in ``data``. The service sends them as a 1-D ``uint8`` tensor in a binary result,
which ``poll_request`` returns as a list of byte values like any tensor of a ``generate`` result, and as base64 text in
a JSON one (the item then has ``"encoding": "base64"``); :func:`generated_media` returns them as bytes in every case.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["GeneratedMedia", "generated_media"]


@dataclass(frozen=True)
class GeneratedMedia:
    """One file a sampler generated.

    Attributes:
        type: The kind of media: ``"audio"``, ``"image"`` or ``"video"``.
        format: The file format: ``"wav"``, ``"png"`` or ``"mp4"``.
        data: The file's bytes, ready to write to a file with that extension.
    """

    type: str
    format: str
    data: bytes


def _item_bytes(item: Mapping[str, Any]) -> bytes:
    data = item.get("data")
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    if isinstance(data, str):
        if item.get("encoding") != "base64":
            raise ValueError("a media item with text data must be marked encoding: base64")
        return base64.b64decode(data)
    if isinstance(data, (list, tuple)):
        if not all(isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 255 for value in data):
            raise ValueError("a media item's list data must be byte values (integers from 0 to 255)")
        return bytes(data)
    if hasattr(data, "numpy") and hasattr(data, "dtype"):
        if str(data.dtype) != "torch.uint8" or data.dim() != 1:
            raise ValueError(f"a media item's tensor data must be 1-D uint8, got {data.dtype} of {data.dim()} dims")
        return data.contiguous().numpy().tobytes()
    raise ValueError(
        f"a media item's data must be bytes, byte values, base64 text or a uint8 tensor, got {type(data).__name__}"
    )


def generated_media(result: Mapping[str, Any]) -> list[GeneratedMedia]:
    """The files in a ``generate`` result's ``media``, as bytes.

    Args:
        result: One prompt's result: an item of the ``results`` list that
            ``poll_request`` returns for a ``generate`` request.

    Returns:
        One `GeneratedMedia` per item of the result's ``media``, in order; an
        empty list when the result has none.

    Raises:
        ValueError: An item has no ``type`` or ``format``, or its ``data`` is
            not bytes, a list of byte values, base64 text marked
            ``encoding: base64``, or a 1-D ``uint8`` tensor.
    """
    files = []
    for item in result.get("media") or ():
        kind, fmt = item.get("type"), item.get("format")
        if not isinstance(kind, str) or not isinstance(fmt, str):
            raise ValueError(f"a media item needs a type and a format, got {kind!r} and {fmt!r}")
        files.append(GeneratedMedia(type=kind, format=fmt, data=_item_bytes(item)))
    return files
