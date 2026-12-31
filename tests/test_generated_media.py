"""``generated_media``: a generate result's media items as bytes, whichever way the result carried them."""

from __future__ import annotations

import base64

import pytest
import torch

from cortex_training.generated_media import GeneratedMedia
from cortex_training.generated_media import generated_media

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "


def test_bytes_base64_and_uint8_tensor_data_all_come_back_as_bytes():
    result = {
        "media": [
            {"type": "audio", "format": "wav", "data": torch.frombuffer(bytearray(WAV), dtype=torch.uint8)},
            {"type": "audio", "format": "wav", "data": base64.b64encode(WAV).decode(), "encoding": "base64"},
            {"type": "image", "format": "png", "data": bytearray(b"\x89PNG")},
            # As poll_request returns a generate result's tensor.
            {"type": "audio", "format": "wav", "data": list(WAV)},
        ]
    }

    assert generated_media(result) == [
        GeneratedMedia("audio", "wav", WAV),
        GeneratedMedia("audio", "wav", WAV),
        GeneratedMedia("image", "png", b"\x89PNG"),
        GeneratedMedia("audio", "wav", WAV),
    ]


def test_a_result_without_media_has_no_files():
    assert generated_media({"text": "hi", "token_ids": [1]}) == []
    assert generated_media({"media": []}) == []


@pytest.mark.parametrize(
    "item, match",
    [
        ({"type": "audio", "format": "wav", "data": "UklGRg=="}, "must be marked encoding: base64"),
        ({"type": "audio", "format": "wav", "data": torch.zeros(4, dtype=torch.float32)}, "must be 1-D uint8"),
        ({"type": "audio", "format": "wav", "data": torch.zeros((2, 2), dtype=torch.uint8)}, "must be 1-D uint8"),
        ({"type": "audio", "format": "wav", "data": [1, 256]}, "must be byte values"),
        ({"type": "audio", "format": "wav", "data": [True]}, "must be byte values"),
        ({"type": "audio", "format": "wav", "data": None}, "must be bytes, byte values, base64 text or a uint8 tensor"),
        ({"format": "wav", "data": WAV}, "needs a type and a format"),
    ],
)
def test_a_malformed_media_item_is_refused(item, match):
    with pytest.raises(ValueError, match=match):
        generated_media({"media": [item]})
