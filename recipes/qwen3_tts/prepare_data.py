# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prepare one speaker's recordings for the Qwen3-TTS recipe: transcripts as token ids, clips as
Qwen3-TTS-Tokenizer-12Hz codes, the mel features of a few reference clips, and held-out lines with their real
recordings, in one file for ``train.py``.

The speaker is a narrator of Hi-Fi TTS (CC BY 4.0, audiobook narration at 44.1 kHz), ``9017`` unless ``speaker=`` names
another of its clean narrators (``92``, ``6097``), or the single speaker of LJSpeech with ``dataset=lj_speech``.

Needs the ``qwen-tts`` package, which pins its own transformers, so run it in an environment of its own:

    pip install qwen-tts chz
    python -m recipes.qwen3_tts.prepare_data out_path=/path/to/narrator.pt
"""

from __future__ import annotations

import io
import logging
from collections.abc import Iterator
from pathlib import Path

import chz
import torch
from recipes.qwen3_tts.task import MEL_BINS
from recipes.qwen3_tts.task import SAMPLE_RATE
from recipes.qwen3_tts.task import SpeechData
from recipes.qwen3_tts.task import Utterance
from recipes.qwen3_tts.task import transcript_ids

logger = logging.getLogger(__name__)

HIFI_TTS = "MikhailT/hifi-tts"
LJ_SPEECH = "keithito/lj_speech"
LJ_SPEECH_REVISION = "refs/convert/parquet"
LJ_SPEECH_SHARDS = [f"main/train/{index:04d}.parquet" for index in range(8)]


@chz.chz
class Config:
    out_path: str
    model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    # "hifi_tts" (one narrator, speaker=) or "lj_speech".
    dataset: str = "hifi_tts"
    speaker: str = "9017"
    # Hours of audio to train on, after the reference clips and the held-out lines are set aside.
    train_hours: float = 4.0
    n_heldout: int = 16
    # The clips whose voice the model takes, kept out of training: their mel features are laid end to end.
    n_ref_clips: int = 8
    min_seconds: float = 1.0
    max_seconds: float = 15.0
    device: str = "cpu"
    encode_batch: int = 16


def _hifi_tts_shards(speaker: str) -> list[str]:
    """The ``train.clean`` shards of Hi-Fi TTS that hold ``speaker``, from each shard's footer statistics."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(s.rfilename for s in HfApi().dataset_info(HIFI_TTS).siblings if "/train.clean-" in s.rfilename)
    shards = []
    for name in files:
        with fs.open(f"datasets/{HIFI_TTS}/{name}", block_size=1 << 16) as handle:
            meta = pq.ParquetFile(handle).metadata
        column = meta.schema.names.index("speaker")
        stats = [meta.row_group(i).column(column).statistics for i in range(meta.num_row_groups)]
        if any(s is None or not s.has_min_max or s.min <= speaker <= s.max for s in stats):
            shards.append(name)
    if not shards:
        raise ValueError(f"Hi-Fi TTS has no clean narrator {speaker!r}; its clean narrators are 92, 6097 and 9017")
    return shards


def iter_clips(config: Config) -> Iterator[tuple[str, object]]:
    """The speaker's clips at 24 kHz with their normalized transcripts, in dataset order."""
    import librosa
    import pandas as pd
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    if config.dataset == "hifi_tts":
        shards = [(HIFI_TTS, name, None) for name in _hifi_tts_shards(config.speaker)]
        text_column = "text_normalized"
    elif config.dataset == "lj_speech":
        shards = [(LJ_SPEECH, name, LJ_SPEECH_REVISION) for name in LJ_SPEECH_SHARDS]
        text_column = "normalized_text"
    else:
        raise ValueError(f"dataset must be 'hifi_tts' or 'lj_speech', got {config.dataset!r}")
    for repo, name, revision in shards:
        frame = pd.read_parquet(hf_hub_download(repo, name, repo_type="dataset", revision=revision))
        if config.dataset == "hifi_tts":
            frame = frame[frame["speaker"] == config.speaker]
        for text, audio in zip(frame[text_column], frame["audio"]):
            wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if not config.min_seconds * sr <= len(wav) <= config.max_seconds * sr:
                continue
            yield text, librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)


def mel_features(wav) -> torch.Tensor:
    """The speaker encoder's input for a 24 kHz clip: ``[frames, 128]`` mel features, as Qwen3-TTS computes them."""
    from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

    mel = mel_spectrogram(
        torch.from_numpy(wav).unsqueeze(0),
        n_fft=1024,
        num_mels=MEL_BINS,
        sampling_rate=SAMPLE_RATE,
        hop_size=256,
        win_size=1024,
        fmin=0,
        fmax=12000,
    )
    return mel.transpose(1, 2)[0].float()


def prepare(config: Config) -> SpeechData:
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSTokenizer
    from transformers import AutoTokenizer

    model_dir = Path(snapshot_download(config.model))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    codec = Qwen3TTSTokenizer.from_pretrained(str(model_dir / "speech_tokenizer"), device_map=config.device)

    clips = iter_clips(config)
    reference = [next(clips) for _ in range(config.n_ref_clips)]
    heldout = [next(clips) for _ in range(config.n_heldout)]
    train_clips, seconds = [], 0.0
    for text, wav in clips:
        train_clips.append((text, wav))
        seconds += len(wav) / SAMPLE_RATE
        if seconds >= config.train_hours * 3600:
            break
    logger.info("collected %d training clips (%.2f hours)", len(train_clips), seconds / 3600)

    train = []
    with torch.inference_mode():
        for start in range(0, len(train_clips), config.encode_batch):
            chunk = train_clips[start : start + config.encode_batch]
            encoded = codec.encode([wav for _, wav in chunk], sr=SAMPLE_RATE)
            for (text, _), codes in zip(chunk, encoded.audio_codes):
                train.append(Utterance(text, transcript_ids(tokenizer, text), codes.cpu().long()))
            if len(train) % (config.encode_batch * 20) == 0 or len(train) == len(train_clips):
                logger.info("encoded %d/%d clips", len(train), len(train_clips))
    return SpeechData(
        train=train,
        heldout=[text for text, _ in heldout],
        ref_mel=torch.cat([mel_features(wav) for _, wav in reference]),
        ref_text=" ".join(text for text, _ in reference),
        heldout_audio=[torch.from_numpy(wav).half() for _, wav in heldout],
    )


def main(config: Config) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data = prepare(config)
    Path(config.out_path).parent.mkdir(parents=True, exist_ok=True)
    data.save(config.out_path)
    logger.info(
        "wrote %s: %d training clips (%.1f minutes), %d held-out lines, a %.0f-second reference",
        config.out_path,
        len(data.train),
        sum(u.seconds for u in data.train) / 60,
        len(data.heldout),
        data.ref_mel.shape[0] * 256 / SAMPLE_RATE,
    )


if __name__ == "__main__":
    chz.nested_entrypoint(main)
