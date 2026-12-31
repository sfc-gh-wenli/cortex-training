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
"""Speak with a fine-tuned Qwen3-TTS voice, and measure how close it comes to the speaker.

Synthesizes the held-out lines ``prepare_data.py`` set aside (or ``text=``) with a downloaded custom-voice checkpoint and
writes one WAV per line. It then transcribes each with Whisper-large-v3 for the word error rate. Where the data file
holds the real recordings of the lines, it also reports the pace (generated over real duration) and the speaker
similarity to the recording, with the speaker-verification model Seed-TTS-eval uses (WavLM-large and ECAPA-TDNN), and
the same similarity between consecutive real recordings: the score of the speaker against themselves, the ceiling.
Needs the ``qwen-tts`` package, like ``prepare_data.py``:

    python -m recipes.qwen3_tts.speak checkpoint=./voice data_path=/path/to/p280.pt

With ``job_id=`` instead of ``checkpoint=``, the lines are spoken by a running sampling job that serves the voice (a
``vllm_omni`` sampler created from the training job's checkpoint), through ``generate`` with ``output_modality:
"audio"``, and scored the same way; the job's own speaker is used unless ``speaker=`` names one.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chz

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    # The custom-voice checkpoint: the directory `cortex-training download-checkpoint` wrote, or the model directory.
    checkpoint: str | None = None
    # Or a running sampling job that serves the voice (and its sampling sub-job, when it has several), with the
    # connection to reach it: a legacy JSON connection file (config=) or a connections.toml profile (connection=).
    job_id: str | None = None
    sub_job_id: str | None = None
    config: str | None = None
    connection: str | None = None
    # prepare_data.py's file, whose held-out lines are spoken; or one line with text=.
    data_path: str | None = None
    text: str | None = None
    max_texts: int = 16
    # The checkpoint's speaker when None; a fine-tuned checkpoint has one.
    speaker: str | None = None
    language: str = "English"
    out_dir: str = "voice_samples"
    seed: int = 0
    # The speech recognizer that checks the audio; None skips the check. A small model mishears unusual text (archaic
    # English, names) and reads it as the voice's error.
    asr_model: str | None = "openai/whisper-large-v3"
    # The speaker-verification model that compares the audio with the real recordings; None skips the comparison. Its
    # code runs from the Hub (trust_remote_code), so it is pinned to the revision that was read.
    similarity_model: str | None = "prj-beatrice/unispeech-wavlm-large-ecapa-tdnn-torch-native"
    similarity_revision: str | None = "13ad4fcc740cbd47992bcc2aaa59186d4072b7c9"
    device: str = "cpu"


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word-level edit distance over the reference's word count, ignoring case and punctuation. Normalize both texts
    first (Whisper's English normalizer writes "fifteen" and "15" alike) to score words rather than spellings."""
    ref, hyp = words(reference), words(hypothesis)
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        current = [i]
        for j, hyp_word in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref_word != hyp_word)))
        previous = current
    return previous[-1] / max(len(ref), 1)


def checkpoint_dir(path: str) -> Path:
    """The model directory in ``path``: ``path`` itself, or the one checkpoint directory ``download-checkpoint`` wrote
    in it (``global_step<N>/``)."""
    root = Path(path)
    if (root / "config.json").is_file():
        return root
    found = sorted(child for child in root.iterdir() if (child / "config.json").is_file()) if root.is_dir() else []
    if len(found) != 1:
        raise ValueError(f"{path} holds {len(found)} checkpoint directories {[p.name for p in found]}; pass one of them")
    return found[0]


def held_out_lines(config: Config) -> list[tuple[str, Any]]:
    """The lines to speak, each with its real 24 kHz recording when the data file holds one."""
    if config.text:
        return [(config.text, None)]
    if not config.data_path:
        raise ValueError("pass data_path= (prepare_data.py's file) or text=")
    from recipes.qwen3_tts.task import SpeechData

    data = SpeechData.load(config.data_path)
    recordings = data.heldout_audio or [None] * len(data.heldout)
    return list(zip(data.heldout, recordings))[: config.max_texts]


def read_pcm_wav(data: bytes) -> tuple[Any, int]:
    """A 16-bit PCM WAV file as ``(mono float32 samples in [-1, 1), sample rate)``."""
    import io
    import wave

    import numpy as np

    with wave.open(io.BytesIO(data)) as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"expected 16-bit PCM WAV, got {8 * wav.getsampwidth()}-bit samples")
        frames = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").reshape(-1, wav.getnchannels())
        return frames.mean(axis=1).astype(np.float32) / 32768.0, wav.getframerate()


def speak_through_job(config: Config, lines: Sequence[tuple[str, Any]]) -> list[dict[str, Any]]:
    """Each line spoken by the sampling job ``config.job_id``, written as a WAV, with its audio for scoring."""
    from cortex_training.generated_media import generated_media
    from recipes.utils import make_client

    client = make_client(config.config, config.connection)
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for index, (text, recording) in enumerate(lines):
        params: dict[str, Any] = {"output_modality": "audio", "language": config.language, "seed": config.seed + index}
        if config.speaker:
            params["voice"] = config.speaker
        request_id = client.generate(config.job_id, [text], params, sub_job_id=config.sub_job_id)
        (item,) = client.poll_request(config.job_id, request_id)["results"]
        files = [media for media in generated_media(item) if media.type == "audio"]
        if len(files) != 1 or files[0].format != "wav":
            raise RuntimeError(f"line {index}: the job returned {[(m.type, m.format) for m in files]}, not one WAV")
        path = out_dir / f"{index:03d}.wav"
        path.write_bytes(files[0].data)
        audio, sr = read_pcm_wav(files[0].data)
        result = {"text": text, "wav": str(path), "seconds": len(audio) / sr, "audio": (audio, sr)}
        if item.get("settings"):
            result["settings"] = item["settings"]
        if recording is not None:
            result["recording"] = recording.float().numpy()
        results.append(result)
        logger.info("%s: %.1fs  %s", path.name, result["seconds"], text)
    return results


def speak(config: Config, lines: Sequence[tuple[str, Any]]) -> list[dict[str, Any]]:
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    torch.manual_seed(config.seed)
    tts = Qwen3TTSModel.from_pretrained(str(checkpoint_dir(config.checkpoint)), dtype=torch.float32, device_map=config.device)
    speakers = list(tts.model.supported_speakers or ())
    speaker = config.speaker or (speakers[0] if len(speakers) == 1 else None)
    if speaker is None:
        raise ValueError(f"the checkpoint has speakers {speakers}; pass speaker=")
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for index, (text, recording) in enumerate(lines):
        wavs, sr = tts.generate_custom_voice(text=text, speaker=speaker, language=config.language)
        path = out_dir / f"{index:03d}.wav"
        sf.write(path, wavs[0], sr)
        result = {"text": text, "wav": str(path), "seconds": len(wavs[0]) / sr, "audio": (wavs[0], sr)}
        if recording is not None:
            result["recording"] = recording.float().numpy()
        results.append(result)
        logger.info("%s: %.1fs  %s", path.name, result["seconds"], text)
    return results


def check_intelligibility(config: Config, results: list[dict[str, Any]]) -> float:
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model=config.asr_model, device=config.device)
    normalize = getattr(asr.tokenizer, "normalize", lambda text: text)
    english = {"language": "english", "task": "transcribe"} if not config.asr_model.endswith(".en") else {}
    for result in results:
        audio, sr = result["audio"]
        result["heard"] = asr({"raw": audio, "sampling_rate": sr}, generate_kwargs=english)["text"].strip()
        result["wer"] = word_error_rate(normalize(result["text"]), normalize(result["heard"]))
    return sum(result["wer"] for result in results) / len(results)


def compare_with_recordings(config: Config, results: list[dict[str, Any]]) -> dict[str, float]:
    """Each line's pace (generated over real duration) and speaker similarity to its real recording, averaged, and the
    ceiling: each real recording's similarity to the next one's (the speaker against themselves on other words)."""
    import torch
    from recipes.qwen3_tts.task import SAMPLE_RATE
    from transformers import AutoModel

    verifier = AutoModel.from_pretrained(
        config.similarity_model, revision=config.similarity_revision, trust_remote_code=True
    ).eval()

    @torch.inference_mode()
    def embed(wav, sr: int) -> torch.Tensor:
        embedding = verifier(torch.as_tensor(wav, dtype=torch.float32), sampling_rate=sr).embeddings[0]
        return torch.nn.functional.normalize(embedding, dim=-1)

    real = []
    for result in results:
        audio, sr = result["audio"]
        recording = result.pop("recording")
        real.append(embed(recording, SAMPLE_RATE))
        result["pace"] = result["seconds"] / (len(recording) / SAMPLE_RATE)
        result["similarity"] = float(embed(audio, sr) @ real[-1])
    summary = {
        "similarity": sum(r["similarity"] for r in results) / len(results),
        "pace": sum(r["pace"] for r in results) / len(results),
    }
    if len(real) > 1:
        summary["similarity_ceiling"] = sum(float(real[i] @ real[(i + 1) % len(real)]) for i in range(len(real))) / len(real)
    return summary


def main(config: Config) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if (config.checkpoint is None) == (config.job_id is None):
        raise ValueError("pass checkpoint= (a downloaded voice) or job_id= (a sampling job serving it), not both")
    lines = held_out_lines(config)
    results = speak_through_job(config, lines) if config.job_id else speak(config, lines)
    summary: dict[str, Any] = {"samples": len(results)}
    if config.asr_model:
        summary["wer"] = check_intelligibility(config, results)
        logger.info("word error rate over %d samples (%s): %.3f", len(results), config.asr_model, summary["wer"])
    if config.similarity_model and all("recording" in result for result in results):
        summary.update(compare_with_recordings(config, results))
        logger.info(
            "against the real recordings: speaker similarity %.3f (real against real: %.3f), generated/real duration %.2f",
            summary["similarity"],
            summary.get("similarity_ceiling", float("nan")),
            summary["pace"],
        )
    for result in results:
        result.pop("recording", None)
    with open(Path(config.out_dir) / "samples.jsonl", "w") as f:
        for result in results:
            f.write(json.dumps({key: value for key, value in result.items() if key != "audio"}) + "\n")
    with open(Path(config.out_dir) / "summary.json", "w") as f:
        json.dump(summary, f)
    return summary


if __name__ == "__main__":
    chz.nested_entrypoint(main)
