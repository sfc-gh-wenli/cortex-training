"""The Qwen3-TTS custom-voice recipe: its data, its job and its training loop, offline."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cortex_training import wire

from recipes.qwen3_tts import speak
from recipes.qwen3_tts import task
from recipes.qwen3_tts import train
from recipes.utils import _forward_backward_payload


def _utterance(frames: int, text: str = "hello there") -> task.Utterance:
    return task.Utterance(text, [151644, 77091, 198, 1, 2, 3], torch.randint(0, 2048, (frames, task.NUM_CODE_GROUPS)))


def _data(n: int = 20) -> task.SpeechData:
    return task.SpeechData(
        train=[_utterance(4 + i % 3, f"line {i}") for i in range(n)],
        heldout=["a held-out line"],
        ref_mel=torch.randn(30, task.MEL_BINS),
        ref_text="the reference",
        heldout_audio=[torch.randn(24000).half()],
    )


# ─── Data ───────────────────────────────────────────────────────────────────


def test_a_batch_carries_each_utterance_and_the_shared_reference():
    data = _data(3)

    kwargs = task.speech_batch(data.train, data.ref_mel)
    frame = wire.loads(_forward_backward_payload(kwargs, processing={"loss_fn": task.LOSS_FN}))
    frame = frame[0] if isinstance(frame, tuple) else frame

    assert frame["processing"] == {"loss_fn": "qwen3_tts_sft"}
    sent = frame["kwargs"]
    assert [ids.tolist() for ids in sent["text_ids"]] == [u.text_ids for u in data.train]
    assert all(torch.equal(codes, u.audio_codes) for codes, u in zip(sent["audio_codes"], data.train))
    assert sent["ref_mel"].dtype == torch.float16 and torch.allclose(sent["ref_mel"].float(), data.ref_mel, atol=1e-2)


def test_prepared_data_round_trips(tmp_path):
    data = _data(5)
    data.save(tmp_path / "data.pt")

    loaded = task.SpeechData.load(tmp_path / "data.pt")

    assert [(u.text, u.text_ids) for u in loaded.train] == [(u.text, u.text_ids) for u in data.train]
    assert all(torch.equal(a.audio_codes, b.audio_codes) for a, b in zip(loaded.train, data.train))
    assert (loaded.heldout, loaded.ref_text) == (data.heldout, data.ref_text)
    assert torch.equal(loaded.ref_mel, data.ref_mel)
    assert torch.equal(loaded.heldout_audio[0], data.heldout_audio[0])
    assert loaded.train[0].seconds == pytest.approx(4 / 12.5)


def test_data_written_before_held_out_recordings_still_loads(tmp_path):
    data = _data(2)
    torch.save(
        {"train": [], "heldout": data.heldout, "ref_mel": data.ref_mel, "ref_text": data.ref_text}, tmp_path / "old.pt"
    )

    assert task.SpeechData.load(tmp_path / "old.pt").heldout_audio == []


def test_codes_reference_and_recordings_must_fit():
    with pytest.raises(ValueError, match=r"audio_codes must be \[frames, 16\]"):
        task.Utterance("x", [1, 2, 3, 4], torch.zeros(5, 8, dtype=torch.long))
    with pytest.raises(ValueError, match=r"ref_mel must be \[frames, 128\]"):
        task.SpeechData(train=[], heldout=[], ref_mel=torch.zeros(10, 80), ref_text="")
    with pytest.raises(ValueError, match="2 held-out recordings for 1 held-out lines"):
        task.SpeechData(
            train=[], heldout=["a"], ref_mel=torch.zeros(10, 128), ref_text="", heldout_audio=[torch.zeros(3)] * 2
        )


def test_the_learning_rate_warms_up_then_decays_to_its_floor():
    rates = [task.learning_rate(step, peak=1e-5, total_steps=100, warmup_ratio=0.05, min_ratio=0.1) for step in range(100)]

    assert rates[0] == pytest.approx(2e-6) and rates[4] == pytest.approx(1e-5)
    assert all(a >= b for a, b in zip(rates[4:], rates[5:]))
    assert rates[-1] == pytest.approx(1e-6, rel=0.01)


def test_a_transcript_is_tokenized_as_qwen3_tts_reads_it():
    seen = []

    def tokenizer(text):
        seen.append(text)
        return {"input_ids": list(range(12))}

    assert task.transcript_ids(tokenizer, "Hi.") == list(range(7))
    assert seen == ["<|im_start|>assistant\nHi.<|im_end|>\n<|im_start|>assistant\n"]


def test_each_pass_trains_on_every_row_at_most_once():
    batches = task.epoch_batches(10, 4, seed=0)
    first_pass = [next(batches), next(batches)]

    assert all(len(batch) == 4 for batch in first_pass)
    assert len(set(first_pass[0]) | set(first_pass[1])) == 8
    with pytest.raises(ValueError, match="fewer than train_batch_size=4"):
        next(task.epoch_batches(3, 4, seed=0))


# ─── The job ────────────────────────────────────────────────────────────────


def test_the_job_fine_tunes_qwen3_tts_as_the_vctk_p280_voice():
    body = train.job_body(train.Config(data_path="unused"))

    (sub,) = body["sub_job_configs"]
    training = sub["training_config"]
    assert sub["model_name"] == "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    assert training["model_provider"] == "qwen3_tts"
    assert training["qwen3_tts"] == {"speaker_name": "vctk_p280"}
    assert (training["n_gpus"], training["train_batch_size"], training["optimizer"]["lr"]) == (1, 8, 1e-05)


def test_the_cli_command_names_the_connection_the_run_used():
    assert train.cli_connection_flags(train.Config(data_path="d", config="conn.json")) == "--config conn.json "
    assert train.cli_connection_flags(train.Config(data_path="d", connection="dev")) == "--connection dev "
    assert train.cli_connection_flags(train.Config(data_path="d")) == ""


def test_training_sends_speech_batches_and_saves_the_voice(monkeypatch, tmp_path):
    _data(20).save(tmp_path / "data.pt")
    sent, logged, saves = [], [], []

    @contextmanager
    def running_job(client, body, job_id=None):
        yield "job-1"

    def forward_backward(client, job_id, kwargs, processing=None, **_):
        sent.append((kwargs, processing))
        metrics = {"qwen3_tts_talker_loss": 0.7, "qwen3_tts_sub_talker_loss": 5.0}
        return {"avg_loss": 0.7 + 0.3 * 5.0, "metrics": metrics}

    def save_checkpoint(client, job_id, checkpoint_type=None):
        saves.append(checkpoint_type)
        return {"checkpoint_id": f"cp_{len(saves)}"}

    monkeypatch.setattr(train, "make_client", lambda *args: object())
    monkeypatch.setattr(train, "running_job", running_job)
    monkeypatch.setattr(train, "forward_backward", forward_backward)
    rates = []

    def optimizer_step(client, job_id, learning_rate=None):
        rates.append(learning_rate)
        return {"metrics": {"grad_norm": 1.0}}

    monkeypatch.setattr(train, "optimizer_step", optimizer_step)
    monkeypatch.setattr(train, "save_checkpoint", save_checkpoint)
    monkeypatch.setattr(
        train,
        "setup_logging",
        lambda *args, **kwargs: SimpleNamespace(log_metrics=lambda metrics, step: logged.append(metrics), close=lambda: None),
    )

    result = train.train(train.Config(data_path=str(tmp_path / "data.pt"), train_batch_size=4, max_steps=3, save_every=2))

    assert len(sent) == 3
    assert all(processing == {"loss_fn": "qwen3_tts_sft"} for _, processing in sent)
    assert all(len(kwargs["text_ids"]) == len(kwargs["audio_codes"]) == 4 for kwargs, _ in sent)
    assert [m["talker_loss"] for m in logged] == [0.7] * 3 and logged[0]["code_predictor_loss"] == 5.0
    assert logged[0]["optim/grad_norm"] == 1.0
    assert rates == [m["lr"] for m in logged] and rates[0] == max(rates)
    assert saves == ["weights-only", "weights-only"]
    assert result == {"job_id": "job-1", "checkpoint": {"checkpoint_id": "cp_2"}, "speaker": "vctk_p280"}


# ─── Speaking ───────────────────────────────────────────────────────────────


def test_speak_finds_the_checkpoint_in_what_download_checkpoint_wrote(tmp_path):
    step = tmp_path / "global_step374"
    step.mkdir()
    (step / "config.json").write_text("{}")

    assert speak.checkpoint_dir(str(tmp_path)) == step
    assert speak.checkpoint_dir(str(step)) == step
    (tmp_path / "global_step100").mkdir()
    (tmp_path / "global_step100" / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="holds 2 checkpoint directories"):
        speak.checkpoint_dir(str(tmp_path))


def test_the_word_error_rate_counts_word_edits_over_the_reference():
    assert speak.word_error_rate("The quick brown fox.", "the quick brown fox") == 0
    assert speak.word_error_rate("the quick brown fox", "the quick brown box") == 0.25
    assert speak.word_error_rate("the quick brown fox", "quick brown fox jumps") == 0.5
    assert speak.word_error_rate("", "anything") == 1.0


def _wav_bytes(samples: np.ndarray, rate: int = 24000) -> bytes:
    """A mono 16-bit PCM WAV file, as vLLM-Omni's speech serving writes them."""
    import io
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def test_a_pcm_wav_reads_back_as_float_samples():
    samples, rate = speak.read_pcm_wav(_wav_bytes(np.array([0.0, 0.5, -0.5]), rate=16000))
    assert rate == 16000 and samples.dtype == np.float32
    assert samples.tolist() == pytest.approx([0.0, 0.5, -0.5], abs=1e-4)


def test_speak_through_a_sampling_job_asks_each_line_as_audio_and_keeps_the_wav(monkeypatch, tmp_path):
    wav = _wav_bytes(np.zeros(2400, dtype=np.float32))
    requests = []

    class Client:
        def generate(self, job_id, prompts, sampling_params, sub_job_id=None):
            requests.append((job_id, prompts, sampling_params, sub_job_id))
            return f"req-{len(requests)}"

        def poll_request(self, job_id, request_id):
            # poll_request returns a generate result's tensors as lists, the WAV's bytes as byte values.
            media = {"type": "audio", "format": "wav", "data": list(wav)}
            return {"results": [{"media": [media], "settings": {"voice": "vctk_p280", "sample_rate": 24000}}]}

    monkeypatch.setattr("recipes.utils.make_client", lambda config, connection: Client())
    config = speak.Config(job_id="job-1", sub_job_id="sub-0", speaker="vctk_p280", out_dir=str(tmp_path), seed=5)
    lines = [("Please call Stella.", torch.zeros(2400)), ("Ask her to bring these things.", None)]

    results = speak.speak_through_job(config, lines)

    assert [r[2] for r in requests] == [
        {"output_modality": "audio", "language": "English", "seed": 5, "voice": "vctk_p280"},
        {"output_modality": "audio", "language": "English", "seed": 6, "voice": "vctk_p280"},
    ]
    assert {(r[0], r[3]) for r in requests} == {("job-1", "sub-0")}
    assert (tmp_path / "000.wav").read_bytes() == wav
    assert results[0]["seconds"] == pytest.approx(0.1) and results[0]["audio"][1] == 24000
    assert "recording" in results[0] and "recording" not in results[1]


def test_speak_through_a_sampling_job_refuses_a_result_without_one_wav(monkeypatch, tmp_path):
    class Client:
        def generate(self, *args, **kwargs):
            return "req"

        def poll_request(self, job_id, request_id):
            return {"results": [{"text": "", "media": []}]}

    monkeypatch.setattr("recipes.utils.make_client", lambda config, connection: Client())
    with pytest.raises(RuntimeError, match=r"line 0: the job returned \[\], not one WAV"):
        speak.speak_through_job(speak.Config(job_id="job-1", out_dir=str(tmp_path)), [("hi", None)])


def test_speak_takes_a_checkpoint_or_a_job_but_not_both():
    with pytest.raises(ValueError, match="pass checkpoint= .* or job_id="):
        speak.main(speak.Config(text="hi"))
    with pytest.raises(ValueError, match="not both"):
        speak.main(speak.Config(text="hi", checkpoint="voice", job_id="job-1"))


def test_a_vctk_speaker_splits_into_reference_heldout_and_training_clips():
    from recipes.qwen3_tts import prepare_data

    # 60 clips of 4 seconds each, named by their position in sentence order.
    clips = [(f"line {i}", np.zeros(4 * task.SAMPLE_RATE, dtype=np.float32)) for i in range(60)]
    config = prepare_data.Config(out_path="unused", n_heldout=24, ref_seconds=10.0)

    reference, heldout, train_clips = prepare_data.split_clips(config, clips)

    names = lambda part: [text for text, _ in part]  # noqa: E731
    assert names(heldout) == [f"line {i}" for i in range(36, 60)]
    # Consecutive clips from the 30th until they reach 10 seconds: three of 4 seconds.
    assert names(reference) == ["line 30", "line 31", "line 32"]
    assert names(train_clips) == [f"line {i}" for i in list(range(30)) + [33, 34, 35]]

    with pytest.raises(ValueError, match="too few to split"):
        prepare_data.split_clips(config, clips[:54])


def test_similarity_is_scored_against_each_lines_recording_and_real_against_real(monkeypatch):
    # The stub verifier embeds a clip as its first two samples, so each similarity is a known cosine.
    class Verifier:
        def eval(self):
            return self

        def __call__(self, wav, sampling_rate):
            return SimpleNamespace(embeddings=wav[None, :2])

    loaded = {}

    def from_pretrained(name, revision=None, trust_remote_code=False):
        loaded.update(name=name, revision=revision, trust_remote_code=trust_remote_code)
        return Verifier()

    monkeypatch.setattr("transformers.AutoModel.from_pretrained", from_pretrained)
    rate = task.SAMPLE_RATE
    results = [
        {"seconds": 1.0, "audio": ([1.0, 0.0], rate), "recording": torch.tensor([1.0, 0.0] + [0.0] * (rate - 2))},
        {"seconds": 1.0, "audio": ([0.0, 1.0], rate), "recording": torch.tensor([1.0, 1.0] + [0.0] * (2 * rate - 2))},
    ]

    summary = speak.compare_with_recordings(speak.Config(checkpoint="voice"), results)

    assert loaded == {
        "name": "prj-beatrice/unispeech-wavlm-large-ecapa-tdnn-torch-native",
        "revision": "13ad4fcc740cbd47992bcc2aaa59186d4072b7c9",
        "trust_remote_code": True,
    }
    assert [round(r["similarity"], 4) for r in results] == [1.0, 0.7071]
    assert [r["pace"] for r in results] == [1.0, 0.5]
    assert summary["similarity_ceiling"] == pytest.approx(0.7071, abs=1e-4)
