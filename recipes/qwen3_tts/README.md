# Qwen3-TTS Custom Voice

Fine-tune [Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) into a custom voice on Cortex Training.
The result is a weights-only checkpoint that is a Qwen3-TTS custom-voice model: it speaks as `vctk_p280` with no reference clip, and the [`qwen-tts`](https://github.com/QwenLM/Qwen3-TTS) package loads it as it is.

Fine-tune only a voice that zero-shot cloning misses. The base model already clones most voices from a 10-second clip as closely as fine-tuning does. The default speaker, VCTK's p280 (French-accented English), is one it misses; fine-tuning on about 23 minutes of her speech closes the gap (see [Results](#results)). To check a voice of your own, speak its held-out lines zero-shot from a 10-second clip and compare their similarity with its real-against-real ceiling before training.

## Defaults

| | |
|---|---|
| Model | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` |
| Data | [VCTK](https://datashare.ed.ac.uk/handle/10283/3443) speaker p280 (CC BY 4.0), microphone 1: 383 clips (about 23 minutes) to train on, the last 24 held out with their recordings, and a 10-second reference for the voice |
| Training | 1 H200 GPU, 8 utterances per step, 6 epochs (282 steps, about 5 minutes), AdamW at peak lr 1e-5 (5% linear warmup, cosine decay to 10%) with weight decay 0.01, clip 1.0 |
| Loss | the talker's cross-entropy on each frame's first code plus 0.3 × the code predictor's on the other 15 |

## Data

**The client prepares the audio.** `prepare_data.py` encodes each clip into Qwen3-TTS-Tokenizer-12Hz codes (16 codes per frame, 12.5 frames a second), tokenizes its transcript, and computes the mel features of the reference clips, from which the model takes the voice. `speaker=` takes another VCTK speaker (`p225` to `p376`, `s5`); `dataset=hifi_tts` takes a Hi-Fi TTS narrator (`9017`, `92` or `6097`; 4 hours by `train_hours`), and `dataset=lj_speech` LJSpeech.
It needs the `qwen-tts` package, which pins its own `transformers`, so give it an environment of its own:

```bash
pip install qwen-tts chz
python -m recipes.qwen3_tts.prepare_data out_path=/path/to/p280.pt
```

On a laptop CPU, encoding takes about a second per clip. Pass `device=cuda` to use a GPU.

## Run

Train, then save the voice:

```bash
python -m recipes.qwen3_tts.train data_path=/path/to/p280.pt
```

At the end, the script logs the saved checkpoint's ID along with the two follow-up commands. The first downloads the checkpoint. The second runs in the `qwen-tts` environment, speaks the held-out transcripts, and checks them against the real recordings:

```bash
cortex-training download-checkpoint JOB_ID CHECKPOINT_ID --output-dir ./voice
python -m recipes.qwen3_tts.speak checkpoint=./voice data_path=/path/to/p280.pt
# writes voice_samples/000.wav ... and samples.jsonl, and logs the word error rate and speaker similarity
```

To speak through the service instead of downloading the voice, create a sampling job from the checkpoint on the
vLLM-Omni engine and pass its ID with `job_id=` (scoring still runs locally):

```json
{
  "job_type": "sampling",
  "model_name": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
  "inference_config": {"n_gpus": 1, "max_seq_len": 4096, "vllm_config": {"engine": "vllm_omni"}},
  "source_checkpoint_info": {"source_job_id": "JOB_ID", "checkpoint_id": "CHECKPOINT_ID"}
}
```

```bash
python -m recipes.qwen3_tts.speak job_id=SAMPLING_JOB_ID data_path=/path/to/p280.pt
```

Each line is a `generate` call with `output_modality: "audio"`, answered with a WAV file. On one H200, served lines
take 2.4 to 3.0 seconds each. They score within noise of the downloaded voice: p280's similarity was 0.769 served,
against 0.776 offline.

For a smoke run of the whole path, prepare 3 minutes of clips and train for 2 steps:

```bash
python -m recipes.qwen3_tts.prepare_data out_path=/tmp/p280_small.pt train_hours=0.05
python -m recipes.qwen3_tts.train data_path=/tmp/p280_small.pt max_steps=2
```

See [Run an example](../README.md#run-an-example) for the connection arguments.

## How it trains

The job sets `training_config.model_provider` to `qwen3_tts`. The voice its checkpoints speak as is `training_config.qwen3_tts.speaker_name`, which `overrides.json` sets.

Every step sends one forward/backward batch with `processing.loss_fn` set to `qwen3_tts_sft`. The batch holds a `text_ids` and an `audio_codes` entry per utterance, plus one shared `ref_mel`. The service lays each row out as the model's two-track prompt, and freezes the speaker encoder.

The loss conditions as generation does. Qwen3-TTS's own `finetuning/sft_12hz.py` doesn't: it shifts the talker's labels twice and gives the code predictor the wrong hidden state, so it trains at chance level on the real checkpoint.

## Results

`speak.py` scores a voice as [Seed-TTS-eval](https://github.com/BytedanceSpeech/seed-tts-eval) does: the word error rate with Whisper-large-v3, and the speaker similarity of each line to its real recording with WavLM-large and ECAPA-TDNN (about 0.6 to 0.7 for the same speaker, under 0.2 for another). Its `similarity_ceiling` is the same score between consecutive real recordings: the speaker against themselves on other words. Zero-shot is the base model cloning from the reference in context, with its transcript. Each fine-tuning step takes about 1.1 seconds on one GPU.

**Accented VCTK speakers.** Zero-shot from a 10-second reference, scored on 24 held-out lines of 12 [VCTK](https://datashare.ed.ac.uk/handle/10283/3443) speakers, matched each speaker's ceiling for English, Scottish, Irish, Northern Irish, Welsh, Australian and South African accents, and fell short for two: p280 (French, 0.103 below her ceiling) and p251 (Indian, 0.077 below his). Each was fine-tuned on their other clips (about 23 and 20 minutes) in a 10-epoch run at lr 1e-5, scored at its epoch 2, 6 and 10 checkpoints; the defaults are p280 for 6 epochs:

| Voice | p280: WER | p280: similarity | p251: WER | p251: similarity |
|---|---|---|---|---|
| Zero-shot, 10-second reference | 0.009 | 0.648 | 0.019 | 0.554 |
| Untrained custom voice | 0.000 | 0.631 | 0.005 | 0.475 |
| Fine-tuned, 2 epochs | 0.022 | 0.732 | 0.070 | 0.645 |
| Fine-tuned, 6 epochs | 0.005 | 0.770 | 0.023 | 0.689 |
| Fine-tuned, 10 epochs | 0.006 | 0.761 | 0.030 | 0.695 |
| The recipe's defaults (6 epochs, H200) | 0.005 | 0.776 | | |
| Real recordings | 0.027 | 0.751 (ceiling) | 0.057 | 0.631 (ceiling) |

At 6 epochs fine-tuning raises similarity over zero-shot by 0.122 ± 0.025 (p280) and 0.135 ± 0.050 (p251), with the word error rate within noise of zero-shot's. VCTK records each speaker in one session on one microphone, so the held-out lines share the training clips' recording conditions, unlike the narrator's other book: part of the gain, and the scores above the ceiling, may be the room and microphone. A run of the defaults end to end (`prepare_data.py`, then `train.py` with nothing changed) gave p280 a similarity of 0.776, 0.128 ± 0.020 over zero-shot, with a word error rate of 0.005 and the real speaker's pace.

**Hi-Fi TTS narrator 9017** (`dataset=hifi_tts`; 4 hours; 64 held-out lines from a book it did not train on):

| Voice | Word error rate | Similarity |
|---|---|---|
| Zero-shot, the 60-second reference | 0.041 | 0.518 |
| Zero-shot, one 10.8-second clip | 0.032 | 0.495 |
| Untrained custom voice (the reference's speaker embedding) | 0.035 | 0.508 |
| Fine-tuned, peak lr 5e-6, 2 epochs | 0.035 | 0.489 |
| Fine-tuned, peak lr 1e-5, 3 epochs | 0.031 | 0.495 |
| Real recordings | 0.019 | 0.632 (ceiling) |

Every voice is within noise of the others (95% intervals about ±0.03): fine-tuning neither helps nor hurts this narrator, whom zero-shot already clones as closely as anything here does.
