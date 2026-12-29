# Qwen3-TTS Custom Voice

Fine-tune [Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) into a custom voice on Cortex Training.
The result is a weights-only checkpoint that is a Qwen3-TTS custom-voice model: it speaks as `hifitts_9017` with no reference clip, and the [`qwen-tts`](https://github.com/QwenLM/Qwen3-TTS) package loads it as it is.

Fine-tune only a voice that zero-shot cloning misses. The base model already clones most voices from a 10-second clip as closely as fine-tuning does; on the accented speakers it missed, fine-tuning on about 20 minutes of their speech closed the gap (see [Results](#results)).

## Defaults

| | |
|---|---|
| Model | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` |
| Data | 4 hours of [Hi-Fi TTS](https://huggingface.co/datasets/MikhailT/hifi-tts) narrator 9017 (clips of 1 to 15 seconds), 16 held-out lines with their recordings, and 8 reference clips (about 60 seconds) for the voice |
| Training | 1 H200 GPU, 8 utterances per step, 3 epochs, AdamW at peak lr 2e-5 (5% linear warmup, cosine decay to 10%) with weight decay 0.01, clip 1.0 |
| Loss | the talker's cross-entropy on each frame's first code plus 0.3 × the code predictor's on the other 15 |

## Data

**The client prepares the audio.** `prepare_data.py` encodes each clip into Qwen3-TTS-Tokenizer-12Hz codes (16 codes per frame, 12.5 frames a second), tokenizes its transcript, and computes the mel features of the reference clips, from which the model takes the voice. `dataset=lj_speech` takes LJSpeech instead.
It needs the `qwen-tts` package, which pins its own `transformers`, so give it an environment of its own:

```bash
pip install qwen-tts chz
python -m recipes.qwen3_tts.prepare_data out_path=/path/to/narrator.pt
```

On a laptop CPU, encoding takes about a second per clip. Pass `device=cuda` to use a GPU.

## Run

Train, then save the voice:

```bash
python -m recipes.qwen3_tts.train data_path=/path/to/narrator.pt
```

At the end, the script logs the saved checkpoint's ID along with the two follow-up commands. The first downloads the checkpoint. The second runs in the `qwen-tts` environment, speaks the held-out transcripts, and checks them against the real recordings:

```bash
cortex-training download-checkpoint JOB_ID CHECKPOINT_ID --output-dir ./voice
python -m recipes.qwen3_tts.speak checkpoint=./voice data_path=/path/to/narrator.pt
# writes voice_samples/000.wav ... and samples.jsonl, and logs the word error rate and speaker similarity
```

For a smoke run of the whole path, prepare 3 minutes of clips and train for 2 steps:

```bash
python -m recipes.qwen3_tts.prepare_data out_path=/tmp/narrator_small.pt train_hours=0.05 n_heldout=2
python -m recipes.qwen3_tts.train data_path=/tmp/narrator_small.pt max_steps=2
```

See [Run an example](../README.md#run-an-example) for the connection arguments.

## How it trains

The job sets `training_config.model_provider` to `qwen3_tts`. The voice its checkpoints speak as is `training_config.qwen3_tts.speaker_name`, which `overrides.json` sets.

Every step sends one forward/backward batch with `processing.loss_fn` set to `qwen3_tts_sft`. The batch holds a `text_ids` and an `audio_codes` entry per utterance, plus one shared `ref_mel`. The service lays each row out as the model's two-track prompt, and freezes the speaker encoder.

The loss conditions as generation does. Qwen3-TTS's own `finetuning/sft_12hz.py` doesn't: it shifts the talker's labels twice and gives the code predictor the wrong hidden state, so it trains at chance level on the real checkpoint.

## Results

`speak.py` scores a voice as [Seed-TTS-eval](https://github.com/BytedanceSpeech/seed-tts-eval) does: the word error rate with Whisper-large-v3, and the speaker similarity of each line to its real recording with WavLM-large and ECAPA-TDNN (about 0.6 to 0.7 for the same speaker, under 0.2 for another). Its `similarity_ceiling` is the same score between consecutive real recordings: the speaker against themselves on other words. Zero-shot is the base model cloning from the reference in context, with its transcript. Each fine-tuning step takes about 1.1 seconds on one GPU.

**Narrator 9017** (4 hours; 64 held-out lines from a book it did not train on):

| Voice | Word error rate | Similarity |
|---|---|---|
| Zero-shot, the 60-second reference | 0.041 | 0.518 |
| Zero-shot, one 10.8-second clip | 0.032 | 0.495 |
| Untrained custom voice (the reference's speaker embedding) | 0.035 | 0.508 |
| Fine-tuned, peak lr 5e-6, 2 epochs | 0.035 | 0.489 |
| Fine-tuned, peak lr 1e-5, 3 epochs | 0.031 | 0.495 |
| Real recordings | 0.019 | 0.632 (ceiling) |

Every voice is within noise of the others (95% intervals about ±0.03): fine-tuning neither helps nor hurts this narrator, whom zero-shot already clones as closely as anything here does.

**Accented VCTK speakers.** Zero-shot from a 10-second reference, scored on 24 held-out lines of 12 [VCTK](https://datashare.ed.ac.uk/handle/10283/3443) speakers, matched each speaker's ceiling for English, Scottish, Irish, Northern Irish, Welsh, Australian and South African accents, and fell short for two: p280 (French, 0.103 below her ceiling) and p251 (Indian, 0.077 below his). Each was fine-tuned on their other clips, about 20 minutes, for 10 epochs at lr 1e-5:

| Voice | p280: WER | p280: similarity | p251: WER | p251: similarity |
|---|---|---|---|---|
| Zero-shot, 10-second reference | 0.009 | 0.648 | 0.019 | 0.554 |
| Untrained custom voice | 0.000 | 0.631 | 0.005 | 0.475 |
| Fine-tuned, 2 epochs | 0.022 | 0.732 | 0.070 | 0.645 |
| Fine-tuned, 6 epochs | 0.005 | 0.770 | 0.023 | 0.689 |
| Fine-tuned, 10 epochs | 0.006 | 0.761 | 0.030 | 0.695 |
| Real recordings | 0.027 | 0.751 (ceiling) | 0.057 | 0.631 (ceiling) |

At 6 epochs fine-tuning raises similarity over zero-shot by 0.122 ± 0.025 (p280) and 0.135 ± 0.050 (p251), with the word error rate within noise of zero-shot's. VCTK records each speaker in one session on one microphone, so the held-out lines share the training clips' recording conditions, unlike the narrator's other book: part of the gain, and the scores above the ceiling, may be the room and microphone. These VCTK runs used the same loss and job with VCTK clips prepared outside `prepare_data.py`, which reads Hi-Fi TTS and LJSpeech.
