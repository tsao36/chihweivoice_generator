---
language:
- zh
- en
tags:
- text-to-speech
- speech-synthesis
- code-switching
library_name: bluemagpie
pipeline_tag: text-to-speech
license: other
---

# BlueMagpie-TTS

BlueMagpie-TTS checkpoint for research and evaluation.

This repository contains the inference artifact only: model weights, AudioVAE
weights, tokenizer files, config, and usage documentation. It does not include
optimizer state, scheduler state, training logs, speaker tables, local configs,
or training-data metadata.

## Intended Use

- Mandarin and mixed Mandarin/English text-to-speech evaluation.
- Experiments with two mutually exclusive generation modes:
  centroid-only and speaker-reference-audio-only.
- Do not redistribute the checkpoint or generated speech unless rights and
  consent are cleared for the intended use.

## Install

```bash
git clone https://github.com/voidful/BlueMagpie-TTS
cd BlueMagpie-TTS
pip install -e ".[train]"
pip install soundfile huggingface_hub
```

## Quick Start

```python
from huggingface_hub import snapshot_download
import soundfile as sf

from bluemagpie import BlueMagpieModel

model_dir = snapshot_download("OpenFormosa/BlueMagpie-TTS", token=True)
model = BlueMagpieModel.from_local(model_dir, training=False, device="cuda")

audio = model.generate(
    target_text="這是 AI TTS code switching 測試。",
    reference_wav_path="reference_speaker.wav",
    cfg_value=2.0,
    inference_timesteps=10,
    retry_badcase=True,
)

sf.write("sample.wav", audio.detach().cpu().numpy(), model.sample_rate)
```

## Conditioning Modes

```python
# centroid-only
audio = model.generate(
    target_text="今天的會議改到下午三點。",
    speaker_centroid=centroid_tensor,
    cfg_value=2.0,
    inference_timesteps=10,
)

# speaker-reference-audio-only: no reference transcript required
audio = model.generate(
    target_text="今天的會議改到下午三點。",
    reference_wav_path="reference_speaker.wav",
    cfg_value=2.0,
    inference_timesteps=10,
)

```

Only use reference audio or speaker centroids from speakers you have permission
to synthesize. Reference clips should be at least 3 seconds. The
speaker-reference-audio-only mode uses the raw reference-audio token path and
does not require a reference transcript.

## Centroid Demo

This repository keeps two small centroid demo artifacts under `checkpoints/` so
users can test the `centroid-only` path without building a centroid table first:

- `checkpoints/hung_yi_lee_speaker_centroids.pt`
- `checkpoints/speaker_centroids.pt`

These files are demo speaker-conditioning artifacts only. They are not training
data, optimizer state, scheduler state, logs, generated samples, or a complete
speaker registry.

```python
import torch

table = torch.load("checkpoints/speaker_centroids.pt", map_location="cpu")
speaker_ids = table["speaker_ids"]
centroids = table["centroids"]

audio = model.generate(
    target_text="這是 centroid-only 的測試。",
    speaker_centroid=centroids[0],
    cfg_value=2.0,
    inference_timesteps=10,
)
```

## Long Text

For long-form synthesis, split text into sentence-sized chunks and concatenate
the generated waveforms. For stronger continuity, keep the same centroid or
reference audio across chunks.

## Evaluation

Numbers below are from an internal held-out evaluation set. The eval set and
training data are intentionally not described in this model card.

| System | Setting | CER | WER |
| --- | --- | ---: | ---: |
| BlueMagpie-TTS | centroid-only | 7.44% | 8.57% |
| BlueMagpie-TTS | speaker-reference-audio-only | 8.99% | 11.77% |
| Reference baseline | same internal eval | 11.45% | 14.83% |

Long-form diagnostics on the selected checkpoint:

| Metric | Value |
| --- | ---: |
| centroid-only CER / WER | 7.51% / 7.51% |
| speaker-reference-audio-only CER / WER | 8.92% / 8.92% |
| Median chars/sec | 4.017 |
| speaker-reference chunk speaker-sim drop | 0.109 |

## Limitations

- Metrics are not a public benchmark and should be used only for internal model
  selection.
- Speaker similarity depends on the quality and rights-cleared status of the
  supplied reference audio or centroid.
- Very long passages should be chunked to avoid stop-token and prosody drift.
- Generated speech may be incorrect; do not use it as a real-world notification
  without human review.

## Files

- `pytorch_model.bin`: BlueMagpie model weights.
- `audiovae.pth`: AudioVAE weights.
- `config.json`: BlueMagpie architecture/runtime config.
- `tokenizer.json`, `tokenizer_config.json`: tokenizer files.
- `checkpoints/*speaker_centroids.pt`: small centroid demo artifacts.
- `USAGE.md`: expanded usage guide.
