# BlueMagpie-TTS Usage

This is an inference checkpoint. Install the local package first:

```bash
git clone https://github.com/voidful/BlueMagpie-TTS
cd BlueMagpie-TTS
pip install -e ".[train]"
pip install soundfile huggingface_hub
```

Download and load:

```python
from huggingface_hub import snapshot_download
from bluemagpie import BlueMagpieModel

model_dir = snapshot_download("OpenFormosa/BlueMagpie-TTS", token=True)
model = BlueMagpieModel.from_local(model_dir, training=False, device="cuda")
```

Generate a short utterance:

```python
import soundfile as sf

wav = model.generate(
    target_text="這是合成語音測試。",
    reference_wav_path="reference_speaker.wav",
    cfg_value=2.0,
    inference_timesteps=10,
    retry_badcase=True,
)
sf.write("short.wav", wav.detach().cpu().numpy(), model.sample_rate)
```

Generation modes:

```python
# centroid-only
wav = model.generate(
    target_text="這是指定 speaker centroid 的測試。",
    speaker_centroid=centroid_tensor,
    cfg_value=2.0,
    inference_timesteps=10,
)

# speaker-reference-audio-only; no reference transcript required
wav = model.generate(
    target_text="明天 meeting 取消一次，我們大家放假。",
    reference_wav_path="reference_speaker.wav",
    cfg_value=2.0,
    inference_timesteps=10,
)

```

Centroid demo:

```python
import torch

table = torch.load(f"{model_dir}/checkpoints/speaker_centroids.pt", map_location="cpu")
wav = model.generate(
    target_text="這是 centroid demo 的測試。",
    speaker_centroid=table["centroids"][0],
    cfg_value=2.0,
    inference_timesteps=10,
)
```

Streaming:

```python
import torch
import soundfile as sf

chunks = []
for chunk in model.generate_streaming(
    target_text="這是一段串流語音合成測試。",
    reference_wav_path="reference_speaker.wav",
    cfg_value=2.0,
    inference_timesteps=10,
):
    chunks.append(chunk.detach().cpu())

wav = torch.cat(chunks, dim=-1)
sf.write("streaming.wav", wav.numpy(), model.sample_rate)
```

Long text:

1. Split the text by sentence or paragraph.
2. Generate each chunk separately.
3. Concatenate the waveforms with a short crossfade if needed.
4. Keep the same centroid or reference audio across chunks to reduce speaker
   drift.

Recommended generation defaults:

- `cfg_value=2.0`
- `inference_timesteps=10`
- `retry_badcase=True` for offline generation
- `max_len=2000` unless a longer chunk is intentionally needed
- Reference wavs for `reference_wav_path=...` should be at least 3 seconds.

Safety:

- Use only rights-cleared reference audio or speaker embeddings.
- Do not present generated speech as a real person or real notification unless
  that is explicitly authorized and reviewed.
