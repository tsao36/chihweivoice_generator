import argparse
import datetime
import json
import time
import wave
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from transformers import PreTrainedTokenizerFast

from bluemagpie import BlueMagpieModel

MODEL_REPO_ID = "OpenFormosa/BlueMagpie-TTS"
DEFAULT_REFERENCE_AUDIO = "tsao.mp3"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "checkpoints" / "BlueMagpie-TTS"

_MODEL = None
_MODEL_DIR = None
_ETA_STATS_FILE = Path(__file__).resolve().parent / "outputs" / "eta_stats.json"
_ETA_MIN_SAMPLES = 1
_ETA_MAX_SAMPLES = 3


def _normalize_waveform_for_write(waveform: np.ndarray) -> np.ndarray:
    """Normalize model output into a safe mono float32 waveform for file writers."""
    arr = np.asarray(waveform, dtype=np.float32)
    arr = np.squeeze(arr)

    if arr.ndim == 0:
        arr = arr.reshape(1)

    if arr.ndim > 1:
        # Assume the longest axis is time; fold the remaining axes and downmix to mono.
        time_axis = int(np.argmax(arr.shape))
        arr = np.moveaxis(arr, time_axis, 0)
        arr = arr.reshape(arr.shape[0], -1)
        arr = arr.mean(axis=1)

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
    return arr


def _write_wav_with_fallback(out_path: Path, waveform: np.ndarray, sample_rate: int) -> None:
    """Write WAV with soundfile first, then fallback to stdlib wave if libsndfile rejects format."""
    waveform = _normalize_waveform_for_write(waveform)

    try:
        sf.write(
            str(out_path),
            waveform,
            samplerate=int(sample_rate),
            format="WAV",
            subtype="PCM_16",
        )
        return
    except Exception:
        pass

    pcm16 = (waveform * 32767.0).astype(np.int16, copy=False)
    channels = 1
    data = pcm16.tobytes()

    with wave.open(str(out_path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(data)


def _load_eta_rates() -> list[float]:
    try:
        if not _ETA_STATS_FILE.exists():
            return []
        raw = json.loads(_ETA_STATS_FILE.read_text(encoding="utf-8"))
        rates = raw.get("rates", [])
        if not isinstance(rates, list):
            return []
        cleaned: list[float] = []
        for rate in rates:
            try:
                v = float(rate)
                if 0.0001 <= v <= 120.0:
                    cleaned.append(v)
            except Exception:
                continue
        return cleaned[-_ETA_MAX_SAMPLES:]
    except Exception:
        return []


def _save_eta_rate(rate: float) -> None:
    if not (0.0001 <= rate <= 120.0):
        return
    try:
        _ETA_STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
        rates = _load_eta_rates()
        rates.append(float(rate))
        rates = rates[-_ETA_MAX_SAMPLES:]
        _ETA_STATS_FILE.write_text(
            json.dumps({"rates": rates, "updated_at": int(time.time())}, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _calc_work_units(text: str, inference_timesteps: int, speed: float) -> float:
    text_len = max(1, len(text.strip()))
    step_factor = max(0.5, float(inference_timesteps) / 10.0)
    speed_factor = max(0.5, 1.0 / max(0.1, float(speed)))
    return float(text_len) * step_factor * speed_factor


def _estimate_tts_seconds(text: str, inference_timesteps: int, speed: float) -> int:
    units = _calc_work_units(text, inference_timesteps, speed)
    base_overhead = 6.0
    rates = _load_eta_rates()
    if len(rates) >= _ETA_MIN_SAMPLES:
        sec_per_unit = sum(rates) / float(len(rates))
        estimated = int(base_overhead + units * sec_per_unit)
    else:
        # Cold-start heuristic before enough local history exists.
        estimated = int(8 + units * 0.9)
    return max(5, estimated)


def _resolve_reference_audio_path(
    default_reference_audio_path: Path,
    uploaded_reference_audio_path: str | None,
) -> Path:
    if uploaded_reference_audio_path:
        uploaded = Path(uploaded_reference_audio_path).resolve()
        if uploaded.exists():
            return uploaded
    return default_reference_audio_path


def detect_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_model(model_dir: Path):
    global _MODEL, _MODEL_DIR
    model_dir = model_dir.resolve()
    if _MODEL is not None and _MODEL_DIR == model_dir:
        return _MODEL

    downloaded_dir = Path(
        snapshot_download(MODEL_REPO_ID, local_dir=str(model_dir))
    ).resolve()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(downloaded_dir / "tokenizer.json")
    )
    _MODEL = BlueMagpieModel.from_local(
        str(downloaded_dir),
        tokenizer=tokenizer,
        training=False,
        device=detect_device(),
    )
    _MODEL_DIR = downloaded_dir
    return _MODEL


def generate_tts(
    text: str,
    default_reference_audio_path: Path,
    uploaded_reference_audio_path: str | None,
    model_dir: Path,
    cfg_value: float,
    inference_timesteps: int,
    speed: float,
    progress=gr.Progress(track_tqdm=True),
) -> tuple[str | None, str]:
    if not text.strip():
        return None, "請先輸入要合成的繁體中文文字。"

    reference_audio_path = _resolve_reference_audio_path(
        default_reference_audio_path=default_reference_audio_path,
        uploaded_reference_audio_path=uploaded_reference_audio_path,
    )
    if not reference_audio_path.exists():
        return None, f"找不到參考音檔: {reference_audio_path}"

    eta_seconds = _estimate_tts_seconds(text, inference_timesteps, speed)
    start_time = time.time()

    try:
        model = get_model(model_dir)
        audio = model.generate(
            target_text=text.strip(),
            reference_wav_path=str(reference_audio_path),
            cfg_value=float(cfg_value),
            inference_timesteps=int(inference_timesteps),
            retry_badcase=True,
        )
    except Exception as exc:
        return None, (
            "官方 BlueMagpie 推理失敗。\n"
            + f"模型路徑: {model_dir}\n"
            + f"參考音檔: {reference_audio_path}\n"
            + f"錯誤: {exc}"
        )

    waveform = _normalize_waveform_for_write(audio.detach().float().cpu().numpy())
    if abs(float(speed) - 1.0) > 1e-3:
        import librosa

        waveform = librosa.effects.time_stretch(waveform, rate=float(speed))
        waveform = _normalize_waveform_for_write(waveform)

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"bluemagpie_zh_tw_{timestamp}.wav"

    try:
        _write_wav_with_fallback(out_path, waveform, int(model.sample_rate))
    except Exception as exc:
        return None, f"語音已生成，但寫檔失敗: {exc}"

    elapsed = int(time.time() - start_time)
    work_units = _calc_work_units(text, inference_timesteps, speed)
    sec_per_unit = float(elapsed) / max(1.0, work_units)
    _save_eta_rate(sec_per_unit)
    return (
        str(out_path),
        f"完成，已輸出: {out_path}（耗時約 {elapsed} 秒，預估約 {eta_seconds} 秒，參考音檔: {reference_audio_path.name}）",
    )


def launch_ui(
    reference_audio_path: Path,
    model_dir: Path,
    ui_host: str,
    ui_port: int,
) -> None:
    with gr.Blocks(title="BlueMagpie Traditional Chinese Voice Generator") as app:
        gr.Markdown(
            "# BlueMagpie 繁中語音生成\n"
            "使用官方 OpenFormosa BlueMagpie-TTS，固定以 tsao.mp3 作為唯一參考音色。"
        )

        text = gr.Textbox(
            label="繁體中文文字",
            placeholder="請輸入要生成語音的繁體中文內容...",
            lines=6,
        )
        gr.Textbox(
            label="預設參考音檔",
            value=f"{DEFAULT_REFERENCE_AUDIO}",
            interactive=False,
        )
        reference_audio_upload = gr.Audio(
            label="上傳你的參考音檔（可選）",
            type="filepath",
            sources=["upload", "microphone"],
        )
        gr.Textbox(
            label="官方模型路徑",
            value=str(model_dir),
            interactive=False,
        )

        with gr.Row():
            cfg_value = gr.Slider(0.5, 4.0, value=2.0, step=0.1, label="cfg_value")
            inference_timesteps = gr.Slider(1, 30, value=10, step=1, label="inference_timesteps")

        with gr.Row():
            speed = gr.Slider(0.7, 1.3, value=1.0, step=0.05, label="speed")

        generate_btn = gr.Button("生成語音", variant="primary")
        audio_out = gr.Audio(label="輸出語音", type="filepath")
        status_out = gr.Textbox(label="狀態", interactive=False)

        def run_generate(t, ref_audio, cfg, steps, spd, progress=gr.Progress(track_tqdm=True)):
            return generate_tts(
                text=t,
            default_reference_audio_path=reference_audio_path,
            uploaded_reference_audio_path=ref_audio,
                model_dir=model_dir,
                cfg_value=cfg,
                inference_timesteps=steps,
                speed=spd,
                progress=progress,
            )

        generate_btn.click(
            fn=run_generate,
            inputs=[
                text,
                reference_audio_upload,
                cfg_value,
                inference_timesteps,
                speed,
            ],
            outputs=[audio_out, status_out],
        )

    app.launch(server_name=ui_host, server_port=ui_port, inbrowser=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BlueMagpie Traditional Chinese voice generator with tsao.mp3 reference."
    )
    parser.add_argument(
        "--reference-audio",
        default=DEFAULT_REFERENCE_AUDIO,
        help="Reference audio path for voice cloning (default: tsao.mp3)",
    )
    parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
        help="Local path for OpenFormosa BlueMagpie-TTS model files",
    )
    parser.add_argument(
        "--ui-host",
        default="127.0.0.1",
        help="Host used by the Gradio UI (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--ui-port",
        type=int,
        default=7860,
        help="Port used by the Gradio UI (default: 7860)",
    )
    args = parser.parse_args()

    reference_audio_path = (Path(__file__).resolve().parent / args.reference_audio).resolve()
    model_dir = Path(args.model_dir).resolve()
    launch_ui(
        reference_audio_path=reference_audio_path,
        model_dir=model_dir,
        ui_host=args.ui_host,
        ui_port=args.ui_port,
    )


if __name__ == "__main__":
    main()
