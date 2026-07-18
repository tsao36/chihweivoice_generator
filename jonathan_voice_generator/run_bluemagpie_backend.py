from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import uvicorn
from kui.asgi import Kui

from fishaudio.server.model_manager import ModelManager
from fishaudio.server.views import routes

DEFAULT_LLAMA_CHECKPOINT_PATH = "checkpoints/fish-speech-1.5"
DEFAULT_DECODER_CHECKPOINT_PATH = (
    "checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
)
DEFAULT_DECODER_CONFIG_NAME = "modded_dac_vq"


def _candidate_paths(path_value: str) -> list[Path]:
    path = Path(path_value)
    if path.is_absolute():
        return [path]

    base_dir = Path(os.environ.get("CHECKPOINT_BASE_DIR", str(ROOT_DIR))).resolve()
    candidates = [
        (base_dir / path).resolve(),
        (ROOT_DIR / path).resolve(),
        (ROOT_DIR.parent / path).resolve(),
    ]
    return list(dict.fromkeys(candidates))


def resolve_existing_path(path_value: str, label: str) -> Path:
    candidates = _candidate_paths(path_value)
    for candidate in candidates:
        if candidate.exists():
            return candidate

    searched = "\n".join(f"- {candidate}" for candidate in candidates)
    raise FileNotFoundError(
        f"Missing {label} path. Searched:\n{searched}\n"
        f"Set --{label}-checkpoint-path or the corresponding environment variable to the real location."
    )


def build_app(
    device: str,
    half: bool,
    compile_model: bool,
    llama_checkpoint_path: Path,
    decoder_checkpoint_path: Path,
    decoder_config_name: str,
    max_text_length: int,
):
    app = Kui(routes=routes)
    app.state.model_manager = ModelManager(
        mode="tts",
        device=device,
        half=half,
        compile=compile_model,
        llama_checkpoint_path=str(llama_checkpoint_path),
        decoder_checkpoint_path=str(decoder_checkpoint_path),
        decoder_config_name=decoder_config_name,
    )
    app.state.max_text_length = max_text_length
    return app


def parse_args():
    parser = argparse.ArgumentParser(description="Launch BlueMagpie/FishSpeech backend.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-text-length", type=int, default=0)
    parser.add_argument("--llama-checkpoint-path", default=DEFAULT_LLAMA_CHECKPOINT_PATH)
    parser.add_argument("--decoder-checkpoint-path", default=DEFAULT_DECODER_CHECKPOINT_PATH)
    parser.add_argument("--decoder-config-name", default=DEFAULT_DECODER_CONFIG_NAME)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        llama_checkpoint_path = resolve_existing_path(
            args.llama_checkpoint_path, "llama"
        )
        decoder_checkpoint_path = resolve_existing_path(
            args.decoder_checkpoint_path, "decoder"
        )
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
        return 1

    effective_device = args.device
    if effective_device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA is not available in this environment; falling back to CPU.")
        effective_device = "cpu"

    app = build_app(
        device=effective_device,
        half=args.half,
        compile_model=args.compile,
        llama_checkpoint_path=llama_checkpoint_path,
        decoder_checkpoint_path=decoder_checkpoint_path,
        decoder_config_name=args.decoder_config_name,
        max_text_length=args.max_text_length,
    )

    uvicorn.run(app, host=args.host, port=args.port, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
