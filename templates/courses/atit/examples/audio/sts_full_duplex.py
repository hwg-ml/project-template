# %% Load the 4-bit PersonaPlex checkpoint and voice
import os
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from personaplex_mlx.persona_utils import DEFAULT_MIMI_WEIGHT, DEFAULT_TEXT_TOKENIZER

voice = "NATF2"
repo = "samttran/personaplex-7b-v1-mlx-q4"
files = [
    "model.q4.safetensors",
    "config.json",
    DEFAULT_MIMI_WEIGHT,
    DEFAULT_TEXT_TOKENIZER,
    f"voices/{voice}.npz",
]

# A cached snapshot may contain only part of the checkpoint.
try:
    weights = Path(snapshot_download(repo, allow_patterns=files, local_files_only=True))
except LocalEntryNotFoundError:
    weights = None
if weights is None or not all((weights / name).is_file() for name in files):
    weights = Path(snapshot_download(repo, allow_patterns=files))

# The MLX client reads .pt voice prompts, while this checkpoint ships .npz files.
with np.load(weights / "voices" / f"{voice}.npz") as data:
    voice_prompt = {key: torch.from_numpy(data[key]) for key in ("embeddings", "cache")}


def talk(prompt, seconds=120):
    with TemporaryDirectory() as tmp:
        torch.save(voice_prompt, Path(tmp) / f"{voice}.pt")
        command = [
            sys.executable,
            "-m",
            "personaplex_mlx.local",
            "-q",
            "4",
            "--moshi-weight",
            weights / "model.q4.safetensors",
            "--lm-config",
            weights / "config.json",
            "--mimi-weight",
            weights / DEFAULT_MIMI_WEIGHT,
            "--tokenizer",
            weights / DEFAULT_TEXT_TOKENIZER,
            "--voice-prompt-dir",
            tmp,
            "--voice",
            voice,
            "--text-prompt",
            prompt,
        ]
        # Stop both microphone and inference workers when the cell is interrupted.
        with subprocess.Popen(command, start_new_session=True) as session:
            try:
                if session.wait(timeout=seconds):
                    raise subprocess.CalledProcessError(session.returncode, command)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                session.send_signal(signal.SIGINT)
                try:
                    session.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(session.pid, signal.SIGKILL)


# %% Wear headphones, the model has no echo cancellation
prompt = "You are a friendly conversational assistant. Listen carefully, answer directly, and yield when interrupted."
talk(prompt, seconds=120)
