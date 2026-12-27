# %% Load LFM3 Audio
import numpy as np
import sounddevice as sd
from mlx_audio.sts import load

sts = load("LiquidAI/LFM3-Audio-2B-MLX-8bit")

# %% Ask a question and hear the answer
seconds = 5
print("Speak now!", flush=True)
question = sd.rec(seconds * 16000, samplerate=16000, channels=1, dtype="float32", blocking=True)

reply = sts.generate(question[:, 0], task="sts", sample_rate=16000, max_new_tokens=512)
print(reply.text)
if reply.audio is not None:
    sd.play(np.asarray(reply.audio).squeeze(), reply.sample_rate, blocking=True)
