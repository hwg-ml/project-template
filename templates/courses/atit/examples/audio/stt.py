# %% Load Whisper
import sounddevice as sd
from mlx_audio.stt import load

stt = load("mlx-community/whisper-large-v3-turbo-asr-fp16")

# %% Speak and read the transcript
seconds = 5
print("Speak now!", flush=True)
recording = sd.rec(seconds * 16000, samplerate=16000, channels=1, dtype="float32", blocking=True)

transcript = stt.generate(recording[:, 0])
print(transcript.text)
