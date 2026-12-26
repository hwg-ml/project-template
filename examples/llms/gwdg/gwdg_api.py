# %% Setup
import os
import wave
from io import BytesIO

import requests
import sounddevice as sd
from dotenv import load_dotenv

load_dotenv(override=True)
api_key = os.getenv("ACADEMICCLOUD_API_KEY")
if not api_key:
    raise ValueError("Set ACADEMICCLOUD_API_KEY in .env and rerun this cell.")
headers = {"Authorization": f"Bearer {api_key}"}


# %% Chat
def chat(prompt: str) -> str:
    response = requests.post(
        "https://chat-ai.academiccloud.de/v1/chat/completions",
        headers=headers,
        json={
            "model": "meta-llama-3.1-8b-instruct",
            "messages": [
                {"role": "system", "content": "You are an assistant."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 64,
            "temperature": 0.5,
            "top_p": 0.5,
        },
        timeout=60,
    )
    response.raise_for_status()
    print(response.headers)
    return response.json()["choices"][0]["message"]["content"]


print(chat("What is the weather today?"))


# %% Record from the default microphone
duration = 8  # seconds
sample_rate = int(sd.query_devices(kind="input")["default_samplerate"])
wav_bytes = None
recording = sd.rec(
    duration * sample_rate, samplerate=sample_rate, channels=1, dtype="int16"
)
print(f"Speak now — recording for {duration} seconds.", flush=True)
sd.wait()

buffer = BytesIO()
with wave.open(buffer, "wb") as wav:
    wav.setparams((1, 2, sample_rate, 0, "NONE", "NONE"))
    wav.writeframes(recording.tobytes())
wav_bytes = buffer.getvalue()
print("Recording complete. Run the next cell to upload it for transcription.")


# %% Speech to text
translate = False  # Set True for translation.
endpoint = "translations" if translate else "transcriptions"

if not wav_bytes:
    raise ValueError("Record audio first.")
response = requests.post(
    f"https://saia.gwdg.de/v1/audio/{endpoint}",
    headers=headers,
    files={"file": ("voice.wav", wav_bytes, "audio/wav")},
    data={
        "model": "whisper-large-v3",
        "response_format": "text",
        "diarize": "false",
        # "prompt": "Machine learning lecture",
    },
    timeout=180,
)

response.raise_for_status()
print(response.text)
