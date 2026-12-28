# %% Load Pocket TTS and choose a voice
import sounddevice as sd
import torch
from pocket_tts import TTSModel

device = torch.accelerator.current_accelerator(check_available=True) or "cpu"
tts = TTSModel.load_model().to(device)
voice = tts.get_state_for_audio_prompt("alba")

# %% Edit the text and run this cell to hear it
text = """Welcome to the Advanced Topics in IT course! Generating this audio is pretty cool,
because it can run entirely on the CPU and is incredibly fast. The model has only 100 million parameters and can
therefore run even on phones."""
speech = tts.generate_audio(voice, text)
sd.play(speech.detach().cpu().numpy(), tts.sample_rate, blocking=True)

# %% Clone your voice from a short microphone recording
if not tts.has_voice_cloning:
    raise RuntimeError(
        "Accept the terms at https://huggingface.co/kyutai/pocket-tts, "
        "run 'uvx hf auth login' in a terminal, then reexecude the cell that",
        "lodas the model.",
    )

seconds = 10
print(
    f"Speak for {seconds} seconds. Leave a short pause at the end.",
    flush=True,
)
recording = sd.rec(
    seconds * tts.sample_rate,
    samplerate=tts.sample_rate,
    channels=1,
    dtype="float32",
    blocking=True,
)
cloned_voice = tts.get_state_for_audio_prompt(torch.from_numpy(recording.T.copy()))

# %% Change the passage and rerun this cell without recording again
passage = """This is what I sound like when Pocket TTS speaks for me. It is remarkable how
close the voice is to my own but it's also really scary. Anyway, please don't steal my voice!"""
speech = tts.generate_audio(cloned_voice, passage)
sd.play(speech.detach().cpu().numpy(), tts.sample_rate, blocking=True)
