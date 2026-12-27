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
