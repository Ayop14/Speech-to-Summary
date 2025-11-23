import torch
import torchaudio
from transformers import pipeline

# Build pipeline
device = "cuda:0" if torch.cuda.is_available() else "cpu"

pipe = pipeline(
  "automatic-speech-recognition",
  model="openai/whisper-large-v3-turbo",
  chunk_length_s=30,
  device=device,
  language='es'
)

# Load audio file with torchaudio
audio_path = "data/audio.mp3"

waveform, sr = torchaudio.load(audio_path)

# Convert to mono if stereo
if waveform.shape[0] > 1:
    waveform = waveform.mean(dim=0, keepdim=True)

waveform = waveform.squeeze().numpy()

# Change sample rate to 16000 if necesary
target_sr = 16000
if sr != target_sr:
    resampler = torchaudio.transforms.Resample(sr, target_sr)
    waveform = resampler(torch.tensor(waveform)).numpy()
    sr = target_sr

# Obtain transcription
prediction = pipe(waveform.copy(), batch_size=4)["text"]


print("\n=== TRANSCRIPTION ===")
print(prediction)
