import torch
import torchaudio
from transformers import pipeline

# --------------------------------------------------------
# 1. Load Whisper model + processor
# --------------------------------------------------------
device = "cuda:0" if torch.cuda.is_available() else "cpu"

pipe = pipeline(
  "automatic-speech-recognition",
  model="openai/whisper-small",
  chunk_length_s=30,
  device=device,
  language='es'
)

# --------------------------------------------------------
# 2. Load MP3 file using torchaudio
# --------------------------------------------------------
audio_path = "audio.mp3"

waveform, sr = torchaudio.load(audio_path)

# Convert to mono if stereo
if waveform.shape[0] > 1:
    waveform = waveform.mean(dim=0, keepdim=True)

waveform = waveform.squeeze().numpy()

# --------------------------------------------------------
# 3. Whisper expects 16 kHz audio → resample if needed
# --------------------------------------------------------
target_sr = 16000
if sr != target_sr:
    resampler = torchaudio.transforms.Resample(sr, target_sr)
    waveform = resampler(torch.tensor(waveform)).numpy()
    sr = target_sr

# --------------------------------------------------------
# 4. Get audio through Pipeline 
# --------------------------------------------------------
transcription = pipe(waveform.copy(), batch_size=4)["text"]


print("\n=== TRANSCRIPTION ===")
print(transcription)

pipe = pipeline(
  "summarization",
  model= "csebuetnlp/mT5_multilingual_XLSum",
  device=device,
)

summary = pipe(transcription)

print("\n=== SUMMARY ===")
print(summary)
