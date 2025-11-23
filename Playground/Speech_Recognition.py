import torch
from datasets import load_dataset
from transformers import WhisperProcessor, WhisperForConditionalGeneration, pipeline

# --------------------------------------------------------
# 1. Load dataset (Spanish speech dataset from HF)
#    Example: "facebook/multilingual_librispeech"
# --------------------------------------------------------

dataset = load_dataset("facebook/multilingual_librispeech", "spanish", split="test")


# Take one audio sample
sample = dataset[0]["audio"]
print("Loaded audio sample:", sample)

# --------------------------------------------------------
# 2. Load Whisper-base + processor
# --------------------------------------------------------

model_name = "openai/whisper-base"

processor = WhisperProcessor.from_pretrained(model_name)
model = WhisperForConditionalGeneration.from_pretrained(model_name)

# Force transcription language
model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="es", task="transcribe")
model.config.suppress_tokens = []  # optional: disable English bias

# Send to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# --------------------------------------------------------
# 3. Preprocess audio (Whisper expects 16kHz)
# --------------------------------------------------------
print(type(sample['array']))
exit()
inputs = processor(
    sample['array'],
    sampling_rate=sample['sampling_rate'],
    return_tensors="pt",
).to(device)

# --------------------------------------------------------
# 4. Generate Spanish transcription using the recommended API
# --------------------------------------------------------

print(inputs)

exit()
generated_ids = model.generate(
    inputs["input_features"],
    language="es",       # NEW recommended way
    task="transcribe",   # NEW recommended way
    max_new_tokens=128
)

# Decode output
transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("\n=== TRANSCRIPTION ===")
print(transcription)
