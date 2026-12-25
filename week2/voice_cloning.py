
import torch
import time
from pathlib import Path

from openvoice.api import ToneColorConverter
from openvoice import se_extractor
from melo.api import TTS

# Configuration
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

ROOT = Path("/content/OpenVoice")
CHECKPOINT_DIR = ROOT / "checkpoints_v2"
CONVERTER_DIR = CHECKPOINT_DIR / "converter"

REFERENCE_AUDIO = ROOT / "reference_long.wav"
OUTPUT_DIR = ROOT / "outputs_v2"

OUTPUT_DIR.mkdir(exist_ok=True)

TEXT = (
    "Hello, this is my first voice cloning experiment. "
    "I am building a voice cloning and speech synthesis "
    "studio using artificial intelligence."
)

LANGUAGE = "EN"
SPEAKER = "EN_INDIA"
SPEED = 1.0

start_time = time.time()

# Step 1: Load tone colour converter
print("\nLoading tone colour converter...")

converter = ToneColorConverter(
    str(CONVERTER_DIR / "config.json"),
    device=DEVICE
)

converter.load_ckpt(
    str(CONVERTER_DIR / "checkpoint.pth")
)

# Step 2: Extract target speaker embedding
print("\nExtracting reference speaker embedding...")

target_se, audio_name = se_extractor.get_se(
    str(REFERENCE_AUDIO),
    converter,
    vad=True
)

print("Target embedding shape:", target_se.shape)

# Step 3: Load base TTS model
print("\nLoading MeloTTS...")

model = TTS(
    language=LANGUAGE,
    device=DEVICE
)

speaker_ids = model.hps.data.spk2id

print("Available speakers:", speaker_ids)

speaker_id = speaker_ids[SPEAKER]

# Step 4: Load source speaker embedding
source_se = torch.load(
    str(
        CHECKPOINT_DIR
        / "base_speakers"
        / "ses"
        / f"{SPEAKER.lower().replace('_', '-')}.pth"
    ),
    map_location=DEVICE
)

print("Source embedding shape:", source_se.shape)

# Step 5: Generate base speech
print("\nGenerating base speech...")

base_audio = OUTPUT_DIR / f"base_speech_{SPEAKER}_long.wav"

model.tts_to_file(
    TEXT,
    speaker_id,
    str(base_audio),
    speed=SPEED
)

# Step 6: Perform tone colour conversion
print("\nPerforming voice cloning...")

cloned_audio = OUTPUT_DIR / f"cloned_voice_{SPEAKER}_long.wav"

converter.convert(
    audio_src_path=str(base_audio),
    src_se=source_se,
    tgt_se=target_se,
    output_path=str(cloned_audio),
    message="@MyShell"
)

# Final results
print("\nVOICE CLONING COMPLETED")
print("Device:", DEVICE)
print("Reference:", REFERENCE_AUDIO)
print("Base speech:", base_audio)
print("Cloned speech:", cloned_audio)
print(f"Total time: {time.time() - start_time:.2f} seconds")
