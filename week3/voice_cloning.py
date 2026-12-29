
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn.functional as F
import time
import csv
from pathlib import Path

from openvoice.api import ToneColorConverter
from openvoice import se_extractor
from melo.api import TTS


# ================= CONFIGURATION =================

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

ROOT = Path("/content/OpenVoice")
DRIVE_ROOT = Path("/content/drive/MyDrive/Voice-Cloning")

CHECKPOINT_DIR = ROOT / "checkpoints_v2"
CONVERTER_DIR = CHECKPOINT_DIR / "converter"

AUDIO_DIR = DRIVE_ROOT / "audio_samples"
OUTPUT_DIR = DRIVE_ROOT / "outputs"

LANGUAGE = "EN"
SPEAKER = "EN_INDIA"
SPEED = 0.9

REFERENCE_AUDIO = AUDIO_DIR / "reference_long.wav"

TEXT = (
    "Hello, this is my first voice cloning experiment. "
    "I am building a voice cloning and speech synthesis "
    "studio using artificial intelligence."
)


# ================= MODEL LOADING =================

def load_models(language="EN"):

    print("Using device:", DEVICE)

    print("\nLoading OpenVoice V2...")

    converter = ToneColorConverter(
        str(CONVERTER_DIR / "config.json"),
        device=DEVICE
    )

    converter.load_ckpt(
        str(CONVERTER_DIR / "checkpoint.pth")
    )

    print("\nLoading MeloTTS...")

    tts_model = TTS(
        language=language,
        device=DEVICE
    )

    print("Models loaded successfully.")
    print("Available speakers:", tts_model.hps.data.spk2id)

    return converter, tts_model


# ================= SPEAKER EMBEDDINGS =================

def extract_embedding(audio_path, converter):

    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    embedding, _ = se_extractor.get_se(
        str(audio_path),
        converter,
        vad=True
    )

    return embedding


def load_source_embedding(speaker):

    filename = speaker.lower().replace("_", "-") + ".pth"

    embedding_path = (
        CHECKPOINT_DIR
        / "base_speakers"
        / "ses"
        / filename
    )

    return torch.load(
        str(embedding_path),
        map_location=DEVICE
    )


# ================= SPEECH SYNTHESIS =================

def generate_base_speech(
    text, tts_model, speaker, speed, output_path
):

    speaker_ids = tts_model.hps.data.spk2id

    if speaker not in speaker_ids:
        raise ValueError(f"Invalid speaker: {speaker}")

    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    if speed <= 0:
        raise ValueError("Speed must be positive.")

    print("\nGenerating base speech...")

    tts_model.tts_to_file(
        text,
        speaker_ids[speaker],
        str(output_path),
        speed=speed
    )

    return output_path


# ================= VOICE CLONING =================

def clone_voice(
    text,
    reference_audio,
    converter,
    tts_model,
    speaker="EN_INDIA",
    speed=0.9,
    experiment_name="experiment"
):

    start_time = time.time()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nExtracting target speaker embedding...")

    target_se = extract_embedding(
        reference_audio,
        converter
    )

    source_se = load_source_embedding(speaker)

    print("Target embedding:", target_se.shape)
    print("Source embedding:", source_se.shape)

    base_audio = OUTPUT_DIR / (
        f"base_speech_{experiment_name}.wav"
    )

    cloned_audio = OUTPUT_DIR / (
        f"cloned_voice_{experiment_name}.wav"
    )

    generate_base_speech(
        text,
        tts_model,
        speaker,
        speed,
        base_audio
    )

    print("\nPerforming tone colour conversion...")

    converter.convert(
        audio_src_path=str(base_audio),
        src_se=source_se,
        tgt_se=target_se,
        output_path=str(cloned_audio),
        message="@MyShell"
    )

    elapsed = time.time() - start_time

    print("\nVOICE CLONING COMPLETED")
    print("Device:", DEVICE)
    print("Cloned speech:", cloned_audio)
    print(f"Inference time: {elapsed:.2f} seconds")

    return {
        "base_audio": base_audio,
        "cloned_audio": cloned_audio,
        "target_embedding": target_se,
        "inference_time": elapsed
    }


# ================= EVALUATION =================

def cosine_similarity(embedding1, embedding2):

    return F.cosine_similarity(
        embedding1.reshape(1, -1),
        embedding2.reshape(1, -1),
        dim=1
    ).item()


def evaluate_similarity(
    result,
    converter,
    experiment_name="experiment"
):

    print("\nEvaluating speaker similarity...")

    target_se = result["target_embedding"]

    base_se = extract_embedding(
        result["base_audio"],
        converter
    )

    cloned_se = extract_embedding(
        result["cloned_audio"],
        converter
    )

    scores = {
        "Reference vs Base":
            cosine_similarity(target_se, base_se),

        "Reference vs Cloned":
            cosine_similarity(target_se, cloned_se),

        "Base vs Cloned":
            cosine_similarity(base_se, cloned_se)
    }

    scores["Similarity improvement"] = (
        scores["Reference vs Cloned"]
        - scores["Reference vs Base"]
    )

    for name, score in scores.items():
        print(f"{name}: {score:.4f}")

    csv_path = OUTPUT_DIR / (
        f"speaker_similarity_{experiment_name}.csv"
    )

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)
        writer.writerow(["Comparison", "Cosine Similarity"])

        for name, score in scores.items():
            writer.writerow([name, score])

    return scores


# ================= STANDALONE TEST =================

def main():

    converter, tts_model = load_models(LANGUAGE)

    experiment_name = "studio_test"

    result = clone_voice(
        text=TEXT,
        reference_audio=REFERENCE_AUDIO,
        converter=converter,
        tts_model=tts_model,
        speaker=SPEAKER,
        speed=SPEED,
        experiment_name=experiment_name
    )

    evaluate_similarity(
        result,
        converter,
        experiment_name
    )


if __name__ == "__main__":
    main()
