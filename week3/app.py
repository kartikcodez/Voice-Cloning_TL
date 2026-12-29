
import os
import uuid
import tempfile
from pathlib import Path
import soundfile as sf
import numpy as np

import gradio as gr
import voice_cloning as engine

from voice_cloning import (
    load_models,
    clone_voice,
    evaluate_similarity
)


# ================= INITIALIZATION =================

print("Initializing Voice Cloning Studio...")

converter, tts_model = load_models("EN")

# Keep application outputs separate from Drive experiments
engine.OUTPUT_DIR = Path(
    tempfile.mkdtemp(prefix="voice_studio_")
)

BASE_SPEAKERS = {
    "Indian English": "EN_INDIA",
    "American English": "EN-US",
    "British English": "EN-BR",
    "Australian English": "EN-AU",
    "Default English": "EN-Default"
}

BASE_SPEAKERS = {
    label: speaker
    for label, speaker in BASE_SPEAKERS.items()
    if speaker in tts_model.hps.data.spk2id
    and (
        engine.CHECKPOINT_DIR
        / "base_speakers"
        / "ses"
        / (speaker.lower().replace("_", "-") + ".pth")
    ).is_file()
}


# ================= INFERENCE FUNCTION =================

def generate_voice(
    reference_audio,
    text,
    base_speaker,
    speed,
    consent
):
    print("Received reference:", repr(reference_audio), flush=True)
    if not consent:
        raise gr.Error(
            "You must have permission to use the reference voice."
        )

    if reference_audio is None:
        raise gr.Error("Please provide reference audio.")

    if not text or not text.strip():
        raise gr.Error("Please enter some text.")

    if len(text) > 1000:
        raise gr.Error("Please limit text to 1000 characters.")

    if base_speaker not in BASE_SPEAKERS:
        raise gr.Error("Invalid base speaker.")

    experiment_name = uuid.uuid4().hex[:12]

    result = clone_voice(
        text=text.strip(),
        reference_audio=reference_audio,
        converter=converter,
        tts_model=tts_model,
        speaker=BASE_SPEAKERS[base_speaker],
        speed=float(speed),
        experiment_name=experiment_name
    )

    try:
        scores = evaluate_similarity(
            result,
            converter,
            experiment_name
        )

        similarity_score = round(
            scores["Reference vs Cloned"], 4
        )

        status_message = "Voice generation completed successfully."

    except AssertionError as e:

        if "input audio is too short" not in str(e).lower():
            raise

        similarity_score = None

        status_message = (
            "Voice generated successfully. "
            "Audio too short for similarity evaluation."
        )

    audio_data, sample_rate = sf.read(
        str(result["cloned_audio"]),
        dtype="float32"
    )

    return (
        (sample_rate, audio_data),
        similarity_score,
        round(result["inference_time"], 2),
        status_message
    )


# ================= GRADIO INTERFACE =================

with gr.Blocks(
    title="Voice Cloning Studio",
    theme=gr.themes.Soft(),
    analytics_enabled=False
) as demo:

    gr.Markdown(
        """
        # Voice Cloning & Speech Synthesis Studio

        Zero-shot voice cloning powered by
        OpenVoice V2 and MeloTTS.

        Generate synthetic speech using an authorized
        reference voice. Generated speech is AI-generated.
        """
    )

    with gr.Row():

        with gr.Column():

            reference = gr.File(
                label="Upload Reference Voice",
                file_types=[".wav", ".mp3", ".m4a"],
                file_count="single",
                type="filepath"
            )

            text = gr.Textbox(
                label="Input Text",
                placeholder="Enter the text to synthesize...",
                lines=5,
                value=(
                    "Hello! Welcome to my voice cloning "
                    "and speech synthesis studio."
                )
            )

            speaker = gr.Dropdown(
                choices=list(BASE_SPEAKERS.keys()),
                value="Indian English",
                label="Base Speaker"
            )

            speed = gr.Slider(
                minimum=0.8,
                maximum=1.2,
                value=0.9,
                step=0.05,
                label="Speaking Speed"
            )

            consent = gr.Checkbox(
                label=(
                    "I own this voice or have permission "
                    "to use it for voice cloning."
                ),
                value=False
            )

            generate_button = gr.Button(
                "Generate Cloned Speech",
                variant="primary"
            )

        with gr.Column():

            output_audio = gr.Audio(
                label="Generated Speech",
                type="numpy",
                format="wav"
            )

            similarity = gr.Number(
                label="Speaker Cosine Similarity",
                interactive=False
            )

            inference_time = gr.Number(
                label="Inference Time (seconds)",
                interactive=False
            )

            status = gr.Textbox(
                label="Status",
                interactive=False
            )

            gr.Markdown(
                """
                **Note:** Cosine similarity measures speaker
                embedding alignment, not cloning accuracy
                or speech naturalness.
                """
            )

    generate_button.click(
        fn=generate_voice,
        inputs=[
            reference,
            text,
            speaker,
            speed,
            consent
        ],
        outputs=[
            output_audio,
            similarity,
            inference_time,
            status
        ],
        concurrency_limit=1,
        api_name=False
    )


# ================= LAUNCH =================

if __name__ == "__main__":

    demo.queue(default_concurrency_limit=1)

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=True,
        auth=("kartik", os.environ["STUDIO_PASSWORD"]),
        show_error=True,
        blocked_paths=["/content/drive"]
    )
