
import os
import uuid
import tempfile
from pathlib import Path
import soundfile as sf
import numpy as np
import gradio as gr
import voice_cloning as engine
import pandas as pd
import librosa
import librosa.display
from matplotlib.figure import Figure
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

# ================= AUDIO ANALYSIS =================

ANALYSIS_SR = 22050
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80


def analyze_audio(audio_path):

    native_sr = librosa.get_samplerate(str(audio_path))

    audio, sr = librosa.load(
        str(audio_path),
        sr=ANALYSIS_SR,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Empty audio recording.")

    duration = len(audio) / sr

    # Mel-spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    # Pitch estimation
    f0, _, _ = librosa.pyin(
        audio,
        fmin=65,
        fmax=500,
        sr=sr,
        frame_length=2048,
        hop_length=HOP_LENGTH
    )

    valid_f0 = f0[np.isfinite(f0)]

    median_pitch = (
        float(np.median(valid_f0))
        if len(valid_f0) > 0
        else None
    )

    # RMS amplitude
    rms = np.sqrt(np.mean(audio ** 2))

    # Spectral centroid
    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    return {
        "audio": audio,
        "sr": sr,
        "native_sr": native_sr,
        "duration": duration,
        "mel_db": mel_db,
        "pitch": median_pitch,
        "rms": float(rms),
        "centroid": float(np.mean(centroid))
    }


def create_waveform_comparison(reference, generated):

    fig = Figure(
        figsize=(12, 5),
        layout="constrained"
    )

    axes = fig.subplots(2, 1)

    recordings = [
        ("Reference Voice", reference, "#2563eb"),
        ("Generated Voice", generated, "#16a34a")
    ]

    for ax, (title, features, color) in zip(
        axes, recordings
    ):

        audio = features["audio"]
        sr = features["sr"]

        time_axis = np.arange(len(audio)) / sr

        ax.plot(
            time_axis,
            audio,
            color=color,
            linewidth=0.6
        )

        ax.set_title(title)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.set_ylim(-1, 1)
        ax.set_xlim(0, features["duration"])
        ax.grid(alpha=0.2)

    return fig


def create_spectrogram_comparison(reference, generated):

    fig = Figure(
        figsize=(12, 6),
        layout="constrained"
    )

    axes = fig.subplots(2, 1)

    recordings = [
        ("Reference Voice", reference),
        ("Generated Voice", generated)
    ]

    for ax, (title, features) in zip(
        axes, recordings
    ):

        image = librosa.display.specshow(
            features["mel_db"],
            sr=features["sr"],
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="mel",
            cmap="magma",
            vmin=-80,
            vmax=0,
            ax=ax
        )

        ax.set_title(title)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Frequency (Hz)")

        fig.colorbar(
            image,
            ax=ax,
            format="%+2.0f dB"
        )

    return fig


def create_metrics_table(reference, generated):

    metrics = [
        ("Duration (s)", "duration", 2),
        ("Median Pitch (Hz)", "pitch", 2),
        ("RMS Amplitude", "rms", 4),
        ("Spectral Centroid (Hz)", "centroid", 2),
        ("Original Sample Rate (Hz)", "native_sr", 0)
    ]

    def format_value(value, digits):

        if value is None:
            return "N/A"

        return f"{value:.{digits}f}"

    rows = []

    for label, key, digits in metrics:

        rows.append({
            "Metric": label,
            "Reference Voice": format_value(
                reference[key], digits
            ),
            "Generated Voice": format_value(
                generated[key], digits
            )
        })

    return pd.DataFrame(rows)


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

    print("\nAnalyzing acoustic features...")

    waveform_plot = None
    spectrogram_plot = None
    metrics_table = None

    try:

        reference_features = analyze_audio(
            reference_audio
        )

        generated_features = analyze_audio(
            result["cloned_audio"]
        )

        waveform_plot = create_waveform_comparison(
            reference_features,
            generated_features
        )

        spectrogram_plot = create_spectrogram_comparison(
            reference_features,
            generated_features
        )

        metrics_table = create_metrics_table(
            reference_features,
            generated_features
        )

        print("Audio analysis completed.")

    except Exception as e:

        print("Audio analysis failed:", repr(e), flush=True)

        status_message += (
            " Audio visualization could not be completed."
        )

    return (
        (sample_rate, audio_data),
        similarity_score,
        round(result["inference_time"], 2),
        status_message,
        waveform_plot,
        spectrogram_plot,
        metrics_table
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
    gr.Markdown("## Audio Analysis")

    with gr.Tabs():

        with gr.Tab("Waveforms"):

            waveform_output = gr.Plot(
                label="Waveform Comparison"
            )

        with gr.Tab("Mel-Spectrograms"):

            spectrogram_output = gr.Plot(
                label="Mel-Spectrogram Comparison"
            )

        with gr.Tab("Acoustic Metrics"):

            metrics_output = gr.Dataframe(
                headers=[
                    "Metric",
                    "Reference Voice",
                    "Generated Voice"
                ],
                datatype=["str", "str", "str"],
                interactive=False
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
            status,
            waveform_output,
            spectrogram_output,
            metrics_output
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
