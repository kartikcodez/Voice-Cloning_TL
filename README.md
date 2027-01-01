# Voice-Cloning_TL

## Week 1 — Sound Waves, FFT & Spectrograms

### Objective

Build a strong foundation in digital audio processing and speech feature extraction for zero-shot voice cloning.

### Concepts Covered

- Sound waves, amplitude, frequency, phase, pitch and timbre
- Digital audio representation, sampling and quantization
- Nyquist theorem and aliasing
- Audio loading, resampling and normalization
- Discrete Fourier Transform (DFT) and Fast Fourier Transform (FFT)
- Frequency-domain analysis and spectral peak detection
- Spectral leakage and windowing
- Short-Time Fourier Transform (STFT)
- Spectrograms and Mel-spectrograms
- Mel-Frequency Cepstral Coefficients (MFCCs)
- Voice comparison and fundamental frequency estimation

### Repository Structure

```text
week1/
├── fundamentals/
│   ├── 01_sound_waves.py
│   ├── 02_quantization.py
│   ├── 02_sampling.py
│   ├── 03_fft_basics.py
│   ├── 03_fft_complex_signal.py
│   └── 03_spectral_leakage.py
├── experiments/
│   ├── 02_audio_processing.py
│   ├── 03_voice_fft.py
│   └── 05_voice_comparison.py
└── pipeline/
    ├── 02_audio_preprocessing.py
    └── 04_audio_features.py
```

### Technologies Used

- Python
- NumPy
- Librosa
- Matplotlib
- SciPy
- SoundFile
- FFmpeg for audio format conversion

### Installation

```bash
pip install -r requirements.txt
```

### Running the Audio Processing Pipeline

Place your WAV recording in `audio_samples/my_voice.wav`.

Run the following commands from the project root:

```bash
python week1/pipeline/02_audio_preprocessing.py
python week1/pipeline/04_audio_features.py
```

The pipeline generates:

- Preprocessed mono audio
- Audio waveform
- STFT spectrogram
- Log-Mel spectrogram
- MFCC visualization

### Voice Comparison

Place two recordings in the following locations:

```text
audio_samples/my_voice.wav
audio_samples/friend_voice.wav
```

Run:

```bash
python week1/experiments/05_voice_comparison.py
```

The experiment compares waveforms, Mel-spectrograms, pitch contours and median fundamental frequencies.

### Week 1 Milestone

- [x] Understand digital audio fundamentals
- [x] Implement FFT-based frequency analysis
- [x] Implement audio preprocessing
- [x] Generate Mel-spectrograms from WAV recordings
- [x] Compare two speakers using audio visualizations
- [x] Organize scripts into fundamentals, experiments and reusable pipeline components

### Privacy

Personal voice recordings and generated outputs are excluded from version control. Reference recordings should only be used with the speaker's consent.

### Next Steps

Integrate a pretrained zero-shot voice cloning model and generate synthesized speech using reference voice recordings.
## Week 2 — Zero-Shot Voice Cloning and Speech Synthesis

### Objectives

- Implement zero-shot voice cloning using pretrained models.
- Understand speaker embeddings, speech synthesis and tone colour conversion.
- Optimize voice cloning parameters.
- Evaluate performance across multiple speakers.
- Develop a reusable inference pipeline for web application integration.

### Implementation

- Integrated OpenVoice V2 and MeloTTS.
- Configured an isolated Python 3.9 environment with GPU acceleration in Google Colab.
- Implemented persistent Google Drive storage for recordings, model checkpoints and generated outputs.
- Extracted 256-dimensional speaker embeddings.
- Implemented zero-shot voice cloning with watermarking.
- Visualized waveforms and Mel-spectrograms.
- Extracted acoustic features, including median pitch, RMS amplitude and spectral centroid.
- Implemented cosine similarity evaluation.
- Refactored the inference pipeline into reusable functions.
- Implemented batch voice cloning with one-time model initialization.

### Personal Voice Cloning Experiments

| Experiment | Configuration | Subjective Rating |
|---|---|---:|
| 01 | Default English base speaker | 2.8/5 |
| 02 | Indian English base speaker | 3.6/5 |
| 03 | Longer reference recording | 3.8/5 |
| 04 | Reduced speaking speed (0.9x) | 4.0/5 |

### Personal Voice Quantitative Evaluation

| Comparison | Cosine Similarity |
|---|---:|
| Reference vs Base Speech | 0.1369 |
| Reference vs Cloned Speech | 0.8763 |
| Base Speech vs Cloned Speech | 0.0859 |
| Absolute Improvement | +0.7394 |

### Multi-Speaker Evaluation — CMU ARCTIC

Four speakers from the CMU ARCTIC speech synthesis corpus were selected: BDL, SLT, CLB and RMS.

For each speaker:

- 10 utterances were combined into reference audio.
- 5 separate utterances were reserved for evaluation.
- Identical input text and synthesis parameters were used.
- No speaker-specific training or fine-tuning was performed.

### Multi-Speaker Quantitative Results

| Speaker | Genuine Similarity | Base Similarity | Cloned Similarity | Improvement |
|---|---:|---:|---:|---:|
| BDL | 0.9806 | 0.0878 | 0.8985 | +0.8107 |
| SLT | 0.9795 | 0.3547 | 0.8980 | +0.5434 |
| CLB | 0.9889 | 0.3662 | 0.9108 | +0.5446 |
| RMS | 0.9817 | -0.0211 | 0.9147 | +0.9357 |
| Mean | 0.9827 | 0.1969 | 0.9055 | +0.7086 |

### Inference Performance

| Speaker | Inference Time |
|---|---:|
| BDL | 6.84 s |
| SLT | 2.32 s |
| CLB | 2.72 s |
| RMS | 2.56 s |
| Average | 3.61 s |

Inference times exclude initial model loading and subsequent similarity evaluation.

### Observations

- Voice conversion improved speaker embedding similarity across all four speakers.
- The pipeline demonstrated zero-shot capability across male and female speakers.
- Reusable model instances enabled efficient batch inference.
- Informal listening tests revealed moderate perceived voice similarity and clarity, with naturalness remaining an area for improvement.
- High cosine similarity did not necessarily correspond to high perceptual speech quality.

### Limitations

- Speaker similarity evaluation uses OpenVoice's internal speaker encoder rather than an independent verification model.
- Cosine similarity is not a measure of classification accuracy.
- Subjective observations are based on a single listener.
- Evaluation is limited to four dataset speakers and a fixed synthesis configuration.
- Speech naturalness, pronunciation and prosody require further improvement.
- Google Colab runtime resets require environment reinitialization.

### Dataset and Model References

- CMU ARCTIC: http://festvox.org/cmu_arctic/
- OpenVoice: https://github.com/myshell-ai/OpenVoice
- MeloTTS: https://github.com/myshell-ai/MeloTTS

### Next Steps — Week 3

- Develop an interactive voice cloning web interface.
- Integrate reusable inference functions into the application.
- Display waveforms and Mel-spectrograms.
- Improve speech naturalness and reference audio preprocessing.
- Explore alternative synthesis configurations and independent evaluation methods.
- Maintain responsible voice cloning practices and watermarking.

## Week 3 — Voice Cloning & Speech Synthesis Studio

### Day 1 — Web Application Development

- Developed an interactive Gradio-based voice cloning application.
- Integrated OpenVoice V2 and MeloTTS using reusable inference functions.
- Implemented one-time model initialization for repeated inference requests.
- Added reference audio upload, custom text input, base speaker selection and speaking speed control.
- Implemented generated audio playback and download.
- Integrated speaker cosine similarity and inference time reporting.
- Added password authentication and voice usage consent validation.
- Implemented temporary output storage and unique filenames.
- Added handling for generated audio that is too short for similarity evaluation.
- Resolved application startup, audio upload, Matplotlib backend and playback issues.

### Initial Application Test

| Metric | Result |
|---|---:|
| Reference vs Base Similarity | 0.1278 |
| Reference vs Cloned Similarity | 0.8593 |
| Similarity Improvement | +0.7315 |
| CPU Inference Time | 101.46 s |

### Current Limitations

- Microphone recording is temporarily disabled.
- CPU inference is significantly slower than GPU inference.
- Speaker similarity uses OpenVoice's internal encoder.
- The application currently runs through a temporary, password-protected Gradio share link.

### Day 2 — Audio Visualization and Acoustic Analysis

- Implemented waveform comparison between reference and generated audio.
- Integrated Mel-spectrogram visualization using Librosa and Matplotlib.
- Implemented acoustic feature extraction:
  - Audio duration
  - Median fundamental frequency using pYIN
  - RMS amplitude
  - Spectral centroid
  - Original sample rate
- Standardized audio analysis at 22,050 Hz.
- Integrated dedicated visualization and acoustic metrics tabs into the Gradio interface.
- Implemented error handling to preserve generated speech when audio analysis fails.
- Improved application layout and verified all visualization components.

### Observations

Acoustic measurements provide additional insights into the characteristics of reference and generated speech. Differences in pitch, amplitude and spectral properties do not independently establish voice cloning accuracy, particularly when recordings contain different spoken content.

### Next Steps

- Reference audio preprocessing.
- Silence trimming and noise reduction.
- Audio normalization.
- Speech naturalness improvement.
### Day 3 — Audio Preprocessing and Noise Reduction

#### Implementation

- Implemented an optional reference audio preprocessing pipeline.
- Standardized reference audio to mono at 22,050 Hz.
- Integrated fourth-order Butterworth high-pass filtering with a 70 Hz cutoff.
- Implemented silence trimming and peak amplitude normalization.
- Integrated non-stationary spectral noise reduction using NoiseReduce.
- Added configurable preprocessing controls to the Gradio interface.
- Added a dedicated preprocessing comparison tab featuring:
  - Preprocessed reference audio playback.
  - Original and processed waveform comparison.
  - Duration, RMS amplitude and peak amplitude measurements.
- Verified preprocessing integration and existing application functionality.

#### Experimental Results

| Configuration | Cosine Similarity | Inference Time (s) |
|---|---:|---:|
| No preprocessing | 0.7803 | 2.01 |
| Basic preprocessing | 0.7940 | 4.55 |
| Full preprocessing with noise reduction | 0.7850 | 1.52 |

#### Observations

- Basic preprocessing achieved the highest observed cosine similarity, with an absolute increase of 0.0137 over the baseline.
- Full preprocessing produced a more bass-heavy voice in subjective listening.
- Noise reduction remains optional to avoid unnecessary removal of useful speech characteristics.

#### Evaluation Limitations

- Speaker similarity was measured against the effective conditioning reference, which differs across configurations.
- Each configuration was tested once.
- Inference times exclude preprocessing and acoustic analysis.
- Further evaluation against a fixed reference recording is required before establishing quality improvements.

#### Next Steps

- Improve speech naturalness.
- Evaluate base speaker and speaking speed configurations.
- Implement consistent speaker similarity evaluation.