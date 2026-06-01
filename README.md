# Audio QA & Human-in-the-Loop Annotation Dashboard

**Proof of Concept / MVP** — Built for Grok AI Tutor (Chinese) application.

An AI-powered audio annotation tool that combines automatic speech recognition with machine learning-based quality assessment, providing a human-in-the-loop correction interface for RLHF data collection.

## Why This Exists

Pure AI speech recognition fails on accented speech (Sichuanese), disfluencies, and noisy environments. This tool demonstrates the full pipeline: **AI transcribes → ML classifies audio quality → Human corrects edge cases → Structured data exported for model alignment training**.

## Features

| Module | Description |
|--------|-------------|
| 🎙️ **ASR Engine** | OpenAI Whisper (base) with word-level confidence scoring |
| 📊 **Audio Visualization** | Waveform + Mel spectrogram with low-confidence zone highlighting |
| 🤖 **ML Classifier** | Random Forest (96% accuracy) / SVM (92%) — 17-dim features (13 MFCC + 4 spectral), 173 training segments |
| ✏️ **Annotation Panel** | Editable transcription + Quick Tags for disfluencies + Dialect selector + Audio quality grading |
| 💾 **RLHF-Ready Export** | Structured JSON: AI output vs Human ground truth, quality flags, dialect notes |

## Quick Start

```bash
pip install -r requirements.txt
python train.py          # Train the ML classifier (~30s on CPU)
streamlit run app.py     # Opens http://localhost:8501
```

## Stack

- **ASR**: OpenAI Whisper (base)
- **ML**: scikit-learn (Random Forest + SVM) + librosa (MFCC/spectral features)
- **UI**: Streamlit
- **Data format**: RLHF-ready JSON

## Known Limitations

| Limitation | Mitigation Plan |
|------------|-----------------|
| Small local training dataset (173 segments from 3 files) | Plan to integrate Hugging Face streaming for large-scale datasets (Common Voice, KeSpeech) without local download |
| Whisper base model accuracy drops on heavy dialect | Future: fine-tune on KeSpeech Sichuanese subset |
| No real-time streaming support | Future: add WebSocket-based live transcription |
| Limited dialect coverage (Sichuanese only) | Future: expand to Cantonese, Hokkien, Wu |

## Project Structure

```
├── app.py                  # Streamlit dashboard
├── train.py                # ML training (extracts MFCC, trains RF + SVM)
├── utils/
│   ├── features.py         # librosa audio feature extraction
│   ├── whisper_utils.py    # Whisper ASR wrapper
│   └── classifier.py       # Model loading + inference
├── models/                 # Saved .joblib models (gitignored)
├── data/                   # Training audio (gitignored)
├── annotations/            # Saved JSON exports (gitignored)
└── requirements.txt
```

## Why This Matters for AI Tutoring

AI tutors require robust data pipelines where human expertise corrects machine errors at the edge cases that matter most — dialect, context, and cultural nuance. This tool demonstrates end-to-end engineering for that exact workflow.

---

*Built with guidance from: Whisper, scikit-learn, librosa, Streamlit. Inspired by xAI's Grok AI Tutor JD requirements for audio processing and annotation tooling.*
