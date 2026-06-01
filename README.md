# Audio QA & Human-in-the-Loop Annotation Dashboard

AI-powered audio transcription + ML quality assessment + human correction tool.

Built for Grok AI Tutor application.

## Stack

- **ASR**: OpenAI Whisper (base)
- **ML**: Random Forest / SVM (scikit-learn) — MFCC feature extraction
- **Audio**: librosa (waveform, mel spectrogram, spectral features)
- **UI**: Streamlit
- **Export**: RLHF-ready JSON

## Quick Start

```bash
pip install -r requirements.txt
python train.py          # Train the ML classifier
streamlit run app.py
```

## Features

- Upload audio → Whisper transcription with word-level confidence
- Waveform + mel spectrogram visualization
- ML classifier predicts audio type (Standard / Dialect / Noisy)
- Quick Tags for disfluency annotation
- Dialect selector (Mandarin, Sichuanese, Cantonese, etc.)
- RLHF JSON export format

## Project Structure

```
├── app.py              # Streamlit dashboard
├── train.py            # ML training script
├── utils/
│   ├── features.py     # Audio feature extraction
│   ├── whisper_utils.py
│   └── classifier.py   # Model inference
└── requirements.txt
```
