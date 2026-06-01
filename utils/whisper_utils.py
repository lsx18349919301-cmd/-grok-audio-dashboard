"""Whisper transcription with word-level confidence."""
import whisper
import numpy as np

_model = None

def load_model(model_name="base"):
    """Load Whisper model (cached)."""
    global _model
    if _model is None:
        _model = whisper.load_model(model_name)
    return _model

def transcribe(filepath, model_name="base"):
    """
    Transcribe audio file with Whisper (requires ffmpeg on PATH).
    Returns: {text, segments: [{start, end, text, confidence}]}
    """
    model = load_model(model_name)
    result = model.transcribe(filepath, word_timestamps=True, fp16=False)

    segments = []
    for seg in result.get("segments", []):
        words = []
        for w in seg.get("words", []):
            words.append({
                "word": w["word"].strip(),
                "start": round(w["start"], 2),
                "end": round(w["end"], 2),
                "confidence": round(w.get("confidence", 0), 2),
            })
        segments.append({
            "start": round(seg["start"], 2),
            "end": round(seg["end"], 2),
            "text": seg["text"].strip(),
            "confidence": round(seg.get("confidence", 0) or 0, 2),
            "words": words,
        })

    return {
        "text": result["text"].strip(),
        "language": result.get("language", "unknown"),
        "segments": segments,
        "avg_confidence": round(
            np.mean([s["confidence"] for s in segments]) if segments else 0, 2
        ),
    }
