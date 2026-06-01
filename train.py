"""
Train audio quality classifier (Random Forest + SVM).

Two modes:
  python train.py              → train on local data/ files
  python train.py --streaming  → stream Common Voice Chinese from Hugging Face (no download)
"""
import os, sys, hashlib
import numpy as np
import joblib
import librosa
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report

DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)
LABEL_MAP = {"standard": 0, "dialect": 1, "noisy": 2}
LABELS = ["Standard", "Dialect", "Noisy"]


def extract_features_from_segment(y, sr, n_mfcc=13):
    """Extract 17-dim features from a numpy audio segment."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc.T, axis=0)
    return np.concatenate([mfcc_mean, [
        np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
        np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
        np.mean(librosa.feature.zero_crossing_rate(y)),
        np.mean(librosa.feature.rms(y=y)),
    ]])


def load_local_data():
    """Load and segment local audio files from data/."""
    X, y = [], []
    for label_name, label_idx in LABEL_MAP.items():
        folder = DATA_DIR / label_name
        if not folder.exists():
            continue
        for fpath in folder.glob("*"):
            if fpath.suffix.lower() not in [".wav", ".mp3", ".m4a", ".ogg", ".flac"]:
                continue
            try:
                audio, sr = librosa.load(str(fpath), sr=None, mono=True)
            except Exception as e:
                print(f"  WARN: {fpath.name} — {e}")
                continue
            chunk_len = 5 * sr
            for start in range(0, len(audio), chunk_len):
                chunk = audio[start:start + chunk_len]
                if len(chunk) < sr * 1.5:
                    continue
                X.append(extract_features_from_segment(chunk.astype(np.float32), sr))
                y.append(label_idx)
            print(f"  [{label_name}] {fpath.name}: {len(audio)//chunk_len + 1} segments")
    return np.array(X), np.array(y) if X else (None, None)


def load_streaming_data(max_samples=500):
    """
    Stream Common Voice Chinese from Hugging Face — zero local disk usage.
    Simulates quality labels from acoustic features.
    """
    from datasets import load_dataset, Audio

    print(f"Streaming from Hugging Face (target: {max_samples} samples)...")
    print("This may take a few minutes on first run.\n")

    ds = None
    attempts = [
        ("google/fleurs", "cmn_hans_cn"),
        ("PolyAI/minds14", "en-US"),
        ("mozilla-foundation/common_voice_17_0", "zh-CN"),
    ]
    for name, config in attempts:
        try:
            ds = load_dataset(name, config, split="train", streaming=True,
                              trust_remote_code=False)
            # Disable audio decoding — we decode manually with librosa
            ds = ds.cast_column("audio", Audio(decode=False, sampling_rate=16000))
            print(f"  Using: {name} ({config})")
            break
        except Exception as e:
            print(f"  Tried {name}: {str(e)[:80]}")
            continue

    if ds is None:
        print("ERROR: Could not load any dataset.")
        return None, None

    import io
    import soundfile as sf

    X, y, count = [], [], 0
    for sample in ds:
        if count >= max_samples:
            break
        try:
            audio = sample.get("audio", {})
            arr = audio.get("array")
            sr = audio.get("sampling_rate", 16000)

            if arr is None:
                path = audio.get("path")
                if path:
                    try:
                        arr, sr = librosa.load(path, sr=16000, mono=True)
                    except Exception:
                        continue
                else:
                    raw_bytes = audio.get("bytes")
                    if raw_bytes:
                        try:
                            arr, sr = sf.read(io.BytesIO(raw_bytes))
                            if len(arr.shape) > 1:
                                arr = arr.mean(axis=1)
                            sr = sr or 16000
                        except Exception:
                            continue
                    else:
                        continue

            if arr is None or len(arr) < sr * 1.5:
                continue
            if len(arr.shape) > 1:
                arr = arr.mean(axis=1)

            chunk = arr[:min(len(arr), 5 * sr)].astype(np.float32)
            if len(chunk) < sr * 1.5:
                continue

            X.append(extract_features_from_segment(chunk, sr))

            # Simulate label from acoustic features (proof-of-concept)
            rms = np.mean(librosa.feature.rms(y=chunk))
            centroid = np.mean(librosa.feature.spectral_centroid(y=chunk, sr=sr))
            if rms < 0.02:
                y.append(2)       # Noisy
            elif centroid > 2500:
                y.append(1)       # Dialect-like
            else:
                y.append(0)       # Standard

            count += 1
            if count % 100 == 0:
                unique, cnts = np.unique(y, return_counts=True)
                dist = {LABELS[u]: c for u, c in zip(unique, cnts)}
                print(f"  [{count}/{max_samples}] distribution: {dist}")

        except Exception:
            continue

    print(f"\n  Done: {count} samples streamed")
    return np.array(X), np.array(y) if X else (None, None)


def train_and_save(X, y):
    """Train RF + SVM, save the best model."""
    unique_classes = sorted(set(y))
    actual_labels = [LABELS[u] for u in unique_classes]

    print(f"\n{'=' * 60}")
    print(f"Total samples: {len(X)}")
    for u, c in zip(*np.unique(y, return_counts=True)):
        print(f"  {LABELS[u]}: {c} samples")
    print(f"Feature dimensions: {X.shape[1]} (13 MFCC + 4 spectral)")

    stratify_param = y if len(unique_classes) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=stratify_param)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # --- Random Forest ---
    print(f"\n{'=' * 60}")
    print("Random Forest Classifier")
    print("=" * 60)
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight="balanced")
    rf.fit(X_train_s, y_train)
    rf_score = rf.score(X_test_s, y_test)
    print(f"Test accuracy: {rf_score:.2%}")
    if len(unique_classes) >= 2:
        cv = cross_val_score(rf, X_train_s, y_train, cv=min(3, len(X_train)//3)).mean()
        print(f"CV accuracy (mean): {cv:.2%}")
    print(f"\n{classification_report(y_test, rf.predict(X_test_s), target_names=actual_labels, zero_division=0)}")

    # --- SVM ---
    print(f"\n{'=' * 60}")
    print("SVM Classifier")
    print("=" * 60)
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    svm.fit(X_train_s, y_train)
    svm_score = svm.score(X_test_s, y_test)
    print(f"Test accuracy: {svm_score:.2%}")
    if len(unique_classes) >= 2:
        cv = cross_val_score(svm, X_train_s, y_train, cv=min(3, len(X_train)//3)).mean()
        print(f"CV accuracy (mean): {cv:.2%}")
    print(f"\n{classification_report(y_test, svm.predict(X_test_s), target_names=actual_labels, zero_division=0)}")

    # --- Save best ---
    best = "RF" if rf_score >= svm_score else "SVM"
    best_model = rf if best == "RF" else svm
    joblib.dump(best_model, MODEL_DIR / "audio_classifier.joblib")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump(actual_labels, MODEL_DIR / "labels.joblib")

    print(f"\n{'=' * 60}")
    print(f"Saved {best} model to models/audio_classifier.joblib")
    print(f"Saved scaler to models/scaler.joblib")
    print(f"Trained with classes: {actual_labels}")
    print("=" * 60)


def main():
    use_streaming = "--streaming" in sys.argv

    print("=" * 60)
    print("Audio Quality Classifier Training")
    print("=" * 60)

    if use_streaming:
        print("\nMode: Hugging Face Streaming\n")
        X, y = load_streaming_data(500)
        if X is None or len(X) < 2:
            print("\nStreaming failed or returned too few samples.")
            print("Falling back to local data...\n")
            X, y = load_local_data()
    else:
        print("\nMode: Local Data\n")
        X, y = load_local_data()

    if X is None or len(X) < 2:
        print(f"\nERROR: Only {len(X) if X is not None else 0} samples.")
        print("Add audio files to data/standard/, data/dialect/, data/noisy/")
        print("Or run with --streaming to use Hugging Face data.")
        sys.exit(1)

    train_and_save(X, y)


if __name__ == "__main__":
    main()
