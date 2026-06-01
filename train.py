"""
Train audio quality classifier (Random Forest + SVM).
Splits long audio files into segments to create training samples.
"""
import os
import sys
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import librosa

sys.path.insert(0, str(Path(__file__).parent))
from utils.features import extract_features, extract_mfcc

DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

SEGMENT_DURATION = 5  # seconds per segment
LABEL_MAP = {"standard": 0, "dialect": 1, "noisy": 2}
LABELS = ["Standard", "Dialect", "Noisy"]


def split_audio(filepath, segment_sec=SEGMENT_DURATION):
    """Split a long audio file into fixed-duration segments."""
    try:
        y, sr = librosa.load(filepath, sr=None, mono=True)
    except Exception as e:
        print(f"    librosa load error: {e}")
        return []

    segment_samples = segment_sec * sr
    segments = []
    for start in range(0, len(y), segment_samples):
        end = min(start + segment_samples, len(y))
        seg = y[start:end]
        if len(seg) < sr * 1.5:  # Skip segments shorter than 1.5s
            continue
        segments.append((seg, sr))
    return segments


def extract_features_from_segment(y, sr, n_mfcc=13):
    """Extract features from audio array directly (no file I/O)."""
    import librosa
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc.T, axis=0)

    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y))
    rms_energy = np.mean(librosa.feature.rms(y=y))

    return np.concatenate([mfcc_mean, [
        spectral_centroid, spectral_bandwidth, zero_crossing_rate, rms_energy
    ]])


def main():
    print("=" * 60)
    print("Audio Quality Classifier Training")
    print("=" * 60)

    X, y = [], []

    for label_name, label_idx in LABEL_MAP.items():
        folder = DATA_DIR / label_name
        if not folder.exists():
            print(f"WARNING: {folder} not found, skipping...")
            continue

        files = list(folder.glob("*"))
        print(f"\n[{label_name.upper()}] {len(files)} file(s) in {folder}")

        for fpath in files:
            if not fpath.suffix.lower() in [".wav", ".mp3", ".m4a", ".ogg", ".flac"]:
                continue

            try:
                segments = split_audio(str(fpath))
                print(f"  {fpath.name}: split into {len(segments)} segments")

                for seg_y, sr in segments:
                    feats = extract_features_from_segment(seg_y, sr)
                    X.append(feats)
                    y.append(label_idx)
            except Exception as e:
                print(f"  ERROR processing {fpath.name}: {e}")

    if len(X) < 2:
        print(f"\nERROR: Only {len(X)} samples. Need at least 2 to train.")
        print("Add more audio files to data/standard/, data/dialect/, data/noisy/")
        sys.exit(1)

    # Get actual classes present
    unique_classes = sorted(set(y))
    actual_labels = [LABELS[u] for u in unique_classes]
    print(f"Classes present: {actual_labels}")

    if len(unique_classes) < 2:
        print("\nWARNING: Only 1 class present. Training a minimal model for demo.")
        # Train on what we have, will predict everything as this class

    X = np.array(X)
    y = np.array(y)

    print(f"\n{'=' * 60}")
    print(f"Total samples: {len(X)}")
    unique, counts = np.unique(y, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  {LABELS[u]}: {c} samples")
    print(f"Feature dimensions: {X.shape[1]} (13 MFCC + 4 spectral)")

    # Split (use stratify only if multiple classes)
    stratify_param = y if len(unique_classes) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=stratify_param
    )

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ============================================================
    # Random Forest
    # ============================================================
    print(f"\n{'=' * 60}")
    print("Random Forest Classifier")
    print("=" * 60)

    rf = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, class_weight="balanced"
    )
    rf.fit(X_train_scaled, y_train)
    rf_score = rf.score(X_test_scaled, y_test)
    rf_cv = cross_val_score(rf, X_train_scaled, y_train, cv=min(3, len(X_train) // 3)).mean()

    print(f"Test accuracy: {rf_score:.2%}")
    if len(unique_classes) >= 2:
        print(f"CV accuracy (mean): {rf_cv:.2%}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, rf.predict(X_test_scaled), target_names=actual_labels, zero_division=0))

    # ============================================================
    # SVM
    # ============================================================
    print(f"\n{'=' * 60}")
    print("SVM Classifier")
    print("=" * 60)

    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    svm.fit(X_train_scaled, y_train)
    svm_score = svm.score(X_test_scaled, y_test)
    svm_cv = cross_val_score(svm, X_train_scaled, y_train, cv=min(3, len(X_train) // 3)).mean()

    print(f"Test accuracy: {svm_score:.2%}")
    if len(unique_classes) >= 2:
        print(f"CV accuracy (mean): {svm_cv:.2%}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, svm.predict(X_test_scaled), target_names=actual_labels, zero_division=0))

    # ============================================================
    # Save best model
    # ============================================================
    best = "RF" if rf_score >= svm_score else "SVM"
    best_model = rf if best == "RF" else svm

    joblib.dump(best_model, MODEL_DIR / "audio_classifier.joblib")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    # Save label order used during training
    joblib.dump(actual_labels, MODEL_DIR / "labels.joblib")

    print(f"\n{'=' * 60}")
    print(f"Saved {best} model to models/audio_classifier.joblib")
    print(f"Saved scaler to models/scaler.joblib")
    print(f"Trained with classes: {actual_labels}")
    print("=" * 60)


if __name__ == "__main__":
    main()
