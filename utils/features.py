"""Audio feature extraction using librosa."""
import librosa
import numpy as np

def extract_mfcc(y, sr, n_mfcc=13):
    """Extract MFCC features from audio signal."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)

def extract_features(filepath, n_mfcc=13):
    """Extract all audio features from a file."""
    y, sr = librosa.load(filepath, sr=None)
    mfcc_mean = extract_mfcc(y, sr, n_mfcc)

    # Additional features
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y))
    rms_energy = np.mean(librosa.feature.rms(y=y))

    return {
        'mfcc': mfcc_mean,
        'spectral_centroid': spectral_centroid,
        'spectral_bandwidth': spectral_bandwidth,
        'zero_crossing_rate': zero_crossing_rate,
        'rms_energy': rms_energy,
        'duration': len(y) / sr,
        'sample_rate': sr,
    }

def get_waveform(filepath):
    """Load audio and return y, sr for visualization."""
    y, sr = librosa.load(filepath, sr=None)
    time = np.linspace(0, len(y) / sr, len(y))
    return y, sr, time

def get_mel_spectrogram(filepath):
    """Generate mel spectrogram for visualization."""
    y, sr = librosa.load(filepath, sr=None)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db, sr
