import librosa
import numpy as np


def extract_features(file_path):
    """
    Extracts audio features from voice recordings for Parkinson's Disease detection.

    Features extracted:
    - MFCC
    - Chroma
    - Mel Spectrogram
    - Spectral Contrast
    - Tonnetz
    - Zero Crossing Rate
    - RMS Energy
    """

    # Load audio
    audio, sr = librosa.load(file_path, sr=22050)


    features = []


    # MFCC
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    features.extend(np.mean(mfcc.T, axis=0))


    # Chroma
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    features.extend(np.mean(chroma.T, axis=0))


    # Mel Spectrogram
    mel = librosa.feature.melspectrogram(y=audio, sr=sr)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    features.extend(np.mean(mel_db.T, axis=0))


    # Spectral Contrast
    contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
    features.extend(np.mean(contrast.T, axis=0))


    # Tonnetz
    tonnetz = librosa.feature.tonnetz(
        y=librosa.effects.harmonic(audio),
        sr=sr
    )
    features.extend(np.mean(tonnetz.T, axis=0))


    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(audio)
    features.append(np.mean(zcr))


    # RMS Energy
    rms = librosa.feature.rms(y=audio)
    features.append(np.mean(rms))


    return np.array(features)