import librosa
import numpy as np

def extract_features(file_path):
    """
    Extracts features as shown in the app flow image:
    Acoustic features -> MFCC features & MS (Mel Spectrogram) features.
    """
    try:
        # Load audio
        y, sr = librosa.load(file_path)
        
        # 1. MFCC Features
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        
        # 2. MS (Mel Spectrogram) Features
        # Using power_to_db to get decibel values, then mean across time
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr)
        ms_features = np.mean(librosa.power_to_db(mel_spec), axis=1)
        
        # 3. Additional features for better performance (Chroma, etc.)
        stft = np.abs(librosa.stft(y))
        chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)
        contrast = np.mean(librosa.feature.spectral_contrast(S=stft, sr=sr).T, axis=0)
        
        # Concatenate into one feature vector
        return np.hstack([mfccs, ms_features, chroma, contrast])
        
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return None

# Label parsing functions
def get_label_ravdess(filename):
    # Format: 03-01-01-01-01-01-01.wav
    parts = filename.split('-')
    if len(parts) >= 3:
        emotion_code = parts[2]
        # Mapping to match the image's decision classes
        # '03' is happy -> joy
        mapping = {
            '01': 'neutral',
            '02': 'neutral', # calm -> neutral
            '03': 'joy',
            '04': 'sadness',
            '05': 'anger',
            '06': 'fear',
            '07': 'disgust',
            '08': 'surprise'
        }
        return mapping.get(emotion_code)
    return None

def get_label_crema(filename):
    parts = filename.split('_')
    if len(parts) >= 3:
        mapping = {
            'SAD': 'sadness',
            'ANG': 'anger',
            'DIS': 'disgust',
            'FEA': 'fear',
            'HAP': 'joy',
            'NEU': 'neutral'
        }
        return mapping.get(parts[2])
    return None

def get_label_tess(filename):
    fn = filename.lower()
    if 'angry' in fn: return 'anger'
    if 'disgust' in fn: return 'disgust'
    if 'fear' in fn: return 'fear'
    if 'happy' in fn: return 'joy'
    if 'neutral' in fn: return 'neutral'
    if 'surprise' in fn or 'ps' in fn: return 'surprise'
    if 'sad' in fn: return 'sadness'
    return None

def get_label_savee(filename):
    fn = filename.lower()
    if fn.startswith('a'): return 'anger'
    if fn.startswith('d'): return 'disgust'
    if fn.startswith('f'): return 'fear'
    if fn.startswith('h'): return 'joy'
    if fn.startswith('n'): return 'neutral'
    if fn.startswith('sa'): return 'sadness'
    if fn.startswith('su'): return 'surprise'
    return None
