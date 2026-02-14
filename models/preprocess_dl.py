import argparse
import os
import tempfile
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm

TARGET_SR = 22050
DURATION = 3.0
N_MELS = 128
N_FRAMES = 128

RAVDESS_EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

CREMA_EMOTION_MAP = {
    "NEU": "neutral",
    "HAP": "happy",
    "SAD": "sad",
    "ANG": "angry",
    "FEA": "fearful",
    "DIS": "disgust",
}


def _fix_audio_length(y: np.ndarray, target_length: int) -> np.ndarray:
    if len(y) < target_length:
        return np.pad(y, (0, target_length - len(y)), mode="constant")
    return y[:target_length]


def _fix_mel_frames(mel_db: np.ndarray) -> np.ndarray:
    frames = mel_db.shape[1]
    if frames < N_FRAMES:
        pad_width = N_FRAMES - frames
        mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode="constant", constant_values=mel_db.min())
    elif frames > N_FRAMES:
        mel_db = mel_db[:, :N_FRAMES]
    return mel_db


def audio_to_spectrogram_tensor(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    target_len = int(TARGET_SR * DURATION)
    y = _fix_audio_length(y, target_len)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=N_MELS,
        n_fft=1024,
        hop_length=256,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = _fix_mel_frames(mel_db)

    mel_norm = (mel_db + 80.0) / 80.0
    mel_norm = np.clip(mel_norm, 0.0, 1.0).astype(np.float32)
    return mel_norm[..., np.newaxis]


def audio_file_to_tensor(file_path: str) -> np.ndarray:
    y, sr = librosa.load(file_path, sr=TARGET_SR, duration=DURATION)
    return audio_to_spectrogram_tensor(y, sr)


def audio_bytes_to_tensor(audio_bytes: bytes, suffix: str = ".wav") -> np.ndarray:
    tmp_path = None
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        tmp_path = tmp.name
    try:
        return audio_file_to_tensor(tmp_path)
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def get_label_ravdess(filename: str):
    stem = Path(filename).stem
    parts = stem.split("-")
    if len(parts) >= 3:
        return RAVDESS_EMOTION_MAP.get(parts[2])
    return None


def get_label_crema(filename: str):
    parts = Path(filename).stem.split("_")
    if len(parts) >= 3:
        return CREMA_EMOTION_MAP.get(parts[2])
    return None


def get_label_tess(filename: str):
    name = Path(filename).stem.lower()
    for emotion in ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "ps"]:
        if emotion in name:
            return "surprised" if emotion in {"surprise", "ps"} else emotion
    return None


def get_label_savee(filename: str):
    name = Path(filename).stem.lower()
    if name.startswith("sa"):
        return "sad"
    if name.startswith("su"):
        return "surprised"
    if name.startswith("a"):
        return "angry"
    if name.startswith("d"):
        return "disgust"
    if name.startswith("f"):
        return "fearful"
    if name.startswith("h"):
        return "happy"
    if name.startswith("n"):
        return "neutral"
    return None


def collect_dataset(data_dir: str, cache_dir: str = None, use_cache: bool = True):
    cache_x = None
    cache_y = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_x = os.path.join(cache_dir, "X_spectrograms.npy")
        cache_y = os.path.join(cache_dir, "y_labels.npy")

    if use_cache and cache_x and cache_y and os.path.exists(cache_x) and os.path.exists(cache_y):
        return np.load(cache_x), np.load(cache_y)

    dataset_parsers = {
        "Ravdess": get_label_ravdess,
        "Crema": get_label_crema,
        "Tess": get_label_tess,
        "Savee": get_label_savee,
    }

    x_data = []
    y_data = []

    for dataset_name, label_fn in dataset_parsers.items():
        root = os.path.join(data_dir, dataset_name)
        if not os.path.isdir(root):
            continue

        wav_files = []
        for base, _, files in os.walk(root):
            for file_name in files:
                if file_name.lower().endswith(".wav"):
                    wav_files.append(os.path.join(base, file_name))

        for wav_path in tqdm(wav_files, desc=f"Processing {dataset_name}"):
            label = label_fn(os.path.basename(wav_path))
            if not label:
                continue
            try:
                x_data.append(audio_file_to_tensor(wav_path))
                y_data.append(label)
            except Exception:
                continue

    if not x_data:
        raise RuntimeError("No training samples found in data directory")

    x_arr = np.array(x_data, dtype=np.float32)
    y_arr = np.array(y_data)

    if cache_x and cache_y:
        np.save(cache_x, x_arr)
        np.save(cache_y, y_arr)

    return x_arr, y_arr


def main():
    parser = argparse.ArgumentParser(description="Precompute spectrogram tensors")
    parser.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))
    parser.add_argument("--cache-dir", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed"))
    args = parser.parse_args()

    x_arr, y_arr = collect_dataset(args.data_dir, args.cache_dir, use_cache=False)
    print(f"Cached spectrograms: X={x_arr.shape}, y={y_arr.shape}")


if __name__ == "__main__":
    main()
