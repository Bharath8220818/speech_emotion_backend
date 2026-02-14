import json
import os
from functools import lru_cache

import numpy as np
from tensorflow import keras

try:
    from .preprocess_dl import audio_bytes_to_tensor
except ImportError:
    from preprocess_dl import audio_bytes_to_tensor

MODEL_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(MODEL_DIR, "model.keras")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.json")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.npy")
DEFAULT_LABELS = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgusted",
    "surprised",
]


class ModelNotReadyError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _load_model_and_labels():
    if not os.path.exists(MODEL_PATH):
        raise ModelNotReadyError(
            "Deep learning model not found. Train it with: python models/train_cnn.py"
        )

    model = keras.models.load_model(MODEL_PATH)

    labels = None
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            labels = json.load(f)
    elif os.path.exists(CLASSES_PATH):
        labels = np.load(CLASSES_PATH, allow_pickle=True).tolist()
    else:
        labels = DEFAULT_LABELS

    if not isinstance(labels, list) or not labels:
        raise ModelNotReadyError("Invalid labels.json")

    labels = [str(label) for label in labels]
    num_outputs = int(model.output_shape[-1])
    if len(labels) < num_outputs:
        labels = labels + [f"class_{idx}" for idx in range(len(labels), num_outputs)]
    elif len(labels) > num_outputs:
        labels = labels[:num_outputs]

    return model, labels


def predict_emotion_from_bytes(audio_bytes: bytes, filename: str = "audio.wav"):
    suffix = os.path.splitext(filename)[1] if filename else ".wav"
    tensor = audio_bytes_to_tensor(audio_bytes, suffix=suffix)
    batch = np.expand_dims(tensor, axis=0)

    model, labels = _load_model_and_labels()
    probs = model.predict(batch, verbose=0)[0]

    idx = int(np.argmax(probs))
    emotion = labels[idx]
    confidence = float(probs[idx])

    probabilities = {labels[i]: float(probs[i]) for i in range(len(labels))}

    return {
        "emotion": emotion,
        "confidence": confidence,
        "probabilities": probabilities,
    }


def get_model_runtime_details():
    model, labels = _load_model_and_labels()
    input_shape = model.input_shape
    if isinstance(input_shape, tuple):
        normalized_input_shape = [int(x) if x is not None else -1 for x in input_shape[1:]]
    else:
        normalized_input_shape = []

    return {
        "name": model.name or "CNN_Spectrogram_Enhanced",
        "framework": "TensorFlow/Keras",
        "input_shape": normalized_input_shape,
        "num_classes": len(labels),
        "labels": labels,
    }
