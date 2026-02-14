import os
import sys
import tempfile
from pathlib import Path

import joblib
import librosa
from fastapi import UploadFile

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Load classical SVM inference stack.
try:
    MODEL = joblib.load(os.path.join(BASE_DIR, "ml_model", "model.joblib"))
    SCALER = joblib.load(os.path.join(BASE_DIR, "ml_model", "scaler.joblib"))
    from ml_model.preprocess import extract_features

    MODEL_READY = True
    LOAD_ERROR = None
except Exception as e:
    MODEL = None
    SCALER = None
    MODEL_READY = False
    LOAD_ERROR = str(e)

# Load deep-learning inference stack.
try:
    from models.inference import (
        ModelNotReadyError,
        get_model_runtime_details,
        predict_emotion_from_bytes,
    )

    DL_IMPORT_READY = True
    DL_IMPORT_ERROR = None
except Exception as e:
    DL_IMPORT_READY = False
    DL_IMPORT_ERROR = str(e)

    class ModelNotReadyError(RuntimeError):
        pass

    def predict_emotion_from_bytes(*_args, **_kwargs):
        raise ModelNotReadyError("Deep model inference module is unavailable.")

    def get_model_runtime_details():
        raise ModelNotReadyError("Deep model metadata is unavailable.")

# Import spectrogram generator
try:
    from .spectrogram import generate_spectrogram_base64

    SPECTROGRAM_READY = True
except Exception:
    SPECTROGRAM_READY = False

EMOTION_LABELS = ["neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise"]
EMOTION_COLORS = {
    "neutral": "#8B8B8B",
    "calm": "#64748b",
    "joy": "#FFD700",
    "happy": "#10b981",
    "sad": "#4169E1",
    "sadness": "#4169E1",
    "anger": "#FF4500",
    "angry": "#ef4444",
    "fear": "#9932CC",
    "fearful": "#f59e0b",
    "disgust": "#228B22",
    "disgusted": "#8b5cf6",
    "surprise": "#FF1493",
    "surprised": "#f43f5e",
    "unknown": "#808080",
}

DEFAULT_PIPELINE_CLASSIFIERS = [
    {"name": "CNN Spectrogram", "kind": "cnn"},
    {"name": "SVM (MFCC + MS)", "kind": "svm"},
    {"name": "Logistic Regression + RFE", "kind": "lr_rfe"},
    {"name": "RNN", "kind": "rnn"},
]


def _error_response(message: str):
    return {
        "error": message,
        "emotion": "unknown",
        "confidence": 0.0,
        "probabilities": {},
        "color": EMOTION_COLORS["unknown"],
        "spectrogram": None,
        "inference_mode": "unavailable",
        "audio_summary": {},
        "model_details": {},
        "workflow": {},
    }


def _class_to_label(class_id):
    try:
        idx = int(class_id)
        if 0 <= idx < len(EMOTION_LABELS):
            return EMOTION_LABELS[idx]
    except (TypeError, ValueError):
        pass

    normalized = str(class_id).strip().lower()
    return normalized or "unknown"


def _normalize_probabilities(probabilities):
    normalized = {}
    for name, value in probabilities.items():
        key = str(name).strip().lower()
        normalized[key] = float(value)
    total = sum(normalized.values())
    if total > 0:
        normalized = {k: v / total for k, v in normalized.items()}
    return normalized


def _build_audio_summary(tmp_path: str, filename: str, audio_bytes: bytes):
    summary = {
        "file_name": filename or "uploaded_audio",
        "file_size_kb": round(len(audio_bytes) / 1024, 2),
    }
    try:
        y, sr = librosa.load(tmp_path, sr=None, mono=True)
        summary["sample_rate_hz"] = int(sr)
        summary["duration_sec"] = round(float(librosa.get_duration(y=y, sr=sr)), 3)
        summary["num_samples"] = int(len(y))
    except Exception:
        pass
    return summary


def _build_model_details(
    inference_mode: str,
    feature_vector_size: int | None = None,
    runtime_info=None,
    fallback_note: str | None = None,
):
    if inference_mode == "cnn":
        details = {
            "name": "CNN_Spectrogram_Enhanced",
            "family": "Deep Learning",
            "framework": "TensorFlow/Keras",
            "input_representation": "128x128x1 Mel Spectrogram Tensor",
            "feature_blocks": [
                "Conv2D + BatchNorm (3 blocks)",
                "GlobalAveragePooling",
                "Dense layers with Dropout + L2",
            ],
            "feature_selection": "Implicit via convolutional filters (no explicit LR-RFE stage at inference)",
        }
        if runtime_info:
            details["runtime"] = runtime_info
        return details

    details = {
        "name": "SVM_MFCC_MS_Classifier",
        "family": "Classical ML",
        "framework": "scikit-learn",
        "input_representation": "Hand-crafted acoustic vector",
        "feature_groups": {
            "mfcc": 40,
            "mel_spectrogram": 128,
            "chroma": 12,
            "spectral_contrast": 7,
        },
        "feature_selection": "StandardScaler normalization + model decision boundary (explicit LR-RFE not active in this model file)",
    }
    if feature_vector_size is not None:
        details["feature_vector_size"] = int(feature_vector_size)
    if fallback_note:
        details["fallback_reason"] = fallback_note
    return details


def _build_workflow(
    emotion: str,
    confidence: float,
    probabilities,
    inference_mode: str,
    audio_summary,
    dl_available: bool,
    svm_available: bool,
):
    classifiers = []
    for classifier in DEFAULT_PIPELINE_CLASSIFIERS:
        name = classifier["name"]
        kind = classifier["kind"]

        if kind == "cnn":
            if inference_mode == "cnn":
                status = "active"
            else:
                status = "available" if dl_available else "unavailable"
        elif kind == "svm":
            if inference_mode == "svm":
                status = "active"
            else:
                status = "available" if svm_available else "unavailable"
        else:
            status = "planned"

        classifiers.append({"name": name, "status": status})

    top_predictions = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[:3]
    top_predictions = [
        {
            "rank": idx + 1,
            "emotion": name,
            "confidence": round(float(score), 4),
            "confidence_percent": round(float(score) * 100, 2),
        }
        for idx, (name, score) in enumerate(top_predictions)
    ]

    if inference_mode == "svm":
        feature_selection_status = "completed"
        feature_selection_method = (
            "StandardScaler normalization (explicit LR-RFE is not enabled in the current SVM artifact)"
        )
    elif inference_mode == "cnn":
        feature_selection_status = "implicit"
        feature_selection_method = "Learned hierarchical filters inside CNN layers"
    else:
        feature_selection_status = "pending"
        feature_selection_method = "No active model path"

    if inference_mode == "cnn":
        active_classifier = "CNN Spectrogram"
    elif inference_mode == "svm":
        active_classifier = "SVM (MFCC + MS)"
    else:
        active_classifier = "Unavailable"

    return {
        "pipeline_name": "Speech Emotion Workflow",
        "stages": [
            {
                "id": "speech_segment",
                "label": "Speech Segment",
                "status": "completed",
                "details": {
                    "duration_sec": audio_summary.get("duration_sec", "unknown"),
                    "sample_rate_hz": audio_summary.get("sample_rate_hz", "unknown"),
                    "file_size_kb": audio_summary.get("file_size_kb", "unknown"),
                },
            },
            {
                "id": "acoustic_feature_extraction",
                "label": "Acoustic Features Extraction",
                "status": "completed",
                "details": {
                    "primary_features": "MFCC + Mel Spectrogram",
                    "inference_mode": inference_mode.upper(),
                    "notes": "Classical path uses MFCC/MS/chroma/contrast. CNN path uses spectrogram tensors.",
                },
            },
            {
                "id": "feature_selection",
                "label": "Feature Selection",
                "status": feature_selection_status,
                "details": {
                    "method": feature_selection_method,
                    "diagram_alignment": "LR-RFE is represented as optional/planned for classical feature pipelines.",
                },
            },
            {
                "id": "classification",
                "label": "Classification",
                "status": "completed",
                "details": {
                    "active_classifier": active_classifier,
                    "candidate_classifiers": classifiers,
                },
            },
            {
                "id": "decision",
                "label": "Decision",
                "status": "completed",
                "details": {
                    "emotion": emotion,
                    "confidence_percent": round(confidence * 100, 2),
                    "top_predictions": top_predictions,
                },
            },
        ],
        "decision": {
            "emotion": emotion,
            "confidence": round(confidence, 4),
            "top_predictions": top_predictions,
        },
        "candidate_classifiers": classifiers,
    }


async def predict_emotion(file: UploadFile):
    """
    Inference endpoint with workflow metadata:
      Speech segment -> Acoustic feature extraction -> Feature selection -> Classification -> Decision.
    """
    try:
        audio_bytes = await file.read()
        if not audio_bytes:
            return _error_response("Uploaded file is empty")

        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            file_name = file.filename or "uploaded_audio.wav"
            audio_summary = _build_audio_summary(tmp_path, file_name, audio_bytes)

            spectrogram_url = None
            if SPECTROGRAM_READY:
                try:
                    spectrogram_base64 = generate_spectrogram_base64(audio_bytes)
                    spectrogram_url = f"data:image/png;base64,{spectrogram_base64}"
                except Exception:
                    spectrogram_url = None

            inference_mode = "unavailable"
            emotion = "unknown"
            confidence = 0.0
            probabilities = {}
            model_details = {}
            dl_failure_reason = None

            # 1) Prefer deep-learning inference when available.
            if DL_IMPORT_READY:
                try:
                    dl_result = predict_emotion_from_bytes(audio_bytes, file_name)
                    dl_runtime = get_model_runtime_details()
                    inference_mode = "cnn"
                    emotion = str(dl_result.get("emotion", "unknown")).lower()
                    confidence = float(dl_result.get("confidence", 0.0))
                    probabilities = _normalize_probabilities(dl_result.get("probabilities", {}))
                    model_details = _build_model_details(
                        inference_mode="cnn",
                        runtime_info=dl_runtime,
                    )
                except ModelNotReadyError as exc:
                    dl_failure_reason = str(exc)
                except Exception as exc:
                    dl_failure_reason = f"Deep model inference failed: {str(exc)}"
            else:
                dl_failure_reason = f"Deep model import unavailable: {DL_IMPORT_ERROR}"

            # 2) Fallback to SVM if deep-learning model is unavailable.
            if inference_mode != "cnn":
                if not MODEL_READY:
                    return _error_response(
                        f"No active model. DL unavailable ({dl_failure_reason}); SVM unavailable ({LOAD_ERROR})."
                    )

                features = extract_features(tmp_path)
                if features is None:
                    return _error_response("Failed to extract acoustic features")

                features_scaled = SCALER.transform([features])
                predicted_class = MODEL.predict(features_scaled)[0]
                probabilities_raw = MODEL.predict_proba(features_scaled)[0]
                classes = list(getattr(MODEL, "classes_", range(len(probabilities_raw))))

                raw_probabilities = {}
                for class_id, score in zip(classes, probabilities_raw):
                    raw_probabilities[_class_to_label(class_id)] = float(score)

                probabilities = _normalize_probabilities(raw_probabilities)
                emotion = _class_to_label(predicted_class)
                confidence = float(probabilities.get(emotion, max(probabilities.values(), default=0.0)))
                inference_mode = "svm"
                model_details = _build_model_details(
                    inference_mode="svm",
                    feature_vector_size=len(features),
                    fallback_note=dl_failure_reason,
                )

            workflow = _build_workflow(
                emotion=emotion,
                confidence=confidence,
                probabilities=probabilities,
                inference_mode=inference_mode,
                audio_summary=audio_summary,
                dl_available=DL_IMPORT_READY and not dl_failure_reason,
                svm_available=MODEL_READY,
            )

            return {
                "emotion": emotion,
                "confidence": round(confidence, 4),
                "probabilities": probabilities,
                "color": EMOTION_COLORS.get(emotion, EMOTION_COLORS["unknown"]),
                "spectrogram": spectrogram_url,
                "inference_mode": inference_mode,
                "audio_summary": audio_summary,
                "model_details": model_details,
                "workflow": workflow,
            }
        finally:
            os.unlink(tmp_path)
    except Exception as exc:  # noqa: BLE001
        return _error_response(f"Prediction failed: {str(exc)}")
