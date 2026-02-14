import os


def get_model_path():
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "model.keras")


def get_classes_path():
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed", "classes.npy")


def get_processed_cache_dir():
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed")


def get_legacy_model_path():
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "ml_model", "model.joblib")
