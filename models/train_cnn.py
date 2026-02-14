import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from tensorflow.keras.utils import to_categorical

from cnn_spectrogram import create_cnn_model
from preprocess_dl import collect_dataset

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "model.keras"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"

LOG_DIR.mkdir(exist_ok=True)
MODEL_PATH.parent.mkdir(exist_ok=True)


def train_cnn(epochs=50, batch_size=32, test_size=0.2, random_state=42):
    """Train CNN model on preprocessed spectrograms."""
    print("Loading dataset...")
    X, y = collect_dataset(str(DATA_DIR), str(PROCESSED_DIR), use_cache=True)
    
    # Get unique classes
    unique_classes = sorted(list(set(y)))
    num_classes = len(unique_classes)
    
    # Convert labels to numeric
    y_numeric = np.array([unique_classes.index(label) for label in y])
    
    print(f"Dataset shape: X={X.shape}, y={y_numeric.shape}")
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {unique_classes}")

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_numeric,
        test_size=test_size,
        random_state=random_state,
        stratify=y_numeric,
    )
    
    # Convert to categorical
    y_train_cat = to_categorical(y_train, num_classes=num_classes)
    y_test_cat = to_categorical(y_test, num_classes=num_classes)

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Create model
    model = create_cnn_model(input_shape=X_train.shape[1:], num_classes=num_classes)

    # Callbacks
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        ModelCheckpoint(filepath=str(MODEL_PATH), monitor="val_accuracy", save_best_only=True),
        TensorBoard(log_dir=str(LOG_DIR), histogram_freq=1),
    ]

    # Train
    print("Starting training...")
    history = model.fit(
        X_train,
        y_train_cat,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluate
    print("Evaluating on test set...")
    loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {acc:.4f}")

    # Save model
    model.save(str(MODEL_PATH))
    print(f"Saved model: {MODEL_PATH}")

    # Save classes mapping
    classes_file = BASE_DIR / "models" / "classes.npy"
    np.save(str(classes_file), unique_classes)
    print(f"Saved classes: {classes_file}")

    return history.history, float(acc)


if __name__ == "__main__":
    epochs = int(os.getenv("EPOCHS", "50"))
    batch_size = int(os.getenv("BATCH_SIZE", "32"))
    print(f"Training with epochs={epochs}, batch_size={batch_size}")
    train_cnn(epochs=epochs, batch_size=batch_size)
