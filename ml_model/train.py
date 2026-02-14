import os
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# Import from preprocess
try:
    from .preprocess import (
        extract_features,
        get_label_ravdess,
        get_label_crema,
        get_label_tess,
        get_label_savee,
    )
    from .deep_model import DeepEmotionNet
except ImportError:
    from preprocess import (
        extract_features,
        get_label_ravdess,
        get_label_crema,
        get_label_tess,
        get_label_savee,
    )
    from deep_model import DeepEmotionNet

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "ml_model")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pt")


def train_dataset(epochs: int = 40, batch_size: int = 64, lr: float = 1e-3):
    """
    Trains a deep neural network on extracted acoustic features.
    """
    features = []
    labels = []

    datasets = {
        "Ravdess": get_label_ravdess,
        "Crema": get_label_crema,
        "Tess": get_label_tess,
        "Savee": get_label_savee,
    }

    print("--- Scanning Datasets ---")
    print(f"DEBUG: DATA_DIR is {DATA_DIR}")
    for folder, label_func in datasets.items():
        folder_path = os.path.join(DATA_DIR, folder)
        if not os.path.exists(folder_path):
            print(f"Skipping {folder} (path not found: {folder_path})")
            continue

        print(f"Processing {folder} at {folder_path}...")
        file_count = 0
        for root, _, files in os.walk(folder_path):
            for file in files:
                if not file.endswith(".wav"):
                    continue

                file_count += 1
                label = label_func(file)
                if not label:
                    continue

                feat = extract_features(os.path.join(root, file))
                if feat is not None:
                    features.append(feat)
                    labels.append(label)

        print(f"DEBUG: Found {file_count} .wav files in {folder}")

    if not features:
        print("Error: No features extracted")
        return

    X = np.array(features, dtype=np.float32)
    y = np.array(labels)

    # Encoding
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded,
    )

    # Torch datasets
    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    test_ds = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Model setup
    num_classes = len(le.classes_)
    model = DeepEmotionNet(input_dim=X_train.shape[1], num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    # Train with early stopping
    best_state = None
    best_val_loss = float("inf")
    patience = 8
    stale_epochs = 0

    print(f"Training DeepEmotionNet on {len(X_train)} samples...")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(train_ds)

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * xb.size(0)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)

        val_loss /= len(test_ds)
        val_acc = correct / total if total else 0.0
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final eval for report
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32))
        y_pred = torch.argmax(logits, dim=1).numpy()

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(
        "\nClassification Report:\n",
        classification_report(y_test, y_pred, target_names=le.classes_),
    )

    # Save artifacts
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": X_train.shape[1],
            "num_classes": num_classes,
        },
        MODEL_PATH,
    )
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    joblib.dump(le, os.path.join(MODEL_DIR, "encoder.joblib"))
    print(f"Deep model and artifacts saved to {MODEL_DIR}")


if __name__ == "__main__":
    train_dataset(
        epochs=int(os.getenv("EPOCHS", "40")),
        batch_size=int(os.getenv("BATCH_SIZE", "64")),
        lr=float(os.getenv("LR", "0.001")),
    )
