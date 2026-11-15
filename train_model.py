"""Train the SAR demo MLP on generated synthetic scenes.

This script does NOT load Kaggle imagery. It creates reproducible synthetic SAR-like
scenes with Gamma speckle and polygonal low-backscatter slicks. Replace this data
pipeline with paired SAR images and ground-truth masks before claiming real-data training.
"""
from pathlib import Path
import joblib
import cv2
import numpy as np
from scipy import ndimage
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "trained_sar_model.pkl"
IMAGE_SIZE = 128
WINDOW = 7
ENL = 3.0


def lee_filter(image: np.ndarray) -> np.ndarray:
    mean = ndimage.uniform_filter(image.astype(np.float64), size=WINDOW)
    mean_sq = ndimage.uniform_filter(image.astype(np.float64) ** 2, size=WINDOW)
    local_var = np.maximum(mean_sq - mean ** 2, 0.0)
    cu_sq = 1.0 / ENL
    ci_sq = local_var / (mean ** 2 + 1e-8)
    weight = np.clip(1.0 - cu_sq / (ci_sq + 1e-8), 0.0, 1.0)
    return (mean + weight * (image - mean)).astype(np.float32)


def extract_features(filtered: np.ndarray) -> np.ndarray:
    return np.stack([
        filtered,
        ndimage.uniform_filter(filtered, size=7),
        ndimage.sobel(filtered, axis=1),
        ndimage.sobel(filtered, axis=0),
    ], axis=-1).reshape(-1, 4)


def make_scene(seed: int):
    rng = np.random.default_rng(seed)
    h = w = IMAGE_SIZE
    yy, xx = np.ogrid[:h, :w]
    base = 0.62 + rng.uniform(-0.04, 0.04)
    texture = 0.025 * np.sin((xx * rng.uniform(0.08, 0.16)) + (yy * rng.uniform(0.08, 0.16)))
    clean = np.clip(base + texture, 0.45, 0.8).astype(np.float32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = int(rng.integers(38, 90)), int(rng.integers(35, 90))
    length = int(rng.integers(18, 36))
    width = int(rng.integers(7, 17))
    angle = rng.uniform(-0.8, 0.8)
    dx, dy = int(length * np.cos(angle)), int(length * np.sin(angle))
    nx, ny = int(width * -np.sin(angle)), int(width * np.cos(angle))
    points = np.array([
        [cx - dx - nx, cy - dy - ny], [cx + dx - nx, cy + dy - ny],
        [cx + dx + nx, cy + dy + ny], [cx - dx + nx, cy - dy + ny],
    ], dtype=np.int32)
    cv2.fillPoly(mask, [points], 1)
    profile = ndimage.gaussian_filter(mask.astype(np.float32), sigma=1.2)
    clean *= (1.0 - rng.uniform(0.55, 0.78) * profile)

    # Add a smooth circular low-backscatter look-alike as a negative example.
    lookalike = np.zeros_like(mask)
    cv2.circle(lookalike, (int(rng.integers(88, 118)), int(rng.integers(12, 48))),
               int(rng.integers(8, 17)), 1, -1)
    look_profile = ndimage.gaussian_filter(lookalike.astype(np.float32), sigma=4.0)
    clean *= (1.0 - 0.38 * look_profile)

    speckle = rng.gamma(shape=ENL, scale=1.0 / ENL, size=(h, w)).astype(np.float32)
    noisy = np.clip(clean * speckle, 0.01, 2.0)
    noisy = (noisy - noisy.min()) / (noisy.max() - noisy.min() + 1e-8)
    filtered = lee_filter(noisy)
    return extract_features(filtered), mask.reshape(-1)


def main():
    features, labels = [], []
    # Split by complete scenes to avoid pixel-level leakage between train and test.
    scene_ids = np.arange(36)
    train_ids, test_ids = train_test_split(scene_ids, test_size=0.25, random_state=42)
    for seed in train_ids:
        x, y = make_scene(int(seed) + 100)
        rng = np.random.default_rng(int(seed) + 900)
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        n_pos = min(len(pos), 900)
        n_neg = min(len(neg), n_pos * 7)
        chosen = np.concatenate([rng.choice(pos, n_pos, replace=False),
                                 rng.choice(neg, n_neg, replace=False)])
        features.append(x[chosen])
        labels.append(y[chosen])

    x_train = np.vstack(features)
    y_train = np.concatenate(labels)
    model = MLPClassifier(
        hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
        learning_rate_init=0.003, max_iter=100, early_stopping=True,
        validation_fraction=0.12, n_iter_no_change=8, random_state=42,
    )
    model.fit(x_train, y_train)

    # Independent synthetic scenes; no pixels from these scenes were used for fitting.
    x_test_parts, y_test_parts = [], []
    for seed in test_ids:
        x, y = make_scene(int(seed) + 100)
        rng = np.random.default_rng(int(seed) + 1900)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        chosen = np.concatenate([rng.choice(pos, min(len(pos), 900), replace=False),
                                 rng.choice(neg, min(len(neg), 6300), replace=False)])
        x_test_parts.append(x[chosen])
        y_test_parts.append(y[chosen])
    x_test, y_test = np.vstack(x_test_parts), np.concatenate(y_test_parts)
    pred = model.predict(x_test)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("Model saved:", MODEL_PATH)
    print("Training source: generated synthetic SAR-like scenes (NOT Kaggle/real Sentinel-1 data)")
    print("Feature order: [Lee-filtered intensity, 7x7 local mean, Sobel-X, Sobel-Y]")
    print(f"Held-out synthetic-scene precision: {precision_score(y_test, pred):.3f}")
    print(f"Held-out synthetic-scene recall:    {recall_score(y_test, pred):.3f}")
    print(f"Held-out synthetic-scene F1:        {f1_score(y_test, pred):.3f}")
    print("Iterations:", model.n_iter_)
    print("\n", classification_report(y_test, pred, digits=3))


if __name__ == "__main__":
    main()
