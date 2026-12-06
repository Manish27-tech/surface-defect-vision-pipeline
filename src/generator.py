"""Deterministic synthetic industrial surface-defect image generator."""

from __future__ import annotations

import cv2
import numpy as np

IMAGE_SIZE = 64
CLASS_NAMES = ["good", "scratch", "stain"]


def _base_texture(rng: np.random.Generator, size: int = IMAGE_SIZE) -> np.ndarray:
    low = rng.normal(0.0, 1.0, (size // 8, size // 8)).astype(np.float32)
    low = cv2.resize(low, (size, size), interpolation=cv2.INTER_CUBIC)
    ys, xs = np.mgrid[0:size, 0:size]
    base = 128.0 + 20.0 * low
    base += 7.0 * np.sin(xs / 5.5 + rng.uniform(0, 6.28))
    base += 4.0 * np.cos(ys / 7.0 + rng.uniform(0, 6.28))
    base += np.linspace(-9, 9, size)[None, :] + np.linspace(-6, 6, size)[:, None]
    base += rng.normal(0.0, 4.5, (size, size))
    return base.astype(np.float32)


def _add_scratch(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    output = image.copy()
    for _ in range(int(rng.integers(2, 6))):
        x1, y1 = int(rng.integers(0, IMAGE_SIZE)), int(rng.integers(0, IMAGE_SIZE))
        x2 = int(np.clip(x1 + rng.integers(-55, 56), 0, IMAGE_SIZE - 1))
        y2 = int(np.clip(y1 + rng.integers(-55, 56), 0, IMAGE_SIZE - 1))
        delta = float(rng.choice([-1, 1]) * rng.uniform(65, 120))
        thickness = int(rng.integers(1, 3))
        cv2.line(output, (x1, y1), (x2, y2), float(np.clip(output.mean() + delta, 0, 255)), thickness)
    return cv2.GaussianBlur(output, (3, 3), 0.55)


def _add_stain(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    output = image.copy()
    for _ in range(int(rng.integers(1, 3))):
        center = (int(rng.integers(10, IMAGE_SIZE - 10)), int(rng.integers(10, IMAGE_SIZE - 10)))
        axes = (int(rng.integers(10, 27)), int(rng.integers(8, 22)))
        angle = float(rng.uniform(0, 180))
        mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        cv2.ellipse(mask, center, axes, angle, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (9, 9), 3.0)
        target = float(rng.choice([rng.uniform(20, 60), rng.uniform(200, 245)]))
        alpha = float(rng.uniform(0.55, 0.9))
        output = output * (1.0 - alpha * mask) + target * (alpha * mask)
    return cv2.GaussianBlur(output, (5, 5), 0.8)


def generate_surface_image(
    rng: np.random.Generator,
    class_id: int,
    size: int = IMAGE_SIZE,
) -> np.ndarray:
    if class_id not in (0, 1, 2):
        raise ValueError(f"unknown defect class: {class_id}")
    image = _base_texture(rng, size=size)
    if class_id == 1:
        image = _add_scratch(image, rng)
    elif class_id == 2:
        image = _add_stain(image, rng)
    image += rng.normal(0.0, 2.5, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def build_dataset(
    per_class_train: int = 240,
    per_class_test: int = 100,
    size: int = IMAGE_SIZE,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_train, y_train, x_test, y_test = [], [], [], []
    for class_id in range(3):
        for _ in range(per_class_train):
            x_train.append(generate_surface_image(rng, class_id, size))
            y_train.append(class_id)
        for _ in range(per_class_test):
            x_test.append(generate_surface_image(rng, class_id, size))
            y_test.append(class_id)
    return {
        "x_train": np.stack(x_train).astype(np.uint8),
        "y_train": np.asarray(y_train, dtype=np.int64),
        "x_test": np.stack(x_test).astype(np.uint8),
        "y_test": np.asarray(y_test, dtype=np.int64),
    }
