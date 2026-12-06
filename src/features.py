"""HOG, intensity-histogram and texture features for surface inspection."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import IMAGE_SIZE, PCA_COMPONENTS
from .data import preprocess_array

HOG_CELLS = 8
HOG_BINS = 9
HOG_BLOCK_CELLS = 2
HOG_STRIDE_CELLS = 1
HOG_BLOCKS = HOG_CELLS - HOG_BLOCK_CELLS + 1
HOG_DIM = HOG_BLOCKS * HOG_BLOCKS * HOG_BLOCK_CELLS * HOG_BLOCK_CELLS * HOG_BINS
HIST_BINS = 16
TEXTURE_NAMES = [
    "mean_intensity",
    "std_intensity",
    "gradient_mean",
    "laplacian_variance",
    "edge_density",
    "dark_fraction",
    "bright_fraction",
    "entropy",
]
FEATURE_GROUPS = {
    "hog": (0, HOG_DIM),
    "intensity_hist": (HOG_DIM, HOG_DIM + HIST_BINS),
    "texture": (HOG_DIM + HIST_BINS, HOG_DIM + HIST_BINS + len(TEXTURE_NAMES)),
}


def _hog(image: np.ndarray) -> np.ndarray:
    values = image.astype(np.float32)
    grad_x = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(grad_x, grad_y, angleInDegrees=True)
    bins = (angle % 180.0 // (180.0 / HOG_BINS)).astype(np.int32) % HOG_BINS
    cells = np.zeros((HOG_CELLS, HOG_CELLS, HOG_BINS), dtype=np.float32)
    cell_size = IMAGE_SIZE // HOG_CELLS
    for row in range(HOG_CELLS):
        for column in range(HOG_CELLS):
            cell_magnitude = magnitude[
                row * cell_size : (row + 1) * cell_size,
                column * cell_size : (column + 1) * cell_size,
            ]
            cell_bins = bins[
                row * cell_size : (row + 1) * cell_size,
                column * cell_size : (column + 1) * cell_size,
            ]
            cells[row, column] = np.bincount(
                cell_bins.ravel(), weights=cell_magnitude.ravel(), minlength=HOG_BINS
            )
    blocks = []
    for row in range(HOG_BLOCKS):
        for column in range(HOG_BLOCKS):
            block = cells[
                row : row + HOG_BLOCK_CELLS,
                column : column + HOG_BLOCK_CELLS,
            ].ravel()
            block = block / np.sqrt(float(block @ block) + 1e-6)
            blocks.append(block)
    return np.concatenate(blocks).astype(np.float32)


def _texture_stats(image: np.ndarray) -> np.ndarray:
    values = image.astype(np.float32)
    grad_x = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(grad_x**2 + grad_y**2)
    edges = cv2.Canny(image, 50, 150)
    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel()
    probabilities = hist / max(hist.sum(), 1.0)
    entropy = -float(np.sum(probabilities[probabilities > 0] * np.log2(probabilities[probabilities > 0])))
    return np.asarray(
        [
            values.mean() / 255.0,
            values.std() / 255.0,
            gradient.mean() / 255.0,
            np.var(cv2.Laplacian(values, cv2.CV_32F)) / 255.0,
            float((edges > 0).mean()),
            float((values < 64).mean()),
            float((values > 192).mean()),
            entropy,
        ],
        dtype=np.float32,
    )


def extract_features(image: np.ndarray) -> np.ndarray:
    prepared = preprocess_array(image)
    hog = _hog(prepared)
    histogram = cv2.calcHist([prepared], [0], None, [HIST_BINS], [0, 256]).ravel()
    histogram = (histogram / max(histogram.sum(), 1.0)).astype(np.float32)
    return np.concatenate([hog, histogram, _texture_stats(prepared)])


class SurfaceFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.stack([extract_features(image) for image in X]).astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        names = [f"hog_{index:04d}" for index in range(HOG_DIM)]
        names += [f"intensity_hist_{index:02d}" for index in range(HIST_BINS)]
        return np.asarray(names + TEXTURE_NAMES, dtype=object)


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("features", SurfaceFeatureExtractor()),
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=PCA_COMPONENTS, random_state=42)),
            ("clf", classifier),
        ]
    )


def feature_manifest() -> dict:
    return {
        "image_size": IMAGE_SIZE,
        "hog": {"dimensions": HOG_DIM, "orientations": 9, "cell": 8, "block": 16},
        "intensity_histogram_bins": HIST_BINS,
        "texture_features": TEXTURE_NAMES,
        "feature_groups": {name: list(bounds) for name, bounds in FEATURE_GROUPS.items()},
        "pca_components": PCA_COMPONENTS,
    }
