from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.features import (
    FEATURE_GROUPS,
    HOG_DIM,
    SurfaceFeatureExtractor,
    build_pipeline,
    extract_features,
    feature_manifest,
)


def test_hog_and_feature_dimensions():
    feature = extract_features(np.zeros((64, 64), dtype=np.uint8))
    assert HOG_DIM == 1764
    assert feature.shape == (1788,)
    assert FEATURE_GROUPS["texture"][1] == feature.shape[0]


def test_feature_extractor_batch_shape(sample):
    x_train, _, _, _ = sample
    extractor = SurfaceFeatureExtractor()
    matrix = extractor.fit_transform(x_train[:12])
    assert matrix.shape == (12, 1788)
    assert np.isfinite(matrix).all()


def test_pipeline_fit_predict_proba(sample):
    x_train, y_train, x_test, _ = sample
    pipeline = build_pipeline(LogisticRegression(max_iter=500))
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_test[:4])
    assert probabilities.shape == (4, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_feature_manifest_describes_views():
    manifest = feature_manifest()
    assert manifest["hog"]["dimensions"] == 1764
    assert manifest["intensity_histogram_bins"] == 16
    assert manifest["feature_groups"]["hog"] == [0, 1764]
