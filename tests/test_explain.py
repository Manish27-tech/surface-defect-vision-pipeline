from __future__ import annotations

from src.explain import (
    group_importance,
    image_group_contributions,
    save_group_importance,
    save_top_features,
    top_class_features,
)
from src.features import extract_features


def test_group_importance_is_normalised(trained_model):
    groups = group_importance(trained_model)
    assert {item["group"] for item in groups} == {"hog", "intensity_hist", "texture"}
    assert abs(sum(item["share"] for item in groups) - 1.0) < 0.01
    assert groups == sorted(groups, key=lambda item: item["weight"], reverse=True)


def test_top_class_features_cover_all_classes(trained_model):
    rows = top_class_features(trained_model, top_n=4)
    assert len(rows) == 12
    assert {row["class"] for row in rows} == {"good", "scratch", "stain"}


def test_image_contributions_and_figures(trained_model, sample, tmp_path):
    _, _, x_test, _ = sample
    contributions = image_group_contributions(trained_model, extract_features(x_test[0]), 0)
    assert len(contributions) == 3
    assert abs(sum(item["share"] for item in contributions) - 1.0) < 0.01
    assert save_group_importance(contributions, tmp_path / "groups.png").exists()
    rows = top_class_features(trained_model, top_n=2)
    assert save_top_features(rows, tmp_path / "features.csv").exists()
