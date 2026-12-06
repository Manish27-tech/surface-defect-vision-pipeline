"""Feature-group attribution and class-level inspection drivers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CLASS_LABELS, CLASS_NAMES
from .features import FEATURE_GROUPS


def _projected_weights(model) -> tuple[np.ndarray, np.ndarray] | None:
    classifier = model.named_steps["clf"]
    if not hasattr(classifier, "coef_"):
        return None
    pca = model.named_steps["pca"]
    names = model.named_steps["features"].get_feature_names_out()
    projected = np.asarray(classifier.coef_) @ np.asarray(pca.components_)
    return names, projected


def group_importance(model) -> list[dict]:
    result = _projected_weights(model)
    if result is None:
        return []
    _, weights = result
    magnitudes = np.abs(weights).mean(axis=0)
    values = []
    for group, (start, end) in FEATURE_GROUPS.items():
        values.append({"group": group, "weight": round(float(magnitudes[start:end].sum()), 4)})
    total = sum(item["weight"] for item in values) or 1.0
    for item in values:
        item["share"] = round(item["weight"] / total, 4)
    return sorted(values, key=lambda item: item["weight"], reverse=True)


def top_class_features(model, top_n: int = 6) -> list[dict]:
    result = _projected_weights(model)
    if result is None:
        return []
    names, weights = result
    output = []
    for index, label in enumerate(CLASS_LABELS):
        order = np.argsort(weights[index])[-top_n:][::-1]
        for feature_index in order:
            output.append(
                {
                    "class": CLASS_NAMES[label],
                    "feature": str(names[feature_index]),
                    "weight": round(float(weights[index, feature_index]), 4),
                }
            )
    return output


def image_group_contributions(model, image_features: np.ndarray, label: int) -> list[dict]:
    result = _projected_weights(model)
    if result is None:
        return []
    _, weights = result
    scaler = model.named_steps["scale"]
    scaled = scaler.transform([image_features])[0]
    contributions = scaled * weights[label]
    values = []
    for group, (start, end) in FEATURE_GROUPS.items():
        values.append(
            {
                "group": group,
                "contribution": round(float(np.abs(contributions[start:end]).sum()), 4),
            }
        )
    total = sum(item["contribution"] for item in values) or 1.0
    for item in values:
        item["share"] = round(item["contribution"] / total, 4)
    return sorted(values, key=lambda item: item["contribution"], reverse=True)


def save_group_importance(groups: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = ["#4f8f88", "#d18b5b", "#d7b45b"]
    bars = ax.barh(
        [item["group"].replace("_", " ").title() for item in groups][::-1],
        [item["share"] for item in groups][::-1],
        color=colors[: len(groups)][::-1],
    )
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of projected class weight")
    ax.set_title("Which feature family drives inspection")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_top_features(rows: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    return output
