"""Candidate classifiers and cross-validation for surface defects."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.svm import SVC

from .config import RANDOM_STATE
from .features import build_pipeline


def build_models(random_state: int = RANDOM_STATE) -> dict:
    return {
        "logistic_regression": build_pipeline(
            LogisticRegression(
                C=10.0,
                max_iter=2_000,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "sgd_log_loss": build_pipeline(
            SGDClassifier(
                loss="log_loss",
                alpha=1e-4,
                max_iter=3_000,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "random_forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=250,
                max_depth=18,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "rbf_svm": build_pipeline(
            SVC(C=10.0, gamma="scale", probability=True, class_weight="balanced", random_state=random_state)
        ),
    }


def cross_validate_models(models: dict, images, target, cv_folds: int = 3) -> dict:
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "macro_f1": "f1_macro"}
    results = {}
    for name, model in models.items():
        scores = cross_validate(model, images, target, cv=folds, scoring=scoring, n_jobs=-1)
        results[name] = {
            "accuracy": round(float(np.mean(scores["test_accuracy"])), 4),
            "macro_f1": round(float(np.mean(scores["test_macro_f1"])), 4),
            "macro_f1_std": round(float(np.std(scores["test_macro_f1"])), 4),
            "fit_seconds": round(float(np.mean(scores["fit_time"])), 3),
        }
    return results


def select_best_model(scores: dict, metric: str = "macro_f1") -> str:
    if not scores:
        raise ValueError("no cross-validation scores available")
    return max(scores, key=lambda name: scores[name][metric])
