# Metrics and reproduction

All numbers below come from a single run of:

```bash
python scripts/build_dataset.py
python -m src.train --cv-folds 3
```

The dataset seed is 42, every estimator uses `random_state=42`, and the holdout
split is never seen during cross-validation or model selection.

## Holdout results

| Metric | Value |
|---|---:|
| Accuracy | **0.8700** |
| Macro F1 | **0.8719** |
| Weighted F1 | **0.8719** |
| Top-2 accuracy | **0.9500** |
| One-vs-rest ROC AUC | **0.9203** |
| Log loss | **1.3997** |

### Confusion matrix

Rows are observed classes, columns are predicted classes.

|  | good | scratch | stain |
|---|---:|---:|---:|
| good | 91 | 9 | 0 |
| scratch | 2 | 87 | 11 |
| stain | 0 | 17 | 83 |

### Per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| good | 0.9785 | 0.9100 | 0.9430 | 100 |
| scratch | 0.7699 | 0.8700 | 0.8169 | 100 |
| stain | 0.8830 | 0.8300 | 0.8557 | 100 |

## Cross-validation

Three stratified folds on the 720 training images. Selection uses mean macro F1.

| Model | Accuracy | Macro F1 | F1 std | Mean fit (s) |
|---|---:|---:|---:|---:|
| Logistic regression | 0.8403 | 0.8387 | 0.0079 | 1.77 |
| SGD log loss | **0.8583** | **0.8584** | 0.0056 | 1.79 |
| Random forest | 0.8014 | 0.7972 | 0.0315 | 2.47 |
| RBF SVM | 0.7653 | 0.7596 | 0.0271 | 1.88 |

SGD log loss was selected and refit on all 720 training rows.

## Feature-family attribution

Mean absolute projected classifier weight, aggregated over the original 1,788
features after projecting coefficients through the PCA basis:

| Feature family | Weight | Share |
|---|---:|---:|
| HOG | 8075.76 | 0.9486 |
| Intensity histogram | 252.09 | 0.0296 |
| Texture statistics | 185.50 | 0.0218 |

Top positive features per class (first six after projection):

| Class | Features |
|---|---|
| good | `intensity_hist_07`, `intensity_hist_08`, `intensity_hist_09`, `intensity_hist_06`, `hog_1602`, `hog_0854` |
| scratch | `gradient_mean`, `laplacian_variance`, `edge_density`, `intensity_hist_08`, `intensity_hist_07`, `intensity_hist_01` |
| stain | `entropy`, `std_intensity`, `intensity_hist_11`, `intensity_hist_12`, `bright_fraction`, `intensity_hist_04` |

The texture statistics behave as designed: scratches load on gradient and edge
features, stains load on dispersion, entropy and bright/dark tails, and clean
surfaces sit in the middle of the intensity distribution.

## Generated reports

`python -m src.train` writes:

```text
reports/
  cv_scores.json          per-model CV metrics
  metrics.json            holdout metrics and confusion matrix
  dataset_summary.json    class balance and pixel summary
  feature_manifest.json   feature dimensions and settings
  confusion_matrix.png
  class_metrics.png
  cv_comparison.png
  group_importance.png
  sample_predictions.png
  top_features.csv
artifacts/
  model.joblib            fitted pipeline + metrics + examples
  metadata.json           full training metadata
```

Reports and artifacts are git-ignored; the reference values above are committed
in this document and in `README.md`.

## Caveats

- Metrics describe in-distribution synthetic images, not factory performance.
- The holdout set shares the generator and seed family with training data.
- No confidence calibration, OOD rejection or drift monitoring is included.
- Re-running on different library versions can shift the last decimal places.
