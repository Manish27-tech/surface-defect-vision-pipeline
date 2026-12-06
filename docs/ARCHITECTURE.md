# Architecture

`surface-defect-vision-pipeline` is a classical computer-vision baseline for
three-class industrial surface inspection. It deliberately avoids deep learning
so the whole system trains in under a minute on a laptop CPU and every decision
can be attributed to a named feature family.

## Data flow

```text
generator.py            data/surface_defects.npz
    │                            │
    └── seeded synthetic ────────┘
                                 │
                        data.load_dataset
                                 │
                        data.preprocess_array
                                 │
                        features.SurfaceFeatureExtractor
                   ┌─────────────┼──────────────┐
                   │             │              │
                 HOG        intensity hist   texture stats
               (1,764)          (16)            (8)
                   └─────────────┼──────────────┘
                                 │
                      StandardScaler → PCA(96)
                                 │
                   ┌─────────────┼──────────────┬─────────────┐
             logistic reg    SGD log-loss   random forest   RBF SVM
                   └─────────────┼──────────────┴─────────────┘
                                 │
                    stratified 3-fold CV → best model
                                 │
              ┌──────────────────┼──────────────────┐
        reports/metrics      artifacts/model      FastAPI / CLI / web
```

## Modules

| Module | Responsibility |
|---|---|
| `src/generator.py` | Deterministic synthetic surface textures, scratches and stains |
| `src/data.py` | Dataset loading, validation, resize and upload decoding |
| `src/features.py` | Custom HOG, intensity histogram, texture statistics, PCA pipeline |
| `src/models.py` | Four candidate classifiers and stratified cross-validation |
| `src/evaluate.py` | Holdout metrics, confusion matrix and comparison figures |
| `src/explain.py` | Feature-family attribution in the original feature space |
| `src/train.py` | Orchestration, reports, artifact bundle and metadata |
| `src/predict.py` | Array, base64 and uploaded-bytes inference |
| `src/api.py` | FastAPI service and static inspection desk |
| `src/__main__.py` | CLI for info, single-image prediction and serving |

## Feature design

### HOG (1,764 dimensions)

A dependency-free HOG implementation built on `cv2.Sobel`, `cv2.cartToPolar`
and 8×8 cells. Gradients are binned into 9 unsigned orientations, then 2×2
cell blocks are L2-normalised and concatenated. This captures scratch direction
and edge structure without requiring `cv2.HOGDescriptor`.

### Intensity histogram (16 dimensions)

A normalised 16-bin histogram of the 64×64 grayscale surface. Stains shift mass
toward dark or bright tails depending on the defect polarity.

### Texture statistics (8 dimensions)

Mean, standard deviation, mean gradient magnitude, Laplacian variance, Canny
edge density, dark fraction, bright fraction and Shannon entropy. These are
cheap, interpretable descriptors of smooth versus structured regions.

## Model selection

All four classifiers share the same preprocessing pipeline, so cross-validation
differences are attributable to the classifier. Selection is based on mean
macro F1 across three stratified folds; accuracy and fold standard deviation are
reported alongside. The selected model is refit on all training rows and scored
once on the untouched holdout split.

## Attribution

`src/explain.py` projects linear classifier coefficients back through the PCA
basis to the original 1,788 feature dimensions. It aggregates absolute projected
weights per feature family. The API returns these contributions with every
prediction, and training writes a global group-importance chart.

## Serving

`src/api.py` loads the joblib bundle once at startup. It exposes JSON base64
prediction and multipart upload, plus model metadata and reference examples. The
browser inspection desk in `web/` is served from the same process. If no
artifact exists, the app starts in an explicit untrained state and health
returns HTTP 503 instead of crashing.

## Reproducibility

- Dataset generation is seeded (`seed=42`) and committed to the repository.
- Model training seeds Python and NumPy and fixes `random_state` everywhere.
- Cross-validation folds are shuffled with a fixed seed.
- The CI workflow rebuilds the dataset, trains, runs the test suite and lints.
