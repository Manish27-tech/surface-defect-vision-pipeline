# Data card — synthetic surface defects

## Summary

| Field | Value |
|---|---|
| Task | Three-class surface condition classification |
| Classes | `good`, `scratch`, `stain` |
| Image size | 64 × 64, grayscale |
| Train rows | 720 (240 per class) |
| Holdout rows | 300 (100 per class) |
| Generator | `src/generator.py` |
| Seed | 42 |
| License | MIT |
| File | `data/surface_defects.npz` |

## Motivation

The project needs a reproducible vision benchmark that works offline, trains on
CPU in seconds and does not reuse any public dataset already used by this GitHub
account. A synthetic inspection dataset provides controlled defect morphology
and makes the pipeline fully self-contained.

## Generation process

1. **Base texture** — low-resolution Gaussian noise is bicubic-upscaled to
   64×64, combined with sinusoidal shading, a linear brightness ramp and pixel
   noise. This approximates brushed or rolled material under uneven lighting.
2. **Good class** — base texture only, plus sensor noise.
3. **Scratch class** — two to five line segments with random endpoints and
   varied polarity, drawn with 1–2 px thickness, then lightly blurred.
4. **Stain class** — one to two blurred ellipses with random size, orientation,
   polarity and opacity, blended into the texture.
5. **Post-processing** — Gaussian noise is added and values are clipped to
   `uint8`.

Training and holdout splits are generated sequentially from the same seeded
generator. Class balance is exact by construction.

## Intended use

- Demonstrating an end-to-end classical CV workflow: data, features, model
  comparison, evaluation, attribution, API, UI, tests and CI.
- Teaching HOG and texture feature engineering.
- Smoke-testing inference plumbing before connecting to real camera data.

## Out-of-scope use

- Production quality control or safety-critical inspection.
- Estimating real defect rates.
- Claims about performance on metal, fabric, glass, ceramic or coated surfaces.
- Any decision affecting employment, safety or regulatory compliance.

## Known limitations

- Synthetic textures are smoother and more homogeneous than real materials.
- Defect morphology is parameterised; real scratches, dents, pores, oil and
  contamination are far more varied.
- No camera noise model, lens distortion, motion blur or specular highlights.
- No background clutter, occlusion or class overlap.
- Holdout images come from the same generator and seed family, so metrics
  measure in-distribution generalisation only.
- Class semantics are generator-defined, not expert-annotated.

## Ethical considerations

The dataset contains no people, personal data or scraped content. It cannot
cause privacy harm. The main risk is misrepresenting synthetic benchmark scores
as evidence of factory readiness; the README and model card state this
limitation explicitly.

## Reproduction

```bash
python scripts/build_dataset.py
python -c "import numpy as np; d=np.load('data/surface_defects.npz'); print(d['x_train'].shape, d['x_test'].shape)"
```

Rebuilding with the default seed and arguments reproduces the committed file
byte-for-byte on the same NumPy/OpenCV versions; PNG-free `.npz` storage keeps
the artifact deterministic.
