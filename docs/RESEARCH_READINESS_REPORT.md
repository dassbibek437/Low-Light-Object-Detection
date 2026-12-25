# Research-readiness report

- **Repository:** `dassbibek437/Low-Light-Object-Detection`
- **Audit branch:** `arena/785b9d95-low-light-object-detection`
- **Audit date:** 2026-12-25 (UTC)
**Overall verdict:** **implementation foundation improved; research experiments are NOT READY for a validated numerical claim**

## 1. Executive summary

The repository is a PyTorch/Lightning benchmark for object detection in low-light images. The inspected code supports Torchvision and Hugging Face detectors, ExDark preprocessing, optional gamma/noise transforms, and references to GLARE and HVI-CIDNet through submodules and precomputed data directories.

The actual execution path is **not** a verified unified enhancement→detection pipeline. The main training/evaluation/inference entry points do not invoke GLARE or HVI-CIDNet. Their submodules are uninitialized, their enhanced data directories are absent, and no enhancement checkpoint is present locally.

This audit made targeted correctness, reproducibility, configuration, test, and documentation improvements. It did **not** run training, inference, enhancement, or a numerical detection/enhancement experiment. The full ML dependency stack, source images, enhanced datasets, and checkpoints are unavailable in the audit environment. Consequently, all new model metrics and computational measurements are **NOT EVALUATED**.

## 2. Scope and evidence inspected

- Python source under `exdark/`, tests under `tests/`, and utilities under `external/scores_visualization/` were inventoried and reviewed; AST parsing was run over all 57 Python files at the final check.
- All Hydra/YAML configurations and W&B sweep files were parsed; shell scripts passed `bash -n`; `pyproject.toml` and `pdm.lock` were parsed and checked with PDM.
- `data/ExDark_Annno.zip` and `data/imageclasslist.txt` were inspected directly. The ZIP contains 7,363 annotation files and 23,710 annotation rows. The class list contains 7,363 images.
- Source images, generated ExDark splits, GLARE/HVI enhanced images, notebooks, detector checkpoints, enhancement checkpoints, and raw prediction files are absent.
- `readme_imgs/img.png` and `readme_imgs/img_1.png` are composite low-light detection example images. They do not include generating configuration or checkpoint provenance.
- Historical CSV artifacts were inspected: `tiny-data.csv` (42 rows, 6 columns) and `val_map_across_models.csv` (80 rows, 25 columns; 702 blank cells). They are not independently reproduced results.
- Local Git history is shallow. GitHub history shows the current upload commit's parent and earlier Wojtek Zarzecki commits; the upload commit is authored by Bibek Kumar Das. No history was rewritten.
- `external/GLARE-inference` and `external/HVI-CIDNet-inference` remain uninitialized at their pinned commits. Their public source/license metadata was inspected, but no submodule code was executed.

## 3. Verified architecture and model inventory

The verified flow is:

```text
ExDark images + processed annotations
        |
        v
Makefile flattening/lowercasing/label mapping/source split
        |
        v
Raw / gamma / noise / precomputed GLARE / precomputed HVI data module
        |
        v
640x640 RGB float images in [0, 1] + xyxy targets
        |
        v
Faster R-CNN / RetinaNet / FCOS / DETR / Deformable DETR
        |
        v
Lightning training, test, or inference
        |
        v
TorchMetrics mAP or bounding-box predictions
```

| Family | Implementations present |
|---|---|
| Two-stage detector | Faster R-CNN ResNet50 FPN v2 |
| One-stage detectors | RetinaNet ResNet50 FPN v2; FCOS ResNet50 FPN |
| Transformer detectors | DETR ResNet50; Deformable DETR; Deformable DETR with box refinement/two-stage configuration |
| Baseline adapters | COCO-pretrained Torchvision and Hugging Face detectors with category filtering/remapping |
| Enhancement references | GLARE and HVI-CIDNet submodules; gamma and Gaussian-noise transforms |

Parameter counts, checkpoint sizes, MACs/FLOPs, latency, FPS, memory, and implementation-fidelity measurements are **NOT MEASURED**. See `docs/MODEL_ANALYSIS.md` for paper/source links and fidelity limitations.

## 4. Dataset audit

Verified directly from the tracked metadata:

| Property | Value |
|---|---:|
| Images / annotation files | 7,363 / 7,363 |
| Annotation rows | 23,710 |
| Train images / boxes | 3,000 / 10,381 |
| Validation images / boxes | 1,800 / 6,212 |
| Test images / boxes | 2,563 / 7,117 |
| Foreground classes | 12 |
| Header-only annotation | `2015_05894.jpg` (train) |

The class list is balanced by image-level category in train (250 per class) and validation (150 per class). The test split and box distributions are imbalanced; `people` has 7,460 boxes and `bus` has 706. Future evaluation should report per-class AP and error analysis rather than relying only on aggregate mAP.

Image dimensions, illumination measurements, blur/noise/overexposure, compression, duplicate/near-duplicate frames, and annotation correctness are **NOT EVALUATED**, because the source images are absent.

## 5. Improvements implemented in this audit

- Fixed evaluation-time random gamma with explicit `eval_gamma` (configuration value `0.5`) and saved the subclass setting in Lightning hyperparameters.
- Corrected the Gaussian-noise datamodule target and converted 8-bit variance values to the normalized `[0,1]` image scale.
- Stabilized empty detection/target shapes to `(0,4)` boxes and aligned boxes, labels, scores, areas, and crowd fields.
- Converted dataset targets to plain Python lists before Albumentations transforms and handled unreadable images explicitly.
- Added empty-annotation handling to `exdark/data/preprocess/parse_anno_files_classes.py`; a focused pandas check passed.
- Corrected COCO transformer category remapping to use actual Hugging Face `id2label` IDs rather than list positions.
- Made transformer prediction postprocessing explicit and allowed prediction without targets; set mAP postprocessing threshold to `0.0` while retaining inference's separate display threshold.
- Fixed checkpoint state-dict loading, input-path validation/sorting, CPU-safe prediction tensor conversion, and prediction datamodule setup.
- Standardized Lightning imports and fixed Albumentations `Compose` logging, which is not iterable.
- Corrected evaluation sweep metrics from `val_mAP` to the emitted `test_mAP`, and fixed W&B `values` keys.
- Preserved tracked ExDark metadata in the revised full-cleanup target.
- Added regression tests for dataset targets, filtering, visualization, datamodules, inference loading, callbacks, preprocessing, seeds, and category mapping. Made transformer wrapper tests mock pretrained factories to avoid downloads.
- Added architecture, model, dataset, methodology, metrics, issue, future-work, reproducibility, attribution, and results documentation.

These are code/static improvements, not claims that model experiments now pass.

## 6. Open blockers and research limitations

1. **Transformer label convention:** Hugging Face DETR adds a no-object class, while the current code uses the Torchvision-style 13-class/1-based ExDark convention. Changing `num_labels` or label IDs would alter the experimental model and requires explicit approval. This remains **open**.
2. **Wrapper training script:** `scritps/shell/train_llie.sh` selects COCO wrappers that do not implement a training step. It is not a verified fine-tuning workflow.
3. **Gamma utility no-op:** `external/scores_visualization/gamma_preprocessing_for_directory.py` defines a transform but assigns the original image to `augmented_img`. It currently copies/resizes rather than enhancing. Its behavior was not silently changed.
4. **Enhancement integration:** GLARE/HVI code is not invoked by the main pipeline, and enhanced data/checkpoints are absent.
5. **Robustness protocol:** evaluation Gaussian noise remains stochastic. Use seeded offline degradation manifests for paired robustness experiments.
6. **Metrics:** precision, recall, F1, confusion matrices, PR curves, calibration, and consistent per-class AP export are missing. Enhancement PSNR/SSIM/LPIPS and computational profiling are not implemented/evaluated.
7. **Reproducibility:** historical CSV/README results lack raw predictions and complete run manifests. Square resizing also changes aspect ratio and should be treated as a methodological limitation.
8. **Dataset rights:** current ExDark terms restrict redistribution/repackaging and company-affiliated/commercial use. See section 9.

The complete prioritized register is in `docs/KNOWN_ISSUES.md`.

## 7. Final validation

| Check | Result |
|---|---|
| AST parsing | **PASS** — 57 Python files |
| Ruff lint over `exdark`, `tests`, `external/scores_visualization` | **PASS** |
| YAML parsing | **PASS** — 33 configuration/sweep files |
| TOML parsing | **PASS** — `pyproject.toml`, `pdm.lock` |
| PDM `lock --check` | **PASS** — only an older-PDM-version warning; no re-resolution |
| Shell syntax | **PASS** — `scritps/shell/*.sh` |
| `git diff --check` | **PASS** |
| ExDark metadata assertions | **PASS** — 7,363/7,363/23,710 and split counts |
| Focused Albumentations 1.3.1 checks | **PASS** — deterministic fixed gamma, expected power transform, list/NumPy boxes, non-iterable `Compose` |
| Focused preprocessing check | **PASS** — header-only annotation and normal CSV row; torchvision category table stubbed |
| `pytest tests --collect-only` | **FAILED TO COLLECT** — Torch, Torchvision, Lightning, Transformers, and other full ML dependencies are absent |
| Full unit tests | **NOT RUN** |
| Training, inference, enhancement, numerical evaluation | **NOT EVALUATED** |

The temporary `/tmp/exdark-audit-venv` contains lightweight audit tools and NumPy/Albumentations/OpenCV/pandas packages. It does not contain the full ML stack. No large Torch/CUDA dependency installation was performed.

## 8. Metrics and results status

### Historical artifacts — reported, not reproduced

- `external/scores_visualization/data/tiny-data.csv`: 42 rows. Example stored row `rcnn-0.005`: `test_mAP=0.4306350350379944`, `test_mAP_50=0.7206176519393921`.
- `external/scores_visualization/data/val_map_across_models.csv`: 80 rows and 25 columns of validation-curve data, with missing cells.
- README result table and composite PNGs: historical artifacts without complete run manifests.

### New experiments

**NONE GENERATED.** New mAP, precision, recall, F1, per-class AP, enhancement PSNR/SSIM/LPIPS, FPS, latency, memory, parameter count, and MACs/FLOPs are all **NOT EVALUATED**. No reference-dependent enhancement metric was calculated without valid reference images.

## 9. Attribution, licensing, and repository status

- The `origin` remote already points to `https://github.com/dassbibek437/Low-Light-Object-Detection.git`.
- Existing GitHub metadata verifies Bibek Kumar Das as author of the upload commit and Wojtek Zarzecki as author of earlier commits. Package metadata now lists Bibek as maintainer using that existing verified email; original author metadata remains.
- GLARE is Apache-2.0; HVI-CIDNet is MIT with the official Fediory Feng notice. Their pinned fork commits and third-party notices are documented in `THIRD_PARTY_NOTICES.md`.
- The original MIT `LICENCE` template was not rewritten. The ExDark software license and dataset terms are separate; underlying photographs may have separate rights.
- ExDark `DATASET_TERMS.md` Version 1.0 (effective 2026-10-01) requires prior written permission for redistribution/repackaging and special written confirmation for company-affiliated research. **Do not push, mirror, or redistribute the tracked annotation ZIP/class list without the required permission and explicit user approval.** This audit performed no push and no external data upload.

## 10. Research-readiness conclusion and next steps

- **As an engineering foundation:** suitable for further undergraduate/master's research after a verified baseline and reproducible run manifest.
- **As evidence for a conference paper:** **not ready**; controlled experiments, complete metrics, error analysis, and implementation validation are missing.
- **As evidence for a journal contribution:** **not ready**; no novel method or validated empirical claim has been established.

Recommended order:

1. Resolve dataset permission/redistribution requirements before any push or data sharing.
2. Install a deliberately chosen CPU/GPU environment and run the unit tests; do not install the default CUDA stack blindly.
3. Obtain approval for dataset/submodule downloads and generate a raw-detector baseline with raw predictions and a run manifest.
4. Add shared per-class/threshold metrics and deterministic offline robustness manifests.
5. Only then run controlled raw/gamma/GLARE/HVI comparisons with identical images, checkpoints, thresholds, seeds, and hardware profiling.

Detailed supporting documents: `docs/PROJECT_ARCHITECTURE.md`, `docs/MODEL_ANALYSIS.md`, `docs/DATASET_ANALYSIS.md`, `docs/EXPERIMENTAL_METHODOLOGY.md`, `docs/METRICS_AND_RESULTS.md`, `docs/KNOWN_ISSUES.md`, `docs/FUTURE_WORK.md`, and `docs/REPRODUCIBILITY.md`.
