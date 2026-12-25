# Low-Light Object Detection

![Example low-light detections](readme_imgs/img_1.png)

## Abstract

This repository benchmarks object detectors on the ExDark low-light dataset and explores low-light image enhancement as a preprocessing or data-generation step. It includes Torchvision and Hugging Face detectors, COCO-to-ExDark category adapters, gamma/noise transforms, and references to GLARE and HVI-CIDNet inference submodules.

The repository audit found that the main code does **not** currently implement one verified end-to-end enhancement→detection pipeline. GLARE and HVI-CIDNet are declared as submodules but are not imported by the main training/evaluation code, and their enhanced data directories are absent. Runtime experiments were not possible in the audit environment because images, checkpoints, and ML dependencies are unavailable.

## Research objectives

- Compare detector architectures under low-light conditions.
- Evaluate whether enhancement or detector fine-tuning improves detection.
- Make preprocessing, evaluation, and experiment configuration reproducible.
- Support per-class error analysis, robustness studies, and computational profiling.
- Preserve dataset, model, and third-party attribution.

## Status at a glance

| Area | Status |
|---|---|
| Repository and source inspection | Complete |
| Architecture/model/dataset documentation | Added in `docs/` |
| Static syntax, YAML/TOML, Ruff, and diff checks | Passed locally |
| Unit tests | **NOT RUN**: the full ML dependency stack is not installed |
| Detector training/inference | **NOT EVALUATED** |
| GLARE/HVI enhancement experiments | **NOT EVALUATED** |
| New mAP, enhancement-quality, FPS, parameter, or FLOP results | **NONE GENERATED** |
| Historical CSV/README results | Reported artifacts; not independently reproduced |

See [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) for the prioritized issue register and [docs/METRICS_AND_RESULTS.md](docs/METRICS_AND_RESULTS.md) for the evidence boundary.

## Architecture

```text
ExDark images + annotations
        |
        v
Makefile preprocessing and source train/val/test split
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
Lightning training, evaluation, or inference
        |
        v
TorchMetrics mAP or bounding-box predictions
```

The actual enhancement integration is limited to data transforms and precomputed directories. `exdark/modeling/inference.py` runs a detector on input images and has no enhancement option. See [docs/PROJECT_ARCHITECTURE.md](docs/PROJECT_ARCHITECTURE.md) for module dependencies and execution paths.

## Models and methods

| Family | Implementations |
|---|---|
| Two-stage detector | Faster R-CNN ResNet50 FPN v2 |
| One-stage detectors | RetinaNet ResNet50 FPN v2; FCOS ResNet50 FPN |
| Transformer detectors | DETR ResNet50; Deformable DETR and a two-stage box-refinement variant |
| Baseline adapters | COCO-pretrained Torchvision/Hugging Face detectors with category filtering/remapping |
| Enhancement references | GLARE and HVI-CIDNet submodules; gamma and Gaussian-noise transforms |

Parameter counts, model sizes, MACs/FLOPs, and implementation-fidelity measurements are **NOT MEASURED** in this checkout. See [docs/MODEL_ANALYSIS.md](docs/MODEL_ANALYSIS.md).

## Dataset

The tracked ExDark metadata contains:

- 7,363 images listed and 7,363 matching annotation files.
- 23,710 object annotation rows across 12 foreground classes.
- Source splits: 3,000 train, 1,800 validation, and 2,563 test images.
- Annotation-box counts by split: 10,381 train, 6,212 validation, and 7,117 test.

The source images and generated split directories are not included. Image dimensions, blur/noise/illumination measurements, duplicate-frame analysis, and annotation correctness therefore remain **NOT EVALUATED**. The class and box distributions are imbalanced, especially for `people` and `bus`; future reports should include per-class AP. See [docs/DATASET_ANALYSIS.md](docs/DATASET_ANALYSIS.md) for licensing and quality limitations.

## Installation

Python `>=3.10` is required. The project uses PDM and includes `pdm.lock`.

```bash
python -m venv .venv
source .venv/bin/activate
pdm install
# Alternative: python -m pip install .
```

For an offline CSV logger, use `logger=csv`; otherwise the default W&B logger expects `WANDB_TOKEN` in `.env` (see `.env_example`). Do not commit credentials.

### Data and submodules — approval required

```bash
git submodule update --init --recursive
make data-setup
```

These commands download large external data and model-related assets. They were **not run** during the audit. Review `Makefile`, available storage, dataset terms, and checkpoint provenance before executing them. The source annotation ZIP and class list are tracked and must be preserved. **Do not push or redistribute those artifacts without the permission required by the current ExDark terms; see [docs/DATASET_ANALYSIS.md](docs/DATASET_ANALYSIS.md).**

## Configuration

Important configured values are listed below; exact per-model optimizer/scheduler settings are in `configs/model/` and [docs/EXPERIMENTAL_METHODOLOGY.md](docs/EXPERIMENTAL_METHODOLOGY.md).

| Parameter | Value / location |
|---|---|
| Image dimensions | 640×640; `resize_img_size: 640` in data-module YAML |
| Batch size | 16 by default; 8 in `exp1.yaml`; 4 in subset scripts |
| Inference batch size | 1 |
| Seed | 12345 for train/eval/visualization; inference default `null` |
| Device | `gpu` for train/eval; `cpu` for inference; override for CPU-only machines |
| Epochs | 80 maximum / 30 minimum; `exp1.yaml` overrides maximum to 81 |
| Confidence threshold | 0.5 for inference visualization; transformer mAP postprocessing defaults to 0.0 |
| Normalization | RGB float `[0, 1]` |
| Evaluation gamma | `eval_gamma: 0.5` in `configs/datamodule/gamma.yaml` |
| Train/validation/test | 3,000 / 1,800 / 2,563 images from ExDark source metadata |
| Precision | No explicit mixed-precision setting in the main trainer |
| IoU/NMS | Delegated to Torchvision/Hugging Face/TorchMetrics; no local explicit setting |

## Running experiments

The shell directory is named **`scritps`** in this repository.

```bash
# Training requires prepared data, weights, and a suitable device.
python exdark/modeling/train.py experiment=fcos_exp device=cpu logger=csv

# Evaluation requires a test split and a checkpoint/weights.
python exdark/modeling/eval.py model=wrapperfasterrcnn datamodule=datamodule device=cpu logger=csv ckpt_path=/path/to/checkpoint.ckpt

# Inference requires an input directory and a model/checkpoint.
python exdark/modeling/inference.py model=fasterrcnn input=/path/to/images device=cpu visualize=false threshold=0.5 ckpt_path=/path/to/checkpoint.ckpt

# Tests and static quality checks.
pytest tests
make lint
```

Batch scripts are under `scritps/shell/`; W&B sweep definitions are under `scritps/sweeps/`. The `train_llie.sh` wrapper-training path is known to be incomplete and should not be presented as a verified fine-tuning workflow.

## Metrics and results

The current evaluator uses TorchMetrics `MeanAveragePrecision` and logs mAP, mAP50, and mAP75 where implemented. Precision, recall, F1, confusion matrices, PR curves, confidence calibration, and consistent per-class AP export are still missing. Enhancement PSNR/SSIM/LPIPS and computational profiling are **NOT EVALUATED**.

Historical values are stored in:

- `external/scores_visualization/data/tiny-data.csv`
- `external/scores_visualization/data/val_map_across_models.csv`

They lack raw predictions and complete run manifests. The original README result table and images are retained as reported artifacts, not independently verified findings. New experimental outputs belong under `results/` with a manifest; see [results/README.md](results/README.md).

## Limitations and future work

- No verified unified GLARE/HVI enhancement runner.
- No source images, enhanced datasets, or local checkpoints in the checkout.
- No completed runtime tests or numerical experiments in the audit environment.
- Square resizing changes aspect ratio; consider a controlled letterboxing study.
- Evaluation noise remains stochastic unless offline seeded degradations are added.
- Historical results need reproducible manifests and raw predictions.

See [docs/FUTURE_WORK.md](docs/FUTURE_WORK.md) for proposed experiments and an honest research-readiness assessment.

## Maintainer and attribution

- Current maintainer: **Bibek Kumar Das** (`dassbibek437`).
- Original development includes **Wojciech/Wojtek Zarzecki** and contributors; their authorship is preserved.
- Main code license: MIT; see `LICENCE`.
- ExDark, GLARE, HVI-CIDNet, pretrained weights, and libraries retain their own licenses and notices. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

No existing Git history was rewritten during this audit. The `origin` remote already points to `dassbibek437/Low-Light-Object-Detection`. No push or external data upload was performed; the ExDark redistribution hold must be resolved before pushing dataset artifacts.

## References

- [ExDark dataset](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) and [paper](https://arxiv.org/abs/1805.11227)
- [GLARE official repository](https://github.com/LowLevelAI/GLARE) and [paper](https://arxiv.org/abs/2407.12431)
- [HVI-CIDNet official repository](https://github.com/Fediory/HVI-CIDNet) and [paper](https://arxiv.org/abs/2402.05809)
- [FCOS](https://github.com/tianzhi0549/FCOS), [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR), and [DETR](https://github.com/facebookresearch/detr)

## Documentation

- [Project architecture](docs/PROJECT_ARCHITECTURE.md)
- [Model analysis](docs/MODEL_ANALYSIS.md)
- [Dataset analysis](docs/DATASET_ANALYSIS.md)
- [Experimental methodology](docs/EXPERIMENTAL_METHODOLOGY.md)
- [Metrics and results](docs/METRICS_AND_RESULTS.md)
- [Known issues](docs/KNOWN_ISSUES.md)
- [Future work](docs/FUTURE_WORK.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
