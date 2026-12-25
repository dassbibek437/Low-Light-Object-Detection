# Project architecture

## Purpose and scope

This repository is a PyTorch/Lightning benchmark for object detection in low-light images. It contains detector wrappers, ExDark data preparation, optional gamma/noise transforms, references to pre-enhanced data directories, and experiment scripts. It does **not** contain a single verified end-to-end enhancement model invocation followed by detection.

## Repository map

| Path | Responsibility | Execution status in the inspected code |
|---|---|---|
| `configs/` | Hydra configuration for data, models, trainer, loggers, evaluation, and inference | Used by the entry points in `exdark/modeling/` |
| `data/` | Tracked ExDark class list and annotation ZIP; generated images are expected under `data/dataset/` | Annotation metadata is present; source images and generated splits are absent |
| `exdark/data/preprocess/` | Flatten/lowercase files, map labels, parse annotations, and create train/validation/test splits | Invoked by `Makefile` targets |
| `exdark/data/datasets.py` | Image/annotation loading, resizing, RGB conversion, normalization, and target construction | Used by all data modules |
| `exdark/data/datamodules/` | Lightning data modules and Albumentations transforms | Raw, gamma, and noise paths exist; GLARE/HVI paths expect precomputed directories |
| `exdark/models/` | Torchvision detectors, Transformers detectors, COCO wrappers, and detection filtering | Used by training, evaluation, and inference entry points |
| `exdark/modeling/` | Hydra entry points for training, evaluation, inference, and data visualization | Training/evaluation require data and weights; inference requires images and a model |
| `exdark/logging/` | W&B/CSV loggers and training callbacks | Logger selection is configurable |
| `exdark/visulisation/` | Bounding-box drawing and prediction postprocessing | Used by inference and data visualization |
| `external/scores_visualization/` | Small CSV plotting and image-organization utilities | Not part of the main training loop |
| `external/GLARE-inference` | Git submodule for GLARE inference code | Declared but uninitialized in this checkout |
| `external/HVI-CIDNet-inference` | Git submodule for HVI-CIDNet inference code and a remote weight file | Declared but uninitialized in this checkout |
| `scritps/` | Shell and W&B sweep definitions (the directory name is spelled `scritps`) | Not referenced by the README's old `scripts/` paths |
| `tests/` | Unit tests for datasets, filtering, loggers, models, and visualization | Not runnable in the inspected environment because dependencies are absent |

## Actual data and model flow

```text
ExDark download / tracked annotation archive
        |
        v
Makefile preprocessing: flatten -> lowercase -> parse labels -> split
        |
        v
data/dataset/split/{train,val,test}
        |
        v
ExDarkDataModule / Gamma / GaussNoise / precomputed GLARE / precomputed HVI
        |
        | resize to 640 x 640, RGB, float [0, 1], optional augmentation
        v
Torchvision detector OR Hugging Face detector OR COCO category wrapper
        |
        v
Lightning training / validation / test / prediction
        |
        v
TorchMetrics mAP logging OR bounding-box visualization / printed predictions
```

### Enhancement paths

1. **Raw path:** `configs/datamodule/datamodule.yaml` reads the normal split directories.
2. **Gamma path:** `GammaBrightenExDarkDataModule` applies random gamma during training. The audit change makes evaluation gamma explicit and fixed (`eval_gamma: 0.5` in the configuration); this is a new reproducible evaluation setting, not a claim about old runs.
3. **Noise path:** `GaussNoiseExDarkDataModule` implements strong noise degradation. Its YAML now points to that class. Noise variance is converted from 8-bit units to the normalized `[0, 1]` image scale.
4. **GLARE path:** `configs/datamodule/glare.yaml` reads `data/dataset/glare/{train,val,test}_glare`. No main-package code invokes GLARE to create those directories, and the submodule is empty locally.
5. **HVI-CIDNet path:** `configs/datamodule/hvicid.yaml` reads `data/dataset/hvicid/{train,val,test}_lighten`. The Makefile downloads an HVI data archive, but does not run the HVI network in the main pipeline. The submodule is empty locally.
6. **Inference path:** `exdark/modeling/inference.py` loads a detector and runs it on input images. It has no enhancement argument and therefore does not implement enhancement followed by detection.

Thus, the verified architecture is **detector training/evaluation with optional data transforms or pre-enhanced datasets**, not a verified unified enhancement→detection pipeline.

## Module dependencies

- `ExDarkDataset` depends on OpenCV, NumPy, PyTorch, and Albumentations.
- Data modules depend on Lightning and the dataset class.
- Torchvision detectors depend on `BaseDetectorTorchvision`, which depends on `BaseExDarkModule` and TorchMetrics.
- Transformers detectors depend on Hugging Face `AutoModelForObjectDetection` and `AutoImageProcessor`.
- COCO wrappers depend on the base Lightning module and `filter_detections`.
- Training and evaluation instantiate configurations through Hydra and use Lightning `Trainer`.
- Logging originally mixed `lightning` and `pytorch_lightning`; the audit change standardizes imports on `lightning.pytorch`.

## Entry points

| Entry point | Purpose | Required external resources |
|---|---|---|
| `exdark/modeling/train.py` | Fit a configured detector, then test the best checkpoint | ExDark splits, pretrained weights or checkpoint, logger configuration |
| `exdark/modeling/eval.py` | Test a configured detector/checkpoint | ExDark test split and checkpoint/weights |
| `exdark/modeling/inference.py` | Predict images in a directory | Input images, model configuration, optional checkpoint |
| `exdark/modeling/visualizedata.py` | Display test images and target boxes | ExDark test split and a graphical OpenCV backend |
| `Makefile` data targets | Download and prepare ExDark/HVI data | Network access, `wget`, `unzip`, substantial disk space; not run during audit |

## Existing artifacts

- `data/ExDark_Annno.zip`: 7,363 annotation files, 23,710 annotation rows.
- `data/imageclasslist.txt`: 7,363 image metadata rows and the source split assignment.
- `external/scores_visualization/data/*.csv`: reported historical metrics, without raw predictions or checkpoint provenance in this checkout.
- `readme_imgs/*.png`: example detection visualizations; their generating configuration is not recorded.
- No local detector checkpoints, enhancement checkpoints, notebooks, raw prediction files, or generated results directories were found.
