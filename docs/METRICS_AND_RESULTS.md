# Metrics and results

## Evidence policy

This document separates **implemented metrics**, **reported historical values**, and **new experiments**. No numerical result in the last category exists yet. Missing values are marked **NOT EVALUATED**, never estimated.

## Object-detection metrics

| Metric | Meaning | Current implementation/status |
|---|---|---|
| mAP@0.5:0.95 (`map`) | Mean average precision averaged over IoU thresholds 0.50:0.95 | Computed by TorchMetrics `MeanAveragePrecision`; logged as `test_mAP` and, for torchvision detectors, `val_mAP` |
| mAP@0.5 (`map_50`) | AP at IoU 0.50 | Logged as `test_mAP_50` / `val_mAP_50` where implemented |
| mAP@0.75 (`map_75`) | AP at IoU 0.75 | Logged as `test_mAP_75` / `val_mAP_75` where implemented |
| AP per class | Class-specific average precision | Present in the TorchMetrics result object but not consistently logged/exported |
| Precision, recall, F1 | Threshold-dependent detection performance | **NOT IMPLEMENTED** as a complete evaluation output |
| Confusion matrix, TP/FP/FN | Error analysis at a declared confidence/IoU rule | **NOT IMPLEMENTED** |
| Precision-recall curves | Ranking quality across confidence thresholds | **NOT IMPLEMENTED** |
| Confidence distribution/calibration | Reliability of predicted scores | **NOT IMPLEMENTED** |

Torchvision detectors log validation mAP, mAP50, and mAP75. `DetectionTransformer` currently logs validation mAP only; its test path inherits the base test logging. These are different logging surfaces, not evidence that one model family was evaluated with a different metric definition.

## Image-enhancement metrics

| Metric | Reference required? | Status in this project |
|---|---|---|
| PSNR | Yes: valid normal-light reference | **NOT EVALUATED** |
| SSIM | Yes: valid normal-light reference | **NOT EVALUATED** |
| LPIPS | Yes: valid reference and a compatible model | **NOT EVALUATED** |
| NIQE / BRISQUE | No paired reference, but a suitable implementation and representative images are required | **NOT EVALUATED** in the main pipeline |
| Entropy, brightness, contrast, color consistency | Usually no paired reference; definitions must be fixed before comparison | **NOT EVALUATED** |

The external GLARE/HVI repositories contain their own metric code. That code was inspected as third-party source, not executed, and its results are not attributed to this project. Low-light input images must not be treated as normal-light ground truth for PSNR/SSIM/LPIPS.

## Computational performance

Inference time, FPS, CPU/GPU utilization, memory, preprocessing/enhancement/detection latency, parameter counts, model sizes, and MACs/FLOPs are **NOT EVALUATED**. The audit environment has no GPU and no installed ML dependencies. A future profiler must report the exact hardware, precision, batch size, input dimensions, and whether warm-up runs are included.

## Existing reported artifacts

### `external/scores_visualization/data/tiny-data.csv`

- 42 rows.
- Columns: `Name`, `dataset_size`, `freeze_backbone`, `model`, `test_mAP`, `test_mAP_50`.
- Contains historical subset-size and backbone-freezing results for Faster R-CNN, FCOS, and RetinaNet.
- It does not contain raw predictions, checkpoint hashes, image split hashes, hardware details, or enough information to independently reproduce the runs.
- Examples of values stored in that file (reported, not newly calculated): `rcnn-0.005` has `test_mAP=0.4306350350` and `test_mAP_50=0.7206176519`; `golden-sweep-26` has `test_mAP=0.4097984135` and `test_mAP_50=0.6790568829`.

### `external/scores_visualization/data/val_map_across_models.csv`

- 80 rows and 25 columns of historical validation-curve data for Deformable DETR, RetinaNet, FCOS, and Faster R-CNN.
- It is a validation curve export, not a controlled test-set comparison table.

### README and images

The original README contains a results table and two detection visualizations. The table has no run identifiers or configuration manifest, and the images have no recorded generating checkpoint/configuration. They are retained as historical artifacts, not independently validated evidence.

## New experimental results

**NONE GENERATED.** Full detection and enhancement experiments require the source images, model weights, dependencies, and (for GLARE/HVI) a compatible runtime. No comparison table with invented mAP, precision, recall, FPS, or enhancement scores has been created.

See `results/README.md` for the intended output layout.
