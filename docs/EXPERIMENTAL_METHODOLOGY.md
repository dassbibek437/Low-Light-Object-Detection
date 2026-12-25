# Experimental methodology

## Configured values found in the implementation

Values below are configuration values, not measurements from a completed run.

| Parameter | Actual configured value and location | Audit note |
|---|---|---|
| Image size | `resize_img_size: 640` in `configs/datamodule/*.yaml`; loader produces 640×640 | Square resizing discards aspect ratio; this should be explicitly acknowledged |
| Training batch size | 16 in data-module YAML; 8 in `configs/experiment/exp1.yaml`; 4 in subset shell/sweep scripts | Batch size affects optimization and must be recorded per run |
| Inference batch size | 1 in `run_inference` | Fixed in code |
| Seed | 12345 in `configs/train.yaml` and `configs/eval.yaml`; 12345 in `configs/visualizedata.yaml`; inference default is `null` | Data-module subset seed now interpolates the global seed |
| Device | `gpu` for train/eval; `cpu` for inference | CPU users must override train/eval with `device=cpu` |
| Epochs | 80 maximum / 30 minimum in `configs/trainer/trainer.yaml`; 81 in `exp1.yaml` | Early stopping monitors `val_mAP` |
| Optimizer | SGD with momentum 0.9 and weight decay 0.0005 for Faster R-CNN/RetinaNet/FCOS; AdamW with weight decay 0.0001 for transformer configs | See model YAML for exact per-model settings |
| Learning rates | Faster R-CNN head 0.005/backbone 0.0005; RetinaNet 0.002/0.0002; FCOS 0.001/0.0001; DETR variants are listed in their YAML files | Values are not universally appropriate; no tuning evidence is included |
| Schedulers | MultiStepLR for Faster R-CNN/RetinaNet and `def_detr`; ExponentialLR for FCOS is `null`; DETR variants use ExponentialLR or MultiStepLR as configured | FCOS has no scheduler |
| Losses | Torchvision detection losses summed in `BaseDetectorTorchvision`; Hugging Face `outputs.loss` and `loss_dict` for transformers | No custom loss is defined locally |
| Confidence threshold | Inference YAML `threshold: 0.5`; transformer postprocessing now defaults to 0.0 so mAP can use the full score ranking | The two thresholds serve different purposes and must not be conflated |
| IoU/NMS | Not explicitly configured locally | Delegated to Torchvision/Hugging Face/TorchMetrics defaults; record versions before reproduction |
| Normalization | RGB float `[0, 1]` in `ExDarkDataset` and inference dataset | No dataset-level mean/std normalization; library processors may apply their own normalization |
| Augmentations | Horizontal flip, brightness/contrast, hue/saturation/value, Gaussian noise, blur, and random shadow in the raw training module | Gamma and strong-noise modules define separate transform lists |
| Train/validation/test split | 3,000 / 1,800 / 2,563 images from the ExDark source metadata | Split assignment comes from the source class list, not a new random split |
| Precision | No explicit mixed-precision setting in the main trainer | Default PyTorch/Lightning precision; GLARE external code separately uses CUDA AMP |

## Existing experiment scripts

- `scritps/shell/eval_baselines.sh`: evaluates four COCO wrappers on the raw data module.
- `scritps/shell/eval_llie_on_baselines.sh`: evaluates wrappers on raw, gamma, and HVI data modules.
- `scritps/shell/train_backbone_on_off.sh`: trains four dedicated detectors with backbone freezing on/off.
- `scritps/shell/train_llie.sh`: attempts to train COCO wrappers on raw/HVI/gamma data; these wrappers do not implement a training step, so this path requires correction or removal from the documented workflow.
- `scritps/shell/train_subset_data.sh`: sweeps subset sizes and backbone freezing.
- W&B sweep YAML files define corresponding grids. The audit corrected the invalid `datamodule.value` key to `values` in two evaluation sweeps.

## Proposed experiments — none completed by this audit

| ID | Research question and hypothesis | Required setup and metrics | Status |
|---|---|---|---|
| A. Raw baseline | Does the detector fail because of illumination rather than architecture? | Same ExDark test images, detector checkpoint, thresholds, and seeds; mAP50, mAP50:95, per-class AP, precision/recall at a declared threshold | **NOT RUN** — data/images/weights/dependencies unavailable |
| B. GLARE-enhanced detector input | Does GLARE improve detection without merely adding artifacts? | Generate GLARE outputs with pinned weights; evaluate identical images and detector settings; compare mAP, latency, and visual artifacts | **NOT RUN** — submodule/weights/images absent |
| C. HVI-CIDNet-enhanced detector input | Does HVI-CIDNet provide a useful enhancement prior? | Same protocol as B with the pinned HVI checkpoint | **NOT RUN** — submodule/weights/images absent |
| D. Enhancement-method comparison | Which method gives the best detection/quality/latency trade-off? | Raw, fixed gamma, GLARE, HVI-CIDNet on identical splits; paired comparisons and confidence intervals | **NOT RUN** |
| E. Degradation robustness | How do noise, blur, resolution, and compression affect detection? | Seeded offline degradations at declared levels; report degradation-specific mAP and error analysis | **NOT RUN** — current eval noise is stochastic and no images are available |
| F. Confidence calibration | Does enhancement improve reliability as well as ranking? | Collect scores and correctness; evaluate ECE/reliability diagrams before and after enhancement | **NOT RUN** — calibration metrics are not implemented |
| G. Ablations | Which component causes an observed change? | Backbone frozen/unfrozen, with/without enhancement, with/without fine-tuning; controlled seeds and repeated runs | **NOT RUN** |
| H. Cross-dataset generalization | Does the approach transfer to unseen low-light domains? | Evaluate on an independently sourced low-light detection dataset with compatible labels and license | **NOT RUN** — no second detection dataset is present |

For every future run, save the exact YAML/CLI configuration, dependency versions, checkpoint hash, image split/hash, seed, thresholds, and raw predictions. A single aggregate mAP is insufficient to establish statistical or practical significance.
