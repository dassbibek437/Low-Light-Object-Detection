# Model analysis

## Inventory

The implementation uses library implementations rather than from-scratch ports of every paper. The COCO wrappers are adapters around pretrained detectors, not additional architectures. SSD300/VGG16 weights are read only for COCO category metadata in `labels_storage.py`; SSD is not instantiated as a detector in this project.

| Implementation in this repository | Full model / paper | Official source | Purpose and input/output | Pretraining and checkpoint status |
|---|---|---|---|---|
| `fasterrcnn_resnet50_fpn_v2` in `exdark/models/exdarkdedicatedmodels/fasterrcnn.py` | Faster R-CNN, Ren et al., 2015 | [Original project](https://github.com/ShaoqingRen/faster_rcnn); [Torchvision implementation](https://pytorch.org/vision/main/models/faster_rcnn.html) | Two-stage detector; RGB image tensor(s) to boxes, labels, scores | Torchvision COCO weights by default; ExDark head replaced with 13 classes including background. No local checkpoint |
| `retinanet_resnet50_fpn_v2` in `retinanet.py` | RetinaNet / Focal Loss for Dense Object Detection, Lin et al., 2017 | [Paper](https://arxiv.org/abs/1708.02002); [Torchvision implementation](https://pytorch.org/vision/main/models/retinanet.html) | One-stage anchor-based detector; same detection output convention | Torchvision COCO V1 weights by default; classification head replaced. No local checkpoint |
| `fcos_resnet50_fpn` in `fcos.py` | FCOS: Fully Convolutional One-Stage Object Detection, Tian et al., ICCV 2019 | [Official FCOS repository](https://github.com/tianzhi0549/FCOS); [Torchvision implementation](https://pytorch.org/vision/main/models/fcos.html) | Anchor-free, proposal-free one-stage detector | Torchvision COCO weights by default; classification head replaced. No local checkpoint |
| `facebook/detr-resnet-50` through `DetectionTransformer` | DETR: End-to-End Object Detection with Transformers, Carion et al., 2020 | [Official DETR repository](https://github.com/facebookresearch/detr); [Hugging Face model](https://huggingface.co/facebook/detr-resnet-50) | Transformer detector with set prediction; image processor to model output | Hugging Face pretrained model with mismatched output head reinitialized for ExDark. No local checkpoint |
| `SenseTime/deformable-detr` and `.../deformable-detr-with-box-refine-two-stage` | Deformable DETR, Zhu et al., 2020; ICLR 2021 | [Official Deformable DETR repository](https://github.com/fundamentalvision/Deformable-DETR); [Hugging Face model](https://huggingface.co/SenseTime/deformable-detr) | Deformable-attention transformer detector; two configuration variants | Hugging Face pretrained models; output head adapted. No local checkpoint |
| `COCOWrapperTorchvision` / `COCOWrapperTransformers` | COCO-to-ExDark category adapter around the detectors above | Implemented locally | Filters COCO categories and remaps labels to the 12 ExDark classes | Uses the pretrained detector selected by the wrapper YAML; no separate trained checkpoint in the repository |
| GLARE inference submodule | GLARE: Low Light Image Enhancement via Generative Latent Feature based Codebook Retrieval, ECCV 2024 | [Official GLARE repository](https://github.com/LowLevelAI/GLARE); [paper](https://arxiv.org/abs/2407.12431) | Learned low-light image enhancement; RGB image to enhanced RGB image | Pinned fork commit `6d7a826f4caaae05e408fada43fc500a0483470a`; weights are external downloads, not present locally |
| HVI-CIDNet inference submodule | You Only Need One Color Space: An Efficient Network for Low-light Image Enhancement, 2024 | [Official HVI-CIDNet repository](https://github.com/Fediory/HVI-CIDNet); [paper](https://arxiv.org/abs/2402.05809) | HVI color-space and CIDNet enhancement; RGB image to enhanced RGB image | Pinned fork commit `36a5647c7a5a1e053b7c39df7d8b8b17ceda02d2`; remote tree contains `weights/best_SSIM.pth` (about 7.97 MB), but it is not initialized locally |
| Albumentations gamma/noise transforms | Classical image degradation/enhancement operations, not neural models | [Albumentations](https://github.com/albumentations-team/albumentations) | Image-only transforms used by data modules | No checkpoint; deterministic evaluation gamma is now configurable |

## Why these models were selected

The README describes a benchmark across Faster R-CNN, RetinaNet, FCOS, and Deformable DETR, with COCO baseline adapters and low-light preprocessing. The YAML files confirm those choices. The project also includes a standard DETR configuration and a second Deformable DETR variant. This is a model-diversity benchmark; the repository does not contain evidence for a new detector architecture or a new enhancement algorithm.

## Parameters, size, and computational complexity

**NOT MEASURED.** No model checkpoints are present locally, the runtime dependencies are not installed, and no GPU is available. Parameter counts, checkpoint sizes, MACs/FLOPs, and latency must be measured with the exact pinned weights and input size. Values from a different backbone, input resolution, or framework must not be copied into this project's results.

## Implementation fidelity and limitations

- Torchvision and Hugging Face implementations provide the detector architectures; exact paper fidelity depends on their versions and pretrained weights.
- The ExDark heads are replaced or resized for 12 foreground classes plus background. This is an adaptation, not a from-scratch reproduction of the original training recipe.
- The main code does not invoke GLARE or HVI-CIDNet. Their presence as submodules does not establish that an enhancement experiment was run.
- The pinned HVI fork is an inference adaptation of the 2024 paper. The current official HVI repository also describes later HVI/CVPR 2025 work; those later models must not be conflated with the pinned checkpoint.
- No confidence calibration, per-class AP logging, confusion matrix, enhancement metric evaluation, or runtime profiling is implemented in the main evaluation path.

## References

- [ExDark dataset and paper](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset)
- [GLARE paper and official code](https://github.com/LowLevelAI/GLARE)
- [HVI-CIDNet paper and official code](https://github.com/Fediory/HVI-CIDNet)
- [FCOS paper/code](https://github.com/tianzhi0549/FCOS)
- [Deformable DETR paper/code](https://github.com/fundamentalvision/Deformable-DETR)
