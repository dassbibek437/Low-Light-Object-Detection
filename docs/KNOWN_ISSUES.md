# Known issues and audit register

Severity reflects potential impact on experimental validity or execution. “Code changed” means a local patch exists; it does not mean a real model run has verified it. Runtime verification remains pending because dependencies, data, and checkpoints are unavailable.

| Priority | Problem and exact location | Why it matters | Severity | Recommended solution / status |
|---|---|---|---|---|
| P0 | Random gamma in validation/test: `exdark/data/datamodules/gammadatamodule.py`, former `get_eval_transformations` | Different enhanced images can be evaluated across runs/configurations, invalidating paired comparisons | High | Fixed in code with explicit `eval_gamma` (default/config 0.5); runtime test pending |
| P0 | Gaussian-noise YAML selected the base data module: `configs/datamodule/gaussnoise.yaml:1` | The intended strong-noise path was not used | High | Target corrected to `GaussNoiseExDarkDataModule`; runtime test pending |
| P0 | Noise variance used 8-bit-scale values on `[0,1]` float images: `exdarkdatamodule.py` and `gaussnoisedatamodule.py` | Noise could saturate images and invalidate robustness results | High | Variance converted to normalized units; experimental levels still need validation |
| P0 | Empty boxes had shape `(0,)`: `exdark/data/datasets.py`, `_get_target`; `detection_filter.py` | Torchvision/TorchMetrics expect `(0,4)` boxes and can fail or compute incorrect metrics | High | Empty shapes stabilized and target fields kept aligned; regression tests added |
| P0 | Prediction threshold filtered boxes but not scores/labels: `exdark/visulisation/bbox.py`, `preprocess_predictions` | Boxes, scores, and classes could refer to different detections | High | One mask now filters all three outputs; regression test added |
| P0 | Checkpoint loading passed Hydra `_target_`/nested config to Lightning: `exdark/modeling/inference.py`, `load_model` | Checkpoint inference could fail before prediction | High | State-dict loading into the configured model added; real-checkpoint test pending |
| P1 | Transformer inference called `pascal_to_coco(None)`: `exdark/models/exdarkdedicatedmodels/transformers.py`, `forward` | Prediction without targets could fail | High | Targets are optional; transformer prediction postprocessing added; runtime test pending |
| P1 | Transformer evaluation used library default postprocessing threshold: same file, validation/test | Low-score detections could be discarded before mAP | Medium | Postprocessing threshold is explicit and defaults to 0.0; validate against a real model |
| P1 | GLARE/HVI submodules are uninitialized and not imported by main code: `.gitmodules`, `external/`, data modules | The documented enhancement pipeline is not actually executed | High | Open; initialize only with approval and add an explicit enhancement runner |
| P1 | GLARE/HVI input directories do not exist: `configs/datamodule/glare.yaml`, `hvicid.yaml` | Those configurations cannot run from a fresh checkout | High | Open; generate/version enhanced data with provenance before evaluation |
| P1 | `scritps/shell/train_llie.sh` selects COCO wrappers that have no training step | The fine-tuning script can fail at `trainer.fit` | High | Open; use dedicated trainable detectors or implement a deliberate wrapper training path |
| P1 | Evaluation noise remains stochastic: `gaussnoisedatamodule.py:get_eval_transformations` | Noise robustness runs are not paired unless degradation is generated offline with a recorded seed | Medium | Open; implement seeded offline degradation manifests |
| P1 | Default train/eval device is GPU: `configs/train.yaml`, `configs/eval.yaml` | Fresh CPU-only machines fail without an override | Medium | Open in configuration; document `device=cpu` and consider an explicit auto default later |
| P1 | Precision/recall/F1, per-class AP export, confusion matrix, PR curves, and calibration are missing | The requested detection error analysis cannot be performed | High | Open; add a shared evaluation/export module and tests |
| P1 | Enhancement and computational metrics are absent | No valid quality/latency comparison is possible | High | Open; run only after references, weights, and hardware are available |
| P1 | Historical CSV/README results lack raw predictions and run manifests | Results cannot be independently reproduced or statistically compared | High | Open; preserve as reported artifacts and generate new runs with manifests |
| P2 | Full data cleanup deleted all of `data/`: former `Makefile:data-full-cleanup` | Could delete the tracked annotation ZIP and class list | High | Changed to remove generated data while preserving tracked source metadata |
| P2 | Training imported both `lightning` and `pytorch_lightning`: `exdark/logging/callbacks.py`, `loggers.py` | Mixed framework installations can cause logger/Trainer incompatibility | Medium | Imports standardized on `lightning.pytorch`; dependency/runtime test pending |
| P2 | Prediction data module used uninitialized `hparams` and a misspelled attribute: `exdarkdatamodule.py` | Prediction setup could fail | Medium | Hyperparameters saved and prediction dataset attribute corrected |
| P2 | Bounding-box colors looked up incompatible COCO names: `exdark/visulisation/bbox.py` | ExDark aliases such as motorbike/people/table could raise errors | Medium | Colors now use ExDark label indices; regression coverage pending |
| P2 | README referenced `scripts/` while the directory is `scritps/` | Batch commands in the documentation were wrong | Low | Corrected in the rewritten README; commands were not executed |
| P2 | Two W&B sweep files used `datamodule.value` instead of `values`: `scritps/sweeps/eval_*.yaml` | The grid parameter was not expressed using the W&B schema | Medium | Corrected to `values`; sweep execution not tested |
| P2 | Root package metadata/license still contained template text and placeholder copyright | Project identity and attribution were inaccurate | Medium | Description and verified maintainer metadata updated; the original MIT license template remains unchanged pending an explicit licensing decision |
| P2 | Square resize changes aspect ratio: `ExDarkDataset` and configs | Distorted geometry can affect small-object detection and enhancement comparisons | Medium | Open methodological limitation; consider letterboxing with box transformation in a future controlled study |
| P1 | Evaluation sweeps monitored `val_mAP`, but `eval.py` only emits `test_mAP`: `scritps/sweeps/eval_*.yaml` | W&B sweeps had no matching optimization metric | Medium | Changed all three evaluation sweeps to `test_mAP`; sweep execution not tested |
| P1 | Empty raw ExDark annotation (`2015_05894.jpg`) could raise `pandas.errors.EmptyDataError`: `exdark/data/preprocess/parse_anno_files_classes.py` | Data preparation could stop at the known empty annotation | High | Header-only annotations now produce an empty processed annotation; parser test/runtime validation pending |
| P1 | `external/scores_visualization/gamma_preprocessing_for_directory.py` defines gamma but assigns `augmented_img = img` | The script silently performs resize/copy instead of gamma enhancement | High | Open; no experimental behavior was changed. Enable the transform only with a declared gamma and validation |
| P1 | Transformer label semantics are not aligned with Torchvision's background convention: `DetectionTransformer` and `pascal_to_coco` | Hugging Face DETR adds a no-object class; current `num_classes=13` and 1-based labels may leave an unused class or require a deliberate mapping | High | Open; changing `num_labels`/label IDs would alter the model and requires explicit experimental approval |
| P1 | COCO transformer wrapper derived source IDs from list positions: `cocowrappertransformers.py` | Non-contiguous or reordered Hugging Face `id2label` mappings could remap detections to the wrong ExDark class | High | Changed to use actual `id2label` keys; regression test added, runtime validation pending |
| P1 | ExDark terms restrict redistribution/repackaging and company-affiliated use: tracked annotation ZIP/class list | Pushing or mirroring these artifacts without permission may violate dataset terms | High | **Hold push/data redistribution** pending user approval and rights review; no push or external data upload was performed |

## Validation status

- Read-only AST parsing of all Python files: passed after the changes (56 files at the latest check).
- Ruff lint over `exdark`, `tests`, and `external/scores_visualization`: passed after removing four unused imports.
- YAML parsing for 33 configuration/sweep files and TOML parsing for `pyproject.toml`/`pdm.lock`: passed.
- PDM `lock --check`: passed with only an older-PDM-version warning; no dependency re-resolution was performed.
- Shell syntax checks for `scritps/shell/*.sh`: passed.
- `git diff --check`: passed at the last check.
- `pytest tests`: **NOT RUN successfully**. Pytest was installed only in a temporary audit environment; collection failed because Torch, Torchvision, Lightning, Transformers, and other full ML dependencies are absent. The temporary environment has lightweight NumPy/Albumentations/pandas packages, but no test result is claimed.
- Direct Albumentations 1.3.1 checks (without the Torch-dependent `ToTensorV2` import): fixed gamma was deterministic and matched the expected power transform; list/NumPy boxes were accepted; `Compose` was confirmed non-iterable.
- Model training, inference, enhancement, and numerical evaluation: **NOT EVALUATED**.
