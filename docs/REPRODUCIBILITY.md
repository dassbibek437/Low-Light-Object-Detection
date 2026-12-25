# Reproducibility

## Inspected environment

| Property | Observed value |
|---|---|
| OS / architecture | Linux x86_64 |
| Python | 3.11.2 |
| CPU count | 2 |
| RAM | approximately 3.8 GiB |
| Free storage at inspection | approximately 20 GiB |
| GPU | No `nvidia-smi`; no GPU was assumed or used |
| Initial system Python dependencies | PyTorch, torchvision, Lightning, TorchMetrics, Transformers, Hydra, W&B, and the other full ML/runtime stack were absent |
| Temporary audit environment | `/tmp/exdark-audit-venv` received pytest, Ruff, PDM, PyYAML, and lightweight NumPy/Albumentations/OpenCV/pandas packages for static and focused checks; it does not contain the full ML stack |

A dry-run of the default PyPI PyTorch installation showed that it would pull a multi-GB CUDA stack. Torch/Torchvision and the full project stack were not installed. Therefore runtime tests and experiments are **NOT RUN** in this audit environment.

## Dependency setup

The project declares Python `>=3.10` in `pyproject.toml`. PDM is the primary documented installer; `pip install .` is an alternative. `pdm.lock` pins, among others, torch 2.5.1, torchvision 0.20.1, Lightning 2.5.0.post0, torchmetrics 1.6.1, Transformers 4.47.1, Albumentations 1.3.1, and NumPy 1.26.4. Do not hand-edit the lock file; regenerate it with PDM after reviewing dependency constraints.

Recommended setup on a suitable machine:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pdm install
# or: python -m pip install .
```

The external GLARE and HVI inference repositories document older, separate environments (GLARE: Python 3.8/CUDA 11.3; HVI: Python 3.7/PyTorch 1.13.1). Use isolated environments and verify compatibility rather than merging those requirements blindly into the main project.

## Data and submodules

No dataset download or submodule initialization was performed. On a machine with sufficient storage and with the user's approval:

```bash
git submodule update --init --recursive
make data-setup
```

`make data-setup` downloads large external archives and runs preprocessing/cleanup targets. Review `Makefile` first. The tracked `data/ExDark_Annno.zip` and `data/imageclasslist.txt` must be preserved. The revised `data-full-cleanup` target removes generated data but intentionally preserves those tracked files.

GLARE weights are external downloads described by its README. The HVI submodule's pinned tree contains `weights/best_SSIM.pth`, but the submodule is empty in this checkout. No checkpoint hash or enhanced image should be assumed until the actual files are inspected.

## Commands

These commands require the resources above and are documentation, not commands executed during the audit:

```bash
# CPU override is necessary on a machine without a GPU.
python exdark/modeling/train.py experiment=fcos_exp device=cpu logger=csv
python exdark/modeling/eval.py model=wrapperfasterrcnn datamodule=datamodule device=cpu logger=csv ckpt_path=/path/to/checkpoint.ckpt
python exdark/modeling/inference.py model=fasterrcnn input=/path/to/images device=cpu visualize=false threshold=0.5 ckpt_path=/path/to/checkpoint.ckpt
pytest tests
```

Use `logger=csv` to avoid requiring a W&B token. Do not put tokens in configuration files or commit `.env`.

## Seeds and run manifests

- Global train/eval seed: `12345` in `configs/train.yaml` and `configs/eval.yaml`.
- Visualization seed: `12345` in `configs/visualizedata.yaml`.
- Data-module subset seed now uses Hydra's global `seed` interpolation.
- Inference seed defaults to `null`.
- Gamma evaluation is explicitly configurable with `eval_gamma`; the current YAML value is `0.5`.
- Noise evaluation and some augmentations remain stochastic unless an offline seeded degradation manifest is introduced.

Every future experiment should save a manifest containing the exact CLI/YAML, package versions, checkpoint SHA256, dataset split and image hashes, seed, thresholds, hardware, and raw predictions. A seed alone does not make different model/data configurations directly comparable.

## Git identity and history audit

- `origin` points to `https://github.com/dassbibek437/Low-Light-Object-Detection.git`; no alternate remote was found.
- The local checkout is shallow at `76a8c5e0beb2cd9cebe82ecdad62e60452e11591` (`Initial project upload`).
- GitHub shows that commit's parent as `3194f03e3531e48a03995179e7155d46133cad09`; the upload commit is authored by Bibek Kumar Das, and earlier commits are authored by Wojtek Zarzecki. Thus the remote is not a fresh root-only history. The existing metadata email for Bibek is `dassbibek437@gmail.com`; no new identity or email was invented.
- No history rewrite, force-push, branch switch, or remote deletion was performed. Replacing public history would be destructive and requires separate explicit approval.
- The latest upload changed submodule URLs from SSH to HTTPS; the pinned submodule commits remain `6d7a826…` (GLARE) and `36a5647…` (HVI-CIDNet).

## Validation boundary

Static AST parsing, shell syntax checks, and diff checks can be run without ML dependencies. They do not replace unit tests, checkpoint loading tests, data-loader tests, or numerical experiments. Those remain explicitly pending.
