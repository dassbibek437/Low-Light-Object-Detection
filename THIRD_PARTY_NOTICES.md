# Third-party notices and attribution

## Main project

The main repository is maintained under `dassbibek437/Low-Light-Object-Detection`. Original development history includes Wojciech/Wojtek Zarzecki; current maintenance and audit modifications are attributed to Bibek Kumar Das. This notice does not claim original authorship of third-party models, datasets, or code.

## ExDark

- Source: <https://github.com/cs-chan/Exclusively-Dark-Image-Dataset>
- Paper: Loh and Chan, *Getting to Know Low-light Images with The Exclusively Dark Dataset*, CVIU 2019.
- The official repository declares BSD-3-Clause for its software license and separate dataset terms/rights notices. The current terms (Version 1.0, effective 2026-10-01) require prior written permission for redistribution/repackaging and for company-affiliated or commercial use. Underlying photographs may have separate rights.
- The tracked `data/ExDark_Annno.zip` and `data/imageclasslist.txt` are dataset artifacts, not original authorship of this project. **Do not push or redistribute them without the required permission and an explicit user decision.** This audit did not push or upload data.

## GLARE

- Official source: <https://github.com/LowLevelAI/GLARE>
- Paper: *GLARE: Low Light Image Enhancement via Generative Latent Feature based Codebook Retrieval*, ECCV 2024, arXiv:2407.12431.
- Integrated submodule fork: `wz7475/GLARE-inference` at `6d7a826f4caaae05e408fada43fc500a0483470a`.
- License: Apache License 2.0. Preserve `LICENSE.txt` in the submodule and the paper citation.

## HVI-CIDNet

- Official source: <https://github.com/Fediory/HVI-CIDNet>
- Paper version integrated by the fork: *You Only Need One Color Space: An Efficient Network for Low-light Image Enhancement*, arXiv:2402.05809 (2024).
- Integrated submodule fork: `wz7475/HVI-CIDNet-inference` at `36a5647c7a5a1e053b7c39df7d8b8b17ceda02d2`.
- License: MIT; official copyright notice includes `Copyright (c) 2024 Fediory Feng`. Preserve the submodule license and paper citation. Later HVI/CVPR 2025 work is a separate version and is not silently substituted for the pinned code.

## Detectors and libraries

Torchvision, Hugging Face Transformers, PyTorch, Lightning, TorchMetrics, Albumentations, OpenCV, and other dependencies retain their respective licenses. Pretrained detector weights and category metadata originate from their respective projects; no license or attribution notice is removed by this repository audit.

## Validation

Submodule contents were inspected through their public GitHub metadata/source at the pinned commits. They were not initialized locally, so their license files must be present after `git submodule update --init --recursive` before redistribution.
