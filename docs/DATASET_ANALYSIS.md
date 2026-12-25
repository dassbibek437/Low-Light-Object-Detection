# Dataset analysis

## Datasets actually referenced

| Dataset | Role in this repository | Local evidence |
|---|---|---|
| ExDark (Exclusively Dark Image Dataset) | Low-light object-detection images, image-level categories, bounding boxes, and source splits | Class list and annotation ZIP are tracked; images/generated splits are not |
| MS COCO | Pretraining source for Torchvision/Hugging Face detector weights and category mapping | Weights are downloaded at runtime; COCO images/annotations are not included |
| HVI-enhanced ExDark directories | Optional `hvicid` data module input | Paths are configured, but generated enhanced data is absent |
| GLARE-enhanced ExDark directories | Optional `glare` data module input | Paths are configured, but generated enhanced data is absent |
| LOL/LOL-v2 and other enhancement datasets | Mentioned by external GLARE/HVI documentation | Not downloaded or evaluated by the main project |

## ExDark source and publication

- Official repository: <https://github.com/cs-chan/Exclusively-Dark-Image-Dataset>
- Paper: Yuen Peng Loh and Chee Seng Chan, **Getting to Know Low-light Images with The Exclusively Dark Dataset**, *Computer Vision and Image Understanding*, volume 178, pages 30–42, 2019. DOI: <https://doi.org/10.1016/j.cviu.2018.10.010>; arXiv: <https://arxiv.org/abs/1805.11227>.
- The official repository describes 7,363 low-light images from ten illumination conditions and 12 object classes.

## Local metadata audit

The following values were computed read-only from `data/imageclasslist.txt` and `data/ExDark_Annno.zip`; they are not estimates.

| Property | Value |
|---|---:|
| Images listed | 7,363 |
| Annotation files | 7,363 |
| One-to-one image/annotation filename matches | 7,363 / 7,363 |
| Object annotation rows | 23,710 |
| Foreground classes | 12 |
| Train images / boxes | 3,000 / 10,381 |
| Validation images / boxes | 1,800 / 6,212 |
| Test images / boxes | 2,563 / 7,117 |
| Empty annotation files | 1 (`2015_05894.jpg`, train) |

The source annotation files use a `bbGt version=3` header. The preprocessing parser reads the first four numeric fields as `x, y, width, height`, converts them to resized `xyxy` boxes, and ignores the remaining fields. The class-list field is an image/category label; an image can contain annotations from other classes, so class-list labels must not be interpreted as every row's class.

### Annotation distribution

| Class | Boxes | Class | Boxes |
|---|---:|---|---:|
| people | 7,460 | car | 2,927 |
| chair | 2,377 | cup | 1,656 |
| bottle | 1,593 | table | 1,483 |
| boat | 1,389 | bicycle | 1,120 |
| motorbike | 1,072 | dog | 1,018 |
| cat | 909 | bus | 706 |

The class-list split is balanced by image-level category in train (250 per class) and validation (150 per class), but the test split and actual box counts are imbalanced. This can make aggregate mAP hide poor performance on rare classes; per-class AP and box distributions should be reported in future experiments.

## Format and splits

- Source images are expected as JPG/JPEG/PNG files in class directories.
- Annotations are text files named `<image filename>.txt`.
- `Makefile` flattens images/annotations, lowercases names, maps labels, and copies them into `data/dataset/split/{train,val,test}`.
- The source split codes are `1=train`, `2=validation`, and `3=test`.
- The loader resizes every image to 640×640 and normalizes RGB values to `[0, 1]`.

## Data quality: evaluated versus not evaluated

**Evaluated from metadata:** filename coverage, split counts, class/box distributions, and one empty annotation file. The empty file may represent a valid negative image and should be checked visually before being called an error.

**NOT EVALUATED:** original image dimensions, actual illumination measurements, motion blur, sensor noise, over/underexposure, resolution, compression, color distortion, duplicate visual content, annotation box accuracy, and leakage between visually similar frames. The source images are not present in this checkout, and no large dataset was downloaded. These properties require the images and a reproducible inspection script.

## Licensing and redistribution

The official ExDark repository distinguishes software, dataset annotations/metadata, and underlying photographs. It declares BSD-3-Clause for the software license and separate dataset terms/rights notices. The current `DATASET_TERMS.md` (Version 1.0, effective 2026-10-01) permits non-commercial academic research subject to its conditions, requires written confirmation for company-affiliated or company-sponsored research, requires prior written permission for commercial use, and states that **redistribution, sale, sublicensing, mirroring, repackaging, or release of Dataset Materials requires prior written permission**. Underlying photographs and other third-party materials are not covered by those dataset terms. See the official [license](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset/blob/master/LICENSE), [dataset terms](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset/blob/master/Dataset/DATASET_TERMS.md), and [rights notice](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset/blob/master/Dataset/RIGHTS_NOTICE.md).

**Push/redistribution hold:** the checkout tracks `data/ExDark_Annno.zip` and `data/imageclasslist.txt`. Do not push, mirror, or otherwise redistribute those artifacts without reviewing the terms and obtaining the required permission. This audit did not perform a push or any external data upload. This is an engineering compliance note, not legal advice.

## Missing enhanced datasets

No `data/dataset/glare/` or `data/dataset/hvicid/` content is present. Consequently, enhancement quality, cross-configuration detection comparisons, and reference-dependent PSNR/SSIM/LPIPS are **NOT EVALUATED**. Reference-dependent metrics must not be computed against the low-light input as if it were ground truth.
