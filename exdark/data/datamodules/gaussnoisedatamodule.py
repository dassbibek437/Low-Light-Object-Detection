"""ExDark data module with Gaussian-noise degradation."""

import albumentations as A
from albumentations.pytorch import ToTensorV2

from exdark.data.datamodules.exdarkdatamodule import ExDarkDataModule


# The source values describe 8-bit noise variance.  Images are normalized to
# [0, 1] before augmentation, so convert them to the corresponding variance.
STRONG_NOISE_VAR_LIMIT = (4000.0 / 255**2, 5000.0 / 255**2)


class GaussNoiseExDarkDataModule(ExDarkDataModule):
    """Apply strong Gaussian noise for robustness experiments."""

    def __init__(
        self,
        batch_size: int,
        train_set_path: str,
        val_set_path: str,
        test_set_path: str,
        resize_img_size: int,
        limit_to_n_samples: int | None = None,
        use_augmentations: bool = True,
        seed: int | None = None,
    ):
        super().__init__(
            batch_size,
            train_set_path,
            val_set_path,
            test_set_path,
            resize_img_size,
            limit_to_n_samples,
            use_augmentations,
            seed,
        )

    @staticmethod
    def get_train_transformations() -> A.Compose:
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.5),
                A.HueSaturationValue(p=0.1),
                A.RandomShadow(p=0.3),
                A.GaussNoise(var_limit=STRONG_NOISE_VAR_LIMIT, p=1),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]),
        )

    @staticmethod
    def get_eval_transformations() -> A.Compose:
        return A.Compose(
            [A.GaussNoise(var_limit=STRONG_NOISE_VAR_LIMIT, p=1), ToTensorV2(p=1.0)],
            bbox_params={"format": "pascal_voc", "label_fields": ["labels"]},
        )
