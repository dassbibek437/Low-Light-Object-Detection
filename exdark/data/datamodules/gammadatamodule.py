"""Gamma-corrected ExDark data module."""

import albumentations as A
from albumentations.pytorch import ToTensorV2

from exdark.data.datamodules.exdarkdatamodule import ExDarkDataModule


class GammaBrightenExDarkDataModule(ExDarkDataModule):
    """Apply random gamma augmentation for training and fixed gamma at eval.

    Albumentations' ``RandomGamma`` values are percentages: the existing
    training range ``(40, 60)`` corresponds to gamma values 0.4–0.6.  Evaluation
    uses an explicit fixed value (0.5 by default) so repeated evaluations do not
    draw a new random enhancement for every image.
    """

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
        eval_gamma: float | None = 0.5,
    ):
        if eval_gamma is not None and eval_gamma <= 0:
            raise ValueError("eval_gamma must be positive or None")
        self.eval_gamma = eval_gamma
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
        # The base class saves its own arguments; retain the subclass-specific
        # evaluation setting in checkpoints as well.
        self.hparams["eval_gamma"] = eval_gamma

    @staticmethod
    def get_train_transformations() -> A.Compose:
        return A.Compose(
            [
                A.RandomGamma(gamma_limit=(40, 60), p=1.0),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.5),
                A.HueSaturationValue(p=0.1),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]),
        )

    def get_eval_transformations(self) -> A.Compose:
        transforms = []
        if self.eval_gamma is not None:
            # Albumentations 1.3.1 has RandomGamma but no deterministic Gamma
            # transform.  A zero-width range makes its sampled value fixed.
            gamma_percent = self.eval_gamma * 100
            transforms.append(
                A.RandomGamma(gamma_limit=(gamma_percent, gamma_percent), p=1.0)
            )
        transforms.append(ToTensorV2(p=1.0))
        return A.Compose(
            transforms,
            bbox_params={"format": "pascal_voc", "label_fields": ["labels"]},
        )
