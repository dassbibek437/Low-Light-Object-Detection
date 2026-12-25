"""Lightning data module for ExDark images and annotations."""

import albumentations as A
import lightning as L
from albumentations.pytorch import ToTensorV2
from lightning.pytorch.utilities.types import EVAL_DATALOADERS, TRAIN_DATALOADERS
from torch.utils.data import DataLoader

from exdark.data.datasets import ExDarkDataset


# Albumentations 1.3.1 adds Gaussian noise directly to the image array.  The
# dataset supplies float images in [0, 1], so 8-bit variance values must be
# converted to normalized units rather than passed unchanged.
AUGMENTATION_NOISE_VAR_LIMIT = (10.0 / 255**2, 50.0 / 255**2)


class PredictionError(Exception):
    """Raised when prediction data has not been configured."""


class ExDarkDataModule(L.LightningDataModule):
    """Provide train, validation, test, and prediction data loaders."""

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
        super().__init__()
        self.save_hyperparameters()
        self.batch_size = batch_size
        self.resize_img_size = resize_img_size
        self.train_transforms = (
            self.get_train_transformations()
            if use_augmentations
            else self.get_eval_transformations()
        )
        self.eval_transforms = self.get_eval_transformations()
        self.predict_transforms = A.Compose([ToTensorV2(p=1.0)])
        self.train_dataset = ExDarkDataset(
            train_set_path,
            resize_img_size,
            resize_img_size,
            self.train_transforms,
            limit_to_n_samples,
            seed=seed,
        )
        self.val_dataset = ExDarkDataset(
            val_set_path, resize_img_size, resize_img_size, self.eval_transforms
        )
        self.test_dataset = ExDarkDataset(
            test_set_path, resize_img_size, resize_img_size, self.eval_transforms
        )
        self.predict_dataset = None

    @staticmethod
    def get_train_transformations() -> A.Compose:
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.5),
                A.HueSaturationValue(p=0.1),
                A.GaussNoise(var_limit=AUGMENTATION_NOISE_VAR_LIMIT, p=0.3),
                A.GaussianBlur(blur_limit=3, p=0.2),
                A.RandomShadow(p=0.3),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]),
        )

    @staticmethod
    def get_eval_transformations() -> A.Compose:
        return A.Compose(
            [ToTensorV2(p=1.0)],
            bbox_params={"format": "pascal_voc", "label_fields": ["labels"]},
        )

    def setup_predict_data(self, img_dir: str):
        self.predict_dataset = ExDarkDataset(
            img_dir,
            self.resize_img_size,
            self.resize_img_size,
            transforms=self.predict_transforms,
        )

    @staticmethod
    def _collate_fn(batch):
        return tuple(zip(*batch))

    def train_dataloader(self) -> TRAIN_DATALOADERS:
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size, collate_fn=self._collate_fn
        )

    def test_dataloader(self) -> EVAL_DATALOADERS:
        return DataLoader(
            self.test_dataset, batch_size=self.batch_size, collate_fn=self._collate_fn
        )

    def val_dataloader(self) -> EVAL_DATALOADERS:
        return DataLoader(
            self.val_dataset, batch_size=self.batch_size, collate_fn=self._collate_fn
        )

    def predict_dataloader(self):
        if self.predict_dataset is None:
            raise PredictionError("You have to call setup_predict_data")
        return DataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            collate_fn=self._collate_fn,
        )
