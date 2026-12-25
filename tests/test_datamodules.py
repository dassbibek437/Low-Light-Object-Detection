import numpy as np
import torch

from exdark.data.datamodules.exdarkdatamodule import AUGMENTATION_NOISE_VAR_LIMIT
from exdark.data.datamodules.gaussnoisedatamodule import STRONG_NOISE_VAR_LIMIT
from exdark.data.datamodules.gammadatamodule import GammaBrightenExDarkDataModule


def test_gamma_evaluation_transform_is_deterministic():
    datamodule = GammaBrightenExDarkDataModule.__new__(GammaBrightenExDarkDataModule)
    datamodule.eval_gamma = 0.5
    transforms = datamodule.get_eval_transformations()
    image = np.full((8, 8, 3), 0.25, dtype=np.float32)

    first = transforms(image=image, bboxes=[], labels=[])["image"]
    second = transforms(image=image, bboxes=[], labels=[])["image"]

    assert torch.equal(first, second)
    expected = torch.from_numpy(np.power(image, 0.5)).permute(2, 0, 1)
    assert torch.allclose(first, expected, atol=1e-6)


def test_noise_variance_is_expressed_in_normalized_units():
    assert 0 < AUGMENTATION_NOISE_VAR_LIMIT[0] < AUGMENTATION_NOISE_VAR_LIMIT[1] < 1
    assert 0 < STRONG_NOISE_VAR_LIMIT[0] < STRONG_NOISE_VAR_LIMIT[1] < 1
