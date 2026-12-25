from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from exdark.modeling.inference import load_model


def test_load_model_restores_state_without_passing_hydra_target():
    cfg = SimpleNamespace(model={"_target_": "example.Model"}, ckpt_path="model.ckpt")
    model = MagicMock()
    model.load_state_dict.return_value = SimpleNamespace(
        missing_keys=[], unexpected_keys=[]
    )
    state_dict = {"model.weight": torch.tensor([1.0])}

    with (
        patch("exdark.modeling.inference.hydra.utils.instantiate", return_value=model),
        patch(
            "exdark.modeling.inference.torch.load",
            return_value={"state_dict": state_dict},
        ),
    ):
        loaded = load_model(cfg)

    assert loaded is model
    model.load_state_dict.assert_called_once_with(state_dict, strict=False)


def test_load_model_rejects_incompatible_detector_weights():
    cfg = SimpleNamespace(model={"_target_": "example.Model"}, ckpt_path="model.ckpt")
    model = MagicMock()
    model.load_state_dict.return_value = SimpleNamespace(
        missing_keys=["model.weight"], unexpected_keys=[]
    )

    with (
        patch("exdark.modeling.inference.hydra.utils.instantiate", return_value=model),
        patch("exdark.modeling.inference.torch.load", return_value={"state_dict": {}}),
    ):
        try:
            load_model(cfg)
        except RuntimeError as error:
            assert "missing=['model.weight']" in str(error)
        else:
            raise AssertionError("Expected incompatible checkpoint to fail")
