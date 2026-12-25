from types import SimpleNamespace
from unittest.mock import MagicMock

from exdark.logging.callbacks import LogTransformationCallback


class FakeTransform:
    pass


def test_transformation_logger_handles_albumentations_compose():
    callback = LogTransformationCallback()
    callback.get_explicit_params = MagicMock(return_value={})
    compose = SimpleNamespace(transforms=[FakeTransform()])

    logged = callback.get_loggable_format(compose)

    assert logged == [{"transform_name": "FakeTransform", "params": {}}]
    callback.get_explicit_params.assert_called_once()
