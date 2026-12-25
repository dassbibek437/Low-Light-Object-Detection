import numpy as np
import pytest
import torch

from exdark.visulisation.bbox import preprocess_predictions


def test_preprocess_predictions_keeps_boxes_scores_and_labels_aligned():
    outputs = [
        {
            "boxes": torch.tensor(
                [[0.0, 1.0, 10.0, 11.0], [2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0]]
            ),
            "scores": torch.tensor([0.9, 0.4, 0.7]),
            "labels": torch.tensor([1, 2, 3]),
        }
    ]

    boxes, scores, labels = preprocess_predictions(outputs, threshold=0.5)

    assert boxes.shape == (2, 4)
    assert scores.tolist() == pytest.approx([0.9, 0.7])
    assert labels.tolist() == [1, 3]
    assert boxes[0].tolist() == [0, 1, 10, 11]
    assert boxes[1].tolist() == [6, 7, 8, 9]


def test_preprocess_predictions_empty_output_has_stable_shapes():
    outputs = {
        "boxes": torch.empty((0, 4)),
        "scores": torch.empty((0,)),
        "labels": torch.empty((0,), dtype=torch.long),
    }

    boxes, scores, labels = preprocess_predictions(outputs, threshold=0.5)

    assert boxes.shape == (0, 4)
    assert scores.shape == (0,)
    assert labels.shape == (0,)
    assert boxes.dtype == np.int32
