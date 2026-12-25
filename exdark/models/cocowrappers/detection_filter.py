"""Filter COCO detections and remap them to the ExDark label space."""

import torch


def _as_tensor(value, dtype=None):
    """Convert tensor or list inputs without unnecessarily copying tensors."""
    if torch.is_tensor(value):
        return value.to(dtype=dtype) if dtype is not None else value
    if (
        isinstance(value, (list, tuple))
        and value
        and all(torch.is_tensor(item) for item in value)
    ):
        value = torch.stack(list(value))
    return torch.as_tensor(value, dtype=dtype)


def filter_detections(detections: list[dict], categories_map: dict) -> list[dict]:
    """Keep categories present in ``categories_map`` and remap their labels.

    The input dictionaries follow the torchvision detection convention with
    ``boxes`` (xyxy), ``labels``, and ``scores`` tensors.  Boxes and scores are
    indexed with the same mask so their rows cannot become misaligned.  Empty
    results retain the shapes expected by TorchMetrics: ``(0, 4)`` for boxes
    and ``(0,)`` for labels and scores.
    """
    filtered_detections_list = []
    for detections_dict in detections:
        boxes = _as_tensor(detections_dict["boxes"], dtype=torch.float32)
        labels = _as_tensor(detections_dict["labels"], dtype=torch.long)
        scores = _as_tensor(detections_dict["scores"], dtype=torch.float32)

        if boxes.numel() == 0:
            boxes = torch.empty((0, 4), dtype=boxes.dtype, device=boxes.device)
        else:
            boxes = boxes.reshape(-1, 4)
        labels = labels.reshape(-1)
        scores = scores.reshape(-1)

        keep_mask = torch.zeros(labels.shape, dtype=torch.bool, device=labels.device)
        mapped_labels = labels.clone()
        for source_label, target_label in categories_map.items():
            source_mask = labels == source_label
            keep_mask |= source_mask
            mapped_labels[source_mask] = target_label

        filtered_detections_list.append(
            {
                "boxes": boxes[keep_mask.to(boxes.device)],
                "labels": mapped_labels[keep_mask],
                "scores": scores[keep_mask.to(scores.device)],
            }
        )
    return filtered_detections_list
