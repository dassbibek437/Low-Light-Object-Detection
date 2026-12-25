"""Bounding-box visualization and prediction postprocessing utilities."""

import cv2
import numpy as np
import torch

from exdark.data.config import NUM_CLASSES_EXDARK
from exdark.data.preprocess.labels_storage import (
    exdark_coco_like_labels,
    exdark_idx2label,
)

COLORS = [[0, 0, 0], [0, 0, 255]]
COLORS.append([255, 255, 0])
COLORS.append([0, 255, 0])
COLORS.append([0, 255, 255])
COLORS.append([255, 0, 255])
COLORS.append([128, 0, 0])
COLORS.append([128, 128, 0])
COLORS.append([255, 128, 0])
COLORS.append([128, 0, 255])
COLORS.append([0, 128, 128])
COLORS.append([192, 192, 192])
COLORS.append([128, 128, 128])


def draw_text(
    img,
    text,
    font=cv2.FONT_HERSHEY_PLAIN,
    pos=(0, 0),
    font_scale=1,
    font_thickness=1,
    text_color=(0, 0, 255),
    text_color_bg=(0, 0, 0),
):
    x, y = pos
    text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
    text_w, text_h = text_size
    cv2.rectangle(img, pos, (x + text_w, y + text_h), text_color_bg, -1)
    cv2.putText(
        img,
        text,
        (x, y + text_h + font_scale - 1),
        font,
        font_scale,
        text_color,
        font_thickness,
    )
    return text_size


def draw_bbox(img, bbox_pascal_voc, color=(0, 0, 255)):
    cv2.rectangle(
        img,
        (int(bbox_pascal_voc[0]), int(bbox_pascal_voc[1])),
        (int(bbox_pascal_voc[2]), int(bbox_pascal_voc[3])),
        color,
        3,
    )


def draw_bbox_with_text(img, bbox_pascal_voc, text, color=(0, 0, 255)):
    draw_bbox(img, bbox_pascal_voc, color)
    draw_text(
        img,
        text,
        text_color=color,
        pos=(int(bbox_pascal_voc[0]), int(bbox_pascal_voc[1] - 5)),
    )


def _prediction_dict(outputs):
    if isinstance(outputs, dict):
        return outputs
    if isinstance(outputs, (list, tuple)) and outputs and isinstance(outputs[0], dict):
        return outputs[0]
    raise TypeError("Expected a detection dictionary or a batch of dictionaries")


def preprocess_predictions(outputs, threshold):
    """Return aligned CPU NumPy boxes, scores, and labels above ``threshold``."""
    prediction = _prediction_dict(outputs)
    boxes = torch.as_tensor(prediction["boxes"]).detach().cpu()
    scores = torch.as_tensor(prediction["scores"]).detach().cpu()
    labels = torch.as_tensor(prediction["labels"]).detach().cpu()

    if boxes.numel() == 0:
        return (
            np.empty((0, 4), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    keep = scores >= threshold
    return (
        boxes[keep].numpy().astype(np.int32),
        scores[keep].numpy(),
        labels[keep].numpy(),
    )


def _class_name(label):
    label = int(label)
    if label in exdark_idx2label:
        return exdark_idx2label[label]
    if 0 <= label < len(exdark_coco_like_labels):
        return exdark_coco_like_labels[label]
    return str(label)


def print_predictions(boxes, scores, pred_classes):
    for box, score, label in zip(boxes, scores, pred_classes):
        print(f"{_class_name(label)} {int(score * 100)}%")


def draw_bbox_from_preds(image_rgb: np.ndarray, boxes, scores, pred_classes):
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    for box, score, label in zip(boxes, scores, pred_classes):
        class_name = _class_name(label)
        text_to_write = f"{class_name} {int(score * 100)}%"
        color_idx = int(label) % NUM_CLASSES_EXDARK
        color = COLORS[color_idx]
        draw_bbox_with_text(image_bgr, box, text_to_write, color)
    cv2.imshow("Prediction", image_bgr)
    cv2.waitKey(0)


def draw_bbox_from_targets(image_tensor, target: dict):
    image_rgb = image_tensor.permute(1, 2, 0).cpu().numpy()
    if image_rgb.dtype != np.uint8:
        image_rgb = (np.clip(image_rgb, 0, 1) * 255).astype(np.uint8)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    for box_num in range(len(target["boxes"])):
        box = target["boxes"][box_num]
        label_num = target["labels"][box_num].item()
        label_name = exdark_idx2label[label_num]
        color = COLORS[label_num]
        draw_bbox_with_text(image_bgr, box, label_name, color)
    cv2.imshow("Image", image_bgr)
    cv2.waitKey(0)
