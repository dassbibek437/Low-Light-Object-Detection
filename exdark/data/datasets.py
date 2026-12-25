"""Dataset loading and preprocessing for the ExDark object-detection data."""

import glob as glob
import os
import random

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class ExDarkDataset(Dataset):
    """Load images and their processed comma-separated ExDark annotations.

    Images are resized to a square target, converted from BGR to RGB, and
    normalized to ``[0, 1]``.  Annotation boxes use ``x, y, width, height`` in
    the source files and are returned as Pascal-VOC ``xyxy`` boxes.

    Args:
        dir_path: Directory containing images and matching ``.txt`` files.
        width: Target image width.
        height: Target image height.
        transforms: Optional Albumentations composition.
        limit_to_n_samples: Optional reproducible random training subset size.
        seed: Seed used only when ``limit_to_n_samples`` is set.
    """

    def __init__(
        self,
        dir_path,
        width,
        height,
        transforms: A.Compose = None,
        limit_to_n_samples: int | None = None,
        seed: int | None = None,
    ):
        self.transforms = transforms
        self.dir_path = dir_path
        self.height = height
        self.width = width
        self.image_file_types = [
            "*.jpg",
            "*.jpeg",
            "*.png",
            "*.JPG",
            "*.JPEG",
            "*.PNG",
        ]
        self.all_image_paths = []
        for file_type in self.image_file_types:
            self.all_image_paths.extend(
                glob.glob(os.path.join(self.dir_path, file_type))
            )
        self.all_images = sorted(
            {os.path.basename(path) for path in self.all_image_paths}
        )
        if limit_to_n_samples is not None:
            if limit_to_n_samples < 0:
                raise ValueError("limit_to_n_samples must be non-negative")
            if limit_to_n_samples > len(self.all_images):
                raise ValueError(
                    "limit_to_n_samples exceeds the number of available images"
                )
            sampler = random.Random(seed) if seed is not None else random
            self.all_images = sampler.sample(self.all_images, limit_to_n_samples)

    def _get_bbox(
        self, raw_bbox: list[float], img_width: float, img_height: float
    ) -> list[float]:
        """Convert an ``xywh`` annotation to a clipped, resized ``xyxy`` box."""
        left, top, box_width, box_height = raw_bbox
        return [
            max((left / img_width) * self.width, 0),
            max((top / img_height) * self.height, 0),
            min(((left + box_width) / img_width) * self.width, self.width),
            min(((top + box_height) / img_height) * self.height, self.height),
        ]

    @staticmethod
    def _boxes_to_area(boxes: torch.Tensor) -> torch.Tensor:
        if boxes.numel() == 0:
            return torch.empty((0,), dtype=boxes.dtype, device=boxes.device)
        return (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])

    def _get_target(self, image: np.ndarray, annot_file_path: str, idx: int):
        boxes = []
        labels = []
        image_width = image.shape[1]
        image_height = image.shape[0]

        with open(annot_file_path, "r") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                object_info = line.strip().split(",")
                if len(object_info) < 5:
                    raise ValueError(
                        f"Malformed annotation at {annot_file_path}:{line_number}"
                    )
                labels.append(int(object_info[0]))
                boxes.append(
                    self._get_bbox(
                        [float(x) for x in object_info[1:5]],
                        image_width,
                        image_height,
                    )
                )

        if boxes:
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        else:
            boxes_tensor = torch.empty((0, 4), dtype=torch.float32)
        labels_tensor = (
            torch.as_tensor(labels, dtype=torch.int64)
            if labels
            else torch.empty((0,), dtype=torch.int64)
        )
        return {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "size": torch.tensor([self.height, self.width]),
            "area": self._boxes_to_area(boxes_tensor),
            "iscrowd": torch.zeros((boxes_tensor.shape[0],), dtype=torch.int64),
            "image_id": torch.tensor([idx]),
        }

    def __getitem__(self, idx):
        image_name = self.all_images[idx]
        image_path = os.path.join(self.dir_path, image_name)
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Unable to read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        if self.height and self.width:
            image_resized = cv2.resize(image, (self.width, self.height))
        else:
            image_resized = image.copy()
        image_resized /= 255.0

        annot_filename = image_name.lower() + ".txt"
        annot_file_path = os.path.join(self.dir_path, annot_filename)
        target = (
            self._get_target(image, annot_file_path, idx)
            if os.path.exists(annot_file_path)
            else None
        )

        if self.transforms:
            if target is not None:
                sample = self.transforms(
                    image=image_resized,
                    bboxes=target["boxes"].tolist(),
                    labels=target["labels"].tolist(),
                )
                boxes = torch.as_tensor(sample["bboxes"], dtype=torch.float32)
                labels = torch.as_tensor(sample["labels"], dtype=torch.int64)
                boxes = (
                    boxes.reshape(-1, 4)
                    if boxes.numel()
                    else torch.empty((0, 4), dtype=torch.float32)
                )
                labels = (
                    labels.reshape(-1)
                    if labels.numel()
                    else torch.empty((0,), dtype=torch.int64)
                )

                # Drop invalid boxes and keep every target field aligned.
                valid = torch.isfinite(boxes).all(dim=1)
                if boxes.numel():
                    valid &= (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
                boxes = boxes[valid]
                labels = labels[valid]
                target["boxes"] = boxes
                target["labels"] = labels
                target["area"] = self._boxes_to_area(boxes)
                target["iscrowd"] = torch.zeros_like(labels)
                image_resized = sample["image"]
            else:
                sample = self.transforms(image=image_resized)
                image_resized = sample["image"]
        return image_resized, target

    def __len__(self):
        return len(self.all_images)
