"""
Inference script for object detection. It uses the hydra framework to load model and path to images.
The model is then used to predict on the images and the results are visualized or printed to the console.
"""

import glob as glob
import os.path
from typing import Literal

import cv2
import hydra
import numpy as np
import torch
from lightning import LightningModule, Trainer
from omegaconf import DictConfig

from exdark.modeling.utils import setup_environment
from exdark.visulisation.bbox import (
    draw_bbox_from_preds,
    preprocess_predictions,
    print_predictions,
)


class InferenceDataset(torch.utils.data.Dataset):
    """
    Dataset class for inference.
    """

    def __init__(self, img_paths: list[str]):
        self.img_paths = img_paths

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Unable to read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        image /= 255.0
        image_input = np.transpose(image, (2, 0, 1)).astype(np.float32)
        return torch.tensor(image_input, dtype=torch.float), img_path


def run_inference(
    dataset: torch.utils.data.Dataset,
    model: LightningModule,
    device: Literal["cpu", "gpu"],
    visualize: bool,
    threshold: float,
):
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
    trainer = Trainer(
        accelerator=device,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    predictions = trainer.predict(model, dataloaders=dataloader)

    for (_, img_path), output in zip(dataloader, predictions):
        image = cv2.imread(img_path[0])
        if image is None:
            raise FileNotFoundError(f"Unable to read image: {img_path[0]}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        print(img_path)
        boxes, scores, pred_classes = preprocess_predictions(output, threshold)
        if visualize:
            draw_bbox_from_preds(image, boxes, scores, pred_classes)
        else:
            print_predictions(boxes, scores, pred_classes)


def load_model(cfg: DictConfig) -> LightningModule:
    """Instantiate from Hydra config and optionally restore a Lightning checkpoint.

    Passing ``cfg.model`` directly to ``load_from_checkpoint`` is invalid because
    it contains Hydra's ``_target_`` and nested optimizer dictionaries.  Loading
    the state dict into the configured module preserves CLI overrides and avoids
    constructing the model twice.
    """
    model: LightningModule = hydra.utils.instantiate(cfg.model)
    if not cfg.ckpt_path:
        return model

    checkpoint = torch.load(cfg.ckpt_path, map_location="cpu")
    state_dict = (
        checkpoint.get("state_dict", checkpoint)
        if isinstance(checkpoint, dict)
        else checkpoint
    )
    if not isinstance(state_dict, dict):
        raise ValueError(f"Invalid checkpoint state dict: {cfg.ckpt_path}")

    incompatible = model.load_state_dict(state_dict, strict=False)
    # TorchMetrics state is implementation-specific and is not a detector
    # weight.  All detector keys must still match exactly.
    missing = [
        key for key in incompatible.missing_keys if not key.startswith("metric.")
    ]
    unexpected = [
        key for key in incompatible.unexpected_keys if not key.startswith("metric.")
    ]
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint does not match the configured model; "
            f"missing={missing}, unexpected={unexpected}"
        )
    return model


def get_image_paths(input_dir: str) -> list[str]:
    if not input_dir:
        raise ValueError("An input image directory must be provided")
    img_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        img_paths += glob.glob(os.path.join(input_dir, ext))
    return sorted(set(img_paths))


@hydra.main(config_path="../../configs", config_name="inference", version_base="1.3")
def main(cfg: DictConfig):
    setup_environment(cfg.seed)
    model = load_model(cfg)
    img_paths = get_image_paths(cfg.input)
    if not img_paths:
        raise ValueError(f"No supported images found in: {cfg.input}")
    dataset = InferenceDataset(img_paths)
    run_inference(dataset, model, cfg.device, cfg.visualize, cfg.threshold)


if __name__ == "__main__":
    main()
