"""COCO multi-label dataset adapter for attack-time loading."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


class COCOMultiLabelDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """COCO loader based on pre-generated annotation JSON files."""

    def __init__(
        self,
        *,
        root: Path,
        split: str,
        transform,
        annotation_json_path: Path | None = None,
        category_json_path: Path | None = None,
        image_dir: Path | None = None,
    ) -> None:
        self.root = root
        self.split = split
        self.transform = transform
        self.annotation_json_path = annotation_json_path or root / f"{split}_anno.json"
        self.category_json_path = category_json_path or root / "category.json"
        self.image_dir = image_dir or self._default_image_dir()
        self.samples = json.loads(self.annotation_json_path.read_text(encoding="utf-8"))
        self.cat2idx = json.loads(self.category_json_path.read_text(encoding="utf-8"))
        self.num_classes = len(self.cat2idx)

    def _default_image_dir(self) -> Path:
        if "adv" in self.split:
            return self.root / self.split
        return self.root / f"{self.split}2014"

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample = self.samples[index]
        file_name = str(sample["file_name"])
        labels = sorted(sample["labels"])
        image_path = self.image_dir / file_name
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image)

        target = torch.zeros(self.num_classes, dtype=torch.float32)
        for label_index in labels:
            target[int(label_index)] = 1.0
        return image_tensor, target, file_name

