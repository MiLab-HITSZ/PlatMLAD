"""NUS-WIDE dataset adapter aligned with reference annotation rules."""

from __future__ import annotations

import ast
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

NUSWIDE_TAGS = [
    "airport",
    "animal",
    "beach",
    "bear",
    "birds",
    "boats",
    "book",
    "bridge",
    "buildings",
    "cars",
    "castle",
    "cat",
    "cityscape",
    "clouds",
    "computer",
    "coral",
    "cow",
    "dancing",
    "dog",
    "earthquake",
    "elk",
    "fire",
    "fish",
    "flags",
    "flowers",
    "food",
    "fox",
    "frost",
    "garden",
    "glacier",
    "grass",
    "harbor",
    "horses",
    "house",
    "lake",
    "leaf",
    "map",
    "military",
    "moon",
    "mountain",
    "nighttime",
    "ocean",
    "person",
    "plane",
    "plants",
    "police",
    "protest",
    "railroad",
    "rainbow",
    "reflection",
    "road",
    "rocks",
    "running",
    "sand",
    "sign",
    "sky",
    "snow",
    "soccer",
    "sports",
    "statue",
    "street",
    "sun",
    "sunset",
    "surf",
    "swimmers",
    "tattoo",
    "temple",
    "tiger",
    "tower",
    "town",
    "toy",
    "train",
    "tree",
    "valley",
    "vehicle",
    "water",
    "waterfall",
    "wedding",
    "whales",
    "window",
    "zebra",
]


class NUSWideDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """NUS-WIDE loader with tag-list parsing from the reference CSV format."""

    def __init__(
        self,
        *,
        root: Path,
        split: str,
        transform,
        annotation_csv_path: Path | None = None,
        image_dir: Path | None = None,
    ) -> None:
        self.root = root
        self.split = split
        self.transform = transform
        self.annotation_csv_path = annotation_csv_path or root / f"nus_wide_data_{split}.csv"
        self.image_dir = image_dir or root / "images"
        self.images: list[tuple[str, torch.Tensor]] = []
        self._load_annotations()

    def _load_annotations(self) -> None:
        with self.annotation_csv_path.open("r", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            for row_index, row in enumerate(reader):
                if row_index == 0:
                    continue
                if len(row) < 2:
                    continue
                file_name = row[0].split("/")[-1]
                tag_names = ast.literal_eval(row[1])
                labels = torch.zeros(len(NUSWIDE_TAGS), dtype=torch.float32)
                for tag_name in tag_names:
                    if tag_name in NUSWIDE_TAGS:
                        labels[NUSWIDE_TAGS.index(tag_name)] = 1.0
                self.images.append((file_name, labels))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        file_name, labels = self.images[index]
        image = Image.open(self.image_dir / file_name).convert("RGB")
        image_tensor = self.transform(image)
        return image_tensor, labels.clone(), file_name

