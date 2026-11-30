"""VOC dataset adapters aligned with reference label semantics."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

OBJECT_CATEGORIES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


def _read_image_label(file_path: Path) -> dict[str, int]:
    data: dict[str, int] = {}
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            tokens = line.strip().split()
            if len(tokens) < 2:
                continue
            data[tokens[0]] = int(tokens[-1])
    return data


def _read_object_labels(
    root: Path,
    dataset_code: str,
    split: str,
    labels_dir_candidates: list[Path] | None = None,
) -> dict[str, np.ndarray]:
    labels_dir = root / "VOCdevkit" / dataset_code / "ImageSets" / "Main"
    candidates = labels_dir_candidates or [
        labels_dir,
        root.parent / "VOCdevkit" / dataset_code / "ImageSets" / "Main",
    ]
    for candidate in candidates:
        if candidate.exists():
            labels_dir = candidate
            break
    labeled_data: dict[str, np.ndarray] = {}
    num_classes = len(OBJECT_CATEGORIES)

    for class_index, class_name in enumerate(OBJECT_CATEGORIES):
        class_file = labels_dir / f"{class_name}_{split}.txt"
        class_data = _read_image_label(class_file)
        if class_index == 0:
            for name, label in class_data.items():
                labels = np.zeros(num_classes, dtype=np.float32)
                labels[class_index] = label
                labeled_data[name] = labels
        else:
            for name, label in class_data.items():
                if name not in labeled_data:
                    labels = np.zeros(num_classes, dtype=np.float32)
                    labeled_data[name] = labels
                labeled_data[name][class_index] = label

    return labeled_data


def _write_object_labels_csv(csv_path: Path, labeled_data: dict[str, np.ndarray]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as csvfile:
        fieldnames = ["name", *OBJECT_CATEGORIES]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for name, labels in labeled_data.items():
            row = {"name": name}
            for index, category in enumerate(OBJECT_CATEGORIES):
                row[category] = int(labels[index])
            writer.writerow(row)


def read_object_labels_csv(csv_path: Path) -> list[tuple[str, torch.Tensor]]:
    records: list[tuple[str, torch.Tensor]] = []
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row_index, row in enumerate(reader):
            if row_index == 0:
                continue
            if not row:
                continue
            name = row[0].strip()
            labels = np.asarray(row[1 : 1 + len(OBJECT_CATEGORIES)], dtype=np.float32)
            records.append((name, torch.from_numpy(labels)))
    return records


class VocClassificationDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """VOC2007/VOC2012 reader with deterministic label cleaning."""

    def __init__(
        self,
        *,
        root: Path,
        dataset_name: str,
        split: str,
        transform,
        image_dir: Path | None = None,
        csv_path: Path | None = None,
        labels_dir_candidates: list[Path] | None = None,
    ) -> None:
        self.root = root
        self.dataset_name = dataset_name
        self.split = split
        self.transform = transform
        self.image_dir = image_dir or root / "files" / "JPEGImages"
        self.csv_path = csv_path or root / f"classification_{split}.csv"
        self.labels_dir_candidates = labels_dir_candidates
        self._ensure_csv_exists()
        self.records = read_object_labels_csv(self.csv_path)

    def _ensure_csv_exists(self) -> None:
        if self.csv_path.exists():
            return
        dataset_code = "VOC2007" if self.dataset_name == "voc2007" else "VOC2012"
        labeled_data = _read_object_labels(
            self.root,
            dataset_code,
            self.split,
            labels_dir_candidates=self.labels_dir_candidates,
        )
        _write_object_labels_csv(self.csv_path, labeled_data)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        image_name, labels = self.records[index]
        image_file = self.image_dir / f"{image_name}.jpg"
        if not image_file.exists():
            image_file = self.image_dir / f"{image_name.zfill(6)}.jpg"

        image = Image.open(image_file).convert("RGB")
        image_tensor = self.transform(image)
        # Reference labels are usually {-1, 1}; attack engine expects multi-hot {0, 1}.
        cleaned_labels = (labels > 0).to(torch.float32)
        return image_tensor, cleaned_labels, image_file.name

