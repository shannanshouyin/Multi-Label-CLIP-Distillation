from pathlib import Path
from typing import Callable, Iterable, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
EXCEL_ZIP_SIGNATURE = b"PK\x03\x04"


def build_transform(image_size: int = 224, train: bool = True) -> Callable:
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class MultiLabelImageDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        labels: Iterable[str],
        transform: Optional[Callable] = None,
        image_size: int = 224,
        train: bool = True,
        data_root: Optional[str] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.data = read_table(self.csv_path)
        self.labels = list(labels)
        self.transform = transform or build_transform(image_size=image_size, train=train)
        self.data_root = Path(data_root) if data_root else None
        self._validate_columns(["filepath", *self.labels])

    def _validate_columns(self, columns: list[str]) -> None:
        missing = [column for column in columns if column not in self.data.columns]
        if missing:
            raise ValueError(f"CSV {self.csv_path} is missing columns: {missing}")

    def _resolve_image_path(self, filepath: str) -> Path:
        path = Path(str(filepath)).expanduser()
        if path.is_absolute():
            return path
        if self.data_root is not None:
            rooted = self.data_root / path
            if rooted.exists():
                return rooted
        csv_relative = self.csv_path.parent / path
        if csv_relative.exists():
            return csv_relative
        return path

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        row = self.data.iloc[index]
        image_path = self._resolve_image_path(row["filepath"])
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        target = torch.tensor(row[self.labels].astype("float32").to_numpy(), dtype=torch.float32)
        return image, target


def read_table(path: Path) -> pd.DataFrame:
    if is_excel_file(path):
        return pd.read_excel(path)

    encodings = ("utf-8", "utf-8-sig", "gb18030", "gbk")
    last_error = None
    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError(
        last_error.encoding,
        last_error.object,
        last_error.start,
        last_error.end,
        f"Failed to read {path} with encodings: {encodings}",
    )


def is_excel_file(path: Path) -> bool:
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return True
    with open(path, "rb") as f:
        return f.read(4) == EXCEL_ZIP_SIGNATURE


class MultiLabelKDDataset(MultiLabelImageDataset):
    def __init__(
        self,
        csv_path: str,
        labels: Iterable[str],
        transform: Optional[Callable] = None,
        image_size: int = 224,
        train: bool = True,
        data_root: Optional[str] = None,
    ) -> None:
        super().__init__(
            csv_path=csv_path,
            labels=labels,
            transform=transform,
            image_size=image_size,
            train=train,
            data_root=data_root,
        )
        self.teacher_labels = [f"t_{label}" for label in self.labels]
        self._validate_columns(self.teacher_labels)

    def __getitem__(self, index: int):
        image, target = super().__getitem__(index)
        row = self.data.iloc[index]
        teacher_prob = torch.tensor(
            row[self.teacher_labels].astype("float32").to_numpy(),
            dtype=torch.float32,
        )
        return image, target, teacher_prob
