"""Чтение аннотаций и загрузчики."""
import json
from collections import Counter

import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from onepiece import config


def seed_everything(seed: int) -> None:
    """Фиксирует random, numpy и torch."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_label_names() -> list[str]:
    """Имена классов в порядке индекса из labels.json."""
    raw = json.loads(config.LABELS_PATH.read_text(encoding="utf-8"))
    return [raw[str(index)] for index in range(len(raw))]


def load_train_frame() -> pd.DataFrame:
    """Таблица train. Повтор одного и того же файла оставляем один раз."""
    frame = pd.read_csv(config.ANNOTATIONS_PATH)
    frame["image_path"] = frame["image_path"].str.replace("\\", "/", regex=False)
    frame = frame.drop_duplicates("image_path", keep="first").reset_index(drop=True)
    return frame


def dataset_report() -> dict:
    """Сводка для первого анализа: состав, дубли, тест и шаблон сабмита."""
    raw = pd.read_csv(config.ANNOTATIONS_PATH)
    raw["image_path"] = raw["image_path"].str.replace("\\", "/", regex=False)
    duplicated = raw[raw["image_path"].duplicated(keep=False)].sort_values("image_path")
    frame = load_train_frame()
    names = load_label_names()
    counts = frame["class"].value_counts().reindex(names)
    test_files = [path for path in config.TEST_DIR.iterdir() if path.is_file()]
    extensions = Counter(path.suffix.lower() for path in test_files)
    submission = pd.read_csv(config.SUBMISSION_TEMPLATE)
    stems = {path.stem for path in test_files}
    return {
        "annotation_rows": int(len(raw)),
        "unique_train_images": int(len(frame)),
        "duplicate_rows": duplicated,
        "class_counts": counts,
        "label_names": names,
        "test_files": int(len(test_files)),
        "test_extensions": dict(extensions),
        "submission_rows": int(len(submission)),
        "ids_match_test": set(submission["id"]) == stems,
    }


def image_size_frame(limit: int | None = None) -> pd.DataFrame:
    """Ширина и высота train-картинок. limit=None читает все файлы."""
    frame = load_train_frame()
    if limit is not None:
        frame = frame.sample(min(limit, len(frame)), random_state=config.SEED)
    widths, heights = [], []
    for relative in frame["image_path"]:
        with Image.open(config.SPLIT_DIR / relative) as image:
            width, height = image.size
        widths.append(width)
        heights.append(height)
    out = frame[["class", "image_path"]].copy()
    out["width"] = widths
    out["height"] = heights
    return out


def _normalize(pretrained: bool) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if pretrained:
        return config.IMAGENET_MEAN, config.IMAGENET_STD
    return config.PLAIN_MEAN, config.PLAIN_STD


class Letterbox:
    """Вписывает кадр в квадрат целиком и доливает поля цветом нормировки."""

    def __init__(self, size: int, fill: tuple[int, int, int]) -> None:
        self.size = int(size)
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        fitted = ImageOps.contain(image, (self.size, self.size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(fitted, ((self.size - fitted.width) // 2, (self.size - fitted.height) // 2))
        return canvas


def build_transform(
    image_size: int,
    pretrained: bool,
    train: bool,
    resize: str = "stretch",
) -> transforms.Compose:
    """Resize и нормировка.

    stretch сжимает кадр в квадрат. keep сохраняет пропорции: на train случайный кроп,
    на eval меньшая сторона приводится к image_size и берется центральный квадрат.
    pad тоже сохраняет пропорции, но кадр входит целиком: на eval это letterbox,
    на train 75% letterbox и 25% случайный кроп. На train всегда только горизонтальный flip.
    """
    mean, std = _normalize(pretrained)
    if resize == "stretch":
        steps = [transforms.Resize((image_size, image_size))]
        if train:
            steps.append(transforms.RandomHorizontalFlip())
    elif resize == "keep":
        if train:
            steps = [
                transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
            ]
        else:
            steps = [transforms.Resize(image_size), transforms.CenterCrop(image_size)]
    elif resize == "pad":
        fill = tuple(round(channel * 255) for channel in mean)
        letterbox = Letterbox(image_size, fill)
        if train:
            crop = transforms.RandomResizedCrop(
                image_size,
                scale=(0.8, 1.0),
                ratio=(0.75, 1.3333),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
            steps = [
                transforms.RandomChoice([crop, letterbox], p=[0.25, 0.75]),
                transforms.RandomHorizontalFlip(),
            ]
        else:
            steps = [letterbox]
    else:
        raise ValueError(f"Неизвестный resize {resize}")
    steps.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(steps)


def load_rgb(path) -> Image.Image:
    """Открывает картинку в RGB. Палитра с прозрачностью сначала переводится в RGBA."""
    with Image.open(path) as image:
        if image.mode == "P":
            image = image.convert("RGBA")
        return image.convert("RGB")


class ImageTable(Dataset):
    """Картинки из колонки image_path относительно splitted/."""

    def __init__(self, frame: pd.DataFrame, transform: transforms.Compose) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.frame.iloc[index]
        tensor = self.transform(load_rgb(config.SPLIT_DIR / row["image_path"]))
        return tensor, int(row["label"])


class TestIds(Dataset):
    """Тест в порядке id из шаблона сабмита."""

    def __init__(self, ids: list[str], transform: transforms.Compose) -> None:
        by_stem = {path.stem: path for path in config.TEST_DIR.iterdir() if path.is_file()}
        missing = [item for item in ids if item not in by_stem]
        if missing:
            raise FileNotFoundError(f"Нет файлов теста для id: {missing[:5]}")
        self.paths = [by_stem[item] for item in ids]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.transform(load_rgb(self.paths[index]))


def make_splits(seed: int = config.SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Стратифицированный train/val. В файл аннотаций val не записан, делим сами."""
    frame = load_train_frame()
    train_frame, val_frame = train_test_split(
        frame,
        test_size=config.VAL_FRACTION,
        random_state=seed,
        stratify=frame["label"],
    )
    return train_frame.reset_index(drop=True), val_frame.reset_index(drop=True)


def make_full_loader(
    pretrained: bool,
    image_size: int = config.IMAGE_SIZE,
    batch_size: int = config.BATCH_SIZE,
    resize: str = "stretch",
) -> tuple[DataLoader, pd.DataFrame]:
    """Все уникальные train-картинки, без отложенных 20%."""
    frame = load_train_frame()
    loader = DataLoader(
        ImageTable(frame, build_transform(image_size, pretrained, train=True, resize=resize)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
    )
    return loader, frame


def make_loaders(
    pretrained: bool,
    image_size: int = config.IMAGE_SIZE,
    batch_size: int = config.BATCH_SIZE,
    seed: int = config.SEED,
    resize: str = "stretch",
) -> tuple[DataLoader, DataLoader, pd.DataFrame, pd.DataFrame]:
    """Загрузчики текущего прогона. От предыдущих ячеек ноутбука не зависят."""
    train_frame, val_frame = make_splits(seed)
    train_loader = DataLoader(
        ImageTable(train_frame, build_transform(image_size, pretrained, train=True, resize=resize)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
    )
    val_loader = DataLoader(
        ImageTable(val_frame, build_transform(image_size, pretrained, train=False, resize=resize)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
    )
    return train_loader, val_loader, train_frame, val_frame
