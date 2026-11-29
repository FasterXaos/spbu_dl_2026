"""Чтение DRAM и подготовка батчей. Маски VOC переводятся в индексы 0..11."""
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from artseg import config


def read_rgb(path: Path) -> np.ndarray:
    """Читает jpg в RGB. cv2.imread на Windows не открывает путь с буквами вроде é."""
    encoded = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def seed_everything(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _relative_images(root: Path) -> list[Path]:
    return sorted(path.relative_to(root) for path in root.rglob("*.jpg"))


def list_train_records() -> list[dict]:
    records = []
    for relative in _relative_images(config.TRAIN_DIR):
        mask_path = config.LABEL_DIR / relative.with_suffix(".png")
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        records.append(
            {
                "path": relative.as_posix(),
                "image": config.TRAIN_DIR / relative,
                "mask": mask_path,
                "movement": relative.parts[0],
            }
        )
    return records


def list_test_records() -> list[dict]:
    return [
        {
            "path": relative.as_posix(),
            "image": config.TEST_DIR / relative,
            "mask": None,
            "movement": relative.parts[0],
        }
        for relative in _relative_images(config.TEST_DIR)
    ]


def dataset_report(mask_sample: int = 400, seed: int = config.SEED) -> dict:
    train = list_train_records()
    test = list_test_records()
    train_movements = Counter(row["movement"] for row in train)
    test_movements = Counter(row["movement"] for row in test)
    rng = random.Random(seed)
    sample = train if len(train) <= mask_sample else rng.sample(train, mask_sample)
    pixels = Counter()
    for row in sample:
        mask = np.array(Image.open(row["mask"]))
        values, counts = np.unique(mask, return_counts=True)
        for value, count in zip(values.tolist(), counts.tolist()):
            pixels[int(value)] += int(count)
    total = sum(pixels.values()) or 1
    pixel_share = {
        config.CLASS_NAMES.get(class_id, str(class_id)): pixels[class_id] / total
        for class_id in config.CLASS_IDS
    }
    return {
        "train": len(train),
        "test": len(test),
        "train_movements": dict(train_movements),
        "test_movements": dict(test_movements),
        "pixel_share": pixel_share,
        "mask_sample": len(sample),
    }


def make_splits(seed: int = config.SEED) -> tuple[list[dict], list[dict]]:
    groups = defaultdict(list)
    for record in list_train_records():
        groups[record["movement"]].append(record)
    rng = random.Random(seed)
    train, val = [], []
    for records in groups.values():
        rng.shuffle(records)
        val_count = max(1, int(round(len(records) * config.VAL_FRACTION)))
        val.extend(records[:val_count])
        train.extend(records[val_count:])
    return train, val


def resize_pair(image: np.ndarray, mask: np.ndarray | None, size: int, mode: str):
    """Возвращает кадр size x size и геометрию, чтобы вернуть маску к исходному размеру."""
    height, width = image.shape[:2]
    geometry = {"orig_h": height, "orig_w": width, "mode": mode, "top": 0, "left": 0, "nh": size, "nw": size}
    if mode == "stretch":
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        if mask is not None:
            mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
        return image, mask, geometry
    if mode != "pad":
        raise KeyError(f"неизвестный resize {mode}")
    scale = size / max(height, width)
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = image
    geometry.update(top=top, left=left, nh=new_h, nw=new_w)
    if mask is None:
        return canvas, None, geometry
    mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    mask_canvas = np.zeros((size, size), dtype=mask.dtype)
    mask_canvas[top : top + new_h, left : left + new_w] = mask
    return canvas, mask_canvas, geometry


def remap_mask(mask: np.ndarray) -> np.ndarray:
    table = np.full(max(config.CLASS_IDS) + 1, config.IGNORE_INDEX, dtype=np.int64)
    for class_id, index in config.ID_TO_INDEX.items():
        table[class_id] = index
    flat = mask.astype(np.int64)
    known = (flat >= 0) & (flat < len(table))
    out = np.full(flat.shape, config.IGNORE_INDEX, dtype=np.int64)
    out[known] = table[flat[known]]
    return out


def _to_tensor(image: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(config.PLAIN_MEAN).view(3, 1, 1)
    std = torch.tensor(config.PLAIN_STD).view(3, 1, 1)
    return (tensor - mean) / std


def _class_crop(image: np.ndarray, mask: np.ndarray, class_id: int, min_pixels: int = 40, max_side: int = 160):
    """Вырезает один класс по его рамке. Чужие пиксели внутри рамки не переносятся."""
    ys, xs = np.nonzero(mask == class_id)
    if ys.size < min_pixels:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_image = image[y0:y1, x0:x1]
    crop_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint16)
    crop_mask[mask[y0:y1, x0:x1] == class_id] = np.uint16(class_id)
    height, width = crop_mask.shape
    if max(height, width) > max_side:
        scale = max_side / max(height, width)
        resized_h = max(8, int(round(height * scale)))
        resized_w = max(8, int(round(width * scale)))
        crop_image = cv2.resize(crop_image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        crop_mask = cv2.resize(crop_mask, (resized_w, resized_h), interpolation=cv2.INTER_NEAREST)
    if int((crop_mask == class_id).sum()) < min_pixels // 2:
        return None
    return crop_image, crop_mask


def build_paste_bank(records: list[dict], per_class: int = 30, seed: int = config.SEED) -> list:
    """Кропы редких классов из train. Person не копируется: его сеть уже рисует."""
    rare = [class_id for class_id in config.CLASS_IDS if class_id not in (0, 15)]
    buckets = {class_id: [] for class_id in rare}
    order = list(records)
    random.Random(seed).shuffle(order)
    for record in order:
        if all(len(items) >= per_class for items in buckets.values()):
            break
        mask = np.array(Image.open(record["mask"]))
        needed = [
            class_id
            for class_id in rare
            if len(buckets[class_id]) < per_class and np.any(mask == class_id)
        ]
        if not needed:
            continue
        image = read_rgb(record["image"])
        for class_id in needed:
            crop = _class_crop(image, mask, class_id)
            if crop is not None:
                buckets[class_id].append(crop)
    bank = [crop for class_id in rare for crop in buckets[class_id]]
    summary = " ".join(f"{config.CLASS_NAMES[class_id]}={len(buckets[class_id])}" for class_id in rare)
    print(f"paste bank {len(bank)}: {summary}", flush=True)
    if not bank:
        raise RuntimeError("банк вставок пуст")
    return bank


def _paste_crop(image: np.ndarray, mask: np.ndarray, bank: list) -> tuple[np.ndarray, np.ndarray]:
    src_image, src_mask = random.choice(bank)
    height, width = mask.shape
    src_h, src_w = src_mask.shape
    if src_h >= height or src_w >= width:
        scale = min((height - 1) / src_h, (width - 1) / src_w)
        resized_h = max(8, int(src_h * scale))
        resized_w = max(8, int(src_w * scale))
        if resized_h >= height or resized_w >= width:
            return image, mask
        src_image = cv2.resize(src_image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        src_mask = cv2.resize(src_mask, (resized_w, resized_h), interpolation=cv2.INTER_NEAREST)
        src_h, src_w = src_mask.shape
    top = random.randrange(0, height - src_h + 1)
    left = random.randrange(0, width - src_w + 1)
    obj = src_mask > 0
    if not np.any(obj):
        return image, mask
    image = np.array(image, copy=True)
    mask = np.array(mask, copy=True)
    src_mask = src_mask.astype(mask.dtype, copy=False)
    region_image = image[top : top + src_h, left : left + src_w]
    region_mask = mask[top : top + src_h, left : left + src_w]
    np.copyto(region_image, src_image, where=obj[..., None])
    np.copyto(region_mask, src_mask, where=obj)
    return image, mask


class PaintDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        image_size: int,
        resize: str,
        augment: bool = False,
        paste_bank: list | None = None,
    ):
        self.records = records
        self.image_size = image_size
        self.resize = resize
        self.augment = augment
        self.paste_bank = paste_bank

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        image = read_rgb(record["image"])
        mask = None if record["mask"] is None else np.array(Image.open(record["mask"]))
        image, mask, geometry = resize_pair(image, mask, self.image_size, self.resize)
        if self.paste_bank is not None and mask is not None and random.random() < 0.85:
            image, mask = _paste_crop(image, mask, self.paste_bank)
            if random.random() < 0.5:
                image, mask = _paste_crop(image, mask, self.paste_bank)
        if self.augment and random.random() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1])
            if mask is not None:
                mask = np.ascontiguousarray(mask[:, ::-1])
        item = {
            "image": _to_tensor(image),
            "path": record["path"],
            "movement": record["movement"],
            **geometry,
        }
        if mask is not None:
            item["mask"] = torch.from_numpy(remap_mask(mask))
        return item


def collate_paints(batch: list[dict]) -> dict:
    stacked = {
        "image": torch.stack([item["image"] for item in batch]),
        "path": [item["path"] for item in batch],
        "movement": [item["movement"] for item in batch],
        "orig_h": [item["orig_h"] for item in batch],
        "orig_w": [item["orig_w"] for item in batch],
        "top": [item["top"] for item in batch],
        "left": [item["left"] for item in batch],
        "nh": [item["nh"] for item in batch],
        "nw": [item["nw"] for item in batch],
        "mode": [item["mode"] for item in batch],
    }
    if "mask" in batch[0]:
        stacked["mask"] = torch.stack([item["mask"] for item in batch])
    return stacked


def make_loader(records: list[dict], setup: dict, shuffle: bool) -> DataLoader:
    paste_bank = None
    if setup.get("paste") and shuffle:
        paste_bank = build_paste_bank(records)
    dataset = PaintDataset(
        records,
        image_size=int(setup.get("image_size", config.IMAGE_SIZE)),
        resize=setup.get("resize", "stretch"),
        augment=bool(setup.get("augment", False)) and shuffle,
        paste_bank=paste_bank,
    )
    return DataLoader(
        dataset,
        batch_size=int(setup.get("batch_size", config.BATCH_SIZE)),
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_paints,
    )


def balanced_class_weights(records: list[dict], sample: int = 1500, seed: int = config.SEED) -> torch.Tensor:
    """Веса CE по обратному корню частоты пикселя. Редкие классы не забиваются фоном."""
    chosen = records
    if len(records) > sample:
        chosen = random.Random(seed).sample(records, sample)
    counts = np.zeros(config.NUM_CLASSES, dtype=np.float64)
    for record in chosen:
        mask = remap_mask(np.array(Image.open(record["mask"])))
        valid = mask[mask != config.IGNORE_INDEX]
        counts += np.bincount(valid, minlength=config.NUM_CLASSES)
    freq = counts / max(float(counts.sum()), 1.0)
    weights = np.ones(config.NUM_CLASSES, dtype=np.float64)
    present = freq > 0
    weights[present] = 1.0 / np.sqrt(freq[present])
    weights /= max(float(weights[present].mean()), 1e-8)
    weights = np.clip(weights, 0.2, 8.0)
    return torch.tensor(weights, dtype=torch.float32)


def make_loaders(setup: dict, seed: int = config.SEED):
    train_records, val_records = make_splits(seed)
    return (
        make_loader(train_records, setup, shuffle=True),
        make_loader(val_records, setup, shuffle=False),
        train_records,
        val_records,
    )


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """mask: индексы 0..11 или сырые VOC id. Возвращает RGB."""
    palette = np.array(
        [
            [0, 0, 0],
            [31, 119, 180],
            [255, 127, 14],
            [44, 160, 44],
            [214, 39, 40],
            [148, 103, 189],
            [140, 86, 75],
            [227, 119, 194],
            [127, 127, 127],
            [188, 189, 34],
            [23, 190, 207],
            [255, 215, 0],
        ],
        dtype=np.uint8,
    )
    values = mask.astype(np.int64)
    if values.max(initial=0) > config.NUM_CLASSES - 1:
        remapped = remap_mask(values)
        view = np.where(remapped == config.IGNORE_INDEX, 0, remapped)
    else:
        view = np.clip(values, 0, config.NUM_CLASSES - 1)
    return palette[view]


def show_examples(n: int = 4, seed: int = 0) -> None:
    import matplotlib.pyplot as plt

    records = list_train_records()
    chosen = random.Random(seed).sample(records, n)
    figure, axes = plt.subplots(n, 2, figsize=(8, 3.1 * n))
    axes = np.atleast_2d(axes)
    for row, record in enumerate(chosen):
        image = read_rgb(record["image"])
        mask = np.array(Image.open(record["mask"]))
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(record["path"])
        axes[row, 1].imshow(colorize_mask(mask))
        axes[row, 1].set_title("маска")
        axes[row, 0].axis("off")
        axes[row, 1].axis("off")
    plt.tight_layout()
    plt.show()
