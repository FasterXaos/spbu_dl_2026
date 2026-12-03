"""Сборка итоговых масок из уже записанных csv. Тестовые подписи не читаются."""
import csv
from pathlib import Path

import numpy as np

from artseg import config
from artseg.data import list_test_records, read_rgb
from artseg.predict import mask_to_rle, rle_decode, submission_id

DEEPLAB = {
    "r101": "deeplab_voc_r101_gate.csv",
    "r50": "deeplab_voc_gate.csv",
    "fcn": "fcn_resnet101_gate.csv",
    "head": "deeplab_voc_head_gate.csv",
    "dice": "deeplab_voc_r101_dice_gate.csv",
}
# Класс -> операция по маскам DeepLab. Person потом объединяется с головой ResNet-101.
DEEPLAB_RECIPE = {
    3: "or_fcn",
    4: "or_r50",
    5: "or_r50",
    8: "or_r50",
    9: "or_all",
    10: "vote3",
    11: "r101",
    12: "or_r50",
    13: "or_r50_fcn",
    15: "or_r50_fcn",
    16: "vote3",
    17: "r50",
}
YOLO_M = (320, 416, 512, 640, 768)
YOLO_X_SMALL = (416, 512, 640)
YOLO_X_LARGE = (768, 960, 1280)


def _load_csv(path: Path) -> dict[str, str]:
    encoded = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            encoded[row["Id"]] = row["EncodedPixel"]
    return encoded


def _ready(path: Path) -> bool:
    if not path.is_file():
        raise FileNotFoundError(f"Нет сабмита {path}. Сначала выполните прогон, который его пишет.")
    return True


def _decode(table: dict[str, str], path: str, class_id: int, shape: tuple[int, int]) -> np.ndarray:
    rle = table.get(submission_id(path, class_id), "")
    return rle_decode(rle, shape).astype(bool)


def _vote(masks: list[np.ndarray], need: int) -> np.ndarray:
    total = masks[0].astype(np.uint8)
    for mask in masks[1:]:
        total += mask.astype(np.uint8)
    return total >= need


def _union(masks: list[np.ndarray]) -> np.ndarray:
    pred = masks[0].copy()
    for mask in masks[1:]:
        pred |= mask
    return pred


def _deeplab_mask(name: str, masks: dict[str, np.ndarray]) -> np.ndarray:
    r101, r50, fcn, head = masks["r101"], masks["r50"], masks["fcn"], masks["head"]
    if name == "r101":
        return r101
    if name == "r50":
        return r50
    if name == "or_fcn":
        return r101 | fcn
    if name == "or_r50":
        return r101 | r50
    if name == "or_r50_fcn":
        return r101 | r50 | fcn
    if name == "or_all":
        return r101 | r50 | fcn | head
    if name == "vote3":
        return _vote([r101, r50, fcn], 2)
    raise KeyError(name)


def write_deeplab_mix(filename: str = "ensemble_mix_person_dice.csv") -> Path:
    """Смесь DeepLab, которую потом читают оба итоговых файла.

    Для каждого класса своя операция над нулевыми ResNet-101, ResNet-50 и FCN
    и дообученной головой ResNet-50. Маска person дополнительно объединяется
    с головой ResNet-101.
    """
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SUBMISSION_DIR / filename
    tables = {name: _load_csv(config.SUBMISSION_DIR / file_name) for name, file_name in DEEPLAB.items()}
    for file_name in DEEPLAB.values():
        _ready(config.SUBMISSION_DIR / file_name)
    records = list_test_records()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "EncodedPixel"])
        for record in records:
            shape = read_rgb(record["image"]).shape[:2]
            for class_id in config.SCORED_CLASS_IDS:
                masks = {name: _decode(tables[name], record["path"], class_id, shape) for name in tables}
                pred = _deeplab_mask(DEEPLAB_RECIPE[class_id], masks)
                if class_id == 15:
                    pred = pred | masks["dice"]
                writer.writerow([submission_id(record["path"], class_id), mask_to_rle(pred)])
    print(f"submission {path} rows={len(records) * len(config.SCORED_CLASS_IDS)}", flush=True)
    return path


def _yolo_names(sizes_m: tuple[int, ...], sizes_x: tuple[int, ...]) -> list[str]:
    return [f"m{size}" for size in sizes_m] + [f"x{size}" for size in sizes_x]


def _yolo_path(name: str) -> Path:
    variant, size = name[0], name[1:]
    return config.SUBMISSION_DIR / f"yolo11{variant}_{size}_gate.csv"


def _apply_yolo_op(name: str, masks: dict[str, np.ndarray], yolo_keys: list[str], majority: int) -> np.ndarray:
    if name in masks:
        return masks[name]
    yolo = [masks[key] for key in yolo_keys]
    if name == "yolo_majority":
        return _vote(yolo, majority)
    if name == "yolo_union":
        return _union(yolo)
    if name == "with_mix_ge2":
        return _vote(yolo + [masks["mix"]], 2)
    if name == "union_all":
        extra = [masks[key] for key in ("mix", "r101", "r50")]
        return _union(yolo + extra)
    raise KeyError(name)


def _write_yolo_recipe(
    filename: str,
    yolo_keys: list[str],
    recipe: dict[int, str],
    majority: int,
) -> Path:
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SUBMISSION_DIR / filename
    files = {name: _yolo_path(name) for name in yolo_keys}
    files["mix"] = config.SUBMISSION_DIR / "ensemble_mix_person_dice.csv"
    files["r101"] = config.SUBMISSION_DIR / "deeplab_voc_r101_gate.csv"
    files["r50"] = config.SUBMISSION_DIR / "deeplab_voc_gate.csv"
    for file_path in files.values():
        _ready(file_path)
    tables = {name: _load_csv(file_path) for name, file_path in files.items()}
    records = list_test_records()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "EncodedPixel"])
        for record in records:
            shape = read_rgb(record["image"]).shape[:2]
            for class_id in config.SCORED_CLASS_IDS:
                masks = {name: _decode(tables[name], record["path"], class_id, shape) for name in tables}
                pred = _apply_yolo_op(recipe[class_id], masks, yolo_keys, majority)
                writer.writerow([submission_id(record["path"], class_id), mask_to_rle(pred)])
    print(f"submission {path} rows={len(records) * len(config.SCORED_CLASS_IDS)}", flush=True)
    return path


def write_sizes_classwise(filename: str = "ensemble_yolo_sizes_classwise.csv") -> Path:
    """Восемь YOLO, большинство из пяти, плюс смесь DeepLab на отдельных классах."""
    keys = _yolo_names(YOLO_M, YOLO_X_SMALL)
    recipe = {
        3: "x640",
        4: "yolo_majority",
        5: "yolo_majority",
        8: "union_all",
        9: "yolo_majority",
        10: "x416",
        11: "yolo_union",
        12: "yolo_majority",
        13: "x640",
        15: "yolo_majority",
        16: "yolo_union",
        17: "yolo_majority",
    }
    return _write_yolo_recipe(filename, keys, recipe, majority=5)


def write_vote(names: list[str], filename: str = "ensemble_custom", need: int | None = None) -> Path:
    """Голосование по списку уже записанных csv.

    Имя можно передать без .csv. need=None оставляет пиксель, если его видит
    больше половины списка. При двух файлах это пересечение.
    """
    if not names:
        raise ValueError("список моделей пуст")
    paths = []
    for name in names:
        file_name = name if str(name).endswith(".csv") else f"{name}.csv"
        file_path = config.SUBMISSION_DIR / file_name
        _ready(file_path)
        paths.append(file_path)
    if need is None:
        need = (len(paths) // 2) + 1
    tables = [_load_csv(file_path) for file_path in paths]
    records = list_test_records()
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SUBMISSION_DIR / (filename if str(filename).endswith(".csv") else f"{filename}.csv")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "EncodedPixel"])
        for record in records:
            shape = read_rgb(record["image"]).shape[:2]
            for class_id in config.SCORED_CLASS_IDS:
                masks = [_decode(table, record["path"], class_id, shape) for table in tables]
                writer.writerow([submission_id(record["path"], class_id), mask_to_rle(_vote(masks, need))])
    print(f"submission {path} rows={len(records) * len(config.SCORED_CLASS_IDS)}", flush=True)
    return path


def write_xlarge_classwise(filename: str = "ensemble_yolo_xlarge_classwise.csv") -> Path:
    """Одиннадцать YOLO, большинство из шести, плюс те же сети DeepLab."""
    keys = _yolo_names(YOLO_M, YOLO_X_SMALL + YOLO_X_LARGE)
    recipe = {
        3: "x640",
        4: "yolo_majority",
        5: "m512",
        8: "union_all",
        9: "yolo_majority",
        10: "x416",
        11: "yolo_union",
        12: "yolo_majority",
        13: "x640",
        15: "yolo_majority",
        16: "with_mix_ge2",
        17: "x512",
    }
    return _write_yolo_recipe(filename, keys, recipe, majority=6)
