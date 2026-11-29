"""Готовый DeepLabV3 с весами Pascal VOC.

Нулевой прогон только считает маски. train_voc_head доучивает голову классификатора
на картинах: backbone заморожен, две эпохи, короткая сторона 384.
Вероятности — softmax по 21 классу VOC. Маска класса — порог 0.5.
Поверх этого каждый класс можно выключить, если уверенность ниже порога с val.
"""
import csv
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

from artseg import config
from artseg.data import list_test_records, make_splits, read_rgb, seed_everything
from artseg.predict import (
    EMPTY_RLE,
    _kaggle_summary,
    _pair_dice,
    _print_kaggle,
    mask_to_rle,
    submission_id,
)

_GATE_SCORES = ("mean_on_mask", "max_prob", "area", "expected_area")
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
HEAD_NAME = "deeplab_voc_head"


def load_deeplab(checkpoint: Path | str | None = None):
    """Модель и штатное преобразование для теста: короткая сторона 520, нормы ImageNet.

    checkpoint подменяет веса после загрузки VOC. Архитектура остается той же.
    """
    torch.set_num_threads(6)
    weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    model = deeplabv3_resnet50(weights=weights)
    if checkpoint is not None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, weights.transforms()


def _resize_short(image: np.ndarray, mask: np.ndarray | None, short: int):
    height, width = image.shape[:2]
    scale = short / min(height, width)
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if mask is None:
        return image, None
    mask = cv2.resize(mask.astype(np.int32), (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return image, mask


def _imagenet_tensor(image: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div_(255.0)
    mean = tensor.new_tensor(_IMAGENET_MEAN).view(3, 1, 1)
    std = tensor.new_tensor(_IMAGENET_STD).view(3, 1, 1)
    return (tensor - mean) / std


def _voc_target(mask: np.ndarray) -> torch.Tensor:
    """Номер VOC на пикселе. Чужой номер становится 255 и в loss не входит."""
    target = torch.from_numpy(np.ascontiguousarray(mask)).long()
    target[(target < 0) | (target > 20)] = 255
    return target


def _frame_kaggle(logits: torch.Tensor, target: torch.Tensor) -> float:
    """Средний Dice кадра по 12 оцениваемым классам. Порог канала 0.5, пустая пара = 1."""
    probs = torch.softmax(logits, dim=1)[0]
    true = target[0]
    scores = []
    for class_id in config.SCORED_CLASS_IDS:
        pred = (probs[class_id] > 0.5).numpy()
        truth = (true == class_id).numpy()
        pred_sum = int(pred.sum())
        true_sum = int(truth.sum())
        inter = int(np.logical_and(pred, truth).sum()) if pred_sum and true_sum else 0
        scores.append(_dice_counts(pred_sum, true_sum, inter))
    return float(np.mean(scores))


def _set_head_train(model) -> None:
    """Голова учится, но BatchNorm остается в eval: иначе ASPP падает на batch 1."""
    model.backbone.eval()
    if model.aux_classifier is not None:
        model.aux_classifier.eval()
    model.classifier.train()
    for module in model.classifier.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def train_voc_head(epochs: int = 2, short: int = 384, lr: float = 1e-4, overwrite: bool = False) -> Path:
    """Две эпохи только головы DeepLab. Backbone и aux остаются весами VOC.

    Чекпоинт выбирается по kaggle на кадре обучения, не по mIoU. Файл сабмита не пишет.
    """
    path = config.CHECKPOINT_DIR / f"{HEAD_NAME}.pt"
    if path.exists() and not overwrite:
        print(f"exists {path}", flush=True)
        return path
    seed_everything(config.SEED)
    torch.set_num_threads(6)
    started = time.perf_counter()
    model, _ = load_deeplab()
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    if model.aux_classifier is not None:
        for parameter in model.aux_classifier.parameters():
            parameter.requires_grad = False
    trainable = [parameter for parameter in model.classifier.parameters() if parameter.requires_grad]
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    train_records, val_records = make_splits()
    print(
        f"{HEAD_NAME}: trainable={sum(parameter.numel() for parameter in trainable)} "
        f"frozen=backbone+aux epochs={epochs} short={short} lr={lr} "
        f"train={len(train_records)} val={len(val_records)}",
        flush=True,
    )
    best_kaggle = -1.0
    best_epoch = 0
    best_state = None
    for epoch in range(1, epochs + 1):
        _set_head_train(model)
        loss_sum = 0.0
        seen = 0
        for index, record in enumerate(train_records, start=1):
            image = read_rgb(record["image"])
            mask = np.array(Image.open(record["mask"]))
            image, mask = _resize_short(image, mask, short)
            if random.random() < 0.5:
                image = np.ascontiguousarray(image[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
            inputs = _imagenet_tensor(image).unsqueeze(0)
            target = _voc_target(mask).unsqueeze(0)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)["out"]
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            seen += 1
            if index % 500 == 0 or index == len(train_records):
                elapsed = time.perf_counter() - started
                print(f"epoch {epoch}/{epochs} train {index}/{len(train_records)} | прошло {elapsed / 60:.1f} мин", flush=True)
        model.eval()
        kaggle_sum = 0.0
        with torch.no_grad():
            for index, record in enumerate(val_records, start=1):
                image = read_rgb(record["image"])
                mask = np.array(Image.open(record["mask"]))
                image, mask = _resize_short(image, mask, short)
                logits = model(_imagenet_tensor(image).unsqueeze(0))["out"]
                kaggle_sum += _frame_kaggle(logits, _voc_target(mask).unsqueeze(0))
                if index % 250 == 0 or index == len(val_records):
                    elapsed = time.perf_counter() - started
                    print(f"epoch {epoch}/{epochs} val {index}/{len(val_records)} | прошло {elapsed / 60:.1f} мин", flush=True)
        train_loss = loss_sum / max(seen, 1)
        val_kaggle = kaggle_sum / len(val_records)
        print(f"epoch {epoch}: train loss={train_loss:.4f} val_kaggle={val_kaggle:.4f}", flush=True)
        if val_kaggle > best_kaggle:
            best_kaggle = val_kaggle
            best_epoch = epoch
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "epoch": best_epoch,
            "val_kaggle": best_kaggle,
            "short": short,
            "lr": lr,
            "frozen": "backbone+aux",
        },
        path,
    )
    print(f"saved {path} best val_kaggle={best_kaggle:.4f} at epoch {best_epoch}", flush=True)
    return path


def _open_mask(record: dict, official: bool) -> np.ndarray:
    if official:
        path = config.OFFICIAL_LABEL_DIR / Path(record["path"]).with_suffix(".png")
    else:
        path = record["mask"]
    return np.array(Image.open(path))


def _probabilities(model, preprocess, image: np.ndarray) -> torch.Tensor:
    """Softmax в исходном размере картины. Индекс канала совпадает с номером VOC."""
    height, width = image.shape[:2]
    tensor = preprocess(torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1))
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0))["out"]
        logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        return torch.softmax(logits, dim=1)[0]


def _class_row(prob: torch.Tensor, true: np.ndarray) -> dict:
    pred_t = prob > 0.5
    pred_sum = int(pred_t.sum())
    true_sum = int(true.sum())
    if pred_sum and true_sum:
        inter = int(np.logical_and(pred_t.numpy(), true).sum())
    else:
        inter = 0
    return {
        "pred_sum": pred_sum,
        "true_sum": true_sum,
        "inter": inter,
        "mean_on_mask": float(prob[pred_t].mean()) if pred_sum else 0.0,
        "max_prob": float(prob.max()),
        "area": pred_sum / prob.numel(),
        "expected_area": float(prob.mean()),
    }


def _dice_counts(pred_sum: int, true_sum: int, inter: int) -> float:
    if pred_sum == 0 and true_sum == 0:
        return 1.0
    if pred_sum == 0 or true_sum == 0:
        return 0.0
    return (2.0 * inter) / (pred_sum + true_sum)


def _collect(model, preprocess, records: list[dict], official: bool, label: str) -> dict[int, list[dict]]:
    rows = {class_id: [] for class_id in config.SCORED_CLASS_IDS}
    total = len(records)
    for index, record in enumerate(records, start=1):
        image = read_rgb(record["image"])
        raw = _open_mask(record, official)
        if raw.shape[:2] != image.shape[:2]:
            raise ValueError(f"размер маски и кадра разошелся: {record['path']}")
        probs = _probabilities(model, preprocess, image)
        for class_id in config.SCORED_CLASS_IDS:
            rows[class_id].append(_class_row(probs[class_id], raw == class_id))
        if index % 25 == 0 or index == total:
            print(f"{label} {index}/{total}", flush=True)
    return rows


def _sweep_class(rows: list[dict]) -> dict:
    images = len(rows)
    empty = sum(1.0 if row["true_sum"] == 0 else 0.0 for row in rows) / images
    best = {
        "score": "drop",
        "threshold": 1.0,
        "kept": 0,
        "dice": empty,
    }
    active_any = any(row["pred_sum"] > 0 for row in rows)
    if not active_any:
        return best
    for name in _GATE_SCORES:
        values = np.array([row[name] for row in rows], dtype=np.float64)
        active = np.array([row["pred_sum"] > 0 for row in rows])
        cuts = np.quantile(values[active], np.linspace(0.0, 1.0, 21))
        candidates = sorted({round(float(value), 6) for value in cuts})
        candidates.append(float(values[active].max()) + 1.0)
        for threshold in candidates:
            total = 0.0
            kept = 0
            for row, score in zip(rows, values):
                keep = row["pred_sum"] > 0 and float(score) >= threshold
                if keep:
                    kept += 1
                    total += _dice_counts(row["pred_sum"], row["true_sum"], row["inter"])
                else:
                    total += 1.0 if row["true_sum"] == 0 else 0.0
            dice = total / images
            item = {"score": name, "threshold": float(threshold), "kept": kept, "dice": dice}
            if item["dice"] > best["dice"] + 1e-12 or (
                abs(item["dice"] - best["dice"]) <= 1e-12 and item["kept"] < best["kept"]
            ):
                best = item
    return best


def _mean_dice(rows: dict[int, list[dict]], gates: dict[int, dict] | None) -> float:
    total = 0.0
    images = len(next(iter(rows.values())))
    for class_id, class_rows in rows.items():
        gate = None if gates is None else gates[class_id]
        for row in class_rows:
            if gate is None:
                keep = row["pred_sum"] > 0
            else:
                keep = row["pred_sum"] > 0 and row[gate["score"]] >= gate["threshold"] if gate["score"] != "drop" else False
            if keep:
                total += _dice_counts(row["pred_sum"], row["true_sum"], row["inter"])
            else:
                total += 1.0 if row["true_sum"] == 0 else 0.0
    return total / (12 * images)


def fit_voc_gates(checkpoint: Path | str | None = None) -> dict[int, dict]:
    """Подбирает порог каждого класса на val. Тест не читает."""
    model, preprocess = load_deeplab(checkpoint)
    _, val_records = make_splits()
    rows = _collect(model, preprocess, val_records, official=False, label="val")
    raw = _mean_dice(rows, None)
    gates = {}
    print(f"val images={len(val_records)} raw_kaggle={raw:.5f}", flush=True)
    for class_id in config.SCORED_CLASS_IDS:
        chosen = _sweep_class(rows[class_id])
        gates[class_id] = chosen
        name = config.CLASS_NAMES[class_id]
        print(
            f"  {class_id} {name}: {chosen['score']} threshold={chosen['threshold']:.6g} "
            f"kept={chosen['kept']} dice={chosen['dice']:.5f}",
            flush=True,
        )
    print(f"VAL_DONE gated_kaggle={_mean_dice(rows, gates):.5f}", flush=True)
    return gates


def write_voc_gate(
    gates: dict[int, dict],
    filename: str = "deeplab_voc_gate.csv",
    checkpoint: Path | str | None = None,
) -> dict:
    """Пишет сабмит по уже выбранным порогам и считает kaggle_dice на официальном тесте."""
    model, preprocess = load_deeplab(checkpoint)
    records = list_test_records()
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SUBMISSION_DIR / filename
    pair_sums = {class_id: 0.0 for class_id in config.SCORED_CLASS_IDS}
    raw_sums = {class_id: 0.0 for class_id in config.SCORED_CLASS_IDS}
    kept = {class_id: 0 for class_id in config.SCORED_CLASS_IDS}
    written = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "EncodedPixel"])
        seen = set()
        total = len(records)
        for index, record in enumerate(records, start=1):
            image = read_rgb(record["image"])
            raw = _open_mask(record, official=True)
            probs = _probabilities(model, preprocess, image)
            for class_id in config.SCORED_CLASS_IDS:
                prob = probs[class_id]
                pred = (prob > 0.5).numpy()
                row = _class_row(prob, raw == class_id)
                gate = gates[class_id]
                if gate["score"] == "drop":
                    keep = False
                else:
                    keep = row["pred_sum"] > 0 and row[gate["score"]] >= gate["threshold"]
                if keep:
                    kept[class_id] += 1
                encoded = mask_to_rle(pred) if keep else EMPTY_RLE
                row_id = submission_id(record["path"], class_id)
                if row_id in seen:
                    raise ValueError(f"повтор Id {row_id}")
                seen.add(row_id)
                writer.writerow([row_id, encoded])
                written += 1
                truth = raw == class_id
                prediction = pred if keep else np.zeros(truth.shape, dtype=bool)
                pair_sums[class_id] += _pair_dice(prediction, truth)
                raw_prediction = pred if row["pred_sum"] > 0 else np.zeros(truth.shape, dtype=bool)
                raw_sums[class_id] += _pair_dice(raw_prediction, truth)
            if index % 25 == 0 or index == total:
                print(f"test {index}/{total}", flush=True)
    summary = _kaggle_summary(pair_sums, len(records))
    raw_summary = _kaggle_summary(raw_sums, len(records))
    print(f"gate {path} rows={written}", flush=True)
    print(f"raw_kaggle={raw_summary['kaggle_dice']:.5f}", flush=True)
    _print_kaggle(summary)
    for class_id in config.SCORED_CLASS_IDS:
        print(f"  kept {class_id} {config.CLASS_NAMES[class_id]}={kept[class_id]}", flush=True)
    print(f"TEST_DONE kaggle={summary['kaggle_dice']:.5f}", flush=True)
    summary["raw_kaggle"] = raw_summary["kaggle_dice"]
    summary["kept"] = kept
    summary["path"] = str(path)
    return summary
