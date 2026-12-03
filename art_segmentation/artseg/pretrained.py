"""Прогоны готовых сетей: пороги на val и запись csv.

Сети собираются в models.py: load_voc_model для DeepLab и FCN, load_yolo11 для YOLO.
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

from artseg import config
from artseg.data import list_test_records, make_splits, read_rgb, seed_everything
from artseg.models import load_deeplab, load_voc_model, load_yolo11
from artseg.predict import EMPTY_RLE, _pair_dice, mask_to_rle, submission_id

_GATE_SCORES = ("mean_on_mask", "max_prob", "area", "expected_area")
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
HEAD_NAME = "deeplab_voc_head"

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


DICE_HEAD_NAME = "deeplab_voc_r101_dice"


def _head_logits(model, inputs: torch.Tensor) -> torch.Tensor:
    """Логиты головы. Backbone без градиента: учится только классификатор."""
    with torch.no_grad():
        features = model.backbone(inputs)["out"]
    logits = model.classifier(features.detach())
    return F.interpolate(logits, size=inputs.shape[-2:], mode="bilinear", align_corners=False)


def _kaggle_soft_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Суррогат contest-Dice. Вперёд маска жёсткая, порог 0.5. Назад — только верх порога.

    Оба пустых дают 1. Лишние пиксели выше 0.5 тянут лосс к 1.
    Промах целиком ниже 0.5 жёсткий Dice не двигает, поэтому на пикселях разметки
    есть отдельный штраф за вероятность ниже 0.5.
    """
    probs = torch.softmax(logits, dim=1)[0]
    true = target[0]
    valid = true != 255
    losses = []
    for class_id in config.SCORED_CLASS_IDS:
        prob = probs[class_id]
        soft = torch.clamp((prob - 0.5) / 0.5, min=0)
        hard = (prob > 0.5).to(prob.dtype)
        pred = (hard.detach() + soft - soft.detach()) * valid
        gt = ((true == class_id) & valid).to(prob.dtype)
        inter = (pred * gt).sum()
        denom = pred.sum() + gt.sum()
        overlap = (2 * inter) / denom.clamp(min=1)
        dice = torch.where(denom > 0, overlap, torch.ones_like(overlap))
        miss = (gt * torch.clamp(0.5 - prob, min=0)).sum() / gt.sum().clamp(min=1)
        losses.append((1 - dice) + miss)
    return torch.stack(losses).mean()


def train_voc_dice_head(
    architecture: str = "deeplab_resnet101",
    epochs: int = 1,
    short: int = 384,
    lr: float = 1e-5,
    overwrite: bool = False,
) -> Path:
    """Одна эпоха головы. Backbone заморожен, лосс — Dice метрики Kaggle.

    Чекпоинт новый, deeplab_voc_head.pt не трогает. Сабмит не пишет.
    Частичный файл позволяет продолжить ту же эпоху после обрыва.
    """
    path = config.CHECKPOINT_DIR / f"{DICE_HEAD_NAME}.pt"
    partial = config.CHECKPOINT_DIR / f"{DICE_HEAD_NAME}.partial.pt"
    if path.exists() and not overwrite:
        print(f"exists {path}", flush=True)
        return path
    seed_everything(config.SEED)
    torch.set_num_threads(6)
    started = time.perf_counter()
    model, _ = load_voc_model(architecture)
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    if model.aux_classifier is not None:
        for parameter in model.aux_classifier.parameters():
            parameter.requires_grad = False
    trainable = [parameter for parameter in model.classifier.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    train_records, val_records = make_splits()
    start_epoch = 1
    start_index = 1
    loss_sum = 0.0
    seen = 0
    if partial.exists() and not overwrite:
        payload = torch.load(partial, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"])
        optimizer.load_state_dict(payload["optimizer"])
        start_epoch = int(payload["epoch"])
        start_index = int(payload["next_index"])
        loss_sum = float(payload["loss_sum"])
        seen = int(payload["seen"])
        print(f"resume epoch {start_epoch} from image {start_index}", flush=True)
    print(
        f"{DICE_HEAD_NAME}: architecture={architecture} trainable={sum(p.numel() for p in trainable)} "
        f"frozen=backbone+aux epochs={epochs} short={short} lr={lr} "
        f"train={len(train_records)} val={len(val_records)}",
        flush=True,
    )
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    def save_partial(epoch: int, next_index: int) -> None:
        torch.save(
            {
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "next_index": next_index,
                "loss_sum": loss_sum,
                "seen": seen,
                "short": short,
                "lr": lr,
                "architecture": architecture,
                "frozen": "backbone+aux",
                "loss": "kaggle_soft_dice",
            },
            partial,
        )

    best_kaggle = -1.0
    best_epoch = start_epoch
    best_state = None
    session_steps = 0
    for epoch in range(start_epoch, epochs + 1):
        _set_head_train(model)
        index0 = start_index if epoch == start_epoch else 1
        for index, record in enumerate(train_records, start=1):
            if index < index0:
                continue
            image = read_rgb(record["image"])
            mask = np.array(Image.open(record["mask"]))
            image, mask = _resize_short(image, mask, short)
            if random.Random(config.SEED + index).random() < 0.5:
                image = np.ascontiguousarray(image[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
            inputs = _imagenet_tensor(image).unsqueeze(0)
            target = _voc_target(mask).unsqueeze(0)
            optimizer.zero_grad(set_to_none=True)
            logits = _head_logits(model, inputs)
            loss = _kaggle_soft_loss(logits, target)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
            seen += 1
            session_steps += 1
            if index % 100 == 0 or index == len(train_records):
                elapsed = time.perf_counter() - started
                print(
                    f"epoch {epoch}/{epochs} train {index}/{len(train_records)} "
                    f"loss={loss_sum / seen:.4f} | {elapsed / 60:.1f} мин | {elapsed / session_steps:.2f} с/кадр",
                    flush=True,
                )
            if index % 500 == 0:
                save_partial(epoch, index + 1)
        model.eval()
        kaggle_sum = 0.0
        with torch.no_grad():
            for index, record in enumerate(val_records, start=1):
                image = read_rgb(record["image"])
                mask = np.array(Image.open(record["mask"]))
                image, mask = _resize_short(image, mask, short)
                logits = model(_imagenet_tensor(image).unsqueeze(0))["out"]
                kaggle_sum += _frame_kaggle(logits, _voc_target(mask).unsqueeze(0))
                if index % 100 == 0 or index == len(val_records):
                    elapsed = time.perf_counter() - started
                    print(
                        f"epoch {epoch}/{epochs} val {index}/{len(val_records)} | {elapsed / 60:.1f} мин",
                        flush=True,
                    )
        train_loss = loss_sum / max(seen, 1)
        val_kaggle = kaggle_sum / len(val_records)
        print(f"epoch {epoch}: train loss={train_loss:.4f} val_frame={val_kaggle:.4f}", flush=True)
        if val_kaggle > best_kaggle:
            best_kaggle = val_kaggle
            best_epoch = epoch
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        start_index = 1
    torch.save(
        {
            "state_dict": best_state,
            "epoch": best_epoch,
            "val_kaggle": best_kaggle,
            "short": short,
            "lr": lr,
            "architecture": architecture,
            "frozen": "backbone+aux",
            "loss": "kaggle_soft_dice",
        },
        path,
    )
    if partial.exists():
        partial.unlink()
    print(f"saved {path} val_kaggle={best_kaggle:.4f} at epoch {best_epoch}", flush=True)
    return path


def _open_mask(record: dict) -> np.ndarray:
    return np.array(Image.open(record["mask"]))


def _keep_from_prob(prob: torch.Tensor, gate: dict) -> tuple[bool, np.ndarray]:
    """Решение порога без разметки: числа считаются только по вероятностям."""
    chosen = prob > 0.5
    pred = chosen.numpy()
    pred_sum = int(pred.sum())
    if gate["score"] == "drop" or pred_sum == 0:
        return False, pred
    score_name = gate["score"]
    if score_name == "mean_on_mask":
        value = float(prob[chosen].mean())
    elif score_name == "max_prob":
        value = float(prob.max())
    elif score_name == "area":
        value = pred_sum / pred.size
    elif score_name == "expected_area":
        value = float(prob.mean())
    else:
        raise KeyError(score_name)
    return value >= gate["threshold"], pred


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
        raw = _open_mask(record)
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


def fit_voc_gates(
    checkpoint: Path | str | None = None,
    architecture: str = "deeplab_resnet50",
) -> dict[int, dict]:
    """Подбирает порог каждого класса на val. Тест не читает."""
    print(f"architecture={architecture} checkpoint={checkpoint}", flush=True)
    model, preprocess = load_voc_model(architecture, checkpoint)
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
    architecture: str = "deeplab_resnet50",
) -> Path:
    """Пишет сабмит по уже выбранным на val порогам. Тестовые подписи не читает."""
    print(f"write architecture={architecture} file={filename}", flush=True)
    model, preprocess = load_voc_model(architecture, checkpoint)
    records = list_test_records()
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SUBMISSION_DIR / filename
    kept = {class_id: 0 for class_id in config.SCORED_CLASS_IDS}
    written = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "EncodedPixel"])
        seen = set()
        total = len(records)
        for index, record in enumerate(records, start=1):
            image = read_rgb(record["image"])
            probs = _probabilities(model, preprocess, image)
            for class_id in config.SCORED_CLASS_IDS:
                keep, pred = _keep_from_prob(probs[class_id], gates[class_id])
                if keep:
                    kept[class_id] += 1
                encoded = mask_to_rle(pred) if keep else EMPTY_RLE
                row_id = submission_id(record["path"], class_id)
                if row_id in seen:
                    raise ValueError(f"повтор Id {row_id}")
                seen.add(row_id)
                writer.writerow([row_id, encoded])
                written += 1
            if index % 25 == 0 or index == total:
                print(f"test {index}/{total}", flush=True)
    print(f"gate {path} rows={written}", flush=True)
    for class_id in config.SCORED_CLASS_IDS:
        print(f"  kept {class_id} {config.CLASS_NAMES[class_id]}={kept[class_id]}", flush=True)
    return path


def run_voc_gate(
    architecture: str = "deeplab_resnet50",
    filename: str = "deeplab_voc_gate.csv",
    checkpoint: Path | str | None = None,
) -> Path:
    """Подбирает пороги на val и пишет csv. Готовый файл не перезаписывает."""
    path = config.SUBMISSION_DIR / filename
    if path.is_file() and path.stat().st_size > 1000:
        print(f"exists {path}", flush=True)
        return path
    gates = fit_voc_gates(checkpoint, architecture)
    return write_voc_gate(gates, filename, checkpoint, architecture)


def _mean_probabilities(models, preprocesses, image: np.ndarray) -> torch.Tensor:
    """Среднее softmax нескольких сетей в исходном размере картины."""
    total = None
    for model, preprocess in zip(models, preprocesses):
        probs = _probabilities(model, preprocess, image)
        total = probs if total is None else total + probs
    return total / len(models)


def _collect_mean(models, preprocesses, records: list[dict], official: bool, label: str) -> dict[int, list[dict]]:
    rows = {class_id: [] for class_id in config.SCORED_CLASS_IDS}
    total = len(records)
    started = time.perf_counter()
    for index, record in enumerate(records, start=1):
        image = read_rgb(record["image"])
        raw = _open_mask(record)
        if raw.shape[:2] != image.shape[:2]:
            raise ValueError(f"размер маски и кадра разошелся: {record['path']}")
        probs = _mean_probabilities(models, preprocesses, image)
        for class_id in config.SCORED_CLASS_IDS:
            rows[class_id].append(_class_row(probs[class_id], raw == class_id))
        if index % 25 == 0 or index == total:
            elapsed = time.perf_counter() - started
            print(f"{label} {index}/{total} | {elapsed / 60:.1f} мин | {elapsed / index:.2f} с/кадр", flush=True)
    return rows


def gates_from_rows(rows: dict[int, list[dict]]) -> dict[int, dict]:
    """Те же пороги, что у одной сети: метрика пустой пары равна 1."""
    raw = _mean_dice(rows, None)
    images = len(next(iter(rows.values())))
    gates = {}
    print(f"val images={images} raw_kaggle={raw:.5f}", flush=True)
    for class_id in config.SCORED_CLASS_IDS:
        chosen = _sweep_class(rows[class_id])
        gates[class_id] = chosen
        print(
            f"  {class_id} {config.CLASS_NAMES[class_id]}: {chosen['score']} "
            f"threshold={chosen['threshold']:.6g} kept={chosen['kept']} dice={chosen['dice']:.5f}",
            flush=True,
        )
    print(f"VAL_DONE gated_kaggle={_mean_dice(rows, gates):.5f}", flush=True)
    return gates


def write_mean_gate(models, preprocesses, gates: dict[int, dict], filename: str) -> Path:
    """Пишет сабмит по средним вероятностям и порогам val. Тестовые подписи не читает."""
    records = list_test_records()
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SUBMISSION_DIR / filename
    kept = {class_id: 0 for class_id in config.SCORED_CLASS_IDS}
    written = 0
    started = time.perf_counter()
    print(f"write mean file={filename}", flush=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "EncodedPixel"])
        seen = set()
        total = len(records)
        for index, record in enumerate(records, start=1):
            image = read_rgb(record["image"])
            probs = _mean_probabilities(models, preprocesses, image)
            for class_id in config.SCORED_CLASS_IDS:
                keep, pred = _keep_from_prob(probs[class_id], gates[class_id])
                if keep:
                    kept[class_id] += 1
                encoded = mask_to_rle(pred) if keep else EMPTY_RLE
                row_id = submission_id(record["path"], class_id)
                if row_id in seen:
                    raise ValueError(f"повтор Id {row_id}")
                seen.add(row_id)
                writer.writerow([row_id, encoded])
                written += 1
            if index % 25 == 0 or index == total:
                elapsed = time.perf_counter() - started
                print(f"test {index}/{total} | {elapsed / 60:.1f} мин | {elapsed / index:.2f} с/кадр", flush=True)
    print(f"gate {path} rows={written}", flush=True)
    for class_id in config.SCORED_CLASS_IDS:
        print(f"  kept {class_id} {config.CLASS_NAMES[class_id]}={kept[class_id]}", flush=True)
    return path


def run_dice_head(filename: str = "deeplab_voc_r101_dice_gate.csv") -> Path:
    """Одна эпоха головы ResNet-101 и сабмит с порогами val. Готовый csv не трогает."""
    path = config.SUBMISSION_DIR / filename
    if path.is_file() and path.stat().st_size > 1000:
        print(f"exists {path}", flush=True)
        return path
    checkpoint = train_voc_dice_head()
    return run_voc_gate("deeplab_resnet101", filename, checkpoint)


def run_soft_mean(filename: str = "ensemble_r101_r50_soft.csv") -> Path:
    """Среднее softmax ResNet-101 и ResNet-50, пороги заново на val."""
    path = config.SUBMISSION_DIR / filename
    if path.is_file() and path.stat().st_size > 1000:
        print(f"exists {path}", flush=True)
        return path
    models = []
    preprocesses = []
    for architecture in ("deeplab_resnet101", "deeplab_resnet50"):
        model, preprocess = load_voc_model(architecture)
        models.append(model)
        preprocesses.append(preprocess)
    _, val_records = make_splits()
    rows = _collect_mean(models, preprocesses, val_records, official=False, label="val")
    gates = gates_from_rows(rows)
    return write_mean_gate(models, preprocesses, gates, filename)


COCO_TO_VOC = {
    "bird": 3,
    "boat": 4,
    "bottle": 5,
    "cat": 8,
    "chair": 9,
    "cow": 10,
    "dining table": 11,
    "dog": 12,
    "horse": 13,
    "person": 15,
    "potted plant": 16,
    "sheep": 17,
}
# Сетка порога на карте «маска × уверенность». 0.5 оставлен как точка DeepLab.
SCORE_THRESHOLDS = np.round(np.linspace(0.05, 0.95, 19), 2)



def _score_maps(model, image_rgb: np.ndarray, imgsz: int) -> dict[int, np.ndarray]:
    bgr = np.ascontiguousarray(image_rgb[..., ::-1])
    result = model.predict(
        bgr,
        imgsz=imgsz,
        conf=0.01,
        iou=0.7,
        retina_masks=True,
        verbose=False,
        device="cpu",
        max_det=100,
    )[0]
    height, width = image_rgb.shape[:2]
    maps = {class_id: np.zeros((height, width), np.float32) for class_id in config.SCORED_CLASS_IDS}
    if result.masks is None:
        return maps
    masks = result.masks.data.cpu().numpy()
    if masks.shape[1:] != (height, width):
        raise ValueError(f"маска YOLO {masks.shape[1:]} не совпала с кадром {(height, width)}")
    names = result.names
    classes = result.boxes.cls.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    for class_index, confidence, mask in zip(classes, confs, masks):
        voc_id = COCO_TO_VOC.get(names[int(class_index)])
        if voc_id is None:
            continue
        np.maximum(maps[voc_id], mask.astype(np.float32) * float(confidence), out=maps[voc_id])
    return maps


def fit_yolo_thresholds(model, imgsz: int) -> dict[int, float | None]:
    """Порог каждого класса на val. None означает «класс не писать»."""
    _, val_records = make_splits()
    totals = {class_id: np.zeros(len(SCORE_THRESHOLDS), dtype=np.float64) for class_id in config.SCORED_CLASS_IDS}
    empty_hits = {class_id: 0.0 for class_id in config.SCORED_CLASS_IDS}
    started = time.perf_counter()
    for index, record in enumerate(val_records, start=1):
        image = read_rgb(record["image"])
        raw = np.array(Image.open(record["mask"]))
        if raw.shape[:2] != image.shape[:2]:
            raise ValueError(f"размер маски и кадра разошелся: {record['path']}")
        maps = _score_maps(model, image, imgsz)
        for class_id in config.SCORED_CLASS_IDS:
            truth = raw == class_id
            empty_hits[class_id] += 1.0 if not truth.any() else 0.0
            score = maps[class_id]
            for cut_index, threshold in enumerate(SCORE_THRESHOLDS):
                totals[class_id][cut_index] += _pair_dice(score >= threshold, truth)
        if index % 25 == 0 or index == len(val_records):
            elapsed = time.perf_counter() - started
            print(
                f"val {imgsz} {index}/{len(val_records)} | {elapsed / 60:.1f} мин | {elapsed / index:.2f} с/кадр",
                flush=True,
            )
    images = len(val_records)
    chosen = {}
    print(f"val images={images} imgsz={imgsz}", flush=True)
    for class_id in config.SCORED_CLASS_IDS:
        empty_dice = empty_hits[class_id] / images
        means = totals[class_id] / images
        best_index = int(means.argmax())
        best_dice = float(means[best_index])
        if best_dice <= empty_dice + 1e-12:
            chosen[class_id] = None
            threshold_text = "drop"
            kept_dice = empty_dice
        else:
            chosen[class_id] = float(SCORE_THRESHOLDS[best_index])
            threshold_text = f"{chosen[class_id]:.2f}"
            kept_dice = best_dice
        raw_index = int(np.flatnonzero(np.isclose(SCORE_THRESHOLDS, 0.5))[0])
        print(
            f"  {class_id} {config.CLASS_NAMES[class_id]}: threshold={threshold_text} "
            f"dice={kept_dice:.5f} at_0.5={float(means[raw_index]):.5f} empty={empty_dice:.5f}",
            flush=True,
        )
    val_dice = 0.0
    for class_id in config.SCORED_CLASS_IDS:
        if chosen[class_id] is None:
            val_dice += empty_hits[class_id] / images
        else:
            cut_index = int(np.flatnonzero(np.isclose(SCORE_THRESHOLDS, chosen[class_id]))[0])
            val_dice += float(totals[class_id][cut_index] / images)
    print(f"VAL_DONE gated_kaggle={val_dice / len(config.SCORED_CLASS_IDS):.5f}", flush=True)
    return chosen


def write_yolo_gate(model, imgsz: int, thresholds: dict[int, float | None], filename: str) -> Path:
    """Пишет сабмит по порогам val. Тестовые подписи не читает."""
    import csv

    records = list_test_records()
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SUBMISSION_DIR / filename
    kept = {class_id: 0 for class_id in config.SCORED_CLASS_IDS}
    written = 0
    started = time.perf_counter()
    print(f"write yolo imgsz={imgsz} file={filename}", flush=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "EncodedPixel"])
        seen = set()
        for index, record in enumerate(records, start=1):
            image = read_rgb(record["image"])
            maps = _score_maps(model, image, imgsz)
            for class_id in config.SCORED_CLASS_IDS:
                score = maps[class_id]
                threshold = thresholds[class_id]
                pred = np.zeros(image.shape[:2], dtype=bool) if threshold is None else score >= threshold
                if pred.any():
                    kept[class_id] += 1
                row_id = submission_id(record["path"], class_id)
                if row_id in seen:
                    raise ValueError(f"повтор Id {row_id}")
                seen.add(row_id)
                writer.writerow([row_id, mask_to_rle(pred)])
                written += 1
            if index % 25 == 0 or index == len(records):
                elapsed = time.perf_counter() - started
                print(
                    f"test {imgsz} {index}/{len(records)} | {elapsed / 60:.1f} мин | {elapsed / index:.2f} с/кадр",
                    flush=True,
                )
    print(f"gate {path} rows={written}", flush=True)
    for class_id in config.SCORED_CLASS_IDS:
        print(f"  kept {class_id} {config.CLASS_NAMES[class_id]}={kept[class_id]}", flush=True)
    return path


def run_yolo_gate(variant: str, imgsz: int) -> Path:
    """Считает пороги на val и пишет csv. Готовый файл с тем же именем не перезаписывает."""
    import json

    filename = f"yolo11{variant}_{imgsz}_gate.csv"
    path = config.SUBMISSION_DIR / filename
    if path.is_file() and path.stat().st_size > 1000:
        print(f"exists {path}", flush=True)
        return path
    model = load_yolo11(variant)
    gates_file = config.CHECKPOINT_DIR / f"yolo11{variant}_{imgsz}_gates.json"
    if gates_file.is_file():
        payload = json.loads(gates_file.read_text(encoding="utf-8"))
        gates = {int(class_id): threshold for class_id, threshold in payload.items()}
        print(f"gates {gates_file}", flush=True)
    else:
        gates = fit_yolo_thresholds(model, imgsz)
        gates_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {str(class_id): threshold for class_id, threshold in gates.items()}
        gates_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return write_yolo_gate(model, imgsz, gates, filename)
