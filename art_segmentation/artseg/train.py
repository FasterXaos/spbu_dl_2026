"""Обучение одного прогона и запись чекпоинта."""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from artseg import config
from artseg.data import balanced_class_weights, list_train_records, make_loader, make_loaders, seed_everything
from artseg.models import build_model, trainable_parameter_count


def format_duration(seconds: float) -> str:
    """Секунды в m:ss или h:mm:ss."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:d}:{secs:02d}"


class RunProgress:
    """Прошедшее время и оценка остатка по средней скорости батча."""

    def __init__(self, epochs: int, train_steps: int, val_steps: int) -> None:
        self.epochs = epochs
        self.train_steps = train_steps
        self.val_steps = val_steps
        self.total_steps = epochs * (train_steps + val_steps)
        self.done = 0
        self.started = time.perf_counter()

    def tick(self, epoch: int, phase: str, batch_index: int, batch_count: int) -> None:
        """Печатает прогресс несколько раз за проход, не на каждом батче."""
        self.done += 1
        if batch_index not in _report_marks(batch_count):
            return
        print(
            f"epoch {epoch}/{self.epochs} {phase} {batch_index}/{batch_count} | {self.clock()}",
            flush=True,
        )

    def clock(self) -> str:
        elapsed = time.perf_counter() - self.started
        if self.done <= 0 or self.total_steps <= 0:
            remaining = 0.0
        else:
            remaining = elapsed / self.done * (self.total_steps - self.done)
        return f"прошло {format_duration(elapsed)} | осталось ~{format_duration(remaining)}"


def _report_marks(batch_count: int) -> set[int]:
    """Около четырех отметок на проход. Последний батч закрывает строка эпохи."""
    if batch_count < 4:
        return set()
    step = max(1, batch_count // 4)
    return set(range(step, batch_count, step))


def checkpoint_path(model_name: str) -> Path:
    """Куда сохраняется лучший прогон этой модели."""
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    return config.CHECKPOINT_DIR / f"{model_name}.pt"


def _empty_confusion() -> torch.Tensor:
    return torch.zeros((config.NUM_CLASSES, config.NUM_CLASSES), dtype=torch.float64)


def update_confusion(confusion: torch.Tensor, logits: torch.Tensor, target: torch.Tensor) -> None:
    """Копит матрицу ошибок. Строка — верный класс, столбец — предсказание. 255 пропускается."""
    pred = logits.argmax(dim=1).detach().cpu().reshape(-1)
    true = target.detach().cpu().reshape(-1)
    valid = true != config.IGNORE_INDEX
    pred = pred[valid]
    true = true[valid]
    if true.numel() == 0:
        return
    flat = true * config.NUM_CLASSES + pred
    counts = torch.bincount(flat, minlength=config.NUM_CLASSES * config.NUM_CLASSES)
    confusion += counts.reshape(config.NUM_CLASSES, config.NUM_CLASSES).to(confusion.dtype)


class CEDiceLoss(nn.Module):
    """CrossEntropy плюс мягкий Dice по всем классам кадра. Пустая пара близка к 1."""

    def __init__(self, weight: torch.Tensor | None, dice_weight: float = 1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight, ignore_index=config.IGNORE_INDEX)
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.ce(logits, target) + self.dice_weight * _soft_dice_loss(logits, target)


def _soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    valid = target != config.IGNORE_INDEX
    safe = target.clamp(0, config.NUM_CLASSES - 1)
    probs = torch.softmax(logits, dim=1)
    one_hot = torch.nn.functional.one_hot(safe, config.NUM_CLASSES).permute(0, 3, 1, 2).to(probs.dtype)
    keep = valid.unsqueeze(1)
    probs = probs * keep
    one_hot = one_hot * keep
    inter = (probs * one_hot).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + one_hot.sum(dim=(2, 3))
    dice = (2 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def _batch_kaggle(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Средний Dice кадра по классам без фона. Обе пустые маски дают 1."""
    pred = logits.argmax(dim=1)
    valid = target != config.IGNORE_INDEX
    scores = []
    for index, class_id in enumerate(config.CLASS_IDS):
        if class_id == 0:
            continue
        positive = (pred == index) & valid
        truth = (target == index) & valid
        pred_sum = positive.flatten(1).sum(1).to(torch.float32)
        true_sum = truth.flatten(1).sum(1).to(torch.float32)
        inter = (positive & truth).flatten(1).sum(1).to(torch.float32)
        both_empty = (pred_sum == 0) & (true_sum == 0)
        one_empty = (pred_sum == 0) | (true_sum == 0)
        dice = torch.where(
            both_empty,
            torch.ones_like(pred_sum),
            torch.where(one_empty, torch.zeros_like(pred_sum), (2 * inter) / (pred_sum + true_sum)),
        )
        scores.append(dice)
    return torch.stack(scores, dim=0).mean()


def scores_from_confusion(confusion: torch.Tensor) -> tuple[float, float, list]:
    """mIoU и Dice по классам, которые есть в разметке. Пустые классы — None."""
    diag = torch.diagonal(confusion)
    true_sum = confusion.sum(dim=1)
    pred_sum = confusion.sum(dim=0)
    union = true_sum + pred_sum - diag
    present = true_sum > 0
    iou = torch.where(union > 0, diag / union.clamp(min=1), torch.zeros_like(diag))
    dice = (2 * diag) / (true_sum + pred_sum).clamp(min=1)
    per_class = [float(iou[index]) if bool(present[index]) else None for index in range(config.NUM_CLASSES)]
    if not bool(present.any()):
        return 0.0, 0.0, per_class
    return float(iou[present].mean()), float(dice[present].mean()), per_class


def _run_epoch(model, loader, criterion, optimizer, device, progress: RunProgress, epoch: int, phase: str):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    kaggle_sum = 0.0
    seen = 0
    confusion = _empty_confusion()
    batch_count = len(loader)
    for batch_index, batch in enumerate(loader, start=1):
        inputs = batch["image"].to(device)
        labels = batch["mask"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, labels)
        if training:
            loss.backward()
            optimizer.step()
        pixels = int(inputs.shape[0])
        loss_sum += float(loss.item()) * pixels
        seen += pixels
        update_confusion(confusion, logits, labels)
        if not training:
            kaggle_sum += float(_batch_kaggle(logits, labels)) * pixels
        progress.tick(epoch, phase, batch_index, batch_count)
    mean_loss = loss_sum / max(seen, 1)
    miou, dice, per_class = scores_from_confusion(confusion)
    kaggle = None if training else kaggle_sum / max(seen, 1)
    if not training:
        pred_counts = confusion.sum(dim=0)
        parts = []
        for index, class_id in enumerate(config.CLASS_IDS):
            if class_id == 0:
                continue
            count = int(pred_counts[index])
            if count:
                parts.append(f"{config.CLASS_NAMES[class_id]}={count}")
        print("  pred " + (" ".join(parts) if parts else "none"), flush=True)
    return mean_loss, miou, dice, per_class, kaggle


def train_and_save(
    model_name: str,
    epochs: int | None = None,
    lr: float | None = None,
    on_epoch=None,
    save_checkpoint: bool = True,
    overwrite: bool = False,
) -> dict:
    """Учит модель с нуля. По умолчанию хранит эпоху с лучшим val mIoU.

    select=kaggle в RUNS хранит эпоху с лучшим Dice пар картина-класс на кадре
    image_size. Это не число лидерборда: фон не входит, стол 11 не входит,
    размер кадра не исходный. Если чекпоинт этого имени уже есть, прогон не
    начинается. Новый эксперимент — новое имя в RUNS.
    """
    if model_name not in config.RUNS:
        raise KeyError(f"Нет настроек для {model_name}")
    path = checkpoint_path(model_name)
    if path.exists() and not overwrite:
        print(f"уже есть {path}. Новое имя в RUNS или overwrite=True")
        return torch.load(path, map_location="cpu", weights_only=False)

    setup = config.RUNS[model_name]
    epochs = setup["epochs"] if epochs is None else epochs
    lr = setup["lr"] if lr is None else lr
    image_size = int(setup.get("image_size", config.IMAGE_SIZE))
    resize = setup.get("resize", "stretch")
    batch_size = int(setup.get("batch_size", config.BATCH_SIZE))
    weight_decay = float(setup.get("weight_decay", 0.0))
    optimizer_name = setup.get("optimizer", "adam")
    patience = setup.get("patience")
    full_train = bool(setup.get("full_train", False))
    seed_everything(config.SEED)
    torch.set_num_threads(6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_name = setup.get("loss", "ce")
    select_kaggle = setup.get("select") == "kaggle"
    if full_train:
        train_records = list_train_records()
        train_loader = make_loader(train_records, setup, shuffle=True)
        val_loader = None
        val_records = []
    else:
        train_loader, val_loader, train_records, val_records = make_loaders(setup)
    model = build_model(model_name).to(device)
    init_from = setup.get("init_from")
    if init_from:
        source = config.CHECKPOINT_DIR / f"{init_from}.pt"
        payload = torch.load(source, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"])
        print(f"init from {source}", flush=True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)
    else:
        raise KeyError(f"Неизвестный оптимизатор {optimizer_name}")
    class_weight = None
    if setup.get("class_weight") == "balanced":
        class_weight = balanced_class_weights(train_records).to(device)
        readable = " ".join(
            f"{config.CLASS_NAMES[config.INDEX_TO_ID[index]]}={float(class_weight[index]):.2f}"
            for index in range(config.NUM_CLASSES)
        )
        print(f"class weights {readable}")
    if loss_name == "ce_dice":
        criterion = CEDiceLoss(class_weight)
    elif loss_name == "ce":
        criterion = nn.CrossEntropyLoss(weight=class_weight, ignore_index=config.IGNORE_INDEX)
    else:
        raise KeyError(f"Неизвестный loss {loss_name}")
    history = {"train_loss": [], "val_loss": [], "val_miou": [], "val_dice": [], "val_kaggle": []}
    best_score = -1.0
    best_miou = None
    best_dice = None
    best_kaggle = None
    best_per_class = None
    best_state = None
    val_steps = 0 if val_loader is None else len(val_loader)
    progress = RunProgress(epochs, len(train_loader), val_steps)
    print(
        f"{model_name}: device={device}, trainable={trainable_parameter_count(model)}, "
        f"train={len(train_records)}, val={len(val_records)}, epochs={epochs}, lr={lr}, "
        f"image={image_size}, resize={resize}, batch={batch_size}, opt={optimizer_name}, "
        f"batches={len(train_loader)}+{val_steps}, patience={patience}, full_train={full_train}, "
        f"loss={loss_name}, select={'kaggle' if select_kaggle else 'miou'}, threads=6"
    )
    stale = 0
    best_epoch = 0
    completed = 0
    for epoch in range(1, epochs + 1):
        train_loss, _, _, _, _ = _run_epoch(
            model, train_loader, criterion, optimizer, device, progress, epoch, "train"
        )
        history["train_loss"].append(train_loss)
        completed = epoch
        if full_train:
            print(
                f"epoch {epoch}: train loss={train_loss:.4f} | "
                f"val нет, учим весь train | {progress.clock()}"
            )
            best_epoch = epoch
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            if on_epoch is not None:
                on_epoch(epoch, model)
            continue
        with torch.no_grad():
            val_loss, val_miou, val_dice, per_class, val_kaggle = _run_epoch(
                model, val_loader, criterion, None, device, progress, epoch, "val"
            )
        history["val_loss"].append(val_loss)
        history["val_miou"].append(val_miou)
        history["val_dice"].append(val_dice)
        history["val_kaggle"].append(val_kaggle)
        print(
            f"epoch {epoch}: train loss={train_loss:.4f} | "
            f"val loss={val_loss:.4f} miou={val_miou:.4f} dice={val_dice:.4f} "
            f"kaggle={val_kaggle:.4f} | {progress.clock()}"
        )
        current = val_kaggle if select_kaggle else val_miou
        if current > best_score:
            best_score = current
            best_miou = val_miou
            best_dice = val_dice
            best_kaggle = val_kaggle
            best_per_class = per_class
            best_epoch = epoch
            stale = 0
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if patience is not None and stale >= int(patience):
                watched = "kaggle" if select_kaggle else "mIoU"
                print(f"stop: val {watched} не рос {int(patience)} эпох, лучшая эпоха {best_epoch}")
                if on_epoch is not None:
                    on_epoch(epoch, model)
                break
        if on_epoch is not None:
            on_epoch(epoch, model)
    payload = {
        "model_name": model_name,
        "image_size": image_size,
        "resize": resize,
        "state_dict": best_state,
        "best_val_miou": None if full_train else best_miou,
        "best_val_dice": None if full_train else best_dice,
        "best_val_kaggle": None if full_train else best_kaggle,
        "select": "kaggle" if select_kaggle else "miou",
        "loss": loss_name,
        "per_class_iou": None if full_train else best_per_class,
        "history": history,
        "epochs": completed,
        "best_epoch": best_epoch,
        "lr": lr,
        "seed": config.SEED,
        "full_train": full_train,
    }
    if save_checkpoint:
        torch.save(payload, path)
        if full_train:
            print(f"saved {path} full train, последняя эпоха {best_epoch}")
        else:
            print(
                f"saved {path} best val miou={best_miou:.4f} dice={best_dice:.4f} "
                f"kaggle={best_kaggle:.4f} at epoch {best_epoch}"
            )
    return payload
