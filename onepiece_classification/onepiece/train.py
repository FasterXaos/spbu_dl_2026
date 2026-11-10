"""Обучение одного прогона и запись чекпоинта."""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from onepiece import config
from onepiece.data import load_label_names, make_full_loader, make_loaders, seed_everything
from onepiece.models import build_model, trainable_parameter_count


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


def _run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    progress: RunProgress,
    epoch: int,
    phase: str,
) -> tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)
    losses = []
    predictions = []
    targets = []
    batch_count = len(loader)
    for batch_index, (inputs, labels) in enumerate(loader, start=1):
        inputs = inputs.to(device)
        labels = labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, labels)
        if training:
            loss.backward()
            optimizer.step()
        losses.append(float(loss.item()) * len(labels))
        predictions.append(logits.argmax(dim=1).detach().cpu().numpy())
        targets.append(labels.detach().cpu().numpy())
        progress.tick(epoch, phase, batch_index, batch_count)
    y_true = np.concatenate(targets)
    y_pred = np.concatenate(predictions)
    return (
        float(np.sum(losses) / len(y_true)),
        float(np.mean(y_true == y_pred)),
        float(f1_score(y_true, y_pred, average="macro")),
    )


def train_and_save(
    model_name: str,
    epochs: int | None = None,
    lr: float | None = None,
    on_epoch=None,
    save_checkpoint: bool = True,
) -> dict:
    """Учит модель с нуля относительно весов инициализации и сохраняет лучшую по val accuracy.

    Ячейку можно запускать отдельно: данные, сид и оптимизатор создаются здесь.
    """
    if model_name not in config.RUNS:
        raise KeyError(f"Нет настроек для {model_name}")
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if full_train:
        train_loader, train_frame = make_full_loader(
            setup["pretrained"],
            image_size=image_size,
            batch_size=batch_size,
            resize=resize,
        )
        val_loader = None
        val_frame = None
    else:
        train_loader, val_loader, train_frame, val_frame = make_loaders(
            setup["pretrained"],
            image_size=image_size,
            batch_size=batch_size,
            resize=resize,
        )
    model = build_model(model_name).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)
    else:
        raise KeyError(f"Неизвестный оптимизатор {optimizer_name}")
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_acc = -1.0
    best_state = None
    val_steps = 0 if val_loader is None else len(val_loader)
    progress = RunProgress(epochs, len(train_loader), val_steps)
    val_count = 0 if val_frame is None else len(val_frame)
    print(
        f"{model_name}: device={device}, trainable={trainable_parameter_count(model)}, "
        f"train={len(train_frame)}, val={val_count}, epochs={epochs}, lr={lr}, "
        f"image={image_size}, resize={resize}, batch={batch_size}, opt={optimizer_name}, "
        f"batches={len(train_loader)}+{val_steps}, patience={patience}, full_train={full_train}"
    )
    stale = 0
    best_epoch = 0
    completed = 0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc, _ = _run_epoch(
            model, train_loader, criterion, optimizer, device, progress, epoch, "train"
        )
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        completed = epoch
        if full_train:
            print(
                f"epoch {epoch}: train loss={train_loss:.4f} acc={train_acc:.4f} | "
                f"val нет, учим весь train | {progress.clock()}"
            )
            best_epoch = epoch
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            if on_epoch is not None:
                on_epoch(epoch, model)
            continue
        with torch.no_grad():
            val_loss, val_acc, val_f1 = _run_epoch(
                model, val_loader, criterion, None, device, progress, epoch, "val"
            )
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        print(
            f"epoch {epoch}: train loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f} | {progress.clock()}"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            stale = 0
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if patience is not None and stale >= int(patience):
                print(f"stop: val accuracy не росла {int(patience)} эпох, лучшая эпоха {best_epoch}")
                if on_epoch is not None:
                    on_epoch(epoch, model)
                break
        if on_epoch is not None:
            on_epoch(epoch, model)
    payload = {
        "model_name": model_name,
        "image_size": image_size,
        "resize": resize,
        "pretrained_norm": setup["pretrained"],
        "label_names": load_label_names(),
        "state_dict": best_state,
        "best_val_acc": None if full_train else best_acc,
        "best_val_f1": None if full_train else history["val_f1"][int(np.argmax(history["val_acc"]))],
        "history": history,
        "epochs": completed,
        "best_epoch": best_epoch,
        "lr": lr,
        "seed": config.SEED,
    }
    path = checkpoint_path(model_name)
    if save_checkpoint:
        torch.save(payload, path)
        if full_train:
            print(f"saved {path} full train, последняя эпоха {best_epoch}")
        else:
            print(f"saved {path} best val acc={best_acc:.4f} at epoch {best_epoch}")
    return payload
