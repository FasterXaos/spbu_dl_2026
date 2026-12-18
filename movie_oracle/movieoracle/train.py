"""Обучение одного прогона и запись чекпоинта."""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from movieoracle import config
from movieoracle.data import (
    fit_vocab,
    fold_ids,
    genre_names,
    labels_matrix,
    make_loader,
    prepare_frames,
    read_split,
    seed_everything,
    validation_mask,
    tfidf_terms,
    year_stats,
)
from movieoracle.metric import map_at_k, topk_hit_rates
from movieoracle.models import batch_logits, build_model, trainable_parameter_count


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

    def __init__(self, epochs: int, train_steps: int, val_steps: int, finished_epochs: int = 0) -> None:
        self.epochs = epochs
        remaining = max(0, epochs - finished_epochs)
        self.total_steps = remaining * (train_steps + val_steps)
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


def _stored_image_size(image_size):
    """В чекпоинте сторона квадрата или список [ширина, высота]."""
    if image_size is None:
        return None
    if isinstance(image_size, (list, tuple)):
        return [int(side) for side in image_size]
    return int(image_size)


def checkpoint_path(model_name: str) -> Path:
    """Куда сохраняется лучший прогон этой модели."""
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    return config.CHECKPOINT_DIR / f"{model_name}.pt"


def _logits(model: nn.Module, batch: dict, device: torch.device) -> torch.Tensor:
    return batch_logits(model, batch, device)


def _run_epoch(model, loader, criterion, optimizer, device, progress, epoch, phase, grad_clip=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    seen = 0
    labels_all = []
    probs_all = []
    batch_count = len(loader)
    for batch_index, batch in enumerate(loader, start=1):
        labels = batch["labels"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        logits = _logits(model, batch, device)
        loss = criterion(logits, labels)
        if training:
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        size = int(labels.shape[0])
        loss_sum += float(loss.item()) * size
        seen += size
        labels_all.append(labels.detach().cpu().numpy())
        probs_all.append(torch.sigmoid(logits).detach().cpu().numpy())
        if progress is not None:
            progress.tick(epoch, phase, batch_index, batch_count)
    return (
        loss_sum / seen,
        np.concatenate(labels_all),
        np.concatenate(probs_all),
    )


def _print_hits(y_true: np.ndarray, scores: np.ndarray, names: list[str]) -> None:
    rates = topk_hit_rates(y_true, scores)
    order = sorted(range(len(names)), key=lambda index: int((y_true[:, index] > 0.5).sum()), reverse=True)
    print("val: доля фильмов жанра, где он попал в топ-3")
    for index in order:
        support = int((y_true[:, index] > 0.5).sum())
        print(f"  {names[index]:<16} {rates[index]:.3f}  n={support}")


def _prior_logits(labels: np.ndarray) -> torch.Tensor:
    positive = labels.sum(axis=0)
    frequency = np.clip(positive / len(labels), 1e-4, 1.0 - 1e-4)
    return torch.tensor(np.log(frequency / (1.0 - frequency)), dtype=torch.float32)


def _train_tfidf(model_name: str, setup: dict, path: Path) -> dict:
    """22 логистические регрессии по словам и парам слов. Словарь только по train."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    seed_everything(config.SEED)
    train_frame, val_frame = prepare_frames()
    names = genre_names(train_frame)
    mean, std = year_stats(train_frame)
    y_train = labels_matrix(train_frame, names)
    y_val = labels_matrix(val_frame, names)
    vectorizer = TfidfVectorizer(
        analyzer=tfidf_terms,
        min_df=int(setup.get("min_df", config.MIN_DF)),
        max_features=int(setup.get("max_features", 50000)),
        sublinear_tf=True,
        dtype=np.float32,
    )
    started = time.perf_counter()
    x_train = vectorizer.fit_transform(train_frame["Description"].tolist())
    x_val = vectorizer.transform(val_frame["Description"].tolist())
    print(
        f"{model_name}: features={x_train.shape[1]}, train={len(train_frame)}, "
        f"val={len(val_frame)}, C={float(setup.get('C', 1.0))}",
        flush=True,
    )
    scores = np.zeros((len(val_frame), len(names)), dtype=np.float32)
    coefs = []
    intercepts = []
    penalty = float(setup.get("C", 1.0))
    for index, name in enumerate(names):
        target = y_train[:, index].astype(np.int32)
        positive = int(target.sum())
        if positive == 0 or positive == len(target):
            frequency = positive / max(len(target), 1)
            scores[:, index] = frequency
            coefs.append(np.zeros(x_train.shape[1], dtype=np.float32))
            intercepts.append(float(np.log(max(frequency, 1e-4) / max(1.0 - frequency, 1e-4))))
            print(f"genre {index + 1}/{len(names)} {name}: нет обоих классов", flush=True)
            continue
        classifier = LogisticRegression(
            solver="liblinear",
            C=penalty,
            max_iter=400,
            class_weight=None,
            random_state=config.SEED,
        )
        classifier.fit(x_train, target)
        scores[:, index] = classifier.predict_proba(x_val)[:, 1]
        coefs.append(classifier.coef_.ravel().astype(np.float32))
        intercepts.append(float(classifier.intercept_[0]))
        print(f"genre {index + 1}/{len(names)} {name}", flush=True)
    val_map = map_at_k(y_val, scores)
    _print_hits(y_val, scores, names)
    payload = {
        "model_name": model_name,
        "architecture": "tfidf_logreg",
        "label_names": names,
        "vocab": [],
        "embed_dim": config.EMBED_DIM,
        "image_size": None,
        "year_mean": mean,
        "year_std": std,
        "vectorizer": vectorizer,
        "coef": np.stack(coefs).astype(np.float32),
        "intercept": np.asarray(intercepts, dtype=np.float32),
        "best_val_map3": float(val_map),
        "history": {"train_loss": [], "val_loss": [], "val_map3": [float(val_map)]},
        "epochs": 1,
        "best_epoch": 1,
        "lr": None,
        "seed": config.SEED,
    }
    torch.save(payload, path)
    elapsed = time.perf_counter() - started
    print(f"saved {path} best val MAP@3={val_map:.4f} за {format_duration(elapsed)}")
    return payload


def train_and_save(model_name: str, epochs: int | None = None, lr: float | None = None) -> dict:
    """Учит модель и сохраняет состояние с лучшим val MAP@3.

    Готовый чекпоинт не перезаписывается. Ячейку можно запускать отдельно.
    """
    if model_name not in config.RUNS:
        raise KeyError(f"Нет настроек для {model_name}")
    if config.RUNS[model_name].get("full_train"):
        raise ValueError(f"{model_name} учится через train_full_and_save")
    path = checkpoint_path(model_name)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        print(
            f"{model_name}: чекпоинт уже есть, "
            f"val MAP@3={payload['best_val_map3']:.4f}, эпоха {payload['best_epoch']}"
        )
        return payload

    setup = config.RUNS[model_name]
    if setup["architecture"] == "tfidf_logreg":
        return _train_tfidf(model_name, setup, path)

    epoch_budget = setup["epochs"] if epochs is None else epochs
    lr = setup["lr"] if lr is None else lr
    architecture = setup["architecture"]
    batch_size = int(setup.get("batch_size", config.BATCH_SIZE))
    image_size = setup.get("image_size")
    max_length = setup.get("max_length")
    pretrained_name = setup.get("pretrained")
    grad_clip = setup.get("grad_clip")
    weight_decay = float(setup.get("weight_decay", 0.0))
    optimizer_name = setup.get("optimizer", "adamw")
    patience = setup.get("patience")
    init_from = setup.get("init_from")
    seed_everything(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_frame, val_frame = prepare_frames()
    names = genre_names(train_frame)
    source = None
    if init_from:
        source_path = checkpoint_path(init_from)
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        source = torch.load(source_path, map_location="cpu", weights_only=False)
        if source.get("architecture") != architecture:
            raise ValueError(f"{init_from} собран другой архитектурой")
        if len(source["history"]["val_map3"]) != int(source["epochs"]):
            raise ValueError("История и число эпох в исходном чекпоинте не сходятся")
        vocab = list(source["vocab"])
        mean = float(source["year_mean"])
        std = float(source["year_std"])
        embed_dim = int(source.get("embed_dim", config.EMBED_DIM))
        start_epoch = int(source["epochs"])
        if start_epoch >= epoch_budget:
            raise ValueError(f"{init_from} уже дошел до эпохи {start_epoch}, бюджет {epoch_budget}")
    else:
        mean, std = year_stats(train_frame)
        vocab = fit_vocab(train_frame["Description"].tolist()) if architecture in {"text_bow", "text_cnn"} else []
        embed_dim = config.EMBED_DIM
        start_epoch = 0
    feature_mean = None
    feature_std = None
    if architecture in config.POSTER_FEATURE_ARCHITECTURES:
        if source is not None:
            feature_mean = np.asarray(source["feature_mean"], dtype=np.float32)
            feature_std = np.asarray(source["feature_std"], dtype=np.float32)
        else:
            from movieoracle.poster_features import ensure_features, train_feature_stats

            ensure_features(architecture)
            feature_mean, feature_std, embed_dim = train_feature_stats(architecture, train_frame)
    train_labels = labels_matrix(train_frame, names)

    train_loader = make_loader(
        architecture,
        train_frame,
        names,
        batch_size,
        shuffle=True,
        year_mean=mean,
        year_std=std,
        vocab=vocab or None,
        image_size=image_size,
        augment=architecture in {"poster_cnn", "poster_resnet18"},
        max_length=max_length,
        pretrained_name=pretrained_name,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )
    val_loader = make_loader(
        architecture,
        val_frame,
        names,
        batch_size,
        shuffle=False,
        year_mean=mean,
        year_std=std,
        vocab=vocab or None,
        image_size=image_size,
        augment=False,
        max_length=max_length,
        pretrained_name=pretrained_name,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )
    model = build_model(model_name, len(names), max(1, len(vocab)), embed_dim).to(device)
    if source is not None:
        model.load_state_dict(source["state_dict"])
        best_map = float(source["best_val_map3"])
        best_epoch = int(source["best_epoch"])
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history = {key: list(source["history"][key]) for key in ("train_loss", "val_loss", "val_map3")}
    else:
        last = model.head[-1]
        if not isinstance(last, nn.Linear):
            raise TypeError("Последний слой головы должен быть Linear")
        with torch.no_grad():
            last.bias.copy_(_prior_logits(train_labels).to(device))
        best_map = -1.0
        best_epoch = 0
        best_state = None
        history = {"train_loss": [], "val_loss": [], "val_map3": []}
    best_true = None
    best_scores = None
    head_lr = setup.get("head_lr")
    if head_lr is not None:
        if optimizer_name != "adamw":
            raise KeyError("Разный шаг для головы задан только для AdamW")
        head_params = [
            parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and name.startswith("head.")
        ]
        body_params = [
            parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and not name.startswith("head.")
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": body_params, "lr": lr},
                {"params": head_params, "lr": float(head_lr)},
            ],
            weight_decay=weight_decay,
        )
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )
    else:
        raise KeyError(f"Неизвестный оптимизатор {optimizer_name}")
    criterion = nn.BCEWithLogitsLoss()
    progress = RunProgress(epoch_budget, len(train_loader), len(val_loader), finished_epochs=start_epoch)
    span = f"{start_epoch + 1}..{epoch_budget}" if start_epoch else str(epoch_budget)
    print(
        f"{model_name}: device={device}, trainable={trainable_parameter_count(model)}, "
        f"train={len(train_frame)}, val={len(val_frame)}, epochs={span}, lr={lr}, "
        f"batch={batch_size}, vocab={len(vocab)}, image={image_size}"
        + (f", max_len={int(max_length)}" if max_length else "")
    )
    if head_lr is not None:
        print(f"{model_name}: шаг энкодера {lr}, шаг головы {float(head_lr)}")
    if source is not None:
        print(f"{model_name}: продолжаю {init_from}, val MAP@3={best_map:.4f} на эпохе {best_epoch}")
    stale = 0
    completed = start_epoch
    for epoch in range(start_epoch + 1, epoch_budget + 1):
        train_loss, _, _ = _run_epoch(
            model, train_loader, criterion, optimizer, device, progress, epoch, "train", grad_clip
        )
        with torch.no_grad():
            val_loss, y_true, scores = _run_epoch(
                model, val_loader, criterion, None, device, progress, epoch, "val"
            )
        val_map = map_at_k(y_true, scores)
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["val_map3"].append(float(val_map))
        completed = epoch
        print(
            f"epoch {epoch}: train loss={train_loss:.4f} | "
            f"val loss={val_loss:.4f} MAP@3={val_map:.4f} | {progress.clock()}"
        )
        if val_map > best_map:
            best_map = val_map
            best_epoch = epoch
            stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_true = y_true
            best_scores = scores
        else:
            stale += 1
            if patience is not None and stale >= int(patience):
                print(f"stop: val MAP@3 не рос {int(patience)} эпохи, лучшая эпоха {best_epoch}")
                break
    if best_true is None:
        model.load_state_dict(best_state)
        with torch.no_grad():
            _, best_true, best_scores = _run_epoch(
                model, val_loader, criterion, None, device, None, best_epoch, "val"
            )
    _print_hits(best_true, best_scores, names)
    payload = {
        "model_name": model_name,
        "architecture": architecture,
        "label_names": names,
        "vocab": vocab,
        "embed_dim": embed_dim,
        "image_size": _stored_image_size(image_size),
        "max_length": None if max_length is None else int(max_length),
        "pretrained": pretrained_name,
        "year_mean": mean,
        "year_std": std,
        "state_dict": best_state,
        "best_val_map3": float(best_map),
        "history": history,
        "epochs": completed,
        "best_epoch": best_epoch,
        "lr": lr,
        "seed": config.SEED,
    }
    if feature_mean is not None:
        payload["feature_mean"] = feature_mean
        payload["feature_std"] = feature_std
    torch.save(payload, path)
    print(f"saved {path} best val MAP@3={best_map:.4f} at epoch {best_epoch}")
    return payload


def train_full_and_save(model_name: str) -> dict:
    """Линейная голова по всем фильмам train, ровно best_epoch эпох старого чекпоинта.

    Пишет checkpoints/{model_name}_full.pt и не трогает исходный файл.
    Val MAP не считается: метки val входят в обучение.
    """
    if model_name not in config.RUNS:
        raise KeyError(f"Нет настроек для {model_name}")
    setup = config.RUNS[model_name]
    architecture = setup["architecture"]
    if architecture not in config.POSTER_FEATURE_ARCHITECTURES:
        raise ValueError("На всём train доучиваются только головы по готовым признакам")
    source_path = checkpoint_path(model_name)
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    epoch_budget = int(source["best_epoch"])
    if epoch_budget < 1:
        raise ValueError(f"У {model_name} нет лучшей эпохи")
    full_name = f"{model_name}_full"
    if full_name not in config.RUNS or not config.RUNS[full_name].get("full_train"):
        raise KeyError(f"Нет настроек полного обучения для {full_name}")
    path = checkpoint_path(full_name)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        print(f"{full_name}: чекпоинт уже есть, эпох {payload['epochs']}, val нет")
        return payload

    seed_everything(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = read_split("train")
    names = genre_names(frame)
    mean, std = year_stats(frame)
    from movieoracle.poster_features import ensure_features, train_feature_stats

    ensure_features(architecture)
    feature_mean, feature_std, embed_dim = train_feature_stats(architecture, frame)
    train_labels = labels_matrix(frame, names)
    batch_size = int(setup.get("batch_size", config.BATCH_SIZE))
    weight_decay = float(setup.get("weight_decay", 0.0))
    lr = float(setup["lr"])
    loader = make_loader(
        architecture,
        frame,
        names,
        batch_size,
        shuffle=True,
        year_mean=mean,
        year_std=std,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )
    model = build_model(full_name, len(names), 1, embed_dim).to(device)
    last = model.head[-1]
    if not isinstance(last, nn.Linear):
        raise TypeError("Последний слой головы должен быть Linear")
    with torch.no_grad():
        last.bias.copy_(_prior_logits(train_labels).to(device))
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()
    progress = RunProgress(epoch_budget, len(loader), 0)
    history = {"train_loss": [], "val_loss": [], "val_map3": []}
    print(
        f"{full_name}: device={device}, trainable={trainable_parameter_count(model)}, "
        f"train={len(frame)}, val=0, epochs={epoch_budget}, lr={lr}, batch={batch_size}",
        flush=True,
    )
    print(f"{full_name}: эпох как у {model_name} на val, эпоха {epoch_budget}. Val MAP не считается")
    for epoch in range(1, epoch_budget + 1):
        train_loss, _, _ = _run_epoch(
            model, loader, criterion, optimizer, device, progress, epoch, "train"
        )
        history["train_loss"].append(float(train_loss))
        print(f"epoch {epoch}: train loss={train_loss:.4f} | {progress.clock()}", flush=True)
    model.eval()
    with torch.no_grad():
        _, train_true, train_scores = _run_epoch(
            model, loader, criterion, None, device, None, epoch_budget, "train"
        )
    train_map = map_at_k(train_true, train_scores)
    print(f"{full_name}: train MAP@3={train_map:.4f}. Это не val", flush=True)
    payload = {
        "model_name": full_name,
        "architecture": architecture,
        "label_names": names,
        "vocab": [],
        "embed_dim": embed_dim,
        "image_size": None,
        "max_length": None,
        "pretrained": setup.get("pretrained"),
        "year_mean": mean,
        "year_std": std,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        "best_val_map3": None,
        "history": history,
        "epochs": epoch_budget,
        "best_epoch": epoch_budget,
        "lr": lr,
        "seed": config.SEED,
        "full_train": True,
        "source_model": model_name,
        "train_map3": float(train_map),
    }
    torch.save(payload, path)
    print(f"saved {path} epochs={epoch_budget}, val нет")
    return payload


def _assert_fold0_matches(model_name: str, best_map: float, best_epoch: int) -> None:
    """Фолд 0 CLIP-L и E5 должен повторить исходный чекпоинт.

    У SigLIP2 исходная ячейка перед головой создавала энкодер timm.
    Случайная инициализация сдвигала torch RNG, поэтому чистый сид
    не повторяет сохраненный 0.7081. Это ожидаемо, старый чекпоинт не трогаем.
    """
    source = torch.load(checkpoint_path(model_name), map_location="cpu", weights_only=False)
    original_map = float(source["best_val_map3"])
    original_epoch = int(source["best_epoch"])
    delta = abs(float(best_map) - original_map)
    print(
        f"{model_name}_fold0: MAP@3={best_map:.6f}, исходный {original_map:.6f}, "
        f"разница {delta:.6f}, эпоха {best_epoch} против {original_epoch}",
        flush=True,
    )
    matched = original_epoch == int(best_epoch) and delta <= 0.001
    if matched:
        return
    if model_name == "poster_siglip2":
        print(
            "poster_siglip2 fold0 не повторяет сохраненный прогон: "
            "исходная ячейка перед головой создавала энкодер timm, "
            "и эта случайная инициализация сдвигала torch RNG. "
            "Пять голов учатся с чистого сида, как CLIP-L и E5. "
            "Старый чекпоинт poster_siglip2.pt не меняется.",
            flush=True,
        )
        return
    raise RuntimeError(
        f"{model_name} fold0 не повторил исходный прогон: "
        f"MAP@3 {best_map:.6f} против {original_map:.6f}, "
        f"эпоха {best_epoch} против {original_epoch}"
    )


def train_feature_fold(model_name: str, fold: int, n_folds: int = 5) -> dict:
    """Одна линейная голова на одном фолде. Пишет checkpoints/{model}_fold{i}.pt.

    Фолд 0 — тот же val, что у train_and_save. Исходный чекпоинт не трогается.
    Сид ставится так же, как в train_and_save на уже посчитанных признаках.
    CLIP-L и E5 на фолде 0 повторяют старый val. SigLIP2 нет: исходный прогон
    дополнительно инициализировал энкодер timm и сдвигал torch RNG.
    """
    if model_name not in config.RUNS:
        raise KeyError(f"Нет настроек для {model_name}")
    setup = config.RUNS[model_name]
    if setup.get("full_train"):
        raise ValueError(f"{model_name} учится через train_full_and_save")
    architecture = setup["architecture"]
    if architecture not in config.POSTER_FEATURE_ARCHITECTURES:
        raise ValueError("Пять разрезов считаются только для голов по готовым признакам")
    if fold < 0 or fold >= n_folds:
        raise ValueError(f"Фолд {fold} вне 0..{n_folds - 1}")
    fold_name = f"{model_name}_fold{fold}"
    path = checkpoint_path(fold_name)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        print(
            f"{fold_name}: чекпоинт уже есть, "
            f"val MAP@3={payload['best_val_map3']:.4f}, эпоха {payload['best_epoch']}",
            flush=True,
        )
        if fold == 0:
            _assert_fold0_matches(model_name, payload["best_val_map3"], payload["best_epoch"])
        return payload

    epoch_budget = int(setup["epochs"])
    lr = float(setup["lr"])
    batch_size = int(setup.get("batch_size", config.BATCH_SIZE))
    image_size = setup.get("image_size")
    max_length = setup.get("max_length")
    pretrained_name = setup.get("pretrained")
    grad_clip = setup.get("grad_clip")
    weight_decay = float(setup.get("weight_decay", 0.0))
    optimizer_name = setup.get("optimizer", "adamw")
    patience = setup.get("patience")
    seed_everything(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frame = read_split("train")
    folds = fold_ids(len(frame), n_folds)
    if not np.array_equal(folds == 0, validation_mask(len(frame))):
        raise RuntimeError("Фолд 0 не совпал со старым val")
    train_frame = frame.loc[folds != fold].reset_index(drop=True)
    val_frame = frame.loc[folds == fold].reset_index(drop=True)
    names = genre_names(train_frame)
    mean, std = year_stats(train_frame)
    vocab: list[str] = []
    from movieoracle.poster_features import ensure_features, train_feature_stats

    ensure_features(architecture)
    feature_mean, feature_std, embed_dim = train_feature_stats(architecture, train_frame)
    train_labels = labels_matrix(train_frame, names)
    train_loader = make_loader(
        architecture,
        train_frame,
        names,
        batch_size,
        shuffle=True,
        year_mean=mean,
        year_std=std,
        vocab=vocab or None,
        image_size=image_size,
        augment=False,
        max_length=max_length,
        pretrained_name=pretrained_name,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )
    val_loader = make_loader(
        architecture,
        val_frame,
        names,
        batch_size,
        shuffle=False,
        year_mean=mean,
        year_std=std,
        vocab=vocab or None,
        image_size=image_size,
        augment=False,
        max_length=max_length,
        pretrained_name=pretrained_name,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )
    model = build_model(fold_name, len(names), max(1, len(vocab)), embed_dim).to(device)
    last = model.head[-1]
    if not isinstance(last, nn.Linear):
        raise TypeError("Последний слой головы должен быть Linear")
    with torch.no_grad():
        last.bias.copy_(_prior_logits(train_labels).to(device))
    if optimizer_name != "adamw":
        raise KeyError("Пять разрезов заданы только для AdamW")
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()
    progress = RunProgress(epoch_budget, len(train_loader), len(val_loader))
    best_map = -1.0
    best_epoch = 0
    best_state = None
    best_true = None
    best_scores = None
    history = {"train_loss": [], "val_loss": [], "val_map3": []}
    print(
        f"{fold_name}: device={device}, trainable={trainable_parameter_count(model)}, "
        f"train={len(train_frame)}, val={len(val_frame)}, epochs={epoch_budget}, lr={lr}, "
        f"batch={batch_size}, vocab={len(vocab)}, image={image_size}",
        flush=True,
    )
    stale = 0
    completed = 0
    for epoch in range(1, epoch_budget + 1):
        train_loss, _, _ = _run_epoch(
            model, train_loader, criterion, optimizer, device, progress, epoch, "train", grad_clip
        )
        with torch.no_grad():
            val_loss, y_true, scores = _run_epoch(
                model, val_loader, criterion, None, device, progress, epoch, "val"
            )
        val_map = map_at_k(y_true, scores)
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["val_map3"].append(float(val_map))
        completed = epoch
        print(
            f"epoch {epoch}: train loss={train_loss:.4f} | "
            f"val loss={val_loss:.4f} MAP@3={val_map:.4f} | {progress.clock()}",
            flush=True,
        )
        if val_map > best_map:
            best_map = val_map
            best_epoch = epoch
            stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_true = y_true
            best_scores = scores
        else:
            stale += 1
            if patience is not None and stale >= int(patience):
                print(f"stop: val MAP@3 не рос {int(patience)} эпохи, лучшая эпоха {best_epoch}", flush=True)
                break
    _print_hits(best_true, best_scores, names)
    if fold == 0:
        _assert_fold0_matches(model_name, best_map, best_epoch)
    payload = {
        "model_name": fold_name,
        "architecture": architecture,
        "label_names": names,
        "vocab": vocab,
        "embed_dim": embed_dim,
        "image_size": _stored_image_size(image_size),
        "max_length": None if max_length is None else int(max_length),
        "pretrained": pretrained_name,
        "year_mean": mean,
        "year_std": std,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "state_dict": best_state,
        "best_val_map3": float(best_map),
        "history": history,
        "epochs": completed,
        "best_epoch": best_epoch,
        "lr": lr,
        "seed": config.SEED,
        "fold": fold,
        "n_folds": n_folds,
        "source_model": model_name,
    }
    torch.save(payload, path)
    print(f"saved {path} best val MAP@3={best_map:.4f} at epoch {best_epoch}", flush=True)
    return payload


def _score_feature_oof(model_names: list[str], n_folds: int) -> None:
    """Честный OOF: каждая строка оценена головой, которая ее не видела."""
    from movieoracle.predict import load_checkpoint, predict_proba

    frame = read_split("train")
    folds = fold_ids(len(frame), n_folds)
    names = genre_names(frame)
    labels = labels_matrix(frame, names)
    merged = []
    print(f"OOF фильмов: {len(frame)}. Это честный OOF трёх голов, без ruBERT-base.", flush=True)
    for model_name in model_names:
        scores = np.zeros((len(frame), len(names)), dtype=np.float32)
        for fold in range(n_folds):
            val_frame = frame.loc[folds == fold].reset_index(drop=True)
            predicted = predict_proba(f"{model_name}_fold{fold}", val_frame)
            scores[np.flatnonzero(folds == fold)] = predicted
        merged.append(scores)
        oof_map = map_at_k(labels, scores)
        fold0 = float(load_checkpoint(f"{model_name}_fold0")["best_val_map3"])
        original = float(load_checkpoint(model_name)["best_val_map3"])
        print(
            f"{model_name}: OOF MAP@3={oof_map:.4f}  "
            f"fold0={fold0:.4f}  исходный val={original:.4f}",
            flush=True,
        )
    soft_map = map_at_k(labels, np.mean(merged, axis=0))
    print(f"oof_soft3: OOF MAP@3={soft_map:.4f}  models={', '.join(model_names)}", flush=True)
    print("Сабмит добавит старый rubert_base равным весом. Для этой смеси OOF нет.", flush=True)


def train_feature_folds(model_names: list[str], n_folds: int = 5) -> None:
    """Пять голов на модель. Печатает OOF и не пишет сабмит."""
    for model_name in model_names:
        for fold in range(n_folds):
            train_feature_fold(model_name, fold, n_folds)
    _score_feature_oof(list(model_names), n_folds)
