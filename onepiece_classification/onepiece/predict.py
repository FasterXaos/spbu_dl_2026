"""Загрузка сохраненной модели и сабмит без повторного обучения."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

from onepiece import config
from onepiece.data import ImageTable, TestIds, build_transform, load_train_frame
from onepiece.models import build_model
from onepiece.train import checkpoint_path


def load_checkpoint(model_name: str) -> dict:
    """Читает чекпоинт. Обучение для этого не нужно."""
    path = checkpoint_path(model_name)
    if not path.exists():
        raise FileNotFoundError(f"Нет чекпоинта {path}. Сначала запустите обучение {model_name}.")
    return torch.load(path, map_location="cpu", weights_only=False)


def available_checkpoints() -> list[dict]:
    """Краткие метрики всех уже сохраненных прогонов."""
    rows = []
    if not config.CHECKPOINT_DIR.exists():
        return rows
    for path in sorted(config.CHECKPOINT_DIR.glob("*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        rows.append(
            {
                "model_name": payload["model_name"],
                "best_val_acc": payload["best_val_acc"],
                "best_val_f1": payload["best_val_f1"],
                "epochs": payload["epochs"],
                "path": str(path),
            }
        )
    return rows


def best_model_name() -> str:
    """Имя прогона с лучшей val accuracy среди сохраненных."""
    rows = [row for row in available_checkpoints() if row["best_val_acc"] is not None]
    if not rows:
        raise FileNotFoundError("Чекпоинтов с val accuracy еще нет.")
    return max(rows, key=lambda row: row["best_val_acc"])["model_name"]


def predict_test(model_name: str, batch_size: int = config.BATCH_SIZE, tta: bool = False) -> pd.DataFrame:
    """Предсказания для id из шаблона сабмита. Колонки id и label.

    tta=True усредняет логиты кадра и его горизонтального отражения.
    """
    payload = load_checkpoint(model_name)
    model = build_model(model_name)
    model.load_state_dict(payload["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    template = pd.read_csv(config.SUBMISSION_TEMPLATE)
    dataset = TestIds(
        template["id"].astype(str).tolist(),
        build_transform(
            payload["image_size"],
            payload["pretrained_norm"],
            train=False,
            resize=payload.get("resize", "stretch"),
        ),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=config.NUM_WORKERS)
    predictions = []
    with torch.no_grad():
        for inputs in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            if tta:
                logits = (logits + model(torch.flip(inputs, dims=[3]))) / 2
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    labels = np.concatenate(predictions).astype(int)
    return pd.DataFrame({"id": template["id"].astype(str), "label": labels})


def _as_model_list(model_name: str | list[str] | tuple[str, ...] | None) -> list[str] | None:
    if model_name is None:
        return None
    if isinstance(model_name, str):
        return [model_name]
    names = [str(name) for name in model_name]
    if not names:
        raise ValueError("Список моделей пуст.")
    return names


def _combine(probabilities: list[np.ndarray], method: str) -> np.ndarray:
    if method not in {"soft", "vote"}:
        raise ValueError("ensemble должен быть 'soft' или 'vote'.")
    if method == "soft":
        return np.mean(probabilities, axis=0).argmax(axis=1).astype(int)
    votes = np.stack([matrix.argmax(axis=1) for matrix in probabilities], axis=1)
    chosen = []
    for row in votes:
        values, counts = np.unique(row, return_counts=True)
        winners = values[counts == counts.max()]
        # При ничьей остается метка первой модели в списке.
        chosen.append(int(row[0] if len(winners) > 1 else winners[0]))
    return np.asarray(chosen, dtype=int)


def _probability_cache(split: str, model_name: str) -> Path:
    return config.CHECKPOINT_DIR / "probs" / split / f"{model_name}.npy"


def _load_probabilities(model_name: str, dataset, rows: int, split: str, batch_size: int) -> np.ndarray:
    path = _probability_cache(split, model_name)
    checkpoint = checkpoint_path(model_name)
    if path.exists() and path.stat().st_mtime >= checkpoint.stat().st_mtime:
        cached = np.load(path)
        if len(cached) == rows:
            return cached
    payload = load_checkpoint(model_name)
    model = build_model(model_name)
    model.load_state_dict(payload["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=config.NUM_WORKERS)
    chunks = []
    with torch.no_grad():
        for batch in loader:
            inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
            chunks.append(torch.softmax(model(inputs.to(device)), dim=1).cpu().numpy())
    matrix = np.concatenate(chunks, axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)
    del model
    return matrix


def _test_probabilities(model_name: str, batch_size: int) -> tuple[pd.DataFrame, np.ndarray]:
    payload = load_checkpoint(model_name)
    template = pd.read_csv(config.SUBMISSION_TEMPLATE, dtype={"id": str})
    dataset = TestIds(
        template["id"].tolist(),
        build_transform(
            payload["image_size"],
            payload["pretrained_norm"],
            train=False,
            resize=payload.get("resize", "stretch"),
        ),
    )
    matrix = _load_probabilities(model_name, dataset, len(template), "test", batch_size)
    return template, matrix


def _train_probabilities(model_name: str, frame: pd.DataFrame, batch_size: int) -> np.ndarray:
    payload = load_checkpoint(model_name)
    dataset = ImageTable(
        frame,
        build_transform(
            payload["image_size"],
            payload["pretrained_norm"],
            train=False,
            resize=payload.get("resize", "stretch"),
        ),
    )
    return _load_probabilities(model_name, dataset, len(frame), "train", batch_size)


def _metric_row(name: str, method: str, models: list[str], y_true, y_pred) -> dict:
    return {
        "name": name,
        "method": method,
        "models": len(models),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def _print_metric_table(rows: list[dict]) -> None:
    print("name method models macro_f1 accuracy balanced_accuracy weighted_f1")
    for row in rows:
        print(
            "{name} {method} {models} {macro_f1:.5f} {accuracy:.5f} "
            "{balanced_accuracy:.5f} {weighted_f1:.5f}".format(**row)
        )


def score_ensembles(
    ensembles: dict,
    extra_models: list[str] | None = None,
    extra_method: str = "soft",
    batch_size: int = 16,
) -> list[dict]:
    """Считает ансамбли на всех уникальных train-картинках, не на тесте.

    ensembles: имя -> {"models": [...], "method": "soft" или "vote"}.
    extra_models: отдельный состав. Пустой список пропускается.
    Повторный запуск берет вероятности из checkpoints/probs/train.
    """
    specs = []
    for name, spec in ensembles.items():
        models = [str(model) for model in spec["models"]]
        if not models:
            raise ValueError(f"У ансамбля {name} пустой список моделей.")
        specs.append((str(name), spec.get("method", "soft"), models))
    if extra_models:
        specs.append(("extra", extra_method, [str(model) for model in extra_models]))
    needed = []
    for _, _, models in specs:
        for model in models:
            if model not in needed:
                needed.append(model)
    frame = load_train_frame()
    stored = {}
    for index, model in enumerate(needed, start=1):
        print(f"train probs {index}/{len(needed)} {model}", flush=True)
        stored[model] = _train_probabilities(model, frame, batch_size)
    y_true = frame["label"].to_numpy()
    rows = []
    for name, method, models in specs:
        labels = _combine([stored[model] for model in models], method)
        rows.append(_metric_row(name, method, models, y_true, labels))
    print(f"train images {len(frame)}", flush=True)
    _print_metric_table(rows)
    return rows


def _ensemble_filename(names: list[str], method: str) -> str:
    return "ensemble_" + method + "__" + "__".join(names) + ".csv"


def write_submission(
    model_name: str | list[str] | tuple[str, ...] | None = None,
    tta: bool = False,
    ensemble: str = "soft",
    filename: str | None = None,
) -> Path:
    """Пишет csv сабмита. model_name=None берет лучший сохраненный val accuracy.

    Строка — одна модель. Список — ансамбль: soft усредняет вероятности,
    vote берет большинство меток и при ничьей оставляет метку первой модели.
    При tta=True файл называется <модель>_tta.csv. Для списка tta не используется.
    filename задает имя файла в папке сабмитов.
    """
    names = _as_model_list(model_name)
    requested = filename
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    if names is None:
        names = [best_model_name()]
    if len(names) == 1:
        frame = predict_test(names[0], tta=tta)
        filename = f"{names[0]}_tta.csv" if tta else f"{names[0]}.csv"
        source = f"{names[0]} tta={tta}"
    else:
        if tta:
            raise ValueError("Для списка моделей tta не используется.")
        template = None
        matrices = []
        for name in names:
            template, matrix = _test_probabilities(name, batch_size=16)
            matrices.append(matrix)
        labels = _combine(matrices, ensemble)
        frame = pd.DataFrame({"id": template["id"], "label": labels})
        filename = _ensemble_filename(names, ensemble)
        source = f"ensemble {ensemble} " + ",".join(names)
    if requested is not None:
        filename = requested if requested.endswith(".csv") else f"{requested}.csv"
    path = config.SUBMISSION_DIR / filename
    frame.to_csv(path, index=False)
    print(f"submission {path} rows={len(frame)} from {source}")
    print(frame["label"].value_counts().sort_index().to_string())
    return path
