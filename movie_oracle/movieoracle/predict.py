"""Val-метрика, ансамбль вероятностей и csv для Kaggle."""
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from movieoracle import config
from movieoracle.data import labels_matrix, make_loader, prepare_frames, read_split, seed_everything
from movieoracle.metric import map_at_k
from movieoracle.models import batch_logits, build_model


def load_checkpoint(model_name: str) -> dict:
    """Читает сохраненный прогон."""
    path = config.CHECKPOINT_DIR / f"{model_name}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_name" not in payload:
        raise KeyError(f"{path} не похож на чекпоинт прогона")
    return payload


def available_checkpoints() -> list[dict]:
    """Сводка чекпоинтов. Файлы без model_name пропускаются."""
    if not config.CHECKPOINT_DIR.exists():
        return []
    rows = []
    for path in sorted(config.CHECKPOINT_DIR.glob("*.pt")):
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if not isinstance(payload, dict) or "model_name" not in payload:
            continue
        rows.append(
            {
                "model_name": payload["model_name"],
                "best_val_map3": payload.get("best_val_map3"),
                "epochs": payload.get("epochs"),
                "best_epoch": payload.get("best_epoch"),
            }
        )
    return rows


def _model_from_payload(payload: dict) -> torch.nn.Module:
    vocab = payload.get("vocab") or []
    model = build_model(
        payload["model_name"],
        num_classes=len(payload["label_names"]),
        vocab_size=max(1, len(vocab)),
        embed_dim=payload.get("embed_dim", config.EMBED_DIM),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def _batches(payload: dict, frame: pd.DataFrame):
    return make_loader(
        payload["architecture"],
        frame,
        payload["label_names"],
        batch_size=64,
        shuffle=False,
        year_mean=float(payload["year_mean"]),
        year_std=float(payload["year_std"]),
        vocab=payload.get("vocab") or None,
        image_size=payload.get("image_size"),
        augment=False,
        max_length=payload.get("max_length"),
        pretrained_name=payload.get("pretrained"),
        feature_mean=payload.get("feature_mean"),
        feature_std=payload.get("feature_std"),
    )


def _tfidf_proba(payload: dict, frame: pd.DataFrame) -> np.ndarray:
    """Вероятности 22 логистических регрессий в порядке строк frame."""
    matrix = payload["vectorizer"].transform(frame["Description"].tolist())
    logits = np.asarray(matrix.dot(payload["coef"].T) + payload["intercept"], dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))).astype(np.float32)


@torch.no_grad()
def predict_proba(model_name: str, frame: pd.DataFrame) -> np.ndarray:
    """Вероятности жанров в порядке строк frame."""
    seed_everything(config.SEED)
    payload = load_checkpoint(model_name)
    if payload["architecture"] == "tfidf_logreg":
        return _tfidf_proba(payload, frame)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _model_from_payload(payload).to(device)
    loader = _batches(payload, frame)
    rows = {}
    for batch in loader:
        logits = batch_logits(model, batch, device)
        probs = torch.sigmoid(logits).cpu().numpy()
        for movie_id, row in zip(batch["ids"], probs):
            rows[movie_id] = row
    missing = [movie_id for movie_id in frame["Id"].tolist() if movie_id not in rows]
    if missing:
        raise KeyError(f"Нет предсказания для {missing[:3]}")
    return np.stack([rows[movie_id] for movie_id in frame["Id"].tolist()])


def _label_names(model_names: list[str]) -> list[str]:
    names = None
    for model_name in model_names:
        current = load_checkpoint(model_name)["label_names"]
        if names is None:
            names = current
        elif current != names:
            raise ValueError(f"Порядок жанров в {model_name} отличается от остальных")
    return names


def _merge(probabilities: list[np.ndarray], method: str) -> np.ndarray:
    if method == "soft":
        return np.mean(probabilities, axis=0)
    raise KeyError(f"Неизвестный ансамбль {method}")


def score_ensembles(ensembles: dict, extra_models: list[str] | None = None, extra_method: str = "soft") -> None:
    """Печатает val MAP@3. Модели не учит."""
    groups = dict(ensembles)
    if extra_models:
        groups["extra"] = {"models": list(extra_models), "method": extra_method}
    if not groups:
        print("Составов нет")
        return
    _train_frame, val_frame = prepare_frames()
    cache = {}
    print(f"val фильмов: {len(val_frame)}")
    for name, group in groups.items():
        model_names = list(group["models"])
        method = group["method"]
        names = _label_names(model_names)
        stored = []
        for model_name in model_names:
            if model_name not in cache:
                cache[model_name] = predict_proba(model_name, val_frame)
            stored.append(cache[model_name])
        merged = _merge(stored, method)
        score = map_at_k(labels_matrix(val_frame, names), merged)
        print(f"{name}: val MAP@3={score:.4f}  method={method}  models={', '.join(model_names)}")


def cooccurrence_affinity(frame: pd.DataFrame, names: list[str], alpha: float = 0.5) -> np.ndarray:
    """P(j|i) - P(j) по размеченным фильмам. Диагональ нулевая."""
    labels = labels_matrix(frame, names).astype(np.float64)
    labels = labels[labels.sum(axis=1) > 0]
    if len(labels) == 0:
        raise ValueError("Нет фильмов с жанрами для встречаемости")
    count = labels.sum(axis=0)
    joint = labels.T @ labels
    marginal = count / len(labels)
    conditional = (joint + alpha) / (count[:, None] + alpha * len(names))
    matrix = conditional - marginal[None, :]
    np.fill_diagonal(matrix, 0.0)
    return matrix


def rerank_by_cooccurrence(
    scores: np.ndarray,
    affinity: np.ndarray,
    strength: float,
    pool: int = 6,
) -> np.ndarray:
    """Порядок жанров: тройка из pool лучших плюс бонус совместной встречаемости.

    Сила 0 оставляет порядок по вероятности. На выходе числа только кодируют
    порядок, это уже не вероятности.
    """
    scores = np.asarray(scores, dtype=np.float64)
    base = np.argsort(-scores, axis=1, kind="stable")
    n_rows, n_genres = scores.shape
    if strength == 0.0 or pool < 3:
        order = base
    else:
        pool = min(pool, n_genres)
        triples = np.asarray(list(permutations(range(pool), 3)), dtype=np.int64)
        chosen = base[:, :pool][:, triples]
        first_idx, second_idx, third_idx = chosen[:, :, 0], chosen[:, :, 1], chosen[:, :, 2]
        rows = np.arange(n_rows)[:, None]
        pair_ab = affinity[first_idx, second_idx]
        pair_ac = affinity[first_idx, third_idx]
        pair_bc = affinity[second_idx, third_idx]
        utility = (
            scores[rows, first_idx]
            + (scores[rows, second_idx] + strength * pair_ab) / 2.0
            + (scores[rows, third_idx] + strength * 0.5 * (pair_ac + pair_bc)) / 3.0
        )
        top = chosen[np.arange(n_rows), utility.argmax(axis=1)]
        used = (base[:, :, None] == top[:, None, :]).any(axis=2)
        order = np.concatenate([top, base[~used].reshape(n_rows, n_genres - 3)], axis=1)
    encoded = np.empty((n_rows, n_genres), dtype=np.float64)
    encoded[np.arange(n_rows)[:, None], order] = np.arange(n_genres, 0, -1, dtype=np.float64)
    return encoded


def score_cooccurrence(
    model_names: list[str],
    strengths: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5),
    pool: int = 6,
) -> None:
    """Печатает val MAP@3 мягкого среднего после перестановки тройки. Модели не учит."""
    train_frame, val_frame = prepare_frames()
    names = _label_names(list(model_names))
    affinity = cooccurrence_affinity(train_frame, names)
    merged = np.mean([predict_proba(name, val_frame) for name in model_names], axis=0)
    labels = labels_matrix(val_frame, names)
    print(f"val фильмов: {len(val_frame)}  pool={pool}  models={', '.join(model_names)}")
    for strength in strengths:
        ranked = rerank_by_cooccurrence(merged, affinity, strength, pool)
        score = map_at_k(labels, ranked)
        print(f"pair_{strength:.2f}: val MAP@3={score:.4f}  strength={strength:.2f}")


def top_labels(scores: np.ndarray, names: list[str], k: int | None = None) -> list[str]:
    """k жанров через пробел, от большей вероятности к меньшей."""
    if k is None:
        k = config.SUBMISSION_K
    order = np.argsort(-scores, axis=1)[:, :k]
    return [" ".join(names[int(index)] for index in row) for row in order]


def write_submission(
    model_names,
    ensemble: str = "soft",
    filename: str | None = None,
    pair_strength: float = 0.0,
    pair_pool: int = 6,
) -> Path:
    """Пишет Id,Predicted на весь тест. Одна модель или среднее вероятностей.

    pair_strength больше нуля переставляет первые жанры по встречаемости
    из обучающей части того же val-разреза.
    """
    if isinstance(model_names, str):
        model_names = [model_names]
    model_names = list(model_names)
    if not model_names:
        raise ValueError("Список моделей пуст")
    if filename is None:
        filename = model_names[0] if len(model_names) == 1 else f"ensemble_{ensemble}"
    test = read_split("test")
    names = _label_names(model_names)
    stored = [predict_proba(model_name, test) for model_name in model_names]
    merged = stored[0] if len(stored) == 1 else _merge(stored, ensemble)
    if pair_strength:
        train_frame, _val_frame = prepare_frames()
        merged = rerank_by_cooccurrence(
            merged,
            cooccurrence_affinity(train_frame, names),
            pair_strength,
            pair_pool,
        )
    predicted = top_labels(merged, names)
    frame = pd.DataFrame({"Id": test["Id"].tolist(), "Predicted": predicted})
    if len(frame) != len(test) or frame["Id"].duplicated().any():
        raise ValueError("Сабмит не совпал со строками теста")
    if frame["Predicted"].eq("").any():
        raise ValueError("Пустое предсказание")
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SUBMISSION_DIR / f"{filename}.csv"
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"saved {path} rows={len(frame)}")
    print(frame.head(3).to_string(index=False))
    return path


def write_grouped_submission(groups: list[list[str]], filename: str) -> Path:
    """Пишет сабмит: среднее вероятностей внутри группы, затем среднее групп.

    Пять голов одной модели весят столько же, сколько один ruBERT-base.
    """
    if not groups or any(len(group) == 0 for group in groups):
        raise ValueError("Список групп пуст")
    flat = [model_name for group in groups for model_name in group]
    test = read_split("test")
    names = _label_names(flat)
    group_means = []
    for group in groups:
        stored = [predict_proba(model_name, test) for model_name in group]
        group_means.append(np.mean(stored, axis=0))
    merged = np.mean(group_means, axis=0)
    predicted = top_labels(merged, names)
    frame = pd.DataFrame({"Id": test["Id"].tolist(), "Predicted": predicted})
    if len(frame) != len(test) or frame["Id"].duplicated().any():
        raise ValueError("Сабмит не совпал со строками теста")
    if frame["Predicted"].eq("").any():
        raise ValueError("Пустое предсказание")
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SUBMISSION_DIR / f"{filename}.csv"
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"saved {path} rows={len(frame)}")
    print(frame.head(3).to_string(index=False))
    return path
