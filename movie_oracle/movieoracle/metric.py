"""MAP@3 так, как она записана на странице соревнования."""
import numpy as np

from movieoracle import config


def map_at_k(y_true: np.ndarray, scores: np.ndarray, k: int | None = None) -> float:
    """Средний AP@k. Порядок предсказаний берется из scores, по убыванию."""
    if k is None:
        k = config.MAP_K
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    ranked = np.argsort(-scores, axis=1)
    values = []
    for row, truth_row in zip(ranked, y_true):
        truth = np.flatnonzero(truth_row > 0.5)
        if truth.size == 0:
            continue
        truth_set = {int(index) for index in truth}
        hits = 0
        total = 0.0
        for rank, pred in enumerate(row[:k], start=1):
            if int(pred) in truth_set:
                hits += 1
                total += hits / rank
        values.append(total / min(len(truth_set), k))
    if not values:
        return 0.0
    return float(np.mean(values))


def check_metric() -> tuple[float, float]:
    """Два числа из примера на странице: триллер на третьем месте и на втором."""
    y_true = np.array([[1, 0, 1, 1]], dtype=np.float32)
    thriller_third = np.array([[0.9, 0.5, 0.4, 0.1]], dtype=np.float32)
    thriller_second = np.array([[0.9, 0.2, 0.5, 0.1]], dtype=np.float32)
    third = map_at_k(y_true, thriller_third, k=3)
    second = map_at_k(y_true, thriller_second, k=3)
    if abs(third - (1.0 + 2.0 / 3.0) / 3.0) > 1e-6:
        raise AssertionError(third)
    if abs(second - 2.0 / 3.0) > 1e-6:
        raise AssertionError(second)
    return third, second


def topk_hit_rates(y_true: np.ndarray, scores: np.ndarray, k: int | None = None) -> list[float]:
    """Доля фильмов жанра, у которых он есть среди первых k предсказаний."""
    if k is None:
        k = config.MAP_K
    ranked = np.argsort(-np.asarray(scores), axis=1)[:, :k]
    rates = []
    for class_index in range(y_true.shape[1]):
        mask = np.asarray(y_true)[:, class_index] > 0.5
        support = int(mask.sum())
        if support == 0:
            rates.append(float("nan"))
            continue
        hit = (ranked[mask] == class_index).any(axis=1).mean()
        rates.append(float(hit))
    return rates
