"""Чтение таблиц, словарь описания и батчи постеров."""
import random
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from movieoracle import config

_TOKEN = re.compile(r"[0-9a-zа-яе]+")
_SKIP_COLUMNS = {"Id", "Year", "Description", "labels"}
_FRAMES: dict[str, pd.DataFrame] = {}


def seed_everything(seed: int) -> None:
    """Фиксирует сиды и число потоков torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config.TORCH_THREADS)


def read_split(name: str) -> pd.DataFrame:
    """train или test. Id остается строкой, описание не пустое."""
    if name not in _FRAMES:
        frame = pd.read_csv(config.DATA_DIR / f"{name}.csv", dtype={"Id": str}, encoding="utf-8-sig")
        frame["Description"] = frame["Description"].fillna("").astype(str)
        frame["Year"] = frame["Year"].astype(int)
        _FRAMES[name] = frame
    return _FRAMES[name]


def genre_names(frame: pd.DataFrame | None = None) -> list[str]:
    """Порядок жанров — порядок бинарных колонок train.csv."""
    frame = read_split("train") if frame is None else frame
    return [column for column in frame.columns if column not in _SKIP_COLUMNS]


def validation_mask(n_rows: int) -> np.ndarray:
    """True на val-строках. Один и тот же разрез при каждом запуске."""
    rng = np.random.default_rng(config.SEED)
    order = rng.permutation(n_rows)
    n_val = int(round(n_rows * config.VAL_FRACTION))
    mask = np.zeros(n_rows, dtype=bool)
    mask[order[:n_val]] = True
    return mask


def fold_ids(n_rows: int, n_folds: int = 5) -> np.ndarray:
    """Номер фолда каждой строки. Остаток от деления получают первые фолды.

    Перестановка та же, что у validation_mask. На 5608 строках и 5 фолдах
    фолд 0 — это и есть старый val из 1122 фильмов.
    """
    if n_folds < 2:
        raise ValueError("Нужно хотя бы два фолда")
    rng = np.random.default_rng(config.SEED)
    order = rng.permutation(n_rows)
    folds = np.empty(n_rows, dtype=np.int64)
    base, extra = divmod(n_rows, n_folds)
    start = 0
    for fold in range(n_folds):
        size = base + (1 if fold < extra else 0)
        folds[order[start : start + size]] = fold
        start += size
    return folds


def prepare_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train без val и val. Оба кадра в порядке исходного csv."""
    train = read_split("train")
    mask = validation_mask(len(train))
    train_frame = train.loc[~mask].reset_index(drop=True)
    val_frame = train.loc[mask].reset_index(drop=True)
    return train_frame, val_frame


def poster_path(movie_id: str):
    """Файл постера по Id."""
    return config.POSTER_DIR / f"{movie_id}.jpg"


def load_rgb(movie_id: str) -> np.ndarray:
    """Постер как RGB uint8, для картинок в ноутбуке."""
    with Image.open(poster_path(movie_id)) as image:
        return np.asarray(image.convert("RGB"))


def tokenize(text: str) -> list[str]:
    """Слова в нижнем регистре. Буква ё приводится к е."""
    return _TOKEN.findall(text.lower().replace("ё", "е"))


def fit_vocab(texts: list[str]) -> list[str]:
    """Словарь по обучающей части. Индекс 0 пустой и служит padding."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize(text))
    words = [word for word, count in counts.most_common() if count >= config.MIN_DF]
    return [""] + words[: config.MAX_VOCAB]


def _stoi(vocab: list[str]) -> dict[str, int]:
    return {word: index for index, word in enumerate(vocab) if word}


def encode_text(text: str, vocab: list[str]) -> list[int]:
    """Индексы слов. Неизвестные слова выкидываются. Пустой текст — один ноль."""
    mapping = _stoi(vocab)
    ids = [mapping[token] for token in tokenize(text) if token in mapping]
    return ids or [0]


def tfidf_terms(text: str) -> list[str]:
    """Слова и пары соседних слов. Тот же токенизатор, что у мешка слов."""
    tokens = tokenize(text)
    terms = list(tokens)
    terms.extend(f"{left} {right}" for left, right in zip(tokens, tokens[1:]))
    return terms


def labels_matrix(frame: pd.DataFrame, names: list[str]) -> np.ndarray:
    """Бинарная матрица жанров в заданном порядке."""
    return frame.loc[:, names].to_numpy(dtype=np.float32)


def year_stats(frame: pd.DataFrame) -> tuple[float, float]:
    """Среднее и std года по той части, на которой учимся."""
    values = frame["Year"].to_numpy(dtype=np.float64)
    std = float(values.std())
    return float(values.mean()), std if std > 0 else 1.0


def year_feature(frame: pd.DataFrame, mean: float, std: float) -> np.ndarray:
    """Год одним числом около нуля."""
    values = frame["Year"].to_numpy(dtype=np.float64)
    return ((values - mean) / std).astype(np.float32)


def active_labels(row: pd.Series, names: list[str]) -> str:
    """Жанры одной строки через пробел."""
    return " ".join(name for name in names if int(row[name]) == 1)


def dataset_report() -> dict:
    """Сводка для ячейки с данными. Ничего не учит."""
    train = read_split("train")
    test = read_split("test")
    names = genre_names(train)
    counts = train.loc[:, names].sum().astype(int)
    per_film = train.loc[:, names].sum(axis=1).astype(int).value_counts().sort_index()
    ids = list(train["Id"]) + list(test["Id"])
    missing = sum(not poster_path(movie_id).exists() for movie_id in ids)
    return {
        "n_train": len(train),
        "n_test": len(test),
        "genres": names,
        "counts": counts,
        "labels_per_film": per_film,
        "year_train": (int(train["Year"].min()), int(train["Year"].max())),
        "year_test": (int(test["Year"].min()), int(test["Year"].max())),
        "missing_posters": missing,
        "desc_median": int(train["Description"].str.len().median()),
        "n_posters": sum(1 for _ in config.POSTER_DIR.glob("*.jpg")),
    }


class TextDataset(Dataset):
    """Уже нарезанные индексы слов, год и бинарные жанры."""

    def __init__(self, frame: pd.DataFrame, names: list[str], vocab: list[str], year_mean: float, year_std: float) -> None:
        self.ids = frame["Id"].tolist()
        self.encoded = [encode_text(text, vocab) for text in frame["Description"].tolist()]
        self.years = year_feature(frame, year_mean, year_std)
        self.labels = labels_matrix(frame, names) if set(names).issubset(frame.columns) else None

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        label = None if self.labels is None else self.labels[index]
        return self.encoded[index], float(self.years[index]), label, self.ids[index]


class PosterDataset(Dataset):
    """Постер, год и бинарные жанры. image_size — сторона квадрата или (ширина, высота)."""

    def __init__(
        self,
        frame: pd.DataFrame,
        names: list[str],
        year_mean: float,
        year_std: float,
        image_size: int | tuple[int, int],
        augment: bool,
        imagenet: bool = False,
    ) -> None:
        self.frame = frame
        self.ids = frame["Id"].tolist()
        self.years = year_feature(frame, year_mean, year_std)
        self.labels = labels_matrix(frame, names) if set(names).issubset(frame.columns) else None
        self.image_size = image_size
        self.augment = augment
        self.imagenet = imagenet

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        image = _poster_tensor(self.ids[index], self.image_size, self.augment, self.imagenet)
        label = None if self.labels is None else self.labels[index]
        return image, float(self.years[index]), label, self.ids[index]


def _poster_tensor(
    movie_id: str,
    image_size: int | tuple[int, int],
    augment: bool,
    imagenet: bool = False,
) -> torch.Tensor:
    if isinstance(image_size, (list, tuple)):
        width, height = int(image_size[0]), int(image_size[1])
    else:
        width = height = int(image_size)
    with Image.open(poster_path(movie_id)) as image:
        image = image.convert("RGB").resize((width, height), Image.BILINEAR)
        if augment and random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
        array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    if imagenet:
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]
        return (tensor - mean) / std
    return (tensor - 0.5) / 0.5


def _labels_tensor(batch) -> torch.Tensor | None:
    if batch[0][2] is None:
        return None
    stacked = np.stack([item[2] for item in batch]).astype(np.float32)
    return torch.from_numpy(stacked)


def collate_text(batch):
    """Склеивает слова в одну ленту для EmbeddingBag."""
    tokens: list[int] = []
    offsets: list[int] = []
    years: list[float] = []
    ids: list[str] = []
    cursor = 0
    for encoded, year, _label, movie_id in batch:
        offsets.append(cursor)
        tokens.extend(encoded)
        cursor += len(encoded)
        years.append(year)
        ids.append(movie_id)
    return {
        "tokens": torch.tensor(tokens, dtype=torch.long),
        "offsets": torch.tensor(offsets, dtype=torch.long),
        "years": torch.tensor(years, dtype=torch.float32),
        "labels": _labels_tensor(batch),
        "ids": ids,
    }


class BertTextDataset(Dataset):
    """Токены готового токенизатора, год и бинарные жанры."""

    def __init__(
        self,
        frame: pd.DataFrame,
        names: list[str],
        pretrained_name: str,
        max_length: int,
        year_mean: float,
        year_std: float,
    ) -> None:
        from transformers import AutoTokenizer
        import transformers

        transformers.logging.set_verbosity_error()
        tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
        encoded = tokenizer(
            frame["Description"].tolist(),
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.ids = frame["Id"].tolist()
        self.input_ids = encoded["input_ids"]
        self.attention_mask = encoded["attention_mask"]
        self.years = year_feature(frame, year_mean, year_std)
        self.labels = labels_matrix(frame, names) if set(names).issubset(frame.columns) else None

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        label = None if self.labels is None else self.labels[index]
        return self.input_ids[index], self.attention_mask[index], float(self.years[index]), label, self.ids[index]


def collate_bert(batch):
    """Паддинг до самой длинной строки батча."""
    width = max(len(item[0]) for item in batch)
    input_ids = torch.zeros(len(batch), width, dtype=torch.long)
    attention_mask = torch.zeros(len(batch), width, dtype=torch.long)
    years = []
    ids = []
    for index, (tokens, mask, year, _label, movie_id) in enumerate(batch):
        length = len(tokens)
        input_ids[index, :length] = torch.tensor(tokens, dtype=torch.long)
        attention_mask[index, :length] = torch.tensor(mask, dtype=torch.long)
        years.append(year)
        ids.append(movie_id)
    labels = None
    if batch[0][3] is not None:
        labels = torch.from_numpy(np.stack([item[3] for item in batch]).astype(np.float32))
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "years": torch.tensor(years, dtype=torch.float32),
        "labels": labels,
        "ids": ids,
    }


def collate_text_pad(batch):
    """Паддинг до самой длинной строки батча. lengths — число настоящих токенов."""
    rows: list[list[int]] = []
    lengths: list[int] = []
    years: list[float] = []
    ids: list[str] = []
    for encoded, year, _label, movie_id in batch:
        if encoded == [0]:
            rows.append([])
            lengths.append(0)
        else:
            rows.append(encoded)
            lengths.append(len(encoded))
        years.append(year)
        ids.append(movie_id)
    width = max(max(lengths, default=0), 5)
    tokens = torch.zeros(len(batch), width, dtype=torch.long)
    for index, row in enumerate(rows):
        if row:
            tokens[index, : len(row)] = torch.tensor(row, dtype=torch.long)
    return {
        "tokens": tokens,
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "years": torch.tensor(years, dtype=torch.float32),
        "labels": _labels_tensor(batch),
        "ids": ids,
    }


class CachedFeatureDataset(Dataset):
    """Готовые признаки постера, год и жанры. feature_mean считается только по train."""

    def __init__(
        self,
        frame: pd.DataFrame,
        names: list[str],
        year_mean: float,
        year_std: float,
        features: np.ndarray,
        feature_ids: np.ndarray,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
    ) -> None:
        lookup = {str(movie_id): index for index, movie_id in enumerate(feature_ids)}
        rows = [lookup[str(movie_id)] for movie_id in frame["Id"]]
        chosen = np.asarray(features[rows], dtype=np.float32)
        mean = np.asarray(feature_mean, dtype=np.float32)
        std = np.asarray(feature_std, dtype=np.float32)
        self.features = (chosen - mean) / std
        self.ids = frame["Id"].tolist()
        self.years = year_feature(frame, year_mean, year_std)
        self.labels = labels_matrix(frame, names) if set(names).issubset(frame.columns) else None

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        label = None if self.labels is None else self.labels[index]
        return self.features[index], float(self.years[index]), label, self.ids[index]


def collate_features(batch):
    """Стек уже посчитанных признаков постера."""
    return {
        "features": torch.from_numpy(np.stack([item[0] for item in batch]).astype(np.float32)),
        "years": torch.tensor([item[1] for item in batch], dtype=torch.float32),
        "labels": _labels_tensor(batch),
        "ids": [item[3] for item in batch],
    }


def collate_poster(batch):
    """Обычный стек картинок."""
    return {
        "images": torch.stack([item[0] for item in batch]),
        "years": torch.tensor([item[1] for item in batch], dtype=torch.float32),
        "labels": _labels_tensor(batch),
        "ids": [item[3] for item in batch],
    }


def make_loader(
    kind: str,
    frame: pd.DataFrame,
    names: list[str],
    batch_size: int,
    shuffle: bool,
    year_mean: float,
    year_std: float,
    vocab: list[str] | None = None,
    image_size: int | tuple[int, int] | list[int] | None = None,
    augment: bool = False,
    max_length: int | None = None,
    pretrained_name: str | None = None,
    feature_mean: np.ndarray | None = None,
    feature_std: np.ndarray | None = None,
) -> DataLoader:
    """Батчи текста или постеров. Последний train-батч из одной строки отбрасывается."""
    if kind in {"text_bow", "text_cnn"}:
        if vocab is None:
            raise ValueError(f"Для {kind} нужен словарь")
        dataset = TextDataset(frame, names, vocab, year_mean, year_std)
        collate = collate_text if kind == "text_bow" else collate_text_pad
    elif kind in {"rubert_tiny2", "rubert_base"}:
        dataset = BertTextDataset(
            frame,
            names,
            pretrained_name or config.RUBERT_NAME,
            int(max_length or 192),
            year_mean,
            year_std,
        )
        collate = collate_bert
    elif kind in config.POSTER_FEATURE_ARCHITECTURES:
        if feature_mean is None or feature_std is None:
            raise ValueError(f"Для {kind} нужны среднее и std признаков train")
        from movieoracle.poster_features import load_matrix

        matrix, feature_ids = load_matrix(kind)
        dataset = CachedFeatureDataset(
            frame,
            names,
            year_mean,
            year_std,
            matrix,
            feature_ids,
            feature_mean,
            feature_std,
        )
        collate = collate_features
    elif kind in {"poster_cnn", "poster_resnet18"}:
        dataset = PosterDataset(
            frame,
            names,
            year_mean,
            year_std,
            image_size,
            augment,
            imagenet=kind == "poster_resnet18",
        )
        collate = collate_poster
    else:
        raise KeyError(f"Неизвестный вид данных {kind}")
    drop_last = bool(augment or shuffle) and len(dataset) % batch_size == 1
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate,
        drop_last=drop_last,
    )
