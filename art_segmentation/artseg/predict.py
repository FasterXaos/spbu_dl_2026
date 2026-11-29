"""Загрузка сохраненной модели и сабмит без повторного обучения."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from artseg import config
from artseg.data import list_test_records, make_loader, make_splits, remap_mask
from artseg.models import build_model
from artseg.train import checkpoint_path, scores_from_confusion, update_confusion


# Пустая маска в сабмите. Пустая ячейка читается как null и отклоняется.
EMPTY_RLE = "-"


def mask_to_rle(mask: np.ndarray) -> str:
    """Колонный Kaggle RLE. mask: двумерная бинарная маска, старт с 1."""
    flat = np.asarray(mask, dtype=bool).reshape(mask.shape[0], mask.shape[1]).flatten(order="F")
    if not flat.any():
        return EMPTY_RLE
    padded = np.concatenate(([False], flat, [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts = changes[0::2] + 1
    lengths = changes[1::2] - changes[0::2]
    pairs = np.column_stack((starts, lengths)).ravel()
    return " ".join(str(int(value)) for value in pairs)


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
                "best_val_miou": payload.get("best_val_miou"),
                "best_val_dice": payload.get("best_val_dice"),
                "best_val_kaggle": payload.get("best_val_kaggle"),
                "epochs": payload.get("epochs"),
                "best_epoch": payload.get("best_epoch"),
                "path": str(path),
            }
        )
    return rows


def best_model_name() -> str:
    """Имя прогона с лучшим val mIoU среди сохраненных. Полный train без val сюда не входит."""
    rows = [row for row in available_checkpoints() if row["best_val_miou"] is not None]
    if not rows:
        raise FileNotFoundError("Чекпоинтов с val mIoU еще нет.")
    return max(rows, key=lambda row: row["best_val_miou"])["model_name"]


def restore_logits(logits: torch.Tensor, batch: dict, index: int) -> torch.Tensor:
    """Возвращает логиты одного кадра к исходному размеру картины."""
    one = logits[index : index + 1]
    if batch["mode"][index] == "pad":
        top = int(batch["top"][index])
        left = int(batch["left"][index])
        height = int(batch["nh"][index])
        width = int(batch["nw"][index])
        one = one[:, :, top : top + height, left : left + width]
    orig_h = int(batch["orig_h"][index])
    orig_w = int(batch["orig_w"][index])
    if one.shape[-2:] != (orig_h, orig_w):
        one = F.interpolate(one, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    return one


def _as_model_list(model_name: str | list[str] | tuple[str, ...] | None) -> list[str] | None:
    if model_name is None:
        return None
    if isinstance(model_name, str):
        return [model_name]
    names = [str(name) for name in model_name]
    if not names:
        raise ValueError("Список моделей пуст.")
    return names


def _load_model(model_name: str, device: torch.device) -> torch.nn.Module:
    payload = load_checkpoint(model_name)
    model = build_model(model_name)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model


def _geometry_key(model_name: str) -> tuple:
    setup = config.RUNS[model_name]
    return (int(setup.get("image_size", config.IMAGE_SIZE)), setup.get("resize", "stretch"))


def _combine(probabilities: list[torch.Tensor], method: str) -> torch.Tensor:
    """probabilities: список тензоров N,C,H,W одного размера. Возвращает метки N,H,W."""
    if method not in {"soft", "vote"}:
        raise ValueError("ensemble должен быть 'soft' или 'vote'.")
    if method == "soft":
        return torch.stack(probabilities, dim=0).mean(dim=0).argmax(dim=1)
    votes = torch.stack([item.argmax(dim=1) for item in probabilities], dim=0)
    counts = torch.stack([(votes == class_index).sum(dim=0) for class_index in range(config.NUM_CLASSES)], dim=0)
    chosen = votes[0].clone()
    best = counts.gather(0, chosen.unsqueeze(0)).squeeze(0)
    for model_votes in votes[1:]:
        vote_count = counts.gather(0, model_votes.unsqueeze(0)).squeeze(0)
        better = vote_count > best
        chosen = torch.where(better, model_votes, chosen)
        best = torch.maximum(best, vote_count)
    return chosen


def _labels_as_logits(labels: torch.Tensor) -> torch.Tensor:
    """argmax по каналу возвращает labels. Нужен только для общей матрицы ошибок."""
    return F.one_hot(labels.long(), num_classes=config.NUM_CLASSES).permute(0, 3, 1, 2).float()


def _print_classes(per_class: list) -> None:
    parts = []
    for index, score in enumerate(per_class):
        class_id = config.INDEX_TO_ID[index]
        name = config.CLASS_NAMES[class_id]
        text = "—" if score is None else f"{score:.3f}"
        parts.append(f"{class_id}:{name}={text}")
    print("  " + " ".join(parts))


def _original_index_mask(record: dict) -> torch.Tensor:
    mask = np.array(Image.open(record["mask"]))
    return torch.from_numpy(remap_mask(mask)).unsqueeze(0)


def _forward_records(model, records: list[dict], setup: dict, device: torch.device):
    loader = make_loader(records, setup, shuffle=False)
    logits_parts = []
    masks = []
    with torch.no_grad():
        for batch in loader:
            logits_parts.append(model(batch["image"].to(device)).cpu())
            if "mask" in batch:
                masks.append(batch["mask"])
    mask = torch.cat(masks, dim=0) if masks else None
    return torch.cat(logits_parts, dim=0), mask


def score_ensembles(
    ensembles: dict,
    extra_models: list[str] | None = None,
    extra_method: str = "soft",
) -> list[dict]:
    """Считает ансамбли на val, не на тесте.

    ensembles: имя -> {"models": [...], "method": "soft" или "vote"}.
    extra_models: отдельный состав. Пустой список пропускается.
    Если у всех моделей одни image_size и resize, mIoU считается на этом кадре.
    Иначе вероятности возвращаются к исходному размеру картины.
    """
    specs = []
    for name, spec in ensembles.items():
        models = [str(model) for model in spec["models"]]
        if not models:
            raise ValueError(f"У ансамбля {name} пустой список моделей.")
        specs.append((str(name), spec.get("method", "soft"), models))
    if extra_models:
        specs.append(("extra", extra_method, [str(model) for model in extra_models]))
    if not specs:
        print("ансамблей нет")
        return []

    _, val_records = make_splits()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    needed = []
    for _, _, models in specs:
        for model in models:
            if model not in needed:
                needed.append(model)
    loaded = {name: _load_model(name, device) for name in needed}
    rows = []
    print(f"val images {len(val_records)} device {device}", flush=True)
    for name, method, models in specs:
        same = len({_geometry_key(model) for model in models}) == 1
        confusion = torch.zeros((config.NUM_CLASSES, config.NUM_CLASSES), dtype=torch.float64)
        if same:
            setup = config.RUNS[models[0]]
            for start in range(0, len(val_records), 16):
                part = val_records[start : start + 16]
                probabilities = []
                mask = None
                for model_name in models:
                    logits, mask = _forward_records(loaded[model_name], part, setup, device)
                    probabilities.append(torch.softmax(logits, dim=1))
                labels = _combine(probabilities, method)
                update_confusion(confusion, _labels_as_logits(labels), mask)
            where = "resized"
        else:
            for record in val_records:
                probabilities = []
                for model_name in models:
                    setup = config.RUNS[model_name]
                    batch = next(iter(make_loader([record], setup, shuffle=False)))
                    with torch.no_grad():
                        logits = loaded[model_name](batch["image"].to(device))
                    restored = restore_logits(logits, batch, 0)
                    probabilities.append(torch.softmax(restored, dim=1).cpu())
                labels = _combine(probabilities, method)
                update_confusion(confusion, _labels_as_logits(labels), _original_index_mask(record))
            where = "original"
        miou, dice, per_class = scores_from_confusion(confusion)
        rows.append(
            {
                "name": name,
                "method": method,
                "models": len(models),
                "where": where,
                "miou": miou,
                "dice": dice,
                "per_class_iou": per_class,
            }
        )
        print(f"{name} {method} models={len(models)} {where} miou={miou:.4f} dice={dice:.4f}", flush=True)
        _print_classes(per_class)
    return rows


def submission_id(path: str, class_id: int) -> str:
    """Id строки: путь без .jpg, затем подчеркивание и номер класса VOC."""
    relative = path[:-4] if path.lower().endswith(".jpg") else path
    return f"{relative}_{class_id}"


def _rows_for_map(path: str, label_map: np.ndarray) -> list[tuple[int, str, str]]:
    """8616 строк: 718 картин на 12 оцениваемых классов, без фона.

    Id уникален: путь относительно test/ без расширения и суффикс _class.
    Класса 11 в сети нет, для него всегда пустая маска. Пустая маска — «-».
    """
    rows = []
    for class_id in config.SCORED_CLASS_IDS:
        index = config.ID_TO_INDEX.get(class_id)
        if index is None:
            encoded = EMPTY_RLE
        else:
            encoded = mask_to_rle(label_map == index)
        rows.append((class_id, submission_id(path, class_id), encoded))
    return rows


def _label_map_from_logits(logit_batch: list[torch.Tensor], batch: dict, index: int, method: str) -> np.ndarray:
    """Логиты нескольких моделей одного кадра. Сначала возврат к исходному размеру, потом голосование."""
    restored = [restore_logits(logits, batch, index) for logits in logit_batch]
    if len(restored) == 1 or method == "soft":
        if len(restored) == 1:
            return restored[0].argmax(dim=1)[0].cpu().numpy()
        probabilities = [torch.softmax(item, dim=1) for item in restored]
        return torch.stack(probabilities, dim=0).mean(dim=0).argmax(dim=1)[0].cpu().numpy()
    probabilities = [torch.softmax(item, dim=1) for item in restored]
    return _combine(probabilities, "vote")[0].cpu().numpy()


def _prepare_models(model_name, ensemble: str):
    names = _as_model_list(model_name)
    if names is None:
        names = [best_model_name()]
    method = "soft" if len(names) == 1 else ensemble
    if method not in {"soft", "vote"}:
        raise ValueError("ensemble должен быть 'soft' или 'vote'.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {name: _load_model(name, device) for name in names}
    return names, method, device, models


def _iter_test_maps(names, method, device, models, records):
    """Предсказания теста в исходном размере. Путь, направление, карта индексов 0..11."""
    same = len({_geometry_key(name) for name in names}) == 1
    if same:
        loader = make_loader(records, config.RUNS[names[0]], shuffle=False)
        seen = 0
        with torch.no_grad():
            for batch in loader:
                image = batch["image"].to(device)
                logits = [models[name](image).cpu() for name in names]
                for index, image_path in enumerate(batch["path"]):
                    label_map = _label_map_from_logits(logits, batch, index, method)
                    yield image_path, batch["movement"][index], label_map
                seen += len(batch["path"])
                print(f"test {seen}/{len(records)}", flush=True)
        return
    for index, record in enumerate(records, start=1):
        restored = []
        for name in names:
            setup = config.RUNS[name]
            batch = next(iter(make_loader([record], setup, shuffle=False)))
            with torch.no_grad():
                logits = models[name](batch["image"].to(device)).cpu()
            restored.append(restore_logits(logits, batch, 0))
        if method == "vote":
            probabilities = [torch.softmax(item, dim=1) for item in restored]
            label_map = _combine(probabilities, "vote")[0].cpu().numpy()
        else:
            mean = torch.stack([torch.softmax(item, dim=1) for item in restored], dim=0).mean(dim=0)
            label_map = mean.argmax(dim=1)[0].cpu().numpy()
        yield record["path"], record["movement"], label_map
        if index % 50 == 0 or index == len(records):
            print(f"test {index}/{len(records)}", flush=True)


def _pair_dice(pred: np.ndarray, true: np.ndarray) -> float:
    """Dice одной пары картина-класс. Обе пустые маски дают 1, как на Kaggle."""
    pred_sum = int(pred.sum())
    true_sum = int(true.sum())
    if pred_sum == 0 and true_sum == 0:
        return 1.0
    if pred_sum == 0 or true_sum == 0:
        return 0.0
    inter = int(np.logical_and(pred, true).sum())
    return (2.0 * inter) / (pred_sum + true_sum)


def kaggle_pair_scores(label_map: np.ndarray, raw_mask: np.ndarray) -> list[tuple[int, float]]:
    """12 бинарных Dice. Фон не входит. Класса 11 в сети нет, его предсказание пустое."""
    scores = []
    for class_id in config.SCORED_CLASS_IDS:
        true = raw_mask == class_id
        index = config.ID_TO_INDEX.get(class_id)
        pred = np.zeros(true.shape, dtype=bool) if index is None else label_map == index
        scores.append((class_id, _pair_dice(pred, true)))
    return scores


def _kaggle_summary(pair_sums: dict[int, float], images: int) -> dict:
    per_class = {class_id: pair_sums[class_id] / images for class_id in config.SCORED_CLASS_IDS}
    mean = float(np.mean(list(per_class.values())))
    return {"kaggle_dice": mean, "kaggle_per_class": per_class}


def _print_kaggle(summary: dict) -> None:
    print(f"kaggle_dice={summary['kaggle_dice']:.5f}")
    parts = []
    for class_id, score in summary["kaggle_per_class"].items():
        parts.append(f"{class_id}:{config.CLASS_NAMES[class_id]}={score:.3f}")
    print("  " + " ".join(parts))


def score_test(
    model_name: str | list[str] | tuple[str, ...] | None = None,
    ensemble: str = "soft",
) -> dict:
    """mIoU, Dice и лидербордный Dice по официальным маскам DRAM.

    mIoU и Dice усредняют классы, у которых в тесте есть хоть один пиксель.
    Пропущенный класс дает 0. kaggle_dice — среднее по 718 картинам и 12 классам
    3,4,5,8,9,10,11,12,13,15,16,17. Пара без пикселей и в ответе, и в маске равна 1.
    Фон в kaggle_dice не входит. Номер 11 в сети нет. Маска 255 в mIoU пропускается.
    """
    if not config.OFFICIAL_LABEL_DIR.is_dir():
        raise FileNotFoundError(f"Нет официальных масок в {config.OFFICIAL_LABEL_DIR}")
    names, method, device, models = _prepare_models(model_name, ensemble)
    records = list_test_records()
    confusion = torch.zeros((config.NUM_CLASSES, config.NUM_CLASSES), dtype=torch.float64)
    by_movement = {}
    missing = []
    ignored_pixels = 0
    pair_sums = {class_id: 0.0 for class_id in config.SCORED_CLASS_IDS}
    for image_path, movement, label_map in _iter_test_maps(names, method, device, models, records):
        mask_path = config.OFFICIAL_LABEL_DIR / Path(image_path).with_suffix(".png")
        if not mask_path.is_file():
            missing.append(image_path)
            continue
        raw = np.array(Image.open(mask_path))
        target = torch.from_numpy(remap_mask(raw)).unsqueeze(0)
        if tuple(target.shape[-2:]) != tuple(label_map.shape[-2:]):
            raise ValueError(f"размер маски и кадра разошелся: {image_path}")
        ignored_pixels += int((target == config.IGNORE_INDEX).sum())
        for class_id, score in kaggle_pair_scores(label_map, raw):
            pair_sums[class_id] += score
        prediction = torch.from_numpy(np.ascontiguousarray(label_map, dtype=np.int64)).unsqueeze(0)
        logits = _labels_as_logits(prediction)
        update_confusion(confusion, logits, target)
        bucket = by_movement.setdefault(
            movement, torch.zeros((config.NUM_CLASSES, config.NUM_CLASSES), dtype=torch.float64)
        )
        update_confusion(bucket, logits, target)
    if missing:
        raise FileNotFoundError(f"нет официальной маски у {len(missing)} картин, первая {missing[0]}")
    miou, dice, per_class = scores_from_confusion(confusion)
    kaggle = _kaggle_summary(pair_sums, len(records))
    source = names[0] if len(names) == 1 else f"ensemble {method} " + ",".join(names)
    print(f"official test {len(records)} images from {source}")
    print(f"miou={miou:.4f} dice={dice:.4f} ignored_pixels={ignored_pixels}")
    _print_classes(per_class)
    _print_kaggle(kaggle)
    movements = {}
    for movement in sorted(by_movement):
        move_miou, move_dice, _ = scores_from_confusion(by_movement[movement])
        movements[movement] = {"miou": move_miou, "dice": move_dice}
        print(f"  {movement}: miou={move_miou:.4f} dice={move_dice:.4f}")
    return {
        "models": names,
        "method": method,
        "images": len(records),
        "miou": miou,
        "dice": dice,
        "per_class_iou": per_class,
        "movements": movements,
        "ignored_pixels": ignored_pixels,
        "kaggle_dice": kaggle["kaggle_dice"],
        "kaggle_per_class": kaggle["kaggle_per_class"],
    }


def rle_decode(rle: str, shape: tuple[int, int]) -> np.ndarray:
    """Обратное к mask_to_rle. «-» и пустая строка — пустая маска."""
    if not rle or rle == EMPTY_RLE:
        return np.zeros(shape, dtype=np.uint8)
    parts = np.asarray(rle.split(), dtype=np.int64)
    starts, lengths = parts[0::2] - 1, parts[1::2]
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for start, length in zip(starts, lengths):
        flat[start : start + length] = 1
    return flat.reshape(shape, order="F")


def score_submission(path: Path | str) -> dict:
    """Считает kaggle_dice по уже записанному csv, без прогона сети."""
    path = Path(path)
    encoded = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            encoded[record["Id"]] = record["EncodedPixel"]
    records = list_test_records()
    pair_sums = {class_id: 0.0 for class_id in config.SCORED_CLASS_IDS}
    for record in records:
        raw = np.array(Image.open(config.OFFICIAL_LABEL_DIR / Path(record["path"]).with_suffix(".png")))
        for class_id in config.SCORED_CLASS_IDS:
            true = raw == class_id
            rle = encoded.get(submission_id(record["path"], class_id), "")
            pred = rle_decode(rle, true.shape).astype(bool)
            pair_sums[class_id] += _pair_dice(pred, true)
    summary = _kaggle_summary(pair_sums, len(records))
    print(f"submission {path} images={len(records)}")
    _print_kaggle(summary)
    return summary


def write_submission(
    model_name: str | list[str] | tuple[str, ...] | None = None,
    ensemble: str = "soft",
    filename: str | None = None,
) -> Path:
    """Пишет csv сабмита. model_name=None берет лучший сохраненный val mIoU.

    Строка — одна модель. Список — ансамбль: soft усредняет вероятности,
    vote берет большинство меток и при ничьей оставляет метку первой модели.
    Маска возвращается к исходному размеру картины.
    Файл из двух колонок Id,EncodedPixel. Id — путь без .jpg и суффикс _класс.
    12 оцениваемых классов, фон не пишется. Пустая маска — «-», не пустая ячейка.
    filename задает имя файла в папке сабмитов.
    """
    requested = filename
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    names, method, device, models = _prepare_models(model_name, ensemble)
    if len(names) == 1:
        out_name = f"{names[0]}.csv"
        source = names[0]
    else:
        out_name = "ensemble_" + method + "__" + "__".join(names) + ".csv"
        source = f"ensemble {method} " + ",".join(names)
    if requested is not None:
        out_name = requested if str(requested).endswith(".csv") else f"{requested}.csv"
    path = config.SUBMISSION_DIR / out_name

    records = list_test_records()
    class_rows = Counter()
    written = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "EncodedPixel"])
        seen_ids = set()
        for image_path, _, label_map in _iter_test_maps(names, method, device, models, records):
            for class_id, row_id, encoded in _rows_for_map(image_path, label_map):
                if encoded == "":
                    raise ValueError("пустой RLE нельзя писать: Kaggle читает его как null")
                if row_id in seen_ids:
                    raise ValueError(f"повтор Id {row_id}")
                seen_ids.add(row_id)
                writer.writerow([row_id, encoded])
                if encoded != EMPTY_RLE:
                    class_rows[class_id] += 1
                written += 1
    print(f"submission {path} rows={written} images={len(records)} from {source}")
    for class_id in config.SCORED_CLASS_IDS:
        print(f"  {class_id} {config.CLASS_NAMES[class_id]}: {class_rows[class_id]}")
    return path


_GATE_SCORES = ("mean_on_mask", "max_prob", "area", "expected_area")


def _dice_counts(pred_sum: int, true_sum: int, inter: int) -> float:
    if pred_sum == 0 and true_sum == 0:
        return 1.0
    if pred_sum == 0 or true_sum == 0:
        return 0.0
    return (2.0 * inter) / (pred_sum + true_sum)


def _open_eval_mask(record: dict, official: bool) -> np.ndarray:
    if official:
        path = config.OFFICIAL_LABEL_DIR / Path(record["path"]).with_suffix(".png")
    else:
        path = record["mask"]
    return np.array(Image.open(path))


def _person_view(restored: torch.Tensor) -> tuple[np.ndarray, dict]:
    """Маска person по argmax и несколько чисел уверенности по этому кадру."""
    person_index = config.ID_TO_INDEX[15]
    probs = torch.softmax(restored, dim=1)[0, person_index]
    pred_t = restored.argmax(dim=1)[0] == person_index
    pred = pred_t.numpy()
    pred_sum = int(pred_t.sum())
    stats = {
        "pred_sum": pred_sum,
        "mean_on_mask": float(probs[pred_t].mean()) if pred_sum else 0.0,
        "max_prob": float(probs.max()),
        "area": pred_sum / pred.size,
        "expected_area": float(probs.mean()),
    }
    return pred, stats


def _iter_restored(model_name: str, records: list[dict]):
    """Логиты одного прогона в исходном размере картины."""
    torch.set_num_threads(6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(model_name, device)
    setup = config.RUNS[model_name]
    loader = make_loader(records, setup, shuffle=False)
    seen = 0
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["image"].to(device)).cpu()
            for index, image_path in enumerate(batch["path"]):
                yield image_path, restore_logits(logits, batch, index)
            seen += len(batch["path"])
            if seen % 100 == 0 or seen == len(records):
                print(f"infer {seen}/{len(records)}", flush=True)


def _gate_rows(model_name: str, records: list[dict], official: bool) -> tuple[list[dict], float]:
    by_path = {record["path"]: record for record in records}
    rows = []
    other_sum = 0.0
    for image_path, restored in _iter_restored(model_name, records):
        raw = _open_eval_mask(by_path[image_path], official)
        pred, stats = _person_view(restored)
        true = raw == 15
        true_sum = int(true.sum())
        inter = int(np.logical_and(pred, true).sum()) if stats["pred_sum"] and true_sum else 0
        for class_id in config.SCORED_CLASS_IDS:
            if class_id == 15:
                continue
            other_sum += 0.0 if np.any(raw == class_id) else 1.0
        rows.append({"path": image_path, "true_sum": true_sum, "inter": inter, **stats})
    return rows, other_sum


def _kaggle_from_person(person_sum: float, other_sum: float, images: int) -> float:
    return (other_sum + person_sum) / (12 * images)


def _sweep_gate(rows: list[dict], other_sum: float) -> tuple[dict, list[dict]]:
    images = len(rows)
    best = None
    per_score = []
    for name in _GATE_SCORES:
        values = np.array([row[name] for row in rows], dtype=np.float64)
        active = np.array([row["pred_sum"] > 0 for row in rows])
        if active.any():
            cuts = np.quantile(values[active], np.linspace(0.0, 1.0, 41))
            candidates = sorted({round(float(value), 6) for value in cuts})
            candidates.append(float(values[active].max()) + 1.0)
        else:
            candidates = [0.0]
        local_best = None
        for threshold in candidates:
            person_sum = 0.0
            kept = 0
            for row, score in zip(rows, values):
                keep = row["pred_sum"] > 0 and float(score) >= threshold
                if keep:
                    kept += 1
                    person_sum += _dice_counts(row["pred_sum"], row["true_sum"], row["inter"])
                else:
                    person_sum += 1.0 if row["true_sum"] == 0 else 0.0
            person = person_sum / images
            kaggle = _kaggle_from_person(person_sum, other_sum, images)
            item = {
                "score": name,
                "threshold": float(threshold),
                "person_dice": person,
                "kaggle_dice": kaggle,
                "kept": kept,
            }
            if local_best is None or item["kaggle_dice"] > local_best["kaggle_dice"] + 1e-12:
                local_best = item
            elif abs(item["kaggle_dice"] - local_best["kaggle_dice"]) <= 1e-12 and item["kept"] < local_best["kept"]:
                local_best = item
        per_score.append(local_best)
        if best is None or local_best["kaggle_dice"] > best["kaggle_dice"] + 1e-12:
            best = local_best
        elif abs(local_best["kaggle_dice"] - best["kaggle_dice"]) <= 1e-12 and local_best["kept"] < best["kept"]:
            best = local_best
    return best, per_score


def fit_person_gate(model_name: str = "residual_unet_224") -> dict:
    """Подбирает порог маски person на val. Остальные классы остаются пустыми.

    Порог выбирается по kaggle_dice валидации в исходном размере. На тесте
    функция ничего не считает.
    """
    _, val_records = make_splits()
    rows, other_sum = _gate_rows(model_name, val_records, official=False)
    best, per_score = _sweep_gate(rows, other_sum)
    print(f"val images={len(rows)} model={model_name}")
    for item in per_score:
        print(
            f"  {item['score']}: threshold={item['threshold']:.6g} "
            f"kept={item['kept']} person={item['person_dice']:.5f} kaggle={item['kaggle_dice']:.5f}"
        )
    print(
        f"chosen {best['score']} threshold={best['threshold']:.6g} "
        f"kept={best['kept']} val_kaggle={best['kaggle_dice']:.5f}"
    )
    best["model_name"] = model_name
    best["images"] = len(rows)
    return best


def write_person_gate(
    model_name: str,
    score_name: str,
    threshold: float,
    filename: str = "residual_unet_224_gate.csv",
) -> dict:
    """Пишет сабмит: person остается, только если уверенность не ниже порога.

    Остальные оцениваемые классы пишутся как «-». Файл submission.csv не трогает.
    После записи считает kaggle_dice по официальным маскам.
    """
    if score_name not in _GATE_SCORES:
        raise KeyError(f"Неизвестная уверенность {score_name}")
    out_name = filename if str(filename).endswith(".csv") else f"{filename}.csv"
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SUBMISSION_DIR / out_name
    records = list_test_records()
    by_path = {record["path"]: record for record in records}
    pair_sums = {class_id: 0.0 for class_id in config.SCORED_CLASS_IDS}
    kept = 0
    written = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "EncodedPixel"])
        seen_ids = set()
        for image_path, restored in _iter_restored(model_name, records):
            raw = _open_eval_mask(by_path[image_path], official=True)
            pred, stats = _person_view(restored)
            keep = stats["pred_sum"] > 0 and stats[score_name] >= threshold
            if keep:
                kept += 1
            for class_id in config.SCORED_CLASS_IDS:
                row_id = submission_id(image_path, class_id)
                if class_id == 15 and keep:
                    encoded = mask_to_rle(pred)
                else:
                    encoded = EMPTY_RLE
                if row_id in seen_ids:
                    raise ValueError(f"повтор Id {row_id}")
                seen_ids.add(row_id)
                writer.writerow([row_id, encoded])
                written += 1
                truth = raw == class_id
                prediction = pred if class_id == 15 and keep else np.zeros(truth.shape, dtype=bool)
                pair_sums[class_id] += _pair_dice(prediction, truth)
    summary = _kaggle_summary(pair_sums, len(records))
    print(f"gate {path} rows={written} kept_person={kept} score={score_name} threshold={threshold:.6g}")
    _print_kaggle(summary)
    summary["kept_person"] = kept
    summary["path"] = str(path)
    summary["score"] = score_name
    summary["threshold"] = threshold
    return summary
