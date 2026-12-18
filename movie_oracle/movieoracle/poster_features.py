"""Замороженные признаки: постер и текст. Энкодер не учится.

Кэш лежит в checkpoints/features и в обучение не коммитится.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from movieoracle import config
from movieoracle.data import poster_path, read_split

# Ширина, высота. У DINOv2 обе стороны кратны 14, у CLIP кадр портретный.
_SIZES = {
    "poster_dinov2": (112, 154),
    "poster_clip": (160, 224),
    "poster_siglip2": (176, 256),
    "poster_clip_large": (154, 224),
}
_REPOS = {
    "poster_dinov2": "facebook/dinov2-small",
    "poster_clip": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
    "poster_siglip2": "timm/vit_so400m_patch16_siglip_gap_256.v2_webli",
    "poster_clip_large": "openai/clip-vit-large-patch14",
    "text_e5_large": "intfloat/multilingual-e5-large",
    "text_bge_m3": "BAAI/bge-m3",
}
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def feature_path(kind: str) -> Path:
    return config.CHECKPOINT_DIR / "features" / f"{kind}.npz"


def load_matrix(kind: str) -> tuple[np.ndarray, np.ndarray]:
    path = feature_path(kind)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        return np.asarray(data["features"], dtype=np.float32), np.asarray(data["ids"])


def train_feature_stats(
    kind: str, train_frame: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, int]:
    """Среднее и std только по train-строкам. Возвращает ещё ширину признака."""
    features, feature_ids = load_matrix(kind)
    lookup = {str(movie_id): index for index, movie_id in enumerate(feature_ids)}
    rows = [lookup[str(movie_id)] for movie_id in train_frame["Id"]]
    chosen = features[rows]
    mean = chosen.mean(axis=0).astype(np.float32)
    std = np.maximum(chosen.std(axis=0), 1e-6).astype(np.float32)
    return mean, std, int(features.shape[1])


def ensure_features(kind: str) -> Path:
    path = feature_path(kind)
    if path.exists():
        features, ids = load_matrix(kind)
        if len(features) == len(ids) and features.ndim == 2:
            print(f"{kind}: признаки уже есть, {path}", flush=True)
            return path
    path.parent.mkdir(parents=True, exist_ok=True)
    extractors = {
        "poster_dinov2": _extract_dinov2,
        "poster_clip": _extract_clip,
        "poster_siglip2": _extract_siglip2,
        "poster_clip_large": _extract_clip_large,
        "text_e5_large": _extract_e5_large,
        "text_bge_m3": _extract_bge_m3,
    }
    if kind not in extractors:
        raise KeyError(kind)
    extractors[kind](path)
    return path


def _movies() -> pd.DataFrame:
    train = read_split("train")[["Id"]]
    test = read_split("test")[["Id"]]
    return pd.concat([train, test], ignore_index=True)


def _read_poster(movie_id: str, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    with Image.open(poster_path(movie_id)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = ImageOps.fit(image, (width, height), method=Image.Resampling.BICUBIC)
        return np.asarray(image)


def _normalize(batch: np.ndarray, mean: tuple[float, float, float], std: tuple[float, float, float]) -> torch.Tensor:
    tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div_(255)
    mean_t = torch.tensor(mean, dtype=torch.float32)[None, :, None, None]
    std_t = torch.tensor(std, dtype=torch.float32)[None, :, None, None]
    return (tensor - mean_t) / std_t


def _save(path: Path, ids: list[str], rows: list[np.ndarray]) -> None:
    features = np.concatenate(rows).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError(f"В признаках {path.name} есть nan или inf")
    np.savez_compressed(path, ids=np.asarray(ids), features=features)
    print(f"saved {path} shape={tuple(features.shape)}", flush=True)


def _repo_dir(repo: str) -> Path:
    return config.CHECKPOINT_DIR / "encoders" / repo.split("/")[-1]


def _api_filenames(repo: str) -> list[str]:
    request = urllib.request.Request(
        f"https://huggingface.co/api/models/{repo}",
        headers={"User-Agent": "movie-oracle"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return [item["rfilename"] for item in payload.get("siblings", [])]


def _download(repo: str, filename: str) -> Path:
    dest_dir = _repo_dir(repo)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "movie-oracle", "Range": "bytes=0-0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        span = response.headers.get("Content-Range", "")
        total = int(span.split("/")[-1]) if "/" in span else int(response.headers.get("Content-Length") or 0)
    if total <= 0:
        raise RuntimeError(f"Не виден размер {repo}/{filename}")
    marker = dest.with_name(dest.name + ".complete")
    if dest.exists() and marker.exists() and dest.stat().st_size == total:
        return dest
    if dest.exists():
        dest.unlink()
    print(f"download {repo}/{filename} bytes={total}", flush=True)
    with dest.open("wb") as handle:
        handle.truncate(total)
    chunk = 8 * 1024 * 1024
    spans = [(start, min(start + chunk, total) - 1) for start in range(0, total, chunk)]

    def fetch(span: tuple[int, int]) -> None:
        start, end = span
        last_error: Exception | None = None
        for attempt in range(8):
            try:
                part = urllib.request.Request(
                    url,
                    headers={"User-Agent": "movie-oracle", "Range": f"bytes={start}-{end}"},
                )
                with urllib.request.urlopen(part, timeout=180) as response:
                    payload = response.read()
                if len(payload) != end - start + 1:
                    raise RuntimeError(f"{filename} {start} got {len(payload)}")
                with dest.open("r+b") as handle:
                    handle.seek(start)
                    handle.write(payload)
                return
            except Exception as exc:
                last_error = exc
                print(f"retry {filename} {start} {attempt + 1} {exc}", flush=True)
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"{filename} {start}: {last_error}")

    done_count = 0
    done_lock = threading.Lock()

    def fetch_and_report(span: tuple[int, int]) -> None:
        nonlocal done_count
        fetch(span)
        with done_lock:
            done_count += 1
            current = done_count
        if current == 1 or current % 16 == 0 or current == len(spans):
            print(f"download {filename} {current}/{len(spans)}", flush=True)

    workers = 4
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch_and_report, spans))
    if dest.stat().st_size != total:
        raise RuntimeError(f"{filename} size {dest.stat().st_size} != {total}")
    marker.write_text(str(total), encoding="utf-8")
    print(f"saved {dest}", flush=True)
    return dest


def _local_repo(repo: str) -> Path:
    names = _api_filenames(repo)
    weight = "model.safetensors" if "model.safetensors" in names else "pytorch_model.bin"
    if weight not in names or "config.json" not in names:
        raise FileNotFoundError(f"{repo}: нет config.json или весов среди {names[:12]}")
    _download(repo, "config.json")
    _download(repo, weight)
    return _repo_dir(repo)


def _extract_dinov2(path: Path) -> None:
    from transformers import Dinov2Model
    import transformers

    transformers.logging.set_verbosity_error()
    torch.set_num_threads(config.TORCH_THREADS)
    local = _local_repo(_REPOS["poster_dinov2"])
    model = Dinov2Model.from_pretrained(local).eval()
    frame = _movies()
    ids = frame["Id"].astype(str).tolist()
    size = _SIZES["poster_dinov2"]
    rows: list[np.ndarray] = []
    batch_size = 32
    print(f"poster_dinov2: {len(ids)} кадров, размер {size[0]}x{size[1]}", flush=True)
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(ids), batch_size):
            chunk = ids[start : start + batch_size]
            images = np.stack(list(pool.map(lambda movie_id: _read_poster(movie_id, size), chunk)))
            hidden = model(_normalize(images, _IMAGENET_MEAN, _IMAGENET_STD)).last_hidden_state
            cls = hidden[:, 0]
            patches = hidden[:, 1:].mean(dim=1)
            rows.append(torch.cat([cls, patches], dim=1).numpy())
            done = min(start + batch_size, len(ids))
            if done == batch_size or done == len(ids) or done % (10 * batch_size) == 0:
                print(f"poster_dinov2 {done}/{len(ids)}", flush=True)
    _save(path, ids, rows)


def _extract_clip(path: Path) -> None:
    from transformers import CLIPConfig, CLIPVisionModelWithProjection
    import transformers

    transformers.logging.set_verbosity_error()
    torch.set_num_threads(config.TORCH_THREADS)
    local = _local_repo(_REPOS["poster_clip"])
    vision_config = CLIPConfig.from_pretrained(local).vision_config
    model = CLIPVisionModelWithProjection.from_pretrained(local, config=vision_config).eval()
    frame = _movies()
    ids = frame["Id"].astype(str).tolist()
    size = _SIZES["poster_clip"]
    rows: list[np.ndarray] = []
    batch_size = 16
    print(f"poster_clip: {len(ids)} кадров, размер {size[0]}x{size[1]}", flush=True)
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(ids), batch_size):
            chunk = ids[start : start + batch_size]
            images = np.stack(list(pool.map(lambda movie_id: _read_poster(movie_id, size), chunk)))
            output = model(_normalize(images, _CLIP_MEAN, _CLIP_STD), interpolate_pos_encoding=True)
            tokens = model.vision_model.post_layernorm(output.last_hidden_state[:, 1:]).mean(dim=1)
            patches = model.visual_projection(tokens)
            rows.append(torch.cat([output.image_embeds, patches], dim=1).numpy())
            done = min(start + batch_size, len(ids))
            if done == batch_size or done == len(ids) or done % (20 * batch_size) == 0:
                print(f"poster_clip {done}/{len(ids)}", flush=True)
    _save(path, ids, rows)


def _extract_siglip2(path: Path) -> None:
    import timm
    from safetensors.torch import load_model

    torch.set_num_threads(config.TORCH_THREADS)
    local = _local_repo(_REPOS["poster_siglip2"])
    model = timm.create_model(
        "vit_so400m_patch16_siglip_gap_256",
        pretrained=False,
        num_classes=0,
        dynamic_img_size=True,
    ).eval()
    load_model(model, str(local / "model.safetensors"))
    frame = _movies()
    ids = frame["Id"].astype(str).tolist()
    width, height = _SIZES["poster_siglip2"]
    rows: list[np.ndarray] = []
    batch_size = 2
    print(f"poster_siglip2: {len(ids)} кадров, размер {width}x{height}", flush=True)
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(ids), batch_size):
            chunk = ids[start : start + batch_size]
            images = np.stack(list(pool.map(lambda movie_id: _read_poster(movie_id, (width, height)), chunk)))
            pixels = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
            hidden = model.forward_features(pixels)
            pooled = model.forward_head(hidden, pre_logits=True)
            grid = hidden.reshape(len(chunk), height // 16, width // 16, -1)
            center = grid[:, 2:-2, 2:-2].mean(dim=(1, 2))
            rows.append(torch.cat([pooled, center], dim=1).numpy())
            done = min(start + batch_size, len(ids))
            if done == batch_size or done == len(ids) or done % 200 == 0:
                print(f"poster_siglip2 {done}/{len(ids)}", flush=True)
    _save(path, ids, rows)


def _extract_clip_large(path: Path) -> None:
    from transformers import CLIPConfig, CLIPVisionModelWithProjection
    import transformers

    transformers.logging.set_verbosity_error()
    torch.set_num_threads(config.TORCH_THREADS)
    local = _local_repo(_REPOS["poster_clip_large"])
    vision_config = CLIPConfig.from_pretrained(local).vision_config
    model = CLIPVisionModelWithProjection.from_pretrained(local, config=vision_config).eval()
    frame = _movies()
    ids = frame["Id"].astype(str).tolist()
    size = _SIZES["poster_clip_large"]
    rows: list[np.ndarray] = []
    batch_size = 2
    print(f"poster_clip_large: {len(ids)} кадров, размер {size[0]}x{size[1]}", flush=True)
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(ids), batch_size):
            chunk = ids[start : start + batch_size]
            images = np.stack(list(pool.map(lambda movie_id: _read_poster(movie_id, size), chunk)))
            output = model(_normalize(images, _CLIP_MEAN, _CLIP_STD), interpolate_pos_encoding=True)
            tokens = model.vision_model.post_layernorm(output.last_hidden_state[:, 1:]).mean(dim=1)
            patches = model.visual_projection(tokens)
            rows.append(torch.cat([output.image_embeds, patches], dim=1).numpy())
            done = min(start + batch_size, len(ids))
            if done == batch_size or done == len(ids) or done % 200 == 0:
                print(f"poster_clip_large {done}/{len(ids)}", flush=True)
    _save(path, ids, rows)


def _text_table() -> pd.DataFrame:
    train = read_split("train")[["Id", "Description"]]
    test = read_split("test")[["Id", "Description"]]
    return pd.concat([train, test], ignore_index=True)


def _tokenizer_dir(repo: str) -> Path:
    names = _api_filenames(repo)
    local = _local_repo(repo)
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
    ):
        if filename in names:
            _download(repo, filename)
    return local


def _extract_text(path: Path, kind: str, prefix: str, pooling: str, batch_size: int, max_length: int) -> None:
    from transformers import AutoModel, AutoTokenizer
    import transformers

    transformers.logging.set_verbosity_error()
    torch.set_num_threads(config.TORCH_THREADS)
    local = _tokenizer_dir(_REPOS[kind])
    tokenizer = AutoTokenizer.from_pretrained(local)
    model = AutoModel.from_pretrained(local).eval()
    frame = _text_table()
    ids = frame["Id"].astype(str).tolist()
    texts = [prefix + text for text in frame["Description"].astype(str).tolist()]
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    rows: list[np.ndarray] = []
    print(f"{kind}: {len(ids)} описаний, max_length={max_length}, pooling={pooling}", flush=True)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            chosen = [order[index] for index in range(start, min(start + batch_size, len(order)))]
            encoded = tokenizer(
                [texts[index] for index in chosen],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            output = model(**encoded, output_hidden_states=pooling == "mean2")
            if pooling == "cls":
                vector = output.last_hidden_state[:, 0]
            else:
                mask = encoded["attention_mask"].unsqueeze(-1).to(output.last_hidden_state.dtype)
                count = mask.sum(dim=1).clamp(min=1)
                parts = []
                for layer in (-1, -3):
                    hidden = output.hidden_states[layer]
                    parts.append((hidden * mask).sum(dim=1) / count)
                vector = torch.cat(parts, dim=1)
            rows.append(vector.numpy())
            done = min(start + batch_size, len(ids))
            if done == batch_size or done == len(ids) or done % 200 == 0:
                print(f"{kind} {done}/{len(ids)}", flush=True)
    packed = np.concatenate(rows).astype(np.float32)
    features = np.empty_like(packed)
    cursor = 0
    for start in range(0, len(order), batch_size):
        chosen = order[start : start + batch_size]
        features[chosen] = packed[cursor : cursor + len(chosen)]
        cursor += len(chosen)
    if not np.isfinite(features).all():
        raise ValueError(f"В признаках {path.name} есть nan или inf")
    np.savez_compressed(path, ids=np.asarray(ids), features=features)
    print(f"saved {path} shape={tuple(features.shape)}", flush=True)


def _extract_e5_large(path: Path) -> None:
    _extract_text(path, "text_e5_large", prefix="query: ", pooling="mean2", batch_size=4, max_length=208)


def _extract_bge_m3(path: Path) -> None:
    _extract_text(path, "text_bge_m3", prefix="", pooling="cls", batch_size=4, max_length=208)
