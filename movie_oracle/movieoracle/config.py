"""Пути и короткие настройки первых прогонов."""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PACKAGE_ROOT / "data"
POSTER_DIR = DATA_DIR / "posters" / "posters"
CHECKPOINT_DIR = PACKAGE_ROOT / "checkpoints"
SUBMISSION_DIR = PACKAGE_ROOT / "submissions"

SEED = 42
VAL_FRACTION = 0.2
NUM_WORKERS = 0
TORCH_THREADS = 6

IMAGE_SIZE = 96
BATCH_SIZE = 32
TEXT_BATCH_SIZE = 128
EMBED_DIM = 128
MIN_DF = 2
MAX_VOCAB = 8000
MAP_K = 3
SUBMISSION_K = 5
RUBERT_NAME = "cointegrated/rubert-tiny2"
# Локальная копия DeepPavlov/rubert-base-cased. Клиент Hugging Face зависал на скачивании.
RUBERT_BASE_NAME = r"C:\Users\Faste\.cache\movie_oracle\DeepPavlov-rubert-base-cased"
# Ширина и высота постера для ResNet. Исходные кадры портретные, около 182×268.
POSTER_RESNET_SIZE = (128, 192)

# Новые имена не перезаписывают старые чекпоинты: train_and_save пропускает готовый файл.
RUNS = {
    "text_bow": {
        "epochs": 10,
        "patience": 3,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "architecture": "text_bow",
        "batch_size": TEXT_BATCH_SIZE,
    },
    "poster_cnn": {
        "epochs": 6,
        "patience": 3,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "architecture": "poster_cnn",
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
    },
    # epochs здесь общий бюджет. init_from доучивает уже сохраненный прогон и пишет новый файл.
    "text_bow_long": {
        "epochs": 30,
        "patience": 3,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "architecture": "text_bow",
        "batch_size": TEXT_BATCH_SIZE,
        "init_from": "text_bow",
    },
    "tfidf_logreg": {
        "architecture": "tfidf_logreg",
        "min_df": MIN_DF,
        "max_features": 50000,
        "C": 1.0,
    },
    "text_cnn": {
        "epochs": 15,
        "patience": 3,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "architecture": "text_cnn",
        "batch_size": 64,
    },
    "rubert_tiny2": {
        "epochs": 5,
        "patience": 2,
        "lr": 2e-5,
        "head_lr": 1e-3,
        "weight_decay": 0.01,
        "optimizer": "adamw",
        "architecture": "rubert_tiny2",
        "batch_size": 16,
        "max_length": 256,
        "grad_clip": 1.0,
        "pretrained": RUBERT_NAME,
    },
    "rubert_base": {
        "epochs": 3,
        "patience": 2,
        "lr": 2e-5,
        "head_lr": 1e-3,
        "weight_decay": 0.01,
        "optimizer": "adamw",
        "architecture": "rubert_base",
        "batch_size": 8,
        "max_length": 192,
        "grad_clip": 1.0,
        "pretrained": RUBERT_BASE_NAME,
    },
    "poster_resnet18": {
        "epochs": 8,
        "patience": 3,
        "lr": 1e-4,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "architecture": "poster_resnet18",
        "image_size": POSTER_RESNET_SIZE,
        "batch_size": 32,
    },
    # Замороженный энкодер постера. Учится только линейная голова, признаки кэшируются.
    "poster_dinov2": {
        "epochs": 40,
        "patience": 6,
        "lr": 1e-3,
        "weight_decay": 1e-2,
        "optimizer": "adamw",
        "architecture": "poster_dinov2",
        "batch_size": 256,
        "pretrained": "facebook/dinov2-small",
    },
    "poster_clip": {
        "epochs": 40,
        "patience": 6,
        "lr": 1e-3,
        "weight_decay": 1e-2,
        "optimizer": "adamw",
        "architecture": "poster_clip",
        "batch_size": 256,
        "pretrained": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
    },
    "poster_siglip2": {
        "epochs": 40,
        "patience": 6,
        "lr": 1e-3,
        "weight_decay": 1e-2,
        "optimizer": "adamw",
        "architecture": "poster_siglip2",
        "batch_size": 256,
        "pretrained": "timm/vit_so400m_patch16_siglip_gap_256.v2_webli",
    },
    "poster_clip_large": {
        "epochs": 40,
        "patience": 6,
        "lr": 1e-3,
        "weight_decay": 1e-2,
        "optimizer": "adamw",
        "architecture": "poster_clip_large",
        "batch_size": 256,
        "pretrained": "openai/clip-vit-large-patch14",
    },
    "text_e5_large": {
        "epochs": 40,
        "patience": 6,
        "lr": 1e-3,
        "weight_decay": 1e-2,
        "optimizer": "adamw",
        "architecture": "text_e5_large",
        "batch_size": 256,
        "pretrained": "intfloat/multilingual-e5-large",
    },
    "text_bge_m3": {
        "epochs": 40,
        "patience": 6,
        "lr": 1e-3,
        "weight_decay": 1e-2,
        "optimizer": "adamw",
        "architecture": "text_bge_m3",
        "batch_size": 256,
        "pretrained": "BAAI/bge-m3",
    },
    # Те же головы, но на всём train. Эпох столько, сколько выбрала старая модель на val.
    "poster_clip_large_full": {
        "epochs": 9,
        "lr": 1e-3,
        "weight_decay": 1e-2,
        "optimizer": "adamw",
        "architecture": "poster_clip_large",
        "batch_size": 256,
        "pretrained": "openai/clip-vit-large-patch14",
        "full_train": True,
    },
    "text_e5_large_full": {
        "epochs": 4,
        "lr": 1e-3,
        "weight_decay": 1e-2,
        "optimizer": "adamw",
        "architecture": "text_e5_large",
        "batch_size": 256,
        "pretrained": "intfloat/multilingual-e5-large",
        "full_train": True,
    },
    "poster_siglip2_full": {
        "epochs": 11,
        "lr": 1e-3,
        "weight_decay": 1e-2,
        "optimizer": "adamw",
        "architecture": "poster_siglip2",
        "batch_size": 256,
        "pretrained": "timm/vit_so400m_patch16_siglip_gap_256.v2_webli",
        "full_train": True,
    },
}

# Замороженные эмбеддинги и линейная голова. Старое имя оставлено: им пользуются data и train.
POSTER_FEATURE_ARCHITECTURES = (
    "poster_dinov2",
    "poster_clip",
    "poster_siglip2",
    "poster_clip_large",
    "text_e5_large",
    "text_bge_m3",
)
