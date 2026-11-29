"""Пути и пресеты. Новый эксперимент — новое имя в RUNS, старый чекпоинт не трогается."""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PACKAGE_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
LABEL_DIR = DATA_DIR / "train_labels"
TEST_DIR = DATA_DIR / "test"
OFFICIAL_LABEL_DIR = DATA_DIR / "official_test_labels"
CHECKPOINT_DIR = PACKAGE_ROOT / "checkpoints"
SUBMISSION_DIR = PACKAGE_ROOT / "submissions"

# Идентификаторы Pascal VOC внутри сети. В сабмите номер класса стоит в конце Id.
CLASS_IDS = [0, 3, 4, 5, 8, 9, 10, 12, 13, 15, 16, 17]
# Классы файла Kaggle. Фон не пишется. Стол 11 в сети нет, строка все равно обязательна.
SCORED_CLASS_IDS = [3, 4, 5, 8, 9, 10, 11, 12, 13, 15, 16, 17]
CLASS_NAMES = {
    0: "background",
    3: "bird",
    4: "boat",
    5: "bottle",
    8: "cat",
    9: "chair",
    10: "cow",
    11: "diningtable",
    12: "dog",
    13: "horse",
    15: "person",
    16: "pottedplant",
    17: "sheep",
}
ID_TO_INDEX = {class_id: index for index, class_id in enumerate(CLASS_IDS)}
INDEX_TO_ID = {index: class_id for class_id, index in ID_TO_INDEX.items()}
NUM_CLASSES = len(CLASS_IDS)
IGNORE_INDEX = 255

IMAGE_SIZE = 192
BATCH_SIZE = 8
SEED = 42
VAL_FRACTION = 0.2
NUM_WORKERS = 0

PLAIN_MEAN = (0.5, 0.5, 0.5)
PLAIN_STD = (0.5, 0.5, 0.5)

# Короткие прогоны. Новое имя учится заново и не перезаписывает чужой чекпоинт.
RUNS = {
    "small_unet": {
        "epochs": 3,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "architecture": "small_unet",
        "features": [16, 32, 64],
        "image_size": IMAGE_SIZE,
        "resize": "stretch",
        "batch_size": BATCH_SIZE,
    },
    "residual_unet_224": {
        "epochs": 6,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "architecture": "residual_unet",
        "features": [32, 64, 128, 192],
        "dropout": 0.1,
        "image_size": 224,
        "resize": "stretch",
        "batch_size": 4,
        "class_weight": "balanced",
        "augment": True,
        "patience": 3,
    },
    "residual_unet_224_cedice": {
        "epochs": 10,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "architecture": "residual_unet",
        "features": [32, 64, 128, 192],
        "dropout": 0.1,
        "image_size": 224,
        "resize": "stretch",
        "batch_size": 4,
        "class_weight": "balanced",
        "augment": True,
        "patience": 4,
        "loss": "ce_dice",
        "select": "kaggle",
    },
    "residual_unet_224_paste": {
        "epochs": 6,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "architecture": "residual_unet",
        "features": [32, 64, 128, 192],
        "dropout": 0.1,
        "image_size": 224,
        "resize": "stretch",
        "batch_size": 4,
        "class_weight": "balanced",
        "augment": True,
        "patience": 3,
        "loss": "ce_dice",
        "select": "kaggle",
        "paste": True,
        "init_from": "residual_unet_224_cedice",
    },
}
