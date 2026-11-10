"""Пути и короткие настройки первого прогона."""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PACKAGE_ROOT / "data" / "one-piece-classification-2026"
SPLIT_DIR = DATA_DIR / "splitted"
TRAIN_DIR = SPLIT_DIR / "train"
TEST_DIR = SPLIT_DIR / "test"
ANNOTATIONS_PATH = DATA_DIR / "train_annotations.csv"
LABELS_PATH = DATA_DIR / "labels.json"
SUBMISSION_TEMPLATE = DATA_DIR / "submission.csv"
CHECKPOINT_DIR = PACKAGE_ROOT / "checkpoints"
SUBMISSION_DIR = PACKAGE_ROOT / "submissions"

IMAGE_SIZE = 128
BATCH_SIZE = 32
SEED = 42
VAL_FRACTION = 0.2
NUM_WORKERS = 0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PLAIN_MEAN = (0.5, 0.5, 0.5)
PLAIN_STD = (0.5, 0.5, 0.5)

# Короткие прогоны. Новые имена не продолжают старые чекпоинты, а учатся заново.
# resize=keep сохраняет пропорции: на train случайный кроп, на eval resize меньшей стороны и center crop.
RUNS = {
    "small_cnn": {
        "epochs": 4,
        "lr": 1e-3,
        "pretrained": False,
        "architecture": "small_cnn",
        "image_size": IMAGE_SIZE,
        "resize": "stretch",
    },
    "resnet18_head": {
        "epochs": 3,
        "lr": 1e-3,
        "pretrained": True,
        "architecture": "resnet18",
        "unfreeze": "head",
        "image_size": IMAGE_SIZE,
        "resize": "stretch",
    },
    "resnet18_finetune": {
        "epochs": 2,
        "lr": 1e-4,
        "pretrained": True,
        "architecture": "resnet18",
        "unfreeze": "layer4",
        "image_size": IMAGE_SIZE,
        "resize": "stretch",
    },
    "resnet18_layer3": {
        "epochs": 2,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "pretrained": True,
        "architecture": "resnet18",
        "unfreeze": "layer3",
        "image_size": IMAGE_SIZE,
        "resize": "stretch",
    },
    "resnet18_224": {
        "epochs": 2,
        "lr": 1e-4,
        "pretrained": True,
        "architecture": "resnet18",
        "unfreeze": "layer4",
        "image_size": 224,
        "resize": "keep",
        "batch_size": 16,
    },
    # Тот же рецепт, что resnet18_224, но до плато val accuracy. Чекпоинт на 2 эпохи не перезаписывается.
    "resnet18_224_long": {
        "epochs": 16,
        "patience": 3,
        "lr": 1e-4,
        "pretrained": True,
        "architecture": "resnet18",
        "unfreeze": "layer4",
        "image_size": 224,
        "resize": "keep",
        "batch_size": 16,
    },
    # Более сильные ImageNet-сети на том же кадре 224. Чекпоинты ResNet не перезаписываются.
    "convnext_tiny_224": {
        "epochs": 10,
        "patience": 3,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "pretrained": True,
        "architecture": "convnext_tiny",
        "unfreeze": "last",
        "image_size": 224,
        "resize": "keep",
        "batch_size": 8,
    },
    "efficientnet_b0_224": {
        "epochs": 10,
        "patience": 3,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "pretrained": True,
        "architecture": "efficientnet_b0",
        "unfreeze": "last",
        "image_size": 224,
        "resize": "keep",
        "batch_size": 16,
    },
    # Letterbox и более широкий finetune. Старые чекпоинты не перезаписываются.
    "convnext_tiny_288_pad": {
        "epochs": 8,
        "patience": 3,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "pretrained": True,
        "architecture": "convnext_tiny",
        "unfreeze": "last",
        "image_size": 288,
        "resize": "pad",
        "batch_size": 4,
    },
    "convnext_tiny_224_wide": {
        "epochs": 8,
        "patience": 3,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "pretrained": True,
        "architecture": "convnext_tiny",
        "unfreeze": "wide",
        "image_size": 224,
        "resize": "keep",
        "batch_size": 8,
    },
    # Тот же рецепт, что convnext_tiny_288_pad, но все уникальные train-картинки.
    # Длина равна эпохе, которую val отобрал у того прогона. Чекпоинт с 20% val не перезаписывается.
    "convnext_tiny_288_pad_full": {
        "epochs": 6,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "pretrained": True,
        "architecture": "convnext_tiny",
        "unfreeze": "last",
        "image_size": 288,
        "resize": "pad",
        "batch_size": 4,
        "full_train": True,
    },
    "efficientnet_v2_s_224_pad": {
        "epochs": 8,
        "patience": 3,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "pretrained": True,
        "architecture": "efficientnet_v2_s",
        "unfreeze": "last",
        "image_size": 224,
        "resize": "pad",
        "batch_size": 8,
    },
    # Те же удачные рецепты, но все уникальные train-картинки.
    # Длина равна эпохе, которую отобрал прогон с val. Старые чекпоинты не перезаписываются.
    "convnext_tiny_224_wide_full": {
        "epochs": 6,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "pretrained": True,
        "architecture": "convnext_tiny",
        "unfreeze": "wide",
        "image_size": 224,
        "resize": "keep",
        "batch_size": 8,
        "full_train": True,
    },
    "efficientnet_v2_s_224_pad_full": {
        "epochs": 8,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "pretrained": True,
        "architecture": "efficientnet_v2_s",
        "unfreeze": "last",
        "image_size": 224,
        "resize": "pad",
        "batch_size": 8,
        "full_train": True,
    },
    "convnext_tiny_224_full": {
        "epochs": 9,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "pretrained": True,
        "architecture": "convnext_tiny",
        "unfreeze": "last",
        "image_size": 224,
        "resize": "keep",
        "batch_size": 8,
        "full_train": True,
    },
    "resnet18_224_long_full": {
        "epochs": 6,
        "lr": 1e-4,
        "pretrained": True,
        "architecture": "resnet18",
        "unfreeze": "layer4",
        "image_size": 224,
        "resize": "keep",
        "batch_size": 16,
        "full_train": True,
    },
}
