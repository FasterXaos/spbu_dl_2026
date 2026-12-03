"""Реестр архитектур. Свои UNet собирает build_model. Готовые сети — load_voc_model и load_yolo11."""
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

import torch
from torch import nn
from torchvision.models.segmentation import (
    DeepLabV3_ResNet101_Weights,
    DeepLabV3_ResNet50_Weights,
    FCN_ResNet101_Weights,
    deeplabv3_resnet101,
    deeplabv3_resnet50,
    fcn_resnet101,
)

from artseg import config


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SmallUNet(nn.Module):
    """UNet с двумя свертками 3x3 в блоке. Глубина задается features, не классическими четырьмя уровнями."""

    def __init__(self, num_classes: int, features: list[int]):
        super().__init__()
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        in_channels = 3
        for feature in features:
            self.down.append(ConvBlock(in_channels, feature))
            in_channels = feature
        for feature in reversed(features):
            self.up.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.up.append(ConvBlock(feature * 2, feature))
        self.bottleneck = ConvBlock(features[-1], features[-1] * 2)
        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.down:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skips.reverse()
        for index in range(0, len(self.up), 2):
            x = self.up[index](x)
            skip = skips[index // 2]
            if x.shape[-2:] != skip.shape[-2:]:
                x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = self.up[index + 1](torch.cat((skip, x), dim=1))
        return self.final_conv(x)


def build_small_unet(setup: dict) -> nn.Module:
    return SmallUNet(config.NUM_CLASSES, list(setup.get("features", [16, 32, 64])))


class ResidualBlock(nn.Module):
    """Две свертки 3x3 и остаток. Если каналы меняются, остаток идет через свертку 1x1."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        if in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + residual)


class ResidualUNet(nn.Module):
    """UNet на остаточных блоках. Глубина задается features, уровни не обязаны удваиваться."""

    def __init__(self, num_classes: int, features: list[int], dropout: float = 0.1):
        super().__init__()
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        in_channels = 3
        for feature in features:
            self.down.append(ResidualBlock(in_channels, feature))
            in_channels = feature
        current = features[-1] * 2
        for feature in reversed(features):
            self.up.append(nn.ConvTranspose2d(current, feature, kernel_size=2, stride=2))
            self.up.append(ResidualBlock(feature * 2, feature))
            current = feature
        self.bottleneck = ResidualBlock(features[-1], features[-1] * 2)
        self.drop = nn.Dropout2d(dropout)
        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.down:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.drop(self.bottleneck(x))
        skips.reverse()
        for index in range(0, len(self.up), 2):
            x = self.up[index](x)
            skip = skips[index // 2]
            if x.shape[-2:] != skip.shape[-2:]:
                x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = self.up[index + 1](torch.cat((skip, x), dim=1))
        return self.final_conv(x)


def build_residual_unet(setup: dict) -> nn.Module:
    return ResidualUNet(
        config.NUM_CLASSES,
        list(setup.get("features", [32, 64, 128, 192])),
        dropout=float(setup.get("dropout", 0.1)),
    )


BUILDERS = {
    "small_unet": build_small_unet,
    "residual_unet": build_residual_unet,
}


def build_model(model_name: str) -> nn.Module:
    setup = config.RUNS[model_name]
    architecture = setup["architecture"]
    if architecture not in BUILDERS:
        raise KeyError(f"нет архитектуры {architecture}. Добавьте ее в BUILDERS")
    return BUILDERS[architecture](setup)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


# Готовые сети torchvision. Один словарь классов VOC, веса COCO_WITH_VOC_LABELS_V1.
VOC_ARCHITECTURES = {
    "deeplab_resnet50": (deeplabv3_resnet50, DeepLabV3_ResNet50_Weights),
    "deeplab_resnet101": (deeplabv3_resnet101, DeepLabV3_ResNet101_Weights),
    "fcn_resnet101": (fcn_resnet101, FCN_ResNet101_Weights),
}


def load_voc_model(architecture: str = "deeplab_resnet50", checkpoint: Path | str | None = None):
    """DeepLab или FCN с весами COCO+VOC. checkpoint подменяет state_dict той же архитектуры."""
    if architecture not in VOC_ARCHITECTURES:
        known = ", ".join(VOC_ARCHITECTURES)
        raise ValueError(f"неизвестная архитектура {architecture}. Доступны: {known}")
    torch.set_num_threads(6)
    build, weights_enum = VOC_ARCHITECTURES[architecture]
    weights = weights_enum.COCO_WITH_VOC_LABELS_V1
    model = build(weights=weights)
    if checkpoint is not None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, weights.transforms()


def load_deeplab(checkpoint: Path | str | None = None):
    """DeepLabV3-ResNet50. Голова ResNet-50 учится поверх этих весов."""
    return load_voc_model("deeplab_resnet50", checkpoint)


YOLO_WEIGHTS_SHA = {
    "m": "eb9a06f63e2206c35d68d839b08c362429ebecf933ad54c1ad68b2fd001c17cf",
    "x": "4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c",
}


def yolo_weights_path(variant: str) -> Path:
    """Файл весов YOLO11-seg в папке чекпоинтов. variant — m или x."""
    if variant not in YOLO_WEIGHTS_SHA:
        raise ValueError(f"неизвестный YOLO11 {variant}")
    return config.CHECKPOINT_DIR / f"yolo11{variant}-seg.pt"


def ensure_yolo_weights(variant: str) -> Path:
    """Скачивает yolo11*-seg.pt в чекпоинты, если файла еще нет."""
    path = yolo_weights_path(variant)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/ultralytics/assets/releases/download/v8.3.0/{path.name}"
    temporary = path.with_suffix(".download")
    print(f"download {url}", flush=True)
    with urlopen(url, timeout=120) as response, temporary.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
    if digest != YOLO_WEIGHTS_SHA[variant]:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"неверный SHA-256 у {path.name}: {digest}")
    temporary.replace(path)
    return path


def load_yolo11(variant: str):
    """YOLO11-seg, variant m или x. Веса лежат в checkpoints."""
    from ultralytics import YOLO

    torch.set_num_threads(6)
    return YOLO(str(ensure_yolo_weights(variant)))


def load_yolo11m():
    """YOLO11m-seg."""
    return load_yolo11("m")
