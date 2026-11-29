"""Реестр архитектур. Новая сеть — функция здесь и имя architecture в RUNS."""
import torch
from torch import nn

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
