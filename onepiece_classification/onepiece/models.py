"""Своя CNN, ResNet-18, ConvNeXt-Tiny и EfficientNet-B0/V2-S."""
import torch
import torch.nn as nn
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_B0_Weights,
    EfficientNet_V2_S_Weights,
    ResNet18_Weights,
    convnext_tiny,
    efficientnet_b0,
    efficientnet_v2_s,
    resnet18,
)

from onepiece.data import load_label_names


class SmallCNN(nn.Module):
    """Четыре сверточных блока, global average pooling и линейный слой."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()

        def block(in_channels: int, out_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
            block(128, 128),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs)
        pooled = features.mean(dim=(2, 3))
        return self.head(pooled)


def _resnet(num_classes: int, unfreeze: str) -> nn.Module:
    """unfreeze: head — только новый fc; layer4 — последний блок; layer3 — два последних блока."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    if unfreeze in {"layer4", "layer3"}:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
    if unfreeze == "layer3":
        for parameter in model.layer3.parameters():
            parameter.requires_grad = True
    if unfreeze not in {"head", "layer4", "layer3"}:
        raise KeyError(f"Неизвестный режим разморозки {unfreeze}")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _convnext(num_classes: int, unfreeze: str) -> nn.Module:
    """unfreeze: head — классификатор; last — последний stage; wide — два последних stage."""
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    if unfreeze == "last":
        blocks = model.features[-1:]
    elif unfreeze == "wide":
        blocks = model.features[-3:]
    elif unfreeze == "head":
        blocks = []
    else:
        raise KeyError(f"Неизвестный режим разморозки {unfreeze}")
    for block in blocks:
        for parameter in block.parameters():
            parameter.requires_grad = True
    return model


def _efficientnet(num_classes: int, unfreeze: str) -> nn.Module:
    """unfreeze: head — только классификатор; last — еще два последних блока и головная свертка."""
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    if unfreeze == "last":
        for block in model.features[-3:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
    elif unfreeze != "head":
        raise KeyError(f"Неизвестный режим разморозки {unfreeze}")
    return model


def _efficientnet_v2(num_classes: int, unfreeze: str) -> nn.Module:
    """unfreeze: head — классификатор; last — последний большой stage и головная свертка."""
    model = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    if unfreeze == "last":
        blocks = model.features[-2:]
    elif unfreeze == "head":
        blocks = []
    else:
        raise KeyError(f"Неизвестный режим разморозки {unfreeze}")
    for block in blocks:
        for parameter in block.parameters():
            parameter.requires_grad = True
    return model


def build_model(model_name: str) -> nn.Module:
    """Собирает модель по имени прогона. Число классов берется из labels.json."""
    from onepiece import config

    num_classes = len(load_label_names())
    if model_name not in config.RUNS:
        known = ", ".join(config.RUNS)
        raise KeyError(f"Неизвестная модель {model_name}. Доступны: {known}")
    setup = config.RUNS[model_name]
    architecture = setup.get("architecture", "small_cnn" if model_name == "small_cnn" else "resnet18")
    if architecture == "small_cnn":
        return SmallCNN(num_classes)
    if architecture == "resnet18":
        return _resnet(num_classes, setup.get("unfreeze", "layer4"))
    if architecture == "convnext_tiny":
        return _convnext(num_classes, setup.get("unfreeze", "last"))
    if architecture == "efficientnet_b0":
        return _efficientnet(num_classes, setup.get("unfreeze", "last"))
    if architecture == "efficientnet_v2_s":
        return _efficientnet_v2(num_classes, setup.get("unfreeze", "last"))
    raise KeyError(f"Неизвестная архитектура {architecture}")


def trainable_parameter_count(model: nn.Module) -> int:
    """Число параметров, которые реально получают градиент."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
