"""Мешок слов, свертка по тексту, небольшая CNN и готовые сети."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from movieoracle import config


class TextBow(nn.Module):
    """Среднее эмбеддингов слов, год и линейная голова на жанры."""

    def __init__(self, vocab_size: int, num_classes: int, embed_dim: int) -> None:
        super().__init__()
        self.embed = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean", padding_idx=0)
        self.head = nn.Sequential(
            nn.Linear(embed_dim + 1, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, tokens: torch.Tensor, offsets: torch.Tensor, year: torch.Tensor) -> torch.Tensor:
        text = self.embed(tokens, offsets)
        return self.head(torch.cat([text, year[:, None]], dim=1))


class PosterCNN(nn.Module):
    """Четыре сверточных блока, global average pooling, год и линейный слой."""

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
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128 + 1, num_classes))

    def forward(self, image: torch.Tensor, year: torch.Tensor) -> torch.Tensor:
        pooled = self.features(image).mean(dim=(2, 3))
        return self.head(torch.cat([pooled, year[:, None]], dim=1))


class TextCNN(nn.Module):
    """Свертки по эмбеддингам с окнами 2, 3, 4 и 5. Дальше максимум по тексту, год и голова."""

    def __init__(self, vocab_size: int, num_classes: int, embed_dim: int) -> None:
        super().__init__()
        filters = 64
        self.kernels = (2, 3, 4, 5)
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(0.3)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, filters, kernel_size=kernel) for kernel in self.kernels]
        )
        self.head = nn.Sequential(
            nn.Linear(filters * len(self.kernels) + 1, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor, year: torch.Tensor) -> torch.Tensor:
        lengths = lengths.to(tokens.device)
        sequence = self.embed_dropout(self.embed(tokens)).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            kernel = int(conv.kernel_size[0])
            local = sequence
            if local.shape[2] < kernel:
                local = F.pad(local, (0, kernel - local.shape[2]))
            activated = torch.relu(conv(local))
            width = activated.shape[2]
            positions = torch.arange(width, device=activated.device)
            valid = positions.unsqueeze(0) < (lengths.unsqueeze(1) - kernel + 1).clamp(min=0)
            activated = activated.masked_fill(~valid.unsqueeze(1), -1e4)
            values = activated.max(dim=2).values
            has_window = valid.any(dim=1)
            values = torch.where(has_window.unsqueeze(1), values, torch.zeros_like(values))
            pooled.append(values)
        text = torch.cat(pooled, dim=1)
        return self.head(torch.cat([text, year[:, None]], dim=1))


class PosterResNet18(nn.Module):
    """ImageNet ResNet-18, среднее по карте, год и линейная голова."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(512 + 1, num_classes))

    def forward(self, image: torch.Tensor, year: torch.Tensor) -> torch.Tensor:
        pooled = self.features(image).flatten(1)
        return self.head(torch.cat([pooled, year[:, None]], dim=1))


class PosterFeatureHead(nn.Module):
    """Линейная голова по готовым признакам постера и году. Энкодер сюда не входит."""

    def __init__(self, feature_dim: int, num_classes: int) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(feature_dim + 1, num_classes))

    def forward(self, features: torch.Tensor, year: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([features, year[:, None]], dim=1))


class RubertTiny(nn.Module):
    """Готовый BERT: среднее по токенам, год и линейная голова."""

    def __init__(self, num_classes: int, pretrained_name: str) -> None:
        super().__init__()
        from transformers import AutoModel
        import transformers

        transformers.logging.set_verbosity_error()
        self.encoder = AutoModel.from_pretrained(pretrained_name)
        hidden = int(self.encoder.config.hidden_size)
        self.head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden + 1, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, year: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.head(torch.cat([pooled, year[:, None]], dim=1))


def run_name(model_name: str) -> str:
    """Имя настроек. `poster_clip_large_fold2` берет настройки `poster_clip_large`."""
    if model_name in config.RUNS:
        return model_name
    stem, separator, fold = model_name.rpartition("_fold")
    if separator and fold.isdigit() and stem in config.RUNS:
        return stem
    known = ", ".join(config.RUNS)
    raise KeyError(f"Неизвестная модель {model_name}. Доступны: {known}")


def build_model(model_name: str, num_classes: int, vocab_size: int = 1, embed_dim: int | None = None) -> nn.Module:
    """Собирает модель по имени прогона."""
    architecture = config.RUNS[run_name(model_name)]["architecture"]
    if embed_dim is None:
        embed_dim = config.EMBED_DIM
    if architecture == "text_bow":
        return TextBow(vocab_size, num_classes, embed_dim)
    if architecture == "text_cnn":
        return TextCNN(vocab_size, num_classes, embed_dim)
    if architecture == "poster_cnn":
        return PosterCNN(num_classes)
    if architecture == "poster_resnet18":
        return PosterResNet18(num_classes)
    if architecture in config.POSTER_FEATURE_ARCHITECTURES:
        return PosterFeatureHead(embed_dim, num_classes)
    if architecture in {"rubert_tiny2", "rubert_base"}:
        pretrained_name = config.RUNS[run_name(model_name)].get("pretrained", config.RUBERT_NAME)
        return RubertTiny(num_classes, pretrained_name)
    raise KeyError(f"Неизвестная архитектура {architecture}")


def trainable_parameter_count(model: nn.Module) -> int:
    """Число параметров, которые получают градиент."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def batch_logits(model: nn.Module, batch: dict, device: torch.device) -> torch.Tensor:
    """Логиты одного батча: мешок слов, свертка по тексту или постер."""
    years = batch["years"].to(device)
    if "input_ids" in batch:
        return model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            years,
        )
    if "lengths" in batch:
        return model(batch["tokens"].to(device), batch["lengths"].to(device), years)
    if "tokens" in batch:
        return model(batch["tokens"].to(device), batch["offsets"].to(device), years)
    if "features" in batch:
        return model(batch["features"].to(device), years)
    return model(batch["images"].to(device), years)
