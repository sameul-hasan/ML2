"""Deep learning architectures for HAM10000 skin lesion triage."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

from ml.dataset import META_DIM


class ResidualConvBlock(nn.Module):
    """Residual convolutional block with BatchNorm and GELU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act(out + self.shortcut(x))
        return out


class CustomCNN(nn.Module):
    """5-block residual-style CNN trained from scratch with MC Dropout."""

    def __init__(self, num_classes: int = 7, dropout: float = 0.3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.block1 = ResidualConvBlock(32, 64, stride=2)
        self.block2 = ResidualConvBlock(64, 128, stride=2)
        self.block3 = ResidualConvBlock(128, 256, stride=2)
        self.block4 = ResidualConvBlock(256, 384, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(384),
            nn.Dropout(p=dropout),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(192, num_classes),
        )

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.block4

    def forward(self, x: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x)
        return self.head(x)


class TransferModel(nn.Module):
    """Transfer-learning wrapper around timm backbones (DenseNet-121, Swin-Tiny, ConvNeXt-Tiny)."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def get_gradcam_target_layer(self) -> nn.Module:
        if "densenet" in self.backbone_name:
            return self.backbone.features.denseblock4
        if "swin" in self.backbone_name:
            return self.backbone.layers[-1]
        if "convnext" in self.backbone_name:
            return self.backbone.stages[-1]
        raise ValueError(f"Unknown Grad-CAM target layer for backbone {self.backbone_name}")

    def forward(self, x: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)


class DermTriageNet(nn.Module):
    """Proposed Multimodal ConvNeXt-Tiny + Clinical Metadata Gated Fusion Network.

    Uses a learned sigmoid gate over concatenated visual and clinical metadata embeddings
    so visual features dominate cleanly when metadata is missing or uninformative.
    """

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        meta_dim: int = META_DIM,
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.meta_dim = meta_dim
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        vis_dim = self.backbone.num_features

        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        self.vis_proj = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Linear(vis_dim, 256),
            nn.GELU(),
        )
        self.meta_proj = nn.Linear(128, 256)

        # Gated cross-modal fusion
        self.gate_net = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.Sigmoid(),
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(256),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def get_gradcam_target_layer(self) -> nn.Module:
        if "convnext" in self.backbone_name:
            return self.backbone.stages[-1]
        if "densenet" in self.backbone_name:
            return self.backbone.features.denseblock4
        if "swin" in self.backbone_name:
            return self.backbone.layers[-1]
        raise ValueError(f"Unknown Grad-CAM target layer for backbone {self.backbone_name}")

    def forward(self, x: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        vis_raw = self.backbone(x)
        vis_emb = self.vis_proj(vis_raw)

        if meta is None:
            meta = torch.zeros((x.shape[0], self.meta_dim), dtype=x.dtype, device=x.device)
        meta_emb = self.meta_mlp(meta)
        meta_aligned = self.meta_proj(meta_emb)

        gate = self.gate_net(torch.cat([vis_emb, meta_emb], dim=-1))
        fused = vis_emb + gate * meta_aligned
        return self.classifier(fused)


MODEL_ALIASES: dict[str, str] = {
    "densenet121": "densenet121",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "convnext_tiny": "convnext_tiny",
}


def build_model(
    model_name: str,
    num_classes: int = 7,
    meta_dim: int = META_DIM,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Instantiate any of the benchmark or proposed models."""
    name = model_name.lower().strip()
    if name == "custom_cnn":
        return CustomCNN(num_classes=num_classes, dropout=dropout)
    if name in MODEL_ALIASES:
        return TransferModel(
            backbone_name=MODEL_ALIASES[name],
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
        )
    if name == "derm_triage_net":
        return DermTriageNet(
            backbone_name="convnext_tiny",
            meta_dim=meta_dim,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
        )
    raise ValueError(
        f"Unknown model_name={model_name!r}. Choose from 'custom_cnn', 'densenet121', 'swin_tiny', 'convnext_tiny', 'derm_triage_net'."
    )
