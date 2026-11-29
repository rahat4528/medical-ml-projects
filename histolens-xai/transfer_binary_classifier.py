"""Transfer-learning binary classifier (ResNet-50 / DenseNet-121) for PatchCamelyon."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models


class HistolensClassifier(nn.Module):
    """Pretrained ResNet-50 or DenseNet-121 with single-logit binary metastasis head."""

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()

        if self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
            self.net = net
        elif self.backbone_name == "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            net = models.densenet121(weights=weights)
            in_features = net.classifier.in_features
            net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
            self.net = net
        else:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose 'resnet50' or 'densenet121'.")

    def get_target_layer(self) -> nn.Module:
        """Return the last convolutional block (7x7 spatial map on 224x224 input)."""
        if self.backbone_name == "resnet50":
            return self.net.layer4[-1]
        return self.net.features.norm5

    def get_classifier_head(self) -> nn.Module:
        """Return the final linear classification head."""
        if self.backbone_name == "resnet50":
            return self.net.fc
        return self.net.classifier

    def freeze_backbone(self) -> None:
        """Freeze feature extractor weights for Stage A head-only fine-tuning."""
        head = self.get_classifier_head()
        for param in self.net.parameters():
            param.requires_grad = False
        for param in head.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters for Stage B full-network fine-tuning."""
        for param in self.net.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)
