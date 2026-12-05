
import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from training.dataset import IMAGENET_MEAN, IMAGENET_STD


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()

        self.register_buffer(
            "mean",
            torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor(IMAGENET_STD).view(1, 3, 1, 1),
        )

    def forward(self, x):
        return (x - self.mean) / self.std


class ImageClassifier(nn.Module):
    def __init__(self, num_classes=37):
        super().__init__()

        self.normalization = Normalize()

        self.backbone = mobilenet_v2(
            weights=MobileNet_V2_Weights.IMAGENET1K_V1
        )

        for parameter in self.backbone.features.parameters():
            parameter.requires_grad = False

        in_features = self.backbone.classifier[1].in_features

        self.backbone.classifier[1] = nn.Linear(
            in_features,
            num_classes,
        )

    def train(self, mode=True):
        super().train(mode)

        # Keep frozen feature-extractor BatchNorm statistics unchanged.
        self.backbone.features.eval()

        return self

    def forward(self, x):
        x = self.normalization(x)
        return self.backbone(x)
