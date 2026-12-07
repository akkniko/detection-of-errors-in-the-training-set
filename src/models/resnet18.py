import torch
import torch.nn as nn
from torchvision.models import resnet18


class ResNet18WithFeatures(nn.Module):
    """ResNet-18 с начальным слоем (stem), 
    адаптированным для изображений небольшого размера, и 512-мерным вектором признаков

    Начальный слой (свертка 7x7 со страйдом 2) (стандартный для ImageNet)
    и операция max-pooling заменены, 
    поскольку в эксперименте используются изображения Fashion-MNIST (размером 28x28)
      и CIFAR-10 (размером 32x32).
    Веса инициализируются с нуля
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        if in_channels not in (1, 3):
            raise ValueError("in_channels must be 1 (Fashion-MNIST) or 3 (CIFAR-10)")

        self.backbone = resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(
            in_channels,    
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.backbone.maxpool = nn.Identity()
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.backbone(x)
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
