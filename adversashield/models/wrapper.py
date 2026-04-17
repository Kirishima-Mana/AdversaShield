"""
目标模型统一封装

提供标准化的模型接口，支持 torchvision 预训练模型和自定义模型。
"""

import torch
import torch.nn as nn

try:
    import torchvision.models as tv_models
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False

from adversashield.utils.logger import logger


class ModelWrapper:
    """模型统一封装

    将 torchvision 模型包装为标准接口，
    自动处理预处理（归一化）和后处理。
    """

    # ImageNet 标准化参数
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    def __init__(self, model: nn.Module, n_classes: int = 1000, normalize: bool = True):
        """初始化模型封装

        Args:
            model: PyTorch 模型
            n_classes: 分类数
            normalize: 是否应用 ImageNet 标准化
        """
        self.model = model
        self.n_classes = n_classes
        self.normalize = normalize
        self.device = next(model.parameters()).device
        self.model.eval()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入图像 (B, C, H, W)，范围 [0, 1]

        Returns:
            logits (B, n_classes)
        """
        if self.normalize:
            x = self._normalize(x)
        return self.model(x)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """ImageNet 标准化"""
        mean = torch.tensor(self.MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(self.STD, device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测类别

        Args:
            x: 输入图像

        Returns:
            预测标签 (B,)
        """
        with torch.no_grad():
            logits = self(x)
            return logits.argmax(dim=1)

    def parameters(self):
        return self.model.parameters()


PRETRAINED_MODELS = {
    "resnet18": (lambda: tv_models.resnet18(weights="DEFAULT"), 1000),
    "resnet50": (lambda: tv_models.resnet50(weights="DEFAULT"), 1000),
    "vgg16": (lambda: tv_models.vgg16(weights="DEFAULT"), 1000),
    "mobilenet_v2": (lambda: tv_models.mobilenet_v2(weights="DEFAULT"), 1000),
}


def load_model(name: str, device: str = "cpu") -> ModelWrapper:
    """加载预训练模型

    Args:
        name: 模型名称
        device: 设备

    Returns:
        模型封装
    """
    if not HAS_TORCHVISION:
        raise RuntimeError("需要 torchvision 加载预训练模型")

    if name not in PRETRAINED_MODELS:
        available = ", ".join(PRETRAINED_MODELS.keys())
        raise ValueError(f"未知模型: {name}，可用: {available}")

    factory, n_classes = PRETRAINED_MODELS[name]
    model = factory().to(device).eval()
    logger.info(f"加载预训练模型: {name}, 类别数: {n_classes}")

    return ModelWrapper(model, n_classes=n_classes)


def create_simple_cnn(n_classes: int = 10, device: str = "cpu") -> ModelWrapper:
    """创建简单 CNN（用于快速测试）

    Args:
        n_classes: 分类数
        device: 设备

    Returns:
        模型封装
    """
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, n_classes),
    ).to(device).eval()

    return ModelWrapper(model, n_classes=n_classes, normalize=False)
