"""
数据加载工具

提供标准数据集的加载接口（CIFAR-10, ImageNet subset 等）。
"""

from typing import Optional

try:
    import torch
    from torch.utils.data import DataLoader, Subset
    import torchvision
    import torchvision.transforms as transforms
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False

import numpy as np

from adversashield.utils.logger import logger


def get_cifar10_loader(
    batch_size: int = 32,
    n_samples: int = 100,
    train: bool = False,
    data_dir: str = "./data",
) -> "DataLoader":
    """获取 CIFAR-10 数据加载器

    Args:
        batch_size: 批大小
        n_samples: 采样数量
        train: 是否使用训练集
        data_dir: 数据目录

    Returns:
        数据加载器
    """
    if not HAS_TORCHVISION:
        raise RuntimeError("需要 torchvision")

    transform = transforms.Compose([
        transforms.ToTensor(),  # 转为 [0, 1]
    ])

    dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=train, download=True, transform=transform
    )

    if n_samples < len(dataset):
        indices = np.random.choice(len(dataset), n_samples, replace=False)
        dataset = Subset(dataset, indices)

    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def get_mnist_loader(
    batch_size: int = 32,
    n_samples: int = 100,
    train: bool = False,
    data_dir: str = "./data",
) -> "DataLoader":
    """获取 MNIST 数据加载器

    Args:
        batch_size: 批大小
        n_samples: 采样数量
        train: 是否使用训练集
        data_dir: 数据目录

    Returns:
        数据加载器
    """
    if not HAS_TORCHVISION:
        raise RuntimeError("需要 torchvision")

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),  # 1->3 通道
        transforms.ToTensor(),
    ])

    dataset = torchvision.datasets.MNIST(
        root=data_dir, train=train, download=True, transform=transform
    )

    if n_samples < len(dataset):
        indices = np.random.choice(len(dataset), n_samples, replace=False)
        dataset = Subset(dataset, indices)

    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def create_random_data(
    batch_size: int = 8,
    n_classes: int = 10,
    image_size: int = 32,
) -> tuple:
    """创建随机测试数据（无需下载数据集）

    Args:
        batch_size: 批大小
        n_classes: 类别数
        image_size: 图像大小

    Returns:
        (images, labels) 元组
    """
    import torch

    images = torch.rand(batch_size, 3, image_size, image_size)
    labels = torch.randint(0, n_classes, (batch_size,))

    logger.debug(f"创建随机数据: {images.shape}, {labels.shape}")
    return images, labels
