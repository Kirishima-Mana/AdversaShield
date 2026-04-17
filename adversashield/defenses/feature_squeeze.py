"""
特征压缩 — Feature Squeezing

由 Xu et al. (2018) 提出的推理时防御方法。
通过减少输入特征空间的位数来检测对抗样本。
"""

import torch
import torch.nn.functional as F

from adversashield.defenses import BaseDefense, register_attack
from adversashield.utils.logger import logger


@register_attack
class FeatureSqueezing(BaseDefense):
    """特征压缩防御

    两种压缩方法：
    1. 颜色位深压缩：减少每个通道的离散级别
    2. 空间平滑：中值滤波消除高频扰动

    论文: Xu et al., "Feature Squeezing: Detecting Adversarial Examples
    in Deep Neural Networks", NDSS 2018
    """

    name = "feature_squeeze"

    def __init__(
        self,
        model,
        bit_depth: int = 4,
        kernel_size: int = 3,
        threshold: float = 0.1,
        **kwargs,
    ):
        """初始化特征压缩

        Args:
            model: 目标模型
            bit_depth: 颜色位深（1-8）
            kernel_size: 中值滤波核大小
            threshold: 检测阈值（原始和压缩预测差异）
        """
        super().__init__(model, **kwargs)
        self.bit_depth = bit_depth
        self.kernel_size = kernel_size
        self.threshold = threshold

    def defend(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """特征压缩防御

        Args:
            x: 输入图像 (B, C, H, W)

        Returns:
            压缩后的图像
        """
        x_squeezed = self._color_bit_depth(x)
        x_squeezed = self._spatial_smoothing(x_squeezed)
        return x_squeezed

    def detect(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """检测对抗样本

        比较原始输入和压缩输入的模型预测差异，
        差异超过阈值则判定为对抗样本。

        Args:
            x: 输入图像

        Returns:
            (is_adversarial, details): 检测结果和详情
        """
        with torch.no_grad():
            pred_orig = F.softmax(self.model(x), dim=1)
            x_squeezed = self.defend(x)
            pred_squeezed = F.softmax(self.model(x_squeezed), dim=1)

        # 预测概率差异
        diff = (pred_orig - pred_squeezed).abs().max(dim=1)[0]
        is_adversarial = diff > self.threshold

        details = {
            "max_diff": diff.max().item(),
            "mean_diff": diff.mean().item(),
            "n_detected": is_adversarial.sum().item(),
            "threshold": self.threshold,
        }

        return is_adversarial, details

    def _color_bit_depth(self, x: torch.Tensor) -> torch.Tensor:
        """颜色位深压缩"""
        levels = 2 ** self.bit_depth
        x_quantized = torch.round(x * (levels - 1)) / (levels - 1)
        return torch.clamp(x_quantized, 0.0, 1.0)

    def _spatial_smoothing(self, x: torch.Tensor) -> torch.Tensor:
        """空间平滑（均值滤波近似中值滤波）"""
        padding = self.kernel_size // 2
        # 分通道均值滤波
        x_smooth = F.avg_pool2d(
            x, kernel_size=self.kernel_size, stride=1, padding=padding
        )
        return torch.clamp(x_smooth, 0.0, 1.0)
