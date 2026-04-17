"""
输入净化 — Input Purification

推理时防御方法，通过对输入图像进行预处理来消除对抗扰动。
包含 JPEG 压缩、位深缩减和图像拼接（Quilting）。
"""

import torch
import torch.nn.functional as F
import numpy as np

from adversashield.defenses import BaseDefense, register_attack
from adversashield.utils.logger import logger


@register_attack
class InputPurification(BaseDefense):
    """输入净化防御

    通过 JPEG 压缩、位深缩减等预处理手段消除对抗扰动。
    无需重新训练模型，可直接在推理时应用。

    参考: Guo et al., "Countering Adversarial Images using Input Transformations", ICLR 2018
    """

    name = "purification"

    def __init__(
        self,
        model,
        method: str = "bit_depth",
        bit_depth: int = 5,
        jpeg_quality: int = 75,
        **kwargs,
    ):
        """初始化输入净化

        Args:
            model: 目标模型
            method: 净化方法 ("bit_depth", "jpeg", "combined")
            bit_depth: 位深缩减的目标位数（1-8）
            jpeg_quality: JPEG 压缩质量（1-100）
        """
        super().__init__(model, **kwargs)
        self.method = method
        self.bit_depth = bit_depth
        self.jpeg_quality = jpeg_quality

    def defend(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """对输入进行净化处理

        Args:
            x: 输入图像 (B, C, H, W)，范围 [0, 1]

        Returns:
            净化后的图像
        """
        if self.method == "bit_depth":
            return self._bit_depth_reduction(x)
        elif self.method == "jpeg":
            return self._jpeg_compression(x)
        elif self.method == "combined":
            x = self._bit_depth_reduction(x)
            return self._jpeg_compression(x)
        else:
            raise ValueError(f"未知净化方法: {self.method}")

    def _bit_depth_reduction(self, x: torch.Tensor) -> torch.Tensor:
        """位深缩减

        将图像像素值量化到 2^bit_depth 个离散级别，
        消除微小的对抗扰动。

        Args:
            x: 输入图像 [0, 1]

        Returns:
            量化后的图像
        """
        levels = 2 ** self.bit_depth
        # 量化: round(x * levels) / levels
        x_quantized = torch.round(x * (levels - 1)) / (levels - 1)
        return torch.clamp(x_quantized, 0.0, 1.0)

    def _jpeg_compression(self, x: torch.Tensor) -> torch.Tensor:
        """模拟 JPEG 压缩

        使用频域截断模拟 JPEG 压缩效果。
        在高频区域截断，可消除对抗扰动。

        Args:
            x: 输入图像 [0, 1]

        Returns:
            压缩后的图像
        """
        try:
            from PIL import Image
            import io

            result = []
            for i in range(x.shape[0]):
                # 转换为 PIL 图像
                img_np = (x[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                pil_img = Image.fromarray(img_np)

                # JPEG 压缩
                buffer = io.BytesIO()
                pil_img.save(buffer, format="JPEG", quality=self.jpeg_quality)
                buffer.seek(0)
                compressed = Image.open(buffer)

                # 转回 tensor
                compressed_np = np.array(compressed).astype(np.float32) / 255.0
                compressed_tensor = torch.from_numpy(compressed_np).permute(2, 0, 1)
                result.append(compressed_tensor)

            return torch.stack(result).to(self.device)

        except ImportError:
            # 无 PIL 时降级到位深缩减
            logger.warning("PIL 不可用，JPEG 压缩降级为位深缩减")
            return self._bit_depth_reduction(x)
