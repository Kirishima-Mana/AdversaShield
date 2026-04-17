"""
FGSM — Fast Gradient Sign Method

经典白盒单步攻击，由 Goodfellow et al. (2015) 提出。
核心思想：沿梯度符号方向添加微小扰动。
"""

import torch
import torch.nn.functional as F

from adversashield.attacks import BaseAttack, register_attack
from adversashield.utils.logger import logger


@register_attack
class FGSMAttack(BaseAttack):
    """FGSM 攻击

    x_adv = x + epsilon * sign(∇_x L(θ, x, y))

    论文: Goodfellow et al., "Explaining and Harnessing Adversarial Examples", ICLR 2015
    """

    name = "fgsm"

    def __init__(
        self,
        model,
        epsilon: float = 0.03,
        loss_fn=None,
        clip_min: float = 0.0,
        clip_max: float = 1.0,
        **kwargs,
    ):
        """初始化 FGSM

        Args:
            model: 目标模型
            epsilon: 扰动大小（L∞ 范数约束）
            loss_fn: 损失函数（默认交叉熵）
            clip_min: 像素最小值
            clip_max: 像素最大值
        """
        super().__init__(model, epsilon, **kwargs)
        self.loss_fn = loss_fn or F.cross_entropy
        self.clip_min = clip_min
        self.clip_max = clip_max

    def generate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        targeted: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """生成 FGSM 对抗样本

        Args:
            x: 原始图像 (B, C, H, W)，范围 [0, 1]
            y: 目标标签 (B,)
            targeted: 是否为目标攻击

        Returns:
            对抗样本 (B, C, H, W)
        """
        x_adv = x.clone().detach().requires_grad_(True)

        logits = self.model(x_adv)
        loss = self.loss_fn(logits, y)

        # 目标攻击取负梯度
        if targeted:
            loss = -loss

        loss.backward()

        # 沿梯度符号方向扰动
        perturbation = self.epsilon * x_adv.grad.sign()
        x_adv = x.detach() + perturbation

        # 裁剪到合法范围
        x_adv = torch.clamp(x_adv, self.clip_min, self.clip_max)

        logger.debug(f"FGSM: ε={self.epsilon}, 扰动L∞={perturbation.abs().max().item():.4f}")
        return x_adv
