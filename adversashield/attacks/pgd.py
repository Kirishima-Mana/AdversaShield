"""
PGD — Projected Gradient Descent

多步迭代白盒攻击，由 Madry et al. (2018) 提出。
是 FGSM 的多步扩展，更强的基线攻击方法。
"""

import torch
import torch.nn.functional as F

from adversashield.attacks import BaseAttack, register_attack
from adversashield.utils.logger import logger


@register_attack
class PGDAttack(BaseAttack):
    """PGD 攻击

    x_{t+1} = Π_{x+S}(x_t + α * sign(∇_x L(θ, x_t, y)))

    其中 Π 为投影算子，S 为 ε-ball，α 为步长。

    论文: Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks", ICLR 2018
    """

    name = "pgd"

    def __init__(
        self,
        model,
        epsilon: float = 0.03,
        alpha: float = 0.01,
        steps: int = 40,
        random_start: bool = True,
        loss_fn=None,
        clip_min: float = 0.0,
        clip_max: float = 1.0,
        **kwargs,
    ):
        """初始化 PGD

        Args:
            model: 目标模型
            epsilon: 扰动上限（L∞ 约束）
            alpha: 每步步长
            steps: 迭代步数
            random_start: 是否从随机初始点开始
            loss_fn: 损失函数
            clip_min: 像素最小值
            clip_max: 像素最大值
        """
        super().__init__(model, epsilon, **kwargs)
        self.alpha = alpha
        self.steps = steps
        self.random_start = random_start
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
        """生成 PGD 对抗样本

        Args:
            x: 原始图像 (B, C, H, W)
            y: 真实标签 (B,)
            targeted: 是否为目标攻击

        Returns:
            对抗样本 (B, C, H, W)
        """
        x_orig = x.clone().detach()

        # 随机初始化
        if self.random_start:
            x_adv = x_orig + torch.empty_like(x).uniform_(-self.epsilon, self.epsilon)
            x_adv = torch.clamp(x_adv, self.clip_min, self.clip_max)
        else:
            x_adv = x_orig.clone()

        for step in range(self.steps):
            x_adv.requires_grad_(True)

            logits = self.model(x_adv)
            loss = self.loss_fn(logits, y)

            if targeted:
                loss = -loss

            loss.backward()

            # 梯度符号 + 步长
            grad_sign = x_adv.grad.sign()
            x_adv = x_adv.detach() + self.alpha * grad_sign

            # 投影到 ε-ball
            delta = torch.clamp(x_adv - x_orig, -self.epsilon, self.epsilon)
            x_adv = x_orig + delta

            # 裁剪到合法范围
            x_adv = torch.clamp(x_adv, self.clip_min, self.clip_max)

        logger.debug(
            f"PGD: ε={self.epsilon}, α={self.alpha}, steps={self.steps}, "
            f"扰动L∞={(x_adv - x_orig).abs().max().item():.4f}"
        )
        return x_adv
