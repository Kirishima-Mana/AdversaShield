"""
C&W — Carlini-Wagner L2 攻击

基于优化的白盒攻击，由 Carlini & Wagner (2017) 提出。
通过优化目标和扰动量来生成最小扰动对抗样本。
"""

import torch
import torch.nn.functional as F

from adversashield.attacks import BaseAttack, register_attack
from adversashield.utils.logger import logger


@register_attack
class CWAttack(BaseAttack):
    """C&W L2 攻击

    最小化 ||δ||₂² + c · f(x + δ)
    其中 f 为目标函数，使模型误分类。

    论文: Carlini & Wagner, "Towards Evaluating the Robustness of Neural Networks", IEEE S&P 2017
    """

    name = "cw"

    def __init__(
        self,
        model,
        epsilon: float = 1.0,
        c: float = 1.0,
        kappa: float = 0.0,
        steps: int = 100,
        lr: float = 0.01,
        clip_min: float = 0.0,
        clip_max: float = 1.0,
        **kwargs,
    ):
        """初始化 C&W

        Args:
            model: 目标模型
            epsilon: 不直接用于约束，保留接口兼容
            c: 平衡系数（扰动量 vs 目标函数）
            kappa: 置信度参数
            steps: 优化步数
            lr: 学习率
            clip_min: 像素最小值
            clip_max: 像素最大值
        """
        super().__init__(model, epsilon, **kwargs)
        self.c = c
        self.kappa = kappa
        self.steps = steps
        self.lr = lr
        self.clip_min = clip_min
        self.clip_max = clip_max

    def _f(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """C&W 目标函数

        f(x) = max(Z(x)_y - max_{i≠y} Z(x)_i, -κ)
        当 f(x) < 0 时攻击成功。

        Args:
            logits: 模型输出
            y: 真实标签

        Returns:
            目标函数值
        """
        one_hot = torch.zeros_like(logits).scatter_(1, y.unsqueeze(1), 1)
        correct_logit = (logits * one_hot).sum(dim=1)

        # 次大 logit
        wrong_logit = (logits - 1e4 * one_hot).max(dim=1)[0]

        return torch.clamp(correct_logit - wrong_logit + self.kappa, min=0)

    def generate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        targeted: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """生成 C&W 对抗样本

        使用 tanh 变换确保像素在合法范围内。

        Args:
            x: 原始图像 (B, C, H, W)
            y: 真实标签 (B,)
            targeted: 是否为目标攻击

        Returns:
            对抗样本 (B, C, H, W)
        """
        # tanh 变换：w → x = 0.5*(tanh(w)+1)，自动约束到 [0,1]
        w = torch.atanh(2 * x - 1 + 1e-8).detach().requires_grad_(True)
        optimizer = torch.optim.Adam([w], lr=self.lr)

        best_adv = x.clone()
        best_norm = float("inf") * torch.ones(x.shape[0], device=self.device)

        for step in range(self.steps):
            # 从 w 恢复 x
            x_adv = 0.5 * (torch.tanh(w) + 1)

            logits = self.model(x_adv)

            if targeted:
                # 目标攻击：反转目标函数
                f_val = -self._f(logits, y)
            else:
                f_val = self._f(logits, y)

            # L2 扰动
            l2_norm = ((x_adv - x) ** 2).sum(dim=(1, 2, 3))

            loss = self.c * f_val.sum() + l2_norm.sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 保留最佳对抗样本（最小扰动）
            with torch.no_grad():
                x_adv_curr = 0.5 * (torch.tanh(w) + 1)
                adv_pred = self.model(x_adv_curr).argmax(dim=1)
                success = adv_pred != y

                curr_norm = ((x_adv_curr - x) ** 2).sum(dim=(1, 2, 3)).sqrt()
                improved = success & (curr_norm < best_norm)

                best_norm = torch.where(improved, curr_norm, best_norm)
                best_adv = torch.where(
                    improved.unsqueeze(1).unsqueeze(2).unsqueeze(3),
                    x_adv_curr,
                    best_adv,
                )

        logger.debug(
            f"C&W: c={self.c}, κ={self.kappa}, steps={self.steps}, "
            f"平均L2={best_norm.mean().item():.4f}"
        )
        return best_adv
