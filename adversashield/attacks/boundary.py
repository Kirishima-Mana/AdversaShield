"""
Boundary Attack — 决策边界攻击

黑盒攻击方法，由 Brendel et al. (2018) 提出。
无需梯度信息，仅使用模型的硬标签输出。
"""

import torch

from adversashield.attacks import BaseAttack, register_attack
from adversashield.utils.logger import logger


@register_attack
class BoundaryAttack(BaseAttack):
    """Boundary Attack

    从已知的对抗样本出发，沿决策边界游走，
    逐步减少扰动同时保持对抗性。

    论文: Brendel et al., "Decision-Based Adversarial Attacks: Reliable
    Attacks Against Black-Box Machine Learning Models", ICLR 2018
    """

    name = "boundary"

    def __init__(
        self,
        model,
        epsilon: float = 1.0,
        steps: int = 1000,
        spherical_step: float = 0.01,
        source_step: float = 0.01,
        step_adapt: float = 0.9,
        clip_min: float = 0.0,
        clip_max: float = 1.0,
        **kwargs,
    ):
        """初始化 Boundary Attack

        Args:
            model: 目标模型
            epsilon: 不直接约束，保留接口兼容
            steps: 最大迭代步数
            spherical_step: 球面步长（沿边界游走）
            source_step: 源步长（朝原始样本移动）
            step_adapt: 步长自适应因子
            clip_min: 像素最小值
            clip_max: 像素最大值
        """
        super().__init__(model, epsilon, **kwargs)
        self.steps = steps
        self.spherical_step = spherical_step
        self.source_step = source_step
        self.step_adapt = step_adapt
        self.clip_min = clip_min
        self.clip_max = clip_max

    def _is_adversarial(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """检查是否为对抗样本"""
        with torch.no_grad():
            pred = self.model(x).argmax(dim=1)
            return pred != y

    def _random_adversarial(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """生成随机初始对抗样本"""
        x_adv = x.clone()
        for _ in range(100):
            noise = torch.rand_like(x)
            candidate = torch.clamp(noise, self.clip_min, self.clip_max)
            if self._is_adversarial(candidate, y).all():
                return candidate
            # 混合原始样本和随机噪声
            x_adv = torch.clamp(x + 0.5 * (noise - x), self.clip_min, self.clip_max)
            if self._is_adversarial(x_adv, y).all():
                return x_adv

        # 回退：全随机
        return torch.clamp(torch.rand_like(x), self.clip_min, self.clip_max)

    def generate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """生成 Boundary Attack 对抗样本

        Args:
            x: 原始图像 (B, C, H, W)
            y: 真实标签 (B,)

        Returns:
            对抗样本 (B, C, H, W)
        """
        batch_size = x.shape[0]
        x_adv_all = x.clone()

        for b in range(batch_size):
            x_i = x[b:b+1]
            y_i = y[b:b+1]

            # 初始化对抗样本
            x_adv = self._random_adversarial(x_i, y_i)

            sph_step = self.spherical_step
            src_step = self.source_step

            for step in range(self.steps):
                # 当前扰动方向
                delta = x_adv - x_i
                delta_norm = delta.flatten().norm()

                if delta_norm < 1e-8:
                    break

                # 球面扰动：在 delta 方向上随机游走
                perturb = torch.randn_like(delta)
                perturb = perturb - (perturb * delta).sum() / (delta_norm ** 2 + 1e-8) * delta
                perturb_norm = perturb.flatten().norm()

                if perturb_norm > 1e-8:
                    perturb = perturb / perturb_norm * delta_norm

                candidate = x_adv + sph_step * perturb
                # 投影到球面
                candidate = x_i + (candidate - x_i) / ((candidate - x_i).flatten().norm() + 1e-8) * delta_norm
                candidate = torch.clamp(candidate, self.clip_min, self.clip_max)

                # 源方向扰动：朝原始样本移动
                candidate2 = candidate + src_step * (x_i - candidate)
                candidate2 = torch.clamp(candidate2, self.clip_min, self.clip_max)

                # 验证
                if self._is_adversarial(candidate2, y_i).all():
                    x_adv = candidate2
                    src_step *= 1.0 / self.step_adapt
                else:
                    src_step *= self.step_adapt

                sph_step *= 0.99  # 缓慢衰减

            x_adv_all[b] = x_adv

        logger.debug(
            f"Boundary: steps={self.steps}, "
            f"平均L2={((x_adv_all - x) ** 2).sum(dim=(1,2,3)).sqrt().mean().item():.4f}"
        )
        return x_adv_all
