"""
DeepFool — 最小扰动攻击

由 Moosavi-Dezfooli et al. (2016) 提出，
迭代地将样本投影到最近决策边界。
"""

import torch
import torch.nn.functional as F

from adversashield.attacks import BaseAttack, register_attack
from adversashield.utils.logger import logger


@register_attack
class DeepFoolAttack(BaseAttack):
    """DeepFool 攻击

    迭代线性化决策边界，找到最小扰动使样本越过边界。

    论文: Moosavi-Dezfooli et al., "DeepFool: a simple and accurate method
    to fool deep neural networks", CVPR 2016
    """

    name = "deepfool"

    def __init__(
        self,
        model,
        epsilon: float = 0.03,
        steps: int = 50,
        overshoot: float = 0.02,
        num_classes: int = 10,
        clip_min: float = 0.0,
        clip_max: float = 1.0,
        **kwargs,
    ):
        """初始化 DeepFool

        Args:
            model: 目标模型
            epsilon: 扰动上限
            steps: 最大迭代步数
            overshoot: 过冲系数
            num_classes: 考虑的类别数（加速计算）
            clip_min: 像素最小值
            clip_max: 像素最大值
        """
        super().__init__(model, epsilon, **kwargs)
        self.steps = steps
        self.overshoot = overshoot
        self.num_classes = num_classes
        self.clip_min = clip_min
        self.clip_max = clip_max

    def generate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """生成 DeepFool 对抗样本

        Args:
            x: 原始图像 (B, C, H, W)
            y: 真实标签 (B,)

        Returns:
            对抗样本 (B, C, H, W)
        """
        batch_size = x.shape[0]
        x_adv = x.clone()

        for b in range(batch_size):
            x_i = x[b:b+1].clone().detach().requires_grad_(True)
            y_i = y[b]

            for step in range(self.steps):
                logits = self.model(x_i)
                pred = logits.argmax(dim=1)

                if pred != y_i:
                    break  # 已成功

                # 获取 top-k 类别的梯度
                topk = logits[0].topk(self.num_classes).indices

                # 当前类别的梯度
                grad_orig = torch.zeros_like(x_i)
                logits[0, y_i].backward(retain_graph=True)
                grad_orig = x_i.grad.clone()
                x_i.grad.zero_()

                # 寻找最近边界
                min_perturb = float("inf")
                best_delta = torch.zeros_like(x_i)

                for k in topk:
                    if k == y_i:
                        continue

                    x_i.grad.zero_()
                    logits_k = self.model(x_i)
                    logits_k[0, k].backward(retain_graph=True)
                    grad_k = x_i.grad.clone()

                    # 线性化距离
                    f_k = logits[0, k] - logits[0, y_i]
                    w_k = grad_k - grad_orig

                    w_k_flat = w_k.flatten()
                    norm_w = w_k_flat.norm()

                    if norm_w > 1e-8:
                        distance = f_k.abs() / norm_w
                        if distance < min_perturb:
                            min_perturb = distance
                            best_delta = f_k.abs() * w_k / (norm_w ** 2 + 1e-8)

                # 添加扰动
                x_i = x_i.detach() + (1 + self.overshoot) * best_delta
                x_i = torch.clamp(x_i, self.clip_min, self.clip_max)
                x_i.requires_grad_(True)

            x_adv[b] = x_i.detach()

        # 应用 epsilon 约束
        delta = torch.clamp(x_adv - x, -self.epsilon, self.epsilon)
        x_adv = torch.clamp(x + delta, self.clip_min, self.clip_max)

        logger.debug(
            f"DeepFool: ε={self.epsilon}, steps={self.steps}, "
            f"扰动L∞={(x_adv - x).abs().max().item():.4f}"
        )
        return x_adv
