"""
防御蒸馏 — Defensive Distillation

由 Papernot et al. (2016) 提出，
通过知识蒸馏平滑模型梯度，降低对抗攻击的有效性。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from adversashield.defenses import BaseDefense, register_attack
from adversashield.utils.logger import logger


@register_attack
class DefensiveDistillation(BaseDefense):
    """防御蒸馏

    训练过程：
    1. 教师模型在温度 T 下生成软标签
    2. 学生模型在温度 T 下用软标签训练
    3. 推理时使用温度 1

    论文: Papernot et al., "Distillation as a Defense to Adversarial
    Perturbations against Deep Neural Networks", IEEE S&P 2016
    """

    name = "distillation"

    def __init__(
        self,
        model,
        temperature: float = 30.0,
        **kwargs,
    ):
        """初始化防御蒸馏

        Args:
            model: 教师模型（用于生成软标签）
            temperature: 蒸馏温度
        """
        super().__init__(model, **kwargs)
        self.temperature = temperature
        # 学生模型（与教师同结构）
        self.student = None

    def defend(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """蒸馏不修改推理流程

        Args:
            x: 输入图像

        Returns:
            原始输入
        """
        return x

    def distill(
        self,
        student_model: nn.Module,
        dataloader,
        optimizer: torch.optim.Optimizer,
        epochs: int = 10,
    ) -> dict:
        """执行防御蒸馏训练

        Args:
            student_model: 学生模型
            dataloader: 数据加载器
            optimizer: 学生模型优化器
            epochs: 训练轮次

        Returns:
            训练统计信息
        """
        self.student = student_model
        self.model.eval()  # 教师模型冻结

        stats = {"loss": [], "accuracy": []}

        for epoch in range(epochs):
            total_loss = 0.0
            total_acc = 0.0
            n_batches = 0

            for x, y in dataloader:
                x = x.to(self.device)
                y = y.to(self.device)

                # 教师模型生成软标签
                with torch.no_grad():
                    teacher_logits = self.model(x)
                    soft_labels = F.softmax(teacher_logits / self.temperature, dim=1)

                # 学生模型在温度 T 下训练
                student_logits = self.student(x)
                log_softmax = F.log_softmax(student_logits / self.temperature, dim=1)

                # KL 散度损失 * T^2
                loss = F.kl_div(log_softmax, soft_labels, reduction="batchmean") * (self.temperature ** 2)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    pred = student_logits.argmax(dim=1)
                    acc = (pred == y).float().mean()

                total_loss += loss.item()
                total_acc += acc.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            avg_acc = total_acc / max(n_batches, 1)
            stats["loss"].append(avg_loss)
            stats["accuracy"].append(avg_acc)

            logger.info(
                f"蒸馏 epoch {epoch+1}/{epochs}: "
                f"loss={avg_loss:.4f}, acc={avg_acc:.4f}"
            )

        return stats
