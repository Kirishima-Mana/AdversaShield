"""
对抗训练 — Adversarial Training

在训练过程中加入对抗样本，提升模型鲁棒性。
由 Madry et al. (2018) 系统化提出。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from adversashield.defenses import BaseDefense, register_attack
from adversashield.attacks.pgd import PGDAttack
from adversashield.utils.logger import logger


@register_attack
class AdversarialTraining(BaseDefense):
    """对抗训练防御

    在每个训练批次中，使用 PGD 生成对抗样本，
    然后在对抗样本上计算损失并更新模型。

    论文: Madry et al., "Towards Deep Learning Models Resistant to
    Adversarial Attacks", ICLR 2018
    """

    name = "adversarial_training"

    def __init__(
        self,
        model,
        epsilon: float = 0.03,
        alpha: float = 0.01,
        pgd_steps: int = 7,
        mix_ratio: float = 0.5,
        **kwargs,
    ):
        """初始化对抗训练

        Args:
            model: 目标模型
            epsilon: PGD 扰动上限
            alpha: PGD 步长
            pgd_steps: PGD 步数
            mix_ratio: 对抗样本占比
        """
        super().__init__(model, **kwargs)
        self.epsilon = epsilon
        self.alpha = alpha
        self.pgd_steps = pgd_steps
        self.mix_ratio = mix_ratio
        self._pgd = PGDAttack(
            model, epsilon=epsilon, alpha=alpha, steps=pgd_steps
        )

    def defend(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """对抗训练的推理时防御

        注意：对抗训练主要是训练时防御。
        推理时此方法直接返回原始输入（无额外处理）。

        Args:
            x: 输入图像

        Returns:
            原始输入（对抗训练不修改推理流程）
        """
        return x

    def train_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        criterion=None,
    ) -> dict:
        """执行一步对抗训练

        Args:
            x: 干净样本
            y: 标签
            optimizer: 优化器
            criterion: 损失函数

        Returns:
            训练统计信息
        """
        criterion = criterion or F.cross_entropy
        self.model.train()

        # 生成对抗样本
        x_adv = self._pgd.generate(x, y)

        # 混合干净样本和对抗样本
        n_clean = int(x.shape[0] * (1 - self.mix_ratio))
        x_mixed = torch.cat([x[:n_clean], x_adv[n_clean:]], dim=0)

        # 前向传播
        logits = self.model(x_mixed)
        loss = criterion(logits, y)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            acc = (logits.argmax(dim=1) == y).float().mean()

        return {"loss": loss.item(), "accuracy": acc.item()}

    def train_epoch(
        self,
        dataloader,
        optimizer: torch.optim.Optimizer,
        criterion=None,
    ) -> dict:
        """训练一个 epoch

        Args:
            dataloader: 数据加载器
            optimizer: 优化器
            criterion: 损失函数

        Returns:
            epoch 统计信息
        """
        total_loss = 0.0
        total_acc = 0.0
        n_batches = 0

        for x, y in dataloader:
            x, y = x.to(self.device), y.to(self.device)
            stats = self.train_step(x, y, optimizer, criterion)
            total_loss += stats["loss"]
            total_acc += stats["accuracy"]
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        avg_acc = total_acc / max(n_batches, 1)

        logger.info(f"对抗训练 epoch: loss={avg_loss:.4f}, acc={avg_acc:.4f}")
        return {"loss": avg_loss, "accuracy": avg_acc}
