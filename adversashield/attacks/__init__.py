"""
攻击模块基类与工厂

定义统一的攻击接口，所有攻击算法继承 BaseAttack。
"""

from typing import Optional
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from adversashield.utils.logger import logger


class BaseAttack:
    """攻击算法基类

    所有攻击算法必须实现 generate 方法。
    """

    name: str = "base"

    def __init__(self, model, epsilon: float = 0.03, **kwargs):
        """初始化攻击

        Args:
            model: 目标模型（需支持梯度计算）
            epsilon: 扰动上限
        """
        if not HAS_TORCH:
            raise RuntimeError("攻击模块需要 PyTorch，请安装 torch")

        self.model = model
        self.epsilon = epsilon
        self.device = next(model.parameters()).device
        self.model.eval()

    def generate(
        self,
        x: "torch.Tensor",
        y: "torch.Tensor",
        **kwargs,
    ) -> "torch.Tensor":
        """生成对抗样本

        Args:
            x: 原始图像 (B, C, H, W)，范围 [0, 1]
            y: 真实标签 (B,)

        Returns:
            对抗样本 (B, C, H, W)，范围 [0, 1]
        """
        raise NotImplementedError

    def verify(
        self,
        x_adv: "torch.Tensor",
        x_orig: "torch.Tensor",
        y: "torch.Tensor",
        ord: int = np.inf,
    ) -> dict:
        """验证对抗样本

        Args:
            x_adv: 对抗样本
            x_orig: 原始样本
            y: 真实标签
            ord: 扰动范数

        Returns:
            验证结果字典
        """
        with torch.no_grad():
            orig_pred = self.model(x_orig).argmax(dim=1)
            adv_pred = self.model(x_adv).argmax(dim=1)

        perturbation = (x_adv - x_orig).detach().cpu().numpy()

        if ord == np.inf:
            norm = np.max(np.abs(perturbation))
        elif ord == 2:
            norm = np.sqrt(np.mean(perturbation ** 2, axis=(1, 2, 3))).mean()
        else:
            norm = np.mean(np.abs(perturbation))

        success = (adv_pred != y).cpu().numpy()
        orig_correct = (orig_pred == y).cpu().numpy()

        return {
            "attack_success_rate": float(success.mean()),
            "original_accuracy": float(orig_correct.mean()),
            "perturbation_norm": float(norm),
            "n_success": int(success.sum()),
            "n_total": len(y),
        }


# 攻击工厂
ATTACK_REGISTRY = {}


def register_attack(cls):
    """注册攻击算法"""
    ATTACK_REGISTRY[cls.name] = cls
    return cls


def get_attack(name: str, **kwargs) -> BaseAttack:
    """获取攻击算法实例

    Args:
        name: 攻击名称
        **kwargs: 传递给攻击构造函数的参数

    Returns:
        攻击算法实例
    """
    if name not in ATTACK_REGISTRY:
        available = ", ".join(ATTACK_REGISTRY.keys())
        raise ValueError(f"未知攻击: {name}，可用攻击: {available}")
    return ATTACK_REGISTRY[name](**kwargs)


def list_attacks() -> list[str]:
    """列出所有已注册的攻击算法"""
    return list(ATTACK_REGISTRY.keys())


# 自动导入攻击模块以注册它们
try:
    from adversashield.attacks.fgsm import FGSMAttack
    from adversashield.attacks.pgd import PGDAttack
    from adversashield.attacks.cw import CWAttack
    from adversashield.attacks.deepfool import DeepFoolAttack
    from adversashield.attacks.boundary import BoundaryAttack
except ImportError:
    # 如果依赖未安装，跳过导入
    pass
