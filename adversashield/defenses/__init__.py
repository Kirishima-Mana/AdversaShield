"""
防御模块基类与工厂

定义统一的防御接口，所有防御方法继承 BaseDefense。
"""

from typing import Optional

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from adversashield.utils.logger import logger


class BaseDefense:
    """防御方法基类

    所有防御方法必须实现 defend 方法。
    """

    name: str = "base"

    def __init__(self, model, **kwargs):
        """初始化防御

        Args:
            model: 目标模型
        """
        if not HAS_TORCH:
            raise RuntimeError("防御模块需要 PyTorch")
        self.model = model
        self.device = next(model.parameters()).device

    def defend(self, x: "torch.Tensor", **kwargs) -> "torch.Tensor":
        """对输入进行防御处理

        Args:
            x: 输入图像 (B, C, H, W)

        Returns:
            防御处理后的图像
        """
        raise NotImplementedError

    def evaluate(
        self,
        x_adv: "torch.Tensor",
        y: "torch.Tensor",
    ) -> dict:
        """评估防御效果

        Args:
            x_adv: 对抗样本
            y: 真实标签

        Returns:
            评估结果
        """
        with torch.no_grad():
            # 无防御时
            pred_no_def = self.model(x_adv).argmax(dim=1)
            # 有防御时
            x_def = self.defend(x_adv)
            pred_def = self.model(x_def).argmax(dim=1)

        fooled_no_def = (pred_no_def != y).cpu().numpy()
        fooled_def = (pred_def != y).cpu().numpy()

        return {
            "accuracy_before": float(1 - fooled_no_def.mean()),
            "accuracy_after": float(1 - fooled_def.mean()),
            "defense_success_rate": float((fooled_no_def & ~fooled_def).sum() / max(fooled_no_def.sum(), 1)),
        }


# 防御工厂
DEFENSE_REGISTRY = {}


def register_attack(cls):
    """注册防御方法（保持与攻击模块接口一致）"""
    DEFENSE_REGISTRY[cls.name] = cls
    return cls


def get_defense(name: str, **kwargs) -> BaseDefense:
    """获取防御方法实例"""
    if name not in DEFENSE_REGISTRY:
        available = ", ".join(DEFENSE_REGISTRY.keys())
        raise ValueError(f"未知防御: {name}，可用防御: {available}")
    return DEFENSE_REGISTRY[name](**kwargs)


def list_defenses() -> list[str]:
    """列出所有已注册的防御方法"""
    return list(DEFENSE_REGISTRY.keys())


# 自动导入防御模块以注册它们
try:
    from adversashield.defenses.adversarial_training import AdversarialTraining
    from adversashield.defenses.distillation import DefensiveDistillation
    from adversashield.defenses.purification import InputPurification
    from adversashield.defenses.feature_squeeze import FeatureSqueezing
except ImportError:
    # 如果依赖未安装，跳过导入
    pass
