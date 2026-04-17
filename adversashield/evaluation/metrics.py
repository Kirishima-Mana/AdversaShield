"""
评测指标模块

提供攻击成功率、鲁棒性曲线等评测指标的计算。
"""

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from adversashield.utils.logger import logger


def attack_success_rate(
    y_pred_adv: np.ndarray,
    y_true: np.ndarray,
    y_pred_orig: np.ndarray = None,
) -> float:
    """计算攻击成功率 (ASR)

    ASR = 对抗样本被错误分类的比例（仅统计原始正确分类的样本）

    Args:
        y_pred_adv: 对抗样本预测标签
        y_true: 真实标签
        y_pred_orig: 原始样本预测标签（None 则假设全部正确）

    Returns:
        攻击成功率
    """
    if y_pred_orig is not None:
        # 仅统计原始正确的样本
        correct_mask = y_pred_orig == y_true
        if correct_mask.sum() == 0:
            return 0.0
        fooled = (y_pred_adv[correct_mask] != y_true[correct_mask]).sum()
        return float(fooled) / int(correct_mask.sum())
    else:
        fooled = (y_pred_adv != y_true).sum()
        return float(fooled) / len(y_true)


def robust_accuracy(
    y_pred_adv: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """计算鲁棒准确率

    在对抗样本上的正确分类比例。

    Args:
        y_pred_adv: 对抗样本预测标签
        y_true: 真实标签

    Returns:
        鲁棒准确率
    """
    return float((y_pred_adv == y_true).mean())


def perturbation_norm(
    x_adv: np.ndarray,
    x_orig: np.ndarray,
    ord: int = np.inf,
) -> float:
    """计算扰动范数

    Args:
        x_adv: 对抗样本
        x_orig: 原始样本
        ord: 范数类型 (np.inf, 2)

    Returns:
        平均扰动范数
    """
    diff = x_adv - x_orig
    if ord == np.inf:
        return float(np.mean(np.max(np.abs(diff), axis=tuple(range(1, diff.ndim)))))
    elif ord == 2:
        return float(np.mean(np.sqrt(np.sum(diff ** 2, axis=tuple(range(1, diff.ndim))))))
    else:
        return float(np.mean(np.sum(np.abs(diff), axis=tuple(range(1, diff.ndim)))))


def defense_effectiveness(
    y_pred_before: np.ndarray,
    y_pred_after: np.ndarray,
    y_true: np.ndarray,
) -> dict:
    """评估防御效果

    Args:
        y_pred_before: 防御前预测
        y_pred_after: 防御后预测
        y_true: 真实标签

    Returns:
        评估指标字典
    """
    fooled_before = y_pred_before != y_true
    fooled_after = y_pred_after != y_true

    # 防御成功：之前被欺骗，防御后正确
    defended = fooled_before & ~fooled_after
    # 防御失败：之前被欺骗，防御后仍被欺骗
    not_defended = fooled_before & fooled_after

    defense_sr = float(defended.sum()) / max(int(fooled_before.sum()), 1)

    return {
        "accuracy_before": float(1 - fooled_before.mean()),
        "accuracy_after": float(1 - fooled_after.mean()),
        "defense_success_rate": defense_sr,
        "n_defended": int(defended.sum()),
        "n_not_defended": int(not_defended.sum()),
    }
