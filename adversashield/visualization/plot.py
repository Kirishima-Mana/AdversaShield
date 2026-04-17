"""
可视化模块

生成对抗样本对比图、扰动热力图、鲁棒性曲线等。
"""

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")  # 非交互式后端
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from adversashield.utils.logger import logger


def plot_adversarial_comparison(
    x_orig,
    x_adv,
    y_true: int,
    y_pred_orig: int,
    y_pred_adv: int,
    save_path: str = None,
    title: str = "",
):
    """绘制对抗样本对比图

    展示原始图像、扰动图和对抗样本的对比。

    Args:
        x_orig: 原始图像 (C, H, W) tensor 或 ndarray
        x_adv: 对抗样本
        y_true: 真实标签
        y_pred_orig: 原始预测
        y_pred_adv: 对抗预测
        save_path: 保存路径
        title: 标题
    """
    if not HAS_MPL:
        logger.warning("matplotlib 不可用，跳过可视化")
        return

    # 转换为 numpy
    if HAS_TORCH and isinstance(x_orig, torch.Tensor):
        x_orig = x_orig.detach().cpu().numpy()
        x_adv = x_adv.detach().cpu().numpy()

    # (C, H, W) -> (H, W, C)
    if x_orig.shape[0] in (1, 3):
        x_orig = x_orig.transpose(1, 2, 0)
        x_adv = x_adv.transpose(1, 2, 0)

    x_orig = np.clip(x_orig, 0, 1)
    x_adv = np.clip(x_adv, 0, 1)

    # 扰动放大可视化
    perturbation = np.abs(x_adv - x_orig)
    perturbation_scaled = perturbation / max(perturbation.max(), 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(x_orig)
    axes[0].set_title(f"原始 (真={y_true}, 预测={y_pred_orig})")
    axes[0].axis("off")

    axes[1].imshow(perturbation_scaled)
    axes[1].set_title(f"扰动 (×{int(1/max(perturbation.max(), 1e-8))})")
    axes[1].axis("off")

    axes[2].imshow(x_adv)
    axes[2].set_title(f"对抗 (预测={y_pred_adv})")
    axes[2].axis("off")

    if title:
        fig.suptitle(title)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"图像已保存: {save_path}")
    else:
        plt.show()

    plt.close(fig)


def plot_robustness_curve(
    results: dict,
    save_path: str = None,
):
    """绘制鲁棒性曲线

    展示不同攻击在不同扰动强度下的攻击成功率。

    Args:
        results: 基准评测结果（benchmark.run_benchmark 的输出）
        save_path: 保存路径
    """
    if not HAS_MPL:
        logger.warning("matplotlib 不可用，跳过可视化")
        return

    curve_data = results.get("robustness_curve", {})
    if not curve_data:
        logger.warning("无鲁棒性曲线数据")
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    for attack_name, points in curve_data.items():
        epsilons = [p["epsilon"] for p in points]
        asrs = [p["asr"] for p in points]
        ax.plot(epsilons, asrs, marker="o", label=attack_name)

    ax.set_xlabel("Epsilon (扰动强度)")
    ax.set_ylabel("攻击成功率 (ASR)")
    ax.set_title("鲁棒性曲线 — 攻击成功率 vs 扰动强度")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"鲁棒性曲线已保存: {save_path}")
    else:
        plt.show()

    plt.close(fig)


def plot_defense_comparison(
    results: dict,
    save_path: str = None,
):
    """绘制防御效果对比图

    Args:
        results: 基准评测结果
        save_path: 保存路径
    """
    if not HAS_MPL:
        return

    defense_results = results.get("defenses", {})
    if not defense_results:
        return

    names = list(defense_results.keys())
    acc_before = [defense_results[n]["accuracy_before"] for n in names]
    acc_after = [defense_results[n]["accuracy_after"] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, acc_before, width, label="防御前")
    ax.bar(x + width/2, acc_after, width, label="防御后")

    ax.set_ylabel("准确率")
    ax.set_title("防御效果对比")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()

    plt.close(fig)
