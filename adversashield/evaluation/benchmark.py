"""
基准评测框架

对多种攻击和防御方法进行系统化评测，
生成鲁棒性曲线和对比报告。
"""

from typing import Optional
import time

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from adversashield.attacks import get_attack, list_attacks
from adversashield.defenses import get_defense, list_defenses
from adversashield.evaluation.metrics import (
    attack_success_rate,
    robust_accuracy,
    perturbation_norm,
    defense_effectiveness,
)
from adversashield.utils.logger import logger


class Benchmark:
    """基准评测框架"""

    def __init__(self, model, device: str = "cpu"):
        """初始化

        Args:
            model: 目标模型
            device: 计算设备
        """
        self.model = model
        self.device = device

    def evaluate_attack(
        self,
        attack_name: str,
        x: "torch.Tensor",
        y: "torch.Tensor",
        epsilon: float = 0.03,
        **attack_kwargs,
    ) -> dict:
        """评测单个攻击方法

        Args:
            attack_name: 攻击名称
            x: 原始图像
            y: 真实标签
            epsilon: 扰动上限
            **attack_kwargs: 攻击参数

        Returns:
            评测结果
        """
        attack = get_attack(
            attack_name,
            model=self.model,
            epsilon=epsilon,
            **attack_kwargs,
        )

        start = time.time()
        x_adv = attack.generate(x, y)
        elapsed = time.time() - start

        result = attack.verify(x_adv, x, y)
        result["time"] = elapsed
        result["attack"] = attack_name
        result["epsilon"] = epsilon

        # 计算额外指标
        x_adv_np = x_adv.detach().cpu().numpy()
        x_np = x.detach().cpu().numpy()
        result["l2_norm"] = perturbation_norm(x_adv_np, x_np, ord=2)
        result["linf_norm"] = perturbation_norm(x_adv_np, x_np, ord=np.inf)

        logger.info(
            f"攻击评测 [{attack_name}]: "
            f"ASR={result['attack_success_rate']:.2%}, "
            f"L∞={result['linf_norm']:.4f}, "
            f"耗时={elapsed:.2f}s"
        )
        return result

    def evaluate_defense(
        self,
        defense_name: str,
        x_adv: "torch.Tensor",
        y: "torch.Tensor",
        **defense_kwargs,
    ) -> dict:
        """评测单个防御方法

        Args:
            defense_name: 防御名称
            x_adv: 对抗样本
            y: 真实标签
            **defense_kwargs: 防御参数

        Returns:
            评测结果
        """
        defense = get_defense(
            defense_name,
            model=self.model,
            **defense_kwargs,
        )

        start = time.time()
        result = defense.evaluate(x_adv, y)
        elapsed = time.time() - start
        result["time"] = elapsed
        result["defense"] = defense_name

        logger.info(
            f"防御评测 [{defense_name}]: "
            f"Acc前={result['accuracy_before']:.2%}, "
            f"Acc后={result['accuracy_after']:.2%}, "
            f"防御成功率={result['defense_success_rate']:.2%}"
        )
        return result

    def run_benchmark(
        self,
        x: "torch.Tensor",
        y: "torch.Tensor",
        attacks: list[str] = None,
        defenses: list[str] = None,
        epsilons: list[float] = None,
    ) -> dict:
        """运行完整基准评测

        Args:
            x: 原始图像
            y: 真实标签
            attacks: 要评测的攻击列表
            defenses: 要评测的防御列表
            epsilons: 扰动强度列表

        Returns:
            完整评测结果
        """
        attacks = attacks or list_attacks()
        defenses = defenses or list_defenses()
        epsilons = epsilons or [0.01, 0.03, 0.05, 0.1]

        results = {
            "attacks": {},
            "defenses": {},
            "robustness_curve": {},
        }

        # 评测攻击
        for attack_name in attacks:
            results["attacks"][attack_name] = {}
            results["robustness_curve"][attack_name] = []

            for eps in epsilons:
                try:
                    r = self.evaluate_attack(attack_name, x, y, epsilon=eps)
                    results["attacks"][attack_name][f"eps_{eps}"] = r
                    results["robustness_curve"][attack_name].append(
                        {"epsilon": eps, "asr": r["attack_success_rate"]}
                    )
                except Exception as e:
                    logger.warning(f"攻击 {attack_name} (ε={eps}) 失败: {e}")

        # 生成对抗样本后评测防御
        for attack_name in attacks:
            try:
                attack = get_attack(
                    attack_name, model=self.model, epsilon=0.03
                )
                x_adv = attack.generate(x, y)

                for defense_name in defenses:
                    key = f"{attack_name}_vs_{defense_name}"
                    try:
                        r = self.evaluate_defense(defense_name, x_adv, y)
                        results["defenses"][key] = r
                    except Exception as e:
                        logger.warning(f"防御 {defense_name} vs {attack_name} 失败: {e}")
            except Exception as e:
                logger.warning(f"跳过 {attack_name} 防御评测: {e}")

        return results
