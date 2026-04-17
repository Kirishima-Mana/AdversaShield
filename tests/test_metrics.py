"""
测试评测指标（不依赖 PyTorch）
"""

import pytest
import numpy as np
from adversashield.evaluation.metrics import (
    attack_success_rate,
    robust_accuracy,
    perturbation_norm,
    defense_effectiveness,
)


class TestAttackSuccessRate:
    """攻击成功率测试"""

    def test_all_fooled(self):
        """全部被欺骗"""
        asr = attack_success_rate(
            y_pred_adv=np.array([1, 2, 3, 4]),
            y_true=np.array([0, 0, 0, 0]),
        )
        assert asr == 1.0

    def test_none_fooled(self):
        """没有被欺骗"""
        asr = attack_success_rate(
            y_pred_adv=np.array([0, 1, 2, 3]),
            y_true=np.array([0, 1, 2, 3]),
        )
        assert asr == 0.0

    def test_partial(self):
        """部分被欺骗"""
        asr = attack_success_rate(
            y_pred_adv=np.array([1, 1, 2, 3]),
            y_true=np.array([0, 1, 2, 3]),
        )
        assert asr == 0.25

    def test_with_orig_pred(self):
        """带原始预测"""
        asr = attack_success_rate(
            y_pred_adv=np.array([1, 0, 2, 4]),
            y_true=np.array([0, 1, 2, 3]),
            y_pred_orig=np.array([0, 0, 2, 3]),  # 样本1原始就错
        )
        # 仅统计原始正确的样本(0,2,3)：0被攻击成功，2/3未受影响
        # 正确样本: 索引0,2,3 → 对抗预测: 1,2,4 → 真实: 0,2,3
        # 索引0: 1≠0 → 攻击成功; 索引2: 2=2 → 失败; 索引3: 4≠3 → 成功
        # ASR = 2/3
        assert asr == pytest.approx(2/3, rel=1e-5)

    def test_all_orig_wrong(self):
        """原始全部错误"""
        asr = attack_success_rate(
            y_pred_adv=np.array([1, 2, 3]),
            y_true=np.array([0, 0, 0]),
            y_pred_orig=np.array([1, 2, 3]),  # 全部错误
        )
        assert asr == 0.0


class TestRobustAccuracy:
    """鲁棒准确率测试"""

    def test_all_correct(self):
        ra = robust_accuracy(np.array([0, 1, 2]), np.array([0, 1, 2]))
        assert ra == 1.0

    def test_all_wrong(self):
        ra = robust_accuracy(np.array([1, 2, 0]), np.array([0, 1, 2]))
        assert ra == 0.0

    def test_partial(self):
        ra = robust_accuracy(np.array([0, 2, 2]), np.array([0, 1, 2]))
        assert ra == pytest.approx(2/3, rel=1e-5)


class TestPerturbationNorm:
    """扰动范数测试"""

    def test_linf(self):
        x_orig = np.array([[0.5, 0.5]])
        x_adv = np.array([[0.53, 0.48]])
        norm = perturbation_norm(x_adv, x_orig, ord=np.inf)
        assert norm == pytest.approx(0.03, rel=1e-5)

    def test_l2(self):
        x_orig = np.array([[0.0, 0.0]])
        x_adv = np.array([[3.0, 4.0]])
        norm = perturbation_norm(x_adv, x_orig, ord=2)
        assert norm == pytest.approx(5.0, rel=1e-5)

    def test_zero_perturbation(self):
        x = np.array([[0.5, 0.5]])
        norm = perturbation_norm(x, x, ord=np.inf)
        assert norm == 0.0


class TestDefenseEffectiveness:
    """防御效果评估测试"""

    def test_full_defense(self):
        """防御全部成功"""
        result = defense_effectiveness(
            y_pred_before=np.array([1, 2, 3]),
            y_pred_after=np.array([0, 1, 2]),
            y_true=np.array([0, 1, 2]),
        )
        assert result["defense_success_rate"] == 1.0
        assert result["accuracy_after"] == 1.0

    def test_no_defense(self):
        """防御无效"""
        result = defense_effectiveness(
            y_pred_before=np.array([1, 2, 3]),
            y_pred_after=np.array([1, 2, 3]),
            y_true=np.array([0, 1, 2]),
        )
        assert result["defense_success_rate"] == 0.0

    def test_partial_defense(self):
        """部分防御成功"""
        result = defense_effectiveness(
            y_pred_before=np.array([1, 2, 3]),  # 全部错误
            y_pred_after=np.array([0, 2, 1]),   # 第1个恢复，后2个仍错
            y_true=np.array([0, 1, 2]),
        )
        # 防御成功率: 1/3
        assert result["defense_success_rate"] == pytest.approx(1/3, rel=1e-5)
