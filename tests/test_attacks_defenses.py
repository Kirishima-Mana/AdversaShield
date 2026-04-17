"""
测试攻击和防御模块（需要 PyTorch）
"""

import pytest
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

pytestmark = pytest.mark.skipif(not HAS_TORCH, reason="需要 PyTorch")


def _create_simple_model(n_classes=10, device="cpu"):
    """创建简单测试模型"""
    from adversashield.models.wrapper import create_simple_cnn
    return create_simple_cnn(n_classes=n_classes, device=device)


def _create_test_data(batch_size=4, n_classes=10, device="cpu"):
    """创建测试数据"""
    from adversashield.utils.data import create_random_data
    x, y = create_random_data(batch_size=batch_size, n_classes=n_classes)
    return x.to(device), y.to(device)


class TestFGSM:
    """FGSM 攻击测试"""

    def test_generate(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        from adversashield.attacks.fgsm import FGSMAttack
        attack = FGSMAttack(wrapper.model, epsilon=0.03)
        x_adv = attack.generate(x, y)
        assert x_adv.shape == x.shape
        assert (x_adv >= 0).all()
        assert (x_adv <= 1).all()

    def test_perturbation_bound(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        from adversashield.attacks.fgsm import FGSMAttack
        attack = FGSMAttack(wrapper.model, epsilon=0.03)
        x_adv = attack.generate(x, y)
        diff = (x_adv - x).abs().max().item()
        assert diff <= 0.03 + 1e-6

    def test_verify(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        from adversashield.attacks.fgsm import FGSMAttack
        attack = FGSMAttack(wrapper.model, epsilon=0.03)
        x_adv = attack.generate(x, y)
        result = attack.verify(x_adv, x, y)
        assert "attack_success_rate" in result
        assert "perturbation_norm" in result
        assert 0 <= result["attack_success_rate"] <= 1


class TestPGD:
    """PGD 攻击测试"""

    def test_generate(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        from adversashield.attacks.pgd import PGDAttack
        attack = PGDAttack(wrapper.model, epsilon=0.03, alpha=0.01, steps=5)
        x_adv = attack.generate(x, y)
        assert x_adv.shape == x.shape
        assert (x_adv >= 0).all()
        assert (x_adv <= 1).all()

    def test_perturbation_bound(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        from adversashield.attacks.pgd import PGDAttack
        attack = PGDAttack(wrapper.model, epsilon=0.03, alpha=0.01, steps=5)
        x_adv = attack.generate(x, y)
        diff = (x_adv - x).abs().max().item()
        assert diff <= 0.03 + 1e-6

    def test_random_start(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        from adversashield.attacks.pgd import PGDAttack
        attack = PGDAttack(wrapper.model, epsilon=0.03, alpha=0.01, steps=5, random_start=True)
        x_adv = attack.generate(x, y)
        assert x_adv.shape == x.shape


class TestDeepFool:
    """DeepFool 攻击测试"""

    def test_generate(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data(batch_size=2)
        from adversashield.attacks.deepfool import DeepFoolAttack
        attack = DeepFoolAttack(wrapper.model, epsilon=0.1, steps=5)
        x_adv = attack.generate(x, y)
        assert x_adv.shape == x.shape
        assert (x_adv >= 0).all()
        assert (x_adv <= 1).all()


class TestAttackRegistry:
    """攻击注册测试"""

    def test_list_attacks(self):
        from adversashield.attacks import list_attacks
        attacks = list_attacks()
        assert "fgsm" in attacks
        assert "pgd" in attacks
        assert "cw" in attacks
        assert "deepfool" in attacks
        assert "boundary" in attacks

    def test_get_attack(self):
        wrapper = _create_simple_model()
        from adversashield.attacks import get_attack
        attack = get_attack("fgsm", model=wrapper.model, epsilon=0.03)
        assert attack.name == "fgsm"

    def test_unknown_attack(self):
        from adversashield.attacks import get_attack
        with pytest.raises(ValueError, match="未知攻击"):
            get_attack("nonexistent")


class TestInputPurification:
    """输入净化防御测试"""

    def test_bit_depth_reduction(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        from adversashield.defenses.purification import InputPurification
        defense = InputPurification(wrapper.model, method="bit_depth", bit_depth=4)
        x_def = defense.defend(x)
        assert x_def.shape == x.shape
        assert (x_def >= 0).all()
        assert (x_def <= 1).all()

    def test_bit_depth_quantization(self):
        wrapper = _create_simple_model()
        x = torch.rand(2, 3, 8, 8)
        from adversashield.defenses.purification import InputPurification
        defense = InputPurification(wrapper.model, method="bit_depth", bit_depth=3)
        x_def = defense.defend(x)
        # 3位 = 8个级别
        unique_vals = torch.unique(x_def)
        assert len(unique_vals) <= 8 + 1  # 允许边界

    def test_evaluate(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        from adversashield.attacks.fgsm import FGSMAttack
        from adversashield.defenses.purification import InputPurification

        attack = FGSMAttack(wrapper.model, epsilon=0.03)
        x_adv = attack.generate(x, y)

        defense = InputPurification(wrapper.model)
        result = defense.evaluate(x_adv, y)
        assert "accuracy_before" in result
        assert "accuracy_after" in result
        assert "defense_success_rate" in result


class TestFeatureSqueezing:
    """特征压缩防御测试"""

    def test_defend(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        from adversashield.defenses.feature_squeeze import FeatureSqueezing
        defense = FeatureSqueezing(wrapper.model, bit_depth=4)
        x_def = defense.defend(x)
        assert x_def.shape == x.shape
        assert (x_def >= 0).all()
        assert (x_def <= 1).all()

    def test_detect(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        from adversashield.defenses.feature_squeeze import FeatureSqueezing
        defense = FeatureSqueezing(wrapper.model, threshold=0.05)
        is_adv, details = defense.detect(x)
        assert is_adv.shape == (x.shape[0],)
        assert "max_diff" in details


class TestDefenseRegistry:
    """防御注册测试"""

    def test_list_defenses(self):
        from adversashield.defenses import list_defenses
        defenses = list_defenses()
        assert "purification" in defenses
        assert "feature_squeeze" in defenses
        assert "adversarial_training" in defenses
        assert "distillation" in defenses

    def test_get_defense(self):
        wrapper = _create_simple_model()
        from adversashield.defenses import get_defense
        defense = get_defense("purification", model=wrapper.model)
        assert defense.name == "purification"

    def test_unknown_defense(self):
        from adversashield.defenses import get_defense
        with pytest.raises(ValueError, match="未知防御"):
            get_defense("nonexistent")


class TestModelWrapper:
    """模型封装测试"""

    def test_create_simple_cnn(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        logits = wrapper(x)
        assert logits.shape == (x.shape[0], 10)

    def test_predict(self):
        wrapper = _create_simple_model()
        x, y = _create_test_data()
        preds = wrapper.predict(x)
        assert preds.shape == (x.shape[0],)

    def test_unknown_model(self):
        from adversashield.models.wrapper import load_model
        with pytest.raises(ValueError, match="未知模型"):
            load_model("nonexistent_model")


class TestEndToEnd:
    """端到端测试"""

    def test_attack_then_defend(self):
        """攻击 → 防御完整流程"""
        wrapper = _create_simple_model()
        x, y = _create_test_data(batch_size=4)

        # FGSM 攻击
        from adversashield.attacks.fgsm import FGSMAttack
        attack = FGSMAttack(wrapper.model, epsilon=0.05)
        x_adv = attack.generate(x, y)

        # 特征压缩防御
        from adversashield.defenses.feature_squeeze import FeatureSqueezing
        defense = FeatureSqueezing(wrapper.model)
        result = defense.evaluate(x_adv, y)

        assert isinstance(result["accuracy_before"], float)
        assert isinstance(result["accuracy_after"], float)
