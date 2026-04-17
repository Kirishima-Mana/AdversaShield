"""
测试配置管理
"""

import pytest
from adversashield.utils.config import (
    AttackConfig,
    DefenseConfig,
    EvalConfig,
    AdversaShieldConfig,
)


class TestConfigs:
    """配置类测试"""

    def test_attack_config_defaults(self):
        cfg = AttackConfig()
        assert cfg.default_epsilon == 0.03
        assert cfg.pgd_steps == 40
        assert cfg.cw_c == 1.0
        assert cfg.deepfool_steps == 50
        assert cfg.boundary_steps == 500

    def test_defense_config_defaults(self):
        cfg = DefenseConfig()
        assert cfg.at_epsilon == 0.03
        assert cfg.purification_method == "bit_depth"
        assert cfg.purification_bit_depth == 5
        assert cfg.distillation_temperature == 30.0
        assert cfg.feature_squeeze_bit_depth == 4

    def test_eval_config_defaults(self):
        cfg = EvalConfig()
        assert cfg.n_samples == 100
        assert cfg.batch_size == 32
        assert 0.03 in cfg.epsilons

    def test_full_config(self):
        cfg = AdversaShieldConfig()
        assert isinstance(cfg.attack, AttackConfig)
        assert isinstance(cfg.defense, DefenseConfig)
        assert isinstance(cfg.eval, EvalConfig)
