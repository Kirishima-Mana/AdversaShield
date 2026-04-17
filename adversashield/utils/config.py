"""
配置管理

基于 dataclass 的配置类，支持 INI 文件加载。
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AttackConfig:
    """攻击配置"""
    default_epsilon: float = 0.03
    pgd_alpha: float = 0.01
    pgd_steps: int = 40
    cw_c: float = 1.0
    cw_steps: int = 100
    deepfool_steps: int = 50
    boundary_steps: int = 500


@dataclass
class DefenseConfig:
    """防御配置"""
    at_epsilon: float = 0.03
    at_pgd_steps: int = 7
    at_mix_ratio: float = 0.5
    purification_method: str = "bit_depth"
    purification_bit_depth: int = 5
    distillation_temperature: float = 30.0
    feature_squeeze_bit_depth: int = 4


@dataclass
class EvalConfig:
    """评测配置"""
    epsilons: list = field(default_factory=lambda: [0.01, 0.03, 0.05, 0.1])
    n_samples: int = 100
    batch_size: int = 32


@dataclass
class AdversaShieldConfig:
    """AdversaShield 总配置"""
    attack: AttackConfig = field(default_factory=AttackConfig)
    defense: DefenseConfig = field(default_factory=DefenseConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
