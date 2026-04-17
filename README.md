# AdversaShield 🛡️

> 针对计算机视觉 (CV) 模型的对抗样本攻击与防御演示库

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📖 项目简介

AdversaShield 是一个面向安全研究与教学的开源工具库，系统演示了针对计算机视觉模型的**对抗样本攻击**与**防御技术**。支持白盒攻击、黑盒攻击及多种防御策略，提供完整的可视化与基准评测框架。

## 🏗️ 架构设计

```mermaid
graph TB
    subgraph 输入层
        IMG[图像数据集] --> MODEL[目标模型]
    end

    subgraph 攻击模块
        FGSM[FGSM] --> ATK[攻击引擎]
        PGD[PGD] --> ATK
        CW[C&W] --> ATK
        DF[DeepFool] --> ATK
        BA[Boundary Attack] --> ATK
    end

    subgraph 防御模块
        AT[对抗训练] --> DEF[防御引擎]
        IP[输入净化] --> DEF
        DD[防御蒸馏] --> DEF
        FD[特征压缩] --> DEF
    end

    subgraph 输出层
        ATK --> EVAL[评测框架]
        DEF --> EVAL
        EVAL --> VIS[可视化]
        EVAL --> RPT[基准报告]
    end

    MODEL --> ATK
    MODEL --> DEF
```

## ⚡ 快速开始

```bash
# 安装
pip install -r requirements.txt

# FGSM 攻击演示
adversashield attack --method fgsm --epsilon 0.03 --model resnet18 --sample 5

# 对抗训练防御
adversashield defend --method adversarial-training --attack pgd --epochs 10

# 基准评测
adversashield benchmark --attacks fgsm,pgd,cw --defenses at,purification

# Docker 运行
docker build -t adversashield .
docker run adversashield benchmark --attacks fgsm,pgd
```

## 🗂️ 项目结构

```
adversashield/
├── adversashield/              # 主包
│   ├── attacks/               # 攻击算法
│   │   ├── fgsm.py           # Fast Gradient Sign Method
│   │   ├── pgd.py            # Projected Gradient Descent
│   │   ├── cw.py             # Carlini-Wagner L2
│   │   ├── deepfool.py       # DeepFool
│   │   └── boundary.py       # Boundary Attack (黑盒)
│   ├── defenses/              # 防御技术
│   │   ├── adversarial_training.py  # 对抗训练
│   │   ├── purification.py         # 输入净化 (JPEG/BitDepth/Quilting)
│   │   ├── distillation.py         # 防御蒸馏
│   │   └── feature_squeeze.py      # 特征压缩
│   ├── models/                # 目标模型
│   │   ├── wrapper.py        # 模型统一封装
│   │   └── zoo.py            # 预训练模型库
│   ├── evaluation/            # 评测框架
│   │   ├── benchmark.py      # 基准评测
│   │   └── metrics.py        # 评测指标
│   ├── visualization/         # 可视化
│   │   └── plot.py           # 攻击效果可视化
│   └── utils/                 # 工具函数
│       ├── data.py           # 数据加载
│       ├── config.py         # 配置管理
│       └── logger.py         # 日志
├── tests/                     # 测试套件
├── config/                    # 配置文件
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 🔪 攻击方法

| 方法 | 类型 | 扰动范数 | 特点 |
|------|------|---------|------|
| FGSM | 白盒 | L∞ | 快速单步攻击 |
| PGD | 白盒 | L∞ | 多步迭代，强基线攻击 |
| C&W | 白盒 | L2 | 优化驱动，高攻击成功率 |
| DeepFool | 白盒 | L2/F/L∞ | 最小扰动攻击 |
| Boundary | 黑盒 | L2 | 无需梯度，决策边界游走 |

## 🛡️ 防御方法

| 方法 | 类型 | 机制 |
|------|------|------|
| 对抗训练 | 训练时 | 在对抗样本上微调模型 |
| 输入净化 | 推理时 | JPEG压缩/位深缩减/拼接 |
| 防御蒸馏 | 训练时 | 软标签知识蒸馏平滑梯度 |
| 特征压缩 | 推理时 | 压缩颜色位深与空间平滑 |

## 📊 评测指标

- **攻击成功率 (ASR)**: 对抗样本导致错误分类的比例
- **扰动范数**: L2/L∞ 扰动量
- **防御后准确率**: 防御后模型在对抗样本上的正确率
- **鲁棒性曲线**: 扰动强度 vs 攻击成功率

## 📄 License

MIT License
