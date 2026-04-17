"""
AdversaShield 命令行界面

提供 attack / defend / benchmark / info 子命令。
"""

import json
import sys
from pathlib import Path

import click

from adversashield import __version__
from adversashield.utils.logger import logger

# 延迟导入（避免无 torch 时 CLI 崩溃）
def _check_torch():
    try:
        import torch
        return True
    except ImportError:
        click.echo("❌ 此命令需要 PyTorch，请运行: pip install torch torchvision")
        return False


@click.group()
@click.version_option(version=__version__, prog_name="AdversaShield")
def cli():
    """🛡️ AdversaShield — CV 对抗样本攻击与防御演示库"""
    pass


@cli.command()
@click.option("--method", "-m", default="fgsm", help="攻击方法")
@click.option("--epsilon", "-e", type=float, default=0.03, help="扰动上限")
@click.option("--model", default="simple_cnn", help="目标模型")
@click.option("--sample", "-n", type=int, default=5, help="样本数")
@click.option("--output", "-o", type=click.Path(), help="输出目录")
def attack(method, epsilon, model, sample, output):
    """运行对抗攻击演示"""
    if not _check_torch():
        return

    import torch
    from adversashield.attacks import get_attack
    from adversashield.models.wrapper import create_simple_cnn, load_model
    from adversashield.utils.data import create_random_data
    from adversashield.visualization.plot import plot_adversarial_comparison

    click.echo(f"\n🛡️ AdversaShield — 攻击演示\n")
    click.echo(f"  方法: {method}")
    click.echo(f"  扰动: ε={epsilon}")
    click.echo(f"  模型: {model}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 加载模型
    if model == "simple_cnn":
        wrapper = create_simple_cnn(n_classes=10, device=device)
    else:
        try:
            wrapper = load_model(model, device=device)
        except Exception as e:
            click.echo(f"  ❌ 加载模型失败: {e}")
            return

    # 创建测试数据
    x, y = create_random_data(batch_size=sample, n_classes=wrapper.n_classes)
    x, y = x.to(device), y.to(device)

    # 运行攻击
    try:
        attacker = get_attack(method, model=wrapper.model, epsilon=epsilon)
    except ValueError as e:
        click.echo(f"  ❌ {e}")
        return

    click.echo(f"\n  ⚡ 生成对抗样本...")
    x_adv = attacker.generate(x, y)

    # 验证
    result = attacker.verify(x_adv, x, y)
    click.echo(f"\n  📊 结果:")
    click.echo(f"    攻击成功率: {result['attack_success_rate']:.1%}")
    click.echo(f"    扰动 L∞ 范数: {result['perturbation_norm']:.6f}")
    click.echo(f"    成功/总数: {result['n_success']}/{result['n_total']}")

    # 可视化
    if output:
        output_dir = Path(output)
        output_dir.mkdir(parents=True, exist_ok=True)

        with torch.no_grad():
            pred_orig = wrapper.model(x).argmax(dim=1)
            pred_adv = wrapper.model(x_adv).argmax(dim=1)

        for i in range(min(sample, 5)):
            plot_adversarial_comparison(
                x[i], x_adv[i],
                y_true=y[i].item(),
                y_pred_orig=pred_orig[i].item(),
                y_pred_adv=pred_adv[i].item(),
                save_path=str(output_dir / f"{method}_sample_{i}.png"),
                title=f"{method.upper()} Attack (ε={epsilon})",
            )
        click.echo(f"\n  📁 可视化已保存到: {output_dir}")


@cli.command()
@click.option("--method", "-m", default="purification", help="防御方法")
@click.option("--attack", "-a", default="fgsm", help="对抗攻击类型")
@click.option("--epsilon", "-e", type=float, default=0.03, help="攻击扰动")
@click.option("--sample", "-n", type=int, default=5, help="样本数")
def defend(method, attack, epsilon, sample):
    """运行防御演示"""
    if not _check_torch():
        return

    import torch
    from adversashield.attacks import get_attack
    from adversashield.defenses import get_defense
    from adversashield.models.wrapper import create_simple_cnn
    from adversashield.utils.data import create_random_data

    click.echo(f"\n🛡️ AdversaShield — 防御演示\n")
    click.echo(f"  防御: {method}")
    click.echo(f"  攻击: {attack} (ε={epsilon})")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper = create_simple_cnn(n_classes=10, device=device)

    x, y = create_random_data(batch_size=sample, n_classes=10)
    x, y = x.to(device), y.to(device)

    # 生成对抗样本
    attacker = get_attack(attack, model=wrapper.model, epsilon=epsilon)
    x_adv = attacker.generate(x, y)

    # 应用防御
    try:
        defender = get_defense(method, model=wrapper.model)
    except ValueError as e:
        click.echo(f"  ❌ {e}")
        return

    result = defender.evaluate(x_adv, y)
    click.echo(f"\n  📊 防御结果:")
    click.echo(f"    防御前准确率: {result['accuracy_before']:.1%}")
    click.echo(f"    防御后准确率: {result['accuracy_after']:.1%}")
    click.echo(f"    防御成功率: {result['defense_success_rate']:.1%}")


@cli.command()
@click.option("--attacks", "-a", default="fgsm,pgd", help="攻击方法（逗号分隔）")
@click.option("--defenses", "-d", default="purification,feature_squeeze", help="防御方法（逗号分隔）")
@click.option("--sample", "-n", type=int, default=20, help="样本数")
@click.option("--output", "-o", type=click.Path(), help="结果输出路径（JSON）")
def benchmark(attacks, defenses, sample, output):
    """运行基准评测"""
    if not _check_torch():
        return

    import torch
    from adversashield.evaluation.benchmark import Benchmark
    from adversashield.models.wrapper import create_simple_cnn
    from adversashield.utils.data import create_random_data

    attack_list = [a.strip() for a in attacks.split(",")]
    defense_list = [d.strip() for d in defenses.split(",")]

    click.echo(f"\n🛡️ AdversaShield — 基准评测\n")
    click.echo(f"  攻击: {attack_list}")
    click.echo(f"  防御: {defense_list}")
    click.echo(f"  样本数: {sample}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper = create_simple_cnn(n_classes=10, device=device)

    x, y = create_random_data(batch_size=sample, n_classes=10)
    x, y = x.to(device), y.to(device)

    bm = Benchmark(model=wrapper.model, device=device)
    results = bm.run_benchmark(x, y, attacks=attack_list, defenses=defense_list)

    # 显示结果摘要
    click.echo(f"\n  📊 攻击结果:")
    for atk_name, eps_results in results.get("attacks", {}).items():
        for eps_key, r in eps_results.items():
            click.echo(f"    {atk_name} ({eps_key}): ASR={r['attack_success_rate']:.1%}")

    if results.get("defenses"):
        click.echo(f"\n  🛡️ 防御结果:")
        for key, r in results["defenses"].items():
            click.echo(f"    {key}: Acc {r['accuracy_before']:.1%} → {r['accuracy_after']:.1%}")

    if output:
        # 序列化结果
        serializable = json.dumps(results, default=str, indent=2, ensure_ascii=False)
        Path(output).write_text(serializable, encoding="utf-8")
        click.echo(f"\n  📁 结果已保存: {output}")


@cli.command()
def info():
    """显示系统信息"""
    click.echo(f"\n🛡️ AdversaShield v{__version__}\n")

    deps = [
        ("PyTorch", "torch"),
        ("TorchVision", "torchvision"),
        ("NumPy", "numpy"),
        ("Matplotlib", "matplotlib"),
        ("Rich", "rich"),
        ("Click", "click"),
    ]

    click.echo("📦 依赖检测:")
    for name, module in deps:
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", "已安装")
            click.echo(f"  ✅ {name}: {version}")
        except ImportError:
            click.echo(f"  ❌ {name}: 未安装")

    click.echo("\n🔪 攻击方法:")
    try:
        from adversashield.attacks import list_attacks
        for name in list_attacks():
            click.echo(f"  • {name}")
    except Exception:
        click.echo("  (需要 PyTorch)")

    click.echo("\n🛡️ 防御方法:")
    try:
        from adversashield.defenses import list_defenses
        for name in list_defenses():
            click.echo(f"  • {name}")
    except Exception:
        click.echo("  (需要 PyTorch)")


def main():
    cli()


if __name__ == "__main__":
    main()
