import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
(SCRIPT_DIR / ".mplconfig").mkdir(exist_ok=True)
(SCRIPT_DIR / ".cache" / "fontconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(SCRIPT_DIR / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(SCRIPT_DIR / ".cache"))

import matplotlib.pyplot as plt

from linear_regression_numpy import make_regression_data
from linear_regression_numpy import mse_loss
from linear_regression_numpy import train as train_linear
from linear_regression_numpy import train_val_split as split_regression
from logistic_regression_numpy import make_classification_data
from logistic_regression_numpy import standardize
from logistic_regression_numpy import train as train_logistic
from logistic_regression_numpy import train_val_split as split_classification


OUTPUT_DIR = SCRIPT_DIR / "outputs" / "experiments"
RESULT_PATH = SCRIPT_DIR / "experiment_results.md"


def save_loss_curve(history, title, filename, ylabel):
    """保存单组实验的 train/validation loss 曲线。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(len(history["train_loss"]))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="train loss")
    plt.plot(epochs, history["val_loss"], label="validation loss")
    plt.xlabel("epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=160)
    plt.close()


def run_linear_experiment(name, learning_rate, epochs):
    """运行一组线性回归实验，并返回结果表需要的指标。"""
    x, y, _, _ = make_regression_data(seed=42)
    x_train, y_train, x_val, y_val = split_regression(x, y, seed=42)
    w, b, history = train_linear(
        x_train,
        y_train,
        x_val,
        y_val,
        learning_rate=learning_rate,
        epochs=epochs,
    )

    save_loss_curve(
        history,
        title=f"Linear Regression Loss ({name})",
        filename=f"{name}_loss.png",
        ylabel="MSE loss",
    )

    return {
        "model": "线性回归",
        "learning_rate": learning_rate,
        "reg": "-",
        "train_loss": mse_loss(x_train @ w + b, y_train),
        "val_loss": mse_loss(x_val @ w + b, y_val),
        "train_acc": "-",
        "val_acc": "-",
    }


def run_logistic_experiment(name, learning_rate, reg, epochs):
    """运行一组逻辑回归实验，并返回结果表需要的指标。"""
    x, y = make_classification_data(seed=42)
    x_train, y_train, x_val, y_val = split_classification(x, y, seed=42)
    x_train, x_val, _, _ = standardize(x_train, x_val)
    _, _, history = train_logistic(
        x_train,
        y_train,
        x_val,
        y_val,
        learning_rate=learning_rate,
        epochs=epochs,
        reg=reg,
    )

    save_loss_curve(
        history,
        title=f"Logistic Regression Loss ({name})",
        filename=f"{name}_loss.png",
        ylabel="BCE loss",
    )

    return {
        "model": "逻辑回归",
        "learning_rate": learning_rate,
        "reg": reg,
        "train_loss": history["train_loss"][-1],
        "val_loss": history["val_loss"][-1],
        "train_acc": history["train_acc"][-1],
        "val_acc": history["val_acc"][-1],
    }


def describe_result(row):
    """根据关键指标写一句实验现象，帮助后续复盘。"""
    model = row["model"]
    lr = float(row["learning_rate"])
    reg = row["reg"]

    if model == "线性回归":
        if lr <= 0.001:
            return "学习率太小，loss 下降慢，300 轮后仍未充分收敛。"
        if lr >= 0.3:
            return "学习率较大但仍稳定，收敛更快，最终 loss 与合适学习率接近。"
        return "学习率合适，训练和验证 loss 都稳定下降。"

    if lr <= 0.001:
        return "学习率太小，准确率已经较高，但 BCE loss 下降较慢。"
    if float(reg) >= 0.1:
        return "强正则压低权重大小，准确率保持较高，但 loss 略高。"
    return "数据线性可分，第一次更新后准确率迅速升高并保持稳定。"


def format_value(value):
    if value == "-":
        return value
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown(rows):
    lines = [
        "# 第 1 周实验结果",
        "",
        "本文件由 `week01/run_experiments.py` 生成，记录 6 组实验的最终指标和现象。",
        "",
        "## 实验结果表",
        "",
        "| 模型 | 学习率 | 正则化 | 训练 loss | 验证 loss | 训练 accuracy | 验证 accuracy | 现象 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["model"],
                    format_value(row["learning_rate"]),
                    format_value(row["reg"]),
                    format_value(row["train_loss"]),
                    format_value(row["val_loss"]),
                    format_value(row["train_acc"]),
                    format_value(row["val_acc"]),
                    describe_result(row),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Loss 曲线文件",
            "",
            "- `outputs/experiments/linear_lr_0_001_loss.png`",
            "- `outputs/experiments/linear_lr_0_03_loss.png`",
            "- `outputs/experiments/linear_lr_0_3_loss.png`",
            "- `outputs/experiments/logistic_lr_0_001_reg_0_001_loss.png`",
            "- `outputs/experiments/logistic_lr_0_1_reg_0_001_loss.png`",
            "- `outputs/experiments/logistic_lr_0_1_reg_0_1_loss.png`",
            "",
            "## 复盘要点",
            "",
            "- 线性回归中，学习率越小，收敛越慢；学习率合适时，训练 loss 和验证 loss 会一起下降。",
            "- 逻辑回归中，初始化状态下所有样本概率都是 0.5；由于代码按 `>= 0.5` 判为类别 1，所以初始准确率取决于类别 1 的占比。",
            "- 这个二分类数据集比较容易线性分开，因此第一次参数更新后 accuracy 就会明显升高。",
            "- 正则化会惩罚过大的权重。正则化太强时，模型会被限制得更保守，loss 可能变高。",
        ]
    )

    RESULT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    experiments = [
        run_linear_experiment("linear_lr_0_001", learning_rate=0.001, epochs=300),
        run_linear_experiment("linear_lr_0_03", learning_rate=0.03, epochs=300),
        run_linear_experiment("linear_lr_0_3", learning_rate=0.3, epochs=300),
        run_logistic_experiment(
            "logistic_lr_0_001_reg_0_001",
            learning_rate=0.001,
            reg=0.001,
            epochs=500,
        ),
        run_logistic_experiment(
            "logistic_lr_0_1_reg_0_001",
            learning_rate=0.1,
            reg=0.001,
            epochs=500,
        ),
        run_logistic_experiment(
            "logistic_lr_0_1_reg_0_1",
            learning_rate=0.1,
            reg=0.1,
            epochs=500,
        ),
    ]
    write_markdown(experiments)

    print(f"Saved experiment results to {RESULT_PATH}")
    print(f"Saved loss curves to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
