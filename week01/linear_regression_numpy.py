import argparse
import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
# 把 Matplotlib/fontconfig 缓存放在项目目录里，避免系统缓存目录不可写时产生噪声。
(SCRIPT_DIR / ".mplconfig").mkdir(exist_ok=True)
(SCRIPT_DIR / ".cache").mkdir(exist_ok=True)
(SCRIPT_DIR / ".cache" / "fontconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(SCRIPT_DIR / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(SCRIPT_DIR / ".cache"))

import matplotlib.pyplot as plt
import numpy as np


def make_regression_data(n_samples=300, noise=0.7, seed=42):
    """生成一个可控的线性回归数据集：y = 3x - 1.2 + noise。"""
    rng = np.random.default_rng(seed)
    # normal 生成高斯分布，默认均值 loc 为0，方差 scale 为1
    x = rng.normal(size=(n_samples, 1))
    true_w = np.array([[3.0]])
    true_b = -1.2
    y = x @ true_w + true_b + rng.normal(scale=noise, size=(n_samples, 1))
    return x, y, true_w, true_b


def train_val_split(x, y, val_ratio=0.25, seed=42):
    """随机切分训练集和验证集；验证集只用于观察泛化表现，不参与参数更新。"""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(x))
    val_size = int(len(x) * val_ratio)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def mse_loss(pred, target):
    """均方误差。前面的 0.5 可以让梯度里的 2 抵消掉，公式更干净。"""
    return 0.5 * np.mean((pred - target) ** 2)


def train(x_train, y_train, x_val, y_val, learning_rate, epochs):
    n_features = x_train.shape[1]

    # 从最简单的初始化开始：权重和偏置都设为 0。
    w = np.zeros((n_features, 1))
    b = 0.0
    history = {"train_loss": [], "val_loss": []}

    # 先记录初始化状态。此时模型还没有学习，epoch=0 才有明确含义。
    history["train_loss"].append(mse_loss(x_train @ w + b, y_train))
    history["val_loss"].append(mse_loss(x_val @ w + b, y_val))

    for _ in range(epochs):
        # 1. forward：用当前参数做预测。
        pred = x_train @ w + b
        error = pred - y_train

        # 2. backward：MSE 对 w 和 b 的梯度。
        # loss = 0.5 * mean((Xw + b - y)^2)
        # dloss/dw = X.T @ error / n
        # dloss/db = mean(error)
        grad_w = x_train.T @ error / len(x_train)
        grad_b = float(np.mean(error))

        # 3. update：沿负梯度方向更新参数。
        w -= learning_rate * grad_w
        b -= learning_rate * grad_b

        # 4. record：训练集 loss 看优化效果，验证集 loss 看泛化趋势。
        history["train_loss"].append(mse_loss(x_train @ w + b, y_train))
        history["val_loss"].append(mse_loss(x_val @ w + b, y_val))

    return w, b, history


def plot_results(x_train, y_train, x_val, y_val, w, b, history, output_dir):
    """保存两张图：loss 曲线和学到的直线。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(len(history["train_loss"]))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="train loss")
    plt.plot(epochs, history["val_loss"], label="validation loss")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss")
    plt.title("Linear Regression Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "linear_regression_loss.png", dpi=160)
    plt.close()

    x_line = np.linspace(
        min(x_train.min(), x_val.min()),
        max(x_train.max(), x_val.max()),
        100,
    ).reshape(-1, 1)
    y_line = x_line @ w + b

    plt.figure(figsize=(8, 5))
    plt.scatter(x_train[:, 0], y_train[:, 0], s=16, alpha=0.65, label="train")
    plt.scatter(x_val[:, 0], y_val[:, 0], s=20, alpha=0.8, label="validation")
    plt.plot(x_line[:, 0], y_line[:, 0], color="black", label="learned line")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Learned Linear Function")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "linear_regression_fit.png", dpi=160)
    plt.close()


def main():
    # 命令行参数让你可以直接实验不同学习率、训练轮数和噪声强度。
    parser = argparse.ArgumentParser(description="Linear regression with NumPy.")
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.7)
    args = parser.parse_args()

    x, y, true_w, true_b = make_regression_data(noise=args.noise, seed=args.seed)
    x_train, y_train, x_val, y_val = train_val_split(x, y, seed=args.seed)
    w, b, history = train(
        x_train,
        y_train,
        x_val,
        y_val,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
    )

    output_dir = SCRIPT_DIR / "outputs"
    plot_results(x_train, y_train, x_val, y_val, w, b, history, output_dir)

    print("Linear regression finished")
    print(f"true_w={true_w.ravel()[0]:.4f}, learned_w={w.ravel()[0]:.4f}")
    print(f"true_b={true_b:.4f}, learned_b={b:.4f}")
    print(f"train_loss={history['train_loss'][-1]:.6f}")
    print(f"val_loss={history['val_loss'][-1]:.6f}")
    print(f"plots_saved_to={output_dir}")


if __name__ == "__main__":
    main()
