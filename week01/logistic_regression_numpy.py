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


def make_classification_data(n_samples=400, seed=42):
    """生成一个二维二分类数据集，两个类别大致线性可分。"""
    rng = np.random.default_rng(seed)
    half = n_samples // 2

    class_0 = rng.normal(loc=(-1.5, -1.0), scale=0.9, size=(half, 2))
    class_1 = rng.normal(loc=(1.5, 1.0), scale=0.9, size=(n_samples - half, 2))

    x = np.vstack([class_0, class_1])
    y = np.vstack([np.zeros((half, 1)), np.ones((n_samples - half, 1))])
    # permutation 生成一个从 0 到 n_samples - 1 的随机打乱后的索引数组。
    indices = rng.permutation(n_samples)
    return x[indices], y[indices]


def train_val_split(x, y, val_ratio=0.25, seed=42):
    """随机切分训练集和验证集；验证集不参与参数更新。"""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(x))
    val_size = int(len(x) * val_ratio)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def standardize(train_x, val_x):
    """用训练集的均值和方差标准化特征，避免验证集信息泄漏到训练过程。"""
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True) + 1e-8
    return (train_x - mean) / std, (val_x - mean) / std, mean, std


def sigmoid(z):
    """数值稳定版 sigmoid，把任意实数映射到 0 到 1 之间。"""
    out = np.empty_like(z, dtype=np.float64)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def binary_cross_entropy(probs, target):
    """二分类交叉熵：正确类别概率越低，惩罚越大。"""
    eps = 1e-8
    probs = np.clip(probs, eps, 1.0 - eps)
    return -np.mean(target * np.log(probs) + (1.0 - target) * np.log(1.0 - probs))


def accuracy(probs, target):
    """把概率按 0.5 阈值转成类别，再计算预测正确比例。"""
    pred = (probs >= 0.5).astype(np.float64)
    return float(np.mean(pred == target))


def evaluate(x, y, w, b, reg):
    """计算 loss 和 accuracy；loss 中包含 L2 正则项。"""
    probs = sigmoid(x @ w + b)
    data_loss = binary_cross_entropy(probs, y)
    reg_loss = 0.5 * reg * float(np.sum(w * w))
    return data_loss + reg_loss, accuracy(probs, y)


def train(x_train, y_train, x_val, y_val, learning_rate, epochs, reg):
    n_features = x_train.shape[1]

    # 逻辑回归也是线性模型，只是线性输出会再经过 sigmoid 变成概率。
    w = np.zeros((n_features, 1))
    b = 0.0
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    # 先记录初始化状态。此时 w=0, b=0，所有样本的概率都是 0.5。
    # 因为 accuracy() 使用 probs >= 0.5 判为 1，所以初始预测全是类别 1。
    train_loss, train_acc = evaluate(x_train, y_train, w, b, reg)
    val_loss, val_acc = evaluate(x_val, y_val, w, b, reg)
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    for _ in range(epochs):
        # 1. forward：logits 是线性输出，probs 是类别为 1 的概率。
        logits = x_train @ w + b
        probs = sigmoid(logits)

        # 对 sigmoid + BCE 的组合，梯度会简化为 probs - y。
        error = probs - y_train

        # 2. backward：BCE 对 w 和 b 的梯度；reg * w 是 L2 正则项的梯度。
        grad_w = x_train.T @ error / len(x_train) + reg * w
        grad_b = float(np.mean(error))

        # 3. update：沿负梯度方向更新参数。
        w -= learning_rate * grad_w
        b -= learning_rate * grad_b

        # 4. record：同时记录 loss 和 accuracy，因为它们反映的东西不同。
        train_loss, train_acc = evaluate(x_train, y_train, w, b, reg)
        val_loss, val_acc = evaluate(x_val, y_val, w, b, reg)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

    return w, b, history


def plot_results(x_train, y_train, x_val, y_val, w, b, history, output_dir):
    """保存 loss 曲线、accuracy 曲线和二维决策边界。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(len(history["train_loss"]))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="train loss")
    plt.plot(epochs, history["val_loss"], label="validation loss")
    plt.xlabel("epoch")
    plt.ylabel("BCE loss")
    plt.title("Logistic Regression Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "logistic_regression_loss.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], label="train accuracy")
    plt.plot(epochs, history["val_acc"], label="validation accuracy")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.title("Logistic Regression Accuracy")
    plt.ylim(0.0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "logistic_regression_accuracy.png", dpi=160)
    plt.close()

    x_min = min(x_train[:, 0].min(), x_val[:, 0].min()) - 0.5
    x_max = max(x_train[:, 0].max(), x_val[:, 0].max()) + 0.5
    y_min = min(x_train[:, 1].min(), x_val[:, 1].min()) - 0.5
    y_max = max(x_train[:, 1].max(), x_val[:, 1].max()) + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 180), np.linspace(y_min, y_max, 180))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = sigmoid(grid @ w + b).reshape(xx.shape)

    plt.figure(figsize=(7, 6))
    plt.contourf(xx, yy, zz, levels=20, cmap="RdBu_r", alpha=0.35)
    plt.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1.5)
    plt.scatter(
        x_train[:, 0],
        x_train[:, 1],
        c=y_train[:, 0],
        cmap="RdBu_r",
        edgecolor="white",
        linewidth=0.4,
        s=28,
        label="train",
    )
    plt.scatter(
        x_val[:, 0],
        x_val[:, 1],
        c=y_val[:, 0],
        cmap="RdBu_r",
        marker="x",
        s=45,
        label="validation",
    )
    plt.xlabel("feature 1")
    plt.ylabel("feature 2")
    plt.title("Logistic Regression Decision Boundary")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "logistic_regression_boundary.png", dpi=160)
    plt.close()


def main():
    # 命令行参数用于快速比较学习率、训练轮数和正则化强度。
    parser = argparse.ArgumentParser(description="Logistic regression with NumPy.")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--reg", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    x, y = make_classification_data(seed=args.seed)
    x_train, y_train, x_val, y_val = train_val_split(x, y, seed=args.seed)
    x_train, x_val, _, _ = standardize(x_train, x_val)

    w, b, history = train(
        x_train,
        y_train,
        x_val,
        y_val,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        reg=args.reg,
    )

    output_dir = SCRIPT_DIR / "outputs"
    plot_results(x_train, y_train, x_val, y_val, w, b, history, output_dir)

    print("Logistic regression finished")
    print(f"learned_w={w.ravel()}")
    print(f"learned_b={b:.4f}")
    print(f"train_loss={history['train_loss'][-1]:.6f}")
    print(f"val_loss={history['val_loss'][-1]:.6f}")
    print(f"train_acc={history['train_acc'][-1]:.4f}")
    print(f"val_acc={history['val_acc'][-1]:.4f}")
    print(f"plots_saved_to={output_dir}")


if __name__ == "__main__":
    main()
