# 第 1 周：从机器学习到神经网络

本周目标：重新理解“学习”到底是什么。你要把深度学习的入口问题讲清楚：模型如何根据损失函数更新参数，为什么训练误差下降不等于泛化一定变好。

## 本周核心问题

1. 参数为什么会更新？
2. 损失函数到底在度量什么？
3. 梯度下降为什么能让模型变好？
4. 训练集、验证集、测试集分别解决什么问题？
5. 为什么 loss 下降不等于模型一定学到了可泛化规律？

## 建议时间安排

### Day 1：线性回归与损失函数

学习：

- 什么是监督学习
- 线性模型 `y = Xw + b`
- 均方误差 MSE
- 参数、预测值、标签、误差之间的关系

任务：

- 阅读 D2L 线性回归相关章节
- 跑通 `linear_regression_numpy.py`
- 改变 `--learning-rate`，观察 loss 曲线

输出：

- 记录 3 个学习率下的训练现象
- 用自己的话解释 MSE 为什么适合回归

### Day 2：梯度下降

学习：

- 梯度的方向含义
- full-batch gradient descent
- learning rate 的作用
- 收敛、震荡、发散

任务：

- 在 `linear_regression_numpy.py` 中尝试不同学习率
- 对比 `0.001`、`0.03`、`0.3`
- 观察参数 `w` 和 `b` 是否接近真实值

输出：

- 写下：学习率太小、合适、太大时分别出现什么现象

### Day 3：训练集与验证集

学习：

- train / validation / test split
- 训练误差和验证误差的区别
- 泛化误差的直觉

任务：

- 查看代码里的数据切分逻辑
- 修改训练样本数量，观察验证误差变化
- 思考样本量变化为什么会影响验证表现

输出：

- 写一段解释：为什么不能只看训练集表现

### Day 4：逻辑回归与二分类

学习：

- 逻辑回归
- sigmoid
- 概率输出
- binary cross entropy
- accuracy

任务：

- 跑通 `logistic_regression_numpy.py`
- 查看训练 loss、验证 loss、训练 accuracy、验证 accuracy
- 改变 `--learning-rate` 和 `--reg`

输出：

- 解释 sigmoid 的输出为什么可以看作概率
- 解释 accuracy 和 loss 为什么不是同一个东西

### Day 5：正则化与过拟合直觉

学习：

- L2 正则化
- weight decay 的基本直觉
- 过拟合
- 欠拟合

任务：

- 对 `logistic_regression_numpy.py` 使用不同 `--reg`
- 比较 `0`、`0.001`、`0.1`
- 观察权重大小、训练表现和验证表现

输出：

- 写下正则化过小和过大分别会怎样

### Day 6：复现实验与整理曲线

任务：

- 至少跑 6 组实验
- 保存 loss 曲线
- 整理一个实验结果表

建议表格字段：

| 模型 | 学习率 | 正则化 | 训练 loss | 验证 loss | 训练 accuracy | 验证 accuracy | 现象 |
| --- | --- | --- | --- | --- | --- | --- | --- |

### Day 7：本周总结

完成笔记：《梯度下降到底在优化什么？》

必须回答：

1. 线性回归和逻辑回归的共同点是什么？
2. MSE 和 BCE 分别适合什么任务？
3. 梯度下降每一步具体做了什么？
4. 为什么学习率会影响训练稳定性？
5. 为什么验证集比训练集更能反映泛化能力？
6. 本周还有哪 3 个问题没有想明白？

## 学习资料

优先读这些材料，不需要全部读完，重点是配合代码理解。

1. Dive into Deep Learning: Linear Neural Networks  
   https://d2l.ai/chapter_linear-networks/index.html

2. Dive into Deep Learning: Linear Regression  
   https://d2l.ai/chapter_linear-regression/index.html

3. Dive into Deep Learning: Softmax Regression  
   https://d2l.ai/chapter_linear-classification/index.html

4. Michael Nielsen: Neural Networks and Deep Learning, Chapter 1  
   http://neuralnetworksanddeeplearning.com/chap1.html

5. PyTorch Learn the Basics: Optimization  
   https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html

## 运行环境

建议使用 Python 3.10 或更高版本。

安装依赖：

```bash
python -m pip install -r week01/requirements.txt
```

运行线性回归：

```bash
python week01/linear_regression_numpy.py --learning-rate 0.03 --epochs 300
```

运行逻辑回归：

```bash
python week01/logistic_regression_numpy.py --learning-rate 0.1 --epochs 500 --reg 0.001
```

脚本会把图像保存到 `week01/outputs/`。

## 本周验收标准

- 能手写线性回归的 forward、loss 和 gradient update
- 能手写逻辑回归的 sigmoid、BCE loss 和 gradient update
- 能解释学习率过大和过小的现象
- 能解释训练 loss 和验证 loss 的区别
- 能用自己的话说明：深度学习训练的最小闭环是 `预测 -> 计算损失 -> 计算梯度 -> 更新参数`

