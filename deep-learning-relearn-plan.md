# 深度学习本质重学计划

这是一份 8 周学习路线，目标不是背模型名，而是重新理解深度学习的核心机制：表示、优化、泛化、结构和规模。

默认节奏：每周投入 8 到 12 小时。建议每周安排 3 次学习、2 次代码练习、1 次总结复盘。

## 总体学习主线

重新学习深度学习时，不要从模型清单开始，而要围绕下面 5 条主线建立理解。

1. 表示：模型如何把原始数据变成有用特征？
2. 优化：参数如何通过数据被训练出来？
3. 泛化：为什么模型在训练集之外也能工作？
4. 结构：不同网络架构利用了什么数据规律？
5. 规模：为什么数据、模型和算力变大后会出现新的能力？

深度学习的一个简洁定义是：

> 用可微分的参数化函数，从数据中学习表示，并通过优化让模型在未见样本上表现好。

## 第 1 周：从机器学习到神经网络

### 目标

重新理解“学习”到底是什么：模型不是记忆答案，而是在损失函数的约束下寻找一组能泛化的参数。

### 学习内容

- 线性回归
- 逻辑回归
- 损失函数
- 最大似然
- 梯度下降
- 训练集、验证集、测试集
- 过拟合与正则化
- bias-variance tradeoff

### 代码任务

- 用 NumPy 实现线性回归
- 用 NumPy 实现逻辑回归
- 画出训练 loss 曲线
- 改变学习率，观察收敛、震荡和发散
- 比较训练误差和验证误差

### 验收标准

- 能解释参数为什么会更新
- 能解释 loss 下降为什么不一定代表泛化变好
- 能说明训练集、验证集和测试集的区别
- 能通过 loss 曲线判断学习率是否大致合理

### 本周笔记题目

《梯度下降到底在优化什么？》

## 第 2 周：反向传播与 MLP

### 目标

把神经网络从黑箱拆开，理解 forward、loss、backward 和 parameter update 之间的关系。

### 学习内容

- 计算图
- 链式法则
- 反向传播
- 激活函数
- MLP
- mini-batch SGD
- 梯度检查

### 代码任务

- 用 NumPy 写一个两层 MLP
- 在 MNIST 或 sklearn digits 上完成分类任务
- 手写 forward
- 手写 loss
- 手写 backward
- 手写参数更新
- 做一次数值梯度检查

### 验收标准

- 能说明每个参数的梯度从哪里来
- 能解释反向传播只是高效计算导数的方法
- 能说清楚 batch size 对训练的影响
- 能定位 forward 和 backward 中常见的 shape 错误

### 本周笔记题目

《反向传播为什么只是链式法则？》

## 第 3 周：优化、初始化与归一化

### 目标

理解为什么同一个网络有时能训练，有时训练不动。

### 学习内容

- SGD
- Momentum
- Adam
- 学习率
- 权重初始化
- 梯度消失与梯度爆炸
- BatchNorm
- LayerNorm
- Dropout
- weight decay

### 代码任务

- 用 PyTorch 重写第 2 周的 MLP
- 比较 SGD、Momentum 和 Adam
- 比较不同初始化方法
- 加入 BatchNorm 或 LayerNorm
- 加入 Dropout 和 weight decay
- 记录不同实验的 loss 和 accuracy 曲线

### 验收标准

- 能解释优化器、初始化和归一化分别解决什么问题
- 能看训练曲线判断学习率是否过大或过小
- 能解释 Adam 为什么通常比普通 SGD 更容易起步
- 能区分 Dropout 和 weight decay 的正则化方式

### 本周笔记题目

《为什么神经网络不是写出来就一定能训练？》

## 第 4 周：CNN 与视觉模型

### 目标

理解结构先验：模型架构不是任意堆叠，而是在利用数据中的规律。

### 学习内容

- 卷积
- padding
- stride
- pooling
- 参数共享
- 局部连接
- CNN 为什么适合图像
- ResNet
- 残差连接

### 代码任务

- 用 PyTorch 写 CNN 完成 MNIST 或 CIFAR-10 分类
- 手写一个 ResNet block
- 比较 MLP 和 CNN 在图像任务上的表现
- 可视化第一层卷积核或中间特征图
- 观察网络加深后训练难度的变化

### 验收标准

- 能解释 CNN 相比 MLP 多了什么归纳偏置
- 能解释参数共享为什么减少参数量
- 能解释残差连接为什么让深层网络更容易训练
- 能说清楚 feature map 的 shape 如何变化

### 本周笔记题目

《CNN 到底利用了图像的什么结构？》

## 第 5 周：序列模型到注意力机制

### 目标

理解 Transformer 出现之前，序列建模遇到了什么问题，以及 attention 解决了什么。

### 学习内容

- 序列建模
- embedding
- RNN
- LSTM / GRU
- attention
- self-attention
- positional encoding
- 并行计算与长距离依赖

### 代码任务

- 写一个字符级语言模型 baseline
- 实现一个简单 RNN 或 GRU
- 实现单头 self-attention
- 可视化 attention matrix
- 比较 RNN 和 attention 在并行性上的差异

### 验收标准

- 能解释 RNN 的隐藏状态在传递什么
- 能解释 attention 为什么更适合并行
- 能解释 self-attention 不是理解本身，而是动态加权的信息聚合
- 能说清楚 positional encoding 为什么必要

### 本周笔记题目

《Attention 到底在注意什么？》

## 第 6 周：Transformer 与小型 GPT

### 目标

拆开现代大语言模型的核心结构，理解 next-token prediction 如何驱动表示学习。

### 学习内容

- tokenization
- token embedding
- position embedding
- multi-head attention
- residual connection
- LayerNorm
- feed-forward network
- causal mask
- next-token prediction
- 训练阶段与生成阶段的区别

### 代码任务

- 从零实现一个 tiny GPT
- 使用小文本数据训练字符级语言模型
- 实现 generate 函数
- 调整 context length、层数、head 数和 embedding size
- 观察生成质量如何随训练变化

### 验收标准

- 能画出 GPT 的 forward pass
- 能解释 causal mask 的作用
- 能解释训练时为什么可以并行预测多个 token
- 能解释生成时为什么必须自回归逐步生成
- 能说清楚 Transformer block 中每个子模块的作用

### 本周笔记题目

《为什么预测下一个 token 可以学到语言表示？》

## 第 7 周：泛化、表示与预训练

### 目标

从“训练一个模型”进入“理解模型为什么能迁移”。

### 学习内容

- representation learning
- self-supervised learning
- pretraining
- finetuning
- transfer learning
- frozen backbone
- scaling law
- in-context learning 的基本直觉
- 数据质量与数据分布

### 代码任务

- 使用一个预训练模型完成下游任务
- 冻结 backbone，只训练 classifier
- 对比从零训练和预训练迁移
- 改变训练数据量，观察效果变化
- 记录不同设置下的训练曲线和验证结果

### 验收标准

- 能解释为什么预训练有用
- 能解释“模型学到表示”是什么意思
- 能区分训练任务、下游任务和评估任务
- 能说明数据分布变化为什么会影响模型表现

### 本周笔记题目

《预训练为什么改变了深度学习？》

## 第 8 周：综合项目与复盘

### 目标

把前 7 周的知识整合成自己的体系，用一个小项目验证理解。

### 项目选题

从下面 3 个方向中选择一个。

1. 图像分类：在 CIFAR-10 上比较 MLP、CNN 和 ResNet block
2. 文本生成：训练一个 tiny GPT 做字符级文本生成
3. 文本分类：使用 Transformer embedding 做分类并尝试微调

### 项目要求

- 有训练脚本
- 有配置文件
- 有 loss / accuracy 曲线
- 有实验记录
- 有 README
- 有失败案例分析
- 有最终复盘

### 验收标准

- 能说明数据集、模型、损失函数和评估指标
- 能解释训练过程中出现的主要现象
- 能给出至少 3 个失败案例并分析原因
- 能说明如果继续改进，下一步应该做什么

### 最终复盘问题

完成 8 周学习后，写一篇总结，回答下面问题。

1. 深度学习的本质是什么？
2. 神经网络为什么能学习？
3. 反向传播到底做了什么？
4. CNN 的核心归纳偏置是什么？
5. Transformer 的核心归纳偏置是什么？
6. 预训练为什么有用？
7. 泛化为什么困难？
8. 数据规模、模型规模和算力之间是什么关系？
9. 现在最不理解的 3 个问题是什么？
10. 如果重新设计自己的下一阶段学习路线，会怎么安排？

## 每次学习的固定流程

每次学习建议按下面结构执行。

1. 30 分钟：看材料
2. 60 分钟：写代码
3. 20 分钟：跑实验
4. 10 分钟：写笔记

不要只看视频或只读书。每个概念都要落到代码和实验现象上。

## 每周固定输出

每周至少产出 4 个东西。

1. 一份学习笔记
2. 一个可运行代码实验
3. 一张训练曲线或结果表
4. 一段复盘：本周最重要的理解、最困惑的问题、下一步要验证的假设

## 推荐材料

### 入门与系统学习

- Dive into Deep Learning
- Michael Nielsen, Neural Networks and Deep Learning
- Goodfellow, Bengio, Courville, Deep Learning

### 代码与直觉

- Andrej Karpathy, Neural Networks: Zero to Hero
- Andrej Karpathy, makemore
- Andrej Karpathy, nanoGPT / build-nanogpt

### 视觉方向

- Stanford CS231n
- Deep Residual Learning for Image Recognition

### 自然语言处理与 Transformer

- Stanford CS224n
- Attention Is All You Need
- The Illustrated Transformer
- Hugging Face Course

### 现代深度学习

- Scaling Laws for Neural Language Models
- Understanding Deep Learning
- 相关模型的官方文档和源码实现

## 学习时的判断标准

学一个新概念时，用下面 5 个问题检查自己是否真的理解。

1. 它解决什么问题？
2. 它的数学形式是什么？
3. 代码里对应哪里？
4. 如果去掉它会怎样？
5. 它会带来什么新的代价或风险？

学一个新模型时，用下面 5 个问题拆解。

1. 输入是什么？
2. 输出是什么？
3. 参数在哪里？
4. 损失函数是什么？
5. 这个结构利用了数据中的什么规律？

## 第一周立即开始清单

第一周不要先读很多材料，直接从下面任务开始。

- [ ] 创建一个 `week01` 目录
- [ ] 用 NumPy 写线性回归
- [ ] 用 NumPy 写逻辑回归
- [ ] 画出 loss 曲线
- [ ] 改变学习率并记录现象
- [ ] 写笔记：《梯度下降到底在优化什么？》

完成这 8 周后，目标不是“知道很多模型”，而是能看到一个新模型时，快速判断它的表示方式、优化路径、结构假设、泛化风险和规模效应。
