# SoftmaxCrossEntropyWithLogits

## 算子介绍

SoftmaxCrossEntropyWithLogits算子用于计算给定未归一化预测分数（input_features）与真实标签概率分布（input_labels）之间的Softmax交叉熵损失。

数学公式：
log_softmax = input_features - log(sum(exp(input_features - max(input_features)))) - max(input_features)
loss = -sum(input_labels * log_softmax)
plain

## 支持平台

- Atlas 800I/T A2 训练系列产品 (ascend910b)

## 支持数据类型

| 输入 | 数据类型 | 格式 |
|------|----------|------|
| input_features | float16, float32 | ND |
| input_labels | 同input_features | ND |
| loss | 同input_features | ND |

## 约束说明

1. input_features与input_labels必须同dtype。
2. 支持2D [batch, num_classes] 和4D [N,C,H,W] NCHW格式。
3. 暂不支持广播操作。
4. 暂不支持int64和double数据类型。
5. 空Tensor返回空Tensor。

## 编译命令

```bash
bash build.sh --experimental --ops=softmax_cross_entropy_with_logits -j8