# SeluGrad

## 概述

SeluGrad 用于 SELU 激活函数反向传播，根据前向输出 `outputs` 的符号选择正半轴或负半轴梯度计算分支。

计算公式如下：

```text
y = outputs >= 0 ? gradients * scale : gradients * (outputs + scale * alpha)
```

其中 `scale = 1.0507009873554805`，`scale * alpha = 1.7580993408473766`。

## 支持情况

- 输入：`gradients`、`outputs`
- 输出：`y`
- 数据类型：`float16`、`float32`、`bfloat16`
- 数据格式：`ND`
- 支持硬件：Atlas A2 训练系列产品、Atlas A3 系列产品

## 实现说明

Host 侧按一维连续数据进行 tiling，依据 dtype 选择 tiling key，并按 32B 对齐计算单次搬运长度。Kernel 侧使用 TQue 双缓冲完成 GM 与 UB 间数据搬运，`float16`/`float32` 路径使用向量 API 计算，非 32B 对齐尾块使用 UB 内补齐方式处理。
