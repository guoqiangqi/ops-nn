# SyncBatchNormBackwardReduce

## 概述

SyncBatchNormBackwardReduce 用于 SyncBatchNorm 反向传播中的 reduce 阶段，基于 `sum_dy`、`sum_dy_dx_pad`、`mean` 与 `invert_std` 计算 `sum_dy_xmu` 和 `y`。

计算公式如下：

```text
sum_dy_xmu = sum_dy_dx_pad - sum_dy * mean
y = sum_dy_xmu * invert_std
```

## 支持情况

- 输入：`sum_dy`、`sum_dy_dx_pad`、`mean`、`invert_std`
- 输出：`sum_dy_xmu`、`y`
- 数据类型：`float16`、`float32`、`bfloat16`
- 数据格式：`ND`
- 支持硬件：Atlas A2 训练系列产品、Atlas A3 系列产品

## 实现说明

Host 侧按一维连续数据进行 tiling，依据 dtype 设置 tiling key，并根据 UB 空间选择 32B 对齐 tile 长度。Kernel 侧使用 TQue 双缓冲搬运四个输入和两个输出，`float16`/`bfloat16` 路径在 UB 内提升到 `float32` 计算后再转换回输出类型。
