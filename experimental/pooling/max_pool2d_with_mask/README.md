# MaxPool2dWithMask

## 算子描述

MaxPool2dWithMask 算子实现了二维最大池化（Max Pooling 2D）操作，在输入张量的每个空间窗口内取最大值，并输出最大值在输入中的位置索引（mask 语义为 int32 argmax，每通道独立）。与 TBE `aclnnMaxPool2dWithMask` 功能对齐。

## 支持的产品

- Atlas 训练系列产品（Ascend 910B）

## 约束说明

- 输入 `self` 支持 3 维（ND：C,H,W）与 4 维（ND：N,C,H,W）
- 支持的数据类型：float16、float、bfloat16（仅 910B 支持 bfloat16）
- `kernelSize` 长度为 1 或 2，元素均大于 0
- `stride` 长度为 0、1 或 2；长度为 0 时默认等于 `kernelSize`
- `padding` 长度为 1 或 2，元素均大于等于 0 且小于等于 kernelSize/2
- `dilation` 仅支持 1
- `out` 数据类型与输入一致；`indices` 数据类型为 int8

## 参数说明

| 参数 | 类型 | 输入/输出 | 说明 |
|------|------|-----------|------|
| self | Tensor | 输入 | 3 维或 4 维输入张量（ND 格式） |
| kernelSize | ListInt | 属性 | 池化窗口大小，长度 1 或 2 |
| stride | ListInt | 属性 | 窗口移动步长，长度 0、1 或 2 |
| padding | ListInt | 属性 | 每边补充层数，长度 1 或 2 |
| dilation | ListInt | 属性 | 窗口元素步幅，仅支持 1 |
| ceilMode | Bool | 属性 | 输出形状取整方式，默认 false |
| out | Tensor | 输出 | 池化结果，与输入同 dtype |
| indices | Tensor | 输出 | 最大值索引，int8 容器 |

## indices 输出格式

indices 为 int8 容器，shape 为 `[N, C, kH*kW, maskW]`（3 维输入时为 `[C, kH*kW, maskW]`），
其中 `maskW = (ceil(Ho*Wo/16)+1)*32`。容器前 `N*C*Ho*Wo*4` 字节连续存放 int32 格式的 argmax
（小端，值为输入平面内的展平索引 `ih*W+iw`），其余字节为 0。

## 输出尺寸计算

- H_out = floor((H + 2*padH - dH*(kH-1) - 1) / sH) + 1（ceilMode=false）
- W_out = floor((W + 2*padW - dW*(kW-1) - 1) / sW) + 1
- ceilMode=true 时使用向上取整，并在最后一个窗口超出输入边界时减少一个输出

## 编译运行

```bash
# 编译算子包
bash build.sh --pkg --soc=ascend910b --experimental --ops=max_pool2d_with_mask

# 运行示例
bash build.sh --run_example max_pool2d_with_mask eager cust --experimental
```
