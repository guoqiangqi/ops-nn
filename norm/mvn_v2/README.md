# MvnV2

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | × |
| Atlas 训练系列产品 | × |

## 功能说明

- 算子功能：对4-D NCHW输入张量沿指定axes计算均值与标准差，执行均值方差归一化，使输出在规约轴上均值为0、方差近似为1。无可学习仿射参数，是纯统计归一化，对齐ONNX MeanVarianceNormalization。

- 计算公式：

  以默认axes=[0, 2, 3]（per-channel）为例：

$$
mean = reduce\_mean(x, axes, keepdim=True)
$$

$$
var = reduce\_mean((x - mean)^2, axes, keepdim=True)
$$

$$
y = \frac{x - mean}{\sqrt{var} + eps}
$$

  其中eps即属性eps，加在std上（std + eps），不加在var上。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 4-D NCHW输入张量，对应公式中x。 | FLOAT16、FLOAT | ND |
| y | 输出 | 归一化输出张量，shape与dtype均与x相同，对应公式中y。 | FLOAT16、FLOAT | ND |
| eps | 可选属性 | 防除零小常数，加在std上（std + eps），默认1e-9。 | FLOAT | - |
| axes | 可选属性 | 规约轴列表，元素须在[0, rank(x))内，默认[0, 2, 3]。 | INT64 | - |

## 约束说明

- 输入x仅支持4-D NCHW（rank固定为4），非4-D输入会被tiling阶段拒绝。
- axes元素须在[0, rank(x))内（4-D即[0, 3]），越界会被tiling阶段拒绝。
- eps加在std上（std + eps），不加在var上，与(x - mean) / sqrt(var + eps)写法数学不等价。
- 数据类型仅支持FLOAT16与FLOAT，输出数据类型与输入一致；fp16输入时reduce累加在float32域进行。
- 当规约组内元素全相等（std=0）且eps=0时，输出对应位置为NaN（0/0）；eps>0时输出为0。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | [test_geir_mvn_v2](./examples/test_geir_mvn_v2.cpp) | 通过算子IR定义[op_graph/mvn_v2_proto.h](./op_graph/mvn_v2_proto.h)接入Graph Engine图模式。 |

## 编译与验证

```bash
# 编译算子并安装，如果已安装可跳过
bash build.sh --pkg --soc=ascend950 --ops=${op_name} -j16
bash build_out/cann-ops-nn-custom_linux-x86_64.run --install-path=/home/ylj/Ascend_cdist_grad

# example验证
## aclnn example
bash build.sh --run_example ${op_name} eager cust --vendor_name=custom --soc=ascend950
## geir example
bash build.sh --run_example ${op_name} graph cust --vendor_name=custom --soc=ascend950

# UT验证
## ophost
bash build.sh --ophost -u --ops=${op_name} --soc=ascend950
## op_kernel
bash build.sh -u --opkernel --ops=${op_name} --soc=ascend950
```

## 参考资源

- ONNX MeanVarianceNormalization：https://github.com/onnx/onnx/blob/main/docs/Operators.md#MeanVarianceNormalization
