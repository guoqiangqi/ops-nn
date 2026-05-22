# FastGeluV2

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/activation/fast_gelu_v2)

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                     |     √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |     ×    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>    |     ×    |
| <term>Atlas 200I/500 A2 推理产品</term>                      |     ×    |
| <term>Atlas 推理系列产品</term>                              |     ×    |
| <term>Atlas 训练系列产品</term>                              |     ×    |

## 功能说明

- 接口功能：FastGeluV2对输入张量x中的每个元素调用快速高斯误差线性单元激活函数，并将得到的结果存入输出张量y中。

- 计算公式：

$$
FastGeluV2(x) = x \cdot \left( sgn(x) \cdot \left[ -0.1444 \cdot \left( clip(|0.7071 \cdot x|, max=1.769) - 1.769 \right)^2 + 0.5 \right] + 0.5 \right)
$$

其中 $sgn(x) = \frac{x + 10^{-12}}{|x + 10^{-12}|}$。

## 算子原型

```
REG_OP(FastGeluV2)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OP_END_FACTORY_REG(FastGeluV2)
```

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | 维度(shape) |
| :----- | :------: | :--- | :------- | :------: | :---------: |
| x | 输入 | 表示FastGeluV2激活函数的输入张量。 | FLOAT16、FLOAT32、BFLOAT16 | ND | 1-8 |
| y | 输出 | 表示FastGeluV2激活函数的输出张量，与输入x具有相同的数据类型和shape。 | FLOAT16、FLOAT32、BFLOAT16 | ND | 1-8 |

## 约束说明

- 确定性计算：
  - FastGeluV2默认确定性实现。
- FLOAT16和BFLOAT16类型在计算时会提升为FLOAT32进行运算，计算完成后再转换回原始类型。
