# SigmoidCustom

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |

## 功能说明

- 算子功能：对输入Tensor完成Sigmoid运算，支持标准模式、Inplace模式和融合加法模式。

- 计算公式：

  标准模式：

$$
y = \frac{1}{1 + e^{-x}}
$$

  Inplace模式：

$$
x = \frac{1}{1 + e^{-x}}
$$

  融合加法模式（SigmoidCustomAdd）：

$$
y = \frac{1}{1 + e^{-x}} + bias
$$

## 特色功能

### 1. 多数据类型支持

支持 FLOAT、FLOAT16、BFLOAT16、INT8、UINT8 五种数据类型。INT8/UINT8 类型会自动 Cast 到 FLOAT 进行计算，再 Cast 回原始类型。

### 2. Inplace 版本

提供 `aclnnInplaceSigmoidCustom` 接口，支持原地计算，输出直接覆盖输入，节省显存。

### 3. 融合算子变体（SigmoidCustomAdd）

提供 `aclnnSigmoidCustomAdd` 接口，将 Sigmoid 和 Add 融合为一次 kernel launch，减少中间内存读写，适用于 GELU/SiLU 等需要 Sigmoid + 加法组合的场景。

### 4. 自适应 Tiling 策略

- 根据 UB 大小动态计算 tile 大小
- 大小核自动均衡分配（bigCore/smallCore 策略）
- 支持 double buffer 优化
- TilingKey 区分 4 种调度模式：FP32 / FP16 / BF16 / FusedAdd

## 参数说明

### 标准模式 / Inplace模式

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
|--------|----------|------|---------|---------|
| x / selfRef | 输入 | 待进行Sigmoid计算的入参 | FLOAT、FLOAT16、BFLOAT16、INT8、UINT8 | ND |
| y | 输出 | 计算的出参 | FLOAT、FLOAT16、BFLOAT16、INT8、UINT8 | ND |

### 融合加法模式

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
|--------|----------|------|---------|---------|
| x | 输入 | 待进行Sigmoid计算的入参 | FLOAT、FLOAT16、BFLOAT16 | ND |
| bias | 输入 | 加法偏置，shape与x相同 | FLOAT、FLOAT16、BFLOAT16 | ND |
| y | 输出 | 计算的出参 | FLOAT、FLOAT16、BFLOAT16 | ND |

## 约束说明

- 输入维度不超过8维
- Inplace模式仅支持FLOAT、FLOAT16、BFLOAT16数据类型
- 融合加法模式仅支持FLOAT、FLOAT16、BFLOAT16数据类型
- 融合加法模式中bias的shape必须与x相同

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---------|---------|------|
| aclnn调用 | [test_aclnn_sigmoid_custom](examples/test_aclnn_sigmoid_custom.cpp) | 通过 `aclnnSigmoidCustom` 接口方式调用标准模式 |
| aclnn Inplace调用 | [test_aclnn_sigmoid_custom](examples/test_aclnn_sigmoid_custom.cpp) | 通过 `aclnnInplaceSigmoidCustom` 接口方式调用Inplace模式 |
| aclnn融合调用 | [test_aclnn_sigmoid_custom_add](examples/test_aclnn_sigmoid_custom_add.cpp) | 通过 `aclnnSigmoidCustomAdd` 接口方式调用融合加法模式 |
| 图模式 | - | 通过[算子IR](op_graph/sigmoid_custom_proto.h)构图方式调用SigmoidCustom算子 |
