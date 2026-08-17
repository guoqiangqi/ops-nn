# DequantSituQuant

## 功能说明

DequantSituQuant 算子将反量化 (Dequant)、Situ 激活函数和量化 (Quant) 三个操作融合为一个算子，减少中间数据的读写开销。

### 计算公式

根据输入数据类型 x 的不同，反量化路径不同：

**INT8 路径**：

```text
dequantOut = cast_to_float(x) * weight_scale + bias
```

**INT32 路径**：

```text
dequantOut = cast_to_float(x) * weight_scale * activation_scale + bias
```

**BF16/FP16 路径**（预反量化，直接使用输入）：

```text
dequantOut = cast_to_float(x)
```

**Situ 激活**：

```text
d = last_dim(dequantOut) // 2
if activate_left:
    gate = dequantOut[..., :d]
    up   = dequantOut[..., d:]
else:
    gate = dequantOut[..., d:]
    up   = dequantOut[..., :d]
situ_a = beta * tanh(gate / beta) * sigmoid(gate)
if linear_beta > 0:
    up = linear_beta * tanh(up / linear_beta)
situOut = situ_a * up
```

**量化**：

- static 模式：`y = trunc(situOut / quant_scale + quant_offset)`
- dynamic 模式：`scale = absmax(situOut) / 127`，`y = trunc(situOut / scale)`

## 支持规格

| 产品 | 支持 |
|------|------|
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 (Ascend 910B) | ✓ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 (Ascend 910_93) | ✓ |

### 数据类型支持

| 输入/输出 | 数据类型 |
|-----------|----------|
| x | INT8, INT32, BF16, FLOAT16 |
| weight_scale | FLOAT32 |
| activation_scale | FLOAT32 |
| bias | FLOAT32 |
| quant_scale | FLOAT32 |
| quant_offset | FLOAT32 |
| group_index | INT64 |
| y | INT8 |
| y_scale | FLOAT32 |

### 各数据类型的输入约束

| x 数据类型 | 必选输入 | 可选输入 | 禁止输入 |
|------------|----------|----------|----------|
| INT8 | x, weight_scale | bias, quant_scale, quant_offset | activation_scale, group_index |
| INT32 | x, weight_scale, activation_scale | bias, group_index | quant_scale, quant_offset |
| BF16 | x | — | weight_scale, activation_scale, bias, quant_scale, quant_offset, group_index |
| FLOAT16 | x | — | weight_scale, activation_scale, bias, quant_scale, quant_offset, group_index |

## 输入输出

### 输入

| 参数 | 类型 | 必选/可选 | Shape | 说明 |
|------|------|----------|-------|------|
| x | INT8/INT32/BF16/FLOAT16 | 必选 | [N..., 2H] (INT8) 或 [M, 2H] (其他) | 输入数据，最后一维必须为偶数 |
| weight_scale | FLOAT32 | 可选 | [2H] 或 [1] | 反量化 weight scale |
| activation_scale | FLOAT32 | 可选 | [1] | 反量化 activation scale (仅 INT32) |
| bias | FLOAT32 | 可选 | [2H] 或 [1] | 反量化 bias |
| quant_scale | FLOAT32 | 可选 | [H] 或 [1] | 量化 scale (static 模式) 或 smoothScale (dynamic 模式) |
| quant_offset | FLOAT32 | 可选 | [H] 或 [1] | 量化 offset |
| group_index | INT64 | 可选 | [K] | MoE group 索引 (仅 INT32/BF16/FLOAT16) |

### 输出

| 参数 | 类型 | Shape | 说明 |
|------|------|-------|------|
| y | INT8 | [N..., H] (INT8) 或 [M, H] (其他) | 量化输出 |
| y_scale | FLOAT32 | [N...] (INT8) 或 [M] (其他) | 动态量化 scale (static 模式下为无意义值) |

### 属性

| 属性 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| beta | Float | 4.0 | Situ beta 参数，必须 > 0 |
| linear_beta | Float | 25.0 | Situ linear_beta 参数 (≤0 不启用) |
| activate_left | Bool | true | gate 在左半 (true) 还是右半 (false) |
| quant_type | String | "dynamic" | 量化模式: "static" 或 "dynamic" |

## 目录结构

```text
dequant_situ_quant/
├── op_host/
│   ├── dequant_situ_quant_def.cpp
│   ├── dequant_situ_quant_tiling.h
│   ├── dequant_situ_quant_tiling.cpp
│   ├── dequant_situ_quant_infershape.cpp
│   └── CMakeLists.txt
├── op_kernel/
│   ├── dequant_situ_quant.cpp
│   └── dequant_situ_quant.h
├── op_graph/
│   ├── dequant_situ_quant_proto.h
│   └── CMakeLists.txt
├── examples/
│   ├── test_aclnn_dequant_situ_quant.cpp
│   ├── test_perf_aclnn_dequant_situ_quant.cpp
│   └── CMakeLists.txt
├── tests/
│   ├── pytest/
│   │   ├── dequant_situ_quant_golden.py
│   │   ├── test_dequant_situ_quant_bf16_network.py
│   │   ├── test_dequant_situ_quant_int32_network.py
│   │   ├── test_dequant_situ_quant_k3_shapes.py
│   │   ├── test_dequant_situ_quant_network.py
│   │   └── test_api_rename_verify.py
│   └── ut/
│       ├── op_host/
│       │   ├── test_dequant_situ_quant_tiling.cpp
│       │   └── test_dequant_situ_quant_infershape.cpp
│       └── op_kernel/
│           └── test_dequant_situ_quant.cpp
├── docs/
│   └── aclnnDequantSituQuant.md
├── CMakeLists.txt
└── README.md
```
