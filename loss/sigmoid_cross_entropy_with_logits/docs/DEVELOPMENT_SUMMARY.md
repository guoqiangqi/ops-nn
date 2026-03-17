# SigmoidCrossEntropyWithLogits 算子开发总结

## 项目概述

在 ops-nn/loss 目录下，基于 ATVOSS 模板成功开发了 **SigmoidCrossEntropyWithLogits** 算子，计算逻辑与 canndev 仓库中的实现保持一致。

## 计算公式

**核心公式：**

```
loss = max(predict, 0) - predict × target + log(1 + exp(-|predict|))
```

**公式推导（来自 canndev）：**

```
原始公式：z × -log(sigmoid(x)) + (1-z) × -log(1-sigmoid(x))

推导过程：
= z × -log(1/(1+exp(-x))) + (1-z) × -log(exp(-x)/(1+exp(-x)))
= z × log(1+exp(-x)) + (1-z) × (x + log(1+exp(-x)))
= (1-z) × x + log(1+exp(-x))
= x - x × z + log(1+exp(-x))

数值稳定性优化（避免 exp 溢出）：
对于 x < 0: x - x×z + log(1+exp(-x))
         = log(exp(x)) - x×z + log(1+exp(-x))
         = -x×z + log(1+exp(x))

最终公式：
= max(x, 0) - x×z + log(1+exp(-|x|))
```

其中：
- `x` = predict（logits）
- `z` = target（标签）

## 实现方案

### 1. 算子特性

| 特性 | 描述 |
|------|------|
| 输入 | predict (logits), target (标签) |
| 输出 | loss (损失值) |
| 数据类型 | float16, float32, bfloat16 |
| 操作模式 | Elementwise（输入形状相同） |
| 芯片支持 | ascend950 |

### 2. 技术架构

```
ATVOSS Elementwise 模板
├── 自定义 Op (CalcSigmoidCrossEntropyWithLogitsOp)
│   └── 继承 Vec::ElemwiseBinaryOP<T, U, U>
├── DAG 计算图
│   ├── 输入: CopyIn + Cast (提升精度到 float32)
│   ├── 计算: 自定义 Op (VF_CALL 微指令实现)
│   └── 输出: Cast + CopyOut
└── Tiling: ElewiseBaseTiling
```

### 3. 核心实现

**自定义 Op 关键代码（使用 VF_CALL 微指令）：**

```cpp
// 计算步骤
1. regMaxPredict = max(predict, 0)           // Maxs
2. regAbsPredict = abs(predict)               // Abs
3. regNegAbsPredict = -regAbsPredict          // Neg
4. regExpNegAbs = exp(regNegAbsPredict)       // Exp
5. regOneAddExp = 1 + regExpNegAbs            // Add
6. regLog = log(regOneAddExp)                 // Log
7. regMul = predict × target                  // Mul
8. loss = regMaxPredict - regMul + regLog     // Sub + Add
```

### 4. 文件结构

```
loss/sigmoid_cross_entropy_with_logits/
├── op_graph/
│   └── sigmoid_cross_entropy_with_logits_proto.h      # 算子原型
├── op_host/
│   ├── sigmoid_cross_entropy_with_logits_def.cpp      # 信息库
│   ├── sigmoid_cross_entropy_with_logits_infershape.cpp
│   ├── arch35/
│   │   ├── sigmoid_cross_entropy_with_logits_tiling.h
│   │   └── sigmoid_cross_entropy_with_logits_tiling.cpp
│   └── config/ascend950/
│       ├── sigmoid_cross_entropy_with_logits_binary.json
│       └── sigmoid_cross_entropy_with_logits_simplified_key.ini
├── op_kernel/
│   ├── sigmoid_cross_entropy_with_logits_apt.cpp      # Kernel 入口
│   └── arch35/
│       ├── sigmoid_cross_entropy_with_logits_dag.h    # DAG 计算图
│       ├── sigmoid_cross_entropy_with_logits_tiling_data.h
│       └── sigmoid_cross_entropy_with_logits_tiling_key.h
├── tests/ut/                                          # UT 测试框架
├── CMakeLists.txt
└── README.md
```

## 精度提升策略

- **float16/bfloat16 → float32**：在 DAG 计算图中，输入先 Cast 提升到 float32 进行计算，输出再 Cast 回原类型
- **数值稳定性**：使用 `log(1 + exp(-|x|))` 公式避免 exp 溢出

## 注册信息

已注册到 `scripts/kernel/binary_config/ascendc_config.json`:

```json
{
  "name": "SigmoidCrossEntropyWithLogits",
  "compute_units": ["ascend950"],
  "auto_sync": false,
  "compile_options": {
    "ascend950": ["-mllvm -cce-aicore-dcci-before-kernel-end=false"]
  }
}
```

## 后续步骤

1. **创建测试用例** - 在指定目录创建 CSV 测试文件
2. **编译验证** - `bash build.sh --jit --soc=ascend950`
3. **安装测试** - 安装编译包并执行单用例验证
4. **编写 UT** - 实现 InferShape 和 Tiling 的单元测试

## 参考

- canndev 仓库：`/home/huangqiang/code/canndev/ops/built-in/tbe/impl/sigmoid_cross_entropy_with_logits.py`
- 标准算子：`optim/apply_momentum`（开发参考）
- ATVOSS 模板：Elementwise 模式
