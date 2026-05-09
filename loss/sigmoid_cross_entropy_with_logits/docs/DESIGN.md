# Sigmoid Cross Entropy With Logits 算子技术设计文档

## 0. 概述

### 算子名称
sigmoid_cross_entropy_with_logits

### 算子类型
Elewise（逐元素计算），输入 reshape 为 1 维

### 目标芯片
Ascend950（DAV_3510）

### 数学定义

```
loss = max(x, 0) - x * z + log(1 + exp(-abs(x)))
```

其中：
- x = predict（预测值）
- z = target（目标值）
- loss = output（损失值）

### 数据类型
支持 FP16 和 FP32（内部计算使用 FP32 以保证精度）

---

## 1. 算子设计

### 1.1 API 映射

使用 **regbase VF API**（Ascend950专用），不使用 atvoss。

| 功能 | VF API | 说明 |
|------|--------|------|
| 数据加载 | `DataCopy<DTYPE, LoadDist::DIST_NORM>` | 从 UB 加载到向量寄存器 |
| 精度转换（升精度） | `Cast<float, DTYPE>` | FP16 → FP32（使用 castTrait） |
| 复制常量 | `Duplicate<float>` | 创建 0.0f 常量 |
| 最大值 | `Max<float>` | 计算 max(x, 0) |
| 绝对值 | `Abs<float>` | 计算 abs(x) |
| 乘法（标量） | `Muls<float>` | 计算 -abs(x) |
| 指数函数 | `Exp<float>` | 计算 exp(-abs(x)) |
| 加法（标量） | `Adds<float>` | 计算 1 + exp(-abs(x)) |
| 自然对数 | `Ln<float>` | 计算 log(1 + exp(-abs(x))) |
| 乘法 | `Mul<float>` | 计算 x * z |
| 减法 | `Sub<float>` | 计算 max(x, 0) - x * z |
| 加法 | `Add<float>` | 计算最终 loss |
| 精度转换（降精度） | `Cast<DTYPE, float>` | FP32 → DTYPE |
| 数据存储 | `DataCopy<DTYPE, StoreDist::DIST_NORM_B32>` | 从向量寄存器存储到 UB |

### 1.2 Buffer 规划

**UB 切分策略**：3 个 UB Buffer，开启 Double Buffer（bufferNum=2）

| Buffer 名称 | 用途 | 数据类型 | 大小计算 |
|------------|------|---------|---------|
| input0Ub | 存储 predict | DTYPE | ubFormer * sizeof(DTYPE) |
| input1Ub | 存储 target | DTYPE | ubFormer * sizeof(DTYPE) |
| output0Ub | 存储 loss | DTYPE | ubFormer * sizeof(DTYPE) |

总 UB 空间（单次迭代）：
```
totalUbSize = 3 * ubFormer * sizeof(DTYPE) * 2  // Double Buffer，bufferNum=2
```

### 1.3 多核切分策略

**元素总数计算**：将所有输入 reshape 为 1 维
```
totalElements = predict.shape[0] * predict.shape[1] * ... 
              = target.shape[0] * target.shape[1] * ...
```

**多核切分**：按 512 元素对齐
- 每个核处理 `blockFormer = totalElements / usedCoreNum` 元素（对齐到 512）
- 最后一个核处理剩余的尾块

**UB 切分**：
- UB 每轮处理 `ubFormer` 元素（根据 UB 大小动态计算）
- UB 循环次数 `ubLoopNum = blockFormer / ubFormer`
- 尾块元素数 `ubTail`

### 1.4 数据流设计

```
GM (predict, target) → CopyIn → UB (input0Ub, input1Ub)
→ VF 计算（升精度 → 计算 → 降精度）
→ CopyOut → UB (output0Ub) → GM (loss)
```

**流水线结构**（Double Buffer）：
- CopyIn（输入数据搬运）
- Compute（VF 计算链路）
- CopyOut（输出数据搬运）

---

## 2. 实现方案

### 2.1 Tiling 数据结构

```cpp
struct SigmoidCrossEntropyWithLogitsTilingData {
    int64_t totalElements;  // 总元素数（reshape为1维）
    int64_t usedCoreNum;    // 使用核数
    int64_t blockFormer;    // 每个核处理的元素数
    int64_t ubFormer;       // UB 每轮元素数
    int64_t ubLoopNum;      // UB 循环次数
    int64_t ubTail;         // 尾块元素数
};
```

### 2.2 文件结构

严格按照 `swiglu_mx_quant_with_dual_axis` 格式：

```
operators/sigmoid_cross_entropy_with_logits/
├── op_kernel/
│   ├── arch35/
│   │   ├── sigmoid_cross_entropy_with_logits_tilingdata.h
│   │   ├── sigmoid_cross_entropy_with_logits_tiling_key.h
│   │   └── sigmoid_cross_entropy_with_logits_regbase.h
│   └── sigmoid_cross_entropy_with_logits_apt.cpp
├── op_host/
│   ├── arch35/
│   │   ├── sigmoid_cross_entropy_with_logits_tiling_arch35.h
│   │   └── sigmoid_cross_entropy_with_logits_tiling_arch35.cpp
│   ├── CMakeLists.txt
│   └── sigmoid_cross_entropy_with_logits_def.cpp
├── CMakeLists.txt
├── run.sh
├── gen_golden.py
└── docs/
    ├── DESIGN.md
    ├── PLAN.md
    └── environment.json
```

### 2.3 VF 计算链路

```cpp
__VEC_SCOPE__ {
    // Load predict and target from UB
    DataCopy<DTYPE, LoadDist::DIST_NORM>(vregX, input0UbAddr + offset);
    DataCopy<DTYPE, LoadDist::DIST_NORM>(vregZ, input1UbAddr + offset);
    
    // 升精度至 FP32（如果需要）
    Cast<float, DTYPE>(vregX_fp32, vregX, mask);
    Cast<float, DTYPE>(vregZ_fp32, vregZ, mask);
    
    // 计算：max(x, 0)
    Duplicate<float>(vregZero, 0.0f, mask);
    Max<float>(vregMax, vregX_fp32, vregZero, mask);
    
    // 计算：abs(x)
    Abs<float>(vregAbs, vregX_fp32, mask);
    
    // 计算：-abs(x)
    Muls<float>(vregNegAbs, vregAbs, -1.0f, mask);
    
    // 计算：exp(-abs(x))
    Exp<float>(vregExp, vregNegAbs, mask);
    
    // 计算：1 + exp(-abs(x))
    Adds<float>(vregAdd1, vregExp, 1.0f, mask);
    
    // 计算：log(1 + exp(-abs(x)))
    Ln<float>(vregLog, vregAdd1, mask);
    
    // 计算：x * z
    Mul<float>(vregMul, vregX_fp32, vregZ_fp32, mask);
    
    // 计算：max(x, 0) - x * z
    Sub<float>(vregSub, vregMax, vregMul, mask);
    
    // 计算：max(x, 0) - x * z + log(...)
    Add<float>(vregLoss, vregSub, vregLog, mask);
    
    // Cast back to original dtype
    Cast<DTYPE, float>(vregOut, vregLoss, mask);
    
    // Store to output0Ub
    DataCopy<DTYPE, StoreDist::DIST_NORM_B32>(output0UbAddr + offset, vregOut, mask);
}
```

---

## 3. 实施计划

### 3.1 开发阶段

| 阶段 | 任务 | 验收标准 |
|------|------|---------|
| Step A | 创建工程骨架（基于模板） | 空 Kernel 编译通过 |
| Step B | 添加 Tiling 结构体和 Host 侧计算 | 编译通过 |
| Step C | 添加 Kernel VF 计算逻辑 | 编译通过 |
| Step D | 功能测试 | Level 0-2 测试通过 |

### 3.2 测试计划

- Level 0：8-16 元素（基础功能）
- Level 1：1K 元素（典型场景）
- Level 2：极值/零值（边界情况）
- 非对齐场景测试

---

## 4. 精度策略

### 4.1 精度保证措施

1. **内部计算使用 FP32**：即使输入为 FP16，内部计算升级到 FP32 以保证数值稳定性
2. **Exp/Ln 数值稳定**：使用标准 VF API，内置数值保护
3. **精度转换 Trait**：使用 castTrait0（FP16→FP32）和 castTrait1（FP32→FP16）

### 4.2 精度验证标准

参考 ops-precision-standard：
- FP16：rtol=1e-3, atol=1e-3
- FP32：rtol=1e-5, atol=1e-5

---

## 5. 确认清单

- [x] 使用 regbase VF API（Ascend950）
- [x] Elewise 算子，输入 reshape 为 1 维
- [x] UB 切分为 3 块（input0Ub, input1Ub, output0Ub）
- [x] 开启 Double Buffer（bufferNum=2）
- [x] 文件目录格式严格按照 swiglu_mx_quant_with_dual_axis
- [x] VF 计算链路完整（包含所有必需的 API）
- [x] 精度策略合理（内部使用 FP32）