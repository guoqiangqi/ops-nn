# SoftplusV2 设计文档

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | SoftplusV2 |
| 算子类别 | Elementwise 逐元素计算 |
| 支持数据类型 | fp16 / fp32 / bf16 |
| **目标芯片** | Ascend910B3 |
| **目标架构** | arch32 (DAV_C220) |

### 1.2 算子功能

SoftplusV2 是 Softplus 激活函数的实现，对标 PyTorch `torch.nn.Softplus`。Softplus 是 ReLU 的平滑近似，广泛用于深度学习模型中需要平滑非线性变换的场景。支持 beta 和 threshold 两个属性参数，当 `beta * x` 超过 threshold 时直接输出 x 避免数值溢出。

### 1.3 数学公式

$$
y_i = \begin{cases} \frac{1}{\beta} \cdot \ln(1 + e^{\beta \cdot x_i}) & \text{when } \beta \cdot x_i \leq threshold \\ x_i & \text{when } \beta \cdot x_i > threshold \end{cases}
$$

其中 beta 为缩放因子（默认 1.0），threshold 为线性化阈值（默认 20.0）。

---

## 2. 架构设计

### 2.1 逻辑视图

**模块职责**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_host** | Host 侧逻辑：算子定义、Tiling 切分、Shape 推导 | `softplus_v2_def.cpp`, `softplus_v2_tiling.cpp`, `softplus_v2_tiling.h`, `softplus_v2_infershape.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 计算逻辑 | `softplus_v2_arch32.cpp`, `arch32/softplus_v2.h`, `arch32/softplus_v2_tiling_key.h`, `arch32/softplus_v2_tiling_data.h` |

**模块依赖**：

```
aclnnSoftplusV2GetWorkspaceSize() ──> op_host (Tiling)
aclnnSoftplusV2() ──> op_kernel (Kernel执行)
```

### 2.2 开发视图

```
softplus_v2/
├── CMakeLists.txt
├── README.md
├── examples/
│   └── test_aclnn_softplus_v2.cpp
├── op_host/
│   ├── softplus_v2_def.cpp
│   ├── softplus_v2_infershape.cpp
│   └── arch32/
│       ├── softplus_v2_tiling.cpp
│       └── softplus_v2_tiling.h
├── op_kernel/
│   ├── softplus_v2_arch32.cpp
│   └── arch32/
│       ├── softplus_v2.h
│       ├── softplus_v2_tiling_key.h
│       └── softplus_v2_tiling_data.h
├── tests/
│   ├── ut/
│   └── st/
└── docs/
    ├── REQUIREMENTS.md
    ├── DESIGN.md
    ├── PLAN.md
    ├── TEST.md
    └── LOG.md
```

### 2.3 运行视图

**数据流**：

```
GM (Global Memory)
  |
  | DataCopyPad (GM -> UB)
  v
UB (Unified Buffer)
  |
  | [可选] Cast(fp16/bf16 -> fp32)
  | Muls(beta * x)
  | Exp(exp(beta * x))
  | Adds(1 + exp(beta * x))
  | Log(ln(1 + exp(beta * x)))
  | Muls((1/beta) * ln(...))
  | Compare + Select(条件选择)
  | [可选] Cast(fp32 -> fp16/bf16)
  v
UB (Unified Buffer)
  |
  | DataCopyPad (UB -> GM)
  v
GM (Global Memory)
```

**执行流程**：

```
aclnnSoftplusV2GetWorkspaceSize()
     |
     |---> op_host/softplus_v2_def.cpp: 获取算子定义
     |---> op_host/arch32/softplus_v2_tiling.cpp: 计算 Tiling 参数 -> 生成 TilingData
     v
aclnnSoftplusV2()
     |
     |---> 加载 Kernel 二进制
     |---> 传递 TilingData 到 Device
     v
NPU Device 执行
     |---> 读取 TilingData
     |---> GM -> UB 数据搬运
     |---> 执行 Softplus 计算逻辑
     |---> UB -> GM 结果写回
```

### 2.4 用户视图

| 调用方式 | 说明 |
|---------|------|
| **ACLNN 调用** | 通过 aclnnSoftplusV2GetWorkspaceSize + aclnnSoftplusV2 调用 |

---

## 3. 实现方案

### 3.1 模板划分总览

**TilingKey 设计**：基于输入数据类型划分模板，不同 dtype 对应不同计算路径。

**模板参数定义**：

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| D_T_X | DataType | {float, half, bfloat16_t} | 输入数据类型 |

**模板划分表**：

| TilingKey | 触发条件 | 计算精度 | 说明 |
|-----------|---------|---------|------|
| TilingKey_0 (FP32直算) | dtype == float | fp32 原生计算 | 无需精度转换，直接在 fp32 上计算 |
| TilingKey_1 (FP16提升FP32) | dtype == half | fp16 输入 -> Cast fp32 -> 计算 -> Cast fp16 输出 | 需要额外 Cast buffer，防止 Exp 溢出 |
| TilingKey_2 (BF16提升FP32) | dtype == bfloat16_t | bf16 输入 -> Cast fp32 -> 计算 -> Cast bf16 输出 | 需要额外 Cast buffer，防止 Exp 溢出 |

### 3.2 TilingData 结构体

**文件位置**：`op_kernel/arch32/softplus_v2_tiling_data.h`

```cpp
struct SoftplusV2TilingData {
    uint64_t totalLength;     // 总元素个数
    uint32_t tileLength;      // 单次处理元素个数（对齐后）
    uint32_t tileNum;         // 每个核的 tile 数量
    uint32_t lastTileLength;  // 最后一个 tile 的实际元素个数
    float beta;               // 缩放因子
    float threshold;          // 线性化阈值
    float invBeta;            // 1.0 / beta，预计算避免 Kernel 中除法
};
```

---

### 3.3 TilingKey_0：FP32 直算路径

#### 3.3.1 触发条件

`input.dtype == DT_FLOAT`

#### 3.3.2 Host 侧 Tiling

**多核切分策略**：

- 切分维度：将 totalLength 按元素均匀分配给多个 AI Core
- AI Core 数量：通过 `context->GetPlatformInfo()` 获取可用核数（910B3 通常 24 核）
- 每核任务量：`elementsPerCore = ceil(totalLength / usedCoreNum)`
- 负载均衡：最后一个核处理剩余元素

**UB 切分策略**：

- UB 容量：192KB（Ascend 910B）
- Buffer 数量：5 个（详见内存管理）
- Double Buffer：inQueue depth=2, outQueue depth=2
- 单次处理量计算：

```
UB_SIZE = 192 * 1024  // 192KB = 196608
// FP32 路径 Buffer 需求：
//   inQueue (depth=2): 2 * tileLength * 4
//   outQueue (depth=2): 2 * tileLength * 4
//   tmpBuf (depth=1):   1 * tileLength * 4    (beta*x / exp / log 等中间结果)
//   cmpMask:            ceil(tileLength / 8) 对齐 256B  (Compare 输出 bit 掩码)
// 主 buffer: 5 * tileLength * 4 = 20 * tileLength
// cmpMask ≈ tileLength / 8（较小，但必须计入）
// 近似: 20 * tileLength + tileLength/8 ≤ 196608
// tileLength ≈ 9753，对齐到 64 元素 (Compare 256B 对齐): tileLength = 9728
// 验证: 20*9728 + 1280 = 195840 ≤ 196608 ✓
```

**文件**: `op_host/arch32/softplus_v2_tiling.cpp`

```cpp
// 设置 TilingKey
uint32_t D_T_X = static_cast<int>(dtype_x);
ASCENDC_TPL_SEL_PARAM(context, D_T_X);

// 计算 Tiling 参数
uint32_t typeSize = sizeof(float);  // 4
uint32_t alignNum = 32 / typeSize;  // 8
constexpr uint32_t BUFFER_NUM = 5;  // 2(in) + 2(out) + 1(tmp)
uint32_t maxTileLength = UB_SIZE / (BUFFER_NUM * typeSize);
// 还需扣除 cmpMask 空间: ceil(maxTileLength/8) aligned 256
// 迭代求解或保守取值
uint32_t cmpMaskSize = ((maxTileLength / 8 + 255) / 256) * 256;
maxTileLength = (UB_SIZE - cmpMaskSize) / (BUFFER_NUM * typeSize);
maxTileLength = (maxTileLength / 64) * 64;  // 对齐到 64 元素 (Compare 256B 对齐)

uint64_t elementsPerCore = (totalLength + usedCoreNum - 1) / usedCoreNum;
uint32_t tileNum = (elementsPerCore + maxTileLength - 1) / maxTileLength;
uint32_t tileLength = (elementsPerCore / tileNum / alignNum) * alignNum;
```

#### 3.3.3 Kernel 侧实现

**计算流程（6步）**：

```
1. tmp = Muls(x, beta)                // beta * x
2. tmp2 = Exp(tmp)                     // exp(beta * x)
3. tmp2 = Adds(tmp2, 1.0f)            // 1 + exp(beta * x)
4. tmp2 = Log(tmp2)                    // ln(1 + exp(beta * x))
5. tmp2 = Muls(tmp2, invBeta)         // (1/beta) * ln(...)
6. y = Select(cmp, tmp2, x)           // beta*x <= threshold ? tmp2 : x
```

#### 3.3.4 API 映射

| 计算步骤 | Ascend C API | 输入 | 输出 | 说明 |
|---------|-------------|------|------|------|
| beta * x | `Muls<float>(tmp, x, beta, count)` | x | tmp | 标量乘法 |
| Compare | `Compare<float>(cmpMask, tmp, threshold, CMPMODE::LE, count)` | tmp | cmpMask | beta*x <= threshold |
| exp(beta*x) | `Exp<float>(tmp2, tmp, count)` | tmp | tmp2 | 指数运算 |
| 1 + exp | `Adds<float>(tmp2, tmp2, 1.0f, count)` | tmp2 | tmp2 | 加常数 1 |
| ln(1+exp) | `Log<float>(tmp2, tmp2, count)` | tmp2 | tmp2 | 自然对数 |
| (1/beta)*ln | `Muls<float>(tmp2, tmp2, invBeta, count)` | tmp2 | tmp2 | 标量乘法 |
| 条件选择 | `Select<float>(y, cmpMask, tmp2, x, count)` | cmpMask, tmp2, x | y | 根据条件选择输出 |

**说明**：
- 使用 `Muls` 而非 `Mul + Duplicate` 实现标量乘法，节省 buffer 和指令数
- 使用 `Adds` 而非 `Add + Duplicate` 实现加常数，同样节省资源
- `invBeta = 1.0f / beta` 在 Host 侧预计算，避免 Kernel 中除法
- Compare API 需要 256 字节对齐，count 需对齐到 64 元素（fp32）

#### 3.3.5 数据流设计

```
CopyIn:  DataCopyPad: GM(x) -> UB(inQueue)
Compute:
  1. DeQue(inQueue) -> xLocal
  2. AllocTensor(outQueue) -> yLocal
  3. tmp = Muls(xLocal, beta)         // beta * x
  4. Compare(cmpMask, tmp, threshold) // 生成比较掩码
  5. Exp(tmp, tmp)                    // exp(beta*x), 复用 tmp
  6. Adds(tmp, tmp, 1.0f)            // 1 + exp(beta*x)
  7. Log(tmp, tmp)                    // ln(1 + exp(beta*x))
  8. Muls(tmp, tmp, invBeta)         // (1/beta) * ln(...)
  9. Select(yLocal, cmpMask, tmp, xLocal) // 条件选择
  10. EnQue(outQueue, yLocal)
  11. FreeTensor(xLocal)
CopyOut: DataCopyPad: UB(outQueue) -> GM(y)
```

#### 3.3.6 内存管理

| Buffer | 类型 | 大小计算 | 说明 |
|--------|------|---------|------|
| **inQueue** | `TQue<VECIN, 2>` | `2 * tileLength * sizeof(float)` | 输入 Double Buffer |
| **outQueue** | `TQue<VECOUT, 2>` | `2 * tileLength * sizeof(float)` | 输出 Double Buffer |
| **tmpBuf** | `TBuf<VECCALC>` | `tileLength * sizeof(float)` | 中间计算 buffer (beta*x, exp, log等) |
| **cmpMask** | `TBuf<VECCALC>` | `ceil(tileLength / 8)` 对齐 256B | Compare 输出的 bit 掩码，供 Select 使用 |

**cmpMask 为什么不能省略**：Compare 输出的 `LocalTensor<uint8_t>` 存储在 UB 中。cmpMask 从 Compare 步骤创建，到 Select 步骤才被消费，期间 tmpBuf 持续用于 Exp→Adds→Log→Muls 计算链，两者同时存活、不能共享，必须独立分配。

**各步骤 Buffer 生存周期**：

```
步骤              xLocal(inQ)  tmpBuf    cmpMask   yLocal(outQ)
────────────────────────────────────────────────────────────────
1. Muls(x,beta)   读           写        -          -
2. Compare         -            读        写(创建)    -
3. Exp(tmp,tmp)    -            读写      存活        -
4. Adds(tmp,1)     -            读写      存活        -
5. Log(tmp,tmp)    -            读写      存活        -
6. Muls(tmp,inv)   -            读写      存活        -
7. Select          读           读        读(释放)    写
────────────────────────────────────────────────────────────────
```

**总 UB 使用量**：

```
fp32: 5 * tileLength * 4 + ceil(tileLength / 8) aligned 256B
tileLength = 9728 时:
  主 buffer: 20 * 9728 = 194,560 bytes
  cmpMask:   ceil(9728 / 8) = 1216 → 对齐 256B = 1,280 bytes
  合计: 195,840 bytes ≤ 196,608 (192KB) ✓
```

---

### 3.4 TilingKey_1：FP16 提升 FP32 路径

#### 3.4.1 触发条件

`input.dtype == DT_FLOAT16`

#### 3.4.2 Host 侧 Tiling

**UB 切分策略**（与 FP32 路径的差异）：

FP16 输入需要额外的 Cast buffer 用于 fp16 <-> fp32 转换，计算在 fp32 上进行。

```
Buffer 需求：
  inQueue (depth=2): 2 * tileLength * sizeof(half) = 4 * tileLength
  outQueue (depth=2): 2 * tileLength * sizeof(half) = 4 * tileLength
  castBuf (depth=1): tileLength * sizeof(float) = 4 * tileLength   // Cast 后 fp32 数据
  tmpBuf (depth=1): tileLength * sizeof(float) = 4 * tileLength    // 中间计算
  cmpMask: ceil(tileLength / 8) 对齐 256B                           // Compare bit 掩码
主 buffer: 16 * tileLength
近似: 16 * tileLength + tileLength/8 ≤ 196608
tileLength ≈ 12165，对齐到 64 元素 (Compare 256B 对齐): tileLength = 12160
验证: 16*12160 + 1536 = 196,096 ≤ 196,608 ✓
```

#### 3.4.3 Kernel 侧实现

**计算流程（额外 Cast 步骤）**：

```
1. xFp32 = Cast<float, half>(x, CAST_NONE)           // fp16 -> fp32
2. tmp = Muls(xFp32, beta)                             // beta * x
3. Compare(cmpMask, tmp, threshold, LE)                 // beta*x <= threshold
4. Exp(tmp, tmp)                                        // exp(beta*x)
5. Adds(tmp, tmp, 1.0f)                                // 1 + exp(beta*x)
6. Log(tmp, tmp)                                        // ln(1 + exp(beta*x))
7. Muls(tmp, tmp, invBeta)                              // (1/beta) * ln(...)
8. Select(xFp32, cmpMask, tmp, xFp32)                  // 条件选择（fp32）
9. y = Cast<half, float>(xFp32, CAST_ROUND)            // fp32 -> fp16
```

#### 3.4.4 API 映射

| 计算步骤 | Ascend C API | 说明 |
|---------|-------------|------|
| fp16->fp32 | `Cast<float, half>(xFp32, xHalf, CAST_NONE, count)` | 低精度到高精度，无损 |
| beta*x | `Muls<float>(tmp, xFp32, beta, count)` | fp32 标量乘法 |
| Compare | `Compare<float>(cmpMask, tmp, threshold, CMPMODE::LE, count)` | fp32 比较 |
| exp | `Exp<float>(tmp, tmp, count)` | fp32 指数 |
| 1+exp | `Adds<float>(tmp, tmp, 1.0f, count)` | fp32 加常数 |
| ln | `Log<float>(tmp, tmp, count)` | fp32 对数 |
| 1/beta*ln | `Muls<float>(tmp, tmp, invBeta, count)` | fp32 标量乘法 |
| Select | `Select<float>(xFp32, cmpMask, tmp, xFp32, count)` | fp32 条件选择 |
| fp32->fp16 | `Cast<half, float>(yHalf, xFp32, CAST_ROUND, count)` | 高精度到低精度，需舍入 |

#### 3.4.5 数据流设计

```
CopyIn:  DataCopyPad: GM(x_fp16) -> UB(inQueue_fp16)
Compute:
  1. DeQue(inQueue) -> xHalf
  2. AllocTensor(outQueue) -> yHalf
  3. Cast<float, half>(xFp32, xHalf, CAST_NONE)      // fp16 -> fp32
  4. Muls(tmp, xFp32, beta)                            // beta * x
  5. Compare(cmpMask, tmp, threshold, LE)              // 生成掩码
  6. Exp(tmp, tmp)                                      // exp(beta*x)
  7. Adds(tmp, tmp, 1.0f)                              // 1 + exp
  8. Log(tmp, tmp)                                      // ln(1+exp)
  9. Muls(tmp, tmp, invBeta)                            // (1/beta) * ln
  10. Select(xFp32, cmpMask, tmp, xFp32)               // 条件选择
  11. Cast<half, float>(yHalf, xFp32, CAST_ROUND)      // fp32 -> fp16
  12. EnQue(outQueue, yHalf)
  13. FreeTensor(xHalf)
CopyOut: DataCopyPad: UB(outQueue_fp16) -> GM(y_fp16)
```

#### 3.4.6 内存管理

| Buffer | 类型 | 大小计算 | 说明 |
|--------|------|---------|------|
| **inQueue** | `TQue<VECIN, 2>` | `2 * tileLength * sizeof(half)` | fp16 输入 Double Buffer |
| **outQueue** | `TQue<VECOUT, 2>` | `2 * tileLength * sizeof(half)` | fp16 输出 Double Buffer |
| **castBuf** | `TBuf<VECCALC>` | `tileLength * sizeof(float)` | Cast 后 fp32 数据 + 条件选择结果 |
| **tmpBuf** | `TBuf<VECCALC>` | `tileLength * sizeof(float)` | 中间计算 buffer |
| **cmpMask** | `TBuf<VECCALC>` | `ceil(tileLength / 8)` 对齐 256B | Compare 输出的 bit 掩码 |

**cmpMask 生存周期**：同 FP32 路径，Compare 到 Select 期间 tmpBuf 持续使用，不能共享。

**总 UB 使用量**：

```
fp16: 2*2*tileLength(in) + 2*2*tileLength(out) + 4*tileLength(cast) + 4*tileLength(tmp) + cmpMask
    = 16*tileLength + ceil(tileLength/8) aligned 256B
tileLength = 12224 时:
  主 buffer: 16 * 12224 = 195,584 bytes
  cmpMask:   ceil(12224 / 8) = 1528 → 对齐 256B = 1,536 bytes
  合计: 197,120 > 196,608 ✗
tileLength = 12160 时:
  主 buffer: 16 * 12160 = 194,560 bytes
  cmpMask:   ceil(12160 / 8) = 1520 → 对齐 256B = 1,536 bytes
  合计: 196,096 ≤ 196,608 ✓
对齐到 64 元素: tileLength = 12160
```

---

### 3.5 TilingKey_2：BF16 提升 FP32 路径

#### 3.5.1 触发条件

`input.dtype == DT_BF16`

#### 3.5.2 说明

BF16 路径与 FP16 路径（TilingKey_1）结构完全相同，差异仅在于：

| 差异项 | FP16 路径 | BF16 路径 |
|-------|----------|----------|
| 输入类型 | `half` | `bfloat16_t` |
| Cast 输入 | `Cast<float, half>(..., CAST_NONE)` | `Cast<float, bfloat16_t>(..., CAST_NONE)` |
| Cast 输出 | `Cast<half, float>(..., CAST_ROUND)` | `Cast<bfloat16_t, float>(..., CAST_ROUND)` |
| sizeof(T) | 2 | 2 |

UB 切分、Buffer 规划、API 映射、数据流设计均与 TilingKey_1 相同，tileLength 计算公式一致。

#### 3.5.3 内存管理

与 TilingKey_1 完全相同，sizeof(bfloat16_t) == sizeof(half) == 2。cmpMask 同样需要独立分配，tileLength = 12160。

---

## 4. 性能优化

### 4.1 并行策略

**多核并行**：
- 将总元素数 totalLength 均匀分配给可用的 AI Core
- 每个 AI Core 独立处理分配到的数据段，无核间通信
- element-wise 算子天然支持完全并行，无数据依赖

**SIMD 并行**：
- 使用向量 API（Muls, Exp, Adds, Log, Select 等），单条指令处理多个元素
- fp32: 每次处理 8 个元素（32B / 4B）
- fp16/bf16: Cast 后在 fp32 上计算，每次处理 8 个 fp32 元素

### 4.2 流水线设计

**Double Buffer 优化**：
- inQueue 和 outQueue 均使用 depth=2，实现 MTE2/MTE3 与 Vector 计算并行
- tmpBuf 和 castBuf 使用 TBuf depth=1（纯计算 buffer，无需与 MTE 并行）

**流水线时序**：

```
Tile 0: [MTE2-CopyIn-B0][Vector-Compute-B0][MTE3-CopyOut-B0]
Tile 1:                  [MTE2-CopyIn-B1][Vector-Compute-B1][MTE3-CopyOut-B1]
Tile 2:                                   [MTE2-CopyIn-B0][Vector-Compute-B0]...
```

### 4.3 计算优化

- **预计算 invBeta**：Host 侧计算 `invBeta = 1.0f / beta`，避免 Kernel 中除法
- **标量 API 优化**：使用 `Muls/Adds` 替代 `Duplicate + Mul/Add`，节省指令数和 buffer
- **Buffer 复用**：tmp buffer 在计算链中复用（Muls -> Exp -> Adds -> Log -> Muls -> Select）

---

## 5. 风险评估

### 5.1 API 风险

| 风险项 | 说明 | 影响 |
|-------|------|------|
| Compare 256B 对齐 | Compare API 要求 count 对齐到 256 字节 | tileLength 需对齐到 64 元素(fp32) |
| Exp 溢出 | fp16/bf16 下 exp 结果可能超出表示范围 | 通过 Cast 到 fp32 计算规避 |
| Log 精度 | Log(1+x) 在 x 接近 0 时可能有精度损失 | fp32 计算精度足够，fp16/bf16 通过 Cast 保精度 |

### 5.2 精度风险

| 风险项 | 说明 | 影响 |
|-------|------|------|
| fp16 Cast 舍入 | fp32 -> fp16 Cast 使用 CAST_ROUND 会引入舍入误差 | 在 atol=0.001 精度要求内可接受 |
| bf16 Cast 舍入 | fp32 -> bf16 Cast 使用 CAST_ROUND 会引入舍入误差 | 在 atol=0.001 精度要求内可接受 |
| threshold 边界 | beta*x 恰好等于 threshold 时的分支选择 | 使用 LE 比较，与 PyTorch 行为一致 |

### 5.3 应对措施

1. **Exp 溢出**：fp16/bf16 全部 Cast 到 fp32 计算，利用 threshold 分支在大值时直接返回 x
2. **Compare 对齐**：tileLength 在 Host 侧 Tiling 时对齐到 64 元素（fp32 下 256 字节对齐）
3. **精度验证**：使用 PyTorch CPU fp32 结果作为标杆，按需求文档 atol/rtol 标准验证

---

## 6. 交付件清单

**必需**：`op_host/`, `op_kernel/`, `tests/`, `CMakeLists.txt`

**可选**：`op_api/`（框架可自动生成）

---

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT开发 | ST用例 |
|------|------|---------|--------|-------|
| 迭代一 | 骨架搭建 | TilingKey_0 (fp32直算) + 预埋骨架 | op_host 核心路径UT | L0标准用例（基础shape + fp32） |
| 迭代二 | 策略整合 | 整合 TilingKey_1 + TilingKey_2（fp16/bf16 提升fp32） | Tiling 分支覆盖（多TilingKey） | 多shape用例（fp32） |
| 迭代三 | 全量覆盖 | 全 TilingKey + 全 dtype + 边界处理 | 全覆盖UT | 全dtype + 边界用例 |
