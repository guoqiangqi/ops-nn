# qbmm_gelu_dynamicmxquant 融合算子详细设计文档

**文档版本**: v1.0
**创建日期**: 2026-06-01
**目标平台**: Ascend950 (arch35)
**算子类型**: 融合算子
**关联需求**: [需求分析文档](./qbmm_gelu_dynamicmxquant_REQUIREMENT_ANALYSIS.md)

---

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| **算子名称** | qbmm_gelu_dynamicmxquant |
| **算子功能** | FP8量化矩阵乘法 + GELU激活 + 动态MX量化融合算子 |
| **数学公式** | `y, y_scale = DynamicMXQuant(GELU(DequantMatmul(x1, x2, x1_scale, x2_scale)))` |
| **目标芯片** | **Ascend950PR** (Prefill场景) |
| **架构代际** | **arch35** (NpuArch::DAV_3510) |
| **开发难度** | **Level 5** (融合算子，多模块协同) |
| **预估周期** | 23-35天 |

**架构映射**（从需求分析文档追溯）:

| 芯片号 | 架构 | 编译宏 |
|-------|------|--------|
| **Ascend950PR** | **arch35** | **DAV_3510** |

> **关键**: 算子实现必须严格针对 **arch35** 目录，利用 Ascend950 独有的 FP8、Regbase、E8M0 支持。

---

### 1.2 功能描述

**融合算子计算流程**:

```
┌─────────────────────────────────────────────────────────────────┐
│ 输入: x1(FP8), x2(FP8), x1_scale(E8M0), x2_scale(E8M0)         │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│  Step 1: FP8量化矩阵乘法 (QBMM)                                 │
│  - Dequant: FP8 → BF16/FP16 (使用scale反量化)                  │
│  - Matmul: BF16/FP16 矩阵乘法 (利用 Cube 单元)                 │
│  - 输出: BF16/FP16 [M, N]                                      │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│  Step 2: GELU激活函数                                           │
│  - GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))                  │
│  - 输入: BF16/FP16 [M, N]                                      │
│  - 输出: BF16/FP16 [M, N]                                      │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│  Step 3: 动态MX量化 (DynamicMXQuant)                           │
│  - Calculate Scale: Max(abs(block)) → E8M0 scale              │
│  - Quantize: BF16/FP16 → FP8_E4M3FN (使用scale量化)            │
│  - 输出: y(FP8_E4M3FN), y_scale(FP8_E8M0)                     │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ 输出: y(FP8_E4M3FN), y_scale(FP8_E8M0)                         │
└─────────────────────────────────────────────────────────────────┘
```

**融合优势**:
1. **减少搬运**: Matmul结果无需搬运回GM，直接在UB/L1继续计算
2. **内存节省**: 避免FP16/BF16中间结果占用大量显存
3. **流水线并行**: Matmul、GELU、Quant 三级流水线
4. **硬件加速**: 充分利用 Ascend950 的 FP8 Cube 单元和 Regbase

---

## 2. 架构设计

### 2.1 逻辑架构视图

**算子模块化架构**:

```
qbmm_gelu_dynamicmxquant/
│
├── op_kernel/               # Kernel实现层
│   ├── arch35/              # Ascend950专用实现
│   │   ├── qbmm_gelu_mx_quant.cpp         # 主Kernel入口
│   │   ├── qbmm_gelu_mx_quant_tiling_key.h  # TilingKey定义
│   │   ├── qbmm_gelu_mx_quant_tiling_data.h # TilingData结构
│   │   ├── qbmm_module.h                  # Matmul模块
│   │   ├── gelu_module.h                  # GELU模块
│   │   ├── mx_quant_module.h              # MX量化模块
│   │   └── pipeline_scheduler.h           # 流水线调度
│   │
│   └── common/              # 通用辅助函数
│       ├── fp8_utils.h      # FP8格式转换
│       ├── mx_scale_utils.h # MX scale计算
│
├── op_host/                 # Host侧实现
│   ├── arch35/              # Ascend950 Tiling策略
│   │   ├── qbmm_gelu_mx_quant_tiling_arch35.cpp  # Tiling实现
│   │   ├── qbmm_gelu_mx_quant_infershape.cpp     # Shape推导
│   │
│   ├── qbmm_gelu_mx_quant_def.cpp        # 算子定义
│   ├── qbmm_gelu_mx_quant_tiling.cpp     # 通用Tiling
│
├── op_api/                  # ACLNN接口层
│   ├── aclnn_qbmm_gelu_mx_quant.cpp      # ACLNN接口
│   ├── qbmm_gelu_mx_quant.cpp            # OpAPI封装
│
└── tests/                   # 测试
    ├── ut/                  # 单元测试
    ├── st/                  # 系统测试
    └── examples/            # 示例代码
```

**模块职责划分**:

| 模块 | 职责 | 实现方式 |
|-----|------|---------|
| **qbmm_module** | FP8量化矩阵乘法 | CMCT框架（参考quant_batch_matmul_inplace_add） |
| **gelu_module** | GELU激活计算 | TensorAPI (atvoss) 框架 |
| **mx_quant_module** | 动态MX量化 | Basic API + Regbase |
| **pipeline_scheduler** | 流水线调度 | 自定义调度器 |

---

### 2.2 物理架构视图

**Ascend950 硬件资源映射**:

```
┌────────────────────────────────────────────────────────────────┐
│                    Ascend950 硬件架构                           │
├────────────────────────────────────────────────────────────────┤
│  AI Core (24-48核)                                             │
│  ├─ Cube 单元: Matmul计算 (FP8/BF16)                          │
│  ├─ Vector 单元: GELU/Quant计算                               │
│  ├─ L0 Cache: Matmul中间结果 (约 2MB)                         │
│  ├─ L1 Cache: Matmul数据缓存 (约 2MB)                         │
│  └─ UB (Unified Buffer): GELU/Quant计算 (约 1MB)              │
│                                                                │
│  Global Memory (GM)                                            │
│  ├─ 输入数据: x1, x2, scales                                  │
│  ├─ 输出数据: y, y_scale                                      │
│  └─ Workspace: 中间计算空间                                   │
└────────────────────────────────────────────────────────────────┘
```

**数据流路径**:

```
GM → L1 → L0 (Matmul) → UB (GELU) → UB (Quant) → GM
```

**内存层次利用策略**:

1. **Matmul阶段**:
   - 输入 x1, x2: GM → L1 → L0
   - Matmul计算: L0 Cube单元
   - Matmul输出: L0 → UB (不回GM)

2. **GELU阶段**:
   - 输入: UB (Matmul输出)
   - GELU计算: UB Vector单元
   - GELU输出: UB (不回GM)

3. **Quant阶段**:
   - 输入: UB (GELU输出)
   - Scale计算: UB Vector单元
   - Quant计算: UB → GM

---

### 2.3 数据流视图

**完整数据流图**:

```
┌─────────┐  x1(FP8)   ┌─────────┐  dequant   ┌──────────┐
│   GM    │──────────→│  L1     │──────────→│  L0      │
│ (x1)    │           │ Buffer  │           │ (Cube)   │
└─────────┘           └─────────┘           └──────────┘
                                                    ↓ matmul
┌─────────┐  x2(FP8)   ┌─────────┐  dequant   ┌──────────┐
│   GM    │──────────→│  L1     │──────────→│  L0      │
│ (x2)    │           │ Buffer  │           │ (Cube)   │
└─────────┘           └─────────┘           └──────────┘
                                                    ↓
                                              ┌──────────┐
                                              │   UB     │
                                              │(Matmul   │
                                              │ Result)  │
                                              └──────────┘
                                                    ↓ gelu
                                              ┌──────────┐
                                              │   UB     │
                                              │(GELU     │
                                              │ Result)  │
                                              └──────────┘
                                                    ↓ quant
                                              ┌──────────┐
                                              │   UB     │──────────→ GM (y)
                                              │(Quant)   │
                                              └──────────┘──────────→ GM (y_scale)
```

**关键优化点**:

1. **Matmul → GELU**: L0结果直接搬运到UB，避免GM搬运
2. **GELU → Quant**: UB内数据复用，无需额外搬运
3. **流水线**: Cube和Vector单元并行工作

---

### 2.4 开发架构视图

**实现技术栈**:

| 模块 | 技术栈 | 参考实现 |
|-----|--------|---------|
| **Matmul** | **CMCT框架** | quant_batch_matmul_inplace_add |
| **GELU** | **TensorAPI (atvoss)** | gelu/op_kernel/gelu_apt.cpp |
| **Quant** | **Basic API + Regbase** | grouped_dynamic_mx_quant |
| **Tiling** | **模板编程 + if constexpr** | mat_mul_v3 arch35 |

**代码组织原则**:

1. **arch35目录**: 所有实现放在 `arch35/` 目录下
2. **模块化**: 每个子功能独立模块，便于复用和调试
3. **流水线调度**: 统一的调度器管理各模块执行顺序

---

## 3. 实现方案

### 3.1 模板划分

**算子类别判断**:

本算子属于 **融合算子**，涉及多个子算子组合：

| 子算子类别 | 算子类型 | 实现框架 |
|-----------|---------|---------|
| Matmul | 矩阵乘类 | CMCT框架（Cube计算） |
| GELU | 逐元素类 | TensorAPI框架 |
| DynamicMXQuant | 归约+量化类 | Basic API + Regbase |

**模板选择策略**:

1. **Matmul模块**: 使用 CMCT `BlockMmadMx` 模板
2. **GELU模块**: 使用 TensorAPI `ElementwiseSch16B` 模板
3. **Quant模块**: 使用 Basic API + Regbase 自定义实现

---

### 3.2 TilingData 设计

#### TilingData 结构定义

**文件**: `qbmm_gelu_mx_quant_tiling_data.h`

```cpp
// 标准 C++ struct 定义（禁止使用废弃的宏）
struct QbmmGeluMxQuantTilingData {
    // ===== Matmul Tiling 参数 =====
    uint32_t baseM;          // M轴单次处理大小
    uint32_t baseN;          // N轴单次处理大小
    uint32_t baseK;          // K轴单次处理大小
    uint32_t stepKb;         // K轴切分步长
    uint32_t batchC;         // Batch大小
    
    // ===== GELU Tiling 参数 =====
    uint32_t geluUbFactor;   // GELU单次处理数据量
    uint32_t geluMaxUbCol;   // GELU最大列数
    
    // ===== MX Quant Tiling 参数 =====
    uint32_t blockSize;      // MX量化块大小 (32/64/128)
    uint32_t quantUbFactor;  // Quant单次处理数据量
    uint32_t scaleAlg;       // Scale计算算法 (OCP/cuBLAS)
    uint32_t roundMode;      // 舍入模式
    
    // ===== 流水线参数 =====
    uint32_t usedCoreNum;    // 使用的核数
    uint32_t blockFactor;    // 每个核处理的块数
    uint32_t tailBlockFactor; // 尾核处理块数
    
    // ===== Shape 参数 =====
    uint32_t totalM;         // 总M大小
    uint32_t totalN;         // 总N大小
    uint32_t totalK;         // 总K大小
};
```

**设计要点**:
1. **模块化参数**: Matmul、GELU、Quant各模块独立参数
2. **流水线参数**: 多核切分、流水线调度参数
3. **标准C++定义**: 使用标准 struct，不使用废弃宏

---

#### TilingKey 分支设计

**文件**: `qbmm_gelu_mx_quant_tiling_key.h`

```cpp
// 模板编程方式（禁止使用废弃的 TILING_KEY_IS 宏）

// TPL 参数定义
#define TPL_FP8_E4M3FN_X1  1
#define TPL_FP8_E5M2_X1   2
#define TPL_FP8_E4M3FN_X2  1
#define TPL_FP8_E5M2_X2   2

#define TPL_BLOCK_SIZE_32  32
#define TPL_BLOCK_SIZE_64  64
#define TPL_BLOCK_SIZE_128 128

#define TPL_SCALE_ALG_OCP    1
#define TPL_SCALE_ALG_CUBLAS 2

// Kernel 模板参数
template <
    uint64_t TPL_DTYPE_X1,      // x1数据类型
    uint64_t TPL_DTYPE_X2,      // x2数据类型
    uint64_t TPL_BLOCK_SIZE,    // MX量化块大小
    uint64_t TPL_SCALE_ALG,     // Scale算法
    uint64_t TPL_KERNEL_TYPE    // Kernel类型
>
__global__ __aicore__ void qbmm_gelu_mx_quant_kernel(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1_scale, GM_ADDR x2_scale,
    GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace, GM_ADDR tiling);
```

**分支场景覆盖**:

| 分支维度 | 分支值 | 说明 |
|---------|--------|------|
| **DTYPE_X1** | FP8_E4M3FN / FP8_E5M2 | 输入数据类型 |
| **DTYPE_X2** | FP8_E4M3FN / FP8_E5M2 | 输入数据类型 |
| **BLOCK_SIZE** | 32 / 64 / 128 | MX量化块大小 |
| **SCALE_ALG** | OCP / cuBLAS | Scale计算算法 |
| **KERNEL_TYPE** | FullLoad / SplitK | Kernel类型 |

---

### 3.3 API 映射表

#### Matmul 模块 API

**参考**: `matmul/quant_batch_matmul_inplace_add/op_kernel/arch35/qbmmia_mx_basic_api_cmct.h`

| API 类别 | API 名称 | 用途 | 文档路径 |
|---------|---------|------|---------|
| **CMCT框架** | `BlockMmadMx` | FP8 Matmul计算 | ascendc-docs-search |
| **CMCT框架** | `Kernel::QuantMmBatchMX` | MX量化Matmul Kernel | ascendc-docs-search |
| **CMCT框架** | `QuantBatchMatmulV3Scheduler` | Matmul调度器 | ascendc-docs-search |

**关键API使用**:

```cpp
// Matmul 模块实现（参考 qbmmia_mx_basic_api_cmct.h）
using BlockMmad = Block::BlockMmadMx<
    DispatchPolicy, L1TileShape, L0TileShape, 
    AType, aLayout, BType, bLayout, OutType, cLayout, BiasType, cLayout, void>;

using MatmulKernel = Cmct::Gemm::Kernel::QuantMmBatchMX<
    ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler, true>;
```

---

#### GELU 模块 API

**参考**: `activation/gelu/op_kernel/arch35/gelu_dag.h`

| API 类别 | API 名称 | 用途 | 文档路径 |
|---------|---------|------|---------|
| **TensorAPI** | `GeluOp::GeluDAG<T>` | GELU DAG定义 | ascendc-docs-search |
| **TensorAPI** | `ElementwiseSch16B` | 逐元素调度 | ascendc-docs-search |

**关键API使用**:

```cpp
// GELU 模块实现（参考 gelu_apt.cpp）
using GeluDAG = GeluOp::GeluDAG<half>::OpDag;  // FP16/BF16
ElementwiseSch16B<schMode, GeluDAG> sch(tilingData);
sch.Init(x, y);  // x来自Matmul UB结果
sch.Process();
```

---

#### MX Quant 模块 API

**参考**: `quant/grouped_dynamic_mx_quant/op_kernel/arch35/grouped_dynamic_mx_quant_not_tail_axis_fp8.h`

| API 类别 | API 名称 | 用途 | 文档路径 |
|---------|---------|------|---------|
| **Basic API** | `DataCopyPad` | 数据搬运 | ascendc-api-best-practices |
| **Basic API** | `Cast<fp8_e4m3fn_t, half>` | FP16 → FP8转换 | ascendc-api-best-practices |
| **Basic API** | `ReduceMax<half>` | Max计算（scale） | ascendc-api-best-practices |
| **Regbase** | `SetCtrlSpr` | FP8溢出模式控制 | ascendc-npu-arch |

**关键API使用**:

```cpp
// MX Quant 模块实现（参考 grouped_dynamic_mx_quant_not_tail_axis_fp8.h）
template <typename T, typename U>
class MxQuantModule {
    __aicore__ inline void ComputeOCP(
        int64_t dataLen, int64_t blockCount,
        __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr) {
        
        // 1. 计算Max(abs(block)) → Scale (E8M0)
        LocalTensor<T> xLocal = inQueue.DeQue<T>();
        LocalTensor<half> maxLocal = calcBuf.Get<half>();
        ReduceMax(maxLocal, xLocal, blockCount);  // 计算scale
        
        // 2. Quantize: FP16 → FP8_E4M3FN
        LocalTensor<fp8_e4m3fn_t> yLocal = outQueue.AllocTensor<fp8_e4m3fn_t>();
        Cast(yLocal, xLocal, RoundMode::RINT);  // 量化
        
        // 3. 输出scale (E8M0)
        LocalTensor<uint8_t> scaleLocal = mxScaleQueue.AllocTensor<uint8_t>();
        Cast(scaleLocal, maxLocal, RoundMode::RINT);  // E8M0 scale
    }
};
```

---

### 3.4 数据流设计

#### Matmul → GELU 数据流

**优化策略**: Matmul结果直接搬运到UB，避免GM搬运

```
┌──────────┐
│  L0      │  Matmul结果 (BF16/FP16)
│ (Cube)   │  [baseM, baseN]
└──────────┘
      ↓ DataCopy (L0 → UB)
┌──────────┐
│   UB     │  GELU输入 (BF16/FP16)
│ (Vector) │  [geluUbFactor, geluMaxUbCol]
└──────────┘
      ↓ GELU Compute
┌──────────┐
│   UB     │  GELU输出 (BF16/FP16)
│ (Vector) │  [geluUbFactor, geluMaxUbCol]
└──────────┘
```

**关键API**:

```cpp
// Matmul结果搬运到UB
LocalTensor<half> matmulResultUb = geluInQueue.AllocTensor<half>();
DataCopy(matmulResultUb, matmulResultL0, baseM * baseN);
geluInQueue.EnQue(matmulResultUb);
```

---

#### GELU → Quant 数据流

**优化策略**: UB内数据复用，无需额外搬运

```
┌──────────┐
│   UB     │  GELU输出 (BF16/FP16)
│ (Vector) │  [quantUbFactor, blockSize]
└──────────┘
      ↓ Split into blocks (blockSize=32)
┌──────────┐
│   UB     │  Block数据 (BF16/FP16)
│ (Vector) │  [blockSize]
└──────────┘
      ↓ Quant Compute (Max + Cast)
┌──────────┐
│   UB     │  Quant输出 (FP8_E4M3FN)
│ (Vector) │  [quantUbFactor]
│          │
│   UB     │  Scale输出 (E8M0)
│          │  [quantUbFactor/blockSize]
└──────────┘
      ↓ DataCopy (UB → GM)
┌──────────┐
│   GM     │  最终输出
│          │  y, y_scale
└──────────┐
```

**关键API**:

```cpp
// GELU结果复用，直接开始Quant
LocalTensor<half> geluResultUb = geluOutQueue.DeQue<half>();
LocalTensor<fp8_e4m3fn_t> quantResultUb = quantOutQueue.AllocTensor<fp8_e4m3fn_t>();
Cast(quantResultUb, geluResultUb, RoundMode::RINT);
quantOutQueue.EnQue(quantResultUb);
```

---

### 3.5 内存管理

#### Buffer 规划

**总UB大小**: Ascend950 UB ≈ 1MB (248KB per buffer type)

| Buffer名称 | 用途 | 大小计算 | 说明 |
|-----------|------|---------|------|
| **matmulInQueue** | Matmul输入缓存 | `baseM * baseK * sizeof(fp8_e4m3fn_t)` | FP8输入 |
| **matmulOutQueue** | Matmul输出缓存 | `baseM * baseN * sizeof(half)` | BF16/FP16结果 |
| **geluInQueue** | GELU输入缓存 | `geluUbFactor * sizeof(half)` | 复用matmulOutQueue |
| **geluOutQueue** | GELU输出缓存 | `geluUbFactor * sizeof(half)` | BF16/FP16结果 |
| **quantInQueue** | Quant输入缓存 | `quantUbFactor * sizeof(half)` | 复用geluOutQueue |
| **quantOutQueue** | Quant输出缓存 | `quantUbFactor * sizeof(fp8_e4m3fn_t)` | FP8输出 |
| **mxScaleQueue** | MX scale缓存 | `(quantUbFactor/blockSize) * sizeof(fp8_e8m0_t)` | E8M0 scale |
| **calcBuf** | 计算临时缓存 | `blockSize * sizeof(half)` | Max计算 |

**UB内存分配策略**:

```cpp
// Buffer初始化（参考 add_rms_norm_dynamic_mx_quant_fp8_split_r.h）
TPipe pipe;
pipe.InitBuffer(matmulInQueue, DB_BUFFER, matmulBufferSize);
pipe.InitBuffer(geluInQueue, DB_BUFFER, geluBufferSize);
pipe.InitBuffer(quantOutQueue, DB_BUFFER, quantBufferSize);
pipe.InitBuffer(mxScaleQueue, DB_BUFFER, scaleBufferSize);
pipe.InitBuffer(calcBuf, calcBufferSize);
```

**内存复用策略**:

1. **Matmul → GELU**: `matmulOutQueue` 直接复用为 `geluInQueue`
2. **GELU → Quant**: `geluOutQueue` 直接复用为 `quantInQueue`
3. **Double Buffer**: 各队列使用双缓冲优化流水线

---

#### L1/L0 缓存管理

**Matmul阶段缓存策略**（参考 CMCT框架）:

| 缓存层级 | 用途 | 大小 | 管理 |
|---------|------|------|------|
| **L1** | Matmul输入缓存 | 约2MB | CMCT框架自动管理 |
| **L0** | Matmul计算缓存 | 约2MB | Cube单元专用 |

**L1缓存分配**:

```cpp
// CMCT框架自动管理L1/L0
using L1TileShape = AscendC::Shape<_0, _0, _0>;  // 动态Tile形状
using L0TileShape = AscendC::Shape<_0, _0, _0>;
```

---

## 4. 性能优化策略

### 4.1 流水线并行

**三级流水线设计**:

```
时间轴:
T0: Matmul(cube0) ────────→
T1:                GELU(vec0) ────→
T2:                              Quant(vec0) ────→
T3: Matmul(cube1) ────────→
T4:                GELU(vec1) ────→
T5:                              Quant(vec1) ────→
```

**流水线并行策略**:

1. **Cube-Vector并行**: Matmul(Cube) 和 GELU/Quant(Vector) 并行
2. **双缓冲优化**: 每个队列使用双缓冲，减少等待
3. **事件同步**: 使用 `pipe.Sync` 控制流水线节奏

**流水线调度代码**:

```cpp
// PipelineScheduler
class PipelineScheduler {
public:
    __aicore__ inline void Schedule() {
        // Stage 1: Matmul
        matmulModule.Compute(tileIdx);
        
        // Stage 2: GELU (并行执行)
        pipe.Sync();  // 等待Matmul完成
        geluModule.Compute(tileIdx);
        
        // Stage 3: Quant (并行执行)
        pipe.Sync();  // 等待GELU完成
        quantModule.Compute(tileIdx);
    }
};
```

---

### 4.2 多核切分策略

**切分维度选择**（参考 mat_mul_v3）:

| 切分策略 | 适用场景 | 说明 |
|---------|---------|------|
| **SplitM** | M >> N, K | 按M轴切分，每个核处理部分M行 |
| **SplitN** | N >> M, K | 按N轴切分，每个核处理部分N列 |
| **SplitK** | K >> M, N | 按K轴切分，需要ReduceSum合并 |
| **SplitBatch** | Batch > 核数 | 按Batch切分 |

**本算子切分策略**:

- **优先SplitM**: Matmul计算按M轴切分，负载均衡
- **辅助SplitBatch**: 大Batch场景按Batch切分
- **避免SplitK**: 避免额外的ReduceSum开销

**Tiling计算公式**:

```cpp
// 多核切分计算（参考 ascendc-tiling-design）
uint32_t usedCoreNum = GetBlockDim();  // 动态获取核数
uint32_t blockFactor = totalM / usedCoreNum;  // 每核处理M行数
uint32_t mTail = totalM % usedCoreNum;  // 尾核处理行数
```

---

### 4.3 UB切分策略

**单次处理数据量计算**（参考 ascendc-tiling-design）:

```cpp
// UB切分计算
uint32_t ubCapacity = 248 * 1024;  // Ascend950 UB容量（字节）
uint32_t elementSize = sizeof(half);  // BF16/FP16元素大小
uint32_t ubFactor = ubCapacity / (elementSize * 3);  // 考虑3个Buffer

// GELU/Quant UB切分
uint32_t geluUbFactor = ubFactor;
uint32_t quantUbFactor = ubFactor;
uint32_t mxBlockSize = 32;  // MX量化块大小
```

---

### 4.4 内存访问优化

**关键优化点**:

1. **连续访问**: 尽量连续访问GM数据，利用带宽
2. **对齐访问**: 32字节对齐，提高DataCopy效率
3. **双缓冲**: 减少搬运等待时间

**DataCopy优化**:

```cpp
// 32字节对齐DataCopy
DataCopyExtParams copyParams = {
    .blockCount = blockCount,
    .blockLen = CeilAlign(dataLen * sizeof(half), 32),  // 32字节对齐
    .srcStride = srcStride,
    .dstStride = dstStride,
    .paddingVal = 0
};
DataCopyPad(dstUb, srcGm, copyParams, padParams);
```

---

## 5. 需求追溯

### 5.1 需求→设计映射表

| 需求项 | 设计章节 | 实现文件 |
|-------|---------|---------|
| **FP8输入支持** | 架构设计-硬件资源 | qbmm_module.h |
| **E8M0 scale支持** | 实现方案-MX Quant模块 | mx_quant_module.h |
| **GELU激活融合** | 实现方案-GELU模块 | gelu_module.h |
| **动态MX量化** | 实现方案-MX Quant模块 | mx_quant_module.h |
| **流水线并行** | 性能优化-流水线并行 | pipeline_scheduler.h |
| **多核切分** | 性能优化-多核切分 | tiling_arch35.cpp |
| **ACLNN接口** | ACLNN API定义 | aclnn_qbmm_gelu_mx_quant.cpp |

### 5.2 性能需求映射

| 性能需求 | 设计策略 | 实现位置 |
|---------|---------|---------|
| **减少搬运开销** | UB内流水线 | pipeline_scheduler.h |
| **内存复用** | Buffer规划 | qbmm_gelu_mx_quant.cpp |
| **多核切分** | SplitM策略 | tiling_arch35.cpp |
| **流水线并行** | Cube-Vector并行 | pipeline_scheduler.h |

---

## 6. 风险评估

### 6.1 技术风险

| 风险项 | 风险等级 | 应对措施 | 验证方法 |
|-------|---------|---------|---------|
| **FP8 Matmul精度** | **中** | 对标quant_batch_matmul_inplace_add实现 | UT精度对比测试 |
| **融合流水线设计** | **高** | 分阶段调试（Matmul → GELU → Quant） | 逐步验证，渐进融合 |
| **UB内存不足** | **中** | 合理Tiling，优化Buffer分配 | UB内存用量分析 |
| **MX scale计算正确性** | **中** | 参考grouped_dynamic_mx_quant实现 | Scale计算精度验证 |
| **Regbase编程复杂度** | **高** | 参考现有Regbase实现 | Regbase调试经验 |

---

### 6.2 实现风险

| 风险项 | 风险等级 | 应对措施 | 验证方法 |
|-------|---------|---------|---------|
| **开发周期** | **高** | 分阶段实现（4个阶段） | 每阶段准出检查 |
| **测试复杂度** | **中** | 多级测试用例（8元素 → 大数据） | 测试用例覆盖 |
| **性能调优** | **高** | 参考 mat_mul_v3 性能优化经验 | 性能对比测试 |
| **CMCT框架学习** | **中** | 查阅CMCT文档和示例 | 代码review |

---

### 6.3 应对措施详细

**风险1: 融合流水线设计（高风险）**

**应对措施**:
1. **分阶段调试**:
   - 阶段1: 仅实现Matmul，验证精度
   - 阶段2: 加入GELU，验证Matmul→GELU数据流
   - 阶段3: 加入Quant，验证完整流水线

2. **渐进式验证**:
   - 先实现分步算子（Matmul、GELU、Quant独立）
   - 对比分步结果与融合结果
   - 验证中间数据流的正确性

3. **流水线调试工具**:
   - 使用 `AscendC::printf` 打印中间结果
   - 使用 `pipe.Sync` 控制同步点

---

**风险2: Regbase编程复杂度（高风险）**

**应对措施**:
1. **参考现有实现**:
   - 参考 `quant/grouped_dynamic_mx_quant/op_kernel/arch35/grouped_dynamic_mx_quant_not_tail_axis_fp8.h`
   - 参考 `quant/quantize/op_kernel/arch35/quantize_per_tensor_regbase.h`

2. **复用Regbase模板**:
   - 直接复用 MX Quant 的 Regbase 实现代码
   - 不自行编写 Regbase 逻辑

3. **Regbase调试**:
   - 使用 `SetCtrlSpr` 控制FP8溢出模式
   - 验证 Regbase 计算的数值范围

---

## 7. 交付件清单

### 7.1 代码交付件

| 交付件 | 文件路径 | 说明 |
|-------|---------|------|
| **Kernel主文件** | `op_kernel/arch35/qbmm_gelu_mx_quant.cpp` | 主Kernel入口 |
| **TilingData定义** | `op_kernel/arch35/qbmm_gelu_mx_quant_tiling_data.h` | TilingData结构 |
| **TilingKey定义** | `op_kernel/arch35/qbmm_gelu_mx_quant_tiling_key.h` | TilingKey分支 |
| **Matmul模块** | `op_kernel/arch35/qbmm_module.h` | Matmul计算模块 |
| **GELU模块** | `op_kernel/arch35/gelu_module.h` | GELU计算模块 |
| **MX Quant模块** | `op_kernel/arch35/mx_quant_module.h` | MX量化模块 |
| **流水线调度** | `op_kernel/arch35/pipeline_scheduler.h` | 流水线调度器 |
| **Tiling实现** | `op_host/arch35/qbmm_gelu_mx_quant_tiling_arch35.cpp` | arch35 Tiling策略 |
| **Shape推导** | `op_host/arch35/qbmm_gelu_mx_quant_infershape.cpp` | Shape推导逻辑 |
| **算子定义** | `op_host/qbmm_gelu_mx_quant_def.cpp` | 算子定义文件 |
| **ACLNN接口** | `op_api/aclnn_qbmm_gelu_mx_quant.cpp` | ACLNN接口实现 |

---

### 7.2 文档交付件

| 交付件 | 文件路径 | 说明 |
|-------|---------|------|
| **需求分析文档** | `docs/qbmm_gelu_dynamicmxquant_REQUIREMENT_ANALYSIS.md` | 本文档 |
| **详细设计文档** | `docs/qbmm_gelu_dynamicmxquant_DETAILED_DESIGN.md` | 本文档 |
| **使用文档** | `qbmm_gelu_dynamicmxquant/README.md` | 算子使用说明 |
| **ACLNN API文档** | `qbmm_gelu_dynamicmxquant/docs/aclnnQbmmGeluMxQuant.md` | ACLNN接口文档 |

---

### 7.3 测试交付件

| 交付件 | 文件路径 | 说明 |
|-------|---------|------|
| **UT Kernel测试** | `tests/ut/op_kernel/arch35/test_qbmm_gelu_mx_quant.cpp` | Kernel UT测试 |
| **UT Tiling测试** | `tests/ut/op_host/arch35/test_qbmm_gelu_mx_quant_tiling.cpp` | Tiling UT测试 |
| **UT ACLNN测试** | `tests/ut/op_api/test_aclnn_qbmm_gelu_mx_quant.cpp` | ACLNN UT测试 |
| **ST测试计划** | `tests/st/plan.yaml` | ST测试计划 |
| **ST测试用例** | `tests/st/**/*.py` | ST测试用例 |
| **示例代码** | `examples/test_aclnn_qbmm_gelu_mx_quant.cpp` | ACLNN调用示例 |

---

## 8. 开发步骤

### 8.1 阶段划分

| 阶段 | 任务 | 预估时间 | 准出条件 |
|-----|------|---------|---------|
| **阶段1: 详细设计** | 架构设计、Tiling设计、风险评估 | 3-5天 | 设计文档通过review |
| **阶段2: Matmul实现** | Matmul模块实现、精度验证 | 5-7天 | Matmul UT测试通过 |
| **阶段3: GELU+Quant实现** | GELU和Quant模块实现、流水线设计 | 7-10天 | 融合流水线UT测试通过 |
| **阶段4: Tiling+ACLNN** | Host侧Tiling和ACLNN接口实现 | 5-7天 | ACLNN接口调用成功 |
| **阶段5: 测试验证** | UT/ST测试、精度验证 | 5-7天 | 所有测试通过 |
| **阶段6: 性能优化** | 性能调优、流水线优化 | 3-5天 | 性能达标（>=80%利用率） |

**总预估周期**: 23-35天

---

### 8.2 阶段详细计划

#### 阶段1: 详细设计（3-5天）

**任务清单**:
1. ✅ 需求分析文档编写（已完成）
2. ✅ 详细设计文档编写（本文档）
3. [ ] Tiling策略设计（多核切分、UB切分）
4. [ ] 流水线调度方案设计
5. [ ] 风险评估和应对措施

**准出条件**:
- [ ] 设计文档通过技术review
- [ ] Tiling策略合理性验证
- [ ] 风险应对措施明确

---

#### 阶段2: Matmul模块实现（5-7天）

**任务清单**:
1. [ ] Matmul模块代码实现（参考 quant_batch_matmul_inplace_add）
2. [ ] FP8输入处理（反量化 + Matmul）
3. [ ] Matmul精度验证（对比分步实现）
4. [ ] Matmul UT测试编写

**准出条件**:
- [ ] Matmul模块单独编译成功
- [ ] Matmul精度测试通过（rtol <= 0.001）
- [ ] Matmul UT测试通过

---

#### 阶段3: GELU+Quant模块实现（7-10天）

**任务清单**:
1. [ ] GELU模块实现（参考 gelu_apt.cpp）
2. [ ] MX Quant模块实现（参考 grouped_dynamic_mx_quant）
3. [ ] 流水线调度器实现
4. [ ] Matmul→GELU→Quant数据流验证
5. [ ] 融合算子精度验证

**准出条件**:
- [ ] 融合流水线编译成功
- [ ] 融合精度测试通过（对比分步结果）
- [ ] 融合UT测试通过

---

#### 阶段4: Tiling+ACLNN实现（5-7天）

**任务清单**:
1. [ ] Host侧Tiling实现（arch35策略）
2. [ ] Shape推导逻辑实现
3. [ ] ACLNN接口实现（两段式接口）
4. [ ] 算子定义文件编写

**准出条件**:
- [ ] Tiling策略编译成功
- [ ] ACLNN接口可调用
- [ ] 示例代码运行成功

---

#### 阶段5: 测试验证（5-7天）

**任务清单**:
1. [ ] UT测试完善（多级测试用例）
2. [ ] ST测试执行（性能测试、精度测试）
3. [ ] 边界情况测试（空tensor、超大tensor）
4. [ ] 多数据类型组合测试

**准出条件**:
- [ ] 所有UT测试通过
- [ ] ST测试通过
- [ ] 精度符合要求

---

#### 阶段6: 性能优化（3-5天）

**任务清单**:
1. [ ] 流水线并行优化
2. [ ] 内存访问优化
3. [ ] Tiling策略优化
4. [ ] 性能对比测试

**准出条件**:
- [ ] AI Core利用率 >= 80%
- [ ] 内存带宽利用率 >= 70%
- [ ] 融合收益 >= 30%性能提升

---

## 9. 附录

### 9.1 参考资料

**ops-nn 现有算子**:

1. **quant_batch_matmul_inplace_add**: FP8 Matmul实现
   - 路径: `matmul/quant_batch_matmul_inplace_add/op_kernel/arch35/*.cpp`
   - 用途: Matmul模块实现参考

2. **grouped_dynamic_mx_quant**: MX量化实现
   - 路径: `quant/grouped_dynamic_mx_quant/op_kernel/arch35/*.cpp`
   - 用途: Quant模块实现参考

3. **gelu**: GELU激活实现
   - 路径: `activation/gelu/op_kernel/gelu_apt.cpp`
   - 用途: GELU模块实现参考

4. **mat_mul_v3**: Matmul Tiling策略
   - 路径: `matmul/mat_mul_v3/op_host/arch35/*_tiling.cpp`
   - 用途: Tiling策略参考

---

**Ascend C 文档**:

1. **FP8数据类型**: ascendc-npu-arch技能
2. **Regbase编程**: ascendc-npu-arch技能
3. **CMCT框架**: ascendc-docs-search技能
4. **API最佳实践**: ascendc-api-best-practices技能

---

### 9.2 关键文件路径

**参考文件**:

| 文件类型 | 文件路径 | 说明 |
|---------|---------|------|
| **Matmul实现** | `matmul/quant_batch_matmul_inplace_add/op_kernel/arch35/qbmmia_mx_basic_api_cmct.h` | CMCT Matmul模板 |
| **GELU实现** | `activation/gelu/op_kernel/gelu_apt.cpp` | TensorAPI GELU实现 |
| **MX Quant实现** | `quant/grouped_dynamic_mx_quant/op_kernel/arch35/grouped_dynamic_mx_quant_not_tail_axis_fp8.h` | FP8 Quant实现 |
| **融合算子参考** | `norm/add_rms_norm_dynamic_mx_quant/op_kernel/arch35/add_rms_norm_dynamic_mx_quant_fp8_split_r.h` | 融合算子流水线参考 |

---

**文档结束**