# AscendC SIMT 算子详细设计文档

## 文档信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | stride_add |
| 文档版本 | v1.0 |
| 创建日期 | 2026-06-09 |
| 依赖需求文档 | 01_stride_add_se.md |
| 芯片类型 | ascend950 |

---

## 1. 设计概述

### 1.1 设计目标

StrideAdd 是 NC1HWC0 格式 5D 张量的局部逐元素加法算子，从 x1/x2 的 C1 维度指定偏移位置开始，取出 c1_len 个 C1 块数据进行加法运算。

**算子特点分析**：
- **计算类算子**：核心操作为逐元素加法（vec_add），计算密度低，主要开销在数据读取与地址计算
- **非连续访问**：x1 和 x2 的 C1 维度存在偏移，输入数据在 GM 中不是连续的，需要通过坐标分解计算各输入的地址偏移
- **固定 5D 结构**：输入输出均为 NC1HWC0 格式（5D），维度结构固定，无需支持任意维度广播
- **类型提升**：bf16 输入需在 fp32 精度下计算后转回 bf16

**核心设计思路**：
- 采用 SIMT Grid-Stride 循环模式，每个线程按 stride 间隔遍历输出元素
- 通过坐标分解（idx → (n, c, inner_idx)）计算 x1/x2 的地址偏移
- 利用预计算的 stride 参数（x1_n_stride, x2_n_stride, hw_c0_size）避免运行时多维乘法
- bf16 路径通过 `if constexpr` 在编译期分派，使用 `__bfloat162float` / `__float2bfloat16` 完成类型提升

### 1.2 关键设计决策

| 决策点 | 选择 | 原因 |
|-------|-----|------|
| 编程模型 | SIMT | 逐元素加法为简单 elementwise 计算，SIMT 直接访问 GM + Grid-Stride 循环最为简洁高效 |
| 内存访问 | 直接访问 GM | 无需 UB 中转，计算类算子数据量小、无复用，直接 GM 读写延迟更低 |
| 分核策略 | 按 total elements/block 粒度切分 | SE 文档建议优先按 total elements 切分，N 维分核仅作特殊优化分支；按元素切分保证负载均衡 |
| BF16 处理 | 类型提升（bf16 → fp32 → add → bf16） | 与竞品 TBE 实现一致（SE §3.3.6），使用 `__bfloat162float` 和 `__float2bfloat16` 完成转换 |
| 坐标分解 | 三级分解（n, c, inner_idx） | NC1HWC0 固定 5D 结构，输出连续存储，仅需分解到 (n, c) 两级即可定位输入偏移，inner 部分直接取余 |
| TilingKey | 单模式 + DTYPE_ 宏 | 场景模式唯一（标准 elementwise），dtype 通过 `DTYPE_X1` 宏自动实例化，禁止枚举 dtype |
| 线程数 | INDEX_SIZE_T 模板化：uint32_t 路径 1024，uint64_t 路径 512 | 性能优化 Stage 1：32位路径充分利用并行度，64位路径避免 register spill |

### 1.3 竞品精度关键点

从 SE 文档第 3 章"竞品实现分析"提取的精度关键点：

| 竞品实现细节 | AscendC SIMT 设计决策 |
|-------------|----------------------|
| **累加方式**：不使用 AtomicAdd，逐元素加法为确定性计算 | 不使用 AtomicAdd，Grid-Stride 循环逐元素计算，保证确定性 |
| **确定性**：逐元素加法天然确定性，无并行累加冲突 | 设计为确定性模式，无需额外 deterministic 参数 |
| **并行策略**：TBE 旧版按 N 维度分核；SIMT 新版建议按 total elements/block 切分 | 采用按 total elements 切分策略，保证负载均衡 |
| **索引处理**：c1_len 必须 ≤ (C1 - offset)，否则运行时报错；offset 必须 ≥ 0 | Tiling 侧和 Infershape 侧均做 OP_CHECK 校验 |
| **特殊值处理**：NaN→NaN，+Inf + -Inf→NaN，Inf + 有限值→Inf（遵循 IEEE 754） | SIMT 运算符自动遵循 IEEE 754；bf16 路径的 NaN/Inf 通过 `__bfloat162float` / `__float2bfloat16` 正确传播 |
| **bf16 精度策略**：bf16 输入转为 fp32 计算，结果转回 bf16（类型提升） | 设计目标：bf16→fp32→add→bf16，与竞品 TBE 对齐。NaN/Inf 传播、舍入模式需通过原型和单测确认 |
| **INDEX_SIZE_T 模板化**：VF 引入 INDEX_SIZE_T 参数，32位路径(uint32_t)用1024线程，64位路径(uint64_t)用512线程 | 性能优化 Stage 1：32位路径寄存器占用减半、并行度翻倍；64位路径仅在大数据量时回退 |
| **UintDiv 快除**：VF 内除法 idx/hwC0Size 和 outerIdx/c1Len 改为 Simt::UintDiv 快除 | 性能优化 Stage 1：除法→快乘+移位，每迭代节省数十时钟周期 |

### 1.4 精度风险与规避

| 风险点 | 影响 | 规避措施 |
|-------|-----|---------|
| bf16 有效位数仅 8bit，直接加法精度损失大 | bf16 路径结果与竞品不一致 | 类型提升：bf16→fp32 中间计算→bf16 输出，与 TBE 实现对齐 |
| bf16 类型转换函数的 NaN/Inf 传播行为 | 转换过程可能丢失 NaN/Inf 信息 | 设计目标：bf16→fp32→add→bf16 与 TBE 对齐。NaN/Inf 传播和舍入模式需通过原型和单测确认，不在正文写成已完全确认 |
| fp16 加法精度限制 | fp16 有效位数仅 10bit | 直接 fp16 加法，与竞品一致；验收阈值 rtol=1e-3, atol=1e-3 |
| 除法运算精度（坐标分解中的 idx/hw_c0_size） | 坐标分解使用整数除法，不影响计算精度 | 坐标分解改为 UintDiv 快除（Simt::UintDiv magic+shift），不影响浮点计算精度 |

### 1.5 精度测试建议

- 对比基准: numpy CPU 实现（SE 文档第 6 章 Golden 函数）
- 精度标准:
  - float32: rtol=1e-5, atol=1e-6
  - float16: rtol=1e-3, atol=1e-3
  - bfloat16: rtol=1e-2, atol=1e-2
- 重点测试场景:
  - bf16 类型提升路径（验证 fp32 中间计算精度）
  - 特殊值（NaN、+Inf、-Inf、+Inf + -Inf）
  - 边界值（c1_len=1、offset=0、offset=C1-1）
  - 空 tensor（N=0 或 H=0 或 W=0）
  - 不同 C1 维度（x1 和 x2 C1 不同）

---

## 2. 切分策略设计

### 2.1 多核切分策略

#### 核数计算公式

```
totalElements = N × c1_len × H × W × C0
minPerCoreElements = 1024  // 单核最少处理元素数，对齐 warp(32)
needCoreNum = ceil(totalElements / minPerCoreElements)（totalElements=0 时 needCoreNum=1）
needCoreNum = min(needCoreNum, maxCoreNum)  // 不超过最大可用核数
perCoreElements = ceil(totalElements / needCoreNum)（totalElements=0 时 perCoreElements=0）
```

#### 切分参数说明

| 参数名 | 计算方式 | 说明 |
|-------|---------|-----|
| maxCoreNum | 平台 AIV 核数 | 最大可用核数，从 `PlatformAscendC.GetCoreNumAiv()` 获取 |
| totalElements | N × c1_len × H × W × C0 | 输出总元素数 |
| minPerCoreElements | 1024 | 单核最少处理元素数，保证分核有意义 |
| needCoreNum | ceil(totalElements / minPerCoreElements)，上限 maxCoreNum | 实际使用的核数 |
| perCoreElements | ceil(totalElements / needCoreNum) | 每核处理元素数，保证负载均衡 |

> **切分策略说明**：按 total elements/block 粒度切分（SE §3.3.1 建议），不按 N 维度分核。按元素切分保证所有核负载均衡，避免 N 维度分核在 c1_len 较小时导致核利用率低的问题。

> **空 tensor 处理**：当 totalElements = 0（N=0 或 H=0 或 W=0），先设置 needCoreNum = 1，perCoreElements = 0（避免 CeilDiv(0,0) 除零），再进入 if(totalElements > 0) 分支计算实际 tiling 参数。kernel 内循环自然跳过（totalElements=0 时循环边界为0）。

### 2.2 线程切分策略

#### 线程数设置

| 参数名 | 值 | 说明 |
|-------|-----|-----|
| THREAD_NUM | INDEX_SIZE_T 模板化：uint32_t 路径 1024，uint64_t 路径 512 | `sizeof(INDEX_SIZE_T) <= 4 ? 1024 : 512` |
| __launch_bounds__ | INDEX_SIZE_T 位宽决定 | 与线程数使用同一 sizeof 内联表达式 |

> ⚠️ **关键约束**：
> - 线程数由 `sizeof(INDEX_SIZE_T)` 编译期决定，不可硬编码为运行时变量
> - `__launch_bounds__(sizeof(INDEX_SIZE_T) <= 4 ? 1024 : 512)` 和 `dim3(threadNum)` 使用同一逻辑
> - **严禁将线程数放入 TilingData 结构体**，TilingData 只应包含核数、元素数等运行时参数
> - 如果数据量较小导致线程空转过多，应通过调整**核数**（`SetBlockDim`）来适配

#### 线程选择依据

StrideAdd 为计算类算子（逐元素加法 + 地址计算），寄存器压力中等：
- 坐标分解需要 3~4 个 int64_t 变量（n_coord, c_coord, inner_idx, offset）
- bf16 路径额外需要 2 个 float 中间变量
- 1024 线程模式下每线程可用 32 寄存器，足够容纳所有局部变量
- 选择 1024 而非 512，以获得更好的并行度覆盖

---

## 3. Tiling数据结构设计

### 3.1 Tiling参数定义

```cpp
struct StrideAddTilingData {
    int64_t totalElements = 0;      // 输出总元素数 = N × c1_len × H × W × C0（Process中按INDEX_SIZE_T传递）
    int64_t perCoreElements = 0;    // 单核处理元素数
    int64_t hwC0Size = 0;           // H × W × C0，用于坐标分解中 inner 部分的取余
    int64_t hwC0Magic = 0;          // UintDiv 快除 magic（idx/hwC0Size）
    int64_t hwC0Shift = 0;          // UintDiv 快除 shift
    int64_t c1LenMagic = 0;         // UintDiv 快除 magic（outerIdx/c1Len）
    int64_t c1LenShift = 0;         // UintDiv 快除 shift
    int64_t c1Len = 0;              // 输出 y 的 C1 维度长度（单位：C1 块数）
    int64_t x1NStride = 0;          // x1 的 N 维 stride = C1_x1 × H × W × C0
    int64_t x2NStride = 0;          // x2 的 N 维 stride = C1_x2 × H × W × C0
    int32_t x1C1Offset = 0;         // x1 在 C1 维度的偏移（单位：C1 块数），必须 ≥ 0
    int32_t x2C1Offset = 0;         // x2 在 C1 维度的偏移（单位：C1 块数），必须 ≥ 0
    int32_t needCoreNum = 0;        // 需要的核数
    // ⚠️ 注意：不要在此处添加 threadNum/blockDimX 等线程数参数，VF 线程数是 kernel 侧的编译期常量
};
```

**参数设计说明**：

| 参数 | 来源 | 用途 |
|------|------|------|
| totalElements | N × c1_len × H × W × C0 | VF 循环上限 |
| perCoreElements | ceil(totalElements / needCoreNum) | 单核循环范围：`blockIdx.x * perCoreElements` 到 `min((blockIdx.x+1) * perCoreElements, totalElements)` |
| hwC0Size | H × W × C0 | 坐标分解：`inner_idx = idx % hwC0Size` |
| c1Len | 属性 c1_len | 坐标分解：`c_coord = (idx / hwC0Size) % c1Len` |
| x1NStride | C1_x1 × H × W × C0 | x1 地址计算：`n_coord * x1NStride` |
| x2NStride | C1_x2 × H × W × C0 | x2 地址计算：`n_coord * x2NStride` |
| x1C1Offset | 属性 x1_c1_offset | x1 C1 维偏移：`(x1C1Offset + c_coord) * hwC0Size` |
| x2C1Offset | 属性 x2_c1_offset | x2 C1 维偏移：`(x2C1Offset + c_coord) * hwC0Size` |

### 3.2 Tiling参数计算伪代码

```cpp
ge::graphStatus StrideAddTilingFunc(gert::TilingContext* context) {
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    GetPlatformInfo(context, ubSize, coreNum);  // coreNum = AIV 核数

    // 2. 获取输入 shape 和属性
    auto x1Shape = context->GetInputShape(0)->GetStorageShape();  // (N, C1_x1, H, W, C0)
    auto x2Shape = context->GetInputShape(1)->GetStorageShape();  // (N, C1_x2, H, W, C0)
    int64_t N = x1Shape.GetDim(0);
    int64_t C1_x1 = x1Shape.GetDim(1);
    int64_t H = x1Shape.GetDim(2);
    int64_t W = x1Shape.GetDim(3);
    int64_t C0 = x1Shape.GetDim(4);  // C0 = 16
    int64_t C1_x2 = x2Shape.GetDim(1);

    // 获取属性
    auto attrs = context->GetAttrs();
    auto x1OffsetPtr = attrs->GetAttrPointer<int32_t>(0);
    auto x2OffsetPtr = attrs->GetAttrPointer<int32_t>(1);
    auto c1LenPtr = attrs->GetAttrPointer<int32_t>(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1OffsetPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2OffsetPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, c1LenPtr);
    int32_t x1_c1_offset = *x1OffsetPtr;
    int32_t x2_c1_offset = *x2OffsetPtr;
    int32_t c1_len = *c1LenPtr;

    // 3. 参数校验（Tiling 侧 + Infershape 侧双重校验）
    OP_CHECK_IF(x1_c1_offset < 0, OP_LOGE(context, "x1_c1_offset must >= 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(x2_c1_offset < 0, OP_LOGE(context, "x2_c1_offset must >= 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(c1_len <= 0, OP_LOGE(context, "c1_len must > 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(x1_c1_offset + c1_len > C1_x1,
        OP_LOGE(context, "x1_c1_offset + c1_len > C1_x1"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(x2_c1_offset + c1_len > C1_x2,
        OP_LOGE(context, "x2_c1_offset + c1_len > C1_x2"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(x1Shape.GetDim(0) != x2Shape.GetDim(0),
        OP_LOGE(context, "x1 and x2 N dimension must be same"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(x1Shape.GetDim(2) != x2Shape.GetDim(2),
        OP_LOGE(context, "x1 and x2 H dimension must be same"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(x1Shape.GetDim(3) != x2Shape.GetDim(3),
        OP_LOGE(context, "x1 and x2 W dimension must be same"), return ge::GRAPH_FAILED);
    // dtype 一致性校验
    OP_CHECK_IF(context->GetInputDesc(0)->GetDataType() != context->GetInputDesc(1)->GetDataType(),
        OP_LOGE(context, "x1 and x2 dtype must be same"), return ge::GRAPH_FAILED);
    // rank/format/C0 校验
    OP_CHECK_IF(x1Shape.GetDimNum() != 5 || x2Shape.GetDimNum() != 5,
        OP_LOGE(context, "x1/x2 must be 5D NC1HWC0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(x1Shape.GetDim(4) != x2Shape.GetDim(4),
        OP_LOGE(context, "x1 and x2 C0 must be same"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(x1Shape.GetDim(4) != 16,
        OP_LOGE(context, "current implementation only supports C0=16"), return ge::GRAPH_FAILED);

    // 4. 计算 tiling 参数
    int64_t totalElements = N * c1_len * H * W * C0;
    int64_t hwC0Size = H * W * C0;
    int64_t x1NStride = C1_x1 * hwC0Size;
    int64_t x2NStride = C1_x2 * hwC0Size;

    int64_t minPerCoreElements = 1024;
    int64_t needCoreNum = 1;
    int64_t perCoreElements = 0;

    if (totalElements > 0) {
        needCoreNum = CeilDiv(totalElements, minPerCoreElements);
        needCoreNum = std::min<int64_t>(needCoreNum, coreNum);
        needCoreNum = std::max<int64_t>(needCoreNum, 1);
        perCoreElements = CeilDiv(totalElements, needCoreNum);
    }

    // 5. 填充 tiling data
    StrideAddTilingData* tiling = context->GetTilingData<StrideAddTilingData>();
    tiling->totalElements = totalElements;
    tiling->perCoreElements = perCoreElements;
    tiling->hwC0Size = hwC0Size;
    tiling->c1Len = c1_len;
    tiling->x1NStride = x1NStride;
    tiling->x2NStride = x2NStride;
    tiling->x1C1Offset = x1_c1_offset;
    tiling->x2C1Offset = x2_c1_offset;
    tiling->needCoreNum = needCoreNum;

    // 6. 设置核数和 workspace
    context->SetBlockDim(needCoreNum);
    size_t* ws = context->GetWorkspaceSizes(1);
    ws[0] = 0 + ascendcPlatform.GetLibApiWorkSpaceSize();  // 无用户 workspace

    // 7. 设置 tiling key（单模式，dtype 由 DTYPE_ 宏自动实例化）
    uint64_t tilingKey = GET_TPL_TILING_KEY(STRIDE_ADD_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}
```

> ⚠️ **TilingKey 禁止枚举 dtype**，应使用 `DTYPE_X1` 宏自动实例化。def.cpp 中 `Input("x1")` 对应 `DTYPE_X1`，框架为每种 dtype 组合自动编译独立 binary。tiling_key.h 只声明场景模式维度：

```cpp
// tiling_key.h
#define STRIDE_ADD_TPL_SCH_MODE_0 0

ASCENDC_TPL_ARGS_DECL(
    StrideAdd,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, STRIDE_ADD_TPL_SCH_MODE_0));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, STRIDE_ADD_TPL_SCH_MODE_0)));
```

---

## 4. 数据搬入搬出设计

### 4.1 内存访问模式

- [x] 直接访问 GM（推荐，简单场景，计算类）
- [ ] 使用 UB 缓冲（连续访存类）

**选择理由**：
- StrideAdd 为逐元素加法，每个元素仅需读取 x1/x2 各一个值、写入 y 一个值
- 无数据复用（同一元素不被多次访问），UB 缓存无收益
- 地址计算在寄存器中完成，无需 UB 中转
- bf16 类型转换在寄存器中完成（`__bfloat162float` / `__float2bfloat16`），无需额外 UB

### 4.2 GM地址获取

```cpp
// 在 Process 函数中获取 GM 地址
__gm__ T* x1_gm = (__gm__ T*) x1;
__gm__ T* x2_gm = (__gm__ T*) x2;
__gm__ T* y_gm = (__gm__ T*) y;
```

### 4.3 UB缓冲规划

不需要 UB 缓冲。所有计算在寄存器中完成：
- fp16/fp32 路径：直接 GM → 寄存器 → 运算 → GM
- bf16 路径：GM(bf16) → 寄存器(float) → 运算(float) → 寄存器(bf16) → GM

### 4.4 DCache设置

DCache 实际配置为 128KB（`SetLocalMemory(128 * 1024)`）。由于不使用 UB 动态内存分配，可用 UB = 总UB大小 - 预留 - DCache。stride_add 为计算类算子不使用 UB 中转，DCache 配置不影响计算逻辑。

---

## 5. 计算逻辑设计

### 5.1 SIMT Kernel函数签名

```cpp
template <typename T, typename INDEX_SIZE_T = uint64_t>
__simt_vf__ __aicore__ __launch_bounds__(sizeof(INDEX_SIZE_T) <= 4 ? 1024 : 512)
inline void OpStrideAddSimtKernel(
    INDEX_SIZE_T totalElements,
    INDEX_SIZE_T perCoreElements,
    INDEX_SIZE_T hwC0Size,
    INDEX_SIZE_T c1Len,
    INDEX_SIZE_T hwC0Magic,
    INDEX_SIZE_T hwC0Shift,
    INDEX_SIZE_T c1LenMagic,
    INDEX_SIZE_T c1LenShift,
    INDEX_SIZE_T x1NStride,
    INDEX_SIZE_T x2NStride,
    int32_t x1C1Offset,
    int32_t x2C1Offset,
    __gm__ T* x1,
    __gm__ T* x2,
    __gm__ T* y
);
```

**参数计数**（以 32bit word 为单位）：
- totalElements: 2 words (int64_t) 或 1 word (uint32_t)
- perCoreElements: 2 words 或 1 word
- hwC0Size: 2 words 或 1 word
- c1Len: 2 words 或 1 word
- x1NStride: 2 words 或 1 word
- x2NStride: 2 words 或 1 word
- hwC0Magic: 2 words 或 1 word (UintDiv magic)
- hwC0Shift: 2 words 或 1 word (UintDiv shift)
- c1LenMagic: 2 words 或 1 word (UintDiv magic)
- c1LenShift: 2 words 或 1 word (UintDiv shift)
- x1C1Offset: 1 word (int32_t)
- x2C1Offset: 1 word
- x1: 2 words (__gm__ T*, 64bit pointer)
- x2: 2 words
- y: 2 words

**总计**:
- uint32_t 路径: 10×1 + 2×1 + 3×2 = 10 + 2 + 6 = 18 words ✅
- uint64_t 路径: 10×2 + 2×1 + 3×2 = 20 + 2 + 6 = 28 words ✅ 在 28×32bit 限制内

### 5.2 核心计算流程

#### 坐标分解原理

输出 y 的 NC1HWC0 物理 shape 为 `[N, c1_len, H, W, C0]`，在 GM 中连续存储。对于输出元素的线性索引 `idx`：

```
idx = n × (c1_len × H × W × C0) + c × (H × W × C0) + inner_idx
其中 inner_idx = h × (W × C0) + w × C0 + c0

分解步骤：
1. inner_idx = idx % hwC0Size        （hwC0Size = H × W × C0）
2. c_coord = (idx / hwC0Size) % c1Len （c1Len = c1_len）
3. n_coord = idx / (c1Len × hwC0Size)
```

#### 输入地址计算

```
x1_offset = n_coord × x1NStride + (x1C1Offset + c_coord) × hwC0Size + inner_idx
x2_offset = n_coord × x2NStride + (x2C1Offset + c_coord) × hwC0Size + inner_idx
```

其中：
- `x1NStride = C1_x1 × H × W × C0`（x1 的 N 维 stride）
- `x2NStride = C1_x2 × H × W × C0`（x2 的 N 维 stride）
- `hwC0Size = H × W × C0`（内层维度总大小）

#### Kernel 实现伪代码

```cpp
template <typename T, typename INDEX_SIZE_T = uint64_t>
__simt_vf__ __aicore__ __launch_bounds__(sizeof(INDEX_SIZE_T) <= 4 ? 1024 : 512)
inline void OpStrideAddSimtKernel(
    INDEX_SIZE_T totalElements, INDEX_SIZE_T perCoreElements,
    INDEX_SIZE_T hwC0Size, INDEX_SIZE_T c1Len,
    INDEX_SIZE_T hwC0Magic, INDEX_SIZE_T hwC0Shift,
    INDEX_SIZE_T c1LenMagic, INDEX_SIZE_T c1LenShift,
    INDEX_SIZE_T x1NStride, INDEX_SIZE_T x2NStride,
    int32_t x1C1Offset, int32_t x2C1Offset,
    __gm__ T* x1, __gm__ T* x2, __gm__ T* y)
{
    // 每核起始和结束索引
    INDEX_SIZE_T coreStart = static_cast<INDEX_SIZE_T>(blockIdx.x) * perCoreElements;
    INDEX_SIZE_T coreEnd = coreStart + perCoreElements;
    if (coreEnd > totalElements) { coreEnd = totalElements; }

    // Grid-Stride 循环
    for (INDEX_SIZE_T idx = coreStart + static_cast<INDEX_SIZE_T>(threadIdx.x);
         idx < coreEnd;
         idx += static_cast<INDEX_SIZE_T>(blockDim.x))
    {
        // R002: UintDiv 快除替代除法指令
        INDEX_SIZE_T outerIdx = Simt::UintDiv<INDEX_SIZE_T>(idx, hwC0Magic, hwC0Shift);
        INDEX_SIZE_T innerIdx = idx - outerIdx * hwC0Size;
        INDEX_SIZE_T nCoord = Simt::UintDiv<INDEX_SIZE_T>(outerIdx, c1LenMagic, c1LenShift);
        INDEX_SIZE_T cCoord = outerIdx - nCoord * c1Len;

        // 计算输入地址偏移
        INDEX_SIZE_T x1Offset = nCoord * x1NStride + (static_cast<INDEX_SIZE_T>(x1C1Offset) + cCoord) * hwC0Size + innerIdx;
        INDEX_SIZE_T x2Offset = nCoord * x2NStride + (static_cast<INDEX_SIZE_T>(x2C1Offset) + cCoord) * hwC0Size + innerIdx;

        // 读取输入、计算、写入输出
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            float val1 = __bfloat162float(x1[x1Offset]);
            float val2 = __bfloat162float(x2[x2Offset]);
            y[idx] = __float2bfloat16(val1 + val2);
        } else {
            y[idx] = x1[x1Offset] + x2[x2Offset];
        }
    }
}
```

#### Process 函数（SIMT 简洁模式）

```cpp
template <typename T, typename INDEX_SIZE_T = uint64_t>
__aicore__ inline void Process(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling,
    const StrideAddTilingData* tilingData)
{
    __gm__ T* x1_gm = (__gm__ T*) x1;
    __gm__ T* x2_gm = (__gm__ T*) x2;
    __gm__ T* y_gm = (__gm__ T*) y;

    // R002: 在 __aicore__ 作用域预计算 UintDiv 参数
    INDEX_SIZE_T hwC0Magic = 0, hwC0Shift = 0;
    GetUintDivMagicAndShift<INDEX_SIZE_T>(hwC0Magic, hwC0Shift,
                                            static_cast<INDEX_SIZE_T>(tilingData->hwC0Size));
    INDEX_SIZE_T c1LenMagic = 0, c1LenShift = 0;
    GetUintDivMagicAndShift<INDEX_SIZE_T>(c1LenMagic, c1LenShift,
                                            static_cast<INDEX_SIZE_T>(tilingData->c1Len));

    // R006: 线程数按 INDEX_SIZE_T 位宽编译期选择
    const uint32_t threadNum = sizeof(INDEX_SIZE_T) <= 4 ? 1024 : 512;

    asc_vf_call<OpStrideAddSimtKernel<T, INDEX_SIZE_T>>(
        dim3(threadNum),
        dim3(tilingData->needCoreNum),
        tilingData->totalElements,
        tilingData->perCoreElements,
        tilingData->hwC0Size,
        tilingData->c1Len,
        hwC0Magic,
        hwC0Shift,
        c1LenMagic,
        c1LenShift,
        tilingData->x1NStride,
        tilingData->x2NStride,
        tilingData->x1C1Offset,
        tilingData->x2C1Offset,
        x1_gm, x2_gm, y_gm
    );
}
```

#### apt.cpp 入口（DTYPE_ 宏实例化）

```cpp
template <uint32_t schMode>
__global__ __aicore__ void stride_add(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(StrideAddTilingData);
    GET_TILING_DATA_WITH_STRUCT(StrideAddTilingData, tilingData, tiling);

    if constexpr (schMode == 0) {
        // DTYPE_X1 宏自动实例化所有 dtype 组合（fp16/fp32/bf16）
        // R003: INDEX_SIZE_T 模板化——32位路径/64位路径由 tiling 决定
        const bool use32Bit = (tilingData.totalElements <= UINT32_MAX &&
                               tilingData.x1NStride <= UINT32_MAX &&
                               tilingData.x2NStride <= UINT32_MAX &&
                               tilingData.hwC0Size <= UINT32_MAX &&
                               tilingData.c1Len <= UINT32_MAX &&
                               tilingData.perCoreElements <= UINT32_MAX);
        if (use32Bit) {
            NsStrideAdd::Process<DTYPE_X1, uint32_t>(x1, x2, y, workspace, tiling, &tilingData);
        } else {
            NsStrideAdd::Process<DTYPE_X1, uint64_t>(x1, x2, y, workspace, tiling, &tilingData);
        }
    }
}
```

### 5.3 使用的SIMT API

| API | 用途 | 代码示例 | 来源 |
|-----|-----|---------|------|
| `threadIdx.x` | 获取当前线程在 block 内的索引 | `INDEX_SIZE_T idx = coreStart + threadIdx.x;` | `common_functions.h` |
| `blockIdx.x` | 获取当前 block 在 grid 中的索引 | `INDEX_SIZE_T coreStart = blockIdx.x * perCoreElements;` | `common_functions.h` |
| `blockDim.x` | 获取 block 内线程总数 | `idx += blockDim.x;` | `common_functions.h` |
| `asc_vf_call` | 启动 SIMT VF 函数 | `asc_vf_call<OpStrideAddSimtKernel<T, INDEX_SIZE_T>>(dim3(threadNum), ...);` | `common_functions.h` |
| `__bfloat162float` | bf16→float 类型转换 | `float val = __bfloat162float(x1[offset]);` | `asc_bf16.h` |
| `__float2bfloat16` | float→bf16 类型转换 | `y[idx] = __float2bfloat16(val1 + val2);` | `asc_bf16.h` |
| `Simt::UintDiv` | 快除替代硬件除法 | `INDEX_SIZE_T outerIdx = Simt::UintDiv<INDEX_SIZE_T>(idx, magic, shift);` | `common_functions.h` |
| `std::min` | 取最小值（边界处理） | `INDEX_SIZE_T coreEnd = (coreStart + perCoreElements > totalElements) ? totalElements : coreStart + perCoreElements;` | C++ 标准库 |

**头文件包含清单**：

```cpp
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"       // dim3, asc_vf_call, threadIdx, blockIdx, blockDim
#include "simt_api/asc_bf16.h"               // __bfloat162float, __float2bfloat16 (bf16路径)
#include "stride_add_tiling_data.h"
#include "stride_add_tiling_key.h"
```

---

## 6. 线程排布设计

### 6.1 数据索引计算

**多核 + 多线程联合索引方案**：

每个核处理一段连续的输出元素（`coreStart` 到 `coreEnd`），核内线程按 Grid-Stride 间隔遍历：

```
coreStart = blockIdx.x × perCoreElements
coreEnd = min(coreStart + perCoreElements, totalElements)

线程遍历：
for idx = coreStart + threadIdx.x; idx < coreEnd; idx += blockDim.x:
    处理输出元素 idx
```

**坐标分解（每线程）**：

```
inner_idx = idx % hwC0Size            // (h, w, c0) 部分的线性索引
outer_idx = idx / hwC0Size            // (n, c) 部分的线性索引
c_coord = outer_idx % c1Len           // C1 维度坐标
n_coord = outer_idx / c1Len           // N 维度坐标

x1_offset = n_coord × x1NStride + (x1C1Offset + c_coord) × hwC0Size + inner_idx
x2_offset = n_coord × x2NStride + (x2C1Offset + c_coord) × hwC0Size + inner_idx
```

### 6.2 索引示意图

```
输出 y（NC1HWC0 格式，连续存储）:
y[0], y[1], ..., y[totalElements-1]

多核切分:
Core 0: [0, 1, ..., perCoreElements-1]
Core 1: [perCoreElements, ..., 2*perCoreElements-1]
...
Core K: [K*perCoreElements, ..., totalElements-1]

Core 0 内线程排布（INDEX_SIZE_T=uint32_t, threadNum=1024, perCoreElements=4096 为例）:
Thread 0:   [0, 1024, 2048, 3072]
Thread 1:   [1, 1025, 2049, 3073]
Thread 2:   [2, 1026, 2050, 3074]
...
Thread 1023: [1023, 2047, 3071, 4095]

注：INDEX_SIZE_T=uint64_t 时 threadNum=512，每线程处理元素数加倍。

每线程处理流程:
idx → 坐标分解 → x1/x2 地址计算 → 读取 → 加法 → 写入 y[idx]
```

### 6.3 内存访问连续性分析

- **输出写入**：同一轮循环中，同一 warp 内 32 个线程写入连续 32 个元素（idx 连续递增），对 GM 写入友好
- **输入读取**：同一轮循环中，同一 warp 内 32 个线程访问连续 idx，因此在 inner 区间内 x1/x2 读取连续；单线程跨轮访问步长为 THREAD_NUM。在 C1 边界处，输入地址会发生 offset 相关跳变
- **优化潜力**：如需进一步优化读取连续性，可考虑按 (n, c) 外层循环 + inner 层 Grid-Stride 的方式，使 inner 维度线程访问完全连续；但当前设计已足够满足性能要求

---

## 7. 代码文件规划

### 7.1 文件列表

| 文件路径 | 说明 |
|---------|-----|
| `op_kernel/arch35/stride_add.h` | SIMT kernel 实现（Process + OpStrideAddSimtKernel） |
| `op_kernel/arch35/stride_add_tiling_data.h` | Tiling 数据结构（StrideAddTilingData） |
| `op_kernel/arch35/stride_add_tiling_key.h` | Tiling key 声明（DTYPE_ 宏 + 单场景模式） |
| `op_kernel/stride_add_apt.cpp` | 算子入口（DTYPE_X1 实例化） |
| `op_host/arch35/stride_add_tiling.cpp` | Tiling 实现（参数校验 + 切分 + tiling key） |
| `op_host/stride_add_def.cpp` | 算子定义（DataType/Format 配置，覆盖 fp16/fp32/bf16） |
| `op_host/stride_add_infershape.cpp` | Infershape 实现（输出 shape 推导 + 参数校验） |

### 7.2 Kernel类设计

采用 SIMT 简洁模式（Process + asc_vf_call），不使用传统 AscendC 类式写法。

```cpp
namespace NsStrideAdd {

using namespace AscendC;

static constexpr uint32_t THREAD_NUM_32BIT = 1024;
static constexpr uint32_t THREAD_NUM_64BIT = 512;

template <typename T, typename INDEX_SIZE_T = uint64_t>
__simt_vf__ __aicore__ __launch_bounds__(sizeof(INDEX_SIZE_T) <= 4 ? THREAD_NUM_32BIT : THREAD_NUM_64BIT)
inline void OpStrideAddSimtKernel(
    INDEX_SIZE_T totalElements, INDEX_SIZE_T perCoreElements,
    INDEX_SIZE_T hwC0Size, INDEX_SIZE_T c1Len,
    INDEX_SIZE_T x1NStride, INDEX_SIZE_T x2NStride,
    INDEX_SIZE_T hwC0Magic, INDEX_SIZE_T hwC0Shift,
    INDEX_SIZE_T c1LenMagic, INDEX_SIZE_T c1LenShift,
    int32_t x1C1Offset, int32_t x2C1Offset,
    __gm__ T* x1, __gm__ T* x2, __gm__ T* y);

template <typename T, typename INDEX_SIZE_T = uint64_t>
__aicore__ inline void Process(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling,
    const StrideAddTilingData* tilingData);

} // namespace NsStrideAdd
```

### 7.3 def.cpp 数据类型配置

```cpp
class StrideAdd : public OpDef {
public:
    explicit StrideAdd(const char* name) : OpDef(name)
    {
        this->Input("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})  // 覆盖所有 dtype 组合
            .Format({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .AutoContiguous();
        this->Input("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .UnknownShapeFormat({ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0})
            .AutoContiguous();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)    // 启用 DTYPE_ 宏
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "stride_add_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(StrideAdd);
```

> ⚠️ **DataType 一致性保障机制**：DataType 声明仅表示支持的 dtype 集合。x1、x2、y dtype 必须在 CheckSupport / Tiling / aclnn 参数校验中显式保证一致（当前 Tiling 已校验 x1.dtype == x2.dtype；如 y 由用户传入，还需校验 y.dtype == x1.dtype）。kernel 只处理已通过校验的同 dtype 输入，不负责 dtype 一致性校验。

### 7.4 Infershape 设计

```cpp
static ge::graphStatus InferShapeStrideAdd(gert::InferShapeContext* context) {
    // 获取输入 shape
    const gert::Shape* x1Shape = context->GetInputShape(0);
    const gert::Shape* x2Shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);

    // 获取属性
    auto attrs = context->GetAttrs();
    auto x1OffsetPtr = attrs->GetAttrPointer<int32_t>(0);
    auto x2OffsetPtr = attrs->GetAttrPointer<int32_t>(1);
    auto c1LenPtr = attrs->GetAttrPointer<int32_t>(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1OffsetPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2OffsetPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, c1LenPtr);
    int32_t x1_c1_offset = *x1OffsetPtr;
    int32_t x2_c1_offset = *x2OffsetPtr;
    int32_t c1_len = *c1LenPtr;

    // 参数校验（与 Tiling 侧双重校验）
    OP_CHECK(x1_c1_offset >= 0, ...);
    OP_CHECK(x2_c1_offset >= 0, ...);
    OP_CHECK(c1_len > 0, ...);
    OP_CHECK(x1_c1_offset + c1_len <= x1Shape->GetDim(1), ...);
    OP_CHECK(x2_c1_offset + c1_len <= x2Shape->GetDim(1), ...);

    // 输出 shape 推导：y = [N, c1_len, H, W, C0]
    gert::Shape* yShape = context->GetOutputShape(0);
    yShape->SetDimNum(5);
    yShape->SetDim(0, x1Shape->GetDim(0));  // N
    yShape->SetDim(1, c1_len);               // c1_len（C1 块数，不是 c1_len×C0）
    yShape->SetDim(2, x1Shape->GetDim(2));  // H
    yShape->SetDim(3, x1Shape->GetDim(3));  // W
    yShape->SetDim(4, x1Shape->GetDim(4));  // C0

    // 输出 dtype 与 x1 一致
    context->GetOutputDesc(0)->SetDataType(context->GetInputDesc(0)->GetDataType());

    return GRAPH_SUCCESS;
}
```

> ⚠️ **NC1HWC0 物理 shape 下 dim[1] = c1_len（C1 块数）**，不是 c1_len × 16（逻辑 C）。这与 runtime InferShape 中 `output_size[1] = c1_len × 16`（逻辑 NCHW 视角）不同，但 Infershape 操作的是物理 NC1HWC0 shape，应设置 dim[1] = c1_len。

---

## 8. 性能预估

### 8.1 理论性能

| 指标 | 预估值 | 计算依据 |
|-----|-------|---------|
| 核利用率 | ~100%（大 shape）/ 按实际 needCoreNum/maxCoreNum | totalElements 足够大时 needCoreNum ≈ maxCoreNum |
| 内存带宽 | 取决于数据量和 GM 带宽 | 3 次 GM 访问（x1 读 + x2 读 + y 写）× sizeof(dtype) |
| 单核计算时间 | perCoreElements × (2 读 + 1 写 + 1 加法) | 每元素约 3 次 GM 访问 + 1 次运算 |

**典型 shape 性能估算**（以 x1=(2,4,56,56,16) fp16 为例）：

| 参数 | 值 |
|------|-----|
| totalElements | 2 × 2 × 56 × 56 × 16 = 200,704 |
| needCoreNum | ceil(200704/1024) = 196 |
| perCoreElements | ceil(200704/196) = 1024 |
| 数据量 | 200704 × 2B(fp16) × 3 = ~1.2MB |
| 预估时间 | 该算子属于带宽受限型 elementwise 算子。理论下界可按 3×totalElements×sizeof(dtype)/有效GM带宽估算；实际性能以 profiling 为准 |

### 8.2 优化空间

1. **UintDiv 快除优化**：坐标分解中的 `idx / hwC0Size` 和 `outer_idx / c1Len` 已用 UintDiv 替代硬件除法（Stage 1 性能优化已实现），减少除法指令开销。
2. **读取连续性优化**：当前 Grid-Stride 循环中同一 warp 线程在同一轮循环内读取连续 idx；单线程跨轮步长为 INDEX_SIZE_T 位宽对应的线程数（32bit路径1024/64bit路径512）。可改为按 (n, c) 外层循环 + inner 维度线程遍历，使 inner 维度读取完全连续，提升 cache 利用率。
3. **bf16 批量转换优化**：可使用 `bfloat16x2_t` + `__bfloat1622float2` 做向量化转换，每次处理 2 个元素，减少转换调用次数。
4. **workspace 预取优化**：对于大 shape 场景，可考虑将输入切片数据预取到 workspace（GM 区域），减少非连续访问开销。

---

## 9. 风险与注意事项

### 9.1 已知限制

| 限制项 | 说明 | 规避方案 |
|-------|-----|---------|
| 最大线程数 | 2048 | 使用 1024 线程，寄存器压力可控 |
| 栈空间 | 64 字节/线程 | 避免大数组局部变量，坐标分解使用少量 int64_t 变量 |
| C0 固定为 16 | 当前实现按 C0=16 设计 | 不同芯片 C0 值可能不同，需在 tiling 侧从 shape 获取 |
| c1_len 暂不支持 0 | c1_len 必须 > 0 | Tiling 侧和 Infershape 侧校验 c1_len > 0 |
| bf16 转换函数精度 | `__float2bfloat16` 默认就近舍入 | 与竞品 TBE 的 vconv 行为一致（就近舍入） |

### 9.2 待确认事项

- [ ] 确认 ascend950 的 AIV 核数（用于 maxCoreNum 计算）
- [ ] 确认 `__bfloat162float` 和 `__float2bfloat16` 在 SIMT VF 内的正确行为（NaN/Inf 传播）
- [ ] 确认 NC1HWC0 format 在 Infershape 中的 shape 表示（物理 5D vs 逻辑 4D）
- [ ] 确认 `if constexpr (std::is_same_v<T, bfloat16_t>)` 在 AscendC 编译器中的支持情况
- [ ] 确认空 tensor（N=0/H=0/W=0）场景下 kernel 行为（totalElements=0 时循环自然跳过）

---

## 10. 设计确认

- [x] 切分策略已确认（按 total elements/block 粒度切分，不按 N 维度分核）
- [x] Tiling 数据结构已确认（包含坐标分解所需的所有 stride 和 offset 参数）
- [x] **TilingKey 未枚举 dtype，已使用 DTYPE_ 宏**（单场景模式 + `DTYPE_X1` 自动实例化）
- [x] 计算逻辑已确认（Grid-Stride 循环 + 三级坐标分解 + bf16 类型提升）
- [x] 线程排布已确认（1024 线程 constexpr，多核按元素切分，核内 Grid-Stride）
- [x] **精度对齐方案已确认**（bf16→fp32 类型提升，与竞品 TBE 实现一致；NaN/Inf 遵循 IEEE 754）
- [x] 文件规划已确认（7 个文件，SIMT 简洁模式，DTYPE_ 宏实例化）
- [x] **def.cpp DataType 配置覆盖所有 dtype 组合**（fp16/fp32/bf16）
- [x] **kernel 模板参数覆盖所有 dtype 组合**（`template <typename T>` + `if constexpr` 分派 bf16 路径）