# Conv2D_V2 TilingKey 全链路机制分析

## 概述

TilingKey 是 conv2d_v2 算子中的核心机制，它将 **Host 侧的运行时场景分类** 与 **Kernel 侧的编译期代码特化** 连接起来。本质上，TilingKey 是一个位编码的 `uint64_t` 整数，Host 在运行时计算它，CANN Runtime 根据它选择预编译的 kernel binary（.o 文件），每个 binary 是针对特定场景特化过的最优代码。

---

## 1. TilingKey 是如何计算的

### 1.1 计算入口

TilingKey 的计算发生在 `Conv2dBaseTiling::SetTilingKey()` 中（`conv2d_v2_base_tiling_tilingkey.cpp:259`）。它在 tiling 流水线的固定步骤中被调用：

```
GetPlatformInfo() → GetShapeAttrsInfo() → DoOpTiling() → DoLibApiTiling()
  → GetTilingKey() → GetWorkspaceSize() → PostTiling() → DumpTilingInfo()
```

`DoLibApiTiling()`（第 461 行）或 `DoOpTiling()`（第 494 行）完成后会调用 `SetTilingKey()`。

### 1.2 ConvTilingKeyPara 中间表示

Host 侧使用 `ConvTilingKeyPara` 结构体（定义在 `conv/common/op_host/op_tiling/arch35/conv_template_utils.h`）作为 tilingkey 各字段的中间表示：

```cpp
struct ConvTilingKeyPara {
    uint64_t fmpTiling = 0;          // Fmap 切分策略
    uint64_t weightTiling = 0;       // Weight 切分策略
    uint64_t l1PingPong = 0;         // L1 乒乓缓冲模式
    uint64_t l0PingPong = 0;         // L0 乒乓缓冲模式
    uint64_t outputOrder = 0;        // 输出顺序 (HW vs M)
    uint64_t iterOrder = 0;          // 迭代顺序 (M-first vs N-first)
    uint64_t groupType = 0;          // 卷积分组类型
    uint64_t enableSmallChannel = 0; // C04 小通道优化
    uint64_t weightUbTrans = 0;      // Weight UB 搬运模式
    uint64_t fmapCppyMode = 0;       // Fmap 拷贝模式 (Load3D vs DMA)
    uint64_t innerBatch = 0;         // 内部 batch 策略
    uint64_t disContinuous = 0;      // 非连续输入 (HWNC)
    uint64_t batchOne = 0;           // 单 batch 优化 (arch 5102)
    uint64_t noPad = 0;              // 无 padding 优化 (arch 5102)
    uint64_t smallWeight = 0;        // 小权重优化 (arch 5102)
    uint64_t smallKernel = 0;        // 小核优化 (arch 5102)
};
```

### 1.3 SetTilingKey() 计算过程

```cpp
// conv2d_v2_base_tiling_tilingkey.cpp:259-321
ge::graphStatus Conv2dBaseTiling::SetTilingKey()
{
    // 1. 逐一计算每个字段
    tilingKeyPara_.fmpTiling = GetFmpTilingVal();
    tilingKeyPara_.weightTiling = GetWeightTilingVal();
    tilingKeyPara_.l1PingPong = GetL1PingPongVal();
    tilingKeyPara_.l0PingPong = GetL0PingPongVal();
    tilingKeyPara_.outputOrder = GetOutputOrderVal();
    tilingKeyPara_.iterOrder = static_cast<uint64_t>(tilingData_.get_iterateMNOrder());
    tilingKeyPara_.groupType = static_cast<uint64_t>(flagInfo_.convGroupType);
    tilingKeyPara_.enableSmallChannel = static_cast<uint64_t>(flagInfo_.enableC04Flag);
    tilingKeyPara_.weightUbTrans = GetWeightUbTrans();
    tilingKeyPara_.fmapCppyMode = GetFmapCopyMode();
    tilingKeyPara_.innerBatch = GetEnableInnerBatch();
    tilingKeyPara_.disContinuous = static_cast<uint64_t>(flagInfo_.disContinuousFlag);
    // 仅 NZ 格式权重 (arch 5102):
    if (IsWeightNZFormat(descInfo_.weightFormat)) {
        tilingKeyPara_.batchOne = static_cast<uint64_t>(tilingData_.get_singleCoreBatch() == 1);
        tilingKeyPara_.noPad = GetNoPad();
        tilingKeyPara_.smallWeight = GetSmallWeightVal();
        tilingKeyPara_.smallKernel = GetSmallKernelVal();
    }

    // 2. 互斥校正
    ReSetTilingKeyPara();

    // 3. 位编码为 uint64_t
    if (IsWeightNZFormat(descInfo_.weightFormat)) {
        tilingKey_ = GET_TPL_TILING_KEY(/* 全部 16 个字段 */);
    } else {
        tilingKey_ = GET_TPL_TILING_KEY(/* 前 12 个字段 + 后 4 个字段为 0 */);
    }
}
```

---

## 2. 如何区分不同场景产生不同的 TilingKey

### 2.1 16 个字段的枚举值

定义在 `conv/common/op_kernel/arch35/conv_tilingkey.h`:

| 字段 | 位宽 | 枚举值 | 含义 |
|------|------|--------|------|
| **FmapTiling** | 2 bits | 0=FULLLOAD_AL1, 1=ONLY_M_FULLLOAD_AL1_AL0, 2=OTHER | Fmap 切分策略 |
| **WeightTiling** | 2 bits | 0=FULLLOAD_BL1, 1=ONLY_N_FULLLOAD_BL1_BL0, 2=OTHER | Weight 切分策略 |
| **L1PingPong** | 2 bits | 0=ALL_CLOSE, 1=AL1_OPEN, 2=BL1_OPEN, 3=ALL_OPEN | L1 乒乓模式 |
| **L0PingPong** | 2 bits | 0=ALL_CLOSE, 1=AL0_OPEN, 2=BL0_OPEN, 3=ALL_OPEN | L0 乒乓模式 |
| **OutputOrder** | 1 bit | 0=HW_MODE, 1=M_MODE | 输出排列方式 |
| **IterOrder** | 1 bit | 0=MITER_FIRST, 1=NITER_FIRST | 迭代优先级 |
| **GroupType** | 2 bits | 0=NORMAL_CONV, 1=ORI_GROUP_CONV, 2=OPT_GROUP_CONV | 分组卷积类型 |
| **EnableSmallChannel** | 1 bit | 0=CLOSE, 1=OPEN | C04 小通道 |
| **WeightUbTrans** | 1 bit | 0=CLOSE, 1=OPEN | Weight UB 搬运 |
| **FmapCopyMode** | 2 bits | 0=LOAD3D_MODE, 1=DMA_MODE | Fmap 拷贝方式 |
| **InnerBatch** | 2 bits | 0=SINGLE, 1=KERNEL_1X1_MULTI, 2=MULTI | 内部 batch |
| **DisContinuous** | 2 bits | 0=CLOSE, 1=INPUT_HWNC | 非连续输入 |
| **BatchOne** | 1 bit | 0=MULTI_BATCH, 1=ONE_BATCH | 单 batch（NZ only） |
| **NoPad** | 1 bit | 0=HAS_PAD, 1=NO_PAD | 无 padding（NZ only） |
| **SmallWeight** | 2 bits | 0=NOT_SMALL, 1=FULLLOAD_KL1_NL0, 2=SMALLER_THAN_BL0 | 小权重（NZ only） |
| **SmallKernel** | 1 bit | 0=NOT_SMALL, 1=SMALL_KERNEL | 小核（NZ only） |

### 2.2 场景分类逻辑——每个 Get*Val() 就是一个场景分类器

#### FmapTiling：检查 Fmap 能否完整放入 L1/L0

```cpp
// conv2d_v2_base_tiling_tilingkey.cpp:52-66
uint64_t Conv2dBaseTiling::GetFmpTilingVal()
{
    if (flagInfo_.convGroupType != ConvGroupType::NORMAL_CONV) {
        return FMP_OTHER;  // 非普通卷积直接返回 OTHER
    }
    // 计算 K 方向数据大小
    uint64_t fmpKSize = flagInfo_.enableC04Flag ? ... : ci1 * kh * kw * k0;
    // 检查 kAL1 是否等于 fmpKSize（K 方向能否全放入 AL1）
    bool kAL1FullloadFlag = tilingData_.get_kAL1() == fmpKSize;

    if (flagInfo_.mSplitModeFlag) {
        return GetFmpTilingValForMSplit(kAL1FullloadFlag);
    }
    return GetFmpTilingValForHWSplit(kAL1FullloadFlag);
}
```

HW 切分模式下的判定逻辑（第 150-168 行）：

```
如果 kAL1Fullload && hoL1Fullload && woL1Fullload → FULLLOAD_AL1 (0)
如果 !kAL1Fullload && hoL1/L0Fullload && woL1/L0Fullload → ONLY_M_FULLLOAD_AL1_AL0 (1)
否则 → FMP_OTHER (2)
```

#### WeightTiling：检查 Weight 能否完整放入 BL1/BL0

```cpp
// conv2d_v2_base_tiling_tilingkey.cpp:87-115
// 检查 kBL1 == weightKSize && nBL1 == singleCoreNSize
// → FULLLOAD_BL1 (0)
// 检查 !kBL1Fullload && nL0 == singleCoreNSize
// → ONLY_N_FULLLOAD_BL1_BL0 (1)
// 否则 → WEIGHT_OTHER (2)
```

#### SmallKernel：综合条件判断

```cpp
// conv2d_v2_base_tiling_tilingkey.cpp:125-148
// 排除条件：group conv, C04, weight ub, multi-batch
// 排除条件：padding 超过 kernel 尺寸
// 需要 fmpTiling==FULLLOAD_AL1 && weightTiling==FULLLOAD_BL1
```

### 2.3 ReSetTilingKeyPara() —— 互斥校正

关键一致性规则（第 216-248 行）：

> `ONLY_N_FULLLOAD(1)` 和 `ONLY_M_FULLLOAD(1)` 必须同时出现且 `outputOrder=M_MODE(1)`，否则各自降级为 `OTHER(2)`。

```cpp
void Conv2dBaseTiling::ReSetTilingKeyPara()
{
    // 如果 weightTiling=1 但 !(fmpTiling=1 且 outputOrder=1) → 降级
    if (weightTiling == 1 && !(fmpTiling == 1 && outputOrder == 1))
        weightTiling = WEIGHT_OTHER;

    // 如果 fmpTiling=1 但 !(weightTiling=1 且 outputOrder=1) → 降级
    if (fmpTiling == 1 && !(weightTiling == 1 && outputOrder == 1))
        fmpTiling = FMP_OTHER;

    // OPT_GROUP_CONV 的特殊重计算路径...
}
```

### 2.4 最终编码：GET_TPL_TILING_KEY

`GET_TPL_TILING_KEY()` 宏（来自 `ascendc/host_api/tiling/template_argument.h`）将 16 个字段按位宽打包为 `uint64_t`。

**以 tilingkey=501 为例**：

```
字段值: FmapTiling=1, WeightTiling=1, L1PingPong=3, L0PingPong=3,
        OutputOrder=1, IterOrder=0, GroupType=0, EnableSmallChannel=0,
        WeightUbTrans=0, FmapCopyMode=0, InnerBatch=0, DisContinuous=0

编码: 1×2^0 + 1×2^2 + 3×2^4 + 3×2^6 + 1×2^8
    = 1 + 4 + 48 + 192 + 256
    = 501
```

---

## 3. Host 侧 TilingKey 如何与 Kernel 产生关联

### 3.1 交接点：TilingBase::Process()

在 `common/inc/op_host/tiling_base.h` 中定义了标准 tiling 流水线：

```cpp
ge::graphStatus Process() {
    ret = GetPlatformInfo();     // 步骤 1
    ret = GetShapeAttrsInfo();   // 步骤 2
    ret = DoOpTiling();          // 步骤 3：计算切分（内部可能调用 SetTilingKey）
    ret = DoLibApiTiling();      // 步骤 4：API tiling（内部调用 SetTilingKey）
    ret = GetWorkspaceSize();    // 步骤 6
    ret = PostTiling();          // 步骤 7：保存 tiling data
    // ...
    context_->SetTilingKey(GetTilingKey());  // ← 关键交接点（第 101 行）
    DumpTilingInfo();
    return ge::GRAPH_SUCCESS;
}
```

`Conv2dBaseTiling::GetTilingKey()` 直接返回成员变量 `tilingKey_`（第 511-515 行）：

```cpp
uint64_t Conv2dBaseTiling::GetTilingKey() const
{
    return tilingKey_;
}
```

### 3.2 运行时 Kernel Binary 选择

```
context_->SetTilingKey(501)
    ↓
CANN Runtime 收到三元组: (op_type=Conv2DV2, format_combo=NCHW_FP16_..., tilingkey=501)
    ↓
在预编译的 kernel binary 库中查找匹配的 .o 文件
    ↓
加载并执行那个特定的 kernel 变体
```

Runtime 使用**三元组** `(算子类型, 格式/数据类型组合, tilingkey值)` 来唯一定位一个 kernel 二进制。

---

## 4. Kernel 侧 TilingKey 模板宏定义的展开与使用

### 4.1 三层宏体系

#### 第一层：ASCENDC_TPL_ARGS_DECL —— 声明参数空间

`conv2d_v2_tilingkey.h:45-78`:

```cpp
ASCENDC_TPL_ARGS_DECL(Conv2DV2,
    ASCENDC_TPL_UINT_DECL(FmapTiling, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2),
    ASCENDC_TPL_UINT_DECL(WeightTiling, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2),
    ASCENDC_TPL_UINT_DECL(L1PingPong, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3),
    ASCENDC_TPL_UINT_DECL(L0PingPong, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3),
    ASCENDC_TPL_UINT_DECL(OutputOrder, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, 0, 1),
    // ... 共 16 个参数
);
```

每个 `ASCENDC_TPL_UINT_DECL(name, bitwidth, list_type, val1, val2, ...)` 声明：
- `name`：参数名
- `bitwidth`：位宽（`ASCENDC_TPL_1_BW` = 1 bit，`ASCENDC_TPL_2_BW` = 2 bits）
- 后续值：该参数可以取的所有枚举值

#### 第二层：ASCENDC_TPL_SEL —— 枚举合法组合

`conv2d_v2_tilingkey.h:491-560` 列出了约 **70 个合法场景组合**：

```cpp
ASCENDC_TPL_SEL(
    // ── AIC-Only 普通卷积（8 个场景族） ──
    ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_MN_FULLLOAD_SEL()),        // M 和 N 都全加载
    ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_AL0_OPEN_SEL()),    // 无全加载 + AL0 乒乓
    ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_BL0_OPEN_SEL()),    // 无全加载 + BL0 乒乓
    ASCENDC_TPL_ARGS_SEL(CONV2D_NO_FULLLOAD_ALL_OPEN_SEL()),    // 无全加载 + 全乒乓
    ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_AL1_FULLLOAD_SEL()),       // 仅 AL1 全加载
    ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_BL1_FULLLOAD_SEL()),       // 仅 BL1 全加载
    ASCENDC_TPL_ARGS_SEL(CONV2D_ABL1_FULLLOAD_M_FIRST_SEL()),   // ABL1 全加载 M 优先
    ASCENDC_TPL_ARGS_SEL(CONV2D_ABL1_FULLLOAD_N_FIRST_SEL()),   // ABL1 全加载 N 优先

    // ── MixCore 普通卷积（8 个场景族） ──
    ASCENDC_TPL_ARGS_SEL(CONV2D_ONLY_MN_FULLLOAD_MIXCORE_SEL()),
    // ... 8 个 MixCore 场景

    // ── 特殊模式 ──
    ASCENDC_TPL_ARGS_SEL(CONV2D_ABL1_FULLLOAD_DB_OPEN_SEL()),   // Double Buffer
    ASCENDC_TPL_ARGS_SEL(CONV2D_OPT_GROUP_SEL()),               // 优化分组卷积
    ASCENDC_TPL_ARGS_SEL(CONV2D_ORI_GROUP_SEL()),               // 原始分组卷积
    ASCENDC_TPL_ARGS_SEL(CONV2D_OPT_GROUP_PRELOAD_SEL()),       // 优化分组 + 预加载

    // ── Weight UB Transport（5 个场景） ──
    ASCENDC_TPL_ARGS_SEL(CONV2D_WEIGHT_UB_ONLY_MN_FULLLOAD_SEL()),
    // ...

    // ── DMA Mode（5 个场景） ──
    ASCENDC_TPL_ARGS_SEL(/* DMA 场景 */),

    // ── Inner Batch + Weight UB / Normal / HWNC / C04 ──
    // ... 约 30 个 Inner Batch 和 HWNC 相关场景
);
```

每个场景宏"钉住"某些字段、允许其他字段变化。例如 `CONV_COMMON_ONLY_MN_FULLLOAD_SEL()`：

```cpp
// conv_tilingkey.h:79-93
// 钉住: FmapTiling=1, WeightTiling=1, OutputOrder=M_MODE, GroupType=NORMAL
// 变化: L1PingPong (4种), L0PingPong=ALL_OPEN(1种), IterOrder (2种)
// → 产生 4 × 1 × 2 = 8 个 kernel 变体
```

#### 第三层：条件编译裁剪

通过 `#if` 宏条件，某些场景只在特定格式/数据类型下生效：

| 条件 | 影响的场景 |
|------|-----------|
| `FORMAT_X==NCHW && FORMAT_FILTER==NCHW` | Weight UB Transport 场景 |
| `ORIG_DTYPE_X == DT_FLOAT16/BF16/FLOAT` | MixCore 场景 |
| `FORMAT_FILTER == FRACTAL_Z/FRACTAL_Z_C04` | AIC-Only vs MixCore 选择、Scalar Opt 字段 |

例如 Weight UB 场景的条件守卫（`conv2d_v2_tilingkey.h:257-266`）：

```cpp
#if (!defined(ASCENDC_TPL_PRE) && !defined(ASCENDC_TPL_KERNEL)) ||
     (defined(FORMAT_X) && FORMAT_X == FORMAT_NCHW && 
      defined(FORMAT_FILTER) && FORMAT_FILTER == FORMAT_NCHW && ...)
#define CONV2D_WEIGHT_UB_ONLY_MN_FULLLOAD_SEL() /* 有内容 */
#else
#define CONV2D_WEIGHT_UB_ONLY_MN_FULLLOAD_SEL() /* 空定义 */
#endif
```

### 4.2 展开过程

CANN 编译工具链的 **ASCENDC_TPL_PRE**（预处理阶段）读取 SEL 列表，为每个合法参数组合生成显式模板实例化。例如：

```cpp
// 对于 CONV2D_ONLY_MN_FULLLOAD_SEL() 中 L1PingPong=ALL_OPEN, IterOrder=MIter_First:
template __global__ __aicore__ void conv2dv2<1, 1, 3, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, 
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
```

---

## 5. Kernel .o 文件的编译与设计动机

### 5.1 编译过程——两层组合的笛卡尔积

**第一层：格式/数据类型组合**由 `conv2d_v2_binary.json` 定义：

| bin_filename | 编译宏 |
|-------------|--------|
| `Conv2DV2_NCHW_FP16_NCHW_FP16_FP16_NCHW_FP16` | `-DFORMAT_X=NCHW -DDTYPE_X=half ...` |
| `Conv2DV2_NHWC_FP16_HWCN_FP16_FP16_NHWC_FP16` | `-DFORMAT_X=NHWC -DDTYPE_X=half ...` |
| `Conv2DV2_NCHW_FP32_NCHW_FP32_FP32_NCHW_FP32` | `-DDTYPE_X=float ...` |
| `Conv2DV2_NCHW_BF16_NCHW_BF16_BF16_NCHW_BF16` | `-DDTYPE_X=bfloat16_t ...` |
| `Conv2DV2_NCHW_HIF8_NCHW_HIF8_FP32_NCHW_HIF8` | `-DDTYPE_X=hifloat8_t ...` |
| `Conv2DV2_NHWC_BF16_HWCN_BF16_BF16_NHWC_BF16` | `-DFORMAT_X=NHWC ...` |
| `Conv2DV2_NHWC_FP32_HWCN_FP32_FP32_NHWC_FP32` | `-DFORMAT_X=NHWC ...` |

同一个 `conv2d_v2.cpp` 被编译 7 次，每次用不同的格式/dtype 宏。

**第二层：在每个格式编译中**，ASCENDC_TPL_SEL 的所有合法 tilingkey 组合被展开为模板实例化。

```
总 kernel 变体数 ≈ 7（格式组合）× ~200（tilingkey 组合）≈ 1400+
```

每个变体编译为独立的 kernel binary（嵌入在 .o 文件中）。

### 5.2 设计动机

#### 动机 1：零运行时开销的特化

TilingKey 的所有字段变成**编译期模板参数**（`constexpr static int8_t`），编译器可以：

- **消除死代码**：`if constexpr (SmallKernel == 1)` 在不满足条件时整个分支被移除
- **常量传播**：所有基于 tilingkey 的计算在编译时求值
- **循环展开**：迭代次数已知时自动展开

#### 动机 2：避免 NPU 运行时分支开销

NPU AiCore 是 VLIW 架构，没有复杂的分支预测硬件。运行时 `if-else` 会导致流水线停顿。编译期特化确保每个 kernel 变体只包含它需要的代码路径。

#### 动机 3：精确的二进制选择

`Conv2dIntf`（`conv2d_v2_intf.h:30-151`）从模板参数推导出约 **30 个编译期布尔标志**，驱动 kernel 中的所有关键控制流：

```cpp
// conv2d_v2_intf.h 中的编译期标志推导
constexpr static bool hasNL0IterFlag = !(l0PingPong==0 || weightTiling==1) || ...;
constexpr static bool hasNL1IterFlag = !(l0PingPong==0 || weightTiling==1 || weightTiling==0) || ...;
constexpr static bool hasML0IterFlag = !(l0PingPong==0 || fmapTiling==1) || ...;
constexpr static bool hasML1IterFlag = !(l0PingPong==0 || fmapTiling==0 || fmapTiling==1) || ...;
constexpr static bool kPreLoadAFlag = l1PingPong==AL1_OPEN && weightTiling==0;
constexpr static bool kPreLoadBFlag = l1PingPong==BL1_OPEN && fmapTiling==0;
constexpr static bool kPreLoadABFlag = l1PingPong==ALL_OPEN && groupType==NORMAL_CONV;
constexpr static bool kPreLoadFlag = kPreLoadAFlag || kPreLoadBFlag || kPreLoadABFlag;
constexpr static bool iterateMFirstFlag = iterOrder == 0;
constexpr static bool bL1DBFlag = l1PingPong==BL1_OPEN || l1PingPong==ALL_OPEN;
constexpr static bool c04Flag = enableSmallChannel == OPEN;
constexpr static bool weightUbTrans = weightUbTrans_param == OPEN;
constexpr static bool isDmaFlag = fmapCopyMode == DMA;
constexpr static bool isInnerBatchFlag = innerBatch != SINGLE_BATCH;
// ...
```

这些标志全部在编译时确定，运行时零开销。

---

## 6. Kernel 入口：TilingKey 字段作为模板参数

### 6.1 Kernel 入口函数

`conv2d_v2.cpp:90-138`:

```cpp
template<int8_t FmapTiling, int8_t WeightTiling, int8_t L1PingPong, int8_t L0PingPong,
         int8_t OutputOrder, int8_t IterOrder, int8_t GroupType, int8_t EnableSmallChannel,
         int8_t WeightUbTrans, int8_t FmapCopyMode, int8_t InnerBatch, int8_t DisContinuous,
         int8_t BatchOne, int8_t NoPad, int8_t SmallWeight, int8_t SmallKernel>
__global__ __aicore__ void conv2dv2(GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
    GM_ADDR offset_w, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // ...
    GET_TILING_DATA(tilingData, tiling);  // 从 tiling buffer 获取运行时数据

    // SmallKernel 走独立路径
    if constexpr (SmallKernel == 1 && OutputOrder == M_MODE && ...) {
        Conv2dSmallKernel<DTYPE_X, DTYPE_FILTER, biasType::T, DTYPE_Y> op;
        op.Init(tilingData);
        op.Process(x, filter, bias, y, nullptr);
    } else {
        // 普通卷积 vs 分组卷积
        if constexpr (GroupType == CONV_GROUP_TYPE_NORMAL_CONV) {
            Conv2dBase<fmapType, weightType, outputType, biasType, scaleType,
                Conv2DV1Param<FmapTiling, WeightTiling, L1PingPong, L0PingPong,
                    OutputOrder, IterOrder, GroupType, EnableSmallChannel,
                    WeightUbTrans, FmapCopyMode, InnerBatch, DisContinuous,
                    BatchOne, NoPad, SmallWeight>> baseConv2d;
            baseConv2d.RunConv2dKernel(x, filter, bias, y, tilingData);
        } else {
            GroupConv2d<...> groupConv2d;
            groupConv2d.RunConv2dKernel(x, filter, bias, y, tilingData);
        }
    }
}
```

**16 个 tilingkey 字段直接对应 16 个模板参数。**

### 6.2 Conv2DV1Param —— 编译期参数载体

`conv2d_v2.h:28-52`:

```cpp
template<int8_t FmapTiling, int8_t WeightTiling, int8_t L1PingPong, ...>
struct Conv2DV1Param : public Conv2dParam {
    constexpr static int8_t fmapTiling = FmapTiling;
    constexpr static int8_t weightTiling = WeightTiling;
    constexpr static int8_t l1PingPong = L1PingPong;
    constexpr static int8_t l0PingPong = L0PingPong;
    constexpr static int8_t outputOrder = OutputOrder;
    constexpr static int8_t iterOrder = IterOrder;
    constexpr static int8_t groupType = GroupType;
    // ... 所有 16 个字段
};
```

### 6.3 Conv2dIntf —— 编译期标志推导层

`conv2d_v2_intf.h:30` 中的 `Conv2dIntf` 从 `Conv2DV1Param`（作为其 `Config` 模板参数）推导出约 30 个编译期布尔标志，这些标志驱动 kernel 中所有的迭代策略、预加载方式、buffer 分配和指令选择。

---

## 7. 全链路数据流总结

```
┌─── HOST 侧（CPU 上运行）──────────────────────────────────────────────┐
│                                                                        │
│  DoOpTiling() → 计算 tile sizes, 核心数, 乒乓策略等                    │
│                                                                        │
│  SetTilingKey()                                                        │
│    → GetFmpTilingVal()    → 检查 kAL1 vs K, M vs L1/L0 → 0/1/2       │
│    → GetWeightTilingVal() → 检查 kBL1 vs K, N vs BL1/BL0 → 0/1/2     │
│    → GetL1PingPongVal()   → 从 pBufferFlag 位域提取 → 0/1/2/3        │
│    → ... (16 个字段)                                                   │
│    → ReSetTilingKeyPara() → 互斥校正                                  │
│    → GET_TPL_TILING_KEY() → 位编码为 uint64_t (例如 501)             │
│                                                                        │
│  TilingBase::Process()                                                 │
│    → context_->SetTilingKey(501)  ← 交接给 Runtime                    │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
                           │
                    tilingkey = 501 (uint64_t)
                           │
┌─── CANN Runtime ───────────────────────────────────────────────────────┐
│  查找匹配 (Conv2DV2, NCHW_FP16_..., tilingkey=501) 的预编译 .o        │
└────────────────────────────────────────────────────────────────────────┘
                           │
                    加载 kernel binary
                           │
┌─── KERNEL 侧（NPU 上运行）────────────────────────────────────────────┐
│                                                                        │
│  conv2dv2<1, 1, 3, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>()         │
│    → Conv2DV1Param<1,1,3,3,1,0,0,0,0,0,0,0,0,0,0>                    │
│      → Conv2dIntf 推导 ~30 个编译期布尔标志                            │
│        → hasNL0IterFlag=false (weight 全加载，无需 N 方向 L0 迭代)     │
│        → kPreLoadFlag=true (L1 全乒乓)                                 │
│        → iterateMFirstFlag=true (M 优先迭代)                           │
│    → Conv2dBase::RunConv2dKernel()                                    │
│      → Conv2dKernelInit() → 单核数据分区                               │
│      → Conv2dKernelImpl() → IterateAll() → Iterate() 循环             │
│        → 根据编译期标志走精确代码路径，零运行时分支开销                  │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 8. 关键文件索引

| 文件 | 用途 |
|------|------|
| `conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling_tilingkey.cpp` | Host 侧 tilingkey 计算（SetTilingKey, Get*Val, ReSetTilingKeyPara） |
| `conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling.h` | Conv2dBaseTiling 类声明 |
| `conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling.cpp` | 主流水线，GetTilingKey() 返回 tilingKey_ |
| `conv/conv2d_v2/op_host/op_tiling/conv2d_v2_tiling.cpp` | Tiling 注册（CONV_REGISTER_TILING_TEMPLATE） |
| `conv/conv2d_v2/op_host/op_tiling/conv2d_v2_tiling.h` | Conv2DTilingData 结构体 |
| `conv/conv2d_v2/op_host/config/ascend950/conv2d_v2_binary.json` | 编译配置（格式/dtype 组合） |
| `conv/conv2d_v2/op_kernel/conv2d_v2.cpp` | Kernel 入口（`__global__ conv2dv2` 模板函数） |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_tilingkey.h` | Kernel 侧 DECL + SEL 定义 |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_inner_batch_tilingkey.h` | Inner Batch tilingkey SEL 场景 |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_input_hwnc_tilingkey.h` | HWNC 输入 tilingkey SEL 场景 |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2.h` | Conv2DV1Param 模板结构体，Conv2dBase 类 |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_intf.h` | Conv2dIntf —— 编译期标志推导 |
| `conv/conv2d_v2/op_kernel/arch35/conv2d_v2_config.h` | Conv2dParam 基类，Conv2dCfg |
| `conv/common/op_kernel/arch35/conv_tilingkey.h` | 通用 conv 枚举值 + 公共 SEL 宏 |
| `conv/common/op_host/op_tiling/arch35/conv_template_utils.h` | ConvTilingKeyPara 结构体 |
| `common/inc/op_host/tiling_base.h` | TilingBase 基类，tilingKey_ 成员和 SetTilingKey 调用 |
