# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（向后兼容路径）

> 本文档是 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台；子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上的**向后兼容（Backward Compatible）路径专题文档**，专门介绍 arch35 上为兼容旧版 A16W8 NZ 算子而保留的第五条 Tiling 路径——`WeightQuantBatchMatmulV2TilingCustomBackwardCompatible`。
>
> 该路径在 arch35 五条 Tiling 路径中**优先级最低**（`CUSTOM_DEPRECATED_PRIORITY = 11`），仅当 RegBase（优先级 8）与 AdaptiveSplit（优先级 7）均不匹配时作为**兜底回退**启用，目的是让 arch35 平台能直接运行在旧架构（Ascend 910B / 910_93）上以 `c0Size = 32` 编译的 A16W8 NZ 权重模型，而无需重新量化或重新编译权重。
>
> 本文从「为什么需要兼容 → 兼容什么 → Host 侧准入与 TilingKey → Kernel 侧执行 → 与新路径的差异 → 测试与配置」逐层展开。Tiling Key 字段语义详见 [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)，五条路径总览详见 [arch35 Tiling 详细介绍](arch35_tiling.md)，反量化原理详见 [arch35 反量化详细介绍](arch35_antiquant.md)。
>
> 相关源码位置：
> - **Host 侧**（`op_host/op_tiling/arch35/backward_compatible/`）：
>   - `weight_quant_batch_matmul_v2_tiling_custom_backward_compatible.h`：类声明，继承 `WeightQuantBatchMatmulV2TilingCustom`
>   - `weight_quant_batch_matmul_v2_tiling_custom_backward_compatible.cpp`：`IsCapable` 准入判定 + `GetTilingKey` 字段填充 + 注册到 `TilingRegistryArch`（DAV_3510，优先级 11）
> - **Host 侧父类**（`op_host/op_tiling/`）：
>   - `weight_quant_batch_matmul_v2_tiling_custom.h` / `.cpp`：`WeightQuantBatchMatmulV2TilingCustom`，提供 `DoOpTiling`/`GetMatMulTiling`/`ComputeDefaultBlock` 等全部 tiling 求解逻辑（兼容路径**完全复用**，仅覆盖 `IsCapable` 与 `GetTilingKey`）
> - **Kernel 侧**（`op_kernel/`）：
>   - `weight_quant_batch_matmul_v2_custom_weight_nz.h`：`WeightQuantBatchMatmulV2CustomWeightNzKernel`，兼容路径的 kernel 执行体（与 910B/910_93 通用模板共用）
>   - `weight_quant_batch_matmul_v2_common.h`：`WeightQuantBatchMatmulV2Common` 基类，workspace 管理、跨核同步、UB/L1 buffer 初始化
>   - `weight_quant_batch_matmul_v2_tiling_data.h`：`WeightQuantBatchMatmulV2TilingData` 结构（兼容路径专用，约 60 字段）
>   - `arch35/weight_quant_batch_matmul_v2.cpp`：kernel 主入口，`SUB_ALGORITHM == CUSTOM_BACKWARD_COMPATIBLE` 分支（`:171-176`）
>   - `arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：特化表第 15、16 块（`:413-444`）

---

## 1. 为什么需要向后兼容

### 1.1 C0 尺寸的演进

arch35 平台对 NZ（FRACTAL_NZ）格式的 **C0**（Cube 基本块内轴尺寸）做了重新定义：

| 平台 | INT8 weight NZ 的 C0 | 含义 |
|---|---|---|
| Ascend 910B / 910_93 | **32** | NZ 布局为 `[CeilDiv(N,32), CeilDiv(K,16), 16, 32]`，内轴 32 个 INT8 元素 = 32B = 1 block |
| arch35（DAV_3510）原生 | **16** | NZ 布局为 `[CeilDiv(N,16), CeilDiv(K,16), 16, 16]`，内轴 16 个 INT8 元素 = 16B = 1 block |

> C0 是 NZ 格式中**最内层物理连续轴的长度**，决定了 L0B 装载粒度与 bank 对齐方式。arch35 将 INT8 NZ 的 C0 从 32 缩小到 16，是为了匹配新的 L0B/L1 bank 结构与 MMAD 指令的装载粒度，提升硬件利用率。

### 1.2 兼容性问题

旧架构（910B/910_93）上产出的 A16W8（FP16/BF16 × INT8）NZ 权重模型，其权重张量按 `C0 = 32` 排布。这类模型若直接在 arch35 原生路径（RegBase/AdaptiveSplit，要求 `c0Size == 16`）上运行，会因为 NZ 布局不匹配而产生**数据错位**。

为避免强制用户重新量化或重新转置权重，arch35 保留了向后兼容路径：

- **复用旧版 kernel**：`WeightQuantBatchMatmulV2CustomWeightNzKernel`（即 910B/910_93 上 `WeightQuantBatchMatmulV2TilingCustom` 使用的 kernel），该 kernel 本身就按 `C0 = 32` 设计。
- **新增 arch35 专属 tiling 模板**：`WeightQuantBatchMatmulV2TilingCustomBackwardCompatible`，继承旧版 tiling 求解逻辑，仅覆盖准入条件与 TilingKey 生成，使其能在 arch35 的 `TilingRegistryArch` 注册表中参与派发。

### 1.3 「向后兼容」的含义

| 维度 | 兼容对象 | 兼容方式 |
|---|---|---|
| **权重布局** | 旧 `C0=32` 的 A16W8 NZ 权重 | 复用按 `C0=32` 设计的 `CustomWeightNzKernel` |
| **Tiling 逻辑** | 910B/910_93 的 `WeightQuantBatchMatmulV2TilingCustom` | 继承父类，复用 `DoOpTiling`/`GetMatMulTiling`/`ComputeDefaultBlock` 等全部求解逻辑 |
| **TilingData 结构** | 旧版 `WeightQuantBatchMatmulV2TilingData`（约 60 字段） | 直接复用，不使用 arch35 新的精简结构（`RegBaseTilingDataParams`/`ASTilingDataParams`） |
| **算子行为** | 与 910B/910_93 上的 A16W8 NZ 算子**数值一致** | 同一套反量化公式、同一套 workspace 缓存机制 |

> **不兼容的部分**：TilingKey 生成方式不同。旧平台用 `TilingKeyConfigure::GenTilingKey()`（十进制拼接），arch35 兼容路径用 `GET_TPL_TILING_KEY(...)`（bit 字段打包，`SUB_ALGORITHM = CUSTOM_BACKWARD_COMPATIBLE = 7`），以适配 arch35 的编译期特化表。这是「Host 侧派发」的适配，不影响算子行为。

---

## 2. 路径定位

### 2.1 在五条路径中的位置

arch35 基础路径（`TilingRegistryArch`，DAV_3510）按优先级从高到低依次探测三条模板：

```
TilingRegistryArch.DoTilingImpl(context)
  │
  ├─ 优先级 7: AdaptiveSplit   ── IsCapable()? ── 是 ──▶ N-first 路径（C0=16，高性能）
  ├─ 优先级 8: RegBase         ── IsCapable()? ── 是 ──▶ RegBase 路径（C0=16，PerGroup 专用）
  └─ 优先级 11: BackwardCompatible ── IsCapable()? ── 是 ──▶ 兼容路径（C0=32，兜底）
                                                              │
                                                              ▼
                                                 WeightQuantBatchMatmulV2CustomWeightNzKernel
```

> 三条模板的 `IsCapable` 互斥：RegBase/AdaptiveSplit 要求 `c0Size == 16`，BackwardCompatible 要求 `c0Size == 32`。因此同一个算子调用只会命中其中一条，不存在冲突。

### 2.2 适用场景

| 维度 | 取值 |
|---|---|
| 平台 | DAV_3510（arch35 基础路径，**非** s8s4 分支、**非** 910-55） |
| x（左矩阵）dtype | FP16 或 BF16 |
| weight（右矩阵）dtype | **INT8**（即 A16W8） |
| weight 格式 | **FRACTAL_NZ** |
| C0 尺寸 | **32**（旧版 NZ 布局特征） |
| transA | **禁止**（`transA == false`） |
| transB | PER_CHANNEL 时 0/1 均可；PER_GROUP 时**禁止** |
| 反量化粒度 | PER_CHANNEL 或 PER_GROUP |
| PER_GROUP groupSize | 仅 64 或 128 |
| K/N 尺寸上限 | K ≤ 65535，N ≤ 65535 |
| bias | **不支持**（TilingKey 中 `HAS_BIAS` 与 `IS_BIAS_FP32` 均硬编码 `false`） |

### 2.3 与 s8s4 路径的关系

arch35 顶层 `TilingFunc`（`tiling_registry.cpp:77-114`）按 `supportMmadS8S4` 二分：

- **`supportMmadS8S4 == true`**：走 `TilingRegistry`，只跑 ASW/IterBatch（FixPipe 硬件反量化）。
- **`supportMmadS8S4 == false`**（DAV_3510 基础路径）：走 `TilingRegistryArch`，跑 RegBase/AdaptiveSplit/BackwardCompatible（矢量核软件反量化）。

BackwardCompatible **只在 `supportMmadS8S4 == false` 的 DAV_3510 基础路径上启用**。DAV_3510 + s8s4 场景（即 FixPipe 段）不会进入兼容路径。

---

## 3. Host 侧：`IsCapable` 准入判定

`WeightQuantBatchMatmulV2TilingCustomBackwardCompatible::IsCapable()`（`backward_compatible.cpp:27-68`）是兼容路径的**唯一准入闸门**。它通过一系列 `OP_TILING_CHECK` 断言逐条过滤，只有全部通过才返回 `true`。

### 3.1 准入条件逐条解析

```cpp
// backward_compatible.cpp:21-23
constexpr uint64_t SUPPORT_C0_SIZE = 32;
constexpr uint64_t MAX_SHAPE_DIM = 65535UL;
constexpr int32_t CUSTOM_DEPRECATED_PRIORITY = 11;
```

| # | 检查项 | 条件 | 失败日志关键词 |
|---|---|---|---|
| 1 | **格式** | `bFormat == FORMAT_FRACTAL_NZ` | "only support a16w8 nz format" |
| 2 | **x dtype** | `aDtype ∈ {DT_FLOAT16, DT_BF16}` | 同上 |
| 3 | **weight dtype** | `bDtype == DT_INT8` | 同上 |
| 4 | **C0 尺寸** | `c0Size == 32` | "C0 only support 32" |
| 5 | **transA** | `transA == false` | "cannot support x transpose" |
| 6 | **K/N 上限** | `kSize ≤ 65535 && nSize ≤ 65535` | "only support n < 65536 and k < 65536" |
| 7 | **反量化粒度** | `antiQuantType ∈ {PER_CHANNEL, PER_GROUP}` | "only support perchannel and per-group" |
| 8 | **PER_GROUP groupSize** | `groupSize ∈ {64, 128}` | "only support group_size = 64 or 128" |
| 9 | **PER_GROUP K 对齐** | `kSize % groupSize == 0` | "kSize align to group_size" |
| 10 | **PER_GROUP K/N 64 对齐** | `kSize % 64 == 0 && nSize % 64 == 0` | "kSize and nSize align to 64" |
| 11 | **PER_GROUP transB** | `transB == false` | "cannot support weight transpose for per-group" |

> 检查 1-4 是 A16W8 NZ + C0=32 的组合判定，是与 RegBase/AdaptiveSplit（`c0Size == 16`）互斥的**根本分水岭**。检查 5-7 限定了算子参数范围。检查 8-11 仅在 `PER_GROUP` 分支内执行（`backward_compatible.cpp:44-64`）。

### 3.2 与父类 `IsCapable` 的关系

父类 `WeightQuantBatchMatmulV2TilingCustom::IsCapable()`（`tiling_custom.cpp:49-81`）也有一组准入条件，但兼容路径**完全覆盖**了它——C++ 虚函数机制保证调用的是子类的 `IsCapable`，父类的检查不会执行。两者的关键差异：

| 维度 | 父类 `TilingCustom` | 子类 `BackwardCompatible` |
|---|---|---|
| C0 尺寸 | 不检查（依赖下游） | **必须 `== 32`** |
| weight dtype | 不限定 INT8 | **必须 INT8** |
| 格式 | 不限定 NZ | **必须 NZ** |
| groupSize | 仅 NZ+PER_GROUP 时检查 | PER_GROUP 时强制检查 |
| transA | 不检查 | **禁止** |
| K/N 上限 | 仅 NZ+PER_GROUP 时检查 | **始终检查** |
| 适用平台 | 910B/910_93（通用 `TilingRegistry`） | **仅 DAV_3510**（`TilingRegistryArch`） |

### 3.3 注册

```cpp
// backward_compatible.cpp:101-102
REGISTER_TILING_TEMPLATE_WITH_ARCH(WeightQuantBatchMatmulV2,
    WeightQuantBatchMatmulV2TilingCustomBackwardCompatible,
    static_cast<int32_t>(NpuArch::DAV_3510),
    CUSTOM_DEPRECATED_PRIORITY);  // = 11
```

- `WITH_ARCH(DAV_3510)`：注册到 `TilingRegistryArch`，仅在 `GetCurNpuArch() == DAV_3510` 时参与派发。
- 优先级 11：在 `TilingRegistryArch` 中最低（RegBase=8, AdaptiveSplit=7），即**最后探测**，仅在前面两条都不匹配时启用。

> 优先级常量定义于 `tiling_registry.cpp:33-44`，其中 `CUSTOM_DEPRECATED_PRIORITY = 11` 的命名（DEPRECATED）暗示这条路径是**遗留路径**，新模型应优先使用 C0=16 的原生路径。

---

## 4. Host 侧：`GetTilingKey` 字段填充

`WeightQuantBatchMatmulV2TilingCustomBackwardCompatible::GetTilingKey()`（`backward_compatible.cpp:70-99`）构造 arch35 格式的 TilingKey，使 kernel 侧能命中特化表第 15、16 块。

### 4.1 字段填充对照

| 字段 | 取值 | 宏 / 来源 | 说明 |
|---|---|---|---|
| `SOC_VERSION_TYPE` | **2** | `WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16` | 矢量核反量化路径标识，与 RegBase/AdaptiveSplit 一致 |
| `SUB_SOC_VERSION_TYPE` | 0 | `WQBMMV2_DEFAULT` | 预留 |
| `ANTIQUANT_SCENARIO` | 0 | `WQBMMV2_DEFAULT` | 预留 |
| `ALGORITHM` | **0** | `WQBMMV2_ALGO_VECTOR_ANTIQUANT` | 矢量核软件反量化（非 FixPipe） |
| `SUB_ALGORITHM` | **7** | `WQBMMV2_SUB_ALGO_CUSTOM_BACKWARD_COMPATIBLE` | 兼容路径专属子算法 |
| `TEMPLATE_CUSTOM` | **0** | `WQBMMV2_TEMPLATE_CUSTOM_DEFAULT` | 不使用 Mte2Configuration（kernel 不经 CMCT） |
| `API_CONSTEXPR` | 0 | `WQBMMV2_DEFAULT` | 预留 |
| `TRANS_A` | 实际值 | `matmulInfoPtr_->transA` | `IsCapable` 已保证为 `false` |
| `TRANS_B` | 实际值 | `matmulInfoPtr_->transB` | PER_CHANNEL 时 0/1；PER_GROUP 时 `false` |
| `ANTIQUANT_TYPE` | 实际值 | `matmulInfoPtr_->antiQuantType` | `IsCapable` 保证 PER_CHANNEL(2) 或 PER_GROUP(3) |
| `QUANT_TYPE` | 实际值 | `matmulInfoPtr_->quantType` | 输出量化粒度 |
| `HAS_ANTIQUANT_OFFSET` | 实际值 | `matmulInfoPtr_->hasAntiQuantOffset` | 0/1 |
| `HAS_BIAS` | **硬编码 `false`** | — | 兼容路径**不支持 bias** |
| `IS_BIAS_FP32` | **硬编码 `false`** | — | 同上 |
| `IS_WEIGHT_NZ` | 实际值 | `bFormat == FORMAT_FRACTAL_NZ` | `IsCapable` 已保证为 `true` |

### 4.2 `HAS_BIAS` 硬编码的含义

```cpp
// backward_compatible.cpp:84-85
bool hasBias = false;
bool isBiasFp32 = false;
```

兼容路径在 TilingKey 中**强制**将 `HAS_BIAS` 与 `IS_BIAS_FP32` 设为 `false`，即使算子实际带有 bias 输入。这意味着：

- 特化表中**不存在** `HAS_BIAS=1` 的兼容路径条目（`arch35_tiling_key.h:413-444` 只列了 `HAS_BIAS=0`）。
- 若算子带有 bias，`IsCapable` 不会拦截（它没检查 `hasBias`），但 TilingKey 会生成 `HAS_BIAS=0` 的 key，导致 **bias 不会在 kernel 中生效**——这是一个已知限制，兼容路径设计上就面向无 bias 的旧模型。

> 与之对比，RegBase/AdaptiveSplit 也硬编码 `HAS_BIAS=false`，但保留 `IS_BIAS_FP32` 取实际值（为未来 bias 支持预留类型位）。兼容路径则**双硬编码**，连类型位也不保留，表明 bias 支持不在兼容路径的演进计划内。

### 4.3 特化表匹配

`arch35_tiling_key.h` 中匹配兼容路径的两个特化块：

**第 15 块**（`:413-428`）—— PER_CHANNEL：

```cpp
// 守卫: WQBMMV2_S8 && !WEIGHT_ND  (即 INT8 weight + NZ 格式)
ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),     // 1 立方体 + 2 矢量
    SOC_VERSION_TYPE = SUPPORT_L1_TO_BT_BF16,                 // 2
    ALGORITHM = VECTOR_ANTIQUANT,                             // 0
    SUB_ALGORITHM = CUSTOM_BACKWARD_COMPATIBLE,               // 7
    TEMPLATE_CUSTOM = TEMPLATE_CUSTOM_DEFAULT,                // 0
    TRANS_A = 0,                                              // 禁止转置
    TRANS_B ∈ {0, 1},                                         // 转置/非转置各一特化
    ANTIQUANT_TYPE = PER_CHANNEL,                             // 2
    QUANT_TYPE = PER_TENSOR,                                  // 1
    HAS_ANTIQUANT_OFFSET ∈ {0, 1},                            // 有/无 offset 各一特化
    HAS_BIAS = 0, IS_BIAS_FP32 = 0,
    IS_WEIGHT_NZ = 1,
    TILING_STRUCT = WeightQuantBatchMatmulV2TilingData)       // 旧版 TilingData 结构
```

**第 16 块**（`:429-443`）—— PER_GROUP：

```cpp
// 守卫: WQBMMV2_S8 && !WEIGHT_ND
ASCENDC_TPL_ARGS_SEL(
    ...同上...
    TRANS_B = 0,                          // PER_GROUP 禁止转置
    ANTIQUANT_TYPE = PER_GROUP,           // 3
    QUANT_TYPE = PER_TENSOR,              // 1
    HAS_ANTIQUANT_OFFSET ∈ {0, 1},
    HAS_BIAS = 0, IS_BIAS_FP32 = 0,
    IS_WEIGHT_NZ = 1,
    TILING_STRUCT = WeightQuantBatchMatmulV2TilingData)
```

两个块展开后共产生 **6 个编译期特化**（PER_CHANNEL: transB×offset = 2×2 = 4；PER_GROUP: offset = 2，transB 恒 0）。

> 注意特化表中 `QUANT_TYPE = PER_TENSOR`——这意味着兼容路径特化**只匹配输出量化为 PER_TENSOR 的场景**。若 `quantType` 为其它值，特化表无匹配条目，构建系统会报编译错误。`IsCapable` 未拦截 `quantType`，这是因为旧版 A16W8 NZ 算子的输出量化场景默认就是 PER_TENSOR。

---

## 5. TilingData 结构

兼容路径使用 arch35 四种 TilingData 结构中**最大**的一个：`WeightQuantBatchMatmulV2TilingData`（`op_kernel/weight_quant_batch_matmul_v2_tiling_data.h:63-123`），约 60 个字段。

### 5.1 与其它路径 TilingData 的对比

| TilingData 结构 | 绑定路径 | 字段数 | 大小 |
|---|---|---|---|
| `RegBaseTilingDataParams` | RegBase | 少 | 小（核网格 + pingpong + BUB + TCubeTiling） |
| `ASTilingDataParams` | N-first | 中 | 三段尾块 + A 预加载 + TCubeTiling |
| `ASWTilingDataParams` | ASW / IterBatch | 中 | mTailTile/nTailTile + BatchParams + TCubeTiling |
| **`WeightQuantBatchMatmulV2TilingData`** | **BackwardCompatible** | **约 60** | **最大** |

### 5.2 关键字段

```cpp
struct alignas(8) WeightQuantBatchMatmulV2TilingData {
    // 核间切分
    uint8_t  vecBlockDimN, vecBlockDimK;      // 矢量核 N/K 维核数
    uint8_t  cubeBlockDimN, cubeBlockDimM, cubeBlockDimK;  // 立方体核 N/M/K 维核数
    // 矢量核基本块
    uint32_t vecSingleK, vecSingleN;          // 矢量核单次 K/N 轴处理量
    uint32_t vec2SingleM;                     // 矢量核 M 轴处理量
    uint32_t vecSingleKTail, vecSingleNTail;  // 尾块
    // 立方体核基本块
    uint32_t cubeTailM, cubeTailN;            // 立方体核尾块
    uint32_t cubeSingleNLoop, cubeSingleNTailLoop;
    // 矢量/立方体协同
    uint32_t vecCubeNRatio, vecCubeTailNRatio;  // 矢量核一轮反量化对应立方体核几轮 MMAD
    uint32_t vecCubeKRatio, vecCubeTailKRatio;
    // UB buffer 尺寸
    uint32_t wInQueueSize, offsetInQueueSize, scaleInQueueSize;
    uint32_t wOutQueueSize, antiQuantTmpBufferSize;
    // 循环计数
    uint64_t vecSingleKLoop, vecSingleNLoop;
    uint64_t vecSingleKTailLoop, vecSingleNTailLoop;
    uint64_t vec2SingleMLoop;
    // 对齐与形状
    uint64_t kAlign, nAlign;                  // K/N 对齐后尺寸（NZ C0=32 对齐）
    uint64_t kSize, nSize, mSize, groupSize;
    // L1/UB 物理尺寸
    uint64_t mAubSize, kAubSize, nBubSize, kBubSize;  // UB 中 A/B 矩阵 buffer
    uint64_t mCubSize, nCubSize;                       // UB 中 C 矩阵 buffer
    uint64_t mAL1Size, kAL1Size, nBL1Size, kBL1Size;  // L1 中 A/B 矩阵 buffer
    // 矩阵乘 tiling
    TCubeTiling matmulTiling;                 // CMCT/MatmulApi 的 tiling
    // ...
};
```

> 这个结构是 910B/910_93 时代的设计，字段较多是因为它把 UB/L1 的物理 buffer 尺寸、矢量/立方体协同比率等都显式写入 TilingData。arch35 原生路径（RegBase/AS）则把这些信息编译期化或隐式推导，TilingData 更精简。

### 5.3 Tiling 求解逻辑（复用父类）

兼容路径**不重写** `DoOpTiling`、`GetMatMulTiling`、`ComputeDefaultBlock` 等方法，全部复用父类 `WeightQuantBatchMatmulV2TilingCustom` 的实现（`tiling_custom.cpp`）：

1. `DoOpTiling()`（`:83-122`）：实例化 TilingData → `SetShapeSize()` 填充对齐尺寸 → `GetMatMulTiling()` 求立方体 tiling → `ComputeDefaultBlock()`/`ComputeGroupDefaultBlock()` 求矢量基本块 → 计算核间切分。
2. `SetShapeSize()`（`:124-152`）：按 `transB` 与 NZ 格式计算 `kAlign`/`nAlign`。NZ 非转置时 `kAlign = CeilAlign(kSize, BLOCK_CUBE=16)`，`nAlign = CeilAlign(nSize, weightBlockAlignSize)`；转置时反之。
3. `GetMatMulTiling()`（`:175-226`）：优先从 cache 取（`GetTilingFromCache`），否则调 `InvokeCacheTiling()`，再否则用 `MultiCoreMatmulTiling` 求解，最后 `AdjustMatmulTiling()` 按 NZ 格式微调 baseN/baseK/stepKa/stepKb。
4. `ComputeDefaultBlock()` / `ComputeGroupDefaultBlock()`（`:301-381`）：按 `transB`/`groupSize`/dtype 决定矢量核的 `(vecSingleK, vecSingleN)` 基本块。

#### 5.3.1 基本块求解常量

兼容路径（INT8 NZ）的矢量基本块求解使用以下编译期常量（`tiling_custom.cpp:34-41`）：

| 常量 | 值 | 用途 |
|---|---|---|
| `CUSTOM_NZ_TRANS_BASE_N` | 64 | NZ 转置场景的 `vecSingleN` |
| `CUSTOM_NZ_NO_TRANS_BASE_N` | 32 | NZ 非转置场景的 `vecSingleN` |
| `CUSTOM_NZ_TRANS_BF16_BASE_K` | 256 | NZ 转置 + BF16 的 `vecSingleK` |
| `CUSTOM_NZ_NO_TRANS_BF16_BASE_N` | 544 | NZ 非转置 + BF16 的 `vecSingleK`（常量名含 N 但赋给 K，为历史命名） |
| `CUSTOM_NZ_TRANS_FP16_BASE_K` | 384 | NZ 转置 + FP16 的 `vecSingleK` |
| `CUSTOM_NZ_NO_TRANS_FP16_BASE_K` | 864 | NZ 非转置 + FP16 的 `vecSingleK` |
| `CUSTOM_NZ_GROUP_BASE_N` | 48 | NZ + PER_GROUP 的 `vecSingleN`（`ComputeGroupDefaultBlock` NZ 分支） |

#### 5.3.2 INT8 NZ 基本块选择矩阵

`ComputeInt8VectorDefaultBlock()`（`:586-630`）中 NZ 格式分支的基本块取值：

| x dtype | transB | vecSingleN | vecSingleK |
|---|---|---|---|
| BF16 | true | 64 (`CUSTOM_NZ_TRANS_BASE_N`) | 256 (`CUSTOM_NZ_TRANS_BF16_BASE_K`) |
| BF16 | false | 32 (`CUSTOM_NZ_NO_TRANS_BASE_N`) | 544 (`CUSTOM_NZ_NO_TRANS_BF16_BASE_N`) |
| FP16 | true | 64 (`CUSTOM_NZ_TRANS_BASE_N`) | 384 (`CUSTOM_NZ_TRANS_FP16_BASE_K`) |
| FP16 | false | 32 (`CUSTOM_NZ_NO_TRANS_BASE_N`) | 864 (`CUSTOM_NZ_NO_TRANS_FP16_BASE_K`) |

> PER_GROUP 场景（`ComputeGroupDefaultBlock` NZ 分支，`:329-340`）固定 `vecSingleK = CUSTOM_NZ_TRANS_BF16_BASE_K = 256`，但当 `nSize > INT16_MAX` 且非转置时退化为 `vecSingleK = groupSize`；`vecSingleN` 在 BF16+转置时取 32，否则取 64。

#### 5.3.3 UB 空间约束求解

非 group 场景的 `ComputeVectorDefaultBlock`（`:442-456`）根据 UB 空间约束求解最大基本块，核心公式：

- **group 场景**：`n = ubSize * gs / (antiquantCoeff * k + weightCoeff * k * gs)`
- **非 group 场景**：`n = ub / (antiquantCoeff + weightCoeff * k)`

其中 `ComputeAntiquantBuffer`（`:511-553`）和 `ComputeWeightBuffer`（`:555-584`）分别计算反量化参数和 weight 在 UB 中占用的空间。BF16 场景额外考虑 FP32 中间 buffer（`weight32Tbuf_`）和 FP32 反量化计算的开销。

> 这套求解逻辑是 910B/910_93 上验证过的成熟实现，兼容路径直接复用保证了**数值与性能行为与旧平台一致**。

---

## 6. Kernel 侧：派发与执行

### 6.1 主入口派发

`op_kernel/arch35/weight_quant_batch_matmul_v2.cpp:153-176`（DAV_3510 基础路径段）：

```cpp
#if !defined(__DAV_310R6__) && !__FIXED_POINT_ONLY_CUBE_TO_L0C__
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);   // 1 立方体 + 2 矢量
    REGISTER_TILING_DEFAULT(wqbmmv2_tiling::WeightQuantBatchMatmulV2ASTilingDataParams);
    using DtypeBias = AscendC::Std::conditional_t<IS_BIAS_FP32, float, DTYPE_X>;
    ...
    if constexpr (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_ANTI_REG_SCSC) {
        // → RegBase
    } else if (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT ||
               SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK) {
        // → N-first (CMCT)
    } else if (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_CUSTOM_BACKWARD_COMPATIBLE) {
#if defined(A16) && defined(WQBMMV2_S8) && !defined(WEIGHT_ND)
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(WeightQuantBatchMatmulV2CustomWeightNzKernel,
                                        TRANS_A, TRANS_B, antiquantType,
                                        HAS_ANTIQUANT_OFFSET, quantType);
#endif
    }
#endif
```

派发要点：
- **编译期守卫**：`A16 && WQBMMV2_S8 && !WEIGHT_ND` 即「x 为 FP16/BF16 + weight 为 INT8 + NZ 格式」，与 `IsCapable` 一致。
- **核配比**：`KERNEL_TYPE_MIX_AIC_1_2`（1 立方体 + 2 矢量），与 RegBase/N-first 相同。
- **TilingData 解析**：`INVOKE_WEIGHT_QUANT_BMM_OP_IMPL` 宏（`:107-114`）用 `GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2TilingData, ...)` 解析 TilingData，而非 arch35 新结构。

### 6.2 `INVOKE_WEIGHT_QUANT_BMM_OP_IMPL` 宏

```cpp
// weight_quant_batch_matmul_v2.cpp:107-114
#define INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(templateClass, ...)                                                          \
    do {                                                                                                             \
        GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2TilingData, tilingDataIn, tiling);                       \
        templateClass<DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, __VA_ARGS__> op;                                   \
        op.Init(x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, userWS, &tilingDataIn, \
                &tPipe);                                                                                             \
        op.Process();                                                                                                \
    } while (0)
```

与 RegBase 的 `INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL`（解析 `RegBaseTilingDataParams`）和 N-first 的 `INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL`（解析 `ASTilingDataParams`）不同，兼容路径宏解析的是**旧版** `WeightQuantBatchMatmulV2TilingData`。

### 6.3 Kernel 执行体：`WeightQuantBatchMatmulV2CustomWeightNzKernel`

定义于 `op_kernel/weight_quant_batch_matmul_v2_custom_weight_nz.h`，继承 `WeightQuantBatchMatmulV2Common`（`weight_quant_batch_matmul_v2_common.h`）。

**模板参数**：

```cpp
template <typename xType, typename wType, typename biasType, typename yType,
          bool aTrans, bool bTrans,
          QuantType antiQuantType, bool hasAntiQuantOffset, QuantType quantType>
class WeightQuantBatchMatmulV2CustomWeightNzKernel
    : public WeightQuantBatchMatmulV2Common<xType, wType, biasType, yType,
                                            aTrans, bTrans, antiQuantType,
                                            hasAntiQuantOffset, quantType>;
```

由 `INVOKE_WEIGHT_QUANT_BMM_OP_IMPL` 实例化为 `<DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y, TRANS_A, TRANS_B, antiquantType, HAS_ANTIQUANT_OFFSET, quantType>`。

#### 6.3.1 Init 初始化流程

`Init()`（`custom_weight_nz.h:130-154`）按以下顺序初始化：

```
Init()
  ├─ BaseInit(tilingData, tPipe)              // 绑定 tiling 指针、pipe、curBlockIdx
  ├─ InitInputOutPut(x, weight, ..., y)       // 设置各 GM 张量地址 + wGlobal_ 绑定 NZ weight
  │    └─ wGlobal_.SetGlobalBuffer(weight, kAlign * nAlign)
  ├─ wFormat_ = CubeFormat::NZ                // 标记 NZ 格式
  ├─ ComputeConstexpr()                       // 推导核索引、cubeBaseN_、weightCacheSizeAlign_ 等
  ├─ [BF16 && !PER_GROUP] broadCastFactor_=2, brcbParams_ 调整  // BF16 的 brcb 需跳半
  ├─ weightCacheSizeAlign_ = CeilDiv(singleCoreN * cubeBlockDimN * kAlign, 256) * 256
  ├─ InitBuffer()                             // 分配 UB 内各 TQue/TBuf
  ├─ InitWorkSpace(workspace)                 // weightCache_ 绑定到 workspace GM 地址
  └─ [AIC only] mmObj.Init(&matmulTiling, pipe_)   // 初始化 MatmulImpl
```

**关键推导**（`ComputeConstexpr`，`common.h:268-320`）：
- `cubeBaseN_ = matmulTiling.singleCoreN * cubeBlockDimN`：立方体核一轮 N 轴总量。
- `weightCacheSizeAlign_`：单份 workspace 缓存大小，256B 对齐（保证 MTE3 写 workspace 的 512B 地址对齐）。
- `weightInnerAxisAlignSize_`：INT8 时 = `ONE_BLK_SIZE / sizeof(int8_t) = 32`，即 NZ 内轴 32 元素对齐（C0=32 的直接体现）。

#### 6.3.2 UB Buffer 分配

`InitBuffer()`（`common.h`）在 UB 中分配以下队列和缓冲区（以 A16W8 INT8 NZ 为例）：

| Buffer | 类型 | 位置 | 用途 |
|---|---|---|---|
| `offsetQueue_` | `TQue<VECIN, 1>` | UB | 反量化 offset 输入队列（单缓冲） |
| `scaleQueue_` | `TQue<VECIN, 1>` | UB | 反量化 scale 输入队列（单缓冲） |
| `originWeightQueue_` | `TQue<VECIN, 1>` | UB | 原始 INT8 weight 输入队列（单缓冲） |
| `weightOutputQueue_` | `TQue<VECOUT, 2>` | UB | 反量化后 FP16/BF16 weight 输出队列（双缓冲） |
| `weight16Tbuf_` | `TBuf` | UB | INT8→FP16 cast 中间结果 |
| `weight32Tbuf_` | `TBuf` | UB | [BF16] FP16→FP32 cast 中间结果（BF16 专用） |
| `offsetComputeTensor_` | `TBuf` | UB | offset 广播后的计算 buffer |
| `scaleComputeTensor_` | `TBuf` | UB | scale 广播后的计算 buffer |
| `antiquantParamsFp32TBuf_` | `TBuf` | UB | [BF16] antiquant 参数 FP32 中间 buffer |
| `sharedTmpBuffer_` | `TBuf` | UB | AntiQuant 库函数的临时 buffer |

> BF16 场景比 FP16 多用 `weight32Tbuf_`（4×N×K 字节）和 `antiquantParamsFp32TBuf_`，因反量化在 FP32 域进行以保证精度。FP16 场景直接在 FP16 域计算，无需 FP32 中间 buffer。

**`INT4_OR_INT8_BLOCK_SIZE`**（`custom_weight_nz.h:111`）：`GetBlockSize<wType>()`，INT8 时 = 32（即 C0=32），INT4 时 = 64。该值用于 `WeightCopyIn` 中计算 NZ 格式的 blockCount 和 blockLen，直接反映了 C0=32 的 NZ 布局特征。

**`Process()` 入口**（`:803-810`）按核类型分流：

```cpp
__aicore__ inline void Process() {
    if ASCEND_IS_AIV {
        ProcessVector();   // 矢量核：反量化 weight → workspace
    } else {
        ProcessCube();     // 立方体核：从 workspace 读反量化后 weight → MMAD → 输出
    }
}
```

### 6.4 矢量核流程：`ProcessVector`

`custom_weight_nz.h:543-567`，矢量核负责将 INT8 NZ weight 反量化为 FP16/BF16 并写入 workspace：

```
ProcessVector()
  │
  for cubeNLoopIdx in [0, cubeSingleNLoop):           // 遍历立方体核的每个 N 块
  │   ├─ nBaseOffset = cubeNLoopIdx * nBaseSize
  │   ├─ weightCacheIdx_ = cubeNLoopIdx % 3           // workspace 三缓冲轮询
  │   ├─ AntiquantWeight(cubeNLoopIdx, ...)            // 反量化当前 N 块的全部 K
  │   │    │
  │   │    for loopIdx in [singleCoreLoopStart, singleCoreLoopLimit):
  │   │    │   ├─ ComputeWeightOffsetInfo()            // 计算 (nOffset, kOffset)
  │   │    │   ├─ ComputeWeightSplitInfo()             // 计算尾块实际 (vecSingleN, vecSingleK)
  │   │    │   ├─ CopyInAntiquantParams()  [PER_CHANNEL/PER_GROUP]
  │   │    │   ├─ BrcbAntiquantParams()    [transB && !PER_GROUP]
  │   │    │   ├─ WeightCopyIn()           // GM INT8 → UB INT8
  │   │    │   ├─ WeightCast()             // INT8 → FP16 (BF16 场景再 → FP32)
  │   │    │   ├─ AntiQuantCompute()       // +offset ×scale
  │   │    │   │    ├─ PER_TENSOR:  ComputePerTensor()   // 标量 Adds+Muls
  │   │    │   │    ├─ PER_CHANNEL: ComputePerChannel()  // 按 N 通道 Mul/Add
  │   │    │   │    │    ├─ transB:   ComputePerChannelTrans()
  │   │    │   │    │    └─ !transB:  ComputePerChannelNotTrans()
  │   │    │   │    └─ PER_GROUP:   ComputePerGroup()    // 按 (N, K/group) Mul/Add
  │   │    │   │         ├─ transB:   ComputePerGroupTransF16/F32()
  │   │    │   │         └─ !transB:  ComputePerGroupNotTransF16/F32()
  │   │    │   └─ WeightCopyOut()          // UB FP16/BF16 → workspace (GM)
  │   │    │
  │   │    [loop 内穿插跨核同步: NotifyCube / WaitForCube]
  │   │
  │   └─ CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL_FLAG)  // 矢量核间同步
  │
  └─ NotifyCube()                                      // 通知立方体核：反量化完成
```

**反量化公式**（在 UB 内完成）：

$$
\text{antiquantWeight} = (\text{Cast}_{\text{INT8} \to \text{FP16/BF16}}(\text{weight}) + \text{offset}) \times \text{scale}
$$

- BF16 场景额外多做一次 `FP16 → FP32`（`WeightCast`，`:242-247`），反量化在 FP32 进行，最后 `WeightCopyOut` 时再 `FP32 → BF16`（`common.h:881-883`），以保证精度。
- PER_GROUP 的 scale/offset 形状为 `(K/groupSize, N)`，需按 group 切片广播到 weight 的对应 K 段。

#### 6.4.1 NZ 格式 WeightCopyIn 寻址

`WeightCopyIn`（`custom_weight_nz.h:171-194`）将 GM 中的 INT8 NZ weight 搬入 UB。NZ 格式下 weight 物理布局为 `[CeilDiv(N,C0), CeilDiv(K,16), 16, C0]`（C0=32），DataCopy 参数按 `bTrans` 分两种：

| transB | wSrcOffset 计算 | blockCount | blockLen | srcStride |
|---|---|---|---|---|
| true | `kOffset * nAlign + originNOffset * 32` | `vecNzSingleK / 32` | `vecNzSingleN` | `nAlign - vecNzSingleN` |
| false | `originNOffset * kAlign + kOffset * 32` | `vecNzSingleN / 32` | `vecNzSingleK` | `kAlign - vecNzSingleK` |

> `INT4_OR_INT8_BLOCK_SIZE = 32`（INT8）即 NZ 的 C0。blockCount 按 C0 分块是因为 NZ 格式每 32 个 INT8 元素为一个物理连续块，DataCopy 以块为单位跨步读取。

#### 6.4.2 NZ 格式 WeightCopyOut 寻址

`WeightCopyOut`（`common.h:877-915`）将反量化后的 FP16/BF16 weight 从 UB 写回 workspace（GM）。写入地址计算：

```
wDstOffset = weightCacheIdx_ * weightCacheSizeAlign_   // 三缓冲轮询基址
if (bTrans):
    wDstOffset += splitNOffset * kCacheAlignSize_ + kOffset
    copyoutParams.blockCount = vecSingleN, blockLen = vecSingleK * sizeof(xType)
    dstStride = (kCacheAlignSize_ - vecSingleK) * sizeof(xType)
else:
    wDstOffset += cubeBaseN_ * kOffset + splitNOffset
    copyoutParams.blockCount = vecSingleK, blockLen = vecSingleN * sizeof(xType)
    dstStride = (cubeBaseN_ - vecSingleN) * sizeof(xType)
```

> workspace 中的 weight 以 **ND 格式**排布（非 NZ），因为立方体核的 `MatmulImpl` 的 B 操作数声明为 `CubeFormat::NZ`（`custom_weight_nz.h:73`），MatmulImpl 内部会做 ND→NZ 的格式转换。矢量核只需将反量化结果按 ND 连续写入 workspace 即可。

#### 6.4.3 AntiQuantCompute 的 NZ 专属实现

NZ kernel **覆盖**了基类 `WeightQuantBatchMatmulV2Common::AntiQuantCompute`（`common.h:731-775`），不使用 `AntiQuant<>` 库函数，而是直接调用手写的 `ComputePerTensor`/`ComputePerChannel`/`ComputePerGroup`（`custom_weight_nz.h:523-538`）：

| 维度 | 基类 `AntiQuantCompute` | NZ kernel `AntiQuantCompute` |
|---|---|---|
| 实现方式 | 调用 `AntiQuant<>` 库函数（`common.h:766-773`） | 手写 `Adds`/`Muls`/`Add`/`Mul` 指令 |
| PER_CHANNEL | 库函数内部处理 | `ComputePerChannelTrans`/`ComputePerChannelNotTrans` 按 NZ 分块循环 |
| PER_GROUP | 库函数内部处理 | `ComputePerGroupTransF16`/`F32`/`NotTransF16`/`F32` 按 group×BLOCK_CUBE 循环 |
| 适用格式 | ND 格式 weight | **NZ 格式** weight（按 C0=32 分块寻址） |

> NZ kernel 的手写反量化直接按 NZ 物理布局（16×32 block）循环计算，避免库函数的 ND 假设。这是兼容路径复用 910B kernel 的体现——910B 时代的 NZ kernel 本就没有 `AntiQuant<>` 库函数可用。

### 6.5 立方体核流程：`ProcessCube`

`custom_weight_nz.h:726-767`，立方体核从 workspace 读取反量化后的 FP16/BF16 weight，做 MMAD：

```
ProcessCube()
  │
  for cubeNLoopIdx in [0, cubeSingleNLoop):
  │   ├─ WaitForVector()                               // 等待 flag8（AIV→AIC：反量化完成）
  │   ├─ SetMatmulParams(cubeNLoopIdx, ...)             // 设置 A/B/C 偏移与尾块
  │   │    ├─ mmObj.SetTensorA(xGlobal_[aOffset], aTrans)
  │   │    ├─ mmObj.SetTensorB(weightCache_[wDstOffset], bTrans)  // B 来自 workspace
  │   │    │    └─ wDstOffset = (cubeNLoopIdx % 3) * weightCacheSizeAlign_ + bOffset
  │   │    └─ [biasFlag_ 为 true 时] mmObj.SetBias(biasGlobal_[nOffset])
  │   ├─ mmObj.IterateAll(yGlobal_[cOffset])            // 执行 MMAD + 输出
  │   ├─ mmObj.End()
  │   ├─ [cubeNLoopIdx > 0] WaitFlagDevLocal(flag7)     // 等待所有 AIC 完成上一轮
  │   ├─ [cubeNLoopIdx+1 < loop] CrossCoreSetFlag(flag7) // 通知所有 AIC 当前轮完成
  │   └─ [cubeNLoopIdx+2 < loop] NotifyVector()         // 设置 flag9，前看 2 步通知矢量核
```

> **`biasFlag_` 实际为 `false`**：因 `HAS_BIAS` 硬编码 `false`，`SetBias` 分支（`:782-784`）永远不会执行。`biasFlag_` 在 `InitInput` 中根据 TilingKey 的 `HAS_BIAS` 设置，而兼容路径该位恒为 0。

> 立方体核的 B 操作数（`weightCache_`）指向 workspace 中反量化后的 weight，而非原始 INT8 weight。`wDstOffset` 使用 `cubeNLoopIdx % WEIGHT_CACHE_COUNT` 计算三缓冲偏移（`:780`），与矢量核的 `weightCacheIdx_`（`:560`）对齐。这是兼容路径「矢量核反量化 → workspace → 立方体核 MMAD」两阶段流水线的核心。

### 6.6 Workspace 机制

兼容路径**必须使用 workspace**，用于在矢量核与立方体核之间传递反量化后的 weight：

- **workspace 分配**：`GetWorkspaceSize()`（`tiling_custom.cpp:646-665`）计算 workspace 大小：
  ```cpp
  uint64_t weightCacheCount = std::min(3, tilingData_->cubeSingleNLoop);  // 最多 3 份
  uint64_t weightCacheNSize = matmulTiling.singleCoreN * cubeBlockDimN;
  uint64_t weightCacheSize = kAlign * weightCacheNSize;
  uint64_t weightCacheAlignSize = CeilDiv(weightCacheSize, 256) * 256;    // 256B 对齐
  workspaceSize_ = weightCacheAlignSize * weightCacheCount * sizeof(xType) + workspaceNum;
  ```
- **三缓冲轮询**：`WEIGHT_CACHE_COUNT = 3`（`common.h:159`），workspace 分成 3 份轮询使用，使矢量核反量化第 `i+1` 个 N 块时立方体核仍在消费第 `i` 个 N 块，隐藏反量化延迟。
  ```cpp
  // custom_weight_nz.h:560
  this->weightCacheIdx_ = cubeNLoopIdx % this->WEIGHT_CACHE_COUNT;
  ```
- **workspace 初始化**：`InitWorkSpace()`（`common.h:260-262`）将 `weightCache_` 绑定到 workspace 的 GM 地址。

> arch35 原生路径（RegBase/N-first）通过 L1 直接传递反量化后 weight（`Intrinsic_data_move_l12bt`），**不需要 workspace**。兼容路径因复用旧版 kernel，仍走「UB → workspace(GM) → L1」的三跳路径，这是其性能低于原生路径的原因之一。

---

## 7. 跨核同步模型

兼容路径使用 `WeightQuantBatchMatmulV2Common` 基类（`common.h:145-155`）定义的同步常量，与 arch35 原生路径的同步模型**不同**：

### 7.1 同步常量

| 常量 | 值 | 含义 | 使用方 |
|---|---|---|---|
| `SYNC_AIV_ONLY_ALL_FLAG` | 6 | 矢量核间同步（所有矢量核完成当前 N 块反量化） | `ProcessVector` 中 `CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(6)` |
| `SYNC_AIC_ONLY_ALL_FLAG` | 7 | 立方体核间同步（所有立方体核完成当前 N 块 MMAD） | `ProcessCube` 中 `CrossCoreSetFlag<SYNC_MODE0, PIPE_FIX>(7)` |
| `SYNC_AIV_AIC_FLAG` | 8 | AIV → AIC 同步（反量化完成，可 MMAD） | `NotifyCube()` 中 `CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(8)` |
| `SYNC_AIC_AIV_FLAG` | 9 | AIC → AIV 同步（MMAD 完成，可覆盖 workspace） | `NotifyVector()` 中 set flag 9 |

### 7.2 与 arch35 原生路径同步模型的差异

| 维度 | 兼容路径（`common.h`） | RegBase（`reg_base_common.h:438`） | N-first（`tool_arch35.h`） |
|---|---|---|---|
| AIV→AIC flag | 8 | **2**（局部重定义） | 8 |
| AIC→AIV flag | 9 | **1**（局部重定义） | 9 |
| ping/pong 偏移 | 无（用 workspace 三缓冲） | `FLAG_ID_MAX=16` 偏移 | `FLAG_ID_MAX=16` 偏移 |
| 矢量核间同步 | flag 6（`SYNC_MODE0`） | 无 | 无 |
| 立方体核间同步 | flag 7（`SYNC_MODE0`） | 无 | 无 |

> 兼容路径额外引入了 flag 6/7 做**同类核间同步**（`SYNC_MODE0` = 所有核等待），这是因为旧版 kernel 的 workspace 三缓冲要求所有矢量核 / 立方体核在切换 N 块时步调一致。arch35 原生路径用 L1 ping-pong + `FLAG_ID_MAX` 偏移实现更细粒度的双缓冲同步，无需同类核全局同步。

### 7.3 `NotifyCube` 的两段式同步

`NotifyCube()`（`custom_weight_nz.h:717-721`）并非简单地设置 flag8，而是**先等待 flag6 再设置 flag8**：

```cpp
__aicore__ inline void NotifyCube() {
    this->WaitFlagDevLocal(this->SYNC_AIV_ONLY_ALL_FLAG);  // 先等 flag6：所有 AIV 完成反量化
    CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(this->SYNC_AIV_AIC_FLAG);  // 再设 flag8：通知 AIC 可 MMAD
}
```

这保证了只有**所有矢量核**都完成当前 N 块的反量化并写入 workspace 后，才通知立方体核读取。`NotifyCube` 的调用时机：

- **N=0**：在 `ProcessVector` 循环结束后调用（`:566`）——第一个 N 块反量化完成后通知立方体核启动。
- **N≥1**：在 `AntiquantWeight` 内部、每个核的 `singleCoreLoopStart` 处调用（`:624-626`）——矢量核在开始处理新 N 块的第一轮时，先通知立方体核上一个 N 块已就绪。

`WaitForCube()`（等待 flag9）仅在 `cubeNLoopIdx > 1` 时调用（`:627-629`），确保矢量核在覆盖 workspace 第 `i` 块前，立方体核已消费完该块（立方体核通过前看 2 步的 `NotifyVector` 提前释放）。

### 7.4 流水时序

```
矢量核 (AIV):
  ┌─ AntiquantWeight(N=0) ──┬── AntiquantWeight(N=1) ──┬── AntiquantWeight(N=2) ──...
  │                          │                          │
  │ NotifyCube(flag8)        │ NotifyCube(flag8)        │
  ▼                          ▼                          ▼
立方体核 (AIC):
  ┌── WaitForVector ── MMAD(N=0) ──┬── MMAD(N=1) ──┬── MMAD(N=2) ──...
  │                                 │               │
  │                     NotifyVector(flag9)          │
  │                     (前看 2 步，矢量核可开始 N=2) │
```

- 矢量核**领先立方体核 1 个 N 块**（`cubeNLoopIdx > 1 && loopIdx == singleCoreLoopStart` 时 `WaitForCube`，保证 workspace 第 `i` 块不被立方体核还在读时覆盖）。
- 立方体核**前看 2 步**通知矢量核（`cubeNLoopIdx + 2 < cubeSingleNLoop` 时 `NotifyVector`），给矢量核足够的反量化提前量。
- 矢量核间通过 flag6（`SYNC_MODE0`）保证所有 AIV 在切换 N 块前步调一致；立方体核间通过 flag7（`SYNC_MODE0`）保证所有 AIC 在切换 N 块前步调一致。

---

## 8. 与 arch35 原生路径的全面对比

| 维度 | BackwardCompatible | RegBase | AdaptiveSplit (N-first) |
|---|---|---|---|
| **优先级** | 11（最低，兜底） | 8 | 7 |
| **C0 尺寸** | **32**（旧版） | 16 | 16 |
| **weight dtype** | 仅 INT8 | INT4/FP4/INT8 | INT4/FP4/INT8/FP8/MX |
| **反量化粒度** | PER_CHANNEL / PER_GROUP | 仅 PER_GROUP | 全粒度 |
| **TilingData** | `WeightQuantBatchMatmulV2TilingData`（60 字段，旧版） | `RegBaseTilingDataParams`（精简） | `ASTilingDataParams`（精简） |
| **Tiling 求解** | 复用 910B `TilingCustom` | 自研 `RegBaseTiling` | 自研 `AdaptiveSplitTiling` |
| **反量化后 weight 传递** | UB → **workspace(GM)** → L1 | UB → **L1**（`l12bt`） | UB → **L1**（`l12bt`） |
| **workspace** | **必须**（3 份 weight 缓存） | 不需要 | 不需要 |
| **跨核同步** | flag 6/7/8/9（含同类核同步） | flag 1/2 + `FLAG_ID_MAX` | flag 8/9 + `FLAG_ID_MAX` |
| **bias 支持** | **不支持**（硬编码 false） | 不支持（硬编码 false，预留类型位） | 不支持（硬编码 false） |
| **性能** | 最低（workspace 中转 + 全核同步） | 高（L1 直传 + ping-pong） | 最高（CMCT 托管 + A 预加载） |
| **Kernel 类** | `CustomWeightNzKernel`（910B 共用） | `RegBaseKernel`（arch35 专属） | `BasicBlockController`/CMCT（arch35 专属） |
| **核配比** | `MIX_AIC_1_2` | `MIX_AIC_1_2` | `MIX_AIC_1_2` |
| **设计目标** | 兼容旧模型 | PerGroup 高性能 | 通用高性能 |

### 8.1 性能差异的根因

兼容路径性能最低，原因有三：

1. **workspace 中转**：反量化后 weight 需从 UB → GM(workspace) → L1，比原生路径的 UB → L1 多一次 GM 往返。
2. **全核同步**：flag 6/7 的 `SYNC_MODE0` 要求所有同类核同步等待，而原生路径用 ping-pong + `FLAG_ID_MAX` 偏移实现相邻核的异步流水。
3. **Tiling 粒度**：复用 910B 的 tiling 求解，未针对 arch35 的 L0B/L1 bank 结构优化 `baseN`/`baseK`/`stepK`。

> 因此，**新模型应优先使用 C0=16 的 NZ 权重**，以走 RegBase/AdaptiveSplit 原生路径。兼容路径仅供旧模型过渡使用。

---

## 9. 测试

### 9.1 单元测试

测试文件：`tests/ut/op_host/test_weight_quant_batch_matmul_v2_custom_backward_compatible_tiling.cpp`。

测试通过参数化用例验证 `IsCapable` 准入与 `GetTilingKey` 生成。每个用例构造一个 `TilingContext`，调用注册的 `tilingFunc`，断言 `GetTilingKey()` 与 `GetBlockDim()` 符合预期。

**测试用例格式**（`:267-270`）：

```
m k n antiQuantOffsetExistFlag quantScaleExistFlag quantOffsetExistFlag biasFlag
transA transB group Xdtype weigthDtype quantScaleDtype yDtype
aicNum aivNum weightFormat(0:ND,1:NZ) ExceptionTest
```

> `group`：`-1` = per-channel，`0` = per-tensor，`>1` = per-group。

**测试用例**（`:272-278`）：

| 用例 | m | k | n | offset | transB | group | antiQuantType | 期望 tilingKey | 期望 blockDim |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 960 | 1024 | 0 | 0 | -1 | PER_CHANNEL | 34661756930 | 32 |
| 2 | 16 | 960 | 1024 | 1 | 0 | -1 | PER_CHANNEL | 38956724226 | 32 |
| 3 | 16 | 960 | 1024 | 0 | 1 | -1 | PER_CHANNEL | 34670145538 | 32 |
| 4 | 16 | 960 | 1024 | 1 | 1 | -1 | PER_CHANNEL | 38965112834 | 32 |
| 5 | 16 | 960 | 1024 | 0 | 0 | 64 | PER_GROUP | 34678534146 | 32 |
| 6 | 16 | 960 | 1024 | 1 | 0 | 64 | PER_GROUP | 38973501442 | 32 |

**公共参数**：`x=FP16, weight=INT8, quantScale=UINT64, y=FP16, aicNum=32, aivNum=64, weightFormat=NZ`，平台信息中 `NpuArch=3510`、`Short_SoC_version=Ascend910_95`。

**TilingKey 差异分析**：

- 用例 1→2（offset 0→1）：TilingKey 增加 `4294967296 = 2^32`，对应 `HAS_ANTIQUANT_OFFSET` 位从 0→1。
- 用例 1→3（transB 0→1）：TilingKey 增加 `8388608 = 2^23`，对应 `TRANS_B` 位从 0→1。
- 用例 1→5（PER_CHANNEL→PER_GROUP，group -1→64）：TilingKey 增加 `16777216 = 2^24`，对应 `ANTIQUANT_TYPE` 字段变化（PER_CHANNEL=2 → PER_GROUP=3）。

#### 9.1.1 TilingKey Bit 布局

`GET_TPL_TILING_KEY` 宏按 `ASCENDC_TPL_ARGS_DECL` 中字段的**声明顺序从 LSB 到 MSB** 打包。兼容路径的 15 个字段共占 36 bit，布局如下：

| bit 位 | 字段 | 位宽 | 兼容路径取值 | 用例 1 贡献 |
|---|---|---|---|---|
| 0-3 | `SOC_VERSION_TYPE` | 4 | 2 (`SUPPORT_L1_TO_BT_BF16`) | `2 << 0` = 2 |
| 4-5 | `SUB_SOC_VERSION_TYPE` | 2 | 0 | 0 |
| 6-7 | `ANTIQUANT_SCENARIO` | 2 | 0 | 0 |
| 8-11 | `ALGORITHM` | 4 | 0 (`VECTOR_ANTIQUANT`) | 0 |
| 12-15 | `SUB_ALGORITHM` | 4 | 7 (`CUSTOM_BACKWARD_COMPATIBLE`) | `7 << 12` = 28672 |
| 16-19 | `TEMPLATE_CUSTOM` | 4 | 0 (`CUSTOM_DEFAULT`) | 0 |
| 20-21 | `API_CONSTEXPR` | 2 | 0 | 0 |
| 22 | `TRANS_A` | 1 | 0（禁止） | 0 |
| 23 | `TRANS_B` | 1 | 0 或 1 | 0（用例 1）/ `1 << 23` = 8388608（用例 3） |
| 24-27 | `ANTIQUANT_TYPE` | 4 | 2(PER_CHANNEL) 或 3(PER_GROUP) | `2 << 24` = 33554432 |
| 28-31 | `QUANT_TYPE` | 4 | 1(`PER_TENSOR`) | `1 << 28` = 268435456 |
| 32 | `HAS_ANTIQUANT_OFFSET` | 1 | 0 或 1 | 0（用例 1）/ `1 << 32` = 4294967296（用例 2） |
| 33 | `HAS_BIAS` | 1 | 0（硬编码） | 0 |
| 34 | `IS_BIAS_FP32` | 1 | 0（硬编码） | 0 |
| 35 | `IS_WEIGHT_NZ` | 1 | 1 | `1 << 35` = 34359738368 |

**用例 1 验证**：`2 + 28672 + 33554432 + 268435456 + 34359738368 = 34661756930` ✓

> 与旧平台 `TilingCustom::GetTilingKey()`（`tiling_custom.cpp:693-722`）的 19 字段布局不同——旧平台使用 `socVersionType=1`(L0C_TO_OUT)、`algorithm=3`(CUSTOM) 等不同编码，且字段集不同（含 `subAlgorithmCustom`、`innerPrecise`、`templateExtra`、`fullLoadMode`、`batch` 等）。兼容路径改用 arch35 的 15 字段布局，是「Host 侧派发适配」的体现，不影响 kernel 行为。

### 9.2 示例代码

示例目录：`examples/arch35/`，其中与兼容路径相关的是：

- `test_aclnn_weight_quant_batch_matmul_v2_f16s8_nz.cpp`：FP16 × INT8 NZ（C0=32 时走兼容路径，C0=16 时走 RegBase/AS）

该示例调用 `aclnnWeightQuantBatchMatmulNz` API，构造 FP16 x × INT8 NZ weight 的算子调用。在 arch35 上，若 weight 的 NZ 布局 C0=32，则 tiling 阶段命中兼容路径。

---

## 10. 二进制配置

### 10.1 ascend350 配置

`op_host/config/ascend350/weight_quant_batch_matmul_v2_binary.json:119` 定义了兼容路径对应的二进制条目：

```json
{
    "bin_filename": "WeightQuantBatchMatmulV2_fp16_int8_weight_nz_fp16",
    "inputs": [
        {"name": "x", "dtype": "float16", "format": "ND"},
        {"name": "weight", "dtype": "int8", "format": "FRACTAL_NZ"},
        {"name": "antiquant_scale", "dtype": "float16", "format": "ND"},
        {"name": "antiquant_offset", "dtype": "float16", "format": "ND", "paramType": "optional"},
        ...
    ],
    "outputs": [{"name": "y", "dtype": "float16", "format": "ND"}]
}
```

> ascend350（即 DAV_3510）的 INT8 NZ 条目**不区分 C0=16/32**——C0 尺寸由运行期 `matmulInfoPtr_->c0Size` 决定，tiling 阶段据此派发到原生路径或兼容路径。同一个二进制条目可能编译出两套 kernel 特化（C0=16 走 RegBase/AS，C0=32 走 BackwardCompatible），由 TilingKey 区分。

### 10.2 与 ascend910b 配置的对比

ascend910b 上同样有 `WeightQuantBatchMatmulV2_fp16_int8_fp16_weight_nz`（`:1165`）条目，但走的是通用 `WeightQuantBatchMatmulV2TilingCustom`（优先级 4，注册到 `TilingRegistry`），不经过 `TilingRegistryArch`。两者使用的 kernel 执行体（`CustomWeightNzKernel`）相同，差异仅在 Host 侧 tiling 与 TilingKey 生成。

---

## 11. 已知限制与注意事项

### 11.1 功能限制

| 限制 | 说明 |
|---|---|
| **不支持 bias** | `HAS_BIAS`/`IS_BIAS_FP32` 双硬编码 `false`；即使算子带 bias 输入，kernel 也不会消费 |
| **仅 A16W8** | weight 必须为 INT8；不支持 INT4/FP4/FP8/MX |
| **仅 NZ 格式** | weight 必须为 FRACTAL_NZ；ND 格式走 RegBase/AS |
| **禁止 transA** | `IsCapable` 拒绝 `transA == true` |
| **PER_GROUP 限制多** | `groupSize ∈ {64,128}`、`kSize % groupSize == 0`、`kSize % 64 == 0 && nSize % 64 == 0`、禁止 transB |
| **K/N ≤ 65535** | 超大 shape 不支持 |

### 11.2 性能限制

- **workspace 必需**：需额外 GM 空间缓存反量化后 weight（最多 3 份 `kAlign × singleCoreN × cubeBlockDimN × sizeof(xType)`）。
- **全核同步开销**：`SYNC_MODE0` 的同类核同步在核数较多时成为瓶颈。
- **未针对 arch35 优化**：tiling 求解与 kernel 均为 910B 实现，未利用 arch35 新硬件特性（如 `l12bt` 直传、新 bank 结构）。

### 11.3 迁移建议

**新模型**应使用 **C0=16** 的 NZ 权重，以走 RegBase（PER_GROUP）或 AdaptiveSplit（全粒度）原生路径，获得更优性能。迁移方法：

1. 重新量化权重，按 C0=16 的 NZ 布局排布（`[CeilDiv(N,16), CeilDiv(K,16), 16, 16]`）。
2. 确保模型图中的 `WeightQuantBatchMatmulV2` 节点 weight 输入为新的 C0=16 NZ 张量。
3. 验证 tiling 日志中 `SUB_ALGORITHM` 为 `ANTI_REG_SCSC`(5) 或 `N_FIRST_*`(2/3)，而非 `CUSTOM_BACKWARD_COMPATIBLE`(7)。

> 兼容路径作为过渡方案保留，后续版本可能随旧模型淘汰而移除（优先级常量命名 `CUSTOM_DEPRECATED_PRIORITY` 即暗示其 deprecated 地位）。

---

## 12. 端到端流程图

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Host 侧（CPU）                                                          │
│                                                                          │
│  TilingFunc(context)                                                     │
│   ├─ supportMmadS8S4 == false  &&  GetCurNpuArch() == DAV_3510           │
│   │   → TilingRegistryArch.DoTilingImpl()                                │
│   │                                                                      │
│   │      按优先级探测:                                                     │
│   │      ├─ [7] AdaptiveSplit.IsCapable()  → false (c0Size=32)           │
│   │      ├─ [8] RegBase.IsCapable()        → false (c0Size=32)           │
│   │      └─ [11] BackwardCompatible.IsCapable() → true (c0Size=32, W8NZ) │
│   │                                                                      │
│   │      BackwardCompatible.DoOpTiling()  [复用父类 TilingCustom]          │
│   │       ├─ SetShapeSize()              (kAlign/nAlign, NZ C0=32 对齐)   │
│   │       ├─ GetMatMulTiling()           (CMCT cache / MultiCoreMatmul)  │
│   │       ├─ ComputeDefaultBlock()       (vecSingleK/N 基本块)            │
│   │       └─ GetTilingKey()                                             │
│   │            SOC=2, ALGO=0, SUB_ALGO=7, TC=0,                         │
│   │            TRANS_A=0, TRANS_B=actual, ANTIQUANT=actual,             │
│   │            QUANT=actual, OFFSET=actual,                             │
│   │            HAS_BIAS=false, IS_BIAS_FP32=false, IS_WEIGHT_NZ=true    │
│   │                                                                      │
│   │      → TilingKey (uint64) + TilingData (WeightQuantBatchMatmulV2-    │
│   │                                          TilingData, ~60 字段)       │
│   │                                                                      │
│   └─ 下发到 GM                                                           │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Kernel 侧（NPU, 编译期实例化 + 运行期执行）                                │
│                                                                          │
│  编译期:                                                                 │
│    ASCENDC_TPL_SEL 特化表第 15/16 块匹配                                 │
│    (SUB_ALGORITHM=7, S8 && !WEIGHT_ND)                                   │
│    → 实例化 WeightQuantBatchMatmulV2CustomWeightNzKernel<                │
│        FP16/BF16, INT8, BiasType, FP16/BF16,                             │
│        false, transB, antiQuantType, hasOffset, quantType>               │
│                                                                          │
│  运行期:                                                                 │
│    weight_quant_batch_matmul_v2.cpp:171-176                              │
│    └─ if constexpr (SUB_ALGORITHM == CUSTOM_BACKWARD_COMPATIBLE)         │
│         INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(CustomWeightNzKernel, ...)       │
│         ├─ GET_TILING_DATA_WITH_STRUCT(WeightQuantBatchMatmulV2TilingData)│
│         ├─ op.Init(x, weight, ..., workspace, &tilingData, &tPipe)      │
│         │   ├─ InitWorkSpace(workspace)  → weightCache_ 绑定 GM          │
│         │   └─ mmObj.Init(&matmulTiling)  [AIC only]                     │
│         └─ op.Process()                                                  │
│             ├─ AIV: ProcessVector()                                      │
│             │   ├─ for cubeNLoopIdx:                                     │
│             │   │   ├─ AntiquantWeight()  (INT8→FP16/BF32, +offset×scale)│
│             │   │   ├─ WeightCopyOut()    (UB → workspace, 3 缓冲轮询)   │
│             │   │   └─ CrossCoreSetFlag(flag6)  [AIV 间同步]             │
│             │   └─ NotifyCube(flag8)                                     │
│             └─ AIC: ProcessCube()                                        │
│                 ├─ for cubeNLoopIdx:                                     │
│                 │   ├─ WaitForVector(flag8)                              │
│                 │   ├─ mmObj.SetTensorB(weightCache_[...])  [从 workspace]│
│                 │   ├─ mmObj.IterateAll(yGlobal_[...])                   │
│                 │   ├─ WaitFlag(flag7)  [AIC 间同步]                     │
│                 │   └─ NotifyVector(flag9)  [前看 2 步]                   │
│                 └─ 输出 y                                                │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 13. 相关文档

- [arch35 总览](arch35_overview.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)（§4.8 模板五：BackwardCompatible）
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)
- [arch35 反量化详细介绍](arch35_antiquant.md)
- [arch35 矢量核详细介绍](arch35_vector_core.md)
- [arch35 立方体核详细介绍](arch35_cube_core.md)
- [arch35 L1 详细介绍](arch35_l1.md)
- [arch35 双缓冲详细介绍](arch35_double_buffer.md)
- [arch35 CMCT 转换器详细介绍](arch35_cmct_convertor.md)
- [arch35 低精度数据类型详细介绍](arch35_low_precision_dtypes.md)
- [aclnnWeightQuantBatchMatmulV2 API](aclnnWeightQuantBatchMatmulV2.md)
- [aclnnWeightQuantBatchMatmulNz API](aclnnWeightQuantBatchMatmulNz.md)
