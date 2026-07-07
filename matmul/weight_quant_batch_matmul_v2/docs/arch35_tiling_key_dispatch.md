# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（Tiling Key 派发）

> 本文档是 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台；子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上的**Tiling Key 派发专题文档**，专门介绍 Tiling Key 如何作为 Host 侧 Tiling 与 Kernel 侧编译期特化之间的「桥」：Host 侧依据硬件能力与算子参数选定一条 Tiling 路径并打包出一个 36 bit 的 Tiling Key，Kernel 侧据此在编译期实例化唯一匹配的 kernel 特化，做到「运行期零分派开销」。
>
> 本文从「Tiling Key 是什么 → 字段布局 → Host 派发（注册表 + IsCapable + GetTilingKey）→ Kernel 派发（编译期特化表 + `if constexpr` 链）→ 路径约束」逐层展开。各 Tiling 路径的切分求解细节见 [arch35 Tiling 详细介绍](arch35_tiling.md)，反量化原理见 [arch35 反量化详细介绍](arch35_antiquant.md)，本文只聚焦「派发」这一横切机制。
>
> 相关源码位置：
> - **Kernel 侧 Tiling Key 定义**（`op_kernel/arch35/`）：
>   - `weight_quant_batch_matmul_v2_arch35_tiling_key.h`：15 字段声明（`ASCENDC_TPL_ARGS_DECL`）+ 编译期特化表（`ASCENDC_TPL_SEL`，25 个 `ASCENDC_TPL_ARGS_SEL` 块）+ 编译期类型守卫宏（`A16`/`WQBMMV2_S4`/`WQBMMV2_S8`/`F4`/`MICROSCALING`/`WEIGHT_ND`）
>   - `weight_quant_batch_matmul_v2_arch35_tiling_data.h`：4 种 TilingData 结构（与特化表中的 `ASCENDC_TPL_TILING_STRUCT_SEL` 一一绑定）
>   - `weight_quant_batch_matmul_v2.cpp`：kernel 主入口，按 `SUB_ALGORITHM` 三段 `if constexpr` 链分派
>   - `cmct_convertor.h`：`InvokeKernel` 把 `TEMPLATE_CUSTOM` 映射为 `(UB_MTE2_INNER_SIZE, UB_MTE2_BUF_NUM)`
> - **Host 侧 Tiling Key 构造**（`op_host/op_tiling/`）：
>   - `weight_quant_batch_matmul_v2_tiling_registry.cpp`：顶层 `TilingFunc`，按 `supportMmadS8S4` 二分选注册表
>   - `weight_quant_batch_matmul_v2_tiling_key.h`：公共（非 arch35）TilingKey 的 `TilingKeyConfigure::GenTilingKey` 十进制拼接
>   - `weight_quant_batch_matmul_v2_tiling.h`：`Mte2Configuration` 枚举、基类 `IsCapable()=true`
>   - `arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp`：RegBase `GetTilingKey`
>   - `arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：N-first `GetTilingKey`
>   - `arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`：ASW `GetTilingKey`
>   - `arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp`：IterBatch `GetTilingKey`
>   - `arch35/backward_compatible/weight_quant_batch_matmul_v2_tiling_custom_backward_compatible.cpp`：兼容路径 `GetTilingKey`

---

## 1. Tiling Key 是什么

### 1.1 一句话定义

**Tiling Key 是一个 64 位整数，编码了「这条算子调用应当由哪个 kernel 特化来执行」的全部编译期信息。** Host 侧 Tiling 阶段算出它并随 TilingData 一起下发；Kernel 侧在编译期由它驱动模板实例化，运行时直接跳转到匹配的特化函数体。

### 1.2 为什么需要 Tiling Key

arch35 上本算子存在 **5 条 Tiling 路径**（RegBase / N-first / ASW / IterBatch / BackwardCompatible），每条路径又因 `(weight dtype, weight format, transA/transB, antiQuantType, hasOffset, hasBias, isBiasFp32)` 的不同组合需要不同的寄存器级实现。如果全部在运行期用 `if/else` 分派，会产生大量分支开销与代码膨胀。Tiling Key 的设计目标是：

| 目标 | 实现手段 |
|---|---|
| **零运行期分派** | Tiling Key 的字段作为 kernel 模板参数（`template <int SOC_VERSION_TYPE, ...>`），编译期即实例化确定路径 |
| **按需编译** | `ASCENDC_TPL_SEL` 特化表 + 编译期类型守卫（`#if defined(A16)` 等），只编译当前算子调用真正需要的特化 |
| **能力解耦** | Host 用 `IsCapable()` 优先级链选路径，Kernel 用 Tiling Key 字段选特化，两者通过同一组字段语义对齐 |
| **dtype 守卫** | weight dtype 经 `ORIG_DTYPE_*` 宏翻译为 `WQBMMV2_S4`/`WQBMMV2_S8`/`F4`/`MICROSCALING` 宏，控制 `#include` 哪些 kernel 头 |

### 1.3 在整体流程中的位置

```
┌─────────────────────────────────────────────────────────────────┐
│  Host 侧（CPU，编译/运行期）                                      │
│                                                                   │
│  TilingFunc                                                       │
│   ├─ 按 supportMmadS8S4 二分 → 选 TilingRegistry / TilingRegistryArch │
│   ├─ 注册表按优先级逐个调 IsCapable() → 第一个 true 的模板胜出      │
│   └─ 胜出模板.DoOpTiling()                                        │
│        ├─ 求解切分（baseM/baseN/baseK/...）→ 填 TilingData         │
│        └─ GetTilingKey() → 打包 15 字段为 uint64 → 下发            │
│                                                                   │
│              TilingKey (uint64, 36 bit) ──┐                       │
│              TilingData (变长结构体) ──────┼── 下发到 GM ──┐       │
└──────────────────────────────────────────┼────────────────┼──────┘
                                            │                │
┌───────────────────────────────────────────▼────────────────▼──────┐
│  Kernel 侧（NPU，编译期实例化 + 运行期执行）                         │
│                                                                     │
│  编译期：ASCENDC_TPL_ARGS_DECL 声明 15 个模板参数                     │
│          ASCENDC_TPL_SEL  列出 25 个 ASCENDC_TPL_ARGS_SEL 特化块     │
│          构建系统按 TilingKey 实例化唯一匹配的                        │
│          weight_quant_batch_matmul_v2<SOC, ..., IS_WEIGHT_NZ>        │
│                                                                     │
│  运行期：kernel 入口 weight_quant_batch_matmul_v2(...)               │
│          ├─ GET_TILING_DATA_WITH_STRUCT 解析 TilingData             │
│          └─ if constexpr (SUB_ALGORITHM == ...) 链 → 调对应执行体    │
└─────────────────────────────────────────────────────────────────────┘
```

> 关键点：**Host 的「模板选择」与 Kernel 的「特化实例化」是同一套字段语义的两个侧面**。Host 用 `ALGORITHM`/`SUB_ALGORITHM` 选模板，Kernel 用同名字段 `if constexpr` 选执行体，二者必须严格一致。

---

## 2. 字段布局总览

arch35 模板的 Tiling Key 由 `ASCENDC_TPL_ARGS_DECL` 宏声明（`weight_quant_batch_matmul_v2_arch35_tiling_key.h:124-167`），共 **15 个字段、合计 36 bit**，再外加一个独立的 **Kernel Type 选择器**（`ASCENDC_TPL_KERNEL_TYPE_SEL`，不占 Tiling Key 数值位，而是决定编译哪种核配比）。

```
位序  字段                    位宽  类型     来源宏
─────────────────────────────────────────────────────────────────────
[0]   SOC_VERSION_TYPE         4    uint    WQBMMV2_SOC_*
[1]   SUB_SOC_VERSION_TYPE     2    uint    WQBMMV2_DEFAULT(0)
[2]   ANTIQUANT_SCENARIO       2    uint    WQBMMV2_DEFAULT(0)
[3]   ALGORITHM                4    uint    WQBMMV2_ALGO_*
[4]   SUB_ALGORITHM            4    uint    WQBMMV2_SUB_ALGO_*
[5]   TEMPLATE_CUSTOM          4    uint    WQBMMV2_TEMPLATE_MTE2_*
[6]   API_CONSTEXPR            2    uint    WQBMMV2_DEFAULT(0)
[7]   TRANS_A                  1    bool    0/1
[8]   TRANS_B                  1    bool    0/1
[9]   ANTIQUANT_TYPE           4    uint    WQBMMV2_ANTIQUANT_TYPE_*
[10]  QUANT_TYPE               4    uint    WQBMMV2_QUANT_TYPE_*
[11]  HAS_ANTIQUANT_OFFSET     1    bool    0/1
[12]  HAS_BIAS                 1    bool    0/1
[13]  IS_BIAS_FP32             1    bool    0/1
[14]  IS_WEIGHT_NZ             1    bool    0/1
─────────────────────────────────────────────────────────────────────
      合计                     36 bit

[外]  KERNEL_TYPE              —    sel     ASCENDC_TPL_MIX_AIC_1_2 / ASCENDC_TPL_AIC_ONLY
```

> 注意：总览文档 [arch35 总览](arch35_overview.md) §4.2 中提到的「16 字段」是把 `KERNEL_TYPE` 选择器一并计入；本专题文档按 kernel 模板形参（`weight_quant_batch_matmul_v2.cpp:139-141` 共 15 个 `<int..., bool...>` 形参）计为 **15 字段 + 1 核类型选择器**。两种说法不矛盾。

### 2.1 与公共 TilingKey 的区别

非 arch35 的通用模板（910B/910_93/310P 等）走 `TilingKeyConfigure::GenTilingKey()`（`weight_quant_batch_matmul_v2_tiling_key.h:138-162`），采用**十进制位拼接**：

```cpp
uint64_t GenTilingKey() const {
    uint64_t k = socVersionType;
    k = k*100 + quantizationScenario;
    k = k*100 + algorithm;          // 算法大类+小类合并 2 位
    k = k*10000 + templateCustom;
    k = k*10000 + apiConstexpr;
    k = k*10 + transposeSituation;  // transA/transB 合并 1 位
    k = k*10 + antiquantType;
    k = k*10 + quantType;
    k = k*10 + optionInputSituation;// offset/bias 合并 1 位
    k = k*10 + weightFormat;
    return k;
}
```

arch35 模板则用 `GET_TPL_TILING_KEY(...)` 宏（由 CANN SDK 的 `ascendc/host_api/tiling/template_argument.h` 提供），按**定宽 bit 字段**打包，字段更细（转置拆为 `TRANS_A`/`TRANS_B` 两位、可选输入拆为 `HAS_ANTIQUANT_OFFSET`/`HAS_BIAS`/`IS_BIAS_FP32` 三位），且新增 `SUB_SOC_VERSION_TYPE`、`ANTIQUANT_SCENARIO`、`SUB_ALGORITHM` 独立字段。两套机制互不干扰：arch35 模板注册到 `TilingRegistryArch`（或 s8s4 分支的 `TilingRegistry`），公共模板注册到 `TilingRegistry`，由顶层 `TilingFunc` 按平台二分互斥进入（见 §5）。

---

## 3. 各字段详解

### 3.1 `SOC_VERSION_TYPE`（平台大类，4 bit）

定义于 `arch35_tiling_key.h:79-84`：

| 宏 | 值 | 含义 | 使用路径 |
|---|---|---|---|
| `WQBMMV2_SOC_RESERVERD` | 0 | 预留 | — |
| `WQBMMV2_SOC_SUPPORT_L0C_TO_OUT` | 1 | 支持 L0C→OUT（占位） | RegBase/AS `GetTilingKey` 初始默认值，随后被覆盖 |
| `WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16` | 2 | 支持 `Intrinsic_data_move_l12bt bf16` | **矢量核反量化路径**（RegBase / N-first / BackwardCompatible） |
| `WQBMMV2_SOC_SUPPORT_MMAD_S8S4` | 3 | 支持 `Intrinsic_mmad` s8s4 | **FixPipe 反量化路径**（ASW / IterBatch） |
| `WQBMMV2_SOC_PLACEHOLDER_4` | 4 | 占位 | — |
| `WQBMMV2_SOC_ASCEND910_55` | 5 | Ascend 910-55 / 310R6 | N-first BasicBlock 路径（`__DAV_310R6__`） |

**Host 设置逻辑**（以 RegBase 为例，`reg_base_tiling.cpp:127-132`）：

```cpp
uint64_t socVersionType = 1UL; // 初始占位
if (compileInfoPtr_->socVersion == SocVersion::ASCEND910_55) {
    socVersionType = WQBMMV2_SOC_ASCEND910_55;        // 5
} else {
    socVersionType = WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16; // 2
}
```

ASW/IterBatch 恒为 `WQBMMV2_SOC_SUPPORT_MMAD_S8S4`（3）；BackwardCompatible 恒为 `WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16`（2）。

> 该字段本质上是 **s8s4 能力探测的结果编码**：顶层 `TilingFunc` 先查 `supportMmadS8S4`，再把流量导给对应注册表（§5），因此 Kernel 侧特化表里 `SOC_VERSION_TYPE=3` 的段用 `ASCENDC_TPL_AIC_ONLY`，`=2/5` 的段用 `ASCENDC_TPL_MIX_AIC_1_2`。

### 3.2 `SUB_SOC_VERSION_TYPE` / `ANTIQUANT_SCENARIO`（各 2 bit）

两者当前均恒为 `WQBMMV2_DEFAULT`(0)，是预留扩展位。`SUB_SOC_VERSION_TYPE` 计划用于区分同一 `SOC_VERSION_TYPE` 下的细分型号；`ANTIQUANT_SCENARIO` 计划用于区分伪量化场景（如训练/推理）。所有 arch35 模板的 `GetTilingKey` 都硬编码 `= WQBMMV2_DEFAULT`。

### 3.3 `ALGORITHM`（算法大类，4 bit）

定义于 `arch35_tiling_key.h:88-90`：

| 宏 | 值 | 反量化方式 | 对应路径 |
|---|---|---|---|
| `WQBMMV2_ALGO_VECTOR_ANTIQUANT` | 0 | 矢量核软件反量化 | RegBase / N-first / BackwardCompatible |
| `WQBMMV2_ALGO_MULTI_SCALE_DEQUANT` | 1 | 多 scale 反量化（预留） | 当前未用 |
| `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT` | 2 | FixPipe 硬件反量化 | ASW / IterBatch |

`ALGORITHM` 是最顶层的一级分派字段：`=0` 走矢量核（AIV 参与，`MIX_AIC_1_2`），`=2` 走 FixPipe（`AIC_ONLY`，AIV 不参与）。

### 3.4 `SUB_ALGORITHM`（算法子类，4 bit）

定义于 `arch35_tiling_key.h:92-100`，是**二级分派字段**，决定具体执行体：

| 宏 | 值 | 执行体 | TilingData 结构 |
|---|---|---|---|
| `WQBMMV2_SUB_ALGO_VDEFAULT` | 0 | 默认（预留） | — |
| `WQBMMV2_SUB_ALGO_SPLIT_K` | 1 | SplitK（非 arch35） | — |
| `WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT` | 2 | CMCT 库托管 + 尾块重切分 | `ASTilingDataParams` |
| `WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK` | 3 | 自研基础块（N-first 主力） | `ASTilingDataParams` |
| `WQBMMV2_SUB_ALGO_ASW` | 4 | 自适应滑窗（FixPipe） | `ASWTilingDataParams` |
| `WQBMMV2_SUB_ALGO_ANTI_REG_SCSC` | 5 | RegBase（PerGroup 9 微核） | `RegBaseTilingDataParams` |
| `WQBMMV2_SUB_ALGO_ITERATE_BATCH` | 6 | IterBatch（多 batch 折叠，NBatchOut 开启） | `ASWTilingDataParams` |
| `WQBMMV2_SUB_ALGO_CUSTOM_BACKWARD_COMPATIBLE` | 7 | 旧算子兼容（A16W8 NZ） | `WeightQuantBatchMatmulV2TilingData` |
| `WQBMMV2_SUB_ALGO_ITERATE_BATCH_NO_BATCH_OUT` | 8 | IterBatch（NBatchOut 关闭） | `ASWTilingDataParams` |

**Kernel 侧主入口**（`weight_quant_batch_matmul_v2.cpp:159-176`）就是按此字段做 `if constexpr` 链：

```cpp
if constexpr (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_ANTI_REG_SCSC) {
    INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(...);   // → RegBase
} else if (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT ||
           SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK) {
    InvokeKernel<TEMPLATE_CUSTOM, ...>(KERNEL_PARAMS); // → CMCT / BasicBlockController
} else if (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_CUSTOM_BACKWARD_COMPATIBLE) {
    INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(...);              // → CustomWeightNz
}
```

ASW/IterBatch 走 `__CUBE_S8S4_S4S4__` 段（`cpp:286-477`），由另一组 `if constexpr` 链按 `SUB_ALGORITHM` + `ANTIQUANT_TYPE` 组合分派到 `WeightQuantBatchMatmulV2ASWKernel` / `WeightQuantBatchMatmulV2IterBatchKernel`。

**特殊：IterBatch 的子算法由 tiling 计算结果决定**（`iterbatch_tiling.cpp:224-229`）：

```cpp
bool enableBatchOut = basicTiling_.baseM >= basicTiling_.singleCoreM &&
                      basicTiling_.baseN >= basicTiling_.singleCoreN &&
                      static_cast<uint64_t>(ops::CeilDiv(nSize, CUBE_BLOCK)) % 2 == 0;
uint64_t subAlgorithm = enableBatchOut ? ITERATE_BATCH : ITERATE_BATCH_NO_BATCH_OUT;
```

即 `SUB_ALGORITHM` 不是纯输入参数，IterBatch 会根据 baseM/baseN 是否达单核规模、N/16 是否偶数，在 `ITERATE_BATCH`(6) 与 `ITERATE_BATCH_NO_BATCH_OUT`(8) 间二选一，进而决定 kernel 侧 `MatmulConfig`（`MM_CFG_MULTI_BATCH` vs `MM_CFG_MULTI_BATCH_NO_BATCH_OUT`，`cpp:67-71`）。

### 3.5 `TEMPLATE_CUSTOM`（Mte2Configuration，4 bit）

定义于 `arch35_tiling_key.h:102-109`，控制 AIV UB 的 `ubMte2InnerSize`（MTE2 单次搬运内轴尺寸）与 `ubMte2BufferNum`（UB 缓冲数）组合：

| 宏 | 值 | (bufNum, innerSize) | 典型场景 |
|---|---|---|---|
| `MTE2_INNER_SIZE_512_BUF_NUM_2` | 0 | (2, 512) | 通用默认；ASW/IterBatch 恒定 |
| `MTE2_INNER_SIZE_512_BUF_NUM_4` | 1 | (4, 512) | W4 NZ per-group、MX ND |
| `MTE2_INNER_SIZE_1024_BUF_NUM_2` | 2 | (2, 1024) | 大 K、MX ND transB |
| `MTE2_INNER_SIZE_256_BUF_NUM_4` | 3 | (4, 256) | 小 K、F8 ND |
| `MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT` | 4 | (2/4, 512) | W8/W4 非性能场景复用（bufNum 按 dtype 分派） |
| `MTE2_INNER_SIZE_256_BUF_NUM_2` | 5 | (2, 256) | 910-55 小 K |
| `MTE2_INNER_SIZE_1024_BUF_NUM_4` | 6 | (4, 1024) | 大 K 深 buffer |

**Host 设置**（N-first `SetInnerSize`，按 `weightL1K = baseK·stepKb` 决策，详见 [arch35 Tiling 详细介绍](arch35_tiling.md) §4.6）；RegBase/BackwardCompatible 恒为 0；ASW/IterBatch 恒为 0。

**Kernel 解码**（`cmct_convertor.h:479-486`，`InvokeKernel` 把 `TEMPLATE_CUSTOM` 还原为 `(UB_MTE2_INNER_SIZE, UB_MTE2_BUF_NUM)`）：

```cpp
static constexpr uint32_t UB_MTE2_INNER_SIZE =
    (TemplateCustom==0||1||4) ? 512 :
    (TemplateCustom==2||6)    ? 1024 : 256;
static constexpr uint32_t UB_MTE2_BUF_NUM =
    (TemplateCustom==0||2||(4&&B8)||5) ? 2 : 4;   // B8 = weight 为 int8/fp8/hifloat
```

> 注意 idx 4（`_DEFAULT`）的 bufNum 依赖 dtype：B8 weight 取 2，B4 weight 取 4——这就是「W8/W4 复用一组设置」的由来。

kernel 侧 `VEC_ANTIQUANT_CONFIGS[]`（`cpp:74-82`）则把这 7 组配置预定义为常量供 910-55 的 `BasicBlockController` 路径按 idx 取用。

### 3.6 `API_CONSTEXPR`（API 常量保留，2 bit）

当前恒为 `WQBMMV2_DEFAULT`(0)，预留给未来 API 常量化扩展。

### 3.7 `TRANS_A` / `TRANS_B`（各 1 bit）

分别为 A（左矩阵 x）与 B（右矩阵 weight）是否转置。Host 直接取 `matmulInfoPtr_->transA/transB`。

**路径约束**（编码在特化表与 `IsCapable` 中）：
- `TRANS_A=1` 仅出现在 ASW 段（`arch35_tiling_key.h:599`：`ASCENDC_TPL_BOOL_SEL(TRANS_A, 0, 1)`）；矢量核反量化路径（RegBase/N-first/BackwardCompatible）**恒 `TRANS_A=0`**（`CheckTempLimit` 禁止 transA）。
- `TRANS_B` 在矢量核路径上因 dtype/format 而异：MX ND 必须 `transB=1`；W4 NZ 必须 `transB=0`；W8/W4 ND per-channel 高性能场景 `transB=1`。

### 3.8 `ANTIQUANT_TYPE` / `QUANT_TYPE`（各 4 bit）

定义于 `arch35_tiling_key.h:111-122`，对应 `QuantType` 枚举（`weight_quant_batch_matmul_v2_constant.h:21-27`）：

| 宏 | 值 | 含义 |
|---|---|---|
| `WQBMMV2_ANTIQUANT_TYPE_NONE` | 0 | 无反量化 |
| `WQBMMV2_ANTIQUANT_TYPE_PER_TENSOR` | 1 | 整张量共 1 个 scale |
| `WQBMMV2_ANTIQUANT_TYPE_PER_CHANNEL` | 2 | 沿 N 每通道 1 个 |
| `WQBMMV2_ANTIQUANT_TYPE_PER_GROUP` | 3 | 沿 (N, K/group) 每 group 1 个 |
| `WQBMMV2_ANTIQUANT_TYPE_MX` | 4 | Microscaling（E8M0 scale，`MX_GROUPSIZE=32`） |

`ANTIQUANT_TYPE` 描述**反量化粒度**，`QUANT_TYPE` 描述**输出量化粒度**。两者枚举同值但语义独立。Host 取 `matmulInfoPtr_->antiQuantType` / `quantType`。

**路径约束**：
- RegBase：`ANTIQUANT_TYPE` 恒 `PER_GROUP`(3)（`IsCapable` 拒绝非 PerGroup）。
- ASW/IterBatch：`ANTIQUANT_TYPE` ∈ {`PER_TENSOR`, `PER_CHANNEL`}（FixPipe 不支持 PerGroup/MX）。
- N-first：全粒度支持，特化表按粒度分块。
- `QUANT_TYPE` 在 RegBase 恒 `NONE`(0)；ASW 段 ∈ {`PER_TENSOR`, `NONE`}；N-first 多为 `PER_TENSOR`。

### 3.9 `HAS_ANTIQUANT_OFFSET` / `HAS_BIAS` / `IS_BIAS_FP32` / `IS_WEIGHT_NZ`（各 1 bit）

| 字段 | Host 来源 | 路径约束 |
|---|---|---|
| `HAS_ANTIQUANT_OFFSET` | `matmulInfoPtr_->hasAntiQuantOffset` | FixPipe 路径恒 0（硬件不支持 offset）；矢量核路径 0/1 |
| `HAS_BIAS` | `matmulInfoPtr_->hasBias` | ASW 取实际值；RegBase/N-first/BackwardCompatible **当前硬编码 0**（结构体含 `hasBias` 字段但 kernel 暂未启用） |
| `IS_BIAS_FP32` | `biasDtype==DT_FLOAT && hasBias` | 仅在 `x==BF16` 时为 1；决定 kernel `DtypeBias = float` 还是 `DTYPE_X` |
| `IS_WEIGHT_NZ` | `bFormat==FORMAT_FRACTAL_NZ` | ASW/IterBatch 恒 0（FixPipe 要求 ND）；矢量核路径 0/1 |

**关键硬编码点**：
- RegBase `GetTilingKey`（`reg_base_tiling.cpp:144`）：`hasBias = false`（硬编码），但 `isBiasFp32` 取实际值——这意味着 RegBase 的 bias 支持通过 `IS_BIAS_FP32` 字段传递类型信息，而 `HAS_BIAS` 本身恒 0。
- BackwardCompatible（`backward_compatible.cpp:84-85`）：`hasBias = false; isBiasFp32 = false`（双硬编码），兼容路径**完全不支持 bias**。
- ASW（`adaptive_sliding_window_tiling.cpp:394-396`）：`hasBias` 取实际值，`isWeightNz = false`（硬编码）。
- 这三个字段的特化表里 `IS_BIAS_FP32` 被用作「bias 类型分支」：`arch35_tiling_key.h:445-586` 的 `#if ORIG_DTYPE_X == DT_BF16` 段内，同一组路径会列出 `IS_BIAS_FP32=0` 与 `IS_BIAS_FP32=1` 两份特化（bias 与 A 同 dtype vs FP32 bias）。

---

## 4. Host 侧派发：注册表与优先级

### 4.1 顶层 `TilingFunc`：s8s4 二分

`weight_quant_batch_matmul_v2_tiling_registry.cpp:77-114` 的 `WeightQuantBatchMatmulV2TilingFunc` 是框架入口，按 `supportMmadS8S4` 把流量二分：

```
TilingFunc(context)
  │
  ├─ socVersion == ASCEND310P
  │     → TilingRegistry.DoTilingImpl({WEIGHT_NZ_PRIORITY})     // 310P 专属
  │
  ├─ supportMmadS8S4 == true   (含 DAV_3510+s8s4)
  │     → Checker4MmadS8S4.Check()
  │     → TilingRegistry.DoTilingImpl({ITERBATCH_PRIORITY, ASW_PRIORITY})  // 只跑这两条
  │
  └─ supportMmadS8S4 == false  → ArchNotSupportMmadS8S4(...)
        ├─ GetCurNpuArch() == DAV_3510   ◄── arch35 基础路径
        │     → TilingRegistryArch.DoTilingImpl()              // 跑 DAV_3510 专属表
        ├─ socVersion ∈ {ASCEND910B, ASCEND910_93}
        │     → TilingRegistry.DoTilingImpl()                  // 全通用模板
        └─ 其它
              → TilingRegistry.DoTilingImpl({ADAPTIVE_SPLIT, ANTI_REG})
```

`s8s4` 探测来自编译期信息 `compileInfoPtr->supportMmadS8S4`（在 `TilingParseForWeightQuantBatchMatmulV2` 中由 `AICoreintrinsicDtypeMap["Intrinsic_mmad"].find("s8s4")` 得出，`tiling_registry.cpp:137-138`）。

### 4.2 两张注册表

arch35 模板分别注册到两张表（宏定义见 `tiling_templates_registry.h`）：

| 注册表 | 宏 | 适用 | arch35 模板 |
|---|---|---|---|
| `TilingRegistryArch` | `REGISTER_TILING_TEMPLATE_WITH_ARCH(..., DAV_3510, prio)` | 仅 DAV_3510 基础路径（无 s8s4） | RegBase、AdaptiveSplit、BackwardCompatible |
| `TilingRegistry` | `REGISTER_TILING_TEMPLATE(...)` | 通用（含 DAV_3510+s8s4） | ASW、IterBatch |

各模板注册点：

| 模板 | 注册语句 | 优先级 |
|---|---|---|
| RegBase | `reg_base_tiling.cpp:366` `WITH_ARCH(DAV_3510, ANTI_REG_PRIORITY=8)` | 8 |
| AdaptiveSplit | `adaptive_split_tiling.cpp:876` `WITH_ARCH(DAV_3510, ADAPTIVE_SPLIT_PRIORITY=7)` | 7 |
| BackwardCompatible | `backward_compatible.cpp:101` `WITH_ARCH(DAV_3510, CUSTOM_DEPRECATED_PRIORITY=11)` | 11 |
| IterBatch | `iterbatch_tiling.cpp:245` `REGISTER_TILING_TEMPLATE(..., ITERBATCH_PRIORITY=9)` | 9 |
| ASW | `adaptive_sliding_window_tiling.cpp:402` `REGISTER_TILING_TEMPLATE(..., ASW_PRIORITY=10)` | 10 |

> 这种拆分是刻意的：RegBase/AS/BackwardCompatible 依赖 `Intrinsic_data_move_l12bt bf16`（L1→BT 的 BF16 搬移），只在基础 DAV_3510 上跑；ASW/IterBatch 依赖 s8s4 mmad + FixPipe 反量化，走 s8s4 路径。顶层 `TilingFunc` 的二分保证了两者互斥。

### 4.3 优先级与 `IsCapable` 选模板

注册表内按**优先级从高到低**依次调用每个模板的 `IsCapable()`，第一个返回 `true` 的胜出。基础 DAV_3510 路径（`TilingRegistryArch`）按优先级 8→7→11 顺序探测；s8s4 路径只跑 {9, 10}。

| 优先级 | 模板 | `IsCapable` 要点（arch35） |
|---|---|---|
| 10 | ASW | **继承基类 `IsCapable()=true`**（`tiling.h:132`），即 s8s4 路径的默认兜底 |
| 9 | IterBatch | `!transA && batchWeight==1` 拒绝；`batchX==1 && batchWeight==1` 拒绝；A/B 不能同时广播；最多一个 batch 轴广播；`iterBatch ≤ 1` 拒绝 |
| 8 | RegBase | 拒绝 `ASCEND910_55`；NZ 要求 `c0Size==16`；**仅 `PER_GROUP`**；weight ∈ {INT4, FP4, INT8}；`cDtype ≠ INT8` |
| 7 | AdaptiveSplit | 拒绝 `antiQuantScaleDtype==UINT64`；INT4+NZ 且 transA/transB 拒绝；NZ weight `c0Size != 16` 拒绝；PER_GROUP 仅支持 INT4+NZ 且 groupSize ∈ {32,64,128,256} |
| 11 | BackwardCompatible | 仅 A16W8 NZ（`c0Size==32`）；禁止 transA；`kSize,nSize ≤ 65535`；PER_CHANNEL/PER_GROUP（groupSize ∈ {64,128}） |

> ASW 没有重写 `IsCapable`，继承基类默认 `return true`——这使它在 s8s4 路径里是**万能兜底**：只要 IterBatch 的 `IsCapable` 不满足（如非 batch 场景、batch 折叠无收益），就回落到 ASW。

### 4.4 各模板 `GetTilingKey` 字段填充对照

下表汇总 5 个 arch35 模板在 `GetTilingKey()` 中各字段的填充来源（以代码为准）：

| 字段 | RegBase | AdaptiveSplit | ASW | IterBatch | BackwardCompatible |
|---|---|---|---|---|---|
| `SOC_VERSION_TYPE` | 910_55→5，否则 2 | 同 RegBase | 恒 3 | 恒 3 | 恒 2 |
| `SUB_SOC_VERSION_TYPE` | 0 | 0 | 0 | 0 | 0 |
| `ANTIQUANT_SCENARIO` | 0 | 0 | 0 | 0 | 0 |
| `ALGORITHM` | 0 (VECTOR) | 0 (VECTOR) | 2 (FIXPIPE) | 2 (FIXPIPE) | 0 (VECTOR) |
| `SUB_ALGORITHM` | 5 (ANTI_REG) | `algorithmSubCategory_`（2 或 3） | `algorithmSubCategory_`（4） | 6 或 8（运行期算） | 7 (CUSTOM_BACKWARD) |
| `TEMPLATE_CUSTOM` | 0 | `mte2Config_`（0/1/2/3） | `mte2Config_`（恒 0） | 恒 0 | 0 |
| `API_CONSTEXPR` | 0 | 0 | 0 | 0 | 0 |
| `TRANS_A` | 实际 | 实际 | 实际 | 实际 | 实际 |
| `TRANS_B` | 实际 | 实际 | 实际 | 实际 | 实际 |
| `ANTIQUANT_TYPE` | 实际（恒 PER_GROUP） | 实际 | 实际 | 实际 | 实际 |
| `QUANT_TYPE` | 恒 NONE(0) | 实际 | 实际 | 实际 | 实际 |
| `HAS_ANTIQUANT_OFFSET` | 实际 | 实际 | 实际 | 实际 | 实际 |
| `HAS_BIAS` | **硬编码 false** | **硬编码 false** | 实际 | 实际 | **硬编码 false** |
| `IS_BIAS_FP32` | `biasDtype==DT_FLOAT` | `biasDtype==DT_FLOAT && hasBias` | 同 AS | 同 AS | **硬编码 false** |
| `IS_WEIGHT_NZ` | `bFormat==NZ` | `bFormat==NZ` | **硬编码 false** | **硬编码 false** | `bFormat==NZ` |

> 注意 `HAS_BIAS` 在 RegBase/AS/BackwardCompatible 中被硬编码为 `false`，但 `IS_BIAS_FP32` 仍取实际 bias dtype——这是为后续 bias 支持预留类型位，当前 kernel 不消费 `HAS_BIAS=1` 的特化。

---

## 5. Kernel 侧派发：编译期特化表

### 5.1 `ASCENDC_TPL_ARGS_DECL`：声明模板参数

`arch35_tiling_key.h:124-167` 用 `ASCENDC_TPL_ARGS_DECL(WeightQuantBatchMatmulV2, ...)` 声明了 15 个模板参数，每个参数带位宽（`ASCENDC_TPL_4_BW`/`2_BW`）、取值列表（`ASCENDC_TPL_UI_LIST`）与默认值。这套声明由 CANN SDK 的 `template_argument.h` 解析，最终展开为 kernel 函数的模板形参：

```cpp
template <int SOC_VERSION_TYPE, int SUB_SOC_VERSION_TYPE, int ANTIQUANT_SCENARIO,
          int ALGORITHM, int SUB_ALGORITHM, int TEMPLATE_CUSTOM, int API_CONSTEXPR,
          bool TRANS_A, bool TRANS_B, int ANTIQUANT_TYPE, int QUANT_TYPE,
          bool HAS_ANTIQUANT_OFFSET, bool HAS_BIAS, bool IS_BIAS_FP32, bool IS_WEIGHT_NZ>
__global__ __aicore__ void weight_quant_batch_matmul_v2(GM_ADDR x, ...);
```

### 5.2 `ASCENDC_TPL_SEL`：编译期特化表

`arch35_tiling_key.h:168-608` 的 `ASCENDC_TPL_SEL(...)` 是一张**编译期特化表**，由 25 个 `ASCENDC_TPL_ARGS_SEL(...)` 块组成。每块声明「在满足某组字段取值时，实例化哪个 TilingData 结构、用哪种核配比」。构建系统读取 TilingKey，在表里找到唯一匹配的块，实例化对应特化。

**表分两大段**（由 `#if !defined(__CCE_AICORE__) || ...` 编译期守卫分隔）：

| 段 | 守卫条件 | 核配比 | SOC_VERSION_TYPE | ALGORITHM |
|---|---|---|---|---|
| **矢量核段**（`:169-587`） | `!__FIXED_POINT_ONLY_CUBE_TO_L0C__` | `MIX_AIC_1_2` | 2 或 5 | 0 (VECTOR) |
| **FixPipe 段**（`:588-608`） | `__CUBE_S8S4_S4S4__` | `AIC_ONLY` | 3 | 2 (FIXPIPE) |

> 矢量核段进一步被 `#if !defined(__CCE_AICORE__) || (defined(MICROSCALING) && !defined(WEIGHT_ND))` 等守卫细分为多个子段，每个子段只在特定 weight dtype/format 组合下编译，避免无效特化膨胀二进制。

### 5.3 25 个特化块速查

下表列出全部 25 个 `ASCENDC_TPL_ARGS_SEL` 块（行号为 `arch35_tiling_key.h`）。注意「取值列表」中的多个值会**展开为多个特化**（如 `TRANS_B, 0, 1` 展开为 2 个特化），故实际特化数 > 25。

| # | 行号 | 守卫条件 | SUB_ALGORITHM | 关键字段取值 | TilingData 结构 |
|---|---|---|---|---|---|
| 1 | 171 | MICROSCALING && !WEIGHT_ND | N_FIRST_TAIL_RESPLIT | MX, NZ, TC∈{1,3} | AS |
| 2 | 189 | MICROSCALING && WEIGHT_ND | N_FIRST_TAIL_RESPLIT | MX, ND, transB=1, TC=2 | AS |
| 3 | 204 | MICROSCALING && WEIGHT_ND | N_FIRST_BASIC_BLOCK | MX, ND, transB=0, TC=3 | AS |
| 4 | 221 | (S8\|S4) && WEIGHT_ND | ANTI_REG_SCSC | PER_GROUP, ND, transB∈{0,1}, offset∈{0,1} | RegBase |
| 5 | 238 | F4 && !WEIGHT_ND | ANTI_REG_SCSC | PER_GROUP, NZ, F4 | RegBase |
| 6 | 255 | S4 && !WEIGHT_ND | ANTI_REG_SCSC | PER_GROUP, NZ, offset∈{0,1} | RegBase |
| 7 | 272 | S4 && !WEIGHT_ND | N_FIRST_TAIL_RESPLIT | PER_CHANNEL, NZ, offset∈{0,1} | AS |
| 8 | 289 | S4 && !WEIGHT_ND | N_FIRST_TAIL_RESPLIT | PER_GROUP, NZ, offset∈{0,1} | AS |
| 9 | 306 | (S8\|S4) && WEIGHT_ND | N_FIRST_BASIC_BLOCK | PER_TENSOR, transB=1, offset∈{0,1} | AS |
| 10 | 323 | F8 && WEIGHT_ND | N_FIRST_BASIC_BLOCK | PER_CHANNEL, transB=0 | AS |
| 11 | 340 | (S8\|S4) && WEIGHT_ND | N_FIRST_BASIC_BLOCK | PER_CHANNEL, transB=0, offset∈{0,1} | AS |
| 12 | 357 | (S8\|S4) && WEIGHT_ND | N_FIRST_BASIC_BLOCK | PER_TENSOR, transB=0, offset∈{0,1} | AS |
| 13 | 374 | F8 && WEIGHT_ND | N_FIRST_TAIL_RESPLIT | PER_CHANNEL, transB=1, TC∈{0,1,2,3} | AS |
| 14 | 394 | (S8\|S4) && WEIGHT_ND | N_FIRST_TAIL_RESPLIT | PER_CHANNEL, transB=1, offset∈{0,1}, TC∈{0,1,2,3} | AS |
| 15 | 414 | S8 && !WEIGHT_ND | CUSTOM_BACKWARD_COMPATIBLE | PER_CHANNEL, NZ, transB∈{0,1}, offset∈{0,1} | Custom |
| 16 | 429 | S8 && !WEIGHT_ND | CUSTOM_BACKWARD_COMPATIBLE | PER_GROUP, NZ, offset∈{0,1} | Custom |
| 17 | 447 | BF16 && (S8\|S4) && WEIGHT_ND | ANTI_REG_SCSC | PER_GROUP, ND, transB∈{0,1}, offset∈{0,1}, **isBiasFp32=1** | RegBase |
| 18 | 464 | BF16 && S4 && !WEIGHT_ND | ANTI_REG_SCSC | PER_GROUP, NZ, offset∈{0,1}, **isBiasFp32=1** | RegBase |
| 19 | 481 | BF16 && S4 && !WEIGHT_ND | N_FIRST_TAIL_RESPLIT | PER_CHANNEL, NZ, offset∈{0,1}, **isBiasFp32=1** | AS |
| 20 | 498 | BF16 && S4 && !WEIGHT_ND | N_FIRST_TAIL_RESPLIT | PER_GROUP, NZ, offset∈{0,1}, **isBiasFp32=1** | AS |
| 21 | 515 | BF16 && (S8\|S4) && WEIGHT_ND | N_FIRST_BASIC_BLOCK | PER_TENSOR, transB=1, offset∈{0,1}, **isBiasFp32=1** | AS |
| 22 | 532 | BF16 && (S8\|S4) && WEIGHT_ND | N_FIRST_BASIC_BLOCK | PER_CHANNEL, transB=0, offset∈{0,1}, **isBiasFp32=1** | AS |
| 23 | 550 | BF16 && (S8\|S4) && WEIGHT_ND | N_FIRST_BASIC_BLOCK | PER_TENSOR, transB=0, offset∈{0,1}, **isBiasFp32=1** | AS |
| 24 | 567 | BF16 && (S8\|S4) && WEIGHT_ND | N_FIRST_TAIL_RESPLIT | PER_CHANNEL, transB=1, offset∈{0,1}, TC∈{0,1,2,3}, **isBiasFp32=1** | AS |
| 25 | 590 | `__CUBE_S8S4_S4S4__` && !NZ | ASW / ITERATE_BATCH / ITERATE_BATCH_NO_BATCH_OUT | PER_{TENSOR,CHANNEL}, QUANT∈{PER_TENSOR,NONE}, transA∈{0,1}, transB∈{0,1}, hasBias∈{0,1} | ASW |

> 第 25 块（FixPipe 段）单个 `ASCENDC_TPL_ARGS_SEL` 用 `ASCENDC_TPL_UINT_SEL(SUB_ALGORITHM, ..., ASW, ITERATE_BATCH, ITERATE_BATCH_NO_BATCH_OUT)` 同时声明 3 个子算法取值，加上 `ANTIQUANT_TYPE`/`QUANT_TYPE`/`TRANS_A`/`TRANS_B`/`HAS_BIAS` 的多值展开，是产生特化数最多的一块。

### 5.4 TilingData 结构绑定

每个特化块末尾的 `ASCENDC_TPL_TILING_STRUCT_SEL(...)` 绑定一种 TilingData 结构（`arch35_tiling_data.h`）：

| TilingData 结构 | 绑定的 SUB_ALGORITHM | 大小 |
|---|---|---|
| `WeightQuantBatchMatmulV2RegBaseTilingDataParams` | ANTI_REG_SCSC | 小（核网格 + pingpong + BUB + TCubeTiling） |
| `WeightQuantBatchMatmulV2ASTilingDataParams` | N_FIRST_* | 中（三段尾块 + A 预加载 + TCubeTiling） |
| `WeightQuantBatchMatmulV2ASWTilingDataParams` | ASW / ITERATE_BATCH[_NO_BATCH_OUT] | 中（mTailTile/nTailTile + BatchParams + TCubeTiling） |
| `WeightQuantBatchMatmulV2TilingData` | CUSTOM_BACKWARD_COMPATIBLE | 最大（约 60 字段，兼容旧算子） |

Kernel 侧用 `GET_TILING_DATA_WITH_STRUCT(结构类型, 变量名, tiling)` 宏（`cpp:88/99/109/120`）按绑定类型解析 GM 中的 TilingData。

---

## 6. Kernel 侧派发：三段 `if constexpr` 链

Kernel 主入口（`weight_quant_batch_matmul_v2.cpp:139-479`）按编译期平台宏分**三段**，每段内部用 `if constexpr (SUB_ALGORITHM == ...)` 链分派到具体执行体。三段互斥（由 `#if !defined(__DAV_310R6__) && !__FIXED_POINT_ONLY_CUBE_TO_L0C__` / `#elif defined(__DAV_310R6__)` / `#else` 分隔）。

### 6.1 段 A：DAV_3510 基础路径（`cpp:153-176`）

编译条件：`!__DAV_310R6__ && !__FIXED_POINT_ONLY_CUBE_TO_L0C__`，核配比 `KERNEL_TYPE_MIX_AIC_1_2`。

```cpp
if constexpr (SUB_ALGORITHM == ANTI_REG_SCSC) {
    INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(...);   // → WeightQuantBatchMatmulV2RegBaseKernel
} else if (SUB_ALGORITHM == N_FIRST_TAIL_RESPLIT ||
           SUB_ALGORITHM == N_FIRST_BASIC_BLOCK) {
    InvokeKernel<TEMPLATE_CUSTOM, ...>(KERNEL_PARAMS); // → cmct_convertor ScmcKernel
} else if (SUB_ALGORITHM == CUSTOM_BACKWARD_COMPATIBLE) {
    INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(...);              // → WeightQuantBatchMatmulV2CustomWeightNzKernel
}
```

每条分支外层还有 `#if defined(A16) && (...)` 守卫，确保只在该 dtype 组合下编译。三个 `INVOKE_*` 宏（`cpp:86-114`）的差异在 `GET_TILING_DATA_WITH_STRUCT` 解析的结构类型与执行体模板类。

### 6.2 段 B：DAV_310R6（910-55）路径（`cpp:177-285`）

编译条件：`defined(__DAV_310R6__)`，核配比 `KERNEL_TYPE_MIX_AIC_1_1`（1:1）。该段**只走 N_FIRST_BASIC_BLOCK**，用 `WeightQuantBatchMatmulV2BasicBlockController`（自研基础块控制器，不经过 CMCT 库）。

由于 910-55 上 `TEMPLATE_CUSTOM` 只支持 `{2, 512}` 与 `{2, 256}` 两种（`VEC_ANTIQUANT_CONFIG_0` 与 `VEC_ANTIQUANT_CONFIG_5`），该段用一长串 `if constexpr (SOC_VERSION_TYPE==ASCEND910_55 && ... TEMPLATE_CUSTOM==... && TRANS_B==... && ...)` 精确匹配每一种 (transB, hasOffset, isBiasFp32, mte2Config) 组合，调用 `INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL` 并传入对应的 `WqmmConfig` 与 `VEC_ANTIQUANT_CONFIG_*`。

该段分两个子块：
- `cpp:182-232`：`DTYPE_BIAS = DTYPE_X`（bias 与 A 同 dtype，FP16 场景）
- `cpp:233-285`：`ORIG_DTYPE_X == DT_BF16` 时 `DTYPE_BIAS = float`（BF16 + FP32 bias 场景）

> 910-55 段之所以不用 `InvokeKernel`（CMCT），是因为 910-55 的 `SUB_BLOCK_NUM=1`（1:1 核配比，`cmct_convertor.h:389-393`），CMCT 库的 `KernelMatmulAPrefetchBAntiquant` 假设 1:2，故改用自研 `BasicBlockController`。

### 6.3 段 C：s8s4 FixPipe 路径（`cpp:286-477`）

编译条件：`__CUBE_S8S4_S4S4__`（即 FixPipe 段）。`DTYPE_BIAS` 默认 `DTYPE_X`，BF16 时 `cmct_convertor.h` 之外由 `#ifndef DTYPE_BIAS` 兜底。

该段用一长串 `if constexpr (SOC_VERSION_TYPE==SUPPORT_MMAD_S8S4 && SUB_ALGORITHM==ASW && ... && ANTIQUANT_TYPE==... && ... HAS_BIAS==...)` 链，枚举 ASW 的全部 (transA, transB, antiQuantType, hasBias) 组合，调用 `INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL`；最后 4 条分支按 `SUB_ALGORITHM==ITERATE_BATCH[_NO_BATCH_OUT]` × `ANTIQUANT_TYPE==PER_TENSOR/PER_CHANNEL` 调用 `INVOKE_WEIGHT_QUANT_BMM_ITERBATCH_IMPL`，并传入 `MM_CFG_MULTI_BATCH` 或 `MM_CFG_MULTI_BATCH_NO_BATCH_OUT`。

> 段 C 的 `if constexpr` 链本质是 §5.3 第 25 块特化的运行期「实例化选择器」——每个 `if constexpr` 分支对应一个被实例化的特化，编译器只保留匹配的那一个。

---

## 7. 编译期类型守卫

Tiling Key 的字段值是运行期下发的，但**哪些特化会被编译**由编译期宏守卫决定。`arch35_tiling_key.h:27-77` 根据构建系统传入的 `ORIG_DTYPE_*` / `FORMAT_*` 宏定义一组派生宏，用于：
1. 控制 `#include` 哪些 kernel 头（`weight_quant_batch_matmul_v2.cpp:30-61`）；
2. 在特化表中作为 `#if !defined(__CCE_AICORE__) || (defined(...))` 守卫，只编译匹配的 `ASCENDC_TPL_ARGS_SEL` 块。

### 7.1 dtype 派生宏

| 宏 | 定义条件 | 用途 |
|---|---|---|
| `A16` | `ORIG_DTYPE_X == DT_BF16 \|\| DT_FLOAT16` | x 为 16 位浮点；矢量核段的总开关 |
| `WQBMMV2_S4` | `ORIG_DTYPE_WEIGHT == DT_INT4 \|\| DT_INT32` | weight 为 4-bit；`DTYPE_WEIGHT` 重定义为 `int4b_t` |
| `WQBMMV2_S8` | `ORIG_DTYPE_WEIGHT == DT_INT8` | weight 为 8-bit 整数 |
| `F4` | 非 MICROSCALING 且 weight 为 `DT_FLOAT4_E2M1`/`DT_FLOAT` | FP4 weight；`DTYPE_WEIGHT` 重定义为 `fp4x2_e2m1_t` |
| `MICROSCALING` | `ORIG_DTYPE_ANTIQUANT_SCALE == DT_FLOAT8_E8M0` | MX 场景（E8M0 scale） |
| `X_BF16` | `ORIG_DTYPE_X == DT_BF16` | x 为 BF16（决定 bias 类型分支） |
| `WEIGHT_B8_BRANCH` | weight 为 INT8/FP8_E4M3FN/HIFLOAT8 | 8-bit weight 分支 |
| `WEIGHT_F8_INPUT` | weight 为 FP8_E4M3FN/HIFLOAT8 | FP8 输入（影响 cast 路径） |

### 7.2 格式派生宏

| 宏 | 定义条件 | 用途 |
|---|---|---|
| `WEIGHT_ND` | `FORMAT_WEIGHT != FORMAT_FRACTAL_NZ && != FORMAT_FRACTAL_NZ_C0_2(52)` | weight 为 ND 格式 |
| （未定义 `WEIGHT_ND`） | 即 NZ 格式 | 走 NZ 反量化微核 |

### 7.3 守卫如何裁剪特化

特化表里每个 `ASCENDC_TPL_ARGS_SEL` 块外层都有形如 `#if !defined(__CCE_AICORE__) || (defined(MICROSCALING) && !defined(WEIGHT_ND))` 的守卫。`__CCE_AICORE__` 在 Host 侧（编译 Tiling 代码）未定义，故整个表对 Host 可见（用于生成 TilingKey 校验）；在 Kernel 侧（编译 device 代码）已定义，此时只有匹配当前 dtype/format 的块才会被编译。

例如第 1 块（MX NZ）只在 `MICROSCALING && !WEIGHT_ND`（即 MX + NZ weight）时编译；第 4 块（RegBase ND）只在 `(S8||S4) && WEIGHT_ND` 时编译。这保证了每个 kernel 二进制只含**当前算子调用所需的那几个特化**，避免代码膨胀。

---

## 8. 路径约束速查表

下表把 `IsCapable` + 特化表 + `CheckTempLimit` 中的硬约束汇总，便于快速判断一组参数会派发到哪条路径：

| 约束维度 | RegBase | N-first (AS) | ASW | IterBatch | BackwardCompatible |
|---|---|---|---|---|---|
| `SOC_VERSION_TYPE` | 2 (L1→BT BF16) | 2 或 5 (910_55) | 3 (s8s4) | 3 (s8s4) | 2 |
| `ALGORITHM` | VECTOR (0) | VECTOR (0) | FIXPIPE (2) | FIXPIPE (2) | VECTOR (0) |
| 核配比 | MIX_AIC_1_2 | MIX_AIC_1_2（910_55 为 1_1） | AIC_ONLY | AIC_ONLY | MIX_AIC_1_2 |
| AIV 参与 | 是 | 是 | 否 | 否 | 是 |
| `ANTIQUANT_TYPE` | 仅 PER_GROUP | 全粒度 | PER_TENSOR/PER_CHANNEL | PER_TENSOR/PER_CHANNEL | PER_CHANNEL/PER_GROUP |
| `HAS_ANTIQUANT_OFFSET` | 0/1 | 0/1 | 恒 0 | 恒 0 | 0/1 |
| `HAS_BIAS` | 硬编码 0 | 硬编码 0 | 0/1 | 0/1 | 硬编码 0 |
| `IS_WEIGHT_NZ` | 0/1 | 0/1 | 恒 0 | 恒 0 | 恒 1 |
| weight dtype | INT4/FP4/INT8 | INT4/INT8/FP8/FP4(MX) | INT8/INT4 | INT8/INT4 | INT8 |
| NZ `c0Size` | ==16 | ==16 | — | — | ==32 |
| `TRANS_A` | 恒 0 | 恒 0 | 0/1 | 0/1 | 恒 0 |
| `TRANS_B` | 0/1 | 0/1 | 0/1 | 0/1 | 0/1（PER_GROUP 恒 0） |
| PER_GROUP groupSize | 任意（微核按 32/64/128/256/odd/gt128 特化） | NZ INT4: ∈{32,64,128,256} | — | — | ∈{64,128} |
| `antiQuantScaleDtype=UINT64` | 拒绝 | 拒绝 | — | — | — |
| `cDtype==INT8` | 拒绝 | 0/1（高性能场景拒绝） | 支持 | 支持 | 拒绝 |
| 优先级 | 8 | 7 | 10 | 9 | 11 |
| 注册表 | TilingRegistryArch | TilingRegistryArch | TilingRegistry | TilingRegistry | TilingRegistryArch |
| `IsCapable` 来源 | 自实现 | 自实现 | 基类默认 `true` | 自实现 | 自实现 |

> 「恒 0」「恒 1」指该字段在该路径的 `GetTilingKey` 中被硬编码，与实际输入无关；「0/1」指取实际输入值并在特化表中展开为两个特化。

---

## 9. 端到端派发流程图

下图展示一次算子调用从框架入口到 kernel 特化执行的完整派发链路：

```
┌─────────────────────────────────────────────────────────────────────┐
│ 1. 框架调 WeightQuantBatchMatmulV2TilingFunc(context)                │
│                                                                      │
│ 2. 查 compileInfo.supportMmadS8S4                                    │
│    ├─ true  → s8s4 路径：TilingRegistry 跑 {ITERBATCH(9), ASW(10)}   │
│    └─ false → ArchNotSupportMmadS8S4                                 │
│         └─ DAV_3510 → TilingRegistryArch 跑 {ANTI_REG(8), AS(7),     │
│                        BACKWARD(11)}                                 │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 3. 注册表按优先级逐个调 IsCapable()，第一个 true 胜出                  │
│    （ASW 继承基类 IsCapable()=true，是 s8s4 路径兜底）                │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 4. 胜出模板.DoOpTiling()                                              │
│    ├─ 求解切分 → 填 TilingData（RegBase/AS/ASW/Custom 之一）          │
│    └─ GetTilingKey() → GET_TPL_TILING_KEY(15 字段) → uint64 tilingKey │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 5. tilingKey + TilingData 下发到 GM                                   │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 6. 构建系统据 tilingKey 在 ASCENDC_TPL_SEL 表中实例化唯一特化：        │
│    weight_quant_batch_matmul_v2<SOC, SUB, SCENARIO, ALGO, SUB_ALGO,  │
│      TC, API, TRANS_A, TRANS_B, ANTIQUANT_TYPE, QUANT_TYPE,          │
│      HAS_OFFSET, HAS_BIAS, IS_BIAS_FP32, IS_WEIGHT_NZ>               │
│    （编译期类型守卫裁剪掉无关特化）                                    │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 7. kernel 入口执行：                                                   │
│    GET_TILING_DATA_WITH_STRUCT 解析 TilingData                        │
│    if constexpr (SUB_ALGORITHM == ...) 链 → 调对应执行体              │
│      ├─ ANTI_REG_SCSC        → RegBaseKernel                          │
│      ├─ N_FIRST_*            → InvokeKernel (CMCT) / BasicBlockCtrl   │
│      ├─ CUSTOM_BACKWARD      → CustomWeightNzKernel                   │
│      ├─ ASW                   → ASWKernel                             │
│      └─ ITERATE_BATCH[_NO_OUT]→ IterBatchKernel                       │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 10. 常见派发场景示例

### 10.1 场景 A：DAV_3510 + INT4 NZ + PER_GROUP + groupSize=128

- `supportMmadS8S4=false` → `TilingRegistryArch`
- IsCapable 链：RegBase(8) 满足（INT4 + PER_GROUP + c0Size=16）→ **胜出**
- `GetTilingKey`：`SOC=2, ALGO=0, SUB_ALGO=5(ANTI_REG), TC=0, ANTIQUANT_TYPE=3(PER_GROUP), IS_WEIGHT_NZ=1, offset∈{0,1}`
- 特化表匹配：第 6 块（`:255`，`S4 && !WEIGHT_ND`，ANTI_REG_SCSC，NZ，offset∈{0,1}）→ `RegBaseTilingDataParams`
- Kernel：段 A `if constexpr (SUB_ALGORITHM == ANTI_REG_SCSC)` → `RegBaseKernel`，按 groupSize=128 选 `AntiquantW4Pergroup128NK` 微核

### 10.2 场景 B：DAV_3510 + INT8 ND + PER_CHANNEL + transB + 高性能

- `supportMmadS8S4=false` → `TilingRegistryArch`
- IsCapable 链：RegBase(8) 拒绝（非 PER_GROUP）→ AS(7) 满足
- `CheckHighPerfScene`：`transB && PER_CHANNEL && !transA && cDtype!=INT8` → true → `SUB_ALGO=N_FIRST_TAIL_RESPLIT(2)`
- `SetInnerSize`：weightL1K 大 → `TC=0/1/2/3` 之一（`MTE2_INNER_SIZE_*`）
- 特化表匹配：第 14 块（`:394`，`(S8|S4) && WEIGHT_ND`，N_FIRST_TAIL_RESPLIT，PER_CHANNEL，transB=1，offset∈{0,1}，TC∈{0,1,2,3}）→ `ASTilingDataParams`
- Kernel：段 A `InvokeKernel<TC, ...>` → `ScmcKernel`（CMCT 库托管 + 尾块重切分）

### 10.3 场景 C：DAV_3510+s8s4 + INT8 ND + PER_TENSOR + batch>1

- `supportMmadS8S4=true` → `TilingRegistry` 跑 {ITERBATCH(9), ASW(10)}
- IsCapable 链：IterBatch(9) 满足（batch>1，可折叠）→ **胜出**
- `enableBatchOut` 由 baseM/baseN/N%16 决定 → `SUB_ALGO=ITERATE_BATCH(6)` 或 `ITERATE_BATCH_NO_BATCH_OUT(8)`
- `GetTilingKey`：`SOC=3, ALGO=2(FIXPIPE), SUB_ALGO=6/8, TC=0, ANTIQUANT_TYPE=1(PER_TENSOR)`
- 特化表匹配：第 25 块（`:590`，s8s4 段，`AIC_ONLY`）→ `ASWTilingDataParams`
- Kernel：段 C `if constexpr (SUB_ALGORITHM == ITERATE_BATCH && ANTIQUANT_TYPE == PER_TENSOR)` → `IterBatchKernel` + `MM_CFG_MULTI_BATCH[_NO_BATCH_OUT]`

### 10.4 场景 D：DAV_310R6 (910-55) + BF16 + INT8 ND + PER_CHANNEL + transB + FP32 bias

- `supportMmadS8S4=false` → `TilingRegistryArch`
- IsCapable 链：RegBase(8) 拒绝（910_55）→ AS(7) 满足；`DoOpTiling` 检测 `socVersion==ASCEND910_55` → `ComputeBasicTiling()`（不走 TailResplit）→ `SUB_ALGO=N_FIRST_BASIC_BLOCK(3)`
- `GetTilingKey`：`SOC=5(910_55), ALGO=0, SUB_ALGO=3, TC=0(512,2), ANTIQUANT_TYPE=2(PER_CHANNEL), IS_BIAS_FP32=1, IS_WEIGHT_NZ=0`
- 特化表匹配：段 B 的 BF32 子块（`:248-259`，`TEMPLATE_CUSTOM=0, transB=1, hasOffset∈{0,1}, isBiasFp32=1`）→ `ASTilingDataParams`
- Kernel：段 B `if constexpr (SOC==910_55 && SUB_ALGO==BASIC_BLOCK && TC==512_2 && transB==true && ... isBiasFp32==true)` → `BasicBlockController` + `VEC_ANTIQUANT_CONFIG_0={2,512}`

---

## 11. 关键源码索引

### 11.1 Tiling Key 定义与特化表

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h` | `:27-77` | dtype/format 派生宏守卫 |
| 同上 | `:79-122` | 字段取值宏定义（SOC/ALGO/SUB_ALGO/TEMPLATE_CUSTOM/ANTIQUANT_TYPE/QUANT_TYPE） |
| 同上 | `:124-167` | `ASCENDC_TPL_ARGS_DECL` 15 字段声明 |
| 同上 | `:168-587` | 矢量核段 24 个 `ASCENDC_TPL_ARGS_SEL` 块 |
| 同上 | `:588-608` | FixPipe 段 1 个 `ASCENDC_TPL_ARGS_SEL` 块（ASW/IterBatch） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | `:23-161` | 4 种 TilingData 结构 |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_key.h` | `:86-163` | 公共（非 arch35）`TilingKeyConfigure::GenTilingKey` |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling.h` | `:59-67` | `Mte2Configuration` 枚举 |

### 11.2 Host 侧派发与 TilingKey 构造

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_registry.cpp` | `:77-114` | 顶层 `TilingFunc`，s8s4 二分 |
| 同上 | `:116-142` | `TilingParseFor...` 采集 `supportMmadS8S4` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | `:50-73` | RegBase `IsCapable` |
| 同上 | `:125-151` | RegBase `GetTilingKey` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | `:76-113` | AS `IsCapable` |
| 同上 | `:515-531` | AS `CheckHighPerfScene`（决定 SUB_ALGO） |
| 同上 | `:831-865` | AS `GetTilingKey` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp` | `:380-401` | ASW `GetTilingKey`（IsCapable 继承基类） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp` | `:167-213` | IterBatch `IsCapable` |
| 同上 | `:215-244` | IterBatch `GetTilingKey`（SUB_ALGO 运行期算） |
| `op_host/op_tiling/arch35/backward_compatible/..._backward_compatible.cpp` | `:27-68` | BackwardCompatible `IsCapable` |
| 同上 | `:70-99` | BackwardCompatible `GetTilingKey` |

### 11.3 Kernel 侧派发

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` | `:30-61` | `#include` 守卫（按 dtype/format 派生宏） |
| 同上 | `:74-82` | `VEC_ANTIQUANT_CONFIGS[]` 7 组 (bufNum, innerSize) |
| 同上 | `:86-137` | 5 个 `INVOKE_*` 宏定义 |
| 同上 | `:139-176` | 段 A：DAV_3510 基础路径 `if constexpr` 链 |
| 同上 | `:177-285` | 段 B：DAV_310R6 (910-55) 路径 |
| 同上 | `:286-477` | 段 C：s8s4 FixPipe 路径 |
| `op_kernel/arch35/cmct_convertor.h` | `:467-491` | `InvokeKernel` 把 `TEMPLATE_CUSTOM` 映射为 `(UB_MTE2_INNER_SIZE, UB_MTE2_BUF_NUM)` |

---

## 12. 相关文档

- [arch35 总览](arch35_overview.md)——算子公式、反量化原理、硬件层级、五条 Tiling 路径总览
- [arch35 Tiling 详细介绍](arch35_tiling.md)——五条 Tiling 路径的切分求解、TilingData/TilingKey 字段速览、Host 求解流程
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)——两条反量化算法、各 dtype cast 路径、9 个 PerGroup 微核、FixPipe 配置
- [arch35 N-first 策略详细介绍](arch35_n_first_strategy.md)——N-first 路径族的策略分层与数据流
- [arch35 矢量核（AIV）详细介绍](arch35_vector_core.md)、[arch35 立方体核（AIC）详细介绍](arch35_cube_core.md)
- [arch35 寄存器详细介绍](arch35_registers.md)——寄存器类型、LoadDist/StoreDist、CastTrait
- [arch35 双缓冲（Double Buffer）详细介绍](arch35_double_buffer.md)——四层双缓冲、ping-pong 同步
