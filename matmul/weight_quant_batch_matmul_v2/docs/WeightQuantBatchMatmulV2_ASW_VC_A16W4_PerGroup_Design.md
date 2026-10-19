# WeightQuantBatchMatmulV2 ASW-VC 模板设计文档（A16W4 PerGroup，weight NZ 格式）

| | |
|---|---|
| **算子** | WeightQuantBatchMatmulV2 |
| **模板** | ASW-VC（Adaptive Sliding Window – Vector Cube） |
| **场景** | A16W4 per-group：x 为 FP16（ND），weight 为 INT4（**FRACTAL_NZ**），antiquant_scale 为 FP32（pergroup，ND） |
| **目标平台** | arch35（`__CUBE_S8S4_S4S4__` SoC / DAV_3510，如 Ascend950，`__NPU_ARCH__ == 5102`） |
| **参考实现** | `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`（下称 ASW tiling）<br>`op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`（下称 ASW kernel）<br>`op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` 的 `AntiQuantComputeKNGroupWeightNz`（int4 NZ pergroup 反量化 VF 先例）<br>`op_kernel/arch35/n_first/basic_block_vf_nz.h` 的 `AntiQuantS8S4NzKnGroupVf`（NZ pergroup VF 布局参数先例） |

---

## 1. 背景与目标

### 1.1 现状

ASW 模板是 mmad s8s4 SoC 上的高性能模板，当前仅支持 **A16W8 + per-tensor / per-channel**：

- x 为 FP16（ND），weight 为 INT8（**ND**），antiquant_scale 为 UINT64/INT64 编码；
- 数据流：`GM --Nd2Nz--> L1 --LoadData2D--> L0 --Mmad(A16W8混合精度)--> L0C --Fixpipe(随路反量化)--> GM`；
- 反量化在 **fixpipe 阶段随路完成**（`QuantMode_t::VDEQF16`，scale 经 L1 供 fixpipe 使用）。

入口校验（`weight_quant_batch_matmul_v2_checker_for_mmads8s4.cpp`）明确限制：weight 必须为 INT8、格式必须为 ND、groupSize 必须为 0、scale 必须为 UINT64/INT64。

### 1.2 问题

**per-group 的 scale 沿 K 轴变化，fixpipe 无法支持。** fixpipe 随路反量化的 scale 只能沿 N 轴（per-channel）取值：K 方向全部累加在 L0C 完成后，不同 group 的贡献已无法区分，无法对各 group 分别乘 scale。

因此 A16W4 pergroup（weight INT4 NZ、scale FP32）必须把反量化**前移到 matmul 之前**完成：

```
w_fp16[k][n] = cast_f16(int4_value[k][n]) * cast_f16(scale[k/groupSize][n])
```

### 1.3 目标

新增一个 **VC（Vector-Cube 协作）模板**：

1. **vector 核（AIV）先做 pergroup 反量化**：从 GM 读取 INT4 NZ 权重与 FP32 scale，反量化为 FP16 权重，按 L1 NZ 布局写入 L1（TSCM）B 区；
2. **cube 核（AIC）再做 matmul**：以反量化后的 FP16 权重做 F16×F16 Mmad，流程与 ASW kernel 一致；
3. scale 输入为 **FP32**；
4. **其余部分（tiling 框架、block 滑窗调度、尾块重切分、多 batch、A 侧流水、L0C 乒乓、bias、fixpipe 输出）与 ASW 模板保持一致**。

### 1.4 场景约束（来自 API 层既有校验）

以下约束在 `op_host/op_api/aclnn_weight_quant_batch_matmul_v2.cpp` 中已对 int4 + FRACTAL_NZ + pergroup 场景强制，本模板直接沿用：

| 约束 | 依据（aclnn 校验函数） |
|---|---|
| **transposeX = false、transposeWeight = false**（int4 NZ pergroup 场景不支持转置，全平台） | `CheckValForWeightInt4Nz` |
| DAV3510 上 FRACTAL_NZ 不允许 transposeWeight | `CheckXWeightDimValue` |
| int4 + FRACTAL_NZ 时 **y 不能为 INT8**（y 为 FP16） | `CheckValForWeightInt4Nz` 后置校验 |
| weight 不转置时 n 须为偶数；DAV3510 上 k 不要求被 groupSize 整除、n 不要求特殊对齐、groupSize 不限 64/128 | `CheckXWeightDimValue` / `CheckShapeForPerGrp` |
| scale shape = `[ceil(k/groupSize), n]` | `CheckAntiquantParamShape` |

因此本模板实例化矩阵固定 **TRANS_A=0、TRANS_B=0**（比 ASW 的 4 种转置组合更收敛）。

### 1.5 非目标

- 不支持 antiquant_offset（pergroup 为对称量化，沿用现有约束：offset 必须为空）；
- 不支持输出量化（y 仅 FP16；quantScale/quantOffset 必须为空），输出量化可作为后续扩展；
- 不支持 weight ND 格式（如需 ND 输入，由上层 TransData 转 NZ，或后续扩展 ND 分支）；
- 不支持转置场景（见 1.4，API 层已限制）。

---

## 2. 总体方案

### 2.1 方案选型

| 候选方案 | 说明 | 结论 |
|---|---|---|
| fixpipe 随路反量化 | scale 沿 K 变化，L0C 累加后无法分离各 group 贡献 | 不可行 |
| MSD 多尺度反量化 | K 按 group 切分、分段 fixpipe 累加，GM/UB 上做部分和累加 | 910b 已有，访存与同步开销大，不采用 |
| **VC 反量化（本方案）** | AIV 先将 int4 NZ 权重反量化为 fp16 写入 L1（TSCM），AIC 消费 L1 做 F16×F16 Mmad | 采用；AIV 侧直接参考 `AntiQuantComputeKNGroupWeightNz`（int4 NZ pergroup 反量化的同构先例） |

VC 协作模式在仓内已有成熟先例：`op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` 中 AIV 反量化写 `TPosition::TSCM`、AIC 经 `MatmulL1GmType<TSCM, NZ, ...>` 消费。本方案将该协作模式嫁接到 ASW 的手写指令流水上。

**NZ 输入的额外收益**：weight 已是 NZ 分块布局，AIV 读入按块搬运（每 16×16 int4 块 = 128B，天然 32B 对齐、无行尾碎片），且免去 ASW 原有 `CopyInB1` 的 Nd2Nz 布局变换；VF 循环按规整的 (n1, group, 128元素) 三层展开（reg_base 已验证该模式）。

### 2.2 数据布局约定

**weight GM（FRACTAL_NZ，逻辑 (K, N)，bTrans=false）**：

```
存储布局 (n1, k1, k0, n0)：shape = [⌈N/16⌉, ⌈K/16⌉, 16, 16]
元素 (k, n) 位于 [(n/16), (k/16), (k%16), (n%16)]
关键性质：n1 为最外层维 → 固定 n1 后，整条 K 方向数据在 GM 上连续
每个 (n1, k1) 块 = 16×16 int4 = 128B
```

**antiquant_scale GM（ND）**：`[ceil(k/groupSize), n]` 行主序 FP32。

**L1 B 区目标布局（= ASW `CopyInB2`（LoadData2D）期望的布局，bTrans=false）**：

```
(n1, k, n0)：[CeilAlign(baseN, 16) 个 n1 块] × [kL1 个 k 行 × 16 个 n0]
元素偏移 = n1 * (kL1 * 16) + k * 16 + n0
```

**AIV 内 scale UB 布局**：`[group, n(16 对齐)]` 行主序（group 外层、n 内层连续），
与 GM `[kGroups, n]` 同构（行内 16 对齐 padding），供 VF 的 `DIST_BLK` 广播加载
（一次读 16 个 n 的 scale 广播到 256B 向量，恰好覆盖 8 个 k 行 × 16 个 n 列）。

### 2.3 架构与数据流

kernel 类型为 `KERNEL_TYPE_MIX_AIC_1_1`（1 个 AIC + 1 个 AIV，blockDim 语义与 ASW 完全相同，仍是 `usedCoreNum` 个 block）。实现按 `GetTaskRation()` 自适应，兼容 1:2 配比。

```
        GM(x, FP16/ND)      GM(weight, INT4/NZ, (n1,k1,k0,n0))   GM(scale, FP32, [ceil(k/gs), n])
             │                        │                                 │
  ┌──────────┘              ┌─────────┴────────────┬────────────────┴──────────┐
  │  AIC (cube)             │      AIV (vector)                               │
  │                         │      （1:1 单核整条带；1:2 时两核按 n1 块二分） │
  │  MTE2: Nd2Nz GM→L1 A区  │  MTE2: 按 n1 块搬运 int4 条带 → UB (低bit区)    │
  │                         │  MTE2: scale 行段 [gLo,gHi)×[nLo,nHi) → UB      │
  │                         │  V:    F32→F16 scale Cast（整段一次）            │
  │                         │        VF: UNPACK4 解包 → S4→F16 Cast           │
  │                         │            → Mul(该 group 的 scale)             │
  │                         │  MTE3: FP16 权重按 L1 NZ 布局                   │
  │                         │        写入 L1(TSCM) B区（多buffer）            │
  │                         └─────────┬────────────┬──────────────────────────┘
  │                                   │            跨核同步（CrossCoreFlag）
  ▼                                   ▼
┌────────────────────────── L1 (AIC/AIV 共享 TSCM) ──────────────────────────┐
│ [A区: l1BufNum × baseM×kL1 × 2B] [B区: l1BufNum × CeilAlign(n,16)×kL1×16 × 2B]│
│                                   [bias: baseN × 2B (可选)]                 │
└─────────────────────────────────┬───────────────────────────────────────────┘
                                  │ AIC: LoadData2D（L1→L0）
   AIC: Mmad(F16×F16, A16W16) ◄──┴──► L0A / L0B（双缓冲）
             │
             ▼
     L0C（乒乓可选） ── Fixpipe(NoQuant, A16W16 fixShiftVal) ──► GM(y, FP16)
```

### 2.4 与 ASW 模板的差异清单

| 模块 | ASW（A16W8，weight ND） | ASW-VC（A16W4 pergroup，weight NZ） |
|---|---|---|
| kernel 类型 | MIX_AIC_1_2（AIV 空转） | MIX_AIC_1_1（AIV 承担反量化） |
| weight dtype / 格式 | INT8 / ND | **INT4 / FRACTAL_NZ** |
| 转置组合 | TRANS_A/B 全组合 | **固定 TRANS_A=0、TRANS_B=0**（场景约束） |
| scale dtype | UINT64/INT64（定点编码） | **FP32** |
| B 侧 L1 写入者 | AIC MTE2（Nd2Nz GM→L1） | **AIV（VF 反量化后写 TSCM）** |
| B 侧 L1 数据类型 | INT8（C0=32） | FP16（**C0=16**） |
| Mmad 类型 | A16W8 混合精度 | **F16×F16（A16W16）** |
| fixpipe | VDEQF16 等随路反量化 + scale L1 区 | **NoQuant**（反量化已完成），L1 无 scale 区 |
| fixShiftVal 常量 | `FIX_SHIFT_VAL_LEN_A16W8 = 29` | **`FIX_SHIFT_VAL_LEN_A16W16 = 58`** |
| B 侧 L1 buffer 同步 | AIC 本地 `MTE1_MTE2/MTE2_MTE1` flag | **跨核 CrossCoreFlag（AIV↔AIC）** |
| A 侧 / block 调度 / 尾块 / batch / L0C 乒乓 / bias | — | **完全一致，直接复用** |

---

## 3. 详细设计

### 3.1 支持规格与校验（checker）

扩展 `WeightQuantBatchMatmulV2Checker4MmadS8S4`，按 weight dtype/format 分两条路径校验：

| 项 | A16W8（原有，ND） | A16W4 pergroup（新增，NZ） |
|---|---|---|
| x | FP16，ND | FP16，ND |
| weight | INT8，ND | **INT4，FRACTAL_NZ** |
| transposeX / transposeWeight | 任意 | **均必须 false** |
| antiquant_scale | UINT64/INT64 | **FP32** |
| antiquant_offset | nullptr | nullptr |
| y | FP16/INT8 | **FP16**（int4 NZ 不允许 INT8 输出） |
| bias（可选） | FP16/INT32 | FP16/INT32 |
| groupSize | 必须为 0 | **>0、<kSize、32 对齐**（`MIN_GROUP_SIZE`）；DAV3510 上不要求 k 整除 groupSize、不限定 64/128 |
| scale shape | per-channel：`(n)` 或 `(1,n)` | **`(ceil(k/groupSize), n)`** |

`CheckAntiQuantShape` 中已有 groupSize>0 → `PER_GROUP` 的 shape 推导逻辑（`kNum = CeilDiv(kSize, groupSize)`），可直接复用；需要修改的是 `CheckDtype`（增加 INT4/FP32 组合与 y 限制）、`CheckAttr`（按 dtype 分支放开 groupSize 与转置约束）、`CheckInputShape`（放开 weight FRACTAL_NZ 格式，m/n/k 从 origin shape 推导，storage shape 为 4D `[⌈N/16⌉, ⌈K/16⌉, 16, 16]`）。

### 3.2 Tiling Data 定义

新增平铺结构（放在 `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`）：

```cpp
#pragma pack(push, 8)
// ASW-VC kernel 专用平铺 tiling 结构：ASW Custom 结构 + pergroup 参数
struct WeightQuantBatchMatmulV2ASWVCTilingDataParams {
    uint32_t usedCoreNum = 0;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    uint32_t mTailCnt = 0;
    uint32_t nTailCnt = 0;
    uint8_t mmadParam = 0;      // shiftValue（同 ASW，默认 ORI_SHIFT_VALUE=13）
    uint8_t l1BufferNum = 0;    // L1 A/B 区 buffer 级数（2/4）
    uint8_t l0cDB = 1;
    L2CacheMode l2CacheDisable = L2CacheMode::L2_CACHE_DEFAULT;
    uint32_t batchDimAll = 1;
    uint32_t stepKa = 1;
    uint32_t stepKb = 1;
    uint32_t isBias = 0;
    uint32_t groupSize = 0;     // 新增：pergroup 大小
    uint32_t kAlignGroup = 0;   // 新增：kL1_ 是否 groupSize 对齐（VF 优化标记，预留）
    uint64_t batchA1 = 0;       // …… batchA2~A4 / batchB1~B4 / batchC1~C4 同 ASW
    uint64_t biasWithBatch = 0;
};
#pragma pack(pop)
```

不修改现有 `WeightQuantBatchMatmulV2ASWCustomTilingDataParams`，两个模板各自绑定自己的 tiling struct（见 3.4），互不影响。

### 3.3 Host 侧 Tiling 模板

新增 `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_asw_vc_tiling.h/.cpp`，
类 `WeightQuantBatchMatmulV2TilingASWVC : public WeightQuantBatchMatmulV2Tiling`，
注册名 `"WeightQuantBatchMatmulV2"`，优先级 `ASW_VC_PRIORITY = 10`（介于 ITERBATCH=9 与 ASW=11 之间）。

**复用 ASW tiling 的全部主体逻辑**（建议以组合/继承方式直接复用 `WeightQuantBatchMatmulV2TilingASW` 的实现）：

- `CalRebalanceBlock`：baseM/baseN 负载均衡搜索（cube bound 启发式）；
- `CalBaseK` / `CalTailBasicBlock` / `CalL1Tiling` / `CalL1BufferNum`；
- `MapRunInfoToTiling` / `SetBatchParams` / `PostTiling`（`SetBlockDim(usedCoreNum)`，每个 block 含 1 AIC + 2 AIV，与 ASW 相同）；
- `GetWorkspaceSize`：无需 workspace（反量化结果直接驻留 L1，不落 GM）；
- **`IsValidWeightNzTailSplit`**：ASW tiling 已实现该函数（`bFormat == FRACTAL_NZ` 时约束尾块切分后 `tailN % C0(aDtype=FP16 → 16) == 0`），NZ 场景直接生效，无需新增。

**差异点**：

1. **B 侧容量口径**：ASW tiling 原本就将 B 侧 L1/L0 占用按 `aDtype`（FP16）高估估算；VC 模板 B 侧反量化后恰为 FP16，估算口径由“保守高估”变为“精确”，公式不变。B 侧 GM 读入量按 INT4（`k*n/2` 字节）计，仅影响 bound 启发式的输入侧口径（沿用 aDtype 口径为保守估计，不改）。
2. **`CalBaseK` 的 C0 对齐**：`kC0B = GetShapeWithDataType(32B, bDtype)` 原为 INT8→32 个元素；VC 模板 B 侧为 FP16，改为 **16**（反量化后 B 侧真实 C0）。
3. **L1 预算去除 scale 区**：`CalL1Tiling`/`CalL1BufferNum` 中 per-channel scale 的预留
   （`baseN * sizeof(uint64_t) * 4`）不再扣除（scale 由 AIV 在 UB 消费，不占 L1）。
4. **groupSize 对齐约束**：在 `CalL1Tiling` 的 stepK 候选搜索中优先选择满足
   `kL1_ = min(stepKa, stepKb) * baseK` 能被 `groupSize` 整除的候选（典型 groupSize=64/128，baseK≥64 时多数自然满足）；无满足候选时放行，由 AIV 的 VF 按 group 循环 + 尾 group 处理兜底（见 3.6.3，reg_base 的 mainGroupNum/tail 逻辑），保证任意 shape 正确（DAV3510 上 k 不要求被 groupSize 整除）。
5. **`SetTilingData` 额外写入 `groupSize`**（以及预留的 `kAlignGroup`）。
6. **`GetTilingKey`**：见 3.4。
7. **baseN 对齐**：NZ 布局要求 baseN 为 16 的倍数（现有 `CeilAlign(n, CUBE_BLOCK)` 逻辑已保证）。

**IsCapable 约束**（registry 按优先级依次尝试的前提）：

```cpp
// ASW-VC：仅承接 A16W4 pergroup NZ
bool IsCapable() override {
    return matmulInfoPtr_->bDtype == ge::DT_INT4 &&
           matmulInfoPtr_->bFormat == ge::FORMAT_FRACTAL_NZ &&
           matmulInfoPtr_->antiQuantType == QuantType::PER_GROUP &&
           matmulInfoPtr_->antiQuantScaleDtype == ge::DT_FLOAT &&
           !matmulInfoPtr_->transA && !matmulInfoPtr_->transB;
}
```

同时 **ASW tiling 与 iterbatch tiling 需补齐 `IsCapable` 排除条件**（`bDtype == DT_INT4 || antiQuantType == PER_GROUP || bFormat == FRACTAL_NZ` 时返回 false）。当前这两条路径靠 checker 在入口统一拦截；checker 放开后若不排除，会生成无 kernel 实例化对应的 tiling key，导致编译期错误。

### 3.4 Tiling Key 与模板注册

**tiling key 组成**（host 与 device 两侧宏需同步修改）：

| 字段 | 取值 | 说明 |
|---|---|---|
| SOC_VERSION_TYPE | `WQBMMV2_SOC_SUPPORT_MMAD_S8S4` | 同 ASW |
| SUB_SOC_VERSION_TYPE / ANTIQUANT_SCENARIO / API_CONSTEXPR | DEFAULT | 同 ASW |
| ALGORITHM | **`WQBMMV2_ALGO_VECTOR_ANTIQUANT`（0）** | 反量化在 vector 完成（ASW 为 FIXPIPE_ANTIQUANT） |
| SUB_ALGORITHM | **`WQBMMV2_SUB_ALGO_ASW_VC = 9`（新增）** | 介于 `ITERATE_BATCH_NO_BATCH_OUT=8` 之后 |
| TEMPLATE_CUSTOM | `WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_2` | 同 ASW |
| TRANS_A / TRANS_B | **0 / 0** | 场景约束（见 1.4） |
| ANTIQUANT_TYPE | `PER_GROUP`（3） | |
| QUANT_TYPE | `NONE`（0） | 首版无输出量化 |
| HAS_ANTIQUANT_OFFSET / IS_BIAS_FP32 | 0 / 0 | bias dtype FP16/INT32（经 `DTYPE_BIAS` 宏下发） |
| HAS_BIAS | {0, 1} | |
| **IS_WEIGHT_NZ** | **1** | ASW 为 0 |

修改点：

1. `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：
   - 新增 `#define WQBMMV2_SUB_ALGO_ASW_VC 9`，并加入 `SUB_ALGORITHM` 的 `ASCENDC_TPL_UINT_DECL` 值列表；
   - `__CUBE_S8S4_S4S4__` 段新增 selector：
     ```cpp
     ASCENDC_TPL_ARGS_SEL(
         ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
         ASCENDC_TPL_UINT_SEL(SOC_VERSION_TYPE, ASCENDC_TPL_UI_LIST, WQBMMV2_SOC_SUPPORT_MMAD_S8S4),
         ASCENDC_TPL_UINT_SEL(SUB_SOC_VERSION_TYPE, ASCENDC_TPL_UI_LIST, WQBMMV2_DEFAULT),
         ASCENDC_TPL_UINT_SEL(ANTIQUANT_SCENARIO, ASCENDC_TPL_UI_LIST, WQBMMV2_DEFAULT),
         ASCENDC_TPL_UINT_SEL(ALGORITHM, ASCENDC_TPL_UI_LIST, WQBMMV2_ALGO_VECTOR_ANTIQUANT),
         ASCENDC_TPL_UINT_SEL(SUB_ALGORITHM, ASCENDC_TPL_UI_LIST, WQBMMV2_SUB_ALGO_ASW_VC),
         ASCENDC_TPL_UINT_SEL(TEMPLATE_CUSTOM, ASCENDC_TPL_UI_LIST, WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_2),
         ASCENDC_TPL_UINT_SEL(API_CONSTEXPR, ASCENDC_TPL_UI_LIST, WQBMMV2_DEFAULT),
         ASCENDC_TPL_BOOL_SEL(TRANS_A, 0), ASCENDC_TPL_BOOL_SEL(TRANS_B, 0),
         ASCENDC_TPL_UINT_SEL(ANTIQUANT_TYPE, ASCENDC_TPL_UI_LIST, WQBMMV2_ANTIQUANT_TYPE_PER_GROUP),
         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, WQBMMV2_QUANT_TYPE_NONE),
         ASCENDC_TPL_BOOL_SEL(HAS_ANTIQUANT_OFFSET, 0), ASCENDC_TPL_BOOL_SEL(HAS_BIAS, 0, 1),
         ASCENDC_TPL_BOOL_SEL(IS_BIAS_FP32, 0), ASCENDC_TPL_BOOL_SEL(IS_WEIGHT_NZ, 1),
         ASCENDC_TPL_TILING_STRUCT_SEL(wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams)),
     ```
     实例化矩阵：HAS_BIAS × 1 = **2 个 kernel 实例**（无转置、无 offset、y FP16）。
2. host 侧 `WeightQuantBatchMatmulV2TilingASWVC::GetTilingKey()`：按上表以 `GET_TPL_TILING_KEY(...)` 组合（对齐 ASW tiling cpp L681-702 的写法，`isWeightNz = true`）。
3. `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_registry.cpp`：
   - 新增 `constexpr int32_t ASW_VC_PRIORITY = 10;`
   - `supportMmadS8S4` 分支的候选列表改为
     `std::vector<int32_t> registerList = {ITERBATCH_PRIORITY, ASW_VC_PRIORITY, ASW_PRIORITY};`
   - 选择逻辑：pergroup A16W4 NZ 场景下 iterbatch/ASW 的 `IsCapable` 均为 false，ASW-VC 接管；其它场景 ASW-VC 的 `IsCapable` 为 false，原有路径不受影响。

### 3.5 Kernel 侧——总体结构

新增 `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_vc.h`，AIV 反量化实现放
`weight_quant_batch_matmul_v2_asw_vc_vec.h`（避免单文件过长）。

```cpp
// 模板参数：相比 ASW 增加 antiQuantScaleType（fp32）
template <typename xType, typename wType, typename scaleType, typename biasType, typename yType,
          bool aTrans, bool bTrans, QuantType antiQuantType, bool hasAntiQuantOffset, QuantType quantType>
class WeightQuantBatchMatmulV2ASWVCKernel {
    // 反量化后 B 侧的真实 dtype 与 C0：mmad/LoadData2D/fixShift 均按此口径
    using dequantType = xType;                                           // half
    constexpr static uint64_t C0_SIZE_DEQ = AscendC::AuxGetC0Size<dequantType>();  // 16
    ...
};
```

> **关键口径**：模板参数 `wType = int4b_t` 只用于 AIV 解包 GM 输入；AIC 侧 L1/L0 的 B 矩阵、`LoadData2D` 参数、`Mmad` 类型、`FIX_SHIFT_VAL` 常量全部按 `dequantType`（FP16）处理。ASW kernel 中依赖 `C0_SIZE_W = AuxGetC0Size<wType>()`（INT8→32）的 B 侧布局代码，在 VC kernel 中统一替换为 `C0_SIZE_DEQ`（16）。

实例化：`<half, int4b_t, float, DTYPE_BIAS, half, false, false, PER_GROUP, false, NONE>`。

**kernel 入口 dispatch（`op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`）**：

注意现有 ASW 分支整体位于 `#if (defined(FORMAT_WEIGHT) && (FORMAT_WEIGHT != FORMAT_FRACTAL_NZ))` 守卫内（ND 编译变体）；NZ 编译变体（`FORMAT_WEIGHT == FORMAT_FRACTAL_NZ`）下该区域不编译。新模板的 dispatch 分支必须落在 **NZ 编译变体** 中：

```cpp
#define INVOKE_WEIGHT_QUANT_BMM_OP_ASWVC_IMPL(templateClass, ...)                                                \
    do {                                                                                                         \
        GET_TILING_DATA_WITH_STRUCT(wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams, tilingDataIn, \
                                     tiling);                                                                    \
        templateClass<DTYPE_X, DTYPE_WEIGHT, float, DTYPE_BIAS, DTYPE_Y, __VA_ARGS__> op;                        \
        op.Init(x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, workspace,          \
                &tilingDataIn);                                                                                  \
        op.Process();                                                                                            \
    } while (0)

// 在 __CUBE_S8S4_S4S4__ 分支、NZ 编译变体下新增（与 ND 的 ASW 分支平级）：
#if defined(FORMAT_WEIGHT) && (FORMAT_WEIGHT == FORMAT_FRACTAL_NZ)
    if constexpr (SOC_VERSION_TYPE == WQBMMV2_SOC_SUPPORT_MMAD_S8S4 &&
                  ALGORITHM == WQBMMV2_ALGO_VECTOR_ANTIQUANT &&
                  SUB_ALGORITHM == WQBMMV2_SUB_ALGO_ASW_VC) {
        INVOKE_WEIGHT_QUANT_BMM_OP_ASWVC_IMPL(WeightQuantBatchMatmulV2ASWVCKernel, false, false,
                                              QuantType::PER_GROUP, false, QuantType::NONE);
    }
#endif
```

（`DTYPE_WEIGHT` 在 weight 为 DT_INT4 时由编译宏 `WQBMMV2_S4` 映射为 `AscendC::int4b_t`，宏链已有，无需新增；新 kernel 头文件的 include 需允许 NZ 变体编译。）

`Init`/`Process` 顶层结构与 ASW 相同：

- `Init`：AIC 侧初始化 mmad 布局（同 ASW `InitMmad`，B 侧按 `C0_SIZE_DEQ`）；AIV 侧初始化 UB 布局与事件（见 3.6）；
- `Process`：AIC 走 `ComputeBasicOptiLoop` / `ComputeBmmOptiLoop`（**直接复用 `WeightQuantBmmAswBlock`**，含滑窗调度、尾块重切分、多 batch 偏移）；AIV 走与之对齐的 `VecProcess`（同轮次、同 curK 序列地产出权重）。

### 3.6 Kernel 侧——AIV（vector 反量化）

#### 3.6.1 任务划分

- 1:1 配比时单个 AIV 处理当前 tile 的整条权重条带；1:2 配比时同一 block 内 2 个 AIV（`GetSubBlockIdx()` = 0/1）按 **n1 块（16 列）二分**：AIV0 处理 n1 ∈ [0, ⌈nBlk/2⌉)，AIV1 处理其余（NZ 块粒度切分，天然 16 对齐，参考 VCV “vec 上两 core 切 n” 模式）。实现按 `GetTaskRation()` 自适应两种配比；
- AIV 与 AIC 使用相同的 `block_.UpdateBasicIndex / UpdateBlockParams` 调度序列：AIC 每轮消费 `singleCoreN × singleK` 的权重，AIV 按相同顺序生产。权重仅依赖 `(nIndex, k)`，与 mIndex 无关（mBlockCnt>1 时同一 nIndex 条带会被重复反量化，见第 5 节性能讨论）。

#### 3.6.2 GM→UB 搬运

**weight（int4 NZ）**：利用 “n1 最外层、固定 n1 后 K 条带连续” 的性质：

```
对 AIV 负责的每个 n1 块：
    GM 源 = weightGm + batchBOffset * batchNzElems
          + n1 * (⌈K/16⌉ * 128B)          // n1 块 stride（字节，int4）
          + (kGmOffset / 16) * 128B       // chunk 起点（kGmOffset 恒 16 对齐）
    长度   = CeilDiv(curK, 16) * 128B     // 整个 chunk 的 K 条带连续
```

- 用 2D `DataCopy`（block 数 = n1 数、块内连续 `CeilDiv(curK,16)*128B`、stride = `⌈K/16⌉*128B`）或按 n1 循环的 1D 搬运；UB 中保持 `(n1, k1, k0, n0)` 布局；
- **curK 非 16 对齐（仅 tile 最后一个 L1 chunk 会出现）**：GM 上按 `CeilDiv(curK,16)` 整块搬入（含 k pad 列），VF 侧用部分 mask 置零（见 3.6.4），不依赖 GM pad 内容。

**scale（fp32 ND）**：按 chunk 覆盖的 group 行区间搬运（参考 `vec_compute.h` 的
`CopyAntiQuantParamsGmToUb` PER_GROUP 分支，`DataCopyPad2D`）：

```
行区间 [kGmOffset/gs, ceil((kGmOffset+curK)/gs)) × 列区间 [nLo, nHi)
→ UB 按 [group, n(16 对齐)] 行主序（行内 pad 到 16）
```

搬运完成后做一次**整段 FP32→FP16 向量 Cast**（`ubScaleF16`），供 VF 广播加载（高精度选项见 5.3）。

#### 3.6.3 反量化 VF（新增 `AntiQuantInt4NzPergroupVf`）

以 reg_base 的 `AntiQuantComputeKNGroupWeightNz`（int4 NZ + pergroup + F16 输出，同构先例）为蓝本，三层循环：

```cpp
for (n1Idx in AIV 负责的 n1 块) {
    for (groupIdx in chunk 覆盖的 group) {              // 含尾 group（k % gs != 0）
        // DIST_BLK：读 16 个 n 的该 group scale，广播到 256B 向量
        Reg::DataCopy<half, DIST_BLK>(scaleVreg, ubScaleF16 + n1Idx*16 + groupIdx*nAlign);
        for (innerIdx in group 内 128 元素向量块) {      // gs*16/128 次
            // NZ 布局源地址：(n1, k1, k0, n0) 连续 128 个 int4 = 8 个 k 行 × 16 个 n
            Reg::DataCopy<int4x2_t, DIST_UNPACK4_B8>(wS4Vreg, ubWeightLowBit + ...);
            Reg::Cast<half, int4x2_t, CAST_S4_TO_F16_TRAIT>(wF16Vreg, wS4Vreg, mask);
            Reg::Mul(wF16Vreg, wF16Vreg, scaleVreg, mask);
            // 直写 L1(TSCM) B 区，目标布局 (n1, k, n0)
            Reg::DataCopy<half, DIST_NORM_B16>(l1BPhyAddr, wF16Vreg, addrReg, mask);
        }
    }
}
```

- int4 解包：`DIST_UNPACK4_B8` + `CAST_S4_TO_F16_TRAIT`（既有原语，`CAST_S4_TO_F16_TRAIT` 的 `MaskMergeMode::ZEROING` 保证 mask 外 lane 置 0）；
- VF 目标地址为 `__local_mem__`（TSCM）指针，Reg 层存储直写 L1（VCV 的 `WeightAntiQuantCompute(ubConsumeConfig, weightS8L1_[...], l1ConsumeConfig)` 已验证该模式）；若实测 L1 bank 冲突影响吞吐，可退化为 “VF 写 UB（reg_base 的 pingpong 间隔布局）+ MTE3 搬 L1” 两级方案（备选，见第 6 节）；
- **输出布局**：`offset = n1 * (kL1_ * 16) + k * 16 + n0`，与 AIC `CopyInB2`（LoadData2D）期望的 L1 NZ 布局一致（见 2.2），保证 AIC 侧 `CopyInB2` 零改动。

#### 3.6.4 尾块置零（正确性关键）

ASW 的 ND 路径中，K/N 方向不足整块的部分由 `Nd2Nz` 硬件补零，L1 pad 区为 0，不贡献 mmad 累加。NZ 路径 AIV 必须自行保证同样语义：

- **K 方向尾块**（`curK % 16 != 0`，仅最后一个 L1 chunk）：VF 尾部迭代的 `CAST_S4_TO_F16_TRAIT`（ZEROING）使用部分 mask，仅保留 `k < curK` 的 lane（每个 256B 向量覆盖 8 个 k 行 × 16 个 n 列，lane 顺序为 k 行主序、n0 内层），k ≥ curK 的 lane 置 0 后存储，pad 区写入 0；
- **N 方向尾块**（`singleN % 16 != 0`）：同机制，最后一个 n1 块内 `n0 ≥ singleN` 的 lane 置 0（N 方向 pad 本不参与有效输出列，置零是为与 ND 路径语义完全对齐，消除对 Mmad 尾块截断行为的依赖）；
- 部分 mask 值按有效行/列数预生成于 UB（复用 `vec_compute.h` 的 `ubAntiQuantScaleMaskBuffer_` 机制，`0x00000000ffffffff` 这类 lane 掩码）。

#### 3.6.5 AIV 主循环（与 AIC `Iterate` 对齐）

```cpp
__aicore__ inline void VecIterate() {
    // kL1Iter / curK 的计算与 AIC Iterate 完全一致（含首 tile 半块预热的 curK 序列），
    // 保证两侧对每个 L1 buffer 的 K 边界划分一致
    for (uint64_t kIter = 0; kIter < kL1Iter; ++kIter) {
        uint64_t curK = ...;                                  // 同 AIC
        uint64_t l1BufId = vecLoopCnt_ & (l1BufNum_ - 1);
        if (vecLoopCnt_ >= l1BufNum_) {
            WaitAicToAiv<PIPE_MTE1>(l1BufId);                 // 等 AIC LoadData2D 读完该 B buffer
        }
        CopyWeightNzGmToUb(kGmOffset, curK, n1Lo, n1Cnt);     // int4 NZ 块 → UB
        CopyScaleGmToUb(kGmOffset, curK, nLo, nRealN);        // fp32 scale 行段 → UB
        CastScaleF32ToF16();                                  // 整段向量 Cast
        AntiQuantInt4NzPergroupVf(...);                       // 反量化 + NZ 直写 L1 B 区（含尾块置零）
        SetAivToAic<PIPE_MTE3>(l1BufId);                      // 通知 AIC：B buffer 就绪
        vecLoopCnt_++; kGmOffset += curK;
    }
}
```

首轮 `l1BufNum_` 个 buffer 免等（初始空闲），Set/Wait 次数天然配平（每个 flag 严格
“AIV Set → AIC Wait / AIC Set → AIV Wait” 交替）。

### 3.7 Kernel 侧——AIC（cube matmul）

对 ASW kernel 的 `Iterate` 做**最小改动**（其余函数原样复用）：

```cpp
// 原：CopyInB1(kGmOffset, curK, l1BufId);            // MTE2 Nd2Nz GM→L1 B区
// 改：
AscendC::WaitFlag<...>(L1_MTE1_MTE2_FLAG + l1BufId);  // A 区同步保持不变（MTE2 写 A 前）
CopyInA1(kGmOffset, curK, l1BufId);                   // A 侧不变（x 仍 ND，Nd2Nz）
WaitAivToAic<PIPE_MTE1>(l1BufId);                     // 新增：等 AIV 写完 B 区该 buffer
...
// 内层 k0Iter 循环：CopyInA2 / CopyInB2 / MmadCompute 全部不变，
// 仅 bL1_ 的声明由 TPosition::A1 改为 TPosition::TSCM（与 AIV 写入同一地址空间，见 3.9）
...
// 原：SetFlag<MTE1_MTE2>(L1_MTE1_MTE2_FLAG + l1BufId);   // 释放 A+B 区给 MTE2
// 改：
SetFlag<MTE1_MTE2>(L1_MTE1_MTE2_FLAG + l1BufId);      // A 区释放（AIC 本地）
SetAicToAiv<PIPE_MTE1>(l1BufId);                      // B 区释放（跨核，通知 AIV 可覆写）
```

其余模块改动点：

| 模块 | 改动 |
|---|---|
| `InitMmad` | `bL1BufElems_ = CeilAlign(baseN_, C0_SIZE_DEQ) * kL1_`（bTrans 恒 false，仅保留该分支）；`bL1_` 改为 `TPosition::TSCM` 声明；去除 `scaleL1_` 及其相关字段/flag |
| `CopyInB2` | LoadData2D 参数中的 `C0_SIZE_W` 改为 `C0_SIZE_DEQ`（`kStep = CeilDiv(singleN_, C0_SIZE_DEQ)`）；仅保留 bTrans=false 分支 |
| `MmadCompute` | 逻辑不变（`Mmad<half>` F16×F16）；`fixShiftVal = shiftValue_` 保持（A16W16 语义） |
| `CopyInBiasBt` | `fixShiftVal` 由 `FIX_SHIFT_VAL_LEN_A16W8(29) - shiftValue_` 改为 **`FIX_SHIFT_VAL_LEN_A16W16(58) - shiftValue_`**（mmad 实际为 A16W16） |
| `FixpipeOut` | 去除 per-channel scale 分支与 `CopyScaleL1`；`quantPre = NoQuant`（y=FP16）；A16W16 的 `fixpipeParams.fixShiftVal = 58 - shiftValue_` 改为无条件设置（原条件 `IsSameType<wType, half>` 因 wType=int4b_t 失效，改按 `dequantType` 判断） |
| `GetTensorC` | 去除 scale 搬运/释放逻辑，L0C 乒乓与 unitflag 机制不变 |
| `UpdateGlobalAddr` | AIV 侧设置 `bGlobal_`（int4 NZ）与 `scaleGlobal_`（fp32）；AIC 侧不再使用 `bGlobal_`；L2 hint 逻辑对 AIV 的 weight GM 读取同样生效（沿用 `SetL2CacheHintHelper` 口径） |
| `WeightQuantBmmAswBlock::CalcGMOffset` | `offsetB` 增加 NZ 分支：按 n1 块粒度计算（`nOffset/16 * ⌈k/16⌉ * 256` int4 元素 + batch 偏移），供 AIV 使用；offsetA/offsetC/offsetBias 不变（均为 ND） |
| bias / 尾块 / batch / block 调度 | 不变 |

### 3.8 核间同步

沿用 VCV/reg_base 已验证的跨核机制（`CrossCoreSetFlag / CrossCoreWaitFlag<SYNC_MODE4>`，
flag 定义复用 `SYNC_AIV_AIC_FLAG / SYNC_AIC_AIV_FLAG` 与 `FLAG_ID_MAX` 乒乓序）：

| 时机 | AIV | AIC |
|---|---|---|
| 写 B buffer 前 | `WaitAicToAiv<PIPE_MTE1>(bufId)`（首轮免等） | — |
| B buffer 写完 | `SetAivToAic<PIPE_MTE3>(bufId)` | `WaitAivToAic<PIPE_MTE1>(bufId)`（首个 LoadData2D(B) 前） |
| 该 L1 buffer 的 B 数据全部 LoadData2D 完 | `WaitAicToAiv`（下一轮） | `SetAicToAiv<PIPE_MTE1>(bufId)`（与原 `SetFlag<MTE1_MTE2>` 同点） |

设计原则：

1. **每个 flag 严格 Set→Wait 交替**（二值 flag 无排队语义），AIV 首轮 `l1BufNum_` 个 buffer 免等，保证全程配平；
2. A 区同步（`MTE1_MTE2 / MTE2_MTE1` 本地 flag）、L0 双缓冲、L0C 乒乓/unitflag 机制**全部保持 ASW 原样**；
3. 跨核 flag 的 pipe 标注保证内存可见性序（AIV 的 MTE3/V store 先于 flag 置位可见，AIC 的 MTE1 读完先于 flag 置位可见）。

### 3.9 L1（TSCM）内存布局

```
偏移 0                                                          偏移 biasL1ByteOffset_
┌───────────────────────────┬──────────────────────────────────┬─────────────────────┐
│ A区（AIC MTE2 写，ND→NZ）  │ B区（AIV 写，反量化 FP16，NZ 布局）│ bias（AIC MTE2 写）  │
│ l1BufNum × baseM×kL1 × 2B │ l1BufNum × B1BufElems × 2B       │ baseN × sizeof(bias)│
└───────────────────────────┴──────────────────────────────────┴─────────────────────┘
B1BufElems = CeilAlign(baseN, 16) × kL1          // (n1, k, n0) 布局
B 区内偏移  = bufId * B1BufElems + n1 * (kL1 * 16) + k * 16 + n0
```

- 布局公式与 ASW 一致，仅 C0 由 32（int8）换为 16（fp16）；
- **A1 与 TSCM 的地址空间**：AIC 侧对 B 区的访问（LoadData2D 源）与 AIV 侧写入（VF store 目标）必须落到同一物理 L1。VCV 模板已验证 AIV 写 `TPosition::TSCM` + AIC 以 `MatmulL1GmType<TPosition::TSCM, ...>` 消费的路径；本方案 AIC 侧 `bL1_` 同样按 `TPosition::TSCM` 声明（A 区仍用 `TPosition::A1`）。开发阶段需用仿真/上板确认 TSCM 偏移与预期 L1 布局一致（风险项，见第 6 节）。

---

## 4. 数据流示例（单 tile，bTrans=false，groupSize=128，kL1_=512，l1BufNum_=2）

```
tile: singleM×singleN×singleK
AIC:                                        AIV[0]（n1 ∈ [0, nBlk/2)）/ AIV[1]（其余）:
kIter=0: curK=256（首tile半块预热）
  WaitFlag(MTE1_MTE2, b0)                    WaitAicToAiv? 否（首轮）
  CopyInA1(k=0..256, b0)                     GM int4 NZ：每个 n1 块搬 16 块×128B → UB
  WaitAivToAic(b0)                           GM scale[gs=0..2][nLo..nHi] → UB → cast F16
  LoadData2D(A: b0→L0A)                      VF: n1 循环 × group 循环 × 128 元素循环:
  LoadData2D(B: b0→L0B)  ◄── TSCM              unpack → S4→F16 → mul(scale) → NZ 写 L1 B区 b0
  Mmad(F16×F16) → L0C                        SetAivToAic(b0)
  SetFlag(MTE1_MTE2, b0); SetAicToAiv(b0)
kIter=1: curK=256（补齐 chunk 余量）
  ...（b1 同上，AIV 写 b1 前仍免等——b1 也是首轮）
kIter=2: curK=kL1_=512，此后 AIV 每轮先等 AIC 释放对应 buffer
...
最后一个 chunk: curK = singleK - kGmOffset（可能非 16 对齐）
  AIV 尾部向量使用部分 mask 置零 k ≥ curK 的 lane（K pad 写 0）
GetTensorC: Fixpipe(NoQuant, fixShiftVal=58-13) → GM y
```

---

## 5. 关键技术点

### 5.1 NZ pergroup 反量化 VF

- 三层循环 (n1 → group → 128 元素向量) 的全部原语在 reg_base 的 `AntiQuantComputeKNGroupWeightNz` 中已验证：`DIST_UNPACK4_B8` 解包、`CAST_S4_TO_F16_TRAIT`、`DIST_BLK` scale 广播（16 个 n 的 scale 广播到 256B 向量，与 “k 行主序、n0 内层” 的 lane 排布匹配）、`DIST_NORM_B16` 存储；
- 本设计与 reg_base 版本的差异仅有三点：① scale 输入 FP32（增加整段 F32→F16 Cast）；② 输出直写 L1（TSCM）而非 UB；③ chunk 边界由 ASW tiling 的 `kL1_`/`curK` 序列决定（reg_base 为 kBubSize）；
- chunk 跨 group 边界由 group 循环天然覆盖；chunk 内尾 group（k % groupSize != 0，DAV3510 允许）按 reg_base 的 mainGroupNum + tail 逻辑处理（尾部 group 单独取 scale、单独计算 innerNum）。

### 5.2 重复反量化问题（mBlockCnt > 1）

ASW 滑窗调度中，同一核不同 round 可能命中不同 mIndex、相同 nIndex 的 tile，其权重条带
（singleN × k）会被 AIV 重复反量化。缓解措施：

1. ASW 的滑窗本身使同核连续 round 的 nIndex 蛇形连续，L2 对 int4 原文的缓存可降低 GM 重复读；
2. tiling 启发式已偏向大 baseM（`mBlockCnt` 小），重复度有限；
3. 后续优化方向（非首版）：mBlockCnt>1 时在同一 nIndex 的连续 round 间复用 L1 B 区数据（AIC 跳过 `WaitAivToAic`，AIV 跳过该条带重写），需要额外轮次标记，暂不做。

### 5.3 fp32 scale 精度

- 默认：scale `Cast<float→half>` 后参与 FP16 乘法。int4 值（-8..7）FP16 精确表示，误差仅来自 scale 的 fp32→fp16 舍入（相对误差 ~2^-11）与乘法舍入，与 910b pergroup（half scale）精度口径一致或更优；
- 高精度选项（预留）：VF 内 `Cast<float, half>` 权重、FP32 `Mul`、再 `Cast<half, float>` 输出，增加 2 次 cast 开销；可通过 `innerPrecise` 属性或 `kAlignGroup` 预留字段切换，首版不实现。

### 5.4 A16W16 的 fixShiftVal

5102 上 F16×F16 Mmad 需配对设置 `MmadParams.fixShiftVal = shiftValue_` 与
`FixpipeParams.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16(58) - shiftValue_`；bias BT 搬运同样使用
`58 - shiftValue_`（ASW 的 A16W8 为 29）。`shiftValue_` 默认 `ORI_SHIFT_VALUE = 13`，
经 tiling `mmadParam` 字段下发，链路与 ASW 一致。

### 5.5 尾块置零语义

ND 路径的 `Nd2Nz` 硬件补零语义（K/N pad 不贡献结果）在 NZ 路径由 AIV 的 VF 部分 mask
（`CAST_S4_TO_F16_TRAIT` 的 ZEROING）显式复刻，见 3.6.4。这是 NZ 输入下正确性的关键差异点，
不依赖 GM pad 区内容，也不依赖 Mmad 对尾块的截断行为。

---

## 6. 风险与性能评估

| 风险/瓶颈 | 影响 | 缓解 |
|---|---|---|
| TSCM 与 A1 地址空间一致性 | AIC LoadData2D 读不到 AIV 写入的数据 | VCV 已验证 TSCM 消费路径；开发初期先用仿真（npu_sim）确认布局；本设计 AIC 侧 B 区统一按 TSCM 寻址 |
| VF 直写 L1 的 bank 冲突 | AIV 存储吞吐下降 | 备选两级方案：VF 写 UB（reg_base 的 pingpong 间隔布局规避冲突）+ MTE3 搬 L1；UB 预算已预留 |
| F16×F16 Mmad 吞吐低于 A16W8 混合精度 | cube 利用率下降 | AIV 反量化与 AIC 计算流水重叠（B 区多 buffer + 跨核同步）；B 侧 FP16 化使 L1/L0B 占用上升（原 tiling 即按 FP16 估算，预算不变） |
| AIV 反量化吞吐成为瓶颈 | 每 tile 需产出 singleN×k 个 FP16 | AIV 按 n1 块划分（1:2 时两核二分）；NZ 块搬运规整无碎片；VF 直写 L1 免 UB 中转；l1BufferNum=4 提高重叠深度 |
| mBlockCnt>1 重复反量化 | AIV 冗余计算 | 见 5.2；首版接受，后续做条带复用 |
| groupSize 非 2 幂/k 非 groupSize 整数倍 | VF 循环碎块 | group 循环 + 尾 group 逻辑兜底（reg_base 先例）；tiling 偏好 kL1 对齐候选 |

性能验收口径：与 n_first VC 路径（`N_FIRST_BASIC_BLOCK`，A16W4 pergroup NZ，同 SoC 同 dtype 组合）
对比，目标不低于该基线（手写指令流水与滑窗调度为主要收益点）。

---

## 7. 测试方案

1. **功能/精度（ut/st）**：
   - HAS_BIAS {0,1} 两种实例；多 batch（`batchDimAll>1`，含 batch 广播）；
   - m/n/k 覆盖整块、尾块（`mTailCnt/nTailCnt` 重切分生效性）、`n` 非 16 对齐（N 尾块置零验证）、
     `k` 非 16 对齐（K 尾块置零验证）；
   - groupSize ∈ {32, 64, 128, 非 2 幂（DAV3510 允许）}，`k % groupSize != 0`（尾 group）、
     `kL1_ % groupSize != 0`（chunk 跨 group）；
   - weight NZ pad 区填充随机垃圾值，验证结果不受 pad 污染（置零语义）；
   - 参考实现：numpy `y = x @ (int4→f16(w) * scale[f32→f64])`，容差按 FP16 ulp 标准
     （atol=1e-3 量级、rtol=1e-2 量级，按仓内既有 pergroup 用例口径）；
2. **tiling 单测**：各 shape 下 baseM/baseN/baseK/stepK/l1BufferNum/l0cDB 的合法性与 L1 预算；
   `kL1_ % groupSize` 对齐偏好生效性；`IsValidWeightNzTailSplit` 的 NZ 尾块约束；
3. **回归**：A16W8 per-channel/per-tensor ASW 与 iterbatch 路径 tiling key 不变、精度用例全量通过
   （checker 放开后确认非 pergroup、ND 场景仍走原路径；n_first/reg_base 路径不受影响）；
4. **性能**：典型 LLM shape（如 2048×4096×4096、groupSize=128、weight NZ）对比 n_first 基线；
   profiling 确认 AIV/AIC 流水重叠（无跨核 flag 长等待）、VF 直写 L1 无明显 bank 冲突退化。

---

## 8. 交付物与文件清单

**新增**：

| 文件 | 内容 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_vc.h` | ASW-VC kernel（AIC 侧流水 + 总入口） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_vc_vec.h` | AIV 侧反量化（UB 布局、NZ 块搬运、`AntiQuantInt4NzPergroupVf`、尾块置零、跨核同步封装） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_asw_vc_tiling.h/.cpp` | ASW-VC tiling 模板（复用 ASW tiling 主体，差异见 3.3） |

**修改**：

| 文件 | 修改点 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | 新增 `WeightQuantBatchMatmulV2ASWVCTilingDataParams` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h` | 新增 `WQBMMV2_SUB_ALGO_ASW_VC=9` 及 `ASCENDC_TPL_ARGS_SEL`（MIX_AIC_1_1，NZ 变体，2 实例） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` | 新增 `INVOKE_WEIGHT_QUANT_BMM_OP_ASWVC_IMPL` 与 dispatch 分支（**NZ 编译变体守卫 `FORMAT_WEIGHT == FORMAT_FRACTAL_NZ` 下**，与 ND 的 ASW 分支平级） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h` | `CalcGMOffset` 增加 weight NZ 偏移分支（供 AIV 计算 GM 地址） |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_registry.cpp` | `ASW_VC_PRIORITY=10`，registerList 加入 ASW_VC |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_checker_for_mmads8s4.cpp/.h` | 放开 INT4/NZ/FP32/pergroup/无转置校验分支，y 限 FP16 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h/.cpp` | `IsCapable` 排除 pergroup/INT4/NZ |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.h/.cpp` | 同上 |
