# WeightQuantBatchMatmulV2 ASW 内核迁移技术方案（全自研一套，不复用公共 CMCT）

> 任务来源：`matmul/docs/bmm.md`
> 目标：将 `weight_quant_batch_matmul_v2` 的 ASW（adaptive sliding window）路径的 kernel 逻辑改成与 `mat_mul_v3/op_kernel/arch35/mat_mul_pingpong_basic_cmct.h` 一致，tiling 字段及生成逻辑改成与 `batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_asw_basic_tiling.cpp` 一致。
> **约束（用户指定）：不复用其它代码（不用 `matmul/common/cmct`、不调用 `MatMulV3TilingHelper`），全部在 wqbmmv2 目录内自研一套逻辑等价、结构对齐的组件**；保留现有 TilingKey；保留 scale 支持（per-tensor / per-channel）与 A=fp16 / W=int8 数据类型组合。

---

## 1. 现状分析（改造前）

### 1.1 Kernel 现状

文件：`matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`

- 入口类 `WeightQuantBatchMatmulV2ASWKernel`，模板参数：`<xType, wType, biasType, yType, aTrans, bTrans, antiQuantType, hasAntiQuantOffset, quantType>`。
- `Process()` 按 `batchC == 1` 分流：
  - 单 batch：`ComputeBasicOptiLoop()`——滑窗轮循环（`block_.UpdateBasicIndex/UpdateBlockParams` → `mm_.SetSingleShape` → `block_.CalcGMOffset` → `SetMMParaAndCompute`）。
  - 多 batch：`ComputeBmmOptiLoop()`——4 层 batch 循环（batchC1~C4），按 `batchA/batchC`、`batchB/batchC` 倍数关系计算 A/B 的 batch 偏移，**支持 A/B/C batch 不相等的广播**，再复用 BasicOptiLoop。
- 计算核心 `WeightQuantBatchMatmulV2CustomMmad`（`weight_quant_batch_matmul_v2_asw_custom_mmad.h`）：**手写指令版 matmul**，非 lib MatmulImpl。数据流 GM→L1(Nd2Nz)→L0(LoadData2D)→Mmad→L0C→Fixpipe（随路反量化）→GM，用硬编码事件 flag（MTE1_MTE2 / M_MTE1 / FIX_M 等）做同步，手工划分 L1（A 乒乓 | B 乒乓 | scale | bias）。
- scale 支持（`SetMMParaAndCompute`，L192-209）：
  - `PER_TENSOR`：`mm_.SetQuantScalar(scaleScalar)`（标量已随 GM 地址读出）；
  - 其他（PER_CHANNEL）：`mm_.SetQuantVector(scaleGlobal_[offsetScale])`，fixpipe 随路反量化（per-channel uint64 向量，VDEQF16 语义）。
- bias：`mm_.SetBias(biasGlobal_[offsetBias])`。
- AIC only：kernel 内 `if ASCEND_IS_AIV { return; }`，tiling key 声明 `ASCENDC_TPL_AIC_ONLY`。

### 1.2 Tiling 现状

文件：`matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`

- tiling data 结构 `wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWTilingDataParams`（`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` L94-105）：

| 字段 | 类型 | 说明 |
|---|---|---|
| hasBias | uint32_t | 是否有 bias |
| mTailTile / nTailTile | uint32_t | 尾窗口 M/N 方向重切粒度 |
| l2CacheDisable | L2CacheMode(enum uint32) | L2 关闭策略（仅 5102 生效） |
| shiftValue | uint32_t | fixpipe shift 值（5102 用） |
| reserved1 | uint32_t | 保留 |
| matmulTiling | AscendC::tiling::TCubeTiling | 内嵌 cube tiling（手写填充，非 libapi） |
| params | WeightQuantBatchMatmulV2BatchParams | batchA/B/C、batchA1~A4、batchB1~B4、batchC1~C4、biasWithBatch |

- 生成逻辑（自研）：`AnalyseSlidingWinInfo`（CalcBasicBlock 定 baseM/baseN/baseK ≤128、滑窗/尾块统计、CalcTailBasicBlock 尾块重切）→ `CalL1Tiling`（定 depthA1/B1、stepKa/stepKb、dbL0c）→ `SetTilingData` → `SetBatchParams`；`DoLibApiTiling` 手工把 `basicTiling_` 填进 `matmulTiling`。
- TilingKey（L469-490）：`GET_TPL_TILING_KEY(...)` 共 36bit，kernel 侧位段定义在 `weight_quant_batch_matmul_v2_arch35_tiling_key.h` L124-167。**本任务保留不动**。

---

## 2. 对标逻辑（改造参照，仅参考逻辑、不引用其代码）

### 2.1 目标 kernel 逻辑：`mat_mul_pingpong_basic_cmct.h`

`MatMulActKernel` 只做类型组装 + Params 填充，全部工作委托给分层组件：

```
入口函数
  ├─ 调度器标签  BuiltInAswtScheduler<FULL_LOAD_MODE>           （空 tag，tag dispatch）
  ├─ 调度器本体  BlockSchedulerAswtBuiltIn（经 BlockSchedulerSelector 偏特化选中）
  │              ASWT 滑窗：mTileNum/nTileNum、尾块拆分(mTailCnt/nTailCnt)、4 行窗口 S 形扫描、
  │              tile 按"先 MN 后 batch"线性展开（batchIdx = tileIdx / tileNum_）
  ├─ DispatchPolicy  MatmulMultiBlockWithOutQue<Shape, FULL_LOAD_MODE, FUSED_OP_TYPE>
  │              （纯编译期配置：fullLoadMode/enableQuant 等常量）
  ├─ BlockMmadBuilder  类型胶水：Layout tag → trans/format → MatmulType，导出 BlockMmadOp
  ├─ BlockMmad（pingpong without que）  裸寄存器级乒乓实现：CopyIn GM→L1→L0、Mmad、
  │              Fixpipe L0C→GM，LocalTensor<TPosition::A1/A2/B2/CO1/C2> 静态偏移、无 allocator
  └─ Kernel      KernelMatmulWithoutQue：Init GlobalTensor、三层循环（tile→m→n→k）驱动 mmad
```

### 2.2 目标 tiling 逻辑：`batch_matmul_v3_asw_basic_tiling.cpp`

- tiling data 两层结构（`MatMulV3BasicTilingData` + `batchDimAll` + `batchX3`），字段见 §3.2。
- 生成逻辑三步走：
  - **ResetBase**：baseM/baseN 默认值 256（arch3510）、baseK = 128B/dtypeSize、stepM/stepN 等默认；
  - **GetRebalanceBlock**：按 HBM/L2 带宽与负载均衡率搜索最优 baseM/baseN，确定 usedCoreNum/dbL0C/ubDB；
  - **CalL1Tiling**：计算 stepKa/stepKb/depthA1/depthB1（kL1 = baseK*stepK），scale 场景预留 `baseN*sizeof(uint64_t)` 的 L1 预算；
  - 之后再按 L1 余量把 `l1BufferNum` 从 2 提升为 4。
- `IsCapable` 约束：batchA0~A3 == batchB0~B3（不支持广播）、batchBias ≤ 1。

---

## 3. 改造方案

### 3.1 Tiling 改造（host 侧，自研生成逻辑）

文件：`weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp/.h`、`weight_quant_batch_matmul_v2_arch35_tiling_data.h`

1. **tiling data 结构替换**为与 bmm v3 同构、但定义在 wqbmmv2 自己命名空间的新结构（不复用 `mat_mul_tiling_data.h`）：

```cpp
// weight_quant_batch_matmul_v2_arch35_tiling_data.h 内新增，命名空间 wqbmmv2_tiling
struct WqbmmV2AswBasicTilingData {            // 对齐 MatMulV3BasicTilingData
    uint32_t usedCoreNum, m, n, k, mL1, nL1, kL1;
    uint32_t baseM, baseN, baseK, skSingleCoreK;
    uint32_t mTailCnt, nTailCnt, mBaseTailSplitCnt, nBaseTailSplitCnt, mTailMain, nTailMain;
    uint8_t  mmadParam;        // 5102 平台承载 shiftValue（原独立字段并入，注意 ≤255 校验）
    uint8_t  l1BufferNum;      // 2 或 4
    uint32_t l0cDB, ubDB;
    L2CacheMode l2CacheDisable;                // 保留原枚举定义
    uint32_t sliceM, srcNdStride, innerBatch;
};
struct WqbmmV2AswTilingData {                  // 对齐 BatchMatMulV3BasicTilingData
    WqbmmV2AswBasicTilingData matMulTilingData;
    uint32_t batchDimAll;      // batchC
    uint32_t batchX3;
};
```

   删除 `TCubeTiling matmulTiling`、`WeightQuantBatchMatmulV2BatchParams`、`mTailTile/nTailTile/reserved1`；`shiftValue` 并入 `mmadParam`。

2. **生成逻辑重写**（自研，逻辑对齐 ResetBase/GetRebalanceBlock/CalL1Tiling，但不 include/链接 mat_mul_v3 的任何 host 代码）：
   - `ResetBase()`：baseM/baseN 默认 256、baseK = 128B/dtypeSize（按 aDtype/bDtype 取对齐）、stepM/stepN=1 等默认值；
   - `GetRebalanceBlock()`：按 HBM/L2 带宽与负载均衡率搜索最优 baseM/baseN，确定 usedCoreNum、dbL0C、ubDB、mTailCnt/nTailCnt/mTailMain/nTailMain/mBaseTailSplitCnt/nBaseTailSplitCnt（尾块拆分逻辑对应原 `CalcTailBasicBlock`，语义对齐 `mBaseTailSplitCnt/nBaseTailSplitCnt`）；
   - `CalL1Tiling()`：计算 stepKa/stepKb/depthA1/depthB1，**为 per-channel scale 预留 `baseN*sizeof(uint64_t)` 的 L1 预算**，为 bias 预留 `baseN*sizeof(biasDtype)`；
   - `l1BufferNum` 提升：L1 余量足够时装 4 级 buffer，否则 2 级；
   - 保留 `SetDisableL2cache` 的 L2 关闭判定（写进 `l2CacheDisable` 字段）。
3. **保留 `GetTilingKey` 现状**：`GET_TPL_TILING_KEY(...)` 及 kernel 侧 14 个 `if constexpr` 模板展开分支不变；`SUB_ALGORITHM == ASW` 分支仅替换内部实现。
4. **新增能力约束**：`IsCapable`（或 DoOpTiling 入口检查）增加 batchA==batchB==batchC、batchBias≤1 的约束（见 §3.4）。
5. workspace：现固定 16MB；自研 kernel 无 workspace 依赖，改造后重新评估是否调小。
6. `PostTiling` 的日志打印字段同步更新为新结构字段。

### 3.2 Kernel 改造（device 侧，自研一套 CMCT 风格组件）

全部新文件放在 `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/` 下自建子目录（建议 `wqbmm_cmct/`），按依赖分层。**整体约 2200~2600 行，其中大部分为逻辑照搬对标实现 + 裁剪，真正需要新写的是 scheduler 的 tiling 字段适配和 mmad 的 scale/A16W8 支持**。

| 层 | 新文件 | 内容（对标来源） | 工作量估计 |
|---|---|---|---|
| utils | `wqbmm_cmct_utils.h` | 编译期整数 `_0` 等、MatmulShape{m,n,k,b}、CeilDiv/CeilAlign/Min/Max、L0A/B/C/L1_SIZE 常量、FULL_LOAD/OP_TYPE 枚举（对标 common_utils + integral_constant + arch.h） | ~250 行 |
| utils | `wqbmm_cmct_layout.h` | layout tag（RowMajor/ColumnMajor/Nz/Zn）+ TagToFormat/TagToTrans，只保留 ND/NZ 用到的特化（对标 layout_utils） | ~120 行 |
| utils | `wqbmm_cmct_coord.h` | GM offset 计算（ND/NZ 两分支，对标 coord_utils 的 GetOffsetWithoutLayout） | ~150 行 |
| policy | `wqbmm_cmct_policy.h` | `WqbmmBuiltInAswtScheduler<FULL_LOAD_MODE>` 标签 + `WqbmmMatmulWithoutQuePolicy<Shape, FULL_LOAD_MODE, ANTIQUANT_MODE>` 编译期配置；**ANTLIQUANT_MODE 自研：PER_TENSOR_SCALAR / PER_CHANNEL_VEC** | ~60 行 |
| scheduler | `wqbmm_cmct_block_scheduler.h` | ASWT 滑窗调度器本体 + Selector 偏特化（对标 block_scheduler_aswt.h，407 行），**tiling 类型换成 §3.1 的 `WqbmmV2AswBasicTilingData`**，字段一一映射（mL1/nL1/kL1/baseM/baseN/baseK/mTailCnt/nTailCnt/mBaseTailSplitCnt/mTailMain/…）；砍掉 fp32 splitK、非连续 ND 等 wqbmmv2 不需要的分支 | ~420 行 |
| mmad | `wqbmm_cmct_block_mmad.h` | pingpong without que 实现（对标 block_mmad_pingpong_without_que.h，1114 行），**原生内建 antiquant**：<br>· per-channel：`LocalTensor<uint64_t>` scale 向量 GM→L1（DataCopyPad + FIX_MTE2/MTE2_FIX 事件，随 tile 的 nOffset 滚动，双缓冲），CopyOut 用 `QuantMode_t::VDEQF16` + scale 表；<br>· per-tensor：标量 deqScalar + VDEQF16；<br>· **A=fp16 × B=int8 混合 Mmad**（int32 累加 → fixpipe 出 fp16/bf16，随路反量化）；<br>· bias L1 双缓冲加载；<br>· 砍掉 splitK、fp32 路径、DoubleCopyOut UB 路径、DoubleCopyOut、double-scale 等无关分支 | 800~1000 行 |
| mmad | `wqbmm_cmct_block_mmad_builder.h` | 类型胶水：Layout tag → trans/format → MatmulType，导出 BlockMmadOp；`Arguments{aGm,bGm,cGm,biasGm,scaleGm,workspaceGm}`（对标 block_mmad_builder.h，只保留本路径一个 enable_if 分支） | ~100 行 |
| kernel | `wqbmm_cmct_kernel.h` | Kernel 层：Init GlobalTensor、实例化 scheduler + mmad、tile→m→n→k 循环驱动；砍掉 host 侧校验（对标 kernel_matmul_without_que.h，304 行） | ~220 行 |
| 入口 | `weight_quant_batch_matmul_v2_adaptive_sliding_window.h`（重写） | 对齐 mat_mul_pingpong_basic_cmct.h：类型组装 + Params 填充，batch 传 `batchDimAll`，scale GM 传入 scale 槽位 | ~70 行 |

要点说明：

- **Selector 两段式结构必须保留**：scheduler 标签（空 struct）+ `BlockSchedulerSelector` 前向声明与偏特化，是 kernel 层解析到调度器本体的唯一挂钩，自研时照此模式。
- **资源管理无 allocator**：直接用 `LocalTensor<TPosition::A1/A2/B2/CO1/C2>` 从 0 地址起的静态视图 + 手工 offset，与对标实现一致；scale/bias 的 L1 buffer 嵌入 L1 布局（参考 a8w8 做法：`l1BufferX2ScaleOffset_/l1BufferBiasOffset_`）。
- **入口 .cpp 不变**：`weight_quant_batch_matmul_v2.cpp` 的 ASW 分支宏 `INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL` 保留，`GET_TILING_DATA_WITH_STRUCT` 的结构体类型换成 `WqbmmV2AswTilingData`，调用换成新入口函数。
- **旧文件下线**：`weight_quant_batch_matmul_v2_asw_block.h`、`weight_quant_batch_matmul_v2_asw_custom_mmad.h`、`weight_quant_batch_matmul_v2_kernel_util.h` 中仅被 ASW 使用的部分删除（先确认 iterbatch 等其它 kernel 的复用情况，复用的保留）。
- **l2CacheDisable**：从新 tiling 结构读取，保留 5102 下 `SetL2CacheHint(CACHE_MODE_DISABLE)`。
- **antiquantOffset（hasAntiQuantOffset）**：现状 ASW 路径未实际消费 offset，模板参数保留占位；自研 mmad 不实现 offset 路径，文档注明不覆盖。

### 3.3 scale 与 dtype 支持设计（自研 mmad 的核心新增点）

这是与"直接复用 cmct"方案的本质区别——cmct 公共链路不支持 per-channel antiquant scale，自研一套则原生内建：

- **per-channel**：scale（uint64/元素，按 N 索引）从 `antiquantScale + nOffset` 用 DataCopyPad 搬到 L1 scale buffer（双缓冲，事件号独立），Fixpipe CopyOut 时 `quantPre = VDEQF16`、向量参数传 L1 上的 scale tensor；对应原 `SetQuantVector` 语义。
- **per-tensor**：kernel Init 时从 GM 读 8 字节标量缓存，Fixpipe 时传 `deqScalar`；对应原 `SetQuantScalar` 语义。
- **A16×W8**：Mmad 以 A=fp16、B=int8 混合输入、int32 累加（S8S4 平台能力），L0CType 取 int32，Fixpipe VDEQF16 出 fp16/bf16；B 侧 L1→L0 加载按 int8 的 32B 对齐规则实现。
- bias：L1 双缓冲 + 独立事件号，Fixpipe 随路加 bias。

### 3.4 batch 广播能力决策（已定：方案 A）

**决策：方案 A，能力收敛。**

现状 ASW 支持 batchA≠batchB≠batchC 广播；自研调度器与对标实现一致，只支持 `offsetA = batchIdx*m*k`、`offsetB = batchIdx*n*k`（A/B 共用 batchIdx，即 batch 相等）。因此：

- ASW 模板仅承接 batchA==batchB==batchC 的场景；tiling `IsCapable` 增加 batch 相等检查，不满足时 ASW 模板不生效。
- 广播场景由 wqbmmv2 其它模板兜底，实施时需回归确认兜底路径存在且正确。
- 原 kernel 的 `ComputeBmmOptiLoop` 4 层 batch 循环及 `WeightQuantBatchMatmulV2BatchParams`（batchA1~C4 等字段）随之下线，tiling data 不再保留 batch 广播参数。

### 3.5 保留清单（不改）

- TilingKey 位段定义与生成逻辑（`GET_TPL_TILING_KEY`、36bit 位段、kernel 侧 `ASCENDC_TPL_ARGS_SEL`）。
- kernel 模板参数签名（xType/wType/biasType/yType/aTrans/bTrans/antiQuantType/hasAntiQuantOffset/quantType）。
- 支持的 dtype：A=fp16、W=int8；scale 的 per-tensor/per-channel 两种模式。
- 算子注册、`REGISTER_TILING_TEMPLATE` 优先级（ASW_PRIORITY=11）、AIC_ONLY 属性。
- **`matmul/common/cmct/`、`mat_mul_v3` 的 host tiling helper：一行不动、一处不引用。**

---

## 4. 风险与开放问题

1. **A fp16 × W int8 的 Mmad 正确性**是最大技术不确定点：自研 mmad 需正确实现 int8 B 的 ND/NZ 加载与 32B 对齐、混合精度 Mmad、int32 累加 + VDEQF16 随路反量化。建议先写最小验证用例。
2. **代码重复维护**：自研一套约 2200~2600 行，与 cmct 公共库形成平行实现，后续 cmct 的 bugfix 不会自动同步——需在文件头注明出处与同步策略。
3. **性能回归风险**：原手写 CustomMmad 的 L1 布局与同步 flag 是针对 ASW 调优过的；新方案 baseM/baseN 从 128 变为 256（ResetBase 默认）、l1BufferNum 4db 等行为差异需用性能用例对比。
4. `mmadParam` 是 uint8，承接 shiftValue 时需确认取值范围 ≤255。
5. `antiquantOffset`、`biasWithBatch`、`batchX3`（3D 非连续）等边缘场景需逐一确认是否有现网用例，决定覆盖或显式不支持（tiling 拦截 + 报错/回落）。

## 5. 实施步骤建议

1. Tiling：新结构体 + 自研生成逻辑（ResetBase/GetRebalanceBlock/CalL1Tiling 等价实现）+ IsCapable 约束，host 侧先行、可用 tiling UT 独立验证。
2. Kernel：按 §3.2 分层自研（utils → policy → scheduler → mmad → kernel → 入口），mmad 的 scale/A16W8 最后攻关。
3. 入口 .cpp 切换 + 旧文件清理。
4. 验证（见 §6）。

## 6. 验证计划

1. UT：wqbmmv2 ASW 现有 UT 全量回归；新增 tiling UT 覆盖 ResetBase/GetRebalanceBlock/CalL1Tiling 等价逻辑。
2. 精度：A=fp16/W=int8 × {per-tensor, per-channel} scale × {有/无 bias} × {transA, transB} 组合，对齐 fp32 参考。
3. 性能：迁移前后 ASW 场景（典型 shape：大 K 小 M 的推理场景）对比，关注 L1 利用率与尾块负载均衡。
4. 广播/边缘场景：确认回落路径正确（方案 A 下广播不进 ASW）。

## 7. T0 前期调研结论（2026-08-19 确认）

1. **旧文件删除边界**：`weight_quant_batch_matmul_v2_kernel_util.h`（UpdateGlobalAddrHelper/SetL2CacheHintHelper）被 iterbatch kernel 复用，**保留**；仅 `weight_quant_batch_matmul_v2_asw_block.h`、`weight_quant_batch_matmul_v2_asw_custom_mmad.h` 为旧 ASW kernel 独占，随切换下线。
2. **antiquantOffset**：ASW 路径不消费（`UpdateGlobalAddrHelper` 只处理 scale；`checker_for_mmads8s4` 要求 antiquantOffset/quantScale/quantOffset 必须为空）。新 kernel 不实现 offset 路径，模板参数保留占位。
3. **广播兜底**：s8s4 平台仅注册 ITERBATCH(9)、ASW(10/11) 两个模板，iterbatch 只承接单侧单轴广播；**双侧/多轴广播当前由 ASW 兜底**——方案 A 实施后此类场景将无模板承接（tiling 失败），属已知能力收敛，需在发布说明中注明并回归确认。
4. **iterbatch 继承拆解**：`WeightQuantBatchMatmulV2IterbatchTiling` 继承 `WeightQuantBatchMatmulV2TilingASW` 并使用其 `tilingData_`(旧结构体)/`basicTiling_`/`InstantiateTilingData`/`SetBatchParams`/`SetDisableL2cache`/`GetShapeWithDataType`/`GetSizeWithDataType`/`CheckAntiQuantScale`/`CalL1TilingDepth` 及继承的 `DoLibApiTiling`/`PostTiling`/`GetWorkspaceSize`。ASW 类原地重写时，这些旧机制随 iterbatch 需要整体搬到 iterbatch 侧（iterbatch 改继承 `WeightQuantBatchMatmulV2Tiling`），iterbatch 行为保持 bit 级不变；旧 `WeightQuantBatchMatmulV2ASWTilingDataParams` 结构体保留（iterbatch kernel 仍消费）。
5. **本仓库曾有同方向尝试并已回退**（commit 3e8d24f1d 等，详见 `matmul/weight_quant_batch_matmul_v2/docs/weight_quant_batch_matmul_v2_asw_cmct_tiling_summary.md`）：当时复用公共 cmct 链路且 kernel 收敛为 batch==1 专用，后被整体回退。本次方案的差异：全自研不复用公共 cmct、保留多 batch（batch 相等）支持、tiling 结构对齐 bmm v3。
6. **构建环境**：CANN 位于 `/home/developer/Ascend/cann-9.0.0`，`build/` 已配置（ascend950/3510）；无 NPU 硬件，精度/性能验证需在有卡环境执行。

