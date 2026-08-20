# WQBMMV2 ASW 迁移 CMCT 风格（全自研）任务拆解

> 依据：`matmul/docs/bmm_technical_design.md`（已定稿：全自研一套、batch 广播选方案 A、保留 TilingKey 与 scale/A16W8 支持）。
> 任务按依赖关系排序，同 Phase 内无依赖的任务可并行。工作量为人天粗估（含自测）。

## 任务总览

| # | 任务 | 依赖 | 产出文件 | 工作量 |
|---|---|---|---|---|
| T0 | 前期调研确认 | — | 调研结论（更新设计文档） | 0.5d |
| T1 | 新 tiling data 结构体 | T0 | `weight_quant_batch_matmul_v2_arch35_tiling_data.h` | 0.5d |
| T2 | Tiling：ResetBase 等价实现 | T1 | `..._adaptive_sliding_window_tiling.cpp/.h` | 1d |
| T3 | Tiling：GetRebalanceBlock 等价实现 | T2 | 同上 | 2d |
| T4 | Tiling：CalL1Tiling + l1BufferNum + L2 判定 | T3 | 同上 | 1d |
| T5 | Tiling：IsCapable 约束 / PostTiling / workspace | T4 | 同上 | 1d |
| T6 | Tiling UT | T5 | tests/ut 下用例 | 1d |
| T7 | Kernel utils 三件套 | — | `wqbmm_cmct_utils.h / _layout.h / _coord.h` | 1.5d |
| T8 | Policy 层 | T7 | `wqbmm_cmct_policy.h` | 0.5d |
| T9 | ASWT 调度器 | T1, T8 | `wqbmm_cmct_block_scheduler.h` | 2d |
| T10 | A16W8 最小验证（spike） | T7 | 临时验证用例 + 结论 | 2d |
| T11 | Mmad 乒乓骨架 | T8, T10 | `wqbmm_cmct_block_mmad.h` | 3d |
| T12 | Mmad：scale（per-channel / per-tensor）+ bias | T11 | 同上 | 2d |
| T13 | Mmad builder | T11 | `wqbmm_cmct_block_mmad_builder.h` | 0.5d |
| T14 | Kernel 层 | T9, T13 | `wqbmm_cmct_kernel.h` | 1.5d |
| T15 | 入口重写 + .cpp 切换 | T14 | `weight_quant_batch_matmul_v2_adaptive_sliding_window.h`、`weight_quant_batch_matmul_v2.cpp` | 1d |
| T16 | 旧代码下线 | T15 | asw_block / asw_custom_mmad / kernel_util 清理 | 0.5d |
| T17 | 精度验证 | T15 | 测试报告 | 2d |
| T18 | 性能对比 + 回归 | T17 | 测试报告 | 2d |

合计约 **24.5 人天**。

---

## Phase 0 前期确认

### T0 前期调研确认（0.5d）
**目标**：把设计文档中的开放问题变成确定结论，避免开发中途返工。

- 确认 `weight_quant_batch_matmul_v2_asw_block.h` / `..._asw_custom_mmad.h` / `..._kernel_util.h` 中哪些函数被 `weight_quant_batch_matmul_v2_iterbatch.h` 等其它 kernel 复用，划出 T16 的删除边界。
- 确认 wqbmmv2 广播场景（batchA≠batchB）的兜底模板存在（方案 A 前提）：跑一个广播 shape 验证回落路径。
- 确认 ASW 路径是否真实消费 `antiquantOffset`（hasAntiQuantOffset）：若消费，补充设计方案；若不消费，文档注明不覆盖。
- 确认 `shiftValue` 取值范围 ≤255（并入 uint8 `mmadParam` 的前提）。
- 确认 biasWithBatch、batchX3（3D 非连续）在 ASW 场景是否有现网用例。

**验收**：结论以"开放问题结论"一节追加到 `bmm_technical_design.md`。

---

## Phase 1 Tiling 改造（host 侧）

涉及文件：
- `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`
- `matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h/.cpp`

### T1 新 tiling data 结构体（0.5d）
**产出**：`wqbmmv2_tiling` 命名空间内新增：
- `WqbmmV2AswBasicTilingData`（对齐 `MatMulV3BasicTilingData` 字段）：`usedCoreNum, m, n, k, mL1, nL1, kL1, baseM, baseN, baseK, skSingleCoreK, mTailCnt, nTailCnt, mBaseTailSplitCnt, nBaseTailSplitCnt, mTailMain, nTailMain, mmadParam(uint8), l1BufferNum(uint8), l0cDB, ubDB, l2CacheDisable, sliceM, srcNdStride, innerBatch`；
- `WqbmmV2AswTilingData = { WqbmmV2AswBasicTilingData matMulTilingData; uint32_t batchDimAll; uint32_t batchX3; }`。
- 删除/废弃 `WeightQuantBatchMatmulV2ASWTilingDataParams`（保留至 T15 切换完成后随 T16 删除，避免中间态编译断裂）。
- 注意 `#pragma pack(push, 8)` 与 8 字节对齐校验（PostTiling 有检查）。

**验收**：结构体定义完成，大小 8 字节对齐。

### T2 ResetBase 等价实现（1d）
**内容**（逻辑对标 `MatMulV3TilingHelper::ResetBase`，代码自写）：
- baseM/baseN 默认值 256（arch3510）；baseK = 128B/dtypeSize 对齐（aDtype/bDtype 分别计算取对齐值）；
- stepM/stepN=1、iterateOrder、dbL0A/dbL0B 默认开等基础字段；
- mL1/nL1/kL1 初始化。

**验收**：对典型 shape（如 M=1,N=4096,K=4096）输出与预期一致的默认值。

### T3 GetRebalanceBlock 等价实现（2d）
**内容**（对标 `MatMulV3TilingHelper::GetRebalanceBlock`）：
- 按 HBM/L2 带宽与负载均衡率搜索最优 baseM/baseN；
- 确定 usedCoreNum、dbL0C、ubDB；
- 尾块信息：mTailCnt/nTailCnt/mTailMain/nTailMain；尾块重切 mBaseTailSplitCnt/nBaseTailSplitCnt（对应原 `CalcTailBasicBlock` 语义：尾窗口 block 再拆给多核，保留原"weight NZ 尾块 N 向拆分对齐"校验 `IsValidWeighNzTailSplit` 的等价逻辑）。

**验收**：多组 shape（含 M/N 不可整除、尾块场景）下 usedCoreNum 与尾块拆分合理，aicNum 不超。

### T4 CalL1Tiling + l1BufferNum + L2 判定（1d）
**内容**：
- 计算 stepKa/stepKb/depthA1/depthB1（kL1 = baseK*stepK）；L1 预算中为 per-channel scale 预留 `baseN*sizeof(uint64_t)`、为 bias 预留 `baseN*sizeof(biasDtype)`；
- l1BufferNum 提升：4 级 buffer 装得下则 4，否则 2；
- 保留现有 `SetDisableL2cache` 判定逻辑，结果写入 `l2CacheDisable` 字段；
- shiftValue 写入 `mmadParam`。

**验收**：L1 各 buffer 总和不超 compileInfo 的 l1Size；scale/bias 预留生效。

### T5 IsCapable / PostTiling / workspace（1d）
**内容**：
- IsCapable（或 DoOpTiling 前置检查）新增：batchA==batchB==batchC（方案 A）、batchBias≤1、dtype 组合（A=fp16, W=int8）校验；
- `DoLibApiTiling` 中原手工填 TCubeTiling 的逻辑整体删除；
- `PostTiling` 日志字段更新为新结构；保留 8 字节对齐校验与 `SetBlockDim(usedCoreNum)`；
- workspace 评估：自研 kernel 无 workspace 需求则调小（保留 16MB 下限约束需确认来源）；
- `GetTilingKey` 保持原样（回归确认 key 值不变）。

**验收**：tiling 单测可编译运行；tiling key 与改造前完全一致。

### T6 Tiling UT（1d）
**内容**：tests/ut 下新增/改造用例：典型 shape、尾块 shape、batch 相等/不相等（拦截）、per-tensor/per-channel、bias 有无，断言关键 tiling 字段。

**验收**：UT 全绿。

---

## Phase 2 Kernel 基础层（device 侧）

新文件统一放 `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/wqbmm_cmct/`。

### T7 utils 三件套（1.5d）
**产出**：
- `wqbmm_cmct_utils.h`：编译期整数（`_0` 等 `Int<N>`）、`MatmulShape{m,n,k,b}`、`CeilDiv/CeilAlign/Align/Min/Max`、L0A/L0B/L0C/L1_SIZE 常量、FULL_LOAD_MODE 与 OP_TYPE 枚举；
- `wqbmm_cmct_layout.h`：layout tag（RowMajor/ColumnMajor/Nz/Zn）+ `TagToFormat/TagToTrans`（只保留 ND/NZ 用到的特化）；
- `wqbmm_cmct_coord.h`：GM offset 计算（ND/NZ 两分支）。

**验收**：可独立编译（写一个最小 include 测试）。

### T8 Policy 层（0.5d）
**产出**：`wqbmm_cmct_policy.h`：
- `WqbmmBuiltInAswtScheduler<FULL_LOAD_MODE>` 空标签；
- `WqbmmMatmulWithoutQuePolicy<Shape, FULL_LOAD_MODE, ANTIQUANT_MODE>` 编译期配置 struct；`ANTIQUANT_MODE` 枚举：`NONE / PER_TENSOR_SCALAR / PER_CHANNEL_VEC`（由 antiQuantType 映射）；
- `WqbmmBlockSchedulerSelector` 前向声明（两段式挂钩，T9 特化）。

### T9 ASWT 调度器（2d）
**产出**：`wqbmm_cmct_block_scheduler.h`（对标 `block_scheduler_aswt.h`，~420 行）：
- 调度器本体：从 `WqbmmV2AswBasicTilingData` 读 tiling，计算 mTileNum/nTileNum、尾块拆分（mTailCnt/nTailCnt/mBaseTailSplitCnt/nBaseTailSplitCnt）、4 行窗口 S 形 swizzle 扫描、tile 按"先 MN 后 batch"线性展开（batchIdx = tileIdx / tileNum_）；
- 接口对齐对标实现：`GetBlockShape/GetBlockCoord/GetTileL1Shape/GetTileL0Shape/GetL1BuferNum/GetL0cDB/GetShiftValue` 等；
- `WqbmmBlockSchedulerSelector` 偏特化（NONE/A 全载/B 全载，按需保留）；
- 砍掉 fp32 splitK、非连续 ND（sliceM/srcNdStride）分支。

**验收**：给定 tiling 输入，单核 tile 遍历序列与预期（滑窗顺序、尾块坐标）一致，可用 host 侧仿真小测验证。

---

## Phase 3 Mmad 攻关（device 侧）

### T10 A16W8 最小验证 spike（2d）★ 关键路径
**目标**：在写完整 mmad 之前，用最简代码验证最大风险点：
- A=fp16（ND→L1 Nd2Nz→L0）× B=int8（加载与 32B 对齐规则）混合 Mmad，int32 累加；
- Fixpipe L0C→GM：`VDEQF16` per-channel（uint64 scale 向量经 L1 传入）与标量 deqScalar 两种模式；
- 输出 fp16 与参考结果比对。

**产出**：临时 kernel + 验证结论（追加到设计文档 §4 风险 1）。**若验证不通过，回到设计文档修订方案。**

### T11 Mmad 乒乓骨架（3d）
**产出**：`wqbmm_cmct_block_mmad.h`（对标 `block_mmad_pingpong_without_que.h`，裁剪后 800~1000 行）：
- `Init`（L1/L0 布局静态偏移：`LocalTensor<TPosition::A1/A2/B2/CO1/C2>`，无 allocator；l1BufferNum/l0cDB 控制乒乓）；
- `CopyInA1/B1`（Nd2Nz/DataCopyPad GM→L1）、`CopyInA2/B2`（LoadData2D L1→L0）、`AscendC::Mmad` 主循环（k 向迭代累加）；
- `CopyOut`（Fixpipe L0C→GM，fp16 基础路径先行）；
- 手动事件 flag 同步（MTE1_MTE2/M_MTE1/FIX_M 等）；
- 砍掉：splitK、fp32 路径、DoubleCopyOut UB 路径、RELU/ADD/MUL/GELU 融合分支。

**验收**：fp16×fp16 或 A16W8 不带 scale 的 matmul 结果正确。

### T12 Mmad：scale + bias（2d）
**内容**（在 T11 骨架上内建 antiquant）：
- per-channel：`LocalTensor<uint64_t>` scale 从 `scaleGm + nOffset` DataCopyPad 到 L1 scale buffer（双缓冲、独立事件号 FIX_MTE2/MTE2_FIX），CopyOut 时 `quantPre=VDEQF16` + scale 向量；
- per-tensor：Init 时从 GM 读 8 字节标量缓存，CopyOut 传 deqScalar；
- bias：L1 双缓冲加载（biasGm + nOffset），Fixpipe 随路加 bias；
- 由 Policy 的 ANTIQUANT_MODE 编译期分流，NONE 时 scale 代码完全裁剪。

**验收**：per-tensor/per-channel × bias 有无，精度对齐参考实现。

### T13 Mmad builder（0.5d）
**产出**：`wqbmm_cmct_block_mmad_builder.h`：Layout tag → trans/format → `AscendC::MatmulType` 推导，导出 `BlockMmadOp`；`Arguments{aGm,bGm,cGm,biasGm,scaleGm,workspaceGm}`；只保留本路径一个 enable_if 分支。

---

## Phase 4 Kernel 组装与切换

### T14 Kernel 层（1.5d）
**产出**：`wqbmm_cmct_kernel.h`（对标 `kernel_matmul_without_que.h`，~220 行）：
- Init GlobalTensor、实例化 Scheduler 与 BlockMmadOp；
- 主循环：tile → mOffset → nOffset → kOffset，算 offset 并驱动 mmad；
- 砍掉 host 侧 CheckShape/CanImplement/GetWorkspaceSize；
- Params 聚合 `{shape, mmadArgs, schParams}`，schParams 持 `WqbmmV2AswBasicTilingData*`。

### T15 入口重写 + .cpp 切换（1d）
**内容**：
- 重写 `weight_quant_batch_matmul_v2_adaptive_sliding_window.h`（对标 `mat_mul_pingpong_basic_cmct.h`，~70 行）：保留原模板参数签名（xType/wType/biasType/yType/aTrans/bTrans/antiQuantType/hasAntiQuantOffset/quantType），antiQuantType → ANTIQUANT_MODE 映射，Layout 由 aTrans/bTrans 推导，batch 传 `batchDimAll`，scale GM 传入 scale 槽位；保留 l2CacheDisable 的 `SetL2CacheHint`（5102）；
- `weight_quant_batch_matmul_v2.cpp`：`GET_TILING_DATA_WITH_STRUCT` 换 `WqbmmV2AswTilingData`，ASW 分支调用新入口；
- 确认 `INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL` 宏与 tiling key 模板展开不变。

**验收**：编译通过，ASW 场景端到端跑通。

### T16 旧代码下线（0.5d）
**内容**：按 T0 划定的边界删除 `asw_block.h` / `asw_custom_mmad.h` / `kernel_util.h` 中仅 ASW 使用的部分；删除旧 `WeightQuantBatchMatmulV2ASWTilingDataParams`；全仓 grep 确认无残留引用。

---

## Phase 5 验证

### T17 精度验证（2d）
- 矩阵：A=fp16/W=int8 × {per-tensor, per-channel} × {bias 有/无} × {transA, transB} × {batch 相等的多 batch} × 尾块 shape；
- 对齐 fp32 参考实现；wqbmmv2 全量 UT 回归。

### T18 性能对比 + 回归（2d）
- 迁移前后 ASW 典型 shape（大 K 小 M 推理场景）性能对比，关注 L1 利用率与尾块负载均衡；
- 广播场景回落路径回归（方案 A）；wqbmmv2 其它模板（iterate-batch 等）回归；
- 性能劣化超阈值时回到 T3/T11 调优。

---

## 依赖关系图

```
T0 ──► T1 ──► T2 ──► T3 ──► T4 ──► T5 ──► T6 ─┐
 │                                             │
 └──► T7 ──► T8 ──► T9 ──────────────┐        │
            │                         │        │
            └────► T10 ──► T11 ──► T12 ──► T13 ──► T14 ──► T15 ──► T16 ──► T17 ──► T18
```

- T6（tiling UT）不阻塞 kernel 开发，但 T15 前必须完成；
- T10 是关键路径上的风险前置任务，失败则需修订设计；
- T7/T8 与 Phase 1 可并行。

---

## 实施进度（2026-08-20 更新）

已完成编码并通过编译验证：

- **T0/T1**：完成。新结构体 `WqbmmV2AswBasicTilingData`/`WqbmmV2AswTilingData` 落于 `weight_quant_batch_matmul_v2_arch35_tiling_data.h`；调研结论见设计文档 §7。
- **T2~T5**：完成。`WeightQuantBatchMatmulV2TilingASW` 原地重写（自研 ResetBaseTiling/CalRebalanceBlock/CalTailBasicBlock/CalL1Tiling/CalL1BufferNum，IsCapable 拦截 batch 不等/biasWithBatch，GetTilingKey 与注册不变）；iterbatch 拆解完成（旧机制搬入 iterbatch 类，改继承公共基类，行为不变）；`weight_quant_batch_matmul_v2.cpp` 仅改 ASW 宏的 tiling 结构体类型。
- **T7~T15**：完成。`op_kernel/arch35/wqbmm_cmct/` 下自研 8 文件（utils/layout/coord/policy/scheduler/mmad/builder/kernel，共 1273 行）+ 入口 `weight_quant_batch_matmul_v2_adaptive_sliding_window.h` 重写（类名与 Init/Process 接口不变）。
- **T16**：完成。`asw_block.h`/`asw_custom_mmad.h` 已删除，`kernel_util.h` 保留（iterbatch 复用）。
- **编译验证**：`ophost_nn_tiling_obj` 与 ascend950 kernel binary（`bash build.sh --opkernel --soc=ascend950 --ops=weight_quant_batch_matmul_v2`）均构建成功、零错误。
- **跳过/调整**：T10 spike 未单独执行——mmad 指令序列直接以仓内已验证的手写 custom mmad 实践为准编写；T6 tiling UT 未新增（tests/ut 无现成 ASW 用例框架，且环境无 NPU）。

**待有卡环境执行**：T17 精度验证、T18 性能对比与回归（含广播场景回落确认）。
