# WeightQuantBatchMatmulV2 ASW-VC 模板任务拆解（A16W4 PerGroup，weight NZ 格式）

> 依据：`docs/WeightQuantBatchMatmulV2_ASW_VC_A16W4_PerGroup_Design.md`（下称设计文档）
> 任务编号 T1~T17，阶段 P0~P4；工作量为人日（估），供排期参考。

---

## 0. 里程碑总览

| 里程碑 | 内容 | 包含任务 | 出口标准 |
|---|---|---|---|
| **M1** 方案验证 | TSCM 寻址与 VF 写 L1 两个技术风险点闭环 | T1, T2 | 仿真验证通过，确定"VF 直写 L1"或"UB 中转"方案 |
| **M2** tiling 链路通 | host 侧完整，tiling 数据可正确下发 | T3~T9, T14 | tiling 单测通过；tiling key 与 kernel 实例一一对应 |
| **M3** 端到端跑通 | kernel 侧完整，算子可执行 | T10~T13 | 典型 shape 端到端运行不崩溃，输出形状正确 |
| **M4** 精度达标 | 功能/精度/回归全通过 | T15, T16 | ut/st 精度用例与既有路径回归全绿 |
| **M5** 性能达标 | 性能对比与调优 | T17 | 不低于 n_first（N_FIRST_BASIC_BLOCK）基线 |

```
T1,T2 (P0) ──┐
             ├──> T11 ──> T12 ──> T13 ──> T15 ──> T17
T3,T4 (P1) ──┤       ^                ^
             ├─> T8 ──┘────> T9 ──> T14
T5 (P2) ──> T6,T7 ──> T16          T10 ──^
```

---

## P0 方案验证（风险前置）

### T1 验证 TSCM 与 A1 地址空间一致性
- **内容**：编写最小仿真用例（npu_sim）：AIV 经 `TPosition::TSCM` 写入已知 pattern（含非零偏移），AIC 侧 `LoadData2D` 从 TSCM 读取，校验数据与偏移映射符合 L1 布局公式（设计文档 3.9）；确认 A 区（A1 寻址）与 B 区（TSCM 寻址）互不踩踏。
- **涉及文件**：仿真用例（临时，不入库）
- **依赖**：无
- **验收**：仿真读取数据与写入一致；若不一致，输出结论并调整 B 区寻址方案（如 AIC 侧统一 TSCM）
- **工作量**：2

### T2 验证 VF 直写 L1 的吞吐与 bank 冲突
- **内容**：micro-benchmark 对比两种 AIV 输出路径：① VF `DIST_NORM_B16` 直写 TSCM；② VF 写 UB（reg_base 的 pingpong 间隔布局）+ MTE3 搬 L1。度量反量化核内吞吐，确认是否需要启用备选两级方案。
- **涉及文件**：micro-benchmark（临时）
- **依赖**：无
- **验收**：给出两种路径的周期数对比与选型结论，回填设计文档 3.6.3/第 6 节
- **工作量**：2

---

## P1 基础定义（先行，无依赖）

### T3 新增 tiling data 结构
- **内容**：在 `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` 新增 `WeightQuantBatchMatmulV2ASWVCTilingDataParams`（设计文档 3.2：ASW Custom 全字段 + `groupSize` + 预留 `kAlignGroup`），保持 8 字节对齐，不改动现有 ASW 结构。
- **验收**：结构 sizeof 为 8 的倍数；host/device 两侧编译通过
- **工作量**：0.5

### T4 tiling key 宏与 selector
- **内容**：`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：
  1. 新增 `#define WQBMMV2_SUB_ALGO_ASW_VC 9`，加入 `SUB_ALGORITHM` 的 `ASCENDC_TPL_UINT_DECL` 值列表；
  2. `__CUBE_S8S4_S4S4__` 段新增 `ASCENDC_TPL_ARGS_SEL`（设计文档 3.4：MIX_AIC_1_1、ALGORITHM=VECTOR_ANTIQUANT、TRANS_A/B=0、ANTIQUANT_TYPE=PER_GROUP、QUANT_TYPE=NONE、IS_WEIGHT_NZ=1、HAS_BIAS={0,1}，绑定新 tiling struct）。
- **验收**：NZ 编译变体生成 2 个 kernel 实例（HAS_BIAS×1）；`ASCENDC_TPL_SEL` 展开无冲突
- **工作量**：1

---

## P2 Host 侧 tiling

### T5 checker 扩展
- **内容**：`weight_quant_batch_matmul_v2_checker_for_mmads8s4.cpp/.h` 按 weight dtype/format 分支（设计文档 3.1）：
  - `CheckDtype`：新增 INT4 weight + FP16 scale + y 仅 FP16 组合（原 INT8/UINT64 路径不动）；
  - `CheckAttr`：INT4 路径要求 groupSize>0、<kSize、32 对齐，且 transA/transB 均为 false；
  - `CheckInputShape`/`CheckShape`：放开 weight FRACTAL_NZ（storage 4D `[⌈N/16⌉, ⌈K/16⌉, 16, 16]`，m/n/k 取 origin shape）；DAV3510 不要求 k 整除 groupSize；
  - `CheckAntiQuantShape`：复用既有 PER_GROUP 推导（scale = `[ceil(k/gs), n]`）。
- **验收**：非法组合（带转置、y int8、offset 非空、groupSize 非法）全部拦截并报正确错误码；A16W8 原路径校验行为不变
- **工作量**：1

### T6 ASW tiling IsCapable 排除
- **内容**：`adaptive_sliding_window_tiling.h/.cpp` 增加 `IsCapable`：`bDtype == DT_INT4 || antiQuantType == PER_GROUP || bFormat == FRACTAL_NZ` 时返回 false。
- **依赖**：T5（配套放开后必须生效）
- **验收**：pergroup/int4/nz 场景不再生成 ASW 的 tiling key
- **工作量**：0.5

### T7 iterbatch tiling IsCapable 排除
- **内容**：同 T6，作用于 iterbatch tiling。
- **依赖**：T5
- **验收**：同 T6
- **工作量**：0.5

### T8 ASW-VC tiling 模板实现
- **内容**：新增 `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_asw_vc_tiling.h/.cpp`，类 `WeightQuantBatchMatmulV2TilingASWVC`（设计文档 3.3）：
  1. 独立实现 ASW 风格的 tiling 主体（`CalRebalanceBlock/CalBaseK/CalTailBasicBlock/CalL1Tiling/CalL1BufferNum/MapRunInfoToTiling/SetBatchParams/PostTiling/GetWorkspaceSize`），不继承 `WeightQuantBatchMatmulV2TilingASW`；
  2. 差异点：`CalBaseK` 的 `kC0B` 改 16（FP16 C0）；L1 预算去除 per-channel scale 预留；`CalL1Tiling` stepK 候选偏好 `kL1_ % groupSize == 0`（无满足候选放行）；`SetTilingData` 写入 `groupSize`；
  3. `IsCapable`：仅承接 INT4 + NZ + PER_GROUP + scale FP16 + 无转置；
  4. `GetTilingKey`：按设计文档 3.4 组合（`isWeightNz=true`）；
  5. `PostTiling`：`SetBlockDim(usedCoreNum)`（每 block 1 AIC + 2 AIV）。
- **依赖**：T3、T4
- **验收**：典型 shape（整块/尾块/多 batch）tiling 输出合法（L1 预算不超、baseK 满足 C0=16 对齐、NZ 尾块约束生效）
- **工作量**：3

### T9 registry 注册
- **内容**：`weight_quant_batch_matmul_v2_tiling_registry.cpp`：新增 `ASW_VC_PRIORITY = 10`；`supportMmadS8S4` 分支候选列表改为 `{ITERBATCH_PRIORITY, ASW_VC_PRIORITY, ASW_PRIORITY}`；tiling 模板注册（对齐 ASW 的 `REGISTER_TILING_TEMPLATE` 写法）。
- **依赖**：T8
- **验收**：pergroup 场景选中 ASW-VC；非 pergroup 场景仍选中原有模板（配合 T6/T7 验证）
- **工作量**：0.5

---

## P3 Kernel 侧

### T10 asw_block 增加 weight NZ 偏移分支
- **内容**：`op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h` 的 `CalcGMOffset` 增加 NZ 分支（设计文档 3.7 表格）：`offsetB` 按 n1 块粒度计算（`nOffset/16 * ⌈k/16⌉ * 256` int4 元素 + batch 偏移），供 AIV 使用；offsetA/offsetC/offsetBias 不变。注意不破坏 ASW（ND）路径的现有行为（按 bFormat 分支）。
- **验收**：ND 路径回归不变；NZ 偏移经单测核对（手工计算样例）
- **工作量**：1

### T11 AIV 侧反量化模块
- **内容**：在 `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_vc.h` 中新增反量化模块（设计文档 3.6）：
  1. **UB 布局**：`[ubWeightF16（FP16 staging）][ubWeightLowBit（int4 NZ 原文）][ubScale（FP16）][ubOffset（FP16，可选）]`，均按双 buffer 轮转（MTE2/V、MTE3/V 同步用 TEventID）；
  2. **GM→UB 搬运**：weight 按公式（设计文档 3.6.2）2D/循环 1D 搬 NZ 块条带；scale 用 `DataCopyPad2D` 搬 `[gLo,gHi)×[nLo,nHi)` 行段，行内 16 对齐；
  3. **scale 使用**：FP16 scale 搬运后直接供 VF 广播加载，无需类型转换；
  4. **VF 反量化** `AntiQuantInt4NzPergroupVf`：以 reg_base `AntiQuantComputeKNGroupWeightNz` 为蓝本（n1→group→128 元素三层循环，`DIST_UNPACK4_B8`/`CAST_S4_TO_F16_TRAIT`/`DIST_BLK` scale 广播/`DIST_NORM_B16` 存储），按 T2 结论选择直写 TSCM 或 UB 中转；输出布局 `n1*(kL1*16) + k*16 + n0`；
  5. **尾块置零**：K 尾块（curK%16≠0）与 N 尾块（singleN%16≠0）的部分 mask（ZEROING）置零，mask 值预生成于 UB（复用 `ubAntiQuantScaleMaskBuffer_` 机制）；
  6. **跨核同步封装**：`SetAivToAic/WaitAicToAiv`（CrossCoreFlag，SYNC_MODE4，flag id = l1BufId 0~3）；
  7. **AIV 主循环** `VecIterate`：kL1Iter/curK 序列与 AIC `Iterate` 完全一致，首轮 `l1BufNum_` 个 buffer 免等；按 `GetTaskRation()` 自适应：1:2 时 2 个 AIV 按 n1 块二分（`GetSubBlockIdx`），1:1 时单 AIV 处理整条带；
  8. **batch/滑窗对齐**：复用 `WeightQuantBmmAswBlock` 的 `UpdateBasicIndex/UpdateBlockParams` 序列。
- **依赖**：T1、T2（方案结论）、T3（groupSize 字段）
- **验收**：仿真单测：给定 int4 NZ + fp16 scale 输入，L1 B 区数据与参考反量化结果逐元素一致（含 K/N 尾块 pad 为 0）
- **工作量**：5

### T12 ASW-VC kernel 主体
- **内容**：新增 `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_vc.h`，模板 `<xType, wType, scaleType, biasType, yType, aTrans, bTrans, antiQuantType, hasAntiQuantOffset, quantType>`（设计文档 3.5/3.7），以 ASW kernel 为基底：
  1. `Init`：AIC 侧 `InitMmad` 改造——`dequantType=xType`、`C0_SIZE_DEQ=16`、`bL1BufElems_=CeilAlign(baseN,16)*kL1_`、`bL1_` 改 TSCM 声明、去除 `scaleL1_` 及相关 flag；AIV 侧初始化（调 T11 模块）；
  2. `Iterate`（AIC）：删 `CopyInB1`，在 `CopyInA1` 后增加 `WaitAivToAic(l1BufId)`；L1 buffer 释放处增加 `SetAicToAiv(l1BufId)`（A 区本地 flag 保留）；
  3. `CopyInB2`：`C0_SIZE_W` → `C0_SIZE_DEQ`，仅保留 bTrans=false 分支；
  4. `MmadCompute`：保持 `Mmad<half>`（F16×F16），`fixShiftVal=shiftValue_`；
  5. `CopyInBiasBt`：`fixShiftVal` 改 `FIX_SHIFT_VAL_LEN_A16W16(58) - shiftValue_`；
  6. `FixpipeOut`：删 per-channel scale 分支，`quantPre=NoQuant`，A16W16 fixShiftVal 无条件设置；
  7. `GetTensorC`：删 scale 搬运/释放，L0C 乒乓/unitflag 机制不变；
  8. `Process`：AIC 走原 `ComputeBasicOptiLoop/ComputeBmmOptiLoop`；AIV 走 `VecProcess`；`UpdateGlobalAddr` 按 AIV/AIC 分别设置（AIV：int4 weight + fp16 scale + L2 hint）；
  9. 构造/析构中 flag 配平（对齐 ASW 的 Set/Wait 配对，含 scale flag 删除后的调整）。
- **依赖**：T3、T10、T11
- **验收**：端到端仿真运行通过；典型 shape 输出与参考实现一致（进入 T15 精度细验）
- **工作量**：4

### T13 kernel 入口 dispatch
- **内容**：`op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`：
  1. 新增 `INVOKE_WEIGHT_QUANT_BMM_OP_ASWVC_IMPL` 宏（GET_TILING_DATA_WITH_STRUCT 绑定新 tiling struct，模板参数含 `float` scale dtype）；
  2. 在 `__CUBE_S8S4_S4S4__` 分支、**NZ 编译变体守卫**（`FORMAT_WEIGHT == FORMAT_FRACTAL_NZ`）下新增 dispatch（设计文档 3.5），实例化 `TRANS_A/B=false、PER_GROUP、无 offset、NONE`；
  3. 新 kernel 头文件 include 位置确认（NZ 变体可编译）。
- **依赖**：T4、T12
- **验收**：NZ+int4 编译变体构建通过，生成 2 个实例；tiling key 与实例对应关系经 profiling/日志确认
- **工作量**：1

---

## P4 测试与性能

### T14 tiling 单测
- **内容**：覆盖：整块/尾块（mTailCnt/nTailCnt 重切分）、多 batch、groupSize ∈ {32,64,128,非 2 幂}、`k % groupSize != 0`、`kL1_ % groupSize` 对齐偏好生效性、`IsValidWeightNzTailSplit` 约束、L1 预算不越界（含 bias 场景）。
- **依赖**：T8、T9
- **验收**：单测全绿；tiling 字段合法性断言（baseK 为 16 倍数、l1BufferNum∈{2,4} 等）
- **工作量**：2

### T15 功能/精度测试（ut/st）
- **内容**：设计文档第 7 节用例矩阵：HAS_BIAS {0,1}、多 batch（含广播）、n/k 尾块（非 16 对齐）、**weight NZ pad 区填随机垃圾**验证置零语义、groupSize 各档、参考实现 `y = x @ (int4→f16(w) * scale[f32→f64])`，容差 atol~1e-3 / rtol~1e-2（对齐仓内 pergroup 口径）。
- **依赖**：T13（全链路）
- **验收**：全部精度用例通过
- **工作量**：3

### T16 回归测试
- **内容**：A16W8 per-channel/per-tensor ASW 与 iterbatch 路径（ND）tiling key 不变、精度全量通过；n_first/reg_base 路径不受影响；确认 checker 放开后非 pergroup/ND 场景仍走原路径。
- **依赖**：T5、T6、T7
- **验收**：仓内既有 wqbmmv2 全量回归用例无新增失败
- **工作量**：1

### T17 性能测试与调优
- **内容**：典型 LLM shape（如 2048×4096×4096、groupSize=128、weight NZ）与 n_first（N_FIRST_BASIC_BLOCK）基线对比；profiling 确认：AIV/AIC 流水重叠（跨核 flag 无长等待）、VF 写 L1 无 bank 冲突退化、l1BufferNum=2/4 与 baseM/baseN 组合调优；必要时回填 tiling 启发式。
- **依赖**：T15
- **验收**：达到或超过基线；输出性能报告与调优结论
- **工作量**：3

---

## 任务依赖与并行建议

| 任务 | 依赖 | 可并行组 |
|---|---|---|
| T1, T2 | — | P0 内并行；与 P1/P2 并行 |
| T3, T4 | — | 并行 |
| T5 | — | 与 T3/T4 并行 |
| T6, T7 | T5 | 并行 |
| T8 | T3, T4 | 与 T5~T7 并行 |
| T9 | T8 | — |
| T10 | — | 与 P1/P2 并行 |
| T11 | T1, T2, T3 | **关键路径**，可与 T8 并行 |
| T12 | T3, T10, T11 | **关键路径** |
| T13 | T4, T12 | — |
| T14 | T8, T9 | 与 T11/T12 并行 |
| T15 | T13 | — |
| T16 | T5, T6, T7 | 可提前 |
| T17 | T15 | — |

**关键路径**：T1/T2 → T11 → T12 → T13 → T15 → T17（合计约 19 人日）。
**总量**：约 31.5 人日（单人）；双人并行（host 侧 / kernel 侧各一条线）可压缩至约 15~16 自然日。
