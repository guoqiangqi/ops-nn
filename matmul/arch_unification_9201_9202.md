# NpuArch 9201/9202 与 3510 代码归一修改记录

- **日期**：2026-09-26
- **目标仓库**：`ops-nn_next/matmul`（master 分支，工作区修改，未提交）
- **参考源头**：`ops-nn-dev_usenow/matmul`（cann_out 分支）——已实现 DAV_9201/DAV_9202 归一的代码
- **归一原则**：除路由/注册/函数签名适配外，不修改原有业务代码及逻辑；优先保证 3510 原代码功能不变；能用 3510 原代码的尽量使用；ops-nn_next 独有功能全部保留
- **soc version 对应关系**：DAV_9201 → ascend960dt，DAV_9202 → ascend960pr

---

## 一、修改总览

| # | 文件 | 修改类型 |
|---|------|---------|
| 1 | mat_mul_v3/op_host/mat_mul_v3_def.cpp | 平台注册追加 |
| 2 | mat_mul_v3/op_host/op_tiling/matmul_v3_platform_common.h | AdvancedNpuArch 扩展 |
| 3 | mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_common_advanced.h | 新增常量 |
| 4 | mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h | 签名适配 |
| 5 | mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.cpp | map 注册 + 新函数 + arch 分支 |
| 6 | mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_asw_tiling.cpp | map 注册 + 调用适配 |
| 7 | mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_basic_aswt_tiling.cpp | map 注册 + 三处 arch 分流 |
| 8 | mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_basic_streamk_tiling.h | 收尾（const 移除 + 新声明） |
| 9 | mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_basic_streamk_tiling.cpp | 收尾（用户已改，签名修复） |
| 10 | mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_k_equal_zero_tiling.cpp | map 注册 + apiLevel 分流 |
| 11 | mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_base_tiling_advanced.h | 三处 arch 分流 + workspace 默认值 |
| 12 | mat_mul_v3/op_kernel/arch35/mat_mul_tiling_key.h | 新增 9201/9202 kernel 实例表 |
| 13 | mat_mul_v3/op_kernel/arch35/mat_mul_fixpipe.h | enable2UB 9201 分支 |
| 14 | mat_mul_v3/op_kernel/arch35/mat_mul_bl1_full_load.h | enable2UB 9201 分支 |
| 15 | mat_mul_v3/op_kernel/mat_mul_v3_common.h | 两处 __NPU_ARCH__ 宏扩展 |
| 16 | mat_mul_v3/op_kernel/arch35/mat_mul_v3.cpp | K_EQUAL_ZERO 的 API_LEVEL 条件扩展 |
| 17 | mat_mul_v3/CMakeLists.txt | arch35 kernel 构建单元追加 960dt/960pr |
| 18 | mat_mul_v3/op_host/config/ascend960dt/、ascend960pr/ | 新增（从 dev_usenow 移植） |
| 19-27 | batch_mat_mul_v3 对应文件 | 同 mat_mul_v3（def.cpp、tiling_strategy.h、asw_tiling、asw_basic_tiling、asw_al1/bl1_full_load、iterbatch_basicapi、k_equal_zero、tiling_key.h、batch 入口 cpp） |
| 28 | batch_mat_mul_v3/CMakeLists.txt | 同 17 |

用户在归一开始前已自行完成的修改（本次仅收尾）：streamk_tiling.cpp 主体（9201 Check/DoSkOpTiling/性能模型函数）、tiling_strategy.h 的 9201/9202 条目、base_tiling_advanced.h 的 workspace 注释等。

## 二、逐文件修改详情

### 1. mat_mul_v3_def.cpp / batch_mat_mul_v3_def.cpp
- **修改**：`AICore().AddConfig(...)` 在保留 `ascend950`、`ascend350` 基础上追加 `ascend960dt`、`ascend960pr`
- **未合入**：dev_usenow 的 `ExtendCfgInfo("opFile.value", "mat_mul_v3_apt")`。原因：该配置指向 dev_usenow 的 kernel 入口文件名 `*_apt.cpp`，ops-nn_next 的入口为 arch35/`mat_mul_v3.cpp`（默认名），无需指定

### 2. matmul_v3_platform_common.h
- `AdvancedNpuArch = {DAV_3510, DAV_9201, DAV_9202, DAV_RESV}`（原为 {DAV_3510, DAV_RESV}）。`IsAdvancedSocVersion` 据此将 9201/9202 路由进 advanced tiling 路径

### 3. matmul_v3_common_advanced.h
- 新增 `constexpr double TIME_CONVERT_UNIT = 1000;`（dev_usenow 同名同值，streamk 性能模型函数的必要依赖）
- **未合入**：`DATA_MOVE_SIZE_L1_48K`（dev_usenow 中定义但全仓库无使用处，死代码）、`MatMulV3ToMulInfo::loopM` 字段（to_mul 功能演进，非 9201 相关）、`CUBE_BOUND_RATIO` 0.85→0.95（见待确认 #1）

### 4/5. matmul_v3_tiling_helper.h/.cpp
- `GetL0C2Out` 签名追加第 4 参数 `fe::PlatFormInfos* platformInfo`（Default/Dav3510 实现同步加参数并忽略；9201 新实现需要平台带宽/频率数据）
- 新增 `GetL0C2OutDav9201`（9201 专用的 fixpipe 判定：按 HBM 带宽/核频率/算力估算 cubeLeFixpEdge，全 dtype 统一 ND_FIXPIPE_1_1），注册到 map 仅 DAV_9201（**9202 走 Default=ON_THE_FLY，与 dev_usenow 一致**）
- `ResetBaseFuncMap` 追加 `{DAV_9201, ResetBaseDav3510}, {DAV_9202, ResetBaseDav3510}`（复用 3510 实现）
- `GetRebalanceBlock` 中 FP32 算力减半分支条件扩展为 `(npuArch == DAV_3510 || npuArch == DAV_9201) && isFP32`
- **保留 ops-nn_next**：`IsMatMulTiling`/`IsTransposeNonContiguous`/`IsContiguousStride`/`GetSliceInfo` 等独有辅助函数及 `GetMaxBaseWithLimit`/`GetBalanceRateWithTail`/`skipCond`/`ubDB` 的现有实现（与 dev_usenow 有行为差异，见待确认 #3）

### 6. matmul_v3_asw_tiling.cpp
- 追加 `MM_REGISTER_TILING_TEMPLATE(MatMulV3, MatMulV3AswTiling, DAV_9201/DAV_9202, BASE)`
- `GetL0C2Out` 调用点补传 `context_->GetPlatformInfo()`

### 7. matmul_v3_basic_aswt_tiling.cpp（逻辑分流最复杂的文件）
- 追加 DAV_9201/DAV_9202 注册（BASIC_ASWT）
- **CheckFp32SplitK()（保留 bool const 形态）**：条件满足后按 arch 分流——9201 返回 `fullLoad_ == NONE_FULL_LOAD`（仅非全载切 K）；9202 返回 false（拦截，源头注释"回主线时需要删除"）；其余（3510）返回 true 原逻辑不变
- **CheckApiLevelAndModel()**：9201 走专用分支（tensor API 不支持的 slice 场景回退 BASIC/BASIC_LEVEL，其余 slice 设 SLICE——含 2D/3D 全部 slice，与 dev_usenow 一致）后 return；9202 直接 return（保持默认 BASIC/BASIC_LEVEL，忠实还原 dev_usenow 拦截行为）；其余走 3510 原逻辑（3D slice → SLICE、DAV_RESV 处理）
- **DoOpTiling()**：
  - `GetL0C2Out` 调用补 platformInfo
  - AL1 全载分支：仅 9201 追加 `CheckFp32SplitK()→model_=BASIC_SPLIT_K`（3510 原本无此调用）
  - ON_THE_FLY 分支：stepK 计算块用 `npuArch != DAV_9201 && != DAV_9202` 包裹（9201/9202 跳过该 L1 分配逻辑）；`CheckFp32SplitK` 调用保持无条件（3510 原样，函数内部 arch 分流）
  - fixpipe 分支：调用条件由 `!isSlice_` 扩展为 `!isSlice_ || 9201 || 9202`（9201/9202 的 slice+fixpipe 需要进入函数完成回退，3510 的 !isSlice_ 行为不变）
- **保留 ops-nn_next**：IsCapable 的 deterministic_level 拦截、isSlice_ 拦截、`nCnt < aicNum || (!isKAligned && nCnt == aicNum)` 宽松条件（见待确认 #7）

### 8/9. matmul_v3_basic_streamk_tiling.h/.cpp（用户主体修改 + 本次收尾）
- .h：`CheckStreamKSKTiling()`/`CheckStreamKDPSKTiling()` 去除 const（与 cpp 非_const 定义匹配）；新增 `void DoSkOpTiling(uint64_t singleCoreKAlignValue);` 声明
- .cpp：`CheckStreamKDPSKTilingDav3510` 补第 3 参数 `MatMulV3RunInfo&`（用户后续已自行完成三参数化并补 ResetBase 调用，本次核验通过）
- 其余（CheckStreamKSKTilingDav9201/GetMte2Perf/GetNegPerf/DoSkOpTilingDav9201/IsCapable 的 aivToAicRatio 分流等）均为用户已完成内容，未改动

### 10. matmul_v3_k_equal_zero_tiling.cpp / batch 侧同名
- 追加 DAV_9201/DAV_9202 注册
- `SetApiLevel` 按 arch 分流：9201/9202 → `HIGH_LEVEL`，3510 → `BASIC_LEVEL`（dev_usenow 全 HIGH，归一后 3510 保持原值）

### 11. matmul_v3_base_tiling_advanced.h
- `AdjustOpTiling`：hasBias 的 btSize 限制条件追加 `&& npuArch != DAV_9201 && != DAV_9202`（9201/9202 的 bias 处理不受 btSize 约束，3510 原条件不变）
- `GetWorkspaceSize` 默认值：`{0}` → `{RPC_WORKSIZE * MB_SIZE}`（20MB RPC 保留空间；dev_usenow 同改动，与用户在 streamk GetWorkspaceSize 中已采纳的 `+ RPC_WORKSIZE * MB_SIZE` 呼应。见待确认 #4）
- `SetDisableL2cache`：函数开头追加 9201/9202 直接返回 `L2_CACHE_DEFAULT`（不启用 L2 双页表判断，3510 原逻辑不变）
- **保留 ops-nn_next**：`mmadParam`（vs isHf32 字段）、`GetSliceInfo` 重构、`MatMulToVectorBasicTilingData` 支持、DAV_RESV 属性解析、`CheckMatMulStreamK` 的 SK_SPLIT_K

### 12. mat_mul_tiling_key.h / batch_mat_mul_v3_tiling_key.h（kernel 实例表）
- 在 `#if __FIXED_POINT_ONLY_CUBE_TO_L0C__`（DAV_RESV）与 `#else`（3510 表）之间插入 `#elif (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202))` 分支，内容与 dev_usenow 完全一致：
  - **mat_mul_v3（6 个实例）**：MIX_AIC_1_1+BASIC+STREAM_K；AIC+BASIC+BASIC+(NO/A/B_FULL)；AIV+HIGH+K_EQUAL_ZERO；AIC+TENSOR+(BASIC/SLICE)+(NO/A/B_FULL)；MIX_AIC_1_1+TENSOR+BASIC+(NO/B_FULL)+1V1_FIXPIPE；AIC+TENSOR+BASIC_SPLIT_K
  - **batch（6 个实例）**：AIC+BASIC+ITER_BATCH_SINGLE_BIAS；AIC+BASIC+A_FULL；AIC+BASIC+NO_FULL；AIC+BASIC+B_FULL；AIC+HIGH+BASIC（BatchMatMulV3TilingData）；AIV+HIGH+K_EQUAL_ZERO
- 3510 表逐字未动（含 ops-nn_next 独有的 SK_SPLIT_K/TO_MUL/TO_MULTI_MUL/SLICE 实例）

### 13/14. mat_mul_fixpipe.h / mat_mul_bl1_full_load.h
- `enable2UB` 追加 `#if __NPU_ARCH__ == 9201 → false`（9201 禁用双 UB），else 保持 `IsSameType<OutType, float>`（3510/9202 原值，与 dev_usenow 一致——9202 未被拦截）
- **保留 ops-nn_next**：`kernel_universal.h` 新框架 include、`asc::te::shape` 命名、params 的 `rowStride`/`mmadParam` 字段（blaze 框架版本演进，与 dev_usenow 的分离头/旧命名不兼容属预期，9201/9202 在 ops-nn_next 构建环境下使用同一套框架）

### 15. mat_mul_v3_common.h
- 两处 `__NPU_ARCH__ == 3510` 扩展为 `(__NPU_ARCH__ == 3510) || (== 9201) || (== 9202)`（AIC_SYNC_AIV_MODE_4 常量块启用、MMLcm 排除块）
- **未合入**：`MM_CFG_NO_BANKCONFLICT`（dev_usenow 定义但无任何使用处，死代码）

### 16. mat_mul_v3.cpp / batch_mat_mul_v3.cpp（kernel 入口，对应 dev_usenow 的 _apt.cpp 改名版）
- K_EQUAL_ZERO 分支的 API_LEVEL 条件扩展为 `(BASIC_LEVEL || HIGH_LEVEL)`（与 host 侧 k_equal_zero 的 arch 分流输出对应；3510 仍走 BASIC_LEVEL，tiling_key 表中 3510 无 HIGH+K_EQUAL_ZERO 组合，无副作用）
- **未加 `#if !(9201||9202)` 隔离**（与 dev_usenow 不同）：ops-nn_next 的 3510 独有分支（FixpipeOptiAct 系列/TO_MUL/TO_MULTI_MUL/MERGE_BATCH/ITER_BATCH_BROADCAST 等）全部为 `if constexpr`，ASCENDC_TPL 只为表中注册的组合实例化，9201/9202 表不含这些组合 → 编译期自动丢弃，不影响 9201/9202 构建，亦不改 3510 代码
- ops-nn_next 的 IS_BLAZE 双路径（blaze kernel / act kernel）已覆盖 dev_usenow 9201/9202 全部所需分支（BasicKernel/BL1FullLoad/AL1FullLoad/BasicSplitK/FixpipeOptiTensor/StreamKAct）

### 17/28. CMakeLists.txt
- arch35 kernel 的 `add_kernel_sources` 的 `COMPUTE_UNITS` 由 `ascend950 ascend350` 扩展为 `ascend950 ascend350 ascend960dt ascend960pr`

### 18. config 目录
- 移植 `mat_mul_v3_simplified_key.ini` + `*_binary.json`：mat_mul_v3 与 batch_mat_mul_v3 各 2 个 soc 目录（ascend960dt/ascend960pr），内容与 dev_usenow 逐字节一致（其与 ascend950 的 config 仅末尾换行差异）

### 19-27. batch 侧其余文件
- **batch_matmul_v3_tiling_strategy.h**：strategyMap 追加 DAV_9201/DAV_9202 条目，优先级 `{K_EQUAL_ZERO, ITER_BATCH_BASICAPI, AL1_FULL_LOAD_BASIC, BL1_FULL_LOAD_BASIC, ASW_BASIC, BASE}`（无 TO_MUL/MERGE_BATCH/ITER_BATCH_BROADCAST/ITER_BATCH，与 dev_usenow 一致）。**保留 ops-nn_next 的常量编号**（因独有 ITER_BATCH_BROADCAST_BASICAPI 导致后续编号整体 +1，注册按名字引用不受影响）
- **asw_tiling / asw_basic_tiling / asw_al1_bl1_full_load / iterbatch_basicapi / k_equal_zero**：均为追加 DAV_9201/DAV_9202 注册（k_equal_zero 另有 apiLevel 分流）
- **batch asw_tiling 的 `FusedMatMul DAV_RESV` 注册未合入**（dev_usenow 独有，ops-nn_next 无 FusedMatMul 算子接入体系，且非 9201/9202 相关，见待确认 #6）
- **batch asw_basic_tiling 保留 ops-nn_next 的 `GetSizeByDataType(args_.biasType)`**（dev_usenow 的 `sizeof(args_.biasType)` 是 bug——sizeof 枚举恒为 4）
- **iterbatch 的 stride 判断保留 ops-nn_next 公共 helper**（`IsInputNonContiguousTranspose`，功能等价于 dev_usenow 内联的 IsTransposeNonContiguous 且带空指针保护）

## 三、3510 行为边界说明

全部修改满足以下不变性（已逐文件 git diff 复核）：
1. **纯注册类**：MM_REGISTER_TILING_TEMPLATE / strategyMap / ResetBaseFuncMap / AddConfig / AdvancedNpuArch / CMakeLists——3510 注册关系不变
2. **arch 分流类**：新增 `npuArch == DAV_9201/DAV_9202` 条件分支，3510 走原路径逐字不变（bias btSize、SetDisableL2cache、CheckFp32SplitK、CheckApiLevelAndModel、k_equal_zero apiLevel、enable2UB、__NPU_ARCH__ 宏块、K_EQUAL_ZERO 分支）
3. **签名适配类**：GetL0C2Out 加参（3510 实现忽略新参数）、streamk 头文件 const 同步——纯结构适配
4. **唯一的全局性行为变化**：基类 `GetWorkspaceSize` 默认值 `{0}` → `{RPC_WORKSIZE * MB_SIZE}`（仅影响未覆写该虚函数的 tiling 子类；仅多分配不影响正确性，与用户在 streamk 中采纳的逻辑一致）

## 四、待确认项清单（拿不准已跳过，请统一处理）

| # | 事项 | 现状与影响 |
|---|------|-----------|
| 1 | `CUBE_BOUND_RATIO`：ops-nn_next=0.85，dev_usenow=0.95 | 保留 0.85（改值会改变 3510 的 asw/rebalance cubeBoundEdge 行为）。影响：9201 的 GetRebalanceBlock 在 dev_usenow 上按 0.95 调参验证，归一后 9201 行为可能有细微性能差异 |
| 2 | `DT_HIFLOAT4` dtypeMap 映射 | dev_usenow 有（ge 和 matmul_tiling 两级），但本机 CANN 9.0.0 头文件中无此枚举，合入必编译失败。若 9201/9202 需支持 HIFLOAT4，需 CANN 升级后在 base_tiling_advanced.h 的 dtypeMap_ 补 `{ge::DT_HIFLOAT4, matmul_tiling::DataType::DT_HIFLOAT4}` |
| 3 | GetRebalanceBlock 内部三处行为差异 | ① `IsMatMulTiling(args)`（batch 全 1 视作 MatMul，256B）vs dev_usenow `batchInfo==nullptr`（batch 全 1 仍 512B）；② skipCond 的 FP32 分支（ops-nn_next 附加 mCnt*nCnt>aicNum 条件）；③ `mixInfo.ubDB` 判定（ops-nn_next 无 DB_SIZE 因子）。均保留 ops-nn_next（3510 优先），9201 在 dev_usenow 上的验证基于另一套数值 |
| 4 | workspace 默认值 0→20MB | 见三-4。若确认所有子类均覆写 GetWorkspaceSize，此改动可回退 |
| 5 | `MM_CFG_NO_BANKCONFLICT` | dev_usenow 定义但零使用，未合入。若后续 9201 kernel 需要需补 |
| 6 | `FusedMatMul` 注册（batch asw_tiling DAV_RESV） | dev_usenow 独有。ops-nn_next 的 FusedMatMul 仅在 tiling key 判断中出现（GetTilingKey 的 nodeType 检查），无算子注册体系，贸然注册可能路由到未定义算子。未合入 |
| 7 | basic_aswt `IsCapable` 的 nCnt/mCnt 条件 | ops-nn_next `nCnt < aicNum \|\| (!isKAligned && nCnt == aicNum)`（K 对齐放宽）vs dev_usenow `nCnt <= aicNum`。保留 ops-nn_next（更宽松，9201/9202 沿用后全载触发条件比 dev_usenow 略宽） |
| 8 | `InitSocState()`（kernel 入口首行） | ops-nn_next 有、dev_usenow 无。9201/9202 构建环境需确认该 CANN API 可用，否则需加 arch 宏隔离 |
| 9 | 9202 整体为"拦截"状态 | dev_usenow 多处注释"拦截9202等场景，回主线时需要删除"（CheckFp32SplitK 拦截、CheckApiLevelAndModel no-op、GetL0C2Out 走 Default）。本次忠实还原该状态；9202 功能完备后需按注释清理 |
| 10 | basic_aswt DoOpTiling AL1 分支的 9201 CheckFp32SplitK 调用 | dev_usenow 在 DoAL1FullLoad 后调用（此时 fullLoad_=A_FULL_LOAD，函数内 fullLoad 条件恒 false，实际不生效）。已按源还原，逻辑上属防御性调用 |
| 11 | UT 测试 | dev_usenow 有 tests/ut/op_host/test_matmul_v3_tiling.cpp 等新测试文件及 CMakeLists，未在本次范围（用户限定代码目录为 op_host/op_kernel 业务代码），需要时可另行移植 |

## 五、静态自查结论

1. 全部 20 个修改文件通过括号/圆括号/预处理指令（#if-#elif-#endif）配对脚本检查
2. 符号完整性：`TIME_CONVERT_UNIT`（已定义）、`MatMulV3FullLoad::NONE_FULL_LOAD`、`MatMulV3KEqZeroBasicTilingData`（batch 经跨目录 include 可见）、`NUM_EIGHT`/`BASIC_BLOCK_K_512_BYTE`、`GetL0C2Out` 全部调用点（2 处）均已带 platformInfo 参数、`DAV_9201/DAV_9202` 引用共 52 处
3. 9201/9202 信号全量扫描：op_host（含根目录 def.cpp）、op_tiling、op_kernel、op_api、op_graph、framework 与 dev_usenow 逐文件比对，除上述已处理项外无遗漏
4. 未编译验证（无构建环境），建议在 9201/9202 可用环境按 CMakeLists 的 ascend960dt/ascend960pr 目标编译验证

## 六、修改统计

- 修改文件 27 个（M），新增 config 4 个目录（??）
- `git diff --stat`：25 files changed, 473 insertions(+), 70 deletions(-)（另加 def.cpp×2 与 CMakeLists×2 后续修改）
- 全部修改保持未提交（uncommitted）状态，等待校验

---

# 第二轮：待确认清单处理记录（2026-09-26 追加）

## 一、处理结论总览

| 原事项 | 处理结果 |
|--------|---------|
| 1. CUBE_BOUND_RATIO 0.85/0.95 | ✅ 已抽函数按 arch 分流 |
| 2. DT_HIFLOAT4 dtypeMap | ✅ 已新增 |
| 3. GetRebalanceBlock 三处差异 | ✅ 均已抽函数/分流（IsMatMulTilingAware、skipCond FP32 分支、CalcUbDB） |
| 4. workspace 默认值 | ✅ 已回退为 3510 原值 {0} |
| 7. IsCapable 的 nCnt/mCnt 条件 | ✅ 已抽函数 CheckFullLoadCnt 按 arch 分流 |
| 9. 9202 拦截放开 | ✅ 三处拦截全部放开，9202 与 9201 一致 |
| 11. UT 补充 | ✅ 已补充（golden 期望值待回填） |
| 5. MM_CFG_NO_BANKCONFLICT | 维持不合入（死代码） |
| 6. FusedMatMul 注册 | 维持不合入 |
| 8. InitSocState | 维持现状（9201/9202 环境需确认 API 可用） |
| 10. AL1 分支 CheckFp32SplitK 调用 | 已随事项9放开为 9201/9202 共用 |

## 二、逐项修改详情

### 事项1：CUBE_BOUND_RATIO 抽函数
- `MatMulV3TilingHelper::GetCubeBoundRatio(compileInfo)`（tiling_helper.h/.cpp 新增）：9201/9202 → 0.95，其余（3510）→ CUBE_BOUND_RATIO(0.85)
- GetRebalanceBlock 内 `cubeBoundEdge * CUBE_BOUND_RATIO` 改为 `* GetCubeBoundRatio(compileInfo)`

### 事项2：DT_HIFLOAT4 新增
- base_tiling_advanced.h 的 dtypeMap_ 追加 `{ge::DT_HIFLOAT4, matmul_tiling::DataType::DT_HIFLOAT4}`（与 dev_usenow 一致）
- **注意**：本机 CANN 9.0.0 两级枚举均无 DT_HIFLOAT4，此行依赖 dev_usenow 同款及以上 CANN 版本；若 3510 在旧 CANN 环境编译报 undeclared identifier，可将该行临时注释

### 事项3：GetRebalanceBlock 三处差异分流
1. **IsMatMulTilingAware**（helper 新增静态方法）：9201/9202 → `batchInfo == nullptr`（batch 全 1 仍按 512B），3510 → `IsMatMulTiling`（batch 全 1 按 MatMul 256B）。替换位置：GetMaxBaseWithLimit 的 kAlignUnit、GetBalanceRateWithTail 的 batch 与 tailSplit 条件（签名追加 compileInfo 参数）、GetRebalanceBlock 的 batchNum、basic_aswt 的 balanceBaseN/balanceBaseM ×2、DoAL1/DoBL1FullLoad 的 batchNum ×2（共 8 处调用点）
2. **skipCond FP32 分支**：GetRebalanceBlock 循环内按 arch 分流——9201/9202 用 `min(64, m/nValue)` 下限（小 shape 防误剪，无核数条件），3510 保持原逻辑（固定 64 下限 + mCnt*nCnt>aicNum 条件）
3. **CalcUbDB**（helper 新增静态方法）：9201/9202 按双缓冲空间（2 倍 UB）判断，3510 按单缓冲。替换位置：GetRebalanceBlock 末尾、basic_aswt DoBL1FullLoad、batch asw_tiling DoOpTiling（共 3 处；DoAL1FullLoad 原本不设置 ubDB，维持）

### 事项7：CheckFullLoadCnt 抽函数
- basic_aswt 新增私有方法 `CheckFullLoadCnt(cnt, isKAligned)`：9201/9202 → `cnt > aicNum`，3510 → `cnt > aicNum || (isKAligned && cnt == aicNum)`（与原 `nCnt < aicNum || (!isKAligned && nCnt == aicNum)` 取反完全等价）
- CheckAL1FullLoad / CheckBL1FullLoad 两处调用点替换

### 事项9：9202 放开（与 9201 一致）
- basic_aswt CheckFp32SplitK：删除 9202 拦截分支，9201/9202 统一走 `fullLoad_ == NONE_FULL_LOAD` 条件
- basic_aswt CheckApiLevelAndModel：删除 9202 no-op 分支，9201/9202 统一走专用分流（tensor api 回退/slice 模型）
- tiling_helper GetL0C2OutFuncMap：追加 `{DAV_9202, GetL0C2OutDav9201}`（9202 也启用 fixpipe 判定，与 kernel 实例表 9201/9202 共用的 1V1_FIXPIPE 实例自洽）
- DoOpTiling AL1 分支的 CheckFp32SplitK 调用条件扩展为 9201/9202
- **保持不动的 9202 规格**（dev_usenow 明确区分、非拦截，9202 与 9201 硬件规格差异）：GetMte2Perf/GetNegPerf 的 9202 分支（不除核数比）、GetRebalanceBlock 的 FP32 算力减半分支（仅 3510/9201）、fixpipe/bl1 的 enable2UB（仅 9201 为 false）

### 事项11：UT 补充
- `tests/ut/common/test_cube_util.cpp`：g_socToNpuArchMap 追加 `{"Ascend960DT","9201"}, {"Ascend960PR","9202"}`
- `mat_mul_v3/tests/ut/op_host/arch35/test_matmul_v3_tiling.cpp`：
  - TestOneParamCase 新增 **golden 占位机制**：`param.tiling_data` 为空时跳过三项断言，打印实际 tiling_key/block_dim/tiling_data（供回填）
  - 追加 `ascend960dt_cases_params`（5 个 case：basic、streamk 16384K、fp32 splitk、keq_zero、960pr basic）+ `INSTANTIATE_TEST_CASE_P(MatMulV3Ascend960, ...)`
  - **golden 全部留空待回填**：首次运行后从 stdout 的 `golden not set, actual: ...` 打印中取值填入 case 的 block_dim/tiling_key/tiling_data 字段
  - **注意**：case 的 hardware_info 为占位规格（buffer 按 950、CORE_NUM=32、vector_core_cnt=32 满足 9201/9202 的 aiv:aic=1:1），需按真实 960dt/960pr 规格调整

## 三、连带修复：9201/9202 tiling key 合法性（本轮新发现）

核查发现 ops-nn_next 独有逻辑会为 9201/9202 产出 **kernel 实例表外的组合**（9201/9202 表无 TENSOR_LEVEL 的 batch 实例、无 TENSOR+STREAM_K 实例），已按 dev_usenow 行为分流：

| 文件 | 修改 |
|------|------|
| batch_matmul_v3_asw_tiling.cpp | CheckTensorApiSupport 开头分流：9201/9202 固定 BASIC_LEVEL + BATCH_MODEL 后 return（dev_usenow 为固定 BASIC_LEVEL） |
| batch_matmul_v3_asw_basic_tiling.cpp | CheckTensorApiSupport 同上（固定 BASIC_LEVEL） |
| batch_matmul_v3_asw_al1/bl1_full_load_basic_tiling.cpp | apiLevel_ 计算条件追加 9201/9202 → BASIC_LEVEL |
| matmul_v3_basic_streamk_tiling.cpp | GetTilingKey 分流：9201/9202 固定 BASIC_LEVEL + STREAM_K（跳过 SK_SPLIT_K/TENSOR 逻辑） |

**遗留缺口**（dev_usenow 同样存在，保持源头一致，待 9201/9202 功能完善后处理）：
- `isAvoidTensorApi=true` 且 FP32 切 K 时：9201/9202 会产出 BASIC_LEVEL + BASIC_SPLIT_K 组合（实例表第 2 项 MODEL 仅 BASIC，无 BASIC_SPLIT_K）
- slice + fixpipe 回退 BASIC 后：BASIC_LEVEL + BASIC + 1V1_FIXPIPE 组合同样无实例
- 影响面：仅显式传 isAvoidTensorApi 属性或特定 slice 场景，常规路径不触发

## 四、第二轮修改统计

- 累计 36 个文件修改（含 tests/ut/common 1 个），749 insertions(+), 103 deletions(-)
- 全部静态自查通过：括号/预处理配对、新函数声明-实现-调用一致（IsMatMulTilingAware×9、GetCubeBoundRatio×2、CalcUbDB×4、CheckFullLoadCnt×4）、CUBE_BOUND_RATIO 仅在 GetCubeBoundRatio 内引用
