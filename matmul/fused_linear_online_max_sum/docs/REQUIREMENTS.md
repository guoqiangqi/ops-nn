# FusedLinearOnlineMaxSum 支持 A5 架构需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本：A2/A3 支持度现状分析、A5 兼容度分析（全通路 + 全 kernel 模块）、改造范围与验收标准 | 2026-09-03 | [gitId] |
| v1.1 | 检视意见整改：§5.3 m=0/k=0 workspace 表述修正、§8.2 A5 hp 数据流改述（fp32 workspace 分块+Cast 回写）与 SetAtomicAdd 验证结论、§8.4 需验证项更新、§11.2 A5 workspace 公式补充 nBlockNum 因子、UT 改造项降级说明（§3/§8.1/§9.1）、删除未使用的基线对齐占位项 | 2026-09-10 | [gitId] |

## 1. 需求背景

- **需求来源**: FusedLinearOnlineMaxSum 算子当前仅支持 A2/A3（DAV_2201）架构。随 Atlas A5 训练/推理产品（Ascend950PR/Ascend950DT，DAV_3510）量产，大模型训练/推理业务需要该算子在 A5 上具备同等能力，补齐 vocabulary 并行交叉熵前半段（matmul + online max/sum）在 A5 上的算力供给。相关 Issue：https://gitcode.com/cann/ops-nn/issues/4643（当前官方结论为"不支持 A5"，本需求将其翻转为"支持"）。
- **基线对齐**:
  - [x] 用户给定公式（等价 Megatron 的 matmul 与 fused_vocab_parallel_cross_entropy，中间按通信拆分为本算子与 FusedCrossEntropyLossWithMaxSum）
  - [ ] 论文公式(论文标题:)

### 模型结构分析

- **模型结构分析**: 本算子为 LM Head 层融合算子，作用于词表按卡切分（vocabulary parallel）场景：`Linear(input@weight^T) → row max → exp/row sum → target 掩码/predicted logits 提取`，与 FusedCrossEntropyLossWithMaxSum 配对完成完整 CE Loss。
- **设计演进趋势**: 词表规模持续增大（如 19936~256K），单卡仅持有一部分 weight，算子需在 N 维多核切分下完成在线（online）max/sum 归约，避免物化全量 logits 的访存瓶颈；A5 上 L0C 翻倍（128KB→256KB）、UB 增大（192KB→248KB）有利于放大 baseN/baseM 提升 Cube 利用率。

## 2. 运行环境

### 2.1 目标与基线环境

| 项目 | A2（基线） | A3（基线） | A5（目标） |
|-----|-----------|-----------|-----------|
| 服务器型号 | Atlas A2 训练/推理系列 | Atlas A3 训练/推理系列 | Atlas A5 训练/推理系列 |
| 芯片号 | Ascend910B1~B4 / 910B2C | Ascend910_93 | Ascend950DT(训练) / Ascend950PR(推理) |
| SocVersion | ASCEND910B | ASCEND910B（运行时映射） | ASCEND950 |
| NpuArch / __NPU_ARCH__ | DAV_2201 / 2201 | DAV_2201 / 2201 | DAV_3510 / 3510 |
| 编译宏架构 | `__DAV_C310__` 同族 | `__DAV_C310__` 同族 | arch35（目录简写，不可按数值推断） |
| 算子仓配置名 | `ascend910b` | `ascend910_93` | `ascend950`（同架构伴随 soc `ascend350`） |

### 2.2 A5 与 A2/A3 架构级硬件差异（架构典型值，运行时以 `PlatformAscendC` 查询为准）

| 参数 | A2/A3 (DAV_2201) | A5 (DAV_3510) | 对本算子影响 |
|------|-----------------|---------------|------------|
| L1 | 512 KB | 512 KB | 无 |
| L0A / L0B | 64 KB / 64 KB | 64 KB / 64 KB | 无 |
| L0C | 128 KB | **256 KB** | MatMul baseM/baseN 有放大空间 |
| UB | 192 KB | **248 KB** | bufSize 及 UB 布局常量自动/需重推导 |
| BT | 1 KB | 4 KB | 无直接影响 |
| 4:2 稀疏 | 支持 | **不支持** | 本算子未使用稀疏，无影响 |
| Cube:Vector 核比 | 1:2 | 1:2（保持） | MIX_AIC_1_2 调度模型可沿用 |
| 跨核同步机制 | set/wait 强配对（SYNC_MODE2） | **BufferID（SYNC_MODE4）** | kernel 跨核同步需改造（核心差异） |
| CV 直通通路 | 无 | 新增 L0C→UB、UB→L1、SSBuffer 消息 | 可选优化点（mat_mul_v3 已用 `ENABLE_CV_COMM_VIA_SSBUF`） |
| 新增 dtype | — | FP8/MXFP8/MXFP4/HiF8 | 本算子仅 fp16/bf16，本期不涉及 |

## 3. 调用方式

| 调用方式 | A2/A3 现状 | A5 目标 |
|---------|:---------:|:-------:|
| ACLNN 调用 | [x]（examples/test_aclnn_fused_linear_online_max_sum.cpp） | [x] |
| torch_npu 单算子 | [x]（e2e 资产：torch_npu.fused_linear_online_max_sum） | [x] |
| torch.compile 入图 / aclgraph | [x]（e2e 资产含 graph_cst/graph_dyn/aclgraph 列） | [x] |
| GE 图模式-静态 shape | [x]（DynamicCompileStaticFlag(true)） | [x] |
| GE 图模式-动态 shape | [x]（DynamicShapeSupportFlag(true)/DynamicRankSupportFlag(true)） | [x] |
| kernel 直调（UT） | [x]（tests/ut/op_kernel） | [x]（本期由 kernel 级 ST 直调路径覆盖：gen_data_ascend950.py 造数 + run_ascend950_test.py 在 ascend950 实机直调 kernel 并比对输出；CI 化 UT case 后续迭代补齐） |

## 4. 算子规格

### 4.1 基本信息
- **算子名称**: FusedLinearOnlineMaxSum
- **数学公式**:
  1. `vocab_parallel_logits_out = input @ weight^T`
  2. `logits_max_local[b] = max(vocab_parallel_logits_out[b, :])`
  3. `sub_res[b][n] = vocab_parallel_logits_out[b][n] - logits_max_local[b]`
  4. `sum_exp_logits_local[b] = sum(exp(sub_res[b, :]))`
  5. `target_mask = (target < vocab_start_index) | (target >= vocab_end_index)`（按 bit 打包为 uint8）
  6. `masked_target[b] = (target_mask[b]) ? 0 : target[b] - vocab_start_index`
  7. `predicted_logits_local[b] = (target_mask[b]) ? 0 : sub_res[b][masked_target[b]]`
- **仓规划**: ops-nn / matmul（依赖 `mat_mul_v3`，CMake `DEPENDENCIES mat_mul_v3`）

### 4.2 输入输出规格

#### 输入
- input: [m, k]，fp16/bf16（m=input.size(0)，k=input.size(1)≤65534）
- weight: [n, k]，fp16/bf16，与 input dtype 一致，n>0
- target: [m]，int32/int64

#### 输出
- logits_max_local: [m]，fp32
- sum_exp_logits_local: [m]，fp32
- predicted_logits_local: [m]，fp32
- target_mask: [ceil(m/8)]，uint8（bit 打包，padding 位以 pad target=0 参与同一掩码比较：vocab_start_index=0 且 vocab_end_index>0 时为 0，否则为 1）
- masked_target: [m]，与 target dtype 一致
- vocab_parallel_logits_out: [m, n]，fp16/bf16（可选输出，由 `vocab_parallel_logits_out_flag` 控制）

#### 属性
- vocab_start_index: int64，≥0
- vocab_end_index: int64，≥vocab_start_index
- vocab_parallel_logits_out_flag: bool，默认 false

### 4.3 数据类型支持（A2/A3 与 A5 保持一致，共 4 组二进制）
- [x] fp16（input/weight/vocab_parallel_logits_out）+ int32/int64 target
- [x] bfloat16（input/weight/vocab_parallel_logits_out）+ int32/int64 target
- [ ] fp32 / int8：不支持

### 4.4 精度要求
- fp32 输出（logits_max_local / sum_exp_logits_local / predicted_logits_local）：双万分之一
- fp16/bf16 输出（vocab_parallel_logits_out）：双千分之一
- 仓内 ST 资产容差基线：混合容差 (0.01, 0.01)、绝对容差 1e-08（A5 验收沿用同一基线，且需与 A2/A3 实测结果对齐）

## 5. ACLNN API 接口定义

### 5.1 接口声明（A5 保持不变）
```cpp
// GetWorkspaceSize
aclnnStatus aclnnFusedLinearOnlineMaxSumGetWorkspaceSize(
    const aclTensor* input, const aclTensor* weight, const aclTensor* target,
    int64_t vocabStartIndex, int64_t vocabEndIndex,
    aclTensor* logitsMaxLocalOut, aclTensor* sumExpLogitsLocalOut,
    aclTensor* predictedLogitsLocalOut, aclTensor* targetMaskOut,
    aclTensor* maskedTargetOut, aclTensor* vocabParallelLogitsOutOptional,
    uint64_t* workspaceSize, aclOpExecutor** executor);

// 执行接口
aclnnStatus aclnnFusedLinearOnlineMaxSum(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

### 5.2 参数说明
| 参数名 | 类型 | 说明 |
|-------|------|------|
| input / weight / target | const aclTensor* | 输入，规格见 4.2 |
| vocabStartIndex / vocabEndIndex | int64_t | 本卡词表起止索引 |
| logitsMaxLocalOut / sumExpLogitsLocalOut / predictedLogitsLocalOut | aclTensor* | fp32 输出，shape [m] |
| targetMaskOut | aclTensor* | uint8 输出，shape [ceil(m/8)] |
| maskedTargetOut | aclTensor* | 与 target 同 dtype，shape [m] |
| vocabParallelLogitsOutOptional | aclTensor*（可为空） | 非空时输出 [m, n]，空时走低内存分支（tilingKey=0） |

### 5.3 约束与限制
- 类型推导：三个 fp32 输出固定；masked_target 随 target；vocab_parallel_logits_out 随 input
- shape 约束：input/weight 二维、target 一维；weight.size(1)==input.size(1)；target.size(0)==input.size(0)；input.size(1)≤65534
- 边界情况：m=0（空 tensor）与 k=0（matmul 空输入）均走 `matmulInputEmptyFlag` 分支直写空输出/全 0/n/0，不使用 mmOut/online 段 workspace（GetWorkspaceSize 仍含 sys 16MB 基础段，非 0）
- `vocab_parallel_logits_out_flag` 双模式：hp（high_performance，物化 logits）/ lm（low memory，logits 走 workspace 分块）

## 6. 图模式 IR 定义

- **IR 算子名称**: FusedLinearOnlineMaxSum
- **输入输出规格**: 与 4.2 一致（ND 格式，动态 shape/rank 已开启）
- **属性定义**: vocab_start_index(int)、vocab_end_index(int)、vocab_parallel_logits_out_flag(bool, optional)
- **动态 shape 支持**: 是（DynamicCompileStaticFlag / DynamicShapeSupportFlag / DynamicRankSupportFlag 均开启）

## 7. 当前 A2/A3 支持度分析（现状基线）

### 7.1 逐通路支持度

| 通路 | 文件/位置 | A2 (ascend910b) | A3 (ascend910_93) | 说明 |
|------|----------|:---:|:---:|------|
| op_host 原语定义 | op_host/fused_linear_online_max_sum_def.cpp | ✓ | ✓ | `AddConfig("ascend910b"/"ascend910_93")`，4 dtype 组合、动态 shape/rank |
| op_host tiling | op_host/fused_linear_online_max_sum_tiling.cpp | ✓ | ✓ | 平台参数全部经 `PlatformAscendC` 动态查询（UB/L1/L0A/L0B/L0C/L2、AIV/AIC 核数），无架构分支；MatMul tiling 经 `MatmulApiTiling` 生成 |
| op_kernel | op_kernel/fused_linear_online_max_sum.cpp/.h | ✓ | ✓ | 单一实现，`KERNEL_TYPE_MIX_AIC_1_2` 混合调度；跨核同步用 `SYNC_MODE2`（flag 5/6/7）；依赖 mat_mul_v3 的 `MatmulImpl` |
| op_api / aclnn | op_api/fused_linear_online_max_sum.cpp、aclnn_fused_linear_online_max_sum.cpp | ✓ | ✓ | 两段式 aclnn + l0op 内部接口 + ViewCopy 回写，无任何架构相关代码 |
| 二进制配置 | op_host/config/{ascend910b, ascend910_93}/fused_linear_online_max_sum_binary.json | ✓ 8 bin | ✓ 8 bin | {bf16,fp16}×{int32,int64}×{hp,lm} 全组合 |
| 编译配置 | CMakeLists.txt | ✓ | ✓ | `COMPUTE_UNITS ascend910b ascend910_93`，SIMPLIFIED_KEY 1 |
| UT | tests/ut/{op_host,op_kernel,op_api} | △ | △ | 三层 UT 齐备，但仅以 ascend910B1 平台运行（AddOpTestCase "ascend910B1"） |
| ST / 资产 | tests/st/...、tests/assets/ | ✓ | ✓ | atk 用例（~200 条边界用例）+ aclnn/e2e/kernel 三类结果资产；注：大 shape L2_001（8192×4096×19936）历史记录 PROFILE_CRASH（profiling 阶段超时） |
| examples | examples/test_aclnn_fused_linear_online_max_sum.cpp | ✓ | ✓ | 架构无关 |
| 文档 | README.md、docs/aclnnFusedLinearOnlineMaxSum.md | ✓ | ✓ | **遗留不一致**：docs/aclnn 已按 Issue #4643 改为"950 不支持"，但 README.md 产品表 950 行仍标"√"，需随本需求一并修正 |

### 7.2 结论
A2/A3 双架构全通路（host tiling / kernel / api / 二进制 / 编译 / 测试 / 文档）支持完整，是本需求的实现基线；UT 平台覆盖单一（仅 910B1）为既有短板。

## 8. A5 与 A2/A3 兼容度分析（全通路 + 全 kernel）

### 8.1 通路级兼容矩阵

| 通路 | 兼容度 | 分析 |
|------|--------|------|
| op_api / aclnn | **完全兼容**（可 100% 复用） | 入参校验、Contiguous、l0op 装配、ViewCopy 均无架构分支，A5 无需改动 |
| op_host 原语定义 | **高**（小改动） | 需新增 `AddConfig("ascend950", aicoreConfig)`（dtype/格式声明可直接复用；参考 gemm_v3/mat_mul_v3 为 950 单独 OpAICoreConfig，可附加 `ExtendCfgInfo("softsync.flag","true")`）。可选同步覆盖同架构 `ascend350` |
| op_host tiling | **高**（回归验证为主） | 所有 Buffer/核数均动态查询，UB 192→248KB 差异自动适配；`MatmulApiTiling` 所依赖的 matmul tiling 体系已被 mat_mul_v3 在 950 上验证。需回归：`bufSize_=ubSize_-8192` 预留逻辑、`InitWorkspaceTiling`/`TargetTiling` 空间推导在 248KB 下的正确性与收益 |
| op_kernel | **中**（核心改造点，见 8.2） | 同步机制差异（SYNC_MODE2→SYNC_MODE4）、SetAtomicAdd 有效性、UB 布局常量重评估 |
| 编译配置 | **需新增** | 参照仓内惯例新增 `add_kernel_sources(KERNEL_SRC arch35/... COMPUTE_UNITS ascend950 [ascend350])`；OPTIONS 参考 mat_mul_v3：`--cce-no-dcache-flush -DENABLE_CV_COMM_VIA_SSBUF=true` |
| 二进制配置 | **需新增** | 新增 op_host/config/ascend950/fused_linear_online_max_sum_binary.json（8 bin 条目，结构同 ascend910b） |
| UT | **需补充** | 新增 ascend950 平台 case（仓内先例 soc 串："ascend950pr_9599"）。降级说明：本期 kernel 级验证由 ST 直调路径覆盖（gen_data_ascend950.py + run_ascend950_test.py，ascend950 实机直调 kernel 并比对输出），CI 化 UT case 后续迭代补齐 |
| ST / e2e | **需补充** | A5 设备上跑 atk 全量 + aclnn/e2e 基线；大 shape 用例需关注历史 PROFILE_CRASH（超时）风险 |
| 文档 | **需修正** | docs/aclnn 产品表 950 行"不支持→支持"；README.md 产品表 950 行修正（当前与事实不符） |

### 8.2 kernel 逐模块兼容分析（op_kernel/fused_linear_online_max_sum.h）

| kernel 模块 | 关键依赖（API/机制） | A5 兼容性 |
|------------|---------------------|----------|
| 入口 fused_linear_online_max_sum.cpp | `KERNEL_TYPE_MIX_AIC_1_2`、`GET_TILING_DATA`、tilingKey 分发（0=lm/1=hp） | **兼容**。A5 支持 MIX AIC 1:2（dual_level_quant_batch_matmul、quant_batch_matmul_v4 的 arch35 均在用）；tilingKey 分发逻辑架构无关 |
| InitTilingData / Init | `GetBlockIdx`、`GetTaskRation`、`ASCEND_IS_AIV`、`MatmulImpl::Init`、`pipe_->InitBuffer` | **兼容**。标准宏/接口；AIV 核比换算（coreIdx_/curVecTasks_）逻辑依赖 1:2 核比，A5 保持 1:2 |
| InitOutputAndWorkspace（workspace/-inf/0 初始化） | `Duplicate`、`DataCopyPad` | **兼容** |
| MatmulInputEmptyProcess / MatmulInputEmptyMmOut（k=0 空输入分支） | `Duplicate`、`DataCopyPad` | **兼容** |
| TargetProcess / TargetInnerProcess（target 掩码/偏移） | `Cast(RINT)`、`CompareScalar`、`Select`、`DataCopyPad` | **兼容**。基础向量 API；`SelectRepeatParams`/repeatTimes 推导架构无关 |
| CVProcess（AIC matmul ↔ AIV online 归约流水耦合） | **`CrossCoreSetFlag/WaitFlag<SYNC_MODE2, PIPE_FIX/PIPE_MTE3>`（flag 5/6/7）** | **核心改造点**。DAV_3510 同步机制改为 BufferID，仓内全部 arch35 kernel 均使用 `SYNC_MODE4`（mat_mul_v3/arch35/mat_mul_fixpipe_opti.h、dual_level arch35 basic_block.h 先例），无 SYNC_MODE2 于 A5 的使用先例。需改写为 SYNC_MODE4 并重规划 flag ID（含双缓冲 6/7 语义） |
| MMCompute（MatMul 主体） | `MatmulImpl`（matmul_v3）、`MatmulConfig matmulCFGUnitFlag`（unitFlag=true）、`SetOrgShape/SetSingleShape/SetTensorA/B/IterateAll` | **已适配（A5 数据流差异）**。mat_mul_v3 已有 arch35 分支支持 950（含 `ENABLE_CV_COMM_VIA_SSBUF` CV 通信）；A5 下 mm CType=FP32，hp/lm 两模式统一经 fp32 workspace 分块中转（mmOutTensor_ 绑定 userWorkspace），由 AIV Cast（CAST_RINT）后回写 output[5]，原 A2/A3 hp 模式 GM 直出语义在 A5 由「fp32 workspace 分块 + Cast 回写」等价实现；MM 调度由 `IterateAll(enSequentialWrite)` 改为 `SetOrgShape(BASE_M,BASE_N)+Iterate+GetTensorC`；需回归 unitFlag 配置行为 |
| OnlineMaxSumInitBuffer / OnlineCopyIn / DataCopyCastVocabParallelLogitsOut | UB 手工布局（baseM/baseN 推导）、`DataCopyPad` pad/stride、fp16/bf16 -inf 位模式填充 | **兼容（已按 248KB 验证）**。`QUARTER_BASIC_BLOCK_SIZE`、`BASE_M=128`、`BASE_N=256` 等常量按 192KB UB 推导，A5 下 L0C 256KB 支持更大 baseM/baseN；本期沿用 128/256（UB 248KB 手工布局已实测验证不越界），baseM/baseN 放大求解列为后续性能优化项 |
| OnlineMaxCompute / OnlineSumCompute（online max/sum 主计算） | `WholeReduceMax`（含 ReduceOrder::ORDER_ONLY_VALUE）、`BlockReduceMax`、`WholeReduceSum`、`Brcb`、`Exp`、`Sub/Mul/Add`、mask 模式 `Duplicate` | **兼容**。基础向量归约 API，A5 指令集向后兼容；repeatTimes 拆分（MAX_REPEAT_TIMES_FOR_REDUCE=255）逻辑不变 |
| OnlineGetPredictedLogits（predicted logits 提取） | `Gather`、`CompareScalar`、`Select`、`CreateVecIndex`、`Cast(RINT)` | **兼容** |
| OnlineMaxSumProcess（输出写回） | **`SetAtomicAdd<float>`**（predicted_logits 跨 AIV 核原子累加）、`DataCopyPad` | **已验证（风险解除）**。arch35 原无 SetAtomicAdd 使用先例，经 ascend950 实机 ST 直调验证（run_ascend950_test.py predicted_logits_local 精度比对通过，含多核原子累加场景），保留 SetAtomicAdd 方案；若后续回归异常，改用 workspace 归约或 Gather+向量累加等替代方案 |
| AllReduceMaxSum*（跨 Cube 核 max/sum 终归约） | `Gather`+`WholeReduceMax/Sum`、双缓冲事件流水（`AllocEventID/SetFlag/WaitFlag` HardEvent::MTE2_V/V_MTE3/MTE3_MTE2） | **兼容**。UB 内事件机制 A5 保留；`MAX_LOOP_NUM=64`×`cubeCoreNumAligned` 的 workspace 布局随 tiling 自适应 |
| Process（总控） | `SyncAll<false>`（三次栅栏） | **兼容**。A5 支持（quant_batch_matmul_v3/v4 arch35 先例） |
| 管道同步辅助（PIPE_MTE2_V 等） | `SetFlag/WaitFlag<HardEvent::...>` | **兼容** |

### 8.3 依赖算子兼容性

| 依赖 | A5 支持情况 |
|------|------------|
| mat_mul_v3（MatmulImpl / matmul_tiling） | **已支持**：def.cpp 注册 ascend950/ascend350；op_kernel/arch35 独立实现；config/ascend950 已就绪。本算子 A5 化可直接复用其 arch35 能力 |
| l0op::Contiguous / ViewCopy / CommonOpExecutorRun | 架构无关，兼容 |

### 8.4 兼容度总结

- **可直接复用**：op_api 全部、op_host tiling 主体、kernel 中约 80% 的向量计算/搬运/事件流水模块
- **需改造**：跨核同步（SYNC_MODE2→SYNC_MODE4 + flag 重规划）、kernel 编译组织（新增 arch35 分支或条件编译）
- **需验证**：MatmulImpl unitFlag 行为（SetAtomicAdd 跨核累加已经 ascend950 上板 ST 直调验证通过；UB 248KB 手工 buffer 布局按 128/256 沿用已验证，baseM/baseN 重求解列为后续性能项）
- **需新增**：ascend950 def 注册与二进制配置、A5 UT/ST 用例、文档修正

## 9. 改造范围与验收标准

### 9.1 改造项清单

| # | 改造项 | 位置 | 优先级 |
|---|-------|------|-------|
| 1 | def 新增 ascend950（可选 ascend350）注册 | op_host/fused_linear_online_max_sum_def.cpp | P0 |
| 2 | kernel A5 化：arch35 分支（推荐，参照 gemm_v3/dual_level 模式）或 `__NPU_ARCH__==3510` 条件编译；跨核同步改 SYNC_MODE4 | op_kernel/arch35/（新增） | P0 |
| 3 | SetAtomicAdd 在 A5 的有效性验证与替代方案（如不支持） | op_kernel | P0 |
| 4 | tiling 回归：UB 248KB/L0C 256KB 下 bufSize、baseM/baseN/workspace 推导重校 | op_host/fused_linear_online_max_sum_tiling.cpp | P0 |
| 5 | CMake 新增 A5 编译源与选项（参考 mat_mul_v3：`--cce-no-dcache-flush -DENABLE_CV_COMM_VIA_SSBUF=true`） | CMakeLists.txt | P0 |
| 6 | 新增 config/ascend950/fused_linear_online_max_sum_binary.json（8 bin） | op_host/config/ascend950/ | P0 |
| 7 | UT 补充 ascend950 case（op_host tiling / op_kernel / op_api） | tests/ut/ | P1（降级：本期由 kernel 级 ST 直调验证覆盖——gen_data_ascend950.py 造数 + run_ascend950_test.py 在 ascend950 实机直调 kernel 并比对输出；CI 化 UT case 后续迭代补齐） |
| 8 | ST/e2e A5 基线（atk 全量 + 精度/性能资产） | tests/st/、tests/assets/ | P1 |
| 9 | 文档修正：docs/aclnn 950 行改"支持"；README.md 产品表 950 行与实际对齐 | README.md、docs/ | P1 |

### 9.2 验收标准
1. **功能**：A5 上 aclnn/torch_npu/图模式（静态+动态 shape）全通路可调；m=0、k=0、hp/lm 双模式、4 dtype 组合全部正确
2. **精度**：满足 4.4 精度要求，且与 A2/A3 实测结果对齐（混合容差基线不劣化）
3. **稳定性**：atk 全量用例无 aicore error/越界（OOB 检测通过）；大 shape 用例无超时（解决或规避历史 PROFILE_CRASH）
4. **确定性**：A5 保持与 A2/A3 同级的确定性实现（并行累加顺序可控）
5. **不回退**：A2/A3 既有通路行为与二进制不变

## 10. 性能要求

- **利用率**: A5 上 Cube 占用率不低于 A2/A3 同 shape 水平（利用 L0C 256KB 放大 baseN 提升单核 MatMul 效率）
- **带宽**: hp 模式 GM 写出与 lm 模式 workspace 分块带宽利用率对齐 A2/A3
- **延迟**: 典型 LM Head shape（如 m=8192、k=4096、n=19936 分卡）端到端耗时 ≤ A2/A3 等效折算值
- **性能基线**: 以 A2/A3（ascend910b/ascend910_93）实测 ST 资产为对标；A5 上板 msprof 数据留档

## 11. 约束与要求

### 11.1 计算约束
- 中间 exp 计算需先减去行最大值（online max），保证不溢出
- `vocab_end_index - vocab_start_index` 与 weight.size(0) 的对应关系由上层保证

### 11.2 资源约束
- workspace：sys 16MB + 中间结果段 `m*4*aiCubeNum*2`；A2/A3 仅 lm 模式额外加 logits 分块 `128*256*2*aiCubeNum*2`（B16）；A5（arch35）在 hp/lm 两模式恒加 mmOut fp32 staging `128*256*4*aiCubeNum*2*nBlockNum`（nBlockNum=Ceil(n,256)，与 kernel 侧 mmOut workspace 偏移公式 `blockIdx*blockDimN*65536 + nIdx*65536 + pp*32768` 的上界匹配）；A5 核数差异（如 950PR 28~32 Cube）会引起 workspace 变化，tiling 已按核数动态计算
- UB 手工布局（calcBuf_ 单 buffer 复用）已在 248KB 下核对 `OnlineMaxSumInitBuffer`/`AllReduceMaxSumInitBuffer` 的偏移不越界（实测验证通过）
- 内存对齐：DataCopyPad 32B 对齐、B32/B16/B8 block 粒度约束在 A5 保持

### 11.3 确定性计算
- **默认支持**: 是（A2/A3 现状为默认确定性实现，A5 需保持）
- **累加顺序**: 跨 Cube 核的 max/sum 归约顺序由 `vecIndexCompute`+`WholeReduce*` 固定索引控制，保证并行累加顺序一致
- **数值精度**: 确定性实现以固定归约树换取可复现结果，精度满足 4.4
- **性能影响**: 归约索引 Gather 化有一定开销，A5 上可评估 SSBuffer/CV 直通通路优化，但不得破坏确定性
- **实现策略**: workspace 显式分区 + 固定顺序 Gather 归约（替代不确定性原子浮点累加；SetAtomicAdd 仅用于 predicted_logits 定点语义累加场景，A5 若原子行为不一致需改为显式归约）

### 11.4 特殊约束
- 本期不引入 A5 新增 dtype（FP8/MXFP8 等），dtype 规格与 A2/A3 完全一致
- 技术路线约束：kernel 采用仓内 AscendC arch35 分支模式（与 mat_mul_v3 依赖体系一致）；Blaze/Tensor API 迁移为后续独立需求，不在本期范围
- A2/A3 代码路径不得因 A5 适配发生行为变化（新增 arch35 目录或 `__NPU_ARCH__` 条件隔离）
