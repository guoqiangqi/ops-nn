# 4.2 代码检视问题修复报告（19 项：高 10 / 中 8 / 低 1）

- **日期**：2026-11-21 ~ 2026-11-22
- **输入**：`tmp/checks/fused_linear_cross_entropy_loss_grad_review_summary.md`（19 项）
- **修复范围**：`op_kernel/arch35/`（5 文件）+ `op_host/arch35/`（2 文件）+ 共享层 A5 修改块
  （`op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp` 分发桩、
  `op_host/op_api/aclnn_fused_linear_cross_entropy_loss_grad.cpp` 空输入短路块）+ UT/ST 适配
- **环境**：容器 w30038782（Ascend950PR_958b，CANN 9.0.1）

## 修复清单（逐项）

> RED-5 终版实现说明：填充区采用**不读取**方案（Cast 逐行 count=cols），未采用报告建议的
> "Duplicate 清零"方案——后者在 cols 非 16 对齐时 Duplicate 起始地址不满足向量指令 32B 对齐
> （V=129 → 行内字节偏移 516，516%32≠0），实测在 NPU 触发 device error 507015（AIV 向量
> 地址违例，PyTorch ST 首轮 70 例失败的根因）。详见
> `issues/issue_20261121_red5_padinit_alignment_fault_1.md`。

### 高（10/10 全部修复）

| # | 条目 | 修复方式 | 位置 |
|---|------|---------|------|
| 1 | MC2-7.7 | tiling 入口 bt/v/h 上界校验（uint64 读入后、uint32 窄化前，>INT32_MAX → OP_LOGE 携实际值 + GRAPH_FAILED；TCubeTiling int32 字段取值域覆盖；BT>2^32 因 U≥BT×256B 实际不可达已注明） | tiling_arch35.cpp:205-213；新增 UT 用例 10 |
| 2 | MC2-2.3 | op_api 空输入短路块补 inputGradOut 覆盖：weight 为空（V=0）且 inputGradOut 非空时 Fill 清零（K=V=0 数学结果为全零矩阵，能力保持） | aclnn_...cpp:316-331 |
| 3 | TOPK-6 | 三层闭环：tiling 经 GetInputDesc 读 targetMask 实际 dtype → tiling 数据加 maskIsBitmap 运行时字段（uint8→1 位图 / bool→0 per-element，不进 TilingKey）→ kernel Vector 段按标志分支读取（GetMaskUpdate 统一出口：位图 LSB-first 解包 vs 逐元素非零判真，bool 张量 1 字节/元素）；非 uint8/bool dtype tiling 层拒绝 | tiling_arch35.cpp:222-241/273-276、flceg_tiling_data.h、flceg_stage_vector.h（GetMaskUpdate + 双 Process 函数字节段分支）；新增 NPU ST 用例 FIX-TOPK6-HP/MS |
| 4 | TOPK-11 | 成功路径 SetBlockDim 后 SetScheduleMode(BATCH_MODE_SCHEDULE=1)（按官方文档处理返回值，失败 OP_LOGE + 透传 ret；短路路径不执行 SyncAll 不设置；CANN 9.0.1 头文件无枚举，按文档字面值具名 SCHED_BATCH_MODE=1） | tiling_arch35.cpp:411-419；UT 断言 GetScheduleMode()==1 |
| 5 | TOPK-1 | ShrinkSingleCoreTile 收缩循环内二次 GetTiling 返回值不丢弃：失败 return false → fillGemmTiling 同款失败路径 → 调用方 EZ1008 首报 + GRAPH_FAILED（注释修正"保持收缩前结果"的失实表述：失败时为"收缩后 M/N + 未重算 Ka/Kb"混合态，不可下发） | tiling_arch35.cpp:176-190/303-308 |
| 6 | TOPK-2 | dtype 获取改 GetInputDesc(idx)->GetDataType()（仓先例 transpose_batch_mat_mul arch35 同款），GetInputDesc 返回值判空后取值；GetInputTensor 解引用消除 | tiling_arch35.cpp:222-232 |
| 7 | HOST-3 | 两处：arch35 tiling GetPlatformInfo() 判空 + aicNum/aivNum ==0 拦截（uint32 语义，blockDim 除数派生源）；共享层分发桩 GetPlatformInfo() 判空（先于全部分支执行） | tiling_arch35.cpp:244-257、tiling.cpp 分发桩 |
| 8 | LOG-4 | 三处 GEMM tiling 失败出口（dgrad/wgrad/fwd）裸 OP_LOGE → 正式预定义上报接口 REPORT_PREDEFINED_ERR_MSG("EZ1008", keys={opName,reason}, vals)，Arglist 与 libnnopbase 目标版本注册串逐字匹配（"Failed to execute operator %s. Reason: %s."）；PLOG 上下文降级为 OP_LOGE_WITHOUT_REPORT 保首错唯一性（EZ9999 二次上报消除） | tiling_arch35.cpp:118-135/333-347 |
| 9 | RED-2 | FlcegZeroWeightGradOut 区间划分按 AIV 全局核号域修正：分母改 blockDim×GetTaskRation()（与 gemm/vector 段 aivStride_ 同源）——MIX_AIC_1_2 下 AIV GetBlockIdx() ∈ [0, blockDim×ration)，核号域与划分粒度一致，每个元素恰写一次且不越界（原 blockDim 分母下核号 g≥blockDim 时 byteStart≥totalBytes 越界写） | fused_linear_cross_entropy_loss_grad.cpp:61-75 |
| 10 | KERNEL-5 | flceg_stage_vector.h 4 处裸数字 32 → 具名常量 FLCEG_DATA_BLOCK_BYTES（DataBlock 32B 架构不变量；CANN 9.0.1 无 GetDataBlockSizeInBytes() 系统接口，按检视报告备选方案具名 + 架构依据注释） | flceg_stage_vector.h:52-54 及 4 处 stride 换算 |

### 中（8/8 全部修复）

| # | 条目 | 修复方式 |
|---|------|---------|
| 11 | GEN-1.3 | 删除只写不读字段 FlcegTilingData::tilingKey（TPL 分发由 ASCENDC_TPL_SEL 机制完成不读该字段）与 wsLogitsSize（kernel 仅消费 wsUSize 定位 logits 槽；总大小经 host workspace 求和下发）；同步删除 tiling_arch35.cpp 两处赋值与短路路径赋值行、UT 全部断言与填充行（tiling 载荷缩减） |
| 12 | LOG-6 | 三处失败出口消息补诊断字段：m/n/k 实际值（dgrad m=bt,n=h,k=v；wgrad m=v,n=h,k=bt；fwd m=R,n=v,k=h）+ 原始 rc=-1（与 LOG-4 联动：正式 EZ1008 reason 携带 + PLOG 上下文携带） |
| 13 | GEN-4.2 | 魔鬼数字全部具名：STRIPES_PER_WAVE=2（host）/ FLCEG_STRIPES_PER_WAVE=2（kernel 共享头，替换三处 wave×2 与 CeilDiv(stripeCnt,2)）、IN_DTYPE_BYTES=2、FLOAT_BYTES=4、FLCEG_AUX_ROW_SEG_CNT=3（grad/lmax/lsum 辅助行段）；tilingKey 编码位宽随字段删除消失 |
| 14 | STYLE-1.7 | namespace flceg → NsFusedLinearCrossEntropyLossGrad（仓内 Ns{OpName} 约定）；FlcegTilingData → FusedLinearCrossEntropyLossGradTilingData（仓内 arch35 {OpName}TilingData 约定）；全量更新定义与引用（含 UT） |
| 15 | STYLE-1.6 | 两处 `const uint32_t u = t - tiles0/blocks0` → taskIdxInS1（消除与中间矩阵 U 的语义冲突）；kernel 成员 rb_/cb_ → vecBtTile_/vecVTile_（沿用 tiling 字段名，Host/Kernel 同一数据同名） |
| 16 | RED-1 | host 侧 aicNum/aivNum==0 拦截（HOST-3 联动）；kernel 侧 FlcegZeroWeightGradOut blockDim==0 提前 return；两 stage aivStride_ 乘积为 0 短路取 1（消除 t += 0 死循环） |
| 17 | KERNEL-9 | 按报告评估后保留 SetFlag/WaitFlag + 注释说明取舍依据：目标构建环境 CANN 9.0.1 无 AllocMutexID/Mutex 内建（9.3.0-beta.1 起可用，include 树实测无符号），迁移不可编译；本点 KERNEL-10 配对无缺陷。复杂问题已建 issue：`issues/issue_20261121_kernel9_mutex_cann901_unavailable_1.md`（CANN 升级后迁移跟踪） |
| 18 | KERNEL-11 | 两处 PipeBarrier<PIPE_ALL> → PipeBarrier<PIPE_MTE3>（实际依赖均为 MTE3 搬出/写回流水排空）：FlcegZeroWeightGradOut 末尾、ProcessDualGemm 末尾（含架构依据注释） |
| 19 | RED-5 | 填充区 [cols,pitch) 自此**无任何读取方**：ProcessTile Mul 计数 pitch→cols（与 ProcessMemSaveTile cols 口径对齐）、两函数 Cast 由整 tile rows*pitch 全宽改为逐行 count=cols（行起始 i×pitch 恒 32B 对齐）——RED-5 从"初始化填充区"改为"消除填充区读取"路径（对齐缺陷教训见 issue）；新增 V=129 列尾 CPU 仿真用例 |

## 验证结果

**状态**: ✅ 全部通过（19 项修复 + 全量回归零失败）

> 全部验证于容器 w30038782 NPU 实测完成（Ascend950PR_958b，CANN 9.0.1）。

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 1. 重编部署 | 通过 | build.sh --pkg --soc=ascend950 → BUILD_EXIT=0（两轮：初版 + V=129 修复版）；官方安装器 --quiet 安装 SUCCESS；vendors md5 校验 417/417 OK |
| 2. UT 全量回归 | 通过 | op_host 24/24（22 既有 + 2 新增：上界校验拒绝用例 upper_bound_rejects_oversized_dims、maskIsBitmap 标志用例 bool_target_mask_sets_per_element_flag）；op_kernel 14/14（12 既有 + 2 新增：bool per-element 掩码 vector_stage_bool_mask_per_element_golden、V=129 列尾 vector_stage_v129_col_tail_golden）；SetScheduleMode 调用断言（GetScheduleMode()==1）在主线/memSave 用例生效 |
| 3. ST Real 全量 | 通过 | 54/54（52 既有锚定 + 2 新增 bool 专项）；BT=0 重点用例 SPC-BND-001-HP/MS PASS（weightGradOut 全 0 断言）；161001/161002 错误码断言全 PASS |
| 4. TOPK-6 专项 NPU 验证 | 通过 | FIX-TOPK6-HP（BT=13 位图尾块跨行块逐元素寻址）：inputGradOut 52/52、weightGradOut 512/512，ratio=1.0000；FIX-TOPK6-MS（重建链 per-element 分支）：52/52 + 512/512，ratio=1.0000 |
| 5. PyTorch ST 560 | 通过 | 560/560 全 PASS，无回归（含 CSV L0/L1 508 + 锚定 52） |

**关键指标**:
- ST Real 总用例数: 54, 通过: 54, 失败: 0（原 52 条零行为回归）
- PyTorch ST 总用例数: 560, 通过: 560, 失败: 0
- UT 总用例数: 38（op_host 24 + op_kernel 14），通过: 38，失败: 0

**验证过程记录（如实）**:
1. PyTorch ST 首轮（修复包 v1）失败 70 例：根因为 RED-5 首版"Duplicate 清零"方案在
   V=129（cols 非 16 对齐）下向量起始地址未 32B 对齐 → device error 507015（L0_002 首例
   崩溃、同分片后续 69 例被错误状态污染）；该 70 例在修复前基线全部 PASS，判定为修复引入
   回归 → 改逐行 Cast 不读填充区方案（v2）后全量复跑 560/560 通过。缺陷闭环记录见
   `issues/issue_20261121_red5_padinit_alignment_fault_1.md`。
2. op_kernel UT 的 kernel_entry_full_memsave_wave_golden 在容器 CPU 仿真下存在既有偶发
   挂起（修复前代码同日晨间运行 fresh_ut_opkernel_build2.log 同点挂起有据），按既有
   timeout+重试模式处理；重试 RUN1 即 14/14 全 PASS（本套件通过性以通过运行为准）。
3. KERNEL-9（SetFlag/WaitFlag → Mutex 迁移）因目标构建环境 CANN 9.0.1 无 AllocMutexID/
   Mutex 内建（include 树实测无符号，9.3.0-beta.1 起可用）不可编译，按检视报告备选路径
   保留 + 注释说明取舍依据，CANN 升级后迁移跟踪见
   `issues/issue_20261121_kernel9_mutex_cann901_unavailable_1.md`。

**证据文件**:
- 构建/部署: `tmp/fix421_build_incremental.log`（第二轮全编 build3；BUILD_EXIT=0、md5 417/417）
- op_host UT: `tests/ut/logs/fix421_ut_ophost_arch35.log`（24/24）
- op_kernel UT: `tests/ut/logs/fix421_ut_opkernel_arch35.log`（14/14）
- ST Real: `tests/st/logs/fix421_st_real_54.log`（54/54）
- PyTorch ST: `tests/st/logs/fix421_torch_st_full_560.log`（560/560）；
  首轮崩溃日志 `tests/st/logs/fix421_torch_st_v129crash_first_run.log`（70 例失败定位证据）
- 结果 JSON: `tests/st/results/st_torch_result.json`（560/560）、`st_dev_result.json`

**共享层改动（最小修改范围确认）**:
- `op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp`：仅分发桩 platformInfo 判空（+6 行）
- `op_host/op_api/aclnn_fused_linear_cross_entropy_loss_grad.cpp`：仅空输入短路块补 inputGradOut
  Fill（+17 行）；A2/3 路径与既有校验逻辑零改动
- 910b/910_93 构建隔离性：arch35 目录仍仅 ascend950 编入（TILING_DIR 配对不变），共享层两处
  修改均为平台无关防御/短路补齐，A2/3 UT（11 用例）随 op_host UT 全 PASS 佐证零回归

---
---

# 4.2 复检遗留问题修复报告（第二轮修复，4 项：高 3 / 中 1）

- **日期**：2026-11-22
- **输入**：复检 yaml（4 项遗留：RED-7 / LOG-4 / SEC-4.1 / STYLE-1.6）
- **修复范围**：`op_kernel/arch35/`（2 文件）+ `op_host/arch35/`（1 文件）+ ST 用例表（新增 2 条）
- **环境**：容器 w30038782（Ascend950PR_958b，CANN 9.0.1）

## 修复清单（逐项）

| # | 条目 | 级别 | 修复方式 | 位置 |
|---|------|-----|---------|------|
| 1 | RED-7 | 高 | FlcegZeroWeightGradOut 划分域由字节域改为元素域：totalElems=v×h，elemStart/elemEnd=floor(g×totalElems/aivStride)、GM 落点直接元素下标 wgradGm[elemStart]，chunkBytes=chunkElems×sizeof(TIn) 恒整数倍。原实现 floor(g×totalBytes/aivStride) 字节边界 + off/sizeof(TIn) 整除截断回退，在 totalBytes 非 aivStride 倍数的奇字节边界（v=130,h=1,fp16：totalBytes=260 边界 65 等）产生 1 字节重叠（MTE3 并发写）+ 1 字节空洞（BT=0 全 0 契约破坏） | op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp:73-113 |
| 2 | LOG-4 | 高 | 形状上界拒绝路径裸 OP_LOGE（EZ9999 内部码兜底）→ 正式错误码路由 OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON（EZ0015「单参数 shape size + reason」，development-standard §4「单Tensor shape/rank/size」行）。宏核验四层：① build/third_party/opbase pkg_inc log.h L480 宏定义（do-while + OP_LOGE_WITHOUT_REPORT + REPORT_PREDEFINED_ERR_MSG("EZ0015")）；② log.cpp 注册串 Arglist=param_name,op_name,incorrect_size,reason 逐字匹配；③ compile_commands 实证 include 链 third_party/pkg_inc 优先解析；④ 同仓先例 group_norm_silu/group_norm_grad/rms_norm_quant_v2。逐参数独立上报（bt/h 属 input、v 属 weight，incorrect_size 精确指向首个超界维度），reason 携带上界+纠正建议；保留 GRAPH_FAILED | op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:213-244 |
| 3 | SEC-4.1 | 高 | ReportGemmTilingFailed 的 snprintf（(void) 丢弃返回值，安全函数库违规）→ snprintf_s + 返回值检查（同仓先例 conv_base_numblocks_decision.h FormatString 的 vsnprintf_s 模式；securec 签名返回 int，错误/截断返回 -1，含截断时 reasonBuf 内容不完整不采用）；ret<0 回退静态 FALLBACK_REASON 文案，保证 EZ1008 上报不中断；同时移除不再使用的 `<cstdio>` include | op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:110-136 |
| 4 | STYLE-1.6 | 中 | ProcessDualGemm 内单字母 w（wgrad 任务块内线性偏移下标）→ taskIdxInWgrad（同步更新 w/wgradNCnt 与 w%wgradNCnt 两处引用，附注释与 :174 taskIdxInS1 同款） | op_kernel/arch35/flceg_stage_gemm.h:242-246 |

## 验证结果（容器 w30038782 NPU 实测）

**状态**: ✅ 全部通过（4 项修复 + 全量回归零失败）

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 1. 重编部署 | 通过 | build.sh --pkg --soc=ascend950 → BUILD SUCCESS；官方安装器 --quiet 安装 SUCCESS；vendors md5 校验 417/417 OK（无 MD5_DIFF/MISSING） |
| 2. UT 全量回归 | 通过 | op_host 24/24（含上界校验用例 upper_bound_rejects_oversized_dims——仅断言 GRAPH_FAILED 无需适配）；op_kernel 14/14；合计 38/38 |
| 3. ST Real 全量 | 通过 | 56/56（54 既有 + 2 新增 FIX-RED7）；161001/161002 错误码断言全 PASS；既有 BT=0 用例 SPC-BND-001-HP/MS 零回归 |
| 4. RED-7 专项 | 通过 | FIX-RED7-V130（v=130,h=1，totalBytes=260 与 aivStride=64 不整除，边界 65 等奇字节形态）：断言① inputGradOut numel==0 PASS + 断言② weightGradOut [130,1] 逐元素全 0 PASS；FIX-RED7-V316（v=316,h=1，totalBytes=632，边界 9 等）：两断言均 PASS。输出缓冲为 aclrtMalloc 未初始化内存（CreateDevTensor host=nullptr），空洞缺陷可被真实暴露，全 0 断言通过即缺陷闭合 |
| 5. PyTorch ST 560 | 通过 | 560/560 全 PASS 零回归（CSV L0/L1 508 + 锚定 52） |

**关键指标**:
- ST Real 总用例数: 56（54 既有 + 2 RED-7 专项新增）, 通过: 56, 失败: 0
- PyTorch ST 总用例数: 560, 通过: 560, 失败: 0
- UT 总用例数: 38（op_host 24 + op_kernel 14）, 通过: 38, 失败: 0

**验证过程记录（如实）**:
1. LOG-4 修复首轮编译失败：纯字符串字面量上误加 `.c_str()`（const char[] 无成员函数），改字面量直传后通过
   （对比：同仓先例 group_norm_grad 的 reason 是拼接表达式才需要 .c_str()）。
2. op_kernel UT 全套首跑在既有偶发挂起点 kernel_entry_full_memsave_wave_golden 连续 3 轮挂起（bt=40，
   不经过本次修复的 BT=0 路径与变量重命名点）。单用例隔离验证通过（8790ms PASSED，
   `tmp/fix422_ut_single_memwave.log`）后全套 RUN1 即 14/14 全 PASS——与第一轮记录的"全套偶发挂起、
   重试通过"行为一致，判定为 TmSim 仿真器既有问题（"double free or corruption"/SIGABRT 退出段噪音
   在第一轮通过日志中同样存在，见 fix421 日志 grep 计数 2）。
3. EZ0015 正式码上报的 NPU 运行时日志实证未单独执行：触发需 shape > INT32_MAX 的输入 tensor
   （v=2^31 时 weight 至少 4.3GB），不在本轮验证清单；宏路径以编译通过 + UT GRAPH_FAILED 断言 +
   四层静态核验（宏定义/注册串/include 链/同仓先例）覆盖，与第一轮 EZ1008 同口径。

**证据文件**:
- 构建/部署: `tmp/fix422_build_incremental.log`（BUILD SUCCESS）
- op_host UT: `tests/ut/logs/fix422_ut_ophost_arch35.log`（24/24）
- op_kernel UT: `tests/ut/logs/fix422_ut_opkernel_arch35.log`（14/14）；
  挂起定位证据 `tmp/fix422_ut_single_memwave.log`（单用例隔离运行 PASSED）
- ST Real: `tests/st/logs/fix422_st_real_56.log`（56/56，含 FIX-RED7-V130/V316 断言明细）
- PyTorch ST: `tests/st/logs/fix422_torch_st_full_560.log`（560/560）
- 结果 JSON: `tests/st/results/st_torch_result.json`（560/560，summary.total=560 passed=560）

**新增测试资产**:
- ST 用例表新增 2 条（`tests/st/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp`）：
  FIX-RED7-V130 / FIX-RED7-V316（BT=0 奇字节边界形态全 0 断言，CheckKind::EMPTY_WITH_ZERO_WGRAD）
- 后续 ST Real 基线由 54 条更新为 56 条

