# 代码检视报告

## 检视概览

- 检视文件：12 个
- 代码行数：2430 行
- 发现问题：19 个（高 10 / 中 8 / 低 1）

## 检视意见

### 高（10 个）

#### TOPK-1 必须按语义处理函数返回值

- **严重级别**：高
- **问题描述**：op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:146 将 MatmulApiTiling::GetTiling 的状态返回值以 (void) 强转丢弃。条款明确"仅赋值、强制转换为 void 或记录日志后继续执行依赖成功结果的操作，不构成有效处理"：丢弃状态后 L147-148 立即以 cubeTiling.singleCoreM/N 计算 M/N 网格，经 fillGemmTiling 落入 tilingData 下发 kernel。该兜底注释依赖两条未经验证的假设：(1) GetTiling 失败时不部分改写 cubeTiling——官方文档未声明失败时的写出语义，若失败中途改写字段，收缩后的 singleCoreM/N 与既有 Ka/Kb 组合可能违反 api-matmul"GetTiling 后 M/N/Ka/Kb 须与单核 tile 一致"约束；(2) 注释所称"保持收缩前结果"与实际状态不符——收缩循环已在调用前直接改写 cubeTiling.singleCoreM/N（L119/121/134/136），失败后保留的是"收缩后 M/N + 未重算 Ka/Kb"的混合态而非收缩前结果。其余 A5 代码返回值处理核查无问题：首次 GetTiling（L226-228）失败经 fillGemmTiling 返回 false 并 OP_LOGE+GRAPH_FAILED；kernel 侧 GetTaskRation() 返回值做 >0 防御（flceg_stage_gemm.h:125、flceg_stage_vector.h:126）；共享层 A5 修改段（分发桩弱符号判别、op_api 空 tensor Fill 路径）全 CHECK_RET/判空。（疑似，建议人工确认）
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:139-148
- **修改建议**：按接口契约处理失败状态：接收 GetTiling 返回值，若为 -1 则记录日志并按声明的兜底路径显式回退（如恢复收缩前 singleCoreM/N 或保持现状并 OP_LOGW 标注），至少不得以 (void) 静默丢弃；同时修正注释中"保持收缩前结果"的表述与实际保留状态（收缩后 M/N + 未重算 Ka/Kb）的差异，并向 CANN 侧确认 GetTiling 失败时 cubeTiling 的写出语义。

#### TOPK-2 使用GetInputDesc获取Dtype context获取Shape

- **严重级别**：高
- **问题描述**：op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:169-170 为获取 dtype 元数据调用 TilingContext::GetInputTensor 并解引用其返回的 Tensor 对象取 GetDataType()（inDtype/idxDtype），直接命中条款错误示例模式"为取元数据而调用 GetInputTensor"。条款要求 Dtype 必须从 GetInputDesc 返回的输入描述获取。经核实：(1) 本环境 CANN 9.1.0 头文件 exe_graph/runtime/extended_kernel_context.h:25 提供 TilingContext 可用的 GetInputDesc（返回 CompileTimeTensorDesc*，含 GetDataType）；(2) 头文件对 GetInputTensor 的契约注释为数据访问接口——"若算子被配置为'tiling'数据依赖，则返回的Tensor对象中保存了Host内存地址；反之，内存地址为nullptr"，其对象在本阶段的元数据可用性属未承诺行为，条款明确"不能假设在融合规则、InferShape、Tiling 等不同阶段都存在可用的输入 Tensor 数据"；(3) 本仓 arch35 同期先例（matmul/transpose_batch_mat_mul/op_host/op_tiling/arch35/transpose_batch_mat_mul_tiling_advanced.cpp:46-47）即采用 context.GetInputDesc(0)->GetDataType() 取 dtype，本算子未对齐。dtype 取值下游驱动 ASCENDC_TPL_SEL_PARAM 的 TilingKey 编码（L190）与 FLCEG_DTYPE_MAP 的 GEMM dtype 映射（L215），取值路径违反阶段契约。Shape 获取侧（L158-159 GetInputShape→GetOriginShape、L165 GetOptionalInputTensor 仅做空指针存在性判定）符合条款要求，不判。共享层文件 8-10 的 A5 修改段（def 950 注册块、tiling 分发桩、op_api 平台门控）无元数据获取代码，不涉及。
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:164-190
- **修改建议**：将 L169-170 改为经 GetInputDesc 获取 dtype（对齐仓内 arch35 先例 transpose_batch_mat_mul_tiling_advanced.cpp:46-47 的 context.GetInputDesc(idx)->GetDataType() 写法），并在解引用前按条款处理描述缺失（如 const auto inputDesc = context->GetInputDesc(FLCEG_INPUT_IDX); 判空后取值），确保元数据获取与数据访问分离、不依赖 GetInputTensor 的阶段可用性。

#### HOST-3 获取的 platform 参数必须校验取值合法性

- **严重级别**：高
- **问题描述**：【主问题：op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:181-184（A5 全新实现，全量检视）】
1) GetPlatformInfo() 返回裸指针未判空：CANN 9.1.0 头文件 gert::TilingContext::GetPlatformInfo()
   （/usr/local/Ascend/cann-9.1.0/x86_64-linux/include/exe_graph/runtime/tiling_context.h:438-449）
   实现存在两条返回 nullptr 的路径（compute_node_info 为空 / 输入 anchor 为空）；PlatformAscendC
   构造函数仅存裸指针不校验（platform_ascendc.h:98），后续 GetCoreNumAic/GetCoreNumAiv 均经该指针
   取值，空指针即解引用崩溃——命中条款反例3（ops-math PR#319 同类模式）。
2) aicNum/aivNum（uint32_t 运行期查询，可返回 0）无 == 0 拦截：查询失败/非目标平台/框架异常时
   取 0，blockDim = min(aicNum, aivNum) = 0（行184），随后 context->SetBlockDim(0)（行208 BT=0
   短路路径 / 行311 主路径）为非法启动配置；tilingData->blockDim 下发 kernel 侧作除数
   （op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp:66-67 GetBlockIdx()*totalBytes/blockDim），
   任一核数为 0 即传播为运行期故障——命中条款反例1（coreNum 未校验直接使用，ops-math PR#93 同类）。
   类型语义：uint32_t 应按 == 0 拦截（条款注意事项1），当前完全无校验。
【次问题：op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp:590（共享层本次 A5 新增运行期 soc 分发桩，检视范围内）】
platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetCurNpuArch() 同样未判空即经指针
取架构值；分发桩先于全部 tiling 分支执行，platformInfo 为空时在此首先崩溃。
【防御核验（负向证据查证结果）】文件6 全文（336 行）无任何针对平台参数的 OP_CHECK_IF/条件拦截
（仅有 dtype 组合校验 171-178 与 GEMM GetTiling 失败检查）；调用链上游（共享层分发桩 585-605）亦
无校验；未使用 tiling_base 基类（无框架基类同项校验可引用）。仓内防御先例证明该拦截为既有规范：
activation/hard_swish_grad/op_host/arch35/hard_swish_grad_tiling_arch35.cpp:59（OP_CHECK_IF(coreNum == 0)，
同为 arch35 形态）、experimental/activation/mish_grad/op_host/mish_grad_tiling.cpp:54 与 relu_grad_tiling.cpp:49
（GetPlatformInfo() == nullptr 判空）、matmul/transpose_batch_mat_mul/op_host/op_tiling/
transpose_batch_mat_mul_tiling.cpp:55-57（OP_TILING_CHECK 判空后使用）。
【范围说明】A2/3 基线 tiling 函数（tiling.cpp:29/82、355/358）同类无校验属历史代码，按本次范围
约定不判，仅判 A5 新增代码（file 6 全量 + file 11 分发桩）。关联防御提示（条款注意事项5）：本文件
platform 值未参与无符号减法、blockDim 已为 min 钳制，无附加提示项。

- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:180-208
- **修改建议**：按条款标准拦截写法补齐校验，两处修改：
1) op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:181 改为判空后构造，并在
   获取核数后按无符号类型语义（== 0，禁 <= 0）拦截：
   auto platformInfo = context->GetPlatformInfo();
   OP_CHECK_IF(platformInfo == nullptr,
       OP_LOGE(context->GetNodeName(), "[flceg-arch35] platformInfo is nullptr."),
       return ge::GRAPH_FAILED);
   auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
   const uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
   const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
   OP_CHECK_IF(aicNum == 0, OP_LOGE(context->GetNodeName(),
       "[flceg-arch35] aicNum must be > 0, got %u.", aicNum), return ge::GRAPH_FAILED);
   OP_CHECK_IF(aivNum == 0, OP_LOGE(context->GetNodeName(),
       "[flceg-arch35] aivNum must be > 0, got %u.", aivNum), return ge::GRAPH_FAILED);
   const uint32_t blockDim = aicNum < aivNum ? aicNum : aivNum;
2) 共享层分发桩 fused_linear_cross_entropy_loss_grad_tiling.cpp:590 同款判空后再取架构：
   auto platformInfo = context->GetPlatformInfo();
   OP_CHECK_IF(platformInfo == nullptr,
       OP_LOGE(context->GetNodeName(), "platformInfo is nullptr."), return ge::GRAPH_FAILED);
   const auto curNpuArch = platform_ascendc::PlatformAscendC(platformInfo).GetCurNpuArch();
仓内参考实现：hard_swish_grad_tiling_arch35.cpp:57-60（coreNum==0 拦截）、
mish_grad_tiling.cpp:53-55（GetPlatformInfo 判空）。


#### LOG-4 错误码语义、目标版本注册与 Arglist 必须匹配

- **严重级别**：高
- **问题描述**：[P1] 合入阻塞：文件1（arch35 tiling 全新实现，全量检视范围）三处 GEMM tiling 失败出口（L242 dgrad、L251 wgrad、L269 fwd）使用裸 OP_LOGE 上报，正式语义退化为内部码 EZ9999。静态证据链：(1) 实际 include 链叶子已核实——本仓构建依赖 build/third_party/opbase/pkg_inc/op_common/log/log.h L126-130 定义 OP_LOGE = OP_LOGE_WITHOUT_REPORT + REPORT_INNER_ERR_MSG("EZ9999")，后者经 base/err_msg.h L66-67 调 error_message::ReportInnerErrMsg，为真实 ErrorManager 正式上报（非纯 PLOG）。(2) 根因类别为「合法输入下 Tiling 执行失败」：输入已过 op_api 全量参数校验（161001/161002 路径），MatmulApiTiling::GetTiling 算法失败，按 cann-error-code-standard/references/development-standard.md §4 路由表应映射 EZ1008（必携 opName、Tiling 函数/key、reason/rc）。(3) EZ1008 目标版本注册已核实：libnnopbase.so 内注册串 "ErrCode":"EZ1008"、"ErrMessage":"Failed to execute operator %s. Reason: %s."、"Arglist":"opName, reason"；documented-error-codes.json 亦收录 EZ1008（920beta2 文档 URL）。(4) 下层 MatmulApiTiling::GetTiling 失败仅返回 -1 不上报（libtiling_api.a 的 matmul_tiling*.o 经 nm 核实无 ErrorManager/日志符号引用），本层为根因事实持有层与唯一可首报层，却以 E*9*** 内部码兜底，违反 development-standard §2.4「E*9*** 是内部码模式，不是新开发路径的可选语义码」及 §7 合法入口优先级。(5) 反汇编核实（libnnopbase.so NnopbaseExecutorTilingAndUpdateBinInfo，0x2ddde5-0x2dddf2 处 lea EZ1008 串 → call ReportPredefinedErrMsg，0x2ddd15 处 reason 串 "Failed to execute tiling function" 参与消息拼接）：运行时对该失败路径本会上报正式 EZ1008，被 op 侧 EZ9999 首报抢占，用户可见首错从正式执行错误码退化为内部码。dtype 兜底出口（L171-178）经评估为不可达防线（aclnn 路径上游 161002 正式首报已核实、图路径受 def dtype bin 约束），按真实内部不变量处理，不计违规。未验证项（静态检视边界）：负向日志、运行时首错唯一性、EZ1008 在目标构建的运行期实际生效。
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:237-271
- **修改建议**：三处 GetTiling 失败出口（L242/251/269）消除 EZ9999 内部码兜底，保持 ge::GRAPH_FAILED 公开返回值不变：方案A（推荐，最小改动）——改为 OP_LOGE_WITHOUT_REPORT 仅保留 PLOG 上下文并 return ge::GRAPH_FAILED，让运行时对该失败路径的正式 EZ1008 上报（已反汇编核实）成为首错，消息同步补充 m/n/k 实际值（bt/h/v 本层可得）；方案B——本层直接正式上报：REPORT_PREDEFINED_ERR_MSG("EZ1008", {opName, reason}) 逐字匹配已核实的注册 Arglist（opName, reason），reason 携带具体 Tiling 函数名（dgrad/wgrad/fwd）与 rc。dtype 兜底出口（L173）如需增强可换用 OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON（EZ0020，目标 log.h L595+ 宏与注册已核实），但按不可达防线评估为可选项。选路说明：本建议为「合法输入下Tiling执行失败」的 expected-reason 选路（单参数 reason），EZ1008 在 920beta2 文档与目标 libnnopbase.so 注册均可见；未验证项：最小受影响编译、代表性负向测试、运行时首错唯一性（需负向用例触发 GetTiling 失败后核对 ErrorManager 首错码）。

#### MC2-7.7 容量、地址和分块计算不能溢出或除零

- **严重级别**：高
- **问题描述**：【缺陷：bt/v/h 由 uint64 无上界校验直接窄化 uint32，spec 合法大 shape 静默错果】arch35 tiling 以 uint64 读取 bt/h/v（tiling_arch35.cpp:160-162，spec 上界 2^63-1），全函数无任何上界校验（仅 :202 bt==0||h==0 空值短路），随后在网格/编排参数计算中多处 static_cast<uint32_t> 窄化：dgrad m/n/k=bt/h/v（:239-240）、wgrad m/n/k=v/h/bt（:248-249）、fwd n/k=v/h（:266-267）、stripeCnt（:274 按 uint32 bt）、cb/vecRowCnt/vecColCnt/vecColTail（:288/295-298）。当 V 或 H > 2^32（spec 合法；工作集约 3×8.6GB，大内存 950 可分配）时网格按截断值计算，而 wsUSize/wsLogitsSize 按全值 int64 计算（:302-304）——workspace 按全量 V 分配、kernel 仅按截断 V 写入：weightGradOut 其余列永不写（垃圾）、dgrad K 维按截断值累加（错误结果），且不报任何错误。BT>2^32 因 U≥BT×256B（≥1TB）实际不可达，如实注明。对照：A2/3 两条 tiling 路径均有显式 BT/V/H 上界校验并 return GRAPH_FAILED（tiling.cpp:210-232/:514-517），arch35 经 soc 分发桩（tiling.cpp:593-595）完全绕过，A5 路径无任何上界防护。【无缺陷部分如实注明：除零防护完整——h==0/bt==0 短路、GetTaskRation≤0 取 1（flceg_stage_gemm.h:125、flceg_stage_vector.h:126）、CeilDiv 除数来自 GetTiling 保证 ≥16、colCnt/dgradNCnt/wgradNCnt/fwdNIdxCnt 在 H/V≥1 时 ≥1；kernel 侧 GM 偏移全 int64；wsUSize int64 乘法在可分配内存（≤~TB 级）内不溢出】
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:237-256
- **修改建议**：在 FusedLinearCrossEntropyLossGradTilingArch35 入口读取 bt/v/h 后、任何 uint32 窄化前增加上界校验（对齐 A2/3 业务上界或至少限定 ≤ INT32_MAX），超界 OP_LOGE 携带实际值并 return ge::GRAPH_FAILED；或将 m/n/k、网格与尾块计算全程提升 int64 后再做受校验保护的窄化。错误码选路声明（依据 cann-error-code-standard 的 SKILL.md、references/development-standard.md §4/§2.7、references/documented-error-codes.json 三件）：shape 越界属参数错误语义类别，首选 op_api 层 161002（ACLNN_ERR_PARAM_INVALID，opdev/op_errno.h 实义宏，本地 CANN 9.1.0 头文件核实）在 CheckShapeValid 前置拒绝（跨参数选路）；如需 Tiling 层独立上报，documented-error-codes.json（920beta2）无匹配注册项，编号正式分配前不得编造，按 EZ1008/EZ1009 语义类别提请注册。

#### TOPK-11 在使用SyncAll的场景需要使用SetScheduleMode设置BATCH_MODE_SCHEDULE

- **严重级别**：高
- **问题描述**：kernel 实际执行 SyncAll 而 Host 侧 tiling 成功路径未设置 BATCH_MODE_SCHEDULE。Kernel 侧执行点：highPerf 模式段2→段3 屏障 SyncAll()（op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp:136）；memSave 模式 wave 循环内每轮两次 SyncAll()（同文件:160、164）。两模式的 tiling 均由 FusedLinearCrossEntropyLossGradTilingArch35 主成功路径承载（tiling_arch35.cpp:311-333）：SetBlockDim 后直接 return ge::GRAPH_SUCCESS，全程无 SetScheduleMode 调用；短路路径（bt==0/h==0，L202-212）kernel 在任何 SyncAll 之前全核 return，不触发本条。经核实：(1) 官方 SetScheduleMode 文档约束（CANN 9.3.0-beta.1 gert TilingContext）："在使用多核同步功能时，如果算子运行在多stream场景下，必须通过SetScheduleMode(1)使能batchmode模式，否则会触发死锁问题，导致流程卡死"；(2) 本环境 CANN 9.1.0 tiling_context.h:226 提供 TilingContext::SetScheduleMode（返回 graphStatus，需按返回值处理失败）；GetScheduleMode 文档确认缺省 schedule_mode=0 为普通模式，非 batchmode；(3) 全仓 grep（ops-nn-a5 及共享层）无任何 SetScheduleMode 调用，本算子 DESIGN.md/POC_CONCLUSIONS.md 亦未提及调度模式配置——P-3 仅验证单流场景 ST 通过（21/21），未覆盖多流；(4) def 950 注册的 ExtendCfgInfo("softsync.flag","true") 为 def 级构建/装载配置，非 tiling 上下文的调度模式，不构成等价配置；(5) memSave 的 SyncAll 位于 if ASCEND_IS_AIV 内（AIC 分区在 KfcServer 服务循环不执行用户代码，屏障为 AIV-only），同步仍实际发生，本条要求同样适用。多流场景下该缺失可能导致卡死。
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:305-333
- **修改建议**：在 FusedLinearCrossEntropyLossGradTilingArch35 主成功路径的 return ge::GRAPH_SUCCESS 之前（SetBlockDim 后、两模式公共收尾处）增加调度模式设置并按返回值处理失败：const auto ret = context->SetScheduleMode(BATCH_MODE_SCHEDULE /*=1*/); if (ret != ge::GRAPH_SUCCESS) { return ret; }；短路路径（bt==0/h==0）kernel 不执行 SyncAll 可不设置。落地前以 ascendc-docs-search/官方文档核对当前 CANN 版本（本机 9.1.0 tiling_context.h:226 已提供该接口）的调用方式与取值语义，并在多流场景补充验证。

#### MC2-2.3 分块和尾块处理不能遗漏数据或越界

- **严重级别**：高
- **问题描述**：【缺陷：aclnn 空输入短路（A5 修改块，issue_20261121 修正）遗漏 inputGradOut 覆盖】短路条件为 input 或 weight 任一为空（aclnn:299），但 Fill 清零仅覆盖 weightGradOut（:300-315）；当 weight 为空（V=0，H>0，BT>0）时 inputGradOut [BT,H] 非空却无任何写入，:318 直接 return ACLNN_SUCCESS，输出保留宿主垃圾。数学上 inputGradOut = U·weight，K=V=0 → 全零矩阵，应清零或入口拒绝。可达性：V≥128 下界校验带 `and inputs.softmaxOptional != nullptr` 条件（aclnn:178-181），仅覆盖 highPerf；weight 为空的残留路径必为 memSave（softmax 空），无 V 下界拦截，V=0/BT=1/H=1 微小张量即可触发。该块为 A5 修改部分（git diff a50c0c588..HEAD 证实），在检视范围内。【kernel 侧尾块逐项核验无缺陷：BT=13 位图尾块仅读前 BT bit、byteCnt 精确覆盖 [r0,r0+rows)（flceg_stage_vector.h:176-177/280-281）；V=128 下界 cb=128 单列块（UT:662-666）；cb=1024 列尾 V=1025→colCnt=2/colTail=1（UT:406）；GEMM M/N 尾块 min(sc,剩余)（flceg_stage_gemm.h:176-178/226-227/239-240）；stripe/wave 尾块 rowsInStripe 封顶（:236-239）；轮转映射 stride=AIV 总数、每任务恰执行一次；ST SPC-BND-001~004 两模式实证】
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_host/op_api/aclnn_fused_linear_cross_entropy_loss_grad.cpp:299-319
- **修改建议**：两处并用：(1) 对称补齐短路分支——weight 为空（V=0）且 inputGradOut->Size()!=0 时，按本分支既有 Fill+ViewCopy 模式对 inputGradOut [BT,H] Fill 0（K=V=0 的数学结果为全零）；(2) 在 CheckShapeValid 将 V≥128 校验扩展至 memSave 模式（移除 and inputs.softmaxOptional != nullptr 条件，与 spec global_constraints 一致，非法输入返回 161002）。错误码引用依据：cann-error-code-standard 的 SKILL.md、references/development-standard.md（§4 参数错误由 op_api 层首报路由）、references/documented-error-codes.json（920beta2 334 码不含 ACLNN 161xxx 段；161002=ACLNN_ERR_PARAM_INVALID 为 opdev/op_errno.h 实义宏，本地 CANN 9.1.0 头文件核实）。

#### KERNEL-5 禁止写死硬件参数

- **严重级别**：高
- **问题描述**：flceg_stage_vector.h 中 4 处（L159、L214、L251、L320）在 DataCopyExtParams 的 UB 侧 stride 换算中以 裸数字 32 参与 DataBlock（32 字节）块粒度计算，形如 static_cast<int64_t>((pitch - cols) * sizeof(float) / 32) （L159/L251 为 GM→UB dstStride 换算，L214/L320 为 UB→GM srcStride 换算）。DataBlock 32B 为架构不变量 硬件粒度，KERNEL-5 明确要求架构不变量以具名常量或系统 API（GetDataBlockSizeInBytes()）引用、禁止裸 32 参与对齐/块粒度计算（条款错误示例 4 同型：totalBytes / 32）。当前数值与 DAV_3510 实际 DataBlock 大小一致， 无正确性缺陷，但违反条款对架构不变量的引用形式要求（不可检索、不可移植、无法随系统 API 适配）。 其余硬件参数来源合规：核数 blockDim 经 tilingData 下发（Host 侧经 PlatformAscendC GetCoreNumAic/Aiv 运行期获取），blockIdx/ration 经 GetBlockIdx()/GetTaskRation() 动态获取；FLCEG_ZERO_BUF_BYTES=4096 与 FLCEG_MASK_BUF_BYTES=64 为搬运块/暂存区尺寸，不命中任何代际硬件规格，不判违规；FLCEG_ALIGN_UNIT=16 为具名常量且注释架构依据（fp32 行 64B/fp16·bf16 行 32B），合规。op_host/arch35 2 文件为 Host 侧（本条款 适用侧别 Kernel，不适用），其核数经 PlatformAscendC 运行期获取；CMakeLists.txt 无硬件参数写死。
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_kernel/arch35/flceg_stage_vector.h:152-161
- **修改建议**：在 flceg_stage_vector.h 增加具名常量并替换 4 处裸 32：constexpr uint32_t FLCEG_DATA_BLOCK_BYTES = AscendC::GetDataBlockSizeInBytes();（或具名 constexpr 32 并注释「DataBlock 32B 架构不变量」架构依据）， 将 L159/L251 的 (pitch - cols) * sizeof(float) / 32 与 L214/L320 的 (pitch - cols) * sizeof(TIn) / 32 统一改为除以该具名常量，消除裸数字参与块粒度对齐计算。

#### TOPK-6 融合规则/InferShape/Tiling外部输入校验

- **严重级别**：高
- **问题描述**：A5 路径存在 dtype 与实现分支不一致且无任何一层校验拦截的输入组合：target_mask 为 DT_BOOL 时被静默误读。证据链：(1) op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json（A5 注册按 D-3 决策继承 A2/3 的 8 bin 同集）中 4 个 bin 的 target_mask dtype 为 bool，即 950 平台 bool 输入可合法派发；(2) 共享 op_api（基线）CheckDtypeValid/CheckShapeValid 显式接受 DT_BOOL 且要求 numel==BT（每元素一个布尔值的 per-element 语义）；(3) 基线 A2/3 kernel 按编译宏分支区分两种语义（fused_linear_cross_entropy_loss_grad_high_perf.h:181-185：DTYPE_TARGET_MASK==uint8_t 走 GetBoolFromUint8Tensor 位图解包，否则按 per-element GetValue 读取）；(4) A5 arch35 kernel 无 target_mask dtype 维度——TPL KEY 仅 T_IDX/T_IN/MODE（flceg_tiling_key.h），maskGm_ 固定 GlobalTensor<uint8_t> 且一律按 LSB-first 位图解包（本 snippet L176-198：byteStart=r0>>3、byte=(mbyte>>(globalBit&7))&1），对 BOOL [BT] 张量将把每 8 个样本的掩码错误地取自单个 bool 元素的各比特（样本 0 取 bool[0]，样本 1-7 恒取 0），BT>8 时结果静默错误；(5) arch35 tiling 的 dtype 校验仅覆盖 input/masked_target（tiling_arch35.cpp:169-178），从不校验 targetMask dtype，spec.yaml 契约 targetMask dtype_set=[uint8]（位图语义）但 950 注册与 A5 实现未对齐。条款要求"类型组合……与所选实现分支之间是否一致"，且"若契约明确排除了某类输入，应能找到对应的输入约束或上游保证"——上游 op_api 校验明确放行 BOOL，不构成对本风险的覆盖。修复需三层任选其一并在 tiling 层显式拒绝其余组合。
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_kernel/arch35/flceg_stage_vector.h:174-201
- **修改建议**：三选一闭环：(a) arch35 tiling 增加 targetMask dtype 校验——非 DT_UINT8 即 OP_LOGE+return GRAPH_FAILED（对齐 spec dtype_set=[uint8] 契约）；或 (b) 按 spec 修订 950 注册面，ascend950 binary.json 与 def 950 配置裁剪掉 bool bin（继承声明不重复，可通过独立 950 dtype 集实现）；或 (c) kernel 侧对齐基线做法，以 per-bin 编译宏（如 DTYPE_TARGET_MASK）增加 BOOL per-element 分支并在 TPL KEY 增补该维度。另建议同步复核 op_api 仅在 highPerf 模式门控 V>=128 校验（CheckShapeValid L178）与 spec global_constraints"V >= 128"无条件约束的差异，memSave 模式 V<128 目前无任何一层拦截。

#### RED-2 外部数据作为数组索引时必须确保在数组大小范围内

- **严重级别**：高
- **问题描述**：BT=0 短路清零路径 FlcegZeroWeightGradOut（op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp:61-88）以
GetBlockIdx() 对 blockDim 作除法划分 GM 写区间（L66-67）。本算子为 KERNEL_TYPE_MIX_AIC_1_2（AIC:AIV=1:2，
主文件 L99，POC 实测 aic=32/aiv=64 → host 侧 blockDim=min(aicNum,aivNum)=32 为核组数），而 CANN 头文件
asc/impl/basic_api/dav_3510/kernel_operator_sys_var_impl.h:64-77 的 GetBlockIdxImpl 在 AIV 分区返回
get_block_idx()*get_subblockdim()+get_subblockid()，即 AIV 全局核号 ∈ [0, blockDim×2)（仓内先例
conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_util.h:38-40 在 AIV 侧以
GetBlockIdx()>>1 换算印证；本算子 gemm/vector 段自身按 aivStride_=blockDim×GetTaskRation() 轮转同语义）。
该函数由全部 AIV 执行（主文件 L110-113 if ASCEND_IS_AIV），核号 g ∈ [blockDim, 2×blockDim) 时
byteStart = g×totalBytes/blockDim ≥ totalBytes（=V×H×sizeof(TIn)，weightGradOut [V,H] 总字节数），
L79-86 循环经 DataCopyPad(wgradGm[off/sizeof(TIn)], ...) 写入张量末尾之后的 GM 区域——
越界写总量约 totalBytes 字节（每核 totalBytes/blockDim），可踩踏相邻 GM 分配。
aclnn 入口 BT=0 时被 op_api 空张量拦截走 host Fill（aclnn_fused_linear_cross_entropy_loss_grad.cpp:299-319），
但图模式/GE 直发 tiling（arch35 tiling bt==0 短路返回 SUCCESS 并发射 kernel）与 UT 直调路径可达。
L68 byteEnd<=byteStart 防御仅覆盖空区间，不覆盖越上界。

- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp:59-88
- **修改建议**：方案一（推荐）：按 AIV 总核数划分——分母改用 blockDim×GetTaskRation()（与 gemm/vector 段 aivStride_ 同源，
见 flceg_stage_gemm.h:124-125），使核号域 [0, blockDim×ration) 与划分粒度一致；
方案二：区间钳制——byteEnd 取 min(byteEnd, totalBytes)，byteStart ≥ totalBytes 时 return
（参照仓内先例 conv/conv3d_backprop_filter_v2/op_kernel/arch35/conv3d_backprop_filter_v2/
conv3d_backprop_filter_v2_init_output.h:54 「if (GetBlockIdx() >= usedCoreNum) return;」核号范围防御）。


### 中（8 个）

#### GEN-1.3 清理无效冗余代码（不可达/重复调用链/只写不读/无效校验）

- **严重级别**：中
- **问题描述**：只写不读成员字段：FlcegTilingData::tilingKey 在 tiling_arch35.cpp:198 赋值后全仓无任何读取点（kernel 侧 TilingKey 分发由 ASCENDC_TPL_SEL 宏机制完成、不读该字段，host 侧 OP_LOGI 亦不打印）；FlcegTilingData::wsLogitsSize 在 tiling_arch35.cpp:306 赋值后同样无读取点（:313-323 日志打印的是同名局部变量，kernel 侧 flceg_stage_vector.h:119-120/flceg_stage_gemm.h:133-134 仅消费 wsUSize）。两字段为 Host 只写不读，需确认是否为调试/ABI 镜像目的保留（retained-with-reason）或删除。另查：全部函数有真实调用链（1.3.1 无命中）；成员字段除上述两处外均被读取；fillGemmTiling 三次调用参数各异、非重复计算链；无宽松于平台契约的无效校验。（疑似，建议人工确认）
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:192-207
- **修改建议**：若 tilingKey/wsLogitsSize 为运行期诊断镜像或 ABI 预留，在 flceg_tiling_data.h:40/73 声明处补充 retained-with-reason 注释（明确 kernel 不消费、供调试/对账用）；否则删除这两个字段并同步删除 tiling_arch35.cpp:198/306 及短路路径 :205 的赋值行，缩减 tiling 载荷。

#### LOG-6 失败返回路径需有明确首报责任和可操作诊断

- **严重级别**：中
- **问题描述**：文件1（arch35 tiling 全新实现）三处 GEMM tiling 失败出口（L242 dgrad、L251 wgrad、L269 fwd）首报责任明确（本层持有根因事实：下层 GetTiling 静默仅返回 -1，nm 核实无 ErrorManager 引用；且上层运行时会包装上报 EZ1008，反汇编核实）且存在上报（裸 OP_LOGE→EZ9999，语义问题已由 LOG-4 以 [P1] 报告），但可操作诊断字段缺失：消息仅有组件名（dgrad/wgrad/fwd + MatmulApiTiling），未携带本层可得的 m/n/k 实际值（bt/h/v）与原始 rc（-1），按 development-standard §6 消息字段规范（下层调用须携带 API 名称与未经丢失的原始 rc；Why=actual/reason）用户无法从日志确定修复方向，命中本条注3「首报存在仅缺诊断字段」路径，按本条中严重级别报告并提请人工确认。缓解因素：GetTiling 仅返回 -1 不提供失败原因，reason 字段在本层客观不可得，诊断增强的现实上限为补充 m/n/k 与 rc。附带记录缺口（不判违规）：文件5 A5 变更块 BT=0 Fill 清零路径的 6 处 CHECK_RET(x!=nullptr, ACLNN_ERR_INNER_NULLPTR) 失败出口为纯透传模式（OP_LOGE_WITHOUT_REPORT 仅 PLOG + errno），下层（executor AllocScalar/ConvertToTensor/AllocIntArray、l0op::Fill/ViewCopy）首报责任未能从可得源码核实（闭源库），按 development-standard §5 该层通常只补上下文，模式与 LOG-6 正确示例一致，建议负向测试确认下层首报。dtype 兜底出口（L171-178）为不可达防线且消息已携带实际 dtype 值，不报。正常空张量早退（L202-212 BT=0/H=0 短路 + 文件5 空输入短路 Fill 清零）按契约排除。（疑似，建议人工确认）
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:237-271
- **修改建议**：三处失败出口消息补充本层可得的诊断字段，保持 ge::GRAPH_FAILED 返回值不变：如 "[flceg-arch35] dgrad MatmulApiTiling failed, m(bt)=%lu, n(h)=%lu, k(v)=%lu, rc=-1."（wgrad/fwd 同理，fwd 附 R=128）；建议与 LOG-4 修复联动——改用 OP_LOGE_WITHOUT_REPORT 后由运行时 EZ1008（reason 携带 "Failed to execute tiling function"）承担正式首错，本消息降级为 PLOG 上下文并保留上述字段。文件5 BT=0 块的 6 处 CHECK_RET 出口：模式符合 development-standard §5 包装层「只补上下文」契约，建议以负向用例（模拟 executor alloc/l0op::Fill 返回 nullptr）确认下层首报后闭环；未验证项：负向日志与运行时首错唯一性。

#### GEN-4.2 禁止使用魔鬼数字/字符串

- **严重级别**：中
- **问题描述**：非豁免裸数字多处出现且未具名：(1) 每 wave stripe 数 2 在 flceg_stage_gemm.h:143（const uint32_t s0 = wave * 2）、flceg_stage_vector.h:331 同款、tiling_arch35.cpp:276（CeilDivU32(stripeCnt, 2)）三处重复且均未命名；(2) tiling_arch35.cpp:302 的 * 2（input dtype 字节宽）与 :304 的 2 *（双缓冲槽数）、* 4（float 字节宽）应使用 sizeof 或具名常量；(3) flceg_stage_vector.h:168 的 3 * rb_ * sizeof(float) 中 3 为辅助行段个数（grad/lmax/lsum）；(4) tiling_arch35.cpp:198 的 KEY 编码位宽 mode*4 + inDtype*2。部分位置虽有行内注释说明语义，但均未以命名常量表达；同值 2 承载三种不同语义（stripe 数/槽数/字节宽）放大维护风险。（疑似，建议人工确认）
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:301-311
- **修改建议**：定义并复用语义常量：STRIPES_PER_WAVE = 2（替换三处 wave*2 与 CeilDivU32(stripeCnt,2)）、IN_DTYPE_BYTES = 2 与 FLOAT_BYTES = sizeof(float)（替换 :302/:304 workspace 计算）、AUX_ROW_SEG_CNT = 3（替换 flceg_stage_vector.h:168）、KEY_STRIDE_MODE = 4 / KEY_STRIDE_IN = 2（替换 :198 KEY 编码式）。

#### STYLE-1.7 算子 Kernel 符号遵循固定命名约定

- **严重级别**：中
- **问题描述**：Kernel 命名空间与 TilingData 结构名偏离固定约定：(1) 命名空间为小写缩写 namespace flceg（flceg_stage_gemm.h:49、flceg_stage_vector.h:39），约定为 Ns{OpName} 大驼峰——仓内既有 kernel（含 arch35）普遍遵循，如 NsSoftplusV2、NsHardSwish、NsHardSwishGrad、NsHardSigmoidGrad、NsAddExample 等 100+ 处；仓内非 Ns 先例亦为大驼峰全名（如 transpose_batch_mat_mul 的 TransposeBatchMatmulSpace/TransposeBatchMatMulAdvanced），小写缩写形态无先例。(2) TilingData 结构命名为 FlcegTilingData（flceg_tiling_data.h:35）使用算子名缩写，而仓内 arch35 同类结构均为全名 {OpName}TilingData：FusedMatMulTilingData、MatMulV3TilingData、SparseTensorDenseMatMulTilingData、QuantBatchMatmulInplaceAddTilingData、FusedQuantMatmulSwigluTilingData，且本算子 A2/3 基线亦为全名（FusedLinearCrossEntropyLossGradHighPerfTilingData，根 tiling.cpp:28）。其余符号符合约定：入口 fused_linear_cross_entropy_loss_grad 全小写下划线=注册名（TPL 模板机制）、张量成员 {name}Gm_/{name}Que_ 风格统一、流程方法 Init/Process* 大驼峰动宾结构。
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_kernel/arch35/flceg_stage_gemm.h:49-60
- **修改建议**：命名空间改为 namespace NsFusedLinearCrossEntropyLossGrad（与仓内 Ns{OpName} 约定一致）；TilingData 结构改为 FusedLinearCrossEntropyLossGradTilingData；同步更新定义与引用处（fused_linear_cross_entropy_loss_grad.cpp:121/128/145/151、tiling_arch35.h:26-27、tiling_arch35.cpp 全文、flceg_stage_gemm.h:56/107 等使用点）。若经 1.3R 评审决定保留 FLCEG 缩写体系，则需在仓内登记该缩写先例并全算子族统一（含 namespace 改为 NsFlceg 的大驼峰形态）。

#### STYLE-1.6 命名含义明确，禁止模糊缩写，风格统一

- **严重级别**：中
- **问题描述**：单字母命名非循环变量：flceg_stage_gemm.h:169 const uint32_t u = t - blocks0; 与 flceg_stage_vector.h:346 const uint32_t u = t - tiles0;——u 无行内注释、含义（stripe s1 任务块内的线性偏移下标）无法从名字推断，且与本算子核心中间矩阵 U（U = P·grad − onehot·maskBit）语义冲突，读者易误解为 U 矩阵相关量；单字母命名仅允许循环计数（i/j）与数学约定俗成场景，此处为派生下标不属豁免。另附次要建议：tiling 字段 vecBtTile/vecVTile 在 kernel 侧成员命名为 rb_/cb_（flceg_stage_vector.h:82-83 依赖注释做映射），Host/Kernel 同一数据未保持同一单词，跨侧对照成本增加（有注释缓解，供一并统一）。
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_kernel/arch35/flceg_stage_gemm.h:159-176
- **修改建议**：将 flceg_stage_gemm.h:169 与 flceg_stage_vector.h:346 的 u 重命名为 taskIdxInS1（或 s1TaskOff），消除与 U 矩阵的语义冲突并自解释；跨侧命名建议 kernel 成员直接沿用 tiling 字段名 vecBtTile/vecVTile（或两侧统一改为 rowTile/colTile 并保持注释映射），使同一数据在 tiling 结构体、Kernel 成员、局部变量中同名同风格。

#### RED-1 确保除法和余数运算不会导致除以零的错误

- **严重级别**：中
- **问题描述**：op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp:66-67（FlcegZeroWeightGradOut）以 tilingData->blockDim
作除数（int64 除法）。blockDim 由 op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:184
「blockDim = aicNum < aivNum ? aicNum : aivNum」（GetCoreNumAic/GetCoreNumAiv 硬件参数派生）计算并经 L199 填入
tiling，Host 侧全文无 aicNum/aivNum/blockDim 非零校验——不符合红线「Host 侧获取的硬件参数用作除数前必须校验
其非零」及「TilingData 字段：Host 侧已校验，Kernel 侧不用校验」的前提链（此处 Host 未校验，Kernel 侧除零无防护）。
同根因放大：blockDim=0 时 flceg_stage_gemm.h:125 / flceg_stage_vector.h:126 的
aivStride_ = blockDim×ration = 0，任务轮转 for 循环 t += 0 将死循环。
触发前提为平台 API 异常返回 0 核（正常 950 设备 aicNum=32/aivNum=64，kernel 可调度即隐含核数≥1，
但无代码引用可证明 SetBlockDim(0) 会被框架拒绝），故判 SUSPICIOUS 待人工确认平台契约。
其余除法/取余已逐一核查：sizeof(TIn)（编译期常量 2）、FLCEG_ALIGN_UNIT（16 常量）、scM/scN
（MatmulApiTiling::GetTiling 成功产物 ≥16，失败路径 return GRAPH_FAILED）、fwdNIdxCnt_/dgradNCnt/wgradNCnt/colCnt_
（host CeilDiv 产物 ≥1，除零需 v/h/bt=0，已被 op_api 空张量拦截与 tiling GetTiling 失败兜底覆盖）均有非零保证。
。（疑似，建议人工确认）
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp:59-88
- **修改建议**：Host 侧在计算 blockDim 后补非零校验：aicNum==0 || aivNum==0 时 OP_LOGE + return ge::GRAPH_FAILED
（fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:184 之后）；或在 kernel 侧 FlcegZeroWeightGradOut
入口对 blockDim==0 提前 return。同时建议 aivStride_ 计算（flceg_stage_gemm.h:125/flceg_stage_vector.h:126）
对乘积为 0 的场景短路，消除 t += 0 死循环隐患。


#### KERNEL-9 核内同步推荐使用 Lock/Unlock，SetFlag/WaitFlag 不推荐使用

- **严重级别**：中
- **问题描述**：fused_linear_cross_entropy_loss_grad.cpp L77-78（FlcegZeroWeightGradOut，BT=0 清零路径）核内 V→MTE3 同步使用 SetFlag<HardEvent::V_MTE3>(0)/WaitFlag<HardEvent::V_MTE3>(0)（字面 eventID 0）。目标代际为 Ascend 950：CMakeLists.txt L33 COMPUTE_UNITS ascend950，A5=DAV_3510=Ascend950PR/950DT（经 npu-arch 产品映射核实），该代际已提供 Mutex 核内同步机制（AscendC::Mutex::Lock/Unlock，官方文档 CANN 9.3.0-beta.1 SIMD-API 核内同步 AllocMutexID/Lock/Unlock，npu=950）。SetFlag/WaitFlag 为 ISASI 类别 接口，不保证跨硬件版本兼容；本组代码为 A5 全新实现（非存量），按条款 950 代际新代码应优先使用 Lock/Unlock，此处仍使用 SetFlag/WaitFlag，建议迁移（非强制）。注：该调用点 KERNEL-10 配对正确性无缺陷 （本条与 KERNEL-10 无重复意见，属迁移建议类问题）。
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp:71-87
- **修改建议**：按条款正确示例迁移至 Mutex 三段式：uint8_t mutexId = AscendC::AllocMutexID(); 以 Mutex::Lock<PIPE_V>(mutexId) 包裹 Duplicate 写零块并 Unlock<PIPE_V>(mutexId)，再以 Mutex::Lock<PIPE_MTE3>(mutexId) 包裹后续 DataCopyPad 搬出循环并 Unlock<PIPE_MTE3>(mutexId)， 用毕 AscendC::ReleaseMutexID(mutexId) 释放；注意条款注意事项 1-4：Lock/Unlock 严格成对且 pipe 与 id 完全一致、相同 id 不得嵌套、TPipe-TQue 框架范式必须经 AllocMutexID/ReleaseMutexID 申请释放。 若经评审决定保留 SetFlag/WaitFlag，请注释说明 ISASI 兼容性风险取舍依据并提请人工复核。

#### KERNEL-11 禁止使用 PipeBarrier<PIPE_ALL>

- **严重级别**：中
- **问题描述**：两处使用 PipeBarrier<PIPE_ALL>() 阻塞全部流水，命中条款禁用形态（条款判定规则：命中即 FAIL，无场景 豁免；确需全流水阻塞的极端场景须注释说明依据并提请人工复核，两处均无注释依据）：① fused_linear_cross_entropy_loss_grad.cpp L87（FlcegZeroWeightGradOut 末尾，MTE3 DataCopyPad 清零 循环 L79-86 之后）——实际依赖仅为 MTE3 搬出流水排空（V→MTE3 已由 L77-78 事件同步保证零块就绪）， PIPE_ALL 会同时阻塞其余流水；②flceg_stage_gemm.h L251（ProcessDualGemm 末尾，dgradMm_.End()/ wgradMm_.End() 之后）——实际依赖为双反向 GEMM 写回（fixpipe/MTE3）完成，同样无需全流水阻塞。 官方约束（PipeBarrier/asc_sync_pipe，CANN 9.3.0-beta.1）：传入 PIPE_ALL 时等待所有流水的前序指令 全部完成后才解除阻塞，对性能有影响，应避免随意调用；条款要求按依赖类型改用细粒度同步。
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp:76-87
- **修改建议**：①fused_linear_cross_entropy_loss_grad.cpp L87 改为 AscendC::PipeBarrier<PIPE_MTE3>()（仅排空/串行化 MTE3 搬出流水，符合条款正确示例表「DataCopy 目的地址重叠（GM）→ PipeBarrier<PIPE_MTE3>()」）； ②flceg_stage_gemm.h L251 改为 PipeBarrier<PIPE_MTE3>()，或依据 Matmul IterateAll sync=true 的 fixpipe 完成语义（flceg_stage_gemm.h 文件头 P-1 client 同步语义）评估是否可移除该屏障；若确需 全流水阻塞，请注释架构依据并提请人工复核。

### 低（1 个）

#### RED-5 禁止使用未初始化的变量

- **严重级别**：低
- **问题描述**：flceg_stage_vector.h ProcessTile 高性能模式：DataCopyPad(isPad=false, dstStride>0) 拷入 softmax tile
（L157-161）每行仅写入 [0, cols) 元素，UB 行内 [cols, pitch)（pitch=FlcegAlignUp16(cols)）为未写入填充区；
随后 L191 「Mul(uF32[i*pitch], uF32[i*pitch], gRow, pitch)」以 pitch 为计数读取含填充区的整行，
L209 「AscendC::Cast(outTile, uF32, RoundMode::CAST_RINT, rows*pitch)」同样覆盖填充区——命中规则注意事项
「部分搬运只能保证对应区域已初始化；填充区和其他未写入区域不得被后续计算或搬运读取」的禁止模式。
ProcessMemSaveTile 同模式但较轻：FP32 重建链 Subs/Exp/Divs/Muls 均用 cols（L295-298），仅 L315 Cast
以 rows*pitch 覆盖填充区。未初始化值经 CopyOut（outParams blockLen=cols、srcStride 跳过填充段，L213-216）
丢弃，不进入 GM 输出，无功能影响，判 LOW 疑似供人工确认性能取舍意图。
。（疑似，建议人工确认）
- **代码位置**：/home/m00813309/gitcode/ops-nn-a5/matmul/fused_linear_cross_entropy_loss_grad/op_kernel/arch35/flceg_stage_vector.h:153-191
- **修改建议**：Mul 计数由 pitch 改为 cols（与同文件 ProcessMemSaveTile L295-298 的 Subs/Exp/Divs/Muls 的 cols 用法对齐）；
Cast 若为复用 2D 搬运布局保留 rows*pitch 全宽，建议拷入后对每行 [cols,pitch) 填充段 Duplicate 清零，
或补充注释声明「padding 段读取不改结果」的性能取舍依据。


## 附录：本次检视任务加载规则集

- **ascendc-host-rules.md**（4 条）
  - HOST-1 InferDataType 注册与实现必须放置在 op_graph 目录
  - HOST-2 REG_OP 注册的算子必须实现 InferDataType
  - HOST-3 获取的 platform 参数必须校验取值合法性
  - HOST-4 platform 参数须在 Tiling 方法中直接获取，禁止 TilingParse 经 compileInfo 传递

- **ascendc-kernel-rules.md**（13 条）
  - KERNEL-1 推荐使用 DataCopyPad，不推荐使用 DataCopy
  - KERNEL-2 AllocTensor/FreeTensor 必须配对使用
  - KERNEL-3 repeatTime 限制（≤255）
  - KERNEL-4 CrossCoreSetFlag/CrossCoreWaitFlag 必须配对对称
  - KERNEL-5 禁止写死硬件参数
  - KERNEL-6 ASCENDC_TPL_ARGS_DECL 禁止包含算子数据类型
  - KERNEL-7 Kernel 代码禁止使用 TILING_KEY_IS 宏
  - KERNEL-8 Kernel 文件禁止 _apt 后缀
  - KERNEL-9 核内同步推荐使用 Lock/Unlock，SetFlag/WaitFlag 不推荐使用
  - KERNEL-10 SetFlag/WaitFlag 必须配对对称
  - KERNEL-11 禁止使用 PipeBarrier<PIPE_ALL>
  - KERNEL-12 禁止使用 __VEC_SCOPE__，VF 任务必须以具名 VF 函数（__simd_vf__/__simt_vf__）+ asc_vf_call 实现
  - KERNEL-13 向量级 VF 函数实现内部禁止使用 if 分支判断

- **ascendc-log.md**（6 条）
  - LOG-1 语义可映射时核验正式错误上报入口
  - LOG-2 日志中打印算子名称必须从 TilingContext 获取禁止自定义算子名字符串
  - LOG-3 禁止新增治理废弃错误码及旧宏
  - LOG-4 错误码语义、目标版本注册与 Arglist 必须匹配
  - LOG-5 根因层一次首报包装层仅日志并透传
  - LOG-6 失败返回路径需有明确首报责任和可操作诊断

- **ascendc-red-line.md**（10 条）
  - RED-1 确保除法和余数运算不会导致除以零的错误
  - RED-2 外部数据作为数组索引时必须确保在数组大小范围内
  - RED-3 确保有符号整数运算不溢出
  - RED-4 确保无符号整数运算不回绕
  - RED-5 禁止使用未初始化的变量
  - RED-6 指针操作，使用前必须要判空
  - RED-7 需要避免数据竞争
  - RED-8 资源泄漏（内存、句柄、锁等）
  - RED-9 gm内存偏移或大小必须用int64表示
  - RED-10 在支持superKernel场景，禁止直接对GM地址进行读写，需要改用GetValue或SetValue

- **ascendc-simt.md**（23 条）
  - SIMT-1 禁止使用 Simt::GetThreadNum
  - SIMT-2 禁止使用 Simt::GetThreadIdx
  - SIMT-3 禁止使用 Simt::GetBlockIdx
  - SIMT-4 禁止使用 Simt::GetBlockNum
  - SIMT-5 禁止使用 Simt::VF_CALL/Dim3
  - SIMT-6 禁止使用 Simt::Min/Max（float）
  - SIMT-7 禁止使用 Simt::Min/Max（int）
  - SIMT-8 禁止使用 Simt::Floor/Ceil
  - SIMT-9 禁止使用 Simt::Abs
  - SIMT-10 禁止使用 Simt::AtomicAdd/AtomicSub
  - SIMT-11 禁止使用 Simt::ThreadBarrier
  - SIMT-12 禁止使用 Simt::WarpShflSync
  - SIMT-13 禁止使用 Simt::IsNan
  - SIMT-14 禁止使用 Simt::IsFinite
  - SIMT-15 禁止使用 Simt::IsInf
  - SIMT-16 simt_api/asc_simt.h 头文件必须包含在 namespace 外部
  - SIMT-17 禁止定义与 C 风格 API 变量同名的局部变量
  - SIMT-18 SIMT VF 入口函数参数 size 控制在 28x32bit 以内
  - SIMT-19 必须使用 asc_vf_call 启动 SIMT 函数，禁止 cce::parallel_for
  - SIMT-20 SIMT 函数使用 UB 时须在 tiling 侧调用 SetLocalMemorySize
  - SIMT-21 LAUNCH_BOUND 线程数必须为 constexpr 常量
  - SIMT-22 asc_vf_call 调用的函数必须带 __simt_vf__ 修饰
  - SIMT-23 __simt_vf__ 内调用的子函数必须带 __simt_callee__ 修饰

- **ascendc-sunset-api.md**（2 条）
  - SUNSET-1 禁止使用日落（废弃）API
  - SUNSET-2 禁止引用日落头文件/库

- **ascendc-topk.md**（12 条）
  - TOPK-1 必须按语义处理函数返回值
  - TOPK-2 使用GetInputDesc获取Dtype context获取Shape
  - TOPK-3 生命周期内使用局部变量指针，避免野指针
  - TOPK-4 属性从context获取，禁止CompileInfo传递
  - TOPK-5 必须考虑nan/inf/+0/-0等特殊值和边界值处理
  - TOPK-6 融合规则/InferShape/Tiling外部输入校验
  - TOPK-7 atomic累加需src(ub)与dst(gm)清零处理
  - TOPK-8 可整数计算时不允许无依据地转浮点数计算
  - TOPK-9 宏定义中临时变量命名不能和外部变量冲突
  - TOPK-10 dlopen管理的so禁用thread_local
  - TOPK-11 在使用SyncAll的场景需要使用SetScheduleMode设置BATCH_MODE_SCHEDULE
  - TOPK-12 调用全核同步API（SyncAll、CrossCoreWaitFlag）时禁止做BlockDim的限制

- **cpp-general.md**（39 条）
  - GEN-1.1 对所有外部数据进行合法性检查
  - GEN-1.3 清理无效冗余代码（不可达/重复调用链/只写不读/无效校验）
  - GEN-2.2 禁止头文件循环依赖
  - GEN-2.3 避免包含用不到的头文件
  - GEN-2.4 禁止通过 extern 声明引用外部接口
  - GEN-2.5 禁止在 extern "C" 中包含头文件
  - GEN-2.6 避免在头文件中使用 using 导入命名空间
  - GEN-3.1 避免滥用 typedef/#define 定义类型别名
  - GEN-3.2 使用 using 而非 typedef 定义类型别名
  - GEN-4.2 禁止使用魔鬼数字/字符串
  - GEN-4.3 每个常量保证单一职责
  - GEN-5.2 避免全局变量，谨慎使用单例
  - GEN-5.3 禁止在自增/自减表达式中再次引用该变量
  - GEN-6.1 表达式比较遵循左变右不变
  - GEN-6.2 使用括号明确操作符优先级
  - GEN-7.1 使用 C++ 类型转换而非 C 风格转换
  - GEN-8.1 switch 语句要有 default 分支
  - GEN-9.1 禁止用 memcpy_s/memset_s 初始化非 POD 对象
  - GEN-10.2 优先使用 unique_ptr 而非 shared_ptr
  - GEN-10.3 使用 make_shared 而非 new 创建 shared_ptr
  - GEN-10.4 使用智能指针管理对象
  - GEN-10.5 禁止使用 auto_ptr
  - GEN-10.6 指针/引用形参不需要修改时使用 const
  - GEN-11.1 字符串存储操作确保有 '\0' 结束符
  - GEN-12.1 断言不能用于运行期错误处理
  - GEN-13.1 delete 与 delete[] 配对使用
  - GEN-13.2 禁止使用 std::move 操作 const 对象
  - GEN-13.3 严格使用 virtual/override/final 修饰虚函数
  - GEN-14.1 使用 RAII 特性追踪动态分配
  - GEN-14.2 非局部 lambda 避免按引用捕获
  - GEN-14.3 禁止虚函数使用缺省参数值
  - GEN-14.4 使用强类型参数，避免 void*
  - GEN-15.1 函数传参顺序在同一文件内保持一致
  - GEN-15.2 入参用 const T&，出参用 T& 或 T*
  - GEN-15.3 不涉及所有权时使用 T* 或 const T& 传参
  - GEN-15.4 传递所有权使用 shared_ptr + move 传参
  - GEN-15.5 单参数构造函数用 explicit 修饰
  - GEN-15.6 拷贝构造和拷贝赋值操作符成对出现或禁止
  - GEN-15.7 禁止保存、delete 指针参数

- **cpp-secure.md**（15 条）
  - SEC-1.1 指向资源句柄或描述符的变量，在资源释放后立即赋予新值
  - SEC-1.2 禁止通过对指针变量进行sizeof操作来获取数组大小
  - SEC-1.3 确保字符串存储有足够的空间容纳字符数据和null结束符
  - SEC-2.1 外部输入作为内存操作相关函数的复制长度时，需要校验其合法性
  - SEC-3.1 资源申请后必须判断是否成功
  - SEC-3.2 new和delete配对使用，new[]和delete[]配对使用
  - SEC-3.3 使用恰当的方式处理new操作符的内存分配错误
  - SEC-4.1 使用社区提供的安全函数库的安全函数，禁止使用内存操作类危险函数
  - SEC-4.2 正确设置安全函数中的destMax参数
  - SEC-4.3 必须检查安全函数返回值，并进行正确的处理
  - SEC-5.1 禁止通过整对象字节复制或填充绕过非 trivially copyable 对象的构造、赋值语义
  - SEC-6.1 禁止从空指针创建std::string
  - SEC-6.2 不要保存std::string类型的 c_str和 data成员函数返回的指针
  - SEC-6.3 内存中的敏感信息使用完毕后立即清0
  - SEC-7.1 LOG API 参数必须与格式化占位符逐位一致（数量、类型、顺序）

- **cpp-style.md**（16 条）
  - STYLE-1.1 C++文件使用小写+下划线命名
  - STYLE-1.2 函数命名使用大驼峰风格
  - STYLE-1.3 类型命名采用大驼峰风格
  - STYLE-1.4 变量命名采用小驼峰风格
  - STYLE-1.5 宏、枚举值采用全大写下划线连接
  - STYLE-1.6 命名含义明确，禁止模糊缩写，风格统一
  - STYLE-1.7 算子 Kernel 符号遵循固定命名约定
  - STYLE-2.1 if 语句必须使用大括号
  - STYLE-2.2 for/while 循环必须使用大括号
  - STYLE-2.3 多个变量定义不允许写在一行
  - STYLE-2.4 合理安排空行，保持代码紧凑
  - STYLE-3.1 注释使用 //，与代码间有空格
  - STYLE-3.2 禁止使用 TODO/TBD/FIXME 及开发阶段注释
  - STYLE-3.3 不要写空有格式的函数头注释
  - STYLE-3.4 不用的代码直接删除，不要注释掉
  - STYLE-3.5 注释语言与风格统一

- **mc2-communication-compute.md**（14 条）
  - MC2-3.1 跨核读取和缓冲复用必须等待前序操作完成
  - MC2-3.2 流水事件必须与读写依赖正确配对
  - MC2-3.4 同一通信域内的 rank 必须按协议参与通信
  - MC2-3.5 AlltoAllV 各 rank 间的收发量必须配对，访问范围不能越界
  - MC2-3.6 HCCL 调用必须符合目标版本的接口要求
  - MC2-3.7 通信结果必须在完成后读取，通信对象必须在使用结束后销毁
  - MC2-4.1 AllGatherMatmul 输出必须与各 rank 的数据位置对应
  - MC2-4.2 MatmulReduceScatter 不能遗漏 rank 的计算结果或改变运算顺序
  - MC2-4.3 通信计算重叠优化必须验证结果正确性和性能收益
  - MC2-4.4 性能统计必须避免重复计数，并正确换算单位
  - MC2-5.1 专家索引必须使用正确的编号，且不能超出本地数组范围
  - MC2-5.2 Combine 必须按 Dispatch 的映射和权重还原 token
  - MC2-6.1 量化数据与 scale 的类型和分组必须对应
  - MC2-6.3 量化公式、计算精度和类型转换必须符合模型要求

- **mc2-integration-tests.md**（11 条）
  - MC2-9.1 平台配置、注册和构建产物必须对应同一目标平台
  - MC2-9.2 跨代际依赖必须符合当前项目的明确限制
  - MC2-9.4 图融合必须满足实现的支持条件，并保留输出和外部依赖
  - MC2-9.6 图变换失败后必须恢复有效图，或禁止继续使用该图
  - MC2-9.7 构建产物和发布包必须包含所需实现、依赖和注册信息
  - MC2-9.8 修改公共组件时必须检查受影响的调用者
  - MC2-10.2 接口迁移必须实现当前需求，并保留调用者依赖的行为
  - MC2-10.3 示例必须具备运行依赖，并启动全部通信 rank
  - MC2-10.4 测试 mock 不能替代被测逻辑，全局状态必须正确恢复
  - MC2-10.5 测试必须能发现目标错误，并验证合法边界仍能通过
  - MC2-10.7 worker 的失败和异常必须传到调用者及启动器

- **mc2-interface-tiling.md**（8 条）
  - MC2-1.1 原型、属性读取和接口传参必须一致
  - MC2-1.2 参数校验和修改必须在实际调用入口生效
  - MC2-1.5 tensor 的类型、布局和传入地址必须与实际存储一致
  - MC2-1.6 输出 shape 和 dtype 的推导必须覆盖所有支持的输入
  - MC2-2.1 每种支持模式都必须能选中对应的 Kernel 实现
  - MC2-2.2 Tiling 和任务参数必须完整传到执行端
  - MC2-2.3 分块和尾块处理不能遗漏数据或越界
  - MC2-2.5 SIMT 边界检查不能让必需的同步参与线程提前退出

- **mc2-resources-errors.md**（8 条）
  - MC2-7.1 workspace 必须分配足够空间，资源用量不能超过上限
  - MC2-7.3 拆分后的每次通信都必须满足后端的传输上限
  - MC2-7.4 异步资源必须由 owner 持有，直到最后一次使用完成
  - MC2-7.6 每次请求的查询和执行必须使用同一份配置
  - MC2-7.7 容量、地址和分块计算不能溢出或除零
  - MC2-8.1 调用失败时必须返回错误，并准确记录原因
  - MC2-8.2 替换错误处理宏不能改变判断逻辑，release 中的校验必须有效
  - MC2-8.7 部分提交失败后，必须保留任务状态并正确处理重试和 fallback


---

## 复检与修复结论（第二轮闭环）

**复检**（修复后 181 条款全量复审）：发现 5 项遗留——LOG-4（上界拒绝路径 EZ9999 残留）、RED-7（清零路径字节域奇边界重叠/空洞）、SEC-4.1（修复新增 snprintf 违规）、STYLE-1.6（重命名残留）、KERNEL-9（SetFlag/WaitFlag 950 代际迁移建议）。

**二轮修复**（已完成并全链验证）：
- RED-7 → 元素域划分（[elemStart,elemEnd) 严格不重叠完整覆盖）；v=130/v=316 奇字节边界 BT=0 全 0 断言 NPU PASS
- LOG-4 → OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON（EZ0015 正式码，四层核验+逐参数独立上报）
- SEC-4.1 → snprintf_s + 返回值检查 + 截断回退
- STYLE-1.6 → w → taskIdxInWgrad（引用同步）
- KERNEL-9 → 豁免跟踪：CANN 9.0.1 无 AllocMutexID 内建（实测不可编译），保留 SetFlag/WaitFlag + 注释依据，issue_20261121_kernel9_mutex_cann901_unavailable_1 跟踪 CANN 升级后迁移

**二轮修复后验证**：重编部署 md5 417/417；UT 38/38；ST Real 56/56（含 2 条 RED-7 专项新增）；PyTorch ST 560/560 零回归（容器 NPU 实测）。

**最终判定**：HIGH 级别发现问题 0 项（10+3 项全部修复闭环）；遗留 1 项中级别 KERNEL-9 为环境受限豁免（issue 跟踪），不阻塞合入。
