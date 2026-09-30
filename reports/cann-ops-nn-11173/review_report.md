本 PR 为 WQBMMV2 ASW 模板的系统性重构：删除废弃的 ASW_CMCT 模板路径（涉及调度器标签、分发策略、tiling key 枚举、注册表、kernel 分发分支、UT 共 8+ 个文件），并将 ASW tiling 从固定 basic block 方案重写为基于平台带宽/频率的启发式搜索，同时把 Tiling 结构体从嵌套 matmulTiling 扁平化为自定义顶层字段。整体改动方向清晰、删除逻辑在各文件间自洽（host/kernel/UT 三侧同步移除 ASW_CMCT），RAII、除零保护、uint64_t 偏移等红线基本覆盖。核心风险集中在两点：(1) Host 侧 ASWCustomTilingDataParams 与 Kernel 侧 WeightQuantBatchMatmulV2ASWCustomTilingDataParams 的字段布局/位宽/pack 对齐必须逐字段核对，任何不一致都会导致 silent 数据错位而非编译错误；(2) 多处删除（asw_cmct.h、SetL2CacheHint、WqbmmAswtScheduler、WqbmmAntiQuantMode 等）依赖全仓 grep 确认无残留引用，否则编译失败。Host tiling 新算法存在 1 处恒不可达保护分支和 2 处除零/保底缺失，建议合入前修复。UT golden 值全量更新（恒定偏移 20480）形式上自洽但需实跑验证真实性。

跨文件问题：
- [ABI一致性-关键] Host 侧 weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h 将 tilingData_ 切换为 ASWCustomTilingDataParams，Kernel 侧 weight_quant_batch_matmul_v2_arch35_tiling_data.h 定义 WeightQuantBatchMatmulV2ASWCustomTilingDataParams（pack(8)，uint32/uint64 混排），kernel weight_quant_batch_matmul_v2_asw_block.h 按平铺字段（mTailCnt/nTailCnt/mmadParam/stepKa/stepKb/l0cDB/l1BufferNum）解析——三处必须字段顺序、类型、位宽完全一致，当前各文件检视均独立提出该风险但未闭环确认，错位将表现为运行期数据错误而非编译失败
- [字段命名不一致] 同一语义字段在 Host 侧命名为 mTailCnt，另一结构体中为 mTailTile（tiling.h L63），跨结构体命名不统一增加 Host/Kernel 映射出错概率
- [删除链完整性] ASW_CMCT 删除横跨 8 个文件（block_scheduler_policy.h 的 WqbmmAswtScheduler、dispatch_policy.h 的 WqbmmAntiQuantMode/WqbmmMatmulWithoutQuePolicy、host tiling_key.h 的 ASW_CMCT=9、registry.cpp 的模板优先级、kernel .cpp 的 SUB_ALGO_ASW_CMCT 分发分支、kernel tiling_key.h 的 WQBMMV2_SUB_ALGO_ASW_CMCT、两个 UT 文件），各文件均标注'需确认无残留引用'，需提供全仓 grep 证据闭环，尤其需确认 Host 侧不会再下发 SUB_ALGO_ASW_CMCT 导致 kernel 分发静默落空
- [编译风险] kernel weight_quant_batch_matmul_v2.cpp L124 引用新 Tiling 结构体，但其原定义来源 asw_cmct.h 已被删除；同时 device_utils.h 删除的 SetL2CacheHint 内联模板函数若有其他调用点未清理将编译失败，两处均需在 CI 全量编译中验证
- [位宽/溢出风险传导] kernel tiling_data.h 新增字段多为 uint32，asw_block.h L168 存在 GM 偏移连乘，若 baseM/baseN/k 等中间量以 uint32 连乘后再提升为 uint64_t 存在先溢出风险，Host 侧 tiling 计算（CalRebalanceBlock）的取值上界需与 kernel 侧字段位宽联动验证
- [UT覆盖回退风险] 两个 UT 文件移除 ASW_CMCT 直接调用后，原经 ASW_CMCT 路径覆盖的 4-bit/NZ 尾块分支可能失去覆盖；golden tilingKey 全量偏移 20480 虽形式自洽，但与 Host tiling 算法重写（CalRebalanceBlock）的因果对应关系需人工核对，排除照抄实际输出
- [注释质量] kernel_util.h L41 注释与实现语义颠倒（isBias 字段位置描述反了）、kernel tiling_key.h L606 注释与代码不符——重构后注释未同步更新，易误导后续维护者

各文件结论：
- matmul/common/cmct/block/block_scheduler_policy.h: ok
  本次改动仅删除了 ASW 滑窗调度器标签（WqbmmAswtScheduler 结构体及其注释），无新增行。删除内容与 PR 标题“ASW模板性能优化”的意图一致。需提请开发者确认该结构体在其他文件（如调度器分发/模板特化处）已无引用，避免编译失败；就本片段本身未发现需要检视的问题。
- matmul/common/cmct/policy/dispatch_policy.h: ok
  本次改动为纯删除操作（删除20行，新增0行），删除了 wqbmmv2 ASW 路径使用的 WqbmmAntiQuantMode 枚举及 WqbmmMatmulWithoutQuePolicy 模板结构体，属于废弃代码清理，与 PR 性能优化意图一致。无 [+] 新增行可检视，未发现问题。建议合入前通过全仓 grep 确认没有其他文件仍引用 WqbmmAntiQuantMode / WqbmmMatmulWithoutQuePolicy，避免编译失败。
- matmul/common/cmct/utils/device_utils.h: ok
  本次改动仅删除了 SetL2CacheHint 模板函数（15 行删除，无新增行）。根据检视规则，仅对 [+] 标记的新增行发表意见，新增行号集合为空，故无需检视意见。删除的函数为内联模板函数，若其他文件仍引用该函数将导致编译失败，建议确认调用点已同步清理（此为删除行相关，不在本次检视意见范围内）。
- matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp: 4 条意见
  本 PR 将 ASW 模板 tiling 从固定 basic block 方案重写为基于平台带宽/频率的启发式搜索（CalRebalanceBlock），整体结构清晰：新增常量均有命名，l2Size==0 已做除零保护（第181行），GetShapeWithDataType 类除法大多有上界推导支撑。主要关注三点：第171行切K保护分支因 usedCoreNum 赋值时机问题恒不可达；mSize==0 场景下第189/246/249行存在除零路径（依赖上游 shape 校验，建议显式守卫）；第433行 resKL1 为 0 的保底缺失（当前不可达但建议防御）。另建议 kernel 侧核对 WeightQuantBatchMatmulV2ASWCustomTilingDataParams 平铺字段（mTailCnt/nTailCnt/mmadParam/l0cDB/l1BufferNum 等）与 kernel 解析结构体的一致性。
- matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h: 2 条意见
  本次改动为 ASW 模板的重构：精简了 AdaptiveSlidingWindow 结构体（仅保留 4 个字段），新增 ASWRunInfo 中间计算结果结构体，并将 tilingData_ 切换到 Custom 类型，整体结构清晰、字段均有默认值与注释。主要风险点是 TilingData 类型切换需保证 Host/Kernel 两侧 ABI 同步；另有同一语义字段在两个结构体中命名不一致的小问题。
- matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp: 2 条意见
  本 PR 将 iterate batch 场景的 tiling 数据从共享的 tilingData_ 切换为独立的 iterbatchTilingData_（unique_ptr 管理），整体结构清晰，资源由 RAII 管理、容量校验和安全函数返回值检查均已覆盖。主要关注点是 memcpy_s 的拷贝长度 iterbatchTilingDataSize_ 与源对象实际 sizeof 的一致性缺乏显式校验，建议补充守卫。
- matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.h: ok
  本次改动为头文件中新增 DoLibApiTiling/PostTiling 的 override 声明、两个 private 成员函数声明以及 iterbatchTilingData_（std::unique_ptr）和 iterbatchTilingDataSize_（带类内初始化的 size_t）两个成员变量。命名符合小驼峰加下划线后缀的成员变量规范，override 修饰正确，使用智能指针管理 tiling 数据符合 RAII 要求，未发现违反红线或规范的问题。
- matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_key.h: ok
  本次改动仅删除了枚举值 ASW_CMCT = 9，无新增行可供检视。提示（非 findings）：删除该枚举值前需确认 kernel 侧 WQBMMV2_SUB_ALGO_ASW_CMCT 及所有引用该 tiling key 的代码已同步移除，否则会导致编译失败或模板分发不一致。
- matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_registry.cpp: 1 条意见
  改动为从 Tiling 注册列表中移除 ASW_CMCT 模板优先级，仅保留 ITERBATCH 和 ASW 两个模板，逻辑上与 PR 的性能优化目的一致，本身无安全/规范问题，仅需确认无残留引用。
- matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2.cpp: 2 条意见
  本 PR 删除 ASW_CMCT kernel 及其全部分发分支，将 ASW 宏切换为新的 Tiling 结构体与无 TPipe 的 Init 接口。改动本身方向清晰，但存在两处跨文件一致性风险需确认：新 Tiling 结构体的定义来源（asw_cmct.h 已被删除），以及 Host 侧是否仍会下发 SUB_ALGO_ASW_CMCT 导致分发静默落空。
- matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h: ok
  （LLM 调用失败）
- matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h: 4 条意见
  本次改动将原 WqbmmV2AswBasicTilingData/WqbmmV2AswTilingData 两层结构合并为 WeightQuantBatchMatmulV2ASWCustomTilingDataParams 单一结构，并新增量化与多 batch 偏移字段；batch 偏移统一使用 uint64_t 符合大模型场景 GM 偏移红线要求，pack(8) 对齐下 uint32 与 uint64 混排由编译器自动补齐，无内存安全问题。主要问题集中在新增字段缺少语义注释及原 batchDimAll 约束注释丢失。
- matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h: 3 条意见
  该 PR 对 ASW 模板的 tiling key 声明进行了拆分重构：将原 ASW+ITERATE_BATCH 合并条目拆分为 ASW 独立条目（新增 TRANS_B/ANTIQUANT_TYPE 选择子与专属 tiling 结构体）和 iterbatch 条目，并删除了 ASW_CMCT 相关声明。整体改动结构清晰，但存在注释与代码不符的问题，且删除宏与新增 tiling 结构体需跨文件确认引用一致性。
- matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h: 3 条意见
  本次改动为 ASW 模板性能优化：将 Tiling 参数从内嵌 matmulTiling 结构扁平化为自定义顶层字段（m/n/k/baseM/baseN/mTailCnt/nTailCnt 等），重命名与替换在各处保持一致，CeilDiv 处显式 uint64_t 转换处理得当。主要关注点是新结构体字段位宽对 GM 偏移连乘溢出的影响，以及 Host/Device 两侧新类型的同步一致性。
- matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_kernel_util.h: 2 条意见
  改动通过函数重载统一了 ASW 与 iterbatch 两种 Tiling 结构的 isBias 取值方式，重载决议逻辑正确（ASW 指针优先匹配非模板重载）。主要问题是第 41 行注释与实现语义颠倒，需修正；另建议为通用模板重载增加约束以提升可维护性。
- matmul/weight_quant_batch_matmul_v2/tests/ut/op_host/test_weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp: 3 条意见
  本次改动为 ASW 模板性能优化配套 UT 更新：移除 ASW_CMCT 相关引用并全量更新 golden tilingKey（恒定偏移 20480，方向合理）。主要风险在于 golden 值更新的真实性需人工核对，以及 ASW_CMCT 4-bit/NZ 分支覆盖可能随直接调用删除而回退。
- matmul/weight_quant_batch_matmul_v2/tests/ut/op_host/test_weight_quant_batch_matmul_v2_iterbatch_tiling.cpp: ok
  本次改动为 UT 测试用例中期望 tiling 值（golden value）的更新，属于 ASW 模板性能优化导致的 tiling 结果变化。所有旧值到新值的替换映射保持一致（285250051→285229571、302027267→302006787、310415875→310395395、306221571→306201091），未出现同一用例期望值不一致的情况；注释由 ASW_CMCT 更正为 ASW，与用例语义一致。期望值本身需通过实际运行 UT 验证，无法从静态代码确认，但改动形式上自洽，未发现需要检视的问题。

<!-- CodeReview-Bot -->