# WeightQuantBatchMatmulV2 ASW CMCT Kernel 走入条件总结

本文总结在何种输入/平台条件下，tiling 会选用 ASW（Adaptive Sliding Window，自适应滑窗）模板，
并最终由 `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_cmct.h` 中的
`WeightQuantBmmV2AswCmctKernel` 执行。

## 调用链

`WeightQuantBmmV2AswCmctKernel` 是 ASW 模板在 arch35 上的 cmct 实现，由 kernel 入口宏
`INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL` 在 `WQBMMV2_ASW_CMCT=1`（默认值）时调用
（见 `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp:124-135`）。
要走到该 kernel，需同时满足以下条件。

## 一、平台条件（host 侧入口）

代码位置：`op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_registry.cpp:77-114`

- SoC 不是 ASCEND310P，且平台资源 `AICoreintrinsicDtypeMap/Intrinsic_mmad` 中包含 `s8s4`
  （即支持 mmad s8s4 的 arch35 芯片，如 950/DAV_3510 系列）；
- 此时只注册两个候选 tiling 模板：`{ITERBATCH(priority=9), ASW(priority=10)}`，按序尝试。

## 二、参数合法性检查（Checker4MmadS8S4）

代码位置：`op_host/op_tiling/weight_quant_batch_matmul_v2_checker_for_mmads8s4.cpp`

- dtype：x 必须为 **FP16**，weight 必须为 **INT8**（A16W8），antiquantScale 为 UINT64/INT64，
  y 为 FP16/INT8；bias（若有）为 FP16/INT32、一维且长度等于 n；
- attr：**groupSize 必须为 0**（不支持 per-group），innerPrecise ∈ {0,1}；
- shape：x/weight 均为 **ND 格式**（kernel 侧同样要求 `FORMAT_WEIGHT != FORMAT_FRACTAL_NZ`），
  维度 2~6，k 轴一致，batch 维广播兼容；
- antiquantScale 只能是 **per-tensor**（元素数 1）或 **per-channel**（大小为 n）；
  **antiquantOffset、quantScale、quantOffset 必须为空**。

## 三、模板竞争：iterbatch 失败才落到 ASW（关键分流点）

`TilingRegistry::DoTilingImpl`（`common/inc/op_host/tiling_templates_registry.h:442`）按 priority
列表顺序尝试模板：先试 iterbatch（priority 9），其 `IsCapable()` 返回 false 时才走 ASW
（priority 10）；ASW 的 `IsCapable()` 是基类默认实现，恒为 true（兜底模板）。

iterbatch 的 `IsCapable()` 见
`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp:170-216`。
以下任一条件成立时 iterbatch 放弃、**走入 ASW**：

1. `transA == false 且 batchWeight == 1` —— x 不转置且权重无 batch 时，batchA 可与 M 轴合并，
   iterbatch 主动放弃（最典型的 ASW 场景：无 batch 或 weight 单 batch 的普通 matmul）；
2. `batchX == 1 且 batchWeight == 1` —— 完全没有 batch 维；
3. A、B 两侧同时需要广播（iterbatch 只允许一侧广播）；
4. 需要广播的 batch 轴数多于 1 个（`broadcastNum > 1`）；
5. `iterBatch <= 1` —— L1 放不下 2 个及以上 batch 的 A+B 对齐块，多 batch 全载迭代无收益。

## 四、tiling key 匹配（host 产出 → device 分发）

ASW tiling 的 `GetTilingKey()`
（`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp:432-453`）
固定产出：

- `SOC_VERSION_TYPE = WQBMMV2_SOC_SUPPORT_MMAD_S8S4`、`ALGORITHM = WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`；
- `SUB_ALGORITHM = WQBMMV2_SUB_ALGO_ASW`、`TEMPLATE_CUSTOM = MTE2_INNER_SIZE_512_BUF_NUM_2`
  （头文件 `weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h:97-98` 硬编码）；
- `ANTIQUANT_TYPE ∈ {PER_TENSOR, PER_CHANNEL}`，`HAS_ANTIQUANT_OFFSET = false`，
  `IS_BIAS_FP32 = false`，`IS_WEIGHT_NZ = false`；
- `transA/transB/hasBias` 的任意组合在 kernel 分支表中均有对应分发。

## 五、kernel 编译期条件

- 编译宏 `__CUBE_S8S4_S4S4__` 生效（s8s4 平台），且非 `__DAV_310R6__`、
  非 `__FIXED_POINT_ONLY_CUBE_TO_L0C__`；
- `WQBMMV2_ASW_CMCT` 未显式定义为 0（默认 1；为 0 时回退到旧手写实现
  `WeightQuantBatchMatmulV2ASWKernel`，用于新旧双跑对比）；
- 运行时只在 AIC（cube 核）上执行（`ASCEND_IS_NOT_AIV` 保护）。

## 一句话总结

在支持 mmad s8s4 的 arch35 芯片上，A16W8（FP16×INT8）、ND 格式、无 antiquant offset/量化参数、
groupSize=0 的 WeightQuantBatchMatmulV2，凡是 iterbatch 模板接不住的场景（无 batch、weight 单
batch 且 x 不转置、双侧/多轴广播、或 L1 放不下多 batch）都会落入 ASW tiling，进而在默认编译开关
下由 `weight_quant_batch_matmul_v2_asw_cmct.h` 的 cmct kernel 执行。
