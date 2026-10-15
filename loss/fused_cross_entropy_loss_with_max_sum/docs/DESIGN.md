# FusedCrossEntropyLossWithMaxSum arch35 设计文档

> 转测交付件 02。实现仓：ops-nn `loss/fused_cross_entropy_loss_with_max_sum/`（PR #7747，合入提交 291c83d8c）。
> 过程设计文档：`documents/PR/PR7747_fused_cross_entropy_loss_with_max_sum_ascend950_design.md`（本文与其一致并做了结构化归并）。
> 验证环境：CANN 9.2.0（V100R001C11B134），Ascend950PR_9579（56 AIV 核，UB 253952B）。

## 1. 范式与模板选型

- 范式：**regbase（MicroAPI）**。理由：arch35 引入 regbase 编程模型，数据从 UB 加载进向量寄存器（VReg，256B = 64 个 fp32）在寄存器上完成计算后写回 UB。本算子是 `sub + exp + mul` / `log + sub` 的 V pipe bound 纯 elementwise 算子，MicroAPI（`RegTensor` + `MaskReg`）相比传统 LocalTensor API：寄存器级计算避免 UB 中间往返；掩码控制天然处理非对齐尾块；fp16/bf16 经 `DIST_UNPACK_B16` + `Cast` 一条指令链升 fp32。
- 参照模板：无同构参照算子（全新 arch35 实现）；寄存器/掩码用法遵循仓内 regbase 规则集（VF 禁 if、`TBuf.Get`、满/尾掩码拆分、对齐契约、双缓冲）。
- 声明：**不照抄 A2 arch22/TIK**。A2 为 TBE 二进制交付（无公开 Ascend C 源），仅用于提取语义（公式/dtype/双路径）与对齐支持面；A2 tilingKey 0~3 混合「路径+dtype」两个维度，A5 重构为 tilingKey 只表达路径、dtype 走 tiling 字段，语义更干净。

## 2. 算法到 arch35 的映射（方案总述）

算子语义（01 §2）：`loss = log(sum_exp) - predicted`；`softmax = exp(vocab - max) / sum_exp`。关键数学性质：**行归约结果（max/sum_exp）是输入**，v 维逐列独立、无任何归约——这决定了硬件映射：

- **核间切分（行维）**：bt 行按 former/latter ±1 均衡切给各核（`SplitRows`），每核独立处理若干完整行，无跨核通信。
- **核间切分（v 维，SplitV，本 PR 性能主优化）**：`bt < coreNum` 时行数占不满核，因 v 维无归约，把每行的 v 维再切给多个核：`vCores = min(coreNum/bt, ceil(v/vPerLoop))`（每核至少一个完整 UB tile 才切），`vChunk = CeilAlign(ceil(v/vCores), 64)`；总核数 `rowCores × vCores ≤ coreNum`。kernel 侧 `blockIdx` 二维解码（`rowBlockIdx = blockIdx / vCores`，`vPartIdx = blockIdx % vCores`），loss 仅 `vPartIdx==0` 的核写出（其余核自算 inv_sum 自用，8 浮点成本可忽略）。
- **UB 内分块**：完整路径每 UB 行块 8 行（`A_PER_LOOP=8`）× `vPerLoop` 列；标量行向量（max/sum_exp/predicted/loss/inv_sum）走 5 个深度 1 队列 + 1 个 TBuf（各 256B）；vocab/softmax 走深度 2 双缓冲队列，tile k+1 的 MTE2 搬入与 tile k 的 V 计算/MTE3 搬出重叠流水。
- **寄存器计算**：每行 max/inv_sum 经 `DIST_BRC_B32` 广播进寄存器；vocab 经 `DIST_UNPACK_B16`+`Cast`（fp16/bf16）或直载（fp32）升/载为 fp32 后 `Sub→Exp→Mul`；loss 路径 `Log→Sub`、`inv_sum` 用 `Div(1, sum_exp)` 算倒数供 softmax 乘（乘倒数与 golden 除法 ~1ulp 级语义差，实测 softmax maxRel 6.6e-7）。
- **难点与解法**：①非对齐尾列——`vPerLoop/elementsNumber/vChunk` 均按 64（VL_FP32）对齐，满块复用编译期 `CreateMask<ALL>()`，尾块写成 0/1 次迭代的 for（避免 `__VEC_SCOPE__` 内 if），`UpdateMask` 调用从 aRows×innerLoops 降到 ≤2 次；②GM 行距（vLen）与 UB 行距（vPerLoop）不一致——`DataCopyPad` strided copy（blockCount=aRows，srcStride/dstStride 换算行距差）完成转换，任意长度由 pad 参数兜底。

## 3. 调度结构与 TilingKey

入口 `op_kernel/arch35/fused_cross_entropy_loss_with_max_sum.cpp` 按 TilingKey + tiling 字段两级分发：

| TilingKey | 模板类 / 文件 | 适用条件 |
|---|---|---|
| 0（TILINGKEY_FULL） | `FusedCrossEntropyLossWithMaxSumRegBase<T, true>` / `fused_cross_entropy_loss_with_max_sum_ar.h` | `vocab_parallel_logits` 提供：loss + softmax 完整路径；T 按 `tilingData.vocabDtypeId`（0=fp32/1=fp16/2=bf16）运行时分发 |
| 1（TILINGKEY_MEMORY） | `FusedCrossEntropyLossWithMaxSumRegBase<float, false>` / 同文件 | `vocab_parallel_logits` 缺省：仅 loss 省显存路径（输入恒 fp32，VocabType 固定 float） |

选择判据：host tiling 按 optional 输入 `vocab_parallel_logits` 是否存在二选一（`DoTiling()` 中 `GetOptionalInputTensor(5) == nullptr → DoTilingForMemory`，否则 `DoTilingFull`）。

**为何单二进制 + `vocabDtypeId` 运行时分发（不用 DTYPE_\* 宏多二进制）**：DTYPE_ 宏多二进制要求 dtype 变化的输入全是 REQUIRED，而 vocab 是 OPTIONAL（缺省时运行时 key 中没有 vocab dtype，无法区分多个二进制；实测 950 binary.json 只声明一条 bf16 bin 记录，fp32/fp16 vocab 用例全部正常执行可佐证）。故 `FusedCrossEntropyLossWithMaxSum_ALL` 单二进制，tilingKey 只表达路径，dtype 走 tiling 字段。

**soc 分发**：`op_host/fused_cross_entropy_loss_with_max_sum_tiling.cpp` 注册的 tiling 函数首行按 `Ops::NN::OpTiling::IsRegbaseSocVersion(context)`（NpuArch ∈ {3510, 5102}）分发：regbase soc → arch35 tiling，否则 → 910b/910_93 旧路径；`op_kernel/CMakeLists.txt` 按 soc 选择 kernel 源，两条路径互不干扰。

## 4. Tiling 设计

- 核间：`SplitRows`（former 核 `latterRows+1` 行、latter 核 `latterRows` 行，±1 均衡）+ `SplitV`（v 维二次切核，见 §2；`vCores=1` 时 `vChunk=vLen`，行为与切分前逐字节一致）。省显存路径只有 bt 一维，恒 `vCores=1`。
- UB 反推（UB=253952B 实测值，其他 arch35 变体由 `GetCoreMemSize` 动态取）：
  - 完整路径：`scalarReserve = 5×256 + 2048 = 3328B`；`perColBytes = 8行 × 双缓冲2 × (dtypeSize + 4B)`（fp32 128B/列、fp16/bf16 96B/列）；`vPerLoop = FloorAlign((ubSize−3328)/perColBytes, 64)` → fp32=1920、fp16/bf16=2560。
  - 省显存路径：3 队列（sumExp/predicted/loss）双缓冲，`elementsNumber = FloorAlign((ubSize−2048)/24B, 64)` = 10496。
- TilingData 字段（`FusedCrossEntropyLossWithMaxSumRegBaseTilingData`，纯 struct + `GET_TILING_DATA_WITH_STRUCT`）：`formerCoreNum`、`formerRows`、`latterRows`（行切分）；`vPerLoop`（UB 内行距，64 对齐）；`vLen`（V）；`elementsNumber`（省显存路径单次处理元素数）；`vocabDtypeId`（0=fp32/1=fp16/2=bf16，运行时分发）；`vCores`、`vChunk`（v 维切核，64 对齐）。
- 共享常量（host/kernel 同头文件）：`A_PER_LOOP=8`、`V_ALIGN=64`。
- workspace：固定申请 16MB 系统 workspace（kernel ABI 参数槽位对齐所需，实际不使用）。
- host tiling 文件：`op_host/fused_cross_entropy_loss_with_max_sum_tiling_arch35.cpp`（219 行）。

## 5. Kernel 实现要点 / 改造点

主体 `op_kernel/arch35/fused_cross_entropy_loss_with_max_sum_ar.h`（424 行），`FusedCrossEntropyLossWithMaxSumRegBase<T, fullPath>` 双模板参数，编译期 `if constexpr` 消除分支：

- **数据流（完整路径 ProcessFull → ProcessRowTile）**：每 8 行行块 → ①搬入 max/sum_exp/predicted 标量行向量（3 个深度 1 队列，`DataCopyPad`）→ ②`ComputeLossInvSum` 单发 MicroAPI（`Log/Sub/Div` 求 loss 与 inv_sum），loss 仅 vPartIdx==0 核写 GM → ③v 维循环本核分片：`vocabQue`(深度2) 搬入 → `ComputeSoftmaxTile`（逐行广播 max/inv_sum，满块 `CreateMask<ALL>` + 尾块 0/1 次 for）→ `softmaxQue`(深度2) 搬出，MTE2/V/MTE3 三级流水重叠。
- **数据流（省显存路径 ProcessMemory）**：纯 fp32 一维流，3 个深度 2 队列按 `elementsNumber` 分块 `log(sum_exp)−predicted`，同样的满/尾掩码结构。
- **同步**：全队列 `AllocTensor→EnQue→DeQue→FreeTensor` 标准流水；`invSumBuf_` 为 `TBuf<>` 用 `Get<float>()`（不用 AllocTensor）。
- **关键 idiom**：①`LoadVocabToFp32`——fp32 直载（`DIST_NORM`），fp16/bf16 `DIST_UNPACK_B16` + `Cast`（`castTraitB16ToFp32`）升 fp32，全链路 fp32 计算；②掩码消减——满/尾拆分，尾块 for 循环 0/1 次迭代规避 VF 内 if；③v 切核 blockIdx 二维解码，空转核（vChunk 对齐取整致末尾分片 `vBegin ≥ vLen`）v-loop 次数 ≤0 自动跳过，不影响正确性。
- **编译配置**：`op_kernel/CMakeLists.txt` 对 950 声明 `add_kernel_sources(... COMPUTE_UNITS ascend950 AUTO_SYNC false OPTIONS "--cce-no-dcache-flush")`——数据流单向、无跨核共享读写、无二次读自写 GM，安全省掉默认 dcache flush，纯收益。
- **相对 A2 的改造点**：A2 为 TBE 二进制（tilingKey 0~3 混合路径+dtype），A5 全部重写：regbase MicroAPI 内核、tilingKey 只表路径 + `vocabDtypeId` 运行时分发、SplitV v 维切核（A2 无）、满/尾掩码结构。

## 6. 支持范围（对齐 A2）

- dtype：标量三输入（logits_max/sum_exp_logits/predicted_logits）与两输出恒 fp32；vocab_parallel_logits 支持 fp32/fp16/bf16（升 fp32 计算）；input/weight 占位 fp32。与 A2 def 完全一致。
- shape：标量输入/loss 1 维 `(bt,)`；vocab/softmax 2 维 `(bt, V)`；format 全 ND；动态 shape（-1/-2）声明支持（def `DynamicShapeSupportFlag(true)` + binary.json 全 `[-2]`）。**配对约束：vocab.dim[0] 必须等于 logits_max.dim[0]**（起由 arch35 tiling 校验，见 §8）。
- 属性：`label_smoothing` 仅支持 0（aclnn 层拒绝非 0）。
- 边界守卫：tiling 对 `bt≤0` / `v≤0` / `vPerLoop<64` / `elementsNumber<64` / **vocab.dim[0]≠logits_max.dim[0]** 显式 `OP_CHECK` 返回 `GRAPH_FAILED`（拒绝不崩），输入类校验经 `OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON` 结构化上报（EZ0009）；aclnn 层 CheckNotNull/CheckDtype/CheckShape/labelSmoothing 四类参数校验返回对应错误码。

### 6.1 DFX / 边界与异常输入支持声明

| 项 | 声明 |
|---|---|
| 确定性 | **确定性**。无任何原子操作/跨核写同一 GM 区域：行维 former/latter 切分与 v 维 SplitV 均为输出区间不相交切分，loss 仅 vPartIdx==0 核写出；多核并行输出稳定。op_api_list 登记「默认确定性实现」 |
| 空 tensor | **不支持（拒绝，不崩）**。bt=0 / v=0 时 tiling `OP_CHECK` 返回 `GRAPH_FAILED`；无独立空 tensor tilingKey。A2 同样未声明空 tensor 支持 |
| inf/nan | 无特殊判定逻辑，输入含 inf/nan 时按 IEEE 754 语义经 `Log/Sub/Exp/Mul/Div` 自然传播（与 A2/竞品口径一致）；未列专项支持 |
| 非连续 / -1-2 动态 shape | 非连续：支持——aclnn 层对全部输入 `l0op::Contiguous` 转连续 + 950 def `regbaseConfig.AutoContiguous()`，kernel 只见连续数据（与 A2 同机制）。-1/-2 动态 shape：支持——def 四动态 flag 全开 + binary.json 全输入输出 `[-2]` 声明，与 A2 一致 |

## 7. 交付物（arch35）

- 文件命名（现代约定）：kernel 入口 `op_kernel/arch35/fused_cross_entropy_loss_with_max_sum.cpp` + 主体 `_ar.h` + 共享结构 `_tiling_data.h`；host 侧 `_def.cpp`、`_tiling.cpp`（soc 分发）、`_tiling_arch35.cpp`；手写 op_api `op_host/op_api/aclnn_fused_cross_entropy_loss_with_max_sum.{h,cpp}`（两段式 + Contiguous + ViewCopy）+ l0 封装 `fused_cross_entropy_loss_with_max_sum.{h,cpp}`。
- CMake：`op_kernel/CMakeLists.txt` 两个 `add_kernel_sources` 分别声明 910b/910_93（旧源）与 ascend950（arch35 源 + `AUTO_SYNC false` + `--cce-no-dcache-flush`）。
- config：`op_host/config/ascend950/fused_cross_entropy_loss_with_max_sum_binary.json` 单二进制 `FusedCrossEntropyLossWithMaxSum_ALL` 声明（910b/910_93 config 保持原有）。
- 通路：aclnn（手写 op_api，316 条真机用例）；GE 图内经 aclnn/原型注册可用；GEIR 示例、tf/onnx 不涉及（对齐 A2）。
- tests：ut（op_host tiling UT 6 条：2×910b + 4×arch3510 含 v_split；op_kernel 910B1 旧 kernel 冒烟 UT 4 条）+ st（ttk kernel 319 条 / aclnn 316 条正例真机用例 + golden.py 双级 golden）；另有 bt 配对负例 1 条本地验证（不随交付）。
- 文档：算子 `README.md`（完整 6 节，产品表新增 Ascend 950 √）、`docs/aclnnFusedCrossEntropyLossWithMaxSum.md`（同步）、仓级 `docs/zh/op_list.md` 与 `docs/zh/op_api_list.md` 条目（后者登记「默认确定性实现」）。
- 交付件：本目录 01-07（golden 指针 + 泛化/精度/性能 CSV）。

## 8. 风险与已解决

| 原风险/问题 | 结论 |
|---|---|
| mask count 固定为总长，尾轮次多 lane 被计算 | 已修复：按迭代计算 curCount → 演进为满/尾掩码拆分（ttk 尾块用例可复现原 bug，修复后全 PASS） |
| `invSumBuf_`（TBuf）误用 `AllocTensor()` | 已修复：改 `Get<float>()`（编译错误消除） |
| 乘倒数 vs 除法的精度语义差 | 实测 softmax maxRel 6.6e-7、loss maxAbs 1.5e-7，符合 fp32 预期；golden 同步采用乘倒数口径 |
| stat_rel_err 近零点偶发 FAIL | 定性非 kernel 问题：CPP 零点实验（loss 全域压零）isclose 零违例、stat_rel_err 3.4% 违例，系相对误差度量在近零 golden 上的固有放大；用例数据范围已避开输出零点 |
| CANN built-in 同名旧版算子冲突（GE tiling first-wins 混配旧 tiling+新 kernel 必崩 VEC_ERROR） | 已闭环：验证时临时屏蔽 built-in 注册源（libophost_nn/libophost_legacy/liboptiling，测完恢复）；kernel 通路经 vendor 优先解析不受影响 |
| `gen_data_bf16.py` 依赖 tensorflow 致 bf16 数据静默空跑假 PASS | 已修复：改 `ml_dtypes.bfloat16`，910B1 kernel UT 4/4 真实数据通过 |
| 950 CPU 仿真不支持 MicroAPI 谓词寄存器 | 环境限制遗留：kernel UT 以真机 TTK 为准，仿真修复后再补 CPU-sim UT |
| v 切核引入的空转核/边界 | vChunk 对齐取整致末尾分片 vBegin≥vLen 时 v-loop 自动跳过；vCores=1 时行为与切分前逐字节一致（tiling UT v_split 用例锚定 vCores=4/vChunk=2048/blockDim=32） |
| vocab.dim[0] 与 logits_max.dim[0] 配对三层（aclnn/tiling/kernel）均未校验，bt 不匹配时 kernel 按 vocab 行数外推行偏移 → GM 越界读 | 已闭环：arch35 tiling `CheckVocabInput` 增加配对校验，不一致 `GRAPH_FAILED` + EZ0009 结构化报错（A2 aclnn CheckShape 属非新增代码不改，tiling 层兜底）；真机负例 vocab=[8,2]/logits_max=[4] 验证被拒（plog 有报错记录）、316 正例与 319 kernel 用例无回归 |

## 9. 测试与精度验证建议

- 精度判据（per-dtype）：ttk 用例 tolerance 统一 (0.001, 0.001)（atol/rtol 双千分之一）。选型依据：kernel 内部全链路 fp32 计算（fp16/bf16 vocab 先升 fp32），实测 loss maxAbs ~1.5e-7、softmax maxRel ~6.6e-7，1e-3 判据对三种 vocab dtype 均有充足裕量；fp16/bf16 输入本身舍入远大于计算误差，无需更严判据。
- 覆盖：dtype(fp32/fp16/bf16 vocab) × v 扫描（<64、64/65 临界、vPerLoop 界 ±1、2 倍界、32000~152064 大 vocab、1035/4104 非对齐）× bt 扫描（1~9 行块界、63/64/65 核界、511/512/513 每核行块界、8192）× tilingKey(0/1) × 可选 input/weight 有无 × label_smoothing 透传，kernel/aclnn 双通路同构矩阵。
- DFX 怎么测：空 tensor（bt=0/v=0 应返回错误码不崩，tiling 守卫）；bt 配对负例（本地验证、不随交付：vocab 行数≠logits_max 行数时 tiling GRAPH_FAILED 拒收）；inf/nan（按 IEEE 透传，建议补专项用例）；非连续（aclnn Contiguous 机制，建议补 stride 用例）；内存越界（ttk memory_oob_status 已全 OK）；异常返回码（aclnn 四类参数校验）。
- 性能验证：SplitV 生效用例（bt<56 且 v>vPerLoop）两轮复测——57 条切核用例中重 case（>5μs，21 条）平均提速 57.5%、最高 72.8%（`fp32_bt8_v152064`：22.78μs→6.20μs，≈3.7×）；非切分用例 51 条重 case 无回归（±5% 噪声内）。
- 踩坑沉淀：①aclnn golden 签名必须按 C 头文件参数序（attr 在输出前 + 尾部占位），写错整轮 sweep 全挂；②大 shape 随机用例 flaky FAIL 多为 stat_rel_err 容差模型问题，让数据范围避开输出零点；③910B1 kernel UT 必须在 `build/tests/ut/op_kernel` 目录运行（数据生成依赖相对路径），否则静默空跑；④aclnn 通路验证前确认无 built-in 同名算子注册冲突。
