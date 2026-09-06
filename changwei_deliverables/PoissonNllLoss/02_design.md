# PoissonNllLoss — arch35 (Ascend950) 实现设计

> 对齐 01 需求；支持面全对齐 A2（fp16/fp32、input_x==target 同 shape、attr log_input/full/eps/reduction、reduction none/mean/sum），接口面亦对齐 A2（同样无 aclnn，仅 GE 图单通路）。
> 结构参照：`activation/bnll`（手写 elementwise 范本，Exp/Ln/Compare/Select 高层 API + dtype×buffer TPL key）+ `norm/euclidean_norm`（多核 workspace 部分和 + SyncAll 归约思路，本算子输出单标量而简化）。
> 历史：本算子最初按 12-DAG（BroadcastSch/ReduceSch）设计，因「运行时读 tilingData 选 DAG」造成连环耦合坑，已重构为**手写 elementwise + 两阶段确定性归约**（全仓实证手写为主流 ~216 vs DAG ~96）。本文档描述重构后的当前实现。

## 1. 范式选型

**选择：手写 `KernelPoissonNllLoss`（非 DAG、非 regbase reduce/broadcast 模板）。**

理由：
1. 计算主体是基础 elementwise（exp/log/mul/sub/compare/select），手写高层 LocalTensor API（`Exp/Ln/Mul/Sub/Adds/Muls/Compare/Select/Duplicate`）即可，清晰无耦合。
2. 归约在末端且输出单标量，不需 Norm 类 ReduceSch 回流机制，用两阶段确定性归约（§3）即可，避开 reduce 模板符号耦合坑。
3. 唯一保留的编译期「模板」是 dtype×BUFFER_MODE 的 TPL key 分发（基础、透明、无耦合，§3）。

## 2. 算法 → arch35 映射

逐元素（无跨元素依赖）：

1. **CopyIn**：`input_x`/`target` 同 offset 同 length 搬入（非广播，xGm/tGm 一一对应）。
2. **Cast→fp32**：fp16 输入 `NEED_CAST=true` → `Cast` 到 fp32 做全部中间计算；fp32 走 `ReinterpretCast`（零开销）。
3. **基础 loss**（运行时 if `logInput`）：
   - True：`loss = exp(input_x) - target*input_x`（`Exp`+`Mul`+`Sub`）
   - False：`loss = input_x - target*log(input_x+eps)`（`Adds(eps)`+`Ln`+`Mul`+`Sub`）
4. **斯特林项**（运行时 if `full`）：`Compare(target>1)`+`Select` 复现 `np.where(tgt>1, stirling, 0)`；`2π=6.283185307179586` 用 `Muls`。
5. **reduction**：`none`→直接写；`sum`/`mean`→两阶段确定性归约（§3）。fp16 输出末位 `Cast` 回 fp16。

## 3. 调度 / TilingKey

**只有 dtype × BUFFER_MODE 进编译期 key，共 4 个模板实例**：

| dtype | buffer | tiling key |
|---|---|---|
| fp32 | single(≤1024 elem) | 0 |
| fp32 | double(>1024) | 256 (0x100) |
| fp16 | single | 1 |
| fp16 | double | 257 (0x101) |

`key = doubleBufferKey*256 + dtypeIdx`（fp32=0/fp16=1）。**reduction/log_input/full/eps 均为 `PoissonNllLossTilingData` 运行时字段，不进 key**——由 kernel 内运行时 if 分支处理，这是相对旧 12-DAG 方案的核心简化。

调度模式：`reduction=none` 无 workspace；`sum/mean` 走 `SetScheduleMode(1)`（批调度，两阶段归约需所有核并发）。

## 4. Tiling 切分

手写分核分块（`op_host/arch35/poisson_nll_loss_tiling_arch35.cpp`，bnll 式）：
```
totalIdx        = EnsureNotScalar(input_x storage shape).GetShapeSize()  // rank-0 标量兜成 {1}
blockFactor     = CeilAlign(CeilDiv(totalIdx, coreNum), ubBlockSize)
usedCoreNum     = CeilDiv(totalIdx, blockFactor)
useDoubleBuffer = (totalIdx > 1024)
bufferNum       = useDoubleBuffer ? 12 : 9                              // 2 输入+3 workbuf+cast
ubFactor        = FloorAlign(ubSize/4/bufferNum, max(ubBlock,64))       // Compare/Select 需 256B(=64 fp32)对齐
meanCof         = 1.0 / totalIdx
SetBlockDim(usedCoreNum); ASCENDC_TPL_SEL_PARAM(dataType, doubleBufferKey)
```
- **入口守卫**（均返回 `GRAPH_FAILED`）：`totalIdx==0`（空 tensor）、`eps==0`、reduction 非 none/sum/mean、coreNum/ubSize==0。
- workspace：`none`=0；`sum/mean`=`usedCoreNum*8*sizeof(float) + 16MB`（每核 32B 对齐块存 fp32 部分和 + 系统预留）。
- TilingData（纯 POD）：`totalNum, blockFactor, ubFactor`（分核分块）；`eps, meanCof`（float）；`logInput, full, reduction`（运行时标志，reduction 0/1/2）。

## 5. Kernel 要点

```cpp
template <typename T_IN, typename T_COMPUTE, int BUFFER_MODE>
class KernelPoissonNllLoss {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;
    static constexpr bool NEED_CAST = !std::is_same<T_IN, T_COMPUTE>::value;  // fp16→fp32
    // Init: blockFactor*GetBlockIdx offset + 尾核裁剪; Process: 运行时二分 ProcessNone/ProcessReduce
};
```
- `T_COMPUTE` 恒 float；fp16 走 `NEED_CAST` Cast，fp32 走 `ReinterpretCast`。
- `ProcessNone`：逐 tile 算完 `DataCopyPad` 写 yGm（同 input shape）。
- `ProcessReduce`：各核 `LocalReduceSum`（fp32 局部全归约）累 partial → `DataCopyPad` 写 `wsGm[blockIdx*8]`（独占 32B 块）→ `SyncAll()` → block0 读回 usedCoreNum 个 partial，标量固定序求和 → mean 乘 `meanCof` → Cast 写 `yGm[0]`。**全程无 SetAtomicAdd**，聚合序由 blockIdx 静态定 → bitwise 可复现。

## 6. 支持范围（对齐 A2）

| 维度 | A5 arch35 | 相对 A2 |
|---|---|---|
| input_x/target/loss dtype | fp16 / fp32（中间 fp32），三者同 dtype | 一致 |
| shape | input_x==target 同 shape（严格非广播） | 一致 |
| attr | log_input/full/eps(≠0)/reduction(none/mean/sum) | 一致 |
| 通路 GE(geir) | ✅ | 一致 |
| 通路 aclnn | ❌（`ACLNNTYPE aclnn_exclude`，不生成） | 一致 |
| 通路 tf/onnx | ❌ | 一致 |
| 平台 | 仅 ascend950/arch35 | 🆕 首个 AscendC |

### 6.x 边界与异常（行为契约 / DFX）

- **空 tensor：一律不支持**。`totalIdx==0`（任意维为 0，元素总数 0）→ tiling `GRAPH_FAILED`。**无可空轴**——非归约轴亦不可空（对齐 A2 无空 tensor 路径）。
- **shape 不等**：infershape 逐维校验，rank 不同或任一维不等 → `GRAPH_FAILED`（跳过 -1 未知维、-2 未知 rank）。
- **eps 域**：`eps==0` → tiling `GRAPH_FAILED`（守护 log_input=False 的 `log(input_x+eps)`，对齐 A2 raise）。
- **log 域（log_input=False）**：`log(input_x+eps)` 当 `input_x+eps ≤ 0` 时进入 log 负/零域，产 nan/-inf，对齐 torch/A2 golden（不额外 clamp，非法域行为交由 golden 逐位对齐）。
- **exp 溢出（log_input=True）**：`exp(input_x)` 大 `input_x` 溢出 +inf，对齐 torch/A2；fp16 输出 Cast 时按 IEEE 饱和。
- **inf/nan 传播**：中间计算不做 nan 抑制（无 Maxs/CompareScalar 掩码逻辑），inf/nan 按算子链路自然传播，对齐 torch/A2 golden（none 逐元素、sum/mean 归约含 inf/nan 时结果为 inf/nan）。
- **full 斯特林掩码**：`target>1` 用 `Compare`+`Select`（非算术），`target≤1` 贡献 0；`target=0`/负值时若被掩码取 0 则不触发 `log(target)` 的负域（对齐 golden `np.where`）。
- **低精度 fp16**：全部中间量 fp32（exp/log/归约累加），末位 Cast 回 fp16，对齐 A2 fp32 中间量。

## 7. 交付物（arch35 规范）

- **build 路由**：`op_kernel/CMakeLists.txt` `add_kernel_sources(COMPUTE_UNITS ascend950 AUTO_SYNC ...)`；`op_host/CMakeLists` `SUPPORT_COMPUTE_UNIT=ascend950 / SUPPORT_TILING_DIR=arch35`；`config/ascend950/binary.json`；`ascendc_config.json` ascend950。
- **def/proto**：def `AddConfig("ascend950")`（input_x/target→loss，attr log_input/full/eps/reduction，dtype fp16/fp32）；`op_graph` proto `REG_OP(PoissonNllLoss)`；infershape（none→同 input_x，mean/sum→标量）。
- **通路**：仅 GE(geir)；`ACLNNTYPE aclnn_exclude` 不生成 aclnn（对齐 A2）；无 tf/onnx。
- **kernel/tiling**：`op_kernel/arch35/poisson_nll_loss.{h,_tiling_def.h,_tiling_key.h}` + `op_kernel/poisson_nll_loss.cpp` 入口；`op_host/arch35/poisson_nll_loss_tiling_arch35.{cpp,h}` + `poisson_nll_loss_tiling.{cpp,h}`（IMPL_OP_OPTILING 注册）。
- **examples**（test_geir）、**tests/ut**（op_host infershape + arch35 tiling + op_kernel）、**tests/assets/golden.py**（签名照 def：input_x,target,log_input,full,eps,reduction→loss；对标 torch + A2 TBE）。

## 8. 风险与对策

- **[已明确] 非广播**：切勿被 A2 compute 层表象的 `tbe.broadcast` 误导去补广播——A2 入口硬校验等 shape，broadcast 是死代码。A5 infershape 显式校验，不等即 `GRAPH_FAILED`。
- **[已明确] reduction 解析**：tiling 用 strcmp 三分支（String），非按 Int 解 String。
- **[已明确] 低精度**：fp32 中间量，输出 Cast 回，对齐 A2。
- **[风险] 归约确定性**：刻意避 SetAtomicAdd（加法非结合律 + 多核序不定 → 非确定）；用独占 workspace 块 + block0 固定序求和保 bitwise 可复现，待多核 ST 验证不踩踏。
- **[风险] log/exp 非法域**：不额外 clamp，交由 golden 逐位对齐 torch/A2；DFX 用例需覆盖 exp 溢出、log 近零/负域（见 §9）。

## 9. 测试建议

- **dtype**：fp16 / fp32；**reduction**：none / sum / mean；**属性**：log_input × full = 4 组合。
- **shape**：异构 rank 1D-5D、对齐/非对齐、buffer 切换点（1024/1025）、核数（64）边界、极小/大 shape。
- **data_range**：normal / tiny_pos（精度+log 域）/ large（exp 溢出边界）/ near_one（log~0）/ zero_tgt（斯特林掩码）。
- **反例**：空 tensor（拒绝）、shape 不等（拒绝）、eps=0（拒绝）、reduction 非法（拒绝）。
- **容差**：float32=1e-4、float16=1e-3；golden 对标 torch `PoissonNLLLoss` + A2 TBE。
- **确定性**：sum/mean bitwise 可复现（无 atomic）。
