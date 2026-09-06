# PoissonNllLoss arch35 设计文档

> 2026-07-15 重构对齐：本算子最初按 DAG + BroadcastSch/ReduceSch 范式设计（旧方案见
> `DESIGN.md.bak_dag_0715`），因"运行时读 tilingData 选 12 个 DAG"造成连环耦合坑
> （BatchInvariant 符号错位 / SEL / opbase 版本 / reduce 模板符号缺失），且经全仓实证
> 手写 kernel 是主流（~216 个手写 vs ~96 个 DAG，12-DAG 是全仓唯一异常），故重构为
> **手写 elementwise + 两阶段确定性归约**。本文档描述的是重构后的当前实现。

## 0. 支持范围（对标 A2）

- **geir / 图模式**：对齐 A2 IR（canndev `nn_norm_ops.h` 的 `REG_OP(PoissonNllLoss)`），IR 输入 `input_x` / `target`、输出 `loss`、attr `log_input/full/eps/reduction`。
- **aclnn / 单算子**：A2 无，A5 **新增**，通过顶层 CMakeLists `ACLNNTYPE aclnn` 由 def.cpp 自动生成 `aclnnPoissonNllLoss`（不手写 op_api）。
- **dtype**：float16 / float32（对齐 A2）；输入输出 dtype 必须一致，fp16 内部提升 fp32 计算再转回。
- **shape**：input_x 与 target **必须同 shape 同 dtype**（非广播算子；对齐 A2 入口等 shape 校验）。rank 1-8。空 tensor 不支持。
- **平台**：仅 ascend950 / arch35（DAV_3510）。def.cpp 只 `AddConfig("ascend950")`。

## 1. 算子分析

### 1.1 计算特征
- **计算模式**：逐元素计算（element-wise）+ 末端可选全轴归约（reduction none/sum/mean）
- **数据依赖**：计算主体无跨元素依赖，每个输出元素仅依赖对应位置的 input_x 和 target；归约在末端、全轴 → 标量、不回流（非 Norm 类）
- **计算复杂度**：每元素 exp/log/mul/add；full=True 另加 Stirling 项（含 log）
- **内存访问**：input_x/target 连续访问、一一对应；reduction=none 时输出连续，sum/mean 输出单标量
- **Shape 约束**：input_x 与 target 同 shape 逐元素；**非广播**（infershape 输出直接取 input_x shape，tiling 只用 input_x 元素数，kernel 中 xGm/tGm 同 offset 同 length）

### 1.2 范式选择

**选择：手写 KernelPoissonNllLoss（不用 DAG / 不碰 ReduceSch/BroadcastSch）**

**理由：**
1. **按真实复杂度分配工具**：计算主体是基础 elementwise（exp/log/mul/sub/compare/select），手写高层 API（`Exp/Ln/Mul/Sub/Adds/Muls/Compare/Select/Duplicate`）即可，清晰无耦合。
2. **归约在末端且输出单标量**：不需要 Norm 类的 ReduceSch 回流机制，用两阶段确定性归约（见 §2.3）即可，且避开了 reduce 模板的符号耦合坑。
3. **全仓实证手写是主流**：手写 kernel ~216 个 vs DAG 模板 ~96 个；"运行时读 tilingData 选 DAG"是全仓独有反模式，仅旧 poisson 这么写。
4. **唯一保留的"模板"是 dtype 的 TPL key 分发**（基础/透明/无耦合），见 §2.2。
5. **参考范本**：activation/bnll（数学复杂度相似的手写 elementwise，用 Exp/Ln/Compare/Select 高层 LocalTensor API）；归约部分参考 norm/euclidean_norm 的多核 workspace 部分和思路，但因输出单标量而简化。

## 2. Kernel 架构设计

### 2.1 KernelPoissonNllLoss 类结构

```cpp
template <typename T_IN, typename T_COMPUTE, int BUFFER_MODE>
class KernelPoissonNllLoss {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;   // double / single buffer
    static constexpr bool NEED_CAST = !std::is_same<T_IN, T_COMPUTE>::value;  // fp16→fp32
    // TQue: x / t / y ；TBuf: 中间 work buf + cmp buf + castX/castT
    // Init: 按 blockFactor*GetBlockIdx 算 offset + 尾核裁剪，SetGlobalBuffer
    // Compute: DeQue → (NEED_CAST?Cast:ReinterpretCast) → 高层 API 算 → 输出 Cast/Reinterpret
    // Process: 按 reduction 运行时二分 ProcessNone / ProcessReduce
};
```

- `T_COMPUTE` 恒为 float：fp16 输入走 `NEED_CAST` 先 Cast 到 fp32 计算，再 Cast 回 fp16。
- `BUFFER_MODE`（0/1）由 tiling 的 `useDoubleBuffer` 决定，是编译期 TPL key 的一维。

### 2.2 编译期分发（tiling key）

**只有 dtype × BUFFER_MODE 进编译期 key**，共 4 个模板实例：

```
ASCENDC_TPL_ARGS_DECL(PoissonNllLoss,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, ...),
    ASCENDC_TPL_UINT_DECL(BUFFER_MODE, 8, ASCENDC_TPL_UI_LIST, 0, 1));
```

| dtype | buffer | tiling key |
|-------|--------|-----------|
| fp32  | single(≤1024 elem) | 0 |
| fp32  | double(>1024)      | 256 (0x100) |
| fp16  | single             | 1 |
| fp16  | double             | 257 (0x101) |

key 公式：`key = doubleBufferKey * 256 + dtypeIdx`（dtypeIdx: fp32=0 / fp16=1）。

**reduction / log_input / full / eps 都是 `PoissonNllLossTilingData` 运行时字段，不进 key**，由 kernel 内运行时 if 分支处理。这是本算子相对旧 12-DAG 方案的核心简化。

### 2.3 Reduction 处理（两阶段确定性归约，无 atomic）

- **none**：`ProcessNone` —— 逐元素算完直接 `DataCopyPad` 写 yGm（输出同 input shape）。
- **sum / mean**：`ProcessReduce` —— 两阶段：
  1. 各核 CopyIn → ComputeLoss（复用 elementwise 公式）→ `LocalReduceSum`（fp32 局部全归约，用 `ReduceSum`+同步+`GetValue(0)`）累加 partial → `DataCopyPad` 写 `wsGm[blockIdx*8]`（每核独占 32B 对齐块，避免 sub-block 多核写竞争）。
  2. `SyncAll()` → block 0 读回 usedCoreNum 个 partial，标量循环求和（`GetValue`）→ mean 再乘 `meanCof` → Cast 写 `yGm[0]`（标量）。
- **关键**：全程**无 SetAtomicAdd**。fp32 中间累加 + 确定性两阶段归约保证 bitwise 可复现（fp16 输入也在 fp32 累加，对齐 golden）。这是"确定性"的实现基础，也是重构时避开 reduce 模板符号坑的方式。

## 3. Tiling 策略（手写分核分块）

### 3.1 分核 / 分块

手写，照 bnll 式（`op_host/arch35/poisson_nll_loss_tiling_arch35.cpp`）：

```
totalIdx   = EnsureNotScalar(input_x storage shape).GetShapeSize()   // rank-0 标量兜成 {1}
blockFactor = CeilAlign(CeilDiv(totalIdx, coreNum), ubBlockSize)     // 每核元素数
usedCoreNum = CeilDiv(totalIdx, blockFactor)                         // 实际用核
useDoubleBuffer = (totalIdx > MIN_SPLIT_THRESHOLD[=1024])
bufferNum   = useDoubleBuffer ? 12(DB) : 9(SB)                       // 2 输入+3 workbuf+cast
ubFactor    = FloorAlign(ubSize/4/bufferNum, alignUnit)             // alignUnit=max(ubBlock,64)
meanCof     = 1.0 / totalIdx                                         // mean 用
SetBlockDim(usedCoreNum)
ASCENDC_TPL_SEL_PARAM(context, dataType, doubleBufferKey)          // 定 tiling key
```

- Compare/Select 需 256B（=64 fp32）对齐，`alignUnit` 取 `max(ubBlockSize, 64)`。
- 空 tensor（totalIdx==0）直接 `GRAPH_FAILED`（对齐 A2 无空 tensor 路径）。
- reduction 非法字符串（非 none/sum/mean）`GRAPH_FAILED`。

### 3.2 workspace 与调度模式

- **reduction=none**：workspace = 0（无归约）。
- **reduction=sum/mean**：workspace = `usedCoreNum * 8 * sizeof(float) + 16MB`（每核一个 32B 对齐块存 fp32 部分和 + 系统预留）；且 `SetScheduleMode(1)`（批调度，所有核并发，两阶段归约需要）。

### 3.3 TilingData 字段（纯 POD）

```cpp
struct PoissonNllLossTilingData {
    int64_t totalNum, blockFactor, ubFactor;   // 分核分块
    float   eps, meanCof;                       // eps(log域) / mean 系数
    uint32_t logInput, full, reduction;         // 运行时分支标志(0/1 ; reduction 0/1/2)
};
```

## 4. 公式实现（kernel 内运行时分支）

### 4.1 基础 loss

`log_input=True`（运行时 if）：
```
loss = exp(input) - target * input        // Exp + Mul + Sub
```
`log_input=False`：
```
loss = input - target * log(input + eps)  // Adds(eps) + Ln + Mul + Sub
```

### 4.2 Stirling 项（full=True，运行时 if）
```
stirling = target*log(target) - target + 0.5*log(2π*target)   (target > 1)
stirling = 0                                                   (target <= 1)
loss = loss + stirling
```
用 `Compare(target > 1)` + `Select` 实现条件（对齐 golden 的 `np.where(tgt>1, ...)`）；`2π=6.283185307179586`，`0.5` 系数用 `Muls`。

### 4.3 Reduction（见 §2.3）
- none：`output = loss`（同 input shape）
- sum：`output = ΣΣloss`（标量，两阶段确定性归约）
- mean：`output = Σloss * (1/N)`（标量）

## 5. 数据类型处理
- 输入 float16 / float32；内部统一 float32 计算；输出与输入同 dtype。
- fp16：`NEED_CAST=true`，CopyIn 后 `Cast` 到 fp32，算完 `Cast` 回 fp16；fp32：`ReinterpretCast`（零开销）。
- 归约中间累加恒 fp32（fp16 输入也是），对齐 golden 的 fp32 累加，保精度与确定性。

## 6. 性能与确定性

### 6.1 并行 / buffer
- 手写分核：`SetBlockDim(usedCoreNum)`，每核处理 `blockFactor` 元素、UB 内按 `ubFactor` 分 tile 循环 CopyIn/Compute/CopyOut，尾块裁剪。
- double buffer（totalIdx>1024）：`BUFFER_NUM=2` 流水掩盖搬运；小 shape 单 buffer 省 UB。

### 6.2 确定性（bitwise 可复现）
- reduction=sum/mean 的归约**无 atomic**：各核 fp32 部分和写独占 32B workspace 块 → SyncAll → block0 固定顺序标量求和。多核聚合序由 blockIdx 静态确定，与调度无关 → 结果 bitwise 可复现。
- 对比：若用 fp32 SetAtomicAdd 求和，加法不满足结合律 + 多核进入顺序不定 → 非确定；本实现刻意避开。

## 7. 参考算子
- **activation/bnll**：手写 elementwise 范本（数值稳定 log(1+exp)，Exp/Ln/Compare/Select 高层 API + TPL key 分发）。
- **norm/euclidean_norm**：多核归约的 workspace 部分和 + SyncAll 思路（本算子输出单标量，简化掉 Phase2 的二次 ReduceSum）。
- **A2 TBE**：`/home/zl/canndev/ops/built-in/tbe/impl/poisson_nll_loss.py`（golden 对齐基准）。

## 8. 实现文件清单（重构后）

```
op_kernel/
├── arch35/
│   ├── poisson_nll_loss.h                # KernelPoissonNllLoss 手写实现主体(Init/Process/ProcessNone/ProcessReduce/LocalReduceSum)
│   ├── poisson_nll_loss_tiling_def.h     # PoissonNllLossTilingData 纯 POD
│   └── poisson_nll_loss_tiling_key.h     # bnll 式 TPL key(D_T_X × BUFFER_MODE)，无 REDUCE_TPL
└── poisson_nll_loss.cpp                  # 手写入口 template<D_T_X,BUFFER_MODE>，实例化 KernelPoissonNllLoss
（已删除：poisson_nll_loss_dag.h —— 旧 12 个 DAG 定义）

op_host/
├── arch35/
│   ├── poisson_nll_loss_tiling_arch35.cpp  # 手写分核分块 tiling
│   ├── poisson_nll_loss_tiling_arch35.h
│   ├── poisson_nll_loss_tiling.cpp         # IMPL_OP_OPTILING 注册
│   └── poisson_nll_loss_tiling.h           # PoissonNllLossCompileInfo(空 struct)
├── poisson_nll_loss_def.cpp                # 算子定义(4 attr)
└── poisson_nll_loss_infershape.cpp         # none→同 input shape；sum/mean→标量

tests/
├── ut/op_host/test_poisson_nll_loss_infershape.cpp   # infershape UT(5)
├── ut/op_host/arch35/test_poisson_nll_loss_tiling.cpp # tiling UT(10)
├── ut/op_kernel/test_poisson_nll_loss.cpp            # kernel UT(8, CPU mock)
├── assets/golden.py                                   # golden(对齐 A2 TBE + torch)
└── whitebox/                                          # 泛化用例生成器 + 结果 + xlsx
```

## 9. 测试要点
- dtype：fp16 / fp32；reduction：none / sum / mean；属性：log_input × full = 4 组合。
- shape：异构 rank 1D-5D、对齐/非对齐、buffer 切换点(1024/1025)、核数(64)边界、极小/大值。
- data_range：normal / tiny_pos(精度+log 域) / large(exp 溢出边界) / near_one(log~0) / zero_tgt。
- **非广播**：input/target 必须同 shape（旧文档"broadcast case"不适用，已移除）。
- 容差：float32=1e-4、float16=1e-3。golden 对标 torch `PoissonNLLLoss` + A2 TBE。
- 确定性：sum/mean 应 bitwise 可复现（无 atomic）。

## 10. 对标 A2 状态

✅ 功能完全对齐 A2 TBE：
- ✅ log_input=True/False
- ✅ full=True/False（Stirling，target>1 掩码）
- ✅ reduction=none/mean/sum
- ✅ full + mean/sum 组合
- ✅ dtype: float16, float32
- ✅ **shape 非广播（对齐 A2，非差异）**：A2 TBE 入口 `poisson_nll_loss`（canndev `.../poisson_nll_loss.py` L134-135）有硬校验 `if not operator.eq(shape_input, shape_target): raise "All input shape must be equal."`——**A2 实际不支持广播**，其 compute 层的 `tbe.broadcast` 因入口已强制等 shape 而是恒等死代码。A5 要求 input/target 同 shape 是**对齐 A2 的真实契约**（infershape 显式校验 shape 相等，不等返回 GRAPH_FAILED，对齐 A2 raise），**不是与 A2 的功能差异**。切勿被 A2 compute 层表象的 broadcast 误导去补 A2 自己都没有的能力。
