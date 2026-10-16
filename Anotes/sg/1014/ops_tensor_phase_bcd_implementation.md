# 2026-10-16 17:41:24 CST — GroupedMatmulSituQuant Phase B/C/D 组件化实现与验证记录

最新复查时间：2026-10-16 17:41:24 CST。用户分段结果为v3 stage1通过、stage2失败，已确认新增UB搬出中的非法dual+BF16转换及遗漏×64恢复。已改融合专用组件为单目标scalar64→BF16，详见[2026-10-16 17:41:24 v4记录](2026-10-16_17-41-24_fixpipe_dual_target_and_scale64_v4.md)。下方早期双目标BF16实现/纯cast描述属于历史错误方案，不是当前实现；仍需950实测精度性能。

最新复查时间：2026-10-16 16:36:00 CST。用户实测 v2 仍在融合同步报507015，后续507033在设备初始化而非算子阶段。新增v3显式UB释放握手、分段设备执行诊断、健康探针及wrapper假成功修复，详见 [2026-10-16 16:36:00 复查记录](2026-10-16_16-36-00_fused_fault_reaudit_v3.md)。**没有950实测，尚不能宣布内核错误/全部精度已解决。** 以下按时间保留历史过程。

> 落盘时间：2026-10-15 17:21:32 CST  
> 目标平台：Ascend 950 / arch35 / dav-3510  
> ops-nn 基线：`476eed05b`  
> ops-tensor 基线：`52a0fc9`  
> 范围：只修改 `grouped_matmul_situ_quant` 与 ops-tensor 新增/扩展组件；
> **未改动 `quant/situ_mx_quant` 或任何其他 ops-nn 算子，未删除 standalone/fusion-local SiTU 快照。**

## 1. 结论先说

本轮已按约束实现 Phase B/C/D 的代码骨架：

1. **Phase B：ops-tensor 通用 epilogue**
   - 新增纯 UB 的 BF16 SiTU tile；
   - 新增 SiTU + 现有 `Tile::MxQuant` 的 block epilogue；
   - 不依赖 ops-nn 的 tiling DTO。
2. **Phase C：MXFP8×MXFP4 fused kernel**
   - 继续使用现有 `GroupedWeightPrologueMx` 和 `BlockMmad<GroupedMatmulWithWeightQuantMx,...>`；
   - 新增 gate/up 左右半区配对 kernel；
   - 通过 L0C 双半区暂存解决 weight prologue 与 epilogue 争用 UB 的问题；
   - 用 tile ready/done flag 代替全核 `SyncAll()`。
3. **Phase D：融合算子切换**
   - 入口只调用新 ops-tensor fused kernel；
   - 删除运行时 Stage-2 standalone 调用；
   - 不再分配 `[M,2H]` BF16 用户 workspace；
   - host tiling 从完整 `2H` 调度改为输出宽度 `H` 调度。

但是，当前本机没有 `ASCEND_HOME_PATH` 和 Ascend 950 环境，所以本轮只能完成
source/diff/Python 检查，**不能把“代码已接通”写成“板端精度、性能已证明通过”**。
新路径必须在 Ascend 950 上按第 10 节命令继续验证。

## 2. ops-tensor 到底是干什么的

可以把 ops-nn 和 ops-tensor 理解成“整车”和“发动机总成”：

- **ops-nn** 定义一个对外算子：输入输出、dtype/shape 检查、属性、ACLNN/Torch 接口、
  业务 shape 和 host tiling。
- **ops-tensor** 提供可被多个算子复用的设备侧计算部件：切块、搬运、MMAD、
  量化、激活、scheduler 和 AIC/AIV 同步。

因此，本算子中的合理边界是：

```text
ops-nn:
  识别 M/K/N/E、检查 MX scale shape、选 baseM/N 和 n-resplit、填 tiling DTO
      |
      v
ops-tensor:
  weight prologue -> AIC MMAD -> SiTU epilogue -> MX quant -> 写 y/yScale
```

ops-tensor 不应 include `GroupedMatmulSituQuantTilingData`，否则通用组件会反向依赖业务算子。
现在 `gmsq_gmm_mx.h` 仍是薄 adapter：把 ops-nn DTO 转成 ops-tensor 的 `Params`。

## 3. prologue 和 epilogue 是什么

### 3.1 Prologue：主计算之前的“备料”

这里的 weight prologue 不是普通 C++ 函数前奏，而是 AIV 上真实执行的数据预处理：

1. 从 GM 读 packed MXFP4 weight 和 E8M0 scaleB；
2. 在 UB 中把 FP4 解包、缩放和转换成 Cube 能消费的 FP8 tile；
3. 把转换结果送到 L1；
4. 通过 AIV→AIC flag 告诉 Cube：这个 K/N tile 已就绪。

举例，业务 weight 是 `[E,3584,6144]`，每个 FP4 只占 4 bit。AIC 不是先等待整份
weight 转成 FP8，而是 AIV 只处理当前需要的 K×N 小块，AIC 消费这块时 AIV 继续处理
后续 K 块。这就是现有 A8W4 prologue/MMAD 流水。

### 3.2 Mainloop：Cube 做矩阵乘

AIC 读 A/scaleA 和 prologue 放到 L1 的 B/scaleB，对 K 分块累加，结果先留在 L0C 的
BF32 accumulator 中，最终 FixPipe 转成 BF16。

### 3.3 Epilogue：主计算之后的“收尾加工”

本算子的 epilogue 接收同一个输出 tile 的左右两半 BF16 结果：

```text
left  = GMM[:, j : j+tileN]
right = GMM[:, H+j : H+j+tileN]

gate/up = activateLeft ? (left,right) : (right,left)
situ = beta*tanh(gate/beta)*sigmoid(gate)
if linearBeta > 0:
    up = linearBeta*tanh(up/linearBeta)
out = BF16(situ*up)
y,yScale = MXQuant(out)
```

这个 epilogue 不再把中间 BF16 写到 GM，而是复用 ops-tensor 已有 `Tile::MxQuant`
直接生成 E4M3 `y` 和 E8M0 `yScale`。

## 4. 为什么不能直接把 prologue 和 epilogue 拼在一起

初始实现曾计划：左半 MMAD 结束就 L0C→UB，然后计算右半。对照现有
`GroupedWeightPrologueMx` 的真实 UB map 后发现这会覆盖数据。prologue 的 UB 大致为：

```text
0KB   ..  80KB   packed FP4 / scaleB input slots
80KB  .. 208KB   converted FP8 weight slots
208KB .. 212KB   bias input/output
212KB .. 213KB   MX transpose id
213KB .. 245KB   transformed scaleB output
```

也就是说，右半 weight prologue 工作时，它几乎会用满 UB。此时如果 AIC 把左半
GMM 结果写到 UB，两条 pipe 会读写同一物理地址，表现可能是精度随机错、死锁或只在
某些 shape 失败。

这个问题是通过以下代码证据定位的：

- 查 `kernel_wqgmm_mix_weight_prologue.h` 中所有 UB offset 和 static_assert；
- 查 `block_mmad_wqgmm_mx_mix.h` 中 L0C/L1 map；
- 对照 `block_mmad_qgmm_mx.h` 现有 L0C→UB split-M 用法；
- 检查 prologue flag 0/1 和新 epilogue flag 的冲突范围。

## 5. 最终采用的 L0C 双半区方案

Ascend 950 每个 AIC 的 L0C 是 256KB。将它分为两个 128KB 区域：

```text
L0C [0,       128KB) : left/gate-side BF32 accumulator
L0C [128KB,   256KB) : right/up-side BF32 accumulator
```

对每个 `(M tile, H tile)`，时序改为：

```text
AIV: prologue(left weight) ---- prologue(right weight) ---- wait ready ---- SiTU+MX ---- GM store
             |                           |                      ^              |
AIC:         +--> MMAD left -> L0C[0]    +--> MMAD right -> L0C[128KB]        |
                                                         |                    |
                                                         +-> pair L0C->UB ----+
```

两个 MMAD 都完成之前不写 UB。右半 MMAD 完成时，右半 prologue 已经被 AIC 完整消费，
此时才把两个 L0C 结果写入 AIV UB，不再与 prologue 冲突。

128KB 一半 L0C 能容纳的 BF32 元素数是：

```text
128 * 1024 / sizeof(float) = 32768 elements
```

所以 host 必须保证 `baseM * tileN <= 32768`。当 `baseM=256` 时，`tileN<=128`。
这就是本次需要调整切块策略的确切原因，不是为了“调参看起来更快”。

## 6. Phase B 实现细节

### 6.1 `situ.h`

新增：

```text
ops-tensor/include/blaze/epilogue/tile/arch35/situ.h
```

其接口只接受 UB gate/up/output、有效行列、对齐列和 scalar params。计算顺序按现有
A5 standalone/fusion-local 实现对齐：

- `|x|<0.6` 使用 degree-9 Horner/FMA tanh 近似；
- 其他范围使用 `2/(1+exp(-2x))-1`；
- sigmoid(gate) 保持相同运算顺序；
- `linearBeta=0` 和 `>0` 用编译期模板分支；
- 最后按 RINT 回到 BF16，保留独立 SiTU 与 MX quant 之间的 BF16 精度边界。

### 6.2 `block_epilogue_situ_mx_quant.h`

新增：

```text
ops-tensor/include/blaze/epilogue/block/block_epilogue_situ_mx_quant.h
```

它复用 `blaze/epilogue/tile/arch35/mx_quant.h` 的：

- `GroupMaxExp`；
- `GenScale`；
- `Quantize`；
- `TransScaleLayout`。

新 epilogue 最大配对 tile 为 `M=256,N=128`；每个 AIV 处理最多 128 行。静态 UB 账本为：

| 区域 | 字节 |
| --- | ---: |
| left BF16 | 32768 |
| right BF16 | 32768 |
| SiTU BF16 | 32768 |
| FP8 output | 16384 |
| scale/maxExp/reciprocal | 2560 |
| transformed scale rows | 4096 |
| **合计** | **121344** |

类中公开 `REQUIRED_UB_BYTES=121344`，便于 UT 和 host 约束同步。由于下一个 tile 的
weight prologue 会立即复用 UB，epilogue 在返回前显式等待 y/yScale 的 MTE3 写 GM 完成，
避免输出 DMA 还在读 UB 时它已被下一个 prologue 覆盖。

## 7. Phase C 实现细节

### 7.1 扩展现有 BlockMmad，不改旧路径语义

修改：

```text
ops-tensor/include/blaze/gemm/block/block_mmad_wqgmm_mx_mix.h
```

新增：

- `RunToUb`：单 tile L0C→UB 能力；
- `RunPairToUb`：左右两个 tile 先分别留在两个 L0C 半区，再成对写 UB；
- `PAIRED_L0C_MAX_MN=32768`：公开资源约束。

原有 `operator()` 仍走 GM 输出模式，所以现有无 epilogue A8W4 kernel 的对外语义不变。
内部只是把共用的 K-loop 收敛为 `Run<OutputMode>`。

### 7.2 新 paired-half kernel

新增：

```text
ops-tensor/include/blaze/gemm/kernel/kernel_wqgmm_situ_mx.h
```

它复用：

- `BlockSchedulerWqgmmNResplit`；
- `GroupedWeightPrologueMx`；
- `BlockMmad<GroupedMatmulWithWeightQuantMx,...>`；
- 新 `BlockEpilogueSituMxQuant`。

scheduler 只产生 `[0,H)` 的 `nOffset`。同一个 tile 的 weight 列分别是：

```text
left  weight columns = nOffset
right weight columns = nOffset + H
```

AIC/AIV 之间使用两组独立 flag：

- prologue/MMAD 仍用现有 flag 0/1 协议；
- epilogue ready/done 使用 4/6，并按 1 AIC:2 AIV 的 mode 4 映射到两个 AIV。

kernel 保留 groupList type 0/1 的原有算子契约；组件内部也保留 type 2 地址解析能力，
但 ops-nn 当前公开接口仍只允许 0/1，本次没有擅自扩展公开 API。

### 7.3 新 UT

新增：

```text
ops-tensor/tests/ut/op_kernel/grouped_matmul_situ_mx/
```

覆盖：

- `linearBeta=0/>0` 两个模板实例；
- public type assembly；
- `RunPairToUb` 组件契约；
- 121344-byte UB 和 32768-element L0C 静态契约；
- epilogue Init/UpdateNextProblem 的 CPU-debug smoke。

真正的板端数值对比由 ops-nn 现有 `test_grouped_matmul_situ_quant_precision.py`
完成，因为 tikicpulib 不模拟这条 FP8×FP4 MMAD/FixPipe 数值。

## 8. Phase D 实现细节

只修改以下当前融合算子文件：

```text
matmul/grouped_matmul_situ_quant/op_kernel/arch35/gmsq_gmm_mx.h
matmul/grouped_matmul_situ_quant/op_kernel/arch35/grouped_matmul_situ_quant.cpp
matmul/grouped_matmul_situ_quant/op_kernel/arch35/grouped_matmul_situ_quant_tiling_data.h
matmul/grouped_matmul_situ_quant/op_host/op_tiling/grouped_matmul_situ_quant_tiling.cpp
matmul/grouped_matmul_situ_quant/tests/ut/op_host/test_grouped_matmul_situ_quant_tiling.cpp
```

变化如下：

1. DTO 删除 standalone `SituMxQuantTilingData` 网格和 BF16 workspace 字段，只保留 GMM tiling
   和 `beta/linearBeta/activateLeft/hasLinearBeta`。
2. `gmsq_gmm_mx.h` 实例化 ops-tensor 新 kernel，直接传 y/yScale。
3. kernel 入口删除 `SyncAll()`、`TPipe` 和 Stage-2 standalone 调用。
4. host 使用 `H=N/2` 做 N-resplit，`mainN=128`、`minN=64`、`baseM=256`。
5. 用户 BF16 workspace 从 `align(M*2H*2,512)` 降为 0；`workspaces[0]` 仍保留框架约定的
   16MB system workspace。
6. host UT 改为检查 H 调度、SiTU scalar DTO 和“只有 16MB system workspace”。

以 A5 业务 shape `M=1539,K=3584,E=28,fullN=6144,H=3072` 为例：

```text
原两阶段：fullN=6144 / 32 AIC -> 约 N192 tile -> BF16 GM workspace -> SyncAll -> SiTU
新路径：  H=3072    / 32 AIC -> N96 paired tile -> L0C pair -> UB SiTU+MX -> y/yScale
```

对这个业务 shape，逻辑 N 从 192 变成 96，但每个 tile 同时做 left/right 两次 MMAD，
覆盖的完整 GMM 列数仍是 192；调度语义从“单个 GMM N tile”变成了“一对 gate/up tile”。

## 9. 与 A5 基线/原实现的相同点和差异

### 相同点

- A=E4M3 MXFP8，B=E2M1 MXFP4 ZN，scaleA/B=E8M0；
- 继续使用 A8W4 weight prologue 和 MX MMAD；
- `baseM=256`；
- SiTU 保留 standalone 的近似、RINT 和 BF16 中间边界；
- MX quant 使用 ops-tensor 现有 OCP 组件。

### 差异

- A5 GMM 单算子的 scheduler 看完整 N；新 fused scheduler 看 H，然后显式配对 `j` 和 `H+j`。
- 原融合实现在 GM 中物化 `[M,2H]` BF16；新路径只在 L0C/UB 保留 tile。
- 为满足双 L0C 半区容量，新路径强制 paired `tileN<=128`。
- 现有 prologue 与每个 half 的 MMAD 仍可流水；但当前 epilogue 在每个 paired tile 之后串行，
  还没有做跨 tile 的 prologue/epilogue 双缓冲。

## 10. 验证记录和板端命令

### 10.1 本机已完成

- `git diff --check`：ops-nn 通过；
- `git diff --check`：ops-tensor 通过；
- 检查 ops-nn diff：没有任何其他算子代码改动；
- Python 语法检查需使用可写 pycache 目录；
- 本机 `ASCEND_HOME_PATH` 未设置，无法运行 AscendC/tikicpulib 编译和 950 板测。

### 10.2 Ascend 950 环境必须执行

先确保 ops-nn 与本次 ops-tensor 工作树为同级目录，因为
`cmake/third_party/ops-tensor.cmake` 会优先使用 `../ops-tensor`。然后按用户已确认的流程：

```bash
bash build.sh --pkg --ops=grouped_matmul_situ_quant --soc=ascend950
./build_out/xxx.run --install-path=/home/custom
source /home/custom/vendors/custom_nn/bin/set_env.bash
pip install /home/ops-nn/torch_extension --no-deps --force-reinstall
bash build.sh --run_example grouped_matmul_situ_quant --vendor_name=/home/custom --soc=ascend950
bash build.sh -u --ophost --ops=grouped_matmul_situ_quant --vendor_name=/home/custom --soc=ascend950
```

ops-tensor UT：

```bash
cd /home/ops-tensor
bash build.sh --opkernel -u --ops=grouped_matmul_situ_mx --soc=ascend950
```

全量精度：

```bash
cd /home/ops-nn/matmul/grouped_matmul_situ_quant/tests/st
python3 test_grouped_matmul_situ_quant_precision.py --suite regression
python3 test_grouped_matmul_situ_quant_precision.py --suite all-business
python3 test_grouped_matmul_situ_quant_precision.py --suite all
```

重点必须单独确认：

- `empty_experts`；
- `mx_m_tail_baseM`；
- `linear_beta_off`；
- `activate_right`；
- A5 `M=1539,E=28,K=3584,N=6144`；
- M=128/512/1024/21504/25600/512000/516096。

性能：

```bash
python3 test_grouped_matmul_situ_quant_precision.py --suite business --benchmark --warmup 20 --repeats 100
python3 test_grouped_matmul_situ_quant_precision.py --only business_m1024 --benchmark --warmup 50 --repeats 200
```

## 11. 当前局限和后续优化点

1. **未经 950 编译/板测。** 当前不能声称已达到 279us，也不能声称三个精度 case
   已通过。
2. **epilogue 尚未跨 tile 掩盖。** 当前同一 AIV 先完成左/右 weight prologue，再做
   SiTU+MX；AIC 在 epilogue 期间等待 done。这一版首先保证 UB 所有权正确。
3. **A 被两个 half 分别搬运。** `RunPairToUb` 暂时复用两次现有 MMAD Run，左右半各自
   搬 A/scaleA。后续可开发 pair-aware mainloop 在 L1 复用 A，这很可能是向 279us 靠近的下一步。
4. **tileN 最大 128。** 这是当前 L0C 双半区正确性契约。若要支持 N256 paired tile，
   必须改 baseM 或改成其他暂存/计算策略，不能只放宽 host 检查。
5. **跨仓版本强绑定。** ops-nn 包含新公开头，必须与包含它们的 ops-tensor 版本一起构建/发布。
6. **没有删除本地 SiTU 快照。** 这是本次明确的范围要求；它们现在不在 fused 入口的
   运行时路径上，但仍保留在目录中作为回退/对照实现。

## 12. 下一步的性能定位顺序

不应直接继续改 tile 猜性能。板端应先用 profiler 分开看：

1. left/right 两次 A/scaleA GM→L1 的重复带宽；
2. prologue vector 和 AIC MMAD 的 overlap 比例；
3. AIC 等待 epilogue done 的 stall；
4. L0C→UB 两次 FixPipe 开销；
5. SiTU 与 MX quant 各自 vector 时间；
6. y/yScale MTE3 写回是否成为新串行尾部。

如果 1024 shape 仍与 279us 有明显差距，优先级应是：

```text
pair-aware MMAD 复用 A/scaleA
  > epilogue/prologue UB ping-pong 或两 AIV 分工
  > 根据 profiler 重新选 M/N tile
  > 数学微调
```

数学微调放在最后，因为当前历史失败已经说明：在没有分离 GMM 和 SiTU/MX 误差前改 tanh、
reduce 或 cast 顺序，容易同时制造新精度问题和无法归因的性能变化。

## 13. 2026-10-16 10:57:57 CST — `CeilAlign` 编译失败与全链路编译审核

### 13.1 报错的真正位置和原因

本次首个确定的编译错误在 ops-nn host tiling：

```text
matmul/grouped_matmul_situ_quant/op_host/op_tiling/
grouped_matmul_situ_quant_tiling.cpp
```

`BuildA5MxNResplit()` 在小 N、expert 数已足够填满 cube core 的分支中调用了
`CeilAlign(...)`，但该 host `.cpp` 只定义了本地 `CeilDiv(...)`，没有声明
`CeilAlign`。它也不应该依赖 ops-tensor 的设备侧 `Blaze::Gemm::CeilAlign`，因为那个函数
带 `__aicore__` 属性，不是 host tiling 工具。

修复方式是在同一 host 编译单元的匿名 namespace 中补上纯 host 函数：

```cpp
uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return CeilDiv(value, alignment) * alignment;
}
```

并将原调用改为 `AlignUp(CeilDiv(n, mainBlockCount), GMSQ_MX_C0)`。该分支中
`mainBlockCount >= 1`，`GMSQ_MX_C0 == 32`，所以不存在除零。

### 13.2 同轮完成的编译级收紧

为避免修复第一个报错后又遇到模板头文件的后续报错，对 ops-tensor 新组件也做了
直接依赖和模板语法审核：

1. `kernel_wqgmm_situ_mx.h` 直接 include `blaze/gemm/utils/common_utils.h`，
   不再依赖 weight-prologue 头的传递 include。
2. 新 kernel 中的 `CeilDiv/CeilAlign` 全部使用
   `Blaze::Gemm::CeilDiv/CeilAlign`，`BLOCK_CUBE` 使用 `AscendC::BLOCK_CUBE`。
3. 新 kernel 直接 include `kernel_operator_list_tensor_intf.h`，因为它自己使用
   `AscendC::ListTensorDesc`，不再依赖其他头文件顺带引入。
4. `BlockEpilogue` 的依赖类型先定义成局部 alias，再构造
   `ProblemShape/BlockShape/OutputOffsets/InputHalf`，避免在表达式中反复触发
   AscendC 编译器的依赖名解析边界。
5. `BlockMmad` 内部的输出模式模板参数从私有依赖 enum 改为
   `uint8_t` 常量。原来类外定义需要
   `template <typename BLAZE_...::OutputMode Mode, ...>`，标准 C++ 可以表达，但对定制编译器
   的解析更敏感；改后不改变 GM/UB/KEEP_L0C 三种运行语义。
6. `BlockMmad` 本轮新增路径中的 `CeilDiv/CeilAlign/Align32` 也改成
   `Blaze::Gemm::...` 完整限定。
7. 删除 ops-tensor UT 中用 `int` 伪造 Tensor API 参数的 `RunPairToUb`
   `decltype` 检查。那个检查不能验证真实 tensor 契约，却可能在函数体实例化时产生
   与真实 kernel 无关的模板错误。Kernel 类型装配和 epilogue smoke 仍保留。

### 13.3 host/kernel/调用契约复核

本轮逐项核对了：

- `GmsqMxGmmTiling` 到 `BlockSchedulerWqgmmNResplit::Params` 的 10 个字段顺序；
- `BlockMmad::Params` 的 `x/scaleA/scaleB/bias/output` 顺序；
- `GroupedWeightPrologueMx::Params` 的 packed FP4 weight 指针；
- `BlockEpilogueSituMxQuant::Params` 的 `y/yScale/beta/linearBeta/activateLeft`；
- op definition、ACLNN、kernel entry 的
  `x/weight/deqScale/perTokenScale/groupList/y/yScale` 顺序；
- `scaleA=[M,K/64,2]`、`scaleB=[E,N,K/64,2]`、
  `weight storage=[E,K/32,N/16,16,32]`的 host/example 形状契约；
- mixed-core 比例 `1 AIC : 2 AIV`、blockDim 和 scheduler 的 AIV block index 折算；
- ops-nn kernel 只 include ops-tensor 公开头，没有回退到其他 ops-nn 算子的私有头文件。

host UT 新增 `SmallNWithEnoughExpertsUsesAlignedSingleBlock`，使用
`M=32,E=32,K=256,N=256`，专门进入此次的对齐分支，期望逻辑 H=128 保留为一个
N128 block。

### 13.4 已完成与尚未能完成的验证

已完成：

- ops-nn `git diff --check` 通过；
- ops-tensor `git diff --check` 通过；
- 全量搜索确认 host tiling 已无未声明 `CeilAlign`；
- 新 ops-tensor kernel/epilogue 中对齐工具的声明头和 namespace 均显式；
- Python 精度脚本和 Torch wrapper 完成 `py_compile`。

本机无法完成真实 Ascend 950 编译，不能把静态审核写成“已经上板编译通过”：

- ops-nn `build.sh` 在进入 CMake 前就被 macOS Bash 3.2 拒绝，报
  `declare: -A: invalid option`；
- 本机没有 `bisheng/ccec_compiler` 和 `ASCEND_HOME_PATH`；
- ops-tensor 的 `include/tensor_api` submodule 未初始化，且没有 tikicpulib CPU-UT 完整环境。

因此需在用户的 Linux+CANN+Ascend950 环境中按第 10 节命令重跑。建议先独立跑：

```bash
cd /home/ops-tensor
bash build.sh --opkernel -u --ops=grouped_matmul_situ_mx --soc=ascend950

cd /home/ops-nn
bash build.sh --pkg --ops=grouped_matmul_situ_quant --soc=ascend950
bash build.sh -u --ophost --ops=grouped_matmul_situ_quant --vendor_name=/home/custom --soc=ascend950
bash build.sh --run_example grouped_matmul_situ_quant --vendor_name=/home/custom --soc=ascend950
```

第一条可以尽早隔离 ops-tensor 头文件/模板问题；第二、三条覆盖 ops-nn kernel 和 host
tiling；最后一条覆盖 ACLNN 参数顺序、tiling 调用和真实 launch。

## 14. 2026-10-16 14:29:16 CST — CMPMODE 编译失败、MX scale 跨 tile 写回与验证补全

记录时间：2026-10-16 14:29:16 CST（Asia/Shanghai）。本节针对当前 Phase B/C/D 组件版；
与上一轮性能脚本要求安装的“精度已验证旧 workspace 版”是不同的 kernel 版本，
不能把旧版的验证结果移用到此组件版。

### 14.1 编译错误的确切来源

真正出错的是相邻 ops-tensor 仓库中的：

```text
include/blaze/epilogue/tile/arch35/situ.h:135
include/blaze/epilogue/tile/arch35/situ.h:166
```

这两处分别属于 gate 的 tanh 分支选择和可选 linear-beta 的 tanh 分支选择：

```cpp
// 修改前
AscendC::Reg::Compare<float, CMPMODE::GE>(...);
// 修改后
AscendC::Reg::Compare<float, AscendC::CMPMODE::GE>(...);
```

本地 asc-devkit 源码 `impl/basic_api/utils/kernel_utils_mode.h` 明确把
`enum class CMPMODE` 声明在 `namespace AscendC` 中。原 standalone/fusion-local
SiTU 文件有局部 `using namespace AscendC;`，因此原文件中的短名称可解析。
新组件位于 `Blaze::Epilogue::Tile`，没有该 using，却留下了两处短名称。
这不是少安装库、不是 ACLNN 接口名错误，也不是需要定义一个 CMPMODE 宏。

修复采用完整命名空间限定，避免要求每个调用者提前声明 using。两处必须一起修改，
否则 linearBeta>0 与关闭分支的覆盖仍不完整。这一修复不改变数学运算、阈值或指令比较模式。

### 14.2 为什么上一轮没有检视出来

上一轮审核集中在已经报错的 host `CeilAlign`、新 kernel 的工具函数限定、
DTO/参数顺序及 include 依赖，没有对 SiTU tile 的所有非依赖名称逐项检查，
遗漏了这两处 `CMPMODE`。这是审核覆盖不完整。

此前的 `py_compile` 只检查 Python，`git diff --check` 只检查文本格式；
它们都不解析 AscendC C++。本机没有 CANN 编译器和设备，之前也没有执行成功的
设备编译结果，因此先前“静态审核通过”不能作为“编译已通过”的证据。

还需更正测试覆盖的解释：现有 ops-tensor UT 只覆盖类型组装和 epilogue Init/Update，
没有执行 SiTU 计算与 MX 输出；但 `CMPMODE` 是非依赖名，在头文件被正常解析时就
应被发现，并不一定要等到模板实例化。因此不能把此次漏检简单归因为“没有调用计算函数”。
真实原因是没有成功执行相关 C++ 编译；不应假定已有 UT 已经替我们检查过它。

本次新增独立头文件编译回归，调用方不写 `using namespace AscendC`，直接 include
真实 `situ.h` 并显式实例化 `SituBf16<false>`、`SituBf16<true>`。其 SDK 声明 stub
只用于普通 C++ 名称/类型检查，不能用于生成设备二进制或证明硬件数值精度。

实际前后对照：

- 修复前：本机 C++ 编译器在第 135、166 行复现 `use of undeclared identifier 'CMPMODE'`；
- 修复后：`ASC_DEVKIT_MAJOR=8/9` 两个 include 分支都通过，两种 linear-beta 模板均被实例化。

### 14.3 同轮发现的真实精度隐患：N96 tile 多写 scale

代码证据是现有 host UT 明确期望：在 32 个 Cube 核上，业务输出 H=3072 按
32 个 N96 tile 调度。此前 epilogue 使用：

```text
scaleBlockN = ceil(tileN / 64) * 2
```

作为 UB 量化/transpose 的行宽，并把同一宽度直接用于 GM 写回。对 N96：

```text
真实数据：96 / 32 = 3 个 MX scale
UB 为量化补齐到 128 个值：4 个 scale（最后一个属于 padding）

tile 0：真实 scale 索引 0,1,2；旧代码却写 0,1,2,3
tile 1：真实 scale 索引 3,4,5；旧代码却写 3,4,5,6
```

不同核的 GM 写回存在交叠。tile 0 的零 padding 可能覆盖 tile 1 的第一个真实 scale，
最终 tile 还可能越过本行末尾。该结论由地址范围直接推导，成立与否不依赖板端计时。
但不能在没有新板端数据时宣称它解释了所有历史 empty-experts/M-tail/linear-beta 失败。

修复没有调整 host 切块，也没有修改共享 MX quant 算法：

1. `scaleBlockN_` 继续表示 UB 的 padded 行宽，`TransScaleLayout` 仍使用它作为源行距。
   不能把它直接改成 3，否则下一行的 scale 读取也会错位。
2. 新增 `scaleCopyN_`，表示本 tile 实际拥有、应写到 GM 的 scale 列数。
3. 新增 SiTU 专用 `situ_mx_scale_layout.h`，计算有效 scale 数和最终行尾 padding 的归属。
4. 内部 N96 tile 只写 3 个 scale；最终 tile 才能写公开 `[ceil(H/64),2]` 所需的 padding。
5. 对“最终 tile 为偶数个 MX group，但此前已写奇数个 group”的情况，UB 量化没有生成
   行尾 pad，需要在 32B 行缓冲中显式初始化那一个字节。该地址不保证 32B 对齐，
   使用现有 Reg API `StoreUnAlign`/`StoreUnAlignPost`。
6. pad 初始化位于 V→MTE3 同步之前，保证写回读到新值；正常业务 H=3072 无此额外分支。

回归直接执行生产代码中的标量长度函数：输出宽度 32～6144（步长 32），
分块模式 32/64/96/128 及混合分块，共 960 种，检查每个输出 scale 字节恰好一个写者、
没有跨行越界、最终 padding 归属正确。结果为全部通过。

### 14.4 精度验收脚本的误判通过条件也需要修正

旧脚本存在两处判定漏洞：

- `abs(actual_code - expected_code) == 128` 被无条件接受；这个差异不仅代表 +0/-0，
  也可能是 +1/-1，因此可能放过非零值符号翻转。
- `expected_value≈0` 被无条件接受，没有约束 actual；可能把“期望零、实际非零”判为通过。

现改为有限值检查、同码、双方均为零或原有相对误差阈值 0.112。
E8M0 code 差不超过 1 的现有阈值保持不变，没有通过放宽阈值来制造精度通过。
新增 CPU 判定测试，覆盖 +1/-1、+0/-0、零/非零及超原阈值的 1.125/1。
新增 NPU 回归 `mx_n96_scale_overlap`：E=2,M=55,K=256,N=6144，覆盖 N96 scale 边界。

当前机器没有 PyTorch，CPU 判定测试仅完成语法检查，尚未执行；它将在下面的服务器
验证入口中作为独立步骤执行。设备数值正确性仍必须通过真实 NPU 精度测试确认。

### 14.5 文件范围与同步要求

ops-tensor：

```text
include/blaze/epilogue/tile/arch35/situ.h
include/blaze/epilogue/tile/arch35/situ_mx_scale_layout.h        # 新文件，必须同步
include/blaze/epilogue/block/block_epilogue_situ_mx_quant.h
```

ops-nn：

```text
matmul/grouped_matmul_situ_quant/tests/compile/check_situ_header.sh
matmul/grouped_matmul_situ_quant/tests/compile/situ_header_smoke.cpp
matmul/grouped_matmul_situ_quant/tests/compile/situ_scale_layout_test.cpp
matmul/grouped_matmul_situ_quant/tests/compile/stubs/kernel_operator.h
matmul/grouped_matmul_situ_quant/tests/compile/stubs/kernel_basic_intf.h
matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py
matmul/grouped_matmul_situ_quant/tests/st/verify_installed_arch35.sh
```

其他 ops-nn 算子保持原样，包括 `quant/situ_mx_quant`。本次没有修改用户已有的
`Anotes/sg/fix-bug.md` 或上一轮性能比较脚本。

只同步 ops-nn 不够。`cmake/third_party/ops-tensor.cmake` 优先读取同级 `../ops-tensor`，
必须把上述三个组件文件一并更新到实际编译使用的 ops-tensor，再重新构建算子包。
不要只修改 `build_out` 中的暂存头文件；下次打包会被源码覆盖。

### 14.6 从重新编译到调用、精度验收的完整步骤

在服务器上确保两个仓同级并已同步，再执行：

```bash
cd /home/ops-nn

# 普通 C++ 检查：两个 SiTU 模板、名称解析、960 组 scale 写回范围。
bash matmul/grouped_matmul_situ_quant/tests/compile/check_situ_header.sh /home/ops-tensor

# 真实 CANN 9.2 / Ascend950 设备编译；如仅验证融合，可只指定融合算子。
bash build.sh --pkg --ops=grouped_matmul_situ_quant,situ_mx_quant --soc=ascend950

# xxx.run 替换为上述本次编译实际生成的包名。
./build_out/xxx.run --install-path=/home/custom
source /home/custom/vendors/custom_nn/bin/set_env.bash
pip install /home/ops-nn/torch_extension --no-deps --force-reinstall

# 自动执行 host UT、已安装 ACLNN example、精度判定测试、regression+全部业务 shape。
bash matmul/grouped_matmul_situ_quant/tests/st/verify_installed_arch35.sh /home/custom
```

最后一个脚本使用 `set -euo pipefail`，任何一步失败都返回非零，不会因为 `tee` 保存日志
而吞掉原命令错误；日志保存在带时间的 `build_out/gmsq_validation_YYYYMMDD_HHMMSS/`。
缺少 NPU 或型号不对会报错，不把 skip 当作成功。`--suite all` 包含历史回归、
本次 N96 回归、A5 M1539 以及 M1/128/512/1024/21504/25600/516096/512000 的全部业务场景。

### 14.7 本轮实际验证边界

已实际执行通过：

- 未修复版本的 CMPMODE 错误复现，以及修复后独立 C++ 头文件回归；
- 生产 scalar layout helper 的 960 组写回归属检查；
- 新 shell 脚本语法检查、修改后 Python 脚本语法检查；
- ops-tensor diff 格式检查和本轮文件范围核对。

尚未实际执行：CANN 设备编译、安装包 ACLNN launch、PyTorch 判定测试及 Ascend950
全量数值精度测试。本机无 CANN 编译器、PyTorch 和 950 设备，因此本节不能记为
“编译、调用、精度均通过”。当前可确认的是已修正可复现的命名空间编译错误、
消除了已证明的 scale 写回范围交叠，并提供了不会把失败伪装为成功的完整板端验收入口。

## 15. 2026-10-16 15:13:31 CST — 最新代码的单算子差分验证、调用合同与小 tile 同步

记录时间：2026-10-16 15:13:31 CST（Asia/Shanghai）。

本轮不再以旧 workspace 版为目标：精度脚本和性能脚本均更新到当前代码的调用合同，直接比较 CANN WeightNz GMM → 仓内 SituMxQuant 与最新融合输出。两个 ops-nn API adapter 均从当前源码 JIT；实际设备 kernel 仍需重新编译安装。完整分析、文件修改与板端命令集中记录在 [2026-10-16 15:13:31 最新精度与性能对比](2026-10-16_15-13-31_latest_precision_performance_comparison.md)。

本轮新增的关键发现：旧 ST 的 period-4 X 与 period-16 正负 weight 沿 K 完全抵消，且 gate/up 两半固定相同，因此此前“通过”的数据覆盖不足。现在使用非周期固定种子数据、七种不同 X 行和一项非单位 MX scale 回归，保留所有原业务 shape。

设备代码本轮仅修改 ops-tensor `block_mmad_wqgmm_mx_mix.h` 的新融合模式：MmadMx 遵循的小 tile K 累加约束要求 `(m/16)*(n/16)<10` 时插入 `PIPE_M` 屏障。新增编译期参数，只在 `OUTPUT_MODE_KEEP_L0C` 开启，并且只在仍有下一次 K 累加时生效。GM/普通 UB 模式实例化为 false，不修改其他算子的原执行路径。

接口侧使 InferShape/launcher 的 Float 属性打包一致，example 与融合 adapter 的三维 scaleA/yScale 格式对齐本算子 OpDef ND，并补全第一处错误信息。精度测试默认独立进程逐 case 运行，避免首个 507015 污染后续所有结果；性能脚本必须精度预检成功后才计时。

已通过：两分支 SiTU header smoke、960 组 scale layout、48 组 GMM descriptor 地址检查、五项 host contract/data 测试和 Python/shell 语法检查。未执行：真实 SDK 下的新 adapter 编译、950 launch、最终精度与性能。161002 的唯一触发条件和所有 507015 的板端根因尚不能从用户提供的简短状态码确定，不能把小 tile 同步修正等同于已证实解决所有设备异常。

## 16. 2026-10-16 15:54:16 CST — 依据实际截图修正 AIV 共享 UB 交接

记录时间：2026-10-16 15:54:16 CST（Asia/Shanghai）。用户的新截图已显示 example 进入融合 kernel 后 AIV timeout/trap；perf 的 CANN GMM CPU 校验、standalone SiTU 同步已完成，失败发生在融合后的同步。不能继续把本次错误解释为 workspace 参数错误或 Torch format-cast 错误。

本轮逐段核对发现，之前 `Wait<PIPE_V>` / `MTE3_V` 没有在 950 上阻止 scalar 继续下发 MTE2，因此不能保护 prologue 与 epilogue 重叠 UB 的完整生命周期。此外，旧 paired Run 从偶数补齐的输出 M 读取 A/scaleA，可能越过实际 GM 输入；手工 InitSocState 入口也未显式最终排空。

现改为：新增 `situ_mx_sync.h`；tile 交接使用 PIPE_S 等待；prologue 排空 outstanding credit 并以 MTE3_S 交接；输出搬运以 MTE3_S 等完成；paired MMAD/Fixpipe 关闭 unitFlag 并显式建立 M_FIX；A/scaleA 按真实 M 读取；kernel 退出前 PIPE_ALL。其他算子原路径不调用 drain，GM/普通 UB 模式保持原行为。

精度回归新增连续 UB 复用和末尾单行专家场景，`--suite all` 共19项；perf 各阶段增加明确 launch/synchronized 标记。一键 installed 验证脚本在 example/全精度之后继续跑 A5/M1539 和 M1024 性能预检及计时。

完整截图判读、确定缺陷/未证实推断的区分、代码范围、同步 flag 表、前次修正为何未解决设备故障、性能局限与板端命令，见 [融合 AIV 异常与 UB 交接 v2，2026-10-16 15:54:16](2026-10-16_15-54-16_fusion_aiv_timeout_ub_handoff_v2.md)。生产同步 helper 的 instrumented C++ 检查和9项 host contract/data 检查通过；没有板端编译、精度或性能的新通过结论。
