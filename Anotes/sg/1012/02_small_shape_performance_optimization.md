# GroupedMatmulSituQuant 小 shape 性能定位、第一轮修复与预展开快路径

日期：2026-10-13

## 1. 结论

`grouped_matmul_situ_quant` 原本在 `M<=128` 时稳定约 1977 us，不是 Situ/Vector
计算慢，而是每次调用都把整份 `E=14,K=3584,N=6144` INT4 权重展开成 INT8，
且原实现以单个 `16x64` tile 为调度单元，产生 301056 个细粒度 work item。

第一轮修复把 32 个连续 K-block 合成一批，并用两次 2D DMA 代替每个 tile 的两次
输出 DMA，work item 降至 9408。实测的小 shape 固定下限从约 1977 us 降至约
330 us，证明定位正确。

但 330 us 已经主要是整份权重展开的真实带宽和转换开销，而不再是不合理的小 tile
调度开销。如果每次 inference 仍然必须输入 packed INT4，950 路径很难稳定达到 A3
基线的 279 us。为此第二轮修改保留 INT4 兼容路径，同时增加「模型加载时一次性
预展开为 INT8 C0=32 NZ」快路径。快路径每次调用直接进入 Blaze GMM，删除 Stage-0、
Stage-0 后的全核 barrier 和 expanded-weight workspace。最终同进程 A/B 实测为：

- packed INT4：426.587 us；
- pre-expanded INT8：242.979 us。

快路径比 packed 路径降低 183.608 us（43.04%，1.756x），并比 A3 基线
279 us 快 36.021 us（12.91%）。因此 1024 shape 的目标已达成；业务收口是
在模型加载期一次性预展开并缓存 INT8 NZ，forward 不再传 packed INT4。

## 2. 实测数据与反推

### 2.1 修复前

| M | 融合算子 | 注释 V 后 | 解读 |
| ---: | ---: | ---: | --- |
| <=128 | 约 1977 us | 几乎不变 | 存在与 M 无关的大额固定开销 |
| 512 | 2001 us | 1980 us | V 段只占约 21 us |
| 1024 | 2090 us | 2064 us | V 段只占约 26 us |
| 约 20k | 约 4000 us | - | M 较大后 GMM 计算量开始占主导 |

因此对 1024 shape，即使把 Situ/Vector 完全删除也只能减少约 26 us，不可能解释
`2090 - 279` 的差距。

### 2.2 第一轮批处理修复后

| M | 修复前 | 第一轮修复后 | 变化 |
| ---: | ---: | ---: | ---: |
| <=128 | 约 1977 us | 约 330 us | 约 -83% |
| 512 | 2001 us | 约 350 us | 约 -83% |
| 1024 | 2090 us | 440+ us | 约 -79% |
| 约 21k | 约 4000 us | 约 2300 us | 约 -43% |
| 约 25k | - | 约 2800 us | - |
| 516k | 约 53k us | 约 51k us | 约 -2k us |
| 512k | 约 52k us | 约 51k us | 约 -1k us |

这组数据有两个含义：

1. 小 M 几乎完整收回了细粒度预处理的固定开销；原始问题已经定位并解决。
2. 大 M 只改善 1~2 ms，因为此时真正的 GMM 计算占主导；这也证明修改没有修改
   GMM 数值路径，而是消除了一项几乎与 M 无关的前置开销。

### 2.3 定位链路

1. 先用 M 扫描看增长曲线。`M<=128` 到 `M=512` 几乎是平台，说明核心矛盾是
   与 M 无关的固定阶段，而不是 GMM FLOP 或 Situ 行数。
2. 注释 V/Situ 段做 A/B；1024 仅减少约 26 us，排除 Stage-2 是 1.8 ms 差距主因。
3. 沿 mixed-kernel 入口向前追踪，发现 Blaze 的 B 类型是 INT8，而业务输入是
   C0=64 INT4，所以每次 forward 都有整权重 Stage-0。
4. 按物理布局数任务：`14*96*224=301056`；再检查单任务只有 512 B 输入，
   与「数十万个小 DMA/Cast/queue」的调度瓶颈吻合。
5. 将 32 个 K-block 合并后再上板 A/B：小 shape 从约 1977 us 降至约 330 us。
   这个反证同时验证了根因和数值布局修改的正确性。
6. 最后把 330 us 平台分成「不可避免的当次 GMM/Situ」与「仍可移出热路径的
   不变权重转换」，由此得到预展开快路径，而不是继续只改小循环。
7. 最后用同一进程/NPU Event 显式对比两种 carrier：426.587 us 对
   242.979 us。延迟差 183.608 us 与「删除 Stage-0 + barrier + Reset」相符，
   也证明先前的 426 us 不是 INT8 快路径的上限。

## 3. 原始 Stage-0 为什么会有约 2 ms 下限

业务权重物理布局为：

```text
INT4 legacy C0=64 KN-NZ:
(E, N/64, K/16, 16, 64 int4)
= (14, 96, 224, 16, 64 int4)
```

Blaze S8S4 FixPipe 内核的 B 类型是 INT8，所以原算子每次调用都要转成：

```text
INT8 standard C0=32 KN-NZ:
(E, N/32, K/16, 16, 32 int8)
```

原 `ConvertNzTile` 每次只处理一个 `16x64` INT4 tile：

- 读 512 B packed INT4；
- `INT4 -> FP16 -> INT8` 两次 Cast；
- 把 16 行中每行的前 32 个 INT8 写到一个 C0=32 block；
- 把后 32 个 INT8 写到另一个 C0=32 block；
- 频繁执行 queue alloc/enqueue/dequeue/free 和小 DMA。

业务 shape 的任务数为：

```text
14 * 96 * 224 = 301056 work items
```

64 个 AIV 平均每核仍需处理 4704 个小任务。这时并非 HBM 纯带宽慢，而是数十万次
小任务的 DMA/Cast/queue 发射开销占主导。

同时它确实包含不可忽略的真实数据量：

```text
INT4 read  = 14*3584*6144/2 = 147 MiB
INT8 write = 14*3584*6144   = 294 MiB
total      = 441 MiB / inference
```

## 4. 第一轮代码如何实现

### 4.1 批量处理连续 K-block

权重物理布局中 K16 block 是连续的，因此把原来的一个 K-block 一次扩大到 32 个：

```text
input  : 32 * 16 * 64 int4 = 16 KiB
output : 32 * 16 * 64 int8 = 32 KiB
cast UB: 32 * 16 * 64 fp16 = 64 KiB
```

对于 K=3584，`K/16=224` 个 block，每个 N64 block 从 224 次循环降到 7 批：

```text
14 * 96 * ceil(224/32) = 9408 work items
```

### 4.2 用两次 2D DMA 完成整批 C0=64 -> 2*C0=32

一个展开后的 source row 是 64 个 INT8。前半块的 source 规律是：

```text
copy 32 B, skip 32 B, copy 32 B, skip 32 B, ...
```

而 destination 的 C0=32 block 之间正好连续。因此可以用：

```text
blockCount = batchKBlocks * 16
blockLen   = 32 B
srcStride  = 1 data block
dstStride  = 0
```

一次 MTE3 2D DMA 写完整批前半块，再从 local offset=32 做一次后半块。
数值顺序与原实现逐元素一致，只合并了发射粒度。

### 4.3 空专家裁剪

预处理阶段现在读取 `group_list`：

- length 类型：`group_list[e] > 0` 才展开；
- offset 类型：`end[e] > end[e-1]` 才展开。

Blaze GMM 不会读空专家权重，因此跳过它们是安全的。这对 token 很少、专家稀疏
激活的 decode 更有价值。

## 5. 第一轮参考了哪些方案

1. `ops-transformer/gmm/grouped_matmul`：核对 grouped routing、空 expert 跳过以及 arch35
   weight-quant controller 的处理方式。
2. `ops-tensor/include/blaze/gemm/kernel/kernel_qgmm_mix_fixpipe_quant.h`：确认目标 Blaze 组件的
   A/B 实际类型均为 INT8，它不直接消费业务 C0=64 INT4 carrier。
3. 原 `Int4WeightToInt8Preprocess`：保留它的 signed INT4 Cast 语义、NZ offset 和 C0 拆分规则，
   只改变批量和 DMA 组织，避免引入数值风险。
4. `vllm-ascend/csrc/moe/dequant_situ_quant`：用于确认 Situ/Vector 移植的数值路径。通过
   注释 V 段的 A/B 实测，证明它不是 2 ms 问题的根因。
5. `ops-transformer/gmm/grouped_matmul_swiglu_quant_v2` arch35 混合核：参考其 AIV 生产、AIC
   消费的在线 L1 思路。但它在 950 上的 W4 语义是 MX/FP4，不是当前
   `INT8 x INT4 + UINT64 FixPipe scale`，所以不能直接套用。

## 6. 第一轮解决了原代码哪些局限

| 原局限 | 修复 |
| --- | --- |
| 每个 512 B packed tile 单独发射 DMA/Cast/queue | 32 个 K-block 合并为一批 |
| 每个 tile 发射两次输出 DMA | 每批仅两次 2D DMA |
| 无论 expert 是否有 token 都展开整份权重 | 按 group list 跳过空 expert |
| 小 M 时预处理开销完全掩盖 GMM | 固定下限从约 1977 us 降至约 330 us |
| 无空 expert 精度回归 | 增加 `[0,8,0,8]` length group-list 用例 |

## 7. 为什么第一轮还不能等于 A3 279 us

### 7.1 现在的 330 us 是不同性质的下限

批处理已经把异常的调度开销减少 32 倍，但仍然必须每次：

- 读 147 MiB INT4；
- 做两级 vector Cast；
- 写 294 MiB INT8 expanded weight；
- 全核同步；
- GMM 再从 GM 读这 294 MiB INT8 weight。

因此 330 us 不是可以继续靠「减少几个循环」完全消除的开销。

### 7.2 A3 基线与当前 950 算法不一样

A3 基线的 GMM 为 arch22 W4A8/MSD 路径，它不是「每次先将整份权重展开到 GM，再用
INT8 cube 计算」。当前 950 实现则是：

```text
INT4 C0=64 GM -> INT8 C0=32 GM -> Blaze INT8xINT8 FixPipe -> BF16 GM -> SituQuant
```

两者只有数值目标相同，硬件、权重供给方式和 kernel pipeline 都不同。因此 279 us
只能作为业务目标，不能当作当前 950 实现的理论必达值。

## 8. 第二轮：继续优化 INT4 兼容路径

业务 K=3584 对应 224 个 K16 block。批量从 32 调整为 56：

```text
ceil(224/56) = 4 batches per N64 block
14 * 96 * 4 = 5376 work items
```

Stage-0 UB 使用为：

```text
packed input = 28 KiB
int8 output  = 56 KiB
half cast    = 112 KiB
transpose    = 0.5 KiB
total        = 196.5 KiB
```

950 UT 平台 UB 为 240 KiB，仍保留约 43.5 KiB 余量。56 对当前 K 比 64 更合适：两者都是
4 批，但 56 占用更少 UB，对 compiler/pipe 保留更安全的空间。

这一修改会继续小幅改善 packed-INT4 路径，但它不会删除 441 MiB 数据流量，不应预期
单靠此处达到 279 us。

## 9. 第二轮：预展开 INT8 NZ 快路径

### 9.1 接口

`weight` 现在支持两种 dtype：

| dtype | 物理布局 | 执行方式 |
| --- | --- | --- |
| INT4 | `(E,ceil(N/64),ceil(K/16),16,64 int4)` | 每次执行批处理 Stage-0，保持旧接口 |
| INT8 | `(E,ceil(N/32),ceil(K/16),16,32 int8)` | 认为已预展开，直接作为 Blaze B 输入 |

Torch 扩展提供 `prepack_int8_nz_weight(weight, weight_dims=None)`，支持两种模型加载输入：

- 值域 `[-8,7]` 的逻辑 `(E,K,N)` INT8 权重；
- 现有 `(E,ceil(N/64),ceil(K/16),16,8)` INT32 carrier。当 K/N 不对齐时，
  额外传入真实 `weight_dims=(E,K,N)`。

后一种会按小端字节顺序将每个 byte 的 low/high signed nibble 还原，再把
C0=64 拆成两个 C0=32 block，因而业务不需要另外保留逻辑权重。建议在 CPU/离线
加载阶段完成转换，然后把返回的 INT8 NZ 张量移到 NPU 并在整个推理期间常驻。
这一次性转换不能放在 forward 或性能计时区间内。

### 9.2 host tiling

tiling 根据 weight dtype 填写 `pre.weightPreExpanded`：

- INT4：按原公式分配 expanded-weight workspace；
- INT8：`expandedSize=0`，tile workspace 直接从 user workspace 起始，整体 workspace 减少
  约 294 MiB。

### 9.3 device kernel

```cpp
expandedWeight = weightPreExpanded ? weight : workspace + expandedWeightOffset;
if (!weightPreExpanded) {
    Int4WeightToInt8Preprocess(...);
    SyncAll<false>();
    pipe.Reset();
}
BlazeGmm(expandedWeight, ...);
```

INT8 快路径删除：

- 整个 Stage-0；
- Stage-0 之后的 `SyncAll<false>()`；
- 因 Stage-0 重用 TPipe 而需要的 `pipe.Reset()`；
- 147 MiB INT4 读、294 MiB INT8 写；
- 约 294 MiB 临时 expanded-weight workspace。

GMM 和 Situ 数值顺序完全不变，只是把不随 inference 输入变化的 weight-only 转换从热路径
移到模型初始化。

### 9.4 性能实测与代价

上板用 NPU Event 测得 M=1024：

| 路径 | carrier | 常驻大小 | latency |
| --- | --- | ---: | ---: |
| packed INT4 | `int32 (14,96,224,16,8)` | 147 MiB | 426.587 us |
| pre-expanded INT8 | `int8 (14,192,224,16,32)` | 294 MiB | 242.979 us |
| A3 融合前基线 | W4A8/MSD | - | 279 us |

预展开路径比 packed 兼容路径快 183.608 us，降幅 43.04%；比 A3 基线快
36.021 us，即 12.91%。这是同一进程、同一数据、同一计时方法下的 A/B，权重转换
和 H2D 都在计时区间外。

代价：

- 业务权重的 INT4 常驻量约 147 MiB；
- 预展开 INT8 常驻量约 294 MiB；
- 如果只保留 INT8，相比原 INT4 多约 147 MiB；
- 如果 INT4 和 INT8 都保留，则额外为完整 294 MiB。

但这不等于运行峰值一定增加：旧路径是 147 MiB 常驻 INT4 加 294 MiB 当次
expanded workspace；快路径如果转换后释放 INT4，则只保留 294 MiB INT8 且不再申请该
expanded workspace。实际峰值取决于上层是否同时保留两份权重。

## 10. 当前代码与基线是否一样

不一样。

| 部分 | 当前 950 融合算子 | A3 融合前基线 |
| --- | --- | --- |
| GMM 平台 | ascend950 / arch35 | A3 / arch22 路径 |
| W4 处理 | packed INT4 全量展开，或模型加载时预展开 | W4A8/MSD 流水 |
| cube 输入 | INT8 x INT8 | MSD/INT4 相关路径 |
| GMM 组件 | ops-tensor Blaze FixPipe GMM | ops-transformer grouped_matmul 对应平台 kernel |
| Situ | 移植 vllm-ascend K3 BF16 dynamic 分支 | vllm-ascend dequant_situ_quant |
| launch | 单 mixed-core kernel，三阶段 | GMM + DSQ 两算子 |
| BF16 中间量 | 仍写回 workspace GM 再读 | 两算子之间写/GM 读 |

当前代码参考并组装了现有算子组件，但不是把 A3 基线 kernel 原样移植到 950。

## 11. 当前仍存在的局限

1. **预展开快路径需要上层集成**：必须在模型初始化时生成并缓存 INT8 NZ，如果
   调用方仍传 INT4 carrier，会继续走兼容路径。
2. **显存换延迟**：INT8 常驻权重是 INT4 的两倍。
3. **GMM 仍读 294 MiB INT8 B**：快路径删掉了 Stage-0 的 147 MiB 读和 294 MiB 写，
   但 Blaze 矩阵乘本身仍从 GM 读展开后权重。实测 242.979 us 已优于 279 us
   目标，因此这项只是内存效率上的剩余局限，不再是当前性能阻塞项。
4. **仍有 BF16 GM 中转**：GMM 写 `gmmOut`，然后 `SyncAll()`，Situ 再读整行。还没有做
   tile-level GMM epilogue + Situ 流水融合。
5. **host tiling 仍是自有简化策略**：业务 shape 的主要参数与生产 S8S4 一致，但没有
   完整复用生产 tiling registry/搜索。当 `M=1024,E=14` 时，当前按平均 expert M
   选到 `baseM=64`；生产路径的总 M 公式可能选 256。现有精度数据只证明 64/256
   都属于已验证 grid，没有证明哪个在预展开后更快，不应在无板上 A/B 时猜测更改。
   同理，baseM=64 时 L0C 容量可容纳双缓冲，但当前 `dbL0C=1` 是精度保守值；
   快路径已达到 242.979 us，不再为了 279 us 目标冒险改这些参数；只有新 shape
   或更高目标带来新的 profile 证据时才重新 A/B。
6. **Stage-2 整行常驻 UB**：N 过大时不支持分块列归约。
7. **当前环境无 950/CANN toolchain**：只能做静态布局和接口检查，最终精度与性能必须
   上板确认。
8. **不能自动使用 workspace 作跨调用缓存**：ACLNN workspace 的生命周期和内容不保证在多次
   调用间稳定，因此不能仅凭 weight pointer/workspace pointer 在 kernel 内做不安全的隐式缓存。

## 12. 上板验证顺序

1. 重编并安装算子。
2. 先跑 INT4 兼容路径，确认 batch=56 的精度，对比 batch=32 的
   `M={1,128,512,1024,21504,25600}` latency。
3. 用同一份逻辑 w8 生成 pre-expanded INT8 carrier，先跑精度回归。
   性能计时必须只包含 fused-op forward，`prepack_int8_nz_weight` 只在计时外调用一次；
   否则测到的仍是「每次展开权重」，失去快路径意义。
4. 对比三组 timeline：

```text
A. packed INT4, batch=32（已有实测）
B. packed INT4, batch=56
C. pre-expanded INT8 fast path
```

5. 重点检查 C 中 Stage-0 和第一个 `SyncAll<false>()` 已消失，workspace 减少约 294 MiB。
6. 如果 C 的 M=1024 仍明显高于 279 us，再分别 profile：

```text
T_blaze_gmm
T_gmmOut_write + SyncAll + T_gmmOut_read
T_situ_quant
```

下一阶段应根据这三项的真实占比决定是调 GMM tiling，还是把 Situ 下沉到 GMM epilogue。
如果 `T_blaze_gmm` 占主导，先扫 `baseM={64,256}` 和合法的 `dbL0C={1,2}`；如果
GM 中转与 barrier 占主导，才值得做更大的 epilogue 融合改造。
实际 C 为 242.979 us，低于 279 us，所以这个附加 profile/改核分支没有触发。

性能数据必须在同一频率/同一 stream 下预热，每轮正确同步，且只统计 fused-op
forward。模型加载期的 prepack、tensor 搬运、`GetWorkspaceSize` 和首次 JIT/注册不应进入
279 us 对比区间。

## 13. 涉及代码

- `op_kernel/arch35/gmsq_int4_weight_to_int8_preprocess.h`：批处理、2D DMA、空 expert 裁剪、batch=56。
- `op_kernel/arch35/gmsq_gmm_blaze.h`：INT4 兼容分支和 INT8 快路径分支。
- `op_kernel/arch35/grouped_matmul_situ_quant_tiling_data.h`：`weightPreExpanded` 标志。
- `op_host/op_tiling/grouped_matmul_situ_quant_tiling.cpp`：按 weight dtype 选择路径和 workspace。
- `op_host/grouped_matmul_situ_quant_def.cpp`、`op_graph/grouped_matmul_situ_quant_proto.h`：接受
  INT4/INT8 NZ weight。
- `op_api/aclnn_grouped_matmul_situ_quant.cpp`：API dtype 校验支持两条路径。
- `torch_extension/grouped_matmul_situ_quant.py`：`prepack_int8_nz_weight`。
- `torch_extension/csrc/grouped_matmul_situ_quant.cpp`：构造 INT4 C0=64 或 INT8 C0=32 NZ aclTensor。
- `tests/st/test_grouped_matmul_situ_quant_precision.py`：空 expert 和 pre-expanded INT8 精度回归。

## 14. INT8 快路径首次编译报错与修复

### 14.1 现象

增加 INT8 weight 后，编译在生成 AscendC binary input JSON 时报错：

```text
scripts/util/ascendc_bin_param_build.py, line 66, in gen_input_json
idtypes = self.input_dtype[idx].split(',')
IndexError: list index out of range
```

这不是 kernel 或 tiling 编译错误，而是 `op_host/*_def.cpp` 生成的 ops-info
中 dtype/format 组合长度不一致。

### 14.2 根因

`ascendc_bin_param_build.py::gen_input_json` 把每个 `.DataType({...})`/
`.Format({...})` 列表的第 `i` 项当成第 `i` 套完整编译组合。所有 input/output 的
dtype、format 和 unknown-shape format 必须有相同的组合数，公共生成器不会把单项自动
广播成两项。

首版改动只把 weight 写成：

```cpp
.DataType({ge::DT_INT4, ge::DT_INT8})
```

但 x/deq_scale/per_token_scale/group_list/y/y_scale 仍然是单项列表，因此自动生成的
组合矩阵不规则，最终在 Python 生成器中下标越界。

### 14.3 修复

`grouped_matmul_situ_quant_def.cpp` 现在显式描述两套完整组合：

| 组合 | x | weight | deq_scale | per_token_scale | group_list | y | y_scale |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0：兼容路径 | INT8 | INT4 | UINT64 | FLOAT | INT64 | INT8 | FLOAT |
| 1：快路径 | INT8 | INT8 | UINT64 | FLOAT | INT64 | INT8 | FLOAT |

因此不变的输入也写两次，例如：

```cpp
this->Input("x")
    .DataType({ge::DT_INT8, ge::DT_INT8})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND})
    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
```

同样对齐了所有 output 和 format 列表。这与仓内 `gemm_v2`、
`weight_quant_batch_matmul_v2` 等多组合 OpDef 的写法一致。

没有修改公共 `ascendc_bin_param_build.py`：在生成器里隐式广播会影响全仓算子，
而且会掩盖真正的 OpDef 组合配置错误。

### 14.4 验证要点

重新编译后，binary param 生成阶段应生成两个 dtype 组合，且不再出现
`input_dtype`/`input_fmt` 下标越界。随后还需分别确认：

1. INT4 组合继续进入 Stage-0；
2. INT8 组合的 `weightPreExpanded=1`；
3. INT8 组合的 expanded-weight workspace 为 0；
4. 两套组合的输出 dtype/format 完全一致。

本地已直接用 `BinParamBuilder` 对修复后的列表做生成器级回归，成功生成两个
parameter JSON，输入 dtype 分别为：

```text
(int8, int4, uint64, float, int64)
(int8, int8, uint64, float, int64)
```

当前本地环境仍没有 CANN/950 toolchain，因此这里验证的是原报错所在的 binary-param
生成阶段；完整 kernel 编译和上板运行仍需在 Ascend 环境重跑。

## 15. 第二轮上板：M=1024 为 426 us 的归因

### 15.1 新数据与结论边界

修复 OpDef 编译问题后，实测 M=1024 从 440+ us 降到 426 us。这个约十几 us 的收益
与 packed INT4 Stage-0 的 K-block batch 从 32 增大到 56 的预期完全一致：它减少了
work-item/queue/DMA 提交次数，但仍然执行整个权重展开阶段。

因此，**426 us 只能直接证明 packed INT4 兼容路径的二次批处理优化生效**。在没有
同时记录 weight carrier dtype/shape 时，它不能证明 pre-expanded INT8 快路径只有 426 us，
也不能用来否定「删除 Stage-0 可接近 279 us」的方向。

### 15.2 为什么旧的独立测试容易测错路径

ST 脚本之前虽然有 `test_grouped_matmul_situ_quant_preexpanded_weight` pytest 用例，但独立
`main()` 始终调用 `run_case(case)` 的默认参数，即：

```text
torch.int32 (E, ceil(N/64), ceil(K/16), 16, 8)
    -> packed INT4 compatibility path
    -> Stage-0 + SyncAll<false> + pipe.Reset + Blaze GMM
```

快路径要求的实际输入是：

```text
torch.int8 (E, ceil(N/32), ceil(K/16), 16, 32)
    -> pre-expanded INT8 low-latency path
    -> Blaze GMM directly
```

仅编译出 INT8 dtype 组合不会自动把调用方的 INT32 carrier 换成 INT8 carrier。这是有意的：
算子内部没有可靠的跨调用 workspace 生命周期，若隐式缓存权重会带来 pointer 复用、
weight in-place 修改、多 stream 同步和显存泄漏风险。

### 15.3 新增的路径显式 A/B 工具

`tests/st/test_grouped_matmul_situ_quant_precision.py` 现在增加：

- `--weight-path packed-int4|preexpanded-int8|both`；
- `--benchmark`、`--warmup`、`--repeats`；
- 每条路径显式打印 weight `dtype` / `shape` / resident MiB；
- 用 NPU Event 测量稳态 forward，权重打包和 H2D 复制不在计时区间内。

上板必须用同一进程、同一数据直接对比：

```bash
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --benchmark --only business_decode_1024 --weight-path both --warmup 10 --repeats 50
```

预期输出中必须看到两个不同 carrier：

```text
packed-int4:       dtype=torch.int32, shape=(14, 96, 224, 16, 8),  resident=147.0 MiB
preexpanded-int8:  dtype=torch.int8,  shape=(14, 192, 224, 16, 32), resident=294.0 MiB
```

对于 K=3584/N=6144/E=14，如果第二行仍不存在，就还没有测到本轮的低延迟路径。

### 15.4 参考过的 arch35 在线 S8S4 方案，为何没有直接复制

本轮进一步检查了 `ops-transformer/gmm/grouped_matmul` 的 arch35 生产实现：

- `weight_quant_basic_block/basic_block_vf_nz.h::AntiQuantS8S4NzKnGroupVf`；
- `weight_quant_vcv_basic_block.h::WeightQuantVcvMatmulBasicBlock`；
- `grouped_matmul_apt.cpp` 中 `S8S4_NZKN_G + VEC_ANTIQUANT_CONFIG_{4,5}` 实例。

该方案的长处是不把全量 INT8 权重写回 GM：AIV 将 W4 分块解包/缩放后写入
L1，AIC 消费当前块，解包与 Cube 以 CV 流水重叠。这是未来在保留 W4 常驻量的同时
去掉全量 Stage-0 GM 中转的正确方向。

但它与当前算子不是可互换组件：

1. 在线 S8S4 需要 half anti-quant scale，先对 W4 做 group scale 再 cast 为 S8；当前
   weight 是原始对称 int4 值，scale 是 UINT64 FixPipe 编码的 per-channel 输出 scale。
2. VCV 路径的 `AntiQuantYWithKc` 在 vector 上做 float per-channel/per-token 乘法；当前精度
   契约是 `int32 accum -> FixPipe M1 FP16 -> * perTokenScale -> BF16`，舍入点不同。
3. 现有 VCV `CopyYUbToGm` 按 half 输出，而 Situ 阶段要求 BF16 中间语义。
4. 当前 deq scale 每元素 8 byte，低 32 bit 是 fp32、bit46 是 FixPipe mode；不能把该指针
   直接当连续 float 数组传给 VCV。

因此，直接移植现有 S8S4 controller 会改变 API 和数值顺序，需要独立的精度/性能分支，
不适合在还未获得 INT8 fast-path 真实延迟前盲目替换。

### 15.5 已排除的 Situ 参考路径

调查中曾注意到仓内 `quant/dequant_situ_quant` 有一版使用 AscendC `Sigmoid`
高阶 API 的 K3 代码。但该算子当前并不支持 arch35：其目录没有像本融合算子一样通过
`add_kernel_sources(... COMPUTE_UNITS ascend950)` 注册 arch35 kernel，也没有 950 的完整构建与
上板证据。`sigmoid.h` 内部出现 `__NPU_ARCH__ == 3510` 分支，只能证明基础 API 声明
覆盖该 arch，不等于使用它的整个算子已支持 arch35。

因此已撤回该尝试，没有将其 Sigmoid 路径合入当前代码。本融合算子的 Situ 仍只基于
`vllm-ascend/csrc/moe/dequant_situ_quant` 的 K3 BF16 dynamic 语义，并保留已经在
ascend950 融合核上验证过的修正（dav_3510 Tanh 非 in-place、删除重复 reduce）。

### 15.6 A/B 前预设的决策门槛（已完成）

为避免在没有分路径数据时盲目改核，当时预先设定了以下门槛；最终实测进入第 2 个分支：

1. 先获取上述 A/B 的两个数字。
2. 若 `preexpanded-int8` 已经接近 279 us，将业务调用方改为模型加载期一次
   `prepack_int8_nz_weight` 并缓存，性能问题即完成；不再改变 kernel 数值路径。
3. 若 INT8 路径仍高于约 330 us，再用 profiler 分开 GMM 与 Situ，并在同一 fast path 上 A/B
   `baseM={64,256}` / `dbL0C={1,2}`。
4. 若 GMM 权重 GM 读占主导，再开发「S8S4 在线解包 + 保持 FixPipe 舍入契约」的
   专用 kernel；若 BF16 GM 中转占主导，则做 GMM epilogue + Situ 的 tile 级流水。

这个顺序可以避免在未证明必要时引入大量平台特化代码和精度回归风险。

### 15.7 最终 A/B 结果与收口决策

使用 15.3 的显式路径测试得到：

```text
packed-int4       426.587 us  torch.int32 (14, 96, 224, 16, 8)    147 MiB
preexpanded-int8  242.979 us  torch.int8  (14, 192, 224, 16, 32)  294 MiB
```

这两行同时证明：

1. dtype/shape 与两个 OpDef/kernel 分支完全匹配，不是测试标签错置。
2. packed 路径中仍有 183.608 us 可以从 forward 移出的 weight-only 工作；这包括
   Stage-0 的 INT4 读/INT8 写、vector cast、全核 barrier 和 TPipe Reset 的综合成本。
   不能把 183.608 us 简单当作某一次 DMA 的单项时间。
3. pre-expanded 路径将 M=1024 从 426.587 us 降到 242.979 us，不仅接近
   279 us，而且快 36.021 us（12.91%）；原定性能目标已完成。
4. 不需要为此目标继续改 Situ、GMM tiling 或移植在线 S8S4 controller。这些改动
   都会扩大精度/编译/平台风险，而已没有目标收益缺口。

生产接入必须遵守以下生命周期：

```python
# model load / initialization, exactly once
weight_nz_int8 = prepack_int8_nz_weight(
    packed_int4_carrier, weight_dims=(14, 3584, 6144)
)
weight_nz_int8 = weight_nz_int8.npu()

# packed_int4_carrier can be released if no other consumer needs it
# every forward reuses the same persistent INT8 NZ tensor
y, y_scale = grouped_matmul_situ_quant(
    x, weight_nz_int8, deq_scale, per_token_scale, group_list,
    weight_dims=(14, 3584, 6144),
)
```

禁止在 forward 中调用 `prepack_int8_nz_weight`；否则只是把 Stage-0 从 fused kernel
搬到了多个 Torch op，既不会得到 242.979 us，还会增加 launch 和临时张量开销。
如果上层必须同时保留 packed INT4 供其他算子使用，则接受额外 294 MiB 常驻；
否则应在转换后释放 147 MiB packed carrier，快路径也不再需要约 294 MiB 的
expanded-weight workspace。

## 16. INT8 入参确认与末 expert 单 tile 精度修复

> **2026-10-14 更正：本节 16.3--16.5 的 tail-split 根因假设已被上板结果否定。**
> 关闭末 expert 单 tile 二次切分后，packed INT4 和 pre-expanded INT8 仍在
> `empty_experts` / `m_tail_baseM` / `linear_beta_off` 失败，因此该 workaround
> 已从代码撤销。保留下文仅用于记录排查过程，不再是当前结论。
> 新证据指向 Stage-2 Situ 移植时删掉的第二次 `WholeReduceMax`，详见
> `Anotes/sg/1014/analysis_and_plan.md`。

### 16.1 当前算子可以接受 INT8 weight，但必须区分逻辑权重与算子 carrier

结论是“可以”，而且这正是 15.7 中已实测 242.979 us 的路径。但 aclnn
算子入口不直接把普通 ND `(E,K,N)` INT8 当成 weight 消费：

| 层次 | 可接受形式 | 说明 |
| --- | --- | --- |
| Python `prepack_int8_nz_weight` | `(E,K,N)` INT8，值域 `[-8,7]` | 在模型加载期转换为标准 C0=32 KN-NZ |
| Python `prepack_int8_nz_weight` | legacy INT4 `int32` carrier + `weight_dims` | 解包后生成同一 INT8 NZ carrier |
| aclnn/核函数 weight | `int8 (E,ceil(N/32),ceil(K/16),16,32)` | 已预展开的 FRACTAL_NZ，直接进 Blaze GMM |
| aclnn/核函数 weight | `int32 (E,ceil(N/64),ceil(K/16),16,8)` | packed INT4 兼容路径，forward 执行 Stage-0 |

INT8 功能链路已经完整打通：OpDef 有 INT8 weight 的独立 dtype/format 组合，
host tiling 用 `weightPreExpanded=1` 标记该路径，kernel 跳过 Stage-0 和对应的
barrier/`TPipe::Reset`，Torch API 则提供离线 prepack helper。因此本轮不需要再扩展
算子 schema，需要补的是 INT8 边界精度回归。

### 16.2 本轮新增的 INT8 case

原 pytest 只对 `business_decode_1024` 显式跑预展开 INT8；其他用例默认只跑
packed INT4。现将 INT8 回归参数化为：

| case | E/M/K/N | group length | 覆盖的边界 |
| --- | --- | --- | --- |
| `empty_experts` | 4/16/256/64 | `[0,8,0,8]` | 空 expert 跳过和权重 expert offset |
| `m_tail_baseM` | 2/300/512/256 | `[256,44]` | 末 expert M 尾块 |
| `linear_beta_off` | 2/32/256/64 | `[16,16]` | `linear_beta=0` 分支 + 末 expert 小 M |
| `business_decode_1024` | 14/1024/3584/6144 | 业务 group | INT8 快路精度和性能回归 |

packed INT4 的标准参数化测试仍覆盖所有 `STANDARD_CASES`，所以上述三个
失败 case 现在会在两条 weight 路径上都验证。失败输出也增加了
`case:weight-path` 和小规模时的完整 bad-row index 列表，用来判断修复后是否
仍集中于末 expert/尾行。

### 16.3 三个精度失败的公共特征

用户上板数据是 `empty_experts=6.2%`、`m_tail_baseM=1%`、
`linear_beta_off=6.2%`。三个 case 表面上分别指向空 expert、M tail 和 Situ
`linear_beta` 属性，但对 shape 与上游调度器路径逐步对齐后，共同点是：

1. 失败都能在最后一个有效 expert 上形成单独的 GMM problem。
2. 该 problem 按 `curBaseM/baseN` 计算只有一个原始 tile：
   `8x64`、`44x256`、`16x64`。
3. Blaze `GemmUniversal::Run` 对前 `groupNum-1` 个 group 只执行正常调度，
   唯独对最后 group 在 `IsLastGroupAndNeedSplit()` 成立时调用
   `BlockSchedulerGmmSwatWithTailSplit::UpdateTailTile()`。
4. 当只有一个原 tile 时，该调度器仍会根据空闲 Cube 核数把 M/N tail
   继续拆成多个很小的子块。这是三者唯一共享、且可同时解释尾行比例的
   kernel 路径。

需要特别修正 10 月 9 日旧记录中的一个排除结论。当时将
`linear_beta_off` 与通过的 `single_expert` 对比，因两者都会把
`16x64` 切成相同的 M/N 子块，认为 tail split 不是原因。这个对比
只验证了子块几何，没有验证调度器状态：

- `single_expert` 的唯一 group 从物理 Cube 核 0 开始；
- 本轮三个失败例在最后 group 之前都已经调度过一个有效 expert，
  因此最后一个 tile 从下一物理核（这些 shape 上是核 1）开始；
- 通用调度器在 tail split 后的 `GetNextBlockCoord`/`GetBlockShape` 同时使用
  `startBlockIdx_`、`tailBlockBase_` 和绝对 `blockIdx_`，所以“切分形状相同”不等于
  “轮转起始核后的块到核映射相同”。

`empty_experts` 的空 group 本身不推进 scheduler，但 group 1 是有效的，
所以最后有效的 group 3 同样从轮转后的核开始。`m_tail_baseM` 和
`linear_beta_off` 则都是第一个 expert 先消耗一个原 tile。因此新数据并不与
旧数据矛盾；它补齐了旧排除法中缺失的“起始核状态”变量。

因此此次没有修改 Situ 的 `linear_beta=0` 数学实现，也没有对空 expert
做特例填零。两种方式只能遮住某个用例，无法解释三个 case 为何同时
失败。当前根因结论来自 shape 、调度器状态转移和代码分支的静态交叉验证；
本地无 ascend950 环境，最终闭环仍以上板 bad-row 输出为准。

### 16.4 修复方案及其性能边界

在融合算子内部新增 `GmsqBlockScheduler`，继承公共
`BlockSchedulerGmmSwatWithTailSplit`，只拦截无参数 `UpdateTailTile()`：

```text
mTiles = ceil(problemM / curBaseM)
nTiles = ceil(problemN / baseN)
if mTiles * nTiles <= 1:
    do not split the only original tile
else:
    use the upstream tail-split implementation unchanged
```

这个修复有三个刻意的限定：

- 只改融合算子，不改 `ops-tensor` 公共调度器，避免影响其他 GMM 用户。
- 只关闭“单原始 tile 的二次拆分”；多 tile 问题继续利用空闲 Cube 核。
- 修复位于 Stage-1 公共 GMM 路径，packed INT4 经 Stage-0 展开后和
  pre-expanded INT8 都使用它，不会出现两条路径精度策略分叉。

M=1024/K=3584/N=6144/E=14 的业务 case 每个有效 group 有多个 N tile，
`mTiles*nTiles > 1`，所以仍调用原生 tail split。预期 242.979 us 的 INT8
业务快路不受此修复影响。对三个小精度 case，牺牲的只是最后一个
小 expert 的核间拆分；这些 case 本身只有一个原 tile，保证完整写回比占满
空闲核更重要。

按当前 tiling 和 `PrepareScheduler` 的 16 对齐规则静态复算为：

| 问题 | `curBaseM` | 修复前原始 tile 数 | 修复后是否仍 tail split |
| --- | ---: | ---: | --- |
| `empty_experts` 末 expert `8x64` | 16 | 1 | 否 |
| `m_tail_baseM` 末 expert `44x256` | 48 | 1 | 否 |
| `linear_beta_off` 末 expert `16x64` | 16 | 1 | 否 |
| `business_decode_1024` 最小 group `73x6144` | 48 | 48 | 是，保持原调度 |

### 16.5 相对于原代码解决的局限

原代码直接把通用 `BlockSchedulerGmmSwatWithTailSplit` 作为模板参数，无法表达
“此 arch35 FixPipe 融合路径不应把唯一 tile 再拆”的约束。其通用策略默认
并行度收益高于尾块完整性风险，且 kernel 只对最后 group 打开该策略，
所以空 expert 使有效 expert 移到最后时会改变是否走该分支。局部派生调度器
补上了这个约束，同时没有回退已经证明对性能有价值的多 tile 调度。

当前实现仍有以下局限：

1. 这是融合算子局部 workaround，没有修正通用调度器在 arch35 FixPipe
   单 tile 上的根本拼接问题；其他使用相同组合的算子需要独立评估。
2. 静态分析只能把三个失败收敛到同一分支；仍需要 ascend950 回归证明
   失败比例归零，并确认 bad-row 不是另一个数值问题。
3. 一个原 tile 现只用一个 Cube 核；如果未来业务存在“单 tile 却位于热路径”，
   需要在公共调度器中修正 split offset/shape 后再重新打开并行。
4. INT8 快路仍以 2x INT4 的常驻权重显存换取低时延，并且要求上层严格
   在模型加载期 prepack 和缓存。

### 16.6 上板验证顺序与判定标准

首先重新编译，再分 weight 路径逐个跑三个失败 case：

```bash
bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950

python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only empty_experts --weight-path both
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only m_tail_baseM --weight-path both
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --only linear_beta_off --weight-path both
```

或用 pytest 一次跑完 packed 标准集和新增的 INT8 参数化回归：

```bash
pytest -sv matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py
```

正确性通过条件不是“错误比例变小”，而是两条 weight 路径的 `y`
都满足 `rtol=0, atol=1`，`y_scale` 都满足 `rtol=5e-3, atol=1e-5`。最后再做
M=1024 性能回归：

```bash
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --benchmark --only business_decode_1024 --weight-path both --warmup 10 --repeats 50
```

预期 pre-expanded INT8 仍保持在已测 242.979 us 附近，不会回退到 packed
INT4 的 426.587 us。如果三个 case 仍失败，优先使用本轮新增的
`case:weight-path`、expert 区间和 bad-row index 输出判断：两路径同一行错误继续查
Stage-1 块覆盖；只有 packed 路径错误则回查 Stage-0 解包；只有 scale 错误才转向
Stage-2 absmax/动态量化。
