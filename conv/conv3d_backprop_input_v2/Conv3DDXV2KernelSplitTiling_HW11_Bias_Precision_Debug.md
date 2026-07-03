# Conv3D DX 1x1 KernelSplit Bias 精度调试记录

## 1. 文档目的

本文记录 Arch35 Conv3D 反向输入 `1x1 KernelSplit + bias` 分支的精度问题、已完成实验、当前结论和后续二分调试步骤。

当前目标不再是更换 bias 的生成方式，而是定位有效卷积结果从 `52` 变成纯 bias 值 `1` 的第一个阶段。

## 2. 复现用例

用例名：

```text
fail0604/aclnnConvolution_NCDHW_fp32_B782_kernel_split_1x1_limit_fuzz_0022
```

输入信息：

| 项目 | 取值 |
| --- | --- |
| `gradOutput` | `[1, 51, 21, 3, 1512]`，全 `1` |
| `weight` | `[51, 33, 22, 1, 1]`，全 `1` |
| `bias` | `[33]`，全 `1` |
| 输出 | `[1, 33, 373, 5, 3024]`，NCDHW |
| stride | `[19, 2, 2]` |
| padding | `[15, 0, 0]` |
| dilation | `[1, 1, 1]` |
| output padding | `[1, 0, 1]` |

关键 tiling 参数：

```text
baseM = 1024
baseN = 48
baseK = 8
singleCoreM = 1512
singleCoreCin = 48
cinG = 33
coutG = 51
kSUseWorkSpace = 1
isBiasFullLoad = 1
strideW = 2
```

输出 M 方向分为两个基本块：

- 第一个基本块：`baseUseM = 1024`，对应偶数 W 位置 `0...2046`；
- 尾块：`baseUseM = 488`，对应偶数 W 位置 `2048...3022`。

## 3. 错误现象

无 bias 时精度 100% 通过，例如：

```text
output[0, 0, 1, 0, 2048] = 51
```

带 bias 时，该有效卷积位置期望为 `52`，NPU 实际输出为 `1`：

```text
output[0, 0, 1, 0, 2048] = 1
```

从 W=`2048` 到 W=`3022`，每间隔一个位置都出现纯 bias 输出。第一个 M 基本块基本正确，错误从尾 M 块开始，并且其他 N/C/D 组合也存在类似现象。

该现象不是随机脏数据。bias 已正确到达输出，但卷积贡献在 KernelSplit 两路数据暂存和重排流程中丢失或被替换。

## 4. 相关 Kernel 流程

`1x1 + bias` 通过两路 KernelSplit W 分片组装输出：

```text
真实计算路
  -> Compute(hasBias=true)
  -> GetTensorC
  -> Fixpipe 将 L0C 写入 workspace 第一路

bias-only 路
  -> ProcessKernelSplitIteration
  -> needComputeFlag = false
  -> ComputeForBias
  -> GetTensorC
  -> Fixpipe 将 L0C 写入 workspace 第二路

AIV 重排
  -> LoadWorkSpaceDataToUb(第一路)
  -> LoadWorkSpaceDataToUb(第二路)
  -> InterleaveUbOutForKernelSplit
  -> LoadUbToGmForKernelSplit
```

主要实现文件：

```text
op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h
op_kernel/arch35/convolution_3d_backprop/conv3d_bp_kernel_split_func.h
op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_sub_func_mix.h
```

## 5. 已完成实验

| 实验 | 分支提交 | 结果 | 结论 |
| --- | --- | --- | --- |
| 初始 `1x1 + bias` 支持 | `161e5921a` | 尾块有效位置为 `1`，期望 `52` | 建立错误基线 |
| 无 bias 执行 | 无单独提交 | 100% 通过，目标位置为 `51` | 不引入第二路 bias 时，真实卷积和输出坐标计算正确 |
| 丢弃 bias-only Fixpipe 输出，只搬第一路并与零重排 | `ca64f61f4` | 目标位置恢复为 `52`，空洞位置为零 | 第一路能够产生正确的 `conv + bias`；但该实验同时取消了第二路 workspace 写入，无法判断第二路写入是否破坏第一路 |
| 在 AIV/UB 生成 bias 路 | `b7b6096e9` | 目标位置没有变化 | 更换 bias 数值来源不足以解决问题 |
| 寄存器直接交叉 bias | `f87335a20` | 目标位置仍错，整体准确率约从 96% 降至 92% | 该实现引入了额外索引影响，不能作为最终方案 |
| 保留两路 workspace 搬运，Interleave 第二个寄存器输入固定为 `1` | `32f8ae4d3` 及后续组合验证 | 目标位置没有变化 | 偶数位置错误不只是 `src1Ptr` 读取了错误 bias |
| 使用固定 workspace `hwStride/srcNStride` | `158dbe800` | 目标位置没有变化 | 此用例的根因不是此前假设的紧凑/固定通道 stride 差异 |

## 6. 当前结论

已确认事实：

1. 无 bias 时真实卷积能够正确产生 `51`。
2. 移除第二路 bias-only workspace 写入后，第一路能够产生 `52`。
3. 将 Interleave 第二输入替换为常量不能恢复第一路。
4. 修改 workspace 通道 stride 不能恢复第一路。
5. 下一步必须保留第二路 Fixpipe 写入，否则只是重复已经完成的隔离实验。

尚未区分的问题：

1. 第二路 Fixpipe 写入可能覆盖或破坏 workspace 中的第一路。
2. workspace 中第一路可能正确，但搬运第二路到 UB 时破坏了第一路 UB 数据。
3. 两路 UB 数据可能都正确，错误只发生在 Interleave 或最终 UB-to-GM 写回阶段。

## 7. 下一步实验：保留第二路 Fixpipe 写入，只搬第一路

### 7.1 实验要求

AIC 侧保持不变：

- 保留跳过 `1x1` 分片时的 `ComputeForBias`；
- 保留 bias-only 路的 `GetTensorC`；
- 保留第二路 Fixpipe L0C-to-workspace 写入。

AIV 侧：

- 只将 workspace 第一路搬入 UB；
- 不将 workspace 第二路搬入 UB；
- Interleave 第二输入使用值为零的寄存器。

### 7.2 代码修改

在 `LoadWorkSpaceDataToUb` 中，将第二路搬运条件由：

```cpp
if (self->ctx.tiling_->wk != 1 || self->ctx.tiling_->hk != 1 || self->ctx.hasBias_) {
```

修改为：

```cpp
if (self->ctx.tiling_->wk != 1 || self->ctx.tiling_->hk != 1) {
```

在 `InterleaveUbOutForKernelSplit` 中，让所有 `1x1` 场景进入零寄存器分支：

```cpp
bool kernelFlag1 = self->ctx.tiling_->wk == 1 && self->ctx.tiling_->hk == 1;
```

保持以下逻辑不变：

```cpp
ReDstT scalarValue = 0;
MicroAPI::Duplicate(src1, scalarValue);
```

不要修改 `LoadL0c2OutForKernelSplitHW`、`ComputeForBias` 或 AIC 侧第二路写入。

### 7.3 结果解释

只观察以下有效偶数位置：

```text
[0, 0, 1, 0, 2048]
[0, 0, 1, 0, 2050]
[0, 0, 1, 0, 3022]
```

该诊断版本的奇数位置会变成零，整体通过率没有判断意义。

| 结果 | 解释 | 后续动作 |
| --- | --- | --- |
| 偶数位置恢复为 `52` | 第二路 Fixpipe 写入没有破坏第一路；错误来自第二路 workspace-to-UB 搬运或更后阶段 | 恢复第二路 MTE2 搬运，但 Interleave 继续忽略第二路 |
| 偶数位置仍为 `1` | 第一路在进入 Interleave 前已经错误；第二路 Fixpipe 写入或第一路 workspace 读取几何存在问题 | 检查尾 M 块两次 Fixpipe 的 workspace 目标范围，并记录分片身份和偏移 |

## 8. 后续二分计划

### 8.1 “只搬第一路”实验结果

实测结果：

- 奇数位置均为 `0`，符合只搬第一路并用零寄存器交叉的预期；
- `[0, 0, 1, 0, 2048]` 仍为 `1`，没有恢复为 `52`。

因此可以排除第二路 workspace-to-UB 搬运、真实双源 Interleave 和最终奇偶交叉是该位置变成 `1` 的必要条件。错误已经发生在第一路进入 Interleave 之前。

按本用例参数计算，尾 M 块的 `hwSize = 496`、固定 `hwStride = 1520`、`baseUseN = 48`，第二路 workspace 起点为 `1520 * 48 = 72960`，与第一路各通道的有效读写区间不直接重叠。下一步优先验证第一路 Fixpipe 与随后 bias-only MMAD 之间是否缺少 `FIX -> M` 同步，而不是继续修改 workspace 数值 stride。

### 8.2 下一步实验：串行第一路 Fixpipe 与 bias-only MMAD

保留第 7 节的 AIV 诊断改动，在 `ProcessKernelSplitIteration` 的 `1x1 + bias` 分支中、执行 bias-only `Compute` 前增加：

```cpp
if ASCEND_IS_AIC_SCALAR {
    SetFlag<HardEvent::FIX_M>(EVENT_ID2);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
}
```

只观察相同的有效偶数位置：

| 结果 | 解释 | 后续动作 |
| --- | --- | --- |
| 偶数位置恢复为 `52` | 第一路 Fixpipe 与后续 MMAD 存在流水资源复用/完成时序问题 | 将临时全串行收敛为按 L0C ping/pong buffer 管理的 `M_FIX/FIX_M` 事件 |
| 偶数位置仍为 `1` | 不是第一路 Fixpipe 与 bias-only MMAD 的时序问题 | 检查尾 M 块第一路 Compute 的 `needComputeFlag_`、L0C 出队身份及 Fixpipe 前的实际值 |

### 8.3 `FIX -> M` 实验结果及下一步

增加 `FIX_M` 同步后，目标偶数位置没有恢复，仍为 `1`。因此撤销该同步，排除第一路 Fixpipe 与紧随其后的 bias-only MMAD 之间缺少完成事件是当前问题的必要条件。

提交 `ca64f61f4` 恢复 `52` 时同时包含两个诊断变量：

1. 跳过 `rearrangeWIndex_ != 0 || rearrangeHIndex_ != 0` 的额外 Fixpipe 写入；
2. 仅在 `rearrangeHIndex_ == 0` 时执行 `VecPostProcess`。

当前版本已经通过“只搬第一路”隔离了 W 第二路，但仍会对后续 H 子 kernel 执行 `VecPostProcess`。下一步只增加第二项门禁，AIC 侧各子 kernel 的 Compute、L0C 出队和 Fixpipe 写入保持不变：

```cpp
if (self->ctx.needComputeFlag_ && (!isKernel1x1 || self->ctx.rearrangeHIndex_ == 0)) {
    self->template VecPostProcess<sync>(output, enAtomic);
}
```

| 结果 | 解释 | 后续动作 |
| --- | --- | --- |
| 偶数位置恢复为 `52` | 后续 H 子 kernel 的 AIV 重排/写回覆盖或别名到了当前尾块 | 检查 `rearrangeHIndex_ > 0` 时 `dstOffset`、`mUseSize` 和 `curSkipMSize` |
| 偶数位置仍为 `1` | 第一个 H/W 有效子 kernel 写入 workspace 时已经只剩 bias | 将检查点前移到第一路 L0C 与第一次 Fixpipe 输出 |

### 8.4 跳过后续 H 子 kernel VecPostProcess 的结果

该版本运行卡死，已撤销 `rearrangeHIndex_ == 0` 的 `VecPostProcess` 门禁。

`VecPostProcess` 不只是最终数值写回，还包含 workspace-to-UB、Vector 重排、UB-to-GM 以及 MTE2/V/MTE3 核内事件链。直接跳过整个调用会破坏流水事件序列，因此卡死不能用于判断后续 H 子 kernel 是否覆盖目标位置。

后续实验必须完整保留 `VecPostProcess` 及其事件配对，只在事件链内部增加数据观察点，或在保持 MTE3 搬运的前提下隔离目标写回，不能再从外层跳过整个后处理。

### 8.5 隔离第二个 W block 的 Fixpipe 输出

按“第二个 block 的 Fixpipe 输出覆盖第一个”的假设，本轮只跳过 `rearrangeWIndex_ != 0` 的 L0C-to-workspace Fixpipe：

- 第二个 W block 仍完成 bias-only Compute、L0C EnQue/DeQue 和 FreeTensor；
- AIV 仍只搬 workspace 第一路，并使用零寄存器作为 Interleave 第二输入；
- 完整保留 `VecPostProcess`、CrossCore 和核内 MTE2/V/MTE3 事件链；
- `rearrangeHIndex_` 不参与跳过条件，保证每个 H 子 kernel 的第一路仍会刷新 workspace。

同时仅对 `AIC block 0 && curMIdx_ == 1 && 1x1 + bias` 打印：

```text
[KS_FIX] m, h, w, baseM, hw, store, wsBegin, wsEnd
```

重点比较同一个 `h` 下 `w=0/1` 的 `[wsBegin, wsEnd)`：

| 结果 | 解释 |
| --- | --- |
| 偶数位置恢复为 `52` | 第二个 W block 的 Fixpipe 写入是破坏第一路结果的必要条件，继续根据打印范围检查硬件实际 stride/写长 |
| 偶数位置仍为 `1` | 第二个 W block 的 Fixpipe 写入不是必要条件，应直接观察第一路 Fixpipe 输出值 |

首次地址日志为：

```text
h=0 w=0 wsBegin=0     wsEnd=49136
h=0 w=1 wsBegin=50160 wsEnd=99296
h=1 w=0 wsBegin=0     wsEnd=49136
h=1 w=1 wsBegin=50160 wsEnd=99296
```

由 `50160 / 1520 = 33` 可知运行时 `baseUseN_ = 33`，不是 tiling 上限 `baseN = 48`。同一个 H 子 kernel 内两路逻辑区间相隔 `1024` 个元素，参数层面没有直接重叠。`h=0/1` 复用相同 workspace 属于分阶段复用，需结合 CrossCore 时序另行判断。

为直接观察第二路写入前的第一路结果，在跳过 `w=1` Fixpipe 前增加 `PIPE_FIX` barrier，并对 FP32 打印：

```text
[KS_FIX_VAL] din, n, m, h, lane0Offset, lane0Value
```

其中 `h=0, m=1, lane0Offset=0` 原计划作为关键观察值，但隔离第二路 Fixpipe 的版本运行卡死，只得到 `[KS_FIX]` 地址日志，未形成有效精度结果。后续增加的 `PipeBarrier<PIPE_FIX>() + GlobalTensor::GetValue()` 同样会进一步改变流水，不能用于该路径。

现已同时撤销：

1. 跳过 `rearrangeWIndex_ != 0` Fixpipe 的提前返回；
2. AIC 侧同步读取 workspace 的 barrier/GetValue。

复核提交 `5c29dc4be` 和 `2d8bda0fd` 后确认，两次卡死运行都仍包含“`w=1` 提前返回、跳过第二路 Fixpipe”的改动，因此不能把卡死归因于 printf。日志按 `din=0/32/64/96/128` 持续输出，只能说明 AIC 在一段时间内仍可推进；更可能的卡死原因是少执行一次 Fixpipe 后，`PIPE_FIX` 上的 CrossCore 信号与 AIV 消费节奏失配。

当前工作树已删除全部 `[KS_FIX]` 日志，同时恢复第二路 Fixpipe，不含提前返回、barrier 或同步读取。需要重新运行这个恢复版本，才能确认卡死是否随第二路 Fixpipe 的恢复而消失。

## 9. 验证纪律

每个诊断版本只改变一个流水边界，并使用单一目的的本地提交。运行前清理生成的 kernel、build 和缓存，确保“结果不变”可以作为有效证据。每次至少记录目标偶数位置、相邻奇数位置，以及第一个 M 基本块是否发生变化。
