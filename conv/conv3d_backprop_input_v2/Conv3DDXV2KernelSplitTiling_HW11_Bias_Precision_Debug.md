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

如果下一步实验得到 `52`：

1. 恢复第二路 workspace-to-UB 搬运。
2. Interleave 第二输入继续使用零。
3. 如果结果重新变为 `1`，重点检查 `DataCopyExtParams`、第二路 `dstOffset` 以及两块 UB 源区是否重叠。
4. 如果结果仍为 `52`，恢复真实双源 Interleave，重点检查 UB 源/目的区别名、最后一个 vector 的 mask，以及按紧凑 `2 * dataLen` 写回的假设。

如果下一步实验仍得到 `1`：

1. 不再修改 Interleave。
2. 对比 `curMIdx = 1` 时 `rearrangeWIndex = 0/1` 使用的 workspace 地址。
3. 验证即使 AIV 不读取第二路，第二次 Fixpipe 写入是否仍会改变第一路数据。
4. 检查分片身份和迭代状态，不再只调整数值 stride。

## 9. 验证纪律

每个诊断版本只改变一个流水边界，并使用单一目的的本地提交。运行前清理生成的 kernel、build 和缓存，确保“结果不变”可以作为有效证据。每次至少记录目标偶数位置、相邻奇数位置，以及第一个 M 基本块是否发生变化。
