# Conv3D Backprop Arch35 Kernel 清零操作总结

本文总结 master 分支中以下两个目录内卷积反向 kernel 相关清零操作：

- `conv/conv3d_backprop_input_v2/op_kernel/arch35`
- `conv/conv3d_backprop_filter_v2/op_kernel/arch35`

这里的“清零”包含显式写 0、通过 `InitOutput`/`InitConstValue`/`Duplicate` 初始化为 0，以及通过 dummy/pad 方式构造零输入来清 L0/L1/UB 中间区。

## Conv3DBackpropInputV2

### 1. 输出 GM 清零

入口在 `conv3d_backprop_input_v2_arch35.h`：

- 仅当 `tilingData.conv3DDxTiling.initOutputFlag == InitOutputFlag::L0_INIT` 时执行。
- 执行类为 `Conv3dDxInitOutput<DTYPE_Y>`，在真实计算前先把输出 `y` 清零。
- 清零完成后 AIV 通过 cross-core flag 通知 AIC，避免 cube 侧在输出初始化完成前继续执行。

具体实现位于 `conv3d_backprop_input_v2/conv3d_backprop_input_v2_init_output.h`：

- `outputSize_ = hi * wi * cin * di * batch`。
- 按 block 维度切分清零区间：`clearSizePerCore = AlignUp(Ceil(outputSize_, GetBlockNum()), ONE_BLK_SIZE)`。
- 每个有效 block 计算自己的 `offset` 与 `realClearSize`。
- FP8/HIF8 类型使用 `GlobalTensor<int8_t>` 视图清零，否则按 `yType` 清零。
- 实际写零调用：
  - `InitOutput<int8_t>(yGm_[offset], realClearSize, (int8_t)(0))`
  - `InitOutput<yType>(yGm_[offset], realClearSize, (yType)(0))`
- 同步：
  - AIV 执行 `SyncAllCores()`。
  - AIC 等待 `VEC_FALG_ID`。

### 2. L1 A/B 临时 buffer 清零

通用 helper 位于 `convolution_3d_backprop/impl/conv_bp_input_sub_func_load_gm_to_l1.h`：

- `InitZeroValue(Intf *self, const LocalTensor<SrcType> &buf, bool useOffsetX = false)`。
- 清零长度按 `buf.GetSize() * sizeof(SrcType)` 计算，转换成 32B block 数。
- 对 `hifloat8_t`、`fp8_e4m3fn_t`、`int8_t` 使用 `uint16_t` 重解释后 `InitConstValue`。
- 对普通类型使用 `InitConstValueParams<SrcType>`，`initValue = 0`。
- int8 且 `useOffsetX = true` 时，填充值不是数学 0，而是 `offsetX` 复制到 16 bit 的 `padValue`；这类调用用于量化输入 pad 区保持 offset 语义。
- helper 末尾有 `PipeBarrier<PIPE_MTE2>()`，保证 MTE2 后续搬运看到初始化后的 buffer。

触发场景主要是 GM 到 L1 的 `DataCopy` 不能覆盖完整目标格式时，先清零避免未覆盖尾部残留：

- B1 权重加载：`curCoutSize`、`curCinSize` 未按 16 对齐时，多个 `LoadToB1*` 分支会先清 `useB1Buf`。
- kernel split H/HW、DN/ND/NZ 转换、DHWCN 转换等路径也复用该 helper。
- A1 out_backprop 加载：非 kernel split 或普通 H split 路径中，当 `strideW * strideH > 1` 时先清 `useA1Buf`，因为 stride 扩张会产生未写满洞位。

### 3. Bias L1 buffer 清零

位置在 `convolution_3d_backprop/impl/conv_bp_input_sub_func.h`：

- `FullLoadBias()` 和 `LoadBiasToBT()` 中，GM 到 L1 的 bias buffer 可能因 `DataCopyPad` 的补齐规则留下脏数据。
- 触发条件：
  - `blockBytes == 0`
  - 或 `((blockBytes - 1) / ONE_BLK_SIZE) % 2 == 0`
- 满足条件时先调用 `InitZeroValue<Intf, typename Intf::BiasT>(self, useBiasL1)`。
- 目的：避免 L1 bias buffer 里 pad 后、未被 GM 搬运覆盖的区域污染后续 BT buffer。

### 4. Bias 计算中的 L0A/L0B 构造零输入

位置在 `convolution_3d_backprop/impl/conv_bp_input_sub_func.h` 和 `convolution_3d_backprop/conv3d_bp_common_func.h`：

- `LoadL0Zero()` 用 dummy L1A/L1B 和 `LoadDataWithStride` 构造 L0A/L0B 的零输入。
- pad 设置中 `padList[2] = 255`，代码注释标明用于清零 `10240 * 255` 区域。
- 在 `ComputeForBias()` 里，先 `ComputeBTBias()`，再调用 `LoadL0Zero()`，然后执行一次 `MmadLocal`。
- 这不是直接 `Duplicate` L0，而是通过 load3d 的 pad/dummy 输入让 MMAD 以零矩阵参与，配合 bias 路径初始化/累加 L0C。

### 5. Kernel split 1x1 interleave 第二路寄存器清零

位置在 `convolution_3d_backprop/impl/conv_bp_sub_func_mix.h` 的 interleave 逻辑：

- 普通双 kernel 分片时，`src0` 和 `src1` 都从 UB 读取后 interleave。
- `kernel = 1*1` 场景下只有一路真实数据，第二个寄存器用 `MicroAPI::Duplicate(src1, scalarValue)` 清零，其中 `scalarValue = 0`。
- 目的：让 interleave 输出的第二路位置确定为 0，避免从未初始化寄存器带入随机值。

### 6. Group/C04 转换 UB 清零

位置在 `convolution_3d_backprop/impl/conv_bp_sub_func_mix.h`：

- `InitUbZero4Group()`：
  - 清零对象是 `ndVecTensor_`。
  - 大小按 `cout1G * hk * wk * cin1G * BLOCK_CUBE * c0` 对应的 UB 半区计算。
  - 使用 `Duplicate<typename Intf::SrcBT>(..., 0, ...)`。
  - 在 `GroupTransdataWeightCore()` 里，NDDMA 搬运前执行一次，确保 group 对角化/扩维后未覆盖区域为 0。
- `InitUbZero4C04()`：
  - 清零对象同样是 `ndVecTensor_` 的部分区域。
  - 只清 `cout` 到 `C04_COUT_SIZE` 之间的扩展 cout lane。
  - 使用 `Duplicate<typename Intf::SrcBT>(..., 0, ubPixCount)`。
  - 在 `C04TransdataWeight()` 中每个 AIV 第一次计算时执行，避免 C04 扩展通道残留。

## Conv3DBackpropFilterV2

### 1. 输出 GM 清零

入口在 `conv3d_backprop_filter_v2_arch35.h`：

- kernel 获取 tiling 后无条件创建 `Conv3dDwInitOutput<DTYPE_Y>` 并执行 `Process()`。
- 文件注释说明 1982 的 `AscendC::SyncAll()` 在 camodel 中不生效，单算子 camodel 运行时可能需要注释该清零动作。

具体实现位于 `conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_init_output.h`：

- `outputSize_ = cout * cin * dk * hk * wk`。
- group 场景下 `cin` 改为 `cin / group`。
- AIV 负责清零，AIC 等待 `VEC_FALG_ID`。
- `clearSizePerCore = AlignUp(Ceil(outputSize_, usedCoreNum), BEST_FIXPIPE_ELEMENTS)`，其中 `BEST_FIXPIPE_ELEMENTS = 32`，对应 128B float 搬运粒度。
- 实际清零调用为 `InitOutput<float>(yGm_[offset], clearSizePerCore, 0.0f)`。

### 2. workspace C 区清零

位置在 `conv3d_backprop_filter_v2/conv3d_backprop_filter_v2.h` 的 `ClearWorkspace()`：

- 清零大小为 `baseM * baseN` 个 float。
- 使用 vector buffer `dw_.ctx.vecBuf_` 临时构造全零数据：
  - `Duplicate(tempBuf, 0.0f, clearSize)`
  - `DataCopy(workspace[0], tempBuf, copyParams)`
- `copyParams.blockLen = Ceil(clearSize * sizeof(float), ONE_BLOCK_SIZE)`。
- 同步顺序：
  - MTE3 -> V：确保 vector 可以写 tempBuf。
  - V -> MTE3：确保 `Duplicate` 完成后再搬到 GM workspace。
  - MTE3 -> MTE2：确保 workspace 清零写回完成后，再允许后续从 workspace 读取。

调用位置在 `conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block.h`：

- AIV 每个 `(mIter, nIter)` 迭代里先执行 `ClearWorkspace(this->workspaceGm_[this->offsetCubeWorkSpaceC_])`。
- 然后 `VecNotifyCube()`，进入 `dw_.Iterate()` 和后续 deterministic reduce。
- 也就是说 workspace 是每个迭代块复用前先清，避免上一轮 C 区残留参与归约。

### 3. 通用 A1/B1 buffer 清零

位置在 `conv3d_backprop/impl/conv_bp_filter_sub_func_load_common.h`：

- `InitZeroValue(Intf* self, const LocalTensor<typename Intf::SrcT>& buf)`。
- 通过 `InitConstValueParams<typename Intf::SrcT>` 设置 `initValue = 0`，block 数为 `buf.GetSize() * sizeof(SrcT) / 32`。
- 末尾 `PipeBarrier<PIPE_MTE2>()`，保证后续 MTE2 搬运之前清零可见。

主要调用场景：

- `conv_bp_large_kernel_func.h` 中 `ClearBaseMNL0C()` 会分配 B1/A1 ping buffer 并分别 `InitZeroValue`。
- split-kernel HW 的 B1 加载路径 `LoadToB1Dn2NzSplitKernelHW()`、`LoadToB1Nd2NzSplitKernelHW()` 也会先清 `useB1Buf`，再按 hi/wi 片段搬运，避免目标 NZ 排布洞位残留。

### 4. L0C 清零/初始化

DW 侧 L0C 有两类清零语义：

1. 正常 MMAD 首次计算初始化：
   - 在 `conv3d_backprop/conv_bp_func.h` 中，`self->ctx.mmad_.cmatrixInitVal = isFirstMmad`。
   - `isFirstMmad` 为 true 时，MMAD 以初始化 C 矩阵方式开始，后续再累加。

2. 没有发生有效 MMAD 时的兜底清零：
   - 如果循环结束后 `isFirstMmad == true`，说明该 baseM/baseN 区间没有有效计算。
   - 调用 `ClearBaseMNL0C<Intf>(self, l0c)`。
   - `ClearBaseMNL0C()` 先清 A1/B1 buffer，再通过 `LoadData` 把它们搬入 L0A/L0B，最后执行一次 `Mmad`，并设置 `mmad_.cmatrixInitVal = true`。
   - 本质是构造零 A/B 输入并用一次 MMAD 初始化 L0C，避免无计算路径下 L0C 保留旧值。

## 对比小结

- DX 的输出 GM 清零受 `initOutputFlag == L0_INIT` 控制；DW 的输出 GM 清零在入口无条件执行。
- DX 的中间清零更多服务于反卷积输入路径的 stride/pad、bias、kernel split、group/C04 格式转换；DW 的中间清零更集中在输出 workspace 归约区、A1/B1 临时区和无有效 MMAD 时的 L0C 初始化。
- 两侧都使用“先清临时 buffer，再 DataCopy/LoadData 覆盖有效区域”的模式来处理尾块、对齐、扩维或稀疏覆盖带来的洞位。
- 涉及跨 AIV/AIC 或跨 pipeline 读写的清零基本都带同步：GM 输出清零用 cross-core flag，workspace 清零用 MTE3/V/MTE2 事件，L1 清零 helper 用 `PipeBarrier<PIPE_MTE2>()`。
