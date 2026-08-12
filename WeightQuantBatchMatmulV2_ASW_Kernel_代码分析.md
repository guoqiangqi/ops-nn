# WeightQuantBatchMatmulV2 ASW Kernel 代码分析

> 分析对象：`matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`
> 重点：自适应滑窗（ASW）调度逻辑、A=fp16 / W=int8 的支持方式

## 1. 整体功能与数据流

`WeightQuantBatchMatmulV2ASWKernel`（`weight_quant_batch_matmul_v2_adaptive_sliding_window.h:58`）
是 weight_quant_batch_matmul_v2 在 arch35 上的 ASW（Adaptive Sliding Window，自适应滑窗）kernel，
计算带反量化的 batch matmul：

```
y = (x(fp16) × w(int8)) 结果(int32) 经 fixpipe 随路反量化 → fp16 / bf16 / int8
```

数据流（`weight_quant_batch_matmul_v2_asw_custom_mmad_nodb.h:14`）：

```
GM → L1(Nd2Nz) → L0(LoadData2D) → Mmad → L0C → Fixpipe(随路反量化) → GM
```

只跑在 AIC 核（`ASCEND_IS_AIV` 直接返回），AIV 不参与。

### 涉及文件

| 文件 | 职责 |
| --- | --- |
| `weight_quant_batch_matmul_v2_adaptive_sliding_window.h` | kernel 入口：初始化、batch 循环、驱动每轮计算 |
| `weight_quant_batch_matmul_v2_asw_block.h` | 滑窗调度：tile 划分、蛇形遍历、尾块再切分、GM 偏移计算 |
| `weight_quant_batch_matmul_v2_asw_custom_mmad_nodb.h` | 手写指令版 matmul（单 buffer）：搬运 + Mmad + Fixpipe 反量化 |
| `weight_quant_batch_matmul_v2_kernel_util.h` | GM 地址初始化、scale 标量/向量处理、L2 cache hint |

## 2. 滑窗（ASW）逻辑

滑窗调度在 `WeightQuantBmmAswBlock`（`weight_quant_batch_matmul_v2_asw_block.h:60`），
与 batch_mat_mul_v3 的 `BlockSchedulerAswtBuiltIn` 是同一套思想。

### 2.1 窗口式 tile 遍历（`UpdateBasicIndex`，asw_block.h:102-120）

- M 方向按 `baseM` 切成 `mCnt` 块、N 方向按 `baseN` 切成 `nCnt` 块，
  共 `totalCnt = mCnt × nCnt` 个 tile，按 `usedCoreNum` 个核均摊，每核跑
  `round = CeilDiv(totalCnt, usedCoreNum)` 轮；
- 窗口 `WINDOW_LEN = 4`，`mCoreNum = min(4, mCnt)`。tile 编号 `index` 不是简单行优先，
  而是**每 4 行为一个窗口，窗口内先走 M 方向再走 N 方向**；
- **奇数行 N 方向反向扫描**（`rowIdx & 1` 时 `nIndex = nCnt - 1 - nIndex`），
  即蛇形/swizzle 遍历，让相邻核访问的 A/B 数据在时间上接近，提升 L2 命中率；
- M 不能整除窗口时，最后 `mTailCoreNum` 行走 tail 分支单独处理。

### 2.2 末轮尾块再切分（`UpdateBlockParams`，asw_block.h:122-152）

- 每个核单轮处理 `baseM × baseN`；M/N 尾块用 `mBaseTail` / `nBaseTail`；
- 当 `round` 分配不均时，最后一轮（`roundIdx == round - 1`）该核只领一个 tile，
  但按 `mTailTile × nTailTile` 把这一个 tile **再拆给多个核**：
  - `newBlockIdx = blockIdx_ / totalTailTile` 决定 tile 归属；
  - `blockIdx_ % totalTailTile` 决定拆块内坐标 `mSplitIdx / nSplitIdx`；
  - 拆不到数据的核 `singleCoreM/N` 置 0，主循环中直接跳过；
- 这是"自适应"所在：尾块也能多核并行，避免单核拖尾。

### 2.3 GM 偏移计算（`CalcGMOffset`，asw_block.h:160-188）

- 按 `aTrans / bTrans` 分别算 A/B 的 ND 布局偏移；
- C 固定 ND：`offsetC = mOffset * N + nOffset`；
- scale 和 bias 的偏移只跟 N 走；
- bias 支持带 batch 维度（`biasWithBatch`）。

### 2.4 batch 处理（`ComputeBmmOptiLoop`，主文件:153-191）

- 支持 4 维 batch（batchC1~C4），A/B 的 batch 可以是 C 的整数倍（broadcast），
  倍数关系 `multiA1C1 = batchA1 / batchC1` 等；
- 四层循环枚举 C 的 batch 坐标，折算出 A/B 各自的 batch 偏移，
  每个 batch 内走 `ComputeBasicOptiLoop`；
- batch=1 时直接按 round 循环。

## 3. fp16 A × int8 W 的支持方式

关键在 `WeightQuantBatchMatmulV2CustomMmad`（`..._asw_custom_mmad_nodb.h`），
这是一个**手写指令版 matmul**，替代 `matmul::MatmulImpl`：
stepM/stepN=1，单核算一个 baseM×baseN 子块，K 方向循环累加，
L1/L0 全用单 buffer（无乒乓，靠硬事件显式同步）。

### 3.1 类型与 C0

- 模板类型 `xType=half`、`wType=int8_t`；
- `C0_SIZE_A` / `C0_SIZE_W` 由 `AscendC::AuxGetC0Size` 自动取（fp16 为 16，int8 为 32），
  L1→L0 的 `LoadData2D` 步长均以此换算。

### 3.2 搬入（GM→L1→L0）

- `CopyInA1` / `CopyInB1`：用 `Nd2Nz` 把 ND 的 A/B 转成 NZ 进 L1，
  K 方向按 `kL1_ = min(stepKa, stepKb) * baseK_` 切片，保证 A/B 两侧 K 进度一致；
- `CopyInA2` / `CopyInB2`：用 `LoadData2DV2` 从 L1 载到 L0A/L0B；
  int8 的 B 矩阵 K 步长有专门处理（`kStep` 除 8 再对齐到 2，:309）。

### 3.3 计算（Mmad）

- fp16 × int8 的 mad 结果累加在 **int32 的 L0C**（`cL0_` 为 `LocalTensor<int32_t>`）；
- `cmatrixInitVal = (l0LoopCnt_ == 0 && !needBias)`：第一个 K 块初始化 L0C，后续 K 块累加；
- 有 bias 时首个 K 块用 `cmatrixSource = true`，以 bias 初始化 L0C；
- bias 路径：GM→L1（DataCopyPad）→ BT（C2 buffer），只在第一轮 K 加载一次。

### 3.4 反量化（Fixpipe 随路，`FixpipeOut` :369-409）

- **Per-tensor**（`antiQuantType == PER_TENSOR`）：
  antiquantScale 在 kernel 初始化时读成 uint64 标量（`UpdateGlobalAddrHelper`，kernel_util.h:53），
  经 `fixpipeParams.deqScalar` 传入；
  yType=half → `DEQF16`，bf16 → `QS322BF16_PRE`，int8 → `REQ8`（再量化）；
- **Per-channel**：scale 是 uint64 数组（每 N 通道一个），`GetTensorC` 时先 `CopyScaleL1`
  把 `singleN` 个 scale 搬进 L1，再作为 fixpipe 第三个参数随路做向量反量化
  （`VDEQF16` / `VREQ8` / `VQS322BF16_PRE`）。

### 3.5 同步（无队列、单 buffer）

不用 TQue 乒乓，全程手工 `SetFlag / WaitFlag` 硬事件：

- `MTE1_MTE2` / `MTE2_MTE1`：L1 buffer；
- `M_MTE1` / `MTE1_M`：L0 buffer；
- `FIX_M` / `M_FIX`：L0C；
- `FIX_MTE2` / `MTE2_FIX`：scale。

构造函数预设"资源空闲"flag 使首个 WaitFlag 直接通过，析构时全部等待收尾。
`Iterate` 开头等上一轮 fixpipe 释放 L0C；L0 读完即放 L1 给下一轮 MTE2。

### 3.6 5102 定点架构

`fixShiftVal` 相关处理（`FIX_SHIFT_VAL_LEN_A16W16 = 58`，bias 拷贝和 fixpipe 时按
`58 - shiftValue_` 传移位值），属于 A16W16 定点场景的精度补偿。

## 4. 一句话总结

该 kernel = **ASW 滑窗调度**（4 行窗口蛇形遍历提 L2 命中 + 末轮尾块多核再切分）
+ **手写单 buffer 数据流**（Nd2Nz → LoadData2D → Mmad → Fixpipe），
用 fixpipe 随路反量化原生支持 **A=fp16、W=int8** 的 per-tensor / per-channel
反量化 matmul，并支持 4 维 batch 广播和可选 bias。
