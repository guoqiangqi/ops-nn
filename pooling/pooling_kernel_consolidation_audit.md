# 池化 kernel 公共代码收编审计报告

## 0. 报告性质说明（必读）

本报告最初按“只读审计”要求发起，基线为 `66bd531b60`。在审计过程中，需求方追加要求对部分分组执行实际收编。因此本报告记录的是**收编后**的最终状态，并非纯只读审计结果。

已执行的写操作（全部合并进同一个提交，见第 1 节）：

1. 16 组 Adaptive 公共函数收编（AvgPool forward big kernel / AvgPool Grad / Pool3D parallel pool / MaxPool3DGrad normal）
2. 为解除 `TransInput` 的类成员依赖，额外收编 `TransposeB16` / `TransposeB32`
3. 合并 `SetNegInfReg` 到 `DuplicateNegInfReg`，并清理 `pool_big_kernel_utils.h` 中的第三份同实现拷贝

**未做编译验证**：需求方明确要求跳过编译、UT、精度、性能、pre-commit/pre-push。本报告中所有“完成”结论均基于静态代码比对，**未经编译器确认**。

---

## 1. 仓库状态

### 1.1 审计发起时（基线）

```
分支：           池化重构
HEAD：           66bd531b606b7fe3ae79a70004078695b5416827
git status：     （空，工作区干净）
```

### 1.2 报告出具时（当前）

```
分支：           池化重构
HEAD：           615fc227505d5e1e95a8748254f0717555ca2baa
git status：     （空，工作区干净）
远端：           fork/池化重构 == HEAD（已同步）
```

`git log --oneline --decorate -n 20`（当前）：

```
615fc22750 (HEAD -> 池化重构, fork/池化重构) refactor(pooling): consolidate common helpers
234e4e404a refactor: 简化 convolution_backward 空指针防御性校验并清理冗余空行
e2ed5e6b2f feat(broadcast_gradient_args): 新增aclnn适配
ab8b205011 ops 算子日志问题整改（swi_glu/group_norm 等 7 处日志修复）
8620ace9c6 hash 算子日志问题整改（打印变量修正 + 文案语法）
b7d75f562d David需求：新增Max_pool_v3_grad算子
d3390f04c1 feat: BNInference支持Ascend 950及预折叠模式
472161a4d3 feat: 新增NPUClearFloatStatus算子
03e2a0a253 fix: 【工具检测】【mssanitizer】ifmr算子编译发生报错 (#5096)
7ad68cc9ab 下一代支持BN3DTrainingReduceGrad && BatchNormExt2格式校验修改
cdc5e30181 fix(norm): 清理 RMSNormDynamicQuant 系列代码检查问题
c81e63e5b6 将norm,quant目录下 MicroAPI 命名空间统一替换为 Reg
f6e1aa1e33 fix(soft_shrink_grad): 修复产品规格与接口实现问题
9e20955520 refactor(foreach): 消除 op_host/op_api 与 op_kernel 重名头文件
a87d5efa94 docs: 更新三个算子的产品支持信息
0384edef88 docs: heaviside、group_quant 算子 README 标记 Ascend 950PR/950DT 支持
b70e989ec1 MaxPool3dWithArgmaxV2算子接口风格规范化
47be98e0e1 docs: wqbmmv2 Nz.md 补充 Ascend950 FRACTAL_NZ_C0_16 A16S4 调用示例
b8c7e4d6a1 解决图融合编译问题
bf7aad7e92 修复mm/bmm性能劣化问题
```

> 说明：原 100 组扫描报告文件不在仓库内（`git log --all` 与工作树均未检索到）。本报告的分组边界由需求描述的 13 个类目 + 代码实证反向重建，与原报告可能存在编号差异，具体见第 9 节。

---

## 2. 总体结论

**全部 kernel 收编：未完成。**

95 组 kernel 目标中，54 组已完成，3 组部分完成，39 组未完成。当前 `pooling/**/op_kernel`（排除禁止目录）仍存在 **139 对跨文件完全相同的函数体**，涉及 **55 个不同函数名**。

### 2.1 状态数量

| 状态 | 数量 |
|---|---|
| 完成 | 54 |
| 部分完成 | 3 |
| 未完成 | 39 |
| 无法确认 | 0 |
| **合计** | **96**（见下方口径说明） |

口径说明：需求列举的 13 个类目按给定数量相加为 23+14+12+11+9+6+4+5+4+3+3+1+1 = **96**，与“95 组”差 1。经代码比对，类目 L（MaxPoolV3 与 Pool3D Common 的 `CopyMaxOut`）与类目 A 中的 `CopyMaxOut(NCHW)` 指向同一批实现，判断为重复计数。若合并该组，则总数为 95，未完成为 38。本报告按 96 组展开列举，两种口径均在下表标注。

### 2.2 分类目汇总

| 类目 | 组数 | 完成 | 部分完成 | 未完成 |
|---|---:|---:|---:|---:|
| A. AvgPool/MaxPoolV3 二维 kernel | 23 | 22 | 1 | 0 |
| B. 零散 kernel 函数 | 14 | 0 | 0 | 14 |
| C. MaxPoolWithArgmax v1/v3 | 12 | 10 | 2 | 0 |
| D. AdaptiveMaxPool3D / MaxPool3DWithArgmaxV2 big-pool | 11 | 0 | 0 | 11 |
| E. MaxPool3DGrad Scatter | 9 | 6 | 0 | 3 |
| F. Adaptive AvgPool forward | 6 | 6 | 0 | 0 |
| G. Adaptive AvgPool Grad（kernel 侧） | 4 | 4 | 0 | 0 |
| H. PoolGrad Common | 5 | 0 | 0 | 5 |
| I. Pool3D Common 内部 Pad/非 Pad | 4 | 0 | 0 | 4 |
| J. Adaptive Pool3D parallel pool | 3 | 3 | 0 | 0 |
| K. AdaptiveMaxPool3DGrad normal kernel | 3 | 3 | 0 | 0 |
| L. MaxPoolV3 与 Pool3D Common 的 CopyMaxOut | 1 | 0 | 0 | 1 |
| M. kernel 侧 CeilDiv | 1 | 0 | 0 | 1 |
| **合计** | **96** | **54** | **3** | **39** |

---

## 3. 范围外说明

### 3.1 两组 Host 函数（不纳入整改）

| 组 | 位置 | 说明 |
|---|---|---|
| `ShrinkInnerStrict` | `pooling/adaptive_avg_pool2d_grad/op_host/arch35/adaptive_avg_pool2d_grad_nchw_small_kernel_tiling.cpp:52`<br>`pooling/adaptive_avg_pool3d_grad/op_host/adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.cpp:50` | 均为 `op_host` 侧 `static inline`，本轮只整改 kernel，范围外保留 |
| `UpdateMaxShape` | `pooling/max_pool3d_grad_with_argmax/op_host/max_pool3d_grad_with_argmax_infershape_arch35.cpp:60`<br>`pooling/max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_infershape.cpp:62`<br>`pooling/max_pool_with_argmax_v3/op_host/max_pool_with_argmax_v3_infershape.cpp:60` | 均为 InferShape 内 `static`，范围外保留 |

上述 2 组本次**未做任何改动**，`op_host` 目录零变更。

### 3.2 三组涉及禁止目录的函数（范围外保留）

禁止目录：`pooling/avg_pool3_d/**`、`pooling/avg_pool3d_grad/**`。

> **目录名勘误**：仓库中不存在 `pooling/avg_pool3d_grad`，实际路径为 `pooling/avg_pool3_d_grad`。本报告按实际路径 `pooling/avg_pool3_d_grad/**` 执行禁止约束。

| 组 | 位置 | 保留原因 |
|---|---|---|
| `SToVSync` | `pooling/adaptive_avg_pool3d/op_kernel/adaptive_avg_pool3d_common.h:163`<br>`pooling/avg_pool3_d/op_kernel/avg_pool3d_common.h:311` 🚫<br>`pooling/avg_pool3_d_grad/op_kernel/avg_pool3_d_grad_utils.h:185,340` 🚫 | 3 份实现中 2 份位于禁止目录，无法收敛为单一实现 |
| `TransInput`（AdaptiveMaxPool3D 与普通 AvgPool3D） | `pooling/adaptive_max_pool3d/op_kernel/adaptive_max_pool3d_small_pool.h:215`<br>`pooling/avg_pool3_d/op_kernel/avg_pool3d_normal.h:140` 🚫 | 函数体实测完全一致，但对端在禁止目录 |
| `CopyIn`（avg_pool3_d 内部重复） | `pooling/avg_pool3_d/op_kernel/avg_pool3d_ndhwc_multi_w.h:92` 🚫<br>`pooling/avg_pool3_d/op_kernel/avg_pool3d_ndhwc_split_w.h:75` 🚫<br>（另有 `avg_pool3d_ncdhw_reduce_d.h:79`、`avg_pool3d_ndhwc_split_c.h:78`） | 全部位于禁止目录内部 |

🚫 = 禁止目录

### 3.3 禁止目录改动核验

```
$ git status --short -- pooling/avg_pool3_d pooling/avg_pool3_d_grad
（无输出）
```

本轮公共化**未影响**两个禁止目录，`pooling/avg_pool3_d/**` 与 `pooling/avg_pool3_d_grad/**` 零改动。

---

## 4. 分组明细

图例：✅完成　🟡部分完成　❌未完成　🚫禁止目录

### A. AvgPool/MaxPoolV3 二维 kernel（23 组）

原始重复位置为 `pooling/avg_pool/op_kernel/arch35/*` 与 `pooling/max_pool_v3/op_kernel/arch35/*` 的对应实现，收编后原定义已全部删除。

| # | 函数 | 当前公共定义 | 状态 | 残留 / 备注 |
|---:|---|---|:--:|---|
| 1 | `GenGatherIndexSingleRow` | `pool_utils/.../index/pool_2d_gather_scatter_index.h:140` | ✅ | 无 |
| 2 | `GenGatherIndexMultiRow` | 同上 `:97` | ✅ | 无 |
| 3 | `GenGatherIndexMultiBatch` | 同上 `:38` | ✅ | 无 |
| 4 | `GenGatherIndexSingleKernel` | 同上 `:160` | ✅ | 无 |
| 5 | `GenScatterIndex` | 同上 `:194` | ✅ | `pool_3d_common/.../scatter_index_impl.h:263` 为同名不同签名的 3D 版本，非本组 |
| 6 | `NHWCGenGatherIndexSingleRow` | 同上 `:283` | ✅ | 无 |
| 7 | `NHWCGenGatherIndexMultiRow` | 同上 `:318` | ✅ | 无 |
| 8 | `NHWCGenGatherIndexMultiBatch` | 同上 `:379` | ✅ | 无 |
| 9 | `NHWCGenScatterIndex` | 同上 `:230` | ✅ | 无 |
| 10 | `GenGatherIndex`（NCHW 分派） | `pool_utils/.../index/pool_2d_nchw_small_kernel_index.h:30` | ✅ | 分派入口，非转发 wrapper |
| 11 | `GenGatherIndex`（NHWC 分派） | `pool_utils/.../index/pool_2d_nhwc_small_kernel_index.h:32` | ✅ | 同上 |
| 12 | `CopyInSingleRow` | `pool_utils/.../data_move/pool_2d_row_data_move.h:29` | ✅ | 无 |
| 13 | `BigKernel::CopyInMultiRows` | 同上 `:52` | ✅ | 无 |
| 14 | `SmallKernel::CopyInMultiRowsCompact` | 同上 `:82` | ✅ | 无 |
| 15 | `SmallKernel::CopyInMultiRowsSparse` | 同上 `:119` | ✅ | 无 |
| 16 | `NoPad::CopyInMultiRows`(NCHW) | `pool_utils/.../data_move/pool_2d_nchw_small_kernel_data_move.h:46` | ✅ | 无 |
| 17 | `Pad::CopyInMultiRows`(NCHW) | 同上 `:83` | ✅ | 无 |
| 18 | `NoPad::CopyInMultiRows`(NHWC) | `pool_utils/.../data_move/pool_2d_nhwc_small_kernel_data_move.h:48` | ✅ | 无 |
| 19 | `Pad::CopyInMultiRows`(NHWC) | 同上 `:84` | ✅ | 无 |
| 20 | `CopyInMultiChannels` | `pool_utils/.../data_move/pool_2d_multi_channel_data_move.h:47` | ✅ | 无 |
| 21 | `CopyOutMultiChannels` | 同上 `:82` | ✅ | 无 |
| 22 | `BigKernel::CopyResultToUb` | `pool_utils/.../data_move/pool_big_kernel_result_data_move.h:28` | ✅ | 无 |
| 23 | `CopyMaxOut`（NCHW） | `pool_utils/.../data_move/pool_2d_nchw_small_kernel_data_move.h:29` | 🟡 | **残留**：`max_pool_v3/op_kernel/arch35/max_pool_v3_small_kernel_pad.h:37`(声明)、`:187`(定义)，调用点 `:182` 仍走私有成员；对照组 `avg_pool/op_kernel/arch35/avg_pool_nchw_small_kernel_pad.h:651` 已改为公共调用 |

**A-23 残留详情**：`MaxPoolV3SmallPadKernel<T>::CopyMaxOut` 函数体与公共版一致，且多出两个未被使用的局部变量 `elemNum` / `channelStride`（`max_pool_v3_small_kernel_pad.h:192-193`）。

### B. 零散 kernel 函数（14 组，全部未完成）

| # | 函数 | 重复位置 | 状态 | 差异性质 |
|---:|---|---|:--:|---|
| 1 | `VciTypeGet` | `pool_utils/.../index/pool_2d_gather_scatter_index.h:29`（公共）<br>`avg_pool/.../avg_pool_common.h:96`<br>`max_pool_v3/.../max_pool_v3_common.h:102`<br>`pool_3d_common/.../pool_3d_common.h:152`<br>`pool_3d_common/.../gather_index_impl.h:32`<br>`pool_3d_common/.../scatter_index_impl.h:44` | ❌ | **6 份定义**，语义完全相同（max_pool_v3 用自定义 `IsSame` 别名）。`pool_3d_common.h:152` 在本文件内无使用点，为死代码 |
| 2 | `CustomCopyByScatterMultiRows` | `avg_pool_common.h:228`<br>`max_pool_v3_common.h:282` | ❌ | max_pool_v3 版是超集（额外处理 B8/B64），avg_pool 版为其子集 |
| 3 | `LoadIndex` | `avg_pool_common.h:1138`<br>`max_pool_v3_common.h:584` | ❌ | **逐字相同**，可直接合并 |
| 4 | `StoreElement` | `max_pool_v3_common.h:124`<br>`pool_3d_common.h:208` | ❌ | **逐字相同** |
| 5 | `GetNegInf` | `max_pool_v3_common.h:143`<br>`pool_3d_common.h:262` | ❌ | 实现有差异 |
| 6 | `MaxWithGather` | `max_pool_v3_common.h:543`<br>`pool_3d_common.h:313` | ❌ | 实现有差异 |
| 7 | `MergeMaxParaRes` | `max_pool_v3_nhwc_big_kernel.h:31`<br>`pool_3d_common.h:243` | ❌ | 实现有差异 |
| 8 | `MaxPoolSingleChannel` | `max_pool_v3_common.h:367`<br>`pool_3d_common.h:1413` | ❌ | 实现有差异 |
| 9 | `CalcKernelSizeCore` | `avg_pool_common.h:144`<br>`pool_3d_common.h:192` | ❌ | pool_3d 版支持 dilation，avg_pool 版是 `d==1` 特例 |
| 10 | `ComputeDivisorCommon` | `avg_pool_common.h:1035`<br>`pool_3d_common.h:1129` | ❌ | **逐字相同** |
| 11 | `AvgPoolSingleChannelB32` / `B16` | `avg_pool_common.h:335,362`<br>`pool_3d_common.h:1457,1486` | ❌ | 实现有差异 |
| 12 | `ComputeDivisorImplB32` / `B64` | `avg_pool_common.h:586,662`<br>`pool_3d_common.h:893,990` | ❌ | 实现有差异 |
| 13 | `AvgPoolDivNorm` / `DivBatchV1` / `DivBatchV2` / `DivMultiBatch` | `avg_pool_common.h:844,886,959,1023`<br>`pool_3d_common.h:1225,1266,1339,1400` | ❌ | 实现有差异 |
| 14 | `DuplicateReg` / `DuplicateValue` | `avg_pool_common.h:1067,1073`<br>`pool_3d_common.h:336,351` | ❌ | pool_3d 版按 `OP_TYPE` 泛化，avg_pool 版是 AVG 分支特例 |

### C. MaxPoolWithArgmax v1/v3（12 组）

| # | 函数 | 当前公共定义 | 状态 | 残留 / 备注 |
|---:|---|---|:--:|---|
| 1 | `GenGatterIndex2D` | `pool_utils/.../index/max_pool_with_argmax_index.h:26` | 🟡 | **残留**：`avg_pool_v2_grad/op_kernel/arch35/avg_pool_v2_grad_base.h:104` 为带 `Trait` 模板参的泛化版本，算法一致 |
| 2 | `GenGatterIndex2DVF` | 同上 `:44` | ✅ | `__simd_callee__`，与 `:26` 属性不同，正当分离 |
| 3 | `GenGatterIndex3D` | 同上 `:62` | 🟡 | **残留**：`avg_pool_v2_grad_base.h:122`，同上 |
| 4 | `GenGatterIndex3DVF` | 同上 `:89` | ✅ | 同 #2 |
| 5 | `GenGatterIndex4D` | 同上 `:116` | ✅ | 无 |
| 6 | `ScalarCompute`(NHWC big C) | `pool_utils/.../compute/max_pool_with_argmax_nhwc_big_c_compute.h:29` | ✅ | v1/v3 调用点均已迁移 |
| 7 | `FillPadNegVF` | 同上 `:116` | ✅ | 无 |
| 8 | `DataMove::CopyIn` | `pool_utils/.../data_move/max_pool_with_argmax_data_move.h:60` | ✅ | 无 |
| 9 | `DataMove::CopyOut` | 同上 `:96` | ✅ | 无 |
| 10 | `DataMove::CopyResultToUb` | 同上 `:133` | ✅ | 无 |
| 11 | `DuplicateNegInfReg` | `pool_utils/.../compute/max_pool_negative_value.h:28` | ✅ | 本轮已合并 `SetNegInfReg` 并清除第三份拷贝，详见第 6 节 |
| 12 | `DuplicateNegInfRegVF` | 同上 `:46` | ✅ | `__simd_callee__`，按要求不与 `__aicore__` 版强制合并 |

### D. AdaptiveMaxPool3D / MaxPool3DWithArgmaxV2 big-pool（11 组，全部未完成）

两侧函数体经比对**完全一致**（仅类限定名不同），本轮**未做任何收编**，也未创建公共实现。

对照文件：
- `pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_big_kernel.h`（下表 A 列）
- `pooling/adaptive_max_pool3d/op_kernel/adaptive_max_pool3d_big_pool.h`（下表 B 列）

| # | 函数 | A（声明/定义） | B（声明/定义） | 状态 |
|---:|---|---|---|:--:|
| 1 | `isnan` | `:144` | `:173` | ❌ |
| 2 | `dhwCopyInput` | `:100 / :395` | `:102 / :391` | ❌ |
| 3 | `hwCopyInput` | `:101 / :418` | `:103 / :413` | ❌ |
| 4 | `wCopyInput` | `:102 / :453` | `:104 / :447` | ❌ |
| 5 | `dhwContinueProcess` | `:109 / :648` | `:111 / :630` | ❌ |
| 6 | `hwContinueProcess` | `:110 / :688` | `:112 / :669` | ❌ |
| 7 | `wContinueProcess` | `:111 / :759` | `:113 / :740` | ❌ |
| 8 | `RestoreIndex` | `:104 / :557` | `:106 / :549` | ❌ |
| 9 | `UpdateMax` | `:112 / :864` | `:114 / :845` | ❌ |
| 10 | `kernelRealIndex` | `:113 / :886` | `:115 / :862` | ❌ |
| 11 | `CopyMaxOut` | `:105 / :576` | `:107 / :566` | ❌ |

> 补充：`RestoreIndex`、`UpdateMax`、`CopyMaxOut`、`CeilValue`、`BaseCompute`、`Compute`、`CopyIndicesOut`、`GetIndexWithLastNan` 在 `max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_big_kernel_mul_core.h` 中还有**第三份**同实现拷贝。
>
> `UpdateMax` 两侧写法不同但逻辑等价：A 用 `if / else if` 两分支，B 用单个 `||` 合并条件。

### E. MaxPool3DGrad Scatter（9 组）

| # | 函数 | 当前公共定义 / 重复位置 | 状态 |
|---:|---|---|:--:|
| 1 | `GenInitial3DIndices` | `pool_utils/.../index/max_pool_3d_scatter_index.h:27` | ✅ |
| 2 | `Gen3DIndexOne` | 同上 `:59` | ✅ |
| 3 | `GenInitial3DHighIndices` | 同上 `:83` | ✅ |
| 4 | `Gen3DHighIndexOne` | 同上 `:120` | ✅ |
| 5 | `GenInitial4DIndices` | 同上 `:144` | ✅ |
| 6 | `Gen4DIndexOne` | 同上 `:190` | ✅ |
| 7 | `GetUbBlockSize` / `GetVRegSize` | `max_pool3d_grad_small_kernel_scatter.h:61,63`<br>`max_pool3d_grad_with_argmax_simd.h:63,65`<br>`pool_grad_common/.../max_pool_grad_with_argmax_base_common.h:54,56` | ❌ 3 份**逐字相同** |
| 8 | `PStart` / `PEnd` | `max_pool3d_grad_small_kernel_scatter.h:126,133`<br>`max_pool3d_grad_with_argmax_simd.h:166,173`<br>`max_pool_grad_with_argmax_base_common.h:65,69` | ❌ 3 份**逐字相同** |
| 9 | `GenInitial1DIndices` / `GenInitial2DIndices` / `Gen2DIndexOne` | `max_pool3d_grad_small_kernel_scatter.h:401,409,456`<br>`max_pool3d_grad_with_argmax_simd.h:308,342,366`<br>`pool_grad_common/.../max_pool_grad_nchw_scatter_common.h:146,154,175` | ❌ 3 份**逐字相同** |

> 注意：`GenInitial3DIndices` / `Gen3DIndexOne` 在 `avg_pool_v2_grad_nchw_kernel.h:196,228`、`avg_pool_v2_grad_nhwc_kernel.h:509,542`、`max_pool_grad_with_argmax_nhwc_kernel_common.h:189,222`、`max_pool_grad_nchw_scatter_common.h:183,215` 存在**同名不同签名**的 2D/NHWC 变体，与公共 3D 版不是同一组，未纳入。

### F. Adaptive AvgPool forward（6 组，全部完成）✅

原始重复位置：`adaptive_avg_pool2d/op_kernel/arch35/adaptive_avg_pool2d_big_kernel.h`、`adaptive_avg_pool2d/op_kernel/arch35/adaptive_pool2d_big_kernel.h`、`adaptive_pool3d_common/op_kernel/arch35/adaptive_avg_pool3d_big_kernel.h`、`adaptive_pool3d_common/op_kernel/arch35/adaptive_pool3d_big_kernel.h`。

| # | 函数 | 当前公共定义 | 调用位置 |
|---:|---|---|---|
| 1 | `StoreOneValue` | `pool_utils/arch35/compute/adaptive_avg_pool_big_kernel_compute.h:43` | `adaptive_avg_pool2d_big_kernel.h:132`、`adaptive_avg_pool3d_big_kernel.h:118` |
| 2 | `LoadOneValue` | 同上 `:69` | `adaptive_avg_pool2d_big_kernel.h:129`、`adaptive_avg_pool3d_big_kernel.h:115` |
| 3 | `LoadXLocalToReg` | 同上 `:86` | 经公共 `ComputeSum` 内部调用 |
| 4 | `UpdateSum` | 同上 `:108` | 经公共 `ComputeSum` 内部调用 |
| 5 | `ComputeSum` | 同上 `:127` | `adaptive_avg_pool2d_big_kernel.h:171,195,212`；`adaptive_avg_pool3d_big_kernel.h:133,152,174,188` |
| 6 | `CopyOut` | `pool_utils/arch35/data_move/adaptive_pool_big_kernel_data_move.h:30` | `adaptive_avg_pool2d_big_kernel.h:270,277`；`adaptive_avg_pool3d_big_kernel.h:248,255`；`adaptive_max_pool3d_big_kernel.h:514,522` |

原重复定义已删除，调用点直接调 `PoolUtils::Compute` / `PoolUtils::DataMove`，无 wrapper / using / 别名，未传 `this`。

**接口改造说明**：
- `ComputeSum` 原为类模板成员 `template <int32_t SPLIT_MODE, typename U>`，公共版改为 `template <typename T, typename U, bool NEED_ACCUMULATE>`，调用点传 `SPLIT_MODE != NO_SPLIT`（编译期常量），语义等价；原未使用形参 `localCurIdx` 已移除。
- `CopyOut` 原依赖成员 `outputUB_` / `yGm_`，改为显式引用参数。

**保留的同名非同组实现**：`adaptive_pool3d_common/.../adaptive_max_pool3d_big_kernel.h:24,44,64` 中的 `StoreOneValue` / `LoadOneValue` / `LoadXLocalToReg` 使用 `__local_mem__` 地址空间与 `Reg::DataCopy*` 指令族（公共版为 `__ubuf__` + `Reg::LoadAlign/StoreAlign`），属不同实现，正当保留。

### G. Adaptive AvgPool Grad kernel（4 组，全部完成）✅

原始重复位置：`adaptive_avg_pool2d_grad/op_kernel/arch35/adaptive_avg_pool2d_grad_big_kernel.h`、`..._nchw_small_kernel.h`、`adaptive_avg_pool3d_grad/op_kernel/arch35/adaptive_avg_pool3d_grad_ncdhw_big_kernel.h`、`..._ncdhw_small_kernel.h`。

| # | 函数 | 当前公共定义 | 调用位置 |
|---:|---|---|---|
| 1 | `DoGradRegAdds` | `pool_utils/arch35/compute/adaptive_avg_pool_grad_compute.h:30` | 2D grad big kernel 6 处、3D grad big kernel 10 处 |
| 2 | `GatherCopyGradUb2Reg` | `pool_utils/arch35/data_move/adaptive_avg_pool_grad_data_move.h:40` | 2D 5 处、3D 9 处 |
| 3 | `ScatterCopyGradReg2Ub` | 同上 `:63` | 2D 5 处、3D 9 处 |
| 4 | `TransInput` | 同上 `:87` | `adaptive_avg_pool2d_grad_nchw_small_kernel.h:582`、`adaptive_avg_pool3d_grad_ncdhw_small_kernel.h:581` |

**接口改造说明**：
- `castTraitI64I32` 在公共头中以 `ADAPTIVE_GRAD_CAST_I64I32` 落地（`adaptive_avg_pool_grad_data_move.h:27`）。算子侧原 `castTraitI64I32` 常量未删除，现已无使用点，属**遗留死常量**（见 TODO P2-4）。
- `TransInput` 原调用 `this->TransposeB32/TransposeB16` 类成员，为解除 `this` 依赖，额外收编了这两个转置函数（见 J 组备注）；`PIPE_V_S()` 的三行 V_S 同步已内联进公共 `TransInput`，算子侧 `PIPE_V_S` 保留（其他调用点仍在用）。

### H. PoolGrad Common（5 组，全部未完成）

| # | 函数 | 重复位置 | 状态 |
|---:|---|---|:--:|
| 1 | `singleLineProcessVF` | `avg_pool_v2_grad_nchw_kernel.h:544`<br>`pool_grad_common/.../max_pool_grad_nchw_scatter_common.h:604`<br>`pool_grad_common/.../max_pool_grad_nchw_backward_base.h:288`<br>`max_pool3d_grad_small_kernel_impl_scatter.h:36`<br>`max_pool3d_grad_with_argmax_simd_impl.h:90` | ❌ 5 份近似实现 |
| 2 | `multipleLineProcessVF1` | `avg_pool_v2_grad_nchw_kernel.h:681`<br>`max_pool_grad_nchw_scatter_common.h:695` | ❌ |
| 3 | `multipleLineProcessVF2` | `avg_pool_v2_grad_nchw_kernel.h:973`<br>`max_pool_grad_nchw_scatter_common.h:836`<br>`max_pool_grad_nchw_backward_base.h:578`<br>`max_pool3d_grad_small_kernel_impl_scatter.h:1023`<br>`max_pool3d_grad_with_argmax_simd_impl.h:686` | ❌ 5 份近似实现 |
| 4 | `multipleLineProcessVF2Int64` | `avg_pool_v2_grad_nchw_kernel.h:325`<br>`max_pool_grad_nchw_scatter_common.h:1012` | ❌ |
| 5 | `ProcessNoArgmaxBlock` / `ProcessPerLoop` | `max_pool3d_grad_with_argmax_simd_impl.h:67,78`<br>`max_pool3d_grad_with_argmax_simd_full_load.h:381,392`<br>`max_pool_grad_with_argmax_nhwc_kernel_common.h:457`<br>`max_pool_grad_nchw_scatter_common.h:501`<br>`max_pool_grad_with_argmax_nhwc_{merge_hwc,bigc,merge_hwc_int64,merge_wc}_kernel_common.h` | ❌ 多份**逐字相同** |

### I. Pool3D Common 内部 Pad / 非 Pad（4 组，全部未完成）

均在 `pooling/pool_3d_common/op_kernel/arch35/` 内部，Pad 版与非 Pad 版重复。

| # | 函数 | 非 Pad | Pad | 状态 |
|---:|---|---|---|:--:|
| 1 | `CopyMaxOut`(ncdhw small) | `pool_3d_ncdhw_small_kernel.h:398` | `pool_3d_ncdhw_small_kernel_pad.h:438` | ❌ **逐字相同** |
| 2 | `CopyMaxOut`(ndhwc small) | `pool_3d_ndhwc_small_kernel.h:304` | `pool_3d_ndhwc_small_kernel_pad.h:440` | ❌ **逐字相同** |
| 3 | `CopyOutMultiChannels`(big channel) | `pool_3d_ndhwc_big_channel.h:198` | `pool_3d_ndhwc_big_channel_pad.h:246` | ❌ **逐字相同** |
| 4 | `GenGatherIndex`(ndhwc small) | `pool_3d_ndhwc_small_kernel.h:319` | `pool_3d_ndhwc_small_kernel_pad.h:456` | ❌ **逐字相同** |

> `CopyInMultiChannels`（`pool_3d_ndhwc_big_channel.h:151` vs `_pad.h:198`）与 `GenGatherIndex`（ncdhw 版）实现存在实质差异，未计入本组。

### J. Adaptive Pool3D parallel pool（3 组，全部完成）✅

原始重复位置：`adaptive_pool3d_common/op_kernel/arch35/adaptive_avg_pool3d_parall_pool.h` 与 `..._max_pool3d_parall_pool.h`。

| # | 函数 | 当前公共定义 | 调用位置 |
|---:|---|---|---|
| 1 | `CalInputBlockPara` | `pool_utils/arch35/compute/adaptive_pool3d_parall_pool_compute.h:32` | `adaptive_avg_pool3d_parall_pool.h:472,497`；`adaptive_max_pool3d_parall_pool.h:483,510` |
| 2 | `CopyInput` | `pool_utils/arch35/data_move/adaptive_pool3d_parall_pool_data_move.h:31` | `adaptive_avg_pool3d_parall_pool.h:473,498`；`adaptive_max_pool3d_parall_pool.h:504,511` |
| 3 | `TransposeB16` | `pool_utils/arch35/data_move/adaptive_pool_transpose_data_move.h:34` | `adaptive_avg_pool3d_parall_pool.h:165`；`adaptive_max_pool3d_parall_pool.h:148,405`；两个 grad small kernel（`:530` / `:528`） |

**超出原 16 组清单的额外收编（需求方确认后执行）**：
- `TransposeB32` → `pool_utils/arch35/data_move/adaptive_pool_transpose_data_move.h:86`。原 4 处实现（2 个 parall pool + 2 个 grad small kernel）已全部删除并指向公共实现。
- 语义合并点：parall pool 原实现 `dstRepStride` 用 `sizeof(int32_t)`，grad small kernel 用 `sizeof(I)`；公共版统一为 `sizeof(I)`。现有全部实例化类型均为 4 字节（`float` / `int32_t`），数值等价。
- 写法归一：grad small kernel 原用 `reinterpret_cast<uint64_t>(...GetPhyAddr())`，parall pool 用 `static_cast`；公共版统一为 `static_cast`。**此项未经编译验证**（见 TODO P0-1）。
- `CalInputBlockPara` 公共版对 tiling 结构与 `BlockSplitParam` 做模板化（`template <typename TilingT, typename BlockSplitParamT>`），避免 `pool_utils` 反向依赖算子侧 tiling 头。
- `TransposeB16` / `TransposeB32` 公共版将 `transPoseAlign` 改为由 `ubBlockSize / sizeof(T)` 内部计算，消除了 `TransposeB32<int32_t>` 在 `T=half` 时误用 `ubAlignNum_` 的隐患。

**未收编项**：两个 parall pool 各自的 `TransInput`（签名不同：avg 为 `(di,hi,wi)`，max 为 `(ncNum,di,hi,wi)` 且使用不同队列）与 `TransOut`（实现实质不同），不属于本组 3 个目标。

### K. AdaptiveMaxPool3DGrad normal kernel（3 组，全部完成）✅

原始重复位置：`adaptive_max_pool3d_grad/op_kernel/adaptive_max_pool3d_grad_normal.h` 与 `max_pool3d_grad_with_argmax/op_kernel/max_pool3d_grad_with_argmax_normal.h`。

| # | 函数 | 当前公共定义 | 调用位置 |
|---:|---|---|---|
| 1 | `CopyInWorkspace` | `pool_utils/op_kernel/compute/max_pool3d_grad_normal_common.h:30` | `adaptive_max_pool3d_grad_normal.h:545`；`max_pool3d_grad_with_argmax_normal.h:739` |
| 2 | `ComputeCast` | 同上 `:51` | `adaptive_max_pool3d_grad_normal.h:547`；`max_pool3d_grad_with_argmax_normal.h:741` |
| 3 | `CopyOutCast` | 同上 `:69` | `adaptive_max_pool3d_grad_normal.h:548`；`max_pool3d_grad_with_argmax_normal.h:742` |

按要求该组公共头**未放入 arch35 目录**，路径为 `pooling/pool_utils/op_kernel/compute/`。

**遗留的第三、四份拷贝（非本组目标文件）**：
- `pool_3d_common/op_kernel/arch22/max_pool3d_grad_scatter_overlap_unified.h:147,162,177`
- `avg_pool3_d_grad/op_kernel/avg_pool3_d_grad_utils.h:479,495,509` 🚫（禁止目录）

### L. MaxPoolV3 与 Pool3D Common 的 CopyMaxOut（1 组，未完成）❌

| 位置 | 说明 |
|---|---|
| `max_pool_v3/op_kernel/arch35/max_pool_v3_small_kernel_pad.h:187` | 私有成员，未使用公共实现 |
| `pool_3d_common/op_kernel/arch35/pool_3d_ncdhw_small_kernel.h:398` | 与下行**逐字相同** |
| `pool_3d_common/op_kernel/arch35/pool_3d_ncdhw_small_kernel_pad.h:438` | 同上 |
| `pool_3d_common/op_kernel/arch35/pool_3d_ksize_one_kernel.h:161` | 同族实现 |
| `pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_small_kernel.h:304` / `_pad.h:440` | 同族实现 |
| `pool_3d_common/op_kernel/arch35/pool_3d_big_kernel_ndhwc.h:347` | 与 `max_pool_v3_nhwc_big_kernel.h:267` **逐字相同** |

公共实现已存在（`pool_utils/.../pool_2d_nchw_small_kernel_data_move.h:29`），但 Pool3D Common 侧与 MaxPoolV3 Pad 侧均未接入。与 A-23 为同一批实现，见第 2.1 节口径说明。

### M. kernel 侧 CeilDiv（1 组，未完成）❌

| 位置 | 实现 | 状态 |
|---|---|:--:|
| `max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_no_expand_indices.h:26` | `uint64_t CeilDiv(uint64_t x, uint64_t y)` | ❌ 与下行**逐字相同** |
| `pool_3d_common/op_kernel/arch22/max_pool3d_grad_common.h:47` | `uint64_t CeilDiv(uint64_t x, uint64_t y)` | ❌ |
| `avg_pool3_d/op_kernel/avg_pool3d_common.h:37` 🚫 | `int64_t CeilDiv(uint64_t a, uint64_t b)` | 🚫 禁止目录，且返回类型不同 |
| `avg_pool3_d_grad/op_kernel/avg_pool3_d_grad_utils.h:30` 🚫 | `uint64_t CeilDiv(uint64_t x, uint64_t y)` | 🚫 禁止目录 |

可整改范围内有 2 份逐字相同的定义，尚无单一公共实现。

---

## 5. 公共头文件清单及依赖关系

`pool_utils` 共 23 个公共头，其中 8 个为本轮新增（标 🆕）。

### 5.1 清单与对外接口

| 头文件（相对 `pooling/pool_utils/op_kernel/`） | 命名空间 | 对外接口 |
|---|---|---|
| `arch35/compute/max_pool_negative_value.h` | `PoolUtils::Compute` | `DuplicateNegInfReg` `DuplicateNegInfRegVF` |
| `arch35/compute/max_pool_with_argmax_nhwc_big_c_compute.h` | `PoolUtils::Compute` | `ScalarCompute` `FillPadNegVF` |
| `arch35/compute/pool_fast_div.h` | `PoolUtils::Compute` | `FastDivImpl` |
| 🆕 `arch35/compute/adaptive_avg_pool_big_kernel_compute.h` | `PoolUtils::Compute` | `StoreOneValue` `LoadOneValue` `LoadXLocalToReg` `UpdateSum` `ComputeSum` |
| 🆕 `arch35/compute/adaptive_avg_pool_grad_compute.h` | `PoolUtils::Compute` | `DoGradRegAdds` |
| 🆕 `arch35/compute/adaptive_pool3d_parall_pool_compute.h` | `PoolUtils::Compute` | `CalInputBlockPara` |
| `arch35/data_move/max_pool_with_argmax_data_move.h` | `PoolUtils::DataMove` | `MaxPoolWithArgmaxCopyInParams` `MaxPoolWithArgmaxCopyOutParams` `CopyIn` `CopyOut` `CopyResultToUb` |
| `arch35/data_move/pool_2d_multi_channel_data_move.h` | `PoolUtils::DataMove` | `MultiChannelCopyParams` `MultiChannelCopyOutParams` `CopyInMultiChannels` `CopyOutMultiChannels` |
| `arch35/data_move/pool_2d_nchw_small_kernel_data_move.h` | `PoolUtils::DataMove`(+`NoPad`/`Pad`) | `CopyMaxOut` `NoPad::CopyInMultiRows` `Pad::CopyInMultiRows` |
| `arch35/data_move/pool_2d_nhwc_small_kernel_data_move.h` | `PoolUtils::DataMove`(+`NoPad`/`Pad`) | `CopyMaxOut` `NoPad::CopyInMultiRows` `Pad::CopyInMultiRows` |
| `arch35/data_move/pool_2d_row_data_move.h` | `PoolUtils::DataMove`(+`BigKernel`/`SmallKernel`) | `CopyInSingleRow` `BigKernel::CopyInMultiRows` `SmallKernel::CopyInMultiRowsCompact` `SmallKernel::CopyInMultiRowsSparse` |
| `arch35/data_move/pool_big_kernel_result_data_move.h` | `PoolUtils::DataMove::BigKernel` | `CopyResultToUb` |
| 🆕 `arch35/data_move/adaptive_avg_pool_grad_data_move.h` | `PoolUtils::DataMove` | `GatherCopyGradUb2Reg` `ScatterCopyGradReg2Ub` `TransInput` |
| 🆕 `arch35/data_move/adaptive_pool3d_parall_pool_data_move.h` | `PoolUtils::DataMove` | `CopyInput` |
| 🆕 `arch35/data_move/adaptive_pool_big_kernel_data_move.h` | `PoolUtils::DataMove` | `CopyOut` |
| 🆕 `arch35/data_move/adaptive_pool_transpose_data_move.h` | `PoolUtils::DataMove` | `TransposeB16` `TransposeB32` |
| `arch35/index/max_pool_3d_gather_index.h` | `PoolUtils::Index` | `CalGatterIndex2D/3D/4D` |
| `arch35/index/max_pool_3d_scatter_index.h` | `PoolUtils::Index` | `GenInitial3DIndices` `Gen3DIndexOne` `GenInitial3DHighIndices` `Gen3DHighIndexOne` `GenInitial4DIndices` `Gen4DIndexOne` |
| `arch35/index/max_pool_with_argmax_index.h` | `PoolUtils::Index` | `GenGatterIndex2D/2DVF/3D/3DVF/4D` |
| `arch35/index/pool_2d_gather_scatter_index.h` | `PoolUtils::Index` | `VciTypeGet` `GenGatherIndexMultiBatch/MultiRow/SingleRow/SingleKernel` `GenScatterIndex` `NHWCGenScatterIndex` `NHWCGenGatherIndexSingleRow/MultiRow/MultiBatch` |
| `arch35/index/pool_2d_nchw_small_kernel_index.h` | `PoolUtils::Index` | `GenGatherIndex`（NCHW 分派） |
| `arch35/index/pool_2d_nhwc_small_kernel_index.h` | `PoolUtils::Index` | `GenGatherIndex`（NHWC 分派） |
| 🆕 `compute/max_pool3d_grad_normal_common.h` | `PoolUtils::Compute` | `CopyInWorkspace` `ComputeCast` `CopyOutCast` |

### 5.2 依赖关系

**pool_utils 内部依赖（3 条，均为同层公共头）**

```
arch35/compute/max_pool_with_argmax_nhwc_big_c_compute.h
    └── arch35/compute/max_pool_negative_value.h
arch35/index/pool_2d_nchw_small_kernel_index.h
    └── arch35/index/pool_2d_gather_scatter_index.h
arch35/index/pool_2d_nhwc_small_kernel_index.h
    └── arch35/index/pool_2d_gather_scatter_index.h
arch35/data_move/adaptive_avg_pool_grad_data_move.h
    └── arch35/data_move/adaptive_pool_transpose_data_move.h
```

**pool_utils 对外依赖**

| 依赖 | 使用方 | 性质 |
|---|---|---|
| `kernel_operator.h` | 全部 23 个 | 平台头，正常 |
| `<cstdint>` / `<type_traits>` | 多数 | 标准库，正常 |
| `op_kernel/platform_util.h` | 5 个 | 仓库公共头，正常 |
| `op_kernel/math_util.h` | 2 个 | 仓库公共头，正常 |
| `"../inc/platform.h"` | `max_pool_with_argmax_nhwc_big_c_compute.h`、`adaptive_avg_pool_big_kernel_compute.h` | ⚠️ 相对路径，见下 |
| `"../inc/kernel_utils.h"` | `adaptive_avg_pool_big_kernel_compute.h`、`adaptive_pool3d_parall_pool_compute.h`、`adaptive_pool3d_parall_pool_data_move.h` | ⚠️ 同上 |

⚠️ **风险**：`"../inc/platform.h"` 相对于 pool_utils 自身目录解析为 `pool_utils/op_kernel/arch35/inc/platform.h`，该路径**不存在**；实际依赖编译期 `-I` 搜索路径回退到 `common/inc/op_kernel/platform.h`。这使公共头隐式依赖使用方的包含路径布局。该写法在基线提交中已存在（`max_pool_with_argmax_nhwc_big_c_compute.h:21`），本轮新增头沿用同一约定。详见 TODO P1-1。

**反向依赖检查（公共头是否依赖具体算子）**

| 目录 | 结论 |
|---|---|
| `pool_utils/op_kernel/**` | ✅ **无**反向依赖，不包含任何算子目录头 |
| `pool_3d_common/op_kernel/**` | ✅ 无 |
| `adaptive_pool3d_common/op_kernel/**` | ✅ 无 |
| `pool_grad_common/op_kernel/**` | ❌ **存在反向依赖**（见下） |

```
pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_nchw_big_kernel.h:20
    #include "../max_pool_with_argmax_v3/arch35/max_pool_with_argmax_v3_base.h"
pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_nchw_small_kernel.h:19
    #include "../max_pool_with_argmax_v3/arch35/max_pool_with_argmax_v3_base.h"
```

公共目录 `pool_grad_common` 反向依赖具体算子 `max_pool_with_argmax_v3`。且 `max_pool_with_argmax_v3_base.h` 中的 `DupBufferNegInfCommon`、`CopyToCalcBuffer2DCommon`、`ConvertIndexWithoutPadAlignCommon` 等函数**位于全局命名空间**（该文件无 namespace 包裹），进一步放大耦合。详见 TODO P0-3。

### 5.3 构建接入

`cmake/gen_ops_info.cmake` 中已接入（基线提交引入）：

```cmake
COMMAND ${CMAKE_COMMAND} -E copy_directory ${PROJECT_SOURCE_DIR}/pooling/pool_utils/op_kernel
        ${CMAKE_BINARY_DIR}/tbe/ascendc/common/pool_utils
install(DIRECTORY ${CMAKE_BINARY_DIR}/tbe/ascendc/common/pool_utils/
        DESTINATION ${IMPL_INSTALL_DIR}/common/pool_utils)
```

`pool_utils` 为纯头文件目录，无 `CMakeLists.txt`（无 `op_host`），与 `pooling/CMakeLists.txt` 的遍历逻辑兼容。本轮新增的 `compute/max_pool3d_grad_normal_common.h`（非 arch35）位于被拷贝目录树内，无需额外配置。

---

## 6. 异名同实现检查结果

### 6.1 重点检查项：`DuplicateNegInfReg` / `SetNegInfReg` / `DuplicateNegInfRegVF`

| 函数 | 属性 | 基线状态 | 当前状态 |
|---|---|---|---|
| `DuplicateNegInfReg` | `__aicore__` | 与 `SetNegInfReg` 逐字相同，并存 | ✅ 唯一实现，`max_pool_negative_value.h:28` |
| `SetNegInfReg` | `__aicore__` | 同上 | ✅ **已删除**，4 处调用点改名 |
| `DuplicateNegInfRegVF` | `__simd_callee__` | 独立 | ✅ 保留独立，**未**与 `__aicore__` 版强制合并 |

基线时该组按要求应判定为**部分完成**（两份逐字相同的 `__aicore__` 实现并存）。本轮已整改：

- 删除 `pool_utils/.../compute/max_pool_negative_value.h` 中的 `SetNegInfReg`
- 调用点改名 4 处：`max_pool3d_grad_small_kernel_impl_gather.h:98,448`、`max_pool3d_with_argmax_v2_gather.h:316,872`
- 额外清除**第三份同实现拷贝** `pool_3d_common/op_kernel/arch35/pool_big_kernel_utils.h:122`（原仅在同文件 `DuplicateNegInf` 内使用），改为调用公共实现

当前 `DuplicateNegInfReg` 全仓 **1 份定义、13 处调用点**。

### 6.2 其他异名同实现发现

| 严重度 | 发现 | 位置 |
|---|---|---|
| **P0** | `CalGatterIndex2D/3D/4D` 与 `GenGatterIndex2D/3D/4D` **仅函数名与局部变量名不同**（`segScalarReg` vs `segmentScalarReg`），签名、模板、属性、实现完全一致。二者**同处 `PoolUtils::Index` 命名空间**，分别位于两个公共头 | `pool_utils/.../index/max_pool_3d_gather_index.h:25,42,69`<br>`pool_utils/.../index/max_pool_with_argmax_index.h:26,62,116` |
| P1 | `DhwGenInitial2DIndices` 与 `GenInitial2DIndices`、`DhwGen2DIndexOne` 与 `Gen2DIndexOne` 在同一文件内逐字相同 | `max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_small_kernel_scatter.h:409/426`、`448/456` |
| P1 | 同名对在 `max_pool3d_grad_with_argmax_simd.h` 中退化为**纯转发 wrapper** | `max_pool3d_grad_with_argmax_simd.h:359-363`、`374-377` |
| P2 | `DuplicateLowestReg` 与 `DuplicateNegInfReg` 结构同形但常量不同（最小有限值 vs `-inf`），**语义不同，正当分离** | `max_pool_with_argmax/op_kernel/arch35/max_pool_with_argmax_base.h:28` |
| P2 | `FastDivImplVF`（`__simd_callee__`）与 `FastDivImpl`（`__aicore__`）属性不同，**正当分离** | `max_pool_grad_nchw_scatter_common.h:1388` vs `pool_fast_div.h:26` |

### 6.3 全量同实现扫描

以“忽略函数名、类限定名后函数体归一化文本完全相同”为判据，对 `pooling/**/op_kernel`（排除 `tests`）扫描结果：

| 指标 | 基线 `66bd531b` | 当前 `615fc227` | 变化 |
|---|---:|---:|---:|
| 跨文件相同函数体对数（含禁止目录） | 180 | 164 | −16 |
| 其中涉及禁止目录 | 27 | 25 | −2 |
| **可整改范围内对数** | **153** | **139** | **−14** |
| 涉及的不同函数名 | 69 | 55 | −14 |

当前仍有重复的 55 个函数名：

```
BaseCompute, CeilValue, Compute, ComputeDivisor, ComputeDivisorCommon, CopyIn,
CopyInSingleRow, CopyMaxOut, CopyOutMultiChannels, CycleUpdate, DupBufferNegInf,
DuplicateNegInf, Gen2DIndexOne, Gen3DIndexOne, GenDivisor, GenGatherIndex,
GenInitial1DIndices, GenInitial2DIndices, GenT2Mask, GetConCurrentInput,
GetDtypeMinValue, GetLocalTensor, GetVRegSize, GradientAcc, Init, InitDivisor,
InitOutputBuffer, InitStoreOutBuffer, LoadIndex, LoadOneElement, PEnd, PIPE_S_V,
PIPE_V_S, PStart, Padding, ParseTilingData, Process, ProcessNoArgmaxBlock,
ProcessPerLoop, ReduceMaxWithIndex, ReleaseEventID, RestoreIndex, RoundDownBlock,
RoundUpBlock, StoreElement, StoreOneElement, TransposeBack, dhwContinueProcess,
dhwCopyInput, hwContinueProcess, hwCopyInput, isnan, kernelRealIndex,
wContinueProcess, wCopyInput
```

> 其中 `Init` / `Process` / `Compute` / `ParseTilingData` 等为各 kernel 类的入口方法，重复属结构性同形，不建议强行合并。

---

## 7. 未完成项 TODO

### P0（阻断 / 高风险，建议立即处理）

| 编号 | 问题 | 位置 | 说明 |
|---|---|---|---|
| P0-1 | **本轮 3 次收编全部未经编译验证** | 全部改动 | 风险集中在：`TransposeB32` 的 `sizeof(int32_t)`→`sizeof(I)` 与 `reinterpret_cast`→`static_cast` 归一；`TransInput` 队列深度模板参 `int32_t BUFFER_DEPTH`；公共头 `"../inc/*.h"` 相对包含。需编译 AdaptiveAvgPool2D/3D、AdaptiveAvgPool2DGrad/3DGrad、AdaptiveMaxPool3D/3DGrad、MaxPool3DGradWithArgmax 的 kernel + tiling |
| P0-2 | **悬空 `using` 声明**：`Pool3D::FastDivImpl` 已随基线收编迁移至 `PoolUtils::Compute::FastDivImpl`，namespace `Pool3D` 中已无该名字，但 3 处 `using` 仍引用它 | `max_pool3d_grad_with_argmax_simd.h:27`<br>`max_pool_with_argmax_v3_base.h:28`<br>`max_pool_grad_nchw_scatter_common.h:27` | 引用不存在成员的 using 声明为 ill-formed，疑似编译期错误；同时违反“不得保留 using / 别名” |
| P0-3 | **公共目录反向依赖具体算子** | `pool_grad_common/.../max_pool_grad_nchw_big_kernel.h:20`<br>`pool_grad_common/.../max_pool_grad_nchw_small_kernel.h:19` | `#include "../max_pool_with_argmax_v3/..."`。应将 `DupBufferNegInfCommon` / `CopyToCalcBuffer2DCommon` / `ConvertIndexWithoutPadAlign*Common` 下沉到 `pool_utils`，并为其加 namespace（当前位于全局命名空间） |
| P0-4 | **公共头内异名同实现**：`CalGatterIndex2D/3D/4D` 与 `GenGatterIndex2D/3D/4D` 同命名空间、同签名、同实现 | `max_pool_3d_gather_index.h:25,42,69`<br>`max_pool_with_argmax_index.h:26,62,116` | 收编自身引入的重复，应合并为一组并删除另一个头（或改为包含转发） |
| P0-5 | **残留 wrapper / 转发函数** | `max_pool_grad_nchw_small_kernel.h:641`（`DupBufferNegInf`，函数体仅 `:644` 一行转发）<br>`:648`（`CopyToCalcBuffer`，函数体仅 `:653` 一处转发） | 函数体仅转发调用，违反“不得保留 wrapper、转发函数” |

### P1（功能正确但违反收编规范）

| 编号 | 问题 | 位置 | 建议 |
|---|---|---|---|
| P1-1 | 公共头使用 `"../inc/platform.h"` / `"../inc/kernel_utils.h"` 相对包含，在 pool_utils 自身目录下不可解析 | `max_pool_with_argmax_nhwc_big_c_compute.h:21`<br>`adaptive_avg_pool_big_kernel_compute.h:21,22`<br>`adaptive_pool3d_parall_pool_compute.h:21`<br>`adaptive_pool3d_parall_pool_data_move.h:21` | 改为 `op_kernel/platform_util.h` / `op_kernel/math_util.h` 等绝对形式，或统一 include 根 |
| P1-2 | `VciTypeGet` 6 份定义 | 见 B-1 | 收敛到 `pool_2d_gather_scatter_index.h:29`；`pool_3d_common.h:152` 为死代码可直接删 |
| P1-3 | `LoadIndex` / `StoreElement` / `ComputeDivisorCommon` 逐字相同 | 见 B-3、B-4、B-10 | 直接合并，零语义风险 |
| P1-4 | D 组 11 个函数完全未收编 | 见第 4 节 D 表 | AdaptiveMaxPool3D 与 MaxPool3DWithArgmaxV2 big-pool 函数体一致；`max_pool_with_argmax_v3_big_kernel_mul_core.h` 还有第三份 |
| P1-5 | E-7/E-8/E-9 三组共 7 个函数 3 份逐字相同 | 见第 4 节 E 表 | `GetUbBlockSize` `GetVRegSize` `PStart` `PEnd` `GenInitial1DIndices` `GenInitial2DIndices` `Gen2DIndexOne` |
| P1-6 | I 组 4 个函数 Pad/非 Pad 版逐字相同 | 见第 4 节 I 表 | 同一目录内部重复，收编成本最低 |
| P1-7 | `DhwGenInitial2DIndices` / `DhwGen2DIndexOne` 为纯转发 wrapper | `max_pool3d_grad_with_argmax_simd.h:359,374` | 基线已存在，非本轮引入 |
| P1-8 | kernel 侧 `CeilDiv` 2 份逐字相同（可整改范围内） | 见第 4 节 M 表 | 建议落到 `pool_utils` |
| P1-9 | `pool_grad_common` 内多处 `using XxxNameSpace::Yyy` 别名 | `max_pool_grad_nchw_small_kernel.h:26-30` | 违反“不得保留 using、别名” |

### P2（清理项）

| 编号 | 问题 | 位置 |
|---|---|---|
| P2-1 | H 组 5 个 VF 处理函数在 5 个文件间近似重复 | 见第 4 节 H 表 |
| P2-2 | B 组 11 个 AvgPool/MaxPool 计算函数在 `avg_pool_common.h` / `max_pool_v3_common.h` / `pool_3d_common.h` 间近似重复，需先统一 `OP_TYPE` / dilation 参数化 | 见第 4 节 B 表 |
| P2-3 | `max_pool_with_argmax_base.h` 仅剩 `DuplicateLowestReg` 一个函数，但包含了两个未使用的 pool_utils 头 | `max_pool_with_argmax/op_kernel/arch35/max_pool_with_argmax_base.h:22,23` |
| P2-4 | `castTraitI64I32` 在两个 grad big kernel 中已无使用点（本轮收编后），成为死常量 | `adaptive_avg_pool2d_grad_big_kernel.h:75`<br>`adaptive_avg_pool3d_grad_ncdhw_big_kernel.h:81` |
| P2-5 | `BlockSplitParam` / `TRANS_ADDR_LEN` / `TRANS_LEN_B32` 在同一 `AdaptivePool3d` 命名空间下被两个头各定义一次，二者不可同时包含 | `adaptive_avg_pool3d_parall_pool.h:33`<br>`adaptive_max_pool3d_parall_pool.h:32` |
| P2-6 | `max_pool_v3_small_kernel_pad.h:191-192` 存在收编遗留的未使用局部变量 `elemNum` / `channelStride` | 同左 |

**TODO 总数：20 项**（P0 = 5，P1 = 9，P2 = 6）

---

## 8. 结论

**全部 kernel 收编未完成。**

- 95（口径 96）组 kernel 目标中：**完成 54 组、部分完成 3 组、未完成 39 组、无法确认 0 组**。
- 完成度约 **56%**（54/96）。类目 A、C、E 由基线提交完成主体，类目 F、G、J、K 由本轮完成。
- 类目 B、D、H、I、L、M 共 **36 组完全未启动**，其中 D（11 组）、I（4 组）、E-7/8/9、L、M 属于函数体逐字相同、收编成本最低的部分。
- 可整改范围内仍有 **139 对跨文件完全相同的函数体**，涉及 55 个函数名。
- 存在 **5 项 P0 级问题**，其中 P0-2（悬空 `using Pool3D::FastDivImpl`）与 P0-1（全部改动未编译验证）需在合入前排除。
- 两组 Host 函数与三组涉及禁止目录的函数均已按要求**范围外保留**，`pooling/avg_pool3_d/**` 与 `pooling/avg_pool3_d_grad/**` **零改动**。

### 建议下一步

1. 先修 P0-2（悬空 using），再对 7 个受影响算子做一次完整 kernel + tiling 编译，闭合 P0-1。
2. 优先收编 I 组（同目录内部）与 E-7/8/9、L、M（逐字相同），投入产出比最高。
3. P0-3、P0-4、P0-5 属于收编动作自身引入或遗留的结构问题，建议与下一批收编合并处理。

---

## 9. 审计方法与局限

**方法**

1. 以正则提取 `pooling/**/op_kernel/**/*.h` 中所有 `__aicore__` / `__simd_callee__` 函数定义（排除纯声明与 `tests` 目录）。
2. 通过花括号配对提取函数体，去除注释与空白后归一化，做跨文件两两比对，识别“逐字相同”。
3. 对同名不同体的分组，逐对人工 diff 判断差异性质（超集 / 特例 / 泛化 / 实质不同）。
4. 逐个函数核验：原重复定义是否删除、公共实现是否唯一、调用点是否直接调用、是否存在 wrapper / using / 别名、是否传入 `this` 或整个类对象、公共头是否反向依赖具体算子。

**局限**

1. **原 100 组扫描报告不在仓库内**，分组边界为反向重建，与原报告编号可能不一致；类目 A 与 L 存在 1 组重复计数（见 2.1）。
2. **未做编译验证**，所有“完成”结论仅基于静态代码比对。
3. 归一化比对忽略注释与空白，对宏展开后才等价的实现无法识别，可能低估重复量。
4. 模板实例化层面的等价性（如 `sizeof(int32_t)` 与 `sizeof(I)` 在当前所有实例化下等价）依赖人工判断，未做全实例化枚举。

**格式说明**

`git diff --check` 在基线上曾对 4 个以 CRLF 存储的文件报 trailing whitespace（`adaptive_pool2d_big_kernel.h`、`adaptive_pool3d_big_kernel.h`、`adaptive_avg_pool2d_grad_nchw_small_kernel.h`、`adaptive_avg_pool3d_grad_ncdhw_small_kernel.h`）。这是 git 默认将行尾 `\r` 判为空白所致，已确认 `\r` 之前无真实空格。当前提交 `git diff --check` 输出为空。
