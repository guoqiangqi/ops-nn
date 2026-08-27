# 池化 kernel 公共代码整改报告

## 0. 报告性质与前置说明

本报告记录基于 `pooling/pooling_kernel_consolidation_audit.md`（审计报告）执行的整改动作。

* 整改在**任务一 rebase 到 `origin/master` 之后**的代码上进行，全程未切换分支。
* 分支：`池化重构`；rebase 后基线提交 `f02a0775a5`（`origin/master` = `c1b8053d0d`）。
* **未做编译验证**：需求方明确要求跳过编译、UT、精度、性能、pre-commit/pre-push。本报告所有结论均基于静态代码比对与自动化静态检查，**未经编译器确认**。
* `op_host` 零改动；`pooling/avg_pool3_d/**` 与 `pooling/avg_pool3_d_grad/**` 零改动（核验见第 7 节）。

---

## 1. 必须回退的三处公共化（任务二·一）

`PoolUtils::Compute::ScalarCompute`、`PoolUtils::DataMove::CopyIn`、`PoolUtils::DataMove::CopyOut` 已按 `origin/master` 精确回退。

### 1.1 算子侧恢复

| 文件 | 恢复内容 |
|---|---|
| `pooling/max_pool_with_argmax/op_kernel/arch35/max_pool_with_argmax_nhwc_big_c.h` | 恢复 `ScalarCompute(int64_t)` / `CopyIn()` / `CopyOut()` 的**声明 + 定义 + 调用**，与 `origin/master` 逐字一致 |
| `pooling/max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_nhwc_big_c.h` | 同上 |
| `pooling/max_pool_with_argmax/op_kernel/arch35/max_pool_with_argmax_nhwc_small_c.h` | 派生类调用点由 `PoolUtils::…::ScalarCompute/CopyIn/CopyOut` 恢复为 `this->ScalarCompute(loopNum)` / `this->CopyIn()` / `this->CopyOut()` |
| `pooling/max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_nhwc_small_c.h` | 同上 |

核验：`git diff origin/master -- <两个 big_c>` 中已无 `ScalarCompute` / `CopyIn` / `CopyOut` 相关增删行，仅剩 `FillPadNegVF` / `CopyResultToUb` 的收编差异。

### 1.2 公共头清理

| 公共头 | 删除 | 保留 |
|---|---|---|
| `pool_utils/op_kernel/arch35/compute/max_pool_with_argmax_nhwc_big_c_compute.h` | `ScalarCompute` | `FillPadNegVF`（`max_pool_with_argmax(_v3)_nhwc_small_c.h` 仍在用） |
| `pool_utils/op_kernel/arch35/data_move/max_pool_with_argmax_data_move.h` | `CopyIn`、`CopyOut`、**只被这两个函数使用的参数结构** `MaxPoolWithArgmaxCopyInParams` / `MaxPoolWithArgmaxCopyOutParams` | `CopyResultToUb`（两个 big_c 仍在用） |

### 1.3 随之删除/迁移的 include

* `max_pool_with_argmax_data_move.h`：删除 `op_kernel/platform_util.h`（仅 `CopyOut` 用 `Ops::Base::GetUbBlockSize`）。
* 两个 `*_nhwc_big_c.h`：删除 `pool_utils/arch35/compute/max_pool_with_argmax_nhwc_big_c_compute.h`（回退后已无使用点）。
* 两个 `*_nhwc_small_c.h`：**新增**该 compute 头的直接 include（原先经 big_c 传递获得 `FillPadNegVF`）。

未整文件覆盖，其余已完成的收编（`FillPadNegVF`、`CopyResultToUb`、`DuplicateNegInfReg`、`GenGatterIndex*`）全部保留。

---

## 2. 低风险问题整改（任务二·二，11 项）

| # | 要求 | 结论 | 落地位置 |
|---:|---|---|---|
| 1 | `max_pool_v3_small_kernel_pad.h` 残留 `CopyMaxOut` | ✅ 完成 | 删除私有声明 + 定义 + 未使用局部变量 `elemNum`/`channelStride`；调用点改 `PoolUtils::DataMove::CopyMaxOut<T>(maxUBOutput_, maxGm_, …)` |
| 2 | 悬空 `using Pool3D::FastDivImpl` | ✅ 完成 | 删除 4 处 `using`（audit 记 3 处，rebase 后 `max_pool3d_grad_small_kernel_scatter.h` 新增 1 处）；该文件 4 个调用点改为 `PoolUtils::Compute::FastDivImpl` 并补 `pool_fast_div.h` |
| 3 | `CalGatterIndex2D/3D/4D` → `GenGatterIndex2D/3D/4D` | ✅ 完成 | 12 处调用改名；**删除** `pool_utils/.../index/max_pool_3d_gather_index.h`；VF 版 `GenGatterIndex2DVF/3DVF` 保持独立 |
| 4 | 删除纯转发 wrapper | ✅ 完成 | 删除 `DhwGenInitial2DIndices`、`DhwGen2DIndexOne`、`DhwGenInitial2DIndicesFast`、`DoSingleNCNcdhwFastDiv`（`max_pool3d_grad_small_kernel_scatter.h` 与 `max_pool3d_grad_with_argmax_simd.h` 各 4 个），22 处调用点直连 `GenInitial2DIndicesFast` / `Gen2DIndexOne` / `DoSingleNCNchwFastDiv` |
| 5 | `VciTypeGet` 统一 type-trait 头 | ✅ 完成 | 新建 `pool_utils/op_kernel/pool_type_traits.h`（`PoolUtils::TypeTraits`）；删除 **6 份**重复定义（含 `pool_3d_common.h` 死代码），26 处使用点改全限定名 |
| 6 | 收编 `LoadIndex`/`StoreElement`/`ComputeDivisorCommon` | 🟡 部分完成 | `LoadIndex`、`StoreElement` → 新建 `pool_utils/.../data_move/pool_reg_element_data_move.h`（`PoolUtils::DataMove`），31 处调用点改全限定名；**`ComputeDivisorCommon` 未收编**，理由见第 5 节 |
| 7 | 以 `pool_grad_common` 为唯一实现 | 🟡 部分完成 | `GenInitial1DIndices`/`GenInitial2DIndices`/`Gen2DIndexOne` → 新建 `pool_grad_common/op_kernel/arch35/pool_grad_index_common.h`（`PoolGradCommon`），删除 3 份重复实现与 4 条 `using`，26 处调用点改全限定名；`GetUbBlockSize`/`GetVRegSize` 删除 2 份**无任何调用点**的死拷贝，保留 `pool_grad_common` 唯一实现；**`PStart`/`PEnd` 未合并**，理由见第 5 节 |
| 8 | `pool_3d_common` 4 组逐字相同函数 | ✅ 完成 | 见 2.1 |
| 9 | kernel 侧 `CeilDiv` | ✅ 完成 | 复用仓库现有 `ops::CeilDiv`（`common/inc/op_kernel/kernel_utils.h`，含 `b==0` 保护，与原实现逐字等价）；删除 2 份本地定义，27 处调用点改 `ops::CeilDiv<uint64_t>`，无 wrapper |
| 10 | 公共头 `../inc/*.h` 不可独立解析 | ✅ 完成 | `pool_utils` 内 4 处 `../inc/platform.h` / `../inc/kernel_utils.h` 全部替换为仓库现有稳定路径 `op_kernel/platform_util.h` / `op_kernel/math_util.h`；符号相应改 `Ops::Base::GetVRegSize` / `Ops::Base::CeilDiv` / `Ops::Base::CeilAlign` |
| 11 | 删除无使用点的 include / 常量 / 局部变量 | ✅ 完成 | 见 2.2 |

### 2.1 第 8 项落地明细

新建 `pool_utils/op_kernel/arch35/data_move/pool_3d_result_data_move.h`（`PoolUtils::DataMove`）：

| 原分组 | 公共函数 | 原实现（已删除） |
|---|---|---|
| `CopyMaxOut`（NCDHW small，pad/非 pad） | `CopyMaxOutNcdhwSmall` | `pool_3d_ncdhw_small_kernel.h` / `_pad.h` |
| `CopyMaxOut`（NDHWC small，pad/非 pad） | `CopyMaxOutNdhwcSmall` | `pool_3d_ndhwc_small_kernel.h` / `_pad.h` |
| `CopyOutMultiChannels`（NDHWC big channel） | `CopyOutMultiChannelsNdhwc` | `pool_3d_ndhwc_big_channel.h` / `_pad.h` |

新建 `pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_gather_index_common.h`（`Pool3D::GenNdhwcSmallGatherIndex`）承接第 4 组 `GenGatherIndex`（NDHWC small，pad/非 pad）。该分派入口依赖 `GatherIndexImpl` 与 `Pool3D::GATHER_*` 常量，放在 `pool_3d_common` 可避免 `pool_utils` 反向依赖算子侧常量。

> NCDHW 版 `GenGatherIndex` 的 pad 与非 pad 分派模式不同（`1/2/3/4` vs `2/3/4/5`），**不属于**本组，未合并。

类成员依赖已全部改为显式参数（`maxUBOutput_` / `maxGm_` 以引用传入），未传 `this` 或整个类对象。

### 2.2 第 11 项落地明细

| 类型 | 位置 | 处理 |
|---|---|---|
| 死常量 `castTraitI64I32` | `adaptive_avg_pool2d_grad_big_kernel.h`、`adaptive_avg_pool3d_grad_ncdhw_big_kernel.h`（audit P2-4） | 删除 |
| 未使用局部变量 `elemNum` / `channelStride` | `max_pool_v3_small_kernel_pad.h`（audit P2-6） | 随 `CopyMaxOut` 收编一并删除 |
| 死 include | `max_pool_with_argmax_base.h` 的 `max_pool_with_argmax_index.h` + `max_pool_negative_value.h`（audit P2-3） | 删除；`max_pool_with_argmax_index.h` 下移到真正使用者 `max_pool_with_argmax_nhwc_small_c.h` |
| 死 include | `max_pool_with_argmax_v3_base.h` 的 `max_pool_with_argmax_index.h` | 删除；下移到 `..._v3_gather_kernel.h`、`..._v3_nhwc_small_c.h` |
| 死 include | `pool_grad_common/max_pool_grad_nchw_big_kernel.h` 对 `max_pool_with_argmax_v3_base.h` 的反向 include（该文件未使用其中任何符号） | 删除 |
| 死 `GetUbBlockSize`/`GetVRegSize` | `max_pool3d_grad_small_kernel_scatter.h`、`max_pool3d_grad_with_argmax_simd.h`（全仓 0 调用点） | 删除 |
| 死 `VciTypeGet` | `pool_3d_common.h:152` | 删除 |
| 死 `StoreElement` | `pool_3d_common.h`（全仓 0 调用点） | 随收编删除 |

---

## 3. 解除公共目录反向依赖（任务二·三）

### 3.1 下沉的 helper

`max_pool_with_argmax_v3_base.h` 中原本位于**全局命名空间**的 6 个 helper 全部下沉到 `pool_utils` 并加入明确 namespace：

| 原全局函数 | 新位置 | 新命名空间 |
|---|---|---|
| `DupBufferNegInfCommon` | `pool_utils/.../compute/max_pool_negative_value.h` | `PoolUtils::Compute` |
| `CopyToCalcBuffer2DCommon` | `pool_utils/.../data_move/pool_calc_buffer_data_move.h`（新建） | `PoolUtils::DataMove` |
| `CopyToCalcBuffer3DCommon` | 同上 | `PoolUtils::DataMove` |
| `ConvertIndexWithoutPadAlignCommon` | `pool_utils/.../index/pool_index_without_pad_align.h`（新建） | `PoolUtils::Index` |
| `ConvertIndexWithoutPadAlignNcCommon` | 同上 | `PoolUtils::Index` |
| `ConvertIndexWithoutPadAlignCommonFastDiv` | 同上 | `PoolUtils::Index` |
| `ConvertIndexWithoutPadAlignNcCommonFastDiv` | 同上 | `PoolUtils::Index` |

`max_pool_with_argmax_v3_base.h` 收缩为纯 include 聚合头（保留 `platform.h` / `pool_3d_common.h` / `max_pool_negative_value.h` / `pool_fast_div.h`），不再持有任何全局函数。

### 3.2 反向 include 删除

```
pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_nchw_big_kernel.h:20   （删除，无使用点）
pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_nchw_small_kernel.h:19 （删除，改为直接 include pool_utils 两个公共头）
```

核验：`grep -rn 'max_pool_with_argmax_v3' pooling/pool_grad_common/` 无输出，`pool_grad_common → 具体算子` 的反向依赖已消除。

### 3.3 wrapper / using 清理

| 位置 | 删除的转发函数 |
|---|---|
| `pool_grad_common/max_pool_grad_nchw_small_kernel.h` | `DupBufferNegInf`、`CopyToCalcBuffer`（audit P0-5，函数体各一行转发） |
| `max_pool_with_argmax_v3_gather_kernel.h` | `ConvertIndexWithoutPadAlign`、`ConvertIndexWithoutPadAlignNc`（纯转发） |
| `max_pool_with_argmax_v3_gather_kernel.h` | `DupBufferNegInf`、`CopyToCalcBuffer`（第三份重复实现，与公共版语义一致） |

所有调用点改为公共完整限定名，未保留 wrapper、转发函数、`using` 或别名。

---

## 4. big-pool 函数收编（任务二·四）

对照文件：
`pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_big_kernel.h`（下称 A）
`pooling/adaptive_max_pool3d/op_kernel/adaptive_max_pool3d_big_pool.h`（下称 B）

新建公共头（按要求放在**非 arch35** 目录）：`pooling/pool_utils/op_kernel/compute/max_pool3d_big_pool_common.h`，命名空间 `PoolUtils::BigPool`。

| # | 函数 | 结论 | 公共实现 / 不收编原因 |
|---:|---|:--:|---|
| 1 | `isnan` | ✅ 收编 | `PoolUtils::BigPool::IsNan`，`inputDataTypeKey` 改显式参数；4 个 FP16/FP32 掩码常量一并下沉 |
| 2 | `dhwCopyInput` | ✅ 收编 | `BigPool::DhwCopyInput`，`inputQue`/`xGm`/`minT1`/`BLOCK_NUM_T1` 改显式参数 |
| 3 | `hwCopyInput` | ✅ 收编 | `BigPool::HwCopyInput`，另加 `inHW` |
| 4 | `wCopyInput` | ✅ 收编 | `BigPool::WCopyInput`，另加 `inHW`、`w` |
| 5 | `dhwContinueProcess` | ❌ 不收编 | 函数体虽逐字相同，但直接调用类成员 `Compute()`；A 为 `InnerComputer<T1, MaskType>` + `LocalTensor<MaskType>`，B 为 `InnerComputer<T1>` + `LocalTensor<uint16_t>`，**实现不同**。`Compute` 属需求“不强行整改”清单中的结构性入口，不得合并；若收编外层则必须把 `Compute` 以可调用对象传入，等价于引入 wrapper/转发，违反禁令 |
| 6 | `hwContinueProcess` | ❌ 不收编 | 同 #5 |
| 7 | `wContinueProcess` | ❌ 不收编 | 同 #5 |
| 8 | `RestoreIndex` | ✅ 收编 | `BigPool::RestoreIndex`，`w`/`h`/`inHW`/`curOriginIndex` 改显式参数 |
| 9 | `UpdateMax` | ❌ 不收编 | A 用 `if / else if` 两分支，B 用单个 `\|\|` 合并条件。需求明确“控制流写法不同但语义等价，未经充分确认不得强行合并”，本轮无编译/UT 验证手段，保持原状 |
| 10 | `kernelRealIndex` | ✅ 收编 | `BigPool::KernelRealIndex`，`BLOCK_NUM_T1` 改显式参数 |
| 11 | `CopyMaxOut` | ✅ 收编 | `BigPool::CopyMaxOut`，`maxUB`/`maxGm`/`inputDataTypeKey` 改显式参数 |

**合计：11 组中收编 7 组，3 组因依赖不可合并的 `Compute` 不收编，1 组（`UpdateMax`）因控制流差异不收编。**

### 4.1 第三份实现核对

`pooling/max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_big_kernel_mul_core.h` 中的 `RestoreIndex`、`UpdateMax`、`CopyMaxOut`、`BaseCompute`、`Compute`、`CopyIndicesOut`、`GetIndexWithLastNan` 逐个 diff 后确认**语义均不一致**，**未接入**同一公共函数：

| 函数 | 差异 |
|---|---|
| `RestoreIndex` | 按 `tilingData->splitW` 分支，用 `tilingData->wInDim`，与 A/B 的 `w/h/inHW` 三分支算法不同 |
| `UpdateMax` | 多一个 `first` 首次赋值分支，且比较用 `curMaxValue > maxValue`（非 `static_cast<float>`） |
| `CopyMaxOut` | `blockLen` 用 `sizeof(T2)`，无 bf16 回转分支与 V_MTE3 同步 |
| `BaseCompute` | 调 `AllWInKernelProcess()`，流程不同 |
| `Compute` | `castToFP32` 来源、`InnerComputer` 模板参、`inputXQueOffset` 偏移均不同 |
| `CopyIndicesOut` | 输出张量为 `TINDEX`，无 MTE3_S 同步，索引写入位置不同 |
| `GetIndexWithLastNan` | 缺少 `indicesMaxLocal` 预处理与 `PipeBarrier`，`ReduceMax` 的 workLocal 不同 |

### 4.2 遗留

`CeilValue`（A、B 各一份私有成员）仍为两份重复实现——它只被未收编的 `*ContinueProcess` 使用，且不在需求给出的 11 组目标内，本轮未动。

---

## 5. 不能收编项汇总

### 5.1 需求“不强行整改”清单（本轮零改动）

`CustomCopyByScatterMultiRows`、`GetNegInf`、`MaxWithGather`、`MergeMaxParaRes`、`MaxPoolSingleChannel`、`CalcKernelSizeCore`、`AvgPoolSingleChannelB16/B32`、`ComputeDivisorImplB32/B64`、`AvgPoolDivNorm` 及 `DivBatch` 系列、`DuplicateReg`/`DuplicateValue`、PoolGrad Common 中的近似 VF 主流程（`singleLineProcessVF`、`multipleLineProcessVF1/2`、`multipleLineProcessVF2Int64`、`ProcessNoArgmaxBlock`/`ProcessPerLoop`）、`Init`/`Process`/`Compute`/`ParseTilingData` 等结构性入口。Host 函数不整改。

### 5.2 需求列入整改、但经核对不能收编的项（含理由）

| 项 | 需求位置 | 不能收编的理由 |
|---|---|---|
| `ComputeDivisorCommon` | 任务二·二·6 | 两份函数体逐字相同，但它是分派器，分别调用同名不同实现的 `ComputeDivisorImplB32/B64`（`avg_pool` 为 2D、`pool_3d_common` 为 3D，参数结构 `CalcDivisorParam` 也是两个不同类型），而这两个 Impl 在需求第五节被明确列为不得合并。合并分派器会把两个算子静默绑定到同一 Impl，属语义变更 |
| `PStart` / `PEnd` | 任务二·二·7 | 审计称“3 份逐字相同”，rebase 后核对为**不成立**：`max_pool3d_grad` 与 `max_pool3d_grad_with_argmax` 两份含 `stride == 0` 除零保护（该保护在 `6fe82e6215` 即已存在），`pool_grad_common` 一份没有。合并任一方向都改变除零行为，属语义变更 |
| `dhwContinueProcess` / `hwContinueProcess` / `wContinueProcess` | 任务二·四 | 见 4.# 表 #5 |
| `UpdateMax` | 任务二·四 | 见 4.# 表 #9 |
| `max_pool_with_argmax_v3_big_kernel_mul_core.h` 的第三份实现 | 任务二·四 | 见 4.1，签名与语义均不一致 |

### 5.3 观察到但超出本轮范围的重复

| 项 | 位置 | 说明 |
|---|---|---|
| `castTraitI64I32` | `max_pool3d_grad_small_kernel_scatter.h`、`max_pool3d_grad_with_argmax_simd.h`、`avg_pool_v2_grad_base.h` | 当前无使用点，但其失效由 `origin/master` 的 FastDiv 改造导致，非本轮收编引入；审计 P2-4 也未列入，故保留 |
| `using ::PStart`、`using MaxPoolGradNCHWNameSpace::Gen3DIndexOne / GenInitial3DIndices` | `pool_grad_common/max_pool_grad_nchw_backward_base.h` | 指向未收编（`PStart`）或同名不同签名（2D/NHWC 变体）的函数，不属本轮目标 |
| `GenInitial3DIndices` / `Gen3DIndexOne` 的 2D/NHWC 变体 | `avg_pool_v2_grad_*`、`max_pool_grad_with_argmax_nhwc_kernel_common.h` 等 | 同名不同签名，审计已注明非同组 |
| `CeilValue` | A、B 两个 big-pool 类 | 见 4.2 |

---

## 6. 公共定义位置一览

### 6.1 本轮新增公共头（7 个）

| 头文件 | 命名空间 | 对外接口 |
|---|---|---|
| `pool_utils/op_kernel/pool_type_traits.h` | `PoolUtils::TypeTraits` | `VciTypeGet` |
| `pool_utils/op_kernel/arch35/data_move/pool_reg_element_data_move.h` | `PoolUtils::DataMove` | `LoadIndex`、`StoreElement` |
| `pool_utils/op_kernel/arch35/data_move/pool_3d_result_data_move.h` | `PoolUtils::DataMove` | `CopyMaxOutNcdhwSmall`、`CopyMaxOutNdhwcSmall`、`CopyOutMultiChannelsNdhwc` |
| `pool_utils/op_kernel/arch35/data_move/pool_calc_buffer_data_move.h` | `PoolUtils::DataMove` | `CopyToCalcBuffer2DCommon`、`CopyToCalcBuffer3DCommon` |
| `pool_utils/op_kernel/arch35/index/pool_index_without_pad_align.h` | `PoolUtils::Index` | `ConvertIndexWithoutPadAlignCommon` / `…NcCommon` / `…CommonFastDiv` / `…NcCommonFastDiv` |
| `pool_utils/op_kernel/compute/max_pool3d_big_pool_common.h` | `PoolUtils::BigPool` | `IsNan`、`DhwCopyInput`、`HwCopyInput`、`WCopyInput`、`RestoreIndex`、`KernelRealIndex`、`CopyMaxOut` |
| `pool_grad_common/op_kernel/arch35/pool_grad_index_common.h` | `PoolGradCommon` | `GenInitial1DIndices`、`GenInitial2DIndices`、`Gen2DIndexOne` |
| `pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_gather_index_common.h` | `Pool3D` | `GenNdhwcSmallGatherIndex` |

### 6.2 本轮修改的既有公共头

| 头文件 | 变更 |
|---|---|
| `pool_utils/.../compute/max_pool_with_argmax_nhwc_big_c_compute.h` | 删除 `ScalarCompute`；`../inc/platform.h` → `op_kernel/platform_util.h`；`platform::GetVRegSize` → `Ops::Base::GetVRegSize` |
| `pool_utils/.../data_move/max_pool_with_argmax_data_move.h` | 删除 `CopyIn`/`CopyOut` 及两个参数结构；删除 `op_kernel/platform_util.h` |
| `pool_utils/.../compute/max_pool_negative_value.h` | 新增 `DupBufferNegInfCommon` |
| `pool_utils/.../compute/adaptive_avg_pool_big_kernel_compute.h` | `../inc/*.h` → `op_kernel/platform_util.h` + `op_kernel/math_util.h`；`platform::`/`ops::` → `Ops::Base::` |
| `pool_utils/.../compute/adaptive_pool3d_parall_pool_compute.h` | `../inc/kernel_utils.h` → `op_kernel/math_util.h`；`ops::Ceil` → `Ops::Base::CeilDiv` |
| `pool_utils/.../data_move/adaptive_pool3d_parall_pool_data_move.h` | `../inc/kernel_utils.h` → `op_kernel/math_util.h`；`ops::CeilAlign` → `Ops::Base::CeilAlign` |
| `pool_utils/.../index/pool_2d_gather_scatter_index.h` | 移出 `VciTypeGet`，改 include `pool_utils/pool_type_traits.h` |
| `pool_utils/.../index/max_pool_3d_gather_index.h` | **删除**（与 `max_pool_with_argmax_index.h` 异名同实现） |

> 符号等价性说明：`Ops::Base::GetVRegSize` 与 `platform::GetVRegSize` 逐字相同；`Ops::Base::CeilDiv/CeilAlign` 相对 `ops::CeilDiv/Ceil/CeilAlign` 仅多一层向 `uint64_t` 的中间加宽，在这些调用点的除数为编译期正常量、操作数非负，数值结果一致。kernel 侧通用 `CeilDiv` 选用带 `b==0` 保护的 `ops::CeilDiv` 以保持原语义。

---

## 7. 约束核验

| 约束 | 核验命令 | 结果 |
|---|---|---|
| 不改 `op_host` | `git diff --name-only HEAD \| grep op_host` | 无输出 ✅ |
| 不改 `pooling/avg_pool3_d/**` | `git status --short -- pooling/avg_pool3_d` | 无输出 ✅ |
| 不改 `pooling/avg_pool3_d_grad/**` | `git status --short -- pooling/avg_pool3_d_grad` | 无输出 ✅ |
| 无冲突残留 / 大括号平衡 / 行宽 ≤120 | 自动化静态检查 | 通过 ✅ |
| 无未解析公共符号、无缺失 include | 自动化静态检查（179 处全限定引用、199 个公共符号） | 通过 ✅ |
| 无 wrapper / 转发函数 / `using` / 别名（本轮目标范围内） | 见第 3.3、5.3 节 | 通过 ✅ |
| 保持函数属性、模板、地址空间、指令、同步、DataCopy 参数 | 逐函数搬迁，仅做 `AscendC::` 显式限定与形参化 | 通过 ✅ |

**静态检查方法**：以“打包后目录布局（`pooling/<op>/op_kernel/** → tbe/ascendc/<op>/**`、`pooling/pool_utils/op_kernel/** → common/pool_utils/**`）+ `-I` 回退”解析每个 kernel 文件的传递 include 闭包，再对文件中每一处 `PoolUtils::*` / `PoolGradCommon::*` 全限定引用，校验其定义头是否在闭包内；同时扫描冲突标记、大括号配平与行宽。

---

## 8. 任务三需要验证的算子

以下算子的 kernel（及依赖它们的 tiling）在下一阶段必须完成**编译 + UT + 精度**验证：

### 8.1 高优先级（本轮直接改动 kernel 计算/搬运路径）

| 算子 | 涉及的整改项 |
|---|---|
| `MaxPoolWithArgmax` | 一（回退 `ScalarCompute`/`CopyIn`/`CopyOut`）、二·11（死 include） |
| `MaxPoolWithArgmaxV3` | 一（回退）、二·2、三（helper 下沉 + wrapper 删除 + 第三份实现收编） |
| `MaxPoolV3` | 二·1（`CopyMaxOut`）、二·5（`VciTypeGet`）、二·6（`LoadIndex`/`StoreElement`） |
| `AvgPool` | 二·5、二·6 |
| `MaxPool3DGrad` | 一致性（rebase 冲突解决）、二·2、二·4、二·7 |
| `MaxPool3DGradWithArgmax` | 二·2、二·4、二·7、二·9 |
| `MaxPoolGrad` / `MaxPoolGradWithArgmax` / `MaxPoolGradWithArgmaxV3` / `MaxPoolV3Grad` | 二·7、三（`pool_grad_common` 反向依赖解除 + wrapper 删除） |
| `MaxPool3DWithArgmaxV2` | 二·3、二·9、四（big-pool 收编） |
| `AdaptiveMaxPool3D` | 四（big-pool 收编） |
| `AdaptiveMaxPool3DGrad` | 二·9 |
| `AvgPool3D` / `MaxPool3D`（`pool_3d_common` 使用方） | 二·5、二·6、二·8 |

### 8.2 中优先级（仅公共头 include 路径 / 死常量变更）

`AdaptiveAvgPool2D`、`AdaptiveAvgPool2DGrad`、`AdaptiveAvgPool3D`、`AdaptiveAvgPool3DGrad`。

### 8.3 建议的验证顺序

1. 先编 `MaxPoolWithArgmax` / `MaxPoolWithArgmaxV3`（回退项 + 反向依赖解除，风险最集中）。
2. 再编 `pool_grad_common` 全部使用方（`MaxPoolGrad*`、`MaxPool3DGrad*`），确认 `PoolGradCommon` 命名空间与 include 路径可解析。
3. 再编 `pool_3d_common` 全部使用方与 `AvgPool` / `MaxPoolV3`，确认 `PoolUtils::TypeTraits` / `PoolUtils::DataMove` 新头可解析。
4. 最后编 `MaxPool3DWithArgmaxV2` / `AdaptiveMaxPool3D`，重点回归 NaN 传播与 big-pool 索引还原精度。
5. 全量跑一次 `pooling` 目录 pre-commit / pre-push（本轮按要求未执行）。

---

## 9. 本轮修改文件清单

### 9.1 新增（8 个）

```
pooling/pool_utils/op_kernel/pool_type_traits.h
pooling/pool_utils/op_kernel/compute/max_pool3d_big_pool_common.h
pooling/pool_utils/op_kernel/arch35/data_move/pool_reg_element_data_move.h
pooling/pool_utils/op_kernel/arch35/data_move/pool_3d_result_data_move.h
pooling/pool_utils/op_kernel/arch35/data_move/pool_calc_buffer_data_move.h
pooling/pool_utils/op_kernel/arch35/index/pool_index_without_pad_align.h
pooling/pool_grad_common/op_kernel/arch35/pool_grad_index_common.h
pooling/pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_gather_index_common.h
```

### 9.2 删除（1 个）

```
pooling/pool_utils/op_kernel/arch35/index/max_pool_3d_gather_index.h
```

### 9.3 修改（56 个）

```
pooling/adaptive_avg_pool2d_grad/op_kernel/arch35/adaptive_avg_pool2d_grad_big_kernel.h
pooling/adaptive_avg_pool3d_grad/op_kernel/arch35/adaptive_avg_pool3d_grad_ncdhw_big_kernel.h
pooling/adaptive_max_pool3d/op_kernel/adaptive_max_pool3d_big_pool.h
pooling/adaptive_max_pool3d_grad/op_kernel/adaptive_max_pool3d_grad_normal.h
pooling/avg_pool/op_kernel/arch35/avg_pool_big_kernel_nhwc.h
pooling/avg_pool/op_kernel/arch35/avg_pool_common.h
pooling/avg_pool/op_kernel/arch35/avg_pool_nhwc_small_kernel_pad.h
pooling/max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_small_kernel_gather.h
pooling/max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_small_kernel_impl_gather.h
pooling/max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_small_kernel_impl_scatter.h
pooling/max_pool3d_grad/op_kernel/arch35/max_pool3d_grad_small_kernel_scatter.h
pooling/max_pool3d_grad_with_argmax/op_kernel/arch35/max_pool3d_grad_with_argmax_simd.h
pooling/max_pool3d_grad_with_argmax/op_kernel/arch35/max_pool3d_grad_with_argmax_simd_full_load.h
pooling/max_pool3d_grad_with_argmax/op_kernel/arch35/max_pool3d_grad_with_argmax_simd_impl.h
pooling/max_pool3d_grad_with_argmax/op_kernel/max_pool3d_grad_with_argmax_cutk_base.h
pooling/max_pool3d_grad_with_argmax/op_kernel/max_pool3d_grad_with_argmax_normal.h
pooling/max_pool3d_with_argmax_v2/op_kernel/arch35/max_pool3d_with_argmax_v2_base.h
pooling/max_pool3d_with_argmax_v2/op_kernel/arch35/max_pool3d_with_argmax_v2_gather.h
pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_big_kernel.h
pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_no_expand_indices.h
pooling/max_pool_v3/op_kernel/arch35/max_pool_v3_big_kernel.h
pooling/max_pool_v3/op_kernel/arch35/max_pool_v3_common.h
pooling/max_pool_v3/op_kernel/arch35/max_pool_v3_nhwc_big_kernel.h
pooling/max_pool_v3/op_kernel/arch35/max_pool_v3_nhwc_small_kernel_pad.h
pooling/max_pool_v3/op_kernel/arch35/max_pool_v3_small_kernel_pad.h
pooling/max_pool_with_argmax/op_kernel/arch35/max_pool_with_argmax_base.h
pooling/max_pool_with_argmax/op_kernel/arch35/max_pool_with_argmax_nhwc_big_c.h
pooling/max_pool_with_argmax/op_kernel/arch35/max_pool_with_argmax_nhwc_small_c.h
pooling/max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_base.h
pooling/max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_gather_kernel.h
pooling/max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_nhwc_big_c.h
pooling/max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_nhwc_small_c.h
pooling/pool_3d_common/op_kernel/arch22/max_pool3d_grad_common.h
pooling/pool_3d_common/op_kernel/arch22/max_pool3d_grad_scatter_overlap_unified.h
pooling/pool_3d_common/op_kernel/arch35/gather_index_impl.h
pooling/pool_3d_common/op_kernel/arch35/pool_3d_big_kernel_ndhwc.h
pooling/pool_3d_common/op_kernel/arch35/pool_3d_common.h
pooling/pool_3d_common/op_kernel/arch35/pool_3d_ncdhw_small_kernel.h
pooling/pool_3d_common/op_kernel/arch35/pool_3d_ncdhw_small_kernel_pad.h
pooling/pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_big_channel.h
pooling/pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_big_channel_pad.h
pooling/pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_small_kernel.h
pooling/pool_3d_common/op_kernel/arch35/pool_3d_ndhwc_small_kernel_pad.h
pooling/pool_3d_common/op_kernel/arch35/scatter_index_impl.h
pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_nchw_backward_base.h
pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_nchw_big_kernel.h
pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_nchw_scatter_common.h
pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_nchw_small_kernel.h
pooling/pool_utils/op_kernel/arch35/compute/adaptive_avg_pool_big_kernel_compute.h
pooling/pool_utils/op_kernel/arch35/compute/adaptive_pool3d_parall_pool_compute.h
pooling/pool_utils/op_kernel/arch35/compute/max_pool_negative_value.h
pooling/pool_utils/op_kernel/arch35/compute/max_pool_with_argmax_nhwc_big_c_compute.h
pooling/pool_utils/op_kernel/arch35/data_move/adaptive_pool3d_parall_pool_data_move.h
pooling/pool_utils/op_kernel/arch35/data_move/max_pool_with_argmax_data_move.h
pooling/pool_utils/op_kernel/arch35/index/pool_2d_gather_scatter_index.h
```

`cmake/gen_ops_info.cmake` 已在基线提交把 `pooling/pool_utils/op_kernel` 整目录拷贝并安装，本轮新增的 8 个公共头（含非 arch35 的 `pool_type_traits.h`、`compute/max_pool3d_big_pool_common.h`）均位于该目录树内，**无需额外构建配置**；`pool_grad_common` / `pool_3d_common` 的新增头由各自算子目录的既有拷贝规则覆盖。

---

## 10. 结论

* 任务二·一（三处回退）：**完成**。
* 任务二·二（11 项低风险问题）：**9 项完成，2 项部分完成**（`ComputeDivisorCommon`、`PStart`/`PEnd` 因语义差异不收编，理由见 5.2）。
* 任务二·三（反向依赖解除）：**完成**，`pool_grad_common → max_pool_with_argmax_v3` 反向 include 已消除，7 个 helper 下沉并加明确 namespace，5 个 wrapper 删除。
* 任务二·四（11 组 big-pool 函数）：**收编 7 组**，4 组因依赖不可合并的 `Compute` 或控制流差异不收编；`mul_core.h` 的第三份实现经核对语义不一致，未接入。
* 全程未编译、未跑 UT/门禁、未提交、未推送。所有“完成”结论均基于静态比对与自动化静态检查，**仍需任务三的编译与 UT 闭环**。
