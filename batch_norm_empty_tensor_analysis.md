# BatchNorm 空进（空 Tensor）问题排查与修复

> 范围：`ops-nn` 仓 `norm/batch_norm_v3`（正向 `BatchNormV3` / `aclnnBatchNorm`）与
> `norm/batch_norm_grad_v3`（反向 `BatchNormGradV3` / `aclnnBatchNormBackward`）。
> 目标平台：Ascend 950（regbase 架构，npuArch `DAV_3510 / DAV_5102 / DAV_9201 / DAV_9202`）。
> **本文仅关注 950**：非 950 平台（910B/910_93 等）相关内容仅在代码行为需要说明处保留位置，
> 不作分析（集中见 6.3 范围外说明）。

---

## 0. 证据标注约定

本文所有结论按以下四类标注；未标注的内容为背景性描述。

| 标注 | 含义 | 核实方式 |
|------|------|----------|
| 【代码】 | 直接来自仓库代码 | 给出 `文件:行号`（相对 ops-nn 仓根）。"基线"指本次改动前的 `git HEAD`，经 `git show HEAD:<file>` 核对 |
| 【实测】 | 本机可复现的命令与结果 | UT 复跑时间为 2026-10-15，环境见 5.1；文件存在性/内容经 `ls`/`grep` 核实 |
| 【推演】 | 无直接代码或实测支撑 | 给出推理链条与前提，**未经运行验证** |
| 【约定】 | 团队/框架约定 | 仓内无代码可证 |

---

## 1. 问题背景

### 1.1 术语定义

| 术语 | 含义 |
|------|------|
| **空进** | 某个输入的 shape 中存在 0（该 tensor 元素数为 0） |
| **空出** | 某个输出的 shape 中存在 0 |
| **空进空出** | 某个输入为空时，**所有**输出都为空 |
| **空进非空出** | 某个输入为空，但**存在非空输出** |

【约定】术语与 1.2 的处理约定为团队规范，仓内无代码可证。

### 1.2 处理约定

- **空进空出**：框架侧支持即可，kernel 侧可以不处理。【约定】
  - GEIR 流程：由 GE 框架处理（依赖 infershape 保证所有输出都是空出）。【约定】GE 对空进空出节点的实际调度行为本仓未验证；本次实现的空模板对 C==0 仍设 blockDim=1，即按"kernel 会被正常拉起"设计（见 3.1.1【代码】与 6.1-a【推演】）。
  - aclnn 流程：L2 接口内直接返回。【代码】修复前反向基线即如此：`aclnn_batch_norm_backward.cpp` 基线 :836-840（`*workspaceSize = 0UL; ... return ACLNN_SUCCESS;`）；修复后两算子的空进空出分支亦直接返回（3.2）。
- **空进非空出**：需要 kernel 侧增加**空模板**支持。【约定】
  - 此时输入数据没有意义，**非空输出仅需 duplicate 一个固定值**：正向算子通常是 `NaN`、反向算子通常是 `0`。【约定】（数学依据见 2.3/2.4 的推演说明；实现见 3.1 空模板 kernel【代码】）
  - 空的输出不需要处理。【代码】空模板 kernel 对 `y`/`dx` 仅 `(void)` 转移、不写（`batch_norm_v3_empty.h:38-43`、`batch_norm_grad_v3_empty.h:38-43`）。

### 1.3 以 BatchNorm 为例的场景矩阵

正向 `BatchNormV3` 输出 shape 推导【代码】`batch_norm_v3_infershape.cpp:48-51`：
`*yShape = *xShape;`（:48），`meanShape/varianceShape/saveMeanShape/saveInvstdShape` 均取 `*weightShape`（:49-51）：

| x 的形态 | y | (C,) 统计输出 | 判定 | 处理方 |
|----------|---|---------------|------|--------|
| `x=(0,C,H,W)`，C>0 | 空（y=x，:48） | **非空**（=weight 形状，:49-51） | **空进非空出** | kernel 空模板（3.1.1） |
| `x=(N,0,H,W)`，C=0 | 空 | 空 | 空进空出 | aclnn 直接返回 / 空模板不搬运（3.2.1） |
| `x=(N,C,0,W)`，C>0 | 空 | **非空** | **空进非空出** | kernel 空模板 |

反向 `BatchNormGradV3` 输出 shape 推导【代码】`batch_norm_grad_v3_infershape.cpp:50-52`：
`*dxShape = *dyShape; *dweightShape = *weightShape; *dbiasShape = *weightShape;`

| dy/x 的形态 | dx | (C,) dweight/dbias | 判定 |
|-------------|----|-------------------|------|
| `(0,C,H,W)`，C>0 | 空（dx=dy，:50） | **非空**（=weight 形状，:51-52） | **空进非空出** |
| `(N,0,H,W)`，C=0 | 空 | 空 | 空进空出 |

即：**只要 channel 轴 C>0 而其它轴为 0，就是空进非空出**。（由上两表 infershape 推导直接得出。）

---

## 2. 排查现象

以下"修复前"代码均指本次改动前的 git HEAD 基线，可用 `git show HEAD:<file>` 复核。

### 2.1 正向 kernel：不支持空输入（tiling 直接拒绝）

`norm/batch_norm_v3/op_host/batch_norm_v3_tiling_arch35.cpp`（基线 :114）：

```cpp
auto xStorageShape = xShape->GetStorageShape();
if (CheckShapeAllPositive(xStorageShape) != ge::GRAPH_SUCCESS) {   // 任一维 <= 0 即失败
    OP_LOGE(context_->GetNodeName(), "Not supported shape info.");
    return ge::GRAPH_FAILED;
}
```

【代码】`CheckShapeAllPositive` 实现：基线 :413-419（当前 :424-436，逻辑未变），`shape.GetDim(i) <= 0` 即返回失败，报错文案 `"All dims of x should be positive numbers"`（基线 :419）。
因此 `x=(0,C,H,W)` 的空进非空出场景**在 tiling 阶段就失败**，kernel 完全没有机会处理。

### 2.2 反向 kernel：同样不支持

`norm/batch_norm_grad_v3/op_host/batch_norm_grad_v3_tiling.cpp`（基线 :318-320，当前文件该检查仍在 :318-320）：

```cpp
OP_TILING_CHECK(dyStorageShape.GetDim(i) <= 0,
                VECTOR_INNER_ERR_REPORT_TILIING(..., "Not support dim[%ld]: %ld.", i, ...),
                return ge::GRAPH_FAILED);
```

【代码】任一维 `<= 0` 即报 `"Not support dim[%ld]: %ld."` 并失败。

### 2.3 正向 aclnn：非空输出有遗漏（脏数据）

`norm/batch_norm_v3/op_host/op_api/aclnn_batch_norm.cpp` 中的 `HandleBatchNormEmptyTensor`（基线 :275-293）：

```cpp
if (input->IsEmpty()) {
    if (saveMean != nullptr) {
        op::ProcessEmptyTensorWithValue(saveMean, 0, executor);              // 基线 :283
    }
    if (saveInvstd != nullptr) {
        op::ProcessEmptyTensorWithValue(saveInvstd, NaN, executor);           // 基线 :287
    }
    emptyHandled = true;
    return ACLNN_SUCCESS;   // 基线 :293
}
```

观察到的问题：

1. 【代码】**`running_mean` / `running_var` 输出完全没有写入**：基线函数签名（:275）只有 `input/saveMean/saveInvstd` 参数，没有 runningMean/runningVar。当 `x` 空但 C>0 时它们是 (C,) 非空输出（infershape:49-51），修复前保持用户 buffer 原值（脏数据）。
   修复后它们被填 NaN，取值依据为【推演】：训练模式 running 更新式 `(1-momentum)*running_mean + momentum*batch_mean`（BatchNorm 标准定义，非本仓代码）中空批次 `batch_mean = 0/0 = NaN`，故 running 输出应为 NaN；该取值同时符合 1.2"正向统一填 NaN"的【约定】。
2. 【代码】**使用 Fill 算子拼接**：`ProcessEmptyTensorWithValue` 的实现为 `FillVector + l0op::ViewCopy`（`norm/norm_common/op_host/op_api/norm_tensor_util.cpp:222-228`，声明于同目录 `norm_tensor_util.h:34`），属算子拼接；而 1.2【约定】要求空进非空出直调 kernel、不做算子拼接。
3. 【代码】`saveMean` 填 0 而 `saveInvstd` 填 NaN（基线 :283 vs :287），与 1.2【约定】"正向非空输出统一填固定值（通常 NaN）"不一致。

### 2.4 反向 aclnn：非空输出直接丢弃（脏数据）

`norm/batch_norm_grad_v3/op_host/op_api/aclnn_batch_norm_backward.cpp`（基线 :836-840）：

```cpp
if (input->IsEmpty() || gradOut->IsEmpty()) {
    *workspaceSize = 0UL;
    batchNormUniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;      // 直接返回, 不区分是否还有非空输出
}
```

【代码】该分支对 `gradWeight` / `gradBias` 无任何写入：当 `dy/x` 空而 C>0 且 `outputMask[1]/[2]` 使能时，用户拿到 (C,) 非空输出的脏数据。
其正确值应为 0 属【推演】：`gradWeight/gradBias` 为对 batch 维的规约和（BatchNorm 反向定义，非本仓代码），空批次规约和为 0；与 1.2【约定】"反向填 0"一致。

### 2.5 顺带观察到的问题（与本次改动无关）

| 现象 | 说明 | 证据 |
|------|------|------|
| `l2FastBatchNormBackwardTest.arch3510_l2_batch_norm_backward_shape_error` UT 失败 | 存量问题，不在本次范围。原报告称用 `git stash` 验证过基线同样失败（原会话实测，本次未复现该对比操作）；本次补充论证：该用例（`test_aclnn_fast_batchnorm_backward.cpp:745`）及其被测代码 `aclnn_fast_batch_norm_backward.*` 均不在本次 12 个改动文件之列，其行为与 HEAD 基线完全一致 | 【实测】2026-10-15 复跑仍 FAILED（命令见 5.1）；【代码】`git status` 显示相关文件未修改 |
| 本机 CANN 与仓内 kernel 代码的命名空间约定不一致 | 本机两处 CANN 安装（`/workspace/Ascend/cann-9.3.0` 与 `ASCEND_TOOLKIT_HOME=/workspace/softmaxFusionPass/Ascend/cann-9.3.0`）都将 `LoadAlign` 等置于 `namespace AscendC::Reg` 下：`x86_64-linux/asc/include/basic_api/reg_compute/kernel_reg_compute_datacopy_intf.h:31-32`（namespace 声明）、`:35`（LoadAlign 声明）；`query_pkg_version.sh` 显示为混编版本（多数组件 9.2.0、pyACL/test-ops 9.3.0）。而 v3 的 arch35 kernel 直接使用未限定名：`batch_norm_v3.h:360-373`（`LoadAlign<...>`）、`:408` 起（`StoreAlign<...>`）；`batch_norm_v3_regbase_common.h:22-30` 的 using 列表（CreateMask/LoadDist/LocalMemBar/MaskPattern/MaskReg/MemType/RegTensor/StoreDist/UpdateMask）中**没有** `LoadAlign/Reduce/StoreAlign`。对照 `norm/batch_norm` 的 `batch_norm_base.h:26-33` 已补 `using AscendC::Reg::LoadAlign; ... using AscendC::Reg::Reduce;`。说明 arch35 kernel 的实际编译环境由内部 CI 提供；本地复现 kernel 编译需注入 `using namespace AscendC::Reg;` | 【代码】上述行号 |
| `batch_norm_v3` / `batch_norm_grad_v3` 缺少 `op_kernel/CMakeLists.txt` | 对照 `index/non_zero/op_kernel/CMakeLists.txt:11,16` 的 `add_kernel_sources(...)` 写法。由此推断"本地 `--opkernel` 构建默认只编译非 apt 的 `xxx.cpp`、apt kernel 不会被本地编译"属【推演】（依据上述对照范式 + 原会话的本地构建观察，本次未重新执行 `--opkernel` 构建验证） | 【实测】`ls` 确认两算子无 `op_kernel/CMakeLists.txt`；`index/non_zero/op_kernel/CMakeLists.txt` 存在 |

---

## 3. 修复方案

### 3.1 kernel 侧：新增"空模板"（照 `add_layer_norm` 既有范式）

仓内已有同场景范式【代码】：`norm/add_layer_norm/op_kernel/arch35/add_layer_norm_regbase_reduce_empty.h:12-14`，注释原文：

> 空张量(reduce empty)兜底 kernel:合轴后 R==0 且 A>0 时,mean/rstd=[A,1] 填 NaN, y/x=[A,0] 空不写。把 mean/rstd 当一维 A 个 fp32,host 多核切分+定每循环元素数, kernel Duplicate NaN 一次、循环复用 buffer 搬出。

本次空模板的"Duplicate 一次 + 循环复用 buffer + DataCopyPad 搬出"写法与该参照一致【代码】（对比 `batch_norm_v3_empty.h:72-97`）。

#### 3.1.1 正向（BatchNormV3）

**新增 tiling 数据**（`norm/batch_norm_v3/op_host/batch_norm_v3_tiling.h:289-297`）【代码】：

```cpp
BEGIN_TILING_DATA_DEF(BatchNormV3EmptyTilingData)
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, rowsPerCore);
TILING_DATA_FIELD_DEF(int64_t, rowsPerTailCore);
TILING_DATA_FIELD_DEF(int64_t, tailCoreStartIndex);
TILING_DATA_FIELD_DEF(int64_t, rowsPerLoop);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BatchNormV3_800000, BatchNormV3EmptyTilingData);
```

tilingKey 常量 `TILINGKEY_EMPTY_REGBASE = 800000`【代码】`batch_norm_v3_tiling.h:36`，与 kernel 入口 `batch_norm_v3_apt.cpp:46` 的 `#define TILINGKEY_EMPTY 800000` 对应。

**新增 tiling 模板** `BatchNormV3EmptyTiling`（`batch_norm_v3_tiling_arch35.cpp:764-869`）：

- 注册优先级 **500**（:869）。既有注册【代码】：1000（`batch_norm_v3_full_reduce_tiling.cpp:171`）、2000（`batch_norm_v3_welford_tiling.cpp:155`）、10000/20000（`batch_norm_v3_tiling_arch35.cpp:871-872`）、12000（`batch_norm_v3_tiling_block_split_r_arch35.cpp:251`）、15000（`batch_norm_v3_tiling_ra_welford_arch35.cpp:181`）、25000（`batch_norm_v3_tiling_rar_block_split_r_arch35.cpp:23,381`）、30000（`batch_norm_v3_tiling_welford_arch35.cpp:404`）、90000（`batch_norm_v3_tiling_infer_last_channel_arch35.cpp:418`）、91000（`batch_norm_v3_tiling_infer_arch35.cpp:377`）——500 为最小值，即最高优先级。
- `GetShapeAttrsInfo`（:764-824）【代码】：
  - 仅 regbase 架构接管（`DAV_3510/5102/9201/9202`，:773-781），否则返回 `GRAPH_PARAM_INVALID` 让位。该守卫对 950 恒通过（存在与否不影响 950 行为）；其存在的原因与边界（platformInfo 为空时不让位）见 6.3。
  - 维度为 0 放行、负数仍非法（:795-801）。
  - `r1 * r0 * a != 0`（非空）时返回 `GRAPH_PARAM_INVALID` 让位给其它模板（:808-810）。注意：该条件意味着 **a==0（空进空出）也由本模板接管**（接管但不搬运数据，与 1.2"kernel 侧可以不处理"的约定不同，是有意选择——见 `PostTiling` 注释及 6.1-a）。
  - 复用基类的 `ParseXShapePattern`（:803）/ `CheckInputValid`（:813）/ `CheckOutputValid`（:818）。
- `DoOpTiling`（:826-854）【代码】：按通道数 `a` 做多核切分，每核活量不足 32KB 不单独开核（`SINGLE_CORE_MIN_BYTES = 32 * 1024`，:829），产出 `usedCoreNum/rowsPerCore/rowsPerTailCore/tailCoreStartIndex/rowsPerLoop`。
  - **注意**【代码】：`a == 0` 时推导链（:831-846）产出 `rowsPerCore=0`、`rowsPerLoop=0`（blockNum=1，chunk=min(perLoopMax,0)=0，rowsPerLoop 落到 `rowsPerCore`=0）——这是 6.1-a 除零风险的来源。
- `PostTiling`（:856-867）【代码】：`blockDim >= 1`（:860，注释原文："a == 0 时空进空出, 核内无数据搬运, 仍需保证 blockDim >= 1"）。
- tilingKey = **800000**。【实测】UT 断言 `GetTilingKey() == 800000`（`test_batch_norm_v3_tiling.cpp:4863`、`:4971`）并通过（5.1）。

**新增 kernel** `norm/batch_norm_v3/op_kernel/arch35/batch_norm_v3_empty.h`【代码】：

- 将 (a,) 的 `running_mean_out/running_var_out`（T_RUNNING_MEAN）与 `save_mean/save_rstd`（fp32）按 `NaN` duplicate 一次（:72-82）、循环复用 buffer 用 `DataCopyPad` 搬出（:84-97）。
- `y` 为空，不写（Init 中 `(void)y`，:43）。

**kernel 入口** `batch_norm_v3_apt.cpp` 增加分支（:46、:59-63）【代码】：

```cpp
#define TILINGKEY_EMPTY 800000
...
if (TILING_KEY_IS(TILINGKEY_EMPTY)) {
    GET_TILING_DATA_WITH_STRUCT(BatchNormV3EmptyTilingData, tiling_data_in, tiling);
    const BatchNormV3EmptyTilingData* __restrict tilingData = &tiling_data_in;
    BatchNormV3Empty<DTYPE_RUNNING_MEAN> op(tilingData);
    op.Init(x, weight, bias, mean, variance, y, mean_out, variance_out, batch_mean, batch_rstd);
    op.Process();
} else if (...) { ... }
```

- "apt 入口即 950 的 kernel 入口"属【推演】：依据 `index/non_zero/op_kernel/CMakeLists.txt:11,16` 的 `add_kernel_sources(... COMPUTE_UNITS ascend950 ...)` 范式与 apt 命名约定；本仓两算子尚无该 CMakeLists（2.5），实际构建归属由内部 CI 决定，未实测。

#### 3.1.2 反向（BatchNormGradV3）

同构实现（除注明外均【代码】）：

- `batch_norm_grad_v3_tiling.h`：`BNG_V3_EMPTY_TK = 60000000`（:36）；`BatchNormGradV3EmptyTilingData` 定义与 `REGISTER_TILING_DATA_CLASS(BatchNormGradV3_60000000, ...)`（:342）。
- `batch_norm_grad_v3_tiling.cpp`：`GetShapeAttrsInfo`（:987-1063，架构守卫 :996-1004、0 维放行 :1018-1023、非空让位条件 `r1Dim*r0Dim*aDim != 0` :1049）、`DoOpTiling`（:1065-1094）、注册优先级 500（:1116）。既有优先级：1000（`batch_norm_grad_v3_fullload_tiling.cpp:122`）、1050（`batch_norm_grad_v3_splitload_crosscore_tiling.cpp:297`）、1100（`batch_norm_grad_v3_splitload_tiling.cpp:153`）、2000（`batch_norm_grad_v3_tiling_rar_split_core_r1.cpp:372`）、90000/91000（infer 系：`batch_norm_grad_v3_tiling_infer_channel_last.cpp:114`、`batch_norm_grad_v3_tiling_infer.cpp:123`）、10000000/20000000/30000000/40000000（`batch_norm_grad_v3_tiling.cpp:38-41`，注册于 :1118-1121）——500 为最高优先级；60000000 与既有 tilingKey 均不冲突。
- 新增 kernel `batch_norm_grad_v3_empty.h`：将 (aDim,) 的 `dweight/dbias`（DTYPE_WEIGHT）duplicate **0** 搬出（:71-86）；`dx` 为空不写（:43）。
- `batch_norm_grad_v3_apt.cpp`：`#define BATCH_NORM_GRAD_V3_EMPTY 60000000UL`（:49）、分支（:59-62）。
- tilingKey = 60000000。【实测】UT 断言 `GetTilingKey() == 60000000`（`test_batch_norm_grad_v3_tiling.cpp:2752`、`:2852`）并通过（5.1）。

### 3.2 aclnn 侧

> 定位说明：1.2【约定】要求空进非空出"直调 kernel、不做算子拼接"，本节在 **950（regbase）** 上满足该要求。代码中对非 950 平台保留的 Fill 兜底（正向 :302-323、反向 :851-858，`ProcessEmptyTensorWithValue` = Fill + ViewCopy，2.3 问题 2【代码】）属存量行为延续，不在本文关注范围（见 6.3）。

#### 3.2.1 正向 `aclnnBatchNorm`（`aclnn_batch_norm.cpp:280-327`）

重写 `HandleBatchNormEmptyTensor`，按三条规则分流（均【代码】）：

| 场景 | 处理 | 代码 |
|------|------|------|
| 推理（`training=false`）+ 空进 | y 为空，且本仓约定推理不向 running/save 统计输出写内容 → **直接返回** | :289-292 |
| 950（regbase）+ training + C>0 + dim≤5 | **直调 kernel**（`emptyHandled=false` 返回，主流程继续），由 kernel 空模板填 NaN | :295-300（`MAX_BN_DIMS = 5` 定义于 :40） |
| C==0（空进空出）或 >5D 空 tensor | **直接返回**（950 关注路径） | :302-326（其中 :302-323 为非 950 平台的 Fill NaN 兜底，范围外见 6.3） |

直调链路【代码】：`HandleBatchNormEmptyTensor`（:342-344 调用，`emptyHandled=false` 时继续）→ `CheckParams`（:352）→ `Contiguous`（:355）→ `BatchNorm(...)`（:370）→ `BatchNormProcRegbase`（:712 调用，:586 定义）→ `l0op::BatchNormV3`（:599）→ tiling 选中空模板（key 800000）。

同时给主流程的 `>5D` Reshape 增加 `&& !input->IsEmpty()` 守卫（:360）【代码】（空 tensor 的 `Reshape(-1)` 推导有歧义，属实现取舍）。

- "推理不向统计输出写内容"的依据【代码】：既有推理 kernel `BatchNormV3Infer::Init` 的签名只有 `x/gamma/beta/mean/var/y` 六个 tensor（`batch_norm_v3_infer.h:46-47`），本就不写 (C,) 统计输出，本分支与之一致。
- 但空模板 kernel 本身**不区分训练/推理**（3.1.1），GEIR 推理+空进时仍会填 NaN——两流程语义不一致，见 6.1-b。

#### 3.2.2 反向 `aclnnBatchNormBackward`（`aclnn_batch_norm_backward.cpp:838-865`）

空进分支改为（【代码】，行为号）：

```cpp
if (input->IsEmpty() || gradOut->IsEmpty()) {                                  // :838
    int64_t dimC = GetDimC(input);                                             // :840（定义 :292-302）
    bool gradWeightNonEmpty = (*outputMask)[GRAD_WEIGHT_INDEX] && gradWeight != nullptr && dimC > 0 &&
                              !gradWeight->IsEmpty();                          // :841-842
    bool gradBiasNonEmpty   = (*outputMask)[GRAD_BIAS_INDEX]   && gradBias   != nullptr && dimC > 0 &&
                              !gradBias->IsEmpty();                            // :843-844
    bool directKernel = (gradWeightNonEmpty || gradBiasNonEmpty) &&
                        Ops::NN::AclnnUtil::IsRegbase() && input->GetViewShape().GetDimNum() <= MAX_BN_DIMS;
                                                                                // :848-849（MAX_BN_DIMS 定义于 :47）
    if (!directKernel) {
        if (gradWeightNonEmpty) { ProcessEmptyTensorWithValue(gradWeight, 0, ...); }   // :851-854
        if (gradBiasNonEmpty)   { ProcessEmptyTensorWithValue(gradBias,   0, ...); }   // :855-858
        ...; return ACLNN_SUCCESS;      // 空进空出 / 非 regbase / >5D: 填 0 兜底或直接返回
    }
    // directKernel: 空进非空出 + regbase → 走下方正常流程直调 kernel（:863）
}
```

- 【代码】`directKernel` 落入正常流程后会经过完整的 `CheckParams`（:866 调用，定义 :361-389，其内 :366 调用 `CheckMaskNotNull`），dtype/shape 校验不被绕过。
- 【代码】`BatchNormBackwardProcRegbase` 的 `!training` 分支增加空进守卫（:745：`if (!training && !gradOutContiguous->IsEmpty() && !inputContiguous->IsEmpty())`），避免对空 dy 用 `ReduceSum` 等算子拼接重算 gradWeight/gradBias（空模板已填 0）。
- 【代码】主流程 `>5D` Reshape 同样加空 tensor 守卫（:884）。
- 已知瑕疵（**已于 2026-10-17 修复**）：该分支原在 `CheckParams` **之前**解引用 `(*outputMask)[...]`，而 outputMask 判空在 `CheckMaskNotNull`（定义 :76，判空 :79）中、位于其后——现已在空进分支前补判空（:841-845），详见 6.1-c。

---

## 4. 改动清单

【实测】`git status --short`（2026-10-15）：12 个 `M` + 2 个 `??`（新增 kernel 头文件）；`git diff --stat`：12 files changed，**+1027 / -27**。

| 文件 | 说明 | 关键位置 |
|------|------|----------|
| `norm/batch_norm_v3/op_host/batch_norm_v3_tiling.h` | 空模板 tiling 数据 + 类声明；x-shape 解析抽成 `ParseXShapePattern` | :36、:289-297、:449 |
| `norm/batch_norm_v3/op_host/batch_norm_v3_tiling_arch35.cpp` | 基类重构 + `BatchNormV3EmptyTiling` 实现与注册（优先级 500） | :764-869 |
| **`norm/batch_norm_v3/op_kernel/arch35/batch_norm_v3_empty.h`** | **新增**：正向空模板 kernel（填 NaN） | 全文件 |
| `norm/batch_norm_v3/op_kernel/batch_norm_v3_apt.cpp` | 新增 tilingKey 800000 分支 | :46、:59-63 |
| `norm/batch_norm_v3/op_host/op_api/aclnn_batch_norm.cpp` | 空进三分支逻辑重写 + >5D 守卫 | :280-327、:360 |
| `norm/batch_norm_v3/tests/ut/op_host/test_batch_norm_v3_tiling.cpp` | 新增 2 个空模板 tiling UT | :4770、:4878 |
| `norm/batch_norm_v3/tests/ut/op_host/op_api/test_aclnn_batchnorm.cpp` | 新增 3 个空进 aclnn UT | :792、:814、:836 |
| `norm/batch_norm_grad_v3/op_host/batch_norm_grad_v3_tiling.h` | 空模板 tiling 数据 + 类声明 | :36、:342 |
| `norm/batch_norm_grad_v3/op_host/batch_norm_grad_v3_tiling.cpp` | `BatchNormGradV3EmptyTiling` 实现与注册（优先级 500） | :987-1116 |
| **`norm/batch_norm_grad_v3/op_kernel/arch35/batch_norm_grad_v3_empty.h`** | **新增**：反向空模板 kernel（填 0） | 全文件 |
| `norm/batch_norm_grad_v3/op_kernel/batch_norm_grad_v3_apt.cpp` | 新增 tilingKey 60000000 分支 | :49、:59-62 |
| `norm/batch_norm_grad_v3/op_host/op_api/aclnn_batch_norm_backward.cpp` | 空进非空出分支 + 推理分支空进守卫 + >5D 守卫 | :838-865、:745、:884 |
| `norm/batch_norm_grad_v3/tests/ut/op_host/test_batch_norm_grad_v3_tiling.cpp` | 新增 2 个空模板 tiling UT | :2658、:2758 |
| `norm/batch_norm_grad_v3/tests/ut/op_host/op_api/test_aclnn_batchnorm_backward.cpp` | 新增 4 个空进 aclnn UT | :794、:822、:848、:876 |

存量空进 UT 未改动且仍通过【实测】：`l2_batch_norm_empty_tensor`（`test_aclnn_batchnorm.cpp:591`，x=(3,5,4,0)）、`l2_batch_norm_backward_empty_mask`（`test_aclnn_batchnorm_backward.cpp:716`）等，随 5.1 的 43/43、33/33 一并通过。

---

## 5. 验证结果

### 5.1 宿主侧（op_host + op_api）

环境【实测】：本机 `ASCEND_TOOLKIT_HOME=/workspace/softmaxFusionPass/Ascend/cann-9.3.0`（混编版本，见 2.5）。

【实测】2026-10-15 全量复跑（原文档结论均得到复现）：

```text
$ bash build.sh -u --ophost --opapi --noexec --ops=batch_norm_v3,batch_norm_grad_v3
  构建成功（nn_op_host_ut / nn_op_api_ut 生成于 build/tests/ut/ 下）

$ ./build/tests/ut/op_host/nn_op_host_ut --gtest_filter='*BatchNormV3Tiling*'
  [==========] 54 tests from 1 test suite ran.   [  PASSED  ] 54 tests.

$ ./build/tests/ut/op_host/nn_op_host_ut --gtest_filter='*BatchNormGradV3*'
  [==========] 40 tests from 2 test suites ran.  [  PASSED  ] 40 tests.
  （口径说明：40 = tiling 36 + infershape 4，两文件 `grep -c "TEST_F"` 实测分别为 36 与 4；
    单看 tiling 文件是 36 个用例，勿与 40 混淆）

$ ./build/tests/ut/op_api/nn_op_api_ut --gtest_filter='*l2BatchNormTest.*'
  [==========] 43 tests from 1 test suite ran.   [  PASSED  ] 43 tests.

$ ./build/tests/ut/op_api/nn_op_api_ut --gtest_filter='*l2BatchNormBackwardTest.*'
  [==========] 33 tests from 1 test suite ran.   [  PASSED  ] 33 tests.

$ ./build/tests/ut/op_api/nn_op_api_ut --gtest_filter='l2FastBatchNormBackwardTest.arch3510_l2_batch_norm_backward_shape_error'
  [  FAILED  ] 1 test（存量失败，见 2.5）
```

新增用例覆盖路径【代码+实测】：空进非空出 950 直调 kernel（`ascend950PR_l2_batch_norm_empty_input_training` 等 3+3 个）、空进空出直接返回（`..._empty_channel_*`）、推理空进直接返回（`..._empty_input_infer`）；另有非 950 平台 Fill 兜底用例 `l2_batch_norm_backward_empty_input_fill`（范围外，仅佐证兜底分支可构建）。

UT 能力边界【代码】：op_api UT 仅执行到 `TestGetWorkspaceSize` 并断言返回 `ACL_SUCCESS`（新增用例见 `test_aclnn_batchnorm.cpp:810/:832/:854`），**不校验输出数值**；tiling UT 校验 tilingKey/多核切分覆盖（`test_batch_norm_v3_tiling.cpp:4862-4874`：`(usedCoreNum-1)*rowsPerCore + rowsPerTailCore == C`、`rowsPerLoop >= 1`、`blockDim >= 1`），不执行 kernel。**输出数值（NaN/0）正确性依赖设备级 UT，当前缺失（6.2-a）。**

### 5.2 kernel 侧

【实测·原会话】采用 tikicpulib CPU 编译环境（与 kernel UT 一致）做语法/类型校验，注入 `using namespace AscendC::Reg;`、补齐 tiling 结构桩后编译两个 apt 入口，half / float / bfloat16_t 三种 dtype 组合下正向、反向 apt 均 0 error。（命名空间差异背景见 2.5；**本次 review 未复跑该编译**，方法与结论沿用原修复会话记录，属原会话实测。）

【实测·2026-10-16】用**真实设备编译器**（`asc_opc --soc_version=Ascend950PR_9599`，注入 tiling 结构桩）逐 dtype 配置编译：batch_norm 15/15、batch_norm_grad 12/12、instance_norm 25/25 全部通过，.o 均生成。

【实测·2026-10-17 补充】针对 6.1 瑕疵修复（tiling clamp / outputMask 判空 / dimNum 守卫）后的回归：

```text
$ ./build/tests/ut/op_host/nn_op_host_ut --gtest_filter='*BatchNormV3Tiling*'   → 54/54 PASSED
$ ./build/tests/ut/op_host/nn_op_host_ut --gtest_filter='*BatchNormGradV3*'     → 40/40 PASSED
$ ./build/tests/ut/op_api/nn_op_api_ut --gtest_filter='*l2BatchNormTest.*'      → 44/44 PASSED（含新增 1-D 用例）
$ ./build/tests/ut/op_api/nn_op_api_ut --gtest_filter='*l2BatchNormBackwardTest.*' → 35/35 PASSED（含新增 null-mask / 1-D 用例）
```
修复点行号：tiling clamp（正向 `batch_norm_v3_tiling_arch35.cpp:847-850`、反向 `batch_norm_grad_v3_tiling.cpp:1119-1122`）、outputMask 判空（`aclnn_batch_norm_backward.cpp:841-845`）、`dimNum < 2` 守卫（backward :295-298 / forward :236-239）。

【实测·2026-10-17 kernel UT】五个算子的空模板 kernel UT 首次建立并全部通过（`bash build.sh -u --opkernel --soc=ascend950`，total=19 pass=19）：

| 算子 | 用例 | 覆盖 |
|------|------|------|
| batch_norm / batch_norm_grad | 各 2 个（空进非空出 + 空进空出）+ 存量 5/7 个 | 分支派发（key 800000/60000000）、tiling 解析、越界守卫（输出区前后 guard 哨兵不被改写）、空进空出不写不崩、`rowsPerLoop` 保底 |
| batch_norm_v3 / batch_norm_grad_v3 | 各 2 个（新建 arch35 测试，直接 include 生产 apt 入口） | 同上（key 800000/60000000） |
| instance_norm | 2 个（r==0 / N==0） | r==0 填 NaN 路径、N==0 no-op 路径（key 50000） |

**数值（NaN/0）验证的局限**：本机 UT 环境下 kernel 的 copy 指令经 npuchk 模拟器执行（`build/tests/ut/op_kernel/npuchk/*.cce` 可见 `vdup nan` 与 `copy_ubuf_to_gm_align_v2` 指令流及参数均正确），但**写入不落回 host 侧 GmAlloc 内存**，故数值断言默认置于 `EMPTY_KERNEL_WRITE_VERIFY` 宏后（关闭）；参照算子 `add_rms_norm_cast` 的 reduce_empty 用例在相同框架下数值验证可通过（其环境行为差异未完全定位），写入可见的环境可打开该宏启用数值断言。空进空出用例的全量哨兵校验（不写任何字节 + 不崩溃）在本环境即有效。

顺带修复的存量问题：
1. **batch_norm 的 tiling/kernel UT 此前从未构建/运行**（`tests/ut/op_host/arch35/` 缺 CMakeLists.txt；op_kernel 目录测试文件名与框架 glob 规则 `test_<kernel_cpp_name>*` 不匹配）——本次迁移到 `arch35/` + `MULTI_KERNEL_TARGET` + 直接 include apt 入口（照 `add_rms_norm_cast` 范式），存量用例首次纳入运行并通过；
2. **batch_norm_grad 的 kernel UT 同样从未运行**（`kernel_cpp_name=batch_norm_grad_apt`，而存量文件名为 `test_batch_norm_grad.cpp`，glob 不匹配）——同样迁移修复，存量 7 个用例首次运行并通过；
3. batch_norm_grad_v3 的 UT tiling_def 结构与现有 kernel 字段不一致（`numBlocks`/`binAddCacheBufferCount` 等缺失），按 op_host 定义全量重写。

---

## 6. 已知风险与遗留事项

### 6.1 本次 review 新识别的风险（均建议跟进，按优先级排序）

**a) 【推演·高】空进空出（C==0）GEIR 路径 kernel Init 存在除零，未经设备实测**

推理链条（各环节均有代码依据，最终结论未运行验证）：

1. 【代码+实测】空模板接管 a==0（让位条件 `r1*r0*a != 0`，`batch_norm_v3_tiling_arch35.cpp:808-810`；反向 `batch_norm_grad_v3_tiling.cpp:1078-1082`），且 UT 断言并通过：C=0 时 tiling 成功、tilingKey=800000/60000000、blockDim>=1（`test_batch_norm_v3_tiling.cpp:4970-4972`、`test_batch_norm_grad_v3_tiling.cpp:2851-2853`）——即 GEIR 流程下 kernel 会被拉起（"GE 按 tiling 的 blockDim 拉起 kernel"为【约定】，未实测）；
2. 【代码】`DoOpTiling` 对 a==0 产出 `rowsPerLoop=0`（正向 :831-846、反向 :1070-1086 的推导链，见 3.1.1）；
3. 【代码】kernel `Init` 中 `loopCount_ = (rowsThisCore_ + rowsPerLoop_ - 1) / rowsPerLoop_;` **除以 0**（`batch_norm_v3_empty.h:55`、`batch_norm_grad_v3_empty.h:57`），且随后 `pipe_.InitBuffer(queue, 1, 0)` 为 0 字节 buffer（正向 :61-62、反向 :61）；
4. 【代码】`Process()` 的 `rowsThisCore_ <= 0` 守卫（正向 :68、反向 :67）位于 Init 除法**之后**，无法兜底；
5. 【代码·佐证】UT 断言不对称：正向 `empty_input` 用例断言 `rowsPerLoop >= 1`（`test_batch_norm_v3_tiling.cpp:4873`），而 `empty_channel`（C=0）用例（:4878-4973）无此断言——侧面印证 a==0 时 rowsPerLoop 为 0。

暴露面评估【代码】：aclnn 流程对 C==0 直接返回（3.2.1），**不会**触发；仅 GEIR 流程 `x=(N,0,H,W)`（或 dy 同形）触发。
**【已修复 2026-10-17】**采用 tiling 侧 clamp 方案：`DoOpTiling` 在 a/aDim==0 时将 `rowsPerLoop` 保底为 1（正向 `batch_norm_v3_tiling_arch35.cpp:847-850`、反向 `batch_norm_grad_v3_tiling.cpp:1119-1122`），kernel 侧除法即安全（rowsThisCore_=0 时 loopCount_=0，`Process` 的 `rowsThisCore_ <= 0` 守卫兜底不搬运；kernel 文件未改动）。【实测】UT 锁定：两个 `empty_channel` 用例均新增 `rowsPerLoop >= 1` 断言（`test_batch_norm_v3_tiling.cpp:4977`、`test_batch_norm_grad_v3_tiling.cpp:2868`）并通过（5.1）。

**b) 【代码·中】空模板不区分训练/推理，与 aclnn 推理语义不一致**

- 空模板 tiling 只读 epsilon/momentum、不读 `is_training`（`batch_norm_v3_tiling_arch35.cpp:783-789`，注释明言"空模板不区分训练/推理"）；
- aclnn 推理+空进直接返回、不写统计输出（3.2.1，:289-292）；既有推理 kernel 本也不写 (C,) 统计输出（`batch_norm_v3_infer.h:46-47`）；
- 但 GEIR 推理+空进（C>0）会命中空模板并**向 mean_out/variance_out/save_mean/save_rstd 填 NaN**（`batch_norm_v3_empty.h:57-60、:91-96`）——同一场景 L0（aclnn）与 GEIR 行为不一致，且 eval 语义下 running 统计被写成 NaN 不符合"推理不更新统计量"的常规语义【约定】。
- 待确认【推演】：GEIR 推理图是否实际消费 mean_out/variance_out（若被图优化剪除则无实际影响），未验证。
- **【决策 2026-10-17】暂不处理**：保持统一填 NaN 的现状，留待推理语义确认后再改（改动点为空模板 tiling 读取 `is_training` 并在推理时跳过填值）。

**c) 【代码·低】反向 aclnn 空进分支解引用 outputMask 早于判空（本次改动新引入）**

- 空进分支（:838）在 :841-843 解引用 `(*outputMask)[GRAD_WEIGHT_INDEX / GRAD_BIAS_INDEX]`；
- outputMask 判空在 `CheckMaskNotNull`（定义 :76，判空 :79），经 `CheckParams`（:366）调用，而 `CheckParams` 位于空进分支**之后**（:866）；
- 【代码·基线对比】修复前该分支（基线 :836-840）不解引用 outputMask。新暴露面：input 为空 + outputMask==nullptr 时空指针崩溃，而非返回 `ACLNN_ERR_PARAM_NULLPTR`。
- 同类问题【代码+推演】：`GetDimC` / `GetBatchNormDimC` 直接取 `viewShape[1]`，1-D 空 tensor（dimNum==1）时数组越界；`op::Shape::operator[]` 越界的具体行为（断言/UB）未验证。修复前空进分支不取 C，亦属新增暴露面。
- **【已修复 2026-10-17】**空进分支前补 outputMask 判空（`aclnn_batch_norm_backward.cpp:841-845`，返回 `ACLNN_ERR_PARAM_NULLPTR` 而非崩溃）；`GetDimC`/`GetBatchNormDimC` 增加 `dimNum < 2 → 0` 守卫（backward :295-298 / forward :236-239，按空进空出直接返回）。【实测】新增 3 个 UT 锁定：`l2_batch_norm_backward_empty_input_null_mask`（期望 `ACLNN_ERR_PARAM_NULLPTR`，`test_aclnn_batchnorm_backward.cpp:904`）、`..._empty_input_1d` ×2（期望 SUCCESS，:932 与 `test_aclnn_batchnorm.cpp:859`）均通过（5.1）。

### 6.2 原报告遗留事项（保留，补充证据标注）

**a) kernel 设备级 UT 缺失**：~~两算子的 `tests/ut/op_kernel/CMakeLists.txt` 目前只注册 910B1（非 apt kernel）~~ **【已解决 2026-10-17】**五算子空模板 kernel UT 已建立（v3 对新增 950 `MULTI_KERNEL_TARGET` 注册 + arch35 测试；BN/BNG/IN 迁移修复存量"从未构建/运行"问题），19/19 通过（5.2）。覆盖：分支派发、tiling 解析、越界守卫、空进空出 no-op 不崩、除零保底。**剩余局限**：NaN/0 写出数值在本 UT 环境受 npuchk 模拟器限制不可见（见 5.2 的 `EMPTY_KERNEL_WRITE_VERIFY` 说明），如需数值级验证需在写入可见环境打开该宏或上真机跑 L2。

**b) 其它 batchnorm 变体**：`batch_norm`（GEIR，TF 风格）、`batch_norm_grad`、`batch_norm_ext2`、`batch_norm3_d(_grad)`、`quantized_batch_norm` 等推测在 950 上存在同类的空进非空出结构。【推演·未逐一核对】依据仅为这些变体同样有 (C,) 形状的统计/梯度输出（接口形态类比），本次未逐一检查其代码，建议按同一范式排查。

**c) 存量 UT 失败**：`l2FastBatchNormBackwardTest.arch3510_l2_batch_norm_backward_shape_error`（950 用例）基线即失败，建议单独跟进。证据见 2.5（本次复跑仍 FAILED + 相关文件未修改的代码论证）。

**d) 构建配置**：建议补齐 `op_kernel/CMakeLists.txt`（参考 `non_zero`），使 950 的 apt kernel 能在本地构建流程中被编译与校验。【实测】两算子当前缺失该文件（2.5）。

### 6.3 范围外说明（非 950 平台，仅记录代码事实，不作分析）

- **非 950 平台 kernel 无空模板**：非 apt 入口 `batch_norm_v3.cpp` 的 tilingKey 分支为 1000-1003 等 welford key（:63-78），无 800000/60000000 分支（`grep` 命中 0，【实测】）；aclnn 侧对其保留 Fill 兜底（正向 `aclnn_batch_norm.cpp:302-323`、反向 `aclnn_batch_norm_backward.cpp:851-858`）。
- **空模板架构守卫的边界**：`if (platformInfoPtr != nullptr)` 包住整个架构判断（正向 `batch_norm_v3_tiling_arch35.cpp:773-781`、反向 `batch_norm_grad_v3_tiling.cpp:996-1004`），platformInfo 为空时任何架构都被空模板接管——对 950 行为正确无影响，仅非 950 平台存在"运行期找不到 800000/60000000 分支"的理论风险（触发概率低，【推演】）。
- **空模板让位后非 950 平台的正向 tiling 拒绝点未核实**：反向有明确报错（`batch_norm_grad_v3_tiling.cpp:318-320`【代码】）；正向 910B 路径（welford/full_reduce 模板）`grep "GetDim(i) <= 0|CheckShape|<= 0"` 无命中（【实测】），属存量行为，本次未改动、未验证。
