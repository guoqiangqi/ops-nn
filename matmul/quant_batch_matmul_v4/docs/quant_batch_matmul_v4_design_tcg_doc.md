# FPA8W4 (T-CG 量化) 场景设计文档

> A8W4 = Activation 8bit (per-tensor) × Weight 4bit (per-channel+pergroup)。
> A5(arch35) 平台上 FP8×FP4 的 A8W4 场景对应 **T-CG 量化模式**。
> 自顶向下，从入口到 kernel，每步带源码。

---

## 1. 什么是 T-CG 量化

来自 `ops-nn/docs/zh/context/quant_mode_introduction.md:56`：

```
pertensor-perchannel-pergroup量化模式（简称T-CG量化模式）
```

即：左矩阵 per-tensor，右矩阵 per-channel + pergroup。

来自 `docs/aclnnQuantMatmulV5.md:944-965` 的 T-CG 约束：

```
| x1          | x2        | x1Scale | x2Scale         | yScale      | bias | out          |
| FLOAT8_E4M3 | FLOAT4_E2M1 | null  | BFLOAT16/FLOAT16 | INT64/UINT64 | null | BFLOAT16/FP16 |

x1 shape: (m, k)
x2 shape: (n, k), transposeX2=true
x2Scale shape: (n, ceil(k/32)), groupSize=[0,0,32]
yScale shape: (1, n)
```

计算公式（`README.md:108-112`）：

```
out = (x1 @ (x2 * x2Scale)) * yScale
```

- x1 是 FP8（per-tensor，无需 x1Scale，scale 融合进 yScale）
- x2 是 FP4，在 K 轴按 32 分组，每组乘 x2Scale（per-channel+pergroup）
- yScale 对 matmul 结果做 per-channel 反量化（包含 x1 的 per-tensor scale）

---

## 2. 入口：用户调用

文件 `op_host/op_api/aclnn_quant_matmul_v5.cpp:1189-1227`：

```cpp
aclnnStatus aclnnQuantMatmulV5GetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2,
    const aclTensor* x1Scale, const aclTensor* x2Scale,
    const aclTensor* yScale, const aclTensor* x1Offset,
    const aclTensor* x2Offset, const aclTensor* yOffset,
    const aclTensor* bias, bool transposeX1, bool transposeX2,
    int64_t groupSize, aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510) {
        OP_CHECK_NULL(x2, return ACLNN_ERR_PARAM_NULLPTR);
    }
    auto uniqueExecutor = CREATE_EXECUTOR();
    auto ret = aclnnQuantMatmulGetWorkspaceSizeCommonProcess(
        inputTuple, quantTuple, attrTuple, out, uniqueExecutor.get());
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACL_SUCCESS;
}
```

### 2.1 场景识别

文件 `aclnn_quant_matmul_v5.cpp:69-81`：

```cpp
// 判断是否是 A8W4 浮点场景（FP8×FP4）
static inline bool isA8W4Float(const aclTensor* x1, const aclTensor* x2)
{
    return (x1 是 FP8) && (x2 是 FP4);
}

// 判断是否是 T-CG 子场景：无 x1Scale
static inline bool isA8W4FloatTCG(const aclTensor* x1, const aclTensor* x2, const aclTensor* x1Scale)
{
    return x1->GetDataType() == op::DataType::DT_FLOAT8_E4M3FN &&
           x2->GetDataType() == op::DataType::DT_FLOAT4_E2M1 &&
           x1Scale == nullptr;    // x1的scale是乘到scale2上的，不会单独传，所以这个条件是为了区分TCG和MX量化
}
```

* [ ]  2.2 aclnnQuantMatmulGetWorkspaceSizeCommonProcess

这是第一段接口的核心处理函数，文件 `aclnn_quant_matmul_v5.cpp:1063-1183`。对于 A8W4 T-CG 场景，它按以下步骤执行：

**Step 1: 参数存在性校验**（`:1081`）

```cpp
bool isA8W4 = false;
CHECK_RET(CheckInputExistence(inputTensors, quantTensors, out, isA8W4), ACLNN_ERR_PARAM_NULLPTR);
```

`CheckInputExistence`（`:245-283`）内部设置 `isA8W4 = isA8W4Float(x1, x2)`，并校验：

- A8W4 场景下 `x2Offset` 必须为 null（`:272-276`）
- 非 A8W4 场景下 `yScale` 必须为 null（`:262-266`）

**Step 2: 推断 groupSize**（`:1084-1087`）

```cpp
bool isA8W4F = isA8W4Float(x1, x2);
if (isA8W4F) {
    CHECK_RET(A8W4InferGroupSize(groupSize), ACLNN_ERR_PARAM_INVALID);
}
```

`A8W4InferGroupSize`（`:1045-1061`）从 groupSize 中解析出 groupSizeK/N/M，校验 groupSizeM 和 groupSizeN 为 0 或 1，然后把 groupSize 简化为只保留 groupSizeK（T-CG 场景 groupSizeK=32）：

```cpp
static inline bool A8W4InferGroupSize(int64_t& groupSize)
{
    uint64_t groupSizeK = groupSize & GROUP_MKN_BIT_SIZE;       // 低16位
    uint64_t groupSizeN = (groupSize >> 16) & GROUP_MKN_BIT_SIZE;
    uint64_t groupSizeM = (groupSize >> 32) & GROUP_MKN_BIT_SIZE;
    if (!validGroupSize(groupSizeM, groupSizeN)) { return false; }  // groupSizeM/N 必须是 0(自动推导) 或 1(per-tensor)
    groupSize = groupSizeK;  // 只保留 K 方向的 group size
    return true;
}
```

**Step 3: A5 平台空 tensor 检查**（`:1088-1108`）

```cpp
if (op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510 && !isPseudoQuant) {
    // 检查 M 或 N 是否为 0，是则直接返回
}
```

**Step 4: 格式处理**（`:1112-1128`）

```cpp
auto reformatedX1 = SetTensorToNDFormat(x1);  // x1 转 ND 格式
// A8W4 场景下 x2 不做格式转换（isA8W4F 为 true 时跳过 SetTensorToNDFormat）
if (!isA8W4F) {
    reformatedX2 = SetTensorToNDFormat(x2);
}
```

**Step 5: yScale 类型转换**（`:1136-1138`）

```cpp
if (isA8W4) {
    A8W4ProcessYScaleTensor(x1Scale, yScale);
}
```

`A8W4ProcessYScaleTensor`（`:1027-1038`）在 A5 平台上把 yScale 的 INT64 转成 UINT64：

```cpp
static void A8W4ProcessYScaleTensor(const aclTensor* x1Scale, const aclTensor* yScale)
{
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510) {
        // A8W4场景输入的INT64转为UINT64
        if (x1Scale == nullptr && yScale != nullptr && yScale->GetDataType() == op::DataType::DT_INT64) {
            auto castedYScale = const_cast<aclTensor*>(yScale);
            castedYScale->SetDataType(op::DataType::DT_UINT64);
        }
    }
}
```

**Step 6: x2Scale 类型转换**（`:1150`）

```cpp
auto castedScale = ProcessScaleTensor(reformatedX2Scale);
```

`ProcessScaleTensor`（`:1018-1025`）把 x2Scale 的 INT64 转成 UINT64：

```cpp
static aclTensor* ProcessScaleTensor(const aclTensor* scale)
{
    auto castedScale = const_cast<aclTensor*>(scale);
    if (castedScale->GetDataType() == op::DataType::DT_INT64) {
        castedScale->SetDataType(op::DataType::DT_UINT64);
    }
    return castedScale;
}
```

**Step 7: 参数校验**（`:1155-1161`）

```cpp
QuantMatmulChecker qmmV3Checker(inputTuple, quantTuple, boolsTrans, out, false, ...);
qmmV3Checker.Init();
ret = CheckParams(qmmV3Checker, isA8W4I, isA8W4F);
```

**Step 8: 调用 l0 算子**（`:1164-1168`）

```cpp
if (isA8W4 || isA8W8Perblock || isA4W4PergroupNonSymmetric) {
    // 调用 l0 算子 QuantBatchMatmulV4 进行计算
    matmulRet = l0op::QuantBatchMatmulV4(
        reformatedX1, reformatedX2, reformatedBias, reformatedX1Scale, castedScale,
        reformatedYScale, x1Offset, x2Offset, yOffset, nullptr,
        dtype, -1, transposeX1, transposeX2, groupSize, executor);
}
```

对于 T-CG 场景，传入的参数：

- `reformatedX1`：FP8 x1（ND 格式）
- `reformatedX2`：FP4 x2
- `reformatedX1Scale`：null（T-CG 无 x1Scale）
- `castedScale`：x2Scale（BF16/FP16，可能从 INT64 转为 UINT64）
- `reformatedYScale`：yScale（UINT64，可能从 INT64 转换）
- `groupSize`：32（T-CG 的 groupSizeK）

- [ ]  总结：这部分做的工作就是，你现在需要调用Q8W4的模块，那么你的输入就得满足这个kernel模板的要求，你满足了我再去调用op_host分配tiling。

---

## 3. Host 侧：Tiling 流程

### 3.1 Tiling 注册

文件 `op_host/op_tiling/quant_batch_matmul_v4_tiling_registry.cpp:118-120`：

```cpp
IMPL_OP_OPTILING(QuantBatchMatmulV4)
    .Tiling(QuantBatchMatmulV4TilingFunc)
    .TilingParse<QuantBatchMatmulV4CompileInfo>(TilingParseForQuantBatchMatmulV4);
```

### 3.2 编译期：提取硬件信息

文件 `quant_batch_matmul_v4_tiling_registry.cpp:82-116`：

```cpp
ge::graphStatus TilingParseForQuantBatchMatmulV4(gert::TilingParseContext* context)
{
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();  // A5: aicNum*2
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    ascendcPlatform.GetCoreMemSize(CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(CoreMemType::L1, compileInfoPtr->l1Size);   // 512KB
    ascendcPlatform.GetCoreMemSize(CoreMemType::L0_C, compileInfoPtr->l0cSize); // 256KB
    ascendcPlatform.GetCoreMemSize(CoreMemType::L0_A, compileInfoPtr->l0aSize); // 64KB
    ascendcPlatform.GetCoreMemSize(CoreMemType::L0_B, compileInfoPtr->l0bSize); // 64KB
    compileInfoPtr->socVersion = ascendcPlatform.GetSocVersion();
    return ge::GRAPH_SUCCESS;
}
```

### 3.3 运行期：选 Tiling 模板

文件 `quant_batch_matmul_v4_tiling_registry.cpp:77-79`。A5 走 else 分支：

```cpp
// ===== A5 走这里 =====
std::vector<int32_t> registerList = {
    BASIC_PERBLOCK_PRIORITY,       // 0: G-B (INT8×INT8) → IsCapable=false
    PERGROUP_ARCH35_PRIORITY,      // 6: INT4 K-G → IsCapable=false
    WEIGHT_QUANT_MX_SWAT_PRIORITY, // 7: MX (E8M0 scale) → IsCapable=false
    REG_BASE_PRIORITY              // 1: catch-all → IsCapable=true ✓
};
return TilingRegistry::GetInstance().DoTilingImpl(context, registerList);
```

`DoTilingImpl` 遍历逻辑在 `ops-nn/common/inc/op_host/tiling_templates_registry.h:150-167`：

```cpp
for (auto priorityId : priorities) {
    auto templateFunc = tilingCaseIter->second(context);
    ge::graphStatus status = templateFunc->DoTiling();  // 内部先调 IsCapable
    if (status == ge::GRAPH_SUCCESS) { return status; }  // 成功就返回
    // GRAPH_PARAM_INVALID = 不匹配，继续下一个
}
```

### 3.4 RegBase Tiling

文件 `op_host/op_tiling/arch35/quant_batch_matmul_v4_reg_base_tiling.cpp`。

**IsCapable**（始终 true，兜底）：

```cpp
bool QuantBatchMatmulV4RegBase::IsCapable() { return true; }
```

**DoOpTiling**（`:25-78`）：

```cpp
ge::graphStatus QuantBatchMatmulV4RegBase::DoOpTiling()
{
    CustomCheck();    // 校验 A8W4 参数
    CheckCoreNum();   // 校验 aivNum == 2*aicNum

    // A5 平台参数
    PlatformParam platformParam = {
        aicNum_, aicNum_,
        aicoreParams_.ubSize, aicoreParams_.l1Size,
        L0A_SIZE_V100(65536), L0B_SIZE_V100(65536), L0C_SIZE_V100(262144),
        CACHE_LINE_V100(256), MIN_CACHE_LINE_V100(128),
        FREQUENCY_v100(1.6), HBM_BANDWIDTH_V100(1.6), L2_BANDWIDTH_V100(5.4)
    };
    tilingSolver_.SetPlatformParam(platformParam);
    tilingSolver_.SetQuantType(antiQuantType == QuantType::MX);  // T-CG 不是 MX
    tilingSolver_.SetDtypeBits(aDtypeBits, bDtypeBits, biasDtypeBits, B64_BITS);

    // 搜索最优基本块
    tilingSolver_.GetBasicBlockTiling();
    SetMatmulTiling();  // 映射到 tilingData， 这里就和教程中一样，在DoOptiling函数中调用了buildtilingdata，把数值赋给tildData结构体
    SetBubTiling();     // 计算 UB block size
    return ge::GRAPH_SUCCESS;
}
```

### 3.5 TilingData 结构

文件 `op_kernel/arch35/quant_batch_matmul_v4_tiling_data_apt.h`：

```cpp
struct QuantBatchMatmulV4TilingDataParams {
    TCubeTiling matmulTiling;        // baseM, baseN, baseK, stepKa, stepKb, usedCoreNum 等
    uint8_t cubeNumBlocksM, cubeNumBlocksN;
    uint8_t vecCoreParallel;         // 双 AIV 核并行模式
    uint16_t AL1Pingpong, BL1Pingpong;  // L1 缓冲数（最多 4）
    uint16_t nBubSize, kBubSize;     // UB block size（权重反量化用）
    // ...
};
```

---

## 4. Kernel 入口

文件 `op_kernel/arch35/quant_batch_matmul_v4.cpp:123-218`。

FPA8W4 不是 INT8×INT8、不是 INT4×INT4，走 else 分支。编译期 `ORIG_DTYPE_X2 == DT_FLOAT`（FP4_E2M1 内部用 FLOAT 打包表示），触发 `:59-62` 的重定义：

```cpp
#if defined(ORIG_DTYPE_X2) && defined(DT_FLOAT) && ORIG_DTYPE_X2 == DT_FLOAT
#undef DTYPE_X2
#define DTYPE_X2 fp4x2_e2m1_t    // FP4 类型
#endif
```

然后根据 `QUANT_TYPE` 分发（`:180-186`）：

```cpp
if constexpr (QUANT_TYPE == QBMMV4_PER_GROUP) {
    constexpr bool isTransA = TRANS == QBMMV4_A_TRANS || TRANS == QBMMV4_ALL_TRANS;
    constexpr bool isTransB = TRANS == QBMMV4_B_TRANS || TRANS == QBMMV4_ALL_TRANS;
    QuantBatchMatmulV4::Arch35::InvokeWeightQuantBmmOpImpl<
        QuantBatchMatmulV4PerChannelKernel<
            DTYPE_X1, DTYPE_X2, DTYPE_BIAS, DTYPE_Y,
            isTransA, isTransB, false,
            QuantType::PER_GROUP, DTYPE_Y, WEIGHTNZ>>(
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset,
        y_offset, y, workspace, tiling);
}
```

### 4.1 InvokeWeightQuantBmmOpImpl

文件 `arch35/quant_batch_matmul_v4.cpp:92-108`。

这个函数是从 kernel 入口 `quant_batch_matmul_v4()` 到具体 kernel 实现 `PerChannelKernel` 之间的**包装层**，负责做三件准备工作，然后启动 kernel：

```cpp
template <class TemplateClass>
__aicore__ inline void InvokeWeightQuantBmmOpImpl(...)
{
    // 1. 从 workspace 中获取用户可用的 workspace 地址
    //    workspace 分为系统预留和用户可用两部分，GetUserWorkspace 返回用户部分
    GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);

    // 2. 创建 TPipe 对象，用于管理 L1/UB 等 buffer 的分配
    AscendC::TPipe tPipe;

    // 3. 设置任务类型为 MIX_AIC_1_2，即 1 个 AIC + 2 个 AIV
    //    这是 A5 平台的核心架构特征，决定了后续 AIC/AIV 的协同方式
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    // 4. 从 tiling（GM 中的 TilingData）解析出结构化的 tiling 参数
    //    QuantBatchMatmulV4TilingDataParams 就是 Host 侧 RegBase tiling 填充的那个结构体
    GET_TILING_DATA_WITH_STRUCT(qbmmv4_tiling::QuantBatchMatmulV4TilingDataParams, tilingDataIn, tiling);

    // 5. 实例化 kernel 对象（TemplateClass = QuantBatchMatmulV4PerChannelKernel）
    //    Init 绑定所有 GM 地址、分配 L1/UB buffer、初始化 MatMul 对象
    //    Process 执行主循环：AIC 做 MMAD，AIV 做 FP4→FP8 反量化
    TemplateClass op;
    op.Init(x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, y, userWS, &tilingDataIn, &tPipe);
    op.Process();
}
```

`TemplateClass` 由调用处传入，对于 A8W4 T-CG 场景就是 `QuantBatchMatmulV4PerChannelKernel`（见 `:184`）。这个模板参数设计使得同一个包装函数可以服务不同的 kernel 实现。

---

## 5. Kernel 实现：PerChannelKernel

文件 `op_kernel/arch35/quant_batch_matmul_v4_perchannel.h`。

继承自 `QuantBatchMatmulV4RegBaseCommonKernel`（`quant_batch_matmul_v4_reg_base_common.h`，1619 行）。

### 5.1 InitInputs — 绑定 GlobalTensor

文件 `reg_base_common.h:402-411`：

```cpp
void InitInputs(GM_ADDR x1, GM_ADDR x2, GM_ADDR x1_scale, GM_ADDR x2_scale,
                GM_ADDR x2_offset, GM_ADDR y_scale, GM_ADDR y_offset, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace)
{
    xGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ xType*>(x1));           // x1: FP8
    wGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ wType*>(x2));           // x2: FP4 (fp4x2_e2m1_t)
    yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ yType*>(y));            // y: BF16/FP16
    biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ biasType*>(bias));
    x1ScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ scaleType*>(x1_scale));  // T-CG: null
    x2ScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ scaleType*>(x2_scale));  // x2Scale: BF16/FP16
    addGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ xType*>(x2_offset));
    quantScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(y_scale));  // yScale: 绑定到 quantScaleGlobal_
}
```

关键：**y_scale 绑定到 `quantScaleGlobal_`**（`:411`），后续在 AIC 侧通过 `SetQuantVector` 传给硬件。

### 5.2 Process — 主循环

文件 `perchannel.h:256-282`：

```cpp
__aicore__ inline void Process()
{
    uint64_t usedCoreNum = cubeNumBlocksM * cubeNumBlocksN;
    if (curBlockIdx_ >= usedCoreNum) { return; }

    TEventID eventIdsMte1ToMte2[MAX_AL1_BUF_NUM];
    this->InitSync(eventIdsMte1ToMte2);

    while (this->IterMatmulOut()) {  // 遍历 M/N 方向 block
        for (int32_t kFactorIdx = 0; kFactorIdx < this->kSingleCoreIterNum_; kFactorIdx++) {
            this->GetAL1(kFactorIdx, eventIdsMte1ToMte2);  // AIC: GM→L1 搬运 x1 (Nd2Nz)
            this->GetBL1(kFactorIdx);                       // AIV: FP4→FP8 反量化→L1; AIC: 等待
            this->IterateMatmul(kFactorIdx);                // AIC: MMAD + SetQuantVector(yScale)
            this->PostProcess(kFactorIdx, eventIdsMte1ToMte2);  // 同步 + Ping-Pong
        }
        if ASCEND_IS_AIC {
            mmObj_.GetTensorC(this->yGlobal_[outOffset]);  // 输出到 GM
        }
    }
    this->EndSync(eventIdsMte1ToMte2);
}
```

### 5.3 GetBL1 — AIV 反量化 + AIC 等待

文件 `perchannel.h:288-309`：

```cpp
__aicore__ inline void GetBL1(int64_t kFactorIdx)
{
    this->kBL1Offset_ = kFactorIdx / kBl1Factor_ * kBL1Size_;
    this->kBL1Len_ = Min(tiling_->kSize - kBL1Offset_, kBL1Size_);
    this->nBL1Offset_ = nBlockOffset_ + curNL1Idx_ * matmulTiling.baseN;
    if (kFactorIdx % kBl1Factor_ != 0) { return; }

    if ASCEND_IS_AIV {
        // AIV: 从 GM 读 FP4 权重 → UB 反量化为 FP8 → 写入 L1
        this->CopyUb2L1();  // 内部包含 WaitForCube 和 NotifyCube 同步
    } else {
        // AIC: 等待 AIV 完成反量化
        this->WaitForVector(curBL1BufIdx_);
    }
}
```

### 5.4 CopyUb2L1 → VectorProcess → BL1Process

文件 `reg_base_common.h:1235-1270`：

```cpp
void CopyUb2L1()
{
    vecKBL1Len_ = kBL1Len_;
    vecNBL1Len_ = nBL1Len_;
    if (likely(tiling_->BL1Pingpong == QUADRUPLE_BUFFER)) {
        TwoVectorCoreSplit();   // 两个 AIV 核分配工作
        VectorProcess();
    } else if (tiling_->BL1Pingpong == DOUBLE_BUFFER) {
        if (curBL1BufIdx_ == GetSubBlockIdx()) {
            VectorProcess();
        }
    }
    // ...
}

void VectorProcess()
{
    WaitForCube();   // 等 AIC 通知可以写 L1
    BL1Process(curBL1BufIdx_, nBL1Offset_, kBL1Offset_, kBL1Len_, baseUseN_);  // 反量化核心
    NotifyCube();    // 通知 AIC 反量化完成
}
```

### 5.5 BL1Process — FP4→FP8 反量化核心流程

文件 `reg_base_common.h:868-915`（以 NK 布局为例）：

```cpp
void BL1ProcessNK(uint64_t curBL1BufIdx, int64_t nBL1Offset, int64_t kBL1Offset, int32_t kL1Len, int32_t nL0Len)
{
    int64_t bubNFactor = CeilDiv(vecNBL1Len_, tiling_->nBubSize);
    int64_t bubKFactor = CeilDiv(vecKBL1Len_, tiling_->kBubSize);
    // 由于一次cube加载是L1，但是UB非常小无法容纳下一个L1块，所以要切成UB小块，到UB去做反量化
    for (int32_t bubNLoopIdx = 0; bubNLoopIdx < bubNFactor; bubNLoopIdx++) {
        int64_t bubNOffset = nBL1Offset + bubNLoopIdx * tiling_->nBubSize;
        int32_t bubNLen = Min(vecNBL1Len_ - bubNLoopIdx * tiling_->nBubSize, tiling_->nBubSize);
        for (int32_t bubKLoopIdx = 0; bubKLoopIdx < bubKFactor; bubKLoopIdx++) {
            int64_t bubKOffset = kBL1Offset + bubKLoopIdx * tiling_->kBubSize;
            int32_t bubKLen = Min(vecKBL1Len_ - bubKLoopIdx * tiling_->kBubSize, tiling_->kBubSize);

            // 1. 加载 scale/offset
            CopyInScaleOffset(bubNOffset, bubNLen, bubNLoopIdx, bubKLoopIdx, bubKOffset, bubKFactor);

            // 2. 反量化：FP4 → FP8
            MovWeightAndCompute(bubKOffset, bubNOffset, bubKLen, bubNLen);

            // 3. 写入 L1
            CopyVecOut2L1(l1Offset, weightOutUb_[weightOutUbOffset], bubKLen, bubNLen);
        }
    }
}
```

`MovWeightAndCompute`（`:851-862`）：

```cpp
void MovWeightAndCompute(int64_t bubKOffset, int64_t bubNOffset, int32_t bubKLen, int32_t bubNLen)
{
    CopyInTensorWeight(bubKOffset, bubNOffset, bubKLen, bubNLen);  // GM FP4 → UB
    SetFlag<HardEvent::MTE2_V>(ubBufIdx_);
    WaitFlag<HardEvent::MTE2_V>(ubBufIdx_);
    AntiQuantCompute(bubKOffset, bubNLen, bubKLen);  // FP4 → FP8 反量化（MicroAPI）
    SetFlag<HardEvent::V_MTE3>(ubBufIdx_);
}
```

### 5.6 AntiQuantCompute — FP4→FP8 反量化

文件 `reg_base_common.h:1559-1618`：

```cpp
void AntiQuantCompute(int32_t bubKOffset, int32_t bubNLen, int32_t bubKLen)
{
    if constexpr (IsSameType<wType, fp4x2_e2m1_t>::value) {  // A8W4: FP4 权重
        // 计算 UB 偏移
        weightInUbBaseAddr_ = (__local_mem__ int8_t*)weightInUb_[weightInUbOffset].GetPhyAddr();
        scaleBaseAddr1_ = (__local_mem__ scaleType*)scaleInUb_[scaleUbOffset].GetPhyAddr();
        weightOutUbAddr_ = (__local_mem__ xType*)weightOutUb_[weightOutUbOffset].GetPhyAddr();

        if constexpr (bTrans) {
            if constexpr (antiQuantType == QuantType::PER_GROUP || antiQuantType == QuantType::MX) {
                if constexpr (!weightNz) {
                    // T-CG 走这里：PER_GROUP + 非 NZ + 转置
                    AntiQuantComputeNKGroup(bubKOffset, bubNLen, bubKLen);  // :1600
                }
            }
        }
    }
}
```

`AntiQuantComputeNKGroup` 调用 `quant_batch_matmul_v4_vf.h` 中的 MicroAPI 函数完成 FP4→FP8 转换。

### 5.7 AntiQuantComputeNormal — MicroAPI 实现

文件 `reg_base_common.h:1409-1478+`：

```cpp
void AntiQuantComputeNormal(int32_t bubKOffset, int32_t bubNLen, int32_t bubKLen)
{
    static_assert(SupportType<wType, fp4x2_e2m1_t>(), "only support fp4x2_e2m1_t");

    // groupSize=32，一次处理 K 轴 512 个元素（16 个 group）
    uint32_t mainGroupNum = bubKLen / this->tiling_->groupSize;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint8_t> wLoad0, wLoad1, ...;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<uint8_t, MaskPattern::ALL>();

        // 一次处理一个 N 轴
        for (uint16_t outIdx = 0; outIdx < outExtend; ++outIdx) {
            // 一次处理 K 轴 512 个 element，groupSize=32，加载 16 个 Scale
            for (uint16_t repeatIdx = 0; repeatIdx < innerExtend; ++repeatIdx) {
                // 从 UB 加载 FP4 数据（按 INT8 搬运，2个FP4打包成1个INT8）
                MicroAPI::DataCopy(wLoad0, weightInUbBaseAddr, aregWeightB8);

                // 提取 FP4 的 E/M 位
                MicroAPI::ShiftRight(wShr, wLoad0, wdup0, preg);  // 右移提取高位
                MicroAPI::And(wShr, wShr, wdup1, preg);
                MicroAPI::ShiftLeft(wShl, wLoad0, wdup2, preg);   // 左移提取低位
                MicroAPI::And(wShl, wShl, wdup1, preg);

                // 提取 S（符号位）
                // ... 组合成 FP8 格式

                // 乘 scale（pergroup，每 32 个元素一个 scale）
                // ... MicroAPI::Mul

                // 存储到 weightOutUb（FP8 格式）
                // ... MicroAPI::Store
            }
        }
    }
}
```

**反量化过程总结**：

1. 从 GM 读 FP4 权重到 UB（按 INT8 搬运，2 个 FP4 打包成 1 个 INT8）
2. 在 UB 上用 MicroAPI 解包 FP4，乘 x2Scale（pergroup，每 32 个元素一个 scale），转成 FP8
3. 把 FP8 结果写入 L1，供 AIC 做 mmad

### 5.8 IterateMatmul — AIC 侧 MMAD

文件 `perchannel.h:315-388`：

```cpp
void IterateMatmul(int64_t kFactorIdx)
{
    if ASCEND_IS_AIC {
        // 设置 A 矩阵（FP8，已在 L1）
        mmObj_.SetTensorA(aL1LocalBuf[curAL1BufIdx_][aL1Offset_], aTrans);

        // 设置 B 矩阵（AIV 已反量化为 FP8，在 L1）
        mmObj_.SetTensorB(bL1LocalBuf[curBL1BufIdx_][bL1Offset_], bTrans);

        // 设置 bias（如果有）
        if (tiling_->matmulTiling.isBias) {
            mmObj_.SetBias(biasGlobal_[...]);
        }

        // 设置量化 scale（yScale，硬件在 mmad 时自动乘）
        // T-CG 场景：quantScaleGlobal_ 绑定的是 y_scale
        mmObj_.SetQuantVector(quantScaleGlobal_[...]);

        mmObj_.SetTail(baseUseM_, baseUseN_, Min(kAL1Len_, kBL1Len_));
        mmObj_.Iterate(kFactorIdx != 0);  // kFactorIdx>0 时累加
    }
}
```

**关键**：`SetQuantVector`（`:383-384`）把 yScale 传给硬件，硬件在 mmad 输出时自动乘 yScale，对应公式 `out = (x1 @ (x2 * x2Scale)) * yScale` 中的最后一步 `* yScale`。

### 5.9 AIC-AIV 同步

A5 是 MIX_AIC_1_2（1 AIC + 2 AIV）。同步定义在 `tool.h`：

```cpp
constexpr uint16_t SYNC_AIV_AIC_FLAG = 8;   // AIV→AIC
constexpr uint16_t SYNC_AIC_AIV_FLAG = 9;   // AIC→AIV
constexpr uint16_t FLAG_ID_MAX = 16;         // 第二个 AIV 核的 flag ID 偏移
```

同步流程（`reg_base_common.h`）：

```
AIC:  PostProcess → NotifyVector → 通知 AIV 可以写 L1
AIV:  VectorProcess → WaitForCube → 等 AIC 通知
      → BL1Process (FP4→FP8 反量化) → CopyVecOut2L1 (写 L1)
      → NotifyCube → 通知 AIC 反量化完成
AIC:  GetBL1 → WaitForVector → 等 AIV 完成
      → SetTensorB(L1 中的 FP8) → MMAD → ...
```

---

## 6. 完整调用链路

```
用户调用 aclnnQuantMatmulV5GetWorkspaceSize
    │
    ▼
aclnnQuantMatmulGetWorkspaceSizeCommonProcess
    │  isA8W4Float() → x1=FP8, x2=FP4
    │  isA8W4FloatTCG() → x1Scale=null
    │  l0op::QuantBatchMatmulV4(...)
    │
    ▼
框架触发 Tiling
    │
    ├─ 编译期: TilingParse → 提取 L1(512KB)/L0/核数
    │
    └─ 运行期: TilingFunc
        │  A5 → registerList = [0, 6, 7, 1]
        │  前3个 IsCapable=false → RegBase(1) true ✓
        │
        ▼
RegBase.DoOpTiling
    │  BasicBlockTiling 搜索 baseM/baseN/baseK, stepK, L1 buffer 数
    │  SetBubTiling 计算 UB block size
    │
    ▼
框架加载 Kernel (TilingKey 选择变体)
    │  ORIG_DTYPE_X2==DT_FLOAT → DTYPE_X2 重定义为 fp4x2_e2m1_t
    │  QUANT_TYPE==PER_GROUP
    │
    ▼
quant_batch_matmul_v4() [arch35/quant_batch_matmul_v4.cpp]
    │  → InvokeWeightQuantBmmOpImpl<PerChannelKernel<FP8, FP4, ...>>(...)
    │
    ▼
PerChannelKernel.Process [perchannel.h]
    │  while (IterMatmulOut):  // 遍历 M/N block
    │    for kFactorIdx in K方向:
    │      GetAL1:  AIC: GM→L1 (Nd2Nz, x1 FP8)
    │      GetBL1:
    │        AIV: CopyUb2L1 → VectorProcess → BL1Process:
    │          CopyInTensorWeight: GM FP4 → UB (按INT8搬运)
    │          AntiQuantCompute:   FP4 → FP8 (MicroAPI: 解包+乘scale)
    │          CopyVecOut2L1:      FP8 → L1
    │        AIC: WaitForVector (等 AIV 完成)
    │      IterateMatmul: AIC: SetTensorA(FP8) + SetTensorB(FP8) + SetQuantVector(yScale) + MMAD
    │      PostProcess:   Ping-Pong 切换 + NotifyVector
    │    GetTensorC: AIC 输出到 GM
```

### T-CG 量化的数据流

```
x1 (FP8, GM) ──────────── Nd2Nz ──→ L1 ──→ L0A ─┐
                                                   │
x2 (FP4, GM) ──→ UB ──→ 反量化(FP4×scale→FP8) ──→ L1 ──→ L0B ─┤── MMAD ──→ L0C ──→ ×yScale ──→ y (GM)
                  ↑                              ↑              │
              x2Scale                      AIV 写入 L1        bias(可选)
               (BF16/FP16, GM→UB)
```

---

## 7. 模板选择完整流程：从用户调用到 PerChannelKernel

前面各节按自顶向下顺序讲解了每个组件的实现。本节作为总结，梳理从用户调用到最终 `PerChannelKernel` 的完整决策链路，标明每一步在哪个侧执行、做什么决策、为什么选当前分支。

* [ ]  整体组件关系

```
用户 C++ 代码
    │
    ▼
[Host 侧] ACLNN API (op_api/aclnn_quant_matmul_v5.cpp)
    │  识别量化场景，构建 executor，调用 l0op
    │
    ▼
[Host 侧] 框架 InferShape (op_host/quant_batch_matmul_v4_infershape.cpp)
    │  推导输出 shape
    │
    ▼
[Host 侧] 框架 TilingParse (op_host/quant_batch_matmul_v4_tiling_registry.cpp)
    │  编译期提取硬件信息（L1/UB/核数等）→ CompileInfo
    │
    ▼
[Host 侧] 框架 TilingFunc (op_host/quant_batch_matmul_v4_tiling_registry.cpp)
    │  运行期选 tiling 模板 → DoTilingImpl 逐个尝试 IsCapable
    │
    ├─ [Host 侧] Tiling 模板 (op_host/op_tiling/arch35/quant_batch_matmul_v4_reg_base_tiling.cpp)
    │    RegBase.DoOpTiling: 搜索分块参数 → 填充 TilingData → 序列化到 GM
    │
    ▼
[Host 侧] 框架根据 TilingKey 在编译产物中选择 kernel 变体
    │
    ▼
[Kernel 侧] Kernel 入口 (op_kernel/arch35/quant_batch_matmul_v4.cpp)
    │  编译期宏检测数据类型 + 运行时 QUANT_TYPE 分发到具体 kernel 类
    │
    ▼
[Kernel 侧] PerChannelKernel (op_kernel/arch35/quant_batch_matmul_v4_perchannel.h)
    │  Init: 绑定 GM 地址，分配 L1/UB buffer
    │  Process: AIC 做 MMAD，AIV 做 FP4→FP8 反量化
    │
    ▼
[NPU 硬件] AIC + 2×AIV 执行
```

### 第 1 步 [Host 侧] ACLNN API：识别场景，选择 l0op

文件 `op_host/op_api/aclnn_quant_matmul_v5.cpp`。这是用户调用后**第一个执行的 Host 代码**。

```cpp
// :1080-1081 判断是否 A8W4 浮点场景
bool isA8W4 = false;
CHECK_RET(CheckInputExistence(inputTensors, quantTensors, out, isA8W4), ACLNN_ERR_PARAM_NULLPTR);
// 内部: isA8W4 = isA8W4Float(x1, x2) → x1=FP8 且 x2=FP4 → true
```

判断 A8W4 浮点的条件（`:69-75`）：x1 属于 `{FLOAT8_E4M3FN, FLOAT8_E5M2}` 且 x2 属于 `{FLOAT4_E2M1}`。

```cpp
// :1146-1168 判断调用哪个 l0 算子
bool isA8W4I = isA8W4IntAfterPre(x1, x2);              // INT8×INT4 → false
bool isA8W8Perblock = IsA8W8Perblock(x1, x2, ...);     // INT8×INT8+多维scale → false
bool isA4W4PergroupNonSymmetric = ...;                  // INT4×INT4 非对称 → false

if (isA8W4 || isA8W8Perblock || isA4W4PergroupNonSymmetric) {
    // isA8W4=true → 走这里
    matmulRet = l0op::QuantBatchMatmulV4(...);  // 调用 V4 算子
} else {
    matmulRet = l0op::QuantBatchMatmulV3(...);  // 其他场景走 V3
}
```

**为什么选 V4**：`isA8W4Float` 返回 true（FP8×FP4 满足 A8W4 浮点条件），所以 `isA8W4=true`，进入 V4 分支。

`l0op::QuantBatchMatmulV4` 不是直接执行计算，而是把参数交给框架。框架接下来依次调用 InferShape → TilingParse → TilingFunc。

### 第 2 步 [Host 侧] InferShape：推导输出 shape

文件 `op_host/quant_batch_matmul_v4_infershape.cpp:21-46`。框架自动调用，复用通用的 BatchMatMul shape 推导，根据 x1/x2 的 shape 和 transpose 属性算出输出 y 的 shape。这一步不做模板选择。

### 第 3 步 [Host 侧] TilingParse：编译期提取硬件信息

文件 `op_host/op_tiling/quant_batch_matmul_v4_tiling_registry.cpp:82-116`。框架在编译时调用一次，把 A5 平台的硬件参数存入 `CompileInfo`：

```cpp
compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();  // A5: aicNum*2
compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
compileInfoPtr->l1Size = ...;   // 512KB
compileInfoPtr->l0cSize = ...;  // 256KB
compileInfoPtr->socVersion = ascendcPlatform.GetSocVersion();
```

这些信息后续给 TilingFunc 用。这一步不做模板选择。

### 第 4 步 [Host 侧] TilingFunc：选择 tiling 模板列表

文件 `op_host/op_tiling/quant_batch_matmul_v4_tiling_registry.cpp:50-79`。框架在每次算子执行时调用，根据 `CompileInfo` 中的 `socVersion` 决定走哪条平台路线：

```cpp
if (socVersion == ASCEND910B || socVersion == ASCEND910_93 || socVersion == KIRINX90) {
    // A2/A3 平台 → 不走这里（A5 的 socVersion 不是这三个）
    registerList = {MSD_PRIORITY, PERBLOCK_PRIORITY, PERGROUP_PRIORITY};
} else if (supportMmadS8S4) {
    // 硬件支持 s8s4 查表 → 不走这里（A5 不支持）
    registerList = {LUT_PRIORITY};
}
// A5 走这里
registerList = {BASIC_PERBLOCK_PRIORITY, PERGROUP_ARCH35_PRIORITY, WEIGHT_QUANT_MX_SWAT_PRIORITY, REG_BASE_PRIORITY};
```

**为什么选 A5 模板列表**：A5 的 `socVersion` 不匹配 910B/910_93/KIRINX90，且 `supportMmadS8S4` 为 false，走 else 分支。

### 第 5 步 [Host 侧] DoTilingImpl：逐个尝试 IsCapable

文件 `ops-nn/common/inc/op_host/tiling_templates_registry.h:150-167`。框架按 `registerList = [0, 6, 7, 1]` 顺序逐个调用模板的 `DoTiling()`，内部先调 `IsCapable()`：

```cpp
for (auto priorityId : priorities) {  // [0, 6, 7, 1]
    auto templateFunc = tilingCaseIter->second(context);
    ge::graphStatus status = templateFunc->DoTiling();  // 内部先调 IsCapable
    if (status == ge::GRAPH_SUCCESS) { return; }        // 成功就停止
    // GRAPH_PARAM_INVALID = 不匹配，继续下一个
}
```

逐个判断：


| 模板                                         | IsCapable 条件                                | T-CG 是否匹配 | 原因                            |
| -------------------------------------------- | --------------------------------------------- | ------------- | ------------------------------- |
| 0: AdaptiveSlidingWindowBasicTilingV4        | DAV_3510 + x1=INT8 + x2=INT8 + G-B            | ✗            | 我们是 FP8×FP4                 |
| 6: QuantBatchMatmulV4PergroupArch35Tiling    | DAV_3510 + x1=INT4 + x2=INT4 + groupSizeK=256 | ✗            | 我们是 FP8×FP4                 |
| 7: QuantBatchMatmulV4WeightQuantMxSwatTiling | x1Scale=E8M0 + x2Scale=E8M0                   | ✗            | 我们 x1Scale=null, x2Scale=BF16 |
| 1: QuantBatchMatmulV4RegBase                 | 始终返回 true（catch-all）                    | ✓            | 兜底，无条件接受                |

**为什么选 RegBase**：前三个模板都有具体的 dtype/scale 匹配条件，T-CG 一个都不满足。RegBase 是兜底模板，`IsCapable()` 无条件返回 true。

### 第 6 步 [Host 侧] RegBase.DoOpTiling：搜索分块参数

文件 `op_host/op_tiling/arch35/quant_batch_matmul_v4_reg_base_tiling.cpp:25-78`。选中 RegBase 后执行 tiling：

1. [ ]  `CustomCheck()`：校验 A8W4 参数
2. [ ]  `CheckCoreNum()`：校验 `aivNum == 2*aicNum`
3. [ ]  `tilingSolver_.GetBasicBlockTiling()`：搜索最优的 baseM/baseN/baseK/stepK/缓冲数
4. [ ]  `SetMatmulTiling()`：把搜索结果映射到 `tilingData_`
5. [ ]  `SetBubTiling()`：计算 UB block size（权重反量化用）
6. [ ]  `PostTiling()`：把 `tilingData_` 序列化到 GM 的 tiling 区域

这一步产出 **TilingKey**（用于编译期选 kernel 变体）和 **TilingData**（分块参数，传给 kernel）。

### 第 7 步 [Host→Kernel] 框架根据 TilingKey 选择 kernel 变体

TilingKey 由 RegBase 的基类 `QuantBatchMatmulV4TilingBase::GetTilingKey()` 生成。T-CG 场景的量化类型在 Host 侧被归类为 `QuantType::PER_GROUP`（因为 x2Scale 是多维的 `(n, ceil(k/32))`，含 pergroup 分量），编码进 TilingKey。

框架在编译期通过 `ASCENDC_TPL_ARGS_SEL` 宏（`arch35/quant_batch_matmul_v4_tiling_key.h`）生成了多个 kernel 变体，每个变体对应一组编译期数据类型宏（`ORIG_DTYPE_X1`、`ORIG_DTYPE_X2` 等）。运行时框架根据 TilingKey 加载对应变体。

对于 T-CG：

- `ORIG_DTYPE_X1 = DT_FLOAT8_E4M3FN` → `DTYPE_X1` = FP8 类型
- `ORIG_DTYPE_X2 = DT_FLOAT`（FP4 内部用 FLOAT 打包）→ `DTYPE_X2` 被重定义为 `fp4x2_e2m1_t`（`arch35/quant_batch_matmul_v4.cpp:59-62`）
- `QUANT_TYPE = QBMMV4_PER_GROUP`

### 第 8 步 [Kernel 侧] Kernel 入口：编译期分发

文件 `op_kernel/arch35/quant_batch_matmul_v4.cpp:123-218`。这是 **kernel 侧第一个执行的代码**。

编译期宏检测数据类型组合（`:25-42`）：

```cpp
// 检测 INT8×INT8 BF16
#if (ORIG_DTYPE_X1 == DT_INT8) && (ORIG_DTYPE_X2 == DT_INT8) && (ORIG_DTYPE_Y == DT_BF16)
#define CMCT_PRETILE_INT8_INT8_BF16 1  → 0（我们是 FP8×FP4）

// 检测 INT4×INT4
#if (ORIG_DTYPE_X1 == DT_INT4) && (ORIG_DTYPE_X2 == DT_INT4)
#define CMCT_PRETILE_INT4_INT4_ASYMMETRICAL 1  → 0（我们是 FP8×FP4）
```

两个宏都是 0，不走 INT8×INT8 和 INT4×INT4 路径，走 else 分支（`:178-189`）：

```cpp
if constexpr (QUANT_TYPE == QBMMV4_PER_GROUP) {
    // T-CG 走这里
    InvokeWeightQuantBmmOpImpl<QuantBatchMatmulV4PerChannelKernel<...>>(...);
} else if constexpr (QUANT_TYPE == QBMMV4_MX) {
    // MX 走 blaze（不是我们）
}
```

**为什么选 PerChannelKernel**：

- 编译期 `QUANT_TYPE == QBMMV4_PER_GROUP` 为 true（T-CG 的量化类型是 PER_GROUP）
- `QUANT_TYPE == QBMMV4_MX` 为 false（T-CG 不是 MX，MX 走 blaze 那条路径）

### 完整决策链路图

```
用户输入: x1=FP8_E4M3, x2=FP4_E2M1, x1Scale=null, x2Scale=BF16, yScale=UINT64, groupSize=32
    │
    ▼
[Host] ACLNN API: isA8W4Float()=true → l0op::QuantBatchMatmulV4
    │
    ▼
[Host] InferShape: 推导输出 shape（不做模板选择）
    │
    ▼
[Host] TilingParse: 提取 A5 硬件信息 → CompileInfo（不做模板选择）
    │
    ▼
[Host] TilingFunc: socVersion 不匹配 A2/A3, !supportMmadS8S4 → 选 A5 模板列表 [0,6,7,1]
    │
    ▼
[Host] DoTilingImpl 逐个尝试 IsCapable:
    │  模板0: 需要 INT8×INT8 → false ✗
    │  模板6: 需要 INT4×INT4 → false ✗
    │  模板7: 需要 E8M0 scale → false ✗
    │  模板1(RegBase): catch-all → true ✓ → 选中
    │
    ▼
[Host] RegBase.DoOpTiling: 搜索分块参数 → TilingData + TilingKey → 序列化到 GM
    │
    ▼
[Host→Kernel] 框架根据 TilingKey 加载编译期 kernel 变体:
    │  DTYPE_X1=FP8, DTYPE_X2=fp4x2_e2m1_t, QUANT_TYPE=PER_GROUP
    │
    ▼
[Kernel] Kernel 入口: 编译期宏 INT8×INT8=0, INT4×INT4=0 → else 分支
    │  QUANT_TYPE==PER_GROUP → true → 选择 PerChannelKernel
    │  (QUANT_TYPE==MX → false → 不走 blaze)
    │
    ▼
[Kernel] PerChannelKernel.Init + Process (AIC+AIV 协同执行)
```

**为什么要在 AIV 上提前反量化**：mmad 要求左右矩阵类型一致。x1 是 FP8，x2 是 FP4，类型不匹配。A5 硬件不支持 FP4 直接做 mmad，所以 AIV 先把 FP4 乘 x2Scale 反量化为 FP8，再送入 AIC 做 FP8×FP8 mmad。最后硬件通过 `SetQuantVector(yScale)` 对输出做 per-channel 反量化。
