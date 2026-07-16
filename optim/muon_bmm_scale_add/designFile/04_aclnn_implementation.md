# MuonBmmScaleAdd aclnn 与 Level-0 详细设计

## 1. 文档目的

本文定义 `MuonBmmScaleAdd` V1 的 aclnn 两段式接口和 Level-0 launcher 实现。设计约束来源如下：

1. [01_operator_overview.md](./01_operator_overview.md)：功能语义和公开接口；
2. [02_implementation_plan.md](./02_implementation_plan.md)：工程布局和 Phase 0 门禁；
3. [03_tiling_implementation.md](./03_tiling_implementation.md)：内部属性与 TilingData 契约。

本文只负责：

- aclnn 公开头文件和实现；
- 参数校验及错误码；
- x1/x2/bias 非连续 view 的 Contiguous 预处理；
- `aclScalar beta` 到内部属性的转换；
- Level-0 Op 注册和 launcher 入队；
- executor/workspace 生命周期；
- aclnn 和 Level-0 UT。

本文不定义 Host Tiling 算法、Kernel 指令流水或 CrossCore 同步。三者分别由 `03_tiling_implementation.md`、`05_kernel_implementation.md` 和 `06_kernel_sync_implementation.md` 负责。

## 2. 文件与职责

```text
op_host/op_api/
├── aclnn_muon_bmm_scale_add.h    // 对外两段式 aclnn API
├── aclnn_muon_bmm_scale_add.cpp  // 参数校验、属性转换、executor 构图
├── muon_bmm_scale_add.h          // Level-0 函数声明
└── muon_bmm_scale_add.cpp        // Op 注册、InferShape、launcher 入队
```

禁止在这些文件中实现以下行为：

- 用 `BatchMatMul + Mul + Mul + Add` 拼执行图；
- 隐式 Cast、broadcast、transpose 或未设计的格式转换；`Contiguous` 只能按本文第 6.3 节处理 x1/x2/bias；
- 根据 alpha/beta 数值 0/1 创建额外执行分支；
- 直接操作 TilingData 或 kernel 同步 flag；
- 在 `beta == nullptr` 时创建 device scalar。

## 3. 公开接口

### 3.1 头文件

```cpp
#ifndef OP_API_ACLNN_MUON_BMM_SCALE_ADD_H_
#define OP_API_ACLNN_MUON_BMM_SCALE_ADD_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnMuonBmmScaleAddGetWorkspaceSize(
    const aclTensor *x1,
    const aclTensor *x2,
    const aclTensor *bias,
    float alpha,
    const aclScalar *beta,
    aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnMuonBmmScaleAdd(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
```

`alpha` 是必选 `float` 值参数，不做空指针检查。`beta` 是唯一可空业务参数，非空时 dtype 必须是 FP32。

### 3.2 两段式职责

第一段接口：

1. 对所有必选指针判空；
2. 创建 executor；
3. 不做 `IsContiguous()` 检查，分别直接对 x1/x2/bias 调用 `l0op::Contiguous` 并判空；
4. 完成平台、shape、dtype、format、y 连续性、beta 和原始 view 重叠校验；
5. 将 `beta` 转换为 `betaValue + hasBeta`；
6. 将 Contiguous 返回的三个 tensor 传入 `MuonBmmScaleAdd` Level-0 节点；
7. 返回包含 Contiguous 中间张量需求的 workspace 大小和 executor。

第二段接口不重复业务校验，只执行：

```cpp
L2_DFX_PHASE_2(aclnnMuonBmmScaleAdd);
return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
```

## 4. 输入输出契约

```text
x1:   [Batch, M, K], BF16, ND
x2:   [Batch, K, N], BF16, ND
bias: [Batch, M, N], BF16, ND
y:    [Batch, M, N], BF16, ND
```

必须满足：

- 四个 tensor rank 均为 3；
- `Batch/M/N/K > 0`；
- x1/x2/bias/y 的 batch 相等；
- x1.K 等于 x2.K；
- bias 和 y 的 shape 均为 `[Batch, M, N]`；
- 四个 tensor dtype 均为 BF16；
- 四个 tensor 的逻辑/主格式均为 ND；
- y 与 x1/x2/bias 的实际访问区间均不重叠；
- `transA=false`、`transB=false`；不支持 batch broadcast、bias broadcast、transpose 和原地写。

存储策略固定为：

- 公开 aclnn 接口的 x1/x2/bias 可以连续，也可以是非连续 ND view，二者均为合法输入；
- aclnn 不检查 x1/x2/bias 是否连续，判空并创建 executor 后对三个输入无条件调用 `l0op::Contiguous`；
- Level-0 `MuonBmmScaleAdd`、Host Tiling 和 Kernel 只接收连续 ND x1/x2/bias，不下沉显式 stride；
- y 必须是连续 ND；当前路径直接写用户 y，不为非连续 y 生成临时输出和 `ViewCopy`；
- Contiguous 中间 tensor 及其 workspace 是公开 aclnn 预处理契约的一部分，必须由 executor 统一管理。

## 5. 校验顺序

第一段接口固定按以下顺序处理，确保不会在空指针上解引用：

1. `workspaceSize`、`executor` 非空；
2. x1、x2、bias、y 非空；beta 允许为空；
3. 创建 executor；
4. 不做 x1/x2/bias 连续性校验，依次直接调用三次 `l0op::Contiguous` 并分别判空；
5. 当前产品属于 Phase 0 确认的支持列表；
6. rank 和所有维度合法；
7. batch/K/bias/y shape 关系合法；
8. tensor dtype 全部为 BF16；
9. beta 非空时 dtype 为 FP32；
10. view/storage format 满足 ND 契约；
11. y 必须连续；
12. 元素数、字节数和原始 view/storage 地址范围计算无溢出；
13. y 与三个原始用户输入的存储范围不重叠。

`alpha` 和非空 `beta` 不做有限值检查。`-0.0f`、NaN 和 Inf 按 FP32 值/bit 语义传递；只有 `beta` 是否为空影响 key。

## 6. Checked Arithmetic 与重叠检查

### 6.1 Checked Arithmetic

统一提供无符号 checked helper，禁止先溢出再比较：

```cpp
bool CheckedAdd(uint64_t lhs, uint64_t rhs, uint64_t &out);
bool CheckedMul(uint64_t lhs, uint64_t rhs, uint64_t &out);
```

至少检查：

```text
Batch * M * K
Batch * K * N
Batch * M * N
elementCount * sizeof(bfloat16)
viewOffsetBytes + tensorBytes
storageBase + viewOffsetBytes
```

### 6.2 访问区间

重叠检查必须使用用户传入的原始 x1/x2/bias view，不能改用 Contiguous 返回的 tensor。对连续 tensor，实际访问区间可表示为半开区间：

```text
[start, end)
start = storageBase + viewOffsetBytes
end   = start + logicalTensorBytes
```

区间相交条件：

```text
lhs.start < rhs.end && rhs.start < lhs.end
```

分别检查 `y` 与 x1、x2、bias。不能只比较 `GetData()` 首地址，也不能把相邻但不相交的区间判为重叠。storage base、view offset 的单位和可用 API 必须由 Phase 0 验证后写入实现注释。

对非连续 x1/x2/bias，访问集合不等价于单个逻辑连续区间。实现必须使用经验证的框架 storage-overlap API，或在无精确 API 时使用明确记录的保守 storage span 策略；即使 Contiguous 节点已经加入 executor，也不能用转换后的新 tensor 规避用户 y 与原输入的重叠契约。

### 6.3 Contiguous 预处理

aclnn 实现需要包含：

```cpp
#include "aclnn_kernels/contiguous.h"
```

三个输入判空后直接调用 `l0op::Contiguous`，不增加 `IsContiguous()` 或条件 helper：

```cpp
const aclTensor *x1Contiguous = l0op::Contiguous(x1, uniqueExecutor.get());
CHECK_RET(x1Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

const aclTensor *x2Contiguous = l0op::Contiguous(x2, uniqueExecutor.get());
CHECK_RET(x2Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

const aclTensor *biasContiguous = l0op::Contiguous(bias, uniqueExecutor.get());
CHECK_RET(biasContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
```

约束：

- aclnn 侧不判断输入是否连续，连续输入和非连续输入使用完全相同的三次调用流程；
- `l0op::Contiguous` 负责处理连续或非连续输入，返回 tensor 的 shape、dtype 和 ND 逻辑语义保持不变；
- x1/x2/bias 的三个返回值必须分别判空；
- Contiguous 节点必须位于 `MuonBmmScaleAdd` 节点之前，并由同一 executor 管理依赖和中间张量生命周期；
- Level-0 和 Kernel 不再检查或解码非连续 stride。

## 7. 标量下沉

### 7.1 内部属性

Level-0 Op 固定接收三个 required 属性：

```text
alpha:    float
beta:     float
has_beta: bool
```

转换规则：

```cpp
float betaValue = 1.0f;
bool hasBeta = false;

if (beta != nullptr) {
    betaValue = beta->ToFloat();
    hasBeta = true;
}
```

调用 `ToFloat()` 前必须完成 FP32 dtype 校验。no-beta 路径中的 `1.0f` 只是在 Host 属性中的占位值，Kernel 必须使用 `has_beta=false` 的模板，不得加载或计算 `beta * acc`。

### 7.2 禁止的特化

```text
beta == nullptr  -> NO_BETA
beta != nullptr  -> HAS_BETA
```

即使非空 beta 的数值为 0、1、-1 或 -0，也必须进入 `HAS_BETA`。alpha 的任何数值均不改变执行图和 tiling key。

## 8. Level-0 设计

### 8.1 声明

```cpp
namespace l0op {
const aclTensor *MuonBmmScaleAdd(
    const aclTensor *x1,
    const aclTensor *x2,
    const aclTensor *bias,
    float alpha,
    float beta,
    bool hasBeta,
    aclTensor *y,
    aclOpExecutor *executor);
}
```

### 8.2 实现骨架

```cpp
namespace l0op {
OP_TYPE_REGISTER(MuonBmmScaleAdd);

const aclTensor *MuonBmmScaleAdd(
    const aclTensor *x1,
    const aclTensor *x2,
    const aclTensor *bias,
    float alpha,
    float beta,
    bool hasBeta,
    aclTensor *y,
    aclOpExecutor *executor)
{
    L0_DFX(MuonBmmScaleAdd, x1, x2, bias, alpha, beta, hasBeta, y);

    auto ret = INFER_SHAPE(
        MuonBmmScaleAdd,
        OP_INPUT(x1, x2, bias),
        OP_OUTPUT(y),
        OP_ATTR(alpha, beta, hasBeta));
    if (ret != ACLNN_SUCCESS) {
        return nullptr;
    }

    ret = ADD_TO_LAUNCHER_LIST_AICORE(
        MuonBmmScaleAdd,
        OP_INPUT(x1, x2, bias),
        OP_OUTPUT(y),
        OP_ATTR(alpha, beta, hasBeta));
    if (ret != ACLNN_SUCCESS) {
        return nullptr;
    }
    return y;
}
}
```

宏的精确错误检查形式按仓库当前 `OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE` 规范落地。Level-0 直接把用户 y 作为输出，不分配中间输出，也不调用 `ViewCopy`。

Phase 0 必须用最小 launcher 验证框架允许把用户提供的 y 直接作为 `OP_OUTPUT(y)`。若该路径不受支持，应先回修 workspace/输出设计，不能未经说明退化为“临时输出 + ViewCopy”。

## 9. 第一段接口主流程

```cpp
aclnnStatus aclnnMuonBmmScaleAddGetWorkspaceSize(...)
{
    L2_DFX_PHASE_1(aclnnMuonBmmScaleAdd, DFX_IN(x1, x2, bias, alpha, beta), DFX_OUT(y));

    CHECK_RET(workspaceSize != nullptr && executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckRequiredTensorNotNull(x1, x2, bias, y), ACLNN_ERR_PARAM_NULLPTR);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    const aclTensor *x1Contiguous = l0op::Contiguous(x1, uniqueExecutor.get());
    CHECK_RET(x1Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor *x2Contiguous = l0op::Contiguous(x2, uniqueExecutor.get());
    CHECK_RET(x2Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor *biasContiguous = l0op::Contiguous(bias, uniqueExecutor.get());
    CHECK_RET(biasContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    CHECK_RET(CheckPlatform() == ACLNN_SUCCESS, ACLNN_ERR_RUNTIME_ERROR);
    CHECK_RET(CheckTensorContract(x1, x2, bias, y) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckBeta(beta) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckNoOverlap(x1, x2, bias, y) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    float betaValue = 1.0f;
    bool hasBeta = false;
    if (beta != nullptr) {
        betaValue = beta->ToFloat();
        hasBeta = true;
    }

    auto result = l0op::MuonBmmScaleAdd(
        x1Contiguous, x2Contiguous, biasContiguous,
        alpha, betaValue, hasBeta, y, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
```

伪代码只定义控制流。最终错误码宏和 DFX 参数表达以同目录算子规范为准，但必须保持“必选指针判空后立即对 x1/x2/bias 无条件调用 Contiguous、校验 beta 后才读取其值、成功后才 ReleaseTo”的语义。后续重叠检查仍使用原始用户 view。

## 10. Workspace 契约

MuonBmmScaleAdd Kernel 和 Tiling 自有 workspace 仍为 0，但公开 aclnn 的 executor workspace 不再固定为 0：

aclnn 固定调用三次 `l0op::Contiguous`。连续输入是否由该接口内部复用、是否形成实际中间节点，以及最终需要多少 workspace，均由 executor 实际构图决定，aclnn 不通过连续性检查自行推断。

第一段接口必须始终返回：

```cpp
*workspaceSize = uniqueExecutor->GetWorkspaceSize();
```

不得因 Kernel 自身 workspace 为 0 而将公开 `workspaceSize` 硬编码为 0，也不得根据输入是否连续手工计算 workspace。

第二段接口必须把调用者传入的 workspace、workspaceSize、executor 和 stream 原样交给 `CommonOpExecutorRun`。

## 11. 错误与日志

| 场景 | 返回值 |
| --- | --- |
| 必选指针为空 | `ACLNN_ERR_PARAM_NULLPTR` |
| shape/dtype/format/beta 非法 | `ACLNN_ERR_PARAM_INVALID` |
| y 非连续 | `ACLNN_ERR_PARAM_INVALID` |
| 输出与输入重叠 | `ACLNN_ERR_PARAM_INVALID` |
| 不支持的平台 | `ACLNN_ERR_RUNTIME_ERROR` |
| executor 创建失败 | `ACLNN_ERR_INNER_CREATE_EXECUTOR` |
| x1/x2/bias Contiguous 返回空 | `ACLNN_ERR_INNER_NULLPTR` |
| InferShape/launcher 失败 | 对应框架内部错误码 |

错误日志必须包含 API 名、参数名、实际值和期望约束。标量日志可打印 alpha/beta 用于调试，但不能据其数值选择实现路径。

## 12. 测试设计

### 12.1 正常用例

- Batch 为 1/2/8/32；
- M/N/K 对齐和非对齐；
- alpha 为 0/1/-1/random/NaN/Inf/-0；
- beta 为 nullptr；
- 非空 beta 为 0/1/-1/random/NaN/Inf/-0；
- `beta=nullptr` 与“非空 beta=1”生成不同 hasBeta/key；
- x1/x2/bias 全连续输入；
- x1、x2、bias 各自单独非连续；
- x1/x2、x1/bias、x2/bias 两两非连续；
- x1/x2/bias 三者都非连续；
- 上述 8 种组合的数值结果与全连续输入一致；
- 返回的 y 是用户传入的 y，不生成 ViewCopy；
- 无论输入是否连续，均验证三次 `l0op::Contiguous` 调用成功，workspace 与 executor 实际需求一致。

### 12.2 异常用例

- x1/x2/bias/y/workspaceSize/executor 分别为空；
- 非空 beta dtype 非 FP32；
- rank 为 2/4；
- 任一维度小于等于 0；
- batch、K、bias 或 y shape 不匹配；
- 任一 tensor 非 BF16 或非 ND；
- y 非连续；
- y 与各输入完全重叠、部分重叠；
- 相邻但不重叠区间；
- 元素数、字节数、view offset 或地址端点溢出；
- 不支持的平台；
- 分别注入 x1/x2/bias Contiguous 返回空；
- InferShape 和 launcher 注入失败。

### 12.3 Executor 生命周期

- 任一校验失败时不返回半初始化 executor；
- launcher 失败时不执行 `ReleaseTo`；
- 第一段成功后 executor 可被第二段执行一次；
- 多 stream 和重复创建/执行不共享可变 Host 状态。

## 13. 参考实现

- `matmul/dual_level_quant_batch_matmul/op_host/op_api/aclnn_dual_level_quant_matmul.cpp`：参数分层、DFX、executor 生命周期；
- `matmul/dual_level_quant_batch_matmul/op_host/op_api/dual_level_quant_matmul.cpp`：`OP_TYPE_REGISTER`、InferShape 和 launcher；
- `matmul/batch_mat_mul_v3/op_host/op_api/aclnn_baddbmm.cpp`：两段式入口和 `CommonOpExecutorRun`。
- `activation/celu_v2/op_api/aclnn_celu.cpp`：`aclnn_kernels/contiguous.h`、`l0op::Contiguous` 和 executor workspace 模式。

只复用框架组织方式和 Contiguous 输入预处理模式，不复用 Cast、ViewCopy、broadcast、empty tensor 或其他 fallback 行为。

## 14. 完成标准

- 公开签名与 overview 完全一致；
- beta 可空语义只通过 `has_beta` 下沉；
- 非空 beta 始终走 HAS_BETA；
- 所有 V1 shape/dtype/format/存储约束都有确定校验；
- x1/x2/bias 判空后均直接调用 `l0op::Contiguous`，aclnn 不做连续性检查或条件分支；
- Level-0/Tiling/Kernel 只观察到连续 ND x1/x2/bias；
- y 非连续被明确拒绝；
- y 与输入重叠被准确拒绝；
- Level-0 只生成一个 MuonBmmScaleAdd 节点并直接输出到 y；
- aclnn 固定发起三次 Contiguous 前处理调用，实际节点和中间张量由 `l0op::Contiguous`/executor 决定；
- 第一段正确返回包含中间张量需求的 workspace/executor，第二段只执行 executor；
- aclnn/Level-0 UT 全部通过；
- 文档中不存在 tiling 算法、kernel 指令或裸同步 flag 实现。
