# aclnnFusedLinearCrossEntropyLossGrad

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：本算子是词汇表并行场景下交叉熵损失计算模块中的一部分，解决超大规模词汇表下的显存和计算效率问题，当前部分为梯度计算实现，用于计算叶子节点`input`和`weight`的梯度。
  需要获得`aclnnFusedLinearOnlineMaxSum`、`aclnnFusedCrossEntropyLossWithMaxSum`的相关输出，以及`logits`相关的全局通信结果作为本接口输入。
- 计算公式：

&emsp;&emsp;高性能模式，softmaxOptional非nullptr：

$$
\text{softmax} \in \mathbb{R}^{BT \times V}
$$

$$
\text{arange\_1d} = [0, 1, \dots, BT-1] \in \mathbb{N}^{BT}
$$

$$
\text{softmax\_update} = \mathbf{1} - \text{target\_mask}.view(-1) \in \mathbb{R}^{BT}
$$

$$
\text{softmax}[\text{arange\_1d}, \text{masked\_target}] \leftarrow \text{softmax}[\text{arange\_1d}, \text{masked\_target}] - \text{softmax\_update}
$$

$$
\text{softmax} \leftarrow \text{softmax} \odot \text{grad}.unsqueeze(-1) \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_input} = \text{softmax} \cdot \text{weight} \in \mathbb{R}^{BT \times H}
$$

$$
\text{grad\_weight} = \text{softmax}^T \cdot \text{input} \in \mathbb{R}^{V \times H}
$$

<br>
&emsp;&emsp;省显存模式，softmaxOptional为nullptr：

$$
\text{vocab\_parallel\_logits} = \text{input} \cdot \text{weight}^T \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{logits\_sub} = \text{vocab\_parallel\_logits} - \text{logits\_max}.unsqueeze(-1) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{exp\_logits} = \exp(\text{logits\_sub}) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{exp\_logits} \gets \frac{\text{exp\_logits}}{\text{sum\_exp\_logits}.unsqueeze(-1)} \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_logits} = \text{exp\_logits} \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_2d} = \text{grad\_logits}.view(-1, \text{partition\_vocab\_size}) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{arange\_1d} = [0, 1, \dots, BT-1] \quad \in \mathbb{N}^{BT}
$$

$$
\text{softmax\_update} = 1 - \text{target\_mask}.view(-1) \quad \in \mathbb{R}^{BT}
$$

$$
\text{grad\_2d}[\text{arange\_1d}, \text{masked\_target\_1d}] \gets \text{grad\_2d}[\text{arange\_1d}, \text{masked\_target\_1d}] - \text{softmax\_update}
$$

$$
\text{grad\_logits} \gets \text{grad\_logits} \odot \text{grad}.unsqueeze(-1) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_input} = \text{grad\_logits} \cdot \text{weight} \quad \in \mathbb{R}^{BT \times H}
$$

$$
\text{grad\_weight} = \text{grad\_logits}^T \cdot \text{input} \quad \in \mathbb{R}^{V \times H}
$$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnFusedLinearCrossEntropyLossGrad`接口执行计算。

  ```Cpp
  aclnnStatus aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(
    const aclTensor   *grad,
    const aclTensor   *input,
    const aclTensor   *weight,
    const aclTensor   *targetMask,
    const aclTensor   *maskedTarget,
    float              labelSmoothing,
    const aclTensor   *logitsMaxOptional,
    const aclTensor   *sumExpLogitsOptional,
    const aclTensor   *softmaxOptional,
    aclTensor         *inputGradOut,
    aclTensor         *weightGradOut,
    uint64_t          *workspaceSize,
    aclOpExecutor    **executor)
  ```

  ```Cpp
  aclnnStatus aclnnFusedLinearCrossEntropyLossGrad(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    aclrtStream       stream)
  ```

## aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1478px"><colgroup>
    <col style="width: 169px">
    <col style="width: 121px">
    <col style="width: 264px">
    <col style="width: 253px">
    <col style="width: 242px">
    <col style="width: 148px">
    <col style="width: 135px">
    <col style="width: 146px">
    </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>使用说明</th>
        <th>数据类型</th>
        <th>数据格式</th>
        <th>维度(shape)</th>
        <th>非连续Tensor</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>grad</td>
        <td>输入</td>
        <td>当前节点的梯度，公式中的输入grad。</td>
        <td>支持空tensor。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>input</td>
        <td>输入</td>
        <td>矩阵乘的输入矩阵，公式中的输入input。</td>
        <td>第1维长度与输入grad的长度相同，支持空tensor。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>weight</td>
        <td>输入</td>
        <td>矩阵乘的权重矩阵，公式中的weight。</td>
        <td>数据类型与输入input相同，shape为[V, H]，第2维长度与输入input的第2维长度相同。仅高性能模式（softmaxOptional非nullptr）要求V不小于128；省显存模式无此下限。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>targetMask</td>
        <td>输入</td>
        <td>中间变量，公式中的target_mask。1表示该行目标不属于当前词汇表分片，跳过one-hot减1；0表示按maskedTarget中的局部索引减1。掩码不跳过后续梯度缩放和矩阵乘。</td>
        <td><ul><li>BOOL：每个元素表示一行的掩码，长度须等于BT（输入grad长度）。</li><li>UINT8：按bit打包，长度乘以8须不小于BT；第i行对应targetMask[i / 8]的第(i % 8)位，按最低有效位（LSB）优先解包。</li></ul></td>
        <td>BOOL、UINT8</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>maskedTarget</td>
        <td>输入</td>
        <td>中间变量，代表对应词ID映射到当前设备词汇表分片的局部索引，公式中的masked_target。</td>
        <td><ul><li>shape长度与输入grad相同。</li><li>targetMask解包后为0的行必须满足0 &lt;= maskedTarget[i] &lt; V；为1的行跳过one-hot减1，不使用该行目标索引。</li><li>内核对越界索引仅做防御性跳过，不执行clamp；这不表示越界值是正常目标，调用方仍须保证未掩码行索引合法。</li></ul></td>
        <td>INT64、INT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>labelSmoothing</td>
        <td>输入</td>
        <td>标签平滑系数，用于缓解过拟合。</td>
        <td>目前仅支持取值为0。</td>
        <td>FLOAT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>logitsMaxOptional</td>
        <td>可选输入</td>
        <td>中间变量，全局logits的最大值，公式中的logits_max。</td>
        <td><ul><li>支持输入nullptr，输入nullptr的场景需要提供有效的softmaxOptional输入。</li><li>shape长度与输入grad相同。</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>sumExpLogitsOptional</td>
        <td>可选输入</td>
        <td>中间变量，处理后的logits，公式中的sum_exp_logits。</td>
        <td><ul><li>支持输入nullptr，输入nullptr的场景需要提供有效的softmaxOptional输入。</li><li>shape长度与输入grad相同。</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>softmaxOptional</td>
        <td>可选输入</td>
        <td>中间变量，矩阵乘的结果，公式中的softmax。</td>
        <td><ul><li>支持输入nullptr，输入nullptr时须提供有效的logitsMaxOptional、sumExpLogitsOptional输入；输入非nullptr时，logitsMaxOptional、sumExpLogitsOptional输入无效。</li><li>shape第1维长度与输入grad长度相同，第二维长度与输入weight的第1维长度相同。</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>inputGradOut</td>
        <td>输出</td>
        <td>对应叶子节点input的梯度，公式中的grad_input。</td>
        <td><ul><li>数据类型与输入input相同。</li><li>shape第1维长度与输入grad长度相同，第2维长度与输入weight的第2维长度相同。</li></ul></td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>weightGradOut</td>
        <td>输出</td>
        <td>对应叶子节点weight的梯度，公式中的grad_weight。</td>
        <td><ul><li>数据类型与输入input相同。</li><li>shape为[V, H]，第1维长度与输入weight的第1维长度相同，第2维长度与输入input的第2维长度相同。</li></ul></td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输出</td>
        <td>返回op执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 281px">
  <col style="width: 119px">
  <col style="width: 749px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_NULLPTR</td>
      <td rowspan="2">161001</td>
      <td>传入的非可选输入是空指针。</td>
    </tr>
    <tr>
      <td>传入的softmaxOptional为空指针的场景下，logitsMaxOptional或sumExpLogitsOptional为空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>输入的labelSmoothing取值不支持。</td>
    </tr>
    <tr>
      <td>输入的数据类型不在支持的范围内。</td>
    </tr>
    <tr>
      <td>输入的数据格式不在支持的范围内。</td>
    </tr>
    <tr>
      <td>输入的shape不在支持的范围内，不满足长度要求。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>当前平台不在支持的平台范围内。</td>
    </tr>
  </tbody>
  </table>

## aclnnFusedLinearCrossEntropyLossGrad

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 168px">
  <col style="width: 128px">
  <col style="width: 854px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 记BT为grad长度、H为input第2维长度、V为weight第1维长度；inputGradOut和weightGradOut的shape分别为[BT, H]和[V, H]。
- 非空计算时，两种模式均要求H <= 65535。
- 高性能模式（softmaxOptional非nullptr）额外要求BT <= 65536、128 <= V <= 65280，并满足UB容量要求：`2 * align_up(4 * V, 64) <= UBBytes - 32`。UBBytes为设备每核UB容量（字节），align_up表示向上对齐至64字节；因此V的实际可用上限也受UB容量约束。省显存模式不受上述高性能模式的BT/V上下限及此UB公式约束。
- 上述维度及UB条件不是tiling成功的充分保证，仍受Matmul tiling和平台资源限制。
- 在满足参数校验的前提下，input或weight为空时，非空输出会被置零，空输出不写入；两个输出均为空时不下发计算。workspaceSize应使用第一段接口实际返回值，不应假设空输入时一定为0。
- 公式中的target_mask指解包后的逐行掩码；仅对targetMask=0且索引合法的行执行one-hot减1，targetMask=1时优先跳过目标更新。
- 确定性说明：
  - aclnnFusedLinearCrossEntropyLossGrad默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

本示例为精简版，重点展示 aclnn 两段式调用核心流程（GetWorkspaceSize → 申请 workspace → 执行 → Sync）与两种模式的输入构造差异。完整可编译工程（含词汇表并行语义的随机数据构造、CPU FP64 golden 精度自校验与双模式对比执行）见算子仓 `examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp`，该示例已在 Ascend 950PR 上 NPU 实测通过（高性能/省显存两种模式 inputGradOut、weightGradOut 共 4 项输出精度校验 ratio=1.0）。

**两种模式的输入构造说明**：

- 高性能模式：`softmaxOptional` 传入有效的 softmax 中间结果（shape [BT,V]，上游 `aclnnFusedCrossEntropyLossWithMaxSum` 的输出），`logitsMaxOptional`/`sumExpLogitsOptional` 传 `nullptr`（传入非 nullptr 时被忽略，不报错）。
- 省显存模式：`softmaxOptional` 传 `nullptr`，`logitsMaxOptional`/`sumExpLogitsOptional` 传入全局 all-reduce 结果（shape [BT]，上游 `aclnnFusedLinearOnlineMaxSum` 的输出），算子内部重算 `input·weight^T` 重建 softmax，省去 [BT,V] 中间量的显存。
- 两种模式在相同数学输入下输出等价。另注意 `targetMask` 为 UINT8 位图（LSB-first，shape 长度为 (BT+7)/8，bit=1 表示目标词越出本卡词汇表分片）。

```c++
#include <cstdint>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_fused_linear_cross_entropy_loss_grad.h"

#define CHECK_RET(cond, return_expr) \
    do {                              \
        if (!(cond)) {                \
            return_expr;              \
        }                             \
    } while (0)

#define LOG_PRINT(message, ...) printf(message, ##__VA_ARGS__)

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

// 创建 device 侧连续 ND tensor：host 数据经 aclrtMemcpy 拷入后由 aclCreateTensor 包装
template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// 单模式执行一次完整的两段式调用：
//   useSoftmax=true  → 高性能模式（softmaxOptional 有效）
//   useSoftmax=false → 省显存模式（softmaxOptional 为 nullptr，由 logitsMax/sumExp 重建 softmax）
bool RunMode(bool useSoftmax, int64_t BT, int64_t V, int64_t H, aclrtStream stream)
{
    const std::vector<int64_t> gradShape = {BT};
    const std::vector<int64_t> inputShape = {BT, H};
    const std::vector<int64_t> weightShape = {V, H};
    const std::vector<int64_t> targetMaskShape = {(BT + 7) / 8};
    const std::vector<int64_t> maskedTargetShape = {BT};
    const std::vector<int64_t> softmaxShape = {BT, V};
    const std::vector<int64_t> inputGradOutShape = {BT, H};
    const std::vector<int64_t> weightGradOutShape = {V, H};

    // host 数据以 0 填充示意；完整示例按 2 卡词汇表并行语义构造自洽数据并附 CPU FP64 golden 校验，
    // 见 examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp
    std::vector<float> gradData(BT, 0.0f);                 // FLOAT32
    std::vector<uint16_t> inputData(BT * H, 0);            // BFLOAT16（uint16_t 位模式，FLOAT16 同理）
    std::vector<uint16_t> weightData(V * H, 0);            // BFLOAT16
    std::vector<uint8_t> targetMaskData((BT + 7) / 8, 0);  // UINT8 位图，bit=1 表示目标词越出本卡分片
    std::vector<int32_t> maskedTargetData(BT, 0);          // INT32（INT64 同理）
    std::vector<float> softmaxData(BT * V, 0.0f);          // 仅高性能模式使用
    std::vector<float> logitsMaxData(BT, 0.0f);            // 仅省显存模式使用
    std::vector<float> sumExpLogitsData(BT, 0.0f);         // 仅省显存模式使用

    void *gradAddr = nullptr;
    void *inputAddr = nullptr;
    void *weightAddr = nullptr;
    void *targetMaskAddr = nullptr;
    void *maskedTargetAddr = nullptr;
    void *softmaxAddr = nullptr;
    void *logitsMaxAddr = nullptr;
    void *sumExpLogitsAddr = nullptr;
    void *inputGradOutAddr = nullptr;
    void *weightGradOutAddr = nullptr;
    aclTensor *grad = nullptr;
    aclTensor *input = nullptr;
    aclTensor *weight = nullptr;
    aclTensor *targetMask = nullptr;
    aclTensor *maskedTarget = nullptr;
    aclTensor *logitsMaxOptional = nullptr;
    aclTensor *sumExpLogitsOptional = nullptr;
    aclTensor *softmaxOptional = nullptr;
    aclTensor *inputGradOut = nullptr;
    aclTensor *weightGradOut = nullptr;
    float labelSmoothing = 0.0f;  // 目前仅支持 0

    int rc = 0;
    rc |= CreateAclTensor(gradData, gradShape, &gradAddr, aclDataType::ACL_FLOAT, &grad);
    rc |= CreateAclTensor(inputData, inputShape, &inputAddr, aclDataType::ACL_BF16, &input);
    rc |= CreateAclTensor(weightData, weightShape, &weightAddr, aclDataType::ACL_BF16, &weight);
    rc |= CreateAclTensor(targetMaskData, targetMaskShape, &targetMaskAddr, aclDataType::ACL_UINT8, &targetMask);
    rc |= CreateAclTensor(maskedTargetData, maskedTargetShape, &maskedTargetAddr, aclDataType::ACL_INT32,
                          &maskedTarget);
    // 输出 tensor（分配 device 内存，初值 0）
    rc |= CreateAclTensor(std::vector<uint16_t>(BT * H, 0), inputGradOutShape, &inputGradOutAddr,
                          aclDataType::ACL_BF16, &inputGradOut);
    rc |= CreateAclTensor(std::vector<uint16_t>(V * H, 0), weightGradOutShape, &weightGradOutAddr,
                          aclDataType::ACL_BF16, &weightGradOut);
    if (useSoftmax) {
        // 高性能模式：softmaxOptional 有效；logitsMax/sumExp 保持 nullptr（传入也会被忽略，不报错）
        rc |= CreateAclTensor(softmaxData, softmaxShape, &softmaxAddr, aclDataType::ACL_FLOAT, &softmaxOptional);
    } else {
        // 省显存模式：softmaxOptional 为 nullptr，由 logitsMax/sumExp（全局 all-reduce 结果）重建 softmax
        rc |= CreateAclTensor(logitsMaxData, maskedTargetShape, &logitsMaxAddr, aclDataType::ACL_FLOAT,
                              &logitsMaxOptional);
        rc |= CreateAclTensor(sumExpLogitsData, maskedTargetShape, &sumExpLogitsAddr, aclDataType::ACL_FLOAT,
                              &sumExpLogitsOptional);
    }
    if (rc != 0) {
        LOG_PRINT("create acl tensors failed\n");
        return false;
    }

    // ----------------------- aclnn 两段式调用核心 -----------------------
    // 第一段：获取 workspace 大小与执行器
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto ret = aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(grad, input, weight, targetMask, maskedTarget,
                                                                     labelSmoothing, logitsMaxOptional,
                                                                     sumExpLogitsOptional, softmaxOptional,
                                                                     inputGradOut, weightGradOut, &workspaceSize,
                                                                     &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return false);

    // 按第一段返回的 workspaceSize 申请 device 侧 workspace
    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return false);
    }

    // 第二段：执行计算
    ret = aclnnFusedLinearCrossEntropyLossGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedLinearCrossEntropyLossGrad failed. ERROR: %d\n", ret);
              return false);

    // 同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return false);
    // ---------------------------------------------------------------------

    // 拷回输出（BFLOAT16 以 uint16_t 位模式读取）
    std::vector<uint16_t> inputGradHost(BT * H);
    std::vector<uint16_t> weightGradHost(V * H);
    ret = aclrtMemcpy(inputGradHost.data(), inputGradHost.size() * sizeof(uint16_t), inputGradOutAddr,
                      inputGradHost.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy inputGradOut failed. ERROR: %d\n", ret); return false);
    ret = aclrtMemcpy(weightGradHost.data(), weightGradHost.size() * sizeof(uint16_t), weightGradOutAddr,
                      weightGradHost.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy weightGradOut failed. ERROR: %d\n", ret); return false);
    LOG_PRINT("  mode=%s done, inputGradOut[0] bits=0x%04x\n",
              useSoftmax ? "high-performance" : "memory-saving", static_cast<unsigned>(inputGradHost[0]));

    // 释放资源（可选指针为 nullptr 时跳过）
    for (aclTensor *t : {grad, input, weight, targetMask, maskedTarget, logitsMaxOptional, sumExpLogitsOptional,
                         softmaxOptional, inputGradOut, weightGradOut}) {
        if (t != nullptr) {
            aclDestroyTensor(t);
        }
    }
    for (void *a : {gradAddr, inputAddr, weightAddr, targetMaskAddr, maskedTargetAddr, logitsMaxAddr,
                    sumExpLogitsAddr, softmaxAddr, inputGradOutAddr, weightGradOutAddr}) {
        if (a != nullptr) {
            aclrtFree(a);
        }
    }
    if (workspaceSize > 0 && workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    return true;
}

int main()
{
    // 示例规模：V 不小于 128；BT/H 任意（BT=0 空 tensor 亦支持）
    constexpr int64_t BT = 128;
    constexpr int64_t V = 512;
    constexpr int64_t H = 256;

    // 1. device/stream 初始化
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);

    // 2. 两种模式依次执行（相同数学输入下输出等价）
    LOG_PRINT("[1/2] 高性能模式 (softmaxOptional != nullptr)\n");
    bool passHighPerf = RunMode(true, BT, V, H, stream);
    LOG_PRINT("[2/2] 省显存模式 (softmaxOptional == nullptr)\n");
    bool passMemSave = RunMode(false, BT, V, H, stream);

    // 3. 释放 device/stream 资源
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return (passHighPerf && passMemSave) ? 0 : 1;
}
```
