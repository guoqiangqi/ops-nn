# RmsNormGrad

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | x |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | x |

## 功能说明

- 算子功能：

  计算RmsNorm的反向传播结果。根据反向传入梯度`dy`、正向输入`x`、正向中间结果`rstd`和缩放因子`gamma`，计算输入梯度`dx`以及缩放因子梯度`dgamma`。

- 计算公式：

  对每个非归一化位置$p$，将对应的归一化后缀展平为$n$个元素，并令$rstd_p=1/\operatorname{Rms}(\mathbf{x}_p)$，则：

  $$
  m_p=\frac{1}{n}\sum_{q=1}^{n}(dy_{p,q}\cdot \gamma_q\cdot x_{p,q}\cdot rstd_p)
  $$

  $$
  dx_{p,q}=(dy_{p,q}\cdot \gamma_q-rstd_p\cdot x_{p,q}\cdot m_p)\cdot rstd_p
  $$

  $$
  dgamma_q=\sum_p(dy_{p,q}\cdot x_{p,q}\cdot rstd_p)
  $$

  其中，$n$表示`gamma`的元素个数，$q$表示展平后的归一化索引，$p$表示`gamma`所对应维度之外参与梯度累加的非归一化索引。

  下文令$j=\operatorname{rank}(gamma)$，$i=\operatorname{rank}(x)-j$，其中$j\geq 1$、$i\geq 0$。`x`和`dy`的shape记为[A1,...,Ai,R1,...,Rj]，`gamma`的shape记为[R1,...,Rj]；当$i=0$时，[A1,...,Ai]为空序列。

## Ascend IR定义

Ascend IR定义所在头文件路径：[rms_norm_grad_proto.h](../op_graph/rms_norm_grad_proto.h)

```c++
REG_OP(RmsNormGrad)
    .INPUT(dy, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(rstd, TensorType({DT_FLOAT, DT_FLOAT, DT_FLOAT}))
    .INPUT(gamma, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(dx, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(dgamma, TensorType({DT_FLOAT, DT_FLOAT, DT_FLOAT}))
    .OP_END_FACTORY_REG(RmsNormGrad)
```

## 参数说明

| 参数名 | 输入/属性/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) |
| --- | --- | --- | --- | --- | --- | --- |
| dy (Tensor) | 必选输入 | 反向传入的梯度，对应公式中的$dy$。 | shape和数据类型必须与`x`相同；有效数据类型组合见“约束说明”。 | float32、float16、bfloat16 | ND | 1-8维，形状为[A1,...,Ai,R1,...,Rj] |
| x (Tensor) | 必选输入 | 正向算子的输入，对应公式中的$x$。 | shape和数据类型必须与`dy`相同。 | float32、float16、bfloat16 | ND | 与`dy`一致 |
| rstd (Tensor) | 必选输入 | 正向计算得到的均方根倒数，对应公式中的$rstd$。 | 数据类型必须为float32；shape关系见“约束说明”。 | float32 | ND | 以[A1,...,Ai]为基准，可在末尾删除或补充大小为1的维度 |
| gamma (Tensor) | 必选输入 | 正向归一化计算的缩放因子，对应公式中的$\gamma$。 | 与`x`的shape关系见“约束说明”；有效数据类型组合见“约束说明”。 | float32、float16、bfloat16 | ND | 1-8维，形状为[R1,...,Rj] |
| dx (Tensor) | 必选输出 | 输入`x`的梯度，对应公式中的$dx$。 | shape与`x`相同，数据类型与`dy`相同。 | float32、float16、bfloat16 | ND | 与`x`一致 |
| dgamma (Tensor) | 必选输出 | 缩放因子`gamma`的梯度，对应公式中的$dgamma$。 | shape与`gamma`相同，数据类型固定为float32。 | float32 | ND | 与`gamma`一致 |

- <term>Atlas 推理系列产品</term>：`dy`、`x`、`gamma`和`dx`不支持bfloat16。

## 约束说明

- `dy`与`x`的shape必须相同。`gamma`的维度数不能大于`x`的维度数；若`gamma`为`j`维，则`gamma`的shape必须与`x`的末尾`j`个维度完全相同，即`x`的shape为[A1,...,Ai,R1,...,Rj]时，`gamma`的shape必须为[R1,...,Rj]。
- `rstd`的shape以[A1,...,Ai]为基准：可从末尾删除零个或多个大小为1的维度，或在末尾补充零个或多个大小为1的维度；其元素个数必须等于A1×...×Ai，当$i=0$时该乘积按1计算。非空场景下，RmsNorm输出的`rstd`满足该约束，可直接作为输入。
- 除下述<term>Ascend 950PR/Ascend 950DT</term>空Tensor场景外，所有输入维度的大小必须大于0。
- <term>Ascend 950PR/Ascend 950DT</term>：仅当[A1,...,Ai]中存在大小为0的维度且[R1,...,Rj]各维大小均大于0时支持空Tensor。此时`dy`、`x`、`rstd`和`dx`为空Tensor，`gamma`和`dgamma`为非空Tensor，`dgamma`的值为0。
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas 推理系列产品</term>：不支持空Tensor。
- <term>Atlas 推理系列产品</term>：`gamma`的总数据量必须大于等于32Bytes；该数据量等于R1×...×Rj×单个元素的字节数，也等于`dy`或`x`中每个连续归一化区间的数据量。
- 各产品支持的数据类型组合如下：

  - <term>Ascend 950PR/Ascend 950DT</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：

    | `dy`数据类型 | `x`数据类型 | `rstd`数据类型 | `gamma`数据类型 | `dx`数据类型 | `dgamma`数据类型 |
    | --- | --- | --- | --- | --- | --- |
    | float16 | float16 | float32 | float32 | float16 | float32 |
    | bfloat16 | bfloat16 | float32 | float32 | bfloat16 | float32 |
    | float16 | float16 | float32 | float16 | float16 | float32 |
    | float32 | float32 | float32 | float32 | float32 | float32 |
    | bfloat16 | bfloat16 | float32 | bfloat16 | bfloat16 | float32 |

  - <term>Atlas 推理系列产品</term>：

    | `dy`数据类型 | `x`数据类型 | `rstd`数据类型 | `gamma`数据类型 | `dx`数据类型 | `dgamma`数据类型 |
    | --- | --- | --- | --- | --- | --- |
    | float16 | float16 | float32 | float16 | float16 | float32 |
    | float32 | float32 | float32 | float32 | float32 | float32 |

- <term>Ascend 950PR/Ascend 950DT</term>：默认确定性实现。
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas 推理系列产品</term>：默认非确定性实现。

## 调用示例

示例代码如下，仅供参考。GE图模式的编译和执行过程请参考[算子调用](../../../docs/zh/invocation/quick_op_invocation.md#ge图模式)。

```c++
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_geir_rms_norm_grad.cpp
 * @brief RmsNormGrad 图模式（GE IR）构图调用示例
 *
 * 算子公式（rstd = 1/Rms(x) 为正向中间结果，直接作为输入）：
 *   m = 1/n * Σ (dy_i * gamma_i * x_i * rstd)
 *   dx_i = (dy_i * gamma_i - rstd * x_i * m) * rstd
 *   dgamma_i = Σ_p (rstd_p * x_{p,i} * dy_{p,i})（沿非归一化维度求和）
 *
 * 本示例构造一张仅含 op::RmsNormGrad 节点的计算图并执行：
 *   dy{2,16} 全 1.0；x{2,16} 全 1.0；rstd{2,1} 全 0.5（对应正向 epsilon=3）；gamma{16} 全 2.0
 *   => m = 1*2*1*0.5 = 1.0
 *      dx = (1*2 - 0.5*1*1.0) * 0.5 = 0.75
 *      dgamma = 2 行 * (1*1*0.5) = 1.0
 * 校验图模式全链路：proto 注册 / infershape+inferDataType / tiling / kernel。
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <functional>
#include <limits>
#include <map>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "graph/error_codes.h"
#include "ge_api.h"
#include "ops_proto_legacy.h"
#include "securec.h"

#include "../op_graph/rms_norm_grad_proto.h"

using namespace ge;
using std::string;
using std::vector;

namespace {
constexpr int32_t TEST_FAILED = -1;
constexpr int32_t TEST_SUCCESS = 0;
constexpr size_t TIME_BUFFER_SIZE = 64U;
constexpr size_t EXPECTED_OUTPUT_NUM = 2U;
constexpr int64_t BATCH_SIZE = 2;
constexpr int64_t HIDDEN_SIZE = 16;
constexpr int64_t DY_INPUT_INDEX = 0;
constexpr int64_t X_INPUT_INDEX = 1;
constexpr int64_t RSTD_INPUT_INDEX = 2;
constexpr int64_t GAMMA_INPUT_INDEX = 3;
constexpr uint32_t GRAPH_ID = 0U;
constexpr float DY_VALUE = 1.0F;
constexpr float X_VALUE = 1.0F;
constexpr float RSTD_VALUE = 0.5F;
constexpr float GAMMA_VALUE = 2.0F;
constexpr float EXPECTED_DX = 0.75F;
constexpr float EXPECTED_DGAMMA = 1.0F;
constexpr float CHECK_TOLERANCE = 1e-4F;
constexpr char GE_OPTION_DEVICE_ID[] = "ge.exec.deviceId";
constexpr char GE_OPTION_GRAPH_RUN_MODE[] = "ge.graphRunMode";
constexpr char DEFAULT_DEVICE_ID[] = "0";
constexpr char DEFAULT_GRAPH_RUN_MODE[] = "1";
constexpr char GRAPH_NAME[] = "rms_norm_grad_geir";
} // namespace

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

static string GetTime()
{
    const time_t timep = time(nullptr);
    if (timep == static_cast<time_t>(-1)) {
        return "unknown-time";
    }
    struct tm localTime {};
    if (localtime_r(&timep, &localTime) == nullptr) {
        return "unknown-time";
    }
    char tmp[TIME_BUFFER_SIZE] = {};
    if (strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", &localTime) == 0U) {
        return "unknown-time";
    }
    return tmp;
}

static void LogGeFailure(const char* apiName, uint32_t status)
{
    const AscendString errorMessage = GEGetErrorMsgV2();
    const char* detail = errorMessage.GetString();
    LOG_PRINT("%s - ERROR - [XIR]: %s failed, status=%u, error=%s\n", GetTime().c_str(), apiName, status,
              detail == nullptr ? "" : detail);
}

// 生成全 value 的 fp32 常量输入 Tensor
static int32_t GenConstDataFloat32(const vector<int64_t>& shape, float value, TensorDesc& desc, Tensor& tensor)
{
    desc.SetRealDimCnt(static_cast<int64_t>(shape.size()));
    size_t elementCount = 1U;
    for (int64_t dim : shape) {
        if (dim < 0) {
            LOG_PRINT("%s - ERROR - [XIR]: Input shape contains a negative dimension\n", GetTime().c_str());
            return TEST_FAILED;
        }
        const size_t dimSize = static_cast<size_t>(dim);
        if (dimSize != 0U && elementCount > std::numeric_limits<size_t>::max() / dimSize) {
            LOG_PRINT("%s - ERROR - [XIR]: Input element count overflow\n", GetTime().c_str());
            return TEST_FAILED;
        }
        elementCount *= dimSize;
    }
    if (elementCount > std::numeric_limits<size_t>::max() / sizeof(float)) {
        LOG_PRINT("%s - ERROR - [XIR]: Input byte size overflow\n", GetTime().c_str());
        return TEST_FAILED;
    }
    const size_t dataLen = elementCount * sizeof(float);
    vector<float> data;
    vector<uint8_t> dataBytes;
    if (elementCount > data.max_size()) {
        LOG_PRINT("%s - ERROR - [XIR]: Input element count exceeds vector capacity\n", GetTime().c_str());
        return TEST_FAILED;
    }
    if (dataLen > dataBytes.max_size()) {
        LOG_PRINT("%s - ERROR - [XIR]: Input byte size exceeds vector capacity\n", GetTime().c_str());
        return TEST_FAILED;
    }
    try {
        data.assign(elementCount, value);
        dataBytes.resize(dataLen);
    } catch (const std::bad_alloc&) {
        LOG_PRINT("%s - ERROR - [XIR]: Failed to allocate input data (%zu bytes)\n", GetTime().c_str(), dataLen);
        return TEST_FAILED;
    }
    if (dataLen != 0U) {
        const errno_t securecRet = memcpy_s(dataBytes.data(), dataBytes.size(), data.data(), dataLen);
        if (securecRet != EOK) {
            LOG_PRINT("%s - ERROR - [XIR]: Failed to copy input data, securec status=%d\n", GetTime().c_str(),
                      securecRet);
            return TEST_FAILED;
        }
    }
    tensor = Tensor(desc);
    const graphStatus status = tensor.SetData(std::move(dataBytes));
    if (status != GRAPH_SUCCESS) {
        LogGeFailure("Tensor::SetData", status);
        return TEST_FAILED;
    }
    return TEST_SUCCESS;
}

// 构造 Data 占位节点并接到 target 的指定输入上
static int32_t AddDataInput(const string& name, int64_t index, const vector<int64_t>& shape, float value,
                            const std::function<void(Operator&)>& setInput, Graph& graph, vector<ge::Tensor>& input,
                            vector<Operator>& inputs)
{
    auto data = op::Data(name.c_str()).set_attr_index(index);
    TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    Tensor tensor;
    int32_t ret = GenConstDataFloat32(shape, value, desc, tensor);
    if (ret != TEST_SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Failed to generate input data\n", GetTime().c_str());
        return TEST_FAILED;
    }
    graphStatus status = data.update_input_desc_x(desc);
    if (status != GRAPH_SUCCESS) {
        LogGeFailure("Data::update_input_desc_x", status);
        return TEST_FAILED;
    }
    status = data.update_output_desc_y(desc);
    if (status != GRAPH_SUCCESS) {
        LogGeFailure("Data::update_output_desc_y", status);
        return TEST_FAILED;
    }
    status = graph.AddOp(data);
    if (status != GRAPH_SUCCESS) {
        LogGeFailure("Graph::AddOp", status);
        return TEST_FAILED;
    }
    input.push_back(tensor);
    setInput(data);
    inputs.push_back(data);
    return TEST_SUCCESS;
}

static bool ValidateOutputMeta(const Tensor& tensor, const vector<int64_t>& expectedShape, const char* graphName,
                               const char* outputName)
{
    const TensorDesc desc = tensor.GetTensorDesc();
    bool valid = true;
    if (desc.GetShape().GetDims() != expectedShape) {
        LOG_PRINT("[CHECK][%s] %s shape mismatch\n", graphName, outputName);
        valid = false;
    }
    if (desc.GetDataType() != DT_FLOAT) {
        LOG_PRINT("[CHECK][%s] %s dtype %d != %d\n", graphName, outputName, static_cast<int32_t>(desc.GetDataType()),
                  static_cast<int32_t>(DT_FLOAT));
        valid = false;
    }
    if (desc.GetFormat() != FORMAT_ND) {
        LOG_PRINT("[CHECK][%s] %s format %d != %d\n", graphName, outputName, static_cast<int32_t>(desc.GetFormat()),
                  static_cast<int32_t>(FORMAT_ND));
        valid = false;
    }
    size_t expectedSize = sizeof(float);
    for (int64_t dim : expectedShape) {
        if (dim < 0 || (dim != 0 && expectedSize > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim))) {
            LOG_PRINT("[CHECK][%s] %s expected shape size overflow\n", graphName, outputName);
            return false;
        }
        expectedSize *= static_cast<size_t>(dim);
    }
    if (tensor.GetSize() != expectedSize) {
        LOG_PRINT("[CHECK][%s] %s data size %zu != %zu\n", graphName, outputName, tensor.GetSize(), expectedSize);
        valid = false;
    }
    if (expectedSize > 0 && tensor.GetData() == nullptr) {
        LOG_PRINT("[CHECK][%s] %s data is null\n", graphName, outputName);
        valid = false;
    }
    return valid;
}

static bool Close(float actual, float expected, float tolerance)
{
    return std::isfinite(actual) && std::fabs(actual - expected) <= tolerance;
}

static bool GetTensorDataFloat32(const Tensor& tensor, const char* graphName, const char* outputName,
                                 vector<float>& data)
{
    const size_t dataSize = tensor.GetSize();
    if (dataSize % sizeof(float) != 0U) {
        LOG_PRINT("[CHECK][%s] %s data size %zu is not aligned to sizeof(float)\n", graphName, outputName, dataSize);
        return false;
    }
    const size_t elementCount = dataSize / sizeof(float);
    if (elementCount > data.max_size()) {
        LOG_PRINT("[CHECK][%s] %s element count exceeds vector capacity\n", graphName, outputName);
        return false;
    }
    try {
        data.resize(elementCount);
    } catch (const std::bad_alloc&) {
        LOG_PRINT("[CHECK][%s] failed to allocate %s output buffer (%zu bytes)\n", graphName, outputName, dataSize);
        return false;
    }
    if (dataSize == 0U) {
        return true;
    }
    if (tensor.GetData() == nullptr) {
        LOG_PRINT("[CHECK][%s] %s data is null\n", graphName, outputName);
        return false;
    }
    const errno_t securecRet = memcpy_s(data.data(), dataSize, tensor.GetData(), dataSize);
    if (securecRet != EOK) {
        LOG_PRINT("[CHECK][%s] failed to copy %s output data, securec status=%d\n", graphName, outputName, securecRet);
        return false;
    }
    return true;
}

// 构造并运行一张仅含 RmsNormGrad 节点的图，校验输出。
static int32_t RunGraphCase(const char* graphName)
{
    Graph graph(graphName);
    std::vector<ge::Tensor> input;
    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    // 算子节点：dy/x shape {2,16}；rstd shape {2,1}；gamma shape {16}
    auto rmsNormGradOp = op::RmsNormGrad("rms_norm_grad_1");
    const vector<int64_t> xShape = {BATCH_SIZE, HIDDEN_SIZE};
    const vector<int64_t> rstdShape = {BATCH_SIZE, 1};
    const vector<int64_t> gammaShape = {HIDDEN_SIZE};

    // 输入 dy：全 1.0
    int32_t ret = AddDataInput(
        "placeholder_dy", DY_INPUT_INDEX, xShape, DY_VALUE,
        [&rmsNormGradOp](Operator& op) { rmsNormGradOp.set_input_dy(op); }, graph, input, inputs);
    if (ret != TEST_SUCCESS) {
        return TEST_FAILED;
    }
    // 输入 x：全 1.0
    ret = AddDataInput(
        "placeholder_x", X_INPUT_INDEX, xShape, X_VALUE,
        [&rmsNormGradOp](Operator& op) { rmsNormGradOp.set_input_x(op); }, graph, input, inputs);
    if (ret != TEST_SUCCESS) {
        return TEST_FAILED;
    }
    // 输入 rstd：全 0.5
    ret = AddDataInput(
        "placeholder_rstd", RSTD_INPUT_INDEX, rstdShape, RSTD_VALUE,
        [&rmsNormGradOp](Operator& op) { rmsNormGradOp.set_input_rstd(op); }, graph, input, inputs);
    if (ret != TEST_SUCCESS) {
        return TEST_FAILED;
    }
    // 输入 gamma：全 2.0
    ret = AddDataInput(
        "placeholder_gamma", GAMMA_INPUT_INDEX, gammaShape, GAMMA_VALUE,
        [&rmsNormGradOp](Operator& op) { rmsNormGradOp.set_input_gamma(op); }, graph, input, inputs);
    if (ret != TEST_SUCCESS) {
        return TEST_FAILED;
    }

    // 输出 dx / dgamma：声明输出 desc（dgamma 恒为 fp32）
    TensorDesc dxDesc = TensorDesc(ge::Shape(xShape), FORMAT_ND, DT_FLOAT);
    graphStatus graphStatusRet = rmsNormGradOp.update_output_desc_dx(dxDesc);
    if (graphStatusRet != GRAPH_SUCCESS) {
        LogGeFailure("RmsNormGrad::update_output_desc_dx", graphStatusRet);
        return TEST_FAILED;
    }
    TensorDesc dgammaDesc = TensorDesc(ge::Shape(gammaShape), FORMAT_ND, DT_FLOAT);
    graphStatusRet = rmsNormGradOp.update_output_desc_dgamma(dgammaDesc);
    if (graphStatusRet != GRAPH_SUCCESS) {
        LogGeFailure("RmsNormGrad::update_output_desc_dgamma", graphStatusRet);
        return TEST_FAILED;
    }
    outputs.push_back(rmsNormGradOp);

    graph.SetInputs(inputs).SetOutputs(outputs);

    LOG_PRINT("%s - INFO - [XIR]: AddGraph + RunGraph (%s)\n", GetTime().c_str(), graphName);
    std::map<AscendString, AscendString> buildOptions = {};
    ge::Session session(buildOptions);
    std::map<AscendString, AscendString> graphOptions = {};
    Status status = session.AddGraph(GRAPH_ID, graph, graphOptions);
    if (status != GRAPH_SUCCESS) {
        LogGeFailure("Session::AddGraph", status);
        return TEST_FAILED;
    }

    std::vector<ge::Tensor> output;
    status = session.RunGraph(GRAPH_ID, input, output);
    if (status != GRAPH_SUCCESS) {
        LogGeFailure("Session::RunGraph", status);
        return TEST_FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: RunGraph succeeded, outputs=%zu\n", GetTime().c_str(), output.size());

    // 校验：dx = (dy*gamma - rstd*x*m) * rstd = 0.75；dgamma = Σ(dy*x*rstd) = 1.0
    int failCnt = 0;
    if (output.size() != EXPECTED_OUTPUT_NUM) {
        LOG_PRINT("[CHECK][%s] output num %zu != %zu\n", graphName, output.size(), EXPECTED_OUTPUT_NUM);
        failCnt++;
    } else {
        const bool dxMetaValid = ValidateOutputMeta(output[0], xShape, graphName, "dx");
        const bool dgammaMetaValid = ValidateOutputMeta(output[1], gammaShape, graphName, "dgamma");
        if (!dxMetaValid || !dgammaMetaValid) {
            failCnt++;
        } else {
            vector<float> dxRes;
            vector<float> dgammaRes;
            if (!GetTensorDataFloat32(output[0], graphName, "dx", dxRes) ||
                !GetTensorDataFloat32(output[1], graphName, "dgamma", dgammaRes)) {
                failCnt++;
            } else {
                for (size_t i = 0; i < dxRes.size(); i++) {
                    if (!Close(dxRes[i], EXPECTED_DX, CHECK_TOLERANCE)) {
                        LOG_PRINT("dx[%zu] = %f, expected %f\n", i, dxRes[i], EXPECTED_DX);
                        failCnt++;
                    }
                }
                for (size_t i = 0; i < dgammaRes.size(); i++) {
                    if (!Close(dgammaRes[i], EXPECTED_DGAMMA, CHECK_TOLERANCE)) {
                        LOG_PRINT("dgamma[%zu] = %f, expected %f\n", i, dgammaRes[i], EXPECTED_DGAMMA);
                        failCnt++;
                    }
                }
                LOG_PRINT("[CHECK][%s] dx[0]=%f dgamma[0]=%f\n", graphName, dxRes[0], dgammaRes[0]);
            }
        }
    }
    LOG_PRINT("[CHECK][%s] %s\n", graphName, failCnt == 0 ? "PASS" : "FAIL");
    return failCnt == 0 ? TEST_SUCCESS : TEST_FAILED;
}

int main()
{
    LOG_PRINT("%s - INFO - [XIR]: GEInitialize\n", GetTime().c_str());
    std::map<AscendString, AscendString> globalOptions = {{GE_OPTION_DEVICE_ID, DEFAULT_DEVICE_ID},
                                                          {GE_OPTION_GRAPH_RUN_MODE, DEFAULT_GRAPH_RUN_MODE}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != GRAPH_SUCCESS) {
        LogGeFailure("GEInitialize", ret);
        return TEST_FAILED;
    }

    int failCnt = (RunGraphCase(GRAPH_NAME) != TEST_SUCCESS);

    ret = ge::GEFinalize();
    if (ret != GRAPH_SUCCESS) {
        LogGeFailure("GEFinalize", ret);
        failCnt++;
    }
    LOG_PRINT("[CHECK] total failures: %d, %s\n", failCnt, failCnt == 0 ? "PASS" : "FAIL");
    return failCnt == 0 ? TEST_SUCCESS : TEST_FAILED;
}
```
