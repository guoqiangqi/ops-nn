/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// 文件导读：把已存在的 RMSNorm 小算子图识别为标准 RmsNorm 节点。
// 公式为 y = x / sqrt(mean(x*x) + epsilon) * gamma；本文件负责改图，不实现 NPU kernel。
// 阅读顺序：Run 遍历尾部 → Candidate 证明上游语义 → Shapes/Closed 检查边界 → MakeReplacement。
// 任一证明失败都放弃本候选，原图仍可执行。逐函数说明见 rms_norm_fusion_pass.cpp.guide.md。
#include "rms_norm_fusion_pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "error_util.h"
#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "ge/fusion/graph_rewriter.h"
#include "ge/fusion/pass/fusion_pass_reg.h"
#include "ge/ge_utils.h"

namespace ops {
namespace {
constexpr const char* kPassName = "RmsNormFusionPass";
constexpr size_t kMaxRank = 8;
// 一条张量边必须同时记录“来自哪个节点”和“该节点的第几个输出”。
// 同一个节点的不同输出不是同一张量；后续比较不能只比较节点名。
using Edge = std::pair<ge::GNodePtr, int32_t>;
using Dims = std::vector<int64_t>;
using ge::fusion::NodeIo;

// 读取 GE 节点名，作为当前图内识别同一个节点的依据；读取失败返回空串。
std::string Name(const ge::GNode& node)
{
    ge::AscendString value;
    return node.GetName(value) == ge::GRAPH_SUCCESS && value.GetString() != nullptr ? value.GetString() : "";
}

// 读取算子类型，如 Mul、Cast；它与节点实例名是两个不同概念。
std::string Type(const ge::GNode& node)
{
    ge::AscendString value;
    return node.GetType(value) == ge::GRAPH_SUCCESS && value.GetString() != nullptr ? value.GetString() : "";
}

// 同时核对类型、输入输出数量和输出端口，避免仅凭同名算子就接受不同接口形态。
bool Is(const Edge& edge, const char* type, size_t inputs)
{
    return edge.first != nullptr && edge.second == 0 && Type(*edge.first) == type &&
           edge.first->GetInputsSize() == inputs && edge.first->GetOutputsSize() == 1;
}

// 从一条输出边向前追溯指定输入，便于沿统计链逐级寻找生产者。
Edge Input(const Edge& edge, int32_t index = 0)
{
    return edge.first == nullptr ? Edge{} : edge.first->GetInDataNodesAndPortIndexs(index);
}

// 只有节点身份及输出端口都相同，才视为同源；用于证明 Mul(X,X) 确实是平方。
bool Same(const Edge& lhs, const Edge& rhs)
{
    return lhs.first != nullptr && rhs.first != nullptr && lhs.second == rhs.second && !Name(*lhs.first).empty() &&
           Name(*lhs.first) == Name(*rhs.first);
}

// 张量描述符保存 shape、dtype 和 format；后续安全判断都读取实际图描述符。
bool Describe(const Edge& edge, ge::TensorDesc& desc)
{
    return edge.first != nullptr && edge.second >= 0 &&
           edge.first->GetOutputDesc(edge.second, desc) == ge::GRAPH_SUCCESS;
}

// 这里的低精度仅指 FP16/BF16，不包括整数和 FP64。
bool Half(ge::DataType type) { return type == ge::DT_FLOAT16 || type == ge::DT_BF16; }

// 限定本 pass 的浮点类型集合；数学公式相似并不意味着任意 dtype 都能替换。
bool Floating(ge::DataType type) { return type == ge::DT_FLOAT || Half(type); }

// 一次候选匹配的局部证明记录，不是跨回调缓存。
// x 是最初的输入，computeX 是归一化实际使用的输入（可能已升为 FP32）。
// scale/reduction 记录统计链，nodes/restores/moments 用于后续检查共享、恢复维度和精度。
struct Match {
    // 输入边界分别保留原始精度和计算精度，二者在 T2/T3/T4 中可能不同。
    Edge x;
    Edge computeX;
    Edge gamma;
    Edge output;
    Edge reduction;
    Edge scale;
    // 收集证明过程中经过的节点，Closed 用它判断是否存在外部消费者。
    std::map<std::string, ge::GNode> nodes;
    std::vector<Edge> restores;
    std::vector<Edge> moments;
    Dims axes;
    Dims gammaShape;
    ge::DataType computeType = ge::DT_UNDEFINED;
    ge::DataType fusedType = ge::DT_UNDEFINED;
    float epsilon = 0.0F;
    double factor = 0.0;
    ge::DataType factorType = ge::DT_UNDEFINED;
    // sum/divide 区分均值写法；downcast 表示乘 gamma 之前已经降回低精度。
    bool sum = false;
    bool divide = false;
    bool downcast = false;

    // 按节点名去重；所有加入的算术边都必须来自有效的第 0 个输出。
    bool Add(const Edge& edge)
    {
        if (edge.first == nullptr || edge.second != 0 || Name(*edge.first).empty()) {
            return false;
        }
        nodes.emplace(Name(*edge.first), *edge.first);
        return true;
    }
};

// 用 memcpy 读取常量字节，避免直接强转指针带来的未对齐访问和别名问题。
template <typename T>
T Load(const uint8_t* data)
{
    T result;
    std::memcpy(&result, data, sizeof(result));
    return result;
}

// 把常量中的 16 位编码还原成数值：BF16 可补齐 FP32 低位，FP16 需拆指数与尾数。
// Scalar 随后会拒绝非有限数，不让 NaN/Inf 参与融合证明。
double Decode16(uint16_t bits, ge::DataType dtype)
{
    if (dtype == ge::DT_BF16) {
        const uint32_t wide = static_cast<uint32_t>(bits) << 16;
        return Load<float>(reinterpret_cast<const uint8_t*>(&wide));
    }
    const int exponent = (bits >> 10) & 31;
    const int mantissa = bits & 1023;
    const double magnitude = exponent == 31 ? std::numeric_limits<double>::infinity() :
                             exponent == 0  ? std::ldexp(static_cast<double>(mantissa), -24) :
                                              std::ldexp(static_cast<double>(1024 + mantissa), exponent - 25);
    return (bits & 32768) != 0 ? -magnitude : magnitude;
}

// 只接受图中的 Const/Constant 节点；运行时计算出的值即使碰巧相等也不作为常量证据。
bool Constant(const Edge& edge, ge::Tensor& tensor, Match& match)
{
    return (Is(edge, "Const", 0) || Is(edge, "Constant", 0)) &&
           edge.first->GetAttr("value", tensor) == ge::GRAPH_SUCCESS && match.Add(edge);
}

// 读取单元素浮点常量：允许零维标量或全 1 shape，并检查 ND 格式、字节数和有限性。
bool Scalar(const Edge& edge, double& value, ge::DataType& dtype, Match& match)
{
    ge::Tensor tensor;
    if (!Constant(edge, tensor, match)) {
        return false;
    }
    const auto desc = tensor.GetTensorDesc();
    const auto dims = desc.GetShape().GetDims();
    if (tensor.GetData() == nullptr || desc.GetFormat() != ge::FORMAT_ND ||
        !std::all_of(dims.begin(), dims.end(), [](int64_t dim) { return dim == 1; })) {
        return false;
    }
    dtype = desc.GetDataType();
    if (dtype == ge::DT_FLOAT && tensor.GetSize() == sizeof(float)) {
        value = Load<float>(tensor.GetData());
    } else if (Half(dtype) && tensor.GetSize() == sizeof(uint16_t)) {
        value = Decode16(Load<uint16_t>(tensor.GetData()), dtype);
    } else {
        return false;
    }
    return std::isfinite(value);
}

// 指数 2、0.5、-0.5 及分子 1 等语义常量必须精确相等；不使用近似误差窗口。
bool Exact(const Edge& edge, double expected, Match& match)
{
    double value = 0;
    ge::DataType dtype;
    return Scalar(edge, value, dtype, match) && value == expected;
}

// 解析 axes/shape 的 INT32 或 INT64 常量，同时核验长度和实际存储字节数。
bool Integers(const Edge& edge, Dims& values, Match& match)
{
    ge::Tensor tensor;
    if (!Constant(edge, tensor, match)) {
        return false;
    }
    const auto desc = tensor.GetTensorDesc();
    const auto shape = desc.GetShape().GetDims();
    const auto dtype = desc.GetDataType();
    if (shape.size() > 1 || (dtype != ge::DT_INT32 && dtype != ge::DT_INT64)) {
        return false;
    }
    const int64_t count = shape.empty() ? 1 : shape[0];
    const size_t width = dtype == ge::DT_INT32 ? sizeof(int32_t) : sizeof(int64_t);
    if (count <= 0 || count > 64 || tensor.GetData() == nullptr ||
        tensor.GetSize() != static_cast<size_t>(count) * width) {
        return false;
    }
    values.clear();
    for (int64_t i = 0; i < count; ++i) {
        const auto* p = tensor.GetData() + static_cast<size_t>(i) * width;
        values.push_back(dtype == ge::DT_INT32 ? Load<int32_t>(p) : Load<int64_t>(p));
    }
    return true;
}

// 均值可能先删除归约维，再用 Reshape/Unsqueeze/ExpandDims 补回。
// 此处只记录并越过这些恢复节点；Shapes 会继续证明它们确实恢复了正确的维度。
bool StripRestore(Edge& edge, Match& match)
{
    for (size_t count = 0; count < 4; ++count) {
        const bool tensorAxes = Is(edge, "Reshape", 2) || Is(edge, "ExpandDims", 2);
        const bool attributeAxes = Is(edge, "Unsqueeze", 1) || Is(edge, "UnsqueezeV2", 1);
        if (!tensorAxes && !attributeAxes) {
            return true;
        }
        Dims axes;
        if (tensorAxes ? !Integers(Input(edge, 1), axes, match) :
                         edge.first->GetAttr(Is(edge, "UnsqueezeV2", 1) ? "axis" : "axes", axes) != ge::GRAPH_SUCCESS ||
                             axes.empty()) {
            return false;
        }
        match.restores.push_back(edge);
        if (!match.Add(edge)) {
            return false;
        }
        edge = Input(edge);
    }
    return false;
}

// 证明开根/倒数链。inverse=true 表示归一化采用乘法，需要 1/sqrt(v)；
// inverse=false 表示后续要除以 sqrt(v)。例如 1/Sqrt(v) 只接受分子精确为 1。
bool Root(Edge edge, bool inverse, Edge& stable, Match& match)
{
    if (!StripRestore(edge, match)) {
        return false;
    }
    match.moments.push_back(edge);
    if ((inverse && Is(edge, "Rsqrt", 1)) || (!inverse && Is(edge, "Sqrt", 1))) {
        stable = Input(edge);
        return match.Add(edge);
    }
    if (Is(edge, "Pow", 2) && Exact(Input(edge, 1), inverse ? -0.5 : 0.5, match)) {
        stable = Input(edge);
        return match.Add(edge);
    }
    if (inverse && Is(edge, "Reciprocal", 1)) {
        return match.Add(edge) && Root(Input(edge), false, stable, match);
    }
    if (inverse && (Is(edge, "Div", 2) || Is(edge, "RealDiv", 2)) && Exact(Input(edge), 1.0, match)) {
        return match.Add(edge) && Root(Input(edge, 1), false, stable, match);
    }
    return false;
}

// 寻找 mean + epsilon，兼容 Add/AddV2 两种输入顺序及 Adds 属性形式。
// epsilon 必须有限、非负且可精确表示成 FP32；不能把运行时输入折成固定属性。
bool Epsilon(Edge edge, Edge& mean, Match& match)
{
    if (!StripRestore(edge, match)) {
        return false;
    }
    match.moments.push_back(edge);
    if (Is(edge, "Adds", 1)) {
        mean = Input(edge);
        return edge.first->GetAttr("value", match.epsilon) == ge::GRAPH_SUCCESS && std::isfinite(match.epsilon) &&
               match.epsilon >= 0 && match.Add(edge);
    }
    if (!Is(edge, "Add", 2) && !Is(edge, "AddV2", 2)) {
        return false;
    }
    for (int32_t port = 0; port < 2; ++port) {
        auto candidate = match;
        double epsilon = 0;
        ge::DataType dtype;
        if (Scalar(Input(edge, port), epsilon, dtype, candidate) && epsilon >= 0 &&
            static_cast<double>(static_cast<float>(epsilon)) == epsilon) {
            candidate.epsilon = static_cast<float>(epsilon);
            mean = Input(edge, 1 - port);
            candidate.Add(edge);
            match = std::move(candidate);
            return true;
        }
    }
    return false;
}

// 识别 ReduceMean，或先 ReduceSum 再乘 1/N、除以 N 的等价写法。
// 此处收集 axes 和比例常量；真正的 N 要等 Shapes 确认归约尾维后再核对。
bool Mean(Edge edge, Edge& square, Match& match)
{
    if (!StripRestore(edge, match)) {
        return false;
    }
    match.moments.push_back(edge);
    const bool div = Is(edge, "Div", 2) || Is(edge, "RealDiv", 2);
    if (div || Is(edge, "Mul", 2)) {
        bool found = false;
        for (int32_t p = 1; p >= (div ? 1 : 0); --p) {
            auto candidate = match;
            if (Scalar(Input(edge, p), candidate.factor, candidate.factorType, candidate)) {
                candidate.sum = true;
                candidate.divide = div;
                candidate.Add(edge);
                edge = Input(edge, 1 - p);
                match = std::move(candidate);
                found = true;
                break;
            }
        }
        if (!found || !StripRestore(edge, match)) {
            return false;
        }
        match.moments.push_back(edge);
    }
    const bool attrAxes = Is(edge, match.sum ? "ReduceSumD" : "ReduceMeanD", 1);
    const bool inputAxes = Is(edge, match.sum ? "ReduceSum" : "ReduceMean", 2);
    if ((!attrAxes && !inputAxes) || (attrAxes ? edge.first->GetAttr("axes", match.axes) != ge::GRAPH_SUCCESS :
                                                 !Integers(Input(edge, 1), match.axes, match))) {
        return false;
    }
    match.reduction = edge;
    square = Input(edge);
    return match.Add(edge);
}

// 识别 Square(X)、Mul(X,X)、Pow(X,2) 三种平方写法，并返回它们的原始输入。
bool Square(const Edge& edge, Edge& x, Match& match)
{
    if (Is(edge, "Square", 1) || (Is(edge, "Mul", 2) && Same(Input(edge), Input(edge, 1))) ||
        (Is(edge, "Pow", 2) && Exact(Input(edge, 1), 2.0, match))) {
        x = Input(edge);
        return match.Add(edge);
    }
    return false;
}

// 只穿过同 shape、ND 格式的 FP16/BF16 → FP32 转换；这种提升不丢失原始低精度数值。
bool Lift(Edge& edge, Match& match)
{
    if (!Is(edge, "Cast", 1)) {
        return true;
    }
    ge::TensorDesc src;
    ge::TensorDesc dst;
    if (!Describe(Input(edge), src) || !Describe(edge, dst) || !Half(src.GetDataType()) ||
        dst.GetDataType() != ge::DT_FLOAT || src.GetShape().GetDims() != dst.GetShape().GetDims() ||
        src.GetFormat() != ge::FORMAT_ND || dst.GetFormat() != ge::FORMAT_ND) {
        return false;
    }
    match.Add(edge);
    edge = Input(edge);
    return true;
}

// 计算静态维度乘积；未知维、零/负维和 int64 溢出都不能用来证明归约元素数。
bool Product(const Dims& dims, int64_t& size)
{
    size = 1;
    for (int64_t dim : dims) {
        if (dim <= 0 || size > std::numeric_limits<int64_t>::max() / dim) {
            return false;
        }
        size *= dim;
    }
    return true;
}

// Round to the constant's dtype, with ties to even and no tolerance window.
// N 或 1/N 在常量 dtype 中可能无法精确表示，需要先按该 dtype 的舍入规则求期望值。
// 恰好在两数中间时选偶数尾数（ties-to-even），再做精确比较，而不是放宽融合容差。
double Rounded(double value, ge::DataType dtype)
{
    if (dtype == ge::DT_FLOAT) {
        return static_cast<float>(value);
    }
    if (!Half(dtype) || !std::isfinite(value) || value <= 0) {
        return -1;
    }
    int exponent = 0;
    std::frexp(value, &exponent);
    // 有效位数含隐含首位；minimum 限制最小步长，覆盖低于正常指数范围的非正规数。
    const int precision = dtype == ge::DT_FLOAT16 ? 11 : 8;
    const int minimum = dtype == ge::DT_FLOAT16 ? -24 : -133;
    const double step = std::ldexp(1.0, std::max(exponent - precision, minimum));
    const double scaled = value / step;
    const double floor = std::floor(scaled);
    const double fraction = scaled - floor;
    // 超过半步向上；恰好半步时，仅在下方整数为奇数时向上，使最终整数为偶数。
    return (floor + (fraction > 0.5 || (fraction == 0.5 && std::fmod(floor, 2.0) != 0.0))) * step;
}

// 同时比较形状、元素类型和布局；只比较元素个数不能保证替换后接口一致。
bool SameDesc(const ge::TensorDesc& a, const ge::TensorDesc& b)
{
    return a.GetShape().GetDims() == b.GetShape().GetDims() && a.GetDataType() == b.GetDataType() &&
           a.GetFormat() == b.GetFormat();
}

// 按广播的右对齐规则补前导 1，再要求与 keepdims 的统计量形状完全相同。
bool BroadcastScale(const Dims& actual, const Dims& expected)
{
    if (actual.size() > expected.size()) {
        return false;
    }
    Dims padded(expected.size() - actual.size(), 1);
    padded.insert(padded.end(), actual.begin(), actual.end());
    // Unknown dimensions cannot prove equality after a right-alignment shift.
    return padded == expected;
}

// 证明归约轴、gamma 广播、keepdims 恢复及最终 dtype 是一致的。
// 例如 x=[2,4,16]、axes=[-2,-1]，归约尾维是 [4,16]，统计量应能表示为 [2,1,1]。
bool Shapes(Match& match)
{
    ge::TensorDesc x;
    ge::TensorDesc gamma;
    ge::TensorDesc y;
    ge::TensorDesc scale;
    if (!Describe(match.x, x) || !Describe(match.gamma, gamma) || !Describe(match.output, y) ||
        !Describe(match.scale, scale) || x.GetFormat() != ge::FORMAT_ND || gamma.GetFormat() != ge::FORMAT_ND ||
        y.GetFormat() != ge::FORMAT_ND || y.GetShape().GetDims() != x.GetShape().GetDims()) {
        return false;
    }
    const auto dims = x.GetShape().GetDims();
    if (dims.empty() || dims.size() > kMaxRank || match.axes.empty() || match.axes.size() > dims.size() ||
        std::any_of(dims.begin(), dims.end(), [](int64_t d) { return d == 0 || d < -1; })) {
        return false;
    }
    for (auto& axis : match.axes) {
        if (axis < -static_cast<int64_t>(dims.size()) || axis >= static_cast<int64_t>(dims.size())) {
            return false;
        }
        if (axis < 0) {
            axis += static_cast<int64_t>(dims.size());
        }
    }
    // 负轴已换成正轴；排序后必须恰好等于连续尾轴，重复轴也会因此被拒绝。
    std::sort(match.axes.begin(), match.axes.end());
    const size_t begin = dims.size() - match.axes.size();
    for (size_t i = 0; i < match.axes.size(); ++i) {
        if (match.axes[i] != static_cast<int64_t>(begin + i)) {
            return false;
        }
    }
    // 归约范围由 axes 决定，N 只计算这些尾维，不能误用整个 x 的元素数。
    match.gammaShape = Dims(dims.begin() + begin, dims.end());
    int64_t count = 0;
    if (!Product(match.gammaShape, count)) {
        return false;
    }
    if (match.sum &&
        (std::find(dims.begin(), dims.end(), -1) != dims.end() ||
         match.factor != Rounded(match.divide ? static_cast<double>(count) : 1.0 / count, match.factorType))) {
        return false;
    }
    const auto gammaDims = gamma.GetShape().GetDims();
    if (gammaDims.size() > dims.size()) {
        return false;
    }
    // gamma 可带可消除的前导 1，但不能随 batch 变化；尾部必须与归约维逐维一致。
    Dims padded(dims.size() - gammaDims.size(), 1);
    padded.insert(padded.end(), gammaDims.begin(), gammaDims.end());
    for (size_t i = 0; i < dims.size(); ++i) {
        if (padded[i] != (i < begin ? 1 : dims[i])) {
            return false;
        }
    }
    Dims keep = dims;
    std::fill(keep.begin() + begin, keep.end(), 1);
    Dims reduced(dims.begin(), dims.begin() + begin);
    bool keepdims = false;
    ge::TensorDesc reductionDesc;
    // The IR default is false; ES can omit attributes equal to their defaults.
    (void)match.reduction.first->GetAttr("keep_dims", keepdims);
    if (!Describe(match.reduction, reductionDesc) ||
        reductionDesc.GetShape().GetDims() != (keepdims ? keep : reduced) ||
        !BroadcastScale(scale.GetShape().GetDims(), keep)) {
        return false;
    }
    // Every restored tensor must be precisely the keepdims representation of the reduction.
    for (const auto& restore : match.restores) {
        ge::TensorDesc before;
        ge::TensorDesc after;
        int64_t beforeSize = 0;
        int64_t afterSize = 0;
        if (!Describe(Input(restore), before) || !Describe(restore, after) || before.GetShape().GetDims() != reduced ||
            after.GetShape().GetDims() != keep || !Product(reduced, beforeSize) || !Product(keep, afterSize) ||
            beforeSize != afterSize) {
            return false;
        }
    }
    for (const auto& moment : match.moments) {
        ge::TensorDesc desc;
        if (!Describe(moment, desc) || desc.GetDataType() != match.computeType ||
            (desc.GetShape().GetDims() != keep && desc.GetShape().GetDims() != reduced)) {
            return false;
        }
    }
    match.fusedType = match.downcast ? x.GetDataType() : match.computeType;
    return Floating(match.fusedType) && y.GetDataType() == match.fusedType && gamma.GetDataType() == match.fusedType &&
           (!match.downcast || (Half(x.GetDataType()) && match.computeType == ge::DT_FLOAT));
}

// 区分全 shape 残差与按通道广播的 beta：另一输入须与当前输出描述符完全相同。
// 还要有非平凡的非归约前缀，否则 [H] 或 [1,H] 不能仅凭 shape 排除 beta。
bool ResidualAdd(const Edge& output, const Edge& consumer, size_t prefixRank)
{
    const auto& add = *consumer.first;
    if (add.GetInputsSize() != 2 || (consumer.second != 0 && consumer.second != 1)) {
        return false;
    }
    ge::TensorDesc y;
    ge::TensorDesc residual;
    if (!Describe(output, y) || !Describe(add.GetInDataNodesAndPortIndexs(1 - consumer.second), residual) ||
        !SameDesc(y, residual)) {
        return false;
    }
    const auto dims = y.GetShape().GetDims();
    if (prefixRank > dims.size() || std::any_of(dims.begin(), dims.end(), [](int64_t d) { return d <= 0; })) {
        return false;
    }
    // A nontrivial prefix distinguishes a full elementwise residual from a
    // channel-only beta. Rank-1/all-singleton-prefix cases remain ambiguous.
    return std::any_of(dims.begin(), dims.begin() + prefixRank, [](int64_t d) { return d > 1; });
}

// 检查结果流向的全部 Add/AddV2，并沿 Cast 链继续检查，避免漏掉间接 beta。
// T0/T3 的合法残差可留在边界外；T2/T4 少一次中间低精度舍入，残差相消实测超差，故保留原图。
bool OutputConsumers(const Match& match)
{
    ge::TensorDesc x;
    if (!Describe(match.x, x)) {
        return false;
    }
    const size_t prefixRank = x.GetShape().GetDims().size() - match.axes.size();
    std::vector<Edge> pending{match.output};
    std::set<std::string> visited;
    while (!pending.empty()) {
        const auto output = pending.back();
        pending.pop_back();
        if (!visited.insert(Name(*output.first)).second) {
            continue;
        }
        for (const auto& consumer : output.first->GetOutDataNodesAndPortIndexs(output.second)) {
            if (consumer.first == nullptr) {
                return false;
            }
            const auto type = Type(*consumer.first);
            if (type == "Add" || type == "AddV2") {
                // T2/T4 round the normalized value before multiplying gamma.
                // RmsNorm removes that rounding; residual cancellation can
                // amplify the difference beyond the output precision contract.
                if (match.downcast || !ResidualAdd(output, consumer, prefixRank)) {
                    return false;
                }
            }
            if (type == "Cast") {
                pending.push_back({consumer.first, 0});
            }
        }
    }
    return true;
}

// 检查候选内部是否自洽：没有控制边，连接两端的描述符相同，中间计算结果没有外部使用者。
// 最终 y 可以被外部使用，常量也允许共享；统计中间量若被外部使用则不能按本方案替换。
bool Closed(const Match& match)
{
    if (!OutputConsumers(match)) {
        return false;
    }
    for (const auto& item : match.nodes) {
        const auto& node = item.second;
        // Candidate accepts only built-in arithmetic/shape primitives with fixed
        // arity. Function and control-flow nodes are outside those IR contracts.
        if (!node.GetInControlNodes().empty() || !node.GetOutControlNodes().empty()) {
            OPS_LOG_D(kPassName, "skip: control dependency %s", item.first.c_str());
            return false;
        }
        const bool constant = Type(node) == "Const" || Type(node) == "Constant";
        if (constant) {
            // Statistical constants are outside the pattern boundary and may be shared.
        } else {
            ge::TensorDesc desc;
            if (node.GetOutputDesc(0, desc) != ge::GRAPH_SUCCESS || desc.GetFormat() != ge::FORMAT_ND ||
                !Floating(desc.GetDataType()) ||
                (Type(node) != "Cast" && Type(node) != "Mul" && desc.GetDataType() != match.computeType)) {
                OPS_LOG_D(kPassName, "skip: node dtype %s", item.first.c_str());
                return false;
            }
        }
        for (int32_t i = 0; i < static_cast<int32_t>(node.GetInputsSize()); ++i) {
            const auto source = node.GetInDataNodesAndPortIndexs(i);
            ge::TensorDesc src;
            ge::TensorDesc dst;
            if (!Describe(source, src) || node.GetInputDesc(i, dst) != ge::GRAPH_SUCCESS || !SameDesc(src, dst) ||
                (!Same(source, match.x) && !Same(source, match.gamma) && match.nodes.count(Name(*source.first)) == 0)) {
                OPS_LOG_D(kPassName, "skip: input descriptor %s:%d", item.first.c_str(), i);
                return false;
            }
        }
        if (item.first == Name(*match.output.first)) {
            continue;
        }
        if (constant) {
            continue;
        }
        for (const auto& consumer : node.GetOutDataNodesAndPortIndexs(0)) {
            if (consumer.first == nullptr || match.nodes.count(Name(*consumer.first)) == 0) {
                OPS_LOG_D(kPassName, "skip: side consumer %s", item.first.c_str());
                return false;
            }
        }
    }
    return true;
}

// 用户显式指定执行流时，不能把不同流上的计算合成一个节点。
// 所有非 Const 候选必须具有同样的标签（包括未设置）；避免上游统计节点的约束被丢弃。
// 其余执行属性的继承和合法性仍由 GE 的基础 Replace 完成，替换异常会向框架返回错误。
bool ExecutionCompatible(const Match& match)
{
    std::string label;
    bool initialized = false;
    for (const auto& item : match.nodes) {
        auto node = item.second;
        if (Type(node) == "Const" || Type(node) == "Constant") {
            continue;
        }
        ge::AscendString value;
        std::string current;
        if (node.HasAttr("_user_stream_label")) {
            if (node.GetAttr("_user_stream_label", value) != ge::GRAPH_SUCCESS || value.GetString() == nullptr) {
                return false;
            }
            current = value.GetString();
        }
        if (initialized && label != current) {
            return false;
        }
        initialized = true;
        label = current;
    }
    return true;
}

// 从最终乘 gamma 的 Mul 倒推完整公式，不仅检查尾部拓扑是否相似。
// gammaPort/scalePort 表示本次尝试把哪个输入解释成 gamma/统计量；失败可换顺序重试。
bool Candidate(const Edge& output, int32_t gammaPort, int32_t scalePort, Match& match)
{
    match.output = output;
    match.gamma = Input(output, gammaPort);
    Edge normalized = Input(output, 1 - gammaPort);
    ge::DataType normalizedType = ge::DT_UNDEFINED;
    match.Add(output);
    // 这是 T2/T4 的关键舍入位置：先把 normalized 降精度，再做最终 gamma 乘法。
    if (Is(normalized, "Cast", 1)) {
        ge::TensorDesc in;
        ge::TensorDesc out;
        if (!Describe(Input(normalized), in) || !Describe(normalized, out) || in.GetDataType() != ge::DT_FLOAT ||
            !Half(out.GetDataType()) || in.GetShape().GetDims() != out.GetShape().GetDims()) {
            return false;
        }
        match.downcast = true;
        normalizedType = out.GetDataType();
        match.Add(normalized);
        normalized = Input(normalized);
    }
    const bool divide = Is(normalized, "Div", 2) || Is(normalized, "RealDiv", 2);
    if ((!divide && !Is(normalized, "Mul", 2)) || (divide && scalePort != 1)) {
        return false;
    }
    ge::TensorDesc compute;
    // T1 rounds every intermediate to FP16/BF16; standard RmsNorm accumulates
    // in FP32. The legacy low-precision option cannot make these equivalent.
    // T1 的每一步低精度舍入无法由标准算子保留，故要求归一化计算为 FP32，不接受旧开关绕过。
    if (!Describe(normalized, compute) || compute.GetDataType() != ge::DT_FLOAT) {
        return false;
    }
    match.computeType = compute.GetDataType();
    match.scale = Input(normalized, scalePort);
    Edge x = Input(normalized, 1 - scalePort);
    match.computeX = x;
    Edge stable;
    Edge mean;
    Edge square;
    Edge squareX;
    if (!match.Add(normalized) || !Root(match.scale, !divide, stable, match) || !Epsilon(stable, mean, match) ||
        !Mean(mean, square, match) || !Square(square, squareX, match)) {
        return false;
    }
    ge::TensorDesc xDesc;
    ge::TensorDesc squareDesc;
    ge::TensorDesc squareXDesc;
    if (!Describe(x, xDesc) || !Describe(square, squareDesc) || !Describe(squareX, squareXDesc) ||
        !SameDesc(xDesc, squareXDesc) || !SameDesc(xDesc, squareDesc) || xDesc.GetDataType() != match.computeType ||
        !SameDesc(xDesc, compute) || !Lift(x, match) || !Lift(squareX, match) || !Same(x, squareX)) {
        return false;
    }
    match.x = x;
    ge::TensorDesc originalX;
    if (match.downcast && (!Describe(x, originalX) || originalX.GetDataType() != normalizedType)) {
        return false;
    }
    if (!Shapes(match)) {
        OPS_LOG_D(kPassName, "skip: axes, gamma or precision shape contract");
        return false;
    }
    if (!Closed(match) || !ExecutionCompatible(match)) {
        OPS_LOG_D(kPassName, "skip: control, shared statistics or descriptor contract");
        return false;
    }
    return true;
}

// 三个输入边界使用消费端口；位置固定为 computeX、scale、gamma。
// 仅替换尾部 Mul/Div 和可选 Cast；边界外的统计链由 GE 死代码清理。
bool Boundary(const Match& match, int32_t gammaPort, int32_t scalePort, ge::fusion::SubgraphBoundary& boundary)
{
    Edge normalized = Input(match.output, 1 - gammaPort);
    if (match.downcast) {
        normalized = Input(normalized);
    }
    const std::vector<NodeIo> ports{
        {*normalized.first, 1 - scalePort}, {*normalized.first, scalePort}, {*match.output.first, gammaPort}};
    const std::vector<Edge> sources{match.computeX, match.scale, match.gamma};
    for (size_t index = 0; index < ports.size(); ++index) {
        if (!Same(ports[index].node.GetInDataNodesAndPortIndexs(ports[index].index), sources[index]) ||
            boundary.AddInput(index, ge::fusion::SubgraphInput({ports[index]})) != ge::SUCCESS) {
            return false;
        }
    }
    return boundary.AddOutput(0, ge::fusion::SubgraphOutput({*match.output.first, 0})) == ge::SUCCESS;
}

// 根据已证明的候选构造替换图，并保持三个边界输入的位置与描述符。
// 新 RmsNorm 使用 x/gamma，统计量输入保持接口位置但不再使用，后续由 GE 清理失去用途的统计链。
std::unique_ptr<ge::Graph> MakeReplacement(const Match& match)
{
    ge::es::EsGraphBuilder builder(kPassName);
    std::vector<ge::es::EsTensorHolder> inputs;
    std::vector<ge::TensorDesc> descs(3);
    std::vector<ge::Shape> inputShapes;
    const std::vector<Edge> sources{match.computeX, match.scale, match.gamma};
    for (size_t index = 0; index < descs.size(); ++index) {
        if (!Describe(sources[index], descs[index])) {
            return nullptr;
        }
        inputShapes.push_back(descs[index].GetShape());
        const std::string inputName = "input" + std::to_string(index);
        inputs.push_back(builder.CreateInput(index, inputName.c_str(), descs[index].GetDataType(),
                                             descs[index].GetFormat(), descs[index].GetShape().GetDims()));
        auto* inputNode = inputs.back().GetProducer();
        if (inputNode == nullptr || inputNode->UpdateInputDesc(0, descs[index]) != ge::GRAPH_SUCCESS ||
            inputNode->UpdateOutputDesc(0, descs[index]) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
    }
    auto gamma = inputs[2];
    // 例如把已证明等价的 gamma=[1,H] 改成算子要求的尾维 [H]，不改动元素值。
    if (descs[2].GetShape().GetDims() != match.gammaShape) {
        gamma = ge::es::Reshape(gamma, builder.CreateVector(match.gammaShape));
    }
    // A proven low -> FP32 input conversion is exact. Recover the low input for
    // T2/T4 without including a shared Cast in the pattern's cyclic boundary.
    // GE's cast cleanup subsequently removes the redundant round trip.
    // 已证明输入来自精确的低精度提升，因此可以还原低精度 x；共享 Cast 留在 pattern 边界外。
    ge::TensorDesc originalX;
    if (!Describe(match.x, originalX)) {
        return nullptr;
    }
    const auto x = match.downcast ? ge::es::Cast(inputs[0], originalX.GetDataType()) : inputs[0];
    const auto norm = ge::es::RmsNorm(x, gamma, match.epsilon);
    if (norm.y.GetProducer() == nullptr) {
        return nullptr;
    }
    const auto normNode = *norm.y.GetProducer();
    std::vector<ge::es::EsTensorHolder> outputs{norm.y};
    auto replacement = builder.BuildAndReset(outputs);
    if (replacement == nullptr) {
        return nullptr;
    }
    // 8.5 基础推导仅接收 shape；上面已经把完整 dtype/format/origin 描述符复制到 Data。
    // gamma Reshape 的目标维度由本图内部 Const 提供，不依赖从原图边界复制常量值。
    const auto infer = ge::GeUtils::InferShape(*replacement, inputShapes);
    if (infer != ge::SUCCESS) {
        OPS_LOG_D(kPassName, "skip: replacement InferShape status=%u", infer);
        return nullptr;
    }
    ge::TensorDesc expected;
    ge::TensorDesc actual;
    if (!Describe(match.output, expected) || normNode.GetOutputDesc(0, actual) != ge::GRAPH_SUCCESS ||
        !SameDesc(expected, actual)) {
        OPS_LOG_D(kPassName, "skip: replacement output descriptor differs");
        return nullptr;
    }
    // 具体 SoC/dtype/shape 是否可执行由目标支持性检查器决定，不在 pass 中列芯片白名单。
    bool supported = false;
    ge::AscendString reason;
    const auto check = ge::GeUtils::CheckNodeSupportOnAicore(normNode, supported, reason);
    if (check != ge::SUCCESS || !supported) {
        OPS_LOG_D(kPassName, "skip: target checker status=%u, reason=%s", check,
                  reason.GetString() != nullptr ? reason.GetString() : "unavailable");
        return nullptr;
    }
    return replacement;
}
} // namespace

// 基类固定签名保留 CustomPassContext 类型，但不调用任何 context 方法。
// 扫描真实 Mul，候选证明成功后使用旧的两参数替换接口；每次改图后重新扫描。
ge::Status RmsNormFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext&) { return RunGraph(graph); }

ge::Status RmsNormFusionPass::RunGraph(ge::GraphPtr& graph)
{
    if (graph == nullptr) {
        return ge::FAILED;
    }
    bool changed = false;
    // 替换后原节点句柄可能失效，重新取节点列表；每次成功至少删除一个尾部候选。
    while (true) {
        bool replaced = false;
        for (const auto& node : graph->GetDirectNode()) {
            const Edge output{std::make_shared<ge::GNode>(node), 0};
            if (!Is(output, "Mul", 2)) {
                continue;
            }
            for (int32_t gammaPort = 0; gammaPort < 2 && !replaced; ++gammaPort) {
                for (int32_t scalePort = 0; scalePort < 2 && !replaced; ++scalePort) {
                    Match match;
                    ge::fusion::SubgraphBoundary boundary;
                    if (!Candidate(output, gammaPort, scalePort, match) ||
                        !Boundary(match, gammaPort, scalePort, boundary)) {
                        continue;
                    }
                    auto replacement = MakeReplacement(match);
                    if (replacement == nullptr) {
                        continue;
                    }
                    const auto status = ge::fusion::SubgraphRewriter::Replace(boundary, *replacement);
                    if (status != ge::SUCCESS) {
                        return status;
                    }
                    replaced = true;
                    changed = true;
                }
            }
            if (replaced) {
                break;
            }
        }
        if (!replaced) {
            return changed ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED;
        }
    }
}
// 直接向基础注册器提供工厂，避免 REG_FUSION_PASS 的 Pattern 模板依赖。
namespace {
ge::fusion::FusionBasePass* CreateRmsNormFusionPass() { return new (std::nothrow) RmsNormFusionPass; }
ge::fusion::FusionPassRegistrationData rmsNormRegistration(kPassName);
ge::fusion::PassRegistrar rmsNormRegistrar(
    rmsNormRegistration.CreatePassFn(CreateRmsNormFusionPass).Stage(ge::CustomPassStage::kAfterInferShape));
} // namespace
} // namespace ops
