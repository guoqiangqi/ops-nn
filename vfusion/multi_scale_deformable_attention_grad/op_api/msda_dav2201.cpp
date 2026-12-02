/**
 * Copyright (c) 2026 ops-nn contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifdef CANN_MSDA_DAV2201
#include "msda_dav2201.h"
#include "../op_kernel/msda_launch.h"
#include "opdev/platform.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transpose.h"
#include "level0/zero_op.h"
#include "opdev/direct_invoke_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include <new>
#include <algorithm>

namespace msda {
using namespace op;
OP_TYPE_REGISTER(MsdaBilinear);
bool SupportsTrainingKernels()
{
    // 仅 910B2 已完成真机 QA，其他 910B 及 910_93 型号待测；按 CANN 系列判断以排除旧 910。
    const auto& platform = GetCurrentPlatformInfo();
    const auto soc = platform.GetSocVersion();
    return (soc == SocVersion::ASCEND910B || soc == SocVersion::ASCEND910_93) && platform.GetVectorCoreNum() > 0;
}
aclnnStatus Zero(aclTensor* output, aclOpExecutor* executor)
{
    if (output->IsEmpty())
        return ACLNN_SUCCESS;
    // 输出可以是带偏移的视图；清零只使用逻辑形状，避免把相邻数据当作填充区。
    auto dense = executor->AllocTensor(output->GetViewShape(), output->GetDataType());
    auto zero = dense ? l0op::ZerosLike(dense, executor) : nullptr;
    auto shaped = zero ? executor->CreateView(zero, output->GetViewShape(), 0) : nullptr;
    return shaped && l0op::ViewCopy(shaped, output, executor) ? ACLNN_SUCCESS : ACLNN_ERR_INNER_NULLPTR;
}
bool GeneralShape(const aclTensor* value, const aclTensor* locations)
{
    const auto& v = value->GetViewShape();
    const auto& l = locations->GetViewShape();
    return l[1] < 32 || l[1] >= 500000 || v[3] % 8 || v[3] > 256 || v[2] > 16 || l[3] > 16 || l[4] > 16;
}
// 旧布局按整组八头处理。其他对齐通道按单个查询头分块。
static bool LegacyHeads(const aclTensor* value, const aclTensor* locations)
{
    const auto& v = value->GetViewShape();
    const auto& l = locations->GetViewShape();
    return v[2] == 8 && v[3] == 32 && l[3] <= 4 && l[4] == 4 && l[0] * l[1] >= 2000;
}

static bool CompactHeads(const aclTensor* value, const aclTensor* locations)
{
    const auto& v = value->GetViewShape();
    const auto& l = locations->GetViewShape();
    const auto type = value->GetDataType();
    return (type == DataType::DT_FLOAT16 || type == DataType::DT_BF16 || type == DataType::DT_FLOAT) &&
           (v[3] == 16 || v[3] == 32 || v[3] == 48 || v[3] == 64) && v[2] <= 16 && l[3] * l[4] <= 64 &&
           l[0] * l[1] <= UINT32_MAX / v[2] / v[3] && value->Numel() <= INT32_MAX - v[2] * v[3] &&
           locations->Numel() / 2 < INT32_MAX / 3;
}

static bool CachedHead(const aclTensor* value, const aclTensor* locations)
{
    const auto& v = value->GetViewShape();
    const auto& l = locations->GetViewShape();
    const auto type = value->GetDataType();
    return (type == DataType::DT_FLOAT16 || type == DataType::DT_BF16) && value->Numel() < INT32_MAX &&
           locations->Numel() <= UINT32_MAX && l[0] * l[1] <= UINT32_MAX / v[2] / v[3] &&
           CanCacheMsda(v[2], v[3], l[3], l[4], v[1], l[1]);
}
bool UseSparseForward(const aclTensor* value, const aclTensor* locations, aclOpExecutor*)
{
    return CachedHead(value, locations) || CompactHeads(value, locations);
}

bool UseFastGradient(const aclTensor* value, const aclTensor* locations, const aclTensor* gradient,
                     aclOpExecutor* executor)
{
    return CompactHeads(value, locations) ||
           (value->GetViewShape()[3] == 8 && CachedHead(value, locations) &&
            !executor->GetOpConfigInfo().isDeterministicOn_ && gradient->GetDataType() == value->GetDataType());
}
// 原有向量核对规则的小点数前向及宽通道反向已有高效实现。
// 其形状范围之外使用运行时分块，片上存储不随输入维度增长。
bool UseTiledGradient(const aclTensor* v, const aclTensor* loc, aclOpExecutor* executor)
{
    const auto& l = loc->GetViewShape();
    const auto c = v->GetViewShape()[3];
    return GeneralShape(v, loc) ||
           (!executor->GetOpConfigInfo().isDeterministicOn_ && v->GetDataType() != DataType::DT_FLOAT && c <= 64 &&
            l[1] >= 384 && l[3] * l[4] >= 32);
}
namespace {
const aclTensor* Arg(const OpArgContext* args, OpArgDef group, uint32_t i)
{
    return static_cast<const aclTensor*>(args->GetOpArg(group)->args[i].value.data.pointer);
}
uint32_t GradientStorage(DataType type)
{
    if (type == DataType::DT_FLOAT16)
        return 1;
    if (type == DataType::DT_BF16)
        return 2;
    return 0;
}
struct LaunchState {
    MsdaDimensions dims;
    uint32_t vectorCores, partitions, outputTypes;
    bool fast, packed, backward, bf16, deterministic, wideIndex, lowGeometry, fp32Feature, fp32Grad;
};
aclnnStatus Prepare(const OpArgContext* args, DirectInvokeWorkspaceRequest*, void** opaque) noexcept
{
    const auto& l = Arg(args, OP_INPUT_ARG, 3)->GetViewShape();
    const auto& v = Arg(args, OP_INPUT_ARG, 0)->GetViewShape();
    const auto& attrs = args->GetOpArg(OP_ATTR_ARG)->args;
    bool fast = attrs[0].value.data.value, packed = attrs[1].value.data.value;
    auto state = new (std::nothrow) LaunchState{
        {l[0], v[packed ? 2 : 1], l[2], v[3], l[1], l[3], l[4]},
        GetCurrentPlatformInfo().GetVectorCoreNum(),
        uint32_t(attrs[3].value.data.value),
        fast && args->GetOpArg(OP_INPUT_ARG)->count == 6 ?
            GradientStorage(Arg(args, OP_OUTPUT_ARG, 1)->GetDataType()) |
                (GradientStorage(Arg(args, OP_OUTPUT_ARG, 2)->GetDataType()) << 2) :
            0,
        fast,
        packed,
        args->GetOpArg(OP_INPUT_ARG)->count == 6,
        Arg(args, OP_INPUT_ARG, 0)->GetDataType() == DataType::DT_BF16,
        bool(attrs[2].value.data.value),
        Arg(args, OP_INPUT_ARG, 1)->GetDataType() == DataType::DT_INT64,
        Arg(args, OP_INPUT_ARG, 3)->GetDataType() != DataType::DT_FLOAT,
        Arg(args, OP_INPUT_ARG, 0)->GetDataType() == DataType::DT_FLOAT,
        args->GetOpArg(OP_INPUT_ARG)->count == 6 && Arg(args, OP_INPUT_ARG, 5)->GetDataType() == DataType::DT_FLOAT};
    if (!state) {
        OP_LOGE(ACLNN_ERR_INNER_CREATE_EXECUTOR, "Failed to allocate the launch state for MsdaBilinear.");
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    *opaque = state;

    return ACLNN_SUCCESS;
}
aclnnStatus Launch(void* opaque, const OpArgContext* args, aclrtStream stream) noexcept
{
    const auto& s = *static_cast<LaunchState*>(opaque);
    const auto& d = s.dims;
    auto input = [&](int i) { return Arg(args, OP_INPUT_ARG, i)->GetData(); };
    auto output = [&](int i) { return Arg(args, OP_OUTPUT_ARG, i)->GetData(); };
    const char* launcher;
    int rc;
    if (s.fast && !s.backward) {
        launcher = "LaunchMsdaSparseForward";
        rc = LaunchMsdaSparseForward(stream, d, s.vectorCores, s.bf16, input(0), input(1), input(2), input(3), input(4),
                                     output(0), args->GetOpArg(OP_OUTPUT_ARG)->count == 2 ? output(1) : nullptr,
                                     s.wideIndex, s.lowGeometry, s.fp32Feature);
    } else if (s.fast) {
        launcher = "LaunchMsdaGrad";
        rc = LaunchMsdaGrad(stream, d, s.vectorCores, s.packed, s.bf16, input(0), input(1), input(2), input(3),
                            input(4), input(5), output(0), output(1), output(2),
                            args->GetOpArg(OP_OUTPUT_ARG)->count > 3 ? output(3) : nullptr, s.wideIndex, s.lowGeometry,
                            s.fp32Feature, s.fp32Grad, s.deterministic ? s.partitions : 0,
                            s.deterministic && s.partitions > 1 ? output(4) : nullptr, s.outputTypes);
    } else {
        launcher = "LaunchMsdaGeneral";
        rc = LaunchMsdaGeneral(stream, d, s.vectorCores, s.backward, input(0), input(1), input(2), input(3), input(4),
                               s.backward ? input(5) : nullptr, output(0), s.backward ? output(1) : nullptr,
                               s.backward ? output(2) : nullptr, s.deterministic, s.wideIndex, s.partitions,
                               !s.backward && s.partitions > 1 ? output(1) : nullptr);
    }
    if (rc == ACL_SUCCESS)
        return ACLNN_SUCCESS;

    // Runtime 负责首报，算子层仅补充启动上下文并映射到公开错误码。
    OP_LOGE_WITHOUT_REPORT(
        ACLNN_ERR_INNER,
        "MsdaBilinear %s 启动失败，Runtime rc=%d，fast=%d，packed=%d，backward=%d，partitions=%u，cores=%u，"
        "B=%ld，K=%ld，H=%ld，C=%ld，Q=%ld，L=%ld，P=%ld。",
        launcher, rc, s.fast, s.packed, s.backward, s.partitions, s.vectorCores, d.batch, d.keys, d.heads, d.channels,
        d.queries, d.levels, d.points);
    return ACLNN_ERR_INNER;
}
void Destroy(void* s) noexcept { delete static_cast<LaunchState*>(s); }

const aclTensor* Convert(const aclTensor* tensor, DataType dt, aclOpExecutor* executor, const char* name)
{
    const auto* dense = l0op::Contiguous(tensor, executor);
    const auto* converted = !dense || dense->GetDataType() == dt ? dense : l0op::Cast(dense, dt, executor);
    if (!converted) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "MsdaBilinear failed to prepare %s with shape %s.", name,
                               op::ToString(tensor->GetViewShape()).GetString());
    }
    return converted;
}

aclTensor* Allocate(const Shape& shape, DataType type, aclOpExecutor* executor, const char* name)
{
    auto* tensor = executor->AllocTensor(shape, type);
    if (!tensor) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "MsdaBilinear failed to allocate %s with shape %s.", name,
                               op::ToString(shape).GetString());
    }
    return tensor;
}
const aclTensor* SwapHeads(const aclTensor* input, aclOpExecutor* executor)
{
    const int64_t order[] = {0, 2, 1, 3};
    return l0op::Transpose(input, executor->AllocIntArray(order, 4), executor);
}
bool Write(const aclTensor* source, aclTensor* target, aclOpExecutor* executor)
{
    auto cast = source->GetDataType() == target->GetDataType() ? source :
                                                                 l0op::Cast(source, target->GetDataType(), executor);
    return cast && l0op::ViewCopy(cast, target, executor);
}
} // namespace
aclnnStatus Compute(const aclTensor* value, const aclTensor* spatial, const aclTensor* starts,
                    const aclTensor* locations, const aclTensor* weights, const aclTensor* grad, aclTensor* result,
                    aclTensor* gradLoc, aclTensor* gradWeight, aclOpExecutor* executor)
{
    const auto& l = locations->GetViewShape();
    int64_t keys = value->GetViewShape()[1];
    bool fast = grad ? UseFastGradient(value, locations, grad, executor) : UseSparseForward(value, locations, executor);
    const bool wideIndex = spatial->GetDataType() == DataType::DT_INT64 || starts->GetDataType() == DataType::DT_INT64;
    const bool deterministic = executor->GetOpConfigInfo().isDeterministicOn_;
    bool packed = grad && fast && !deterministic && value->GetDataType() != DataType::DT_FLOAT &&
                  grad->GetDataType() == value->GetDataType() && LegacyHeads(value, locations) && l[0] * l[1] >= 4000 &&
                  (l[1] >= keys || (l[1] >= 4000 && 2 * l[1] >= keys));
    int64_t partitions = 1;
    if (fast && grad && deterministic) {
        // 每个分区拥有独立的特征梯度。额外缓冲区限制在 64 MiB 以内。
        const int64_t capacity = (64 * 1024 * 1024) / sizeof(float) / value->Numel();
        partitions = std::max<int64_t>(1, std::min({int64_t(16), capacity, (l[1] + 31) / 32}));
    } else if (!fast && !(grad && deterministic)) {
        const int64_t rows = l[0] * l[1] * l[2];
        const int64_t lanes = grad ? 1 : 1 + (value->GetViewShape()[3] - 1) / 64;
        const int64_t cores = GetCurrentPlatformInfo().GetVectorCoreNum();
        if (rows * lanes < cores) {
            const int64_t tiles = 1 + (l[3] * l[4] - 1) / 64;
            partitions = std::min(tiles, cores / (rows * lanes));
        }
    }
    auto ft = fast ? value->GetDataType() : DataType::DT_FLOAT;
    auto v = Convert(value, ft, executor, "value");
    if (packed && v)
        v = SwapHeads(v, executor);
    auto indexType = wideIndex ? DataType::DT_INT64 : DataType::DT_INT32;
    auto s = Convert(spatial, indexType, executor, "spatialShape");
    auto st = Convert(starts, indexType, executor, "levelStartIndex");
    // 对齐通道块在搬入坐标和权重时升为 FP32，避免两次整张量转换。
    auto geometryType = fast && !LegacyHeads(value, locations) && locations->GetDataType() == ft &&
                                weights->GetDataType() == ft ?
                            ft :
                            DataType::DT_FLOAT;
    auto x = Convert(locations, geometryType, executor, "location");
    auto a = Convert(weights, geometryType, executor, "attnWeight");
    if (!v || !s || !st || !x || !a)
        return ACLNN_ERR_INNER_NULLPTR;
    auto out = Allocate(grad ? v->GetViewShape() : result->GetViewShape(), fast && !grad ? ft : DataType::DT_FLOAT,
                        executor, grad ? "gradValue" : "output");
    if (!out)
        return ACLNN_ERR_INNER_NULLPTR;
    aclTensor *gl = nullptr, *gw = nullptr;
    OpArgContext* args;
    if (grad) {
        auto dy = Convert(grad, grad->GetDataType() == ft ? ft : DataType::DT_FLOAT, executor, "gradOutput");
        const bool aligned = fast && value->GetViewShape()[3] != 8 &&
                             (deterministic || ft == DataType::DT_FLOAT || grad->GetDataType() != ft ||
                              !LegacyHeads(value, locations));
        gl = Allocate(locations->GetViewShape(), aligned ? gradLoc->GetDataType() : DataType::DT_FLOAT, executor,
                      "gradLocation");
        gw = Allocate(weights->GetViewShape(), aligned ? gradWeight->GetDataType() : DataType::DT_FLOAT, executor,
                      "gradAttnWeight");
        if (!dy || !gl || !gw)
            return ACLNN_ERR_INNER_NULLPTR;
        if (fast && value->GetViewShape()[3] != 8) {
            auto geometry = Allocate(Shape({3 * weights->Numel()}), DataType::DT_FLOAT, executor, "sampling geometry");
            if (!geometry)
                return ACLNN_ERR_INNER_NULLPTR;
            if (deterministic && partitions > 1) {
                auto partial = Allocate(Shape({partitions, value->Numel()}), DataType::DT_FLOAT, executor,
                                        "gradValue partitions");
                if (!partial)
                    return ACLNN_ERR_INNER_NULLPTR;
                args = GetOpArgContext(OP_INPUT(v, s, st, x, a, dy), OP_OUTPUT(out, gl, gw, geometry, partial),
                                       OP_ATTR(fast, packed, deterministic, partitions));
            } else {
                args = GetOpArgContext(OP_INPUT(v, s, st, x, a, dy), OP_OUTPUT(out, gl, gw, geometry),
                                       OP_ATTR(fast, packed, deterministic, partitions));
            }
        } else
            args = GetOpArgContext(OP_INPUT(v, s, st, x, a, dy), OP_OUTPUT(out, gl, gw),
                                   OP_ATTR(fast, packed, deterministic, partitions));
    } else if (fast && !CachedHead(value, locations)) {
        auto geometry = Allocate(Shape({3 * weights->Numel()}), DataType::DT_FLOAT, executor, "sampling geometry");
        if (!geometry)
            return ACLNN_ERR_INNER_NULLPTR;
        args = GetOpArgContext(OP_INPUT(v, s, st, x, a), OP_OUTPUT(out, geometry),
                               OP_ATTR(fast, packed, deterministic, partitions));
    } else if (partitions > 1) {
        // 并行计算同一查询头的长采样序列，第二个核按分块序号合并。
        auto partial = Allocate(Shape({partitions, result->Numel()}), DataType::DT_FLOAT, executor,
                                "output partitions");
        if (!partial)
            return ACLNN_ERR_INNER_NULLPTR;
        args = GetOpArgContext(OP_INPUT(v, s, st, x, a), OP_OUTPUT(out, partial),
                               OP_ATTR(fast, packed, deterministic, partitions));
    } else
        args = GetOpArgContext(OP_INPUT(v, s, st, x, a), OP_OUTPUT(out),
                               OP_ATTR(fast, packed, deterministic, partitions));
    auto rc = AddDirectInvokeTask("MsdaBilinear", MsdaBilinearOpTypeId(), Prepare, Launch, Destroy, executor, args);
    if (rc != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(rc, "MsdaBilinear 注册 AddDirectInvokeTask 失败，ACLNN rc=%d。", rc);
        return rc;
    }
    auto restored = packed ? SwapHeads(out, executor) : out;
    if (!restored || !Write(restored, result, executor) ||
        (grad && (!Write(gl, gradLoc, executor) || !Write(gw, gradWeight, executor))))
        return ACLNN_ERR_INNER_NULLPTR;
    return ACLNN_SUCCESS;
}
} // namespace msda
#endif
