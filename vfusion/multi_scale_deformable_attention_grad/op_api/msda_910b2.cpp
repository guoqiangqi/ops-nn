/**
 * Copyright (c) 2026 ops-nn contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifdef CANN_MSDA_910B2
#include "msda_910b2.h"
#include "../op_kernel/msda_launch.h"
#include "acl/acl_rt.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transpose.h"
#include "level0/zero_op.h"
#include "opdev/direct_invoke_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include <cstring>
#include <new>

namespace msda {
using namespace op;
OP_TYPE_REGISTER(MsdaBilinear);
bool On910B2()
{
    const char* soc = aclrtGetSocName();
    return soc && std::strcmp(soc, "Ascend910B2") == 0;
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
bool UseSparseForward(const aclTensor* value, const aclTensor* locations, aclOpExecutor* executor)
{
    const auto& v = value->GetViewShape();
    const auto& l = locations->GetViewShape();
    const auto type = value->GetDataType();
    return !executor->GetOpConfigInfo().isDeterministicOn_ && !GeneralShape(value, locations) &&
           (type == DataType::DT_FLOAT16 || type == DataType::DT_BF16) && v[2] == 8 && v[3] == 32 && l[3] == 3 &&
           l[4] == 4 && l[1] >= 32 && l[1] < v[1] && l[0] * l[1] >= 2000 && value->Numel() < INT32_MAX &&
           locations->Numel() / 2 < INT32_MAX / 3;
}
bool UseFastGradient(const aclTensor* value, const aclTensor* locations, const aclTensor* gradient,
                     aclOpExecutor* executor)
{
    const auto& v = value->GetViewShape();
    const auto& l = locations->GetViewShape();
    auto type = value->GetDataType();
    return On910B2() && (type == DataType::DT_FLOAT16 || type == DataType::DT_BF16) &&
           gradient->GetDataType() == type && !executor->GetOpConfigInfo().isDeterministicOn_ && v[2] == 8 &&
           v[3] == 32 && (l[3] == 1 || l[3] == 3) && l[4] == 4 && l[0] * l[1] >= 2000 && value->Numel() < INT32_MAX &&
           locations->Numel() / 2 < INT32_MAX / 3;
}
namespace {
const aclTensor* Arg(const OpArgContext* args, OpArgDef group, uint32_t i)
{
    return static_cast<const aclTensor*>(args->GetOpArg(group)->args[i].value.data.pointer);
}
struct LaunchState {
    MsdaDimensions dims;
    bool fast, packed, backward, bf16;
};
aclnnStatus Prepare(const OpArgContext* args, DirectInvokeWorkspaceRequest* ws, void** opaque) noexcept
{
    const auto& l = Arg(args, OP_INPUT_ARG, 3)->GetViewShape();
    const auto& v = Arg(args, OP_INPUT_ARG, 0)->GetViewShape();
    const auto& attrs = args->GetOpArg(OP_ATTR_ARG)->args;
    bool fast = attrs[0].value.data.value, packed = attrs[1].value.data.value;
    auto state = new (std::nothrow) LaunchState{{l[0], v[packed ? 2 : 1], l[2], v[3], l[1], l[3], l[4]},
                                                fast,
                                                packed,
                                                args->GetOpArg(OP_INPUT_ARG)->count == 6,
                                                Arg(args, OP_INPUT_ARG, 0)->GetDataType() == DataType::DT_BF16};
    if (!state)
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    *opaque = state;

    return ACLNN_SUCCESS;
}
aclnnStatus Launch(void* opaque, const OpArgContext* args, aclrtStream stream) noexcept
{
    const auto& s = *static_cast<LaunchState*>(opaque);
    auto input = [&](int i) { return Arg(args, OP_INPUT_ARG, i)->GetData(); };
    auto output = [&](int i) { return Arg(args, OP_OUTPUT_ARG, i)->GetData(); };
    if (s.fast && !s.backward)
        return LaunchMsdaSparseForward(stream, s.dims, s.bf16, input(0), input(1), input(2), input(3), input(4),
                                       output(0), output(1));
    if (s.fast)
        return LaunchMsdaGrad(stream, s.dims, s.packed, s.bf16, input(0), input(1), input(2), input(3), input(4),
                              input(5), output(0), output(1), output(2), output(3));
    return LaunchMsdaGeneral(stream, s.dims, s.backward, input(0), input(1), input(2), input(3), input(4),
                             s.backward ? input(5) : nullptr, output(0), s.backward ? output(1) : nullptr,
                             s.backward ? output(2) : nullptr);
}
void Destroy(void* s) noexcept { delete static_cast<LaunchState*>(s); }

const aclTensor* Convert(const aclTensor* tensor, DataType dt, aclOpExecutor* executor)
{
    auto dense = l0op::Contiguous(tensor, executor);
    return dense ? l0op::Cast(dense, dt, executor) : nullptr;
}
const aclTensor* SwapHeads(const aclTensor* input, aclOpExecutor* executor)
{
    const int64_t order[] = {0, 2, 1, 3};
    return l0op::Transpose(input, executor->AllocIntArray(order, 4), executor);
}
bool Write(const aclTensor* source, aclTensor* target, aclOpExecutor* executor)
{
    auto cast = l0op::Cast(source, target->GetDataType(), executor);
    return cast && l0op::ViewCopy(cast, target, executor);
}
} // namespace
aclnnStatus Compute(const aclTensor* value, const aclTensor* spatial, const aclTensor* starts,
                    const aclTensor* locations, const aclTensor* weights, const aclTensor* grad, aclTensor* result,
                    aclTensor* gradLoc, aclTensor* gradWeight, aclOpExecutor* executor)
{
    const auto& l = locations->GetViewShape();
    int64_t keys = value->GetViewShape()[1];
    bool fast = grad ? !GeneralShape(value, locations) && UseFastGradient(value, locations, grad, executor) :
                       UseSparseForward(value, locations, executor);
    bool packed = grad && fast && l[0] * l[1] >= 4000 && (l[1] >= keys || (l[1] >= 4000 && 2 * l[1] >= keys));
    auto ft = fast ? value->GetDataType() : DataType::DT_FLOAT;
    auto v = Convert(value, ft, executor);
    if (packed && v)
        v = SwapHeads(v, executor);
    auto s = Convert(spatial, DataType::DT_INT32, executor), st = Convert(starts, DataType::DT_INT32, executor);
    auto x = Convert(locations, DataType::DT_FLOAT, executor), a = Convert(weights, DataType::DT_FLOAT, executor);
    if (!v || !s || !st || !x || !a)
        return ACLNN_ERR_INNER_NULLPTR;
    auto out = executor->AllocTensor(grad ? v->GetViewShape() : result->GetViewShape(),
                                     fast && !grad ? ft : DataType::DT_FLOAT);
    if (!out)
        return ACLNN_ERR_INNER_NULLPTR;
    aclTensor *gl = nullptr, *gw = nullptr;
    OpArgContext* args;
    if (grad) {
        auto dy = Convert(grad, ft, executor);
        gl = executor->AllocTensor(locations->GetViewShape(), DataType::DT_FLOAT);
        gw = executor->AllocTensor(weights->GetViewShape(), DataType::DT_FLOAT);
        if (!dy || !gl || !gw)
            return ACLNN_ERR_INNER_NULLPTR;
        if (fast) {
            auto geometry = executor->AllocTensor(Shape({3 * weights->Numel()}), DataType::DT_FLOAT);
            if (!geometry)
                return ACLNN_ERR_INNER_NULLPTR;
            args = GetOpArgContext(OP_INPUT(v, s, st, x, a, dy), OP_OUTPUT(out, gl, gw, geometry),
                                   OP_ATTR(fast, packed));
        } else
            args = GetOpArgContext(OP_INPUT(v, s, st, x, a, dy), OP_OUTPUT(out, gl, gw), OP_ATTR(fast, packed));
    } else if (fast) {
        auto geometry = executor->AllocTensor(Shape({3 * weights->Numel()}), DataType::DT_FLOAT);
        if (!geometry)
            return ACLNN_ERR_INNER_NULLPTR;
        args = GetOpArgContext(OP_INPUT(v, s, st, x, a), OP_OUTPUT(out, geometry), OP_ATTR(fast, packed));
    } else
        args = GetOpArgContext(OP_INPUT(v, s, st, x, a), OP_OUTPUT(out), OP_ATTR(fast, packed));
    auto rc = AddDirectInvokeTask("MsdaBilinear", MsdaBilinearOpTypeId(), Prepare, Launch, Destroy, executor, args);
    if (rc != ACLNN_SUCCESS)
        return rc;
    auto restored = packed ? SwapHeads(out, executor) : out;
    if (!restored || !Write(restored, result, executor) ||
        (grad && (!Write(gl, gradLoc, executor) || !Write(gw, gradWeight, executor))))
        return ACLNN_ERR_INNER_NULLPTR;
    return ACLNN_SUCCESS;
}
} // namespace msda
#endif
