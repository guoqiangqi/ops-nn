/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file cla_gate_backward_tiling_arch35.cpp
 * \brief Tiling implementation for ClaGateBackward (arch35 / Ascend950)
 *
 * 所有 tiling 相关函数与变量封装在 ClaGateBackwardTiling 类中（不继承 TilingBase）。
 *
 * 完全对齐《详设》：
 *
 * 第一节 切分：
 *   核间：切 TN 数。先算 headsForMinCopy = ceil(4KB / (D*2B))，使单次 TND 搬入 >= 4KB；
 *         actualCoreNum = min(coreNum, max(1, TN / min(TN, headsForMinCopy)))；
 *         即小 shape 收缩核数放大单次搬运，大 shape 用满核。
 *         每核基础 TN = TN / coreNum，余数分给前 extraCoreCount 个核（负载差 <= 1）。
 *   核内：切 TN 数。取消搬运比 x，batch 同时是搬运粒度和计算粒度（每次搬多少就处理多少）。
 *         UB 预算模型（见第二节 buffer 设计）：
 *           space = 28*batch*D + 24*batch + GetReduceSumMaxMinTmpSize(batch)
 *         先按该系数求 batch 初值，再用含 A(·) 对齐与 ReduceTmp 的精确公式复核并递减，
 *         batch<=0 拦截。
 *         每核循环次数 = ceil(coreTN / batch)，每轮 TN = ceil(coreTN / 循环次数)，
 *         头核（多 1 个 TN）与尾核各算一套，下发 kernel。
 *
 * 第二节 buffer：由 kernel Init 一一对应实现（队列表 / 计算表）。
 */

#include "cla_gate_backward_tiling_arch35.h"
#include <cstring>
#include "log/log.h"
#include "graph/utils/type_utils.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"
#include "../../op_kernel/arch35/cla_gate_backward_tiling_data.h"
#include "../../op_kernel/arch35/cla_gate_backward_tiling_key.h"

using namespace std;
using namespace ge;
using namespace AscendC;

namespace optiling {

const std::set<ge::DataType> ClaGateBackwardTiling::INPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16};

// ---- UB 预算模型静态辅助（与 kernel Init 一一对应，详设第二节）----
// batch 同时为搬运与计算粒度，无搬运比 x。逐项系数：
//   inQueGradMerge(1 array, db2) = 2 * A(batch*D*2B)
//   inQueO(2 array, db2)         = 4 * A(batch*D*2B)
//   outQueGradO(2 array, db2)    = 4 * A(batch*D*2B)  → TND 共 10 * A(batch*D*2B)
//   gradMergeFp32                = A(batch*D*4B)
//   OutFp32(g/l 串行复用一份)     = A(batch*D*4B)       → FP32 共 2 * A(batch*D*4B)
//   inQueZ(2 half, no db)        = 2 * ZHalfBytes(batch)
//   outQueGradZ(2 half, no db)   = 2 * ZHalfBytes(batch)
//   sigmoidBuf0/1                = 2 * Fp32BatchBytes(batch)
//   global/localReduceResBuf     = 2 * Fp32BatchBytes(batch) → 标量共 4*ZH + 4*FP32
//   reduceTmpBuf(g/l 串行复用)    = A(max(reduceTmpSize, 32))
// 略去对齐时退化为 28*batch*D + 24*batch + reduceTmp。

int64_t ClaGateBackwardTiling::AlignUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

int64_t ClaGateBackwardTiling::MaxI(int64_t a, int64_t b)
{
    return a > b ? a : b;
}

int64_t ClaGateBackwardTiling::CeilDiv(int64_t a, int64_t b)
{
    return b <= 0 ? 0 : (a + b - 1) / b;
}

// A(bytes)：256 字节对齐（详设 UB 公式中的 A 项，单位字节）。
int64_t ClaGateBackwardTiling::AlignBytesA(int64_t bytes)
{
    return AlignUp(bytes, ALIGN_BYTES);
}

// 沿 D 做 ReduceSum(AR) 所需 tmp 字节数（详设 UB 公式末项）。
int64_t ClaGateBackwardTiling::ReduceTmpBytes(int64_t rows, int64_t headDim)
{
    if (rows <= 0) {
        return 0;
    }
    uint32_t maxTmpBytes = 0;
    uint32_t minTmpBytes = 0;
    const ge::Shape shape({rows, headDim});
    AscendC::GetReduceSumMaxMinTmpSize(shape, ge::DataType::DT_FLOAT, AscendC::ReducePattern::AR, true, false,
                                       maxTmpBytes, minTmpBytes);
    return static_cast<int64_t>(maxTmpBytes);
}

// ReduceSum(AR) tmp 空间的实际分配字节数：与 kernel Init 保持一致，至少 32B 且按 32B 对齐。
// 详设新方案 g/l 两路归约串行复用同一份 tmp，故 UB 预算中按 1 份计。
int64_t ClaGateBackwardTiling::ReduceTmpAllocBytes(int64_t rows, int64_t headDim)
{
    return AlignUp(MaxI(ReduceTmpBytes(rows, headDim), MIN_REDUCE_TMP_BYTES), MIN_REDUCE_TMP_BYTES);
}

// logits 每半段：与 kernel 一致，VL 对齐 + 尾部预留一个 VL（256B），防整向量读越界。
int64_t ClaGateBackwardTiling::ZHalfBytes(int64_t batch)
{
    return AlignUp(AlignUp(batch, VEC_LANES_FP32) * 2, 32) + ALIGN_BYTES;
}

int64_t ClaGateBackwardTiling::Fp32BatchBytes(int64_t batch)
{
    return MaxI(AlignUp(batch, VEC_LANES_FP32) * static_cast<int64_t>(sizeof(float)), ALIGN_BYTES);
}

int64_t ClaGateBackwardTiling::TndUbBytes(int64_t batch, int64_t headDim)
{
    const int64_t tndElems = batch * headDim;
    return 10 * AlignBytesA(tndElems * 2) + 2 * AlignBytesA(tndElems * static_cast<int64_t>(sizeof(float)));
}

int64_t ClaGateBackwardTiling::LogitsUbBytes(int64_t batch)
{
    return 4 * ZHalfBytes(batch) + 4 * Fp32BatchBytes(batch);
}

int64_t ClaGateBackwardTiling::UbBytes(int64_t batch, int64_t headDim)
{
    return TndUbBytes(batch, headDim) + LogitsUbBytes(batch) + ReduceTmpAllocBytes(batch, headDim);
}

ge::graphStatus ClaGateBackwardTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    params_.totalCoreNum = platform.GetCoreNumAiv();
    OP_CHECK_IF(params_.totalCoreNum <= 0, OP_LOGE(context_->GetNodeName(), "Failed to get core num."),
                return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    params_.ubSize = static_cast<int64_t>(ubSize);
    return ge::GRAPH_SUCCESS;
}

// dtype 校验：5 路输入同 dtype（BF16 / FP16）。
ge::graphStatus ClaGateBackwardTiling::CheckDtype()
{
    auto gradDesc = context_->GetInputDesc(INPUT_GRAD_MERGED);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradDesc);
    auto dtype = gradDesc->GetDataType();
    OP_CHECK_IF(INPUT_SUPPORT_DTYPE_SET.count(dtype) == 0,
                OP_LOGE(context_->GetNodeName(), "grad_merged dtype %s not supported.",
                        ge::TypeUtils::DataTypeToSerialString(dtype).c_str()),
                return ge::GRAPH_FAILED);
    for (int64_t idx = 1; idx <= 4; ++idx) {
        auto desc = context_->GetInputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, desc);
        OP_CHECK_IF(desc->GetDataType() != dtype,
                    OP_LOGE(context_->GetNodeName(), "all inputs must have the same dtype as grad_merged."),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// input_attn_layout 属性校验：当前仅支持 "TND"。attr 可选，缺省视为 "TND"。
ge::graphStatus ClaGateBackwardTiling::CheckLayout()
{
    const char* inputAttnLayout = LAYOUT_TND;
    auto attrs = context_->GetAttrs();
    if (attrs != nullptr) {
        auto layoutPtr = attrs->GetAttrPointer<char>(ATTR_INPUT_ATTN_LAYOUT);
        if (layoutPtr != nullptr) {
            inputAttnLayout = layoutPtr;
        }
    }
    OP_CHECK_IF(std::strcmp(inputAttnLayout, LAYOUT_TND) != 0,
                OP_LOGE(context_->GetNodeName(), "input_attn_layout only supports \"TND\", but got %s.",
                        inputAttnLayout),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClaGateBackwardTiling::ValidateShapeAndGetHeads()
{
    auto gradShapePtr = context_->GetInputShape(INPUT_GRAD_MERGED);
    auto globalAttnShapePtr = context_->GetInputShape(INPUT_GLOBAL_ATTN);
    auto localAttnShapePtr = context_->GetInputShape(INPUT_LOCAL_ATTN);
    auto globalLogitsShapePtr = context_->GetInputShape(INPUT_GLOBAL_GATE_LOGITS);
    auto localLogitsShapePtr = context_->GetInputShape(INPUT_LOCAL_GATE_LOGITS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, globalAttnShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, localAttnShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, globalLogitsShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, localLogitsShapePtr);
    const auto& grad = gradShapePtr->GetStorageShape();
    const auto& globalAttn = globalAttnShapePtr->GetStorageShape();
    const auto& localAttn = localAttnShapePtr->GetStorageShape();
    const auto& globalLogits = globalLogitsShapePtr->GetStorageShape();
    const auto& localLogits = localLogitsShapePtr->GetStorageShape();

    // TND 三路：[T, N, D]（global_attn / local_attn 必须 3 维且一致）。
    OP_CHECK_IF(globalAttn.GetDimNum() != 3 || localAttn.GetDimNum() != 3,
                OP_LOGE(context_->GetNodeName(), "global_attn and local_attn must be 3D [T, N, D]."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(globalAttn != localAttn,
                OP_LOGE(context_->GetNodeName(), "global_attn and local_attn must have the same shape."),
                return ge::GRAPH_FAILED);

    const int64_t t = globalAttn.GetDim(0);
    const int64_t n = globalAttn.GetDim(1);
    const int64_t d = globalAttn.GetDim(2);
    OP_CHECK_IF(d != 128 && d != 256,
                OP_LOGE(context_->GetNodeName(), "head dim D=%ld must be 128 or 256.", d), return ge::GRAPH_FAILED);
    OP_CHECK_IF(t < 0 || n < 0, OP_LOGE(context_->GetNodeName(), "dynamic shape not handled here."),
                return ge::GRAPH_FAILED);

    // grad_merged：允许 [T, N, D] 或等价 view [T, N*D]（元素数一致即可）。
    OP_CHECK_IF(grad.GetDimNum() < MIN_RANK || grad.GetDimNum() > MAX_RANK,
                OP_LOGE(context_->GetNodeName(), "grad_merged rank out of [2, %ld].", MAX_RANK),
                return ge::GRAPH_FAILED);
    int64_t gradElems = 1;
    for (size_t i = 0; i < grad.GetDimNum(); ++i) {
        gradElems *= grad.GetDim(i);
    }
    const int64_t tndElems = t * n * d;
    OP_CHECK_IF(gradElems != tndElems,
                OP_LOGE(context_->GetNodeName(), "grad_merged element count %ld != T*N*D=%ld.", gradElems, tndElems),
                return ge::GRAPH_FAILED);

    // gate logits：[T, N] 或 [T, N, 1]，元素数必须等于 T*N。
    OP_CHECK_IF(globalLogits != localLogits,
                OP_LOGE(context_->GetNodeName(), "global_gate_logits/local_gate_logits shapes differ."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(globalLogits.GetDimNum() != 2 && globalLogits.GetDimNum() != 3,
                OP_LOGE(context_->GetNodeName(), "gate logits must be 2D [T,N] or 3D [T,N,1]."),
                return ge::GRAPH_FAILED);
    if (globalLogits.GetDimNum() == 3) {
        OP_CHECK_IF(globalLogits.GetDim(2) != 1,
                    OP_LOGE(context_->GetNodeName(), "3D gate logits last dim must be 1."), return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(globalLogits.GetDim(0) != t || globalLogits.GetDim(1) != n,
                OP_LOGE(context_->GetNodeName(), "gate logits [T,N] must match global_attn."), return ge::GRAPH_FAILED);

    params_.headNum = n;
    params_.headDim = d;
    params_.totalHeads = t * n;
    return ge::GRAPH_SUCCESS;
}

// ---- 核间切分（详设第一节）----
ge::graphStatus ClaGateBackwardTiling::SplitInterCore()
{
    const int64_t elemBytes = params_.dtypeSize; // BF16/FP16 = 2
    const int64_t headsForMinCopy =
        (MIN_COPY_BYTES + params_.headDim * elemBytes - 1) / (params_.headDim * elemBytes);
    const int64_t minCopyDivisor = std::min<int64_t>(params_.totalHeads, std::max<int64_t>(headsForMinCopy, 1));
    int64_t coresByCopy = params_.totalHeads / minCopyDivisor; // max(1, TN / min(TN, headsForMinCopy))
    coresByCopy = std::max<int64_t>(coresByCopy, 1);
    params_.usedCoreNum = std::min(params_.totalCoreNum, coresByCopy);
    params_.usedCoreNum = std::max<int64_t>(params_.usedCoreNum, 1);
    params_.baseCoreHeads = params_.totalHeads / params_.usedCoreNum;
    params_.extraCoreCount = params_.totalHeads % params_.usedCoreNum;
    params_.coreHeadsMax = params_.baseCoreHeads + (params_.extraCoreCount > 0 ? 1 : 0);
    return ge::GRAPH_SUCCESS;
}

// ---- 核内切分（详设第一节）----
ge::graphStatus ClaGateBackwardTiling::SolveBatch()
{
    const int64_t ubBudget = params_.ubSize - UB_RESERVED_BYTES;
    OP_CHECK_IF(ubBudget <= 0, OP_LOGE(context_->GetNodeName(), "UB too small: %ld", params_.ubSize),
                return ge::GRAPH_FAILED);

    // 初值：忽略 A(·) 与 reduceTmp，28*batch*D + 24*batch <= ubBudget。
    int64_t batch = ubBudget / (28 * params_.headDim + 24);
    if (batch > params_.coreHeadsMax) {
        batch = params_.coreHeadsMax;
    }
    if (batch < 1) {
        batch = 1;
    }
    // 详设 while：代入 batch 如实计算 UB（含 A(·) 对齐与 GetReduceSumMaxMinTmpSize），超预算则 batch--。
    int64_t space = UbBytes(batch, params_.headDim);
    while (space > ubBudget && batch > 0) {
        --batch;
        space = UbBytes(batch, params_.headDim);
    }
    // 详设第一节：拿到 batch 的值，如果 batch <= 0 拦截。
    OP_CHECK_IF(batch <= 0, OP_LOGE(context_->GetNodeName(), "batch=%ld <= 0 after UB solve, intercept.", batch),
                return ge::GRAPH_FAILED);

    // 每核循环次数 / 每轮 TN 数：头核（TN = baseCoreHeads + 1）与尾核（TN = baseCoreHeads）各一套。
    const int64_t headCoreHeads = params_.baseCoreHeads + (params_.extraCoreCount > 0 ? 1 : 0);
    const int64_t tailCoreHeads = params_.baseCoreHeads;
    params_.batch = batch;
    params_.headCoreLoopCount = CeilDiv(headCoreHeads, batch);
    params_.headCoreHeadsPerLoop = params_.headCoreLoopCount > 0 ? CeilDiv(headCoreHeads, params_.headCoreLoopCount) : 0;
    params_.tailCoreLoopCount = CeilDiv(tailCoreHeads, batch);
    params_.tailCoreHeadsPerLoop = params_.tailCoreLoopCount > 0 ? CeilDiv(tailCoreHeads, params_.tailCoreLoopCount) : 0;
    params_.reduceTmpSize = ReduceTmpBytes(batch, params_.headDim);
    return ge::GRAPH_SUCCESS;
}

void ClaGateBackwardTiling::FillTilingData()
{
    data_->usedCoreNum = params_.usedCoreNum;
    data_->baseCoreHeads = params_.baseCoreHeads;
    data_->extraCoreCount = params_.extraCoreCount;
    data_->batch = params_.batch;
    data_->headCoreLoopCount = params_.headCoreLoopCount;
    data_->headCoreHeadsPerLoop = params_.headCoreHeadsPerLoop;
    data_->tailCoreLoopCount = params_.tailCoreLoopCount;
    data_->tailCoreHeadsPerLoop = params_.tailCoreHeadsPerLoop;
    data_->reduceTmpSize = params_.reduceTmpSize;
}

ge::graphStatus ClaGateBackwardTiling::FillAndSetBlockDim()
{
    FillTilingData();

    OP_CHECK_IF(context_->SetBlockDim(static_cast<uint32_t>(params_.usedCoreNum)) != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "SetBlockDim failed for %ld cores", params_.usedCoreNum),
                return ge::GRAPH_FAILED);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = SYSTEM_WORKSPACE;
    context_->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ClaGateBackwardTiling::Run()
{
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_);

    OP_CHECK_IF(GetPlatformInfo() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "GetPlatformInfo failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckDtype() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "dtype validation failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckLayout() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "layout validation failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ValidateShapeAndGetHeads() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "shape validation failed."), return ge::GRAPH_FAILED);

    data_ = context_->GetTilingData<ClaGateBackwardTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, data_);
    *data_ = {};
    data_->headNum = params_.headNum;
    data_->headDim = params_.headDim;
    data_->totalHeads = params_.totalHeads;

    // 本算子不支持空 Tensor，直接拦截。
    OP_CHECK_IF(params_.totalHeads == 0,
                OP_LOGE(context_->GetNodeName(), "ClaGateBackward does not support empty tensor."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(SplitInterCore() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "inter-core split failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(SolveBatch() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "batch solve failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(FillAndSetBlockDim() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "FillAndSetBlockDim failed."), return ge::GRAPH_FAILED);

    OP_LOGI(context_, "ClaGateBackward tiling: TN=%ld, N=%ld, D=%ld, cores=%ld, base=%ld, extra=%ld, "
            "batch=%ld, headLoop=%ld/%ld, tailLoop=%ld/%ld, reduceTmp=%ld",
            params_.totalHeads, params_.headNum, params_.headDim, params_.usedCoreNum, params_.baseCoreHeads,
            params_.extraCoreCount, params_.batch, params_.headCoreLoopCount, params_.headCoreHeadsPerLoop,
            params_.tailCoreLoopCount, params_.tailCoreHeadsPerLoop, params_.reduceTmpSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForClaGateBackward(gert::TilingContext* context)
{
    ClaGateBackwardTiling tiling(context);
    return tiling.Run();
}

ge::graphStatus TilingPrepareForClaGateBackward(gert::TilingParseContext* context)
{
    return context == nullptr ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ClaGateBackward)
    .Tiling(TilingForClaGateBackward)
    .TilingParse<ClaGateBackwardCompileInfo>(TilingPrepareForClaGateBackward);

} // namespace optiling
