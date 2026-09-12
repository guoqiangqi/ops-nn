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
 * 完全对齐《详设》：
 *
 * 第一节 切分：
 *   核间：切 TN 数。先算 headsForMinCopy = ceil(4KB / (D*2B))，使单次 TND 搬入 >= 4KB；
 *         actualCoreNum = min(coreNum, max(1, TN / min(TN, headsForMinCopy)))；
 *         即小 shape 收缩核数放大单次搬运，大 shape 用满核。
 *         每核基础 TN = TN / coreNum，余数分给前 extraCoreCount 个核（负载差 <= 1）。
 *   核内：切 TN 数。计算搬运比 x、每次搬运 batch = x*tile、每次计算 tile。
 *         UB 预算模型（见第二节 buffer 设计）：
 *           UB = 24*x*tile*D + 24*A(x*tile) + 8*tile*D + GetReduceSumMaxMinTmpSize(tile)
 *         先 x=1 求 maxTile；若 batch*D*2B < 16KB 再按 x=2 求；tile<=0 拦截。
 *         当前 shape 下 x 一定为 1 或 2。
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
namespace {

constexpr int64_t INPUT_GRAD_MERGED = 0;
constexpr int64_t INPUT_GLOBAL_ATTN = 1;
constexpr int64_t INPUT_LOCAL_ATTN = 2;
constexpr int64_t INPUT_GLOBAL_GATE_LOGITS = 3;
constexpr int64_t INPUT_LOCAL_GATE_LOGITS = 4;
constexpr int64_t ATTR_INPUT_ATTN_LAYOUT = 0;
constexpr const char* LAYOUT_TND = "TND";

constexpr int64_t MIN_RANK = 2;
constexpr int64_t MAX_RANK = 8;

// 4KB 单次搬入下限（详设第一节）。
constexpr int64_t MIN_COPY_BYTES = 4 * 1024;
// 单次搬运 TND 的目标下限（详设第一节：xTND*2B = 16KB）。
constexpr int64_t TARGET_COPY_BYTES = 16 * 1024;
// UB 预留（详设按 248KB 预算，对应 UB=256KB 预留 8KB）。
constexpr int64_t UB_RESERVED_BYTES = 8 * 1024;
// 256B（向量寄存器宽度）对齐粒度。
constexpr int64_t ALIGN_BYTES = 256;
// FP32 元素 32B 对齐粒度（tile / reduce 偏移）。
constexpr int64_t ALIGN_ELEMS = 8;
constexpr int64_t SYSTEM_WORKSPACE = 16 * 1024 * 1024;

const set<ge::DataType> INPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16};

int64_t AlignUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

int64_t MaxI(int64_t a, int64_t b)
{
    return a > b ? a : b;
}

// A(bytes)：256 字节对齐（详设 UB 公式中的 A 项，单位字节）。
int64_t AlignBytesA(int64_t bytes)
{
    return AlignUp(bytes, ALIGN_BYTES);
}

// 沿 D 做 ReduceSum(AR) 所需 tmp 字节数（详设 UB 公式末项）。
int64_t ReduceTmpBytes(int64_t tile, int64_t headDim)
{
    if (tile <= 0) {
        return 0;
    }
    uint32_t maxTmpBytes = 0;
    uint32_t minTmpBytes = 0;
    const ge::Shape shape({tile, headDim});
    AscendC::GetReduceSumMaxMinTmpSize(shape, ge::DataType::DT_FLOAT, AscendC::ReducePattern::AR, true, false,
                                       maxTmpBytes, minTmpBytes);
    return static_cast<int64_t>(maxTmpBytes);
}

// ReduceSum(AR) tmp 空间的实际分配字节数：与 kernel Init 保持一致，至少 32B 且按 32B 对齐。
// global / local 两路归约各占独立一段，故 UB 预算中按 2 份计。
constexpr int64_t MIN_REDUCE_TMP_BYTES = 32;

int64_t ReduceTmpAllocBytes(int64_t tile, int64_t headDim)
{
    return AlignUp(MaxI(ReduceTmpBytes(tile, headDim), MIN_REDUCE_TMP_BYTES), MIN_REDUCE_TMP_BYTES);
}

// ---- UB 预算模型（与 kernel Init 中 buffer 分配一一对应）----
// 队列（搬入 / 搬出，元素字节 2B，256B 对齐）：
//   inQueGradMerge(db2)            = 2 * A(batch*D*2B)
//   inQueO(2 half, db2)            = 4 * A(batch*D*2B)
//   outQueGradO(2 half, db2)       = 4 * A(batch*D*2B)
// 计算 FP32 工作区：
//   gradMergeFp32                  = A(batch*D*4B)
//   globalAttnFp32 / localAttnFp32   = 2 * A(tile*D*4B)
//   sigmoidBuf0/1 + reduceResG/L   = 4 * A(batch*4B)
// logits 队列（no db）：
//   inQueZ(2 half) + outQueGradZ(2 half) = 4 * A(batch*2B)
// ReduceSum tmp（global / local 各一份）：
//   reduceTmpBuf_                  = 2 * A(max(reduceTmpSize, 32))
// 略去对齐时退化为详设的 24*x*tile*D + 8*tile*D + 24*x*tile。
constexpr int64_t VEC_LANES_FP32 = 64; // 256B / 4B

int64_t ZHalfBytes(int64_t batch)
{
    // 与 kernel 一致：VL 对齐 + 尾部预留一个 VL（256B）。
    return AlignUp(AlignUp(batch, VEC_LANES_FP32) * 2, 32) + ALIGN_BYTES;
}

int64_t Fp32BatchBytes(int64_t batch)
{
    return MaxI(AlignUp(batch, VEC_LANES_FP32) * static_cast<int64_t>(sizeof(float)), ALIGN_BYTES);
}

int64_t TndUbBytes(int64_t batch, int64_t tile, int64_t headDim)
{
    const int64_t tndElems = batch * headDim;
    return 10 * AlignBytesA(tndElems * 2) + AlignBytesA(tndElems * static_cast<int64_t>(sizeof(float))) +
           2 * AlignBytesA(tile * headDim * static_cast<int64_t>(sizeof(float)));
}

int64_t LogitsUbBytes(int64_t batch)
{
    return 4 * ZHalfBytes(batch) + 4 * Fp32BatchBytes(batch);
}

int64_t UbBytes(int64_t batch, int64_t tile, int64_t headDim)
{
    return TndUbBytes(batch, tile, headDim) + LogitsUbBytes(batch) + 2 * ReduceTmpAllocBytes(tile, headDim);
}

// 详设第一节：A(a) = ceil(a*4B / 256) * 256 / 4（256 字节对齐后的 FP32 槽数）。
int64_t AlignFloatSlots(int64_t elems)
{
    return AlignUp(elems * static_cast<int64_t>(sizeof(float)), ALIGN_BYTES) /
           static_cast<int64_t>(sizeof(float));
}

// 详设第一节核内 UB 预算（字节）：
//   space = 24*x*tile*D + 24*A(x*tile) + 8*tile*D + GetReduceSumMaxMinTmpSize(tile)
int64_t DesignUbSpace(int64_t tile, int64_t copyRatio, int64_t headDim)
{
    return 24 * copyRatio * tile * headDim + 24 * AlignFloatSlots(copyRatio * tile) + 8 * tile * headDim +
           2 * ReduceTmpAllocBytes(tile, headDim);
}

ge::graphStatus GetPlatformInfo(gert::TilingContext* context, ClaGateBackwardTilingParam& params)
{
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    params.totalCoreNum = platform.GetCoreNumAiv();
    OP_CHECK_IF(params.totalCoreNum <= 0, OP_LOGE(context->GetNodeName(), "Failed to get core num."),
                return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    params.ubSize = static_cast<int64_t>(ubSize);
    return ge::GRAPH_SUCCESS;
}

bool ValidateShapeAndGetHeads(gert::TilingContext* context, ClaGateBackwardTilingParam& params)
{
    auto gradShapePtr = context->GetInputShape(INPUT_GRAD_MERGED);
    auto globalAttnShapePtr = context->GetInputShape(INPUT_GLOBAL_ATTN);
    auto localAttnShapePtr = context->GetInputShape(INPUT_LOCAL_ATTN);
    auto globalLogitsShapePtr = context->GetInputShape(INPUT_GLOBAL_GATE_LOGITS);
    auto localLogitsShapePtr = context->GetInputShape(INPUT_LOCAL_GATE_LOGITS);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, globalAttnShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, localAttnShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, globalLogitsShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, localLogitsShapePtr);
    const auto& grad = gradShapePtr->GetStorageShape();
    const auto& globalAttn = globalAttnShapePtr->GetStorageShape();
    const auto& localAttn = localAttnShapePtr->GetStorageShape();
    const auto& globalLogits = globalLogitsShapePtr->GetStorageShape();
    const auto& localLogits = localLogitsShapePtr->GetStorageShape();

    // TND 三路：[T, N, D]（global_attn / local_attn 必须 3 维且一致）。
    OP_CHECK_IF(globalAttn.GetDimNum() != 3 || localAttn.GetDimNum() != 3,
                OP_LOGE(context->GetNodeName(), "global_attn and local_attn must be 3D [T, N, D]."), return false);
    OP_CHECK_IF(globalAttn != localAttn,
                OP_LOGE(context->GetNodeName(), "global_attn and local_attn must have the same shape."), return false);

    const int64_t t = globalAttn.GetDim(0);
    const int64_t n = globalAttn.GetDim(1);
    const int64_t d = globalAttn.GetDim(2);
    OP_CHECK_IF(d != 128 && d != 256,
                OP_LOGE(context->GetNodeName(), "head dim D=%ld must be 128 or 256.", d), return false);
    OP_CHECK_IF(t < 0 || n < 0, OP_LOGE(context->GetNodeName(), "dynamic shape not handled here."), return false);

    // grad_merged：允许 [T, N, D] 或等价 view [T, N*D]（元素数一致即可）。
    OP_CHECK_IF(grad.GetDimNum() < MIN_RANK || grad.GetDimNum() > MAX_RANK,
                OP_LOGE(context->GetNodeName(), "grad_merged rank out of [2, %ld].", MAX_RANK), return false);
    int64_t gradElems = 1;
    for (size_t i = 0; i < grad.GetDimNum(); ++i) {
        gradElems *= grad.GetDim(i);
    }
    const int64_t tndElems = t * n * d;
    OP_CHECK_IF(gradElems != tndElems,
                OP_LOGE(context->GetNodeName(), "grad_merged element count %ld != T*N*D=%ld.", gradElems, tndElems),
                return false);

    // gate logits：[T, N] 或 [T, N, 1]，元素数必须等于 T*N。
    OP_CHECK_IF(globalLogits != localLogits,
                OP_LOGE(context->GetNodeName(), "global_gate_logits/local_gate_logits shapes differ."), return false);
    OP_CHECK_IF(globalLogits.GetDimNum() != 2 && globalLogits.GetDimNum() != 3,
                OP_LOGE(context->GetNodeName(), "gate logits must be 2D [T,N] or 3D [T,N,1]."), return false);
    if (globalLogits.GetDimNum() == 3) {
        OP_CHECK_IF(globalLogits.GetDim(2) != 1,
                    OP_LOGE(context->GetNodeName(), "3D gate logits last dim must be 1."), return false);
    }
    OP_CHECK_IF(globalLogits.GetDim(0) != t || globalLogits.GetDim(1) != n,
                OP_LOGE(context->GetNodeName(), "gate logits [T,N] must match global_attn."), return false);

    params.headNum = n;
    params.headDim = d;
    params.totalHeads = t * n;
    return true;
}

} // namespace

ge::graphStatus TilingForClaGateBackward(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);

    ClaGateBackwardTilingParam params;
    OP_CHECK_IF(GetPlatformInfo(context, params) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "GetPlatformInfo failed."), return ge::GRAPH_FAILED);

    // dtype 校验：5 路输入同 dtype（BF16 / FP16）。
    auto gradDesc = context->GetInputDesc(INPUT_GRAD_MERGED);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradDesc);
    auto dtype = gradDesc->GetDataType();
    OP_CHECK_IF(INPUT_SUPPORT_DTYPE_SET.count(dtype) == 0,
                OP_LOGE(context->GetNodeName(), "grad_merged dtype %s not supported.",
                        ge::TypeUtils::DataTypeToSerialString(dtype).c_str()),
                return ge::GRAPH_FAILED);
    for (int64_t idx = 1; idx <= 4; ++idx) {
        auto desc = context->GetInputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(desc->GetDataType() != dtype,
                    OP_LOGE(context->GetNodeName(), "all inputs must have the same dtype as grad_merged."),
                    return ge::GRAPH_FAILED);
    }

    // input_attn_layout 属性校验：当前仅支持 "TND"。attr 可选，缺省视为 "TND"。
    const char* inputAttnLayout = LAYOUT_TND;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        auto layoutPtr = attrs->GetAttrPointer<char>(ATTR_INPUT_ATTN_LAYOUT);
        if (layoutPtr != nullptr) {
            inputAttnLayout = layoutPtr;
        }
    }
    OP_CHECK_IF(std::strcmp(inputAttnLayout, LAYOUT_TND) != 0,
                OP_LOGE(context->GetNodeName(), "input_attn_layout only supports \"TND\", but got %s.", inputAttnLayout),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(!ValidateShapeAndGetHeads(context, params),
                OP_LOGE(context->GetNodeName(), "shape validation failed."), return ge::GRAPH_FAILED);

    auto data = context->GetTilingData<ClaGateBackwardTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    *data = {};
    data->headNum = params.headNum;
    data->headDim = params.headDim;
    data->totalHeads = params.totalHeads;

    // 空 Tensor：acknn 侧已提前返回，这里仅做安全兜底（单核、0 行，kernel 直接退出）。
    if (params.totalHeads == 0) {
        data->usedCoreNum = 1;
        data->baseCoreHeads = 0;
        data->extraCoreCount = 0;
        data->tile = 1;
        data->batch = 1;
        data->copyRatio = 1;
        data->reduceTmpSize = ReduceTmpBytes(1, params.headDim);
        OP_CHECK_IF(context->SetBlockDim(1) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context->GetNodeName(), "SetBlockDim failed."), return ge::GRAPH_FAILED);
        size_t* workspaces = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
        workspaces[0] = SYSTEM_WORKSPACE;
        context->SetTilingKey(0);
        return ge::GRAPH_SUCCESS;
    }

    // ---- 核间切分（详设第一节）----
    const int64_t elemBytes = params.dtypeSize; // BF16/FP16 = 2
    const int64_t headsForMinCopy =
        (MIN_COPY_BYTES + params.headDim * elemBytes - 1) / (params.headDim * elemBytes);
    const int64_t minCopyDivisor = std::min<int64_t>(params.totalHeads, std::max<int64_t>(headsForMinCopy, 1));
    int64_t coresByCopy = params.totalHeads / minCopyDivisor; // max(1, TN / min(TN, headsForMinCopy))
    coresByCopy = std::max<int64_t>(coresByCopy, 1);
    params.usedCoreNum = std::min(params.totalCoreNum, coresByCopy);
    params.usedCoreNum = std::max<int64_t>(params.usedCoreNum, 1);
    params.baseCoreHeads = params.totalHeads / params.usedCoreNum;
    params.extraCoreCount = params.totalHeads % params.usedCoreNum;
    const int64_t coreHeadsMax = params.baseCoreHeads + (params.extraCoreCount > 0 ? 1 : 0);

    // ---- 核内切分（详设第一节）----
    const int64_t ubBudget = params.ubSize - UB_RESERVED_BYTES;
    OP_CHECK_IF(ubBudget <= 0, OP_LOGE(context->GetNodeName(), "UB too small: %ld", params.ubSize),
                return ge::GRAPH_FAILED);

    int64_t tile = 0;
    int64_t copyRatio = 1;
    int64_t batch = 0;

    // ---------- 详设第一节：先设置 x = 1 ----------
    // 闭式上界：24*tile*D + 24*tile + 8*tile*D <= ubBudget  →  tile <= ubBudget / (32*D + 24)
    tile = ubBudget / (32 * params.headDim + 24);
    if (tile > coreHeadsMax) {
        tile = coreHeadsMax;
    }
    // 详设 while：space 用完整 UB 公式（含 GetReduceSumMaxMinTmpSize）复核，超预算则 tile--
    int64_t space = DesignUbSpace(tile, 1, params.headDim);
    while (space > ubBudget && tile > 0) {
        --tile;
        space = DesignUbSpace(tile, 1, params.headDim);
    }
    // tile 取 8（FP32 一个 32B 块）的倍数，保证 reduceRes 段偏移 / 规约输出 32B 对齐；
    // 极小 shape 下 tile < 8 时只有一轮计算（偏移恒为 0），无需对齐。
    if (tile > 0) {
        const int64_t aligned = tile / ALIGN_ELEMS * ALIGN_ELEMS;
        if (aligned > 0) {
            tile = aligned;
        }
    }
    copyRatio = 1;
    batch = copyRatio * tile; // 详设：batch = x * tile = tile

    // ---------- 详设第一节：若 batch*D*2B < 16KB，改用 x = 2 ----------
    if (tile > 0 && batch * params.headDim * elemBytes < TARGET_COPY_BYTES) {
        // 闭式上界：24*2*tile*D + 24*2*tile + 8*tile*D <= ubBudget  →  tile <= ubBudget / (56*D + 48)
        int64_t tileX2 = ubBudget / (56 * params.headDim + 48);
        const int64_t capX2 = coreHeadsMax / 2;
        if (tileX2 > capX2) {
            tileX2 = capX2;
        }
        // 详设 while：x = 2 分支同样用完整 UB 公式复核并递减
        int64_t spaceX2 = DesignUbSpace(tileX2, 2, params.headDim);
        while (spaceX2 > ubBudget && tileX2 > 0) {
            --tileX2;
            spaceX2 = DesignUbSpace(tileX2, 2, params.headDim);
        }
        if (tileX2 > 0) {
            const int64_t alignedX2 = tileX2 / ALIGN_ELEMS * ALIGN_ELEMS;
            if (alignedX2 > 0) {
                tileX2 = alignedX2;
            }
        }
        if (tileX2 > 0) {
            tile = tileX2;
            copyRatio = 2;
            batch = copyRatio * tile; // 详设：batch = tile * x
        }
    }

    // 详设第一节：拿到 tile 的值，如果 tile <= 0 拦截。
    OP_CHECK_IF(tile <= 0, OP_LOGE(context->GetNodeName(), "tile=%ld <= 0 after UB solve, intercept.", tile),
                return ge::GRAPH_FAILED);

    // batch 不得超过单核 TN 数（正常不会触发，兜底保证核内循环 >= 1 轮）。
    if (batch > coreHeadsMax) {
        batch = coreHeadsMax;
        tile = batch / copyRatio;
    }

    // 最终按 kernel 实际 InitBuffer 占用（UbBytes，与 kernel Init 一一对应）复核，
    // 保证真机 UB 不越界；按 8 递减以维持 32B 对齐。UbBytes 内已按两份 ReduceSum tmp 计。
    while (tile >= ALIGN_ELEMS && UbBytes(copyRatio * tile, tile, params.headDim) > params.ubSize) {
        tile -= ALIGN_ELEMS;
    }
    int64_t reduceTmpSize = ReduceTmpBytes(tile, params.headDim);
    OP_CHECK_IF(tile <= 0, OP_LOGE(context->GetNodeName(), "tile=%ld <= 0 after UB recheck, intercept.", tile),
                return ge::GRAPH_FAILED);
    batch = copyRatio * tile;

    data->usedCoreNum = params.usedCoreNum;
    data->baseCoreHeads = params.baseCoreHeads;
    data->extraCoreCount = params.extraCoreCount;
    data->tile = tile;
    data->batch = batch;
    data->copyRatio = copyRatio;
    data->reduceTmpSize = reduceTmpSize;

    OP_CHECK_IF(context->SetBlockDim(static_cast<uint32_t>(params.usedCoreNum)) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "SetBlockDim failed for %ld cores", params.usedCoreNum),
                return ge::GRAPH_FAILED);
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = SYSTEM_WORKSPACE;
    context->SetTilingKey(0);

    OP_LOGI(context, "ClaGateBackward tiling: TN=%ld, N=%ld, D=%ld, cores=%ld, base=%ld, extra=%ld, "
            "tile=%ld, batch=%ld, x=%ld, reduceTmp=%ld",
            params.totalHeads, params.headNum, params.headDim, params.usedCoreNum, params.baseCoreHeads,
            params.extraCoreCount, tile, batch, copyRatio, reduceTmpSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForClaGateBackward(gert::TilingParseContext* context)
{
    return context == nullptr ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ClaGateBackward)
    .Tiling(TilingForClaGateBackward)
    .TilingParse<ClaGateBackwardCompileInfo>(TilingPrepareForClaGateBackward);

} // namespace optiling
