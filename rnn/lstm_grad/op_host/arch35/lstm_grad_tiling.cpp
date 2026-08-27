/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lstm_grad_tiling.cpp
 * \brief LstmGrad tiling (arch35 / dav_3510).
 *
 * EVERY CAPACITY DECISION IS MADE HERE, over the same lgrad::Layout the kernel constructs. The kernel
 * performs no capacity test at all: one that tests on device and returns when a shape does not fit
 * leaves the caller's output buffers at whatever they already held -- indistinguishable from a
 * precision bug.
 *
 * A REFUSAL MUST SAY WHY. The framework collapses any GRAPH_FAILED from here into one message
 * (EZ1008 / 561002), identical for a shape that does not fit, an unsupported attribute, and a bug in
 * this function. Every return path below logs which check failed.
 */

#include "register/op_def_registry.h"
#include <cstring>
#include <string>
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch35/lstm_grad_tiling_data.h"
#include "lstm_grad_budget.h"

namespace optiling {
namespace {

constexpr size_t IDX_IN_X = 0;
constexpr size_t IDX_IN_W = 1;
constexpr size_t IDX_IN_B = 2;
constexpr size_t IDX_IN_INIT_H = 3;
constexpr size_t IDX_IN_INIT_C = 4;
constexpr size_t IDX_IN_H = 5;
constexpr size_t IDX_IN_C = 6;
constexpr size_t IDX_IN_I = 7;
constexpr size_t IDX_IN_J = 8;
constexpr size_t IDX_IN_F = 9;
constexpr size_t IDX_IN_O = 10;
constexpr size_t IDX_IN_TANHC = 11;
constexpr size_t IDX_IN_DY = 12;
constexpr size_t IDX_IN_DH = 13;
constexpr size_t IDX_IN_DC = 14;
constexpr size_t IDX_IN_SEQ_LENGTH = 15;

constexpr size_t ATTR_DIRECTION = 0;
constexpr size_t ATTR_GATE_ORDER = 1;

constexpr size_t X_RANK = 3;
constexpr size_t STATE_RANK = 2;
constexpr size_t GATES = 4;

constexpr size_t WORKSPACE_NUM = 1;
constexpr size_t WS_SYS_FALLBACK = 16UL * 1024 * 1024;

constexpr const char* SUPPORTED_DIRECTION = "UNIDIRECTIONAL";
constexpr const char* SUPPORTED_GATE_ORDER = "ifjo";

struct LstmGradCompileInfo {
    uint64_t sysWorkspaceSize = 0;
};

ge::graphStatus CheckAttrs(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const char* direction = attrs->GetAttrPointer<char>(ATTR_DIRECTION);
    if (direction != nullptr && std::strcmp(direction, SUPPORTED_DIRECTION) != 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "direction '%s' is not implemented and is refused rather than ignored; only "
                               "'%s' is supported.",
                               direction, SUPPORTED_DIRECTION);
        return ge::GRAPH_FAILED;
    }
    const char* gateOrder = attrs->GetAttrPointer<char>(ATTR_GATE_ORDER);
    if (gateOrder != nullptr && std::strcmp(gateOrder, SUPPORTED_GATE_ORDER) != 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "gate_order '%s' is not implemented and is refused rather than ignored; only "
                               "'%s' is supported. It selects the column order of w, b and dw, and a wrong "
                               "permutation stays numerically plausible.",
                               gateOrder, SUPPORTED_GATE_ORDER);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckDtypes(gert::TilingContext* context)
{
    /* fp32 only, matching Lstm. The gate arithmetic is fp32 throughout and the fractal parameters in
     * ch::SplitB differ between 2-byte and 4-byte operands, so a half path is a separate
     * implementation rather than a dtype switch. Refused, not silently promoted. */
    for (size_t idx = IDX_IN_X; idx <= IDX_IN_DC; ++idx) {
        const auto* desc = context->GetInputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        if (desc->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "input %zu must be DT_FLOAT on this SoC; got dtype %d", idx,
                                   static_cast<int32_t>(desc->GetDataType()));
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

/* Every archive plane and dy must be [T, B, H]; every state gradient must be [B, H]. Checked rather
 * than assumed: the kernel indexes them all with one stride computed from x, so a plane that is a
 * different shape reads someone else's bytes without any bound being crossed. */
ge::graphStatus CheckPlaneShapes(gert::TilingContext* context, int64_t timeStep, int64_t batch, int64_t hidden)
{
    const size_t seqPlanes[] = {IDX_IN_H, IDX_IN_C, IDX_IN_I, IDX_IN_J, IDX_IN_F, IDX_IN_O, IDX_IN_TANHC, IDX_IN_DY};
    for (size_t k = 0; k < sizeof(seqPlanes) / sizeof(seqPlanes[0]); ++k) {
        const auto* shape = context->GetInputShape(seqPlanes[k]);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        const gert::Shape& s = shape->GetStorageShape();
        if (s.GetDimNum() != X_RANK || s.GetDim(0) != timeStep || s.GetDim(1) != batch || s.GetDim(2) != hidden) {
            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "input %zu must be [%ld, %ld, %ld]", seqPlanes[k], timeStep,
                                   batch, hidden);
            return ge::GRAPH_FAILED;
        }
    }
    const size_t statePlanes[] = {IDX_IN_INIT_H, IDX_IN_INIT_C, IDX_IN_DH, IDX_IN_DC};
    for (size_t k = 0; k < sizeof(statePlanes) / sizeof(statePlanes[0]); ++k) {
        const auto* shape = context->GetInputShape(statePlanes[k]);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        const gert::Shape& s = shape->GetStorageShape();
        if (s.GetDimNum() != STATE_RANK || s.GetDim(0) != batch || s.GetDim(1) != hidden) {
            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "input %zu must be [%ld, %ld]", statePlanes[k], batch,
                                   hidden);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

uint32_t ResolveSeqLenMax(gert::TilingContext* context, uint32_t timeStep)
{
    /* GetOptionalInputTensor, NOT GetInputTensor. The latter is indexed by INSTANTIATED input, so
     * when a graph omits this trailing optional input the index is out of range and the pointer it
     * hands back is not a tensor -- dereferencing it segfaults inside tiling, which surfaces as a
     * crash with no message rather than as a missing input. The optional accessor is indexed by IR
     * position and returns nullptr both for an invalid index and for an input that was not
     * instantiated. */
    const gert::Tensor* tensor = context->GetOptionalInputTensor(IDX_IN_SEQ_LENGTH);
    if (tensor == nullptr || tensor->GetShapeSize() < 1) {
        return timeStep;
    }
    const int64_t* data = tensor->GetData<int64_t>();
    if (data == nullptr || *data < 0 || *data > static_cast<int64_t>(timeStep)) {
        return timeStep;
    }
    return static_cast<uint32_t>(*data);
}

size_t ResolveSysWorkspace(gert::TilingContext* context)
{
    if (context->GetPlatformInfo() != nullptr) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        return static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
    }
    const auto* compileInfo = context->GetCompileInfo<LstmGradCompileInfo>();
    if (compileInfo != nullptr && compileInfo->sysWorkspaceSize != 0) {
        return static_cast<size_t>(compileInfo->sysWorkspaceSize);
    }
    return WS_SYS_FALLBACK;
}

} // namespace

static ge::graphStatus LstmGradTilingFunc(gert::TilingContext* context)
{
    auto* tilingData = context->GetTilingData<LstmGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    *tilingData = LstmGradTilingData{};

    if (CheckAttrs(context) != ge::GRAPH_SUCCESS || CheckDtypes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const auto* xShape = context->GetInputShape(IDX_IN_X);
    const auto* wShape = context->GetInputShape(IDX_IN_W);
    const auto* bShape = context->GetInputShape(IDX_IN_B);
    const auto* hShape = context->GetInputShape(IDX_IN_INIT_H);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, wShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, bShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, hShape);

    const gert::Shape& x = xShape->GetStorageShape();
    const gert::Shape& w = wShape->GetStorageShape();
    const gert::Shape& bias = bShape->GetStorageShape();
    const gert::Shape& h0 = hShape->GetStorageShape();

    if (x.GetDimNum() != X_RANK || w.GetDimNum() != 2 || bias.GetDimNum() != 1 || h0.GetDimNum() != STATE_RANK) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "expected ranks x=3 w=2 b=1 init_h=2; got %zu %zu %zu %zu",
                               x.GetDimNum(), w.GetDimNum(), bias.GetDimNum(), h0.GetDimNum());
        return ge::GRAPH_FAILED;
    }

    const int64_t tDim = x.GetDim(0);
    const int64_t bDim = x.GetDim(1);
    const int64_t iDim = x.GetDim(2);
    const int64_t hDim = h0.GetDim(1);
    if (tDim <= 0 || bDim <= 0 || iDim <= 0 || hDim <= 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "T / B / input_size / hidden_size must all be positive; got %ld %ld %ld %ld", tDim, bDim,
                               iDim, hDim);
        return ge::GRAPH_FAILED;
    }
    const int64_t gates4H = static_cast<int64_t>(GATES) * hDim;

    /* w is the FUSED weight [I+H, 4H], and dw has the same shape. Rows [I, I+H) are the hidden weight
     * already transposed -- exactly the [N, K] operand both the recurrence and dx want, so nothing is
     * copied on device. Its transpose is a different matrix and would give plausible wrong numbers. */
    if (w.GetDim(0) != iDim + hDim || w.GetDim(1) != gates4H) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "w must be [input_size + hidden_size, 4 * hidden_size] = [%ld, %ld]; got [%ld, %ld]",
                               iDim + hDim, gates4H, w.GetDim(0), w.GetDim(1));
        return ge::GRAPH_FAILED;
    }
    if (bias.GetDim(0) != gates4H) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "b must be [4 * hidden_size] = [%ld]; got [%ld]", gates4H,
                               bias.GetDim(0));
        return ge::GRAPH_FAILED;
    }
    if (CheckPlaneShapes(context, tDim, bDim, hDim) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t timeStep = static_cast<uint32_t>(tDim);
    const uint32_t batch = static_cast<uint32_t>(bDim);
    const uint32_t inputSize = static_cast<uint32_t>(iDim);
    const uint32_t hidden = static_cast<uint32_t>(hDim);

    /* input_size and hidden_size must be multiples of the fp32 fractal width -- a hardware constraint
     * on every strided UB copy's row pitch, not a shortcut. See the tail contract in cube_helper.h. */
    if (inputSize % lgrad::C0F != 0 || hidden % lgrad::C0F != 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "input_size and hidden_size must be multiples of %u on this SoC; got %u and %u",
                               lgrad::C0F, inputSize, hidden);
        return ge::GRAPH_FAILED;
    }

    /* The SAME row split the forward uses. The backward reads archive planes the forward wrote, and
     * the argument that neither needs a grid barrier rests on both partitioning the batch the same
     * way -- so this calls the forward's picker rather than restating it. */
    const uint32_t rowsPerBlock = fwd::PickRowsPerBlock(batch, lstmtiling::MAX_CLUSTERS);
    if (rowsPerBlock == 0 || batch % rowsPerBlock != 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "no rows-per-cluster divides batch %u exactly", batch);
        return ge::GRAPH_FAILED;
    }

    const uint32_t seqLenMax = ResolveSeqLenMax(context, timeStep);

    if (!lgradtiling::RecurrenceFits(batch, inputSize, hidden, timeStep, rowsPerBlock)) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "the reverse recurrence does not fit on chip at hidden_size %u. The whole W_hh "
                               "must be resident in L1, so 4*H*H*4 bytes must fit 512 KB.",
                               hidden);
        return ge::GRAPH_FAILED;
    }
    uint32_t tcX = 0;
    uint32_t iChunk = 0;
    uint32_t tcW = 0;
    uint32_t jChunk = 0;
    if (!lgradtiling::PickGradTiling(batch, inputSize, hidden, timeStep, seqLenMax, rowsPerBlock, &tcX, &iChunk, &tcW,
                                     &jChunk)) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "no tiling for the dx / dw phases fits on chip at (T=%u, B=%u, I=%u, H=%u)", timeStep,
                               batch, inputSize, hidden);
        return ge::GRAPH_FAILED;
    }

    tilingData->batch = batch;
    tilingData->inputSize = inputSize;
    tilingData->hiddenSize = hidden;
    tilingData->timeStep = timeStep;
    tilingData->seqLenMax = seqLenMax;
    tilingData->rowsPerBlock = rowsPerBlock;
    tilingData->blockDim = batch / rowsPerBlock;
    tilingData->tChunkX = tcX;
    tilingData->iChunk = iChunk;
    tilingData->tChunkW = tcW;
    tilingData->jChunk = jChunk;

    /* THE CROSS-BLOCK REDUCTION IS A GM ATOMIC ADD.
     *
     *   dw[k,n] = sum over BOTH t AND b of xh[t,b,k]*dG[t,b,n]     db[n] = sum over t,b of dG
     *
     * `b` is the axis the clusters are partitioned on, so each holds a PARTIAL. Atomic add joins them
     * without any barrier at all.
     *
     * THE COST IS THAT THE SUM ORDER IS NOT FIXED, so the last bits move run to run: measured 9.5e-07
     * on dw and 4.8e-07 on db, while dx -- which has no cross-cluster reduction -- is bit-identical
     * between runs. Floating-point addition is not associative; this is normal. What must NOT happen
     * is calling the operator deterministic, because that is the claim a caller would build an
     * equivalence check on.
     *
     * The alternatives, for the record. A single cluster is deterministic but blockDim=1 was measured
     * at 666 us against the 268 us of per-step launches it replaced. A grid barrier plus a
     * deterministic second pass costs only ~0.30 us for the ONE barrier this needs, but that barrier
     * has an undiagnosed hang and the backward runs every training step -- so it stays parked.
     *
     * dw AND db MUST THEREFORE BE ZERO ON ENTRY. aclnnLstmBackwardV2 zeroes them; a caller driving
     * the IR node directly must do the same. */
    tilingData->offDg = 0;
    tilingData->offXhT = timeStep * batch * static_cast<uint32_t>(GATES) * hidden;

    /* xh^T is the ONE thing this operator materialises, and only because the L1 -> L0A transposing
     * load does not exist on this part. One slice per cluster, so its (t, b) axis is contiguous. */
    const size_t wsFloats = static_cast<size_t>(tilingData->offXhT) +
                            static_cast<size_t>(tilingData->blockDim) * (inputSize + hidden) * timeStep * rowsPerBlock;

    context->SetBlockDim(tilingData->blockDim);
    context->SetTilingKey(0);
    /* BATCH SCHEDULING -- see the note in rnn/lstm/op_host/arch35/lstm_tiling.cpp. Every timestep of
     * phase A rides the cross-core handshake, so it is set. Not verified on this path here. */
    (void)context->SetScheduleMode(1U);

    size_t* workspaces = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = ResolveSysWorkspace(context) + wsFloats * sizeof(float);

    OP_LOGD(context->GetNodeName(),
            "LstmGrad tiling: T=%u B=%u I=%u H=%u seqLenMax=%u mBlk=%u blockDim=%u tcX=%u iChunk=%u tcW=%u "
            "jChunk=%u ws=%zu",
            timeStep, batch, inputSize, hidden, seqLenMax, rowsPerBlock, tilingData->blockDim, tcX, iChunk, tcW, jChunk,
            workspaces[0]);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLstmGrad(gert::TilingParseContext* context)
{
    auto* compileInfo = context->GetCompiledInfo<LstmGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto platform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfo->sysWorkspaceSize = static_cast<uint64_t>(platform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LstmGrad).Tiling(LstmGradTilingFunc).TilingParse<LstmGradCompileInfo>(TilingParseForLstmGrad);

} // namespace optiling
