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
 * \file single_layer_lstm_tiling.cpp
 * \brief SingleLayerLstm tiling (arch35 / dav_3510).
 *
 * EVERY CAPACITY DECISION IS MADE HERE, over the same layout objects the kernel constructs
 * (SingleLayerLstmFwd::Layout via single_layer_lstm_budget.h). The kernel performs no capacity test at all. A kernel that tests
 * on device and returns when a shape does not fit leaves the caller's output buffers at whatever
 * they already held -- a result indistinguishable from a precision bug. A host refusal costs one
 * error code and cannot be mistaken for anything else.
 *
 * A REFUSAL MUST SAY WHY. The framework collapses any GRAPH_FAILED from here into one message
 * (EZ1008 / 561002 "Failed to execute tiling function"), which is identical for a shape that does
 * not fit, an attribute that is not supported, and a bug in this function. Every return path below
 * therefore logs which check failed.
 */

#include "register/op_def_registry.h"
#include <cstring>
#include <string>
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch35/single_layer_lstm_tiling_data.h"
#include "single_layer_lstm_budget.h"

namespace optiling {
namespace {

constexpr size_t IDX_IN_X = 0;
constexpr size_t IDX_IN_W = 1;
constexpr size_t IDX_IN_B = 2;
constexpr size_t IDX_IN_INIT_H = 3;
constexpr size_t IDX_IN_INIT_C = 4;
constexpr size_t IDX_IN_SEQ_LENGTH = 5;

constexpr size_t ATTR_DIRECTION = 0;
constexpr size_t ATTR_GATE_ORDER = 1;

constexpr size_t X_RANK = 3;
constexpr size_t STATE_RANK = 2;
constexpr size_t W_RANK = 2;
constexpr size_t B_RANK = 1;

constexpr size_t WORKSPACE_NUM = 1;
/* Fallback only, used when the platform info is absent. The real figure comes from the platform:
 * a constant that is merely >= the true reserve wastes device memory silently, and one that is <
 * it faults. */
constexpr size_t WS_SYS_FALLBACK = 16UL * 1024 * 1024;

/* The only direction and gate order this kernel implements. Both are REFUSED rather than ignored
 * when they differ: a silently ignored non-default value trains a plausible wrong model, whereas a
 * refusal costs the caller one error message. `gate_order` in particular selects the column order
 * of `w` and `b`, and "ifjo" against "ijfo" is a permutation that leaves the result smooth and
 * well conditioned -- nothing downstream would report it. */
constexpr const char* SUPPORTED_DIRECTION = "UNIDIRECTIONAL";
constexpr const char* SUPPORTED_GATE_ORDER = "ifjo";

struct SingleLayerLstmCompileInfo {
    uint64_t sysWorkspaceSize = 0;
};

ge::graphStatus CheckAttrs(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_SUCCESS; // both attributes are optional and default to the supported value
    }
    const char* direction = attrs->GetAttrPointer<char>(ATTR_DIRECTION);
    if (direction != nullptr && std::strcmp(direction, SUPPORTED_DIRECTION) != 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "direction '%s' is not implemented and is refused rather than ignored; "
                               "only '%s' is supported. Run the reverse pass as a second SingleLayerLstm node "
                               "over a time-reversed input.",
                               direction, SUPPORTED_DIRECTION);
        return ge::GRAPH_FAILED;
    }
    const char* gateOrder = attrs->GetAttrPointer<char>(ATTR_GATE_ORDER);
    if (gateOrder != nullptr && std::strcmp(gateOrder, SUPPORTED_GATE_ORDER) != 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "gate_order '%s' is not implemented and is refused rather than ignored; "
                               "only '%s' is supported. It selects the column order of w and b, and a "
                               "wrong permutation stays numerically plausible.",
                               gateOrder, SUPPORTED_GATE_ORDER);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

/* The element width of the dtype, in bytes, or 0 for one this operator does not implement. */
uint32_t WidthOf(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_FLOAT:
            return 4U;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return 2U;
        default:
            return 0U;
    }
}

const char* NameOf(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_FLOAT:
            return "DT_FLOAT";
        case ge::DT_FLOAT16:
            return "DT_FLOAT16";
        case ge::DT_BF16:
            return "DT_BF16";
        default:
            return "an unsupported dtype";
    }
}

/* Resolves the ONE width x, w, init_h, init_c and the eight outputs share, and writes it to
 * *inBytes. The kernel is built once per dtype combination -- DTYPE_X, from the entries of
 * config/ascend950/single_layer_lstm_binary.json -- so a node whose tensors disagree would run a
 * binary compiled for one of them and reinterpret the rest.
 *
 * `b` IS DT_FLOAT IN ALL THREE COMBINATIONS, and it is checked separately for that reason rather
 * than being folded into the loop. The bias table takes fp32 and nothing else, and [4H] is small
 * enough that converting it at the aclnn level costs less than a cross-core widening round inside
 * phase A's handshake. See the note on `b` in single_layer_lstm_def.cpp.
 *
 * The def's dtype lists are POSITIONAL, so the framework has already matched a combination before
 * this runs; this catches the case where it matched one that this build does not implement, and
 * says which tensor is out of step instead of leaving a shape-correct wrong answer. */
ge::graphStatus ResolveDtype(gert::TilingContext* context, uint32_t* inBytes)
{
    *inBytes = 0;
    const auto* xDesc = context->GetInputDesc(IDX_IN_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const ge::DataType xDt = xDesc->GetDataType();
    const uint32_t width = WidthOf(xDt);
    if (width == 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "x is dtype %d; this operator implements DT_FLOAT, DT_FLOAT16 and DT_BF16",
                               static_cast<int32_t>(xDt));
        return ge::GRAPH_FAILED;
    }

    const size_t sameAsX[] = {IDX_IN_W, IDX_IN_INIT_H, IDX_IN_INIT_C};
    const char* inNames[] = {"w", "init_h", "init_c"};
    for (size_t k = 0; k < sizeof(sameAsX) / sizeof(sameAsX[0]); ++k) {
        const auto* desc = context->GetInputDesc(sameAsX[k]);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        if (desc->GetDataType() != xDt) {
            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                                   "input '%s' is %s but x is %s; they must agree, because the kernel is built "
                                   "once per dtype and reads them all at x's width",
                                   inNames[k], NameOf(desc->GetDataType()), NameOf(xDt));
            return ge::GRAPH_FAILED;
        }
    }

    /* THE EIGHT OUTPUTS ARE NOT CHECKED HERE, AND THEY ARE BOUND ALL THE SAME. Entry k of every
     * DataType list in the def describes the k-th supported combination, and the framework has
     * matched one before this function runs -- so an output whose dtype differs from x's is not a
     * combination this operator declares and never reaches tiling. Reading them back would also not
     * work: the tiling context carries compute-node tensor descriptors for INPUTS, and
     * GetOutputDesc faults on a node whose output descriptors were never populated. The declaration
     * in single_layer_lstm_def.cpp is what holds this, and it holds it earlier. */

    const auto* bDesc = context->GetInputDesc(IDX_IN_B);
    OP_CHECK_NULL_WITH_CONTEXT(context, bDesc);
    if (bDesc->GetDataType() != ge::DT_FLOAT) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "b is %s; it must be DT_FLOAT for every x dtype, because the bias table takes "
                               "fp32 and nothing else. Convert the [4H] bias before the call.",
                               NameOf(bDesc->GetDataType()));
        return ge::GRAPH_FAILED;
    }

    *inBytes = width;
    return ge::GRAPH_SUCCESS;
}

/* seq_length. It reaches tiling only if the caller materialised its VALUE on the host; a CANN input
 * carries no host-memory pinning, so the data may well still be on device. A blind dereference
 * segfaults INSIDE GetWorkspaceSize with an empty log, which reads as a kernel crash and is not
 * one. So: attempt the read, verify the range, and fall back to T. The tail-zeroing path this feeds
 * has not been exercised by a test with a short sequence, and that is stated rather than assumed
 * away. */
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
    const auto* compileInfo = context->GetCompileInfo<SingleLayerLstmCompileInfo>();
    if (compileInfo != nullptr && compileInfo->sysWorkspaceSize != 0) {
        return static_cast<size_t>(compileInfo->sysWorkspaceSize);
    }
    return WS_SYS_FALLBACK;
}

} // namespace

static ge::graphStatus SingleLayerLstmTilingFunc(gert::TilingContext* context)
{
    auto* tilingData = context->GetTilingData<SingleLayerLstmTilingData>();
    /* The framework sizes this buffer from the REGISTERED TilingDef, not from the struct this
     * function casts to. With no registration the capacity is a few bytes and GetTilingData<T>()
     * returns nullptr the instant sizeof(T) exceeds it -- with the tiling function never having run
     * a line of its own logic. See SingleLayerLstmTilingDataRaw in single_layer_lstm_def.cpp. */
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    *tilingData = SingleLayerLstmTilingData{};

    uint32_t inBytes = 0;
    if (CheckAttrs(context) != ge::GRAPH_SUCCESS || ResolveDtype(context, &inBytes) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const auto* xShape = context->GetInputShape(IDX_IN_X);
    const auto* wShape = context->GetInputShape(IDX_IN_W);
    const auto* bShape = context->GetInputShape(IDX_IN_B);
    const auto* hShape = context->GetInputShape(IDX_IN_INIT_H);
    const auto* cShape = context->GetInputShape(IDX_IN_INIT_C);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, wShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, bShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, hShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, cShape);

    const gert::Shape& x = xShape->GetStorageShape();
    const gert::Shape& w = wShape->GetStorageShape();
    const gert::Shape& bias = bShape->GetStorageShape();
    const gert::Shape& h0 = hShape->GetStorageShape();
    const gert::Shape& c0 = cShape->GetStorageShape();

    if (x.GetDimNum() != X_RANK || w.GetDimNum() != W_RANK || bias.GetDimNum() != B_RANK ||
        h0.GetDimNum() != STATE_RANK || c0.GetDimNum() != STATE_RANK) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "expected ranks x=3 w=2 b=1 init_h=2 init_c=2; got %zu %zu %zu %zu %zu", x.GetDimNum(),
                               w.GetDimNum(), bias.GetDimNum(), h0.GetDimNum(), c0.GetDimNum());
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

    const uint32_t timeStep = static_cast<uint32_t>(tDim);
    const uint32_t batch = static_cast<uint32_t>(bDim);
    const uint32_t inputSize = static_cast<uint32_t>(iDim);
    const uint32_t hidden = static_cast<uint32_t>(hDim);
    const int64_t gates4H = static_cast<int64_t>(SingleLayerLstmBudget::GATES) * hDim;

    /* w is the FUSED weight [I+H, 4H], with rows [0, I) the input weight and rows [I, I+H) the
     * hidden weight already TRANSPOSED -- which is exactly the operand the recurrence's cube wants,
     * so nothing is copied or transposed on device. Its transpose is a different matrix and would
     * produce plausible wrong numbers, so the shape is checked rather than inferred. */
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
    if (h0.GetDim(0) != bDim || c0.GetDim(0) != bDim || c0.GetDim(1) != hDim) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "init_h and init_c must both be [batch, hidden_size] = [%ld, %ld]", bDim, hDim);
        return ge::GRAPH_FAILED;
    }

    /* THE TWO EXTENTS HAVE DIFFERENT RULES, AND AT FP32 THEY COINCIDE -- which is why they used to
     * be one check.
     *
     * input_size is phase A's K axis, and phase A is the only place the caller's dtype reaches the
     * cube. C0 is 32 BYTES, so it is 8 elements at fp32 and 16 at fp16 and bf16, and I has to be a
     * multiple of whichever applies.
     *
     * hidden_size is bounded by the FP32 fractal in both cases, because phase B and the whole
     * epilogue are fp32 whatever the caller's width is: every strided UB copy there states its row
     * pitch in 32-BYTE BLOCKS and C0F elements is exactly one block, so a pitch that is not a whole
     * number of blocks is not expressible -- row 0 comes out right and the rest is garbage. Raising
     * H to the narrow fractal as well would refuse shapes that run.
     *
     * BATCH carries no such constraint and is handled exactly in-kernel; see the tail contract in
     * cube_helper.h. */
    const uint32_t c0In = SingleLayerLstmCube::C0_BYTES / inBytes;
    if (inputSize % c0In != 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "input_size must be a multiple of %u at this dtype (%u-byte elements, 32-byte "
                               "fractal); got %u. Pad the weights and slice the output instead.",
                               c0In, inBytes, inputSize);
        return ge::GRAPH_FAILED;
    }
    if (hidden % SingleLayerLstmFwd::C0F != 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "hidden_size must be a multiple of %u on this SoC; got %u. "
                               "Pad the weights and slice the output instead.",
                               SingleLayerLstmFwd::C0F, hidden);
        return ge::GRAPH_FAILED;
    }

    /* Batch rows are the ONLY axis the recurrence can be partitioned on -- the only one with no
     * cross-cluster dependency. mBlk is an UPPER BOUND, not a divisor: the last cluster may own fewer
     * rows and derives every extent from its own count (SingleLayerLstmFwd::RowsOfBlock), so the
     * clusters stay self-consistent without sharing anything. Requiring exact division instead put
     * the whole batch on one cluster at B = 4097 and refused the shape for an ownership decision that
     * knows nothing about capacity. */
    const uint32_t rowsPerBlock = SingleLayerLstmFwd::PickRowsPerBlock(batch, SingleLayerLstmBudget::MAX_CLUSTERS);
    if (rowsPerBlock == 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "no rows-per-cluster for batch %u", batch);
        return ge::GRAPH_FAILED;
    }

    /* T == 1 FIRST, AND IT IS NOT A FALLBACK. At one timestep h_1 depends only on h_0, so the
     * operator is a single [B, I+H] x [I+H, 4H] GEMM and the recurrence's resident W_hh^T -- the
     * thing that bounds hidden_size near 176 -- is not needed at all. Trying it only after the
     * persistent path refused would leave every T == 1 shape that DOES fit the recurrence paying
     * for a persistence it cannot use: an igates round trip through GM and a sweep of one step.
     * If the fused operands do not fit either (its K axis is I+H, which is wider), the persistent
     * path is still tried below -- so this can only add accepted shapes, never remove one. */
    uint32_t tChunk = 0;
    uint32_t kChunk = 0;
    uint32_t fused = 0;
    uint32_t rowsPerStripe = 0;
    /* `hidden`, NOT 0. This is the full-gate arrangement every path that does not reach the fused
     * search must carry, and the kernel DIVIDES by it (SingleLayerLstmFwd::NumNChunks) -- a zero
     * here is not "no block", it is a trap. */
    uint32_t nWide = hidden;
    uint32_t aStream = 0;
    /* `hidden`, NOT 0, for the same reason `nWide` is: the kernel divides by it. It is the CUBE's
     * pass width on the persistent path and is left at the full gate everywhere else. */
    uint32_t nCube = hidden;
    if (timeStep == 1) {
        /* BOTH OUT-PARAMETERS ARE PASSED, AND THAT IS LOAD-BEARING. PickFusedRowStripe's second pass
         * refuses rather than hand an N-blocked tiling to a caller that cannot receive the width --
         * a kernel running the full width against chunk-sized planes is a UB overrun with no
         * diagnostic, so refusing is the only safe answer there. Omitting them here would leave every
         * hidden_size > 1024 shape refused. */
        rowsPerStripe = SingleLayerLstmBudget::PickFusedRowStripe(batch, rowsPerBlock, inputSize, hidden, inBytes,
                                                                  &kChunk, &nWide, &aStream);
        if (rowsPerStripe != 0) {
            tChunk = 1;
            fused = 1;
        }
    }
    /* ONE CALL FOR BOTH PHASES. The stripe -- the rows a cluster holds on chip at once -- is the M
     * scale of the projection and of the recurrence alike, so it has to be chosen against both at
     * once; a value that fits only one of them would be refused by the other on the next line. */
    if (rowsPerStripe == 0) {
        /* `&nCube` IS NOT OPTIONAL. PickRowStripe's second pass refuses rather than hand an N-blocked
         * tiling to a caller that cannot receive the width -- a kernel running the full width against
         * chunk-sized L0 tiles is an overflow with no diagnostic -- so omitting it would leave every
         * hidden_size > 1024 shape at T > 1 refused. */
        rowsPerStripe = SingleLayerLstmBudget::PickRowStripe(batch, rowsPerBlock, inputSize, hidden, timeStep,
                                                            inBytes, &tChunk, &kChunk, &nCube);
    }
    if (rowsPerStripe == 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                               "no row stripe fits on chip at (T=%u, B=%u, I=%u, H=%u) with %u-byte elements. "
                               "All four gates' [H, H] fp32 tiles of W_hh^T stay resident in L1 (512 KB) for "
                               "the whole sequence, so hidden_size is bounded near 176 -- at every dtype, "
                               "because the recurrence is fp32 for all of them. At T=1 that bound does not "
                               "apply (there is no recurrence to make persistent) and the fused GEMM was "
                               "tried first, at the full gate width and then with the N axis blocked, "
                               "so reaching here at T=1 means the [m, I+H] A tile did not fit L1 even "
                               "streamed one k block at a time, or no N block down to 8 columns fit the "
                               "L0C tile and the epilogue's fifteen UB planes at any row stripe. At T>1 "
                               "the recurrence's own N axis was blocked too, down to 16 columns, so "
                               "reaching here means the bound is the epilogue's full-width UB planes "
                               "(hidden_size 3648 at fp32, 3904 at 2-byte outputs) or the [m, H] "
                               "feedback tile in L1, neither of which any N block can cut.",
                               timeStep, batch, inputSize, hidden, inBytes);
        return ge::GRAPH_FAILED;
    }
    /* The persistent path blocks neither the EPILOGUE's N nor the fused A tile, so a shape that fell
     * through to PickRowStripe carries the full-width, resident arrangement whatever the fused attempt
     * left in these locals. Reset here rather than at the call site, so the two arms never share a
     * variable's history. (`nCube` is the persistent path's OWN block and is not reset with them.) */
    if (fused == 0) {
        nWide = hidden;
        aStream = 0;
    } else {
        /* And symmetrically: the fused path runs no recurrence, so its cube pass width is the one it
         * already carries in `nWide` and this field must not send the kernel a second, different
         * chunking of the same axis. */
        nCube = hidden;
    }

    tilingData->batch = batch;
    tilingData->inputSize = inputSize;
    tilingData->hiddenSize = hidden;
    tilingData->timeStep = timeStep;
    tilingData->seqLenMax = ResolveSeqLenMax(context, timeStep);
    tilingData->rowsPerBlock = rowsPerBlock;
    /* CeilDiv, not `batch / rowsPerBlock`: rowsPerBlock is an upper bound now, so an exact division
     * would drop the short last cluster and leave its rows computed by nobody. */
    tilingData->blockDim = SingleLayerLstmCube::CeilDiv(batch, rowsPerBlock);
    tilingData->rowsPerStripe = rowsPerStripe;
    tilingData->tChunk = tChunk;
    tilingData->kChunk = kChunk;
    tilingData->fused = fused;
    tilingData->nWide = nWide;
    tilingData->aStream = aStream;
    tilingData->nCube = nCube;

    /* Workspace, in fp32 elements. igates is phase A's output and phase B's input; hAll and cAll
     * carry slot 0 = init_h / init_c so the backward can take h_prev / c_prev as [:-1] and h / c as
     * [1:] without a copy. */
    uint32_t offset = 0;
    tilingData->offIgates = offset;
    offset += timeStep * batch * SingleLayerLstmBudget::GATES * hidden;
    tilingData->offHAll = offset;
    offset += (timeStep + 1) * batch * hidden;
    tilingData->offCAll = offset;
    offset += (timeStep + 1) * batch * hidden;
    tilingData->offStore = offset;
    offset += timeStep * batch * SingleLayerLstmBudget::GATES * hidden;
    /* The widened W_hh^T, and it is reserved on ONE combination: a streamed recurrence at a narrow
     * dtype. `fused` never runs the recurrence at all, fp32 streams the caller's own weight, and a
     * resident weight is widened into L1 -- so anything else would be device memory reserved for a
     * buffer nothing reads. The predicate is the Layout's own `stream`, built from the same scalars
     * the kernel builds it from, which is what stops the two from disagreeing about whether this
     * buffer exists. */
    if (fused == 0 && inBytes != sizeof(float)) {
        const SingleLayerLstmFwd::Layout recur(batch, hidden, timeStep, rowsPerStripe, inBytes, 0, nCube);
        if (recur.stream != 0) {
            tilingData->offWhf = offset;
            offset += SingleLayerLstmBudget::GATES * hidden * hidden;
        }
    }

    context->SetBlockDim(tilingData->blockDim);
    context->SetTilingKey(0);
    /* BATCH SCHEDULING. A cross-core wait only holds if the AIC and its two AIVs are dispatched as
     * a batch; without it the wait can be posted with nobody to answer it. A reference measurement
     * on another recurrent operator reports 3 hangs in 49 runs without it and 0 in 240 with,
     * concentrated on small shapes. Every timestep of this kernel rides that handshake, so it is
     * set. This has not been verified on this path here -- the equivalent measurement available to
     * us was on a raw launch, where 360 runs showed no difference, and that experiment has no power
     * against a rare hang. */
    (void)context->SetScheduleMode(1U);

    /* THE SYSTEM RESERVE IS REQUESTED HERE AND CONSUMED BY THE FRAMEWORK BEFORE THE KERNEL RUNS.
     * GetWorkspaceSizes is the TOTAL the caller must allocate; the framework then hands the kernel
     * a pointer PAST its own reserve, so the kernel treats `workspace` as the base of this
     * operator's area and adds nothing. Getting that backwards -- reserve at the front, kernel skips
     * it -- puts every AIV exactly one reserve past the end of the allocation: 507015, "The DDR
     * address of the MTE instruction is out of range". */
    size_t* workspaces = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = ResolveSysWorkspace(context) + static_cast<size_t>(offset) * sizeof(float);

    OP_LOGD(context->GetNodeName(),
            "SingleLayerLstm tiling: T=%u B=%u I=%u H=%u inBytes=%u seqLenMax=%u mBlk=%u mStripe=%u blockDim=%u "
            "tChunk=%u kChunk=%u fused=%u nWide=%u nCube=%u aStream=%u ws=%zu",
            timeStep, batch, inputSize, hidden, inBytes, tilingData->seqLenMax, rowsPerBlock, rowsPerStripe,
            tilingData->blockDim, tChunk, kChunk, fused, nWide, nCube, aStream, workspaces[0]);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSingleLayerLstm(gert::TilingParseContext* context)
{
    auto* compileInfo = context->GetCompiledInfo<SingleLayerLstmCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto platform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfo->sysWorkspaceSize = static_cast<uint64_t>(platform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SingleLayerLstm).Tiling(SingleLayerLstmTilingFunc).TilingParse<SingleLayerLstmCompileInfo>(TilingParseForSingleLayerLstm);

} // namespace optiling
