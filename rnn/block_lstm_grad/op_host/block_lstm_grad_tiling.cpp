/*!
 * \file block_lstm_grad_tiling.cpp
 * \brief Unified BlockLSTMGrad (V1+V2) -- TilingFunc. fp32, Ascend 950PR.
 */
#include <cstdio>
#include <cstring>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "block_lstm_grad_tiling.h"
#include "../../block_lstm/op_host/proj_budget.h"
#include "grad_budget.h"

namespace optiling {

#define BLSTM_REFUSE(why)                                                                          \
    do {                                                                                           \
        fprintf(stderr, "[BlockLstmGrad tiling] refused: %s (%s:%d)\n", (why), __FILE__,           \
                __LINE__);                                                                         \
        return ge::GRAPH_FAILED;                                                                   \
    } while (0)

static ge::graphStatus TilingFuncGrad(gert::TilingContext* context)
{
    auto* td = context->GetTilingData<BlockLstmGradTilingData>();
    const gert::StorageShape* xs = context->GetInputShape(1);
    const gert::StorageShape* cs = context->GetInputShape(2);
    const gert::StorageShape* ws = context->GetInputShape(4);
    if (td == nullptr) {
        BLSTM_REFUSE("tiling data buffer is null");
    }
    if (xs == nullptr || cs == nullptr || ws == nullptr) {
        BLSTM_REFUSE("x / cs_prev / w shape missing");
    }
    if (xs->GetStorageShape().GetDimNum() != 3 || cs->GetStorageShape().GetDimNum() != 2) {
        BLSTM_REFUSE("expected x rank 3 and cs_prev rank 2");
    }
    const uint32_t T = (uint32_t)xs->GetStorageShape().GetDim(0);
    const uint32_t B = (uint32_t)xs->GetStorageShape().GetDim(1);
    const uint32_t I = (uint32_t)xs->GetStorageShape().GetDim(2);
    const uint32_t H = (uint32_t)cs->GetStorageShape().GetDim(1);
    if (T == 0 || B == 0 || I == 0 || H == 0) {
        BLSTM_REFUSE("a zero extent in T / B / I / H");
    }
    if (ws->GetStorageShape().GetDim(0) != (int64_t)(I + H) ||
        ws->GetStorageShape().GetDim(1) != (int64_t)(fwd::GATES * H)) {
        BLSTM_REFUSE("w is not [I+H, 4H]");
    }

    auto* attrs = context->GetAttrs();
    bool usePeephole = false;
    uint32_t gateOrder = 0;
    if (attrs != nullptr) {
        const bool* up = attrs->GetAttrPointer<bool>(0);
        if (up != nullptr) { usePeephole = *up; }
        const char* go = attrs->GetAttrPointer<char>(1);
        if (go != nullptr) {
            if (strcmp(go, "icfo") == 0 || strcmp(go, "ICFO") == 0) {
                gateOrder = 1;
            } else if (strcmp(go, "ifco") == 0 || strcmp(go, "IFCO") == 0) {
                gateOrder = 0;
            } else {
                BLSTM_REFUSE("gate_order must be 'icfo' or 'ifco'");
            }
        }
    }

    uint32_t seqLenMax = T;
    const gert::Tensor* slm = context->GetInputTensor(0);
    if (slm != nullptr && slm->GetShapeSize() >= 1) {
        const int64_t* p = slm->GetData<int64_t>();
        if (p != nullptr && *p >= 0 && *p <= (int64_t)T) {
            seqLenMax = (uint32_t)*p;
        }
    }

    /* TF parity: BlockLSTMGrad accepts ANY I and H, but every on-chip NZ tile and every
     * strided UB copy needs its extent to be a multiple of the dtype's C0 (32 bytes /
     * sizeof(T)). The host pads the model constants once (padI/padH) and the kernels
     * read the user tensors only through zero-padded workspace copies (phase 0 in the
     * kernel); the eight GM outputs keep the REAL extents and are written with
     * byte-granular copies.
     * ⚠ FP16 RUNS THE COMPUTE IN FP32. The TF reference keeps the whole backward chain
     * in fp32 and rounds once per output; a dtype-faithful fp16 dG intermediate
     * measured 2.25-2.8x the reference's mere (cross_check L0, 2026-08-29), i.e. the
     * fp16 store of the per-step gate-grad tensor IS the whole gap (numpy re-derivation
     * reproduced the NPU error bit-for-bit with only dG quantized). So the on-chip
     * layout is ALWAYS the float one: padI/padH/chunks/workspace sized as float, and
     * isFp16 only marks the I/O boundary -- phase 0 upcasts the user tensors on entry
     * and the output scatter/reduce downcasts once on the way out. */
    bool isFp16 = false;
    auto* inputDesc1 = context->GetInputDesc(1);
    if (inputDesc1 != nullptr && inputDesc1->GetDataType() == ge::DT_FLOAT16) {
        isFp16 = true;
    }
    const uint32_t dtypeSize = 4;               /* the compute/layout dtype: always fp32 */
    const uint32_t c0 = ch::C0_BYTES / dtypeSize;
    const uint32_t padI = (I + c0 - 1) / c0 * c0;
    const uint32_t padH = (H + c0 - 1) / c0 * c0;

    /* NO SetTilingKey -- see the measured rationale in block_lstm_tiling.cpp.
     * The dtype travels in TilingData::isFp16; key defaults to 0 on both the
     * binary-build and runtime paths, so symbols stay consistent. */

    const uint32_t mBlk = fwd::PickRowsPerBlock(B, blg::MAX_CLUSTERS);
    uint32_t tcX = 0, iChunk = 0, tcW = 0, jChunk = 0;
    if (mBlk == 0 || B % mBlk != 0) {
        BLSTM_REFUSE("no rows-per-cluster that divides B exactly");
    }
    if (!blg::RecurrenceFits(B, padI, padH, T, mBlk)) {
        BLSTM_REFUSE("the reverse recurrence does not fit on chip at this H");
    }
    if (!blg::PickGradTiling(B, padI, padH, T, seqLenMax, mBlk, &tcX, &iChunk, &tcW, &jChunk, c0)) {
        BLSTM_REFUSE("no tiling for the dX / dW phases fits on chip");
    }

    td->batch = B; td->inputSize = I; td->hiddenSize = H; td->timeStep = T;
    td->padI = padI; td->padH = padH;
    td->isFp16 = isFp16 ? 1 : 0;
    td->seqLenMax = seqLenMax;
    td->rowsPerBlock = mBlk;
    td->blockDim = B / mBlk;
    td->tChunkX = tcX;
    td->iChunk = iChunk;
    td->tChunkW = tcW;
    td->jChunk = jChunk;
    td->reduceMode = 1;
    td->usePeephole = usePeephole ? 1 : 0;
    td->gateOrder = gateOrder;

    /* Workspace, all in PADDED element units. The padded input restages come first,
     * then the phase buffers (same order as before, now padded). */
    uint32_t off = 0;
    td->offPadX = off;      off += (size_t)T * B * padI;
    td->offPadW = off;      off += (size_t)(padI + padH) * fwd::GATES * padH;
    td->offPadPeep = off;   off += 3 * padH;
    td->offPadGates = off;  off += (size_t)7 * T * B * padH;
    td->offPadCsG = off;    off += (size_t)T * B * padH;
    td->offPadHG = off;     off += (size_t)T * B * padH;
    td->offPadCsP = off;    off += (size_t)B * padH;
    td->offPadHp = off;     off += (size_t)B * padH;

    td->offDg = off;
    off += (size_t)T * B * fwd::GATES * padH;
    td->offXhT = off;
    const size_t xhTSize = (size_t)td->blockDim * (padI + padH) * T * mBlk;
    off += xhTSize;
    td->offWPar = off;
    /* fp16 stores w_grad partials as FP32 (2x bytes per element) -- size the region
     * in bytes-equivalent elements so both dtypes fit. */
    off += (size_t)td->blockDim * (padI + padH) * fwd::GATES * padH * 2;
    td->offBPar = off;
    /* b_grad + peep partials are stored as FP32 for BOTH dtypes (reduce precision):
     * regions sized in bytes-equivalent elements so both fit. */
    off += (size_t)td->blockDim * 2 * fwd::GATES * padH * 2;
    td->offPeepPar = off;
    off += (size_t)td->blockDim * 2 * 3 * padH * 2;

    /* Odd-shape OUTPUT staging: padded, aligned WS planes the final segment scatter
     * reads (per-row GM writes are illegal when I*esz / H*esz is not a 32B multiple).
     * x_grad [T,B,padI]; cs_prev_grad / h_prev_grad [B,padH]; the REDUCED w_grad
     * [padI+padH, 4*padH] (padded row space, I->padI gap rows included as zeros). */
    td->offXG = off;        off += (size_t)T * B * padI;
    td->offCspG = off;      off += (size_t)B * padH;
    td->offHpG = off;       off += (size_t)B * padH;
    td->offWRed = off;      off += (size_t)(padI + padH) * fwd::GATES * padH;

    const size_t wsFloats = (size_t)off;
    context->SetBlockDim(td->blockDim);
    (void)context->SetScheduleMode(1U);
    size_t sysWs = 16UL * 1024 * 1024;
    if (context->GetPlatformInfo() != nullptr) {
        auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        sysWs = (size_t)plat.GetLibApiWorkSpaceSize();
    }
    size_t* wsSizes = context->GetWorkspaceSizes(1);
    if (wsSizes == nullptr) {
        BLSTM_REFUSE("the tiling context returned no workspace slot");
    }
    wsSizes[0] = sysWs + wsFloats * dtypeSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

}   // namespace optiling

struct BlockLstmGradCompileInfo {};

IMPL_OP_OPTILING(BlockLstmGrad)
    .Tiling(optiling::TilingFuncGrad)
    .TilingParse<BlockLstmGradCompileInfo>(optiling::TilingParseGrad);
