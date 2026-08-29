/*!
 * \file block_lstm_tiling.cpp
 * \brief Unified BlockLSTM (V1+V2) forward -- TilingFunc. fp32, Ascend 950PR.
 */
#include <cstdio>
#include <cstring>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "block_lstm_tiling.h"
#include "proj_budget.h"

namespace optiling {

struct BlockLstmCompileInfo {};

#define BLSTM_REFUSE(why)                                                                          \
    do {                                                                                           \
        fprintf(stderr, "[BlockLstm tiling] refused: %s (%s:%d)\n", (why), __FILE__, __LINE__);    \
        return ge::GRAPH_FAILED;                                                                   \
    } while (0)

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto* td = context->GetTilingData<BlockLstmTilingData>();
    const gert::StorageShape* xs = context->GetInputShape(1);
    const gert::StorageShape* cs = context->GetInputShape(2);
    const gert::StorageShape* ws = context->GetInputShape(4);
    if (td == nullptr) {
        BLSTM_REFUSE("tiling data buffer is null or smaller than BlockLstmTilingData");
    }
    if (xs == nullptr || cs == nullptr || ws == nullptr) {
        BLSTM_REFUSE("x / cs_prev / w shape missing from the tiling context");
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
    float forgetBias = 0.0f;
    float cellClip = 0.0f;
    bool usePeephole = false;
    uint32_t gateOrder = 0;  // 0=IFCO (V2), 1=ICFO (V1)
    if (attrs != nullptr) {
        const float* fb = attrs->GetAttrPointer<float>(0);
        if (fb != nullptr) { forgetBias = *fb; }
        const float* cc = attrs->GetAttrPointer<float>(1);
        if (cc != nullptr) { cellClip = *cc; }
        const bool* up = attrs->GetAttrPointer<bool>(2);
        if (up != nullptr) { usePeephole = *up; }
        const char* go = attrs->GetAttrPointer<char>(3);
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

    // Detect input dtype for correct buffer sizing
    uint32_t dtypeSize = 4;  // default float32
    auto* inputDesc1 = context->GetInputDesc(1);
    if (inputDesc1 != nullptr) {
        auto dt = inputDesc1->GetDataType();
        if (dt == ge::DT_FLOAT16) {
            dtypeSize = 2;
        }
    }

    /* TF parity: BlockLSTM accepts ANY I and H, but every on-chip NZ tile and every
     * strided UB copy in this kernel needs its extent to be a multiple of C0
     * (32 bytes / dtypeSize) -- see THE TAIL CONTRACT in block_lstm_impl.h. The
     * host therefore pads the MODEL CONSTANTS once (padI/padH, at most c0-1 columns)
     * and every on-chip extent below runs in padded units. The Mmad K tail is free
     * (mp.k honoured exactly, pad lanes do not contribute -- measured), the pad
     * columns of the weights/bias are zero-filled on the way in, and the seven GM
     * outputs are sliced back to the real H on the way out. */
    const uint32_t c0 = ch::C0_BYTES / dtypeSize;
    const uint32_t padI = (I + c0 - 1) / c0 * c0;
    const uint32_t padH = (H + c0 - 1) / c0 * c0;

    /* NO SetTilingKey, deliberately. Measured facts:
     *  1. The binary-build pipeline compiles every dtype variant through ONE wrapper
     *     py whose embedded __inputs__ are fp16, so a dtype-dependent key stamps every
     *     .o with the fp16 key while runtime tiling returns the real dtype's key --
     *     symbol resolution then fails (symbols base_<fp16key> vs lookup base_<realkey>).
     *  2. Large constant keys (10000001) are zeroed on the binary-build path anyway.
     *  3. With no key set, BOTH the binary build and the runtime default to key 0 and
     *     stamp/resolve the same symbol base_0 -- consistent by construction.
     * The dtype therefore travels in TilingData::isFp16, and the kernel entry
     * dispatches the template instantiation from it. */

    const uint32_t mBlk = fwd::PickRowsPerBlock(B, blv2::MAX_CLUSTERS);
    if (mBlk == 0 || B % mBlk != 0) {
        BLSTM_REFUSE("no rows-per-cluster that divides B exactly");
    }
    if (!blv2::RecurrenceFits(B, padH, T, mBlk, dtypeSize)) {
        BLSTM_REFUSE("the persistent recurrence does not fit on chip at this H");
    }
    uint32_t tChunk = 0, kChunk = 0;
    if (!blv2::PickProjTiling(mBlk, padI, padH, T, &tChunk, &kChunk, dtypeSize)) {
        BLSTM_REFUSE("the input projection does not fit on chip");
    }

    td->batch = B;
    td->inputSize = I;
    td->hiddenSize = H;
    td->padI = padI;
    td->padH = padH;
    td->isFp16 = (dtypeSize == 2) ? 1 : 0;
    td->timeStep = T;
    td->seqLenMax = seqLenMax;
    td->rowsPerBlock = mBlk;
    td->blockDim = B / mBlk;
    td->tChunk = tChunk;
    td->kChunk = kChunk;
    td->forgetBias = forgetBias;
    td->cellClip = cellClip;
    td->usePeephole = usePeephole ? 1 : 0;
    td->gateOrder = gateOrder;

    /* Workspace offsets in BYTES from the start of the user area, all regions in
     * PADDED units: the strided UB copies over igates/store state their pitch in
     * 32-byte blocks, so the workspace adopts padH (4*padH per row). The GM outputs
     * are NOT affected -- they keep the real H and the scatter tail-blocks them.
     * Padded operand copies come FIRST: x/w/b are restaged once (zero-filled tails)
     * so every subsequent Nd2Nz load reads an aligned workspace buffer and never
     * reads past the end of a user tensor.
     *   offPadX   [T, B, padI]         x, padded columns zero-filled (A-tile source)
     *   offPadW   [padI+padH, 4*padH]  w, padded rows AND columns zero-filled (B-tile
     *                                  source; the real row stride 4H becomes 4*padH)
     *   offPadB   [4*padH]             b, each gate row padded to padH
     * ⚠ offIgates is ALWAYS fp32 for BOTH operand dtypes: the x-side pre-activations
     * must not round-trip through fp16 (measured on real Ascend 950PR, B=1 fp16:
     * near-cancellation cs values carried 6% error from the half round-trip alone,
     * 118x the remote fp32-accumulate third party; with fp32 igates the same points
     * carry only output-quantization error). Same convention as bidirection_lstm,
     * whose fp16 kernel also keeps gate workspaces GlobalTensor<float>. */
    uint32_t off = 0;
    td->offPadX = off;   off += (size_t)T * B * padI * dtypeSize;
    td->offPadW = off;   off += (size_t)(padI + padH) * fwd::GATES * padH * dtypeSize;
    td->offPadB = off;   off += (size_t)fwd::GATES * padH * dtypeSize;
    td->offIgates = off; off += (size_t)T * B * fwd::GATES * padH * 4;
    td->offHAll   = off; off += (size_t)(T + 1) * B * padH * dtypeSize;
    td->offCAll   = off; off += (size_t)(T + 1) * B * padH * dtypeSize;
    td->offStore  = off; off += (size_t)T * B * fwd::GATES * padH * dtypeSize;
    td->offCo     = off; off += (size_t)(T + 1) * B * padH * dtypeSize;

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
    wsSizes[0] = sysWs + (size_t)off;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParse(gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

}   // namespace optiling

IMPL_OP_OPTILING(BlockLstm)
    .Tiling(optiling::TilingFunc)
    .TilingParse<optiling::BlockLstmCompileInfo>(optiling::TilingParse);