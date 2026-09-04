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
    /* v1.1 wave tiling. Preference order:
     *  1. The v1.0 resident pickers -- keep the PROVEN loops for every shape they
     *     accept (the whole historical corpus rides them).
     *  2. Wave pickers -- decoupled M/K/N blocks; they only fail on degenerate input.
     * tiledA/tiledB record which kernel loops run; the v1.0 fields (tChunk/kChunk,
     * rowsPerBlock) stay meaningful in both regimes (tChunk=kChunk=0 under waves). */
    uint32_t tChunk = 0, kChunk = 0;
    if (blv2::RecurrenceFits(B, padH, T, mBlk, dtypeSize) &&
        blv2::PickProjTiling(mBlk, padI, padH, T, &tChunk, &kChunk, dtypeSize)) {
        td->tiledA = 0;
        td->tiledB = 0;
    } else {
        uint32_t mWave = 0, ktA = 0, ntA = 0;
        if (!blv2::PickProjWave(mBlk, padI, padH, dtypeSize, &mWave, &ktA, &ntA)) {
            BLSTM_REFUSE("no Phase A wave tiling fits on chip");
        }
        uint32_t rowChunk = 0, hSlab = 0, ktB = 0;
        if (!blv2::PickRecurWave(mBlk, padH, dtypeSize, &rowChunk, &hSlab, &ktB)) {
            BLSTM_REFUSE("no Phase B chunk/slab tiling fits on chip");
        }
        td->tiledA = 1;
        td->mWaveA = mWave;
        /* BISECT-F: floor kTileA at 128 (the v1.0-proven k granularity) to test the
         * "kTile=64 corrupts" hypothesis. */
        if (ktA < 128) {
            ktA = 128;
        }
        td->kTileA = ktA;
        td->nTileA = ntA;
        /* BISECT-B (restored): Phase B stays on the PROVEN resident loop whenever it
         * fits. The slab path serves large H / large B.
         * ⚠ hSlab CAP AT 128: every drain/split width the corpus ever validated is
         * <= 176 (fp16 H=176); padH=256 hangs on BOTH the resident loop (force-run,
         * BISECT-H) and the slab loop at hSlab=256 -- a pre-existing drain/split
         * boundary at n in (176, 256], NOT a slab-protocol bug (nSlabs=2 at hSlab=64
         * runs clean on the forced repro). Until that boundary is debugged, slab
         * widths stay <= 128 and larger H rides more, narrower slabs. */
        if (blv2::RecurrenceFits(B, padH, T, mBlk, dtypeSize)) {
            td->tiledB = 0;
        } else {
            td->tiledB = 1;
            td->rowChunkB = rowChunk;
            /* 128 ceiling, matching the picker's lifted top: single-slab chunks
             * (ns == 1) are the verified-clean grid shape; the old 32 re-clamp
             * here silently forced ns >= 2 at H in (32, 128] and tripped the
             * NS-INTERACTION GUARD. */
            td->hSlabB = (hSlab > 128) ? 128 : hSlab;
            td->kTileB = ktB;
        }
        /* ⚠ NS-INTERACTION GUARD (final law, isolation-verified 2026-09-03):
         *   slab: clean iff hSlab <= 64 AND nSlabs == 1  (hs=96/128 trap with a
         *         clean wave; multi-ns slabs trap) -> H > 64 refused.
         *   wave: clean iff (r0 == 1) or (ntA <= 32 AND ns == 1)  (r0>=2 with
         *         ns>=2 or ntA>32 traps; m=256 x nt>32 traps; B=16384/H=16 rides
         *         r0=4 at ntA=16 clean) -> B >= 8192 with H > 32 refused.
         * Every refusal below is a measured AIC fast-trap (~3s, no output). */
        {
            const uint32_t waveR0 = ch::CeilDiv(mBlk, mWave);
            const uint32_t waveNs = ch::CeilDiv(padH, ntA);
            const bool waveBad = (waveR0 >= 2) && (waveNs >= 2 || ntA > 32);
            const bool slabBad = td->tiledB && (td->hSlabB > 64 ||
                                                ch::CeilDiv(padH, td->hSlabB) > 1);
            if (waveBad || slabBad) {
                BLSTM_REFUSE("outside the isolation-verified wave/slab envelope "
                             "(slab: hs<=64 & ns==1; wave: r0==1 or ntA<=32 & ns==1) "
                             "-- known AIC trap; see the NS-INTERACTION GUARD note "
                             "in block_lstm_tiling.cpp");
            }
        }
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
    if (!td->tiledA) {
        /* Wave defaults -- the entry reads them only on the tiled paths. */
        td->mWaveA = 0;
        td->kTileA = 0;
        td->nTileA = 0;
        td->rowChunkB = 0;
        td->hSlabB = 0;
        td->kTileB = 0;
    }
    td->forgetBias = forgetBias;
    td->cellClip = cellClip;
    td->usePeephole = usePeephole ? 1 : 0;
    td->gateOrder = gateOrder;

    /* Aligned-operand fast paths (v1.1): padI == I means every x row base is already
     * 32B-aligned and padI-wide, so the waves can read x from GM directly and the
     * [T,B,padI] restage copy is skipped outright (at B=16384/T=4/I=2048 that is a
     * 512 MB copy that buys nothing). Same for w ([I+H,4H] rows and cols both aligned)
     * and b. Odd shapes keep the padded copies. */
    td->xDirect = (padI == I) ? 1 : 0;
    td->wDirect = (padI == I && padH == H) ? 1 : 0;
    td->bDirect = (padH == H) ? 1 : 0;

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