/*!
 * \file block_lstm_tiling.cpp
 * \brief Unified BlockLSTM (V1+V2) forward -- TilingFunc. fp32, Ascend 950PR.
 */
#include <cstdint>
#include <cstring>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "block_lstm_tiling.h"
#include "proj_budget.h"

namespace optiling {

struct BlockLstmCompileInfo {};

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto* td = context->GetTilingData<BlockLstmTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    const gert::StorageShape* xs = context->GetInputShape(1);
    const gert::StorageShape* cs = context->GetInputShape(2);
    const gert::StorageShape* ws = context->GetInputShape(4);
    OP_CHECK_IF(xs == nullptr || cs == nullptr || ws == nullptr,
                OP_LOGE(context->GetNodeName(),
                        "[BlockLstm] x / cs_prev / w shape missing from the tiling context"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(xs->GetStorageShape().GetDimNum() != 3 || cs->GetStorageShape().GetDimNum() != 2,
                OP_LOGE(context->GetNodeName(), "[BlockLstm] expected x rank 3 and cs_prev rank 2"),
                return ge::GRAPH_FAILED);
    /* SEC-1.1: shape dims are int64 -- validate the range before narrowing to
     * uint32, so a negative or >2^32-1 dim cannot truncate into wrong TilingData. */
    for (uint32_t dd = 0; dd < 3; ++dd) {
        const int64_t dv = xs->GetStorageShape().GetDim(dd);
        OP_CHECK_IF(dv < 0 || dv > static_cast<int64_t>(UINT32_MAX),
                    OP_LOGE(context->GetNodeName(),
                            "[BlockLstm] x dimension out of the valid uint32 range, dim(%u)=%ld",
                            dd, (long)dv),
                    return ge::GRAPH_FAILED);
    }
    const int64_t csHv = cs->GetStorageShape().GetDim(1);
    OP_CHECK_IF(csHv < 0 || csHv > static_cast<int64_t>(UINT32_MAX),
                OP_LOGE(context->GetNodeName(),
                        "[BlockLstm] cs_prev H out of the valid uint32 range, H=%ld", (long)csHv),
                return ge::GRAPH_FAILED);
    const uint32_t T = static_cast<uint32_t>(xs->GetStorageShape().GetDim(0));
    const uint32_t B = static_cast<uint32_t>(xs->GetStorageShape().GetDim(1));
    const uint32_t I = static_cast<uint32_t>(xs->GetStorageShape().GetDim(2));
    const uint32_t H = static_cast<uint32_t>(cs->GetStorageShape().GetDim(1));
    OP_CHECK_IF(T == 0 || B == 0 || I == 0 || H == 0,
                OP_LOGE(context->GetNodeName(),
                        "[BlockLstm] a zero extent in T/B/I/H: T=%u B=%u I=%u H=%u", T, B, I, H),
                return ge::GRAPH_FAILED);
    /* SEC-3.1/TOPK-7: validate w's rank before reading its two dims. */
    OP_CHECK_IF(ws->GetStorageShape().GetDimNum() != 2,
                OP_LOGE(context->GetNodeName(),
                        "[BlockLstm] w must be 2-D [I+H, 4H], got rank(%zu)",
                        ws->GetStorageShape().GetDimNum()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ws->GetStorageShape().GetDim(0) != static_cast<int64_t>(I + H) ||
                    ws->GetStorageShape().GetDim(1) != static_cast<int64_t>(fwd::GATES) * H,
                OP_LOGE(context->GetNodeName(),
                        "[BlockLstm] w must be [I+H, 4H] = [%ld, %ld], got [%ld, %ld]",
                        (long)(I + H), (long)(static_cast<int64_t>(fwd::GATES) * H),
                        (long)ws->GetStorageShape().GetDim(0),
                        (long)ws->GetStorageShape().GetDim(1)),
                return ge::GRAPH_FAILED);

    /* ---- v1.2 input schema validation -------------------------------------
     * dtype / format / dimension contract, enforced UP FRONT so an illegal call
     * fails with a named reason instead of a silent kernel misbehaviour:
     *   seq_len_max : int64 scalar
     *   x           : [T,B,I]  fp32|fp16, ND
     *   cs_prev     : [B,H]    same dtype, ND
     *   h_prev      : [B,H]    same dtype, ND
     *   w           : [I+H,4H] same dtype, ND
     *   wci/wcf/wco : [H]      same dtype, ND
     *   b           : [4H]     same dtype, ND
     *   7 outputs   : [T,B,H]  same dtype, ND
     * seq_len_max must satisfy 0 <= seq_len_max <= T (TF parity). */
    /* Dense-contiguous format family: TF/ATC's format-assign stage labels 3D
     * tensors NCHW by a rank heuristic even for dense row-major data (and even
     * when the plugin forced ND -- it runs after parsing). These labels are
     * axis NAMING only; storage is contiguous, which is all the kernel assumes.
     * Genuinely non-dense storage (fractal NZ/ZN/C0xx) stays refused. */
    auto denseFmt = [](ge::Format f) {
        return f == ge::FORMAT_ND || f == ge::FORMAT_NCHW || f == ge::FORMAT_NHWC ||
               f == ge::FORMAT_NCDHW || f == ge::FORMAT_NDHWC;
    };
    {
        const auto* d0 = context->GetInputDesc(0);
        const auto* d1 = context->GetInputDesc(1);
        OP_CHECK_IF(d0 == nullptr || d1 == nullptr,
                    OP_LOGE(context->GetNodeName(), "[BlockLstm] input descriptors missing"),
                    return ge::GRAPH_FAILED);
        const ge::DataType DT = d1->GetDataType();
        OP_CHECK_IF(DT != ge::DT_FLOAT && DT != ge::DT_FLOAT16,
                    OP_LOGE(context->GetNodeName(),
                            "[BlockLstm] x dtype must be float32 or float16, got dtype(%d)",
                            (int)DT),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(d0->GetDataType() != ge::DT_INT64,
                    OP_LOGE(context->GetNodeName(),
                            "[BlockLstm] seq_len_max dtype must be int64, got dtype(%d)",
                            (int)d0->GetDataType()),
                    return ge::GRAPH_FAILED);
        /* input roles: (index, rank, dim0name) -- dimension VALUES are checked
         * against x's T/B/I and cs_prev's H below. */
        const int64_t iT = xs->GetStorageShape().GetDim(0);
        const int64_t iB = xs->GetStorageShape().GetDim(1);
        const int64_t iI = xs->GetStorageShape().GetDim(2);
        const int64_t iH = cs->GetStorageShape().GetDim(1);
        for (uint32_t i = 1; i < 9; ++i) {
            const auto* d = context->GetInputDesc(i);
            const auto* s = context->GetInputShape(i);
            OP_CHECK_IF(d == nullptr || s == nullptr,
                        OP_LOGE(context->GetNodeName(),
                                "[BlockLstm] input %u descriptor / shape is missing", i),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(d->GetDataType() != DT,
                        OP_LOGE(context->GetNodeName(),
                                "[BlockLstm] input %u dtype(%d) must share x's dtype(%d)",
                                i, (int)d->GetDataType(), (int)DT),
                        return ge::GRAPH_FAILED);
            const bool rankSmall = (i == 0) || (i >= 5);   /* seq/wci/wcf/wco/b: rank <= 1 */
            const bool fmtOk = rankSmall
                ? (d->GetFormat().GetStorageFormat() == ge::FORMAT_ND)
                : denseFmt(d->GetFormat().GetStorageFormat());
            OP_CHECK_IF(!fmtOk,
                        OP_LOGE(context->GetNodeName(),
                                "[BlockLstm] input %u format(%d) is not dense-contiguous",
                                i, static_cast<int>(d->GetFormat().GetStorageFormat())),
                        return ge::GRAPH_FAILED);
            const auto dims = s->GetStorageShape();
            const uint32_t r = dims.GetDimNum();
            if (i == 2) {                       /* cs_prev [B, H]: dim0 must match B
                                                 * (review TK-7 2026-09-15: only rank was
                                                 * checked before; B' < B reads GM OOB in
                                                 * the kernel, B' > B silently accepted). */
                OP_CHECK_IF(r != 2 || dims.GetDim(0) != iB,
                            OP_LOGE(context->GetNodeName(),
                                    "[BlockLstm] cs_prev must be [B, H] = [%ld, %ld], got rank(%u) "
                                    "dim0(%ld)",
                                    (long)iB, (long)iH, r, (long)dims.GetDim(0)),
                            return ge::GRAPH_FAILED);
            } else if (i == 3) {                /* h_prev [B, H] */
                OP_CHECK_IF(r != 2 || dims.GetDim(0) != iB || dims.GetDim(1) != iH,
                            OP_LOGE(context->GetNodeName(),
                                    "[BlockLstm] h_prev must be [B, H] = [%ld, %ld], got rank(%u) "
                                    "[%ld, %ld]",
                                    (long)iB, (long)iH, r, (long)dims.GetDim(0),
                                    (r >= 2 ? (long)dims.GetDim(1) : -1L)),
                            return ge::GRAPH_FAILED);
            } else if (i == 5 || i == 6 || i == 7) {   /* wci/wcf/wco [H] */
                OP_CHECK_IF(r != 1 || dims.GetDim(0) != iH,
                            OP_LOGE(context->GetNodeName(),
                                    "[BlockLstm] peephole weight must be [H] = [%ld], got rank(%u) "
                                    "dim0(%ld)",
                                    (long)iH, r, (long)dims.GetDim(0)),
                            return ge::GRAPH_FAILED);
            } else if (i == 8) {                /* b [4H] */
                OP_CHECK_IF(r != 1 || dims.GetDim(0) != fwd::GATES * iH,
                            OP_LOGE(context->GetNodeName(),
                                    "[BlockLstm] b must be [4H] = [%ld], got rank(%u) dim0(%ld)",
                                    (long)(fwd::GATES * iH), r, (long)dims.GetDim(0)),
                            return ge::GRAPH_FAILED);
            }
        }
        /* Zero extents are already refused above (T/B/I/H == 0). All the remaining
         * operand dims (h_prev/w/wci/wcf/wco/b) are non-zero whenever I/H > 0, so no
         * further zero-extent sweep is needed here. */
        for (uint32_t o = 0; o < 7; ++o) {
            const auto* od = context->GetOutputDesc(o);
            const auto* os = context->GetOutputShape(o);
            OP_CHECK_IF(od == nullptr || os == nullptr,
                        OP_LOGE(context->GetNodeName(),
                                "[BlockLstm] output %u descriptor / shape is missing", o),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(od->GetDataType() != DT,
                        OP_LOGE(context->GetNodeName(),
                                "[BlockLstm] output %u dtype(%d) must share x's dtype(%d)", o,
                                (int)od->GetDataType(), (int)DT),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(!denseFmt(od->GetFormat().GetStorageFormat()),
                        OP_LOGE(context->GetNodeName(),
                                "[BlockLstm] output %u format(%d) is not dense-contiguous", o,
                                static_cast<int>(od->GetFormat().GetStorageFormat())),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(os->GetStorageShape().GetDimNum() != 3 ||
                            os->GetStorageShape().GetDim(0) != iT ||
                            os->GetStorageShape().GetDim(1) != iB ||
                            os->GetStorageShape().GetDim(2) != iH,
                        OP_LOGE(context->GetNodeName(),
                                "[BlockLstm] output %u must be [T, B, H] = [%ld, %ld, %ld], got "
                                "rank(%zu)",
                                o, (long)iT, (long)iB, (long)iH,
                                os->GetStorageShape().GetDimNum()),
                        return ge::GRAPH_FAILED);
        }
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
                OP_LOGE(context->GetNodeName(), "[BlockLstm] gate_order must be 'icfo' or 'ifco'");
                return ge::GRAPH_FAILED;
            }
        }
    }

    uint32_t seqLenMax = T;
    const gert::Tensor* slm = context->GetInputTensor(0);
    if (slm != nullptr && slm->GetShapeSize() >= 1) {
        const int64_t* p = slm->GetData<int64_t>();
        if (p != nullptr) {
            OP_CHECK_IF(*p < 0 || *p > static_cast<int64_t>(T),
                        OP_LOGE(context->GetNodeName(),
                                "[BlockLstm] seq_len_max out of range (must be 0 <= seq_len_max "
                                "<= T=%u), got %ld", T, (long)*p),
                        return ge::GRAPH_FAILED);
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

    /* Phase-0 restage staging budget (review CS-3.2, 2026-09-15): PadInputsToWs
     * stages x/w/b rows in a UB region whose peak (odd-I/w-reorder path, three
     * aligned sub-regions + a w row block) reaches ~16*padH + 48 elements.
     * Beyond the per-AIV CAP_UB that is a silent over-write, so refuse up front.
     * fp32 trips near padH > ~3.9K, fp16 near ~7.9K -- far past every realistic
     * LSTM hidden size. */
    OP_CHECK_IF((16ULL * static_cast<uint64_t>(padH) + 48ULL) * dtypeSize > ch::CAP_UB,
                OP_LOGE(context->GetNodeName(),
                        "[BlockLstm] phase-0 staging exceeds the per-AIV UB capacity "
                        "(padH=%u, dtypeSize=%u)", padH, dtypeSize),
                return ge::GRAPH_FAILED);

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

    uint32_t mBlk = fwd::PickRowsPerBlock(B, blv2::MAX_CLUSTERS);
    OP_CHECK_IF(mBlk == 0 || B % mBlk != 0,
                OP_LOGE(context->GetNodeName(),
                        "[BlockLstm] no rows-per-cluster that divides B exactly, B=%u", B),
                return ge::GRAPH_FAILED);
    /* ⚠ RESIDENT 32-BLOCK HANG (OQ-4, rnn-paradigm skill): 32-block MIX
     * configs hang intermittently on real 950 silicon -- cross-kernel,
     * undetermined, workaround "cap the core count at ~16". Measured here:
     * (T=2,B=64,I=96,H=32) resident, blockDim=32, fp16 AND fp32, peep on/off,
     * all 5 variants stall (task never completes, 1800s proc-timeout);
     * blockDim<=13 all clean; the SLAB path at 32 blocks is validated
     * (B=16384, H>=256, 2026-09-05), so only the resident pick is capped:
     * prefer a <=16-block split whenever it keeps the resident loop, else
     * keep the original pick (wave/slab rides the proven 32-block configs). */
    {
        uint32_t tChunk16 = 0, kChunk16 = 0;
        uint32_t mWave16 = 0, ktA16 = 0, ntA16 = 0;
        uint32_t rc16 = 0, hs16 = 0, ktB16 = 0;
        const uint32_t mBlk16 = fwd::PickRowsPerBlock(B, 16);
        /* 2026-09-16: the cap now covers the wave/slab paths too. Measured:
         * B=256/H=257/fp16 picks mBlk=8/blockDim=32 on the SLAB path and hangs
         * on device (AIC 100% spin, 300s+); B=8 (blockDim=4) passes and the only
         * "validated 32-block slab" record is B=16384/mBlk=512 -- small-mBlk
         * 32-block slabs were never exercised. Switch to a <=16-block split
         * whenever EITHER the resident pickers OR the wave/slab pickers accept
         * the 16-block row count. */
        if (mBlk16 >= 2 && B % mBlk16 == 0 &&
            ((blv2::RecurrenceFits(B, padH, T, mBlk16, dtypeSize) &&
              blv2::PickProjTiling(mBlk16, padI, padH, T, &tChunk16, &kChunk16, dtypeSize)) ||
             (blv2::PickProjWave(mBlk16, padI, padH, dtypeSize, &mWave16, &ktA16, &ntA16) &&
              blv2::PickRecurWave(mBlk16, padH, dtypeSize, &rc16, &hs16, &ktB16)))) {
            mBlk = mBlk16;
        }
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
        OP_CHECK_IF(!blv2::PickProjWave(mBlk, padI, padH, dtypeSize, &mWave, &ktA, &ntA),
                    OP_LOGE(context->GetNodeName(), "[BlockLstm] no Phase A wave tiling fits on chip"),
                    return ge::GRAPH_FAILED);
        uint32_t rowChunk = 0, hSlab = 0, ktB = 0;
        OP_CHECK_IF(!blv2::PickRecurWave(mBlk, padH, dtypeSize, &rowChunk, &hSlab, &ktB),
                    OP_LOGE(context->GetNodeName(), "[BlockLstm] no Phase B chunk/slab tiling fits on chip"),
                    return ge::GRAPH_FAILED);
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
            /* v1.2: hSlabB comes straight from the picker (its own budget gates --
             * L0C's 4*[m,hs] tiles, UB's slab planes, L1's A+B slots). The old 128
             * clamp and the NS-INTERACTION slab refusal were laws of the
             * L1-feedback loop, which no longer exists: A streams from the hAll WS
             * plane (the grad kernel's template) and every slab carries through GM. */
            td->hSlabB = hSlab;
            td->kTileB = ktB;
        }
        /* ⚠ The v1.1 "NS-INTERACTION / WAVE GUARD" is GONE. It refused r0>=2 wave
         * splits with ns>=2 or ntA>32 as a "measured AIC trap" (2026-09-03); every
         * shape it refused was re-validated clean after the real bugs of that era
         * (the scatter's 48*H-byte UB staging overflow and the u32 workspace
         * envelope) were fixed -- B=16384 with H=256/512/1024/3584 all PASS
         * 100%x7 (2026-09-05). */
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
     *     118x the remote fp32-accumulate third party; with fp32 igates the same points
     *      carry only output-quantization error). Same convention as bidirection_lstm,
     *      whose fp16 kernel also keeps gate workspaces GlobalTensor<float>.
     * ⚠ v1.2: `off` is u64 -- a u32 accumulator wrapped at H=16384 (padW alone is
     *      4.30GB there) and TTK then allocated the wrapped ~24MB while the kernel
     *      wrote at the real multi-GB offsets (measured NO_OUTPUT at B=2/H=16384).
     *      The off FIELDS are u64 too, so the only remaining bound is the device
     *      HBM (reported as an allocation failure, not a silent wrap). */
    uint64_t off = 0;
    td->offPadX = off;   off += static_cast<uint64_t>(T) * B * padI * dtypeSize;
    /* ⚠ v1.2: the padW / padB regions are only RESERVED when the direct flags can't
     * serve the aligned operand. Under wDirect the kernel reads the user w straight
     * (and never touches padWGM), so reserving the padded copy would waste ~4.30GB
     * at H=16384 -- and push the u32 offset fields past 2^32 for a shape the
     * competitor serves trivially. Conditional allocation keeps aligned big-H in
     * the u32 envelope; odd shapes (which need the pad) are far below the cap. */
    td->offPadW = off;
    if (!td->wDirect) { off += (static_cast<uint64_t>(padI) + padH) * fwd::GATES * padH * dtypeSize; }
    td->offPadB = off;
    if (!td->bDirect) { off += static_cast<uint64_t>(fwd::GATES) * padH * dtypeSize; }
    td->offIgates = off; off += static_cast<uint64_t>(T) * B * fwd::GATES * padH * 4;
    td->offHAll   = off; off += (static_cast<uint64_t>(T) + 1) * B * padH * dtypeSize;
    /* ⚠ cAll carry plane is ALWAYS fp32 (fp16 case included): the cell state is
     * stored/reloaded once per timestep on the VECTOR side only, and a fp16
     * round-trip there injects 2x 2^-11 relative error per step that compounds
     * into cs/co/h (measured: fp16 T=3 h-plane mere 4.01 vs third-party 1.79 --
     * ratio 2.24 over the 2.0 line; the cube never reads cAll so an fp32 plane
     * costs only workspace, not a mixed-dtype mmad). The scatter casts once at
     * the output boundary, identical to today's final quantization. */
    td->offCAll   = off; off += (static_cast<uint64_t>(T) + 1) * B * padH * 4;
    td->offStore  = off; off += static_cast<uint64_t>(T) * B * fwd::GATES * padH * dtypeSize;
    td->offCo     = off; off += (static_cast<uint64_t>(T) + 1) * B * padH * dtypeSize;

    /* v1.2: fields are u64 now -- the only real bound left is the device HBM, which
     * the runtime reports as an allocation failure, not a silent wrap. */

    context->SetBlockDim(td->blockDim);
    (void)context->SetScheduleMode(1U);
    size_t sysWs = 16UL * 1024 * 1024;
    if (context->GetPlatformInfo() != nullptr) {
        auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        sysWs = static_cast<size_t>(plat.GetLibApiWorkSpaceSize());
    }
    size_t* wsSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(wsSizes == nullptr,
                OP_LOGE(context->GetNodeName(),
                        "[BlockLstm] the tiling context returned no workspace slot"),
                return ge::GRAPH_FAILED);
    wsSizes[0] = sysWs + static_cast<size_t>(off);

    /* v1.2 storage guard: a genuine memory overrun must be reported HERE, not left
     * to a silent/misleading failure at allocation time. The requested workspace is
     * checked against the device's HBM capacity; inputs + outputs + the framework's
     * own buffers share the same memory, so the guard refuses well before a real
     * allocation would fail. (The platform HBM figure is the per-slice capacity the
     * tiling thread can see without a device context.) */
    {
        uint64_t hbmBytes = 0;
        if (context->GetPlatformInfo() != nullptr) {
            auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
            plat.GetCoreMemSize(platform_ascendc::CoreMemType::HBM, hbmBytes);
        }
        const uint64_t want = wsSizes[0] + static_cast<uint64_t>(T) * B * I * dtypeSize +
                              static_cast<uint64_t>(I + H) * fwd::GATES * H * dtypeSize +
                              static_cast<uint64_t>(fwd::GATES * H * dtypeSize + 7ull * T * B * H * dtypeSize);
        OP_CHECK_IF(hbmBytes > 0 && want > hbmBytes,
                    OP_LOGE(context->GetNodeName(),
                            "[BlockLstm] workspace + operands exceed the device HBM capacity "
                            "(want=%llu, hbm=%llu)",
                            (unsigned long long)want, (unsigned long long)hbmBytes),
                    return ge::GRAPH_FAILED);
    }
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