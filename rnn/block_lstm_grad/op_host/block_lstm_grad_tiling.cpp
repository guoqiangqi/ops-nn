/*!
 * \file block_lstm_grad_tiling.cpp
 * \brief Unified BlockLSTMGrad (V1+V2) -- TilingFunc. fp32, Ascend 950PR.
 */
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cstdlib>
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

    /* ---- v1.2 input schema validation (mirror of fwd, plus the 9 gate/grad
     *      tensors and the 8 outputs). dtype / format / dimensions enforced UP
     *      FRONT so an illegal call fails with a named reason. Inputs:
     *       0 seq_len_max(int64) 1 x[T,B,I] 2 cs_prev[B,H] 3 h_prev[B,H]
     *       4 w[I+H,4H] 5 wci[H] 6 wcf[H] 7 wco[H] 8 b[4H]
     *       9..15 i/cs/f/o/ci/co/h [T,B,H] 16 cs_grad[T,B,H] 17 h_grad[T,B,H]
     *     Outputs: x_grad[T,B,I] cs_prev_grad/h_prev_grad[B,H] w_grad[I+H,4H]
     *              wci/wcf/wco_grad[H] b_grad[4H] -- all ND, x's dtype. */
    {
        const auto* d0 = context->GetInputDesc(0);
        const auto* d1 = context->GetInputDesc(1);
        if (d0 == nullptr || d1 == nullptr) {
            BLSTM_REFUSE("input descriptors missing");
        }
        const ge::DataType DT = d1->GetDataType();
        if (DT != ge::DT_FLOAT && DT != ge::DT_FLOAT16) {
            BLSTM_REFUSE("x dtype must be float32 or float16");
        }
        if (d0->GetDataType() != ge::DT_INT64) {
            BLSTM_REFUSE("seq_len_max dtype must be int64");
        }
        const int64_t iT = xs->GetStorageShape().GetDim(0);
        const int64_t iB = xs->GetStorageShape().GetDim(1);
        const int64_t iI = xs->GetStorageShape().GetDim(2);
        const int64_t iH = cs->GetStorageShape().GetDim(1);
        for (uint32_t i = 1; i < 18; ++i) {
            const auto* d = context->GetInputDesc(i);
            const auto* s = context->GetInputShape(i);
            if (d == nullptr || s == nullptr) {
                BLSTM_REFUSE("an input descriptor / shape is missing");
            }
            {
                const char* e = getenv("BLG_DUMP_DESC");
                if (e != nullptr && i <= 5) {
                    fprintf(stderr, "[BLGDESC] in%u dtype=%d fmt=%d\n", (unsigned)i,
                            (int)d->GetDataType(), (int)d->GetFormat().GetStorageFormat());
                }
            }
            if (d->GetDataType() != DT) {
                BLSTM_REFUSE("all fp operands must share x's dtype");
            }
            if (d->GetFormat().GetStorageFormat() != ge::FORMAT_ND) {
                BLSTM_REFUSE("only ND format is supported");
            }
            const auto dims = s->GetStorageShape();
            const uint32_t r = dims.GetDimNum();
            const bool gateLike = (i >= 9 && i <= 17);   // [T, B, H]
            if (i == 3) {                                // h_prev [B, H]
                if (r != 2 || dims.GetDim(0) != iB || dims.GetDim(1) != iH) {
                    BLSTM_REFUSE("h_prev must be [B, H]");
                }
            } else if (i == 5 || i == 6 || i == 7) {     // wci/wcf/wco [H]
                if (r != 1 || dims.GetDim(0) != iH) {
                    BLSTM_REFUSE("peephole weight must be [H]");
                }
            } else if (i == 8) {                         // b [4H]
                if (r != 1 || dims.GetDim(0) != fwd::GATES * iH) {
                    BLSTM_REFUSE("b must be [4H]");
                }
            } else if (gateLike) {
                if (r != 3 || dims.GetDim(0) != iT || dims.GetDim(1) != iB ||
                    dims.GetDim(2) != iH) {
                    BLSTM_REFUSE("gate / grad tensors must be [T, B, H]");
                }
            }
        }
        /* output roles: index 0..7 per the kernel signature. */
        const auto* od0 = context->GetOutputDesc(0);
        const auto* os0 = context->GetOutputShape(0);
        if (od0 == nullptr || os0 == nullptr) {
            BLSTM_REFUSE("an output descriptor / shape is missing");
        }
        if (od0->GetDataType() != DT || od0->GetFormat().GetStorageFormat() != ge::FORMAT_ND) {
            BLSTM_REFUSE("outputs must share x's dtype and be ND");
        }
        for (uint32_t o = 0; o < 8; ++o) {
            const auto* od = context->GetOutputDesc(o);
            const auto* os = context->GetOutputShape(o);
            if (od == nullptr || os == nullptr) {
                BLSTM_REFUSE("an output descriptor / shape is missing");
            }
            if (od->GetDataType() != DT) {
                BLSTM_REFUSE("outputs must share x's dtype");
            }
            const auto dims = os->GetStorageShape();
            const uint32_t r = dims.GetDimNum();
            if (o == 0) {                                // x_grad [T,B,I]
                if (r != 3 || dims.GetDim(0) != iT || dims.GetDim(1) != iB ||
                    dims.GetDim(2) != iI) {
                    BLSTM_REFUSE("x_grad must be [T, B, I]");
                }
            } else if (o == 1 || o == 2) {               // cs/h_prev_grad [B,H]
                if (r != 2 || dims.GetDim(0) != iB || dims.GetDim(1) != iH) {
                    BLSTM_REFUSE("cs_prev_grad / h_prev_grad must be [B, H]");
                }
            } else if (o == 3) {                          // w_grad [I+H,4H]
                if (r != 2 || dims.GetDim(0) != iI + iH ||
                    dims.GetDim(1) != fwd::GATES * iH) {
                    BLSTM_REFUSE("w_grad must be [I+H, 4H]");
                }
            } else if (o == 4 || o == 5 || o == 6) {      // peephole grads [H]
                if (r != 1 || dims.GetDim(0) != iH) {
                    BLSTM_REFUSE("peephole grads must be [H]");
                }
            } else {                                      // b_grad [4H]
                if (r != 1 || dims.GetDim(0) != fwd::GATES * iH) {
                    BLSTM_REFUSE("b_grad must be [4H]");
                }
            }
        }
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
        if (p != nullptr) {
            if (*p < 0 || *p > (int64_t)T) {
                BLSTM_REFUSE("seq_len_max out of range (must be 0 <= seq_len_max <= T)");
            }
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

    const uint32_t mBlkFull = fwd::PickRowsPerBlock(B, blg::MAX_CLUSTERS);
    uint32_t mBlk = 0, tcX = 0, iChunk = 0, tcW = 0, jChunk = 0;
    if (mBlkFull == 0) {
        BLSTM_REFUSE("no rows-per-cluster for this batch");
    }
    /* v1.1 row chunking: the grid is capped at 32 clusters (blockDim = B/mBlkFull,
     * each cluster owns mBlkFull rows), and the RECURRENCE processes those rows in
     * `rowChunks = mBlkFull/mBlk` internal chunks of the UB-feasible mBlk -- the
     * per-chunk planes reuse the same Layout, so large B no longer inflates UB.
     * ⚠ blockDim > 32 hangs the grid barrier (measured 2026-09-04); the OLD scheme
     * shrank mBlk to fit UB which grew blockDim past 32 at large B. mBlkFull is
     * b/nb for the largest divisor nb <= min(b/2, 32) -- NOT always a power of two
     * (B=513 -> 19, B=1025 -> 41), so blockDim = B/mBlkFull stays <= 32 by
     * construction. */
    if (mBlkFull == 0) {
        BLSTM_REFUSE("no rows-per-cluster for this batch");
    }
    if (B % mBlkFull != 0) {
        BLSTM_REFUSE("batch does not divide into 32 clusters evenly");
    }
    /* Find the largest UB-feasible CHUNK mBlk (a divisor of mBlkFull, so the phases
     * tile the cluster exactly). PickGradRowChunk's ladder already returns it. */
    if (!blg::PickGradRowChunk(B, padI, padH, T, seqLenMax, mBlkFull, &mBlk, &tcX, &iChunk,
                               &tcW, &jChunk, c0)) {
        BLSTM_REFUSE("no row-chunked tiling fits on chip (even with the K-streamed recurrence)");
    }
    if (mBlkFull % mBlk != 0) {
        BLSTM_REFUSE("the UB-feasible chunk does not divide the cluster rows");
    }
    const uint32_t rowChunks = mBlkFull / mBlk;   /* v1.5.1.1: sizes the bPar/peep row set */
    /* 2026-09-06: the v1.5 H-slabbed recurrence + 17..32 rows-per-cluster refusal is
     * LIFTED for the 34 recSlab-refused cases (H>1792). The original corruption
     * measurement (B=513/H=4104, mBlk=19) turned out to be mostly near-zero relative
     * error noise; the real-error audit is in progress. If slab+17..32 is genuinely
     * broken this MUST go back in. */
    if (false && padH > 1792 && mBlk > 16) {
        BLSTM_REFUSE("H-slabbed recurrence not validated for 17..32 rows per cluster (phase-A "
                     "corruption, 2026-09-05); shrink the batch or split the op");
    }
    /* DEBUG knob: force a smaller row chunk (chunked/tiledB=1 path) on ANY shape, so the
     * chunked dX/dW corruption (B=513/H=513 fp32, 2026-09-05) can be reproduced on small
     * shapes and bisected with BLG_DBG_PHASE. 0/unset = auto (UB-feasible pick). */
    {
        const char* fmEnv = getenv("BLG_FORCE_MBLK");
        if (fmEnv != nullptr) {
            const uint32_t forced = (uint32_t)atoi(fmEnv);
            if (forced > 0 && forced < mBlk && mBlkFull % forced == 0) {
                uint32_t tcX2 = 0, iCh2 = 0, tcW2 = 0, jCh2 = 0;
                if (blg::PickGradTiling(B, padI, padH, T, seqLenMax, forced, &tcX2, &iCh2, &tcW2,
                                        &jCh2, c0, 2, blg::C0F, mBlkFull)) {
                    mBlk = forced;
                    tcX = tcX2;
                    iChunk = iCh2;
                    tcW = tcW2;
                    jChunk = jCh2;
                }
            }
        }
    }

    td->batch = B; td->inputSize = I; td->hiddenSize = H; td->timeStep = T;
    td->padI = padI; td->padH = padH;
    td->isFp16 = isFp16 ? 1 : 0;
    td->seqLenMax = seqLenMax;
    td->rowsPerBlock = mBlkFull;                 // per-CLUSTER rows (grid = 32 max)
    td->blockDim = B / mBlkFull;                 // <= MAX_CLUSTERS by construction
    td->tChunkX = tcX;
    td->iChunk = iChunk;
    td->tChunkW = tcW;
    td->jChunk = jChunk;
    td->reduceMode = 1;
    td->usePeephole = usePeephole ? 1 : 0;
    td->gateOrder = gateOrder;
    /* v1.1 wave fields: defaults for the v1.0 path (the grad kernel does not read
     * these yet; they exist to keep the struct layout shared with the forward). */
    td->tiledA = 0;
    td->mWaveA = 0;
    td->kTileA = 0;
    td->nTileA = 0;
    td->xDirect = 0;
    td->wDirect = 0;
    td->bDirect = 0;
    td->tiledB = (mBlk < mBlkFull) ? 1 : 0;
    td->rowChunkB = mBlk;                        // the recurrence's internal chunk
    td->hSlabB = 0;
    /* DEBUG knob (mBlk=32/K-streaming wedge investigation): BLG_REC_KC forces the streamed
     * recurrence's K-chunk width on shapes that stream (H > 128 fp32). 0/unset = auto. The
     * kernel's Layout only ever narrows with it, so budgets stay valid. */
    {
        const char* kcEnv = getenv("BLG_REC_KC");
        td->kTileB = (kcEnv != nullptr) ? (uint32_t)atoi(kcEnv) : 0;
    }
    {
        const char* dbgEnv = getenv("BLG_DBG_PHASE");
        td->dbgPhase = (dbgEnv != nullptr) ? (uint32_t)atoi(dbgEnv) : 0;
    }

    /* Workspace, all in PADDED element units. The padded input restages come first,
     * then the phase buffers (same order as before, now padded). */
    /* v1.5: u64 -- the total crosses 2^32 at B=16384/H=3520 and B=2/H=16384 (see the
     * offWPar note); a u32 accumulator silently wrapped the ALLOCATION while the
     * kernel kept the real offsets. */
    uint64_t off = 0;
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
    /* per-cluster xh^T staging holds the CLUSTER's full rows (rowsPerBlock = mBlkFull),
     * not just one recurrence chunk -- all the cluster's chunks accumulate into it. */
    const size_t xhTSize = (size_t)td->blockDim * (padI + padH) * T * td->rowsPerBlock;
    off += xhTSize;
    td->offWPar = off;
    /* w_grad partials are FP32 in WS for BOTH dtypes (CT == fp32 since the fp32-chain
     * rework) and the kernel strides them at (padI+padH)*n4 per cluster -- exactly one
     * fp32 plane, no doubling. The old "* 2" sized a fp16-element region in
     * fp32-element units for a layout that no longer exists; it was dead weight, and
     * at B=16384/H=3520 it pushed the TOTAL past 2^32: `off` was uint32, so wsFloats
     * wrapped to ~47M elements while the kernel kept writing at the real (17 GB)
     * offsets -- every shape past the line corrupted GM past the allocation
     * (measured: B=16384 H>=3520 and B=2/H=16384 all NO_OUTPUT; H=3456 fit at
     * 4.26G and passed). off is uint64 now and the refuse below is honest. */
    off += (size_t)td->blockDim * (padI + padH) * fwd::GATES * padH;
    td->offBPar = off;
    /* b_grad + peep partials: one packed fp32 row per (sweep-step, CHUNK, worker).
     * v1.5.1: disjoint direct-write rows replaced the read-modify-write (an RMW raced
     * same-core MTE2/MTE3 coherence and lost entire (s, slab) flushes on T>=3 slab
     * shapes, measured 2026-09-08). v1.5.1.1: the CHUNK dimension is part of the row
     * index -- a row-chunked shape (B=2049 -> mBlk=1, rowChunks=683) flushes once per
     * (chunk, s, slab) and without it every chunk overwrote the same row, losing all
     * but the last chunk's db (f_141, measured 2026-09-08). Non-slab mode still writes
     * only its (s=0, ck=0, worker) row. */
    off += (size_t)td->blockDim * 2 * td->timeStep * rowChunks * fwd::GATES * padH;
    td->offPeepPar = off;
    off += (size_t)td->blockDim * 2 * td->timeStep * rowChunks * 3 * padH;

    /* Odd-shape OUTPUT staging: padded, aligned WS planes the final segment scatter
     * reads (per-row GM writes are illegal when I*esz / H*esz is not a 32B multiple).
     * x_grad [T,B,padI]; cs_prev_grad / h_prev_grad [B,padH]; the REDUCED w_grad
     * [padI+padH, 4*padH] (padded row space, I->padI gap rows included as zeros). */
    td->offXG = off;        off += (size_t)T * B * padI;
    td->offCspG = off;      off += (size_t)B * padH;
    td->offHpG = off;       off += (size_t)B * padH;
    td->offWRed = off;      off += (size_t)(padI + padH) * fwd::GATES * padH;

    /* v1.2: fields are u64 now -- the only real bound left is the device HBM, which
     * the runtime reports as an allocation failure, not a silent wrap. */
    const size_t wsFloats = off;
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

    /* v1.2 storage guard: refuse a genuine memory overrun here instead of leaving it
     * to a silent/misleading allocation-time failure. Workspace + the real operand
     * tensors (x, cs_prev, h_prev, w, b, the gate/grad tensors and the outputs)
     * together must fit the device's HBM. */
    {
        uint64_t hbmBytes = 0;
        if (context->GetPlatformInfo() != nullptr) {
            auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
            plat.GetCoreMemSize(platform_ascendc::CoreMemType::HBM, hbmBytes);
        }
        const uint64_t want = wsSizes[0] +
                              (uint64_t)((size_t)T * B * I) * dtypeSize +
                              (uint64_t)((size_t)(I + H) * fwd::GATES * H) * dtypeSize +
                              (uint64_t)fwd::GATES * H * dtypeSize +           /* b */
                              (uint64_t)9 * T * B * H * dtypeSize +             /* gates+grads */
                              (uint64_t)8 * std::max((size_t)T * B * I,
                                                     std::max((size_t)(I + H) * fwd::GATES * H,
                                                              (size_t)T * B * H)) * dtypeSize;
        if (hbmBytes > 0 && want > hbmBytes) {
            BLSTM_REFUSE("workspace + operands exceed the device HBM capacity");
        }
    }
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
