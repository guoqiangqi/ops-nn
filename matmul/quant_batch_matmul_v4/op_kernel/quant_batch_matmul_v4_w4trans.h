/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd
 * In-kernel ND -> I4ZN weight pre-arrangement for 310P (V200).
 *
 * Replaces the host-side (Python) I4ZN pre-arrangement: x2 arrives as plain ND
 * int4 [K, N] and is converted inside the kernel into the L0B ZN-fractal
 * geometry that QuantBatchMatmulV4MsdV200 expects, staged through a GM
 * workspace region. MMCompute then reads the workspace exactly like it read
 * the host-pre-arranged I4ZN buffer (identical layout contract), so the cube
 * path is untouched.
 *
 * Layouts:
 *   ND   (row-major, little-endian nibbles):
 *     row k, byte j = lo:W[k,2j], hi:W[k,2j+1]        (N/2 bytes per row)
 *   I4ZN (L0B ZN fractal geometry, K0=64 x N0=16, 512B per fractal):
 *     fractal(kf, ng) at byte (kf*NG + ng)*512, KF=K/64, NG=N/16
 *     inner [16 N-rows][32 k-bytes], byte(n16, kb) =
 *       lo:W[64kf+2kb, 16ng+n16], hi:W[64kf+2kb+1, 16ng+n16]
 *
 * 310P constraints honoured (see docs/ND2ZN_int4_fractal_unsupported_archive.md):
 *   - MTE only moves 32B-aligned blocks (blockLen=1 pattern; blockLen>8
 *     truncates to 256B), so the per-nibble gather cannot be a DMA op;
 *   - no vector ShiftLeft/ShiftRight on V200 (nibble extraction goes through
 *     half-domain multiply tricks, see below); no int8 And/Duplicate;
 *   - scalar int32 GetValue/SetValue on UB works (GetValue<int8_t> is broken);
 *   - MTE2 -> scalar/vector visibility requires PipeBarrier<PIPE_MTE2> +
 *     PipeBarrier<PIPE_ALL> (event-flag MTE2_S variant hung: 507014).
 *
 * Per-core private copies (IMPORTANT): each core converts only the ng windows
 * it will itself consume (mirroring the main op's block->core mapping) into
 * its OWN zn region (znOffset + coreIdx*znBytes); the cube path reads its own
 * copy. On-device bisection showed cross-core MTE2 (GM->L1) reads of another
 * core's MTE3-written workspace data return stale bytes — scalar GM reads of
 * the same addresses see correct data. Writer == reader removes the dependency
 * on cross-core MTE visibility; the ownership split additionally cuts the
 * per-core work from a full copy to its consumer share (~coreNum-fold).
 *
 * Two transpose engines:
 *   - W4T_VECTOR (default): vgather-based vector pipeline per 32B word column
 *     of the window: int32 column gather -> And(0x0F0F)+Cast (lo nibble values)
 *     / Cast+Muls(1/16)+Adds(-0.46875)+Cast (hi nibble values, half-domain
 *     floor per x1-preprocess trick) -> half-domain signed fix for lo
 *     (t-16*floor(t/8) keeps the low nibble bits inside int4 range) ->
 *     stride-4 half gathers build per-n columns by k -> Cast(half->int4b_t)
 *     auto-packs consecutive k pairs (lo = even k). Offset tables are built
 *     once per core and reused by every window.
 *   - scalar fallback (W4T_VECTOR=0): pure int32 GetValue/SetValue bit moves.
 *
 * Strategy per 32B n-window (64 k-rows x 32B = 4 adjacent ng-fractals):
 *   MTE2 strided row load -> transpose (vector or scalar) -> MTE3 512B
 *   fractals to the per-core zn region.
 */
#ifndef QUANT_BATCH_MATMUL_V4_W4TRANS_H
#define QUANT_BATCH_MATMUL_V4_W4TRANS_H


#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "quant_batch_matmul_v4_tiling_data.h"

using namespace AscendC;

#ifndef W4T_VECTOR
#define W4T_VECTOR 1
#endif

/* window = 64 k-rows x 32 bytes (4 adjacent n-fractals) */
constexpr uint32_t W4T_WINDOW_ROWS = 64;
constexpr uint32_t W4T_WINDOW_BYTES = 32;
constexpr uint32_t W4T_FRACTAL_BYTES = 512;
constexpr uint32_t W4T_N_IN_FRACTAL = 16;

class QuantBatchMatmulV4W4TransPre {
public:
    __aicore__ inline QuantBatchMatmulV4W4TransPre() {};

    /* x2: ND int4 [K,N] GM; workSpace: user workspace GM base;
     * znOffset: byte offset of the per-core I4ZN region array inside
     * workSpace (computed by the caller/tiling as parallNum*coreNum*baseM*
     * baseN*sizeof(int16_t); each core adds coreIdx * K*N/2 itself). */
    __aicore__ inline void Init(GM_ADDR x2, GM_ADDR workSpace, uint64_t znOffset,
                                const QuantBatchMatmulV4MsdTilingData *tilingData, TPipe *tPipe);

    __aicore__ inline void Process();

private:
    /* convert one 64k x 32B window (4 fractals, kf/w identify it) */
    __aicore__ inline void ConvertWindow(uint32_t kf, uint32_t w);
#if W4T_VECTOR
    /* vector engine: transpose one int32 word column (8 n values x 64 k) */
    __aicore__ inline void ConvertWordColumn(const LocalTensor<int32_t> &win32,
                                             const LocalTensor<int8_t> &frac, uint32_t wc);
#endif

    GlobalTensor<int8_t> x2Global_;   /* ND int4 source (int8 byte view) */
    GlobalTensor<int8_t> znGlobal_;   /* per-core I4ZN region (int8 byte view) */

    TBuf<TPosition::VECCALC> winBuf_;   /* 64 x 32B source window */
    TBuf<TPosition::VECCALC> fracBuf_;  /* 4 x 512B fractals out */
#if W4T_VECTOR
    /* one-time vector pipeline resources */
    TBuf<TPosition::VECCALC> offWBuf_;   /* 8 x 64 uint32: gather offsets {8r+wc} */
    TBuf<TPosition::VECCALC> offHBuf_;   /* 4 x 64 uint32: gather offsets {4r+j} */
    TBuf<TPosition::VECCALC> maskBuf_;   /* 128 x int16 = 0x0F0F broadcast */
    TBuf<TPosition::VECCALC> xBuf_;      /* 64 x int32 gathered column */
    TBuf<TPosition::VECCALC> xmBuf_;     /* And dst (256B) */
    TBuf<TPosition::VECCALC> hloBuf_;    /* lo nibble values (256 half) */
    TBuf<TPosition::VECCALC> hhiBuf_;    /* hi nibble values (256 half) */
    TBuf<TPosition::VECCALC> gBuf_;      /* byte values (256 half) */
    TBuf<TPosition::VECCALC> t1hBuf_;    /* half staging (256 half) */
    TBuf<TPosition::VECCALC> t2hBuf_;    /* half staging (256 half) */
    TBuf<TPosition::VECCALC> t1i8Buf_;   /* int8 staging (256B) */
    TBuf<TPosition::VECCALC> hlosBuf_;   /* signed lo values (256 half) */
    TBuf<TPosition::VECCALC> colBuf_;    /* gathered lo column (64 half) */
    TBuf<TPosition::VECCALC> colHiBuf_;  /* gathered hi column (64 half) */
#endif

    uint32_t kSize_;
    uint32_t nSize_;
    uint32_t mSize_;
    uint32_t coreIdx_;
    uint32_t coreNum_;
    const TCubeTiling *matmulTiling_;
    TPipe *pipe_;
};

__aicore__ inline void QuantBatchMatmulV4W4TransPre::Init(GM_ADDR x2, GM_ADDR workSpace, uint64_t znOffset,
                                                          const QuantBatchMatmulV4MsdTilingData *tilingData,
                                                          TPipe *tPipe)
{
    x2Global_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x2));
    kSize_ = tilingData->kSize;
    nSize_ = tilingData->nSize;
    mSize_ = tilingData->mSize;
    coreIdx_ = GetBlockIdx();
    coreNum_ = tilingData->coreNum;
    matmulTiling_ = &(tilingData->matmulTiling);
    uint64_t znBytes = static_cast<uint64_t>(kSize_) * nSize_ / 2;
    znGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(workSpace) + znOffset +
                              static_cast<uint64_t>(coreIdx_) * znBytes);
    pipe_ = tPipe;
    pipe_->InitBuffer(winBuf_, W4T_WINDOW_ROWS * W4T_WINDOW_BYTES);
    pipe_->InitBuffer(fracBuf_, 4 * W4T_FRACTAL_BYTES);
#if W4T_VECTOR
    pipe_->InitBuffer(offWBuf_, 8 * 64 * sizeof(uint32_t));
    pipe_->InitBuffer(offHBuf_, 4 * 64 * sizeof(uint32_t));
    pipe_->InitBuffer(maskBuf_, 128 * sizeof(int16_t));
    pipe_->InitBuffer(xBuf_, 64 * sizeof(int32_t));
    pipe_->InitBuffer(xmBuf_, 256);
    pipe_->InitBuffer(hloBuf_, 256 * sizeof(half));
    pipe_->InitBuffer(hhiBuf_, 256 * sizeof(half));
    pipe_->InitBuffer(gBuf_, 256 * sizeof(half));
    pipe_->InitBuffer(t1hBuf_, 256 * sizeof(half));
    pipe_->InitBuffer(t2hBuf_, 256 * sizeof(half));
    pipe_->InitBuffer(t1i8Buf_, 256);
    pipe_->InitBuffer(hlosBuf_, 256 * sizeof(half));
    pipe_->InitBuffer(colBuf_, 64 * sizeof(half));
    pipe_->InitBuffer(colHiBuf_, 64 * sizeof(half));

    /* offset tables + lo-nibble mask, built once and reused forever.
     * int32 tables: X[k] = win32[k*8 + wc]; half tables: col[k] = H[k*4 + j].
     * S-pipe SetValue -> later V-pipe gather: S_V event sync (CreateVecIndex
     * pattern). */
    /* m200 vgather offset-table entries are in BYTES (verified on device:
     * entry 8r fetched src int32[2r]). Convert element indices to bytes. */
    LocalTensor<uint32_t> offW = offWBuf_.Get<uint32_t>();
    for (uint32_t wc = 0; wc < 8; wc++) {
        for (uint32_t r = 0; r < 64; r++) {
            offW.SetValue(wc * 64 + r, (r * 8 + wc) * sizeof(int32_t));
        }
    }
    LocalTensor<uint32_t> offH = offHBuf_.Get<uint32_t>();
    for (uint32_t j = 0; j < 4; j++) {
        for (uint32_t r = 0; r < 64; r++) {
            offH.SetValue(j * 64 + r, (r * 4 + j) * sizeof(half));
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Duplicate(maskBuf_.Get<int16_t>(), static_cast<int16_t>(0x0F0F), 128);
    PipeBarrier<PIPE_V>();
#endif
}

__aicore__ inline void QuantBatchMatmulV4W4TransPre::Process()
{
    /* Ownership split: mirror the main op's block->core mapping and convert
     * only the ng windows THIS core will consume (writer == reader still
     * holds; work and zn write traffic drop from full-copy to per-consumer
     * share, ~coreNum-fold for the common single-M case). */
    uint32_t kfNum = kSize_ / W4T_WINDOW_ROWS;          /* K % 64 == 0 (tiling) */
    uint32_t baseM = matmulTiling_->baseM;
    uint32_t baseN = matmulTiling_->baseN;
    uint32_t blockDimN = ops::CeilDiv(nSize_, baseN);
    uint32_t blockDimM = ops::CeilDiv(mSize_ * 2, baseM);
    uint32_t curCount = blockDimN * blockDimM;
    for (uint32_t curBlock = coreIdx_; curBlock < curCount; curBlock += coreNum_) {
        uint32_t nIdx = curBlock % blockDimN;           /* mIdx = curBlock / blockDimN, unused here */
        uint32_t curSingleN = baseN;
        if (nIdx == blockDimN - 1) {
            curSingleN = nSize_ - nIdx * baseN;
        }
        uint32_t wStart = nIdx * (baseN / 16) / 4;      /* ngStart/4: first window of this block */
        uint32_t wEnd = wStart + (curSingleN / 16) / 4; /* (ngStart+ngCount)/4 */
        for (uint32_t kf = 0; kf < kfNum; kf++) {
            for (uint32_t w = wStart; w < wEnd; w++) {
                ConvertWindow(kf, w);
            }
        }
    }
}

#if W4T_VECTOR
__aicore__ inline void QuantBatchMatmulV4W4TransPre::ConvertWordColumn(
    const LocalTensor<int32_t> &win32, const LocalTensor<int8_t> &frac, uint32_t wc)
{
    LocalTensor<uint32_t> offW = offWBuf_.Get<uint32_t>();
    LocalTensor<uint32_t> offH = offHBuf_.Get<uint32_t>();
    LocalTensor<int32_t> xCol = xBuf_.Get<int32_t>();
    LocalTensor<int16_t> x16 = xBuf_.Get<int16_t>();
    LocalTensor<int8_t> x8 = xBuf_.Get<int8_t>();
    LocalTensor<int16_t> xm16 = xmBuf_.Get<int16_t>();
    LocalTensor<int8_t> xm8 = xmBuf_.Get<int8_t>();
    LocalTensor<half> hlo = hloBuf_.Get<half>();
    LocalTensor<half> hhi = hhiBuf_.Get<half>();
    LocalTensor<half> g = gBuf_.Get<half>();
    LocalTensor<half> t1h = t1hBuf_.Get<half>();
    LocalTensor<half> t2h = t2hBuf_.Get<half>();
    LocalTensor<int8_t> t1i8 = t1i8Buf_.Get<int8_t>();
    LocalTensor<half> hlos = hlosBuf_.Get<half>();
    LocalTensor<half> colLo = colBuf_.Get<half>();
    LocalTensor<half> colHi = colHiBuf_.Get<half>();
    LocalTensor<int4b_t> fracI4 = frac.ReinterpretCast<int4b_t>();

    /* 1) column gather: X[k] = win32[k*8 + wc], k = 0..63 */
    Gather(xCol, win32, offW[wc * 64], 0, 64);
    PipeBarrier<PIPE_V>();

    /* 2) lo nibble values: And(0x0F0F) keeps each byte's low nibble in place,
     * then int8 view -> half gives per-byte values 0..15. */
    And(xm16, x16, maskBuf_.Get<int16_t>(), 128, 1, {1, 1, 1, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    Cast(hlo, xm8, RoundMode::CAST_NONE, 256);
    PipeBarrier<PIPE_V>();

    /* 3) hi nibble values: byte -> half (exact for -128..127), /16 with the
     * -0.46875 offset makes round-to-nearest behave as floor (x1-preprocess
     * verified trick); result is the arithmetic-shifted nibble in [-8,7]. */
    Cast(g, x8, RoundMode::CAST_NONE, 256);
    PipeBarrier<PIPE_V>();
    Muls(t1h, g, static_cast<half>(0.0625), 256);
    PipeBarrier<PIPE_V>();
    Adds(t2h, t1h, static_cast<half>(-0.46875), 256);
    PipeBarrier<PIPE_V>();
    Cast(t1i8, t2h, RoundMode::CAST_NONE, 256);
    PipeBarrier<PIPE_V>();
    Cast(hhi, t1i8, RoundMode::CAST_NONE, 256);
    PipeBarrier<PIPE_V>();

    /* 4) signed fix for lo: t in [0,15] exceeds int4b_t range; map to
     * t - 16*floor(t/8) which shares the low nibble bits. floor(t/8) via the
     * same -0.4375 (= -3.5/8) offset trick. */
    Muls(t1h, hlo, static_cast<half>(0.125), 256);
    PipeBarrier<PIPE_V>();
    Adds(t2h, t1h, static_cast<half>(-0.4375), 256);
    PipeBarrier<PIPE_V>();
    Cast(t1i8, t2h, RoundMode::CAST_NONE, 256);
    PipeBarrier<PIPE_V>();
    Cast(t1h, t1i8, RoundMode::CAST_NONE, 256);
    PipeBarrier<PIPE_V>();
    Muls(t2h, t1h, static_cast<half>(-16.0), 256);
    PipeBarrier<PIPE_V>();
    Add(hlos, hlo, t2h, 256);
    PipeBarrier<PIPE_V>();

    /* 5) build the 8 n columns of this word column and pack. n = 8*wc + 2j
     * (lo nibble) / n + 1 (hi nibble); source index in the half streams is
     * k*4 + j. Cast(half->int4b_t) auto-packs consecutive k pairs with
     * lo = even k — the I4ZN byte contract. */
    for (uint32_t j = 0; j < 4; j++) {
        uint32_t nLo = wc * 8 + 2 * j;
        uint32_t nHi = nLo + 1;
        Gather(colLo, hlos, offH[j * 64], 0, 64);
        PipeBarrier<PIPE_V>();
        Cast(fracI4[(nLo / 16) * 1024 + (nLo % 16) * 64], colLo, RoundMode::CAST_NONE, 64);
        PipeBarrier<PIPE_V>();
        Gather(colHi, hhi, offH[j * 64], 0, 64);
        PipeBarrier<PIPE_V>();
        Cast(fracI4[(nHi / 16) * 1024 + (nHi % 16) * 64], colHi, RoundMode::CAST_NONE, 64);
        PipeBarrier<PIPE_V>();
    }
}
#endif

__aicore__ inline void QuantBatchMatmulV4W4TransPre::ConvertWindow(uint32_t kf, uint32_t w)
{
    LocalTensor<int8_t> win = winBuf_.Get<int8_t>();
    LocalTensor<int8_t> frac = fracBuf_.Get<int8_t>();
    LocalTensor<int32_t> win32 = win.ReinterpretCast<int32_t>();

    /* ── MTE2: GM -> UB, 64 rows x 32B blocks (blockLen=1, 310P safe) ── */
    uint32_t rowBytes = nSize_ / 2;                        /* ND row size in bytes */
    uint16_t srcStride = static_cast<uint16_t>(rowBytes / 32U - 1U);
    uint64_t gmOff = static_cast<uint64_t>(kf) * W4T_WINDOW_ROWS * rowBytes +
                     static_cast<uint64_t>(w) * W4T_WINDOW_BYTES;
    DataCopy(win, x2Global_[gmOff], DataCopyParams{static_cast<uint16_t>(W4T_WINDOW_ROWS), 1, srcStride, 0});
    /* MTE2 -> scalar/vector visibility: verified 310P pattern (arch20 scalar
     * kernel): PipeBarrier<PIPE_MTE2> + PipeBarrier<PIPE_ALL>. */
    PipeBarrier<PIPE_MTE2>();
    PipeBarrier<PIPE_ALL>();

#if W4T_VECTOR
    for (uint32_t wc = 0; wc < 8; wc++) {
        ConvertWordColumn(win32, frac, wc);
    }
#else
    /* ── scalar nibble transpose (pure bit moves, no signed math) ──
     * win as int32: row r word c at win32[r*8 + c] (32B = 8 int32 per row).
     * For fractal f (=ng 4w+f), target row n16 (=n 4w*16+f*16+n16):
     *   source byte col = (f*16 + n16) / 2, nibble sel = (f*16 + n16) % 2.
     * Out word j of the row packs k = 8j..8j+7 as nibbles (lo = even k). */
    LocalTensor<int32_t> frac32 = frac.ReinterpretCast<int32_t>();
    for (uint32_t f = 0; f < 4; f++) {
        for (uint32_t n16 = 0; n16 < W4T_N_IN_FRACTAL; n16++) {
            uint32_t byteCol = (f * W4T_N_IN_FRACTAL + n16) >> 1;    /* within 32B row */
            uint32_t nibShift = ((f * W4T_N_IN_FRACTAL + n16) & 1U) * 4U;
            uint32_t wordCol = byteCol >> 2;                          /* int32 col in row */
            uint32_t byteInWord = (byteCol & 3U) * 8U;                /* bit offset of byte */
            uint32_t outBase = f * 128U + n16 * 8U;                   /* 128 int32 per fractal */
            for (uint32_t j = 0; j < 8; j++) {
                uint32_t word = 0;
                for (uint32_t kk = 0; kk < 8; kk++) {
                    uint32_t row = j * 8U + kk;                       /* k within window */
                    uint32_t byteVal = (static_cast<uint32_t>(
                        win32.GetValue(row * 8U + wordCol)) >> byteInWord) & 0xFFU;
                    word |= ((byteVal >> nibShift) & 0xFU) << (4U * kk);
                }
                frac32.SetValue(outBase + j, static_cast<int32_t>(word));
            }
        }
    }
#endif

    /* ── MTE3: UB -> GM, one 512B fractal per copy (16 x 32B blocks) ──
     * vector/scalar writes -> MTE3 visibility via PIPE_ALL. */
    PipeBarrier<PIPE_ALL>();
    uint32_t ngNum = nSize_ / W4T_N_IN_FRACTAL;              /* NG */
    uint64_t znBase = (static_cast<uint64_t>(kf) * ngNum + static_cast<uint64_t>(w) * 4U) *
                      W4T_FRACTAL_BYTES;
    for (uint32_t f = 0; f < 4; f++) {
        DataCopy(znGlobal_[znBase + f * W4T_FRACTAL_BYTES], frac[f * W4T_FRACTAL_BYTES],
                 DataCopyParams{W4T_FRACTAL_BYTES / 32U, 1, 0, 0});
    }
    /* fractal buffer reuse guard: next window's writes must wait for these
     * MTE3 reads (verified PIPE_MTE3 + PIPE_ALL pattern). */
    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_ALL>();
}

#endif // QUANT_BATCH_MATMUL_V4_W4TRANS_H
