#include "kernel_operator.h"
#include "lib/reduce/reduce.h"
#include "lib/activation/softmax.h"
#include <type_traits>

// SoftmaxCrossEntropyWithLogits — row-parallel, multi-core, multi-dtype,
// shape-generalized kernel.
//
// Per row (reduction over the class axis C):
//   m = max(features); sub = features - m; exp = e^sub; s = sum(exp)
//   softmax = exp/s; backprop = softmax - labels
//   loss = -sum(labels*(sub - log s))
//
// Small-C path (bigC==0): BLOCK-streaming.
//   * One big DataCopyPad loads R rows of features + labels (large MTE2 burst).
//   * Per-row math runs inside the block buffer (correctness identical to the
//     reference single-row implementation).
//   * One big DataCopyPad stores R rows of backprop (large MTE3 burst).
//   * BUFFER_NUM=2 double-buffers the block I/O so block N's store (MTE3) and
//     block N+1's load (MTE2) overlap each other and the per-row vector compute.
//   Previously each row issued its own 4KB load+store; those tiny stores could
//   not overlap the loads (MTE3 ~56% of time). Batching R rows turns the kernel
//   bandwidth-bound like the TBE reference.
//
// Big-C path (bigC==1): row streamed in column tiles, two-pass online softmax.

template <typename T>
class KernelSoftmaxCrossEntropyWithLogits {
    static constexpr bool IS_FP32 = std::is_same<T, float>::value;
    static constexpr bool IS_BF16 = std::is_same<T, bfloat16_t>::value;
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr float NEG_INF = -3.4028235e38f;
    // Floor for the softmax denominator (sum of exp). Mathematically the sum is >= 1, so
    // this eps only ever clamps a degenerate/NaN-free-guard case; it is far below any real
    // sum and therefore does not perturb normal softmax output. Softmax math runs in fp32
    // for every input dtype (feat is cast to float first), so an fp32-scale eps is correct.
    static constexpr float DENOM_EPS = 1e-12f;
    static constexpr uint32_t ALIGN_ELxF32 = 8;           // 32B / sizeof(float)
    static constexpr uint32_t ALIGN_ELxT = 32 / sizeof(T);
    static constexpr uint32_t SMALL_UB_BUDGET = 184 * 1024;

public:
    __aicore__ inline KernelSoftmaxCrossEntropyWithLogits() {}

    __aicore__ inline void Init(GM_ADDR features, GM_ADDR labels, GM_ADDR loss, GM_ADDR backprop,
        const SoftmaxCrossEntropyWithLogitsTilingData &t)
    {
        this->colCount = t.colCount;
        this->bigC = t.bigC;
        this->colTileLen = t.colTileLen;
        this->colLoopNum = t.colLoopNum;
        this->colTailLen = t.colTailLen;
        this->lossChunk = t.lossChunk;
        this->rowsPerBlockHost = t.rowsPerBlock;
        this->lsWorkspace = t.lsWorkspace;
        this->lsTiling = t.lsTiling;
        this->medMode = t.medMode;

        const uint32_t blockIdx = AscendC::GetBlockIdx();
        if (blockIdx >= t.useCoreNums) {
            this->localRows = 0;
            this->rowOffset = 0;
        } else {
            this->localRows = (blockIdx + 1 == t.useCoreNums) ? t.rowsPerCoreTail : t.rowsPerCore;
            this->rowOffset = blockIdx * t.rowsPerCore;
        }

        featuresGm.SetGlobalBuffer((__gm__ T *)features + (uint64_t)this->rowOffset * this->colCount,
                                   (uint64_t)this->localRows * this->colCount);
        labelsGm.SetGlobalBuffer((__gm__ T *)labels + (uint64_t)this->rowOffset * this->colCount,
                                 (uint64_t)this->localRows * this->colCount);
        lossGm.SetGlobalBuffer((__gm__ T *)loss + this->rowOffset, this->localRows);
        backpropGm.SetGlobalBuffer((__gm__ T *)backprop + (uint64_t)this->rowOffset * this->colCount,
                                   (uint64_t)this->localRows * this->colCount);

        const uint32_t rowAlign = ALIGN_ELxT > ALIGN_ELxF32 ? ALIGN_ELxT : ALIGN_ELxF32;
        this->alignedCol = ((this->colCount + rowAlign - 1) / rowAlign) * rowAlign;
        this->alignedTile = ((this->colTileLen + rowAlign - 1) / rowAlign) * rowAlign;
        const uint32_t alignedCol = this->alignedCol;
        const uint32_t alignedTile = this->alignedTile;
        const uint32_t alignedChunk = ((this->lossChunk + ALIGN_ELxF32 - 1) / ALIGN_ELxF32) * ALIGN_ELxF32;

        pipe.InitBuffer(scalarBuf, 64 * sizeof(float));
        pipe.InitBuffer(lossBuf, alignedChunk * sizeof(float));
        if constexpr (!IS_FP32) {
            pipe.InitBuffer(lossCastBuf, alignedChunk * sizeof(T));
        }

        if (this->bigC == 0) {
            // Small-C: LogSoftMax-api path. R (rows per block) comes from host so the
            // LogSoftMax tiling matches. Buffers:
            //   IO: feat+label+bp (T), double-buffered
            //   logsmBlk + expBlk (f32) block buffers
            //   shTmp = lsWorkspace bytes (LogSoftMax api scratch)
            //   max/sum api outputs [R] (api needs 32B-aligned per-row); loss stage [R]
            const uint32_t R = this->rowsPerBlockHost > 0 ? this->rowsPerBlockHost : 1;
            this->rowsPerBlock = R;

          if (this->medMode) {
            // Plan A/B manual-softmax medium path (aligned C; host-gated): hand softmax with
            // AR reduce + stride-0 broadcast (no SoftMax API). Loss via
            //   loss = (max+ln(sum))*rowsum(label) - rowsum(label*feat)
            // from R-element vectors -> ZERO full-block Ln/broadcast for loss. Big-block
            // fp32 buffers: 2*feat + 2*label (prefetch) + bpF(=product scratch) + shTmp(R*ac).
            // fp32 (gated C in [768,2048]) and fp16 (gated C==1024 only) both come here;
            // see the dtype branches inside for the fp16 cast handling.
            const uint32_t rvec = ((R + 63u) / 64u) * 64u * sizeof(float);
            // feat & label 2-deep (manual ping-pong prefetch): the next block's MTE2 load
            // overlaps this block's compute. Measured net win over single-buffer-larger-R
            // (exposed mte2 there cost more than the smaller-R scalar here). bpF single,
            // doubles as the label*feat product scratch.
            pipe.InitBuffer(medFeatBuf, 2u * R * alignedCol * sizeof(T));
            pipe.InitBuffer(medLabelBuf, 2u * R * alignedCol * sizeof(T));
            pipe.InitBuffer(medBpBuf, R * alignedCol * sizeof(float)); // fp32: bp + product scratch
            if constexpr (!IS_FP32) {
                // fp16: ONLY a feat cast buffer. castLabel is intentionally NOT allocated —
                // label-fp32 lives transiently in bpF for the two pre-softmax reduces, and
                // bp = softmax - label is computed in the fp16 domain (see ProcessMed). This
                // drops the per-row footprint from 26*ac to 22*ac (R 6 -> 7) and removes one
                // full-block Cast + one reduce-setup from vec (~3us), lifting the mid fp16
                // shape from the SoftMax-API path's 0.79 to ~0.96. (Detail: route1 merge.)
                pipe.InitBuffer(castFeatBuf, R * alignedCol * sizeof(float));
                pipe.InitBuffer(bpRawBuf, R * alignedCol * sizeof(T));  // T-typed bp store
            }
            // AR-reduce scratch must scale with the block (R*ac); a smaller fixed size
            // corrupts the 2nd/3rd reduce at large R (loss reduce fails). Keep R*ac+slack.
            pipe.InitBuffer(shTmpBuf, (R * alignedCol + 256u) * sizeof(float));
            // R-element row vectors (each slot padded to rvec):
            //   maxStage = [max | lnVec] ; sumStage = [sum | invVec] ; cross = [dotLF | labelSum]
            pipe.InitBuffer(maxStageBuf, 2u * rvec);
            pipe.InitBuffer(sumStageBuf, 2u * rvec);
            pipe.InitBuffer(crossStageBuf, 2u * rvec);
            pipe.InitBuffer(bcastBuf, R * ALIGN_ELxF32 * sizeof(float));
          } else {
            pipe.InitBuffer(inQueueFeat, BUFFER_NUM, R * alignedCol * sizeof(T));
            pipe.InitBuffer(inQueueLabel, BUFFER_NUM, R * alignedCol * sizeof(T));
            pipe.InitBuffer(outQueueBackprop, BUFFER_NUM, R * alignedCol * sizeof(T));
            // fp32 does softmax/ln IN-PLACE on featBlk → no sm/exp block buffers.
            // non-fp32 needs one fp32 scratch (smBlk) for the Sub before Cast.
            if constexpr (!IS_FP32) {
                // logsmBlk is a transient fp32 scratch for bp = softmax - label, used ONLY on
                // the R==1 path. For R>=2 (the narrow-gated [8192,4096] fp16 stabilization path)
                // bp is computed in the fp16 domain instead (route1 idiom), so logsmBlk is NOT
                // allocated — freeing R*ac*4 (16KB/row) so R=2 fits UB (178KB vs 210KB w/ logsm).
                if (R == 1 || IS_BF16) {
                    pipe.InitBuffer(logsmBlkBuf, R * alignedCol * sizeof(float));
                }
                pipe.InitBuffer(castFeatBuf, R * alignedCol * sizeof(float));
                pipe.InitBuffer(castLabelBuf, R * alignedCol * sizeof(float));
            }
            uint32_t ws = this->lsWorkspace < 1024u ? 1024u : this->lsWorkspace;
            pipe.InitBuffer(shTmpBuf, ws);
            const uint32_t rvec = ((R + 63u) / 64u) * 64u * sizeof(float);
            pipe.InitBuffer(crossStageBuf, rvec);
          }
        } else {
            pipe.InitBuffer(featFloatBuf, alignedTile * sizeof(float));
            pipe.InitBuffer(labelFloatBuf, alignedTile * sizeof(float));
            pipe.InitBuffer(expBuf, alignedTile * sizeof(float));
            pipe.InitBuffer(tmpBuf, alignedTile * sizeof(float));
            pipe.InitBuffer(reduceBuf, alignedTile * sizeof(float));
            if constexpr (!IS_FP32) {
                pipe.InitBuffer(featRawBuf, alignedTile * sizeof(T));
                pipe.InitBuffer(labelRawBuf, alignedTile * sizeof(T));
                pipe.InitBuffer(bpRawBuf, alignedTile * sizeof(T));
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (this->localRows == 0) {
            return;
        }
        if (this->bigC) {
            ProcessBigC();
        } else if (this->medMode) {
            ProcessMed();
        } else {
            ProcessSmall();
        }
    }

private:
    // ======================= small-C block-streaming path =======================
    __aicore__ inline void CopyInBlock(uint32_t startRow, uint32_t rows)
    {
        AscendC::LocalTensor<T> featRaw = inQueueFeat.template AllocTensor<T>();
        AscendC::LocalTensor<T> labelRaw = inQueueLabel.template AllocTensor<T>();
        AscendC::DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(rows);
        params.blockLen = static_cast<uint32_t>(this->colCount * sizeof(T));
        params.srcStride = 0;
        params.dstStride = static_cast<uint32_t>((this->alignedCol - this->colCount) * sizeof(T) / 32);
        AscendC::DataCopyPadExtParams<T> featPad{false, 0, 0, 0};
        // Zero-fill the label's per-row tail [C, ac) so the loss reduction over ac
        // columns isn't corrupted by garbage padding (tiny/unaligned C). rightPadding
        // is in elements (<=255); alignedCol-colCount is below one 32B T block.
        const uint8_t rpad = static_cast<uint8_t>(this->alignedCol - this->colCount);
        AscendC::DataCopyPadExtParams<T> labelPad{true, 0, rpad, static_cast<T>(0)};
        AscendC::DataCopyPad(featRaw, featuresGm[(uint64_t)startRow * this->colCount], params, featPad);
        AscendC::DataCopyPad(labelRaw, labelsGm[(uint64_t)startRow * this->colCount], params, labelPad);
        inQueueFeat.EnQue(featRaw);
        inQueueLabel.EnQue(labelRaw);
    }

    // Fully vectorized block processing — NO per-row scalar ops at all.
    //   maxVec = rowmax(feat)           via AR-pattern batched reduce
    //   sub    = feat - broadcast(max)  via Broadcast<2,1> + Sub
    //   exp, sumVec = rowsum(exp)       Exp + AR reduce
    //   lnVec  = ln(sum); recip = 1/sum
    //   softmax= exp * broadcast(recip); backprop = softmax - label
    //   logsm  = sub - broadcast(ln);  loss = -rowsum(label*logsm)
    // Every step is a whole-block vector op; the only scalar is the loss
    // negate, done with Muls(-1) on the contiguous lossVec. This removes the
    // ~40us per-row scalar bottleneck and lets MTE2/MTE3 overlap compute.
    __aicore__ inline void ProcessSmall()
    {
        AscendC::LocalTensor<float> lossLocal = lossBuf.template Get<float>();
        const uint32_t R = this->rowsPerBlock;
        const uint32_t ac = this->alignedCol;
        const uint32_t C = this->colCount;

        AscendC::LocalTensor<uint8_t> shTmp = shTmpBuf.template Get<uint8_t>();

        // Loss is accumulated for a whole `lossChunk`-row window in lossLocal and
        // flushed ONCE per chunk (not once per R-row block). For the high-block-count
        // shapes (e.g. [65536,512]: ~160 blocks/core) this removes ~160 per-block
        // S_MTE3/MTE3_S barrier pairs + tiny DMAs that previously serialized the tail.
        // GUARD: each block writes its R losses at offset (done-chunkStart) — a multiple
        // of R — into lossLocal. Vector Muls requires a 32B-aligned dst, so accumulation
        // is only safe when R is a multiple of 8 (offsets stay 32B aligned). Otherwise
        // fall back to per-block flush (offset 0, always aligned) — current behavior.
        const uint32_t chunk = this->lossChunk;
        const bool accumLoss = (R % ALIGN_ELxF32 == 0);
        uint32_t done = 0;
        uint32_t chunkStart = 0;
        // Cross-block prefetch (needs BUFFER_NUM>=2): issue next block's load before
        // computing this block so MTE2/MTE3 overlap the vector compute.
        uint32_t firstRows = (this->localRows < R) ? this->localRows : R;
        CopyInBlock(0, firstRows);
        while (done < this->localRows) {
            const uint32_t rows = (this->localRows - done) < R ? (this->localRows - done) : R;
            const uint32_t nextStart = done + rows;
            if (nextStart < this->localRows) {
                const uint32_t nextRows = (this->localRows - nextStart) < R ? (this->localRows - nextStart) : R;
                CopyInBlock(nextStart, nextRows);
            }

            AscendC::LocalTensor<T> featRaw = inQueueFeat.template DeQue<T>();
            AscendC::LocalTensor<T> labelRaw = inQueueLabel.template DeQue<T>();
            AscendC::LocalTensor<T> bpRaw = outQueueBackprop.template AllocTensor<T>();

            AscendC::LocalTensor<float> featBlk;
            AscendC::LocalTensor<float> labelBlk;
            if constexpr (IS_FP32) {
                featBlk = featRaw;
                labelBlk = labelRaw;
            } else {
                featBlk = castFeatBuf.template Get<float>();
                labelBlk = castLabelBuf.template Get<float>();
                AscendC::Cast(featBlk, featRaw, AscendC::RoundMode::CAST_NONE, rows * ac);
                AscendC::Cast(labelBlk, labelRaw, AscendC::RoundMode::CAST_NONE, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
            }
            // ---- SoftMax api IN-PLACE on featBlk (softmax internally column-tiles) ----
            // In-place softmax frees the separate sm/exp block buffers, so R can grow
            // (fewer blocks -> lower per-call scalar overhead). srcK=ac, oriSrcK=C.
            AscendC::SoftMaxShapeInfo shapeInfo{rows, ac, rows, C};
            AscendC::SoftMax<float, false, false>(featBlk, featBlk, this->lsTiling, shapeInfo);
            AscendC::PipeBarrier<PIPE_V>();

            // backprop = softmax - label  (write to out buffer; smBlk used as scratch for non-fp32)
            if constexpr (IS_FP32) {
                AscendC::Sub(bpRaw, featBlk, labelBlk, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
            } else if constexpr (IS_BF16) {
                AscendC::LocalTensor<float> smBlk = logsmBlkBuf.template Get<float>();
                AscendC::Sub(smBlk, featBlk, labelBlk, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bpRaw, smBlk, AscendC::RoundMode::CAST_RINT, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                if (R == 1) {
                    AscendC::LocalTensor<float> smBlk = logsmBlkBuf.template Get<float>();
                    AscendC::Sub(smBlk, featBlk, labelBlk, rows * ac);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(bpRaw, smBlk, AscendC::RoundMode::CAST_RINT, rows * ac);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::Cast(bpRaw, featBlk, AscendC::RoundMode::CAST_RINT, rows * ac);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Sub(bpRaw, bpRaw, labelRaw, rows * ac);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }

            // loss = -rowsum(label * ln(softmax)) ; ln in place on featBlk (softmax no longer needed)
            AscendC::Ln(featBlk, featBlk, rows * ac);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(featBlk, labelBlk, featBlk, rows * ac);
            AscendC::PipeBarrier<PIPE_V>();
            // The AR ReduceSum below sums ALL ac columns; columns [C, ac) of the
            // (label*logsm) product must be 0 so padding doesn't corrupt the loss
            // (critical for tiny/unaligned C where ac>C). labelBlk's tail is zeroed at
            // load (DataCopyPad rightPadding=0), so label*logsm = 0 there automatically.
            AscendC::LocalTensor<float> lossVec = crossStageBuf.template Get<float>();
            const uint32_t shp[2] = {rows, ac};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(lossVec, featBlk, shTmp, shp, true);
            AscendC::PipeBarrier<PIPE_V>();
            // Write this block's R losses at their offset within the current chunk
            // window (lossLocal holds the whole chunk; flushed once below). When not
            // accumulating, offset is 0 (32B aligned) and we flush every block.
            const uint32_t lossOff = accumLoss ? (done - chunkStart) : 0u;
            AscendC::Muls(lossLocal[lossOff], lossVec, -1.0f, rows);
            AscendC::PipeBarrier<PIPE_V>();

            outQueueBackprop.template EnQue<T>(bpRaw);
            AscendC::LocalTensor<T> bpOut = outQueueBackprop.template DeQue<T>();
            AscendC::DataCopyExtParams outParams;
            outParams.blockCount = static_cast<uint16_t>(rows);
            outParams.blockLen = static_cast<uint32_t>(C * sizeof(T));
            outParams.srcStride = static_cast<uint32_t>((ac - C) * sizeof(T) / 32);
            outParams.dstStride = 0;
            AscendC::DataCopyPad(backpropGm[(uint64_t)done * C], bpOut, outParams);
            outQueueBackprop.FreeTensor(bpOut);
            inQueueFeat.FreeTensor(featRaw);
            inQueueLabel.FreeTensor(labelRaw);

            done += rows;
            // Flush per-block when not accumulating; else once the window fills a chunk
            // or the core is finished.
            if (!accumLoss) {
                FlushLoss(lossLocal, done - rows, rows);
                chunkStart = done;
            } else if (done - chunkStart >= chunk || done >= this->localRows) {
                FlushLoss(lossLocal, chunkStart, done - chunkStart);
                chunkStart = done;
            }
        }
    }

    // ============== medium-C MANUAL softmax+CE (Plan A/B, no SoftMax API) ==============
    // Hand-rolled to break the SoftMax-API's monolithic serial vec+scalar chain. Per block:
    //   dotLF = rowsum(label*feat) ; labelSum = rowsum(label)   [before feat is destroyed]
    //   max   = rowmax(feat)                                    [AR reduce]
    //   feat -= bcast(max)                                      [stride-0 Sub, in place]
    //   feat  = exp(feat)                                       [in place -> exp]
    //   sum   = rowsum(exp)  ; inv=1/sum ; lnVec=ln(sum)        [AR reduce + R-elem]
    //   bp    = feat*bcast(inv) - label                         [stride-0 Mul + Sub]
    //   loss  = (max+lnVec)*labelSum - dotLF                    [R-elem; NO full-block Ln]
    // Column broadcasts use stride-0 binary ops (COUNTER mask), not a materialized
    // Broadcast; the loss decomposition removes the full-block Ln. feat+label are 2-deep
    // (prefetch) so the next block's MTE2 load overlaps this block's compute.

    // dst[r,:] = src[r,:] - bcast8[r] (per-row scalar already brcb'd to [R,8] datablocks).
    // Column broadcast via src1 blockStride=0 (re-reads the same datablock for all blocks
    // of the row). COUNTER mask covers the full row (ac may be >64), matching the SoftMax
    // API's GenericSubNDImpl. One Sub per row.
    __aicore__ inline void MedColBroadcastSub(AscendC::LocalTensor<float> &dst,
        AscendC::LocalTensor<float> &src, uint32_t rows, uint32_t ac)
    {
        AscendC::SetMaskCount();
        AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(0, ac);
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::Sub<float, false>(dst[r * ac], src[r * ac], bcast8[r * ALIGN_ELxF32],
                AscendC::MASK_PLACEHOLDER, 1,
                {1, 1, 0, AscendC::DEFAULT_REPEAT_STRIDE, AscendC::DEFAULT_REPEAT_STRIDE, 0});
        }
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
    }

    // Load R rows of feat+label into ping-pong half (0/1). MTE2 only; caller syncs.
    __aicore__ inline void MedLoad(uint32_t startRow, uint32_t rows, uint32_t half)
    {
        const uint32_t ac = this->alignedCol;
        const uint32_t C = this->colCount;
        const uint32_t R = this->rowsPerBlock;
        AscendC::LocalTensor<T> featRaw = medFeatBuf.template Get<T>()[half * R * ac];
        AscendC::LocalTensor<T> labelRaw = medLabelBuf.template Get<T>()[half * R * ac];
        AscendC::DataCopyExtParams inP;
        inP.blockCount = static_cast<uint16_t>(rows);
        inP.blockLen = static_cast<uint32_t>(C * sizeof(T));
        inP.srcStride = 0;
        inP.dstStride = static_cast<uint32_t>((ac - C) * sizeof(T) / 32);
        const uint8_t rpad = static_cast<uint8_t>(ac - C);
        AscendC::DataCopyPadExtParams<T> fp{true, 0, rpad, static_cast<T>(0)};
        AscendC::DataCopyPadExtParams<T> lp{true, 0, rpad, static_cast<T>(0)};
        AscendC::DataCopyPad(featRaw, featuresGm[(uint64_t)startRow * C], inP, fp);
        AscendC::DataCopyPad(labelRaw, labelsGm[(uint64_t)startRow * C], inP, lp);
    }

    __aicore__ inline void ProcessMed()
    {
        AscendC::LocalTensor<float> lossLocal = lossBuf.template Get<float>();
        const uint32_t R = this->rowsPerBlock;
        const uint32_t ac = this->alignedCol;
        const uint32_t C = this->colCount;
        const uint32_t chunk = this->lossChunk;
        const bool accumLoss = (R % ALIGN_ELxF32 == 0);
        AscendC::LocalTensor<uint8_t> shTmp = shTmpBuf.template Get<uint8_t>();
        AscendC::LocalTensor<float> maxVec = maxStageBuf.template Get<float>();
        AscendC::LocalTensor<float> sumVec = sumStageBuf.template Get<float>();
        bcast8 = bcastBuf.template Get<float>();

        uint32_t done = 0;
        uint32_t chunkStart = 0;
        uint32_t half = 0;
        // Prefetch first block; thereafter issue each next load before computing current.
        // Event id tied to the buffer half so this-block's wait matches its load.
        uint32_t firstRows = (this->localRows < R) ? this->localRows : R;
        MedLoad(0, firstRows, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        while (done < this->localRows) {
            const uint32_t rows = (this->localRows - done) < R ? (this->localRows - done) : R;
            const uint32_t shp[2] = {rows, ac};
            const uint32_t nextStart = done + rows;
            if constexpr (IS_FP32) {
              if (nextStart < this->localRows) {
                const uint32_t nextRows = (this->localRows - nextStart) < R ? (this->localRows - nextStart) : R;
                MedLoad(nextStart, nextRows, half ^ 1u);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>((half ^ 1u) == 0 ? EVENT_ID0 : EVENT_ID1);
              }
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(half == 0 ? EVENT_ID0 : EVENT_ID1);

            AscendC::LocalTensor<T> featRaw = medFeatBuf.template Get<T>()[half * R * ac];
            AscendC::LocalTensor<T> labelRaw = medLabelBuf.template Get<T>()[half * R * ac];
            AscendC::LocalTensor<float> bpF = medBpBuf.template Get<float>();  // fp32 bp + scratch
            AscendC::LocalTensor<float> featBlk;
            AscendC::LocalTensor<float> labelBlk;   // fp32 label tensor: valid only on the fp32 path
            if constexpr (IS_FP32) {
                featBlk = featRaw;
                labelBlk = labelRaw;
            } else {
                featBlk = castFeatBuf.template Get<float>();
                AscendC::Cast(featBlk, featRaw, AscendC::RoundMode::CAST_NONE, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::LocalTensor<float> dotLF    = crossStageBuf.template Get<float>();
            AscendC::LocalTensor<float> labelSum = dotLF[((R + 63u) / 64u) * 64u];

            // ---- Loss decomposition part 1 (BEFORE softmax destroys feat) ----
            //   dotLF[r] = rowsum(label*feat) ; labelSum[r] = rowsum(label)
            // Both reduces MUST stay in fp32: the AR ReduceSum is single-dtype, and a
            // 1024-term fp16 accumulation would break the 2^-9 loss threshold. label tail
            // [C,ac) is 0 (DataCopyPad) so both reduces ignore padding.
            if constexpr (IS_FP32) {
                // bpF doubles as the label*feat product scratch (overwritten by bp later).
                AscendC::Mul(bpF, labelBlk, featBlk, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(dotLF, bpF, shTmp, shp, true);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(labelSum, labelBlk, shTmp, shp, true);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                // fp16: no persistent fp32 label buffer. Cast label->fp32 transiently into bpF,
                // reduce labelSum from it (fp32 acc), THEN reuse bpF for the label*feat product
                // + dotLF reduce. The fp16 labelRaw stays alive for the bp subtract later.
                AscendC::Cast(bpF, labelRaw, AscendC::RoundMode::CAST_NONE, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(labelSum, bpF, shTmp, shp, true);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(bpF, bpF, featBlk, rows * ac);   // bpF = label_f32 * feat
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(dotLF, bpF, shTmp, shp, true);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // ---- manual softmax (exp IN-PLACE in featBlk; no API, no full-block Ln) ----
            // 1) max = rowmax(feat)
            AscendC::ReduceMax<float, AscendC::Pattern::Reduce::AR, false>(maxVec, featBlk, shTmp, shp, true);
            AscendC::PipeBarrier<PIPE_V>();
            // 2) feat = feat - bcast(max)  (in place)
            AscendC::Brcb(bcast8, maxVec, (uint8_t)((rows + ALIGN_ELxF32 - 1) / ALIGN_ELxF32), {1, 8});
            AscendC::PipeBarrier<PIPE_V>();
            MedColBroadcastSub(featBlk, featBlk, rows, ac);
            AscendC::PipeBarrier<PIPE_V>();
            // 3) feat = exp(feat)  (in place -> feat now holds exp)
            AscendC::Exp(featBlk, featBlk, rows * ac);
            AscendC::PipeBarrier<PIPE_V>();
            // 4) sum = rowsum(exp)
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(sumVec, featBlk, shTmp, shp, true);
            AscendC::PipeBarrier<PIPE_V>();
            // 5) inv = 1/sum (into bcast region's tail, a free R-vec) ; lnVec = ln(sum)
            AscendC::LocalTensor<float> invVec = sumStageBuf.template Get<float>()[((R + 63u) / 64u) * 64u];
            AscendC::LocalTensor<float> lnVec = maxStageBuf.template Get<float>()[((R + 63u) / 64u) * 64u];
            AscendC::Duplicate(invVec, 1.0f, rows);
            AscendC::PipeBarrier<PIPE_V>();
            // Divisor guard: sum(exp(feat-max)) >= 1 mathematically (the row-max element
            // contributes exp(0)=1), but clamp each row's sum to a tiny positive eps so a
            // degenerate row can never divide by zero (or feed ln(0) below). eps << 1, so
            // any valid sum is left untouched — no effect on normal softmax results.
            AscendC::Maxs(sumVec, sumVec, DENOM_EPS, rows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(invVec, invVec, sumVec, rows);   // inv = 1/sum
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Ln(lnVec, sumVec, rows);             // lnVec = ln(sum)
            AscendC::PipeBarrier<PIPE_V>();
            // 6) bp = exp*bcast(inv) - label   (exp is in featBlk)
            AscendC::Brcb(bcast8, invVec, (uint8_t)((rows + ALIGN_ELxF32 - 1) / ALIGN_ELxF32), {1, 8});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetMaskCount();
            AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(0, ac);
            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::Mul<float, false>(featBlk[r * ac], featBlk[r * ac], bcast8[r * ALIGN_ELxF32],
                    AscendC::MASK_PLACEHOLDER, 1,
                    {1, 1, 0, AscendC::DEFAULT_REPEAT_STRIDE, AscendC::DEFAULT_REPEAT_STRIDE, 0});
            }
            AscendC::SetMaskNorm();
            AscendC::ResetMask();
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::LocalTensor<T> bpStore;
            if constexpr (IS_FP32) {
                AscendC::Sub(bpF, featBlk, labelBlk, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
                bpStore = bpF;
            } else if constexpr (IS_BF16) {
                bpStore = bpRawBuf.template Get<T>();
                AscendC::Cast(bpF, labelRaw, AscendC::RoundMode::CAST_NONE, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(bpF, featBlk, bpF, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bpStore, bpF, AscendC::RoundMode::CAST_RINT, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                // fp16: bp = softmax - label done in the fp16 domain (no fp32 label buffer).
                bpStore = bpRawBuf.template Get<T>();
                AscendC::Cast(bpStore, featBlk, AscendC::RoundMode::CAST_RINT, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(bpStore, bpStore, labelRaw, rows * ac);
                AscendC::PipeBarrier<PIPE_V>();
            }
            // 7) loss[r] = (max[r] + ln(sum[r]))*labelSum[r] - dotLF[r]   (R-element only)
            AscendC::Add(maxVec, maxVec, lnVec, rows);          // max + lnS
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(maxVec, maxVec, labelSum, rows);       // (max+lnS)*labelSum
            AscendC::PipeBarrier<PIPE_V>();
            const uint32_t lossOff = accumLoss ? (done - chunkStart) : 0u;
            AscendC::Sub(lossLocal[lossOff], maxVec, dotLF, rows);  // loss = that - dotLF
            AscendC::PipeBarrier<PIPE_V>();

            // ---- store bp (manual V->MTE3) ----
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopyExtParams outP;
            outP.blockCount = static_cast<uint16_t>(rows);
            outP.blockLen = static_cast<uint32_t>(C * sizeof(T));
            outP.srcStride = static_cast<uint32_t>((ac - C) * sizeof(T) / 32);
            outP.dstStride = 0;
            AscendC::DataCopyPad(backpropGm[(uint64_t)done * C], bpStore, outP);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);

            done += rows;
            if constexpr (!IS_FP32) {
              if (done < this->localRows) {
                const uint32_t nextRows = (this->localRows - done) < R ? (this->localRows - done) : R;
                MedLoad(done, nextRows, half ^ 1u);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>((half ^ 1u) == 0 ? EVENT_ID0 : EVENT_ID1);
              }
            }
            half ^= 1u;
            if (!accumLoss) {
                FlushLoss(lossLocal, done - rows, rows);
                chunkStart = done;
            } else if (done - chunkStart >= chunk || done >= this->localRows) {
                FlushLoss(lossLocal, chunkStart, done - chunkStart);
                chunkStart = done;
            }
        }
    }

    // Compute one row located at `off` within the block buffers. Writes backprop
    // into bpRaw[off..off+C) and the row's cross-sum (= sum(label*(sub-logS)))
    // into crossDst[0]. Caller negates crossDst to get loss. Math identical.
    // ============================ big-C path (unchanged) ==============================
    __aicore__ inline uint32_t TileLen(uint32_t tileIdx)
    {
        return (tileIdx + 1 == this->colLoopNum) ? this->colTailLen : this->colTileLen;
    }

    __aicore__ inline void ProcessBigC()
    {
        AscendC::LocalTensor<float> lossLocal = lossBuf.template Get<float>();
        uint32_t row = 0;
        while (row < this->localRows) {
            const uint32_t chunkRows =
                (this->localRows - row) < this->lossChunk ? (this->localRows - row) : this->lossChunk;
            for (uint32_t j = 0; j < chunkRows; ++j) {
                lossLocal.SetValue(j, ComputeRowBigC(row + j));
            }
            FlushLoss(lossLocal, row, chunkRows);
            row += chunkRows;
        }
    }

    __aicore__ inline AscendC::LocalTensor<float> LoadTileF32(
        AscendC::GlobalTensor<T> &gm, uint32_t localRow, uint32_t tileIdx, uint32_t len, int which)
    {
        AscendC::LocalTensor<float> dst =
            (which == 0) ? featFloatBuf.template Get<float>() : labelFloatBuf.template Get<float>();
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        const uint64_t gmOff = (uint64_t)localRow * this->colCount + (uint64_t)tileIdx * this->colTileLen;
        if constexpr (IS_FP32) {
            AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(dst, gm[gmOff], params, padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            AscendC::LocalTensor<T> raw =
                (which == 0) ? featRawBuf.template Get<T>() : labelRawBuf.template Get<T>();
            AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(raw, gm[gmOff], params, padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(dst, raw, AscendC::RoundMode::CAST_NONE, len);
            AscendC::PipeBarrier<PIPE_V>();
        }
        return dst;
    }

    __aicore__ inline void StoreTileFromF32(AscendC::LocalTensor<float> &src,
        uint32_t localRow, uint32_t tileIdx, uint32_t len)
    {
        const uint64_t gmOff = (uint64_t)localRow * this->colCount + (uint64_t)tileIdx * this->colTileLen;
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        if constexpr (IS_FP32) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(backpropGm[gmOff], src, params);
        } else {
            AscendC::LocalTensor<T> bp = bpRawBuf.template Get<T>();
            AscendC::Cast(bp, src, AscendC::RoundMode::CAST_RINT, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(backpropGm[gmOff], bp, params);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline float ComputeRowBigC(uint32_t localRow)
    {
        AscendC::LocalTensor<float> reduceTmp = reduceBuf.template Get<float>();
        AscendC::LocalTensor<float> redLocal = scalarBuf.template Get<float>();
        AscendC::LocalTensor<float> expScalar = scalarBuf.template Get<float>()[8];

        float runMax = NEG_INF;
        float runSum = 0.0f;
        for (uint32_t tileIdx = 0; tileIdx < this->colLoopNum; ++tileIdx) {
            const uint32_t len = TileLen(tileIdx);
            AscendC::LocalTensor<float> featF = LoadTileF32(featuresGm, localRow, tileIdx, len, 0);
            AscendC::LocalTensor<float> expLocal = expBuf.template Get<float>();

            AscendC::ReduceMax<float>(redLocal, featF, reduceTmp, len);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            const float tileMax = redLocal.GetValue(0);
            const float newMax = tileMax > runMax ? tileMax : runMax;
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

            AscendC::Adds(expLocal, featF, -newMax, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(expLocal, expLocal, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(redLocal, expLocal, reduceTmp, len);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            const float tileSum = redLocal.GetValue(0);
            float rescale = (runMax > NEG_INF) ? ScalarExp(expScalar, runMax - newMax) : 1.0f;
            runSum = runSum * rescale + tileSum;
            runMax = newMax;
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        }

        // Divisor guard: runSum = sum(exp(feat-max)) >= 1 mathematically (the max element
        // contributes exp(0)=1), but clamp to a tiny positive eps so a degenerate row can
        // never divide by zero (or feed ln(0)). eps << 1, so any valid sum is untouched.
        if (runSum < DENOM_EPS) {
            runSum = DENOM_EPS;
        }
        const float logS = ScalarLn(expScalar, runSum);
        const float invS = 1.0f / runSum;
        const float maxPlusLogS = runMax + logS;

        float crossSum = 0.0f;
        for (uint32_t tileIdx = 0; tileIdx < this->colLoopNum; ++tileIdx) {
            const uint32_t len = TileLen(tileIdx);
            AscendC::LocalTensor<float> featF = LoadTileF32(featuresGm, localRow, tileIdx, len, 0);
            AscendC::LocalTensor<float> labelF = LoadTileF32(labelsGm, localRow, tileIdx, len, 1);
            AscendC::LocalTensor<float> expLocal = expBuf.template Get<float>();
            AscendC::LocalTensor<float> tmpLocal = tmpBuf.template Get<float>();

            AscendC::Adds(expLocal, featF, -runMax, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(expLocal, expLocal, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(expLocal, expLocal, invS, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(expLocal, expLocal, labelF, len);
            AscendC::PipeBarrier<PIPE_V>();
            StoreTileFromF32(expLocal, localRow, tileIdx, len);

            AscendC::Adds(tmpLocal, featF, -maxPlusLogS, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpLocal, labelF, tmpLocal, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(redLocal, tmpLocal, reduceTmp, len);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            crossSum += redLocal.GetValue(0);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        }
        return -crossSum;
    }

    __aicore__ inline float ScalarExp(AscendC::LocalTensor<float> &buf, float x)
    {
        buf.SetValue(0, x);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::Exp(buf, buf, 1);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        return buf.GetValue(0);
    }
    __aicore__ inline float ScalarLn(AscendC::LocalTensor<float> &buf, float x)
    {
        buf.SetValue(0, x);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::Ln(buf, buf, 1);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        return buf.GetValue(0);
    }

    __aicore__ inline void FlushLoss(AscendC::LocalTensor<float> &lossLocal,
        uint32_t chunkStart, uint32_t chunkRows)
    {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        if constexpr (IS_FP32) {
            AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(chunkRows * sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPad(lossGm[chunkStart], lossLocal, params);
        } else {
            AscendC::LocalTensor<T> lossCast = lossCastBuf.template Get<T>();
            AscendC::Cast(lossCast, lossLocal, AscendC::RoundMode::CAST_RINT, chunkRows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(chunkRows * sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPad(lossGm[chunkStart], lossCast, params);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueFeat;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueLabel;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueBackprop;
    AscendC::TBuf<AscendC::TPosition::VECCALC> logsmBlkBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> expBlkBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> shTmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxStageBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumStageBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> crossStageBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> castFeatBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> castLabelBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> featFloatBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> labelFloatBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> expBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> featRawBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> labelRawBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bpRawBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lossBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lossCastBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bcastBuf;
    AscendC::TBuf<AscendC::TPosition::VECIN> medFeatBuf;
    AscendC::TBuf<AscendC::TPosition::VECIN> medLabelBuf;
    AscendC::TBuf<AscendC::TPosition::VECOUT> medBpBuf;
    AscendC::LocalTensor<float> bcast8;
    AscendC::GlobalTensor<T> featuresGm;
    AscendC::GlobalTensor<T> labelsGm;
    AscendC::GlobalTensor<T> lossGm;
    AscendC::GlobalTensor<T> backpropGm;
    uint32_t colCount;
    uint32_t localRows;
    uint32_t rowOffset;
    uint32_t bigC;
    uint32_t colTileLen;
    uint32_t colLoopNum;
    uint32_t colTailLen;
    uint32_t lossChunk;
    uint32_t alignedCol;
    uint32_t alignedTile;
    uint32_t rowsPerBlock;
    uint32_t rowsPerBlockHost;
    uint32_t lsWorkspace;
    uint32_t medMode;
    SoftMaxTiling lsTiling;
};

class KernelSmallCFp16RowWise {
    static constexpr float DENOM_EPS = 1e-12f;
    static constexpr uint32_t ALIGN_F32 = 8;

public:
    __aicore__ inline void Init(GM_ADDR features, GM_ADDR labels, GM_ADDR loss, GM_ADDR backprop,
        const SoftmaxCrossEntropyWithLogitsTilingData &t)
    {
        colCount = t.colCount;
        rowsPerGroup = t.rowWiseRowsPerGroup;
        maxRowsPerCore = t.rowWiseMaxRowsPerCore;
        reduceTmpBytes = t.rowWiseReduceTmpMax;
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        localRows = t.rowWiseBaseRowsPerCore + (blockIdx < t.rowWiseExtraCoreCount ? 1u : 0u);
        rowOffset = blockIdx * t.rowWiseBaseRowsPerCore +
            (blockIdx < t.rowWiseExtraCoreCount ? blockIdx : t.rowWiseExtraCoreCount);

        featuresGm.SetGlobalBuffer((__gm__ half *)features + static_cast<uint64_t>(rowOffset) * colCount,
            static_cast<uint64_t>(localRows) * colCount);
        labelsGm.SetGlobalBuffer((__gm__ half *)labels + static_cast<uint64_t>(rowOffset) * colCount,
            static_cast<uint64_t>(localRows) * colCount);
        lossGm.SetGlobalBuffer((__gm__ half *)loss + rowOffset, localRows);
        backpropGm.SetGlobalBuffer((__gm__ half *)backprop + static_cast<uint64_t>(rowOffset) * colCount,
            static_cast<uint64_t>(localRows) * colCount);

        const uint32_t groupElements = rowsPerGroup * colCount;
        const uint32_t rowVec64 = ((rowsPerGroup + 63u) / 64u) * 64u;
        const uint32_t lossRows8 = ((maxRowsPerCore + ALIGN_F32 - 1u) / ALIGN_F32) * ALIGN_F32;
        pipe.InitBuffer(featureRawBuf, groupElements * sizeof(half));
        pipe.InitBuffer(labelRawBuf, 2u * groupElements * sizeof(half));
        pipe.InitBuffer(featureFloatBuf, groupElements * sizeof(float));
        pipe.InitBuffer(workFloatBuf, groupElements * sizeof(float));
        pipe.InitBuffer(backpropRawBuf, groupElements * sizeof(half));
        pipe.InitBuffer(reduceTmpBuf, reduceTmpBytes);
        pipe.InitBuffer(maxStageBuf, 2u * rowVec64 * sizeof(float));
        pipe.InitBuffer(sumStageBuf, 2u * rowVec64 * sizeof(float));
        pipe.InitBuffer(crossStageBuf, 2u * rowVec64 * sizeof(float));
        pipe.InitBuffer(bcastBuf, rowsPerGroup * ALIGN_F32 * sizeof(float));
        pipe.InitBuffer(lossFloatBuf, lossRows8 * sizeof(float));
        pipe.InitBuffer(lossHalfBuf, lossRows8 * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        AscendC::LocalTensor<half> featureRaw = featureRawBuf.Get<half>();
        AscendC::LocalTensor<half> backpropRaw = backpropRawBuf.Get<half>();
        AscendC::LocalTensor<float> featureFloat = featureFloatBuf.Get<float>();
        AscendC::LocalTensor<float> workFloat = workFloatBuf.Get<float>();
        AscendC::LocalTensor<uint8_t> reduceTmp = reduceTmpBuf.Get<uint8_t>();
        AscendC::LocalTensor<float> maxVec = maxStageBuf.Get<float>();
        AscendC::LocalTensor<float> lnVec = maxVec[((rowsPerGroup + 63u) / 64u) * 64u];
        AscendC::LocalTensor<float> sumVec = sumStageBuf.Get<float>();
        AscendC::LocalTensor<float> invVec = sumVec[((rowsPerGroup + 63u) / 64u) * 64u];
        AscendC::LocalTensor<float> dotVec = crossStageBuf.Get<float>();
        AscendC::LocalTensor<float> labelSumVec = dotVec[((rowsPerGroup + 63u) / 64u) * 64u];
        AscendC::LocalTensor<float> bcast = bcastBuf.Get<float>();
        AscendC::LocalTensor<float> lossFloat = lossFloatBuf.Get<float>();

        const uint32_t groupElements = rowsPerGroup * colCount;
        uint32_t done = 0;
        uint32_t groupIndex = 0;
        while (done < localRows) {
            const uint32_t rows = (localRows - done) < rowsPerGroup ? (localRows - done) : rowsPerGroup;
            const uint32_t elements = rows * colCount;
            const uint32_t labelSlot = groupIndex & 1u;
            AscendC::LocalTensor<half> labelRaw = labelRawBuf.Get<half>()[labelSlot * groupElements];
            const uint32_t shape[2] = {rows, colCount};
            AscendC::DataCopyExtParams inputParams{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(colCount * sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<half> padParams{false, 0, 0, static_cast<half>(0)};
            if (groupIndex > 0u) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            }
            if (groupIndex >= 2u) {
                if (labelSlot == 0u) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
            }
            AscendC::DataCopyPad(featureRaw, featuresGm[static_cast<uint64_t>(done) * colCount], inputParams,
                padParams);
            AscendC::DataCopyPad(labelRaw, labelsGm[static_cast<uint64_t>(done) * colCount], inputParams,
                padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);

            AscendC::Cast(featureFloat, featureRaw, AscendC::RoundMode::CAST_NONE, elements);
            AscendC::Cast(workFloat, labelRaw, AscendC::RoundMode::CAST_NONE, elements);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(labelSumVec, workFloat, reduceTmp,
                shape, true);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(workFloat, workFloat, featureFloat, elements);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(dotVec, workFloat, reduceTmp, shape,
                true);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float, AscendC::Pattern::Reduce::AR, false>(maxVec, featureFloat, reduceTmp, shape,
                true);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(bcast, maxVec, static_cast<uint8_t>((rows + ALIGN_F32 - 1u) / ALIGN_F32), {1, 8});
            AscendC::PipeBarrier<PIPE_V>();
            RowBroadcastSub(featureFloat, bcast, rows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(featureFloat, featureFloat, elements);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(sumVec, featureFloat, reduceTmp, shape,
                true);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(sumVec, sumVec, DENOM_EPS, rows);
            AscendC::Duplicate(invVec, 1.0f, rows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(invVec, invVec, sumVec, rows);
            AscendC::Ln(lnVec, sumVec, rows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(maxVec, maxVec, lnVec, rows);
            AscendC::Mul(maxVec, maxVec, labelSumVec, rows);
            AscendC::Sub(lossFloat[done], maxVec, dotVec, rows);
            AscendC::Brcb(bcast, invVec, static_cast<uint8_t>((rows + ALIGN_F32 - 1u) / ALIGN_F32), {1, 8});
            AscendC::PipeBarrier<PIPE_V>();
            RowBroadcastMul(featureFloat, bcast, rows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(backpropRaw, featureFloat, AscendC::RoundMode::CAST_RINT, elements);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(backpropRaw, backpropRaw, labelRaw, elements);
            AscendC::PipeBarrier<PIPE_V>();
            if (labelSlot == 0u) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyExtParams outputParams{static_cast<uint16_t>(rows),
                static_cast<uint32_t>(colCount * sizeof(half)), 0, 0, 0};
            AscendC::DataCopyPad(backpropGm[static_cast<uint64_t>(done) * colCount], backpropRaw, outputParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            done += rows;
            ++groupIndex;
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        if (groupIndex > 1u) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }

        AscendC::LocalTensor<half> lossHalf = lossHalfBuf.Get<half>();
        AscendC::Cast(lossHalf, lossFloat, AscendC::RoundMode::CAST_RINT, localRows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopyExtParams lossParams{1, static_cast<uint32_t>(localRows * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPad(lossGm, lossHalf, lossParams);
    }

private:
    __aicore__ inline void RowBroadcastSub(AscendC::LocalTensor<float> &data,
        AscendC::LocalTensor<float> &bcast, uint32_t rows)
    {
        AscendC::SetMaskCount();
        AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(0, colCount);
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::Sub<float, false>(data[row * colCount], data[row * colCount], bcast[row * ALIGN_F32],
                AscendC::MASK_PLACEHOLDER, 1,
                {1, 1, 0, AscendC::DEFAULT_REPEAT_STRIDE, AscendC::DEFAULT_REPEAT_STRIDE, 0});
        }
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
    }

    __aicore__ inline void RowBroadcastMul(AscendC::LocalTensor<float> &data,
        AscendC::LocalTensor<float> &bcast, uint32_t rows)
    {
        AscendC::SetMaskCount();
        AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(0, colCount);
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::Mul<float, false>(data[row * colCount], data[row * colCount], bcast[row * ALIGN_F32],
                AscendC::MASK_PLACEHOLDER, 1,
                {1, 1, 0, AscendC::DEFAULT_REPEAT_STRIDE, AscendC::DEFAULT_REPEAT_STRIDE, 0});
        }
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECIN> featureRawBuf;
    AscendC::TBuf<AscendC::TPosition::VECIN> labelRawBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> featureFloatBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workFloatBuf;
    AscendC::TBuf<AscendC::TPosition::VECOUT> backpropRawBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceTmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxStageBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumStageBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> crossStageBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bcastBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lossFloatBuf;
    AscendC::TBuf<AscendC::TPosition::VECOUT> lossHalfBuf;
    AscendC::GlobalTensor<half> featuresGm;
    AscendC::GlobalTensor<half> labelsGm;
    AscendC::GlobalTensor<half> lossGm;
    AscendC::GlobalTensor<half> backpropGm;
    uint32_t colCount;
    uint32_t rowsPerGroup;
    uint32_t maxRowsPerCore;
    uint32_t reduceTmpBytes;
    uint32_t localRows;
    uint32_t rowOffset;
};

extern "C" __global__ __aicore__ void softmax_cross_entropy_with_logits(
    GM_ADDR features, GM_ADDR labels, GM_ADDR loss, GM_ADDR backprop,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    if (TILING_KEY_IS(1)) {
        KernelSmallCFp16RowWise op;
        op.Init(features, labels, loss, backprop, tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(0)) {
        KernelSoftmaxCrossEntropyWithLogits<DTYPE_FEATURES> op;
        op.Init(features, labels, loss, backprop, tiling_data);
        op.Process();
    }
}
