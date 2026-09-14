/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cla_gate_quant_single_axis.h
 * \brief Single-axis (tail axis) ClaGate MX quantization implementation.
 *
 * Naming convention: see cla_gate_quant_common.h (`...Tensor` for LocalTensor,
 * `...Addr` / `...StartAddr` / `...WriteAddr` / `...ReadAddr` for `__ubuf__`
 * pointers, `...Num` / `...Count` for sizes, and always name the quantity).
 */

#ifndef OPS_NN_CLA_GATE_QUANT_SINGLE_AXIS_H
#define OPS_NN_CLA_GATE_QUANT_SINGLE_AXIS_H

#include "cla_gate_quant_common.h"

namespace ClaGateQuant {

// Reusable CLA Gate fusion and row-axis quantization primitives are inherited
// from ClaGateQuantCommonBase. This file implements the single-axis path.
template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
class ClaGateQuantTailAxisBase : public ClaGateQuantCommonBase<xDtype, rowDataDtype, roundMode, scaleAlg> {
public:
    using Base = ClaGateQuantCommonBase<xDtype, rowDataDtype, roundMode, scaleAlg>;
    using Base::Base;

    __aicore__ inline void Init(GM_ADDR globalOut, GM_ADDR localOut, GM_ADDR globalGate, GM_ADDR localGate,
                                GM_ADDR rowData, GM_ADDR rowScale, GM_ADDR colData, GM_ADDR colScale)
    {
        Base::template Init<TPL_SINGLE_AXIS>(globalOut, localOut, globalGate, localGate, rowData, rowScale, colData,
                                             colScale);
    }

    __aicore__ inline void Process();

protected:
    // Expose common primitives/data to this single-axis implementation.
    using Base::ComputeClaGateFullTile;
    using Base::castTraitBF16toFp4;
    using Base::castTraitFp32toBF16;
    using Base::castTraitFp32toYdtype;
    using Base::ComputeRowDataToFp4;
    using Base::ComputeRowDataToFp8;
    using Base::CopyInClaGate;
    using Base::FillZero;
    using Base::activationInQueue_;
    using Base::blockIdx_;
    using Base::mergedClaGateBuf_;
    using Base::rowLength_;
    using Base::rowScaleElementsPerRow_;
    using Base::outputDtypeMaxExp_;
    using Base::gateInQueue_;
    using Base::gateSideOffset_;
    using Base::globalGateGm_;
    using Base::globalOutGm_;
    using Base::headSize_;
    using Base::headCount_;
    using Base::headsPerTileRow_;
    using Base::halfBufferElemCount_;
    using Base::outputDtypeInvMax_;
    using Base::localGateGm_;
    using Base::localOutGm_;
    using Base::rowScaleReciprocalBuf_;
    using Base::colScaleReciprocalBuf_;
    using Base::rowScaleGm_;
    using Base::colScaleGm_;
    using Base::rowScaleQueue_;
    using Base::ubBlockElemCountB16_;
    using Base::ubBlockElemCountB8_;
    using Base::rowDataQueue_;
    using Base::pipe_;
    using Base::sigmoidBroadcastBuf_;
    using Base::tilingData_;
    using Base::tileRowLength_;
    using Base::tileTailLength_;
    using Base::tileRowCount_;
    using Base::rowDataGm_;
    using Base::colDataGm_;

    __aicore__ inline void CopyInClaGateBatch(int64_t firstSegment, int64_t segmentCount);
    __aicore__ inline void ComputeSigmoidSingleAxis(__ubuf__ xDtype *globalGateRow,
                                                     __ubuf__ xDtype *localGateRow, uint16_t gateCount);
    __aicore__ inline void ComputeClaGateSingleAxisD256(__ubuf__ xDtype *globalAddr, __ubuf__ xDtype *localAddr,
                                                        __ubuf__ xDtype *outputAddr, uint16_t calcRows);
    __aicore__ inline void ComputeClaGateSingleAxisD128(__ubuf__ xDtype *globalAddr, __ubuf__ xDtype *localAddr,
                                                        __ubuf__ xDtype *outputAddr, uint16_t calcRows);
    __aicore__ inline void ProcessBatchChunk(int64_t firstSegment, int64_t segmentCount);
    __aicore__ inline void ProcessTailSegment(int64_t segmentIdx, uint16_t validElements);
    __aicore__ inline void ComputeRowScaleOcpSingleAxis(uint16_t dataLen, uint16_t blockCount, __ubuf__ xDtype *xAddr,
                                                        __ubuf__ uint8_t *rowScaleAddr,
                                                        __ubuf__ uint16_t *rowScaleReciprocalAddr);
    __aicore__ inline void ComputeRowScaleOcpBatchCompact(
        uint16_t blockCount, __ubuf__ xDtype *xAddr, __ubuf__ uint8_t *rowScaleAddr,
        __ubuf__ uint16_t *rowScaleReciprocalAddr, __ubuf__ uint16_t *maxExpAddr);
    __aicore__ inline void ComputeRowDataToFp8Compact(uint16_t blockCount, __ubuf__ xDtype *xAddr,
                                                      __ubuf__ uint16_t *rowScaleReciprocalAddr,
                                                      __ubuf__ uint8_t *rowDataAddr);
    template <bool compactLayout>
    __aicore__ inline void ComputeRowScaleCuBLASSingleAxis(uint16_t dataLen, uint16_t blockCount,
                                                           __ubuf__ xDtype *xAddr, __ubuf__ uint8_t *rowDataAddr,
                                                           __ubuf__ uint8_t *rowScaleAddr,
                                                           __ubuf__ uint16_t *rowScaleReciprocalAddr,
                                                           __ubuf__ uint16_t *absMaxAddr);
    __aicore__ inline void CopyOutRowOnly(int64_t rowDataOutOffset, int64_t rowScaleOutOffset, int64_t blockCount,
                                          int64_t dataLen);
    __aicore__ inline void CopyOutRowOnlyBatch(int64_t rowDataOutOffset, int64_t rowScaleOutOffset,
                                               int64_t segmentCount);
};

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::Process()
{
    rowScaleElementsPerRow_ = ops::CeilDiv(rowLength_, DOUBLE_BLOCK_SIZE) * DIGIT_TWO;
    int64_t coreNum = tilingData_->usedCoreNum;
    if (blockIdx_ >= coreNum || coreNum <= 0) {
        return;
    }

    int64_t totalSegmentNum = tilingData_->rowTileNum;
    if (totalSegmentNum <= 0) {
        return;
    }

    int64_t baseSegmentNum = totalSegmentNum / coreNum;   // 每核至少这么多段
    int64_t extraCoreNum = totalSegmentNum % coreNum;     // 前 extraCoreNum 个核各多一段
    int64_t coreSegmentNum = baseSegmentNum + (blockIdx_ < extraCoreNum ? 1 : 0);
    int64_t coreFirstSegment = blockIdx_ * baseSegmentNum + (blockIdx_ < extraCoreNum ? blockIdx_ : extraCoreNum);
    if (coreSegmentNum <= 0) {
        return;
    }

    // UB batch capacity is derived by host tiling.  Repeated batches use a
    // complete 64-gate sigmoid-VF quantum (64 segments for D=256, 32 for D=128),
    // while the last batch may contain fewer segments.
    int64_t batchSize = tilingData_->batchSize;
    if (batchSize <= 0) {
        batchSize = coreSegmentNum < DOUBLE_BLOCK_SIZE ? coreSegmentNum : DOUBLE_BLOCK_SIZE;
    }

    // A segment is one tileRowLength_ (256) element slice of the flattened [T, K]
    // stream and segmentIdx is its index along that stream (not an address), so
    //     element offset = segmentIdx * tileRowLength_
    // holds for activation, gate and both row outputs.  Every segment is therefore
    // full width and a batch stays contiguous in GM even when it crosses a token
    // boundary.  Only the very last segment of the whole stream may be shorter
    // (colTailSize): fullSegmentEnd is the right-open end of the batchable range,
    // and that last segment alone goes through the per-segment safe path below.
    const int64_t fullSegmentEnd =
        tilingData_->colTailSize == tilingData_->colBlockSize ? totalSegmentNum : totalSegmentNum - 1;

    int64_t coreSegmentEnd = coreFirstSegment + coreSegmentNum;
    int64_t batchSegmentEnd = coreSegmentEnd < fullSegmentEnd ? coreSegmentEnd : fullSegmentEnd;
    for (int64_t segmentIdx = coreFirstSegment; segmentIdx < batchSegmentEnd; segmentIdx += batchSize) {
        int64_t batchSegmentNum = batchSegmentEnd - segmentIdx < batchSize ? batchSegmentEnd - segmentIdx : batchSize;
        ProcessBatchChunk(segmentIdx, batchSegmentNum);
    }

    if (coreFirstSegment <= fullSegmentEnd && fullSegmentEnd < coreSegmentEnd) {
        ProcessTailSegment(fullSegmentEnd, static_cast<uint16_t>(tilingData_->colTailSize));
    }
}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::ProcessTailSegment(
    int64_t segmentIdx, uint16_t validElements)
{
    // The single-axis stream is the flattened [T, K] tensor cut into
    // tileRowLength_ element segments, so the only short segment is the last one
    // of the whole stream: it never crosses a token boundary and therefore always
    // covers exactly one logical row.
    TileDesc desc;
    desc.rowBlockIdx = segmentIdx;  // 扁平流中的 segment 下标
    desc.colBlockIdx = 0;
    desc.absRowStart = (segmentIdx * tileRowLength_) / rowLength_;
    desc.colOffset = (segmentIdx * tileRowLength_) % rowLength_;
    desc.calcRow = 1;
    desc.calcCol = validElements;
    desc.headsPerRowInBlock = validElements / headSize_;
    CopyInClaGate(desc);

    // Mirror the copy-in order: the gate lands first and is consumed first.
    LocalTensor<xDtype> gateInput = gateInQueue_.template DeQue<xDtype>();
    LocalTensor<xDtype> activationInput = activationInQueue_.template DeQue<xDtype>();
    LocalTensor<xDtype> mergedResult = mergedClaGateBuf_.template Get<xDtype>();
    auto globalAddr = (__ubuf__ xDtype *)activationInput.GetPhyAddr();
    auto localAddr = (__ubuf__ xDtype *)activationInput[halfBufferElemCount_].GetPhyAddr();
    auto globalGateAddr = (__ubuf__ xDtype *)gateInput.GetPhyAddr();
    auto localGateAddr = (__ubuf__ xDtype *)gateInput[gateSideOffset_].GetPhyAddr();
    auto mergedAddr = (__ubuf__ xDtype *)mergedResult.GetPhyAddr();

    ComputeClaGateFullTile(globalAddr, localAddr, globalGateAddr, localGateAddr, mergedAddr,
                           static_cast<uint16_t>(desc.calcRow));

    activationInQueue_.template FreeTensor(activationInput);
    gateInQueue_.template FreeTensor(gateInput);

    if constexpr (scaleAlg == TPL_SCALE_ALG_1) {
        LocalTensor<uint8_t> rowScaleTensor = rowScaleQueue_.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> rowDataTensor = rowDataQueue_.template AllocTensor<uint8_t>();
        LocalTensor<uint16_t> rowScaleReciprocalTensor = rowScaleReciprocalBuf_.template Get<uint16_t>();
        // Single-axis reuses the (unused) column-reciprocal buffer as the
        // compact per-MX-block absmax scratch.
        LocalTensor<uint16_t> absMaxTensor = colScaleReciprocalBuf_.template Get<uint16_t>();
        auto rowDataAddr = (__ubuf__ uint8_t *)rowDataTensor.GetPhyAddr();
        auto rowScaleAddr = (__ubuf__ uint8_t *)rowScaleTensor.GetPhyAddr();
        auto rowScaleReciprocalAddr = (__ubuf__ uint16_t *)rowScaleReciprocalTensor.GetPhyAddr();
        auto absMaxAddr = (__ubuf__ uint16_t *)absMaxTensor.GetPhyAddr();
        ComputeRowScaleCuBLASSingleAxis<false>(
            static_cast<uint16_t>(tileRowLength_), static_cast<uint16_t>(desc.calcRow), mergedAddr, rowDataAddr,
            rowScaleAddr, rowScaleReciprocalAddr, absMaxAddr);
        rowScaleQueue_.template EnQue(rowScaleTensor);
        rowDataQueue_.template EnQue(rowDataTensor);

        int64_t rowDataOutOffset = desc.absRowStart * rowLength_ + desc.colOffset;
        int64_t rowScaleOutOffset = desc.absRowStart * rowScaleElementsPerRow_ + desc.colOffset / BLOCK_SIZE;
        CopyOutRowOnly(rowDataOutOffset, rowScaleOutOffset, desc.calcRow, desc.calcCol);
    } else {
        LocalTensor<uint8_t> rowScaleTensor = rowScaleQueue_.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> rowDataTensor = rowDataQueue_.template AllocTensor<uint8_t>();
        LocalTensor<uint16_t> rowScaleReciprocalTensor = rowScaleReciprocalBuf_.template Get<uint16_t>();
        auto rowDataAddr = (__ubuf__ uint8_t *)rowDataTensor.GetPhyAddr();
        auto rowScaleAddr = (__ubuf__ uint8_t *)rowScaleTensor.GetPhyAddr();
        auto rowScaleReciprocalAddr = (__ubuf__ uint16_t *)rowScaleReciprocalTensor.GetPhyAddr();
        ComputeRowScaleOcpSingleAxis(static_cast<uint16_t>(tileRowLength_), static_cast<uint16_t>(desc.calcRow),
                                     mergedAddr, rowScaleAddr, rowScaleReciprocalAddr);
        if constexpr (IsSameType<rowDataDtype, fp4x2_e2m1_t>::value ||
                      IsSameType<rowDataDtype, fp4x2_e1m2_t>::value) {
            ComputeRowDataToFp4(static_cast<uint16_t>(tileRowLength_), static_cast<uint16_t>(desc.calcRow),
                                mergedAddr, rowScaleReciprocalAddr, rowDataAddr);
        } else {
            ComputeRowDataToFp8(static_cast<uint16_t>(tileRowLength_), static_cast<uint16_t>(desc.calcRow),
                                mergedAddr, rowScaleReciprocalAddr, rowDataAddr);
        }
        rowScaleQueue_.template EnQue(rowScaleTensor);
        rowDataQueue_.template EnQue(rowDataTensor);

        int64_t rowDataOutOffset = desc.absRowStart * rowLength_ + desc.colOffset;
        int64_t rowScaleOutOffset = desc.absRowStart * rowScaleElementsPerRow_ + desc.colOffset / BLOCK_SIZE;
        CopyOutRowOnly(rowDataOutOffset, rowScaleOutOffset, desc.calcRow, desc.calcCol);
    }
}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::CopyInClaGateBatch(
    int64_t firstSegment, int64_t segmentCount)
{
    DataCopyPadExtParams<xDtype> pad = {false, 0, 0, 0};
    // Gate first, and enqueue it on its own.  The batch merge consumes the gate
    // before the activation (the sigmoid stage runs first), so releasing the tiny
    // gate burst independently lets the vector start on it without waiting for the
    // two large activation bursts to land.
    // The gate tensor is [T, N] and one segment covers exactly headsPerTileRow_
    // heads of that flattened (token, head) order, so gate index =
    // segment * headsPerTileRow_ stays valid even when a segment crosses a token.
    LocalTensor<xDtype> gateInput = gateInQueue_.template AllocTensor<xDtype>();
    int64_t firstHead = firstSegment * headsPerTileRow_;
    int64_t gateCount = segmentCount * headsPerTileRow_;
    uint32_t gateBytes = static_cast<uint32_t>(gateCount * sizeof(xDtype));
    DataCopyExtParams gateCopy = {1, gateBytes, 0, 0, 0};
    DataCopyPad(gateInput, globalGateGm_[firstHead], gateCopy, pad);
    DataCopyPad(gateInput[gateSideOffset_], localGateGm_[firstHead], gateCopy, pad);
    gateInQueue_.template EnQue(gateInput);

    LocalTensor<xDtype> activationInput = activationInQueue_.template AllocTensor<xDtype>();
    int64_t srcOffset = firstSegment * tileRowLength_;
    uint32_t totalBytes = static_cast<uint32_t>(segmentCount * tileRowLength_ * sizeof(xDtype));
    DataCopyExtParams contiguousCopy = {1, totalBytes, 0, 0, 0};
    DataCopyPad(activationInput, globalOutGm_[srcOffset], contiguousCopy, pad);
    DataCopyPad(activationInput[halfBufferElemCount_], localOutGm_[srcOffset], contiguousCopy, pad);
    activationInQueue_.template EnQue(activationInput);
}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void
ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::ComputeSigmoidSingleAxis(
    __ubuf__ xDtype *globalGateRow, __ubuf__ xDtype *localGateRow, uint16_t gateCount)
{
    asc_vf_call<ComputeSigmoidSingleAxisVF<xDtype, rowDataDtype, roundMode, scaleAlg>>(
        globalGateRow, localGateRow, gateCount,
        (__ubuf__ uint8_t *)sigmoidBroadcastBuf_.template Get<float>().GetPhyAddr(), gateSideOffset_);
}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void
ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::ComputeClaGateSingleAxisD256(
    __ubuf__ xDtype *globalAddr, __ubuf__ xDtype *localAddr, __ubuf__ xDtype *outputAddr, uint16_t calcRows)
{
    asc_vf_call<ComputeClaGateSingleAxisD256VF<xDtype, rowDataDtype, roundMode, scaleAlg>>(
        globalAddr, localAddr, outputAddr, calcRows, tileRowLength_,
        (__ubuf__ uint8_t *)sigmoidBroadcastBuf_.template Get<float>().GetPhyAddr(), gateSideOffset_);
}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void
ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::ComputeClaGateSingleAxisD128(
    __ubuf__ xDtype *globalAddr, __ubuf__ xDtype *localAddr, __ubuf__ xDtype *outputAddr, uint16_t calcRows)
{
    asc_vf_call<ComputeClaGateSingleAxisD128VF<xDtype, rowDataDtype, roundMode, scaleAlg>>(
        globalAddr, localAddr, outputAddr, calcRows,
        (__ubuf__ uint8_t *)sigmoidBroadcastBuf_.template Get<float>().GetPhyAddr(), gateSideOffset_);
}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::ProcessBatchChunk(
    int64_t firstSegment, int64_t segmentCount)
{
    CopyInClaGateBatch(firstSegment, segmentCount);

    // The gate copy is tiny and the merge consumes the gate first, so dequeue the
    // gate on its own and run the sigmoid stage while the two activation bursts
    // are still in flight; only then wait for the activation buffers.
    LocalTensor<xDtype> gateInput = gateInQueue_.template DeQue<xDtype>();
    auto globalGateAddr = (__ubuf__ xDtype *)gateInput.GetPhyAddr();
    auto localGateAddr = (__ubuf__ xDtype *)gateInput[gateSideOffset_].GetPhyAddr();
    ComputeSigmoidSingleAxis(globalGateAddr, localGateAddr,
                             static_cast<uint16_t>(segmentCount * headsPerTileRow_));
    // The sigmoid stage is the only consumer of the gate tensors (the merge reads
    // the sigmoid scratch), so release the gate slot now: the producer may start
    // the next batch's gate copy while this batch's merge is still running.
    gateInQueue_.template FreeTensor(gateInput);

    LocalTensor<xDtype> activationInput = activationInQueue_.template DeQue<xDtype>();
    LocalTensor<xDtype> mergedResult = mergedClaGateBuf_.template Get<xDtype>();
    auto globalAddr = (__ubuf__ xDtype *)activationInput.GetPhyAddr();
    auto localAddr = (__ubuf__ xDtype *)activationInput[halfBufferElemCount_].GetPhyAddr();
    auto mergedAddr = (__ubuf__ xDtype *)mergedResult.GetPhyAddr();
    if (headSize_ == D128_HEAD_ELEMS) {
        ComputeClaGateSingleAxisD128(globalAddr, localAddr, mergedAddr, static_cast<uint16_t>(segmentCount));
    } else {
        ComputeClaGateSingleAxisD256(globalAddr, localAddr, mergedAddr, static_cast<uint16_t>(segmentCount));
    }

    activationInQueue_.template FreeTensor(activationInput);

    if constexpr (scaleAlg == TPL_SCALE_ALG_0) {
        // Every segment of a batch is full width, so merged data and row-scale
        // bytes are contiguous across the whole batch.  Process all segments in
        // one VF invocation so constant setup, queue synchronization and GM
        // copy-out are amortized, matching the core strategy used by DynamicMxQuant.
        LocalTensor<uint8_t> rowScaleTensor = rowScaleQueue_.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> rowDataTensor = rowDataQueue_.template AllocTensor<uint8_t>();
        LocalTensor<uint16_t> rowScaleReciprocalTensor = rowScaleReciprocalBuf_.template Get<uint16_t>();
        auto rowDataAddr = (__ubuf__ uint8_t *)rowDataTensor.GetPhyAddr();
        auto rowScaleAddr = (__ubuf__ uint8_t *)rowScaleTensor.GetPhyAddr();
        auto rowScaleReciprocalAddr = (__ubuf__ uint16_t *)rowScaleReciprocalTensor.GetPhyAddr();

        // Single-axis reuses the (unused) column-reciprocal buffer as the
        // compact per-MX-block max-exp scratch.
        LocalTensor<uint16_t> maxExpTensor = colScaleReciprocalBuf_.template Get<uint16_t>();
        auto maxExpAddr = (__ubuf__ uint16_t *)maxExpTensor.GetPhyAddr();
        ComputeRowScaleOcpBatchCompact(static_cast<uint16_t>(segmentCount), mergedAddr, rowScaleAddr,
                                        rowScaleReciprocalAddr, maxExpAddr);
        if constexpr (IsSameType<rowDataDtype, fp4x2_e2m1_t>::value ||
                      IsSameType<rowDataDtype, fp4x2_e1m2_t>::value) {
            ComputeRowDataToFp4(static_cast<uint16_t>(tileRowLength_), static_cast<uint16_t>(segmentCount), mergedAddr,
                                rowScaleReciprocalAddr, rowDataAddr, ONCE_ROW_LEN / BLOCK_SIZE);
        } else {
            ComputeRowDataToFp8Compact(static_cast<uint16_t>(segmentCount), mergedAddr, rowScaleReciprocalAddr,
                                       rowDataAddr);
        }

        rowScaleQueue_.template EnQue(rowScaleTensor);
        rowDataQueue_.template EnQue(rowDataTensor);

        int64_t rowDataOutOffset = firstSegment * tileRowLength_;
        int64_t rowScaleOutOffset = firstSegment * (tileRowLength_ / BLOCK_SIZE);
        CopyOutRowOnlyBatch(rowDataOutOffset, rowScaleOutOffset, segmentCount);
        return;
    }

    if constexpr (scaleAlg == TPL_SCALE_ALG_1) {
        // cuBLAS FP8 uses the same compact three-stage organization as
        // DynamicMxQuant: compact amax, batch scale/reciprocal, batch data.
        LocalTensor<uint8_t> rowScaleTensor = rowScaleQueue_.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> rowDataTensor = rowDataQueue_.template AllocTensor<uint8_t>();
        LocalTensor<uint16_t> rowScaleReciprocalTensor = rowScaleReciprocalBuf_.template Get<uint16_t>();
        // Single-axis reuses the (unused) column-reciprocal buffer as the
        // compact per-MX-block absmax scratch.
        LocalTensor<uint16_t> absMaxTensor = colScaleReciprocalBuf_.template Get<uint16_t>();
        auto rowDataAddr = (__ubuf__ uint8_t *)rowDataTensor.GetPhyAddr();
        auto rowScaleAddr = (__ubuf__ uint8_t *)rowScaleTensor.GetPhyAddr();
        auto rowScaleReciprocalAddr = (__ubuf__ uint16_t *)rowScaleReciprocalTensor.GetPhyAddr();
        auto absMaxAddr = (__ubuf__ uint16_t *)absMaxTensor.GetPhyAddr();
        ComputeRowScaleCuBLASSingleAxis<true>(static_cast<uint16_t>(tileRowLength_),
                                              static_cast<uint16_t>(segmentCount), mergedAddr, rowDataAddr, rowScaleAddr,
                                              rowScaleReciprocalAddr, absMaxAddr);
        rowScaleQueue_.template EnQue(rowScaleTensor);
        rowDataQueue_.template EnQue(rowDataTensor);

        int64_t rowDataOutOffset = firstSegment * tileRowLength_;
        int64_t rowScaleOutOffset = firstSegment * (tileRowLength_ / BLOCK_SIZE);
        CopyOutRowOnlyBatch(rowDataOutOffset, rowScaleOutOffset, segmentCount);
        return;
    }

}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void
ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::CopyOutRowOnlyBatch(
    int64_t rowDataOutOffset, int64_t rowScaleOutOffset, int64_t segmentCount)
{
    LocalTensor<uint8_t> rowDataLocal = rowDataQueue_.template DeQue<uint8_t>();
    LocalTensor<uint8_t> rowScaleLocal = rowScaleQueue_.template DeQue<uint8_t>();

    int64_t dataBytesPerSegment = tileRowLength_;
    int64_t rowDataOutOffsetNow = rowDataOutOffset;
    if constexpr (IsSameType<rowDataDtype, fp4x2_e2m1_t>::value ||
                  IsSameType<rowDataDtype, fp4x2_e1m2_t>::value) {
        dataBytesPerSegment /= DIGIT_TWO;
        rowDataOutOffsetNow /= DIGIT_TWO;
    }

    DataCopyExtParams rowDataCopy = {1, static_cast<uint32_t>(segmentCount * dataBytesPerSegment), 0, 0, 0};
    DataCopyPad(rowDataGm_[rowDataOutOffsetNow], rowDataLocal, rowDataCopy);

    constexpr uint32_t SCALE_BYTES_PER_SEGMENT = ONCE_ROW_LEN / BLOCK_SIZE;
    // Full-width OCP batches produce dense scale bytes for both FP8 and FP4.
    DataCopyExtParams rowScaleCopy = {
        1, static_cast<uint32_t>(segmentCount * SCALE_BYTES_PER_SEGMENT), 0, 0, 0};
    DataCopyPad(rowScaleGm_[rowScaleOutOffset], rowScaleLocal, rowScaleCopy);
    PipeBarrier<PIPE_MTE3>();

    rowDataQueue_.template FreeTensor(rowDataLocal);
    rowScaleQueue_.template FreeTensor(rowScaleLocal);
}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void
ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::ComputeRowScaleOcpBatchCompact(
    uint16_t blockCount, __ubuf__ xDtype *xAddr, __ubuf__ uint8_t *rowScaleAddr,
    __ubuf__ uint16_t *rowScaleReciprocalAddr, __ubuf__ uint16_t *maxExpAddr)
{
    asc_vf_call<ComputeRowScaleOcpBatchCompactVF<xDtype, rowDataDtype, roundMode, scaleAlg>>(
        blockCount, xAddr, rowScaleAddr, rowScaleReciprocalAddr, maxExpAddr, outputDtypeMaxExp_);
}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void
ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::ComputeRowDataToFp8Compact(
    uint16_t blockCount, __ubuf__ xDtype *xAddr, __ubuf__ uint16_t *rowScaleReciprocalAddr,
    __ubuf__ uint8_t *rowDataAddr)
{
    asc_vf_call<ComputeRowDataToFp8CompactVF<xDtype, rowDataDtype, roundMode, scaleAlg>>(
        blockCount, xAddr, rowScaleReciprocalAddr, rowDataAddr);
}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void
ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::ComputeRowScaleOcpSingleAxis(
    uint16_t dataLen, uint16_t blockCount, __ubuf__ xDtype *xAddr, __ubuf__ uint8_t *rowScaleAddr,
    __ubuf__ uint16_t *rowScaleReciprocalAddr)
{
    asc_vf_call<ComputeRowScaleOcpSingleAxisVF<xDtype, rowDataDtype, roundMode, scaleAlg>>(
        dataLen, blockCount, xAddr, rowScaleAddr, rowScaleReciprocalAddr, outputDtypeMaxExp_);
}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
template <bool compactLayout>
__aicore__ inline void
ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::ComputeRowScaleCuBLASSingleAxis(
    uint16_t dataLen, uint16_t blockCount, __ubuf__ xDtype *xAddr, __ubuf__ uint8_t *rowDataAddr,
    __ubuf__ uint8_t *rowScaleAddr, __ubuf__ uint16_t *rowScaleReciprocalAddr, __ubuf__ uint16_t *absMaxAddr)
{
    PipeBarrier<PIPE_V>();
    asc_vf_call<ComputeRowScaleCuBLASSingleAxisVF<xDtype, rowDataDtype, roundMode, scaleAlg, compactLayout>>(
        dataLen, blockCount, xAddr, rowDataAddr, rowScaleAddr, rowScaleReciprocalAddr, absMaxAddr, outputDtypeInvMax_);
}

template <typename xDtype, typename rowDataDtype, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void ClaGateQuantTailAxisBase<xDtype, rowDataDtype, roundMode, scaleAlg>::CopyOutRowOnly(
    int64_t rowDataOutOffset, int64_t rowScaleOutOffset, int64_t blockCount, int64_t dataLen)
{
    uint16_t outBurst = static_cast<uint16_t>(blockCount);
    uint32_t outBlockLen = 0;
    uint32_t srcStride = 0;
    uint32_t dstStride = 0;
    int64_t rowDataOutOffsetNow = rowDataOutOffset;

    if constexpr (IsSameType<rowDataDtype, fp4x2_e2m1_t>::value || IsSameType<rowDataDtype, fp4x2_e1m2_t>::value) {
        outBlockLen = static_cast<uint32_t>(dataLen / DIGIT_TWO * sizeof(uint8_t));
        srcStride = static_cast<uint32_t>((tileRowLength_ - dataLen) / DIGIT_TWO * sizeof(uint8_t) / UB_BLOCK_SIZE);
        dstStride = static_cast<uint32_t>((rowLength_ - dataLen) / DIGIT_TWO * sizeof(uint8_t));
        rowDataOutOffsetNow = rowDataOutOffset / DIGIT_TWO;
    } else {
        outBlockLen = static_cast<uint32_t>(dataLen * sizeof(uint8_t));
        srcStride = static_cast<uint32_t>((tileRowLength_ - dataLen) * sizeof(rowDataDtype) / UB_BLOCK_SIZE);
        dstStride = static_cast<uint32_t>((rowLength_ - dataLen) * sizeof(uint8_t));
    }

    DataCopyExtParams rowDataCopyOutParams = {outBurst, outBlockLen, srcStride, dstStride, 0};
    int64_t dataLenAlign = ops::CeilDiv(dataLen, DOUBLE_BLOCK_SIZE) * DOUBLE_BLOCK_SIZE;
    uint32_t rowScaleOutLen = static_cast<uint32_t>(dataLenAlign / BLOCK_SIZE);
    DataCopyExtParams rowScaleCopyOutParams = {
        outBurst, rowScaleOutLen, static_cast<uint32_t>(0),
        static_cast<uint32_t>(ops::CeilAlign(rowLength_, DOUBLE_BLOCK_SIZE) / BLOCK_SIZE - rowScaleOutLen),
        static_cast<uint32_t>(0)};

    LocalTensor<uint8_t> rowDataLocal = rowDataQueue_.template DeQue<uint8_t>();
    DataCopyPad(rowDataGm_[rowDataOutOffsetNow], rowDataLocal, rowDataCopyOutParams);
    rowDataQueue_.FreeTensor(rowDataLocal);

    LocalTensor<uint8_t> rowScaleLocal = rowScaleQueue_.template DeQue<uint8_t>();
    DataCopyPad(rowScaleGm_[rowScaleOutOffset], rowScaleLocal, rowScaleCopyOutParams);
    rowScaleQueue_.FreeTensor(rowScaleLocal);

}

} // namespace ClaGateQuant

#endif // OPS_NN_CLA_GATE_QUANT_SINGLE_AXIS_H
