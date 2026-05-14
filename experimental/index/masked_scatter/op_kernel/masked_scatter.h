/**
 * MaskedScatter AscendC Kernel Definition
 */
#ifndef __MASKED_SCATTER_H__
#define __MASKED_SCATTER_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "masked_scatter_tiling_data.h"
#include "masked_scatter_tiling_key.h"

using namespace AscendC;

namespace NsMaskedScatter {

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t ALIGN_BYTES = 32;

constexpr uint32_t TILING_KEY_SCALAR = 0;
constexpr uint32_t TILING_KEY_TENSOR = 1;

template <typename T>
class MaskedScatterOp {
public:
    __aicore__ inline MaskedScatterOp() {}
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y,
        const MaskedScatterTilingData* t);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t dataNum);
    __aicore__ inline void ComputeScalar(uint32_t offset, uint32_t dataNum);
    __aicore__ inline void ComputeTensor(uint32_t offset, uint32_t dataNum);
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t dataNum);

private:
    TPipe pipe;
    uint32_t coreId_;
    uint32_t coreNum_;
    uint32_t totalElements_;
    uint32_t updatesElements_;
    uint32_t coreDataNum_;
    uint32_t tileNum_;
    uint32_t tileSize_;
    uint32_t tailDataNum_;
    uint32_t tilingKey_;
    uint32_t updIdx_;           // Cross-tile persistent updates index (member, not local!)
    uint32_t coreUpdateStride_; // Approx updates per core

    GlobalTensor<T> xGm_;
    GlobalTensor<uint8_t> maskGm_;
    GlobalTensor<T> updatesGm_;
    GlobalTensor<T> yGm_;

    TQue<TPosition::VECIN, BUFFER_NUM> xInQue_;
    TQue<TPosition::VECIN, BUFFER_NUM> maskInQue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> yOutQue_;
};

template <typename T>
__aicore__ inline void MaskedScatterOp<T>::Init(
    GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y,
    const MaskedScatterTilingData* t)
{
    totalElements_  = t->totalElements;
    updatesElements_ = t->updatesElements;
    coreDataNum_   = t->coreDataNum;
    tileNum_       = t->tileNum;
    tileSize_      = t->tileSize;
    tailDataNum_   = t->tailDataNum;
    coreNum_       = t->coreNum;
    tilingKey_     = t->tilingKey;
    coreUpdateStride_ = t->coreUpdateStride;

    coreId_ = GetBlockIdx();

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    maskGm_.SetGlobalBuffer((__gm__ uint8_t*)mask);
    updatesGm_.SetGlobalBuffer((__gm__ T*)updates);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    uint32_t xByteSize = tileSize_ * sizeof(T);
    uint32_t maskByteSize = tileSize_ * sizeof(uint8_t);
    uint32_t xAllocSize = (xByteSize + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
    uint32_t maskAllocSize = (maskByteSize + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;

    pipe.InitBuffer(xInQue_, BUFFER_NUM, xAllocSize);
    pipe.InitBuffer(maskInQue_, BUFFER_NUM, maskAllocSize);
    pipe.InitBuffer(yOutQue_, BUFFER_NUM, xAllocSize);

    // Per-core updates starting offset: scan prior-cores' mask entries for True count
    // This ensures each core starts reading updates from the correct global position
    uint32_t coreOffset = coreId_ * coreDataNum_;
    updIdx_ = 0;
    for (uint32_t i = 0; i < coreOffset; i++) {
        if (maskGm_.GetValue(i) != 0) {
            updIdx_++;
        }
    }
}

template <typename T>
__aicore__ inline void MaskedScatterOp<T>::CopyIn(uint32_t offset, uint32_t dataNum)
{
    LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
    LocalTensor<uint8_t> maskLocal = maskInQue_.AllocTensor<uint8_t>();

    DataCopyExtParams xCopyParams{1, static_cast<uint32_t>(sizeof(T) * dataNum), 0, 0, 0};
    DataCopyPadExtParams<T> xPadParams{true, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[offset], xCopyParams, xPadParams);

    DataCopyExtParams maskCopyParams{1, static_cast<uint32_t>(sizeof(uint8_t) * dataNum), 0, 0, 0};
    DataCopyPadExtParams<uint8_t> maskPadParams{true, 0, 0, 0};
    DataCopyPad(maskLocal, maskGm_[offset], maskCopyParams, maskPadParams);

    xInQue_.EnQue(xLocal);
    maskInQue_.EnQue(maskLocal);
}

template <typename T>
__aicore__ inline void MaskedScatterOp<T>::ComputeScalar(uint32_t, uint32_t dataNum)
{
    LocalTensor<T> xLocal = xInQue_.DeQue<T>();
    LocalTensor<uint8_t> maskLocal = maskInQue_.DeQue<uint8_t>();
    LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();

    T scalarVal = updatesGm_.GetValue(0);

    for (uint32_t i = 0; i < dataNum; i++) {
        if (maskLocal.GetValue(i) != 0) {
            yLocal.SetValue(i, scalarVal);
        } else {
            yLocal.SetValue(i, xLocal.GetValue(i));
        }
    }

    xInQue_.FreeTensor(xLocal);
    maskInQue_.FreeTensor(maskLocal);
    yOutQue_.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void MaskedScatterOp<T>::ComputeTensor(uint32_t, uint32_t dataNum)
{
    LocalTensor<T> xLocal = xInQue_.DeQue<T>();
    LocalTensor<uint8_t> maskLocal = maskInQue_.DeQue<uint8_t>();
    LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();

    // Use member updIdx_ (persistent across tiles & cores)
    // It was initialized in Init() to this core's correct global offset

    for (uint32_t i = 0; i < dataNum; i++) {
        if (maskLocal.GetValue(i) != 0) {
            if (updIdx_ < updatesElements_) {
                yLocal.SetValue(i, updatesGm_.GetValue(updIdx_));
                updIdx_++;
            } else {
                yLocal.SetValue(i, xLocal.GetValue(i));
            }
        } else {
            yLocal.SetValue(i, xLocal.GetValue(i));
        }
    }

    xInQue_.FreeTensor(xLocal);
    maskInQue_.FreeTensor(maskLocal);
    yOutQue_.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void MaskedScatterOp<T>::CopyOut(uint32_t offset, uint32_t dataNum)
{
    LocalTensor<T> yLocal = yOutQue_.DeQue<T>();
    DataCopyExtParams yCopyParams{1, static_cast<uint32_t>(sizeof(T) * dataNum), 0, 0, 0};
    DataCopyPad(yGm_[offset], yLocal, yCopyParams);
    yOutQue_.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void MaskedScatterOp<T>::Process()
{
    uint32_t coreOffset = coreId_ * coreDataNum_;

    for (uint32_t i = 0; i < tileNum_; i++) {
        uint32_t processDataNum = (i == tileNum_ - 1 && tailDataNum_ > 0)
            ? tailDataNum_ : tileSize_;
        uint32_t tileOffset = coreOffset + i * tileSize_;

        if (tileOffset >= totalElements_) break;
        if (tileOffset + processDataNum > totalElements_) {
            processDataNum = totalElements_ - tileOffset;
        }

        CopyIn(tileOffset, processDataNum);

        if (tilingKey_ == TILING_KEY_SCALAR) {
            ComputeScalar(tileOffset, processDataNum);
        } else {
            ComputeTensor(tileOffset, processDataNum);
        }

        CopyOut(tileOffset, processDataNum);
    }
}

}  // namespace NsMaskedScatter

#endif  // __MASKED_SCATTER_H__
