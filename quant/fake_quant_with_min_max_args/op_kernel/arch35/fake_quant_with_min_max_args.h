#ifndef FAKE_QUANT_WITH_MIN_MAX_ARGS_H
#define FAKE_QUANT_WITH_MIN_MAX_ARGS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fake_quant_with_min_max_args_tiling_data.h"
#include "fake_quant_with_min_max_args_tiling_key.h"

namespace NsFakeQuantWithMinMaxArgs {

using namespace AscendC;

template <typename T, int BUFFER_MODE>
class FakeQuantWithMinMaxArgs {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

public:
    __aicore__ inline FakeQuantWithMinMaxArgs() {};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const FakeQuantWithMinMaxArgsTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    TBuf<QuePosition::VECCALC> tmpBuf;

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;

    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
    int64_t tileNum_ = 0;
    int64_t tailLength_ = 0;
    float nudgedMin_ = 0.0f;
    float nudgedMax_ = 0.0f;
    float scale_ = 0.0f;
    float invScale_ = 0.0f;
};

template <typename T, int BUFFER_MODE>
__aicore__ inline void FakeQuantWithMinMaxArgs<T, BUFFER_MODE>::Init(
    GM_ADDR x, GM_ADDR y, const FakeQuantWithMinMaxArgsTilingData* tilingData)
{
    int64_t totalLength = tilingData->totalLength;
    tileLength_ = tilingData->tileLength;
    tileNum_ = tilingData->tileNum;
    tailLength_ = tilingData->tailLength;
    nudgedMin_ = tilingData->nudgedMin;
    nudgedMax_ = tilingData->nudgedMax;
    scale_ = tilingData->scale;
    invScale_ = tilingData->invScale;

    // Calculate per-core block
    int64_t blockFactor = static_cast<int64_t>(tileLength_) * tileNum_;
    int64_t blockOffset = blockFactor * AscendC::GetBlockIdx();
    int64_t remainderLength = totalLength - blockOffset;
    blockLength_ = (remainderLength > blockFactor) ? blockFactor : remainderLength;

    xGm.SetGlobalBuffer((__gm__ T*)x + blockOffset, blockLength_);
    yGm.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength_);

    pipe.InitBuffer(inputQueue, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf, tilingData->floorTmpSize);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FakeQuantWithMinMaxArgs<T, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueue.template AllocTensor<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(xLocal, xGm[progress * tileLength_], copyParams, {false, 0, 0, 0});
    inputQueue.EnQue(xLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FakeQuantWithMinMaxArgs<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueue.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueue.template AllocTensor<T>();
    AscendC::LocalTensor<uint8_t> tmpLocal = tmpBuf.Get<uint8_t>();

    // 1. Clamp lower: max(x, nudgedMin)
    AscendC::Maxs(xLocal, xLocal, nudgedMin_, currentNum);
    // 2. Clamp upper: min(x, nudgedMax)
    AscendC::Mins(xLocal, xLocal, nudgedMax_, currentNum);
    // 3. Shift: x - nudgedMin
    AscendC::Adds(xLocal, xLocal, -nudgedMin_, currentNum);
    // 4. Scale: x * invScale
    AscendC::Muls(xLocal, xLocal, invScale_, currentNum);
    // 5. Add 0.5
    AscendC::Adds(xLocal, xLocal, 0.5f, currentNum);
    // 6. Floor (src != dst required, tmpBuffer typed as uint8_t)
    AscendC::Floor(yLocal, xLocal, tmpLocal, currentNum);
    // 7. De-scale: result * scale
    AscendC::Muls(yLocal, yLocal, scale_, currentNum);
    // 8. Shift back: result + nudgedMin
    AscendC::Adds(yLocal, yLocal, nudgedMin_, currentNum);

    outputQueue.template EnQue<T>(yLocal);
    inputQueue.FreeTensor(xLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FakeQuantWithMinMaxArgs<T, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outputQueue.template DeQue<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(yGm[progress * tileLength_], yLocal, copyParams);
    outputQueue.FreeTensor(yLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FakeQuantWithMinMaxArgs<T, BUFFER_MODE>::Process()
{
    int64_t loopCount = (blockLength_ + tileLength_ - 1) / tileLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - tileLength_ * i) : tileLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsFakeQuantWithMinMaxArgs
#endif // FAKE_QUANT_WITH_MIN_MAX_ARGS_H
