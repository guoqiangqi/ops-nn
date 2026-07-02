/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 */

#ifndef RE_LU_GRAD_NORMAL_H
#define RE_LU_GRAD_NORMAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "re_lu_grad_tiling_data.h"

namespace NsReLUGrad {

using namespace AscendC;

constexpr int32_t RE_LU_GRAD_BUFFER_NUM = 2;

template<typename T>
class ReLUGradNormal {
public:
    __aicore__ inline ReLUGradNormal() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const ReLUGradTilingData* tilingData)
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        uint64_t coreIdx = AscendC::GetBlockIdx();
        this->totalLength = tilingData->totalLength;
        this->ubPartDataNum = tilingData->ubPartDataNum;

        if (tilingData->tailBlockNum > 0) {
            if (coreIdx < tilingData->tailBlockNum) {
                this->coreDataNum = tilingData->bigCoreDataNum;
                this->tileNum = tilingData->bigCoreLoopNum;
                this->tailDataNum = tilingData->bigCoreTailDataNum;
                this->globalOffset = coreIdx * tilingData->bigCoreDataNum;
            } else {
                this->coreDataNum = tilingData->smallCoreDataNum;
                this->tileNum = tilingData->smallCoreLoopNum;
                this->tailDataNum = tilingData->smallCoreTailDataNum;
                this->globalOffset = tilingData->tailBlockNum * tilingData->bigCoreDataNum +
                                     (coreIdx - tilingData->tailBlockNum) * tilingData->smallCoreDataNum;
            }
        } else {
            this->coreDataNum = tilingData->smallCoreDataNum;
            this->tileNum = tilingData->smallCoreLoopNum;
            this->tailDataNum = tilingData->smallCoreTailDataNum;
            this->globalOffset = coreIdx * tilingData->smallCoreDataNum;
        }

        xGm.SetGlobalBuffer((__gm__ T*)x, this->totalLength);
        yGm.SetGlobalBuffer((__gm__ T*)y, this->totalLength);
        zGm.SetGlobalBuffer((__gm__ T*)z, this->totalLength);

        if constexpr (!(std::is_same_v<T, int32_t> || std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t>)) {
            pipe.InitBuffer(xQueue, RE_LU_GRAD_BUFFER_NUM, this->ubPartDataNum * sizeof(T));
            pipe.InitBuffer(yQueue, RE_LU_GRAD_BUFFER_NUM, this->ubPartDataNum * sizeof(T));
            pipe.InitBuffer(zQueue, RE_LU_GRAD_BUFFER_NUM, this->ubPartDataNum * sizeof(T));
            pipe.InitBuffer(tmpBuf0, this->ubPartDataNum * sizeof(uint8_t));
            if constexpr (std::is_same_v<T, bfloat16_t>) {
                pipe.InitBuffer(bufXFloat, this->ubPartDataNum * sizeof(float));
                pipe.InitBuffer(bufYFloat, this->ubPartDataNum * sizeof(float));
                pipe.InitBuffer(bufZFloat, this->ubPartDataNum * sizeof(float));
            }
        }
    }

    __aicore__ inline void Process()
    {
        if constexpr (std::is_same_v<T, int32_t> || std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t>) {
            T zero = static_cast<T>(0);
            for (uint64_t i = 0; i < this->coreDataNum; ++i) {
                uint64_t index = this->globalOffset + i;
                T xValue = xGm.GetValue(index);
                T yValue = yGm.GetValue(index);
                zGm.SetValue(index, (xValue > zero) ? yValue : zero);
            }
            return;
        }

        int32_t loopCount = static_cast<int32_t>(this->tileNum);
        for (int32_t i = 0; i < loopCount; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        this->processDataNum = (progress == static_cast<int32_t>(this->tileNum) - 1) ?
                               this->tailDataNum : this->ubPartDataNum;
        uint64_t offset = this->globalOffset + static_cast<uint64_t>(progress) * this->ubPartDataNum;
        LocalTensor<T> xLocal = xQueue.AllocTensor<T>();
        LocalTensor<T> yLocal = yQueue.AllocTensor<T>();
        DataCopy(xLocal, xGm[offset], static_cast<uint32_t>(this->processDataNum));
        DataCopy(yLocal, yGm[offset], static_cast<uint32_t>(this->processDataNum));
        xQueue.EnQue(xLocal);
        yQueue.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        this->processDataNum = (progress == static_cast<int32_t>(this->tileNum) - 1) ?
                               this->tailDataNum : this->ubPartDataNum;
        LocalTensor<T> xLocal = xQueue.DeQue<T>();
        LocalTensor<T> yLocal = yQueue.DeQue<T>();
        LocalTensor<T> zLocal = zQueue.AllocTensor<T>();
        LocalTensor<uint8_t> sel = tmpBuf0.Get<uint8_t>();

        if constexpr (std::is_same_v<T, half>) {
            T zero = 0;
            uint64_t mask = processDataNum >= 128 ? 128 : processDataNum;
            int32_t repeat = static_cast<int32_t>((processDataNum + mask - 1) / mask);
            Compares(sel, xLocal, zero, CMPMODE::GT, mask, repeat, UnaryRepeatParams{1, 1, 8, 8});
            Select(zLocal, sel, yLocal, zero, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, repeat,
                   BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            uint32_t n = static_cast<uint32_t>(this->processDataNum);
            LocalTensor<float> xf = bufXFloat.Get<float>();
            LocalTensor<float> yf = bufYFloat.Get<float>();
            LocalTensor<float> zf = bufZFloat.Get<float>();
            Cast(xf, xLocal, RoundMode::CAST_NONE, n);
            Cast(yf, yLocal, RoundMode::CAST_NONE, n);
            Compares(sel, xf, 0.0f, CMPMODE::GT, n);
            Select(zf, sel, yf, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
            Cast(zLocal, zf, RoundMode::CAST_RINT, n);
            bufXFloat.FreeTensor(xf);
            bufYFloat.FreeTensor(yf);
            bufZFloat.FreeTensor(zf);
        } else {
            T zero = 0;
            uint64_t mask = processDataNum >= 64 ? 64 : processDataNum;
            int32_t repeat = static_cast<int32_t>((processDataNum + mask - 1) / mask);
            Compares(sel, xLocal, zero, CMPMODE::GT, mask, repeat, UnaryRepeatParams{1, 1, 8, 8});
            Select(zLocal, sel, yLocal, zero, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, repeat,
                   BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        }

        zQueue.EnQue<T>(zLocal);
        xQueue.FreeTensor(xLocal);
        yQueue.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        this->processDataNum = (progress == static_cast<int32_t>(this->tileNum) - 1) ?
                               this->tailDataNum : this->ubPartDataNum;
        uint64_t offset = this->globalOffset + static_cast<uint64_t>(progress) * this->ubPartDataNum;
        LocalTensor<T> zLocal = zQueue.DeQue<T>();
        DataCopy(zGm[offset], zLocal, static_cast<uint32_t>(this->processDataNum));
        zQueue.FreeTensor(zLocal);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, RE_LU_GRAD_BUFFER_NUM> xQueue;
    TQue<QuePosition::VECIN, RE_LU_GRAD_BUFFER_NUM> yQueue;
    TQue<QuePosition::VECOUT, RE_LU_GRAD_BUFFER_NUM> zQueue;
    TBuf<QuePosition::VECCALC> tmpBuf0;
    TBuf<QuePosition::VECCALC> bufXFloat;
    TBuf<QuePosition::VECCALC> bufYFloat;
    TBuf<QuePosition::VECCALC> bufZFloat;

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> zGm;
    uint64_t totalLength;
    uint64_t globalOffset;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t ubPartDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

} // namespace NsReLUGrad

#endif // RE_LU_GRAD_NORMAL_H
