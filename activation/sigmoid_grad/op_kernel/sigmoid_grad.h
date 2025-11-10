/*!
 * \file sigmoid_grad_queue.h
 * \brief Queue-based implementation for better performance
 */

#ifndef SIGMOID_GRAD_QUEUE_H
#define SIGMOID_GRAD_QUEUE_H

#include <type_traits>
#include "kernel_operator.h"

namespace SigmoidGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;  // 单 buffer，无 ping-pong
constexpr int64_t TILE_LENGTH = 8 * 1024;

template <typename T>
class SigmoidGradQueue
{
public:
    __aicore__ inline SigmoidGradQueue(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, 
                                const SigmoidGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t length);
    __aicore__ inline void Compute(int64_t length);
    __aicore__ inline void CopyOut(int64_t offset, int64_t length);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueGradOut;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueOutput;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queueGradIn;
    TQue<QuePosition::VECCALC, BUFFER_NUM> queueTmp;  // 临时计算 buffer

    GlobalTensor<T> inputGMX;  // grad_output
    GlobalTensor<T> inputGMY;  // output
    GlobalTensor<T> outputGMZ; // grad_input

    int64_t elementNum;
    int64_t blockIdx;
    int64_t needCoreNum;
};

template <typename T>
__aicore__ inline void SigmoidGradQueue<T>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, const SigmoidGradTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    inputGMY.SetGlobalBuffer((__gm__ T*)y);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z);

    elementNum = tilingData->elementNum;
    needCoreNum = tilingData->needCoreNum;
    blockIdx = GetBlockIdx();

    // 初始化 Queue，框架自动管理 buffer
    pipe.InitBuffer(queueGradOut, BUFFER_NUM, TILE_LENGTH * sizeof(float));
    pipe.InitBuffer(queueOutput, BUFFER_NUM, TILE_LENGTH * sizeof(float));
    pipe.InitBuffer(queueGradIn, BUFFER_NUM, TILE_LENGTH * sizeof(float));
    pipe.InitBuffer(queueTmp, BUFFER_NUM, TILE_LENGTH * sizeof(float));
}

template <typename T>
__aicore__ inline void SigmoidGradQueue<T>::CopyIn(int64_t offset, int64_t length)
{
    LocalTensor<float> gradOutLocal = queueGradOut.AllocTensor<float>();
    LocalTensor<float> outputLocal = queueOutput.AllocTensor<float>();

    if (std::is_same_v<T, float>) {
        // float 类型直接拷贝
        DataCopy(gradOutLocal, inputGMX[offset], length);
        DataCopy(outputLocal, inputGMY[offset], length);
    } else {
        // FP16/BF16 需要先拷贝再转换
        LocalTensor<T> gradOutTmp = queueGradOut.AllocTensor<T>();
        LocalTensor<T> outputTmp = queueOutput.AllocTensor<T>();
        
        DataCopy(gradOutTmp, inputGMX[offset], length);
        DataCopy(outputTmp, inputGMY[offset], length);
        
        Cast(gradOutLocal, gradOutTmp, RoundMode::CAST_NONE, length);
        Cast(outputLocal, outputTmp, RoundMode::CAST_NONE, length);
        
        queueGradOut.FreeTensor(gradOutTmp);
        queueOutput.FreeTensor(outputTmp);
    }

    queueGradOut.EnQue(gradOutLocal);
    queueOutput.EnQue(outputLocal);
}

template <typename T>
__aicore__ inline void SigmoidGradQueue<T>::Compute(int64_t length)
{
    LocalTensor<float> gradOut = queueGradOut.DeQue<float>();
    LocalTensor<float> output = queueOutput.DeQue<float>();
    LocalTensor<float> gradIn = queueGradIn.AllocTensor<float>();
    LocalTensor<float> tmp = queueTmp.AllocTensor<float>();

    // grad_input = grad_output * output * (1 - output)
    Duplicate(tmp, float(1.0), length);
    Sub(tmp, tmp, output, length);           // tmp = 1 - output
    Mul(tmp, output, tmp, length);           // tmp = output * (1 - output)
    Mul(gradIn, gradOut, tmp, length);       // gradIn = gradOut * tmp

    queueGradIn.EnQue(gradIn);
    queueTmp.FreeTensor(tmp);
    queueGradOut.FreeTensor(gradOut);
    queueOutput.FreeTensor(output);
}

template <typename T>
__aicore__ inline void SigmoidGradQueue<T>::CopyOut(int64_t offset, int64_t length)
{
    LocalTensor<float> gradInLocal = queueGradIn.DeQue<float>();

    if (std::is_same_v<T, float>) {
        DataCopy(outputGMZ[offset], gradInLocal, length);
    } else {
        LocalTensor<T> gradInTmp = queueGradIn.AllocTensor<T>();
        RoundMode mode = std::is_same_v<T, half> ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
        Cast(gradInTmp, gradInLocal, mode, length);
        DataCopy(outputGMZ[offset], gradInTmp, length);
        queueGradIn.FreeTensor(gradInTmp);
    }

    queueGradIn.FreeTensor(gradInLocal);
}

template <typename T>
__aicore__ inline void SigmoidGradQueue<T>::Process()
{
    if (blockIdx >= needCoreNum) {
        return;
    }

    // 计算每个核的数据范围
    int64_t perCoreLength = elementNum / needCoreNum;
    int64_t remain = elementNum % needCoreNum;
    
    int64_t startOffset = blockIdx * perCoreLength;
    int64_t coreLength = perCoreLength;
    
    if (blockIdx < remain) {
        startOffset += blockIdx;
        coreLength += 1;
    } else {
        startOffset += remain;
    }

    // 按 TILE_LENGTH 分块处理
    int64_t loopCount = coreLength / TILE_LENGTH;
    int64_t lastLength = coreLength % TILE_LENGTH;

    for (int64_t i = 0; i < loopCount; i++) {
        int64_t offset = startOffset + i * TILE_LENGTH;
        CopyIn(offset, TILE_LENGTH);
        Compute(TILE_LENGTH);
        CopyOut(offset, TILE_LENGTH);
    }

    // 处理余数
    if (lastLength > 0) {
        int64_t offset = startOffset + loopCount * TILE_LENGTH;
        CopyIn(offset, lastLength);
        Compute(lastLength);
        CopyOut(offset, lastLength);
    }
}

} // namespace SigmoidGrad
#endif // SIGMOID_GRAD_QUEUE_H
