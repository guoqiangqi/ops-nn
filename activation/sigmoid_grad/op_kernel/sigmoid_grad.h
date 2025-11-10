/*!
 * \file sigmoid_grad.h
 * \brief
 */

#ifndef SIGMOID_GRAD_H
#define SIGMOID_GRAD_H

#include <type_traits>
#include "kernel_operator.h"

namespace SigmoidGrad {

using namespace AscendC;

constexpr int64_t MAX_UB_SIZE = 192 * 1024;
constexpr int64_t PP_ELEMENT_NUM = 8 * 1024;
constexpr int64_t ONE_REPEAT_ELE_NUM_FP32 = 64;
constexpr int64_t ALIGN = 16;

template <typename T>
class SigmoidGradND
{
public:
    TPipe pipe;
    __aicore__ inline SigmoidGradND(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, const SigmoidGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInAndCast(int64_t inputOffset, int64_t dataCount);
    __aicore__ inline void ComputeStep(int64_t dataCount);
    __aicore__ inline void CastAndCopyOut(int64_t outputOffset, int64_t dataCount);

private:
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpTensor;

    LocalTensor<T> x1Tensor;
    LocalTensor<T> x2Tensor;

    LocalTensor<float> x1TensorFp32;
    LocalTensor<float> x2TensorFp32;
    LocalTensor<float> tmpTensorFp32;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t elementNum;
    uint64_t needCoreNum;
    int64_t blockIdx;
    bool useDoubleBuf;

    event_t eventId = EVENT_ID0;
    int64_t pingPongFlag = 0;
    
    // 预计算的 buffer 偏移量，减少标量计算
    int64_t x1Offset0, x2Offset0;
    int64_t x1Offset1, x2Offset1;
    int64_t tmpOffset0, tmpOffset1;
};

template <typename T>
__aicore__ inline void SigmoidGradND<T>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, const SigmoidGradTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    inputGMY.SetGlobalBuffer((__gm__ T*)y);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z);

    elementNum = tilingData->elementNum;
    needCoreNum = tilingData->needCoreNum;

    blockIdx = GetBlockIdx();
    
    // 对于小 shape 关闭 double buffer 以提升性能
    useDoubleBuf = (elementNum > PP_ELEMENT_NUM * 2);
    
    pipe.InitBuffer(ubTBuf, useDoubleBuf ? MAX_UB_SIZE : MAX_UB_SIZE / 2);
    tmpTensor = ubTBuf.Get<uint8_t>();
    
    // 预计算 buffer 偏移量，减少每次循环的标量计算
    int64_t fp32Size = PP_ELEMENT_NUM * sizeof(float);
    int64_t halfBufSize = useDoubleBuf ? MAX_UB_SIZE / 2 : 0;
    
    x1Offset0 = 0;
    x2Offset0 = fp32Size;
    tmpOffset0 = fp32Size * 2;
    
    x1Offset1 = halfBufSize;
    x2Offset1 = halfBufSize + fp32Size;
    tmpOffset1 = halfBufSize + fp32Size * 2;
}

template <typename T>
__aicore__ inline void SigmoidGradND<T>::Process()
{
    if (blockIdx >= needCoreNum) {
        return;
    }

    int64_t totalTimes = elementNum / PP_ELEMENT_NUM;
    int64_t remain = elementNum % PP_ELEMENT_NUM;
    if (remain > 0) {
        totalTimes++;
    }
    int64_t loopNum = totalTimes / needCoreNum;
    int64_t loopRemain = totalTimes % needCoreNum;

    if (loopRemain > 0 && blockIdx < loopRemain) {
        loopNum++;
    }
    int64_t eachCoreStartOffset = loopNum * blockIdx * PP_ELEMENT_NUM;
    if (loopRemain > 0) {
        if (blockIdx >= loopRemain) {
            eachCoreStartOffset += elementNum % (PP_ELEMENT_NUM * needCoreNum);
        }
    }

    int64_t calNum = PP_ELEMENT_NUM;

    int64_t lastCoreNum = loopRemain == 0 ? needCoreNum - 1 : loopRemain - 1;
    pingPongFlag = 0;
    
    if (useDoubleBuf) {
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    } else {
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    
    for (int64_t i = 0; i < loopNum; i++) {
        int64_t localOffset = i * PP_ELEMENT_NUM;

        // 最后一轮的最后一个核处理余数
        if (remain > 0 && i == loopNum - 1 && blockIdx == lastCoreNum) {
            calNum = remain;
        }
        eventId = (useDoubleBuf && pingPongFlag) ? EVENT_ID1 : EVENT_ID0;
        CopyInAndCast(eachCoreStartOffset + localOffset, calNum);

        ComputeStep(calNum);

        CastAndCopyOut(eachCoreStartOffset + localOffset, calNum);

        if (useDoubleBuf) {
            pingPongFlag = 1 - pingPongFlag;
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    if (useDoubleBuf) {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
}

template <typename T>
__aicore__ inline void SigmoidGradND<T>::CopyInAndCast(int64_t inputOffset, int64_t dataCount)
{
    // 使用预计算的偏移量，减少标量计算
    int64_t x1Off = (useDoubleBuf && pingPongFlag) ? x1Offset1 : x1Offset0;
    int64_t x2Off = (useDoubleBuf && pingPongFlag) ? x2Offset1 : x2Offset0;
    
    x1Tensor = tmpTensor[x1Off].ReinterpretCast<T>();
    x2Tensor = tmpTensor[x2Off].ReinterpretCast<T>();
    
    WaitFlag<HardEvent::MTE3_MTE2>(eventId);

    DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    
    if (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
        // 复用 x1Tensor/x2Tensor 空间作为临时 buffer，减少 buffer 分配
        DataCopyPad(x1Tensor, inputGMX[inputOffset], dataCopyParams, padParams);
        DataCopyPad(x2Tensor, inputGMY[inputOffset], dataCopyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);
        
        x1TensorFp32 = x1Tensor.template ReinterpretCast<float>();
        x2TensorFp32 = x2Tensor.template ReinterpretCast<float>();
        
        Cast(x1TensorFp32, x1Tensor, RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
        Cast(x2TensorFp32, x2Tensor, RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
    } else {
        DataCopyPad(x1Tensor, inputGMX[inputOffset], dataCopyParams, padParams);
        DataCopyPad(x2Tensor, inputGMY[inputOffset], dataCopyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);
        
        x1TensorFp32 = x1Tensor.template ReinterpretCast<float>();
        x2TensorFp32 = x2Tensor.template ReinterpretCast<float>();
    }
}

template <typename T>
__aicore__ inline void SigmoidGradND<T>::ComputeStep(int64_t dataCount)
{
    // 计算步骤:
    // grad_input = grad_output * output * (1 - output)
    // x1TensorFp32 是 grad_output (kernel 参数 x，API 第1个参数)
    // x2TensorFp32 是 output (kernel 参数 y，API 第2个参数)
    // 结果写回 x1TensorFp32，最后拷贝到 grad_input

    // 使用预计算的偏移量
    int64_t tmpOff = (useDoubleBuf && pingPongFlag) ? tmpOffset1 : tmpOffset0;
    tmpTensorFp32 = tmpTensor[tmpOff].template ReinterpretCast<float>();

    // 优化：减少一次 Duplicate 操作，直接计算 (1 - output)
    Duplicate(tmpTensorFp32, float(1.0), dataCount);
    PipeBarrier<PIPE_V>();

    Sub(tmpTensorFp32, tmpTensorFp32, x2TensorFp32, dataCount);
    PipeBarrier<PIPE_V>();

    // output * (1 - output)
    Mul(tmpTensorFp32, x2TensorFp32, tmpTensorFp32, dataCount);
    PipeBarrier<PIPE_V>();

    // grad_output * output * (1 - output)
    Mul(x1TensorFp32, x1TensorFp32, tmpTensorFp32, dataCount);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void SigmoidGradND<T>::CastAndCopyOut(int64_t outputOffset, int64_t dataCount)
{
    // 结果在 x1TensorFp32 中，需要转换并写回到 x1Tensor
    if (std::is_same_v<T, half>) {
        Cast(x1Tensor, x1TensorFp32, RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
    } else if (std::is_same_v<T, bfloat16_t>) {
        Cast(x1Tensor, x1TensorFp32, RoundMode::CAST_RINT, dataCount);
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
    DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMZ[outputOffset], x1Tensor, dataCopyParams);
    SetFlag<HardEvent::MTE3_MTE2>(eventId);
}

} // namespace SigmoidGrad
#endif // SIGMOID_GRAD_H