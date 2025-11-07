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

    LocalTensor<T> x1Tmp;
    LocalTensor<T> x2Tmp;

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

    event_t eventId = EVENT_ID0;
    int64_t pingPongFlag = 0;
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
    pipe.InitBuffer(ubTBuf, MAX_UB_SIZE);
    tmpTensor = ubTBuf.Get<uint8_t>();
    
    // Debug: 打印初始化信息
    if (blockIdx == 0) {
        AscendC::printf("[SigmoidGrad Init] elementNum=%d, needCoreNum=%d, blockIdx=%d\n", 
                        elementNum, needCoreNum, blockIdx);
    }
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
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    
    // Debug: 打印处理信息
    if (blockIdx == 0) {
        AscendC::printf("[SigmoidGrad Process] loopNum=%d, remain=%d, eachCoreStartOffset=%d\n", 
                        loopNum, remain, eachCoreStartOffset);
    }
    
    for (int64_t i = 0; i < loopNum; i++) {
        int64_t localOffset = i * PP_ELEMENT_NUM;

        // 最后一轮的最后一个核处理余数
        if (remain > 0 && i == loopNum - 1 && blockIdx == lastCoreNum) {
            calNum = remain;
        }
        eventId = pingPongFlag ? EVENT_ID1 : EVENT_ID0;
        CopyInAndCast(eachCoreStartOffset + localOffset, calNum);

        ComputeStep(calNum);

        CastAndCopyOut(eachCoreStartOffset + localOffset, calNum);

        pingPongFlag = 1 - pingPongFlag;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <typename T>
__aicore__ inline void SigmoidGradND<T>::CopyInAndCast(int64_t inputOffset, int64_t dataCount)
{
    x1Tensor = pingPongFlag ? tmpTensor[MAX_UB_SIZE / 2].ReinterpretCast<T>() : tmpTensor[0].ReinterpretCast<T>();
    x2Tensor = pingPongFlag ? tmpTensor[PP_ELEMENT_NUM * sizeof(float) + MAX_UB_SIZE / 2].ReinterpretCast<T>() :
                              tmpTensor[PP_ELEMENT_NUM * sizeof(float)].ReinterpretCast<T>();
    WaitFlag<HardEvent::MTE3_MTE2>(eventId);

    DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
        int64_t elementByte = PP_ELEMENT_NUM * sizeof(T);
        x1Tmp = pingPongFlag ? tmpTensor[elementByte + MAX_UB_SIZE / 2].ReinterpretCast<T>() :
                               tmpTensor[elementByte].ReinterpretCast<T>();
        x2Tmp = pingPongFlag ?
                    tmpTensor[elementByte + PP_ELEMENT_NUM * sizeof(float) + MAX_UB_SIZE / 2].ReinterpretCast<T>() :
                    tmpTensor[elementByte + PP_ELEMENT_NUM * sizeof(float)].ReinterpretCast<T>();
        DataCopyPad(x1Tmp, inputGMX[inputOffset], dataCopyParams, padParams);
        DataCopyPad(x2Tmp, inputGMY[inputOffset], dataCopyParams, padParams);
    } else {
        DataCopyPad(x1Tensor, inputGMX[inputOffset], dataCopyParams, padParams);
        DataCopyPad(x2Tensor, inputGMY[inputOffset], dataCopyParams, padParams);
    }

    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);

    x1TensorFp32 = x1Tensor.template ReinterpretCast<float>();
    x2TensorFp32 = x2Tensor.template ReinterpretCast<float>();
    if (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
        Cast(x1TensorFp32, x1Tmp, RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
        Cast(x2TensorFp32, x2Tmp, RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
    }
    
    // Debug: 打印输入数据的前几个值
    if (blockIdx == 0 && inputOffset == 0) {
        AscendC::printf("[CopyInAndCast] inputOffset=%d, dataCount=%d\n", inputOffset, dataCount);
        AscendC::printf("[CopyInAndCast] x1[0-3]: %f %f %f %f\n", 
                        x1TensorFp32.GetValue(0), x1TensorFp32.GetValue(1), 
                        x1TensorFp32.GetValue(2), x1TensorFp32.GetValue(3));
        AscendC::printf("[CopyInAndCast] x2[0-3]: %f %f %f %f\n", 
                        x2TensorFp32.GetValue(0), x2TensorFp32.GetValue(1), 
                        x2TensorFp32.GetValue(2), x2TensorFp32.GetValue(3));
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

    // 分配临时缓冲区用于计算
    // 使用 tmpTensor 中未被占用的区域（在 x1/x2 的 FP32 和 FP16/BF16 临时缓冲之后）
    int64_t elementByte = PP_ELEMENT_NUM * sizeof(float);
    tmpTensorFp32 = (pingPongFlag ? tmpTensor[elementByte * 2 + MAX_UB_SIZE / 2] : 
                                    tmpTensor[elementByte * 2]).template ReinterpretCast<float>();

    // 步骤1: tmp = 1 - output
    // 1.1 广播生成常量 1.0
    Duplicate(tmpTensorFp32, float(1.0), dataCount);
    PipeBarrier<PIPE_V>();
    // 1.2 计算 1 - output (x2 是 output)
    Sub(tmpTensorFp32, tmpTensorFp32, x2TensorFp32, dataCount);
    PipeBarrier<PIPE_V>();

    // 步骤2: tmp = output * (1 - output)
    Mul(tmpTensorFp32, x2TensorFp32, tmpTensorFp32, dataCount);
    PipeBarrier<PIPE_V>();

    // 步骤3: grad_input = grad_output * tmp (x1 是 grad_output)
    Mul(x1TensorFp32, x1TensorFp32, tmpTensorFp32, dataCount);
    PipeBarrier<PIPE_V>();
    
    // Debug: 打印计算结果
    if (blockIdx == 0) {
        AscendC::printf("[ComputeStep] After compute, result[0-3]: %f %f %f %f\n", 
                        x1TensorFp32.GetValue(0), x1TensorFp32.GetValue(1), 
                        x1TensorFp32.GetValue(2), x1TensorFp32.GetValue(3));
    }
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
    
    // Debug: 打印输出信息
    if (blockIdx == 0 && outputOffset == 0) {
        AscendC::printf("[CastAndCopyOut] outputOffset=%d, dataCount=%d\n", outputOffset, dataCount);
        AscendC::printf("[CastAndCopyOut] Writing output to GM\n");
    }
}

} // namespace SigmoidGrad
#endif // SIGMOID_GRAD_H