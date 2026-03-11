#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_H
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_H

#include "kernel_operator.h"
// 引用 TilingData 定义
#include "sigmoid_cross_entropy_with_logits_grad_v2_tiling_data.h"

using namespace AscendC;

#ifdef __CCE_KT_TEST__
constexpr int32_t BUFFER_NUM = 1;
constexpr int32_t FP32_BUF_NUM = 6;
constexpr int32_t CALC_BUFFER_NUM = 2;
#else
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t FP32_BUF_NUM = 6;
constexpr int32_t CALC_BUFFER_NUM = BUFFER_NUM * 6;
#endif

template<typename T>
class KernelSigmoidCrossEntropyGrad {
public:
    __aicore__ inline KernelSigmoidCrossEntropyGrad() {}
    
    // 初始化函数声明
    __aicore__ inline void Init(GM_ADDR predict, GM_ADDR target, GM_ADDR dout, 
                                GM_ADDR gradient, GM_ADDR weight, GM_ADDR posWeight, 
                                SigmoidGradTilingData tiling);
    
    // 处理函数声明
    __aicore__ inline void Process();

private:
    // 内部流水线函数声明
    __aicore__ inline uint32_t GetCurTileLength(int32_t index) const;
    __aicore__ inline void CopyIn(int32_t index, uint32_t curLen);
    __aicore__ inline void Compute(int32_t index, uint32_t curLen);
    __aicore__ inline void CopyOut(int32_t index, uint32_t curLen);

private:
    TPipe pipe;
    SigmoidGradTilingData tiling;
    
    // Pipe 队列
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueuePredict, inQueueTarget, inQueueDout;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueWeight, inQueuePosWeight;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueGrad;
    
    // FP32 高精度计算缓冲
    TBuf<QuePosition::VECCALC> calcBuf;

    // GM 指针
    GlobalTensor<T> predictGm, targetGm, doutGm, weightGm, posWeightGm, gradGm;

    uint32_t coreOffset = 0;
    uint32_t coreLength = 0;
};

#endif // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_H