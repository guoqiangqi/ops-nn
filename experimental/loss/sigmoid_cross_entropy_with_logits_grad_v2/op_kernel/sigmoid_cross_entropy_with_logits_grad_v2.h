#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_H
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_H

#include "kernel_operator.h"
#include "sigmoid_cross_entropy_with_logits_grad_v2_tiling_data.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t FP32_BUF_NUM = 5;

// Diagnostic controls for multi-iteration localization.
// 0 means run all tiles; >0 means cap Process loop to at most this many tiles.
constexpr int32_t DIAG_MAX_TILES = 0;
// 1 means print per-iteration diagnostics in Process.
constexpr int32_t DIAG_LOG_EACH_ITER = 0;

template<typename T>
class KernelSigmoidCrossEntropyWithLogitsGradV2 {
public:
    __aicore__ inline KernelSigmoidCrossEntropyWithLogitsGradV2() {}

    __aicore__ inline void Init(GM_ADDR predict, GM_ADDR target, GM_ADDR dout,
                                GM_ADDR gradient, GM_ADDR weight, GM_ADDR pos_weight,
                                SigmoidCrossEntropyWithLogitsGradV2TilingData tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline uint32_t GetCurTileLength(int32_t index) const;
    __aicore__ inline void CopyIn(int32_t index, uint32_t cur_len);
    __aicore__ inline void Compute(int32_t index, uint32_t cur_len);
    __aicore__ inline void CopyOut(int32_t index, uint32_t cur_len);

private:
    TPipe pipe;
    SigmoidCrossEntropyWithLogitsGradV2TilingData tiling;

    TQue<QuePosition::VECIN, BUFFER_NUM> inQueuePredict;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueTarget;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueDout;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueWeight;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueuePosWeight;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueGrad;

    TBuf<QuePosition::VECCALC> calcBuf;

    GlobalTensor<T> predictGm;
    GlobalTensor<T> targetGm;
    GlobalTensor<T> doutGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> posWeightGm;
    GlobalTensor<T> gradGm;

    uint32_t coreOffset = 0;
    uint32_t coreLength = 0;
};

#endif // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_H
