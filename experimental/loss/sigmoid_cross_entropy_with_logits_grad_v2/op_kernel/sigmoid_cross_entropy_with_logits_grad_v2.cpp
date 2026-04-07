#include "sigmoid_cross_entropy_with_logits_grad_v2.h"
#include "sigmoid_cross_entropy_with_logits_grad_v2_tiling_key.h"
#include <type_traits>

using namespace AscendC;

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::Init(
    GM_ADDR predict, GM_ADDR target, GM_ADDR dout,
    GM_ADDR gradient, GM_ADDR weight, GM_ADDR pos_weight,
    const SigmoidCrossEntropyWithLogitsGradV2TilingData& tiling)
{
    this->tiling = tiling;

    uint64_t coreId = GetBlockIdx();
    uint64_t globalBufferIndex = tiling.bigCoreDataNum * coreId;
    this->tileDataNum = tiling.tileDataNum;

    if (coreId < tiling.tailBlockNum) {
        this->coreDataNum = tiling.bigCoreDataNum;
        this->tileNum = tiling.finalBigTileNum;
        this->tailDataNum = tiling.bigTailDataNum;
    } else {
        this->coreDataNum = tiling.smallCoreDataNum;
        this->tileNum = tiling.finalSmallTileNum;
        this->tailDataNum = tiling.smallTailDataNum;
        globalBufferIndex -= (tiling.bigCoreDataNum - tiling.smallCoreDataNum) * (coreId - tiling.tailBlockNum);
    }

    predictGm.SetGlobalBuffer((__gm__ T*)predict + globalBufferIndex, this->coreDataNum);
    targetGm.SetGlobalBuffer((__gm__ T*)target + globalBufferIndex, this->coreDataNum);
    doutGm.SetGlobalBuffer((__gm__ T*)dout + globalBufferIndex, this->coreDataNum);
    gradGm.SetGlobalBuffer((__gm__ T*)gradient + globalBufferIndex, this->coreDataNum);

    if (this->tiling.has_weight) {
        weightGm.SetGlobalBuffer((__gm__ T*)weight + globalBufferIndex, this->coreDataNum);
    }
    if (this->tiling.has_pos_weight) {
        posWeightGm.SetGlobalBuffer((__gm__ T*)pos_weight + globalBufferIndex, this->coreDataNum);
    }

    uint64_t tileBytes = this->tileDataNum * sizeof(T);
    pipe.InitBuffer(inQueuePredict, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(inQueueTarget, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(inQueueDout, BUFFER_NUM, tileBytes);
    if (this->tiling.has_weight) {
        pipe.InitBuffer(inQueueWeight, BUFFER_NUM, tileBytes);
    }
    if (this->tiling.has_pos_weight) {
        pipe.InitBuffer(inQueuePosWeight, BUFFER_NUM, tileBytes);
    }
    pipe.InitBuffer(outQueueGrad, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(calcBuf, FP32_BUF_NUM * this->tileDataNum * sizeof(float));
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::SetProcessDataNum(int32_t index, int32_t loopCount)
{
    if (index == loopCount - 1) {
        this->processDataNum = this->tailDataNum;
    } else {
        this->processDataNum = this->tileDataNum;
    }
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::Process()
{
    int32_t loopCount = static_cast<int32_t>(this->tileNum);
    if (loopCount <= 0) {
        return;
    }

    SetProcessDataNum(0, loopCount);
    CopyIn(0);

    for (int32_t i = 1; i < loopCount; ++i) {
        SetProcessDataNum(i, loopCount);
        CopyIn(i);

        SetProcessDataNum(i - 1, loopCount);
        Compute(i - 1);
        CopyOut(i - 1);
    }

    SetProcessDataNum(loopCount - 1, loopCount);
    Compute(loopCount - 1);
    CopyOut(loopCount - 1);
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::CopyIn(int32_t progress)
{
    LocalTensor<T> predictLocal = inQueuePredict.AllocTensor<T>();
    DataCopy(predictLocal, predictGm[progress * this->tileDataNum], this->processDataNum);
    inQueuePredict.EnQue(predictLocal);

    LocalTensor<T> targetLocal = inQueueTarget.AllocTensor<T>();
    DataCopy(targetLocal, targetGm[progress * this->tileDataNum], this->processDataNum);
    inQueueTarget.EnQue(targetLocal);

    LocalTensor<T> doutLocal = inQueueDout.AllocTensor<T>();
    DataCopy(doutLocal, doutGm[progress * this->tileDataNum], this->processDataNum);
    inQueueDout.EnQue(doutLocal);

    if (tiling.has_weight) {
        LocalTensor<T> weightLocal = inQueueWeight.AllocTensor<T>();
        DataCopy(weightLocal, weightGm[progress * this->tileDataNum], this->processDataNum);
        inQueueWeight.EnQue(weightLocal);
    }

    if (tiling.has_pos_weight) {
        LocalTensor<T> posWLocal = inQueuePosWeight.AllocTensor<T>();
        DataCopy(posWLocal, posWeightGm[progress * this->tileDataNum], this->processDataNum);
        inQueuePosWeight.EnQue(posWLocal);
    }
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::Compute(int32_t progress)
{
    (void)progress;
    LocalTensor<T> xLocal = inQueuePredict.DeQue<T>();
    LocalTensor<T> yLocal = inQueueTarget.DeQue<T>();
    LocalTensor<T> doutLocal = inQueueDout.DeQue<T>();
    LocalTensor<T> wLocal, posWLocal;

    if (tiling.has_weight) {
        wLocal = inQueueWeight.DeQue<T>();
    }
    if (tiling.has_pos_weight) {
        posWLocal = inQueuePosWeight.DeQue<T>();
    }

    LocalTensor<float> calc_fp32 = calcBuf.Get<float>();
    LocalTensor<float> x_fp32;
    LocalTensor<float> y_fp32;
    LocalTensor<float> tmp1 = calc_fp32[2 * this->tileDataNum];
    LocalTensor<float> tmp2 = calc_fp32[3 * this->tileDataNum];
    LocalTensor<float> tmp3 = calc_fp32[4 * this->tileDataNum];

    uint64_t calCount = this->processDataNum;

    if constexpr (std::is_same<T, float>::value) {
        x_fp32 = xLocal;
        y_fp32 = yLocal;
    } else {
        x_fp32 = calc_fp32;
        y_fp32 = calc_fp32[this->tileDataNum];
        Cast(x_fp32, xLocal, RoundMode::CAST_NONE, calCount);
        Cast(y_fp32, yLocal, RoundMode::CAST_NONE, calCount);
    }

    // sigmoid(x) = 1 / (1 + exp(-x))
    Muls(tmp1, x_fp32, -1.0f, calCount);
    Mins(tmp1, tmp1, 88.0f, calCount);
    Maxs(tmp1, tmp1, -88.0f, calCount);
    Exp(tmp1, tmp1, calCount);
    Adds(tmp1, tmp1, 1.0f, calCount);
    Duplicate(tmp3, 1.0f, calCount);
    Div(x_fp32, tmp3, tmp1, calCount);

    if (tiling.has_pos_weight) {
        LocalTensor<float> pos_w_vec_fp32;
        if constexpr (std::is_same<T, float>::value) {
            pos_w_vec_fp32 = posWLocal;
        } else {
            pos_w_vec_fp32 = tmp2;
            Cast(pos_w_vec_fp32, posWLocal, RoundMode::CAST_NONE, calCount);
        }

        // grad = ((pos_weight * y + 1 - y) * sigmoid(x) - pos_weight * y)
        Mul(tmp1, pos_w_vec_fp32, y_fp32, calCount);
        Sub(tmp3, tmp1, y_fp32, calCount);
        Adds(tmp3, tmp3, 1.0f, calCount);
        Mul(x_fp32, x_fp32, tmp3, calCount);
        Sub(x_fp32, x_fp32, tmp1, calCount);
    } else {
        Sub(x_fp32, x_fp32, y_fp32, calCount);
    }

    LocalTensor<float> dout_fp32;
    if constexpr (std::is_same<T, float>::value) {
        dout_fp32 = doutLocal;
    } else {
        dout_fp32 = y_fp32;
        Cast(dout_fp32, doutLocal, RoundMode::CAST_NONE, calCount);
    }
    Mul(x_fp32, x_fp32, dout_fp32, calCount);

    if (tiling.has_weight) {
        LocalTensor<float> w_vec_fp32;
        if constexpr (std::is_same<T, float>::value) {
            w_vec_fp32 = wLocal;
        } else {
            w_vec_fp32 = tmp2;
            Cast(w_vec_fp32, wLocal, RoundMode::CAST_NONE, calCount);
        }
        Mul(x_fp32, x_fp32, w_vec_fp32, calCount);
    }

    if (tiling.globalScale != 1.0f) {
        Muls(x_fp32, x_fp32, tiling.globalScale, calCount);
    }

    LocalTensor<T> outLocal = outQueueGrad.AllocTensor<T>();
    if constexpr (std::is_same<T, float>::value) {
        Adds(outLocal, x_fp32, 0.0f, calCount);
    } else if constexpr (std::is_same<T, bfloat16_t>::value) {
        Cast(outLocal, x_fp32, RoundMode::CAST_RINT, calCount);
    } else {
        Cast(outLocal, x_fp32, RoundMode::CAST_NONE, calCount);
    }

    outQueueGrad.EnQue(outLocal);

    if (tiling.has_weight) {
        inQueueWeight.FreeTensor(wLocal);
    }
    if (tiling.has_pos_weight) {
        inQueuePosWeight.FreeTensor(posWLocal);
    }
    inQueuePredict.FreeTensor(xLocal);
    inQueueTarget.FreeTensor(yLocal);
    inQueueDout.FreeTensor(doutLocal);
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::CopyOut(int32_t progress)
{
    LocalTensor<T> outLocal = outQueueGrad.DeQue<T>();
    DataCopy(gradGm[progress * this->tileDataNum], outLocal, this->processDataNum);
    outQueueGrad.FreeTensor(outLocal);
}

extern "C" __global__ __aicore__ void sigmoid_cross_entropy_with_logits_grad_v2(
    GM_ADDR predict, GM_ADDR target, GM_ADDR dout,
    GM_ADDR weight, GM_ADDR pos_weight, GM_ADDR gradient,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tiling_data, tiling);

    if (tiling_data.dtype_enum == 1) {
        KernelSigmoidCrossEntropyWithLogitsGradV2<float> op;
        op.Init(predict, target, dout, gradient, weight, pos_weight, tiling_data);
        op.Process();
    } else if (tiling_data.dtype_enum == 2) {
        KernelSigmoidCrossEntropyWithLogitsGradV2<bfloat16_t> op;
        op.Init(predict, target, dout, gradient, weight, pos_weight, tiling_data);
        op.Process();
    } else {
        KernelSigmoidCrossEntropyWithLogitsGradV2<half> op;
        op.Init(predict, target, dout, gradient, weight, pos_weight, tiling_data);
        op.Process();
    }
}
