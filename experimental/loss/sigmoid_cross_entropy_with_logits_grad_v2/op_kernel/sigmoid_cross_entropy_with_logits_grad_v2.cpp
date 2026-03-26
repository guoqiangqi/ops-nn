#include "sigmoid_cross_entropy_with_logits_grad_v2.h"
#include "sigmoid_cross_entropy_with_logits_grad_v2_tiling_key.h"
#include <type_traits>

using namespace AscendC;

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::Init(
    GM_ADDR predict, GM_ADDR target, GM_ADDR dout,
    GM_ADDR gradient, GM_ADDR weight, GM_ADDR pos_weight,
    SigmoidCrossEntropyWithLogitsGradV2TilingData tiling)
{
    this->tiling = tiling;
    coreOffset = tiling.tileNum * tiling.tileLength * GetBlockIdx();
    uint32_t coreCapacity = tiling.tileNum * tiling.tileLength;
    if (coreOffset >= tiling.totalLength) {
        coreLength = 0;
    } else {
        uint32_t remaining = tiling.totalLength - coreOffset;
        coreLength = (remaining < coreCapacity) ? remaining : coreCapacity;
    }

    predictGm.SetGlobalBuffer((__gm__ T*)predict + coreOffset, coreLength);
    targetGm.SetGlobalBuffer((__gm__ T*)target + coreOffset, coreLength);
    doutGm.SetGlobalBuffer((__gm__ T*)dout + coreOffset, coreLength);
    gradGm.SetGlobalBuffer((__gm__ T*)gradient + coreOffset, coreLength);

    if (tiling.has_weight) {
        weightGm.SetGlobalBuffer((__gm__ T*)weight + coreOffset, coreLength);
    }

    if (tiling.has_pos_weight) {
        posWeightGm.SetGlobalBuffer((__gm__ T*)pos_weight + coreOffset, coreLength);
    }

    pipe.InitBuffer(inQueuePredict, BUFFER_NUM, tiling.tileLength * sizeof(T));
    pipe.InitBuffer(inQueueTarget, BUFFER_NUM, tiling.tileLength * sizeof(T));
    pipe.InitBuffer(inQueueDout, BUFFER_NUM, tiling.tileLength * sizeof(T));
    if (tiling.has_weight) {
        pipe.InitBuffer(inQueueWeight, BUFFER_NUM, tiling.tileLength * sizeof(T));
    }
    if (tiling.has_pos_weight) {
        pipe.InitBuffer(inQueuePosWeight, BUFFER_NUM, tiling.tileLength * sizeof(T));
    }
    pipe.InitBuffer(outQueueGrad, BUFFER_NUM, tiling.tileLength * sizeof(T));
    uint32_t fp32BufNum = FP32_BUF_NUM;
    if constexpr (std::is_same<T, float>::value) {
        fp32BufNum = FP32_BUF_NUM_FLOAT;
    }
    pipe.InitBuffer(calcBuf, fp32BufNum * tiling.tileLength * sizeof(float));
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::Process()
{
    if (coreLength == 0) {
        return;
    }

    bool useFastFloatFull = false;
    if constexpr (std::is_same<T, float>::value) {
        useFastFloatFull = (tiling.has_weight != 0) && (tiling.has_pos_weight != 0);
    }

    const int32_t tileCount = static_cast<int32_t>(tiling.tileNum);
    for (int32_t i = 0; i < tileCount; ++i) {
        uint32_t cur_len = GetCurTileLength(i);
        if (cur_len == 0) {
            break;
        }
        CopyIn(i, cur_len);
        if (useFastFloatFull) {
            ComputeFastFloatFull(i, cur_len);
        } else {
            Compute(i, cur_len);
        }
        CopyOut(i, cur_len);
    }
}

template<typename T>
__aicore__ inline uint32_t KernelSigmoidCrossEntropyWithLogitsGradV2<T>::GetCurTileLength(int32_t index) const
{
    uint32_t offset = static_cast<uint32_t>(index) * tiling.tileLength;
    if (offset >= coreLength) {
        return 0;
    }
    uint32_t remain = coreLength - offset;
    return (remain < tiling.tileLength) ? remain : tiling.tileLength;
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::CopyIn(int32_t index, uint32_t cur_len)
{
    uint32_t tileStart = static_cast<uint32_t>(index) * tiling.tileLength;

    LocalTensor<T> predict_local = inQueuePredict.AllocTensor<T>();
    DataCopy(predict_local, predictGm[tileStart], cur_len);
    inQueuePredict.EnQue(predict_local);

    LocalTensor<T> target_local = inQueueTarget.AllocTensor<T>();
    DataCopy(target_local, targetGm[tileStart], cur_len);
    inQueueTarget.EnQue(target_local);

    LocalTensor<T> dout_local = inQueueDout.AllocTensor<T>();
    DataCopy(dout_local, doutGm[tileStart], cur_len);
    inQueueDout.EnQue(dout_local);

    if (tiling.has_weight) {
        LocalTensor<T> weight_local = inQueueWeight.AllocTensor<T>();
        DataCopy(weight_local, weightGm[tileStart], cur_len);
        inQueueWeight.EnQue(weight_local);
    }

    if (tiling.has_pos_weight) {
        LocalTensor<T> pos_w_local = inQueuePosWeight.AllocTensor<T>();
        DataCopy(pos_w_local, posWeightGm[tileStart], cur_len);
        inQueuePosWeight.EnQue(pos_w_local);
    }
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::Compute(int32_t index, uint32_t cur_len)
{
    (void)index;
    LocalTensor<T> x_local = inQueuePredict.DeQue<T>();
    LocalTensor<T> y_local = inQueueTarget.DeQue<T>();
    LocalTensor<T> dout_local = inQueueDout.DeQue<T>();

    LocalTensor<float> calc_fp32 = calcBuf.Get<float>();
    LocalTensor<float> x_fp32 = calc_fp32;
    LocalTensor<float> y_fp32 = calc_fp32[tiling.tileLength];
    LocalTensor<float> tmp1 = calc_fp32[2 * tiling.tileLength];
    LocalTensor<float> tmp2 = calc_fp32[3 * tiling.tileLength];
    LocalTensor<float> tmp3 = calc_fp32[4 * tiling.tileLength];

    if constexpr (std::is_same<T, float>::value) {
        x_fp32 = x_local.template ReinterpretCast<float>();
        y_fp32 = y_local.template ReinterpretCast<float>();
        tmp1 = calc_fp32;
        tmp2 = calc_fp32[tiling.tileLength];
        tmp3 = calc_fp32[2 * tiling.tileLength];
    } else {
        Cast(x_fp32, x_local, RoundMode::CAST_NONE, cur_len);
        Cast(y_fp32, y_local, RoundMode::CAST_NONE, cur_len);
    }

    // sigmoid(x) = 1 / (1 + exp(-x))
    Muls(tmp1, x_fp32, -1.0f, cur_len);
    Exp(tmp1, tmp1, cur_len);
    Adds(tmp1, tmp1, 1.0f, cur_len);
    Duplicate(tmp2, static_cast<float>(1.0f), cur_len);
    Div(x_fp32, tmp2, tmp1, cur_len);

    if (tiling.has_pos_weight) {
        LocalTensor<T> pos_w_local = inQueuePosWeight.DeQue<T>();
        LocalTensor<float> pos_w_vec_fp32 = tmp2;
        if constexpr (std::is_same<T, float>::value) {
            pos_w_vec_fp32 = pos_w_local.template ReinterpretCast<float>();
        } else {
            Cast(pos_w_vec_fp32, pos_w_local, RoundMode::CAST_NONE, cur_len);
        }

        // grad = ((pos_weight * y + 1 - y) * sigmoid(x) - pos_weight * y)
        Mul(tmp1, pos_w_vec_fp32, y_fp32, cur_len);
        Sub(tmp3, tmp1, y_fp32, cur_len);
        Adds(tmp3, tmp3, 1.0f, cur_len);
        Mul(x_fp32, x_fp32, tmp3, cur_len);
        Sub(x_fp32, x_fp32, tmp1, cur_len);

        inQueuePosWeight.FreeTensor(pos_w_local);
    } else {
        // grad = sigmoid(x) - y
        Sub(x_fp32, x_fp32, y_fp32, cur_len);
    }

    LocalTensor<float> dout_fp32 = y_fp32;
    if constexpr (std::is_same<T, float>::value) {
        dout_fp32 = dout_local.template ReinterpretCast<float>();
    } else {
        Cast(dout_fp32, dout_local, RoundMode::CAST_NONE, cur_len);
    }
    Mul(x_fp32, x_fp32, dout_fp32, cur_len);

    if (tiling.has_weight) {
        LocalTensor<T> w_local = inQueueWeight.DeQue<T>();
        LocalTensor<float> w_vec_fp32 = tmp2;
        if constexpr (std::is_same<T, float>::value) {
            w_vec_fp32 = w_local.template ReinterpretCast<float>();
        } else {
            Cast(w_vec_fp32, w_local, RoundMode::CAST_NONE, cur_len);
        }
        Mul(x_fp32, x_fp32, w_vec_fp32, cur_len);
        inQueueWeight.FreeTensor(w_local);
    }

    if (tiling.globalScale != 1.0f) {
        Muls(x_fp32, x_fp32, tiling.globalScale, cur_len);
    }

    LocalTensor<T> out_local = outQueueGrad.AllocTensor<T>();
    if constexpr (std::is_same<T, float>::value) {
        DataCopy(out_local, x_fp32, cur_len);
    } else {
        Cast(out_local, x_fp32, RoundMode::CAST_NONE, cur_len);
    }
    outQueueGrad.EnQue(out_local);

    inQueuePredict.FreeTensor(x_local);
    inQueueTarget.FreeTensor(y_local);
    inQueueDout.FreeTensor(dout_local);
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::ComputeFastFloatFull(int32_t index, uint32_t cur_len)
{
    (void)index;
    LocalTensor<T> x_local = inQueuePredict.DeQue<T>();
    LocalTensor<T> y_local = inQueueTarget.DeQue<T>();
    LocalTensor<T> dout_local = inQueueDout.DeQue<T>();
    LocalTensor<T> w_local = inQueueWeight.DeQue<T>();
    LocalTensor<T> pos_w_local = inQueuePosWeight.DeQue<T>();

    LocalTensor<float> x_fp32 = x_local.template ReinterpretCast<float>();
    LocalTensor<float> y_fp32 = y_local.template ReinterpretCast<float>();
    LocalTensor<float> dout_fp32 = dout_local.template ReinterpretCast<float>();
    LocalTensor<float> w_fp32 = w_local.template ReinterpretCast<float>();
    LocalTensor<float> pos_w_fp32 = pos_w_local.template ReinterpretCast<float>();

    LocalTensor<float> calc_fp32 = calcBuf.Get<float>();
    LocalTensor<float> tmp1 = calc_fp32;
    LocalTensor<float> tmp2 = calc_fp32[tiling.tileLength];
    LocalTensor<float> tmp3 = calc_fp32[2 * tiling.tileLength];

    LocalTensor<T> out_local = outQueueGrad.AllocTensor<T>();
    LocalTensor<float> out_fp32 = out_local.template ReinterpretCast<float>();

    // out = sigmoid(x)
    Muls(out_fp32, x_fp32, -1.0f, cur_len);
    Exp(out_fp32, out_fp32, cur_len);
    Adds(out_fp32, out_fp32, 1.0f, cur_len);
    Duplicate(tmp3, static_cast<float>(1.0f), cur_len);
    Div(out_fp32, tmp3, out_fp32, cur_len);

    // out = ((pos_weight * y + 1 - y) * out - pos_weight * y) * dout * weight
    Mul(tmp2, pos_w_fp32, y_fp32, cur_len);      // log_weight
    Sub(tmp1, tmp2, y_fp32, cur_len);
    Adds(tmp1, tmp1, 1.0f, cur_len);
    Mul(out_fp32, out_fp32, tmp1, cur_len);
    Sub(out_fp32, out_fp32, tmp2, cur_len);
    Mul(out_fp32, out_fp32, dout_fp32, cur_len);
    Mul(out_fp32, out_fp32, w_fp32, cur_len);
    if (tiling.globalScale != 1.0f) {
        Muls(out_fp32, out_fp32, tiling.globalScale, cur_len);
    }

    outQueueGrad.EnQue(out_local);

    inQueuePredict.FreeTensor(x_local);
    inQueueTarget.FreeTensor(y_local);
    inQueueDout.FreeTensor(dout_local);
    inQueueWeight.FreeTensor(w_local);
    inQueuePosWeight.FreeTensor(pos_w_local);
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::CopyOut(int32_t index, uint32_t cur_len)
{
    LocalTensor<T> out_local = outQueueGrad.DeQue<T>();
    DataCopy(gradGm[index * tiling.tileLength], out_local, cur_len);
    outQueueGrad.FreeTensor(out_local);
}

extern "C" __global__ __aicore__ void sigmoid_cross_entropy_with_logits_grad_v2(
    GM_ADDR predict, GM_ADDR target, GM_ADDR dout,
    GM_ADDR weight, GM_ADDR pos_weight, GM_ADDR gradient,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tiling_data, tiling);

    if (tiling_data.dtype_enum == TILING_KEY_FLOAT) {
        KernelSigmoidCrossEntropyWithLogitsGradV2<float> op;
        op.Init(predict, target, dout, gradient, weight, pos_weight, tiling_data);
        op.Process();
    } else if (tiling_data.dtype_enum == TILING_KEY_BFLOAT16) {
        KernelSigmoidCrossEntropyWithLogitsGradV2<bfloat16_t> op;
        op.Init(predict, target, dout, gradient, weight, pos_weight, tiling_data);
        op.Process();
    } else {
        KernelSigmoidCrossEntropyWithLogitsGradV2<half> op;
        op.Init(predict, target, dout, gradient, weight, pos_weight, tiling_data);
        op.Process();
    }
}
