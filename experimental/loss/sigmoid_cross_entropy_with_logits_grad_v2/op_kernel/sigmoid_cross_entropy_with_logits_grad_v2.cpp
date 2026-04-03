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

    if (weight == nullptr) { this->tiling.has_weight = 0; }
    if (pos_weight == nullptr) { this->tiling.has_pos_weight = 0; }

    // Force per-core partition to 32B granularity to avoid cross-core overwrite.
    uint32_t blockDim = GetBlockNum();
    uint32_t baseDataPerCore = (this->tiling.totalLength + blockDim - 1) / blockDim;
    constexpr uint32_t kAlignElems = 32 / sizeof(T);
    uint32_t alignedDataPerCore = ((baseDataPerCore + kAlignElems - 1) / kAlignElems) * kAlignElems;

    coreOffset = alignedDataPerCore * GetBlockIdx();
    if (coreOffset >= this->tiling.totalLength) {
        coreLength = 0;
    } else {
        uint32_t remaining = this->tiling.totalLength - coreOffset;
        coreLength = (remaining < alignedDataPerCore) ? remaining : alignedDataPerCore;
    }

    uint32_t safeTileLen = (this->tiling.tileLength / kAlignElems) * kAlignElems;
    if (safeTileLen == 0) { safeTileLen = kAlignElems; }
    this->tiling.tileLength = safeTileLen;
    this->tiling.tileNum = (coreLength + safeTileLen - 1) / safeTileLen;

    uint32_t alignedCoreLength = ((coreLength + kAlignElems - 1) / kAlignElems) * kAlignElems;

    predictGm.SetGlobalBuffer((__gm__ T*)predict + coreOffset, alignedCoreLength);
    targetGm.SetGlobalBuffer((__gm__ T*)target + coreOffset, alignedCoreLength);
    doutGm.SetGlobalBuffer((__gm__ T*)dout + coreOffset, alignedCoreLength);
    gradGm.SetGlobalBuffer((__gm__ T*)gradient + coreOffset, alignedCoreLength);

    if (this->tiling.has_weight) {
        weightGm.SetGlobalBuffer((__gm__ T*)weight + coreOffset, alignedCoreLength);
    }

    if (this->tiling.has_pos_weight) {
        posWeightGm.SetGlobalBuffer((__gm__ T*)pos_weight + coreOffset, alignedCoreLength);
    }

    pipe.InitBuffer(inQueuePredict, BUFFER_NUM, this->tiling.tileLength * sizeof(T));
    pipe.InitBuffer(inQueueTarget, BUFFER_NUM, this->tiling.tileLength * sizeof(T));
    pipe.InitBuffer(inQueueDout, BUFFER_NUM, this->tiling.tileLength * sizeof(T));
    if (this->tiling.has_weight) {
        pipe.InitBuffer(inQueueWeight, BUFFER_NUM, this->tiling.tileLength * sizeof(T));
    }
    if (this->tiling.has_pos_weight) {
        pipe.InitBuffer(inQueuePosWeight, BUFFER_NUM, this->tiling.tileLength * sizeof(T));
    }
    pipe.InitBuffer(outQueueGrad, BUFFER_NUM, this->tiling.tileLength * sizeof(T));
    pipe.InitBuffer(calcBuf, FP32_BUF_NUM * this->tiling.tileLength * sizeof(float));
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::Process()
{
    if (coreLength == 0) {
        return;
    }

    int32_t tileCount = static_cast<int32_t>(tiling.tileNum);
    if (DIAG_MAX_TILES > 0 && tileCount > DIAG_MAX_TILES) {
        tileCount = DIAG_MAX_TILES;
    }

    for (int32_t i = 0; i < tileCount; i++) {
        uint32_t processed = static_cast<uint32_t>(i) * tiling.tileLength;
        if (processed >= coreLength) {
            break;
        }

        uint32_t curLength = tiling.tileLength;
        if (processed + tiling.tileLength > coreLength) {
            curLength = coreLength - processed;
        }

        CopyIn(i, curLength);
        Compute(i, curLength);
        CopyOut(i, curLength);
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

    LocalTensor<T> predictLocal = inQueuePredict.AllocTensor<T>();
    DataCopy(predictLocal, predictGm[tileStart], cur_len);
    inQueuePredict.EnQue(predictLocal);

    LocalTensor<T> targetLocal = inQueueTarget.AllocTensor<T>();
    DataCopy(targetLocal, targetGm[tileStart], cur_len);
    inQueueTarget.EnQue(targetLocal);

    LocalTensor<T> doutLocal = inQueueDout.AllocTensor<T>();
    DataCopy(doutLocal, doutGm[tileStart], cur_len);
    inQueueDout.EnQue(doutLocal);

    if (tiling.has_weight) {
        LocalTensor<T> weightLocal = inQueueWeight.AllocTensor<T>();
        DataCopy(weightLocal, weightGm[tileStart], cur_len);
        inQueueWeight.EnQue(weightLocal);
    }

    if (tiling.has_pos_weight) {
        LocalTensor<T> posWLocal = inQueuePosWeight.AllocTensor<T>();
        DataCopy(posWLocal, posWeightGm[tileStart], cur_len);
        inQueuePosWeight.EnQue(posWLocal);
    }
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::Compute(int32_t index, uint32_t cur_len)
{
    (void)index;
    LocalTensor<T> xLocal = inQueuePredict.DeQue<T>();
    LocalTensor<T> yLocal = inQueueTarget.DeQue<T>();
    LocalTensor<T> doutLocal = inQueueDout.DeQue<T>();
    LocalTensor<T> wLocal;
    LocalTensor<T> posWLocal;
    bool hasWeight = (tiling.has_weight != 0);
    bool hasPosWeight = (tiling.has_pos_weight != 0);
    if (hasWeight) {
        wLocal = inQueueWeight.DeQue<T>();
    }
    if (hasPosWeight) {
        posWLocal = inQueuePosWeight.DeQue<T>();
    }

    LocalTensor<float> calc_fp32 = calcBuf.Get<float>();
    LocalTensor<float> x_fp32;
    LocalTensor<float> y_fp32;
    LocalTensor<float> tmp1 = calc_fp32[2 * tiling.tileLength];
    LocalTensor<float> tmp2 = calc_fp32[3 * tiling.tileLength];
    LocalTensor<float> tmp3 = calc_fp32[4 * tiling.tileLength];

    // Use a strict 32B-aligned vector length for all vector instructions.
    constexpr uint32_t kAlignT = 32 / sizeof(T);
    constexpr uint32_t kAlignFp32 = 32 / sizeof(float);
    constexpr uint32_t kMaxAlign = (kAlignT > kAlignFp32) ? kAlignT : kAlignFp32;
    uint32_t calCount = ((cur_len + kMaxAlign - 1) / kMaxAlign) * kMaxAlign;

    if constexpr (std::is_same<T, float>::value) {
        // Avoid UB->UB DataCopy in float path; alias local tensors directly.
        x_fp32 = xLocal;
        y_fp32 = yLocal;
    } else {
        x_fp32 = calc_fp32;
        y_fp32 = calc_fp32[tiling.tileLength];
        Cast(x_fp32, xLocal, RoundMode::CAST_NONE, calCount);
        Cast(y_fp32, yLocal, RoundMode::CAST_NONE, calCount);
    }

    // Sanitize padded tail to reduce hardware exceptions from dirty UB values.
    if (cur_len < calCount) {
        Duplicate(tmp3, 1.0f, calCount);
        Mul(x_fp32, x_fp32, tmp3, calCount);
    }

    // sigmoid(x) = 1 / (1 + exp(-x))
    Muls(tmp1, x_fp32, -1.0f, calCount);
    Mins(tmp1, tmp1, 88.0f, calCount);
    Maxs(tmp1, tmp1, -88.0f, calCount);
    Exp(tmp1, tmp1, calCount);
    Adds(tmp1, tmp1, 1.0f, calCount);
    Duplicate(tmp3, 1.0f, calCount);
    Div(x_fp32, tmp3, tmp1, calCount);

    if (hasPosWeight) {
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
        // Reuse y_fp32 buffer for dout conversion in non-float path.
        dout_fp32 = y_fp32;
        Cast(dout_fp32, doutLocal, RoundMode::CAST_NONE, calCount);
    }
    Mul(x_fp32, x_fp32, dout_fp32, calCount);

    if (hasWeight) {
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
        // Use vector op copy instead of UB->UB DataCopy on float path.
        Adds(outLocal, x_fp32, 0.0f, calCount);
    } else if constexpr (std::is_same<T, bfloat16_t>::value) {
        Cast(outLocal, x_fp32, RoundMode::CAST_RINT, calCount);
    } else {
        Cast(outLocal, x_fp32, RoundMode::CAST_NONE, calCount);
    }

    outQueueGrad.EnQue(outLocal);

    if (hasWeight) {
        inQueueWeight.FreeTensor(wLocal);
    }
    if (hasPosWeight) {
        inQueuePosWeight.FreeTensor(posWLocal);
    }
    inQueuePredict.FreeTensor(xLocal);
    inQueueTarget.FreeTensor(yLocal);
    inQueueDout.FreeTensor(doutLocal);
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsGradV2<T>::CopyOut(int32_t index, uint32_t cur_len)
{
    uint32_t tileStart = static_cast<uint32_t>(index) * tiling.tileLength;
    LocalTensor<T> outLocal = outQueueGrad.DeQue<T>();

    DataCopy(gradGm[tileStart], outLocal, cur_len);

    outQueueGrad.FreeTensor(outLocal);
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
