#ifndef SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_H
#define SOFTMAX_CROSS_ENTROPY_WITH_LOGITS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_cross_entropy_with_logits_tiling_data.h"
#include "softmax_cross_entropy_with_logits_tiling_key.h"
#include <type_traits>

namespace NsSoftmaxCrossEntropyWithLogits {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class KernelSoftmaxCrossEntropyWithLogits {
public:
    __aicore__ inline KernelSoftmaxCrossEntropyWithLogits() {};
    __aicore__ inline void Init(GM_ADDR features, GM_ADDR labels, GM_ADDR loss, GM_ADDR backprop,
                                uint64_t batchSize, uint64_t numClasses,
                                uint64_t blockLength, uint64_t tileNum, uint64_t tileLength);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t rowOffset, int32_t rowCount);
    __aicore__ inline void Compute(int32_t rowOffset, int32_t rowCount);
    __aicore__ inline void CopyOut(int32_t rowOffset, int32_t rowCount);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> featuresQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> labelsQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> lossQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> backpropQueue;
    TBuf<QuePosition::VECCALC> lnBuf;
    TBuf<QuePosition::VECCALC> featuresFloatBuf;
    TBuf<QuePosition::VECCALC> labelsFloatBuf;
    TBuf<QuePosition::VECCALC> tmpFloatBuf;
    TBuf<QuePosition::VECCALC> lossOneBuf;  // 专门用于half/bf16场景下，单个loss值的安全Cast中转
    TBuf<QuePosition::VECCALC> reduceTmpBuf;
    TBuf<QuePosition::VECCALC> backpropFloatBuf;

    GlobalTensor<T> featuresGm;
    GlobalTensor<T> labelsGm;
    GlobalTensor<T> lossGm;
    GlobalTensor<T> backpropGm;

    uint64_t batchSize;
    uint64_t numClasses;
    uint64_t blockLength;
    uint64_t tileNum;
    uint64_t tileLength;
    uint64_t blockOffset;
    uint64_t validRows;
    uint64_t alignedNumClasses64;
};

template <typename T>
__aicore__ inline void KernelSoftmaxCrossEntropyWithLogits<T>::Init(
    GM_ADDR features, GM_ADDR labels, GM_ADDR loss, GM_ADDR backprop,
    uint64_t batchSize, uint64_t numClasses,
    uint64_t blockLength, uint64_t tileNum, uint64_t tileLength)
{
    this->batchSize   = batchSize;
    this->numClasses  = numClasses;
    this->blockLength = blockLength;
    this->tileNum     = tileNum;
    this->tileLength  = tileLength;
    this->blockOffset = blockLength * GetBlockIdx();

    if (this->blockOffset >= this->batchSize) {
        this->validRows = 0;
    } else {
        uint64_t remain = this->batchSize - this->blockOffset;
        this->validRows = (this->blockLength < remain) ? this->blockLength : remain;
    }
    this->alignedNumClasses64 = ((numClasses + 63) / 64) * 64;  // 赋值给成员变量
    //新增计算
    // uint64_t alignedNumClasses = ((numClasses + 7) / 8) * 8;
    //uint64_t alignedNumClasses64 = ((numClasses + 63) / 64) * 64;

    featuresGm.SetGlobalBuffer((__gm__ T*)features + blockOffset * numClasses, validRows * numClasses);
    labelsGm.SetGlobalBuffer((__gm__ T*)labels + blockOffset * numClasses, validRows * numClasses);
    lossGm.SetGlobalBuffer((__gm__ T*)loss + blockOffset, validRows);
    backpropGm.SetGlobalBuffer((__gm__ T*)backprop + blockOffset * numClasses, validRows * numClasses);

    pipe.InitBuffer(featuresQueue, BUFFER_NUM, tileLength * alignedNumClasses64 * sizeof(T));
    pipe.InitBuffer(labelsQueue,   BUFFER_NUM, tileLength * alignedNumClasses64 * sizeof(T));
    pipe.InitBuffer(lossQueue,     BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(backpropQueue, BUFFER_NUM, tileLength * numClasses * sizeof(T));
    pipe.InitBuffer(lnBuf,             alignedNumClasses64 / 64 * sizeof(float) + 32);
    pipe.InitBuffer(featuresFloatBuf,  alignedNumClasses64 * sizeof(float));
    pipe.InitBuffer(labelsFloatBuf,    alignedNumClasses64 * sizeof(float));
    pipe.InitBuffer(tmpFloatBuf,       alignedNumClasses64 * sizeof(float));
    //pipe.InitBuffer(rowTmpBuf,         numClasses * sizeof(float));
    pipe.InitBuffer(lossOneBuf, 32);  // 固定32字节，够存1个任意类型的元素，且满足对齐
    pipe.InitBuffer(reduceTmpBuf, alignedNumClasses64 * sizeof(float) * 2);
    //pipe.InitBuffer(sumBuf, numClasses * sizeof(float));  // 借用存labels这行
    pipe.InitBuffer(backpropFloatBuf, alignedNumClasses64 * sizeof(float));
}

template <typename T>
__aicore__ inline void KernelSoftmaxCrossEntropyWithLogits<T>::CopyIn(int32_t rowOffset, int32_t rowCount)
{
    LocalTensor<T> featuresLocal = featuresQueue.AllocTensor<T>();
    LocalTensor<T> labelsLocal   = labelsQueue.AllocTensor<T>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = rowCount * numClasses * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    // uint8_t padCount = (uint8_t)(alignedNumClasses64 - numClasses);
    // DataCopyPadExtParams<T> padParams{true, 0, padCount, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

    DataCopyPad(featuresLocal, featuresGm[rowOffset * numClasses], copyParams, padParams);
    DataCopyPad(labelsLocal,   labelsGm[rowOffset * numClasses],   copyParams, padParams);

    featuresQueue.EnQue(featuresLocal);
    labelsQueue.EnQue(labelsLocal);
}

//3.0,5.0
template <typename T>
__aicore__ inline void KernelSoftmaxCrossEntropyWithLogits<T>::Compute(int32_t rowOffset, int32_t rowCount)
{
    LocalTensor<T>     featuresLocal = featuresQueue.DeQue<T>();
    LocalTensor<T>     labelsLocal   = labelsQueue.DeQue<T>();
    LocalTensor<T>     backpropLocal = backpropQueue.AllocTensor<T>();
    LocalTensor<T>     lossLocal     = lossQueue.AllocTensor<T>();
    LocalTensor<float> featuresFloat = featuresFloatBuf.Get<float>();
    LocalTensor<float> labelsFloat   = labelsFloatBuf.Get<float>();
    LocalTensor<float> tmpFloat      = tmpFloatBuf.Get<float>();
    LocalTensor<float> lnTensor      = lnBuf.Get<float>();
    LocalTensor<float> reduceTmp = reduceTmpBuf.Get<float>();
    LocalTensor<float> backpropFloat = backpropFloatBuf.Get<float>();

    int32_t nc = (int32_t)numClasses;
    int32_t alignedNc64 = ((nc + 63) / 64) * 64;
    int32_t repeatTime = alignedNc64 / 64;

    for (int32_t row = 0; row < rowCount; row++) {
        int32_t rowBase = row * nc;

        if constexpr (std::is_same_v<T, float>) {
            Adds(featuresFloat, featuresLocal[rowBase], 0.0f, nc);
            Adds(labelsFloat, labelsLocal[rowBase], 0.0f, nc);
        } else {
            Cast(featuresFloat, featuresLocal[rowBase], RoundMode::CAST_NONE, nc);
            Cast(labelsFloat, labelsLocal[rowBase], RoundMode::CAST_NONE, nc);
        }

        float maxVal = featuresFloat.GetValue(0);
        if (nc <= 64) {
            for (int32_t j = 1; j < nc; j++) {
                float v = featuresFloat.GetValue(j);
                if (v > maxVal) {
                    maxVal = v;
                }
            }
        } else {
            for (int32_t j = nc; j < alignedNc64; j++) {
                featuresFloat.SetValue(j, -1e20f);
            }
            ReduceMax(lnTensor, featuresFloat, reduceTmp, 64, repeatTime, 8, false);
            maxVal = lnTensor.GetValue(0);
            for (int32_t r = 1; r < repeatTime; r++) {
                float v = lnTensor.GetValue(r);
                if (v > maxVal) {
                    maxVal = v;
                }
            }
        }

        Adds(tmpFloat, featuresFloat, -maxVal, nc);
        Exp(featuresFloat, tmpFloat, nc);

        float sumVal = 0.0f;
        if (nc <= 64) {
            for (int32_t j = 0; j < nc; j++) {
                sumVal += featuresFloat.GetValue(j);
            }
        } else {
            for (int32_t j = nc; j < alignedNc64; j++) {
                featuresFloat.SetValue(j, 0.0f);
            }
            ReduceSum(lnTensor, featuresFloat, reduceTmp, 64, repeatTime, 8);
            for (int32_t r = 0; r < repeatTime; r++) {
                sumVal += lnTensor.GetValue(r);
            }
        }

        lnTensor.SetValue(0, sumVal);
        Ln(lnTensor, lnTensor, 1);
        pipe_barrier(PIPE_V);
        float logSumVal = lnTensor.GetValue(0);

        Muls(featuresFloat, featuresFloat, 1.0f / sumVal, nc);
        Sub(backpropFloat, featuresFloat, labelsFloat, nc);

        float lossVal = 0.0f;
        if (nc <= 64) {
            for (int32_t j = 0; j < nc; j++) {
                lossVal += -labelsFloat.GetValue(j) * (tmpFloat.GetValue(j) - logSumVal);
            }
        } else {
            Adds(tmpFloat, tmpFloat, -logSumVal, nc);
            for (int32_t j = nc; j < alignedNc64; j++) {
                tmpFloat.SetValue(j, 0.0f);
                labelsFloat.SetValue(j, 0.0f);
            }
            Mul(labelsFloat, labelsFloat, tmpFloat, nc);
            ReduceSum(lnTensor, labelsFloat, reduceTmp, 64, repeatTime, 8);
            for (int32_t r = 0; r < repeatTime; r++) {
                lossVal += -lnTensor.GetValue(r);
            }
        }

        if constexpr (std::is_same_v<T, float>) {
            lossLocal.SetValue(row, lossVal);
            Adds(backpropLocal[rowBase], backpropFloat, 0.0f, nc);
        } else {
            lnTensor.SetValue(0, lossVal);
            LocalTensor<T> lossOneTensor = lossOneBuf.Get<T>();
            Cast(lossOneTensor, lnTensor, RoundMode::CAST_ROUND, 1);
            lossLocal.SetValue(row, lossOneTensor.GetValue(0));
            Cast(backpropLocal[rowBase], backpropFloat, RoundMode::CAST_ROUND, nc);
        }
    }

    backpropQueue.EnQue<T>(backpropLocal);
    lossQueue.EnQue<T>(lossLocal);
    featuresQueue.FreeTensor(featuresLocal);
    labelsQueue.FreeTensor(labelsLocal);
    return;

    // 第一步：Cast成float
    if constexpr (std::is_same_v<T, float>) {
        Adds(featuresFloat, featuresLocal, 0.0f, nc);
        Adds(labelsFloat, labelsLocal, 0.0f, nc);
    } else {
        Cast(featuresFloat, featuresLocal, RoundMode::CAST_NONE, nc);
        Cast(labelsFloat,   labelsLocal,   RoundMode::CAST_NONE, nc);
    }
    // 补0
    for (int32_t j = nc; j < alignedNc64; j++) {
        featuresFloat.SetValue(j, 0.0f);
        labelsFloat.SetValue(j, 0.0f);
    }

    // // 第二步：找max（标量）
    // float maxVal = featuresFloat.GetValue(0);
    // for (int32_t j = 1; j < nc; j++) {
    //     float v = featuresFloat.GetValue(j);
    //     if (v > maxVal) maxVal = v;
    // }
    
    // 第二步：找max（ReduceMax）
    // 先把nc到alignedNc64之间补-1e20f
    for (int32_t j = nc; j < alignedNc64; j++) {
        featuresFloat.SetValue(j, -1e20f);
    }
    int32_t repeatTimeMax = alignedNc64 / 64;
    ReduceMax(lnTensor, featuresFloat, reduceTmp, 64, repeatTimeMax, 8, false);
    float maxVal = lnTensor.GetValue(0);
    for (int32_t r = 1; r < repeatTimeMax; r++) {
        float v = lnTensor.GetValue(r);
        if (v > maxVal) maxVal = v;
    }
    // 把补的-1e20f改回0
    for (int32_t j = nc; j < alignedNc64; j++) {
        featuresFloat.SetValue(j, 0.0f);
    }

    // 第三步：sub = features - max，存到tmpFloat
    Adds(tmpFloat, featuresFloat, -maxVal, nc);

    // 第四步：exp(sub)存到featuresFloat
    Exp(featuresFloat, tmpFloat, nc);

    // 第五步：求sum
    for (int32_t j = nc; j < alignedNc64; j++) {
        featuresFloat.SetValue(j, 0.0f);
    }
    ReduceSum(lnTensor, featuresFloat, reduceTmp, 64, repeatTime, 8);
    float sumVal = 0.0f;
    for (int32_t r = 0; r < repeatTime; r++) {
        sumVal += lnTensor.GetValue(r);
    }

    // 第六步：log(sum)，只算1个元素
    lnTensor.SetValue(0, sumVal);
    Ln(lnTensor, lnTensor, 1);
    pipe_barrier(PIPE_V);
    float logSumVal = lnTensor.GetValue(0);

    // 第七步：softmax = exp/sum
    Muls(featuresFloat, featuresFloat, 1.0f / sumVal, nc);

    // 第八步：backprop = softmax - labels
    Sub(backpropFloat, featuresFloat, labelsFloat, nc);

    // 第九步：loss = -sum(labels * (sub - logSum))
    Adds(tmpFloat, tmpFloat, -logSumVal, nc);
    for (int32_t j = nc; j < alignedNc64; j++) {
        tmpFloat.SetValue(j, 0.0f);
    }
    Mul(labelsFloat, labelsFloat, tmpFloat, nc);
    for (int32_t j = nc; j < alignedNc64; j++) {
        labelsFloat.SetValue(j, 0.0f);
    }
    ReduceSum(lnTensor, labelsFloat, reduceTmp, 64, repeatTime, 8);
    float lossVal = 0.0f;
    for (int32_t r = 0; r < repeatTime; r++) {
        lossVal += -lnTensor.GetValue(r);
    }

    // 第十步：写回
    if constexpr (std::is_same_v<T, float>) {
        lossLocal.SetValue(0, lossVal);
        Adds(backpropLocal, backpropFloat, 0.0f, nc);
    } else {
        lnTensor.SetValue(0, lossVal);
        LocalTensor<T> lossOneTensor = lossOneBuf.Get<T>();
        Cast(lossOneTensor, lnTensor, RoundMode::CAST_ROUND, 1);
        lossLocal.SetValue(0, lossOneTensor.GetValue(0));
        Cast(backpropLocal, backpropFloat, RoundMode::CAST_ROUND, nc);
    }
    // int32_t nc = (int32_t)numClasses;
    // int32_t alignedNc = ((nc + 7) / 8) * 8;        // 按8对齐，给ReduceMax用
    // int32_t alignedNc64 = ((nc + 63) / 64) * 64;   // 按64对齐，给ReduceSum用
    // int32_t srcRepStride = alignedNc / 8;           // 给ReduceMax用

    // // 第一步：Cast成float（tileLength=1，只有一行，从offset 0开始，安全）
    // if constexpr (std::is_same_v<T, float>) {
    //     // for (int32_t k = 0; k < nc; k++) {
    //     //     featuresFloat.SetValue(k, featuresLocal.GetValue(k));
    //     //     labelsFloat.SetValue(k, labelsLocal.GetValue(k));
    //     // }
    //     // 用Adds加0来替代标量复制（向量操作）
    //     // 在第一步Adds之前加
    //     if (GetBlockIdx() == 0) {
    //         printf("featuresLocal[0]=%f featuresLocal[999]=%f\n", 
    //             featuresLocal.GetValue(0), featuresLocal.GetValue(999));
    //     }
    //     Adds(featuresFloat, featuresLocal, 0.0f, nc);
    //     Adds(labelsFloat, labelsLocal, 0.0f, nc);
    // } else {
    //     Cast(featuresFloat, featuresLocal, RoundMode::CAST_NONE, nc);
    //     Cast(labelsFloat,   labelsLocal,   RoundMode::CAST_NONE, nc);
    // }
    // // // nc到alignedNc补-1e20f给ReduceMax用
    // // for (int32_t j = nc; j < alignedNc; j++) {
    // //     featuresFloat.SetValue(j, -1e20f);
    // // }
    // // alignedNc到alignedNc64补0给ReduceSum用
    // for (int32_t j = nc; j < alignedNc64; j++) {
    //     featuresFloat.SetValue(j, 0.0f);
    //     labelsFloat.SetValue(j, 0.0f);
    // }
    // // 第二步：找maxVal（WholeReduceMax向量规约）    
    // // 找max（标量）
    // float maxVal = featuresFloat.GetValue(0);
    // for (int32_t j = 1; j < nc; j++) {
    //     float v = featuresFloat.GetValue(j);
    //     if (v > maxVal) maxVal = v;
    // }
    // if (GetBlockIdx() == 0) printf("maxVal=%f\n", maxVal);

    // //向量
    // // // for (int32_t j = nc; j < alignedNc; j++) {
    // // //     featuresFloat.SetValue(j, -1e20f);
    // // //     //labelsFloat.SetValue(j, 0.0f);
    // // // }
    // // int32_t repeatTimeMax = alignedNc64 / 64;
    // // ReduceMax(lnTensor, featuresFloat, reduceTmp, 64, repeatTimeMax, 8, false);
    // // float maxVal = lnTensor.GetValue(0);
    // // for (int32_t r = 1; r < repeatTimeMax; r++) {
    // //     float v = lnTensor.GetValue(r);
    // //     if (v > maxVal) maxVal = v;
    // // }

    // // 第三步：减max（向量API）
    // Adds(featuresFloat, featuresFloat, -maxVal, nc);

    // // 第四步：Exp（向量API）
    // Exp(featuresFloat, featuresFloat, nc);
    // // // Exp之后，把nc到alignedNc之间补0
    // // for (int32_t j = alignedNc; j < alignedNc64; j++) {
    // //     featuresFloat.SetValue(j, 0.0f);
    // // }

    // // 第五步：求sum（WholeReduceSum向量规约）    
    // // // 第五步：求sum（标量）
    // // float sumVal = 0.0f;
    // // for (int32_t j = 0; j < nc; j++) {
    // //     sumVal += featuresFloat.GetValue(j);
    // // }
    // // // 第五步：求sum
    // // // 先补对齐位置为0
    // // for (int32_t j = nc; j < alignedNc; j++) {
    // //     featuresFloat.SetValue(j, 0.0f);
    // // }
    // // // 用WholeReduceSum触发vcadd累加
    // // WholeReduceSum(lnTensor, featuresFloat, alignedNc, 1, 1, 1, srcRepStride);
    // // // 用GetAccVal获取真正的全局sum
    // // float sumVal = GetAccVal<float>();

    // // 第五步：求sum（ReduceSum）
    // //手动补0
    // for (int32_t j = nc; j < alignedNc64; j++) {
    //     featuresFloat.SetValue(j, 0.0f);
    // }
    // int32_t repeatTime = alignedNc64 / 64;
    // ReduceSum(lnTensor, featuresFloat, reduceTmp, 64, repeatTime, 8);
    // float sumVal = 0.0f;
    // for (int32_t r = 0; r < repeatTime; r++) {
    //     sumVal += lnTensor.GetValue(r);
    // }
    // if (GetBlockIdx() == 0){
    //     printf("sumVal = %f\n", sumVal);
    // }

    // // 第六步：softmax = exp / sum（向量Muls）
    // Muls(featuresFloat, featuresFloat, 1.0f / sumVal, nc);
    // // featuresFloat现在是softmax

    // // 第七步：backprop = softmax - labels（向量Sub，先算，因为后面Ln会覆盖featuresFloat）
    // Sub(tmpFloat, featuresFloat, labelsFloat, nc);
    // // tmpFloat现在是backprop

    // // 第八步：log(softmax)（向量Ln）
    // Ln(featuresFloat, featuresFloat, nc);
    // // featuresFloat现在是log(softmax)

    // // // 第九步：lossVal = -sum(labels * log(softmax))（标量累加）
    // // float lossVal = 0.0f;
    // // for (int32_t j = 0; j < nc; j++) {
    // //     lossVal += -labelsFloat.GetValue(j) * featuresFloat.GetValue(j);
    // // }
    // if (GetBlockIdx() == 0) {
    //     printf("featuresFloat after Ln[0]=%f featuresFloat[999]=%f\n",
    //         featuresFloat.GetValue(0), featuresFloat.GetValue(999));
    // }
    // // 第九步：lossVal向量化
    // Mul(labelsFloat, labelsFloat, featuresFloat, nc);
    // for (int32_t j = nc; j < alignedNc64; j++) {
    //     labelsFloat.SetValue(j, 0.0f);
    // }
    // ReduceSum(lnTensor, labelsFloat, reduceTmp, 64, repeatTime, 8);
    // float lossVal = 0.0f;
    // for (int32_t r = 0; r < repeatTime; r++) {
    //     lossVal += -lnTensor.GetValue(r);
    // }

    // // 第十步：写回lossLocal和backpropLocal
    // if constexpr (std::is_same_v<T, float>) {
    //     lossLocal.SetValue(0, lossVal);
    //     // for (int32_t j = 0; j < nc; j++) {
    //     //     backpropLocal.SetValue(j, tmpFloat.GetValue(j));
    //     // }
    //     Adds(backpropLocal, tmpFloat, 0.0f, nc);  // 向量复制
    // } else {
    //     lnTensor.SetValue(0, lossVal);
    //     LocalTensor<T> lossOneTensor = lossOneBuf.Get<T>();
    //     Cast(lossOneTensor, lnTensor, RoundMode::CAST_ROUND, 1);
    //     lossLocal.SetValue(0, lossOneTensor.GetValue(0));
    //     Cast(backpropLocal, tmpFloat, RoundMode::CAST_ROUND, nc);
    // }

    backpropQueue.EnQue<T>(backpropLocal);
    lossQueue.EnQue<T>(lossLocal);
    featuresQueue.FreeTensor(featuresLocal);
    labelsQueue.FreeTensor(labelsLocal);
}

template <typename T>
__aicore__ inline void KernelSoftmaxCrossEntropyWithLogits<T>::CopyOut(int32_t rowOffset, int32_t rowCount)
{
    LocalTensor<T> backpropLocal = backpropQueue.DeQue<T>();
    LocalTensor<T> lossLocal     = lossQueue.DeQue<T>();

    DataCopyExtParams copyParamsBackprop;
    copyParamsBackprop.blockCount = 1;
    copyParamsBackprop.blockLen = rowCount * numClasses * sizeof(T);
    copyParamsBackprop.srcStride = 0;
    copyParamsBackprop.dstStride = 0;
    DataCopyPad(backpropGm[rowOffset * numClasses], backpropLocal, copyParamsBackprop);

    DataCopyExtParams copyParamsLoss;
    copyParamsLoss.blockCount = 1;
    copyParamsLoss.blockLen = rowCount * sizeof(T);
    copyParamsLoss.srcStride = 0;
    copyParamsLoss.dstStride = 0;
    DataCopyPad(lossGm[rowOffset], lossLocal, copyParamsLoss);

    backpropQueue.FreeTensor(backpropLocal);
    lossQueue.FreeTensor(lossLocal);
}

template <typename T>
__aicore__ inline void KernelSoftmaxCrossEntropyWithLogits<T>::Process()
{
    if (validRows == 0) {
        return;
    }

    int32_t fullTileNum = (int32_t)(validRows / tileLength);
    for (int32_t i = 0; i < fullTileNum; i++) {
        int32_t rowOffset = i * tileLength;
        CopyIn(rowOffset, tileLength);
        Compute(rowOffset, tileLength);
        CopyOut(rowOffset, tileLength);
    }
    int32_t tail = (int32_t)validRows - fullTileNum * (int32_t)tileLength;
    if (tail > 0) {
        int32_t rowOffset = fullTileNum * (int32_t)tileLength;
        CopyIn(rowOffset, tail);
        Compute(rowOffset, tail);
        CopyOut(rowOffset, tail);
    }
}

} // namespace NsSoftmaxCrossEntropyWithLogits
#endif
