#include "kernel_operator.h"
#include <cmath>
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 32;

#if defined(__CCE_KT_TEST__)
using bfloat16 = uint16_t;
#else
using bfloat16 = uint16_t;
#endif

class KernelSoftplusBackward {
public:
    __aicore__ inline KernelSoftplusBackward() {}

    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput, GM_ADDR workspace, 
                               uint32_t smallCoreDataNum, uint32_t bigCoreDataNum,
                               uint32_t finalBigTileNum, uint32_t finalSmallTileNum,
                               uint32_t tileDataNum, uint32_t smallTailDataNum,
                               uint32_t bigTailDataNum, uint32_t tailBlockNum,
                               uint32_t bigprocessDataNum_computes, uint32_t smallprocessDataNum_computes,
                               uint32_t tailbigprocessDataNum_computes, uint32_t tailsmallprocessDataNum_computes,
                               uint32_t dataType, uint32_t typeLength,
                               float beta, float threshold) {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        
        uint32_t coreIdx = GetBlockIdx();
        this->betaVal = beta;
        this->thresholdVal = threshold;
        this->dataType = dataType;
        this->typeLength = typeLength;

        if (coreIdx < tailBlockNum) {
            this->coreDataNum = bigCoreDataNum;
            this->tileNum = finalBigTileNum;
            this->tailDataNum = bigTailDataNum;
            this->processDataNum_computes = bigprocessDataNum_computes;
            this->tailprocessDataNum_computes = tailbigprocessDataNum_computes;
        } else {
            this->coreDataNum = smallCoreDataNum;
            this->tileNum = finalSmallTileNum;
            this->tailDataNum = smallTailDataNum;
            this->processDataNum_computes = smallprocessDataNum_computes;
            this->tailprocessDataNum_computes = tailsmallprocessDataNum_computes;
        }
        this->tileDataNum = tileDataNum;

        uint32_t globalOffset = 0;
        if (coreIdx < tailBlockNum) {
            globalOffset = coreIdx * bigCoreDataNum;
        } else {
            globalOffset = tailBlockNum * bigCoreDataNum + (coreIdx - tailBlockNum) * smallCoreDataNum;
        }

        if (dataType == 0) {
            auto gradOutputHalf = reinterpret_cast<__gm__ half*>(gradOutput);
            auto selfHalf = reinterpret_cast<__gm__ half*>(self);
            auto gradInputHalf = reinterpret_cast<__gm__ half*>(gradInput);
            
            gradOutputGmHalf.SetGlobalBuffer(gradOutputHalf + globalOffset, this->coreDataNum);
            selfGmHalf.SetGlobalBuffer(selfHalf + globalOffset, this->coreDataNum);
            gradInputGmHalf.SetGlobalBuffer(gradInputHalf + globalOffset, this->coreDataNum);
        } else if (dataType == 1) {
            auto gradOutputFloat = reinterpret_cast<__gm__ float*>(gradOutput);
            auto selfFloat = reinterpret_cast<__gm__ float*>(self);
            auto gradInputFloat = reinterpret_cast<__gm__ float*>(gradInput);
            
            gradOutputGmFloat.SetGlobalBuffer(gradOutputFloat + globalOffset, this->coreDataNum);
            selfGmFloat.SetGlobalBuffer(selfFloat + globalOffset, this->coreDataNum);
            gradInputGmFloat.SetGlobalBuffer(gradInputFloat + globalOffset, this->coreDataNum);
        } else if (dataType == 2) {
            auto gradOutputBf16 = reinterpret_cast<__gm__ bfloat16*>(gradOutput);
            auto selfBf16 = reinterpret_cast<__gm__ bfloat16*>(self);
            auto gradInputBf16 = reinterpret_cast<__gm__ bfloat16*>(gradInput);
            
            gradOutputGmBf16.SetGlobalBuffer(gradOutputBf16 + globalOffset, this->coreDataNum);
            selfGmBf16.SetGlobalBuffer(selfBf16 + globalOffset, this->coreDataNum);
            gradInputGmBf16.SetGlobalBuffer(gradInputBf16 + globalOffset, this->coreDataNum);
        }

        uint32_t bufferSizeCompute = this->processDataNum_computes * sizeof(float);
        uint32_t bufferSizeCopy = this->tileDataNum * typeLength;

        pipe.InitBuffer(gradOutputQueue, BUFFER_NUM, bufferSizeCopy);
        pipe.InitBuffer(selfQueue, BUFFER_NUM, bufferSizeCopy);
        pipe.InitBuffer(gradInputQueue, BUFFER_NUM, bufferSizeCopy);
        
        pipe.InitBuffer(betaSelfBuf, bufferSizeCompute);
        pipe.InitBuffer(expNegBetaSelfBuf, bufferSizeCompute);
        pipe.InitBuffer(onePlusExpBuf, bufferSizeCompute);
        pipe.InitBuffer(sigmoidBuf, bufferSizeCompute);
        pipe.InitBuffer(thresholdBuf, bufferSizeCompute);
        pipe.InitBuffer(maskBuf, bufferSizeCompute);
        pipe.InitBuffer(safeBetaSelfBuf, bufferSizeCompute);
        pipe.InitBuffer(tempBuf1, bufferSizeCompute);
        pipe.InitBuffer(tempBuf2, bufferSizeCompute);
        pipe.InitBuffer(linearResultBuf, bufferSizeCompute);
        pipe.InitBuffer(softplusResultBuf, bufferSizeCompute);
        pipe.InitBuffer(selectResultBuf, bufferSizeCompute);
        pipe.InitBuffer(gradOutputFloatBuf, bufferSizeCompute);
        pipe.InitBuffer(selfFloatBuf, bufferSizeCompute);
        pipe.InitBuffer(gradInputFloatBuf, bufferSizeCompute);
        pipe.InitBuffer(constantOneBuf, bufferSizeCompute);
        pipe.InitBuffer(negBetaSelfBuf, bufferSizeCompute);
        pipe.InitBuffer(precisionBetaSelfBuf, bufferSizeCompute);
        
        pipe.InitBuffer(divNumeratorBuf, bufferSizeCompute);
        pipe.InitBuffer(divDenominatorBuf, bufferSizeCompute);
    }

    __aicore__ inline void Process() {
        int32_t loopCount = this->tileNum;
        
        for (int32_t i = 0; i < loopCount - 1; i++) {
            this->processDataNum = this->tileDataNum;
            this->currentProcessDataNumComputes = this->processDataNum_computes;
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
        
        this->processDataNum = this->tailDataNum;
        this->currentProcessDataNumComputes = this->tailprocessDataNum_computes;
        CopyIn(loopCount - 1);
        Compute(loopCount - 1);
        CopyOut(loopCount - 1);
    }

private:
    __aicore__ inline void CopyIn(int32_t progress) {
        if (dataType == 0) {
            LocalTensor<half> gradOutputLocal = gradOutputQueue.AllocTensor<half>();
            LocalTensor<half> selfLocal = selfQueue.AllocTensor<half>();
            
            DataCopy(gradOutputLocal, gradOutputGmHalf[progress * this->tileDataNum], this->processDataNum);
            DataCopy(selfLocal, selfGmHalf[progress * this->tileDataNum], this->processDataNum);
            
            gradOutputQueue.EnQue(gradOutputLocal);
            selfQueue.EnQue(selfLocal);
        } else if (dataType == 1) {
            LocalTensor<float> gradOutputLocal = gradOutputQueue.AllocTensor<float>();
            LocalTensor<float> selfLocal = selfQueue.AllocTensor<float>();
            
            DataCopy(gradOutputLocal, gradOutputGmFloat[progress * this->tileDataNum], this->processDataNum);
            DataCopy(selfLocal, selfGmFloat[progress * this->tileDataNum], this->processDataNum);
            
            gradOutputQueue.EnQue(gradOutputLocal);
            selfQueue.EnQue(selfLocal);
        } else if (dataType == 2) {
            LocalTensor<bfloat16> gradOutputLocal = gradOutputQueue.AllocTensor<bfloat16>();
            LocalTensor<bfloat16> selfLocal = selfQueue.AllocTensor<bfloat16>();
            
            DataCopy(gradOutputLocal, gradOutputGmBf16[progress * this->tileDataNum], this->processDataNum);
            DataCopy(selfLocal, selfGmBf16[progress * this->tileDataNum], this->processDataNum);
            
            gradOutputQueue.EnQue(gradOutputLocal);
            selfQueue.EnQue(selfLocal);
        }
    }

    __aicore__ inline float Bf16ToFloat(bfloat16 bf_val) {
        uint32_t tmp = (static_cast<uint32_t>(bf_val) << 16);
        return *reinterpret_cast<float*>(&tmp);
    }

    __aicore__ inline bfloat16 FloatToBf16(float f_val) {
        uint32_t tmp = *reinterpret_cast<uint32_t*>(&f_val);
        uint32_t rounding_bias = ((tmp >> 16) & 1) + 0x7FFF;
        tmp += rounding_bias;
        return static_cast<bfloat16>(tmp >> 16);
    }

    __aicore__ inline void Compute(int32_t progress) {
        const float zero = 0.0f;
        const float one_val = 1.0f;
        const float neg_one = -1.0f;

        LocalTensor<float> gradOutputFloat = gradOutputFloatBuf.Get<float>();
        LocalTensor<float> selfFloat = selfFloatBuf.Get<float>();
        LocalTensor<float> gradInputFloat = gradInputFloatBuf.Get<float>();
        
        Duplicate(gradOutputFloat, zero, this->currentProcessDataNumComputes);
        Duplicate(selfFloat, zero, this->currentProcessDataNumComputes);
        Duplicate(gradInputFloat, zero, this->currentProcessDataNumComputes);

        if (dataType == 0) {
            LocalTensor<half> gradOutputLocal = gradOutputQueue.DeQue<half>();
            LocalTensor<half> selfLocal = selfQueue.DeQue<half>();
            
            Cast(gradOutputFloat, gradOutputLocal, RoundMode::CAST_NONE, this->processDataNum);
            Cast(selfFloat, selfLocal, RoundMode::CAST_NONE, this->processDataNum);
            
            gradOutputQueue.FreeTensor(gradOutputLocal);
            selfQueue.FreeTensor(selfLocal);
        } else if (dataType == 1) {
            LocalTensor<float> gradOutputLocal = gradOutputQueue.DeQue<float>();
            LocalTensor<float> selfLocal = selfQueue.DeQue<float>();
            
            DataCopy(gradOutputFloat, gradOutputLocal, this->processDataNum);
            DataCopy(selfFloat, selfLocal, this->processDataNum);
            
            gradOutputQueue.FreeTensor(gradOutputLocal);
            selfQueue.FreeTensor(selfLocal);
        } else if (dataType == 2) {
            LocalTensor<bfloat16> gradOutputLocal = gradOutputQueue.DeQue<bfloat16>();
            LocalTensor<bfloat16> selfLocal = selfQueue.DeQue<bfloat16>();
            
            for (uint32_t i = 0; i < this->processDataNum; ++i) {
                bfloat16 bf_val_grad = gradOutputLocal.GetValue(i);
                bfloat16 bf_val_self = selfLocal.GetValue(i);
                float f_val_grad = Bf16ToFloat(bf_val_grad);
                float f_val_self = Bf16ToFloat(bf_val_self);
                gradOutputFloat.SetValue(i, f_val_grad);
                selfFloat.SetValue(i, f_val_self);
            }
            
            gradOutputQueue.FreeTensor(gradOutputLocal);
            selfQueue.FreeTensor(selfLocal);
        }
        
        // 1. 计算 beta * self
        LocalTensor<float> betaSelf = betaSelfBuf.Get<float>();
        Duplicate(betaSelf, zero, this->currentProcessDataNumComputes);
        Muls(betaSelf, selfFloat, this->betaVal, this->currentProcessDataNumComputes);

        // 2. 创建常量张量
        LocalTensor<float> constantOneTensor = constantOneBuf.Get<float>();
        Duplicate(constantOneTensor, one_val, this->currentProcessDataNumComputes);
        
        LocalTensor<float> thresholdTensor = thresholdBuf.Get<float>();
        Duplicate(thresholdTensor, this->thresholdVal, this->currentProcessDataNumComputes);

        // 3. 生成线性分支掩码
        LocalTensor<uint8_t> linearMask = maskBuf.Get<uint8_t>();
        Compare(linearMask, betaSelf, thresholdTensor, CMPMODE::GT, this->currentProcessDataNumComputes);

        // 4. 高精度sigmoid计算（关键修复）
        LocalTensor<float> sigmoid = sigmoidBuf.Get<float>();
        Duplicate(sigmoid, zero, this->currentProcessDataNumComputes);
        
        // 计算 -beta * self
        LocalTensor<float> negBetaSelf = negBetaSelfBuf.Get<float>();
        Duplicate(negBetaSelf, zero, this->currentProcessDataNumComputes);
        Muls(negBetaSelf, betaSelf, neg_one, this->currentProcessDataNumComputes);

        // 溢出保护
        float expSafeThreshold = (dataType == 2) ? 80.0f : 50.0f;
        LocalTensor<float> maxThresholdTensor = tempBuf1.Get<float>();
        Duplicate(maxThresholdTensor, expSafeThreshold, this->currentProcessDataNumComputes);
        
        LocalTensor<float> safeNegBetaSelf = safeBetaSelfBuf.Get<float>();
        Min(safeNegBetaSelf, negBetaSelf, maxThresholdTensor, this->currentProcessDataNumComputes);

        // 计算exp(-beta * self)
        LocalTensor<float> expNegBetaSelf = expNegBetaSelfBuf.Get<float>();
        Exp(expNegBetaSelf, safeNegBetaSelf, this->currentProcessDataNumComputes);

        // 计算1 + exp(-beta * self)
        LocalTensor<float> onePlusExp = onePlusExpBuf.Get<float>();
        Adds(onePlusExp, expNegBetaSelf, one_val, this->currentProcessDataNumComputes);

        LocalTensor<float> numerator = divNumeratorBuf.Get<float>();
        LocalTensor<float> denominator = divDenominatorBuf.Get<float>();
        
        Duplicate(numerator, one_val, this->currentProcessDataNumComputes);
        DataCopy(denominator, onePlusExp, this->currentProcessDataNumComputes);
        
        Div(sigmoid, numerator, denominator, this->currentProcessDataNumComputes);

        // 5. 根据掩码选择梯度因子
        LocalTensor<float> gradFactor = selectResultBuf.Get<float>();
        Select(gradFactor, linearMask, constantOneTensor, sigmoid, 
              SELMODE::VSEL_TENSOR_TENSOR_MODE, this->currentProcessDataNumComputes);

        // 6. 计算最终梯度
        Mul(gradInputFloat, gradOutputFloat, gradFactor, this->currentProcessDataNumComputes);

        // 7. 输出结果
        if (dataType == 0) {
            LocalTensor<half> outputLocal = gradInputQueue.AllocTensor<half>();
            Cast(outputLocal, gradInputFloat, RoundMode::CAST_RINT, this->processDataNum);
            gradInputQueue.EnQue(outputLocal);
        } else if (dataType == 1) {
            LocalTensor<float> outputLocal = gradInputQueue.AllocTensor<float>();
            DataCopy(outputLocal, gradInputFloat, this->processDataNum);
            gradInputQueue.EnQue(outputLocal);
        } else if (dataType == 2) {
            LocalTensor<bfloat16> outputLocal = gradInputQueue.AllocTensor<bfloat16>();
            for (uint32_t i = 0; i < this->processDataNum; ++i) {
                float f_val = gradInputFloat.GetValue(i);
                bfloat16 bf_val = FloatToBf16(f_val);
                outputLocal.SetValue(i, bf_val);
            }
            gradInputQueue.EnQue(outputLocal);
        }
    }

    __aicore__ inline void CopyOut(int32_t progress) {
        if (dataType == 0) {
            LocalTensor<half> yLocal = gradInputQueue.DeQue<half>();
            DataCopy(gradInputGmHalf[progress * this->tileDataNum], yLocal, this->processDataNum);
            gradInputQueue.FreeTensor(yLocal);
        } else if (dataType == 1) {
            LocalTensor<float> yLocal = gradInputQueue.DeQue<float>();
            DataCopy(gradInputGmFloat[progress * this->tileDataNum], yLocal, this->processDataNum);
            gradInputQueue.FreeTensor(yLocal);
        } else if (dataType == 2) {
            LocalTensor<bfloat16> yLocal = gradInputQueue.DeQue<bfloat16>();
            DataCopy(gradInputGmBf16[progress * this->tileDataNum], yLocal, this->processDataNum);
            gradInputQueue.FreeTensor(yLocal);
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradOutputQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> selfQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> gradInputQueue;
    
    TBuf<QuePosition::VECCALC> betaSelfBuf;
    TBuf<QuePosition::VECCALC> expNegBetaSelfBuf;
    TBuf<QuePosition::VECCALC> onePlusExpBuf;
    TBuf<QuePosition::VECCALC> sigmoidBuf;
    TBuf<QuePosition::VECCALC> thresholdBuf;
    TBuf<QuePosition::VECCALC> maskBuf;
    TBuf<QuePosition::VECCALC> safeBetaSelfBuf;
    TBuf<QuePosition::VECCALC> tempBuf1;
    TBuf<QuePosition::VECCALC> tempBuf2;
    TBuf<QuePosition::VECCALC> linearResultBuf;
    TBuf<QuePosition::VECCALC> softplusResultBuf;
    TBuf<QuePosition::VECCALC> selectResultBuf;
    TBuf<QuePosition::VECCALC> gradOutputFloatBuf;
    TBuf<QuePosition::VECCALC> selfFloatBuf;
    TBuf<QuePosition::VECCALC> gradInputFloatBuf;
    TBuf<QuePosition::VECCALC> constantOneBuf;
    TBuf<QuePosition::VECCALC> negBetaSelfBuf;
    TBuf<QuePosition::VECCALC> precisionBetaSelfBuf;
    TBuf<QuePosition::VECCALC> divNumeratorBuf;    
    TBuf<QuePosition::VECCALC> divDenominatorBuf;  

    GlobalTensor<half> gradOutputGmHalf;
    GlobalTensor<half> selfGmHalf;
    GlobalTensor<half> gradInputGmHalf;
    GlobalTensor<float> gradOutputGmFloat;
    GlobalTensor<float> selfGmFloat;
    GlobalTensor<float> gradInputGmFloat;
    GlobalTensor<bfloat16> gradOutputGmBf16;
    GlobalTensor<bfloat16> selfGmBf16;
    GlobalTensor<bfloat16> gradInputGmBf16;
    
    uint32_t dataType;
    uint32_t typeLength;
    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
    uint32_t processDataNum_computes;
    uint32_t tailprocessDataNum_computes;
    uint32_t currentProcessDataNumComputes;
    float betaVal;
    float thresholdVal;
};

extern "C" __global__ __aicore__ void softplus_backward(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput, 
                                                       GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);

    KernelSoftplusBackward op;
    op.Init(gradOutput, self, gradInput, workspace, 
           tiling_data.smallCoreDataNum, tiling_data.bigCoreDataNum,
           tiling_data.finalBigTileNum, tiling_data.finalSmallTileNum,
           tiling_data.tileDataNum, tiling_data.smallTailDataNum,
           tiling_data.bigTailDataNum, tiling_data.tailBlockNum,
           tiling_data.bigprocessDataNum_computes, tiling_data.smallprocessDataNum_computes,
           tiling_data.tailbigprocessDataNum_computes, tiling_data.tailsmallprocessDataNum_computes,
           tiling_data.dataType, tiling_data.typeLength,
           tiling_data.beta, tiling_data.threshold);
    op.Process();
}