#ifndef SIGMOID_H
#define SIGMOID_H

#include "kernel_operator.h"
#include <type_traits>
#include "kernel_tiling/kernel_tiling.h"
#include "../op_host/tiling_key_name.h"

// 缓冲区数量
constexpr int32_t BUFFER_NUM = 2;
// FP32类型下，exp函数的最大输入值，用于裁剪
constexpr float NEG_LN_FP32_MAX = -89;
// FP16类型下，exp函数的最大输入值，用于裁剪
constexpr half NEG_LN_FP16_MAX = -12;

class KernelSigmoid {
public:
    __aicore__ inline KernelSigmoid() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                uint32_t smallCoreDataNum,
                                uint32_t bigCoreDataNum,
                                uint32_t finalBigTileNum,
                                uint32_t finalSmallTileNum,
                                uint32_t tileDataNum,
                                uint32_t smallTailDataNum,
                                uint32_t bigTailDataNum,
                                uint32_t tailBlockNum)
    {
        ASSERT(AscendC::GetBlockNum() != 0);
        uint32_t coreNum = AscendC::GetBlockIdx();
        uint32_t globalOffset = bigCoreDataNum * coreNum;
        this->tileDataNum = tileDataNum;

        if (coreNum < tailBlockNum) {
            coreDataNum = bigCoreDataNum;
            tileNum = finalBigTileNum;
            tailDataNum = bigTailDataNum;
        } else {
            coreDataNum = smallCoreDataNum;
            tileNum = finalSmallTileNum;
            tailDataNum = smallTailDataNum;
            globalOffset -= (bigCoreDataNum - smallCoreDataNum) * (coreNum - tailBlockNum);
        }

        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + globalOffset, coreDataNum);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y + globalOffset, coreDataNum);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileDataNum * sizeof(DTYPE_X));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tileDataNum * sizeof(DTYPE_Y));

        if (TILING_KEY_IS(TILING_KEY_POLY_WITH_CAST)) {
            pipe.InitBuffer(tmp1, tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp2, tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp3, tileDataNum * sizeof(float));
        } else if (TILING_KEY_IS(TILING_KEY_POLY_NO_CAST)) {
            pipe.InitBuffer(tmp1, tileDataNum * sizeof(DTYPE_X));
            pipe.InitBuffer(tmp2, tileDataNum * sizeof(DTYPE_X));
        } else if (TILING_KEY_IS(TILING_KEY_COMMON_WITH_CAST)) {
            pipe.InitBuffer(tmp1, tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp2, tileDataNum * sizeof(float));
            ones_float = tmp1.Get<float>();
            AscendC::Duplicate(ones_float, 1.0f, tileDataNum);
        } else if (TILING_KEY_IS(TILING_KEY_COMMON_NO_CAST)) {
            pipe.InitBuffer(tmp1, tileDataNum * sizeof(DTYPE_X));
            ones = tmp1.Get<DTYPE_X>();
            constexpr DTYPE_X one_val = 1.0;
            AscendC::Duplicate(ones, one_val, tileDataNum);
        } else if (TILING_KEY_IS(TILING_KEY_COMMON_WITH_CAST_CLIP)) {
            pipe.InitBuffer(tmp1, tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp2, tileDataNum * sizeof(float));
            ones_float = tmp1.Get<float>();
            AscendC::Duplicate(ones_float, 1.0f, tileDataNum);
        } else if (TILING_KEY_IS(TILING_KEY_COMMON_CLIP)) {
            pipe.InitBuffer(tmp1, tileDataNum * sizeof(DTYPE_X));
            ones = tmp1.Get<DTYPE_X>();
            constexpr DTYPE_X one_val = 1.0;
            AscendC::Duplicate(ones, one_val, tileDataNum);
        }
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < tileNum; ++i) {
            processDataNum = (i == tileNum - 1) ? tailDataNum : tileDataNum;
            CopyIn(i);
            if (TILING_KEY_IS(TILING_KEY_POLY_WITH_CAST)) {
                ComputeHighPerfWithCast();
            } else if (TILING_KEY_IS(TILING_KEY_POLY_NO_CAST)) {
                ComputeHighPerf();
            } else if (TILING_KEY_IS(TILING_KEY_COMMON_WITH_CAST)) {
                ComputeWithCast<false>();
            } else if (TILING_KEY_IS(TILING_KEY_COMMON_NO_CAST)) {
                Compute<false>();
            } else if (TILING_KEY_IS(TILING_KEY_COMMON_WITH_CAST_CLIP)) {
                ComputeWithCast<true>();
            } else if (TILING_KEY_IS(TILING_KEY_COMMON_CLIP)) {
                Compute<true>();
            }
            CopyOut(i);
        }
    }

private:

    
    __aicore__ inline void ComputeHighPerf()
    {
        // 从输入队列中取出Tensor
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        // 从输出队列中分配Tensor
        AscendC::LocalTensor<DTYPE_Y> yLocal = outQueueY.AllocTensor<DTYPE_Y>();

        // 多项式系数定义
        constexpr DTYPE_X POLY_A = DTYPE_X(0.229270815f);
        constexpr DTYPE_X POLY_B = DTYPE_X(-0.0102459298f);
        constexpr DTYPE_X POLY_C = DTYPE_X(0.000207697530f);
        constexpr DTYPE_X POLY_D = DTYPE_X(0.5f);
        constexpr DTYPE_X POLY_0 = DTYPE_X(0.0f);
        constexpr DTYPE_X POLY_1 = DTYPE_X(1.0f);

        AscendC::LocalTensor<DTYPE_X> tmpTensor1 = tmp1.Get<DTYPE_X>();
        AscendC::LocalTensor<DTYPE_X> tmpTensor2 = tmp2.Get<DTYPE_X>();

        if constexpr (!std::is_same_v<DTYPE_X, bfloat16_t>) {
            // x2 = x*x
            AscendC::Mul(tmpTensor1, xLocal, xLocal, processDataNum);
            // tmpTensor2 = tmpTensor1
            AscendC::Adds(tmpTensor2, tmpTensor1, POLY_0, processDataNum);
            // cx2 = c*x2
            AscendC::Muls(tmpTensor1, tmpTensor1, POLY_C, processDataNum);
            // b + cx2
            AscendC::Adds(tmpTensor1, tmpTensor1, POLY_B, processDataNum);
            // x2*(b+cx2)
            AscendC::Mul(tmpTensor2, tmpTensor1, tmpTensor2, processDataNum);
            // a + x2*(b+cx2)
            AscendC::Adds(tmpTensor2, tmpTensor2, POLY_A, processDataNum);
            // x*(a+...)
            AscendC::Mul(tmpTensor2, xLocal, tmpTensor2, processDataNum);
            // +d
            AscendC::Adds(tmpTensor2, tmpTensor2, POLY_D, processDataNum);
            // clamp [0,1]
            AscendC::Mins(tmpTensor2, tmpTensor2, POLY_1, processDataNum);
            AscendC::Maxs(yLocal, tmpTensor2, POLY_0, processDataNum);
        }
        // 将计算结果放入输出队列
        outQueueY.EnQue<DTYPE_Y>(yLocal);
        // 释放输入Tensor
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void ComputeHighPerfWithCast()
    {
        // 从输入队列中取出Tensor
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        // 从输出队列中分配Tensor
        AscendC::LocalTensor<DTYPE_Y> yLocal = outQueueY.AllocTensor<DTYPE_Y>();

        // 多项式系数定义
        constexpr float POLY_A = 0.229270815f;
        constexpr float POLY_B = -0.0102459298f;
        constexpr float POLY_C = 0.000207697530f;
        constexpr float POLY_D = 0.5f;
        constexpr float POLY_0 = 0.0f;
        constexpr float POLY_1 = 1.0f;

        AscendC::LocalTensor<float> tmpTensorX = tmp1.Get<float>();   // 转换为 float 后的输入
        AscendC::LocalTensor<float> tmpTensor1 = tmp2.Get<float>();  // 中间结果 1
        AscendC::LocalTensor<float> tmpTensor2 = tmp3.Get<float>();  // 中间结果 2

        // 将输入数据转换为 float 类型
        AscendC::Cast(tmpTensorX, xLocal, AscendC::RoundMode::CAST_NONE, processDataNum);

        // 多项式计算（全程 float）
        // x2 = x*x
        AscendC::Mul(tmpTensor1, tmpTensorX, tmpTensorX, processDataNum);
        // tmpTensor2 = tmpTensor1
        AscendC::Adds(tmpTensor2, tmpTensor1, POLY_0, processDataNum);
        // cx2 = c*x2
        AscendC::Muls(tmpTensor1, tmpTensor1, POLY_C, processDataNum);
        // b + cx2
        AscendC::Adds(tmpTensor1, tmpTensor1, POLY_B, processDataNum);
        // x2*(b+cx2)
        AscendC::Mul(tmpTensor2, tmpTensor1, tmpTensor2, processDataNum);
        // a + x2*(b+cx2)
        AscendC::Adds(tmpTensor2, tmpTensor2, POLY_A, processDataNum);
        // x*(a+...)
        AscendC::Mul(tmpTensor2, tmpTensorX, tmpTensor2, processDataNum);
        // +d
        AscendC::Adds(tmpTensor2, tmpTensor2, POLY_D, processDataNum);
        // clamp [0,1]
        AscendC::Mins(tmpTensor2, tmpTensor2, POLY_1, processDataNum);
        AscendC::Maxs(tmpTensor2, tmpTensor2, POLY_0, processDataNum);

        // 将 float 结果转换为目标类型
        AscendC::Cast(yLocal, tmpTensor2, AscendC::RoundMode::CAST_ROUND, processDataNum);

        // 将计算结果放入输出队列
        outQueueY.EnQue<DTYPE_Y>(yLocal);
        // 释放输入Tensor
        inQueueX.FreeTensor(xLocal);
    }

    template<bool Clamp>
    __aicore__ inline void Compute()
    {
        // 从输入队列中取出Tensor
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        // 从输出队列中分配Tensor
        AscendC::LocalTensor<DTYPE_Y> yLocal = outQueueY.AllocTensor<DTYPE_Y>();

        DTYPE_X n_one_val = -1.0;
        DTYPE_X one_val = 1.0;
        DTYPE_X ln_res_val = NEG_LN_FP16_MAX;
        if (std::is_same_v<DTYPE_X, float>) {
            ln_res_val = NEG_LN_FP32_MAX;
        }

        if constexpr (!std::is_same_v<DTYPE_X, bfloat16_t>) {
            if constexpr (Clamp) {
                AscendC::Maxs(xLocal, xLocal, ln_res_val, processDataNum);
            }
            AscendC::Muls(xLocal, xLocal, n_one_val, processDataNum);
            AscendC::Exp(xLocal, xLocal, processDataNum);
            AscendC::Adds(xLocal, xLocal, one_val, processDataNum);
            AscendC::Div(yLocal, ones, xLocal, processDataNum);
        }

        // 将计算结果放入输出队列
        outQueueY.EnQue<DTYPE_Y>(yLocal);
        // 释放输入Tensor
        inQueueX.FreeTensor(xLocal);
    }

    template<bool Clamp>
    __aicore__ inline void ComputeWithCast()
    {
        // 从输入队列中取出Tensor
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        // 从输出队列中分配Tensor
        AscendC::LocalTensor<DTYPE_Y> yLocal = outQueueY.AllocTensor<DTYPE_Y>();
        AscendC::LocalTensor<float> tmpTensor = tmp2.Get<float>();

        float n_one_val = -1.0;
        float one_val = 1.0;

        // 将输入数据转换为 float 类型
        AscendC::Cast(tmpTensor, xLocal, AscendC::RoundMode::CAST_NONE, processDataNum);
        if constexpr (Clamp) {
            float ln_res_val = NEG_LN_FP32_MAX;
            AscendC::Maxs(tmpTensor, tmpTensor, ln_res_val, processDataNum);
        }
        AscendC::Muls(tmpTensor, tmpTensor, n_one_val, processDataNum);
        AscendC::Exp(tmpTensor, tmpTensor, processDataNum);
        AscendC::Adds(tmpTensor, tmpTensor, one_val, processDataNum);
        AscendC::Div(tmpTensor, ones_float, tmpTensor, processDataNum);
        // 将 float 结果转换为目标类型
        AscendC::Cast(yLocal, tmpTensor, AscendC::RoundMode::CAST_ROUND, processDataNum);
        // 将计算结果放入输出队列
        outQueueY.EnQue<DTYPE_Y>(yLocal);
        // 释放输入Tensor
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        // 从输入队列分配Tensor
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        // 从全局内存拷贝数据到LocalTensor
        AscendC::DataCopy(xLocal, xGm[progress * tileDataNum], processDataNum);
        // 将LocalTensor放入输入队列
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        // 从输出队列取出Tensor
        AscendC::LocalTensor<DTYPE_Y> yLocal = outQueueY.DeQue<DTYPE_Y>();
        // 从LocalTensor拷贝数据到全局内存
        AscendC::DataCopy(yGm[progress * tileDataNum], yLocal, processDataNum);
        // 释放输出Tensor
        outQueueY.FreeTensor(yLocal);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp1;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp2;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp3;
    AscendC::LocalTensor<float> ones_float;
    AscendC::LocalTensor<DTYPE_X> ones;
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
};

#endif