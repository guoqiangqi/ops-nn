#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2; // tensor num for each queue
constexpr int32_t OFFSET_LENGTH = 32; // offset length for DumpAccChkPoint
constexpr int32_t DUMP_LENGTH = 32; // dump length

class KernelMishGrad {
public:
    __aicore__ inline KernelMishGrad() {}
    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR x, GM_ADDR tanhx, GM_ADDR x_grad, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum, uint64_t tailBlockNum, uint64_t haveTanhx)
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        this->haveTanhx = haveTanhx;
        uint64_t coreId = AscendC::GetBlockIdx();
        uint64_t globalBufferIndex = bigCoreDataNum * coreId;
        this->tileDataNum = tileDataNum;
        if (coreId < tailBlockNum) {
            this->coreDataNum = bigCoreDataNum;
            this->tileNum = finalBigTileNum;
            this->tailDataNum = bigTailDataNum;
        } else {
            this->coreDataNum = smallCoreDataNum;
            this->tileNum = finalSmallTileNum;
            this->tailDataNum = smallTailDataNum;
            globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreId - tailBlockNum);
        }
        gradGm.SetGlobalBuffer((__gm__ DTYPE_X *)grad + globalBufferIndex, this->coreDataNum);
        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + globalBufferIndex, this->coreDataNum);
        outputGm.SetGlobalBuffer((__gm__ DTYPE_X *)x_grad + globalBufferIndex, this->coreDataNum);
        if (this->haveTanhx == 1) {
            tanhxGm.SetGlobalBuffer((__gm__ DTYPE_X *)tanhx + globalBufferIndex, this->coreDataNum);
            pipe.InitBuffer(inQueueTanhx, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
            if constexpr (!std::is_same_v<DTYPE_X, float32_t>) {
                pipe.InitBuffer(tmpQueue2, this->tileDataNum * sizeof(float));
                pipe.InitBuffer(tmpQueue3, this->tileDataNum * sizeof(float));
            }
        } else {
            pipe.InitBuffer(tmpQueue2, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(tmpQueue3, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(tmpQueueMask1, this->tileDataNum * sizeof(uint8_t));
            pipe.InitBuffer(tmpQueueMask2, this->tileDataNum * sizeof(uint8_t));
            pipe.InitBuffer(tmpQueueMask3, this->tileDataNum * sizeof(half));
            pipe.InitBuffer(tmpQueueMask4, this->tileDataNum * sizeof(half));
            if constexpr (!std::is_same_v<DTYPE_X, float32_t>) {
                pipe.InitBuffer(tmpQueue4, this->tileDataNum * sizeof(float));
                pipe.InitBuffer(tmpQueue5, this->tileDataNum * sizeof(float));
            }
        }
        pipe.InitBuffer(inQueueGrad, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
        pipe.InitBuffer(outQueueGrad, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
        pipe.InitBuffer(tmpQueue0, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpQueue1, this->tileDataNum * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum;
        this->processDataNum = this->tileDataNum;
        for (int32_t i = 0; i < loopCount - 1; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
        this->processDataNum = this->tailDataNum;
        CopyIn(loopCount - 1);
        Compute(loopCount - 1);
        CopyOut(loopCount - 1);
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<DTYPE_X> gradLocal = inQueueGrad.AllocTensor<DTYPE_X>();
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        if (this->haveTanhx == 1){
            AscendC::LocalTensor<DTYPE_X> tanhxLocal = inQueueTanhx.AllocTensor<DTYPE_X>();
            AscendC::DataCopy(tanhxLocal, tanhxGm[progress * this->tileDataNum], this->processDataNum);
            inQueueTanhx.EnQue(tanhxLocal);
        }
        AscendC::DataCopy(gradLocal, gradGm[progress * this->tileDataNum], this->processDataNum);
        AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
        inQueueGrad.EnQue(gradLocal);
        inQueueX.EnQue(xLocal);
    }
    __aicore__ inline void Compute(int32_t progress)
    {
        //AscendC::printf("!!!!!!!调测版本mishgrad!!!!!!!!\n");
        AscendC::LocalTensor<float> tmp0Local = tmpQueue0.AllocTensor<float>();
        AscendC::LocalTensor<float> tmp1Local = tmpQueue1.AllocTensor<float>();
        if (std::is_same_v<DTYPE_X, float16_t> || std::is_same_v<DTYPE_X, bfloat16_t>) {
            AscendC::LocalTensor<DTYPE_X> gradLocal = inQueueGrad.DeQue<DTYPE_X>();
            AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
            AscendC::LocalTensor<DTYPE_X> outLocal = outQueueGrad.AllocTensor<DTYPE_X>();
            AscendC::LocalTensor<float> tmp2Local = tmpQueue2.AllocTensor<float>();
            AscendC::LocalTensor<float> tmp3Local = tmpQueue3.AllocTensor<float>();
            if (this->haveTanhx == 0) {
                AscendC::LocalTensor<float> tmp4Local = tmpQueue4.AllocTensor<float>();
                AscendC::LocalTensor<float> tmp5Local = tmpQueue5.AllocTensor<float>();
                AscendC::LocalTensor<uint8_t> mask1Local = tmpQueueMask1.AllocTensor<uint8_t>();
                AscendC::LocalTensor<uint8_t> mask2Local = tmpQueueMask2.AllocTensor<uint8_t>();
                AscendC::LocalTensor<half> tmpMask1Local = tmpQueueMask3.AllocTensor<half>();
                AscendC::LocalTensor<half> tmpMask2Local = tmpQueueMask4.AllocTensor<half>();
                AscendC::Cast(tmp4Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                AscendC::CompareScalar(mask1Local, tmp4Local, static_cast<float>(0), AscendC::CMPMODE::GT, this->processDataNum);
                AscendC::Muls(tmp1Local, tmp4Local, static_cast<float>(-1.0), this->processDataNum);
                AscendC::Muls(tmp2Local, tmp4Local, static_cast<float>(-2.0), this->processDataNum);
                AscendC::Exp(tmp1Local, tmp1Local, this->processDataNum);
                AscendC::Exp(tmp2Local, tmp2Local, this->processDataNum);
                AscendC::Muls(tmp0Local, tmp1Local, static_cast<float>(2.0), this->processDataNum);
                AscendC::Muls(tmp2Local, tmp2Local, static_cast<float>(2.0), this->processDataNum);
                AscendC::Adds(tmp5Local, tmp0Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Add(tmp0Local, tmp0Local, tmp2Local, this->processDataNum);
                AscendC::Adds(tmp0Local, tmp0Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Div(tmp5Local, tmp5Local, tmp0Local, this->processDataNum);
                AscendC::Adds(tmp1Local, tmp1Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Div(tmp1Local, tmp4Local, tmp1Local, this->processDataNum);
                AscendC::Mul(tmp0Local, tmp5Local, tmp5Local, this->processDataNum);
                AscendC::Duplicate(tmp3Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Sub(tmp0Local, tmp3Local, tmp0Local, this->processDataNum);
                AscendC::Mul(tmp0Local, tmp1Local, tmp0Local, this->processDataNum);
                AscendC::Add(tmp0Local, tmp5Local, tmp0Local, this->processDataNum);
                AscendC::Select(tmp5Local, mask1Local, tmp0Local, static_cast<float>(0), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
                AscendC::CompareScalar(mask2Local, tmp4Local, static_cast<float>(0), AscendC::CMPMODE::LE, this->processDataNum);
                AscendC::Muls(tmp0Local, tmp4Local, static_cast<float>(2.0), this->processDataNum);
                AscendC::Exp(tmp1Local, tmp4Local, this->processDataNum);
                AscendC::Muls(tmp2Local, tmp1Local, static_cast<float>(2.0), this->processDataNum);
                AscendC::Exp(tmp0Local, tmp0Local, this->processDataNum);
                AscendC::Add(tmp0Local, tmp2Local, tmp0Local, this->processDataNum);
                AscendC::Adds(tmp2Local, tmp0Local, static_cast<float>(2.0), this->processDataNum);
                AscendC::Div(tmp2Local, tmp0Local, tmp2Local, this->processDataNum);
                AscendC::Mul(tmp0Local, tmp4Local, tmp1Local, this->processDataNum);
                AscendC::Adds(tmp1Local, tmp1Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Div(tmp0Local, tmp0Local, tmp1Local, this->processDataNum);
                AscendC::Mul(tmp1Local, tmp2Local, tmp2Local, this->processDataNum);
                AscendC::Sub(tmp1Local, tmp3Local, tmp1Local, this->processDataNum);
                AscendC::Mul(tmp1Local, tmp0Local, tmp1Local, this->processDataNum);
                AscendC::Add(tmp1Local, tmp2Local, tmp1Local, this->processDataNum);
                AscendC::Select(tmp1Local, mask2Local, tmp1Local, static_cast<float>(0), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
                AscendC::Add(tmp5Local, tmp5Local, tmp1Local, this->processDataNum);
                AscendC::Cast(tmpMask1Local, mask1Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                AscendC::Cast(tmpMask2Local, mask2Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                AscendC::Add(tmpMask2Local, tmpMask1Local, tmpMask2Local, this->processDataNum);
                AscendC::Cast(mask2Local, tmpMask2Local, AscendC::RoundMode::CAST_RINT, this->processDataNum);
                AscendC::Select(tmp5Local, mask2Local, tmp5Local, tmp4Local, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum);
                AscendC::Cast(tmp4Local, gradLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                AscendC::Mul(tmp5Local, tmp5Local, tmp4Local, this->processDataNum);
                //替换原有的bfloat16round分支
                AscendC::Cast(outLocal, tmp5Local, AscendC::RoundMode::CAST_RINT, this->processDataNum);
            } else {
                AscendC::LocalTensor<DTYPE_X> tanhxLocal = inQueueTanhx.DeQue<DTYPE_X>();
                AscendC::Cast(tmp0Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                AscendC::Exp(tmp1Local, tmp0Local, this->processDataNum);
                AscendC::Duplicate(tmp2Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Adds(tmp3Local, tmp1Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Div(tmp2Local, tmp2Local, tmp3Local, this->processDataNum);
                AscendC::Mul(tmp1Local, tmp0Local, tmp1Local, this->processDataNum);
                AscendC::Cast(tmp0Local, tanhxLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                AscendC::Mul(tmp3Local, tmp0Local, tmp0Local, this->processDataNum);
                AscendC::Adds(tmp3Local, tmp3Local, static_cast<float>(-1.0), this->processDataNum);
                AscendC::Mul(tmp1Local, tmp1Local, tmp3Local, this->processDataNum);
                AscendC::Mul(tmp1Local, tmp1Local, tmp2Local, this->processDataNum);
                AscendC::Sub(tmp1Local, tmp0Local, tmp1Local, this->processDataNum);
                AscendC::Cast(tmp0Local, gradLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                AscendC::Mul(tmp1Local, tmp1Local, tmp0Local, this->processDataNum);
                //替换原有的bfloat16round分支
                AscendC::Cast(outLocal, tmp1Local, AscendC::RoundMode::CAST_RINT, this->processDataNum);
                inQueueTanhx.FreeTensor(tanhxLocal);
            }
            outQueueGrad.EnQue<DTYPE_X>(outLocal);
            inQueueGrad.FreeTensor(gradLocal);
            inQueueX.FreeTensor(xLocal);
        } else {
            AscendC::LocalTensor<float> gradLocal = inQueueGrad.DeQue<float>();
            AscendC::LocalTensor<float> xLocal = inQueueX.DeQue<float>();
            AscendC::LocalTensor<float> outLocal = outQueueGrad.AllocTensor<float>();
            if (this->haveTanhx == 0) {
                AscendC::LocalTensor<float> tmp2Local = tmpQueue2.AllocTensor<float>();
                AscendC::LocalTensor<float> tmp3Local = tmpQueue3.AllocTensor<float>();
                AscendC::LocalTensor<uint8_t> mask1Local = tmpQueueMask1.AllocTensor<uint8_t>();
                AscendC::LocalTensor<uint8_t> mask2Local = tmpQueueMask2.AllocTensor<uint8_t>();
                AscendC::LocalTensor<half> tmpMask1Local = tmpQueueMask3.AllocTensor<half>();
                AscendC::LocalTensor<half> tmpMask2Local = tmpQueueMask4.AllocTensor<half>();
                AscendC::CompareScalar(mask1Local, xLocal, static_cast<float>(0), AscendC::CMPMODE::GT, this->processDataNum);
                AscendC::Muls(tmp1Local, xLocal, static_cast<float>(-1.0), this->processDataNum);
                AscendC::Muls(tmp2Local, xLocal, static_cast<float>(-2.0), this->processDataNum);
                AscendC::Exp(tmp1Local, tmp1Local, this->processDataNum);
                AscendC::Exp(tmp2Local, tmp2Local, this->processDataNum);
                AscendC::Muls(tmp0Local, tmp1Local, static_cast<float>(2.0), this->processDataNum);
                AscendC::Muls(tmp2Local, tmp2Local, static_cast<float>(2.0), this->processDataNum);
                AscendC::Adds(outLocal, tmp0Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Add(tmp0Local, tmp0Local, tmp2Local, this->processDataNum);
                AscendC::Adds(tmp0Local, tmp0Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Div(outLocal, outLocal, tmp0Local, this->processDataNum);
                AscendC::Adds(tmp1Local, tmp1Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Div(tmp1Local, xLocal, tmp1Local, this->processDataNum);
                AscendC::Mul(tmp0Local, outLocal, outLocal, this->processDataNum);
                AscendC::Duplicate(tmp3Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Sub(tmp0Local, tmp3Local, tmp0Local, this->processDataNum);
                AscendC::Mul(tmp0Local, tmp1Local, tmp0Local, this->processDataNum);
                AscendC::Add(tmp0Local, outLocal, tmp0Local, this->processDataNum);
                AscendC::Select(outLocal, mask1Local, tmp0Local, static_cast<float>(0), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
                AscendC::CompareScalar(mask2Local, xLocal, static_cast<float>(0), AscendC::CMPMODE::LE, this->processDataNum);
                AscendC::Muls(tmp0Local, xLocal, static_cast<float>(2.0), this->processDataNum);
                AscendC::Exp(tmp1Local, xLocal, this->processDataNum);
                AscendC::Muls(tmp2Local, tmp1Local, static_cast<float>(2.0), this->processDataNum);
                AscendC::Exp(tmp0Local, tmp0Local, this->processDataNum);
                AscendC::Add(tmp0Local, tmp2Local, tmp0Local, this->processDataNum);
                AscendC::Adds(tmp2Local, tmp0Local, static_cast<float>(2.0), this->processDataNum);
                AscendC::Div(tmp2Local, tmp0Local, tmp2Local, this->processDataNum);
                AscendC::Mul(tmp0Local, xLocal, tmp1Local, this->processDataNum);
                AscendC::Adds(tmp1Local, tmp1Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Div(tmp0Local, tmp0Local, tmp1Local, this->processDataNum);
                AscendC::Mul(tmp1Local, tmp2Local, tmp2Local, this->processDataNum);
                AscendC::Sub(tmp1Local, tmp3Local, tmp1Local, this->processDataNum);
                AscendC::Mul(tmp1Local, tmp0Local, tmp1Local, this->processDataNum);
                AscendC::Add(tmp1Local, tmp2Local, tmp1Local, this->processDataNum);
                AscendC::Select(tmp1Local, mask2Local, tmp1Local, static_cast<float>(0), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
                AscendC::Add(outLocal, outLocal, tmp1Local, this->processDataNum);
                AscendC::Cast(tmpMask1Local, mask1Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                AscendC::Cast(tmpMask2Local, mask2Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);
                AscendC::Add(tmpMask2Local, tmpMask1Local, tmpMask2Local, this->processDataNum);
                AscendC::Cast(mask2Local, tmpMask2Local, AscendC::RoundMode::CAST_RINT, this->processDataNum);
                AscendC::Select(outLocal, mask2Local, outLocal, xLocal, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum);
                AscendC::Mul(outLocal, outLocal, gradLocal, this->processDataNum);
            } else {
                AscendC::LocalTensor<float> tanhxLocal = inQueueTanhx.DeQue<float>();
                AscendC::Exp(tmp0Local, xLocal, this->processDataNum);
                AscendC::Duplicate(tmp1Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Adds(outLocal, tmp0Local, static_cast<float>(1.0), this->processDataNum);
                AscendC::Div(tmp1Local, tmp1Local, outLocal, this->processDataNum);
                AscendC::Mul(outLocal, tanhxLocal, tanhxLocal, this->processDataNum);
                AscendC::Adds(outLocal, outLocal, static_cast<float>(-1.0), this->processDataNum);
                AscendC::Mul(tmp0Local, xLocal, tmp0Local, this->processDataNum);
                AscendC::Mul(outLocal, tmp0Local, outLocal, this->processDataNum);
                AscendC::Mul(outLocal, outLocal, tmp1Local, this->processDataNum);
                AscendC::Sub(outLocal, tanhxLocal, outLocal, this->processDataNum);
                AscendC::Mul(outLocal, outLocal, gradLocal, this->processDataNum);
                inQueueTanhx.FreeTensor(tanhxLocal);
            }
            outQueueGrad.EnQue<float>(outLocal);
            inQueueGrad.FreeTensor(gradLocal);
            inQueueX.FreeTensor(xLocal);
        }
    }
    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<DTYPE_X> outLocal = outQueueGrad.DeQue<DTYPE_X>();
        AscendC::DataCopy(outputGm[progress * this->tileDataNum], outLocal, this->processDataNum);
        outQueueGrad.FreeTensor(outLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueGrad, inQueueX, inQueueTanhx;  // 输入数据Queue队列管理对象，TPosition为VECIN
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueGrad;  // 输出数据Queue队列管理对象，TPosition为VECOUT
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpQueue0, tmpQueue1, tmpQueue2, tmpQueue3, tmpQueue4, tmpQueue5, tmpQueueMask1, tmpQueueMask2, tmpQueueMask3, tmpQueueMask4;

    AscendC::GlobalTensor<DTYPE_X> gradGm, xGm, tanhxGm, outputGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
    uint64_t haveTanhx;
};



extern "C" __global__ __aicore__ void mish_grad(GM_ADDR grad, GM_ADDR x, GM_ADDR tanhx, GM_ADDR x_grad, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    KernelMishGrad op;
    op.Init(grad, x, tanhx, x_grad, tiling_data.smallCoreDataNum, tiling_data.bigCoreDataNum, tiling_data.finalBigTileNum, tiling_data.finalSmallTileNum, tiling_data.tileDataNum,
        tiling_data.smallTailDataNum, tiling_data.bigTailDataNum, tiling_data.tailBlockNum, tiling_data.haveTanhx);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
// call of kernel function
void mish_grad_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *grad, uint8_t *x, uint8_t *tanhx, uint8_t *x_grad,
                   uint8_t *workspace, uint8_t *tiling)
{
    mish_grad<<<blockDim, l2ctrl, stream>>>(grad, x, tanhx, x_grad, workspace, tiling);
}
#endif