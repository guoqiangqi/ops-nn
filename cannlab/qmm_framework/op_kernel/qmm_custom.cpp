
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "qmm_custom_tiling.h"

using namespace AscendC;
using namespace matmul;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t M_N_TWO_DIMS = 2;
constexpr uint32_t BMM_BLOCK_NUM = 16;
constexpr uint32_t K0_INT8 = 32;

__aicore__ inline uint32_t Ceiling(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

__aicore__ inline uint64_t CeilAlign(uint64_t a, uint64_t b)
{
    return (a + b - 1) / b * b;
}

__aicore__ inline uint32_t MinUint32(uint32_t a, uint32_t b)
{
    return a > b ? b : a;
}
constexpr MatmulConfig MM_CFG_NO_PRELOAD =
    GetMDLConfig(false, false, 0, false, false, false, true, true, true, false, false, true);
constexpr MatmulConfig MM_PERTOKEN_MDL_CFG =
    GetMDLConfig(true, false, 0, false, false, false, false, true, true, false, false, true);

class QmmCubeBasicKernel {
public:
    __aicore__ inline QmmCubeBasicKernel() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR y,
                                GM_ADDR workSpace, const QmmCustomTilingData *__restrict tilingData, TPipe *tPipe);

    __aicore__ inline void Process();
    __aicore__ inline void MMCompute(uint32_t curM, uint32_t curN,
                                     uint64_t curOffsetA, uint64_t curOffsetB, uint64_t curOffsetC);

    using A_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
    using B_TYPE = MatmulType<TPosition::GM, CubeFormat::NZ, int8_t, false>;
    using BIAS_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    using C_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    MatmulImpl<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, MM_CFG_NO_PRELOAD> mm_;

    GlobalTensor<int8_t> x1Global_;
    GlobalTensor<int8_t> x2Global_;
    GlobalTensor<int32_t> yGlobal_;

    uint32_t M_, N_, K_;
    uint32_t singleCoreM_, singleCoreN_, singleCoreK_;
    uint32_t baseM_, baseN_;
    uint32_t usedCoreNum_;
    bool isPerTensor_;

    TPipe *pipe_;
};

__aicore__ inline void QmmCubeBasicKernel::Init(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR y,
    GM_ADDR workSpace, const QmmCustomTilingData *__restrict tilingData, TPipe *tPipe)
{
    pipe_ = tPipe;

    M_ = tilingData->M;
    N_ = tilingData->N;
    K_ = tilingData->K;
    isPerTensor_ = tilingData->isPerTensor;
    singleCoreM_ = tilingData->cubeTilingData.singleCoreM;
    singleCoreN_ = tilingData->cubeTilingData.singleCoreN;
    singleCoreK_ = tilingData->cubeTilingData.singleCoreK;
    baseM_ = tilingData->cubeTilingData.baseM;
    baseN_ = tilingData->cubeTilingData.baseN;
    usedCoreNum_ = tilingData->cubeTilingData.usedCoreNum;

    if (GetBlockIdx() >= usedCoreNum_) {
        return;
    }

    x1Global_.SetGlobalBuffer((__gm__ int8_t *)x1);
    x2Global_.SetGlobalBuffer((__gm__ int8_t *)x2);
    yGlobal_.SetGlobalBuffer((__gm__ int32_t *)y);

    mm_.SetSubBlockIdx(0);
    mm_.Init(&(tilingData->cubeTilingData), pipe_);
}

__aicore__ inline void QmmCubeBasicKernel::MMCompute(uint32_t curM, uint32_t curN,
                                                     uint64_t curOffsetA, uint64_t curOffsetB, uint64_t curOffsetC)
{
    mm_.SetSingleShape(curM, curN, singleCoreK_);
    mm_.SetTensorA(x1Global_[curOffsetA], false);
    mm_.SetTensorB(x2Global_[curOffsetB], false);
    mm_.Iterate();
    mm_.GetTensorC(yGlobal_[curOffsetC]);
}

__aicore__ inline void QmmCubeBasicKernel::Process()
{
    if ASCEND_IS_AIV {
        return;
    }

    if (GetBlockIdx() >= usedCoreNum_) {
        return;
    }

    uint32_t mDim = Ceiling(M_, singleCoreM_);
    uint32_t nDim = Ceiling(N_, singleCoreN_);
    uint32_t mCoreIndx = GetBlockIdx() % mDim;
    uint32_t nCoreIndx = GetBlockIdx() / mDim;

    uint32_t gmUseM = M_ - mCoreIndx * singleCoreM_;
    uint32_t singleCoreMUpdate = gmUseM < singleCoreM_ ? gmUseM : singleCoreM_;
    uint32_t gmUseN = N_ - nCoreIndx * singleCoreN_;
    uint32_t singleCoreNUpdate = gmUseN < singleCoreN_ ? gmUseN : singleCoreN_;

    uint32_t mLoops = Ceiling(singleCoreMUpdate, baseM_);
    uint32_t nLoops = Ceiling(singleCoreNUpdate, baseN_);

    uint64_t alignedK = CeilAlign(K_, BMM_BLOCK_NUM);

    // zigzag遍历：L2 cache优化，首块直接计算
    bool reverse = true;
    for (uint32_t mLoop = 0; mLoop < mLoops; mLoop++) {
        reverse = !reverse;
        uint32_t curM = (mLoop == mLoops - 1) ? (singleCoreMUpdate - (mLoops - 1) * baseM_) : baseM_;

        for (uint32_t nLoopIdx = 0; nLoopIdx < nLoops; nLoopIdx++) {
            uint32_t nLoop = reverse ? (nLoops - nLoopIdx - 1) : nLoopIdx;
            uint32_t curN = (nLoop == nLoops - 1) ? (singleCoreNUpdate - (nLoops - 1) * baseN_) : baseN_;

            // 绝对偏移计算
            uint64_t mAbsOffset = static_cast<uint64_t>(mCoreIndx) * singleCoreM_ + mLoop * baseM_;
            uint64_t nAbsOffset = static_cast<uint64_t>(nCoreIndx) * singleCoreN_ + nLoop * baseN_;

            // A: ND, aTrans=false, shape [M, K]
            uint64_t curOffsetA = mAbsOffset * K_;
            // B: NZ, bTrans=false, layout (n1, k1, k0, n0)
            uint64_t curOffsetB = CeilAlign(nAbsOffset, K0_INT8) * alignedK;
            // C: ND, shape [M, N]
            uint64_t curOffsetC = mAbsOffset * N_ + nAbsOffset;

            MMCompute(curM, curN, curOffsetA, curOffsetB, curOffsetC);
        }
    }

    mm_.End();
}
extern "C" __global__ __aicore__ void qmm_custom(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertoken_scale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    if (workspace == nullptr) {
        return;
    }
    TPipe pipe;

    REGISTER_TILING_DEFAULT(QmmCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    if (tilingData.isPertoken == 0) {
        QmmCubeBasicKernel kernel;
        kernel.Init(x1, x2, scale, y, workspace, &tilingData, &pipe);
        kernel.Process();
        pipe.Destroy();
    } 
}
