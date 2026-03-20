#ifndef __CLONE_CUSTOM_H__
#define __CLONE_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clone_custom_tiling_data.h"
#include "clone_custom_tiling_key.h"

namespace NsCloneCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class CloneCustom {
public:
    __aicore__ inline CloneCustom(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, CloneCustomTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t loopIdx);
    __aicore__ inline void CopyOut(uint32_t loopIdx);
    __aicore__ inline void Compute(uint32_t loopIdx);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<float> inputGm;
    GlobalTensor<float> outputGm;
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t lastTileSize;
};

__aicore__ inline void CloneCustom::Init(GM_ADDR x, GM_ADDR y, CloneCustomTilingData* tilingData)
{
    this->elementsPerCore = tilingData->elementsPerCore;
    this->tileSize = tilingData->tileSize;
    this->innerLoops = tilingData->innerLoops;
    this->lastTileSize = tilingData->lastTileSize;

    uint32_t blockIdx = GetBlockIdx();
    uint32_t coreStart = blockIdx * elementsPerCore;

    inputGm.SetGlobalBuffer((__gm__ float*)x + coreStart, elementsPerCore);
    outputGm.SetGlobalBuffer((__gm__ float*)y + coreStart, elementsPerCore);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileSize * sizeof(float));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileSize * sizeof(float));
}

__aicore__ inline void CloneCustom::CopyIn(uint32_t loopIdx)
{
    LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
    
    // 计算当前tile的大小（最后一个tile可能较小）
    uint32_t currentTileSize = (loopIdx == this->innerLoops - 1) ? this->lastTileSize : this->tileSize;
    uint32_t dataSize = currentTileSize * sizeof(float);
    
    // 检查数据大小是否32字节对齐
    if (dataSize % 32 == 0) {
        DataCopy(xLocal, inputGm[loopIdx * this->tileSize], currentTileSize);
    } else {
        // 使用DataCopyPad处理非对齐数据
        DataCopyPad(xLocal, inputGm[loopIdx * this->tileSize], 
                    {1, static_cast<uint16_t>(dataSize), 0, 0, 0}, 
                    {false, 0, 0, 0});
    }
    inQueueX.EnQue(xLocal);
}

__aicore__ inline void CloneCustom::CopyOut(uint32_t loopIdx)
{
    LocalTensor<float> yLocal = outQueueY.DeQue<float>();
    
    // 计算当前tile的大小（最后一个tile可能较小）
    uint32_t currentTileSize = (loopIdx == this->innerLoops - 1) ? this->lastTileSize : this->tileSize;
    uint32_t dataSize = currentTileSize * sizeof(float);
    
    // 检查数据大小是否32字节对齐
    if (dataSize % 32 == 0) {
        DataCopy(outputGm[loopIdx * this->tileSize], yLocal, currentTileSize);
    } else {
        // 使用DataCopyPad处理非对齐数据
        DataCopyPad(outputGm[loopIdx * this->tileSize], yLocal, 
                    {1, static_cast<uint16_t>(dataSize), 0, 0, 0});
    }
    outQueueY.FreeTensor(yLocal);
}

__aicore__ inline void CloneCustom::Compute(uint32_t loopIdx)
{
    LocalTensor<float> xLocal = inQueueX.DeQue<float>();
    LocalTensor<float> yLocal = outQueueY.AllocTensor<float>();

    // 计算当前tile的大小（最后一个tile可能较小）
    uint32_t currentTileSize = (loopIdx == this->innerLoops - 1) ? this->lastTileSize : this->tileSize;
    
    // Clone操作: 将数据从输入UB复制到输出UB
    DataCopy(yLocal, xLocal, currentTileSize);
    
    outQueueY.EnQue<float>(yLocal);
    inQueueX.FreeTensor(xLocal);
}

__aicore__ inline void CloneCustom::Process()
{
    for (uint32_t i = 0; i < this->innerLoops; ++i) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsCloneCustom

#endif // __CLONE_CUSTOM_H__
