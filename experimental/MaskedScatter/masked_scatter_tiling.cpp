/**
 * MaskedScatter Tiling 实现
 * 
 * 动态算子切分策略，支持不同规模的数据
 */

#include "register/tiling_platform.h"
#include "tiling_util.h"

using namespace optiling;

namespace {
    
// Tiling 参数结构
struct MaskedScatterTilingData {
    uint64_t totalLength;    // mask 总长度
    uint64_t inputLength;    // input 长度
    uint64_t validCount;     // mask 中 True 的数量
    uint64_t blockSize;      // 核函数块大小
    uint64_t tileSize;       // tile 大小
    uint64_t numBlocks;      // 使用的 block 数量
};

// 获取基础 Tiling 参数
static MaskedScatterTilingData GetBaseTiling(uint64_t maskLen, uint64_t inputLen) {
    MaskedScatterTilingData tiling;
    tiling.totalLength = maskLen;
    tiling.inputLength = inputLen;
    tiling.validCount = 0;  // 运行时计算
    
    // 根据数据量选择最佳配置
    if (maskLen <= 512) {
        tiling.blockSize = 32;
        tiling.tileSize = 64;
        tiling.numBlocks = (maskLen + tiling.tileSize - 1) / tiling.tileSize;
    } else if (maskLen <= 4096) {
        tiling.blockSize = 64;
        tiling.tileSize = 128;
        tiling.numBlocks = (maskLen + tiling.tileSize - 1) / tiling.tileSize;
    } else if (maskLen <= 32768) {
        tiling.blockSize = 128;
        tiling.tileSize = 256;
        tiling.numBlocks = (maskLen + tiling.tileSize - 1) / tiling.tileSize;
    } else if (maskLen <= 262144) {
        tiling.blockSize = 256;
        tiling.tileSize = 512;
        tiling.numBlocks = (maskLen + tiling.tileSize - 1) / tiling.tileSize;
    } else {
        tiling.blockSize = 512;
        tiling.tileSize = 1024;
        tiling.numBlocks = (maskLen + tiling.tileSize - 1) / tiling.tileSize;
    }
    
    return tiling;
}

// 计算 mask 中 True 的数量
static uint64_t CountTrueElements(const bool* mask, uint64_t length) {
    uint64_t count = 0;
    for (uint64_t i = 0; i < length; ++i) {
        if (mask[i]) {
            count++;
        }
    }
    return count;
}

// Tiling 主函数
uint32_t MaskedScatterTilingFunc(void* tilingData, 
                                   const ge::Operator& op, 
                                   const std::vector<ge::Tensor>& inputs,
                                   const std::vector<ge::Tensor>& outputs) {
    // 获取输入 shape
    auto inputTensor = inputs[0];
    auto maskTensor = inputs[1];
    
    auto inputShape = inputTensor.GetTensorDesc().GetShape().GetDims();
    auto maskShape = maskTensor.GetTensorDesc().GetShape().GetDims();
    
    uint64_t inputLen = inputShape[0];
    uint64_t maskLen = maskShape[0];
    
    // 获取基础 tiling 参数
    auto tiling = GetBaseTiling(maskLen, inputLen);
    
    // 如果 mask 数据可用，计算实际 validCount
    // 注意：实际运行时可能需要从输入 tensor 中获取 mask 数据
    // 这里简化处理，假设最坏情况（所有 mask 都为 True）
    tiling.validCount = maskLen;  // 保守估计
    
    // 填充 tiling 数据
    auto* tilingPtr = static_cast<MaskedScatterTilingData*>(tilingData);
    tilingPtr->totalLength = tiling.totalLength;
    tilingPtr->inputLength = tiling.inputLength;
    tilingPtr->validCount = tiling.validCount;
    tilingPtr->blockSize = tiling.blockSize;
    tilingPtr->tileSize = tiling.tileSize;
    tilingPtr->numBlocks = tiling.numBlocks;
    
    return 0;
}

// 注册 Tiling 函数
static auto gMaskedScatterTiling = 
    optiling::OpTilingRegister("MaskedScatter", MaskedScatterTilingFunc);

}  // namespace
