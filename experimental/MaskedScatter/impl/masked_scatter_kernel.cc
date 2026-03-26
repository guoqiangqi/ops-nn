/**
 * MaskedScatter 算子 - Ascend C 实现
 * 
 * 功能：根据 mask 将 input 中满足条件的元素散布到 output 的对应位置
 * 算法：对于 mask 为 True 的位置，将 input 的元素按顺序填入 output
 * 
 * 输入：
 *   - input: 待散布的数据，形状为 (N,)
 *   - mask: 布尔掩码，形状为 (M,)
 *   - output: 输出，形状与 mask 相同 (M,) 或与 input 相同
 * 
 * 示例：
 *   input = [1, 2, 3, 4, 5]
 *   mask  = [True, False, True, False, True]
 *   output = [1, 0, 2, 0, 3]  (只保留有效散布位置)
 */

#include <bits/stdc++.h>
#include "acl/acl.h"
#include "framework/operator.h"
#include "framework/op_kernel.h"
#include "kernel_description.h"

using namespace std;
using namespace optiling;

const uint32_t kInputNum = 2;       // input, mask
const uint32_t kOutputNum = 1;      // output
const uint32_t kInputNum3 = 3;      // input, mask, output (in-place variant)

// Tiling 参数
struct MaskedScatterTiling {
    uint32_t totalLength;     // mask 长度
    uint32_t inputLength;     // input 长度
    uint32_t validCount;      // mask 中 True 的数量
    uint32_t blockSize;       // 核函数块大小
    uint32_t tileSize;        // 流水线 tile 大小
};

// 获取 Tiling 参数
static MaskedScatterTiling GetTiling(uint32_t maskLen, uint32_t inputLen) {
    MaskedScatterTiling tiling;
    tiling.totalLength = maskLen;
    tiling.inputLength = inputLen;
    
    // 计算有效元素数量 (假设 mask 中约 50% 为 True，实际运行时动态计算)
    tiling.validCount = (maskLen + 1) / 2;
    
    // 根据数据量选择合适的 block 和 tile 大小
    if (maskLen <= 512) {
        tiling.blockSize = 32;
        tiling.tileSize = 64;
    } else if (maskLen <= 4096) {
        tiling.blockSize = 64;
        tiling.tileSize = 128;
    } else if (maskLen <= 32768) {
        tiling.blockSize = 128;
        tiling.tileSize = 256;
    } else {
        tiling.blockSize = 256;
        tiling.tileSize = 512;
    }
    
    return tiling;
}

// Ascend C 核函数 - 基础版本
extern "C" __global__ __aicore__ void MaskedScatterKernel(
    gmTensor_t input,    // 待散布的数据
    gmTensor_t mask,     // 布尔掩码
    gmTensor_t output    // 输出
) {
    // 获取数据指针
    auto inputPtr = input.Get();
    auto maskPtr = mask.Get();
    auto outputPtr = output.Get();
    
    // 获取数据长度
    uint32_t inputLen = input.GetShape()[0];
    uint32_t maskLen = mask.GetShape()[0];
    
    // 计算有效散布数量
    uint32_t validIdx = 0;
    
    // 主循环：遍历 mask
    for (uint32_t i = 0; i < maskLen; ++i) {
        if (maskPtr[i]) {
            // mask 为 True，使用 input 中对应位置的值
            if (validIdx < inputLen) {
                outputPtr[i] = inputPtr[validIdx];
                validIdx++;
            } else {
                // input 已耗尽，使用零值或保持不变
                outputPtr[i] = static_cast<decltype(inputPtr[0])>(0);
            }
        } else {
            // mask 为 False，保持输出不变（假设已初始化为零）
            outputPtr[i] = static_cast<decltype(inputPtr[0])>(0);
        }
    }
}

// Ascend C 核函数 - 优化版本（向量化）
extern "C" __global__ __aicore__ void MaskedScatterKernelOptimized(
    gmTensor_t input,
    gmTensor_t mask,
    gmTensor_t output
) {
    auto inputPtr = input.Get();
    auto maskPtr = mask.Get();
    auto outputPtr = output.Get();
    
    uint32_t inputLen = input.GetShape()[0];
    uint32_t maskLen = mask.GetShape()[0];
    
    // 向量化加载宽度 (假设使用 uint32_t)
    constexpr uint32_t VEC_WIDTH = 8;
    uint32_t vecCount = maskLen / VEC_WIDTH;
    uint32_t remainder = maskLen % VEC_WIDTH;
    
    uint32_t validIdx = 0;
    
    // 向量化处理主循环
    for (uint32_t vecIdx = 0; vecIdx < vecCount; ++vecIdx) {
        // 批量加载 mask
        uint32_t maskOffset = vecIdx * VEC_WIDTH;
        
        // 使用向量化加载
        auto maskVec = vload<uint32_t, VEC_WIDTH>(maskPtr + maskOffset);
        
        // 创建输出向量
        uint32_t outputVec[VEC_WIDTH];
        uint32_t inputVec[VEC_WIDTH];
        
        for (uint32_t j = 0; j < VEC_WIDTH; ++j) {
            if (maskVec[j]) {
                if (validIdx < inputLen) {
                    inputVec[j] = inputPtr[validIdx];
                    validIdx++;
                } else {
                    inputVec[j] = 0;
                }
                outputVec[j] = inputVec[j];
            } else {
                outputVec[j] = 0;
            }
        }
        
        // 批量存储输出
        vstore<uint32_t, VEC_WIDTH>(outputPtr + maskOffset, outputVec);
    }
    
    // 处理剩余元素
    for (uint32_t i = vecCount * VEC_WIDTH; i < maskLen; ++i) {
        if (maskPtr[i]) {
            if (validIdx < inputLen) {
                outputPtr[i] = inputPtr[validIdx];
                validIdx++;
            } else {
                outputPtr[i] = 0;
            }
        } else {
            outputPtr[i] = 0;
        }
    }
}

// Ascend C 核函数 - 多核并行版本
extern "C" __global__ __aicore__ void MaskedScatterKernelParallel(
    gmTensor_t input,
    gmTensor_t mask,
    gmTensor_t output,
    int64_t inputLen,
    int64_t maskLen
) {
    // 获取当前核的索引和数据范围
    uint32_t blockIdx = GetBlockIdx();
    uint32_t blockDim = GetBlockDim();
    
    // 计算当前核负责的数据范围
    uint32_t elementsPerBlock = (maskLen + blockDim - 1) / blockDim;
    uint32_t startIdx = blockIdx * elementsPerBlock;
    uint32_t endIdx = min(startIdx + elementsPerBlock, maskLen);
    
    if (startIdx >= maskLen) {
        return;
    }
    
    // 注意：多核版本需要特殊处理 validIdx 的全局计数
    // 这里简化处理，每个核独立计算
    auto inputPtr = input.Get();
    auto maskPtr = mask.Get();
    auto outputPtr = output.Get();
    
    uint32_t validIdx = 0;
    
    // 统计当前核之前有多少个 True
    for (uint32_t i = 0; i < startIdx; ++i) {
        if (maskPtr[i]) {
            validIdx++;
        }
    }
    
    // 处理分配给当前核的数据
    for (uint32_t i = startIdx; i < endIdx; ++i) {
        if (maskPtr[i]) {
            if (validIdx < inputLen) {
                outputPtr[i] = inputPtr[validIdx];
                validIdx++;
            } else {
                outputPtr[i] = 0;
            }
        } else {
            outputPtr[i] = 0;
        }
    }
}

// Ascend C 算子注册
namespace optiling {
    
// 注册算子信息
static OpKernelDefinition MaskedScatterKernelDef(kCoreType_Ascend910, "MaskedScatter", 
    __aicore__ MaskedScatterKernel,
    {
        // 输入 tensor 描述
        {"input", {Format::ND, Type::DT_INT64}},
        {"mask", {Format::ND, Type::DT_BOOL}},
        // 输出 tensor 描述  
        {"output", {Format::ND, Type::DT_INT64}}
    }
);

// 注册 Tiling 策略
static AlgoAttribute MaskedScatterAlgoAttribute = {
    .algoType = AlgoType::TilingBased,
    .tilingMode = TileMode::Padding,
    .getTilingFunc = [](const OpKernelContext &ctx) -> TilingFuncPtr {
        // 获取输入 shape
        auto inputDesc = ctx.GetInputDesc(0);
        auto maskDesc = ctx.GetInputDesc(1);
        
        auto inputShape = inputDesc.GetShape();
        auto maskShape = maskDesc.GetShape();
        
        uint32_t inputLen = inputShape[0];
        uint32_t maskLen = maskShape[0];
        
        auto tiling = GetTiling(maskLen, inputLen);
        
        // 构建 Tiling 数据
        TilingData tilingData;
        tilingData.SetValue("totalLength", tiling.totalLength);
        tilingData.SetValue("inputLength", tiling.inputLength);
        tilingData.SetValue("validCount", tiling.validCount);
        tilingData.SetValue("blockSize", tiling.blockSize);
        tilingData.SetValue("tileSize", tiling.tileSize);
        
        return tilingData;
    }
};

} // namespace optiling
