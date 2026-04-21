/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_adam_w_tiling.cpp
 * \brief
 */
#include <cstdint>
#include <cstring>
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/apply_adam_w_tiling_data.h"
#include "../op_kernel/apply_adam_w_tiling_key.h"

namespace {
namespace castutil {

// ==========================================
// BFloat16 转换为 Float32
// ==========================================
float bfloat16_to_float(int16_t bf) {
    // 1. 将 int16 强转为无符号，防止符号扩展
    uint16_t u_bf = static_cast<uint16_t>(bf);
    
    // 2. 直接左移 16 位，低 16 位自动补 0
    uint32_t x = static_cast<uint32_t>(u_bf) << 16;
    
    // 3. 重新解释为 float 返回
    float f;
    std::memcpy(&f, &x, sizeof(float)); 
    // 或者 return *reinterpret_cast<float*>(&x);
    return f;
}
// ==========================================
// Half (FP16) 转换为 Float32
// ==========================================
float half_to_float(int16_t h) {
    uint16_t uh = static_cast<uint16_t>(h);
    
    // 1. 拆解 Half 的各个部分
    uint32_t sign = (uh & 0x8000) << 16;       // 符号位：左移16位，对齐到第31位
    uint32_t exp = (uh & 0x7C00) >> 10;        // 指数位：右移10位提取
    uint32_t mantissa = uh & 0x03FF;           // 尾数位：提取低10位

    uint32_t result_u32;

    if (exp == 0) {
        if (mantissa == 0) {
            // 情况 A：绝对的 0 (正负0)
            result_u32 = sign;
        } else {
            // 情况 B：Half 的非规格化数 (Subnormal)
            // 在 Float 中，它将变成规格化数。我们需要找到尾数中第一个 '1' 的位置。
            // Half Subnormal 隐式指数为 2^-14，对应 Float 的 exp=113 (127 - 14)
            uint32_t new_exp = 113;
            
            // 将尾数左移，直到最高位突破第 10 位（即找到隐式的 1）
            while ((mantissa & 0x0400) == 0) {
                mantissa <<= 1;
                new_exp--; // 每左移一次，真实指数减 1
            }
            
            // 清除隐式的 1
            mantissa &= 0x03FF; 
            
            // 组装成 Float，尾数需要再左移 13 位对齐到 23 位
            result_u32 = sign | (new_exp << 23) | (mantissa << 13);
        }
    } else if (exp == 0x1F) {
        // 情况 C：Inf 或 NaN
        // Float 的全 1 指数是 0xFF
        result_u32 = sign | 0x7F800000 | (mantissa << 13);
    } else {
        // 情况 D：正常数值 (Normal)
        // 重新计算偏移：旧值 - 15 + 127 = 旧值 + 112
        uint32_t new_exp = exp + 112;
        // 尾数直接左移 13 位填补空白 (23 - 10 = 13)
        result_u32 = sign | (new_exp << 23) | (mantissa << 13);
    }

    // 重新解释为 float 返回
    float f;
    std::memcpy(&f, &result_u32, sizeof(float));
    return f;
}
} // namespace castutil
}

namespace optiling {

    using namespace Ops::NN::OpTiling;

    uint32_t BLOCK_SIZE = 32;
    const uint32_t WS_SYS_SIZE = 0;
    const uint32_t DATA_NUM_FP32 = 6;
    const uint32_t DATA_NUM_FP16 = 6;
    const uint32_t DATA_NUM_BF16 = 11;
    const uint32_t BETA1_POWER_INDEX = 3;
    const uint32_t BETA2_POWER_INDEX = 4;
    const uint32_t LR_INDEX = 5;
    const uint32_t WD_INDEX = 6;
    const uint32_t BETA1_INDEX = 7;
    const uint32_t BETA2_INDEX = 8;
    const uint32_t ESPILON_INDEX = 9;
    const uint32_t TILE_SPLIT_NUM = 1024;
    const uint32_t SINGLE_BUFFER_NUM = 1;
    const uint32_t DOUBLE_BUFFER_NUM = 2;
    struct ApplyAdamWCompileInfo {};

    static ge::graphStatus TilingParseForApplyAdamW([[maybe_unused]] gert::TilingParseContext* context)
    {
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
    {
        auto platformInfo = context->GetPlatformInfo();
        OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context, "platformInfo is nullptr"), return ge::GRAPH_FAILED);
        // 获取ubsize coreNum
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        coreNum = ascendcPlatform.GetCoreNumAiv();
        OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
    {
        OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
        size_t usrSize = 0;
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        size_t* currentWorkspace = context->GetWorkspaceSizes(
            1); // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
        currentWorkspace[0] = usrSize + sysWorkspaceSize;
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, uint64_t ubSize, uint64_t coreNum,
                                     uint64_t& inputNum, uint64_t& inputBytes,
                                     uint64_t& tileBlockNum, uint64_t& tileDataNum,
                                     uint64_t& inputLengthAlgin, uint32_t& bufferNum)
    {
        inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
        uint32_t typeLength = 0;
        ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
        uint64_t inputLength = inputNum * typeLength;
        if (inputNum == 0) {
            return ge::GRAPH_FAILED;
        }
        inputBytes = inputLength / inputNum;
        auto dataType = context->GetInputDesc(0)->GetDataType();
        
        // 根据数据类型确定每个元素需要的UB数据量倍数
        uint64_t ubDataNumber = DATA_NUM_FP32;
        switch (dataType)
        {
            case ge::DT_FLOAT:
                ubDataNumber = DATA_NUM_FP32;  // 输入1 + 输入2 + 输出
                break;
            case ge::DT_BF16:
                ubDataNumber = DATA_NUM_FP16;  // 可能需要更多中间缓冲区
            case ge::DT_FLOAT16:
                ubDataNumber = DATA_NUM_BF16;  // 可能需要更多中间缓冲区
                break;
            default:
                break;
        }

        inputLengthAlgin = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
        // 计算单流水所需的总UB空间
        uint64_t singleBufferNeedSize = inputLengthAlgin * ubDataNumber;
        
        // 动态决定buffer数量：如果UB空间足够，使用单流水；否则使用双流水
        if (singleBufferNeedSize <= coreNum * ubSize) {
            // UB空间足够，使用单流水以获得更好性能
            bufferNum = SINGLE_BUFFER_NUM;
        } else {
            // UB空间不足，使用双流水
            bufferNum = DOUBLE_BUFFER_NUM;
        }
        bufferNum = SINGLE_BUFFER_NUM;

        if (ubDataNumber == 0 || bufferNum == 0) {
            return ge::GRAPH_FAILED;
        }

        // 根据选择的buffer数量计算tile参数
        tileBlockNum = (ubSize / bufferNum / BLOCK_SIZE) / ubDataNumber;
        if (inputBytes == 0) {
            return ge::GRAPH_FAILED;
        }
        tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;

        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus CalculateCoreBlockNums(
        uint64_t inputLengthAlgin,
        int64_t coreNum,
        uint64_t tileBlockNum,
        uint64_t inputBytes,
        uint64_t tileDataNum,
        uint64_t& smallCoreDataNum,
        uint64_t& bigCoreDataNum,
        uint64_t& smallTailDataNum,
        uint64_t& bigTailDataNum,
        uint64_t& finalSmallTileNum,
        uint64_t& finalBigTileNum,
        uint64_t& tailBlockNum)
    {
        if(0 == BLOCK_SIZE || 0 == coreNum || 0 == tileBlockNum || 0 == inputBytes) {
            return ge::GRAPH_FAILED;
        }
        
        uint64_t everyCoreInputBlockNum = inputLengthAlgin / BLOCK_SIZE / coreNum;
        tailBlockNum = (inputLengthAlgin / BLOCK_SIZE) % coreNum;
        
        smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
        uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
        finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
        smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
        smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;

        everyCoreInputBlockNum += 1;
        bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
        uint64_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
        finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
        bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
        bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;
        
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus GetFp32Value(
        gert::TilingContext* context, 
        float& beta1PowValue,
        float& beta2PowValue,
        float& lrValue,
        float& wdValue,
        float& beta1Value,
        float& beta2Value,
        float& epsilonValue)
    {
        auto dataType = context->GetInputDesc(0)->GetDataType();
        if (dataType == ge::DT_FLOAT)
        {
            beta1PowValue = context->GetInputTensor(BETA1_POW_INDEX)->GetData<float>()[0];
            beta2PowValue = context->GetInputTensor(BETA2_POW_INDEX)->GetData<float>()[0];
            lrValue = context->GetInputTensor(LR_INDEX)->GetData<float>()[0];
            wdValue = context->GetInputTensor(WD_INDEX)->GetData<float>()[0];
            beta1Value = context->GetInputTensor(BETA1_INDEX)->GetData<float>()[0];
            beta2Value = context->GetInputTensor(BETA2_INDEX)->GetData<float>()[0];
            epsilonValue = context->GetInputTensor(EPSILON_INDEX)->GetData<float>()[0];
        }
        if (dataType == ge::DT_FLOAT16)
        {
            beta1PowValue = castutil::half_to_float(context->GetInputTensor(BETA1_POW_INDEX)->GetData<int16_t>()[0]);
            beta2PowValue = castutil::half_to_float(context->GetInputTensor(BETA2_POW_INDEX)->GetData<int16_t>()[0]);
            lrValue = castutil::half_to_float(context->GetInputTensor(LR_INDEX)->GetData<int16_t>()[0]);
            wdValue = castutil::half_to_float(context->GetInputTensor(WD_INDEX)->GetData<int16_t>()[0]);
            beta1Value = castutil::half_to_float(context->GetInputTensor(BETA1_INDEX)->GetData<int16_t>()[0]);
            beta2Value = castutil::half_to_float(context->GetInputTensor(BETA2_INDEX)->GetData<int16_t>()[0]);
            epsilonValue = castutil::half_to_float(context->GetInputTensor(EPSILON_INDEX)->GetData<int16_t>()[0]);
        }
        if (dataType == ge::DT_BF16)
        {
            beta1PowValue = castutil::bfloat16_to_float(context->GetInputTensor(BETA1_POW_INDEX)->GetData<int16_t>()[0]);
            beta2PowValue = castutil::bfloat16_to_float(context->GetInputTensor(BETA2_POW_INDEX)->GetData<int16_t>()[0]);
            lrValue = castutil::bfloat16_to_float(context->GetInputTensor(LR_INDEX)->GetData<int16_t>()[0]);
            wdValue = castutil::bfloat16_to_float(context->GetInputTensor(WD_INDEX)->GetData<int16_t>()[0]);
            beta1Value = castutil::bfloat16_to_float(context->GetInputTensor(BETA1_INDEX)->GetData<int16_t>()[0]);
            beta2Value = castutil::bfloat16_to_float(context->GetInputTensor(BETA2_INDEX)->GetData<int16_t>()[0]);
            epsilonValue = castutil::bfloat16_to_float(context->GetInputTensor(EPSILON_INDEX)->GetData<int16_t>()[0]);
        }
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus ApplyAdamWTilingFunc(gert::TilingContext* context)
    {
        ApplyAdamWTilingData* tiling = context->GetTilingData<ApplyAdamWTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        OP_CHECK_IF(
            memset_s(tiling, sizeof(ApplyAdamWTilingData), 0, sizeof(ApplyAdamWTilingData)) != EOK,
            OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
        
        // 获取平台运行信息
        // 获取输入数据信息和动态决定buffer数量
        uint64_t ubSize, inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin;
        int64_t coreNum;
        uint32_t bufferNum;
        ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "GetPlatformInfo error"), return ret);

        ret = GetShapeAttrsInfo(context, ubSize, coreNum, inputNum, inputBytes, tileBlockNum,
                               tileDataNum, inputLengthAlgin, bufferNum);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "GetShapeAttrsInfo error"), return ret);

        // 计算coreNum
        uint64_t calcCoreNum = inputNum / TILE_SPLIT_NUM;

        if (inputNum % TILE_SPLIT_NUM) calcCoreNum = calcCoreNum + 1;
        coreNum = (calcCoreNum < static_cast<uint64_t>(coreNum)) ? calcCoreNum : coreNum;
        
        // 计算每个core处理的数据块数
        uint64_t smallCoreDataNum, bigCoreDataNum, smallTailDataNum, bigTailDataNum, finalSmallTileNum, finalBigTileNum, tailBlockNum;
        ret = CalculateCoreBlockNums(inputLengthAlgin, coreNum, tileBlockNum, inputBytes,
                                    tileDataNum, smallCoreDataNum, bigCoreDataNum,
                                    smallTailDataNum, bigTailDataNum, finalSmallTileNum,
                                    finalBigTileNum, tailBlockNum);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "CalculateCoreBlockNums error"), return ret);
        float beta1PowValue, beta2PowValue,
            lrValue, wdValue, beat1Value,
            beat2Value, epsilonValue;
        ret = GetFp32Value(context, BETA1_POWER_INDEX, beta1PowValue, beta2PowValue,
                            lrValue, wdValue, beta1Value, beta2Value, epsilonValue);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "GetFp32Value error"), return ret);

        // 设置tiling数据
        tiling->smallCoreDataNum = smallCoreDataNum;
        tiling->bigCoreDataNum = bigCoreDataNum;
        tiling->tileDataNum = tileDataNum;
        tiling->smallTailDataNum = smallTailDataNum;
        tiling->bigTailDataNum = bigTailDataNum;
        tiling->finalSmallTileNum = finalSmallTileNum;
        tiling->finalBigTileNum = finalBigTileNum;
        tiling->tailBlockNum = tailBlockNum;
        tiling->beta1Value = beta1Value;
        tiling->beta2Value = beta2Value;
        tiling->epsilonValue = epsilonValue;
        tiling->negBeta1S1 = 1.0f - beta1Value;
        tiling->negBeta2S1 = 1.0f - beta2Value;
        tiling->varTP = 1.0f - lrValue * wdValue;
        tiling->negBeta1PowOutS1 = 1.0f - beta1PowValue * beta1Value;
        tiling->lrDBeta2PowOutS1 = lrValue / (beta2PowValue * beta2Value - 1.0f);
            
        
        auto attrs = context->GetAttrs();
        bool amsgrad = *(attrs->GetBool(0));
        bool maximize = *(attrs->GetBool(0));
        tiling->amsgrad = amsgrad ? 1 : 0;
        tiling->maximize = maximize ? 1 : 0;
        
        // 计算workspace大小
        OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, 
                   OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);
        uint64_t tilingKey = 0;
        if(bufferNum == DOUBLE_BUFFER_NUM) {
            tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
        }
        else {
            tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
        }
        context->SetTilingKey(tilingKey);
        context->SetBlockDim(coreNum);
        
        return ge::GRAPH_SUCCESS;
    }

    // tiling注册入口.
    IMPL_OP_OPTILING(ApplyAdamW).Tiling(ApplyAdamWTilingFunc).TilingParse<ApplyAdamWCompileInfo>(TilingParseForApplyAdamW);
} // namespace optiling