/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// mc2编译依赖
//
// mc2编译依赖
/*!
 * \file quant_batch_matmul_v3_tiling.h
 * \brief
 */

#ifndef QUANT_BATCH_MATMUL_V3_TILING_H
#define QUANT_BATCH_MATMUL_V3_TILING_H

#include <iostream> // std::cout, std::cerr 等
#include <vector>   // std::vector

#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/quant_batch_matmul_v3_kernel_tiling_data.h"

enum DataType
{
    DT_FLOAT = 0,   // float type
    DT_FLOAT16 = 1, // fp16 type
    DT_INT8 = 2,    // int8 type
    DT_INT32 = 3,   // int32 type
    DT_UINT8 = 4,   // uint8 type
    // reserved
    DT_INT16 = 6,           // int16 type
    DT_UINT16 = 7,          // uint16 type
    DT_UINT32 = 8,          // unsigned int32
    DT_INT64 = 9,           // int64 type
    DT_UINT64 = 10,         // unsigned int64
    DT_DOUBLE = 11,         // double type
    DT_BOOL = 12,           // bool type
    DT_STRING = 13,         // string type
    DT_DUAL_SUB_INT8 = 14,  // dual output int8 type
    DT_DUAL_SUB_UINT8 = 15, // dual output uint8 type
    DT_COMPLEX64 = 16,      // complex64 type
    DT_COMPLEX128 = 17,     // complex128 type
    DT_QINT8 = 18,          // qint8 type
    DT_QINT16 = 19,         // qint16 type
    DT_QINT32 = 20,         // qint32 type
    DT_QUINT8 = 21,         // quint8 type
    DT_QUINT16 = 22,        // quint16 type
    DT_RESOURCE = 23,       // resource type
    DT_STRING_REF = 24,     // string ref type
    DT_DUAL = 25,           // dual output type
    DT_VARIANT = 26,        // dt_variant type
    DT_BF16 = 27,           // bf16 type
    DT_UNDEFINED = 28,      // Used to indicate a DataType field has not been set.
    DT_INT4 = 29,           // int4 type
    DT_UINT1 = 30,          // uint1 type
    DT_INT2 = 31,           // int2 type
    DT_UINT2 = 32,          // uint2 type
    DT_COMPLEX32 = 33,      // complex32 type
    DT_HIFLOAT8 = 34,       // hifloat8 type
    DT_FLOAT8_E5M2 = 35,    // float8_e5m2 type
    DT_FLOAT8_E4M3FN = 36,  // float8_e4m3fn type
    DT_FLOAT8_E8M0 = 37,    // float8_e8m0 type
    DT_FLOAT6_E3M2 = 38,    // float6_e3m2 type
    DT_FLOAT6_E2M3 = 39,    // float6_e2m3 type
    DT_FLOAT4_E2M1 = 40,    // float4_e2m1 type
    DT_FLOAT4_E1M2 = 41,    // float4_e1m2 type
    DT_HIFLOAT4 = 42,       // hifloat4 type
    DT_MAX                  // Mark the boundaries of data types
};

struct QuantTensor {
    std::vector<int64_t> tShape;
    DataType tDataType = DT_MAX;
    bool tIsNull = false;
};

struct QuantAttr {
};

class QuantTiling {
public:
    explicit QuantTiling(QuantBatchMatmulV3TilingData* tilingdata)
    {
        tilingData_ = tilingdata;
    }
    ~QuantTiling()
    {}
    bool DoTiling(
        const std::vector<QuantTensor>& inTensors, const QuantAttr& inAttrs, const std::vector<QuantTensor>& outTensors)
    {
        printf("xxx DoOpTiling\n");
        // bool ret = GetPlatformInfo();
        // if (ret == false) {
        //     return ret;
        // }

        // ret = DoOpTiling(inTensors, inAttrs, outTensors);
        // if (ret == false) {
        //     return ret;
        // }
        return true;
    }
protected:

    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    bool GetPlatformInfo()
    {
        auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();

        // auto platformInfo = context_->GetPlatformInfo();
        // OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(opName, "fail to get platform info"), return false);
        // auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        curShortSocName_ = ascendcPlatform->GetSocVersion();
        totalCore_ = ascendcPlatform->GetCoreNumAiv();
        // uint64_t ubSizePlatForm;
        ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
        if (totalCore_ == 0 || ubSize_ == 0) {
            std::cout << "totalCore_:" << totalCore_ << " or ubSize_:" << ubSize_ << " cannot be zero" << std::endl;
            return false;
        }
        std::cout << "curShortSocName_:" << static_cast<int>(curShortSocName_) << " totalCore_:" << totalCore_ <<
            " ubSize_:" << ubSize_ << std::endl;
        // ubSize_ = ubSizePlatForm;
        return true;
    }

    // 2、获取INPUT/OUTPUT/ATTR信息
    bool GetShapeAttrsInfo()
    {
        return true;
    }
private:
    QuantBatchMatmulV3TilingData* tilingData_ = nullptr;
    uint32_t inputDTypeLen_ = 2;
    uint32_t activateLeft_ = 0; // false <-> 0: activate right
    int32_t quantMode_ = 0;
    // uint32_t maxTileLen = 0;
    // uint32_t optBaseRowLen = 0;   // 最优的BaseRowLen
    // uint32_t optBaseColLen_ = 0;   // 最优的BaseColLen
    // uint64_t optTotalTileNum = 0; // 最优的分割后的数据块数量
    // uint64_t optBaseSize_ = 0; // 最优的分割后的base shape数据块的大小， optBaseRowLen*optBaseColLen, Unit:element
    // uint64_t optBaseTileNum_ = 0; // 最优的分割后的base shape数据块数量，不包含尾块
    uint32_t ubMinBlockLen_ = 0;
    uint32_t cacheLineLen_ = 0;
    uint32_t alignPackLen_ = 0;
    uint32_t totalAvailableCore_ = 0;
    uint32_t totalUsedCoreNum_ = 0;
    uint32_t totalCore_ = 0;
    uint64_t ubSize_ = 0;
    uint64_t workspaceSize_ = 0;

    DataType xInputDataType_;

    bool isPerfBranch_ = false;

    DataType biasDataType_ = DT_FLOAT;
    uint64_t quantScaleShapeSize_ = 0;
    platform_ascendc::SocVersion curShortSocName_;
};
#endif // QUANT_BATCH_MATMUL_V3_TILING_H