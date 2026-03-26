/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file tiling_base.h
 * \brief
 */

#pragma once

#include <cstdint>
#include <sstream>
#include <graph/utils/type_utils.h>
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"
#include "log/log.h"

#ifdef ASCENDC_OP_TEST
#define ASCENDC_EXTERN_C extern "C"
#else
#define ASCENDC_EXTERN_C
#endif

namespace Ops {
namespace NN {
namespace PureOptiling {

struct AiCoreParams {
    uint64_t ubSize = 0UL;
    uint64_t blockDim = 0UL;
    uint64_t numBlocks = 0UL;
    uint64_t aicNum = 0UL;
    uint64_t l1Size = 0UL;
    uint64_t l0aSize = 0UL;
    uint64_t l0bSize = 0UL;
    uint64_t l0cSize = 0UL;
};

struct CompileInfoCommon {
    uint32_t aivNum;
    uint32_t aicNum;
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0aSize;
    uint64_t l0bSize;
    uint64_t l0cSize;
    uint64_t l2CacheSize;
    int64_t coreNum;
    int32_t socVersion;
    uint32_t rsvd;
};

struct PureTensor {
    std::vector<int64_t> tShape;
    ge::DataType tDataType = ge::DT_MAX;
    bool tIsNull = false;
};

class PureTilingBaseClass
{
public:
    PureTilingBaseClass() = default;

    virtual ~PureTilingBaseClass() = default;

    // Tiling执行框架
    //     1、GRAPH_SUCCESS: 成功，并且不需要继续执行后续Tiling类的实现
    //     2、GRAPH_FAILED: 失败，中止整个Tiling流程
    //     3、GRAPH_PARAM_INVALID: 本类不支持，需要继续往下执行其他Tiling类的实现
    bool DoTiling()
    {
        int64_t m = 1024;
        int64_t k = 1536;
        int64_t n = 768;
        PureTensor x1 = {{m, k}, ge::DT_INT8, false};
        PureTensor x2 = {{k, n}, ge::DT_INT8, false};
        PureTensor scale = {{n}, ge::DT_UINT64, false};
        PureTensor offset = {{n}, ge::DT_FLOAT, false};
        PureTensor bias = {{n}, ge::DT_INT32, false};
        PureTensor pertoken = {{n}, ge::DT_UINT64, true};

        inTensors.push_back(x1);
        inTensors.push_back(x2);
        inTensors.push_back(scale);
        inTensors.push_back(offset);
        inTensors.push_back(bias);
        inTensors.push_back(pertoken);
        bool ret;
        ret = GetPlatformInfo();
        if (ret != true) {
            return ret;
        }
        ret = GetShapeAttrsInfo();
        if (ret != true) {
            return ret;
        }
        if (!IsCapable()) {
            return false;
        }
        ret = DoOpTiling();
        if (ret != true) {
            return ret;
        }
        ret = DoLibApiTiling();
        if (ret != true) {
            return ret;
        }
        ret = GetWorkspaceSize();
        if (ret != true) {
            return ret;
        }
        DumpTilingInfo();
        return true;
    }

protected:
    virtual bool IsCapable() = 0;
    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    virtual bool GetPlatformInfo() = 0;
    // 2、获取INPUT/OUTPUT/ATTR信息
    virtual bool GetShapeAttrsInfo() = 0;
    // 3、计算数据切分TilingData
    virtual bool DoOpTiling() = 0;
    // 4、计算高阶API的TilingData
    virtual bool DoLibApiTiling() = 0;
    // 5、计算TilingKey
    [[nodiscard]] virtual uint64_t GetTilingKey() const = 0;
    // 6、计算Workspace 大小
    virtual bool GetWorkspaceSize() = 0;
    // 8、Dump Tiling数据
    virtual void DumpTilingInfo()
    {
        printf("DumpTilingInfo");
    }

    static uint32_t CalcTschBlockDim(uint32_t sliceNum, uint32_t aicCoreNum, uint32_t aivCoreNum)
    {
        uint32_t ration;
        if (aicCoreNum == 0 || aivCoreNum == 0 || aicCoreNum > aivCoreNum) {
            return sliceNum;
        }
        ration = aivCoreNum / aicCoreNum;
        return (sliceNum + (ration - 1)) / ration;
    }

protected:
    uint32_t blockDim_{0};
    uint64_t workspaceSize_{0};
    uint64_t tilingKey_{0};
    AiCoreParams aicoreParams_;

    std::vector<PureTensor> inTensors;
};

} // namespace PureOptiling
} // namespace NN
} // namespace Ops