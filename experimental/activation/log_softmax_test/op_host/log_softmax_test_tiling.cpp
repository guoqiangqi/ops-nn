/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_test_tiling.cpp
 * \brief
 */
#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/log_softmax_test_tiling_data.h"
#include "../op_kernel/log_softmax_test_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

struct LogSoftmaxTestCompileInfo {};

static ge::graphStatus TilingParseForLogSoftmaxTest([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    // 获取ubsize coreNum
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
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

static ge::graphStatus LogSoftmaxTestTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    // 获取输入shape
    uint32_t shape[8] = {0};
    for(int i = 0; i != 8; i++) shape[i] = 1;
    const gert::StorageShape* x1_shape = context->GetInputShape(0);
    uint32_t dims = x1_shape->GetStorageShape().GetDimNum();
    // 获取axis属性
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    auto *attr0 = attrs->GetListInt(0);
    int64_t axis = -1, axisL = 9999, axisR = -1;
    if (attr0 != nullptr && attr0->GetSize() > 0) {
        // 获取数据指针，然后访问第一个元素
        const int64_t* data_ptr = attr0->GetData();
        for(int i = 0; i < attr0->GetSize(); i++) {
            int curl = data_ptr[i];
            curl = curl == -1 ? dims - 1 : curl;
            axisL = curl < axisL ? curl : axisL;
            axisR = curl > axisR ? curl : axisR;
        }
        int index = 0;
        for (int i = 0; i < x1_shape->GetStorageShape().GetDimNum(); i++) {
            if(i >= axisL && i <= axisR) {
                shape[index] *= x1_shape->GetStorageShape().GetDim(i);
                if(i == axisR) {axis = index; index++;}
            } else {
                shape[index] = x1_shape->GetStorageShape().GetDim(i);
                index++;
            }
        }
        dims = dims + axisL - axisR;
    }
    
    // 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    
    // 获取tiling数据
    LogSoftmaxTestTilingData* tiling = context->GetTilingData<LogSoftmaxTestTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    
    // 清空tiling数据
    OP_CHECK_IF(
        memset_s(tiling, sizeof(LogSoftmaxTestTilingData), 0, sizeof(LogSoftmaxTestTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    
    // 获取输入shape
    // uint32_t shape[8] = {0};
    // const gert::StorageShape* x1_shape = context->GetInputShape(0);
    // uint32_t dims = x1_shape->GetStorageShape().GetDimNum();
    
    // 复制原始shape
    // for (int i = 0; i < x1_shape->GetStorageShape().GetDimNum(); i++) {
    //     shape[i] = x1_shape->GetStorageShape().GetDim(i);
    // }
    // std::cout << "axis: " << axis << " dims: " << dims << " shape0: " << shape[0] << " shape1: " << shape[1] << " shape2: " << shape[2] << std::endl;
    // 处理axis
    // if (axis == -1) axis = dims - 1;
    auto dt = context->GetInputTensor(0)->GetDataType();
    // 根据axis重新组织shape
    if (axis == dims - 1) {
        // 当axis是最后一个维度时，转换为2D
        if (axis == 0) {
            shape[1] = shape[0];
            shape[0] = 1;
        } else {
            for (int i = 1; i < axis; i++) {
                shape[0] *= shape[i];
            }
            shape[1] = shape[axis];
        }
        dims = 2;
        axis = 1;
        coreNum = (shape[0]*2) < coreNum ? (shape[0]*2) : coreNum;
    } else {
        // 当axis不是最后一个维度时，转换为3D
        for (int i = axis + 2; i < dims; i++) {
            shape[axis + 1] *= shape[i];
        }
        if (axis == 0) {
            shape[2] = shape[1];
            shape[1] = shape[0];
            shape[0] = 1;
        } else {
            for (int i = 1; i < axis; i++) {
                shape[0] *= shape[i];
            }
            shape[1] = shape[axis];
            shape[2] = shape[axis + 1];
        }
        dims = 3;
        axis = 1;
        if (dt == ge::DT_FLOAT16) {
            int total;
            if(shape[0]*shape[2] <= 1024) {total = shape[0] * ((shape[2] + 63) / 64);}
            else if(shape[2] >= 40*2048 || shape[1] <= 16) {total = ((shape[2] + 2047) / 2048)*shape[0];}
            else {total = shape[0] * ((shape[2] + 255) / 256);}
            total *= 2;
            coreNum = total < coreNum ? total : coreNum;
        } else if(dt == ge::DT_FLOAT) {
            int total;
            if(shape[2] >= 8192 || shape[1] <= 16) {total = shape[0] * ((shape[2] + 2047) / 2048);}
            else if(shape[0] * shape[2] <= 1024) {total = ((shape[2] + 15) / 16)*shape[0];}
            else {total = shape[0] * ((shape[2] + 127) / 128);}
            total *= 2;
            coreNum = total < coreNum ? total : coreNum;
        } else {
            int total;
            if(shape[2] >= 40*2048) {total = shape[0] * ((shape[2] + 2047) / 2048);}
            else if(shape[0] * shape[2] >= 1024) {total = ((shape[2] + 127) / 128)*shape[0];}
            else {total = shape[0] * ((shape[2] + 63) / 64);}
            total *= 2;
            coreNum = total < coreNum ? total : coreNum;
        }
    }
    
    // 设置tiling数据
    tiling->axis = static_cast<uint64_t>(axis);
    tiling->dims = static_cast<uint64_t>(dims);
    tiling->shape[0] = static_cast<uint64_t>(shape[0]);
    tiling->shape[1] = static_cast<uint64_t>(shape[1]);
    tiling->shape[2] = static_cast<uint64_t>(shape[2]);
    std::cout << "axis: " << axis << " dims: " << dims << " shape0: " << shape[0] << " shape1: " << shape[1] << " shape2: " << shape[2] << std::endl;
    // 设置block维度
    context->SetBlockDim(coreNum);
    
    // 根据数据类型和维度设置tiling key
    // auto dt = context->GetInputTensor(0)->GetDataType();
    // if (dt == ge::DT_FLOAT) {
    //     if (dims == 2)
    //         context->SetTilingKey(1);
    //     else
    //         context->SetTilingKey(4);
    // } else if (dt == ge::DT_FLOAT16) {
    //     if (dims == 2)
    //         context->SetTilingKey(2);
    //     else
    //         context->SetTilingKey(5);
    // } else if (dt == ge::DT_BF16) {
    //     if (dims == 2)
    //         context->SetTilingKey(3);
    //     else
    //         context->SetTilingKey(6);
    // }
    
    // 计算workspace大小
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(LogSoftmaxTest).Tiling(LogSoftmaxTestTilingFunc).TilingParse<LogSoftmaxTestCompileInfo>(TilingParseForLogSoftmaxTest);
} // namespace optiling
