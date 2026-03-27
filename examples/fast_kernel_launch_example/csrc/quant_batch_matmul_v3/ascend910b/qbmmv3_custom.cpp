/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/


#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernel_operator.h"

#include "matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3.h"
#include "matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3_cube_basic.h"
#include "matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3_kernel_tiling_data.h"

// #include "tiling/basic_tiling_helper.h"
// #include "tiling/quant_batch_matmul_v3_tiling_base.h"

// #include "tiling/a.h"
#include "op_tiling/quant_batch_matmul_v3_basic_tiling.h"

#define QBMMV3_DTYPE_X1 int8_t
#define QBMMV3_DTYPE_X2 int8_t
#define QBMMV3_DTYPE_SCALE uint64_t
#define QBMMV3_FORMAT_X1 2
#define QBMMV3_FORMAT_X2 2
#define QBMMV3_DTYPE_Y half
#define QBMMV3_TRANSPOSE_X1 false
#define QBMMV3_TRANSPOSE_X2 false

__global__ __aicore__ void qbmmv3_basic(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR y, QuantBatchMatmulV3TilingData tilingData)
{
    AscendC::QuantBatchMatmulV3BaseKernel<QBMMV3_DTYPE_X1, QBMMV3_DTYPE_X2, QBMMV3_DTYPE_SCALE, QBMMV3_DTYPE_Y, QBMMV3_FORMAT_X1, QBMMV3_FORMAT_X2, QBMMV3_TRANSPOSE_X1, QBMMV3_TRANSPOSE_X2, AscendC::QuantBatchMatmulV3Update> op;
    AscendC::TPipe tPipe;
    GM_ADDR workSpace;
    op.Init(x1, x2, scale, bias, y, workSpace, &tilingData, &tPipe);
    op.Process();
}

__global__ __aicore__ void qbmmv3_custom(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR y, QuantBatchMatmulV3TilingData tilingData)
{
    AscendC::BmmDequant<QBMMV3_DTYPE_X1, QBMMV3_DTYPE_X2, QBMMV3_FORMAT_X1, QBMMV3_FORMAT_X2, int32_t, uint64_t, QBMMV3_DTYPE_Y, false, false> op;
    AscendC::TPipe tPipe;
    GM_ADDR workSpace;
    op.Init(x1, x2, bias, scale, y, workSpace, &tilingData, &tPipe);
    op.Process();
}

static std::vector<int64_t> getTensorShape(const at::Tensor &tensor)
{
    std::vector<int64_t> shape;
    try {
        shape = std::vector<int64_t>(tensor.sizes().begin(), tensor.sizes().end());
    } catch (const std::exception &e) {
        std::cerr << "Error getting tensor shpae: " << e.what() << std::endl;
        shape = {0};
    }
    return shape;
}

namespace ascendc_ops {
at::Tensor ascendc_qbmmv3(const at::Tensor& x1, const at::Tensor& x2, const at::Tensor& bias, const at::Tensor& scale_uint64)
{
    optiling::QuantBatchMatmulV3BasicTiling quantBatchMatmulV3Tiling;
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    std::vector<int64_t> shapeX1 = getTensorShape(x1);
    int64_t m = shapeX1[0];
    int64_t k = shapeX1[1];
    std::vector<int64_t> shapeX2 = getTensorShape(x2);
    int64_t n = shapeX2[1];
    using Ops::NN::PureOptiling::PureTensor;
    std::vector<PureTensor> inTensors;
    PureTensor x1Tensor = {{m, k}, ge::DT_INT8, false};
    PureTensor x2Tensor = {{k, n}, ge::DT_INT8, false};
    PureTensor scaleTensor = {{n}, ge::DT_UINT64, false};
    PureTensor offsetTensor = {{n}, ge::DT_FLOAT, false};
    PureTensor biasTensor = {{n}, ge::DT_INT32, true};
    PureTensor pertokenTensor = {{n}, ge::DT_UINT64, true};

    inTensors.push_back(x1Tensor);
    inTensors.push_back(x2Tensor);
    inTensors.push_back(scaleTensor);
    inTensors.push_back(offsetTensor);
    inTensors.push_back(biasTensor);
    inTensors.push_back(pertokenTensor);
    quantBatchMatmulV3Tiling.DoTiling(inTensors);

    at::Tensor y = at::empty({m, n}, at::dtype(at::kHalf).device(x1.device()).layout(x1.layout()));
    // uint32_t numBlocks = 20;
    // const int32_t tmp[] = {
    //     // 1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,3,0,0,0,0,0,0,1,5,3,2,2,16,16,2,16,32,32,1,1,1,1,1,2048,0,0,1664,2048,0,1,1,1,1,1,1,0,0,2,2,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    //     // 1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,3,0,0,0,0,0,0,1,64,64,64,64,64,64,64,64,64,64,1,1,1,1,1,16384,0,0,8448,16384,0,1,1,1,1,1,1,0,0,2,2,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    //     // 1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,3,0,0,0,0,0,0,16,256,1024,1024,1024,128,128,1024,64,128,256,8,4,1,1,1,32768,0,0,262656,32768,0,1,1,1,1,4,4,0,0,2,2,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0

    //     // 1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0,0,0,0,0,24,1024,768,1536,1536,128,256,1536,128,256,128,12,4,1,1,0,0,0,0,327680,131072,0,1,1,1,1,6,2,0,0,2,2,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,8,3,2,1,0,0,0,0,0,0
    //     1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0,0,0,0,0,20,1024,768,1536,1536,128,256,1536,128,256,128,12,4,1,1,1,0,0,0,99328,131072,0,1,1,1,1,6,2,0,0,2,2,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,8,3,1,1,0,0,0,0,0,0
    // };
    // QuantBatchMatmulV3TilingData tilingData{};
    // std::memcpy(&tilingData, &tmp, sizeof(tmp));
    // QuantBatchMatmulInfo inputParams{};
    // inputParams.mSize = m;
    // inputParams.nSize = n;
    // inputParams.kSize = k;
    // SetTilingData(tilingData, inputParams);

    uint32_t numBlocks = quantBatchMatmulV3Tiling.tilingData_.matmulTiling.usedCoreNum;
    qbmmv3_basic<<<numBlocks, nullptr, aclStream>>>(
        (uint8_t*)(x1.mutable_data_ptr()),
        (uint8_t*)(x2.mutable_data_ptr()),
        (uint8_t*)(bias.mutable_data_ptr()),
        (uint8_t*)(scale_uint64.mutable_data_ptr()),
        (uint8_t*)(y.mutable_data_ptr()),
        quantBatchMatmulV3Tiling.tilingData_
    );
    return y;
}
} // namespace ascendc_ops

TORCH_LIBRARY(ascendc_ops, m)
{
    m.def("ascendc_qbmmv3(Tensor x1, Tensor x2, Tensor bias, Tensor scale_uint64) -> Tensor");
}

TORCH_LIBRARY_IMPL(ascendc_ops, PrivateUse1, m)
{
    m.impl("ascendc_qbmmv3", TORCH_FN(ascendc_ops::ascendc_qbmmv3));
}
