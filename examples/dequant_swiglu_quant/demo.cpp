#include <cstdio>
#include <vector>

// #include "quant_batch_matmul_v3_tiling.v2.h"
#include "dequant_swiglu_quant_tiling.h"
#include "op_kernel/dequant_swiglu_quant_tilingdata.h"

int main()
{
    // printf("xxx\n");
    // main2();
    // QuantBatchMatmulV3TilingData quantBatchMatmulV3TilingData{};
    // QuantTiling quantTiling(&quantBatchMatmulV3TilingData);
    // std::vector<QuantTensor> inTensors;
    // QuantAttr inAttrs;
    // std::vector<QuantTensor> outTensors;
    // quantTiling.DoTiling(inTensors, inAttrs, outTensors);
    SwiGluTilingData tilingdata;
    ascend_ops_dsq::DequantSwigluQuantTiling dequantSwigluQuantTiling(&tilingdata);
    dequantSwigluQuantTiling.GetPlatformInfo();
}
