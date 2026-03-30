#include <iostream>
#include "quant_batch_matmul_v3_basic_tiling.h"

int main(int argc, char** argv) {
    std::cout << "=== QBMMV3 Tiling Test ===" << std::endl;
    optiling::QuantBatchMatmulV3BasicTiling tiling;

    int64_t m = 1024, k = 1536, n = 768;  // 修改这里测试不同 shape
    using Ops::NN::PureOptiling::PureTensor;
    std::vector<PureTensor> inTensors;
    inTensors.push_back({{m, k}, ge::DT_INT8, false});   // x1
    inTensors.push_back({{k, n}, ge::DT_INT8, false});   // x2
    inTensors.push_back({{n}, ge::DT_UINT64, false});     // scale
    inTensors.push_back({{n}, ge::DT_FLOAT, false});      // offset
    inTensors.push_back({{n}, ge::DT_INT32, true});       // bias (optional)
    inTensors.push_back({{n}, ge::DT_UINT64, true});      // pertoken (optional)

    bool ret = tiling.DoTiling(inTensors);
    std::cout << "Result: " << (ret ? "SUCCESS" : "FAILED") << std::endl;
    if (ret) {
        auto& td = tiling.tilingData_.matmulTiling;
        std::cout << "baseM=" << td.baseM << " baseN=" << td.baseN
                  << " baseK=" << td.baseK << " usedCoreNum=" << td.usedCoreNum << std::endl;
    }
    return ret ? 0 : 1;
}
