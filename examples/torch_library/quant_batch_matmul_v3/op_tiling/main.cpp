#include <iostream>
#include "quant_batch_matmul_v3_basic_tiling.h"

using namespace std;

int main(int argc, char** argv) {
    cout << "=== QBmmV3 Tiling C++ Test ===" << endl;
    optiling::QuantBatchMatmulV3BasicTiling quantBatchMatmulV3Tiling;
    int64_t m = 1024;
    int64_t k = 1536;
    int64_t n = 768;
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
}
