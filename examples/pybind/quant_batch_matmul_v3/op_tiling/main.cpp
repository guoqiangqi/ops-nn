#include <iostream>
#include "quant_batch_matmul_v3_basic_tiling.h"

using namespace std;

int main(int argc, char** argv) {
    cout << "=== QBmmV3 Tiling C++ Test ===" << endl;
    optiling::QuantBatchMatmulV3BasicTiling quantBatchMatmulV3Tiling;
    quantBatchMatmulV3Tiling.DoTiling();
}
