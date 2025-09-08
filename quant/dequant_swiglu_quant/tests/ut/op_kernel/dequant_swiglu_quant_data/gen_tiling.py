# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np
import sys


"""
struct DequantSwigluQuantBaseTilingData {
  int64_t inDimx = 8;
  int64_t inDimy = 1;
  int64_t outDimy = 128;
  int64_t UbFactorDimx = 128 * 4;
  int64_t UbFactorDimy = 128 * 2;
  int64_t usedCoreNum = 128;
  int64_t maxCoreNum = 15;
  int64_t inGroupNum = 1024;
  int64_t quantMode = 1;
  int64_t actRight = 128*8;
};
"""

params_info = {
    "test_dequant_swiglu_quant_1": [128, 2048, 1024, 4, 1024, 36, 36, 1, 1, 0],
    "test_dequant_swiglu_quant_2": [128, 2048, 1024, 4, 1024, 36, 36, 1, 1, 0],
    "test_dequant_swiglu_quant_3": [128, 2048, 1024, 4, 1024, 36, 36, 1, 1, 0],
    "test_dequant_swiglu_quant_4": [128, 2048, 1024, 4, 1024, 36, 36, 1, 1, 0],
}

def main():
    params_list = params_info[sys.argv[1]]   # python gen_tiling.py case0  sys.argv[1]="case0"

    base_params = np.array(params_list, dtype=np.int64)

    tiling_file = open("tiling.bin", "wb")
    base_params.tofile(tiling_file)


if __name__ == '__main__':
    main()
