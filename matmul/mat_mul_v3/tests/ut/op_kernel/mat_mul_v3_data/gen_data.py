# Copyright 2023-2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

#!/usr/bin/python3

import sys
import os
import numpy as np

def gen_matmul_v3_data(matrix_m, matrix_k, matrix_n):
    shape_a = np.random.uniform(-1, 1, [int(matrix_m), int(matrix_k)]).astype(np.float16)
    shape_b = np.random.uniform(-1, 1, [int(matrix_k), int(matrix_n)]).astype(np.float16)
    shape_output = np.random.uniform(-1, 1, [int(matrix_m), int(matrix_n)]).astype(np.float16)

    shape_a.tofile("shape_a.bin")
    shape_b.tofile("shape_b.bin")
    shape_output.tofile("shape_output.bin")

if __name__ == "__main__":
    os.system("rm -rf *.bin")
    matrix_m, matrix_k, matrix_n = [int(p) for p in sys.argv[1:]]
    gen_matmul_v3_data(matrix_m, matrix_k, matrix_n)
