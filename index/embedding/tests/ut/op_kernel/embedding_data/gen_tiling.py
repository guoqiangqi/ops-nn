#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np
import sys

TILING_CASE_LIST = {
    "case1": [30073159695, 549755813892, 8],
    "case2": [8598323210, 549755813897, 18],
    "case3": [47311749174, 4398046511173, 928],
    "case4": [51606716469, 4398046511173, 572]
}


def main(case_name):
    data = TILING_CASE_LIST.get(case_name)
    tiling_data = np.array(data, dtype=np.int64)

    tiling_file = open("tiling.bin", "wb")
    tiling_data.tofile(tiling_file)


if __name__ == '__main__':
    case_name = sys.argv[1]
    main(case_name)