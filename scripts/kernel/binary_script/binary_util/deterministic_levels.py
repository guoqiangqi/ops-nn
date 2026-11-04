# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Select an index list from the level description without validating keys.

The per-op index isolates level products in a separate levelBinList, while
the global binary_info_config.json keeps a single unified binaryList whose
level entries are distinguished by their own dt keys.
"""


def index_list_name(support_info, legacy_name):
    levels = support_info.get("deterministicLevels")
    if levels is None:
        return legacy_name
    if (
        not isinstance(levels, list)
        or not levels
        or any(type(level) is not int or level not in range(4) for level in levels)
        or len(set(levels)) != len(levels)
    ):
        raise ValueError("deterministicLevels must contain unique integers in 0..3")
    if 3 in levels and len(levels) != 1:
        raise ValueError("only levels 0,1,2 may share a mixed boolean group")
    if 0 in levels and len(levels) != 1 and sorted(levels) != [0, 1, 2]:
        raise ValueError("only levels 0,1,2 may share a mixed boolean group")
    # Only the per-op index splits level products into levelBinList; the
    # global index stays one unified binaryList.
    if legacy_name == "binList":
        return "levelBinList"
    return legacy_name
