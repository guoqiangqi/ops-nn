# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# op_api directory is kept inside the operator root, so add_modules_sources must run with
# DIR = operator root (globs op_api/*.cpp). Tiling lives directly in op_host (no arch subdir).
# ACLNNTYPE aclnn_exclude: the aclnn wrapper is hand-written in op_api (no auto-generation).
add_modules_sources(DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE nll_loss ACLNNTYPE aclnn_exclude)
