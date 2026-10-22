/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_check_experimental.cpp
 * \brief
 */
// 算子目录名(index_check_experimental)与注册 OpType(IndexCheck)/opFile(index_check) 不一致，
// kernel 入口按 opFile 命名为 index_check.cpp；而 kernel UT 的 AddOpTestCase 依据算子目录名推导
// kernel 文件名，查找 <opName>/<opName>.cpp。此文件即该查找目标，实际内容复用 index_check.cpp。
#include "index_check.cpp"
