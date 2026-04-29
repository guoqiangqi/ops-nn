/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MATMUL_QUANT_BATCH_MATMUL_V3_TESTS_UT_OP_API_ACLNN_QUANT_MATMUL_CSV_UTILS_H_
#define MATMUL_QUANT_BATCH_MATMUL_V3_TESTS_UT_OP_API_ACLNN_QUANT_MATMUL_CSV_UTILS_H_

#include <map>
#include <string>

#include "aclnn/aclnn_base.h"
#include "opdev/platform.h"
#include "../../../../../tests/ut/common/ut_string_utils.h"

namespace quant_matmul_csv {

inline aclDataType ParseAclDataType(const std::string &value)
{
    static const std::map<std::string, aclDataType> kDtypeMap = {
        {"ACL_INT4", ACL_INT4},
        {"ACL_INT8", ACL_INT8},
        {"ACL_INT64", ACL_INT64},
        {"ACL_INT32", ACL_INT32},
        {"ACL_UINT64", ACL_UINT64},
        {"ACL_FLOAT", ACL_FLOAT},
        {"ACL_FLOAT16", ACL_FLOAT16},
        {"ACL_BF16", ACL_BF16},
        {"ACL_FLOAT8_E4M3FN", ACL_FLOAT8_E4M3FN},
        {"ACL_FLOAT8_E8M0", ACL_FLOAT8_E8M0},
        {"ACL_FLOAT4_E2M1", ACL_FLOAT4_E2M1},
    };
    const auto it = kDtypeMap.find(ut_str::Trim(value));
    if (it != kDtypeMap.end()) {
        return it->second;
    }
    return ACL_FLOAT16;
}

inline aclnnStatus ParseAclnnStatus(const std::string &value)
{
    static const std::map<std::string, aclnnStatus> kStatusMap = {
        {"ACLNN_SUCCESS", ACLNN_SUCCESS},
        {"ACLNN_ERR_PARAM_INVALID", ACLNN_ERR_PARAM_INVALID},
        {"ACLNN_ERR_PARAM_NULLPTR", ACLNN_ERR_PARAM_NULLPTR},
    };
    const auto it = kStatusMap.find(ut_str::Trim(value));
    if (it != kStatusMap.end()) {
        return it->second;
    }
    return ACLNN_ERR_PARAM_INVALID;
}

inline aclFormat ParseAclFormat(const std::string &value)
{
    static const std::map<std::string, aclFormat> kFormatMap = {
        {"ACL_FORMAT_ND", ACL_FORMAT_ND},
        {"ACL_FORMAT_NCHW", ACL_FORMAT_NCHW},
        {"ACL_FORMAT_FRACTAL_NZ", ACL_FORMAT_FRACTAL_NZ},
    };
    const auto it = kFormatMap.find(ut_str::Trim(value));
    if (it != kFormatMap.end()) {
        return it->second;
    }
    return ACL_FORMAT_ND;
}

} // namespace quant_matmul_csv

#endif // MATMUL_QUANT_BATCH_MATMUL_V3_TESTS_UT_OP_API_ACLNN_QUANT_MATMUL_CSV_UTILS_H_
