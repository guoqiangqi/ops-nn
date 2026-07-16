/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef OP_API_MUON_BMM_SCALE_ADD_H_
#define OP_API_MUON_BMM_SCALE_ADD_H_

#include "opdev/op_executor.h"

namespace l0op {

const aclTensor* MuonBmmScaleAdd(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, float alpha,
                                 float beta, bool hasBeta, aclTensor* y, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_MUON_BMM_SCALE_ADD_H_
