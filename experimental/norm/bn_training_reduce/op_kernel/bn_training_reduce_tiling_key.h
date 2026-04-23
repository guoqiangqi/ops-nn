/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 */

#ifndef BN_TRAINING_REDUCE_TILING_KEY_H_
#define BN_TRAINING_REDUCE_TILING_KEY_H_

enum BnTrainingReduceTilingKey
{
    BNTR_KEY_NCX_SMALL = 0,
    BNTR_KEY_NCX_LARGE = 1,
    BNTR_KEY_NHWC_SMALL = 2,
    BNTR_KEY_NHWC_LARGE = 3,
    BNTR_KEY_BLOCKED_SMALL = 4,
    BNTR_KEY_BLOCKED_LARGE = 5,
    BNTR_KEY_FALLBACK = 6
};

#define GET_TPL_TILING_KEY(group, size_class) \
    ((group) * 2 + (size_class))

enum BnTrainingReduceDtypeId
{
    BNTR_DTYPE_FP32 = 0,
    BNTR_DTYPE_FP16 = 1,
    BNTR_DTYPE_BF16 = 2
};

#endif  // BN_TRAINING_REDUCE_TILING_KEY_H_