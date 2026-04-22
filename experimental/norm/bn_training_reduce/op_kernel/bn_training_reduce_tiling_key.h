/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 */

#ifndef BN_TRAINING_REDUCE_TILING_KEY_H_
#define BN_TRAINING_REDUCE_TILING_KEY_H_

// =======================
// tiling key 设计（去dtype）
// =======================

enum BnTrainingReduceTilingKey
{
    BNTR_KEY_GROUP0_SMALL = 0,
    BNTR_KEY_GROUP0_LARGE = 1,
    BNTR_KEY_GROUP1_SMALL = 2,
    BNTR_KEY_GROUP1_LARGE = 3
};

// 👉 推荐用宏生成，避免魔法数字
#define GET_TPL_TILING_KEY(group, size_class) \
    ((group) * 2 + (size_class))

// =======================
// dtype id（保留，用于kernel分支）
// =======================

enum BnTrainingReduceDtypeId
{
    BNTR_DTYPE_FP32 = 0,
    BNTR_DTYPE_FP16 = 1,
    BNTR_DTYPE_BF16 = 2
};

#endif // BN_TRAINING_REDUCE_TILING_KEY_H_