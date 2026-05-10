/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

/*!
 * \file foreach_expm1_tiling_data.h
 * \brief Tiling data struct for ForeachExpm1
 */

#ifndef FOREACH_EXPM1_TILING_DATA_H_
#define FOREACH_EXPM1_TILING_DATA_H_

#include "register/tilingdata_base.h"

constexpr uint16_t MAX_TENSOR_CONT = 50;
constexpr uint16_t MAX_CORE_CONT = 50;

BEGIN_TILING_DATA_DEF(ForeachCommonTilingData)
TILING_DATA_FIELD_DEF(uint64_t, inputsTensorUbSize);
TILING_DATA_FIELD_DEF_ARR(int64_t, MAX_TENSOR_CONT, tensorDataCountList);
TILING_DATA_FIELD_DEF_ARR(uint16_t, MAX_CORE_CONT, tensorStartList);
TILING_DATA_FIELD_DEF_ARR(uint16_t, MAX_CORE_CONT, tensorEndList);
TILING_DATA_FIELD_DEF_ARR(int64_t, MAX_CORE_CONT, tensorStartOffsetList);
TILING_DATA_FIELD_DEF_ARR(int64_t, MAX_CORE_CONT, tensorEndOffsetList);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ForeachExpm1, ForeachCommonTilingData)

#endif