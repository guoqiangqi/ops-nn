/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY
 * KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
 * NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the
 * License.
 */

/*!
 * \file dequant_swiglu_quant_tilingdata.h
 * \brief
 */

#ifndef __DSQ_TILINGDATA__
#define __DSQ_TILINGDATA__

struct SwiGluTilingData {
    uint32_t is32BAligned=0;
    uint32_t isDoubleBuffer=0;
    uint64_t rowLen=0;
    uint64_t colLen=0;
    uint32_t baseRowLen=0;
    uint32_t baseColLen=0;
    uint32_t activateLeft=0;
    uint32_t biasIsEmpty=0;
    uint32_t quantScaleIsEmpty=0;
    uint32_t activateScaleIsEmpty=0;
    uint64_t swiColLen=0;
    uint64_t perRowLen=0;
    uint64_t modRowLen=0;
    uint32_t usedCoreNum=0;
};

struct DequantSwigluQuantBaseTilingData {
    int64_t inDimx;
    int64_t inDimy;
    int64_t outDimy;
    int64_t UbFactorDimx;
    int64_t UbFactorDimy;  // cut for output dim
    int64_t usedCoreNum;
    int64_t maxCoreNum;
    int64_t inGroupNum;
    int64_t hasBias;
    int64_t quantMode;
    int64_t actRight;
    int64_t quantScaleDtype;
    int64_t groupIndexDtype;
    int64_t needSmoothScale;
    int64_t biasDtype;
    int64_t speGroupType;
    int64_t activationScaleIsEmpty;
    int64_t quantIsOne;
    // data field for SwiGLU used by GPT-OSS
    int64_t swigluMode;
    float clampLimit;
    float gluAlpha;
    float gluBias;
};

#endif

