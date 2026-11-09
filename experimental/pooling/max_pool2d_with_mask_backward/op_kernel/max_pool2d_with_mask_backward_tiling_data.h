/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include <cstdint>
struct MaxPool2dWithMaskBackwardTilingData {
    int64_t planes, inputSpatial, outputSpatial;
    int64_t inputHeight, inputWidth, outputHeight, outputWidth;
    int64_t kernelH, kernelW, strideH, strideW, padH, padW;
    int64_t tileElements;
    int64_t candidateRows, candidateCols;
};
