/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License";
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file reverse_sequence_struct.h
 * \brief tiling base data
 */

 #include "ascendc/host_api/tiling/template_argument.h"

#ifndef REVERSE_SEQUENCE_STRUCT_H
#define REVERSE_SEQUENCE_STRUCT_H

namespace ReverseSequence {

class ReverseSequenceTilingData{
public:
    int64_t blockFactor;
    int64_t blockTail;
    int64_t inUbSize;
    int64_t usedCoreNum;
    int64_t dtypeSize;
};

class ReverseSequenceSimtTilingData4RegBase {
public:
    int64_t batchDim;
    int64_t seqDim;
    int64_t batchSize;
    int64_t reverseSize;
    int64_t perCoreHandleNums;
    int64_t xUbFactor;
    int64_t usedCoreNums;
    int64_t xUbLoop;
    int64_t xTailUbLoopSize;
    int64_t xTailCoreLoop;
    int64_t xTailCoreTailLoopSize;
};

class ReverseSequenceBSATilingData{
public:
    int64_t bDim;
    int64_t sDim;
    int64_t aDim;
    int64_t blockFactor;
    int64_t blockTail;
    int64_t ubFactorB;
    int64_t ubFactorS;
    int64_t ubFactorA;
    int64_t bLoop;
    int64_t sLoop;
    int64_t aLoop;
    int64_t inUbSize;
    int64_t usedCoreNum;
    int64_t gatherMode;
    int64_t copyMode;
    int64_t splitMode;
    int64_t gatherUbSize;
    int64_t dtypeSize;
};

}

#endif