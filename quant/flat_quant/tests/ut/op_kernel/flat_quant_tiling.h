/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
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
 * \file flat_quant_tiling.h
 * \brief
 */

#ifndef FLAT_QUANT_TILING_DEFH
#define FLAT_QUANT_TILING_DEFH

#include "kernel_tiling/kernel_tiling.h"

#define __CCE_UT_TEST__

#pragma pack(1)


struct FlatQuantTilingData {
  uint8_t dataType;
  
  int64_t K;
  int64_t M;
  int64_t N;
  float clipRatio;
};

#pragma pack()

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, FlatQuantTilingData* constData) {
  const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
  uint32_t* dst = (uint32_t*)constData;
  for (auto i = 0; i < sizeof(FlatQuantTilingData) / 4; i++)
    *(dst + i) = *(src + i);
}
#else
inline void InitTilingData(uint8_t* tiling, FlatQuantTilingData* constData) {
  memcpy(constData, tiling, sizeof(FlatQuantTilingData));
}
#endif

#define CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer)  \
  __ubuf__ tilingStruct* tilingDataPointer =                                 \
      reinterpret_cast<__ubuf__ tilingStruct*>((__ubuf__ uint8_t*)(tilingPointer));

#define INIT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer)     \
  CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer);

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
  tilingStruct tilingData;                                                \
  InitTilingData(tilingArg, &tilingData)

#define GET_TILING_DATA(tilingData, tilingArg) \
  FlatQuantTilingData tilingData;                    \
  InitTilingData(tilingArg, &tilingData)

#endif