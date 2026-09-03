/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software under CANN Open Software License Agreement Version 2.0.
 * You can use this software according to the terms and conditions of the License.
 * You may obtain a copy of the License at
 *     https://www.hikuniverse.com/detail/6ff973d34c794d9a9bd87d3d199ba6ec
 * This software is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * either express or implied. See the License for the specific language governing
 * permissions and limitations under the License.
 */

#ifndef FOREACH_ABS_INPLACE_TILING_DEF_H
#define FOREACH_ABS_INPLACE_TILING_DEF_H
#include <cstdint>
#include <cstring>
#ifndef __aicore__
#define __aicore__
#endif

constexpr uint16_t MAX_TENSOR_CONT = 192;
constexpr uint16_t MAX_CORE_CONT = 64;

struct ForeachCommonTilingData {
    uint64_t inputsTensorUbSize = 0;
    int64_t tensorDataCountList[192] = {0};
    uint16_t tensorStartList[64] = {0};
    uint16_t tensorEndList[64] = {0};
    int64_t tensorStartOffsetList[64] = {0};
    int64_t tensorEndOffsetList[64] = {0};
};

struct ForeachSoloTilingDataRegbase {
    uint32_t inputsTensorUbSize;
    int64_t tensorDataCountList[50];
    uint16_t tensorStartList[80];
    uint16_t tensorEndList[80];
    int64_t tensorStartOffsetList[80];
    int64_t tensorEndOffsetList[80];
};

template <typename T>
inline void InitSoloTilingData(uint8_t* tiling, T* const_data)
{
    memcpy(const_data, tiling, sizeof(T));
};

#define REGISTER_TILING_DEFAULT(tilingStruct)
#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingPointer) \
    const tilingStruct& tilingData = *reinterpret_cast<const tilingStruct*>(tilingPointer)

inline __aicore__ int32_t AlignDiv32(int32_t n) { return ((n + 31) & ~31) / 32; }

#define COPY_ARR(arrA, arrB, count)        \
    for (uint16_t i = 0; i < count; i++) { \
        arrA[i] = arrB[i];                 \
    }
#define CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer)              \
    __ubuf__ tilingStruct* tilingDataPointer = reinterpret_cast<__ubuf__ tilingStruct*>( \
        (__ubuf__ uint8_t*)(tilingPointer));
#define INIT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer) \
    CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer);
#define GET_TILING_DATA(tilingData, tilingPointer)                                                         \
    ForeachCommonTilingData tilingData;                                                                    \
    INIT_TILING_DATA(ForeachCommonTilingData, tilingDataPointer, tilingPointer);                           \
    (tilingData).inputsTensorUbSize = tilingDataPointer->inputsTensorUbSize;                               \
    COPY_ARR((tilingData).tensorDataCountList, tilingDataPointer->tensorDataCountList, 192)                \
    COPY_ARR((tilingData).tensorStartList, tilingDataPointer->tensorStartList, 64)                         \
    COPY_ARR((tilingData).tensorEndList, tilingDataPointer->tensorEndList, 64)                             \
    COPY_ARR((tilingData).tensorStartOffsetList, tilingDataPointer->tensorStartOffsetList, 64)             \
    COPY_ARR((tilingData).tensorEndOffsetList, tilingDataPointer->tensorEndOffsetList, 64)
#endif
