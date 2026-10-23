/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file test_embedding_hash_table_import.cpp
 * \brief embedding_hash_table_import kernel ut
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

// CANN 9.2.0 cpudebug stub 仅声明 2 参数 __shfl*，arch35 simt 头（device_warp_functions_impl.h）
// 内联体存在 3 参数调用；本算子 kernel 未使用 warp shuffle，补齐声明仅为通过编译，不会被调用
template <typename T>
inline T __shfl(T var, int32_t, int32_t)
{
    return var;
}
template <typename T>
inline T __shfl_up(T var, uint32_t, int32_t)
{
    return var;
}
template <typename T>
inline T __shfl_down(T var, uint32_t, int32_t)
{
    return var;
}
template <typename T>
inline T __shfl_xor(T var, int32_t, int32_t)
{
    return var;
}

#include "simt_api/device_atomic_functions.h"

// arch35 的 __asc_simt_vf 是 ccec 侧隐式命名空间，CPU debug (host g++) 下需显式引入 kernel 用到的
// 原子接口，源码中 asc_atomic_* 的非限定调用才可解析（与 sigmoid_focal_loss_grad UT 的 shim 思路一致）
using __asc_simt_vf::asc_atomic_cas;
using __asc_simt_vf::asc_atomic_add;
using __asc_simt_vf::asc_atomic_sub;

// 经 build/tbe/ascendc 拷贝路径引入真实 kernel 入口（含 GET_TILING_DATA/TILING_KEY_IS 分支）
#include "embedding_hash_table_import/embedding_hash_table_import.cpp"

namespace {
constexpr int64_t kBucketSize = 64;
constexpr int64_t kEmbeddingDim = 4;
constexpr int64_t kBitWidth = 4; // fp32
constexpr int64_t kKeyNum = 4;
// 与 kernel 一致：AlignUpByte8(VALUE_OFFSET * 8 + embeddingDim * bitWidth) = AlignUpByte8(24 + 16) = 40
constexpr int64_t kBlockSize = 40;
constexpr int64_t kTableHandleElems = 8;
constexpr uint32_t kFp32TilingKey = 100;

// 与 common/inc/op_kernel/hashtable_common.h 中 MurmurHash3 保持一致（x86 小端内存序）
static uint32_t MurmurHash3Ref(int64_t key)
{
    const uint32_t c1 = 0xcc9e2d51;
    const uint32_t c2 = 0x1b873593;
    const int r1 = 15;
    const int r2 = 13;
    const int m = 5;
    const uint32_t n = 0xe6546b64;
    uint32_t hash = 0;
    int32_t blocks[2];
    std::memcpy(blocks, &key, sizeof(blocks));
    for (uint32_t i = 0; i < 2; ++i) {
        uint32_t k = static_cast<uint32_t>(blocks[i]);
        k *= c1;
        k = (k << r1) | (k >> (32 - r1));
        k *= c2;
        hash ^= k;
        hash = ((hash << r2) | (hash >> (32 - r2))) * m + n;
    }
    hash ^= 8;
    hash ^= hash >> 16;
    hash *= 0x85ebca6b;
    hash ^= hash >> 13;
    hash *= 0xc2b2ae35;
    hash ^= hash >> 16;
    return hash;
}

static int64_t ExpectedBucket(int64_t key)
{
    return static_cast<int64_t>(MurmurHash3Ref(key) % static_cast<uint32_t>(kBucketSize));
}

// 单 tensor 的 TensorList GM 布局（dim=1, count=1），与 ListTensorDescImpl 解码逻辑对齐
struct UtTensorListHeader {
    uint64_t dataPtrOffset;
    uint64_t dimCount; // high32: count, low32: dim
    uint64_t shape0;
    uint64_t dataPtr;
};

class EmbeddingHashTableImportKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "EmbeddingHashTableImport kernel test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "EmbeddingHashTableImport kernel test TearDown" << std::endl; }
};

// 验证 kernel 按 uint64 处理 counters：含高位取值（int64 下为负值）的计数器应原样写入桶结构
TEST_F(EmbeddingHashTableImportKernelTest, import_with_uint64_counters)
{
    const int64_t keysData[kKeyNum] = {1001, 1002, 1003, 1004};
    const uint64_t countersData[kKeyNum] = {11, 22, 0x8000000000000033ULL, 0xDEADBEEFCAFEBABEULL};
    const uint8_t flagsData[kKeyNum] = {1, 1, 1, 1};
    std::vector<float> valuesData(kKeyNum * kEmbeddingDim);
    for (int64_t i = 0; i < kKeyNum; ++i) {
        for (int64_t d = 0; d < kEmbeddingDim; ++d) {
            valuesData[i * kEmbeddingDim + d] = static_cast<float>(i * 10 + d) + 0.5f;
        }
    }

    // 预检查：各 key 初始桶互不相同，避免线性探测引入不确定性
    for (int64_t i = 0; i < kKeyNum; ++i) {
        for (int64_t j = i + 1; j < kKeyNum; ++j) {
            ASSERT_NE(ExpectedBucket(keysData[i]), ExpectedBucket(keysData[j]));
        }
    }

    int64_t* tableHandles = static_cast<int64_t*>(AscendC::GmAlloc(sizeof(int64_t)));
    int64_t* tableHandle = static_cast<int64_t*>(AscendC::GmAlloc(kTableHandleElems * sizeof(int64_t)));
    uint8_t* table = static_cast<uint8_t*>(AscendC::GmAlloc(kBucketSize * kBlockSize));
    int64_t* embeddingDims = static_cast<int64_t*>(AscendC::GmAlloc(sizeof(int64_t)));
    int64_t* bucketSizes = static_cast<int64_t*>(AscendC::GmAlloc(sizeof(int64_t)));
    int64_t* keysGm = static_cast<int64_t*>(AscendC::GmAlloc(kKeyNum * sizeof(int64_t)));
    uint64_t* countersGm = static_cast<uint64_t*>(AscendC::GmAlloc(kKeyNum * sizeof(uint64_t)));
    uint8_t* flagsGm = static_cast<uint8_t*>(AscendC::GmAlloc(kKeyNum * sizeof(uint8_t)));
    float* valuesGm = static_cast<float_t*>(AscendC::GmAlloc(valuesData.size() * sizeof(float_t)));
    auto* keysList = static_cast<UtTensorListHeader*>(AscendC::GmAlloc(sizeof(UtTensorListHeader)));
    auto* countersList = static_cast<UtTensorListHeader*>(AscendC::GmAlloc(sizeof(UtTensorListHeader)));
    auto* flagsList = static_cast<UtTensorListHeader*>(AscendC::GmAlloc(sizeof(UtTensorListHeader)));
    auto* valuesList = static_cast<UtTensorListHeader*>(AscendC::GmAlloc(sizeof(UtTensorListHeader)));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(16 * 1024 * 1024));
    auto* tilingData = static_cast<EmbeddingHashTableImportTilingData*>(
        AscendC::GmAlloc(sizeof(EmbeddingHashTableImportTilingData)));

    std::memset(table, 0, kBucketSize * kBlockSize);
    std::memset(tableHandle, 0, kTableHandleElems * sizeof(int64_t));
    tableHandle[0] = reinterpret_cast<int64_t>(table);
    tableHandles[0] = reinterpret_cast<int64_t>(tableHandle);
    embeddingDims[0] = kEmbeddingDim;
    bucketSizes[0] = kBucketSize;
    std::memcpy(keysGm, keysData, sizeof(keysData));
    std::memcpy(countersGm, countersData, sizeof(countersData));
    std::memcpy(flagsGm, flagsData, sizeof(flagsData));
    std::memcpy(valuesGm, valuesData.data(), valuesData.size() * sizeof(float_t));

    // GmAlloc 裸内存不触发默认成员初始化，四个字段均需显式赋值
    auto initList = [](UtTensorListHeader* list, uint64_t shape, uint64_t dataPtr) {
        list->dataPtrOffset = 24;
        list->dimCount = (1ULL << 32) | 1ULL;
        list->shape0 = shape;
        list->dataPtr = dataPtr;
    };
    initList(keysList, static_cast<uint64_t>(kKeyNum), reinterpret_cast<uint64_t>(keysGm));
    initList(countersList, static_cast<uint64_t>(kKeyNum), reinterpret_cast<uint64_t>(countersGm));
    initList(flagsList, static_cast<uint64_t>(kKeyNum), reinterpret_cast<uint64_t>(flagsGm));
    initList(valuesList, static_cast<uint64_t>(kKeyNum * kEmbeddingDim), reinterpret_cast<uint64_t>(valuesGm));

    tilingData->bitWidth = kBitWidth;
    tilingData->tablesCount = 1;
    tilingData->blockNum = 1;
    tilingData->coreNum = 1;

    ICPU_SET_TILING_KEY(kFp32TilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(embedding_hash_table_import, 1, reinterpret_cast<uint8_t*>(tableHandles),
                reinterpret_cast<uint8_t*>(embeddingDims), reinterpret_cast<uint8_t*>(bucketSizes),
                reinterpret_cast<uint8_t*>(keysList), reinterpret_cast<uint8_t*>(countersList),
                reinterpret_cast<uint8_t*>(flagsList), reinterpret_cast<uint8_t*>(valuesList), workspace,
                reinterpret_cast<uint8_t*>(tilingData));

    // 每个 key 落在预期桶：key/counter/value 应原样写入，标志位置位
    for (int64_t i = 0; i < kKeyNum; ++i) {
        const uint8_t* bucket = table + ExpectedBucket(keysData[i]) * kBlockSize;
        EXPECT_EQ(*reinterpret_cast<const int64_t*>(bucket), keysData[i]);
        // counters 按 uint64 原样写入桶结构（含高位取值）
        EXPECT_EQ(*reinterpret_cast<const uint64_t*>(bucket + 8), countersData[i]);
        const uint8_t flagByte = *(bucket + 23);
        EXPECT_EQ(flagByte & 0x5, 0x5);
        for (int64_t d = 0; d < kEmbeddingDim; ++d) {
            EXPECT_FLOAT_EQ(*reinterpret_cast<const float*>(bucket + 24 + d * sizeof(float)),
                            valuesData[i * kEmbeddingDim + d]);
        }
    }
    // 全部为新 key：总条目数应为 key 数
    EXPECT_EQ(tableHandle[2], kKeyNum);

    AscendC::GmFree(tableHandles);
    AscendC::GmFree(tableHandle);
    AscendC::GmFree(table);
    AscendC::GmFree(embeddingDims);
    AscendC::GmFree(bucketSizes);
    AscendC::GmFree(keysGm);
    AscendC::GmFree(countersGm);
    AscendC::GmFree(flagsGm);
    AscendC::GmFree(valuesGm);
    AscendC::GmFree(keysList);
    AscendC::GmFree(countersList);
    AscendC::GmFree(flagsList);
    AscendC::GmFree(valuesList);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingData);
}
} // namespace
