/*
 * Copyright (c) 2026 联通（广东）产业互联网有限公司.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"
#include "matmul_add_tiling_def.h"

class MatmulAddKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(MatmulAddKernelTest, tiling_struct_layout)
{
    optiling::MatmulAddTilingData td{};
    td.M = 128;
    td.N = 256;
    td.K = 64;
    td.has_bias = true;

    EXPECT_EQ(td.M, 128u);
    EXPECT_EQ(td.N, 256u);
    EXPECT_EQ(td.K, 64u);
    EXPECT_TRUE(td.has_bias);
}

TEST_F(MatmulAddKernelTest, tiling_no_bias)
{
    optiling::MatmulAddTilingData td{};
    td.M = 32;
    td.N = 32;
    td.K = 32;
    td.has_bias = false;

    EXPECT_EQ(td.M, 32u);
    EXPECT_FALSE(td.has_bias);
}

TEST_F(MatmulAddKernelTest, full_tiling_buffer_round_trip)
{
    optiling::MatmulAddTilingData source{};
    source.M = 128;
    source.N = 256;
    source.K = 64;
    source.has_bias = 1U;

    auto* cubeBytes =
        reinterpret_cast<std::uint8_t*>(&source.cubeTiling);
    for (std::size_t i = 0; i < sizeof(source.cubeTiling); ++i) {
        cubeBytes[i] =
            static_cast<std::uint8_t>((i * 17U + 3U) & 0xFFU);
    }

    std::array<std::uint8_t,
        sizeof(optiling::MatmulAddTilingData)> buffer{};
    std::memcpy(buffer.data(), &source, sizeof(source));

    optiling::MatmulAddTilingData decoded{};
    IMatmulAddTilingData(buffer.data(), &decoded);

    EXPECT_EQ(
        offsetof(optiling::MatmulAddTilingData, cubeTiling),
        4U * sizeof(std::uint32_t));
    EXPECT_EQ(alignof(optiling::MatmulAddTilingData), 8U);
    EXPECT_EQ(decoded.M, source.M);
    EXPECT_EQ(decoded.N, source.N);
    EXPECT_EQ(decoded.K, source.K);
    EXPECT_EQ(decoded.has_bias, source.has_bias);
    EXPECT_EQ(
        std::memcmp(
            &decoded.cubeTiling,
            &source.cubeTiling,
            sizeof(source.cubeTiling)),
        0);
}
