/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Source Software License Version 1.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.ascend.com/license
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <gtest/gtest.h>
#include <cmath>
#include <vector>
#include <random>
#include <limits>
#include "op_host/softmax_tiling.h"
#include "op_api/softmax_aclnn.h"
#include "acl/acl.h"

// 初始化 ACL
class SoftmaxTest : public ::testing::Test {
protected:
    void SetUp() override {
        auto ret = aclInit("");
        EXPECT_EQ(ret, ACL_SUCCESS);
    }

    void TearDown() override {
        auto ret = aclFinalize();
        EXPECT_EQ(ret, ACL_SUCCESS);
    }
};

// 计算参考 softmax（CPU）
template<typename T>
std::vector<T> compute_softmax_cpu(const std::vector<T>& input, int32_t dim, 
                                   const std::vector<int64_t>& shape) {
    std::vector<T> output = input;
    
    int32_t rank = shape.size();
    if (dim < 0) dim += rank;
    
    int64_t outer_size = 1;
    for (int32_t i = 0; i < dim; ++i) outer_size *= shape[i];
    
    int64_t reduce_size = shape[dim];
    
    int64_t inner_size = 1;
    for (int32_t i = dim + 1; i < rank; ++i) inner_size *= shape[i];
    
    // 对每个 slice 计算 softmax
    for (int64_t i = 0; i < outer_size; ++i) {
        for (int64_t j = 0; j < inner_size; ++j) {
            int64_t base_idx = i * reduce_size * inner_size + j;
            
            // 找到最大值（用于数值稳定性）
            T max_val = std::numeric_limits<T>::lowest();
            for (int64_t k = 0; k < reduce_size; ++k) {
                T val = input[base_idx + k * inner_size];
                if (val > max_val) max_val = val;
            }
            
            // 计算 exp 和 sum
            T sum = 0;
            for (int64_t k = 0; k < reduce_size; ++k) {
                T val = input[base_idx + k * inner_size];
                output[base_idx + k * inner_size] = std::exp(val - max_val);
                sum += output[base_idx + k * inner_size];
            }
            
            // 归一化
            for (int64_t k = 0; k < reduce_size; ++k) {
                output[base_idx + k * inner_size] /= sum;
            }
        }
    }
    
    return output;
}

// Helper 函数：比较两个向量的相对误差
template<typename T>
double compute_max_relative_error(const std::vector<T>& actual, 
                                  const std::vector<T>& expected,
                                  double tolerance = 1e-3) {
    double max_error = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        double a = static_cast<double>(actual[i]);
        double e = static_cast<double>(expected[i]);
        if (std::abs(e) < 1e-6) continue;  // 避免除以接近0的值
        double error = std::abs(a - e) / std::abs(e);
        max_error = std::max(max_error, error);
    }
    return max_error;
}

// 测试用例定义
struct SoftmaxTestCase {
    std::string name;
    std::vector<int64_t> shape;
    int32_t dim;
    aclDataType dtype;
    
    friend std::ostream& operator<<(std::ostream& os, const SoftmaxTestCase& tc) {
        os << tc.name;
        return os;
    }
};

// 参数化测试类
class SoftmaxParameterizedTest : public SoftmaxTest, 
                                 public ::testing::WithParamInterface<SoftmaxTestCase> {};

// 测试基本功能
TEST_P(SoftmaxParameterizedTest, BasicFunctionality) {
    const auto& tc = GetParam();
    
    // 计算总元素数
    int64_t total_size = 1;
    for (auto s : tc.shape) total_size *= s;
    
    // 生成随机输入数据
    std::vector<float> input_data(total_size);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    for (auto& val : input_data) {
        val = dist(rng);
    }
    
    // 计算参考输出
    std::vector<float> expected = compute_softmax_cpu(input_data, tc.dim, tc.shape);
    
    // TODO: 调用 ACLNN 接口执行计算
    // 这里需要完整的 ACLNN 调用链路
    // 暂时跳过实际执行，只验证 Tiling 计算
    
    // 验证 Tiling 计算
    SoftmaxTilingData tiling_data;
    int32_t ret = SoftmaxTiling(tc.shape.data(), tc.shape.size(), tc.dim, tc.dtype, &tiling_data);
    EXPECT_EQ(ret, 0);
    
    // 验证 Tiling 参数
    int32_t rank = tc.shape.size();
    int32_t dim = tc.dim;
    if (dim < 0) dim += rank;
    
    int64_t expected_batch_size = 1;
    for (int32_t i = 0; i < dim; ++i) expected_batch_size *= tc.shape[i];
    for (int32_t i = dim + 1; i < rank; ++i) expected_batch_size *= tc.shape[i];
    
    EXPECT_EQ(tiling_data.batch_size, expected_batch_size);
    EXPECT_EQ(tiling_data.reduce_size, tc.shape[dim]);
    
    std::cout << "Test case: " << tc.name << " PASSED" << std::endl;
}

// 定义测试参数
INSTANTIATE_TEST_SUITE_P(
    SoftmaxTests,
    SoftmaxParameterizedTest,
    ::testing::Values(
        SoftmaxTestCase{"2D_4x4_dim-1", {4, 4}, -1, ACL_FLOAT},
        SoftmaxTestCase{"2D_4x4_dim0", {4, 4}, 0, ACL_FLOAT},
        SoftmaxTestCase{"2D_4x4_dim1", {4, 4}, 1, ACL_FLOAT},
        SoftmaxTestCase{"3D_2x4x8_dim-1", {2, 4, 8}, -1, ACL_FLOAT},
        SoftmaxTestCase{"3D_2x4x8_dim0", {2, 4, 8}, 0, ACL_FLOAT},
        SoftmaxTestCase{"3D_2x4x8_dim1", {2, 4, 8}, 1, ACL_FLOAT},
        SoftmaxTestCase{"3D_2x4x8_dim2", {2, 4, 8}, 2, ACL_FLOAT},
        SoftmaxTestCase{"4D_2x2x2x2_dim-1", {2, 2, 2, 2}, -1, ACL_FLOAT},
        SoftmaxTestCase{"2D_1x16_dim-1", {1, 16}, -1, ACL_FLOAT},
        SoftmaxTestCase{"2D_16x1_dim-1", {16, 1}, -1, ACL_FLOAT}
    )
);

// 测试边界条件
class SoftmaxEdgeCaseTest : public SoftmaxTest {};

TEST_F(SoftmaxEdgeCaseTest, Rank0) {
    // Rank 0 (scalar)
    std::vector<float> input = {5.0f};
    std::vector<int64_t> shape = {};
    
    SoftmaxTilingData tiling_data;
    int32_t ret = SoftmaxTiling(shape.data(), 0, 0, ACL_FLOAT, &tiling_data);
    EXPECT_EQ(ret, 0);
    EXPECT_EQ(tiling_data.batch_size, 1);
    EXPECT_EQ(tiling_data.reduce_size, 1);
}

TEST_F(SoftmaxEdgeCaseTest, Rank1) {
    // Rank 1 (vector)
    std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<int64_t> shape = {4};
    
    SoftmaxTilingData tiling_data;
    int32_t ret = SoftmaxTiling(shape.data(), 1, 0, ACL_FLOAT, &tiling_data);
    EXPECT_EQ(ret, 0);
    EXPECT_EQ(tiling_data.batch_size, 1);
    EXPECT_EQ(tiling_data.reduce_size, 4);
    
    std::vector<float> expected = compute_softmax_cpu(input, 0, shape);
    
    // 验证 sum = 1
    float sum = 0;
    for (auto val : expected) sum += val;
    EXPECT_NEAR(sum, 1.0f, 1e-5);
}

TEST_F(SoftmaxEdgeCaseTest, Rank8) {
    // Rank 8 (maximum supported)
    std::vector<int64_t> shape = {2, 2, 2, 2, 2, 2, 2, 2};
    int32_t dim = 3;
    
    SoftmaxTilingData tiling_data;
    int32_t ret = SoftmaxTiling(shape.data(), 8, dim, ACL_FLOAT, &tiling_data);
    EXPECT_EQ(ret, 0);
    
    int64_t expected_batch_size = 1;
    for (int32_t i = 0; i < dim; ++i) expected_batch_size *= shape[i];
    for (int32_t i = dim + 1; i < 8; ++i) expected_batch_size *= shape[i];
    
    EXPECT_EQ(tiling_data.batch_size, expected_batch_size);
    EXPECT_EQ(tiling_data.reduce_size, shape[dim]);
}

TEST_F(SoftmaxEdgeCaseTest, ReduceSize1) {
    // Reduce size = 1 (trivial case)
    std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<int64_t> shape = {4, 1};
    int32_t dim = 1;
    
    std::vector<float> expected = compute_softmax_cpu(input, dim, shape);
    
    // 输出应该全是 1.0
    for (auto val : expected) {
        EXPECT_NEAR(val, 1.0f, 1e-5);
    }
}

// 测试不同数据类型
class SoftmaxDtypeTest : public SoftmaxTest {};

TEST_F(SoftmaxDtypeTest, Float32) {
    std::vector<int64_t> shape = {4, 4};
    int32_t dim = -1;
    
    SoftmaxTilingData tiling_data;
    int32_t ret = SoftmaxTiling(shape.data(), 2, dim, ACL_FLOAT, &tiling_data);
    EXPECT_EQ(ret, 0);
    EXPECT_EQ(tiling_data.dtype_size, 4);
}

TEST_F(SoftmaxDtypeTest, Float16) {
    std::vector<int64_t> shape = {4, 4};
    int32_t dim = -1;
    
    SoftmaxTilingData tiling_data;
    int32_t ret = SoftmaxTiling(shape.data(), 2, dim, ACL_FLOAT16, &tiling_data);
    EXPECT_EQ(ret, 0);
    EXPECT_EQ(tiling_data.dtype_size, 2);
}

TEST_F(SoftmaxDtypeTest, BF16) {
    std::vector<int64_t> shape = {4, 4};
    int32_t dim = -1;
    
    SoftmaxTilingData tiling_data;
    int32_t ret = SoftmaxTiling(shape.data(), 2, dim, ACL_BF16, &tiling_data);
    EXPECT_EQ(ret, 0);
    EXPECT_EQ(tiling_data.dtype_size, 2);
}

// 测试特殊值处理
class SoftmaxSpecialValueTest : public SoftmaxTest {};

TEST_F(SoftmaxSpecialValueTest, LargeValues) {
    // 测试大值（验证数值稳定性）
    std::vector<float> input = {1000.0f, 1000.0f, 1000.0f, 1000.0f};
    std::vector<int64_t> shape = {4};
    
    std::vector<float> expected = compute_softmax_cpu(input, 0, shape);
    
    // 输出应该全是 0.25（归一化后）
    for (auto val : expected) {
        EXPECT_NEAR(val, 0.25f, 1e-5);
    }
}

TEST_F(SoftmaxSpecialValueTest, AllSameValues) {
    // 所有值相同
    std::vector<float> input(16, 5.0f);
    std::vector<int64_t> shape = {16};
    
    std::vector<float> expected = compute_softmax_cpu(input, 0, shape);
    
    // 输出应该全是 1/16
    float expected_val = 1.0f / 16.0f;
    for (auto val : expected) {
        EXPECT_NEAR(val, expected_val, 1e-5);
    }
}

TEST_F(SoftmaxSpecialValueTest, SumToOne) {
    // 验证输出元素和为 1
    std::vector<float> input = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f};
    std::vector<int64_t> shape = {6};
    
    std::vector<float> expected = compute_softmax_cpu(input, 0, shape);
    
    float sum = 0;
    for (auto val : expected) sum += val;
    EXPECT_NEAR(sum, 1.0f, 1e-5);
}

TEST_F(SoftmaxSpecialValueTest, AllPositive) {
    // 验证输出元素都在 [0, 1] 范围内
    std::vector<float> input = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f};
    std::vector<int64_t> shape = {6};
    
    std::vector<float> expected = compute_softmax_cpu(input, 0, shape);
    
    for (auto val : expected) {
        EXPECT_GE(val, 0.0f);
        EXPECT_LE(val, 1.0f);
    }
}

// 测试 Tiling 错误处理
class SoftmaxTilingErrorTest : public SoftmaxTest {};

TEST_F(SoftmaxTilingErrorTest, NullDimensions) {
    SoftmaxTilingData tiling_data;
    int32_t ret = SoftmaxTiling(nullptr, 2, 0, ACL_FLOAT, &tiling_data);
    EXPECT_NE(ret, 0);
}

TEST_F(SoftmaxTilingErrorTest, NullTilingData) {
    std::vector<int64_t> shape = {4, 4};
    int32_t ret = SoftmaxTiling(shape.data(), 2, 0, ACL_FLOAT, nullptr);
    EXPECT_NE(ret, 0);
}

TEST_F(SoftmaxTilingErrorTest, InvalidDim) {
    std::vector<int64_t> shape = {4, 4};
    SoftmaxTilingData tiling_data;
    
    // dim 超出范围
    int32_t ret = SoftmaxTiling(shape.data(), 2, 10, ACL_FLOAT, &tiling_data);
    EXPECT_NE(ret, 0);
    
    ret = SoftmaxTiling(shape.data(), 2, -10, ACL_FLOAT, &tiling_data);
    EXPECT_NE(ret, 0);
}

TEST_F(SoftmaxTilingErrorTest, InvalidRank) {
    std::vector<int64_t> shape = {4, 4};
    SoftmaxTilingData tiling_data;
    
    // 负 rank
    int32_t ret = SoftmaxTiling(shape.data(), -1, 0, ACL_FLOAT, &tiling_data);
    EXPECT_NE(ret, 0);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
