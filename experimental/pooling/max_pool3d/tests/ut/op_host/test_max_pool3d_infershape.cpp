/**
 * Formula-level regression cases for MaxPool3D host shape inference.
 *
 * The server repository should bind these cases to its existing gert
 * InferShapeContext test fixture.
 */
#include <cstdint>

#include <gtest/gtest.h>

namespace {
int64_t CeilDiv(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

int64_t EffectiveKernel(int64_t kernel, int64_t dilation)
{
    return (kernel - 1) * dilation + 1;
}

int64_t ValidOutput(int64_t input, int64_t kernel, int64_t stride, int64_t dilation)
{
    return (input - EffectiveKernel(kernel, dilation)) / stride + 1;
}
}  // namespace

TEST(MaxPool3dHostFormula, ValidAndSameOutputDimensions)
{
    EXPECT_EQ(ValidOutput(16, 2, 1, 1), 15);
    EXPECT_EQ(ValidOutput(16, 3, 2, 2), 6);
    EXPECT_EQ(CeilDiv(17, 2), 9);
}
