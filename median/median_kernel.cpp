#include "common/util/launch_kernel.h"
#include "common/util/tensor.h"

namespace ops {
template <typename T>
void MedianKernel(
    const T* input, T* output, int64_t* indices, const int64_t* input_shape, int64_t dim, int64_t input_numel,
    int64_t keepdim, void* stream)
{
    // 这里后续写中位数计算核心代码
}

// 显式实例化
template void MedianKernel<float>(const float*, float*, int64_t*, const int64_t*, int64_t, int64_t, int64_t, void*);
} // namespace ops