#include "median_host.h"
#include <algorithm>
#include <vector>

// Host 端中值计算实现（CPU 参考实现）
void MedianHost(const float* input, float* output, int64_t num_elements)
{
    if (input == nullptr || output == nullptr || num_elements <= 0) {
        return;
    }

    // 拷贝数据到临时数组
    std::vector<float> temp(input, input + num_elements);

    // 排序
    std::sort(temp.begin(), temp.end());

    // 取中值
    int mid = num_elements / 2;
    if (num_elements % 2 == 1) {
        *output = temp[mid];
    } else {
        *output = (temp[mid - 1] + temp[mid]) / 2.0f;
    }
}