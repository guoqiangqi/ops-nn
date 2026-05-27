[
  {
    "op": "Median",
    "language": "cpp",
    "input_desc": [
      {
        "name": "x",
        "param_type": "required",
        "format": ["ND"],
        "type": ["float32"]
      }
    ],
    "output_desc": [
      {
        "name": "y",
        "param_type": "required",
        "format": ["ND"],
        "type": ["float32"]
      }
    ]
  }
]
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"

namespace optiling {

// 固定使用单核执行（数据量小，无需多核切分）
const uint32_t BLOCK_DIM = 1;

/**
 * @brief 算子 Tiling 函数：推导输出 shape，并将输入元素个数传递给 kernel
 * @param context 上下文指针，包含输入输出张量及属性
 * @return ge::GRAPH_SUCCESS 成功，否则失败
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    // 获取第一个输入张量
    const gert::Tensor* x = context->GetInput(0);
    const gert::Shape& shape = x->GetShape();
    // 计算输入的总元素个数
    int64_t totalElements = shape.GetShapeSize();

    if (totalElements <= 0) {
        return ge::GRAPH_FAILED;   // 非法输入
    }

    // 将 totalElements 填入 tiling 数据区，供 kernel 侧使用
    uint32_t* tiling_data = reinterpret_cast<uint32_t*>(context->GetTilingData());
    tiling_data[0] = static_cast<uint32_t>(totalElements);
    context->SetTilingData(tiling_data, sizeof(uint32_t));

    // 设置输出 y 的 shape 为标量（长度为1）
    gert::Tensor* y = context->GetOutput(0);
    gert::Shape& outShape = y->GetShape();
    outShape.SetDimNum(1);
    outShape.SetDim(0, 1);

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 将 TilingFunc 适配为 CANN 要求的 InferFunc 接口
static ge::graphStatus GenerateTiling(gert::TilingContext* context) {
    return optiling::TilingFunc(context);
}

// 注册算子 Infer 函数和算子本身
IMPLEMT_COMMON_INFERFUNC(MedianInfer, GenerateTiling)
IMPLEMT_INFERFUNC(Median, MedianInfer)
COMMON_INFER_FUNC_REG(Median, MedianInfer)
}  // namespace ge
#include "kernel_operator.h"

namespace AscendC {

/**
 * @brief Median 算子核函数类
 * 功能：对输入数组 x 排序后计算中位数，结果写回 y
 * 注意：此实现假设输入数据能全部放入本地内存；真实场景需分块归并
 */
class KernelMedian {
public:
    /**
     * @brief 初始化：保存 GM 地址和元素总数，分配本地内存
     * @param x_gm   输入张量 GM 地址
     * @param y_gm   输出标量 GM 地址
     * @param totalElements 输入元素个数
     */
    __aicore__ inline void Init(GM_ADDR x_gm, GM_ADDR y_gm, uint32_t totalElements) {
        this->x_gm = x_gm;
        this->y_gm = y_gm;
        this->totalElements = totalElements;

        // 实际开发中应根据硬件 L1 缓存大小动态分配，此处简化
        // 若 totalElements 过大应分块处理，本示例直接返回0作为错误标记
    }

    /**
     * @brief 主处理流程：搬运数据 -> 排序 -> 计算中位数 -> 写回
     */
    __aicore__ inline void Process() {
        const uint32_t MAX_SIZE = 1024 * 1024;  // 安全上限，可根据硬件调整
        if (totalElements > MAX_SIZE) {
            // 数据量超出处理能力，写回 0.0 并返回（生产代码应分块）
            float zero = 0.0f;
            AscendC::DataCopy(y_gm, &zero, sizeof(float));
            return;
        }

        // 1. 从 Global Memory 搬运输入数据到 Local Memory
        float* local_data = static_cast<float*>(AscendC::GetLocalMemory(totalElements * sizeof(float)));
        AscendC::DataCopy(local_data, x_gm, totalElements * sizeof(float));

        // 2. 选择排序（升序）—— 仅用于演示中位数计算，性能低，实际应改用快速选择或并行排序
        for (uint32_t i = 0; i < totalElements - 1; i++) {
            uint32_t min_idx = i;
            for (uint32_t j = i + 1; j < totalElements; j++) {
                if (local_data[j] < local_data[min_idx]) {
                    min_idx = j;
                }
            }
            if (min_idx != i) {
                float temp = local_data[i];
                local_data[i] = local_data[min_idx];
                local_data[min_idx] = temp;
            }
        }

        // 3. 计算中位数
        float median = 0.0f;
        if (totalElements % 2 == 1) {
            median = local_data[totalElements / 2];          // 奇数个，取中间
        } else {
            uint32_t mid = totalElements / 2;
            median = (local_data[mid - 1] + local_data[mid]) * 0.5f;  // 偶数个，取平均
        }

        // 4. 将结果写回 Global Memory
        AscendC::DataCopy(y_gm, &median, sizeof(float));
    }

private:
    GM_ADDR x_gm = nullptr;
    GM_ADDR y_gm = nullptr;
    uint32_t totalElements = 0;
};

/**
 * @brief 核函数入口，由 NPU 调用
 * @param x     输入 GM 地址
 * @param y     输出 GM 地址
 * @param tiling Tiling 数据区，包含 totalElements
 */
extern "C" __global__ __aicore__ void median(GM_ADDR x, GM_ADDR y, AscendC::TilingData* tiling) {
    KernelMedian op;
    // 从 tiling 数据区取出元素个数（Host 侧 TilingFunc 写入）
    uint32_t totalElements = *reinterpret_cast<uint32_t*>(tiling->GetData());
    op.Init(x, y, totalElements);
    op.Process();
}

}  // namespace AscendC
# 最低 CMake 版本要求
cmake_minimum_required(VERSION 3.16)
project(Median)   # 项目名称

# C++ 标准和优化选项
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17 -O2 -D__BOARD_ASCENDC__")

# CANN 安装路径（根据环境修改）
set(CANN_HOME /usr/local/Ascend/ascend-toolkit/latest)
include_directories(${CANN_HOME}/include ${CANN_HOME}/include/aclnn)

# 源文件列表
set(HOST_SRC op_host/median.cpp)
set(KERNEL_SRC op_kernel/median.cpp)

# 编译 Host 侧动态库（算子注册与 Tiling）
add_library(cust_median SHARED ${HOST_SRC})
target_link_libraries(cust_median ${CANN_HOME}/lib64/libascendcl.so)

# 编译 Kernel 侧动态库（核函数）
add_library(cust_median_kernel SHARED ${KERNEL_SRC})
target_compile_options(cust_median_kernel PRIVATE -D__BOARD_ASCENDC__)
import numpy as np

# CPU 参考实现：排序后取中位数
def median_cpu(arr):
    s = np.sort(arr)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    else:
        return (s[n // 2 - 1] + s[n // 2]) / 2.0

# 测试样例
data = np.array([3.2, 1.5, 4.8, 2.1, 5.0], dtype=np.float32)
print("CPU median:", median_cpu(data))

# 后续加载 libcust_median.so 并调用 NPU 版本对比