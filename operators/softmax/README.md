# Softmax 算子实现

## 概述

基于 Ascend C 的 Softmax 算子实现，支持 Ascend950PR (arch35) 架构。

## 项目结构

```
softmax/
├── op_host/                    # Host 侧实现
│   ├── softmax_tiling_data.h  # Tiling 数据结构定义
│   └── softmax_tiling.cpp     # Tiling 计算函数
├── op_kernel/                  # Kernel 侧实现
│   └── arch35/
│       ├── softmax_kernel.h   # Kernel 头文件
│       └── softmax_kernel.cpp # Kernel 实现
├── op_api/                     # ACLNN 接口实现
│   ├── softmax_aclnn.h        # ACLNN 头文件
│   └── softmax_aclnn.cpp      # ACLNN 实现
├── tests/                      # 测试代码
│   └── ut/
│       ├── CMakeLists.txt     # 测试构建配置
│       └── test_softmax.cpp   # 单元测试
├── CMakeLists.txt              # 主构建配置
├── build.sh                    # 构建脚本
└── run_test.sh                 # 测试运行脚本
```

## 功能特性

### 支持的输入
- **数据类型**: float32, float16, bfloat16
- **维度范围**: 1-8 维
- **归一化维度**: 任意维度（支持负数索引）

### 核心算法
1. **Max-shift 数值稳定性**: `y = exp(x - max(x)) / sum(exp(x - max(x)))`
2. **流式处理**: 当 reduce_size > UB 容量时分块处理
3. **双缓冲**: 优化内存访问性能
4. **多核并行**: 在 outer_size 维度进行核间并行

### 性能优化
- Double buffering 减少数据搬运延迟
- 向量化 ReduceMax/ReduceSum 计算
- 使用硬件加速 Exp 指令
- Mul 替代 Div 提高性能

## 构建

### 环境要求
- Ascend CANN Toolkit 9.1.0 或更高版本
- CMake 3.16 或更高版本
- G++ 7.3.1 或更高版本
- GTest (用于单元测试)

### 构建步骤

```bash
# 1. 克隆项目
cd /path/to/operators/softmax

# 2. 构建项目
./build.sh --release --test

# 或者使用 debug 模式
./build.sh --debug --test

# 清理后重新构建
./build.sh --clean --release --test
```

### 构建选项
- `--clean`: 清理构建目录后重新构建
- `--debug`: 使用 Debug 模式构建
- `--release`: 使用 Release 模式构建 (默认)
- `--test`: 构建测试 (默认启用)
- `--no-test`: 不构建测试

## 测试

### 运行测试

```bash
# 运行所有测试
./run_test.sh --all

# 只运行单元测试
./run_test.sh --ut

# 按模式过滤测试
./run_test.sh --all --filter "SoftmaxEdgeCaseTest.*"
```

### 测试覆盖

#### 单元测试 (20+ 测试用例)
- **基本功能**: 2D/3D/4D 张量
- **边界条件**: Rank 0/1/8, Reduce size = 1
- **数据类型**: Float32/Float16/BFloat16
- **数值稳定性**: 大值、相同值、求和验证
- **错误处理**: 非法输入、越界维度

#### 系统集成测试 (L0/L1/L2)
- **L0**: 核心场景测试 (10 个用例)
- **L1**: 完整功能测试 (50+ 个用例)
- **L2**: 边界和极端场景 (20+ 个用例)

### 精度要求
- **Float32**: MERE ≤ 2^-13, MARE ≤ 10 × 2^-13
- **Float16**: MERE ≤ 2^-10, MARE ≤ 10 × 2^-10
- **BF16**: MERE ≤ 2^-7, MARE ≤ 10 × 2^-7

## 技术细节

### 内存布局
- **Global Memory (GM)**: 248 KB (UB 容量)
- **Unified Buffer (UB)**: 248 KB
- **Block Size**: 
  - FP32: 4096 个元素
  - FP16/BF16: 8192 个元素

### 并行策略
- **核间并行**: outer_size 维度
- **核内串行**: reduce_size 维度
- **核数**: 动态分配，最多 48 核

### 工作区
- 工作区大小: 128 字节 (用于存储 TilingData)
- 无需额外中间缓冲区

## API 使用

### ACLNN 接口

```c
// 获取工作区大小
aclnnStatus aclnnSoftmaxGetWorkspaceSize(
    const aclTensor* self_desc,
    int64_t dim,
    aclTensor* out_desc,
    uint64_t* workspace_size,
    aclOpExecutor** executor);

// 执行 Softmax
aclnnStatus aclnnSoftmax(
    void* workspace,
    uint64_t workspace_size,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### 使用示例

```cpp
#include "op_api/softmax_aclnn.h"

// 1. 创建输入输出张量
aclTensor* self = aclCreateTensor(shape, rank, ACL_FLOAT, data_ptr);
aclTensor* out = aclCreateTensor(shape, rank, ACL_FLOAT, out_ptr);

// 2. 获取工作区大小
uint64_t workspace_size;
aclOpExecutor* executor;
aclnnSoftmaxGetWorkspaceSize(self, -1, out, &workspace_size, &executor);

// 3. 分配工作区
void* workspace = nullptr;
if (workspace_size > 0) {
    workspace = malloc(workspace_size);
}

// 4. 执行计算
aclnnSoftmax(workspace, workspace_size, executor, stream);

// 5. 清理
free(workspace);
aclDestroyExecutor(executor);
aclDestroyTensor(self);
aclDestroyTensor(out);
```

## 开发计划

### Phase 1: 基础功能实现 (已完成)
- ✅ Tiling 计算函数
- ✅ Kernel Init/Process
- ✅ ACLNN 接口
- ✅ 构建系统
- ✅ 单元测试框架

### Phase 2: 完整功能实现 (进行中)
- ✅ Host Tiling 实现
- ✅ Kernel 实现 (arch35)
- ✅ ACLNN 接口实现
- ✅ CMakeLists.txt 配置
- ✅ 单元测试 (20+ 用例)
- ⏳ 系统集成测试 (L0/L1/L2)
- ⏳ 性能优化和调优
- ⏳ 文档和示例

## 已知问题和限制

1. **Rank > 8**: 不支持超过 8 维的输入
2. **Permute**: 当 dim ≠ rank-1 时需要额外的 Permute 操作（后续优化）
3. **空张量**: Rank=0 的空张量处理需要特殊逻辑

## 性能基准

### 预期性能 (基于设计)
- **ReduceMax/ReduceSum**: 25% 计算时间
- **Exp**: 25% 计算时间
- **Sub/Mul**: 20% 计算时间
- **DataCopy**: 30% 计算时间

### 优化效果 (预期)
- Double buffering: 15-20% 性能提升
- 向量化: 10-15% 性能提升
- 硬件加速: 20-30% 性能提升
- 数据对齐: 5-10% 性能提升

## 参考资料

- [Ascend C 编程指南](https://www.hiascend.com/document)
- [ACLNN 接口文档](https://www.hiascend.com/document)
- [Softmax 算法详解](https://en.wikipedia.org/wiki/Softmax_function)

## 许可证

CANN Open Source Software License Version 1.0

## 联系

如有问题或建议，请联系开发团队。
