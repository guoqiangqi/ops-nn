# AdamApplyOneWithDecay Examples

本目录包含 `adam_apply_one_with_decay` 算子的示例代码，展示如何通过 aclnn 接口调用该算子。

## 文件说明

| 文件 | 说明 |
|------|------|
| `test_aclnn_adam_apply_one_with_decay.cpp` | aclnn 接口调用示例 |
| `CMakeLists.txt` | 编译配置文件 |
| `README.md` | 本说明文件 |

## 算子接口说明

### aclnn 接口

```cpp
uint32_t aclnnAdamApplyOneWithDecayGetWorkspaceSize(
    const aclTensor* input0,     // 梯度张量
    const aclTensor* input1,     // 一阶矩张量 (m)
    const aclTensor* input2,     // 二阶矩张量 (v)
    const aclTensor* input3,     // 参数张量 (param)
    const aclTensor* input4,     // 学习率 (lr), 标量
    const aclTensor* mul0_x,     // beta1, 标量
    const aclTensor* mul1_x,     // 1-beta1, 标量
    const aclTensor* mul2_x,     // 1-beta2, 标量
    const aclTensor* mul3_x,     // beta2, 标量
    const aclTensor* mul4_x,     // weight_decay, 标量
    const aclTensor* add2_y,     // epsilon, 标量
    aclTensor* output0,          // 输出0: 更新后的二阶矩 (v_new)
    aclTensor* output1,          // 输出1: 更新后的一阶矩 (m_new)
    aclTensor* output2,          // 输出2: 更新后的参数 (param_new)
    uint64_t* workspaceSize,     // [输出] 工作空间大小
    aclOpExecutor** executor     // [输出] 算子执行器
);

uint32_t aclnnAdamApplyOneWithDecay(
    void* workspaceAddr,          // 工作空间地址
    uint64_t workspaceSize,       // 工作空间大小
    aclOpExecutor* executor,      // 算子执行器
    aclrtStream stream            // ACL 流
);
```

### 输入参数说明

| 参数 | 类型 | Shape | 说明 |
|------|------|-------|------|
| input0 | aclTensor* | [N, ...] | 梯度张量 (gradient) |
| input1 | aclTensor* | [N, ...] | 一阶矩张量 (m) |
| input2 | aclTensor* | [N, ...] | 二阶矩张量 (v) |
| input3 | aclTensor* | [N, ...] | 参数张量 (param) |
| input4 | aclTensor* | [1] | 学习率 (lr) |
| mul0_x | aclTensor* | [1] | beta1 (通常为 0.9) |
| mul1_x | aclTensor* | [1] | 1 - beta1 (通常为 0.1) |
| mul2_x | aclTensor* | [1] | 1 - beta2 (通常为 0.999) |
| mul3_x | aclTensor* | [1] | beta2 (通常为 0.999) |
| mul4_x | aclTensor* | [1] | weight decay (通常为 0.0) |
| add2_y | aclTensor* | [1] | epsilon (通常为 1e-8) |

### 输出参数说明

| 参数 | 类型 | Shape | 说明 |
|------|------|-------|------|
| output0 | aclTensor* | [N, ...] | 更新后的二阶矩 (v_new) |
| output1 | aclTensor* | [N, ...] | 更新后的一阶矩 (m_new) |
| output2 | aclTensor* | [N, ...] | 更新后的参数 (param_new) |

### 支持的数据类型

- ACL_FLOAT (float32)
- ACL_FLOAT16 (float16)
- ACL_BF16 (bfloat16)

**注意：所有输入输出的数据类型必须一致。**

## 编译说明

### 前置条件

1. 已安装 CANN 开发环境
2. 已安装 CMake (>= 3.14)
3. 已安装 GCC 编译器

### 编译步骤

```bash
# 1. 进入算子目录
cd /mnt/workspace/gitCode/alfengyuan/ops-nn/experimental/optim/adam_apply_one_with_decay

# 2. 创建构建目录
mkdir -p build
cd build

# 3. 配置编译
cmake .. -DCMAKE_BUILD_TYPE=Release

# 4. 编译
make -j

# 5. 编译产物位于 build/examples/ 目录下
ls examples/
# test_aclnn_adam_apply_one_with_decay
```

## 运行说明

### 环境准备

```bash
# 设置 CANN 环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 运行示例

```bash
# 进入编译产物目录
cd build/examples

# 运行测试程序（需要 root 权限或配置好 device 权限）
sudo ./test_aclnn_adam_apply_one_with_decay
```

### 预期输出

```
=== AdamApplyOneWithDecay Results ===
Input shape: [32, 64]
Output0 (v_new) sample[0]: 0.000100
Output1 (m_new) sample[0]: 0.001000
Output2 (param_new) sample[0]: 0.499000
=== AdamApplyOneWithDecay Test Completed Successfully ===
```

## 代码说明

### 主要流程

1. **初始化 ACL 环境**
   - 调用 `aclInit` 初始化 ACL
   - 调用 `aclrtSetDevice` 设置设备
   - 调用 `aclrtCreateStream` 创建流

2. **构造输入输出张量**
   - 创建输入数据（梯度、一阶矩、二阶矩、参数等）
   - 创建标量输入（学习率、beta1、beta2 等）
   - 调用 `CreateAclTensor` 创建 aclTensor

3. **调用算子接口**
   - 调用 `aclnnAdamApplyOneWithDecayGetWorkspaceSize` 获取工作空间大小
   - 根据工作空间大小申请 device 内存
   - 调用 `aclnnAdamApplyOneWithDecay` 执行计算

4. **同步并获取结果**
   - 调用 `aclrtSynchronizeStream` 同步流
   - 将结果从 device 拷贝到 host
   - 打印输出结果

5. **释放资源**
   - 销毁 aclTensor
   - 释放 device 内存
   - 销毁流并重置设备
   - 调用 `aclFinalize` 释放 ACL 资源

### 关键代码片段

```cpp
// 创建输入张量示例
std::vector<float> input0HostData(GetShapeSize(tensorShape));
for (size_t i = 0; i < input0HostData.size(); i++) {
    input0HostData[i] = 0.01f;  // 模拟梯度值
}
ret = CreateAclTensor(input0HostData, tensorShape, &input0DeviceAddr, 
                      aclDataType::ACL_FLOAT, &input0);

// 调用算子
ret = aclnnAdamApplyOneWithDecayGetWorkspaceSize(
    input0, input1, input2, input3, input4,
    mul0_x, mul1_x, mul2_x, mul3_x, mul4_x, add2_y,
    output0, output1, output2,
    &workspaceSize, &executor);

ret = aclnnAdamApplyOneWithDecay(workspaceAddr, workspaceSize, executor, stream);
```

## 算子公式

Adam 优化算法的更新公式：

```
v_new = input0² × beta2 + input1 × (1 - beta2)
m_new = input2 × beta1 + input0 × (1 - beta1)
param_new = input3 - lr × (m_new / (√(v_new) + epsilon) + input3 × weight_decay)
```

其中：
- `input0`: 梯度 (g)
- `input1`: 二阶矩 (v)
- `input2`: 一阶矩 (m)
- `input3`: 参数 (param)
- `beta1`, `beta2`: 衰减率
- `lr`: 学习率
- `epsilon`: 数值稳定项
- `weight_decay`: 权重衰减

## 注意事项

1. 所有输入输出的数据类型必须一致
2. 标量输入（input4, mul0_x-mul4_x, add2_y）的 shape 必须为 [1]
3. 张量输入（input0-input3）必须满足广播规则
4. 运行需要配置好 NPU 设备权限
5. 确保输入数据 shape 与实际数据大小匹配

## 相关文档

- [算子设计文档](../adam_apply_one_with_decay_ascendc_design.md)
- [ACL API 文档](https://www.hiascend.com/document)
- [CANN 开发指南](https://www.hiascend.com/developer)
