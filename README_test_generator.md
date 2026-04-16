# DeformableConv2dBackward Python测试用例生成器使用说明

## 概述

这个Python脚本基于C++测试文件 `test_aclnn_deformable_conv2d_backward.cpp` 生成对应的Python版本测试用例。

## 生成的文件

1. **test_deformable_conv2d_backward_generator.py** - 测试用例生成器主程序
2. **test_deformable_conv2d_backward.py** - 生成的可执行测试脚本
3. **test_summary.txt** - 测试用例摘要文档
4. **test_cases.json** - 测试用例JSON格式数据

## 使用方法

### 1. 运行生成器

```bash
python test_deformable_conv2d_backward_generator.py
```

这会生成所有测试用例配置和相应的测试代码。

### 2. 运行生成的测试

```bash
python test_deformable_conv2d_backward.py
```

## 测试用例分类

### 基础测试用例（数据类型）

1. **test_DeformableConv2dBackward_FP16**
   - 数据类型: FLOAT16
   - 输入形状: [1, 64, 128, 128]
   - 输出通道: 64
   - Kernel: 3x3

2. **test_DeformableConv2dBackward_FP32**
   - 数据类型: FLOAT32
   - 输入形状: [2, 32, 64, 64]
   - 输出通道: 64
   - Kernel: 3x3

3. **test_DeformableConv2dBackward_BF16**
   - 数据类型: BFLOAT16
   - 输入形状: [1, 64, 64, 64]
   - 输出通道: 64
   - Kernel: 3x3

### 分组测试用例

4. **test_DeformableConv2dBackward_groups**
   - Groups: 4
   - Deformable: Groups: 1
   - 输入形状: [1, 64, 32, 32]

5. **test_DeformableConv2dBackward_deformable_groups**
   - Groups: 1
   - Deformable: Groups: 2
   - 输入形状: [1, 32, 32, 32]

### Stride和Dilation测试用例

6. **test_DeformableConv2dBackward_stride2**
   - Stride: [1, 1, 2, 2]
   - 输入形状: [1, 32, 64, 64]

7. **test_DeformableConv2dBackward_dilation2**
   - Dilation: [1, 1, 2, 2]
   - Padding: [2, 2, 2, 2]
   - 输入形状: [1, 32, 64, 64]

8. **test_DeformableConv2dBackward_stride4**
   - Stride: [1, 1, 4, 4]
   - 输入形状: [1, 32, 64, 64]

9. **test_DeformableConv2dBackward_dilation3**
   - Dilation: [1, 1, 3, 3]
   - Padding: [3, 3, 3, 3]
   - 输入形状: [1, 32, 64, 64]

### Kernel尺寸测试用例

10. **test_DeformableConv2dBackward_kernel5x5**
   - Kernel: 5x5
   - Padding: [2, 2, 2, 2]
   - 输入形状: [1, 32, 32, 32]

11. **test_DeformableConv2dBackward_kernel7x7**
   - Kernel: 7x7
   - Padding: [3, 3, 3, 3]
   - 输入形状: [1, 32, 32, 32]

## 测试用例配置说明

### 形状计算公式

```python
# 输出特征图尺寸计算
outH = (inH + padding[0] + padding[1] - (K_H - 1) * dilation[2] + 1) // stride[2] + 1
outW = (inW + padding[2] + padding[3] - (K_W - 1) * dilation[3] + 1) // stride[3] + 1

# Offset相关形状计算
offsetOutC = outH * K_H
offsetOutW = outW * K_W
offsetC = (3 if modulated else 2) * deformableGroups * K_H * K_W
```

### 张量形状对应关系

| 张量 | 形状公式 | 说明 |
|-------|----------|------|
| input | [N, inC, inH, inW] | 前向传播输入 |
| grad_output | [N, outC, outH, outW] | 输出梯度 |
| offset_out | [N, inC, offsetOutC, offsetOutW] | 偏移量输出 |
| weight | [outC, inC/groups, K_H, K_W] | 卷积核权重 |
| offset | [N, offsetC, outH, outW] | 偏移量 |
| grad_input | [N, inC, inH, inW] | 输入梯度 |
| grad_weight | [outC, inC/groups, K_H, K_W] | 权重梯度 |
| grad_bias | [outC] | 偏置梯度 |
| grad_offset | [N, offsetC, outH, outW] | 偏移量梯度 |

## 与C++测试的对应关系

| C++测试用例 | Python测试用例 | 对应关系 |
|------------|----------------|----------|
| test_DeformableConv2dBackward_FP16 | test_DeformableConv2dBackward_FP16 | 完全对应 |
| test_DeformableConv2dBackward_FP32 | test_DeformableConv2dBackward_FP32 | 完全对应 |
| test_DeformableConv2dBackward_BF16 | test_DeformableConv2dBackward_BF16 | 完全对应 |
| test_DeformableConv2dBackward_groups | test_DeformableConv2dBackward_groups | 完全对应 |
| test_DeformableConv2dBackward_deformable_groups | test_DeformableConv2dBackward_deformable_groups | 完全对应 |
| test_DeformableConv2dBackward_stride2 | test_DeformableConv2dBackward_stride2 | 完全对应 |
| test_DeformableConv2dBackward_dilation2 | test_DeformableConv2dBackward_dilation2 | 完全对应 |
| test_DeformableConv2dBackward_stride4 | test_DeformableConv2dBackward_stride4 | 完全对应 |
| test_DeformableConv2dBackward_dilation3 | test_DeformableConv2dBackward_dilation3 | 完全对应 |
| test_DeformableConv2dBackward_kernel5x5 | test_DeformableConv2dBackward_kernel5x5 | 完全对应 |
| test_DeformableConv2dBackward_kernel7x7 | test_DeformableConv2dBackward_kernel7x7 | 完全对应 |

## 代码结构说明

### TestCaseConfig类

```python
@dataclass
class TestCaseConfig:
    name: str              # 测试用例名称
    N: int                 # Batch size
    inC: int              # 输入通道数
    inH: int              # 输入高度
    inW: int              # 输入宽度
    outC: int             # 输出通道数
    K_H: int              # Kernel高度
    K_W: int              # Kernel宽度
    groups: int           # 分组数
    deformableGroups: int  # 可变形分组数
    modulated: bool       # 是否调制
    stride: List[int]      # 步长
    padding: List[int]     # 填充
    dilation: List[int]    # 膨胀系数
    data_type: str        # 数据类型
    expected_status: int    # 期望状态码
```

### DeformableConv2dBackwardTestCaseGenerator类

主要方法：
- `generate_basic_test_cases()` - 生成基础数据类型测试用例
- `generate_group_test_cases()` - 生成分组相关测试用例
- `generate_stride_dilation_test_cases()` - 生成步长和膨胀测试用例
- `generate_kernel_size_test_cases()` - 生成核尺寸测试用例
- `get_test_case_shapes()` - 计算测试用例的所有张量形状
- `generate_python_test_code()` - 生成Python测试代码
- `generate_test_summary()` - 生成测试摘要

## 扩展测试用例

如需添加新的测试用例，可以：

1. 在生成器类中添加新的生成方法
2. 在 `generate_all_test_cases()` 中调用新方法
3. 运行生成器重新生成测试代码

示例：

```python
def generate_custom_test_case(self):
    """生成自定义测试用例"""
    self.add_test_case(TestCaseConfig(
        name="test_DeformableConv2dBackward_custom",
    N=1, inC=128, inH=256, inW=256,
        outC=256, K_H=3, K_W=3,
        groups=1, deformableGroups=1, modulated=True,
        stride=[1, 1, 1, 1],
        padding=[1, 1, 1, 1],
        dilation=[1, 1, 1, 1],
        data_type="float16"
    ))
```

## 注意事项

1. **数据类型映射**: Python中使用 `np.float16` 和 `np.float32`，对应C++的 `ACL_FLOAT16` 和 `ACL_FLOAT`
2. **形状计算**: Python中的整数除法使用 `//` 运算符
3. **期望状态**: 成功测试用例的 `expected_status = 0`，失败测试用例的 `expected_status = 161002` (ACLNN_ERR_PARAM_INVALID)
4. **Modulated参数**: 当前仅支持 `modulated = True`

## 测试覆盖范围

- ✅ 三种数据类型 (FP16, FP32, BF16)
- ✅ 分组卷积 (groups > 1)
- ✅ 可变形分组 (deformableGroups > 1)
- ✅ 不同步长 (stride = 1, 2, 4)
- ✅ 不同膨胀系数 (dilation = 1, 2, 3)
- ✅ 不同核尺寸 (kernel = 3x3, 5x5, 7x7)
- ✅ 不同填充 (padding = 1, 2, 3)
- ✅ 不同输入尺寸 (32x32, 64x64, 128x128)
- ✅ 不同批大小 (N = 1, 2)

## 总结

这个Python测试用例生成器完全对应C++测试文件的结构和逻辑，提供了：
- 11个完整的测试用例
- 自动化的形状计算
- 清晰的测试分类
- 易于扩展的架构
- JSON格式的测试数据导出

可以直接用于Python环境的CANN算子测试。