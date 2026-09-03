# NLL Loss Grad - Zero Total Weight 测试

## 问题背景

Issue #5008 报告了当 `total_weight == 0` 时（即所有目标都被 `ignore_index` 忽略），`nll_loss_grad` 算子会发生除零错误。

## 修复方案

在 `loss/nll_loss_grad/op_kernel/arch35/nll_loss_grad.h` 第 285 行除法前增加零值检查：

```cpp
if (localTotalWeight_(0) == 0) {
    return;  // 提前返回，梯度保持为 0
}
tmpOut_(0) = singleGrad_(0) / localTotalWeight_(0);
```

同时删除了两个无效的 ASSERT 语句（引用了未定义的变量 `localTotalWeight`）。

## 测试用例

### 测试脚本

`test_zero_total_weight.py` 包含两个测试场景：

1. **2D 输入测试** (`test_nll_loss_backward_zero_total_weight`)
   - 输入形状: `[batch_size, num_classes]` = `[3, 5]`
   - 目标: 所有元素设为 `ignore_index=100`
   - 结果: `total_weight = 0`

2. **4D 输入测试** (`test_nll_loss_2d_backward_zero_total_weight`)
   - 输入形状: `[batch, classes, height, width]` = `[2, 5, 3, 4]`
   - 目标形状: `[batch, height, width]`，所有元素设为 `ignore_index=100`
   - 结果: `total_weight = 0`

### 运行方式

#### 前置条件

1. 确保已安装 PyTorch 和 torch_npu
2. 有可用的 NPU 设备
3. 已编译并安装修复后的 nll_loss_grad 算子

#### 执行测试

```bash
# 进入测试目录
cd loss/nll_loss_grad/tests

# 运行测试
python3 test_zero_total_weight.py
```

### 预期结果

#### CPU (Golden Reference)

根据 PyTorch 的实现（参考 `pytorch_total_weight_analysis.md`），CPU 版本：
- **不做零值检查**，直接执行除法
- 当 `total_weight = 0` 且 `grad_output = 0` 时，结果为 `NaN`
- 或者可能返回全零梯度（取决于 PyTorch 版本）

#### NPU (修复后)

- **不会崩溃**（修复前会除零异常）
- 返回**全零梯度**（语义正确：所有目标都被忽略，无需更新梯度）
- 不产生 `NaN` 或 `Inf`

### 精度对比

测试脚本会自动对比 CPU 和 NPU 的结果：

```
Comparison Results
================================================================================
CPU gradient is all zeros: True/False
NPU gradient is all zeros: True
CPU gradient has NaN/Inf: True/False
NPU gradient has NaN/Inf: False

✓ PASS: NPU returns zero gradients (expected behavior)
```

## 与 PyTorch 的差异

| 维度 | PyTorch CPU/CUDA | Ascend NPU (修复后) |
|------|------------------|---------------------|
| 零值检查 | 无 | 有 |
| total_weight=0 时行为 | NaN/Inf（依赖 IEEE 754） | 返回 0（安全处理） |
| 崩溃风险 | 无（静默传播 NaN） | 无（提前返回） |

**说明**: Ascend NPU 的修复采用了更安全的策略，在语义上也是正确的（所有目标被忽略时，梯度应为 0）。

## 测试检查项

- [ ] NPU 执行不崩溃
- [ ] NPU 返回全零梯度
- [ ] NPU 不产生 NaN/Inf
- [ ] 与 CPU golden 结果一致（或符合预期差异）

## 相关文档

- Issue: https://gitcode.com/cann/ops-nn/issues/5008
- PR: https://gitcode.com/cann/ops-nn/pulls/9806
- PyTorch 分析: `pytorch_total_weight_analysis.md`
