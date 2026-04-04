# SoftplusV2 Threshold Probe - 验证结果

**状态**: PASSED

## 基本信息

| 项目 | 内容 |
|------|------|
| Task Name | threshold_probe |
| TilingKey | TilingKey_0 (FP32直算) |
| Dtype | fp32 |
| Memory Strategy | 5 buffer + cmpMask (inQueue(2) + outQueue(2) + tmpBuf(1) + cmpMask) |
| Shape | [1024] |
| beta | 1.0 |
| threshold | 10.0 (非默认值) |

## 验证目标

验证 threshold 非默认值时分支切换正确性。当 threshold=10.0 时，更多元素走线性分支 y=x。

## 验证结果

| 指标 | 结果 |
|------|------|
| 编译 | PASSED |
| NPU 运行 | PASSED |
| 精度验证 | PASSED |
| Max abs diff | 9.536743e-07 |
| Mean abs diff | 5.121365e-09 |
| 精度标准 | atol=0.0001, rtol=0.0001 |

## 分支覆盖

| 分支 | 条件 | 元素数 | 占比 | Max diff vs golden |
|------|------|--------|------|-------------------|
| Softplus | beta*x <= 10.0 | 511 | 49.9% | 9.536743e-07 |
| Linear (y=x) | beta*x > 10.0 | 513 | 50.1% | 0.000000e+00 |

## 关键发现

1. **threshold 分支切换正确**：线性分支 (beta*x > threshold) 输出与 x 完全一致 (max diff = 0)，softplus 分支精度在 1e-6 级别，远优于要求的 1e-4。
2. **Compare + Select 逻辑正确**：使用 Duplicate + 两 tensor Compare（与迭代一穿刺发现一致），Select VSEL_TENSOR_TENSOR_MODE 正确选择分支。
3. **非默认 threshold 无影响**：threshold=10.0 与默认 threshold=20.0 使用相同的计算逻辑，仅分支比例不同，计算精度一致。

## 复用建议

- 穿刺代码直接验证了主线 FP32 路径在非默认 threshold 下的正确性
- 无需对主线代码做任何修改，threshold 参数通过 TilingData 传入，Kernel 逻辑通用
- 迭代三全量覆盖时可直接使用不同 threshold 值作为 ST 测试参数
