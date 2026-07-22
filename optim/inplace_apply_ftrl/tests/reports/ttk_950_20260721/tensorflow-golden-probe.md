# InplaceApplyFtrl TensorFlow Golden 对照验证

验证时间：2026-07-22  
设备：Ascend950PR_9579  
TTK：ops-test-kit 3.0.0  
TensorFlow：2.21.0

## 结论

TensorFlow Golden 可以正确接入 TTK，也能覆盖 `lr_power=-0.5` 和 `lr_power=-1` 的精确快速路径；但不适合作为当前 Ascend 950 实现所有指数范围的唯一 Golden。

根因不是 FTRL 数学公式不同，而是通用指数路径需要计算两个非常接近的幂值之差：

```text
delta_power = |accum + grad^2|^(-lr_power) - |accum|^(-lr_power)
linear_new  = linear + grad - delta_power * var / lr
```

TensorFlow 与 Ascend C `Power` 使用不同的幂函数实现和舍入顺序。两个独立舍入的近值直接相减会丢失有效位，随后又被 `var/lr` 放大。生产 Kernel 与 NumPy Golden 对小相对更新改用基于有效 FP32 accumulator 增量的七阶二项式差值，避免这类后端相关的灾难性消减。

## TensorFlow 插件接入

诊断插件：`tests/assets/golden_tensorflow_probe.py`

- 通过 `__golden__['kernel']['inplace_apply_ftrl']` 注册给 TTK。
- 将 TTK 提供的 NumPy 输入显式提升到 FP32。
- 使用三个 `tf.Variable` 调用有状态的 `tf.raw_ops.ResourceApplyFtrl`。
- 调用结束后读取并返回 `var`、`accum`、`linear` 三个被原地更新的张量。
- 最后转换回输入 dtype，保证与算子输出 dtype 一致。

TTK 日志确认外部插件被成功加载，因此下述失败不是插件未生效或返回值接口错误。

## 固定指数代表用例

选择 float32、float16、bfloat16 三种 dtype，并覆盖 `lr_power=-0.5` 与 `lr_power=-1`：

| 用例 | dtype | lr_power | 三路输出精度 | 状态 |
| --- | --- | ---: | --- | --- |
| L1_013 | float32 | -1 | 100%、100%、100% | PASS |
| L1_016 | float32 | -0.5 | 100%、100%、100% | PASS |
| L1_001 | bfloat16 | -0.5 | 100%、100%、100% | PASS |
| L1_028 | float16 | -0.5 | 100%、100%、100% | PASS |
| L1_018 | bfloat16 | -1 | 100%、100%、100% | PASS |
| L1_057 | float16 | -1 | 100%、100%、100% | PASS |

结果：6/6 PASS。结果文件为 `ttk_tensorflow_probe_common_6.csv`。

## 通用指数敏感用例 L1_443

本次 seed=42 dump 中，bfloat16 标量实际值为：

- `lr=0.00099945068359375`
- `l1=0.0498046875`
- `l2=0.10009765625`
- `lr_power=-0.30859375`，即幂指数 `p=0.30859375`
- 主张量元素数：2,375,688

TensorFlow Golden 的真实 TTK 结果：

| 输出 | NPU 对 TensorFlow 精度 | 超容差元素数 | NPU 对稳定 NumPy 精度 | 超容差元素数 |
| --- | ---: | ---: | ---: | ---: |
| var | 99.99995790693053% | 1 | 99.99983162772216% | 4 |
| accum | 100% | 0 | 100% | 0 |
| linear | 99.39461747502197% | 14,382 | 99.99865302177727% | 32 |

TensorFlow 比对状态为 `PRECISION_STATUS: FAIL`；生产稳定 NumPy Golden 比对状态为 PASS。

dump 进一步显示：

- `accum_new` 在 TensorFlow、稳定 NumPy 和 NPU 三者之间完全一致，问题不在输入生成或累加步骤。
- 直接幂差与稳定幂差在 2,064,470 个元素上不同，占 86.899879%。
- 其中 1,852 个元素的直接幂差已经舍入为 0，而稳定幂差仍为非零。
- 幂差实现之间的最大绝对差为 `1.1384487e-05`。
- `1/lr=1000.5496`，会在 `linear_new` 中显著放大上述微小偏差。
- 单纯换成 NumPy 的直接 `np.power` 也不能消除问题，其 `linear` 对 NPU 只有 99.544216%：关键是稳定计算近值幂差，而不是选择某个框架名称。

结果文件：

- `ttk_tensorflow_probe_l1_443.csv`
- `ttk_tensorflow_probe_l1_443_dump.csv`
- `tf_probe_dump_l1_443/`，保存输入、NPU 输出、TensorFlow Golden 和 tiling 数据

## 为什么原 TensorFlow Golden 容易失败

除上述通用指数数值差异外，TensorFlow FTRL 还有两个接入约束：

1. `ApplyFtrl`/`ResourceApplyFtrl` 是有状态更新算子，调用本身不直接返回三个结果。TTK 插件必须创建可变资源，执行更新，再分别读取三个资源；直接把调用返回值当 Golden 输出会得到错误接口形态。
2. fp16/bfloat16 输入必须先提升到 FP32。直接以原 dtype 执行 TensorFlow FTRL，会使用与当前 Kernel“FP32 中间计算、最终降精度”不同的计算域。

因此，TensorFlow 适合用作公式与精确快速路径的交叉验证；当前生产 Golden 仍应保留分块 NumPy FP32 实现及稳定幂差算法，以匹配 Ascend 950 Kernel 的实际数值语义。
