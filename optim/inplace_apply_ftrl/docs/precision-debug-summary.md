# InplaceApplyFtrl 精度问题修复总结

## 结论

Ascend 950 实现的精度问题已修复。最终 TTK 上板执行 474 条，精度通过 474 条、失败 0 条，内存越界失败 0 条。剩余 26 条因 TTK 进程超过容器 32 GiB 主机内存上限而未进入有效精度比较，动态编译和 tiling 均成功。

## 问题表现

初始验证暴露了以下问题：

1. 原 Golden 依赖 TensorFlow ApplyFtrl 的变量更新接口，不适合作为 TTK 外部插件直接调用，并且在 fp16 原始 dtype 下计算会产生中间溢出。
2. bfloat16 通用 Power 分支的近邻幂值差异与设备实现不稳定一致。
3. accum 很大、grad 很小时，accum_new 与 accum 的幂值非常接近。直接计算 new_power - power 会发生灾难性消减，随后再乘 var/lr，误差被显著放大。
4. 特殊 Inf、零增量以及 multiply_linear_by_lr 分支需要保持 IEEE 传播和 Kernel 实际 FP32 计算顺序。

典型失败为 L1_443：linear 输出精度只有 99.890263367917%。

## 根因

Kernel 的主要计算域是 FP32，但旧 Golden 在部分场景沿用输入 dtype 或不同的 Power 计算顺序，导致参考语义不一致。

通用指数分支的核心不稳定项是：

    delta_power = pow(abs(accum_new), exponent)
                - pow(abs(accum), exponent)

当两项非常接近时，各自 Power 的舍入误差会主导相减结果。标准 FTRL 分支还会将该误差除以 lr，进一步放大。

此外，若 accum + grad^2 在 FP32 中已经舍入回 accum，稳定公式必须使用实际 FP32 accumulator 差值，而不能继续使用未经舍入的 grad^2；否则应为零的 delta_power 会被错误计算为非零。

## 修复

### Golden

tests/assets/golden.py 调整为：

- 使用可直接由 TTK --plugin 加载的 NumPy Golden。
- 所有中间运算显式保持 FP32，最终三个输出转换回输入 dtype。
- 按 1 Mi 元素分块，限制临时数组峰值。
- lr_power=-0.5 使用精确 sqrt 路径，lr_power=-1 使用 identity 路径。
- 通用指数对小相对变化使用七阶二项式差值。
- 相对变化由 abs(accum_new)-abs(accum) 的有效 FP32 差值计算，保留被 FP32 舍入掉的零更新。

### Kernel

op_kernel/arch35/inplace_apply_ftrl.h 调整为：

- Power 使用高精度 DOUBLE_FLOAT_TECH 模式，输入和输出 LocalTensor 不重叠。
- sqrt 分支使用高精度模式。
- lr_power=-0.5 和 -1 保持精确快速路径。
- 通用指数的小相对变化分支使用与 Golden 相同的七阶二项式差值。
- 继续使用对齐的 UB 缓冲和尾块处理。

## 验证

- L1_443：linear 从 99.890263367917% FAIL 提升到 99.99865302177727% PASS。
- 精度边界和代表性组合：9/9 PASS。
- 最终可执行全量：474/474 PASS。
- 最低单输出精度：99.99845480298738%，高于对应 CSV 容差要求。
- float16、bfloat16、float32 均有覆盖。
- multiply_linear_by_lr 的 True/False 两条公式路径均有覆盖。
- tiling key 0、1、27、256、257、283 均有实际上板覆盖。

完整结果见 tests/reports/ttk_950_20260721/ttk-950-report.md。
