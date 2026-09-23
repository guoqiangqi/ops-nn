# INTrainingUpdateGradGammaBeta 测试基准

`golden.py` 是 Kernel/GEIR 共用 TestSpec，注册名为
`in_training_update_grad_gamma_beta`。CPU Golden 返回两路独立的
`sum(axis=0, keepdims=True)`。

## 高精度真值

- CPU 使用 FP64 累加并返回 FP64，保留 TTK Promote 传入的 FP64 输入。
- 病态抵消的有限列使用 `math.fsum` 补算，避免普通 FP64 归约丢失小量。
- 不复制 NPU 的补偿策略、切分或归约树，不使用 NPU 输出生成真值。
- `N=0` 返回零；非归约维为空时输出为空；NaN/Inf 按求和语义传播。
- 算子输出仍为 FP32。CPU Golden 返回的 FP64 真值与算子输出类型是两个概念。
  超出 FP32 范围的真值交给 TTK 输出归一化处理；当前 Ascend 950 的 TTK
  INF/NAN 模式按输出类型范围映射为对应符号的 Inf。不添加自定义比较钩子。

默认判据为官方 `stat_rel_err`，两个 FP32 输出均使用 `threshold=1e-4`。
该判据不自动开启 Promote，但本 Golden 在普通模式也使用 FP64。
显式 `--compare=cross_check` 时，TTK 启用高精度 Golden 和第三方比较。

## 第三方参考

`_TorchReference` 在输入所在设备调用两次原生 `torch.sum(dim=0, keepdim=True)`，
保留输入 dtype；正常竞品输入为 FP32。没有 FP64 强制升精度、Decimal/CPU 回退或
数据回传。它是两个原生 API 的组合，不宣称存在对应的 fused 单接口。

竞品在极端抵消场景下可能不同于 CPU 高精度真值。这是需要记录的实际竞品行为，
不能通过在竞品侧复制 NPU 补偿逻辑来消除。三方精度与性能都需重新绑定此版本；
历史 FP64/Decimal 参考的结果不能标记为本版本结果。

## 使用与验证边界

- 用 `--plugin` 显式指向本文件，避免装载其他历史 Golden。
- CSV 中的特殊用例名驱动 `customize_inputs`；复用这些名称时必须保留其原始 shape。
- 所有 TTK 执行显式使用 `--pc=1`。三方精度需显式配置可用的 Torch provider；性能
  采集独立安排，并使用相同原生第三方语义。
- `tests/ut/test_golden.py` 为 CPU 数值测试，包含 Fraction 独立参考、Promote、
  强抵消、空输入、非有限值和原生参考检查。CPU 通过不代表 NPU/GPU 验证完成。
