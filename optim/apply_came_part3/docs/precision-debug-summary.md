# ApplyCamePart3 精度调试总结

## 本次调试信息

- 算子：`ApplyCamePart3` arch35/A5
- 日期：2026-08-25
- 问题：FP32/BF16 大 shape 的轴和与 `sum_u_rc` 受累加顺序影响，
  冻结 108 case 基线中有 7 个精度失败。

## 文档与工具观察

- A5 `Reg::Reduce<ReduceType::SUM>` 映射为寄存器 lane 级 `vcadd`，API
  不定义跨寄存器、跨 tile 或跨核的累加顺序；这三层顺序必须由算子明确设计。
- 现有 Reduce API 文档缺少“跨 tile 补偿累加 + 跨核合并”完整示例，
  建议增加 high/low 状态、非有限值处理和最终规整的参考实现。
- TTK 子进程不保证保留启动目录；`manual_input_binaries` 应使用绝对路径。
  本次首轮全量回放因相对路径产生 `INPUT_GEN_FAILURE`，改用经完整性检查的
  绝对路径清单后消除。

## 调试过程

1. 将 `stat` 的等价表达式改为 `beta1 * (u_hat - m_in)` 后平方加
   `epsilon`，减少 `u_hat - m_new` 的中间舍入；再对一维 shape 统一使用
   相邻 producer 树，通过率提高到 106/108。
2. 对剩余两个只在 `sum_u_rc` 失败的 case 进行 dump。完成的 NPU
   `sum_u_r` 以 FP64 聚合后均舍入到期望 FP32 标量，证明问题位于最终总和的累加树。
3. 让核 0 从已完成的 `sum_u_r` 重新归约：整段使用 64 路 FP32
   TwoSum high/low 状态，lane 和尾部使用标量 TwoSum。两个 MRE 通过，
   但 `beta1=0` 的常量 `stat` 场景出现一个双重舍入回归，全量为 107/108。
4. dump 显示该回归的 NPU 行和已经比理想值偏大，TwoSum 只是精确保留了
   这一次舍入。因此 `beta1=0` 退化场景保留本地 tile total 的 producer
   平衡树，其余场景使用 TwoSum。

## 最终方案与验证

- 轴归约：行切直接输出 `sum_u_r`、跨核合并 `sum_u_c`；列切反之。
  一维 shape 的跨核轴采用相邻 producer 树。
- 总和归约：普通场景统一从 `sum_u_r` 进行 64 路 TwoSum；`beta1=0`
  时使用 producer 平衡树规避双重舍入。
- 构建：Ascend 950 release 包构建、安装成功，安装包内 kernel 源码与工作树
  SHA-256 一致。
- 精度：使用 `output0824` 的 108 个冻结 case 和已保存 A100 输出，
  仅重建并执行 NPU。TTK 结果 108/108 PASS，四个输出共 432 路
  L1 cross-check 全部通过；binary match 108/108，清单完全匹配，无重名 case。

## 可复用经验

- 总和精度失败时，先高精度聚合已完成的轴和，区分“元素计算误差”与
  “最终归约顺序误差”。
- 补偿求和能降低累加误差，但不能消除输入 partial 已经发生的舍入；
  对常量或已归约 partial 再做精确累加时，必须检查双重舍入。
