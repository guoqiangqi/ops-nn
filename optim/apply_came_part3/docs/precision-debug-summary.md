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

## `m_out` 补充调试（2026-08-25）

### 问题与对比结论

- CPU-FP32 相对同输入 CPU-FP64 的 1000 case 评测中，原始分离乘加实现
  994/1000 通过；6 个失败均只涉及 `m_out`。
- `feat/apply-came-part3-ascend950` 分支与当前修复前的 `m_out` 表达式相同，
  都是两个 FP32 乘法后执行一次 FP32 加法。该分支此前全过不是由另一种
  `m_out` 计算方法导致，而是评测基准/判据与本次 CPU-FP64 严格评测不同。

### 文档描述不清晰与改进建议

- `MulAddDst(dst, src0, src1)` 的操作数角色以及它可用于恢复 FP32 乘积残差，
  在现有 API 说明中不够直观；建议补充 `dst = src0 * src1 + dst` 的数值示例，
  并明确融合舍入语义。
- A5 Reg `Mull` 不支持 FP32，但文档缺少 FP32 TwoProduct/TwoSum 的替代示例；
  建议增加使用 `Muls`、`MulAddDst` 恢复乘积低位并用 TwoSum 合并的完整代码。
- `ascendc-precision-debug` 可增加“表达式全量 CPU 模拟筛选”步骤：先在完整
  case 集上比较多种等价公式，再上板验证，可避免只修复 MRE 后引入新失败。

### 调试过程与困扰

1. 对原始分离乘加、两种单 FMA、两种代数改写以及补偿算法执行 1000 case
   CPU-FP32 模拟。单 FMA 最好仍有 4 个失败，两种代数改写分别有 14/28 个失败；
   TwoProduct(FMA 残差) + TwoSum 达到 1000/1000。
2. 初期以为参考分支存在不同实现，逐行比较后确认源码一致；这说明跨分支
   “全过”结论必须同时核对 golden dtype 和判据，不能只比较结果状态。
3. 复现 6 个失败 case，分别用旧包与新包上板 dump。TTK 默认 close 判据下
   新旧均通过，因此另行使用 myOpen 严格判据审计，确认旧包 6/6 失败、
   新包 6/6 通过。
4. TTK 会切换子进程工作目录，相对 `manual_input_binaries` 路径会造成后续
   case 输入生成失败；改用绝对路径清单后完成 108 case 回放。

### 最终方案与验证

- `m_out = m_in * beta1 + hat_u * (1 - beta1)` 保持数学表达式不变：先以
  `MulAddDst` 恢复两个 FP32 乘积残差，再用 TwoSum 恢复加法残差，最后统一
  舍入到输出 dtype；NaN/Inf 回退到原始高位结果。
- 改动仅位于 `WRITE_UPDATED_MOMENT` 分支，`stat` 和三个归约输出的计算路径、
  累加顺序不变。
- 1000 case CPU 公式模拟：1000/1000 通过；原始算法为 994/1000。
- 6 个失败 case A/B：严格判据下新实现 6/6 通过，并与补偿 CPU 模型逐元素
  bitwise 一致；`sum_u_r`、`sum_u_c`、`sum_u_rc` 共 18 对旧/新 NPU dump
  bytewise 完全一致。
- 使用 `output0824` 已保存的 A100 数据回放 108 个冻结 case（未重跑 A100）：
  TTK 108/108 PASS，四个输出共 432 路 L1 cross-check 全部通过，无失败、
  跳过或重复 case。
