# Tiling 变量含义表

> 算子：apply_adam_with_amsgrad
> 平台：DAV_3510 / ASCEND950 / Ascend950DT_9592（core_count=72, ub_size=248KB）
> 数据来源：tiling 源码变量提取
>
> 文件路径缩写：
> - `tiling.cpp` = `op_host/arch35/apply_adam_with_amsgrad_tiling_arch35.cpp`
> - `tiling_data.h` = `op_kernel/arch35/apply_adam_with_amsgrad_tiling_data.h`
> - `tiling_key.h` = `op_kernel/arch35/apply_adam_with_amsgrad_tiling_key.h`
> - `kernel.h` = `op_kernel/arch35/apply_adam_with_amsgrad_kernel.h`

| tiling_var | semantic_name | category | source | type | desc |
|------------|--------------|----------|--------|------|------|
| `var` | var_tensor | input_variable | tiling.cpp:83 | tensor | 待更新参数张量，dtype 恒为 fp32，其 shape size 决定 totalNum；输出 var_out 由框架 alias 回该输入 GM |
| `m` | m_tensor | input_variable | tiling.cpp:87 | tensor | 一阶矩张量，shape size 与 dtype 必须与 var 一致；新值 inplace 写回其输入 GM |
| `v` | v_tensor | input_variable | tiling.cpp:91 | tensor | 二阶矩张量，shape size 与 dtype 必须与 var 一致；新值 inplace 写回其输入 GM |
| `vhat` | vhat_tensor | input_variable | tiling.cpp:95 | tensor | amsgrad 历史最大二阶矩张量，约束同 m/v；新值 inplace 写回其输入 GM |
| `grad` | grad_tensor | input_variable | tiling.cpp:99 | tensor | 梯度张量，shape size 与 dtype 必须与 var 一致；只读 |
| `totalNum` | var_shape_size | input_variable | tiling.cpp:113 | int | var 的元素总数（GetShapeSize()），算子按一维逐元素处理；唯一的 shape 派生分支量 |
| `dataType` | var_dtype | input_variable | tiling.cpp:117 | enum | var 的 dtype，强制 DT_FLOAT，非 fp32 直接 GRAPH_FAILED |
| `beta1Power` | beta1_power_value | input_variable | tiling.cpp:163 | float | beta1_power 标量输入值（ValueDepend host 读出）；== 1.0 时触发 kernel 除零保护分支 |
| `beta2Power` | beta2_power_value | input_variable | tiling.cpp:164 | float | beta2_power 标量输入值；参与 lr_t = lr*sqrt(1-beta2Power)/denom，> 1.0 时 sqrt 负数产生 NaN |
| `lr` | lr_value | input_variable | tiling.cpp:165 | float | 学习率标量输入值 |
| `beta1` | beta1_value | input_variable | tiling.cpp:166 | float | 一阶矩衰减系数标量输入值，kernel 侧取 1-beta1 |
| `beta2` | beta2_value | input_variable | tiling.cpp:167 | float | 二阶矩衰减系数标量输入值，kernel 侧取 1-beta2 |
| `epsilon` | epsilon_value | input_variable | tiling.cpp:168 | float | 数值稳定项标量输入值，加在 sqrt(vhat_t) 之后；== 0 且 vhat_t == 0 时除零 |
| `useLocking` | use_locking_attr | input_variable | tiling.cpp:240 | int | use_locking 可选 bool 属性（0/1，缺省 0）；写入 TilingData 但 kernel 从未读取，语义占位，不影响任何分支 |
| `coreNum` | platform_aiv_core_num | internal_variable | tiling.cpp:74 | int | 平台 AIV 核数（GetCoreNumAiv 动态获取，本平台 72），参与 blockFactor 均分 |
| `ubSize` | platform_ub_size | internal_variable | tiling.cpp:76 | int | 平台 UB 字节数（GetCoreMemSize 动态获取，本平台 248KB=253952），决定 maxElemsByUb |
| `typeSize` | elem_type_size | internal_variable | tiling.cpp:197 | int | 元素字节数，fp32-only 硬编码为 4 |
| `bytesPerElem` | ub_bytes_per_elem | internal_variable | tiling.cpp:198 | int | 每元素 UB 预算，恒为 FP32_BYTES_PER_ELEM=72（tiling.cpp:41） |
| `ubBlockSize` | ub_block_size | internal_variable | tiling.cpp:199 | int | UB block 对齐字节数（GetUbBlockSize，注释断言 32） |
| `alignElems` | align_elems | internal_variable | tiling.cpp:200 | int | 对齐元素数 = ubBlockSize/typeSize = 32/4 = 8 |
| `blockFactor` | block_factor | internal_variable | tiling.cpp:202 | int | 每核标准元素数 = CeilAlign(CeilDiv(totalNum, coreNum), 8)；本平台 totalNum>=253441 时 > 3520 |
| `usedCoreNum` | used_core_num | internal_variable | tiling.cpp:203 | int | 实际启用核数 = CeilDiv(totalNum, blockFactor)，作为 SetBlockDim 入参；因对齐上取整可能 < coreNum |
| `maxElemsByUb` | max_elems_by_ub | internal_variable | tiling.cpp:205 | int | UB 可容纳元素数 = FloorDiv(ubSize, 72)；本平台 = 3527 |
| `ubFactor` | ub_factor | internal_variable | tiling.cpp:206 | int | 单轮 UB 循环元素数 = FloorAlign(maxElemsByUb, 8)（本平台上限 3520），经 <=0 兜底与 >blockFactor 钳位两次修正 |
| `schMode` | sch_mode_placeholder | internal_variable | tiling_key.h:28 | int | tiling key 单值占位轴，恒为 0；框架要求 ARGS_DECL 至少一个模板轴，kernel 入口 (void) 丢弃 |
| `blockLength_` | block_length | internal_variable | kernel.h:105 | int | 本核实际元素数 = min(remainder, blockFactor)，负值钳零；== 0 时 Process 早退 |
| `remainder` | core_remainder | internal_variable | kernel.h:104 | int | 本核剩余元素数 = totalNum - blockFactor*GetBlockIdx() |
| `ubLength_` | ub_length | internal_variable | kernel.h:109 | int | kernel 侧 ubFactor 副本，作为 InitBuffer 尺寸与循环步长 |
| `oneMinusBeta1_` | one_minus_beta1 | internal_variable | kernel.h:111 | float | 1 - beta1，VF 层 Muls 系数 |
| `oneMinusBeta2_` | one_minus_beta2 | internal_variable | kernel.h:112 | float | 1 - beta2，VF 层 Muls 系数 |
| `denom` | lrt_denominator | internal_variable | kernel.h:115 | float | lr_t 分母 = 1 - beta1Power；== 0.0 时被替换为 1.0（除零保护），是 K1/K2 路径的区分条件 |
| `lrT_` | lr_t | internal_variable | kernel.h:119 | float | 预计算学习率 = lr * sqrt(1 - beta2Power) / denom，VF 层 Muls 系数 |
| `VL` | vector_len_elems | internal_variable | kernel.h:59 | int | 单 repeat 处理的 fp32 元素数 = GetVecLen()/4 |
| `loopCount` | ub_loop_count | internal_variable | kernel.h:234 | int | 核内 UB 循环轮数 = CeilDiv(blockLength_, ubLength_)；== 1 为单轮路径，> 1 为多轮路径 |
| `currentNum` | current_tile_num | internal_variable | kernel.h:236 | int | 本轮循环元素数，末轮为尾块 blockLength_ - ubLength_*i，其余为满 ubLength_ |
| `count` | vf_elem_count | internal_variable | kernel.h:182 | int | VF 入参元素数，等于 currentNum |
| `repeatTimes` | vf_repeat_times | internal_variable | kernel.h:183 | int | VF repeat 次数 = CeilDiv(count, VL)；count 非 VL 整数倍时末轮由 mask 收窄 |
| `remain` | vf_remain | internal_variable | kernel.h:255 | int | VF 内 mask 生成余量，初值 count；循环体内无显式自减，依赖 UpdateMask 引用语义（见 path_list unresolved_symbols） |

## caller_options

无。本算子无调用者可选的 API 抽象选项：

- kernel 入口为单模板实例化，无 Tensor/Scalar、inplace/outplace 等调用形态选择（`apply_adam_with_amsgrad.cpp:43-45`）
- `schMode` 是 tiling 内部的单值占位编码，非调用者控制项，按 `01-code-analyzer.md` 铁律 12 归为 `internal_variable`
- `use_locking` 是 op_def 注册的算子属性（走 tensor/属性入口），按铁律 11 归为 `input_variable`，非 caller_option

## 分类补充说明

1. **`totalNum` 归为 input_variable**：其计算链 `varShape.GetShapeSize()`（tiling.cpp:113）直接经过用户可控的 var tensor shape，符合 `01-step4-path-schema.md` §判定流程 4a。
2. **6 个标量归为 input_variable**：虽然经 host tiling 阶段 `ReadScalarTensor` 读出后缓存进 TilingData（tiling.cpp:147-169），但值完全由用户构造的输入 tensor 决定，计算链经过用户可控量。其中 `beta1Power` 通过 `denom`（kernel.h:115）直接决定 K1/K2 分支走向。
3. **`denom` 归为 internal_variable**：它是 `beta1Power` 的派生量，本身在 kernel 内部计算得出。conditions 中以 `denom` 命名是为遵守 §命名规则「必须使用源码原始变量名」；其用户可控上游 `beta1_power` 已列入对应路径的 `input_variables`。
4. **`blockFactor` / `ubFactor` 归为 internal_variable**：二者虽由 `totalNum` 派生，但作为 T2/T3/T4 分支条件出现时是内部变量边界检查（§判定流程 4c），边界值的数学反推交由 Task D。参考锚点：本平台 `ubFactor` 上限 3520，`totalNum >= 253441` 时 `blockFactor > 3520` 进入多轮循环路径（T4）。
