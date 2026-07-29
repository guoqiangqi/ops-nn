# apply_ftrl 参数映射

## 概述

apply_ftrl 是纯逐元素 FTRL 优化器算子。输入 var/accum/linear/grad 四个同 shape 同 dtype 的张量，以及 lr/l1/l2/lr_power 四个标量（0D 或 shape size 1），原地更新 var 并作为输出返回。无 aclnn/op_api/torch 暴露（路线 B），映射仅针对算子内部参数。

## dtype

所有 tensor 的数据类型由 case 参数 `var_dtype` 控制，合法取值为 bfloat16、float16、float32。lr/l1/l2/lr_power 标量与 var 同 dtype（sync_with var）。

## shape 构造参数

（以下三小节为 mapper 生成提供完整语义描述）

### 总览

参数按层级分类如下。`case key` 表示该参数在 case dict 中的字段名，`控制关系` 表示它影响哪个 tensor 的哪个维度。

- `shape`（group 级维度）：case key 为 `shape`，表示 var/accum/linear/grad 四个逐元素张量的**总元素数**。由 var 的 ndim 决定分解为几个维度（balanced 分解），accum/linear/grad 通过 sync_with 复制 var 的 shape。
- `var_dtype`（路由参数 / dtype 参数）：case key 为 `var_dtype`，不直接决定 dim 数值，仅决定所有 tensor 的数据类型。

本算子无 compound 维度、无单 key 维度、无用户可控路由维度（scheMode 由 ElewiseBaseTiling 框架内部依 tensor 规模决定，非输入可控；apply_ftrl_tiling.cpp:149）。

### 各参数语义详解

**`shape`**（group 级维度）：由 case 中的单个标量字段 `shape` 表示，是 var/accum/linear/grad 的总元素数（apply_ftrl_tiling.cpp:57/68 处 var/accum/linear/grad 同 shape 校验）。构造 var shape 时，先随机确定 var 的 ndim（范围 [1,8]），再将 `shape` 用 balanced 策略分解为 ndim 个因子作为各维度大小。accum/linear/grad 的 shape 与 var 完全相同（sync_with）。默认值 `256`。

**`var_dtype`**（dtype 参数）：控制所有 tensor 的数据类型，合法值 bfloat16/float16/float32（apply_ftrl_tiling.cpp:129），不参与 tiling key 公式，也不影响维度数值或索引。默认值 `float32`。

### 映射规则汇总

- var 的总元素数由 `shape` 控制 → 取 sampled 值，按 var 的 ndim 做 balanced 分解得到 var shape
- accum/linear/grad 的 shape 受 sync_with 控制 → 直接复制 var shape
- lr/l1/l2/lr_power 为标量 → 固定为 shape `(1,)`（shape size 1 分支），不受 `shape` 参数影响
- dtype 由 `var_dtype` 控制 → 所有 tensor（含标量）共享同一 dtype
- 所有参数在 case 中已确定（采样完成），mapper 直接读取；var 的 ndim 由 rng 在合法范围内随机决定

## 维度数（ndim）

var 的 ndim 由其合法范围 [1, 8] 内随机决定（rng.randint(1, 8)）。accum/linear/grad 的 ndim 与 var 相同（sync_with）。lr/l1/l2/lr_power 为标量，本映射统一采用 shape size 1 形式（ndim=1，shape `(1,)`），0D 形式由网络用例 SmallScale_FTRL_Scalar0D 单独覆盖。

## 输入 tensor

### var（REQUIRED）
ndim 合法范围 [1, 8]。它是逐元素算子的基准 shape，accum/linear/grad 与其相同。

特殊的轴约束：
- 无

shape 构造：将 case 中的 `shape`（总元素数）用 balanced 策略分解为 var_ndim 个因子。

### accum（REQUIRED）
它的 dtype、rank、shape 与 var 完全相同（sync_with var）。

特殊的轴约束：
- 无

value_domain：non_negative（min=0，max=null）。

### linear（REQUIRED）
它的 dtype、rank、shape 与 var 完全相同（sync_with var）。

特殊的轴约束：
- 无

### grad（REQUIRED）
它的 dtype、rank、shape 与 var 完全相同（sync_with var）。

特殊的轴约束：
- 无

### lr（REQUIRED）
标量：0D 或 shape size 为 1（apply_ftrl_tiling.cpp:44）。dtype 与 var 相同（sync_with var）。ndim 合法范围 [0, 1]。本映射固定采用 shape `(1,)`。

value_domain：positive（min=0，max=null）。

### l1（REQUIRED）
标量：0D 或 shape size 为 1。dtype 与 var 相同。ndim 合法范围 [0, 1]。本映射固定采用 shape `(1,)`。

value_domain：non_negative（min=0，max=null）。

### l2（REQUIRED）
标量：0D 或 shape size 为 1。dtype 与 var 相同。ndim 合法范围 [0, 1]。本映射固定采用 shape `(1,)`。

value_domain：non_negative（min=0，max=null）。

### lr_power（REQUIRED）
标量：0D 或 shape size 为 1。dtype 与 var 相同。ndim 合法范围 [0, 1]。本映射固定采用 shape `(1,)`。

value_domain：range（min=null，max=0），即 lr_power ≤ 0。

## 输出 tensor

### var（REQUIRED）
它的 shape 与输入 var 完全相同（rule=same_as_input，apply_ftrl_infershape.cpp:54）。
dtype 与输入 var 相同（sync_with var）。

## 属性

### 属性参与性判定（强制）

`use_locking`（bool，apply_ftrl_proto.h:69）：恒为 false，仅支持 False。检查 S2P1_path_list.json 各 path 的 conditions、tiling 源码分支条件、kernel dispatch 条件——均未出现 use_locking 变量（scheMode 是唯一分支变量，且非用户可控）。**判定：不参与**。忽略，不写入 `params`，让算子使用默认行为（False）。

本算子无参与代码路径的属性，`attributes` 为空。

## 验证规则（指导 S5_verify_mapper.py 生成）

| 层 | 检查内容 | 推导来源 |
|----|---------|---------|
| L1 | var ndim ∈ [1,8]；accum/linear/grad shape 与 var 相同、dtype 与 var 相同；lr/l1/l2/lr_power 为标量（ndim ≤ 1 且元素数 == 1）；var 总元素数 == case["shape"] | 本文档 §shape 构造参数~§输出 tensor |
| L2 | operator_model 交叉验证：outputs key == {"var"}；dtype ∈ {bfloat16,float16,float32}；var rank ∈ [1,8] | S2P1_operator_model.json |
| L3 | source_constraints 交叉验证：accum/linear/grad sync_with var；lr/l1/l2/lr_power 标量约束 | operator_model.shape.constraints |
| L4 | NPU e2e（调用算子 API 检查 output shape），NPU 不可用则 SKIP | 运行时 |

## 网络用例映射

将 S2P1_low_configs.json 的每条网络 config 映射为与 S2P2_cases.json 格式一致的 case（字段全部为算子参数名，`_group="network"`）。本算子无 DYNAMIC 输入，无 tensor_count。

映射规则：

- **`shape`（乘积映射）**：网络 config 的逐元素张量形状由 `shapes.varRef_shape` 给出，`shape` = varRef_shape 各维度的乘积（总元素数）。例：`[1000000, 1]` → `shape = 1000000`；`[200000, 16]` → `shape = 3200000`；`[8192]` → `shape = 8192`；`[256]` → `shape = 256`。accum/linear/grad 与 var 同 shape（config 中 accumRef/linearRef/grad 形状相同），无需额外映射。lr/l1/l2/lrPower 为标量，mapper 固定构造 `(1,)`，不从 config 读取形状。
- **`var_dtype`（dtype 映射）**：直接透传 config 的 `dtypes` 字段（float32/float16/bfloat16），值即算子合法 dtype。
- **attr 补全**：本算子无参与代码路径的属性（use_locking 不参与），无需补全。
- **`_group`**：固定为 `"network"`。

映射后调用 S5_case_mapper.main(network_cases_file, network_out_file, id_prefix="network") 复用 5a 全部管道；var shape 由 `shape` 总元素数经 balanced 分解重建（可能与 config 原始 2D 形状的维度划分不同，但总元素数一致，符合逐元素算子语义）。
