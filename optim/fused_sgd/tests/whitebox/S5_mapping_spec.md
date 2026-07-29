# fused_sgd 参数映射

## 概述

fused_sgd 是融合多张量逐元素 SGD 优化器。输入为三个 DYNAMIC TensorList（params、grads、x/momentum_buffer）与一个可选标量输入 grad_scale；输出为三个 DYNAMIC TensorList（params、grads、y），均为原地（inplace）更新，shape 与对应输入完全一致。

## dtype

所有主 tensor（params、grads、x 及对应输出）的数据类型由 case 参数 `params_dtype` 控制，合法取值为 float32、float16、bfloat16。可选输入 grad_scale 的 dtype 固定为 float32（与 params_dtype 无关）。

## shape 构造参数

（以下三小节为 mapper 生成提供完整语义描述）

### 总览

参数按层级分类如下。`case key` 表示该参数在 case dict 中的字段名，`控制关系` 表示它影响哪个 tensor 的哪个维度。

- tensorNum（group 级维度）：case key 为 `tensorNum`，控制 params/grads/x 三个 DYNAMIC TensorList 的子 tensor 个数（tensor count），取值范围 [1, 50]。不直接决定单个 tensor 的 dim 数值，而是决定列表长度。
- shape（group 级维度）：case key 为 `shape`，控制列表内每个子 tensor 的逐元素总长度（numel），取值范围 [1, 200]。列表内所有子 tensor 共享同一个 numel 值（params/grads/x 三者同 shape）。
- params_dtype（路由参数）：case key 为 `params_dtype`，仅控制 dtype 编译期模板实例（kernel 侧 #if 特化），不影响 shape 各维数值，也不影响 tiling key（恒为 0）。

### 各参数语义详解

**tensorNum**（group 级维度）：由 case 中的单个标量字段 `tensorNum` 表示，取值范围 [1, 50]（aclnn CheckTensorListCount 下限 1 + Ascend C DYNAMIC TensorList 硬件上限 50）。它决定 params、grads、x 三个 DYNAMIC TensorList 的子 tensor 个数。三个列表的 count 相同（grads count 必须等于 params count；x 若非空也必须等于 params count）。默认值 1。

**shape**（group 级维度）：由 case 中的单个标量字段 `shape` 表示，取值范围 [1, 200]，表示列表内每个子 tensor 的逐元素总长度（numel）。列表内所有子 tensor 共享同一个 numel 值，且 params/grads/x 三者同 shape。mapper 将该 numel 分解（decompose）为具体的多维 shape（ndim 由 rng 在 [1, 8] 范围采样）。默认值 1。

**params_dtype**（路由参数）：控制 kernel 编译期模板实例选择的参数（float32→FusedSgdRegbase<float,float>、float16→<half,float>、bfloat16→<bfloat16_t,float>），三 dtype 共享同一 tiling key 0。mapper 仅用此参数决定所有主 tensor 的 dtype，不影响 shape 维度语义。

### 映射规则汇总

- tensorNum 直接取 case 中的 sampled 值，作为三个 DYNAMIC 列表的子 tensor 个数（params/grads/x count 相同）。
- shape 直接取 case 中的 sampled numel 值，对每个子 tensor 用 `_decompose(numel, ndim)` 分解为多维 shape；同一列表内所有子 tensor 复用同一 shape，params/grads/x 三者复用同一 shape。
- params_dtype 直接决定所有主 tensor 的 dtype；grad_scale dtype 固定 float32。
- 约束：tensorNum * shape ≤ 10000（tiling 约束上限）。
- 所有参数在 case 中已确定（采样完成），mapper 直接读取，不需要做额外随机（仅 ndim 与具体维度分解由 rng 决定）。

## 维度数（ndim）

主 tensor（params/grads/x 及输出）的 ndim 合法范围为 [1, 8]（来自 operator_model params.rank）。grad_scale 为标量，ndim 范围 [0, 8]，实际按标量固定 shape `[1]`（ndim=1）构造。列表内所有子 tensor 的 ndim 可在 [1, 8] 独立采样，各子 tensor 之间 ndim 无强制相等约束（但同一 numel 需能被分解到该 ndim）。

## 输入 tensor

按算子定义中的入参顺序逐一描述。

### params（DYNAMIC）

tensor count：来自 operator_model 的 tensor_count 字段 `{param: "params_count", min: 1, max: 50}`。count 范围 [1, min(50, 50)] = [1, 50]，由 case 参数 `tensorNum` 控制（网络用例通过 `params_count` 预设，路径用例通过 `tensorNum` 提供）。

dtype 合法值：float32、float16、bfloat16（由 params_dtype 控制）。
ndim 合法范围 [1, 8]。

shape 约束（来自 operator_model shape.constraints）：
- 单维长度 <= 8（aclnn OP_CHECK_MAX_DIM）——注意此约束在源码中限制的是 dim 数量而非维度大小；本 mapper 以 numel（shape 参数）分解为主，实际维度值由 `_decompose` 生成。
- 列表内所有子 tensor 具有相同 shape（same_shape_within_list）。
- 列表内所有子 tensor 具有相同 dtype（same_dtype_within_list）。

子 tensor shape 构造规则：
- 列表内所有子 tensor 共享同一 numel（case["shape"]），ndim 在 [1, 8] 采样一次并复用，用 `_decompose(shape_numel, ndim)` 分解得到统一的多维 shape，所有子 tensor 复用该 shape。

### grads（DYNAMIC）

tensor count：与 params 相同（count 必须等于 params count，aclnn 校验）。

dtype：sync_with params（与 params 同 dtype）。
ndim：sync_with params。
shape 约束：sync_with params（与 params 列表逐子 tensor shape 完全相同）。

子 tensor shape 构造规则：直接复制 params 列表的 count、shape、dtype。

### x（DYNAMIC）

tensor count：来自 operator_model 的 tensor_count 字段 `{param: "x_count", min: 0, max: 50}`。语义上 x（momentum_buffer）可为空（count=0 时视为 nullptr）。本 mapper 在路径/网络用例中令 x count 与 params count 相同（非空场景，即启用 momentum buffer），空场景由 5c 空 tensor 补全阶段覆盖。

dtype：sync_with params。
ndim：sync_with params。
shape 约束：sync_with params。

子 tensor shape 构造规则：直接复制 params 列表的 count、shape、dtype。

### grad_scale（OPTIONAL）

grad_scale 为可选标量输入，作为单 tensor 处理（非 DYNAMIC 列表）。
dtype 固定为 float32。
shape 固定为 `[1]`（标量梯度缩放因子）。语义上可为空（视为 nullptr），本 mapper 统一构造固定 shape `[1]` 的单 tensor。

## 输出 tensor

按算子定义中的输出顺序逐一描述。三个输出均为 DYNAMIC 且为原地（inplace）更新。

### params（DYNAMIC）

tensor count：derived_from params（与输入 params count 相同）。

子 tensor 推导规则：
- shape：same_as_input，与输入 params 列表逐子 tensor shape 完全相同。
- dtype：sync_with params（与输入 params 同 dtype）。

### grads（DYNAMIC）

tensor count：derived_from params（与输入 params count 相同）。

子 tensor 推导规则：
- shape：same_as_input，与输入 grads 列表逐子 tensor shape 完全相同。
- dtype：sync_with grads（与输入 grads 同 dtype）。

### y（DYNAMIC）

tensor count：derived_from params（与输入 params count 相同，即 momentum 输出）。

子 tensor 推导规则：
- shape：same_as_input，与输入 x（momentum_buffer）列表逐子 tensor shape 完全相同。
- dtype：sync_with x（与输入 x 同 dtype）。

## 属性

### 属性参与性判定

fused_sgd 的 tiling key 恒为 0（fused_sgd_tiling.cpp:295），host tiling 侧无 shape 分支，kernel 侧无 TILING_KEY_IS 分支。所有属性（weight_decay/momentum/lr/dampening/nesterov/maximize/is_first_step）及可选输入存在性标志均写入 tilingData 由 kernel 运行期读取，**不产生 tiling key 或 kernel dispatch 分支**。按判定规则（三来源均未出现分支变量）这些属性**均不参与路径路由**。

因此 mapper 对属性注入合理默认值，供下游 pytest/TTK 使用，但不枚举不同值：
- weight_decay：默认 0.0
- momentum：默认 0.0（注：语义上 x 非空时 momentum 应 > 0，但属性不参与路由，mapper 注入默认值即可，实际取值由下游调整）
- lr：默认 0.001
- dampening：默认 0.0
- nesterov：默认 false
- maximize：默认 false
- is_first_step：默认 true

### 属性注入策略

各属性均从 case 读取（`_sample_attr`），case 中缺失时取上述 default（无采样策略，直接取默认）。

## 验证规则（指导 S5_verify_mapper.py 生成）

| 层 | 检查内容 | 推导来源 |
|----|---------|---------|
| L1 | 字段级动态校验：params/grads/x count 范围 [1,50] 且三者相等；逐子 tensor ndim [1,8]；列表内 same_shape/same_dtype；grad_scale 固定 [1]/float32 | 本文档 §shape 构造参数~§输出 tensor |
| L2 | operator_model 交叉验证：outputs key ∈ {params, grads, y}；dtype ∈ {float32,float16,bfloat16}；rank [1,8] | S2P1_operator_model.json |
| L3 | source_constraints 交叉验证：params/grads/x 三列表逐子 tensor shape 相同；输出 same_as_input | operator_model.shape.constraints |
| L4 | NPU e2e（调用算子 API 检查 output shape） | 运行时 |

## 网络用例映射

Step 5b 将 S2P1_low_configs.json 的网络 config 映射为 S2P2_network_cases.json（字段全部为算子参数名，_group="network"），复用 map_case 管道。config 字段与算子参数的对应关系如下：

- **tensorNum（tensor_count 映射，DYNAMIC 专用）**：`case["tensorNum"] = case["params_count"] = len(cfg["shapes"]["paramsRef_shapes"])`。即 params 列表的子 tensor 个数由网络 config 中 paramsRef_shapes 的长度决定（grads/x count 同 params）。若 count > 50（TensorList 硬件上限），截断至 50（low_configs 已在 Step2 阶段截断，实际均 ≤ 50）。
- **shape（乘积映射）**：`case["shape"] = prod(cfg["shapes"]["paramsRef_shapes"][0])`，即取列表内首个 tensor 的元素总数（numel）作为每子 tensor 的 numel。网络 config 内同一列表所有 tensor 形状相同或近似，取首个即可代表；map_case 将该 numel 重新分解为多维 shape（ndim 由 seed=42 的 rng 决定）供 tensor 构造使用。
- **params_dtype（dtype 映射）**：`case["params_dtype"] = cfg["dtypes"]`，直接透传（合法值 float32/float16/bfloat16）。
- **属性 attr 补全**：weight_decay/momentum/lr/dampening/nesterov/maximize/is_first_step 在网络 config 中缺失，由 map_case 内 _sample_attr 注入默认值（不写入 network case，保持网络用例仅含算子结构参数）。
- **grad_scale**：网络 config 提供 gradScaleOptional_shape=[1]，与 mapper 固定构造一致，无需额外字段。
- **_group**：固定 "network"。
- **元信息**：`_source`（network_name）与 `_reason`（layer_context）在 map 后附加到 mapped JSON，不进入 params。
</content>
</invoke>
