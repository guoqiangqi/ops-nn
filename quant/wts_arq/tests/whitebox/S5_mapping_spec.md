# wts_arq 参数映射

## 概述

wts_arq（WtsARQ）是权重量化算子：输入权重 w、量化下界 w_min、量化上界 w_max，输出与 w 同 shape 同 dtype 的伪量化结果 y；w_min/w_max 与 w 同 rank，每个维度要么等于 w 对应维度、要么等于 1（受限广播）。GEIR-only 算子，无 aclnn 接口。

## dtype

所有 tensor（w、w_min、w_max、y）的数据类型由 case 参数 `w_dtype` 控制，合法取值为 float16、float32。四个 tensor dtype 完全一致。

## shape 构造参数

### 总览

参数按层级分类如下。`case key` 表示该参数在 case dict 中的字段名，`控制关系` 表示它影响哪个 tensor 的哪个维度。

- collapsed_shape（compound 维度）：在 param_def 中为 multi-key dict，采样后展开为 case 中的标量字段 shapeLen、d0~d7、f0~f7。shapeLen 控制所有输入输出 tensor 的 rank；d_i 控制 w.dim_i（0 <= i < shapeLen）；f_i 控制 w_min.dim_i 与 w_max.dim_i 的广播形态（f_i=1 则该维取 1，f_i=0 则该维取 w.dim_i）。
- w_dtype（路由参数）：case key 为 w_dtype，决定全部 tensor 的 dtype，不直接决定 dim 数值。
- path、key（路径标注字段）：case key 为 path、key，是 Step 2 路径覆盖的标注元信息，不参与 tensor 构造，透传进 params 供下游追溯。

### 各参数语义详解

**collapsed_shape**（compound 维度）：由 case 中的 shapeLen、d0~d7、f0~f7 共 17 个标量字段表示，对应 tiling 源码中 DimensionCollapse（wts_arq_tiling.cpp:108-143）之后的 collapsed 形态。param_def 各 group 的 f 序列均设计为严格交替（相邻轴 flag 不同），因此对 case 直接按 dims 构造 tensor 时，collapse 的相邻同 flag 合并不会触发，运行时 collapsed shape 与 case 给定的 d/f 序列完全一致。d_i（i >= shapeLen）与 f_i（i >= shapeLen）为 padding 占位值，不进入任何 tensor 的 shape。d_i 的默认值为 1，f_i 的默认值为 0（仅用于缺失字段兜底，正常 case 字段齐全）。

**shapeLen**（compound 子字段，rank 控制）：case 中的标量字段，表示 collapse 后的轴数，直接作为 w、w_min、w_max、y 四个 tensor 的 rank。合法范围 1~8（tiling 对 rank 0 scalar 归一化为 [1]，case 层不产出 rank 0）。

**d_i**（compound 子字段，单维取值）：case 中的标量字段 d0~d7，d_i 控制 w 的第 i 维长度（0 <= i < shapeLen）。empty group 中 d0 固定为 0（使 wElems==0）；brc_none_onedim group 中 d0 为大值轴长；其余 group 中 d_i 为小维度值。默认值 1。

**f_i**（compound 子字段，广播 flag）：case 中的标量字段 f0~f7，对应 tiling.cpp:121 的 isBroadcast = (minShape[d]==1 && wShape[d]>1)。f_i=1 时 w_min/w_max 第 i 维构造为 1（广播轴，要求对应 d_i > 1，param_def 采样已保证）；f_i=0 时 w_min/w_max 第 i 维构造为 d_i（与 w 一致）。默认值 0。

**w_dtype**（路由参数）：决定所有 tensor 的 dtype；同时影响 tiling 内 typeSize（fp16→2 字节，fp32→4 字节），从而影响 brcMode 决策链的优先级 2/3 判定。mapper 不做额外处理，直接透传。

### 映射规则汇总

- w 的 dim_i 直接取 case 中的 d_i 字段（已展开为标量），w_shape = (d0, ..., d_{shapeLen-1})。
- w_min 与 w_max 的 dim_i 由 f_i 决定：f_i==1 取 1，f_i==0 取 d_i；两个 tensor shape 完全相同。
- y 的 shape 与 w 完全相同（infershape same_as_input）。
- 所有参数在 case 中已采样完成，mapper 直接读取，不做额外随机。
- 属性 num_bits 不在 case 字段中，按默认值 8 注入。

## 维度数（ndim）

所有 tensor 的 ndim 统一等于 case 的 shapeLen（合法范围 1~8，在 operator_model 给定的 rank [0, 8] 区间内）。w、w_min、w_max 三者 rank 必须相等（tiling.cpp:270-278 强制校验），y 与 w 相同。

## 输入 tensor

### w（REQUIRED）

ndim 合法范围 [0, 8]；本算子 case 层实际构造 rank = shapeLen（1~8），rank 0 scalar 由 tiling 归一化为 [1]，不在 case 层产出。

特殊的轴约束：
- 任意维度可以为 0（空 tensor，wElems==0，kernel 早退）；empty group 固定 dim 0 为 0。
- 总元素数 <= 2^31（SHAPE_SIZE_LIMIT）。
- Format 仅支持 ND。

shape 构造：w_shape = (d0, d1, ..., d_{shapeLen-1})，逐维取 case 标量字段。

### w_min（REQUIRED）

dtype 与 w 完全相同（sync_with w），rank 与 w 完全相同（sync_with w）。

shape 约束（来自 operator_model shape.constraints）：
- shape(w_min) == shape(w_max)。
- 每个维度 == 1 或 == w 对应维度（受限广播）。
- Format 仅支持 ND。

shape 构造：w_min_shape[i] = 1 若 f_i==1，否则 = w_shape[i]（0 <= i < shapeLen）。

### w_max（REQUIRED）

dtype 与 w 完全相同（sync_with w），rank 与 w 完全相同（sync_with w），shape 与 w_min 完全相同（sync_with w_min）。

shape 构造：w_max_shape = w_min_shape（同一份构造结果）。

## 输出 tensor

### y（REQUIRED）

它的 shape 与 w 完全相同（rule=same_as_input，target 为 w，来源 wts_arq_infershape.cpp:147）。
dtype 与 w 完全相同（sync_with w）。

## 属性

### 属性参与性判定

- **num_bits**：出现在 tiling 源码分支条件 `if (numBits != 8)`（wts_arq_tiling.cpp:359，合法性校验分支），按判定规则属于参与。其唯一合法值为 8（range 仅支持 8），无枚举空间，恒取默认值 8 注入 params。
- **offset_flag**：在 S2P1_path_list.json 各 path 的 conditions、tiling 源码分支条件（仅作为数据字段读入并写入 tiling 字段，tiling.cpp:356-357/396，不出现在任何 if/switch/三元条件中）、kernel dispatch 条件（C_constexpr 模式，无 TILING_KEY_IS 块）三个来源中均不作为分支变量出现，判定为不参与。忽略，不写入 params，算子使用默认行为（false）。

### num_bits

来自 case["num_bits"]（int64）。缺失时按 default(8) 取值——由于唯一合法值为 8，实际恒为 8，写入 params["num_bits"]。

## const input tensor 处理

本算子 _def.cpp 中无任何 .ValueDepend() 标记的输入，operator_model 的 inputs[*].shape.constraints 中也不含 ValueDepend 关键字。无 const input，无需值映射段落。

## 验证规则（指导 S5_verify_mapper.py 生成）

| 层 | 检查内容 | 推导来源 |
|----|---------|---------|
| L1 | 字段级动态校验（w ndim ∈ [0,8]、dtype 合法值、w_min/w_max 同 rank 同 shape、逐维 1-or-w 受限广播、w 元素数 <= 2^31、y 与 w 一致、num_bits==8） | 本文档 §shape 构造参数~§输出 tensor |
| L2 | operator_model 交叉验证（outputs key 恰为 {y}、dtype ∈ {float16, float32}、rank ∈ [0,8]） | S2P1_operator_model.json |
| L3 | source_constraints 交叉验证（rank<=8、元素数<=2^31、w_min==w_max shape、逐维受限广播为 fail 级；Format 仅支持 ND 为 API 限制，mapper 无 format 字段，warn 级） | operator_model.shape.constraints |
| L4 | NPU e2e（调用算子 API 检查 output shape）；本算子 GEIR-only 无 aclnn 用户态 API，预期 SKIP | 运行时 |

## 网络用例映射

S2P1_low_configs.json 每条 config 含 network_name、layer_context、shapes（w_shape / w_min_shape / w_max_shape，字符串形式的维度列表，均为 4 维）与 dtypes（float16 或 float32）。映射规则如下。

- dtypes 字段直接透传为 case 的 w_dtype（直接映射）。
- shapes.w_shape 按维度逐一转为整数：shapeLen 取 w_shape 的长度（全部 config 均为 4），d_i 取 w_shape 第 i 维的整数值（0 <= i < shapeLen）。不写字段 d4~d7（mapper 仅读取 i < shapeLen 的字段）。
- shapes.w_min_shape 不直接入 case，而是折算为广播 flag：f_i = 1 当且仅当 w_min_shape 第 i 维为 1 且 w_shape 第 i 维大于 1，否则 f_i = 0。由此 mapper 重构出的 w_min/w_max 与 config 完全一致：minDim==1 且 wDim>1 的维（per-channel 量化的内层维）经 f_i=1 重构为 1；minDim==1 且 wDim==1 的维经 f_i=0 重构为 d_i=1；minDim==wDim>1 的维（per-channel 的 Cout 维）经 f_i=0 重构为 d_i。shapes.w_max_shape 在所有 config 中恒等于 w_min_shape，无需独立映射。
- 缺失参数取默认值（不随机采样）：num_bits 由 mapper 默认注入 8；offset_flag 经参与性判定为不参与，忽略（算子默认 false）。
- 本算子无 DYNAMIC 输入，无 tensor_count 映射。
- 所有网络用例的 _group 固定为 "network"；path、key 字段不适用，不写入。
- network_name 与 layer_context 为网络侧元信息，映射后作为 _source / _reason 附加在 mapped case 顶层（不写入 params）。
