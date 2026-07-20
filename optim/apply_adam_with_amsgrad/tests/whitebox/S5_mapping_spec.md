# apply_adam_with_amsgrad 参数映射

## 概述

ApplyAdamWithAmsgrad 是 Adam + AMSGrad 优化器的逐元素更新算子。它接收 11 个输入：5 个同规模数据张量 var、m、v、vhat、grad，以及 6 个 shape 恒为 (1,) 的 Adam 控制标量 beta1_power、beta2_power、lr、beta1、beta2、epsilon。算子只注册了 1 个输出端口 var，形状与输入 var 完全相同；m、v、vhat 虽然被 kernel 原地写回它们各自的输入 GM，但没有独立输出端口，因此不参与输出空间构造。

## dtype

所有 tensor 的数据类型由 case 参数 `var_dtype` 控制，合法取值为 float32。算子已收窄为 fp32-only：tiling 在 GetShapeAttrsInfo 中显式校验 var 的 dtype 必须为 DT_FLOAT，并逐一校验 m、v、vhat、grad 与 var 同 dtype；6 个标量在 def.cpp 注册时即锁定为 DT_FLOAT。因此全部 11 个输入与 1 个输出共用同一个由 var_dtype 解析出的 dtype 值，不存在异构 dtype 的合法组合。

## shape 构造参数

（以下三小节为 mapper 生成提供完整语义描述）

### 总览

参数按层级分类如下。case key 表示该参数在 case dict 中的字段名，控制关系表示它影响哪个 tensor 的哪个维度。本算子的 param_def 没有 group 级层维度，全部 shape 构造参数都位于 per_dtype 层。

- totalNum（per_dtype 单 key 维度）：case key 为 totalNum，控制 var 的全部维度的乘积，即 var 的元素总数；经 sync_with 传导后同时决定 m、v、vhat、grad 的元素总数
- beta1_power（per_dtype 路由参数）：case key 为 beta1_power，不参与任何 tensor 的 shape 构造，只作为 const 标量值决定 kernel 走 K1（beta1_power != 1.0）还是 K2（beta1_power == 1.0，触发除零保护）分支
- beta2_power、lr、beta1、beta2、epsilon（per_dtype 常量维度）：case key 同名，同样不参与 shape 构造，仅作为 const 标量值写入 params

### 各参数语义详解

**totalNum**（单 key 维度）：由 case 中的单个标量字段表示，是本算子唯一的 shape 构造参数。tiling 入口 GetShapeAttrsInfo 在 tiling_arch35.cpp:113 处执行 `*totalNum = varShape.GetShapeSize()`，即 totalNum 等于 var 的元素总数，与 var 的 rank 及各维具体取值完全无关。tiling 在 tiling_arch35.cpp:103-111 只比较 var、m、v、vhat、grad 五者的 GetShapeSize() 是否相等，不比较各自的 rank 或逐维取值，因此这 5 个张量只需元素总数一致。totalNum 的取值空间由 group 决定：empty_tensor 组恒为 0，ub_clamp_single_tile 组取 1 到 252864 之间的 5 个白盒边界值，ub_bound_multi_loop 组取 252865 到 1000000 之间的 7 个边界值。默认值 8（仅在 case 缺失该字段时兜底，实际所有 case 均显式提供）。

**beta1_power**（路由参数）：控制代码分支选择的参数，不影响任何维度的数值或索引。beta1_power 在 def.cpp:64 被标记为 ValueDepend(REQUIRED, DependScope::TILING)，host tiling 阶段通过 ReadScalarTensor 直读其 const 值写入 TilingData。beta1_power 取 (0,1) 开区间内的值（0.1/0.5/0.9）时走 K1 路径；恒等于 1.0 时走 K2 路径，此时 lr_t = lr*sqrt(1-beta2_power)/(1-beta1_power) 的分母为 0，kernel 与 golden 两侧都实现了同样的除零保护，取值一致不会造成假失败。1.0 是本算子中唯一被允许取到的控制标量端点值，属合法且必需的白盒覆盖，不得作为异常值过滤。默认值 0.9。

**beta2_power、lr、beta1、beta2、epsilon**（常量维度）：这 5 个参数在所有 group 内均退化为单一取值（beta2_power=0.999、lr=0.001、beta1=0.9、beta2=0.999、epsilon=1e-08），不参与 shape 构造，也不构成路由。它们与 beta1_power 一样都是 ValueDepend(REQUIRED, TILING) 的 const 输入，值经 params 传递给 host tiling。默认值分别为 0.999、0.001、0.9、0.999、1e-08。

### 映射规则汇总

- var 的 rank 在合法范围 [1, 8] 内随机选取，其各维取值由 totalNum 做 balanced 分解得到，使各维乘积恰好等于 totalNum
- totalNum 为 0 时（empty_tensor 组）不能做常规分解：此时 var 的第 0 维取 0，其余各维取 1，元素总数为 0，满足 kernel Process 早退的触发条件
- m、v、vhat、grad 的 dtype、rank、shape 均 sync_with var，直接复制 var 的构造结果
- beta1_power、beta2_power、lr、beta1、beta2、epsilon 的 shape 恒为 (1,)，rank 恒为 1，不受 totalNum 影响
- 6 个控制标量的值直接从 case 读取并写入 params，不做任何随机采样，也不套用通用 data_range
- 所有参数在 case 中已确定（采样完成），mapper 直接读取，除 var 的 rank 外不需要做额外随机

## 维度数（ndim）

var 的 ndim 合法范围为 [1, 8]，在该范围内随机选取。m、v、vhat、grad 的 ndim 与 var 相同（sync_with）。6 个控制标量的 ndim 恒为 1。tiling 的 EnsureNotScalar（tiling_arch35.cpp:61-67）会把 rank=0 的标量输入归一为 {1}，因此 rank=0 与 rank=1 且 size=1 在算子内部收敛于同一状态，白盒用例统一从 rank>=1 构造，不单独生成 rank=0 用例。

## 输入 tensor

### var（REQUIRED）

ndim 合法范围 [1, 8]，在该范围内随机选取。shape 由 totalNum 做 balanced 分解为 ndim 个因子得到，各因子乘积等于 totalNum。totalNum 为 0 时第 0 维取 0、其余维取 1。

特殊的轴约束：
- 无

shape.constraints 逐条列出：var/m/v/vhat/grad 的 shape size 必须相同（tiling_arch35.cpp:103-111，只比元素总数，不比 rank 与逐维取值）；rank=0 标量输入由 EnsureNotScalar 归一为 {1}（tiling_arch35.cpp:61-67）；format 固定 ND（def.cpp:36）。

### m（REQUIRED）

它的 dtype、rank、shape 与 var 完全相同（sync_with var）。

特殊的轴约束：
- 无

### v（REQUIRED）

它的 dtype、rank、shape 与 var 完全相同（sync_with var）。

特殊的轴约束：
- 无

### vhat（REQUIRED）

它的 dtype、rank、shape 与 var 完全相同（sync_with var）。

特殊的轴约束：
- 无

### beta1_power（REQUIRED）

ndim 合法范围 [1, 1]，恒为 1。它的 dtype 与 var 相同（sync_with var）。shape 固定为 (1,)。

特殊的轴约束：
- dim 0：固定为 1（标量 tensor，def.cpp:16-17, proto.h:42）

shape.constraints 逐条列出：标量 tensor，shape = (1,)；ValueDepend(REQUIRED, DependScope::TILING) — host tiling 阶段直读 const 值（def.cpp:64），因此它同时是 const input，值须写入 params。

### beta2_power（REQUIRED）

它的 dtype 与 var 相同（sync_with var），rank 与 shape 与 beta1_power 相同（sync_with beta1_power），即 shape 固定为 (1,)。同为 ValueDepend const input。

特殊的轴约束：
- dim 0：固定为 1

### lr（REQUIRED）

它的 dtype 与 var 相同（sync_with var），rank 与 shape 与 beta1_power 相同（sync_with beta1_power），即 shape 固定为 (1,)。同为 ValueDepend const input。

特殊的轴约束：
- dim 0：固定为 1

### beta1（REQUIRED）

它的 dtype 与 var 相同（sync_with var），rank 与 shape 与 beta1_power 相同（sync_with beta1_power），即 shape 固定为 (1,)。同为 ValueDepend const input。

特殊的轴约束：
- dim 0：固定为 1

### beta2（REQUIRED）

它的 dtype 与 var 相同（sync_with var），rank 与 shape 与 beta1_power 相同（sync_with beta1_power），即 shape 固定为 (1,)。同为 ValueDepend const input。

特殊的轴约束：
- dim 0：固定为 1

### epsilon（REQUIRED）

它的 dtype 与 var 相同（sync_with var），rank 与 shape 与 beta1_power 相同（sync_with beta1_power），即 shape 固定为 (1,)。同为 ValueDepend const input。

特殊的轴约束：
- dim 0：固定为 1

### grad（REQUIRED）

它的 dtype、rank、shape 与 var 完全相同（sync_with var）。

特殊的轴约束：
- 无

## 输出 tensor

### var（REQUIRED）

它的 shape 与输入 var 完全相同（rule = same_as_input，input = var，apply_adam_with_amsgrad_infershape.cpp:31-40）。dtype 来源于输入 var。这是算子唯一注册的输出端口（def.cpp 仅 Output("var")，port_index=0，inplace_of_input_index=0），框架把 var_out alias 到 var 输入 GM。

operator_model 的 outputs 数组中还记录了 m、v、vhat 三项，但它们的 is_registered_port 均为 false —— 这三者是算法性 inplace：kernel 直接把新值 DataCopyPad 写回其输入 GM，没有独立输出端口，仅作语义记录。mapper 的输出空间只构造 var 这 1 项，禁止把 m/v/vhat 写入 outputs（否则输出端口数与 def 注册不符，TTK 的 output_shapes/output_dtypes/output_formats 会与算子元信息冲突）。

## 属性

### 属性参与性判定

算子仅有一个属性 use_locking（bool，默认 false，def.cpp:117）。按判定方法逐一检查三个来源：S2P1_path_list.json 明确记录「use_locking 属性被解析写入 TilingData.useLocking (tiling_arch35.cpp:240)，但 kernel 侧从未读取 —— 语义占位，不构成 mode 分支」，且「不影响任何路径分支」；tiling 源码中 ParseUseLocking 只是把属性值转成 0/1 存入 TilingData，没有任何 shape/tiling 计算依赖它；kernel dispatch 文件的 TILING_KEY_IS 块内也没有出现该变量。三个来源全部未出现该变量参与分支 → **不参与**。因此 use_locking 被忽略：不生成属性段落，不写入 params，让算子使用注册的默认行为。

### const input 处理

def.cpp 中 beta1_power（:64）、beta2_power（:71）、lr（:78）、beta1（:85）、beta2（:92）、epsilon（:99）六个输入均标记了 `.ValueDepend(REQUIRED, DependScope::TILING)`，全部是 const input。它们的值在 host tiling 阶段被 ReadScalarTensor 直读（tiling_arch35.cpp:147-169），写入 TilingData 的 beta1Power/beta2Power/lr/beta1/beta2/epsilon 字段。若这些值不经 params 传给 TTK，liboptiling.so 在 tiling 阶段读取 const 数据会拿到空指针而崩溃，因此六者的值必须写入 params。

它们的 shape 与 dtype 仍保留在 input_shapes / input_dtypes 中（TTK 需要 tensor 元信息）。

### const input.beta1_power
- shape: `(1,)`（固定）
- dtype: 由 var_dtype 决定（float32）
- 值映射：`beta1_power[0]` → `case["beta1_power"]`
- 构造方式：case 中的 beta1_power 字段直接透传
- 写入 `params["beta1_power"]`

### const input.beta2_power
- shape: `(1,)`（固定）
- dtype: 由 var_dtype 决定（float32）
- 值映射：`beta2_power[0]` → `case["beta2_power"]`
- 构造方式：case 中的 beta2_power 字段直接透传
- 写入 `params["beta2_power"]`

### const input.lr
- shape: `(1,)`（固定）
- dtype: 由 var_dtype 决定（float32）
- 值映射：`lr[0]` → `case["lr"]`
- 构造方式：case 中的 lr 字段直接透传
- 写入 `params["lr"]`

### const input.beta1
- shape: `(1,)`（固定）
- dtype: 由 var_dtype 决定（float32）
- 值映射：`beta1[0]` → `case["beta1"]`
- 构造方式：case 中的 beta1 字段直接透传
- 写入 `params["beta1"]`

### const input.beta2
- shape: `(1,)`（固定）
- dtype: 由 var_dtype 决定（float32）
- 值映射：`beta2[0]` → `case["beta2"]`
- 构造方式：case 中的 beta2 字段直接透传
- 写入 `params["beta2"]`

### const input.epsilon
- shape: `(1,)`（固定）
- dtype: 由 var_dtype 决定（float32）
- 值映射：`epsilon[0]` → `case["epsilon"]`
- 构造方式：case 中的 epsilon 字段直接透传
- 写入 `params["epsilon"]`

## 网络用例映射

S2P1_low_configs.json 的每条 config 含 network_name、layer_context、shapes、dtypes 四个字段。shapes 是一个 dict，包含 var_shape、m_shape、v_shape、vhat_shape、grad_shape 五个同规模数据张量的真实网络形状，以及 beta1_power_shape 等 6 个恒为 [1] 的标量形状。字段对应关系如下。

**var_shape（直接映射）**：config 的 shapes.var_shape 直接映射为算子参数 var_shape，原样透传。网络用例的价值就在于保留真实网络中的原始 rank 与逐维取值（如 BERT word embedding 的 [30522,768]、ResNet50 stem conv 的 [64,3,7,7]），因此不对它做 balanced 分解重构。mapper 的 var 构造分支在检测到 case 中存在 var_shape 字段时优先采用该显式形状，跳过由 totalNum 分解的路径。

**totalNum（乘积映射）**：config 的 shapes.var_shape 各维乘积映射为算子参数 totalNum。这与 tiling 侧 `*totalNum = varShape.GetShapeSize()` 的语义一致，保证 network case 与 path case 的 totalNum 字段含义统一，也让 validate_config 的元素总数校验对 network case 同样生效。

**m_shape / v_shape / vhat_shape / grad_shape（忽略）**：config 中这四个字段的值与 var_shape 恒等，而算子侧 m/v/vhat/grad 已由 sync_with var 决定，故不映射为独立的 case 字段，由 mapper 从 var_shape 复制得到。

**6 个标量的 shape 字段（忽略）**：config 的 beta1_power_shape 等 6 个字段恒为 [1]，与算子侧「标量 shape 固定 (1,)」的规格完全一致，无需映射，由 mapper 直接构造。

**dtypes（dtype 映射）**：config 的 dtypes 字段（字符串 "float32"）直接映射为算子的 dtype 控制参数 var_dtype，值原样透传。全部 18 条网络配置的 dtypes 均为 float32，与 §dtype 的合法取值一致。

**6 个控制标量的值（default 补全）**：low_config 只描述网络的形状与 dtype，不含 Adam 控制标量的取值。按 §各参数语义详解 的默认值补全：beta1_power=0.9、beta2_power=0.999、lr=0.001、beta1=0.9、beta2=0.999、epsilon=1e-08。这些是各网络训练脚本的典型超参，且全部落在各自的 value_domain 内。不做随机采样。网络用例统一取 beta1_power=0.9 走 K1 路径 —— K2（beta1_power=1.0）是白盒除零保护分支，由 path 用例覆盖，不属于真实网络场景。

**tensor_count**：本算子没有 DYNAMIC 输入（全部 11 个输入均为 REQUIRED），不涉及 tensor_count 映射。

**_group**：所有网络用例的 _group 固定为 "network"。

**元数据**：config 的 network_name 与 layer_context 是网络侧的溯源信息，不是算子参数，禁止写入 params。它们在 mapped JSON 的顶层分别附加为 _source 与 _reason。

## 验证规则（指导 S5_verify_mapper.py 生成）

| 层 | 检查内容 | 推导来源 |
|----|---------|---------|
| L1 | var 的 ndim ∈ [1,8]；5 个数据张量元素总数相等且等于 totalNum；6 个标量 shape 恒为 (1,)；所有 tensor dtype 一致；outputs 只含 var 且与输入 var 同 shape 同 dtype；6 个 const 标量值已写入 params | 本文档 §shape 构造参数~§输出 tensor |
| L2 | outputs key 集合 == {"var"}（唯一 is_registered_port=true 的输出）；dtype ∈ inputs[*].dtype.values；var rank ∈ [1,8]；标量 rank ∈ [1,1] | S2P1_operator_model.json |
| L3 | var/m/v/vhat/grad 的 GetShapeSize() 相同（只比元素总数）；标量 shape=(1,)；format ND | operator_model.shape.constraints |
| L4 | NPU e2e（调用算子 API 检查 output shape） | 运行时 |

## 5d high 展开策略（主 Agent 修订）

skill 默认的 5d 是「low 全量 base × (one-hot 全部输入 + all_* 统一)」。本算子按下述两条**有依据的**调整收敛到约 1000 条上板预算，二者均**不降低**覆盖度。

### 调整 1：6 个 const 标量不做 one-hot 展开

**依据（TTK 源码）**：`ops-test-kit/ttk/core_modules/npu/op/input_generation.py:257-259` 的输入生成顺序为

```
__realtime_random_input(context)            # 依 input_data_ranges 随机生成
__override_inputs_from_attributes(context)  # :125-131 用 attributes 中同名 key 逐个覆写该输入
<__input__ plugin>                          # 本算子无此插件
```

`beta1_power/beta2_power/lr/beta1/beta2/epsilon` 六者是 `ValueDepend(REQUIRED, TILING)` const input，其值经 params → CSV `attributes` 传递。由于**覆写发生在随机生成之后**，对它们设 `_data_range` 是**空操作**：无论标 zero/tiny_pos/…，最终落到 kernel 与 golden 的值恒为 attributes 里钉定的值。

**实测**：调整前这 6 个标量的 one-hot 产出 **1224 条**（占 high 的 36%）「仅 id 不同、实际输入完全相同」的重复用例，且 id 具误导性——`case00000_beta1_power_zero` 的 `beta1_power` 实为 0.9。上一轮存量 CSV 正是如此（864 条空转）。

**覆盖度不受损**：这 6 个标量的取值覆盖由 S2P2 路由维度承担——`beta1_power` 取 0.1/0.5/0.9（K1）与 1.0（K2 除零保护）覆盖两条路径；其余 5 个标量无分支语义（不参与任何 if）。

> `all_*` 统一展开仍保留原逻辑：其 allowed 交集仍计入标量的 `value_domain`，故交集为 `{tiny_pos, all_ones}`（2 条）。

### 调整 2：high 展开 base 取代表性子集

**依据（kernel 源码）**：`data_range` 是逐元素**数值域**维度；而本算子的代码路径完全由 `totalNum`（分核 / UB 切分 / loopCount）与 `beta1_power`（denom 分支）决定，二者与元素数值无关。VF body 对每个元素执行同一串定长指令（kernel.h:256-292），**不存在依数值取值的分支**。故「data_range × 全部 path shape」的完全交叉不产生新信息：同一标签在 totalNum=8 与 totalNum=786433 上走的是同一段计算代码。

**base 选取**：

| base | 条数 | 理由 |
|------|------|------|
| 全部 network 用例 | 18 | 真实网络形状 + 真实数值分布，数值域验证主场 |
| 每条 reachable 非空路径各 1 条代表 | 4（T3K1/T3K2/T4K1/T4K2） | 保证每条路径仍完整见过全部 data_range 标签（含 K2 × 各数值域组合） |
| 空 tensor（T1K1 + `*_empty`） | 9 | 恒 normal，不展开（见调整 3） |

### 调整 3：空 tensor 不展开

`T1K1`（totalNum==0）与 8 条 `*_empty` 变体的数据张量元素数为 0，设 data_range 无任何可观测效果（kernel 在 `blockLength_==0` 时早退，kernel.h:231-233），展开只会得到 43 条完全相同的用例。故按「空 tensor 变体恒 normal」一并处理。

### 规模结算

```
每个非空 base 的变体数 = 1 (all_normal) + 2 (all_tiny_pos / all_all_ones) + 5 数据张量 × 8 = 43
high = (18 network + 4 path) × 43 + 9 空 tensor = 955
low  = 33 path + 18 network + 8 empty          =  59
总计 = 1014   ≈ 1000（4 小时预算，单例均值 ≤14.4s）
```

对照：若完全交叉则为 51 × 67 + 8 = 3425（实测值），其中约 1224 条标量空转 + 约 1250 条无新信息的 path×data_range 冗余，总量为预算的 3.4 倍。

### 展开后校验（实测）

| 校验项 | 结果 |
|--------|------|
| 标量 one-hot 行数 | **0** ✅ |
| `totalNum==0` 行数 | 9，全部 normal ✅ |
| var/m/v/vhat/grad 各自见到的 data_range 标签数 | 9/9（normal + 8 非 normal）✅ |
| 每条 reachable 非空路径的变体数 | T3K1/T3K2/T4K1/T4K2 各 43 ✅ |
