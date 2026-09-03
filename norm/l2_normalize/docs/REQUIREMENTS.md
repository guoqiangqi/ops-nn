# L2Normalize需求文档

> **文档状态**：需求分析完成，CP1已于2026-09-02获用户批准。
> **需求边界**：仅为Ascend 950PR/Ascend 950DT（DAV_3510、arch35）新增GE IR/registry invoke实现；不新增aclnn接口，不改变A2/A3既有行为。

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
|---|---|---|---|
| v1.0 | 初始需求分析，锁定REG_OP、canndev语义、产品范围和精度标准 | 2026-09-02 | Codex（需求分析） |

## 1. 需求背景

### 1.1 需求来源与场景

- **需求来源**：用户要求在950平台支持正向`L2Normalize`，只新增950代码，不能影响A2/A3行为。
- **场景类型**：单算子新增，不是现有正向算子的A5扩展。三仓中只有反向同族算子`L2NormalizeGrad`的实现。
- **目标调用链**：GE IR构图后通过registry invoke调用。
- **明确排除**：本需求不新增aclnn、torch_npu单算子、torch.compile或私有格式能力。

### 1.2 三仓调研与归仓结论

对`ops-nn`、`ops-math`、`ops-transformer`执行了以下只读检查：

1. 排除本次新建的空目标目录后，搜索正向`l2_normalize`/`L2Normalize`算子目录；
2. 搜索`OP_ADD(L2Normalize)`、正向Kernel入口、`OPTYPE l2_normalize`和aclnn符号；
3. 搜索同族算子目录。

| 仓库 | 正向L2Normalize实现 | 同族实现 | 证据与解释 |
|---|---|---|---|
| `ops-nn` | 无 | `norm/l2_normalize_grad` | `ops-nn/norm/l2_normalize_grad/`包含Host、Kernel、GE IR和arch35配置；`common/inc/op_graph/op_nn_proto_extend.h`虽有共享`REG_OP(L2Normalize)`声明，但没有对应正向Host/Kernel/API实现，不能视为已实现算子 |
| `ops-math` | 无 | 无 | 无正向目录、Host/Kernel注册或aclnn符号 |
| `ops-transformer` | 无 | 无 | 无正向目录、Host/Kernel注册或aclnn符号 |

因此归仓锁定为：

```text
ops-nn/norm/l2_normalize
```

`L2Normalize`属于归一化类神经网络算子；同族反向实现也位于`ops-nn/norm/l2_normalize_grad`。同族实现只用于确认归仓、arch35隔离方式和registry invoke工程形态，**不得**用其单轴限制或其当前公式注释覆盖本需求的正向权威契约。

三仓及canndev均未发现`aclnnL2Normalize`或正向`op_api`实现。根据用户规则，新算子不新增aclnn适配。

### 1.3 基线优先级

本需求按以下优先级判定：

1. **REG_OP和公开支持面真值**：`canndev/ops/built-in/op_proto/inc/nn_batch_norm_ops.h`中的内置`L2Normalize`。
2. **语义歧义真值**：canndev内置TBE实际计算代码；用户红线要求950与其实际语义一致。
3. **同族工程参考**：`ops-nn/norm/l2_normalize_grad`，仅用于仓目录和950隔离方式。
4. **业界一手资料**：PyTorch和TensorFlow官方文档，仅用于解释歧义，不改变canndev基线。

### 1.4 同名冲突处理

canndev存在两个同名原型，必须区分：

- **权威内置原型**：`canndev/ops/built-in/op_proto/inc/nn_batch_norm_ops.h`。它定义ND、1D-8D、FP16/FP32及`axis`/`eps`属性，是本需求唯一REG_OP基线。
- **禁止误用的旧定制样例**：`canndev/ops/contrib/op_proto/l2_normalize.h`。该样例只有FP16、NC1HWC0、固定形状`(1, 512, 1, 1)`，输入输出名也不同，属于旧contrib定制样例，不是本需求契约。

工作目录CANN 9.2.0中的`Ascend/cann-9.2.0/opp/built-in/op_proto/inc/nn_batch_norm_ops.h`与canndev权威文件逐字节相同，SHA-256均为：

```text
df00078e0d897e31e45a89e9ee020f5fe9b5b5b5d2c56a2dd39fce3c33c4b2c4
```

## 2. 运行环境与产品范围

### 2.1 产品和架构

| 项目 | 锁定值 |
|---|---|
| 目标产品 | Ascend 950PR、Ascend 950DT |
| 目标SocVersion | ASCEND950 |
| NpuArch | DAV_3510 |
| Device编译宏 | `__NPU_ARCH__=3510` |
| 仓库架构目录 | `arch35` |
| 目标配置名 | `ascend950` |
| 非目标产品 | Atlas A2/A3及其他架构；不得新增或改变其代码路径和配置 |

映射依据为`/workspace/cannbot-skills/ops/npu-arch/references/npu-arch-guide.md`和`npu-hardware-params.md`：Ascend950PR/DT对应DAV_3510，仓目录简写为arch35。

### 2.2 实际开发环境

已使用工作目录内CANN包运行`ascendc-env-check`：

| 项目 | 实测值 |
|---|---|
| 实机 | `Ascend950PR_9579` |
| NpuArch来源 | `3510`，asys |
| short_soc | `Ascend950` |
| CCE AIV/variant | `dav-c310-vec` / `dav_c310` |
| CANN | `9.2.0`，运行时依赖基线`9.2` |
| `ASCEND_HOME_PATH` | `/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0` |
| `ASCEND_OPP_PATH` | `/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/opp` |
| NPU数量 | 1 |
| 当前设备健康状态 | `Alarm`；不阻塞需求设计，但真实上板验收前必须处理，见`issues/issue_20260902_npu-health-alarm_01.md` |

### 2.3 架构隔离要求

- 只新增`arch35` Kernel/tiling和`ascend950`算子配置。
- 不改写A2/A3已有配置、Kernel选择、原型或运行行为。
- REG_OP属于跨产品公共IR契约，必须与权威基线完全一致；具体Kernel注册只面向`ascend950`。
- 核数、UB容量等不得硬编码，后续设计须从`PlatformAscendC`获取实际值。DAV_3510典型每AIV可用UB为248KB，但这不是可硬编码常量。

## 3. 调用方式

| 调用方式 | 本需求是否支持 | 说明 |
|---|:---:|---|
| GE IR / registry invoke | 是 | 唯一目标调用方式 |
| GE静态shape | 是 | ND、运行时rank为1-8 |
| GE已知rank动态shape | 是 | canndev有动态实现且A2 op-info标记`dynamicShapeSupport.flag=true`；仅允许运行时仍满足ND 1D-8D，此项不扩大公开shape/format能力 |
| GE动态rank | 否/不承诺 | 权威注释没有动态rank契约，L2Normalize op-info段也没有该能力标记；待CP1若有新增业务证据再变更 |
| ACLNN | 否 | 用户明确新算子不新增aclnn；无`aclnnL2Normalize`基线 |
| torch_npu单算子 | 否 | 不在需求范围 |
| torch.compile入图 | 否 | 不在需求范围 |

## 4. 算子规格

### 4.1 基本信息

- **算子名称**：`L2Normalize`
- **算子目录名**：`l2_normalize`
- **仓规划**：`ops-nn/norm/l2_normalize`
- **功能**：沿`axis`指定的一个或多个维度计算平方和，以`eps`作为**平方和**下限，取平方根作为分母，再对输入归一化。

### 4.2 锁定数学语义

设输入为$x$，输入rank为$r$，`axis`规范化后的轴集合为$A$。负轴$a$按$a+r$转为非负轴；多轴归约保留归约维以便广播。

当$A\ne\varnothing$时：

$$
s=\sum_{a\in A}x^2\quad(\mathrm{keepdims}=\mathrm{true})
$$

当$A=\varnothing$时，不执行归约，Reduce DSL返回输入恒等变换，因此：

$$
s=x^2
$$

最终输出为：

$$
y=\frac{x}{\sqrt{\max(s,\mathrm{eps})}}
$$

其中`max`为逐元素最大值，分母按输入shape广播。该公式逐式对应canndev内置TBE：`vmul/reduce_sum -> vmaxs(eps) -> vsqrt -> broadcast -> vdiv`。

#### FP16中间精度

canndev在平台支持FP32 Vector计算时先将FP16输入转为FP32，平方、归约、下限、开方和除法均以FP32执行，最后转回FP16。950实现应保留这一数值意图；FP32输入输出保持FP32。

### 4.3 PyTorch注释与实际语义歧义（CP1人工必看）

权威头文件公开注释宣称兼容PyTorch Normalize，并把`eps`描述为归一化下限；但三方公式并不相同：

| 基线 | 公式 | 默认轴 |
|---|---|---|
| canndev实际TBE | $x/\sqrt{\max(\sum x^2,\mathrm{eps})}$ | `{}`；实际是不归约 |
| TensorFlow官方`tf.math.l2_normalize` | $x/\sqrt{\max(\sum x^2,\mathrm{epsilon})}$ | `axis=None` |
| PyTorch官方`F.normalize`（p=2） | $x/\max(\sqrt{\sum x^2},\mathrm{eps})$ | `dim=1` |

一手资料：

- [PyTorch `torch.nn.functional.normalize`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html)
- [TensorFlow `tf.math.l2_normalize`](https://www.tensorflow.org/api_docs/python/tf/math/l2_normalize)

**锁定结论**：用户红线要求950与canndev实际功能和语义一致，因此实现及Golden必须使用canndev/TensorFlow式公式，不能改成PyTorch式。提及TensorFlow只用于公式交叉验证，不代表新增TensorFlow调用适配；canndev的空`axis`默认也不同于TensorFlow的`axis=None`。复杂歧义跟踪见`../issues/issue_20260902_l2normalize-contract-ambiguity_01.md`。

### 4.4 输入输出规格

| 名称 | 输入/输出 | shape | dtype | format | 关系 |
|---|---|---|---|---|---|
| `x` | 输入 | ND，rank 1-8 | FLOAT16、FLOAT32 | ND | 唯一输入 |
| `y` | 输出 | 与`x`完全相同 | 与`x`完全相同 | ND | 唯一输出 |

约束：

- 只支持公有ND格式；不支持NC1HWC0、NDC1HWC0或其他私有格式。
- 不增加NCHW、NHWC、NCDHW、NDHWC等独立format声明；它们若作为逻辑维序使用，仍以ND描述符进入本算子。
- 不支持标量（0D）和rank大于8的Tensor。
- 输出不存在广播扩形或dtype提升，必须与输入shape/dtype相同。

### 4.5 数据类型支持

| dtype | 支持 | 说明 |
|---|:---:|---|
| FLOAT16 (`DT_FLOAT16`) | 是 | 建议FP32中间计算，输出转回FP16 |
| FLOAT32 (`DT_FLOAT`) | 是 | FP32计算和输出 |
| BFLOAT16及其他类型 | 否 | 不在权威REG_OP中，禁止自行扩展 |

### 4.6 属性规格与边界

| 属性 | REG_OP类型 | 默认值 | 锁定语义 |
|---|---|---|---|
| `axis` | `ListInt` | `{}` | 一个或多个归一化轴；负轴合法；空列表是不归约，不是reduce-all |
| `eps` | `Float` | `1e-4f` | 平方和的逐元素下限，位于`sqrt`内部 |

#### axis判定

| 场景 | 需求结论 | 证据/说明 |
|---|---|---|
| 省略`axis` | 使用精确默认值`{}` | 权威REG_OP |
| `axis={}` | 支持；$s=x^2$ | Reduce DSL在空轴时执行`vmuls(input, 1)`，不做归约 |
| 单轴 | 支持 | 公开类型和TBE实现 |
| 多轴 | 支持 | `ListInt`；canndev ST含2轴、4轴用例 |
| 负轴 | 支持 | 合法范围$[-r,r-1]$；classifier按rank转正 |
| 重复轴 | 实际兼容但不作为公开能力宣传 | classifier使用`list(set(axis))`去重；950实现应保持等价结果，可纳入兼容性测试，但README/API文档不得把重复轴写成承诺能力 |
| 轴顺序 | 数学上按集合处理 | 归约结果与轴排列无关；实现可规范化 |
| 越界轴 | 不支持，应报参数错误/返回失败 | canndev静态和动态入口均校验$a\in[-r,r-1]$ |

#### eps判定

- `eps`是任意`Float`属性，默认值必须精确为`1e-4f`。
- 权威REG_OP和canndev实际TBE均没有`eps > 0`、有限值或范围校验，950 Host不得新增此类值域拦截，以免缩窄基线能力。
- `eps <= 0`、NaN、`+Inf`、`-Inf`按上述`max -> sqrt -> div`浮点计算路径处理；测试需覆盖这些异常数值。NaN下`max`的设备指令传播细节必须由实测锁定，需求阶段不臆造额外结果规则。
- **2026-09-03 设备实测（probe 战役，`tests/st/probe/probe_result.md`）**：950 纯浮点路径无拦截，全部调用成功——x 全/混合 NaN → 输出全 NaN；x 全 ±Inf → 输出全 NaN（Inf/Inf）；eps=NaN → 全 NaN（max 指令 NaN 传播）；eps=+Inf → 输出全 0（有限值/Inf）；eps=-Inf → 正常归一化（max(s,-Inf)=s）；eps=0 且 x 全零 → 全 NaN（0/0 零分母）。

### 4.7 空Tensor与动态shape

| 项目 | 结论 |
|---|---|
| 空Tensor（任一维为0） | **2026-09-03 设备实测（probe 战役）**：Ascend950 真机 GE IR 调用**成功**，返回空输出 Tensor（shape 同输入 [0,4]），不报错、无数据访问。探测证据：`tests/st/probe/probe_result.md`。README 支持面可按"调用成功、输出空 Tensor"描述；对应 spec boundary empty_tensor 的 target_assertion 已按实测更新 |
| 已知rank动态维 | 支持；rank固定为1-8，运行时各维及输出shape与输入一致 |
| 动态rank | 不承诺；不是当前锁定范围 |
| 未知shape推导 | canndev `OneInOneOutDynamicInfer`会把输入shape、shape range和dtype传播到输出；950 Host推导应保持同样的一进一出关系 |

### 4.8 精度要求

依据`/workspace/cannbot-skills/ops/ops-precision-standard/references/float_compute.md`，采用混合容差逐元素判定：

$$
|actual-golden|\le atol+rtol\times|golden|
$$

同时满足`matched_ratio >= 0.99`和`max_abs_error <= max_abs_error_limit`才通过。

| 输出dtype | rtol | atol | required matched ratio | max_abs_error_limit |
|---|---:|---:|---:|---:|
| FLOAT16 | $2^{-9}$（约1.953125e-3） | $2^{-9}$（约1.953125e-3） | 0.99 | $\max(10^{-1},32\times2^{-10})=10^{-1}$ |
| FLOAT32 | $2^{-10}$（约9.765625e-4） | $2^{-16}$（约1.525879e-5） | 0.99 | $\max(10^{-2},32\times2^{-23})=10^{-2}$ |

Golden要求：

- 使用CPU FP64/高精度实现，严格执行本节锁定的canndev公式；不能直接调用PyTorch `F.normalize`充当Golden。
- 负轴先按rank转正；多轴按集合归约并`keepdims=true`；空`axis`不归约。
- 在FP64中依次执行平方、求和、`max(sum, eps)`、开方和除法，避免复刻被测Kernel的低精度误差。
- NaN/Inf类用例除混合容差外，单独校验分类和传播行为。

## 5. ACLNN API接口定义

### 5.1 适用性结论

**不适用。本需求不新增`aclnnL2NormalizeGetWorkspaceSize`或`aclnnL2Normalize`。**

原因：

1. 三仓及canndev没有可复用的正向L2Normalize aclnn接口；
2. 用户明确规定三仓不存在的新算子不新增aclnn适配；
3. 本需求调用方式仅为GE IR/registry invoke。

### 5.2 函数声明

无。禁止为满足模板而杜撰两段式aclnn原型。

### 5.3 参数与返回值

无aclnn参数和返回值。IR参数见第4节和第6节。

### 5.4 审计文档

`docs/aclnnL2Normalize.md`仅用于满足工作流交付件审计并记录“不适用”结论，不代表接口存在、计划新增或可被调用。

## 6. 图模式IR定义

### 6.1 REG_OP逐token锁定

下列代码块必须与权威基线保持名称、顺序、类型和默认值完全一致：

```cpp
REG_OP(L2Normalize)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(axis, ListInt, {})
    .ATTR(eps, Float, 1e-4f)
    .OP_END_FACTORY_REG(L2Normalize)
```

禁止的变更包括但不限于：

- 把输入/输出名改成contrib样例的`input_data_gm`/`output_data_gm`；
- 把`axis`改名为`dim`、改成`Int`、改默认值为`{1}`或调整到`eps`之后；
- 把`eps`改名为`epsilon`、改类型或修改`1e-4f`字面值；
- 改变dtype顺序、增加BF16、增加私有format或增删输入输出。

### 6.2 推导规则

- `y.shape = x.shape`，包括已知rank动态shape和shape range传播。
- `y.dtype = x.dtype`。
- `y.format = ND`。
- rank必须为1-8。

## 7. 性能要求

用户未提供延迟、带宽、利用率或对标加速比等硬指标，本阶段不承诺任何未经给出的性能数字。

后续设计应：

- 先满足完整功能、语义和精度契约；
- 在Ascend950PR_9579上采集真实性能数据后再建立基线；
- 覆盖单轴/多轴、连续归约轴/非连续归约轴、短轴/长轴和FP16/FP32场景；
- 不得以牺牲公开支持面或改变`eps`语义换取性能。

## 8. 约束与要求

### 8.1 计算约束

- 归约必须保留维度或等价广播，确保输出shape不变。
- FP16建议采用FP32中间计算，与canndev数值路径一致。
- `eps`作用于平方和、位于开方内部，禁止移动到开方外部。
- 空`axis`必须走逐元素公式，禁止隐式替换为全轴归约或默认轴1。

### 8.2 资源约束

- 核数、UB和其他片上资源运行时获取，不硬编码DAV_3510典型值。
- 只使用ND公有格式，不为私有格式增加转换或分支。
- 当前未给出workspace上限；若后续设计需要workspace，必须在设计文档中给出必要性、大小公式和上限分析。

### 8.3 确定性

- 相同输入、属性、shape、tiling和运行环境下应产生可复现输出。
- Reduce并行拆分应保持稳定累加次序；不同合法实现或tiling之间不要求额外的跨实现bitwise一致，但都必须通过第4.8节精度标准。

### 8.4 兼容性红线

- 正向语义必须与canndev实际TBE公式一致。
- REG_OP必须与权威基线逐token一致。
- 只新增arch35/ascend950配置，不改变A2/A3。
- 不新增aclnn。
- 不把contrib旧样例、私有格式或未经公开的更强能力写入产品支持面。

## 9. 可行性评估

| 维度 | 结论 | 依据 |
|---|---|---|
| 功能可行性 | 可行 | 计算由平方、ReduceSum、标量Max、Sqrt、广播和Div组成，适合DAV_3510 Vector Core |
| dtype可行性 | 可行 | 仅FP16/FP32；canndev已有FP32中间计算路径，同族grad已有arch35 FP16/FP32工程形态 |
| 多轴可行性 | 可行但需重点设计 | canndev静态/动态实现和ST均覆盖多轴；950需处理任意轴组合和非连续归约 |
| 动态shape可行性 | 可行（已知rank） | canndev动态实现、op-info和一进一出动态推导均有证据 |
| 工程隔离 | 可行 | 同族`l2_normalize_grad`展示了`SUPPORT_COMPUTE_UNIT=ascend950`、`TILING_DIR=arch35`和aclnn排除形态 |
| aclnn | 不适用 | 用户明确排除且无基线接口 |
| 风险 | 可控，需CP1确认 | 公式注释冲突、空axis、eps特殊值、重复轴宣传边界、空Tensor和动态rank边界 |

## 10. CP1人工必看清单

以下项目必须在进入详细设计前人工确认：

1. **公式红线**：确认使用$x/\sqrt{\max(\sum x^2,eps)}$，不使用PyTorch的$x/\max(\sqrt{\sum x^2},eps)$。
2. **eps含义**：确认`eps`是平方和下限、默认`1e-4f`，不增加`eps > 0`或有限值拦截。
3. **空axis**：确认默认`{}`表示不归约、逐元素归一化，不表示reduce-all或默认dim=1。
4. **axis范围**：确认单轴、多轴和负轴为公开能力；重复轴保持实际去重结果但不作为对外承诺能力。
5. **动态边界**：确认支持已知rank动态维；动态rank不承诺；空Tensor在探测前不对外承诺。
6. **格式和dtype**：确认仅ND 1D-8D、FP16/FP32，输出同shape/dtype，不新增私有格式或BF16。
7. **调用范围**：确认仅GE IR/registry invoke，不新增aclnn。
8. **产品隔离**：确认只新增arch35/ascend950，不修改A2/A3行为。

## 11. 可追溯证据

### 11.1 本地一手源码

| ID | 路径 | 支撑结论 |
|---|---|---|
| E1 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/op_proto/inc/nn_batch_norm_ops.h` | 权威公开契约和精确REG_OP |
| E2 | `/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/opp/built-in/op_proto/inc/nn_batch_norm_ops.h` | 工作目录CANN 9.2.0原型与E1逐字节一致 |
| E3 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/contrib/op_proto/l2_normalize.h` | 同名旧contrib冲突样例，证明其输入名、FP16/NC1HWC0/固定shape均不适用 |
| E4 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/tbe/impl/l2_normalize.py` | 静态实际公式、FP16转FP32、dtype/axis范围校验 |
| E5 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/tbe/impl/dynamic/l2_normalize.py` | 动态实际公式、分类器入口和动态shape实现 |
| E6 | `/workspace/cannbot-debug/L2Normalize/canndev/auto_schedule/python/tbe/dsl/classifier/norm_classifier.py` | axis去重、负轴转正、rank上限8 |
| E7 | `/workspace/cannbot-debug/L2Normalize/canndev/auto_schedule/python/tbe/dsl/compute/reduce.py` | 空axis时归约退化为`vmuls(input, 1)` |
| E8 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/tbe/op_info_cfg/ai_core/ascend910b/aic-ascend910b-ops-info.ini` | 输入输出ND/FP16/FP32、axis/eps、dynamicShapeSupport |
| E9 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/op_proto/nn_batch_norm_ops.cc`和`op_proto/util/util.cc` | 输出shape/range/dtype从输入传播 |
| E10 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/tests/st/L2Normalize/` | 单轴、多轴、FP16/FP32和动态维测试证据 |
| E11 | `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize_grad/` | 三仓唯一同族实现及ops-nn/norm、arch35工程形态 |
| E12 | `/workspace/cannbot-debug/L2Normalize/ops-nn/common/inc/op_graph/op_nn_proto_extend.h` | ops-nn已有共享IR声明，但不是正向算子实现 |
| E13 | `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/docs/LOG.md` | 用户完整原始需求和环境检查记录 |

### 11.2 官方一手资料

- [PyTorch `F.normalize`官方文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html)：$v/\max(\|v\|_p,eps)$，默认`dim=1`。
- [TensorFlow `tf.math.l2_normalize`官方文档](https://www.tensorflow.org/api_docs/python/tf/math/l2_normalize)：$x/\sqrt{\max(\sum x^2,epsilon)}$，`axis=None`为默认。
- [昇腾950 NPU架构白皮书](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf)：Ascend950PR/DT架构能力一手资料。

## 12. 需求验收标准

- REG_OP与第6.1节代码块逐token一致。
- Ascend950PR/DT上通过GE IR/registry invoke调用，A2/A3行为不变。
- ND 1D-8D、FP16/FP32、单轴/多轴/负轴/空axis语义均满足本文。
- 输出shape/dtype与输入一致。
- Golden采用FP64 canndev公式，并满足第4.8节混合容差和最大绝对误差双门槛。
- `eps`不新增值域拦截；异常值测试有明确记录。
- 无`aclnnL2Normalize*`实现或伪接口文档。
- 未给出性能硬指标前，不以任何数值作为验收承诺。
