# lp_norm_reduce设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人（gitId） |
| --- | --- | --- | --- |
| v1.0 | 基于主动兼容旧GEIR链的`spec.yaml`生成初始方案设计 | 2026-08-29 | raoliang_sac |

## 1. 概述

### 1.1基本信息

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `lp_norm_reduce`（GEIR：`LpNormReduce`） |
| 算子类别 | Reduction |
| 范式 | Reduction、DynamicShape |
| 条件范式路由 | 无 |
| 支持数据类型 | `float16 -> float16`、`float32 -> float32`、`bfloat16 -> bfloat16` |
| 目标芯片 | Ascend950PR、Ascend950DT |
| 目标架构 | DAV_3510 / arch35 |
| 编程框架 | AscendC |
| 生命周期 | deprecated；仅用于主动兼容旧图 |

架构来源标签：`[RegBase-native]`仅表示DAV_3510上实际使用`__simd_vf__`/`RegTensor`的实现，`[DAV3510-SIMT]`表示arch35专属SIMT实现，`[compat]`表示只用于恢复旧ABI/历史语义的证据，`[general]`表示MemBase、公共调度或与架构无关的通用约束。“旧图兼容”仅指GEIR ABI和数学语义兼容，不表示复用旧架构实现。

### 1.2算子功能

`LpNormReduce`是旧Lp范数拆分链的前半段，只计算归约中间量，不执行最终的`1/p`次根，也不消费`epsilon`。`axes`为空表示全轴归约；负轴按运行时rank规范化，重复轴去重；`keepdim`控制归约轴是否以长度1保留。该兼容实现的唯一可达入口是GE图。它不创建同名aclnn接口。

### 1.3数学公式

令规范化并去重后的轴集合为 \(A\)，\(a=|x|\)，则输出为：

\[
y=\begin{cases}
\operatorname{count\_nonzero}(x, A), & p=0 \\
\sum_A a, & p=1 \\
\sum_A a^p, & p\ge 2,\ p\ne 2147483647 \\
\max_A a, & p=2147483647 \\
\min_A a, & p=-2147483648.
\end{cases}
\]

除`INT32_MIN`负无穷哨兵外，有限负`p`非法。`INT32_MAX`是正无穷哨兵而不是有限阶；`2147483648`至`INT64_MAX`仍按有限整数阶处理。有限`p`的空归约域使用加法单位元0；两个无穷哨兵遇到空归约域时报错。`epsilon`是旧ABI保留属性，在本算子中为数值no-op。

### 1.4 spec.yaml一致性映射

| spec字段 | 设计承接位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| `op.paradigm_groups` | §1.1、§3.1 | 已承接 | spec未声明组合组；按Reduction + DynamicShape单算子实现 |
| `reduction` | §3.2、§3.4、§3.5 | 已承接 | `axes`属性驱动Host规范化和ReduceSch模板 |
| `dtype_policy.supported_combinations` | §1.1、§3.2、§3.5 | 已承接 | 三种输入输出同dtype，FP32中间计算 |
| `outputs[].shape_rule` / `broadcast` | §2.3、§3.4、§3.5 | 已承接 | 运行时axes/keepdim推导；无广播 |
| `math_semantics.formula` / `reference_oracle` | §1.3、§3.5、§5.2 | 已承接 | kernel分支与公式一致；golden由torch基础算子拼接 |
| `boundary_conditions` / `extreme_inputs` | §3.4、§3.5、§5.4 | 已承接 | 覆盖标量、空Tensor、轴校验、全量int64 `p` |
| `numerical_tolerance.per_dtype` | §5.2 | 已承接 | 按三种dtype的mixed tolerance验收 |
| `determinism` | §4.1、§5.2 | 已承接 | 树形归约，不新增bitwise顺序承诺 |

## 2. 架构设计

### 2.1逻辑视图

| 层次 | 职责 | 核心文件 |
| --- | --- | --- |
| `op_api` | 不交付；需求明确为GEIR-only，`ACLNNTYPE=aclnn_exclude`，不新增aclnn L2/L0 | — |
| `op_graph` | 复用公共`LpNormReduce` IR并注册数据类型推导；私有头仅作兼容转发，避免重复定义原型 | `common/inc/op_graph/op_nn_proto_extend.h`、`op_graph/lp_norm_reduce_proto.h`、`op_graph/lp_norm_reduce_graph_infer.cpp` |
| `op_host` | 注册三种dtype，推导shape/dtype；校验rank、axes、`p`与空归约域；生成ReduceSch TilingKey/TilingData | `op_host/lp_norm_reduce_def.cpp`、`op_host/lp_norm_reduce_infershape.cpp`、`op_host/arch35/lp_norm_reduce_tiling.cpp` |
| `op_kernel` | 基于ReduceSch执行多轴归约；一般整数阶通过SIMT自定义DAG节点做无损整数快速幂 | `op_kernel/lp_norm_reduce.cpp`、`op_kernel/arch35/lp_norm_reduce_dag.h` |

接口严格为一个输入`x`、一个输出`y`，属性依次为`p:Int`、`axes:ListInt`、`keepdim:Bool`、`epsilon:Float`。构建配置使用`aclnn_exclude`，不生成或手写`op_api`。

### 2.2开发视图

```text
norm/lp_norm_reduce/
├── CMakeLists.txt
├── README.md
├── docs/
│   ├── REQUIREMENTS.md
│   ├── spec.yaml
│   ├── DESIGN.md
│   ├── PLAN.md
│   └── TEST.md
├── op_graph/
│   ├── lp_norm_reduce_proto.h
│   └── lp_norm_reduce_graph_infer.cpp
├── op_host/
│   ├── lp_norm_reduce_def.cpp
│   ├── lp_norm_reduce_infershape.cpp
│   ├── config/ascend950/lp_norm_reduce_binary.json
│   └── arch35/lp_norm_reduce_tiling.cpp
├── op_kernel/
│   ├── lp_norm_reduce.cpp
│   └── arch35/
│       ├── lp_norm_reduce_dag.h
│       ├── lp_norm_reduce_tiling_data.h
│       └── lp_norm_reduce_tiling_key.h
└── tests/
    ├── ut/op_host/
    └── st/arch35/
```

### 2.3运行视图

1. GE根据IR创建`LpNormReduce`节点，Host推导输出shape/dtype。
2. Tiling读取运行时shape、dtype与属性，规范化轴并选择七类`p`模板；ReduceSch根据A/R pattern计算核间切分、UB tile和必要workspace。
3. Kernel将GM `x`分块搬入UB，FP16/BF16先Cast到FP32。
4. DAG执行非零判断、Abs、定次乘法或一般整数快速幂，再由ReduceSch做sum/max/min；中间归约使用FP32。
5. 结果Cast回输入dtype并写回GM `y`。有限空归约域由ReduceSch输出0；非归约零维产生空输出；无穷哨兵空归约域在Host阶段拒绝。

### 2.4用户视图

用户只能通过GE图模式创建旧`LpNormReduce`节点。已固化旧图可继续执行；FLOAT16/FLOAT可与
目标CANN随包提供、ABI匹配的旧`LpNormUpdate`组成完整链。BFLOAT16只属于Reduce单节点能力，
当前旧Update不支持该dtype。新拆分图应迁移到`LpNormReduceV2 + LpNormUpdateV2`，完整norm应
使用`LpNormV2`。本设计不承诺也不创建`aclnnLpNormReduce`，也不修改`LpNormUpdate`。

## 3. 实现方案

### 3.1技术路径决策

`[general]`主路径采用ReduceSch + DAG：多轴动态归约复用DAV_3510公共`ReduceSch`实现，常见`p`使用MemBase DAG向量算子。`[DAV3510-SIMT]`一般有限整数`p`在DAG中嵌入`asc_vf_call` SIMT节点，逐元素使用`uint64_t`二进制快速幂，最多63轮，避免把`int64_t p`降为float；归约和搬运仍由ReduceSch管理。`[compat]`分支语义来自旧GEIR链，但设备实现不复用旧架构代码。

### 3.2模板划分总览

| 模板ID | 触发条件 | dtype覆盖 | shape/layout覆盖 | 存在原因 |
| --- | --- | --- | --- | --- |
| 0 / `P0` | `p == 0` | FP16/FP32/BF16 | rank 0~8、ND、动态axes | 非零计数后sum |
| 1 / `P1` | `p == 1` | FP16/FP32/BF16 | 同上 | Abs + sum快路径 |
| 2 / `P2` | `p == 2` | FP16/FP32/BF16 | 同上 | `x*x` + sum，省去通用幂 |
| 3 / `P3` | `p == 3` | FP16/FP32/BF16 | 同上 | 两次Mul的固定链 |
| 4 / `PNInf` | `p == INT32_MIN` | FP16/FP32/BF16 | 同上，空归约域除外 | Abs + min |
| 5 / `PInf` | `p == INT32_MAX` | FP16/FP32/BF16 | 同上，空归约域除外 | Abs + max |
| 6 / `POther` | 其他有限`p >= 4` | FP16/FP32/BF16 | rank 0~8、ND、动态axes | 完整int64指数快速幂 + sum |

有限负`p`不进入Kernel；在Host阶段返回`attribute_value_out_of_range`。

### 3.3 TilingData结构体

```cpp
struct LpNormReduceTilingData {
    Ops::Base::ReduceOpTilingData reduceTiling;
    int64_t p;
};
```

`reduceTiling`承载pattern、核间/核内切分、循环、workspace和空Tensor信息；`p`仅供`POther`的SIMT快速幂节点使用，并按64位原值下发。模板编号编码在现有Reduce TilingKey中，不重复写入TilingData。

### 3.4 Host侧Tiling方案

1. 校验`x/y`同dtype，且dtype为FLOAT16、FLOAT或BFLOAT16；格式为ND，逻辑rank为0~8。
   图推导只把-1当作unknown dim，其他负维拒绝。执行期`x`的logical/storage shape均须具体，
   非标量时rank和每一维完全相同；为保证ReduceSch分段规模可表示，所有非零维度的乘积
   （含空Tensor）不得超过`INT64_MAX`。
2. 使用逻辑rank校验属性轴。空axes映射为全部逻辑轴；rank-0的空axes在物理标量形状 `[1]`上映射为轴0；rank-0的任何显式轴均非法。负轴规范化，重复轴按首次出现去重。
3. 按`axes/keepdim`重算输出形状。执行期`y`的logical/storage shape必须与推导结果逐维一致
   且具体。InferShape保持canonical rank-0标量 `[]`；执行期同时接受旧GEIR/Kernel直调把同一
   单元素标量的logical/storage shape物化为 `[1]`，其他不匹配仍拒绝。
4. `p`使用`GetInt`/`int64_t`读取。仅`INT32_MIN`允许为负；其他有限负值拒绝。`INT32_MAX/MIN`先做精确整数哨兵判断。
5. 检查归约轴长度。若任一归约轴为0且`p`是无穷哨兵，返回属性值错误；有限`p`保留空归约路径。非归约轴为0不报错。
6. 将轴集合写入`ReduceOpInputParam`，按§3.2选择DAG，并调用`Tiling4ReduceOp`。BF16用`Dag<bfloat16_t, float, bfloat16_t>`做容量推导。`POther`在调用前把`reservedSize`至少设为32KB，并把LocalMemorySize设为平台UB减32KB，为SIMT Data Cache保留空间。
7. 用`GEN_REDUCE_TILING_KEY`设置现有模板参数；`POther`不再申请`Power`高阶API临时空间。把`p_`原样写入`int64_t` TilingData。
8. workspace由ReduceSch公共tiling计算并校验；不新增算子专属GM workspace。

### 3.5 Kernel侧计算方案

Kernel入口按Reduce模板参数和`TemplateNum`静态实例化`ReduceSch`。所有分支先把低精度输入升到FP32，归约完成后再按RINT Cast回输出dtype：

1. `P0`：比较`x == 0`，选择0/1，再`ReduceSum`；NaN计为非零，正负零不计入。
2. `P1`：`Abs -> ReduceSum`。
3. `P2`：`Mul(x, x) -> ReduceSum`。
4. `P3`：`Abs -> Mul -> Mul -> ReduceSum`。
5. `PInf/PNInf`：`Abs -> ReduceMax/ReduceMin`。
6. `POther`：`Abs`后进入SIMT节点。每个线程对一个或多个元素执行：`result=1`、`base=abs(x)`，按`uint64_t exponent`的二进制位执行平方和条件乘，最后写回UB；ReduceSch再执行`ReduceSum`。指数的控制流只读取`int64_t p`，不发生float转换。对正整数剩余幂不可逆的`base/result=0、1、+Inf`状态提前结束，NaN仍沿原二进制幂路径传播；该优化不改变FP32位级结果。

rank-0在Kernel中以物理 `[1]`处理；InferShape输出保持canonical rank-0，执行期兼容旧链将标量整体物化为 `[1]`。有效空Tensor：有限空归约域填0；非归约零维直接空出。无穷空归约域不会进入Kernel。尾块由ReduceSch的有效长度和mask处理。

### 3.6 API映射

| 计算步骤 | Ascend C API | 参数签名 | 平台验证 | dtype支持 | 约束说明 | 替代方案 |
| --- | --- | --- | --- | --- | --- | --- |
| 多轴归约调度 | `Ops::Base::ReduceSch` / `Tiling4ReduceOp` | `ReduceSch<REDUCE_TPL_VALUE, Dag>` | 仓内arch35官方公共实现已核对；CANN 9.2.0 Ascend 950三dtype整编通过 | 输入FP16/FP32/BF16，中间FP32 | axes必须先规范化；workspace非空 | 自研多pass reduce（不选） |
| 低精度转换 | `Vec::Cast` / `AscendC::Cast` | `Cast<float,T>(dst,src,CAST_NONE,count)`；回写用RINT | CANN API文档与仓内实现已核对 | FP16/BF16/FP32 | 低转高`CAST_NONE`，高转低RINT | 同dtype直接计算（精度不足） |
| Abs/固定乘法 | `Vec::Abs`、`Vec::Mul` | DAG `Bind<Vec::Abs<float>>`、`Bind<Vec::Mul<float>>` | ReduceSch公共`vec.h`已核对；CANN 9.2.0 Ascend 950三dtype整编通过 | FP32 | DAG临时节点由调度器管理 | SIMT全分支（性能较差） |
| sum/max/min | `Vec::ReduceSumOp`、`ReduceMaxOp`、`ReduceMinOp` | DAG reduction node | `reduce_operator.h`已核对；CANN 9.2.0 Ascend 950三dtype整编通过 | FP32 | 空值必须按契约在Host/Process处理 | 手工VF reduce（不选） |
| 一般整数幂 | `asc_vf_call` + `__simt_vf__` | `(dim3(1024), srcUb, dstUb, int64_t p, uint32_t count)` | 仓内`Erfinv` SIMT DAG结构和SDK SIMT API已核对；CANN 9.2.0 Ascend 950三dtype整编通过 | FP32 | 指数非负且非sentinel；最坏63位迭代，0/1/+Inf或计算饱和时提前结束 | float `Power`（会丢失指数，禁用） |
| 非对齐搬运 | ReduceSch内部`DataCopyPad`路径 | 公共调度器管理 | 公共实现已核对 | 三种dtype | 不直接使用低效GM `GetValue/SetValue` | 无 |

### 3.7 API验证记录

| API名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `ReduceSch` / `Tiling4ReduceOp` | `[general]` CANN安装包`common/atvoss/reduce/` | 命中`reduce_sch.h`、`reduce_tiling.h`、`reduce_operator.h` | 源码与CANN 9.2.0 Ascend 950整编均已验证 | DAV_3510当前仓公共归约路径 |
| `Vec::Cast/Abs/Mul/Reduce*` | CANN安装包`common/atvoss/util/vec.h` | 各模板定义均命中 | 源码与CANN 9.2.0 Ascend 950整编均已验证 | DAG参数类型与现有LpNormV2一致 |
| `asc_vf_call` / `__simt_vf__` | `[DAV3510-SIMT]` CANN SIMT API；仓内`activation/erfinv`的arch35 DAG/tiling | 命中可运行的DAG自定义节点结构及32KB DCache预留 | 参考实现与CANN 9.2.0 Ascend 950整编均已验证 | 用于动态int64快速幂 |
| `DataCopyPad` | Ascend C API最佳实践与ReduceSch源码 | 命中公共搬运实现 | 已验证 | 支持非32B对齐尾块 |

### 3.8数据流设计

```text
GM x
  -> ReduceSch CopyIn (tile)
  -> Cast<T,float>
  -> p分支预处理
       P0: compare/select
       P1/P2/P3: abs/mul
       P±Inf: abs
       POther: abs + SIMT int64 exponentiation-by-squaring
  -> ReduceSch FP32 sum/max/min + partial merge
  -> Cast<float,T>
  -> ReduceSch CopyOut
  -> GM y
```

### 3.9内存管理

- GM：`x`、`y`、系统workspace和ReduceSch用户workspace。
- UB：ReduceSch的输入/输出tile、DAG活跃节点和归约临时区。`POther`的base/result位于SIMT寄存器，不申请`Power` shared temporary buffer，但为SIMT Data Cache固定保留32KB。
- scalar/register：`int64_t p`由TilingData下发；每个SIMT线程使用`uint64_t exponent`、`float base/result`。
- L1：不使用算子专属L1。
- Double buffer：沿用ReduceSch公共策略，不在算子层重复配置。

常规分支容量由`Tiling4ReduceOp`闭合。`POther`容量约束为`UB_dynamic + DCache(32KB) <= UB_platform`：同一32KB同时通过`reservedSize`参与Reduce tiling并通过`SetDynUBufSize(UB-32KB)`限制动态UB，不重复累加。输入/输出element size：FP16/BF16为2B，FP32为4B；DAG计算节点统一4B。

### 3.10 UB容量验证

| 平台 | 可用UB | Buffer总和公式 | 验证结论 |
| --- | --- | --- | --- |
| DAV_3510 / Ascend950PR、Ascend950DT | 248 KB（运行时以平台查询值为准） | 常规分支：`ReduceSch动态区<=ubSize`；`POther`：`ReduceSch动态区+32KB DCache<=ubSize` | `[general]`公共tiling结合32KB显式预留闭合；最终以整编和TTK大shape验证 |

## 4. 性能优化

### 4.1并行策略

核间和tile切分复用ReduceSch的A/AR/ARA/两段归约轴pattern：按输出组和归约工作量分配AIV core，尾核处理剩余组。`p=0/1/2/3/±∞`使用短向量链；只有其他有限整数阶进入SIMT。`determinism.required=false`，归约采用平台树形顺序，不额外串行化。

### 4.2流水线设计

CopyIn、DAG Compute、Reduce、CopyOut的队列和同步由ReduceSch管理；本算子不新增显式`SetFlag/WaitFlag`。SIMT节点在已搬入UB的tile上计算并写回DAG输出节点，不访问GM。Double buffer是否启用由公共reduce tiling的资源预算决定。

### 4.3性能目标与基线

正式性能证据要求同一通路、同一用例、同一输入同时保留NPU与A100设备耗时。历史200例Kernel数据按`fold(G/N, 1.444)`计算的平均值为21.886、中位数为4.963、最小值为0.957、最大值为655.393，但两侧由独立脚本生成输入且没有逐例输入摘要，只作为工程观察，不给正式PASS结论。100条GEIR静态/动态通路用例由同次TTK采集三方数据，folded G/N平均值为4.963、最小值为0.848，通路性能门槛通过。若后续补Kernel正式性能，只补同用例证据，不重复无关泛化和精度。

## 5. 风险评估

### 5.1 API风险

- SIMT自定义节点嵌入ReduceSch DAG的模板签名需要以整算子编译关闭风险。
- BF16的DAG Cast、CopyOut和binary选择必须同步注册，否则可能只在Host或Kernel一侧生效。
- ReduceSch对rank-0使用物理 `[1]`；逻辑轴校验必须在转换前完成。
- API与header状态以当前CANN 9.2安装包和仓内arch35参考为准，不能回退到旧float `Power`。

### 5.2精度风险

- FP16/BF16输入先升FP32，sum/max/min和整数幂均在FP32执行，最后一次Cast回输出dtype。
- 大`p`允许按FP32数学正常上溢，禁止通过指数降精度改变分支或幂次数。
- `p=0`的计数在输出dtype中可能舍入，这是旧输出dtype契约的一部分。
- `p=0`回落到输出dtype后，对全部非空ST shape通过独立用例集显式执行`binary_equal`（TTK CLI：`--compare binary`）；其他分支采用mixed tolerance，matched ratio为0.99：FP16 `rtol=atol=1.953125e-3`；FP32 `rtol=9.765625e-4, atol=1.52587890625e-5`；BF16 `rtol=atol=1.5625e-2`。
- 除离散`p=0`计数外，不新增NaN/Inf传播和bitwise确定性承诺；树形归约顺序允许平台差异。

### 5.3性能风险

一般整数阶的SIMT每元素最坏执行63轮；0/1/+Inf和在平方/乘法中已饱和为0/+Inf的元素会提前结束，以降低极大`p`的成本。小输出/大归约域可能由reduce而非搬运主导；空Tensor、尾块和BF16 Cast会改变有效带宽。无广播和无算子专属L1/workspace可降低额外内存风险。

### 5.4应对措施

1. 整编三种dtype和七个模板，重点检查`SetVar<int64_t>`与SIMT调用签名。
2. 用`p=2147483648`、`INT64_MAX`、有限负值、两个sentinel做Host/Kernel分支测试。
3. 覆盖rank-0、unknown rank、负轴、重复轴、越界轴、归约/非归约零维。
4. 对`p=0`的独立用例集使用`binary_equal`，对`p=1/2/3/4/7/±∞`运行torch组合golden并按dtype容差比对。
5. 对常见`p`和极大`p`分别采集TTK性能，若一般阶数成为真实热点，再评估无损RegBase优化，不改变语义。

## 6. 交付件清单

- `op_api/`：不交付；构建使用`aclnn_exclude`。
- `op_host/`：OpDef、infer shape/dtype、arch35 tiling、Ascend950 binary配置。
- `op_kernel/`：ReduceSch入口、七类DAG、TilingData/TilingKey。
- `op_graph/`：数据类型推导和兼容转发头；旧IR原型由`common/inc/op_graph/op_nn_proto_extend.h`统一提供。
- `tests/ut/`：infer shape、axis/attr/tiling分支UT。
- `tests/st/`：FP16/FP32/BF16的TTK功能、边界、精度和泛化用例。
- `CMakeLists.txt`、`README.md`。
- `docs/REQUIREMENTS.md`、`docs/spec.yaml`、`docs/DESIGN.md`、`docs/PLAN.md`、`docs/TEST.md`。

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT开发 | ST用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 全功能复核与实现 | 主动兼容旧链、全dtype、完整int64 `p`、动态axes、空Tensor | Host/Tiling/Kernel分支全覆盖 | L0+L1：三dtype、七模板、动态shape/rank、边界与精度 |

验收按“规格、实现、验证、交付”四道闸执行：spec/design校验通过；三dtype全模板整编通过；UT/TTK/完整旧链通过；最后完成CI、代码终检和转测材料。任一环节失败均回到本迭代修复，不缩减已经确认的主动兼容范围。

迭代完成标志：`docs/TEST.md`中记录可复现的命令、环境、用例数和结果，且需求、spec、设计、代码、测试五方语义一致。

## 8. Design Contract

> 以下约束是本次兼容开发的强制边界。

| 约束类别 | DESIGN.md来源 | 强制约束 |
| --- | --- | --- |
| Programming Model | §3.1 | ReduceSch + DAG；一般整数阶仅用无损int64 SIMT快速幂 |
| Compute Chain | §3.5、§3.6 | 只输出reduce-only中间量，不做根运算，不消费epsilon |
| API Constraints | §3.6、§3.7 | 禁止int64 `p`先转float；禁止GM `GetValue/SetValue` |
| Precision Strategy | §4.2、§5.2 | FP16/BF16升FP32计算，按spec mixed tolerance验收 |
| Memory Strategy | §3.9、§3.10 | 复用ReduceSch预算；不新增Power shared tmp和算子专属L1 |
