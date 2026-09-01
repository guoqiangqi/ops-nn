# lp_norm_reduce 设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人（gitId） |
| --- | --- | --- | --- |
| v1.0 | 基于主动兼容旧 GEIR 链的 `spec.yaml` 生成初始方案设计 | 2026-08-29 | raoliang_sac |

## 1. 概述

### 1.1 基本信息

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

架构来源标签：`[RegBase-native]`表示来自DAV_3510/arch35真实实现或平台API，`[compat]`表示只用于恢复旧ABI/历史语义的证据，`[general]`表示与架构无关的通用约束。“旧图兼容”仅指GEIR ABI和数学语义兼容，不表示复用旧架构实现。

### 1.2 算子功能

`LpNormReduce` 是旧 Lp 范数拆分链的前半段，只计算归约中间量，不执行最终的 `1/p` 次根，也不消费 `epsilon`。`axes` 为空表示全轴归约；负轴按运行时 rank 规范化，重复轴去重；`keepdim` 控制归约轴是否以长度 1 保留。该兼容实现只提供 GE 图通路，不新增同名 aclnn。

### 1.3 数学公式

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

### 1.4 spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| `op.paradigm_groups` | §1.1、§3.1 | 已承接 | spec 未声明组合组；按 Reduction + DynamicShape 单算子实现 |
| `reduction` | §3.2、§3.4、§3.5 | 已承接 | `axes` 属性驱动 Host 规范化和 ReduceSch 模板 |
| `dtype_policy.supported_combinations` | §1.1、§3.2、§3.5 | 已承接 | 三种输入输出同 dtype，FP32 中间计算 |
| `outputs[].shape_rule` / `broadcast` | §2.3、§3.4、§3.5 | 已承接 | 运行时 axes/keepdim 推导；无广播 |
| `math_semantics.formula` / `reference_oracle` | §1.3、§3.5、§5.2 | 已承接 | kernel 分支与公式一致；golden 由 torch 基础算子拼接 |
| `boundary_conditions` / `extreme_inputs` | §3.4、§3.5、§5.4 | 已承接 | 覆盖标量、空 Tensor、轴校验、全量 int64 `p` |
| `numerical_tolerance.per_dtype` | §5.2 | 已承接 | 按三种 dtype 的 mixed tolerance 验收 |
| `determinism` | §4.1、§5.2 | 已承接 | 树形归约，不新增 bitwise 顺序承诺 |

## 2. 架构设计

### 2.1 逻辑视图

| 层次 | 职责 | 核心文件 |
| --- | --- | --- |
| `op_api` | 不交付；需求明确为 GEIR-only，`ACLNNTYPE=aclnn_exclude`，不新增 aclnn L2/L0 | — |
| `op_graph` | 注册旧 `LpNormReduce` IR，公开输入、输出、属性及 deprecated/迁移说明 | `op_graph/lp_norm_reduce_proto.h` |
| `op_host` | 注册三种 dtype，推导 shape/dtype；校验 rank、axes、`p` 与空归约域；生成 ReduceSch TilingKey/TilingData | `op_host/lp_norm_reduce_def.cpp`、`op_host/lp_norm_reduce_infershape.cpp`、`op_host/arch35/lp_norm_reduce_tiling.cpp` |
| `op_kernel` | 基于 ReduceSch 执行多轴归约；一般整数阶通过 SIMT 自定义 DAG 节点做无损整数快速幂 | `op_kernel/lp_norm_reduce.cpp`、`op_kernel/arch35/lp_norm_reduce_dag.h` |

接口严格为一个输入 `x`、一个输出 `y`，属性依次为 `p:Int`、`axes:ListInt`、`keepdim:Bool`、`epsilon:Float`。构建配置使用 `aclnn_exclude`，不生成或手写 `op_api`。

### 2.2 开发视图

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
│   └── lp_norm_reduce_proto.h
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

### 2.3 运行视图

1. GE 根据 IR 创建 `LpNormReduce` 节点，Host 推导输出 shape/dtype。
2. Tiling 读取运行时 shape、dtype 与属性，规范化轴并选择七类 `p` 模板；ReduceSch 根据 A/R pattern 计算核间切分、UB tile 和必要 workspace。
3. Kernel 将 GM `x` 分块搬入 UB，FP16/BF16 先 Cast 到 FP32。
4. DAG 执行非零判断、Abs、定次乘法或一般整数快速幂，再由 ReduceSch 做 sum/max/min；中间归约使用 FP32。
5. 结果 Cast 回输入 dtype 并写回 GM `y`。有限空归约域由 ReduceSch 输出 0；非归约零维产生空输出；无穷哨兵空归约域在 Host 阶段拒绝。

### 2.4 用户视图

用户只能通过 GE 图模式创建旧 `LpNormReduce` 节点。已固化旧图可继续执行；新拆分图应迁移到 `LpNormReduceV2 + LpNormUpdateV2`，完整 norm 应使用 `LpNormV2`。本设计不承诺也不创建 `aclnnLpNormReduce`。

## 3. 实现方案

### 3.1 技术路径决策

`[RegBase-native]`采用ReduceSch + DAG + SIMT混合路径：多轴动态归约复用DAV_3510官方公共`ReduceSch`实现，常见`p`用MemBase DAG向量算子，一般有限整数`p`在DAG中嵌入`asc_vf_call` SIMT节点。SIMT节点逐元素使用`uint64_t`二进制快速幂，最多63轮，避免把`int64_t p`降为float；归约和搬运仍由ReduceSch管理。`[compat]`分支语义来自旧GEIR链，但设备实现不复用旧架构代码。

### 3.2 模板划分总览

| 模板 ID | 触发条件 | dtype 覆盖 | shape/layout 覆盖 | 存在原因 |
| --- | --- | --- | --- | --- |
| 0 / `P0` | `p == 0` | FP16/FP32/BF16 | rank 0~8、ND、动态 axes | 非零计数后 sum |
| 1 / `P1` | `p == 1` | FP16/FP32/BF16 | 同上 | Abs + sum 快路径 |
| 2 / `P2` | `p == 2` | FP16/FP32/BF16 | 同上 | `x*x` + sum，省去通用幂 |
| 3 / `P3` | `p == 3` | FP16/FP32/BF16 | 同上 | 两次 Mul 的固定链 |
| 4 / `PNInf` | `p == INT32_MIN` | FP16/FP32/BF16 | 同上，空归约域除外 | Abs + min |
| 5 / `PInf` | `p == INT32_MAX` | FP16/FP32/BF16 | 同上，空归约域除外 | Abs + max |
| 6 / `POther` | 其他有限 `p >= 4` | FP16/FP32/BF16 | rank 0~8、ND、动态 axes | 完整 int64 指数快速幂 + sum |

有限负 `p` 不进入 Kernel；在 Host 阶段返回 `attribute_value_out_of_range`。

### 3.3 TilingData 结构体

```cpp
struct LpNormReduceTilingData {
    Ops::Base::ReduceOpTilingData reduceTiling;
    int64_t p;
};
```

`reduceTiling` 承载 pattern、核间/核内切分、循环、workspace 和空 Tensor 信息；`p` 仅供 `POther` 的 SIMT 快速幂节点使用，并按 64 位原值下发。模板编号编码在现有 Reduce TilingKey 中，不重复写入 TilingData。

### 3.4 Host 侧 Tiling 方案

1. 校验 `x/y` 同 dtype，且 dtype 为 FLOAT16、FLOAT 或 BFLOAT16；格式为 ND，逻辑 rank 为 0~8。
2. 使用逻辑 rank 校验属性轴。空 axes 映射为全部逻辑轴；rank-0 的空 axes 在物理标量形状 `[1]` 上映射为轴 0；rank-0 的任何显式轴均非法。负轴规范化，重复轴按首次出现去重。
3. 按 `axes/keepdim` 重算输出形状。InferShape 保持 canonical rank-0 标量 `[]`；执行期同时接受旧 GEIR/Kernel 直调把同一单元素标量的 logical/storage shape 物化为 `[1]`，其他不匹配仍拒绝。
4. `p` 使用 `GetInt`/`int64_t` 读取。仅 `INT32_MIN` 允许为负；其他有限负值拒绝。`INT32_MAX/MIN` 先做精确整数哨兵判断。
5. 检查归约轴长度。若任一归约轴为 0 且 `p` 是无穷哨兵，返回属性值错误；有限 `p` 保留空归约路径。非归约轴为 0 不报错。
6. 将轴集合写入`ReduceOpInputParam`，按§3.2选择DAG，并调用`Tiling4ReduceOp`。BF16用`Dag<bfloat16_t, float, bfloat16_t>`做容量推导。`POther`在调用前把`reservedSize`至少设为32KB，并把LocalMemorySize设为平台UB减32KB，为SIMT Data Cache保留空间。
7. 用 `GEN_REDUCE_TILING_KEY` 设置现有模板参数；`POther` 不再申请 `Power` 高阶 API 临时空间。把 `p_` 原样写入 `int64_t` TilingData。
8. workspace 由 ReduceSch 公共 tiling 计算并校验；不新增算子专属 GM workspace。

### 3.5 Kernel 侧计算方案

Kernel 入口按 Reduce 模板参数和 `TemplateNum` 静态实例化 `ReduceSch`。所有分支先把低精度输入升到 FP32，归约完成后再按 RINT Cast 回输出 dtype：

1. `P0`：比较 `x == 0`，选择 0/1，再 `ReduceSum`。
2. `P1`：`Abs -> ReduceSum`。
3. `P2`：`Mul(x, x) -> ReduceSum`。
4. `P3`：`Abs -> Mul -> Mul -> ReduceSum`。
5. `PInf/PNInf`：`Abs -> ReduceMax/ReduceMin`。
6. `POther`：`Abs` 后进入 SIMT 节点。每个线程对一个或多个元素执行：`result=1`、`base=abs(x)`，按 `uint64_t exponent` 的二进制位执行平方和条件乘，最后写回 UB；ReduceSch 再执行 `ReduceSum`。指数的控制流只读取 `int64_t p`，不发生 float 转换。对正整数剩余幂不可逆的 `base/result=0、1、+Inf` 状态提前结束，NaN 仍沿原二进制幂路径传播；该优化不改变 FP32 位级结果。

rank-0 在 Kernel 中以物理 `[1]` 处理；InferShape 输出保持 canonical rank-0，执行期兼容旧链将标量整体物化为 `[1]`。有效空 Tensor：有限空归约域填 0；非归约零维直接空出。无穷空归约域不会进入 Kernel。尾块由 ReduceSch 的有效长度和 mask 处理。

### 3.6 API 映射

| 计算步骤 | Ascend C API | 参数签名 | 平台验证 | dtype 支持 | 约束说明 | 替代方案 |
| --- | --- | --- | --- | --- | --- | --- |
| 多轴归约调度 | `Ops::Base::ReduceSch` / `Tiling4ReduceOp` | `ReduceSch<REDUCE_TPL_VALUE, Dag>` | 仓内 arch35 官方公共实现已核对；CANN 9.2.0 Ascend 950 三 dtype 整编通过 | 输入 FP16/FP32/BF16，中间 FP32 | axes 必须先规范化；workspace 非空 | 自研多 pass reduce（不选） |
| 低精度转换 | `Vec::Cast` / `AscendC::Cast` | `Cast<float,T>(dst,src,CAST_NONE,count)`；回写用 RINT | CANN API 文档与仓内实现已核对 | FP16/BF16/FP32 | 低转高 `CAST_NONE`，高转低 RINT | 同 dtype 直接计算（精度不足） |
| Abs/固定乘法 | `Vec::Abs`、`Vec::Mul` | DAG `Bind<Vec::Abs<float>>`、`Bind<Vec::Mul<float>>` | ReduceSch 公共 `vec.h` 已核对；CANN 9.2.0 Ascend 950 三 dtype 整编通过 | FP32 | DAG 临时节点由调度器管理 | SIMT 全分支（性能较差） |
| sum/max/min | `Vec::ReduceSumOp`、`ReduceMaxOp`、`ReduceMinOp` | DAG reduction node | `reduce_operator.h` 已核对；CANN 9.2.0 Ascend 950 三 dtype 整编通过 | FP32 | 空值必须按契约在 Host/Process 处理 | 手工 VF reduce（不选） |
| 一般整数幂 | `asc_vf_call` + `__simt_vf__` | `(dim3(1024), srcUb, dstUb, int64_t p, uint32_t count)` | 仓内 `Erfinv` SIMT DAG 结构和 SDK SIMT API 已核对；CANN 9.2.0 Ascend 950 三 dtype 整编通过 | FP32 | 指数非负且非 sentinel；最坏 63 位迭代，0/1/+Inf 或计算饱和时提前结束 | float `Power`（会丢失指数，禁用） |
| 非对齐搬运 | ReduceSch 内部 `DataCopyPad` 路径 | 公共调度器管理 | 公共实现已核对 | 三种 dtype | 不直接使用低效 GM `GetValue/SetValue` | 无 |

### 3.7 API 验证记录

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `ReduceSch` / `Tiling4ReduceOp` | `[RegBase-native]` CANN安装包`common/atvoss/reduce/` | 命中`reduce_sch.h`、`reduce_tiling.h`、`reduce_operator.h` | 源码与 CANN 9.2.0 Ascend 950 整编均已验证 | DAV_3510当前仓公共归约路径 |
| `Vec::Cast/Abs/Mul/Reduce*` | CANN 安装包 `common/atvoss/util/vec.h` | 各模板定义均命中 | 源码与 CANN 9.2.0 Ascend 950 整编均已验证 | DAG 参数类型与现有 LpNormV2 一致 |
| `asc_vf_call` / `__simt_vf__` | `[RegBase-native]` CANN SIMT API；仓内`activation/erfinv`的arch35 DAG/tiling | 命中可运行的DAG自定义节点结构及32KB DCache预留 | 参考实现与 CANN 9.2.0 Ascend 950 整编均已验证 | 用于动态int64快速幂 |
| `DataCopyPad` | Ascend C API 最佳实践与 ReduceSch 源码 | 命中公共搬运实现 | 已验证 | 支持非 32B 对齐尾块 |

### 3.8 数据流设计

```text
GM x
  -> ReduceSch CopyIn (tile)
  -> Cast<T,float>
  -> p 分支预处理
       P0: compare/select
       P1/P2/P3: abs/mul
       P±Inf: abs
       POther: abs + SIMT int64 exponentiation-by-squaring
  -> ReduceSch FP32 sum/max/min + partial merge
  -> Cast<float,T>
  -> ReduceSch CopyOut
  -> GM y
```

### 3.9 内存管理

- GM：`x`、`y`、系统 workspace 和 ReduceSch 用户 workspace。
- UB：ReduceSch的输入/输出tile、DAG活跃节点和归约临时区。`POther`的base/result位于SIMT寄存器，不申请`Power` shared temporary buffer，但为SIMT Data Cache固定保留32KB。
- scalar/register：`int64_t p` 由 TilingData 下发；每个 SIMT 线程使用 `uint64_t exponent`、`float base/result`。
- L1：不使用算子专属 L1。
- Double buffer：沿用 ReduceSch 公共策略，不在算子层重复配置。

常规分支容量由`Tiling4ReduceOp`闭合。`POther`容量约束为`UB_dynamic + DCache(32KB) <= UB_platform`：同一32KB同时通过`reservedSize`参与Reduce tiling并通过`SetDynUBufSize(UB-32KB)`限制动态UB，不重复累加。输入/输出element size：FP16/BF16为2B，FP32为4B；DAG计算节点统一4B。

### 3.10 UB 容量验证

| 平台 | 可用 UB | Buffer 总和公式 | 验证结论 |
| --- | --- | --- | --- |
| DAV_3510 / Ascend950PR、Ascend950DT | 248 KB（运行时以平台查询值为准） | 常规分支：`ReduceSch动态区<=ubSize`；`POther`：`ReduceSch动态区+32KB DCache<=ubSize` | `[RegBase-native]`公共tiling结合32KB显式预留闭合；最终以整编和TTK大shape验证 |

## 4. 性能优化

### 4.1 并行策略

核间和 tile 切分复用 ReduceSch 的 A/AR/ARA/两段归约轴 pattern：按输出组和归约工作量分配 AIV core，尾核处理剩余组。`p=0/1/2/3/±∞` 使用短向量链；只有其他有限整数阶进入 SIMT。`determinism.required=false`，归约采用平台树形顺序，不额外串行化。

### 4.2 流水线设计

CopyIn、DAG Compute、Reduce、CopyOut 的队列和同步由 ReduceSch 管理；本算子不新增显式 `SetFlag/WaitFlag`。SIMT 节点在已搬入 UB 的 tile 上计算并写回 DAG 输出节点，不访问 GM。Double buffer 是否启用由公共 reduce tiling 的资源预算决定。

### 4.3 性能目标与基线

以 release binary 的 NPU 设备耗时和 A100 编译模式设备耗时为正式基线，按 `fold(G/N, 1.444)` 统计，验收门槛为平均值不低于 1.2、最小值不低于 0.1。200 条正式性能用例的 folded G/N 平均值为 21.886、中位数为 4.963、最小值为 0.957、最大值为 655.393，全部通过。100 条 GEIR 静态/动态通路用例的 folded G/N 平均值为 4.963、最小值为 0.848，通路性能门槛通过。

## 5. 风险评估

### 5.1 API 风险

- SIMT 自定义节点嵌入 ReduceSch DAG 的模板签名需要以整算子编译关闭风险。
- BF16 的 DAG Cast、CopyOut 和 binary 选择必须同步注册，否则可能只在 Host 或 Kernel 一侧生效。
- ReduceSch 对 rank-0 使用物理 `[1]`；逻辑轴校验必须在转换前完成。
- API 与 header 状态以当前 CANN 9.2 安装包和仓内 arch35 参考为准，不能回退到旧 float `Power`。

### 5.2 精度风险

- FP16/BF16 输入先升 FP32，sum/max/min 和整数幂均在 FP32 执行，最后一次 Cast 回输出 dtype。
- 大 `p` 允许按 FP32 数学正常上溢，禁止通过指数降精度改变分支或幂次数。
- `p=0` 的计数在输出 dtype 中可能舍入，这是旧输出 dtype 契约的一部分。
- `p=0` 回落到输出 dtype 后，对全部非空 ST shape 通过独立用例集显式执行 `binary_equal`（TTK CLI：`--compare binary`）；其他分支采用 mixed tolerance，matched ratio 为 0.99：FP16 `rtol=atol=1.953125e-3`；FP32 `rtol=9.765625e-4, atol=1.52587890625e-5`；BF16 `rtol=atol=1.5625e-2`。
- 除离散 `p=0` 计数外，不新增 NaN/Inf 传播和 bitwise 确定性承诺；树形归约顺序允许平台差异。

### 5.3 性能风险

一般整数阶的 SIMT 每元素最坏执行 63 轮；0/1/+Inf 和在平方/乘法中已饱和为 0/+Inf 的元素会提前结束，以降低极大 `p` 的成本。小输出/大归约域可能由 reduce 而非搬运主导；空 Tensor、尾块和 BF16 Cast 会改变有效带宽。无广播和无算子专属 L1/workspace 可降低额外内存风险。

### 5.4 应对措施

1. 整编三种 dtype 和七个模板，重点检查 `SetVar<int64_t>` 与 SIMT 调用签名。
2. 用 `p=2147483648`、`INT64_MAX`、有限负值、两个 sentinel 做 Host/Kernel 分支测试。
3. 覆盖 rank-0、unknown rank、负轴、重复轴、越界轴、归约/非归约零维。
4. 对 `p=0` 的独立用例集使用 `binary_equal`，对 `p=1/2/3/4/7/±∞` 运行 torch 组合 golden 并按 dtype 容差比对。
5. 对常见 `p` 和极大 `p` 分别采集 TTK 性能，若一般阶数成为真实热点，再评估无损 RegBase 优化，不改变语义。

## 6. 交付件清单

- `op_api/`：不交付，GEIR-only，`aclnn_exclude`。
- `op_host/`：OpDef、infer shape/dtype、arch35 tiling、Ascend950 binary 配置。
- `op_kernel/`：ReduceSch 入口、七类 DAG、TilingData/TilingKey。
- `op_graph/`：旧 IR 原型和准确注释。
- `tests/ut/`：infer shape、axis/attr/tiling 分支 UT。
- `tests/st/`：FP16/FP32/BF16 的 TTK 功能、边界、精度和泛化用例。
- `CMakeLists.txt`、`README.md`。
- `docs/REQUIREMENTS.md`、`docs/spec.yaml`、`docs/DESIGN.md`、`docs/PLAN.md`、`docs/TEST.md`。

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 全功能复核与实现 | 主动兼容旧链、全 dtype、完整 int64 `p`、动态 axes、空 Tensor | Host/Tiling/Kernel 分支全覆盖 | L0+L1：三 dtype、七模板、动态 shape/rank、边界与精度 |

验收按“规格、实现、验证、交付”四道闸执行：spec/design 校验通过；三 dtype 全模板整编通过；UT/TTK/完整旧链通过；最后完成 CI、代码终检和转测材料。任一环节失败均回到本迭代修复，不缩减已经确认的主动兼容范围。

迭代完成标志：`docs/TEST.md` 中记录可复现的命令、环境、用例数和结果，且需求、spec、设计、代码、测试五方语义一致。

## 8. Design Contract

> 以下约束是本次兼容开发的强制边界。

| 约束类别 | DESIGN.md 来源 | 强制约束 |
| --- | --- | --- |
| Programming Model | §3.1 | ReduceSch + DAG；一般整数阶仅用无损 int64 SIMT 快速幂 |
| Compute Chain | §3.5、§3.6 | 只输出 reduce-only 中间量，不做根运算，不消费 epsilon |
| API Constraints | §3.6、§3.7 | 禁止 int64 `p` 先转 float；禁止 GM `GetValue/SetValue` |
| Precision Strategy | §4.2、§5.2 | FP16/BF16 升 FP32 计算，按 spec mixed tolerance 验收 |
| Memory Strategy | §3.9、§3.10 | 复用 ReduceSch 预算；不新增 Power shared tmp 和算子专属 L1 |
