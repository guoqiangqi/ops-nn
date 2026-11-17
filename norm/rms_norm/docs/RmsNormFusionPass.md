# RmsNormFusionPass

## 融合模式

该规则识别平方、归约均值、epsilon、根与归一化、乘 gamma 的小算子链，使用标准 RmsNorm 替换统计计算。FP32 归一化及满足原生 shape 契约的 FP32 gamma 可直接替换为 RmsNorm；存在低精度舍入或一般 gamma 广播时保留必要的 Cast、除法和 gamma 乘法。支持原图仅输出 y，以及同时输出 y、rstd；边界输入被其他节点使用时保留这些连接。

下文按根与归一化路径、均值与 epsilon、JD 链、Cast 布局和 gamma 适配说明支持范围。局部写法可在满足全部守卫时组合；列举场景不代表已完成全部组合的上板验证。

C 是对应分支的 FP32 张量，S 是均值加 epsilon 的结果，RMS=sqrt(S)，RSTD=1/sqrt(S)。除法参数按分子、分母顺序书写；多轴和动态前缀仍按使用约束判断。

| 局部写法 | 说明 |
| --- | --- |
| 平方 Q1/Q2/Q3 | Square(C)、Mul(C,C)、Pow(C,2)；Mul 两输入必须同源同端口，Pow 指数必须精确为 2 |
| epsilon E1 | Add；另一输入为 epsilon 常量，支持两个输入交换。AddV2（E2）与 Adds（E3）不在范围内 |
| 归约节点 | 仅 ReduceMean/ReduceSum，axes 必须是常量输入；不支持 ReduceMeanD/ReduceSumD |
| Div 与 RealDiv | 合并标注；除法端口顺序必须保留 |
| 输入交换 | A2a 的 Mul、Add、归一化 Mul、gamma Mul 可分别交换输入 |
| R2/R3 的正根 | Sqrt(S) 也可写成 Pow(S,0.5)，指数必须精确为 0.5 |

**当前精度范围：epsilon 支持正零、负零和有限的 FP32 正常数；零值不受输入 dtype 或归约尾维是否动态限制，其他结构与类型校验仍需通过。正次正规 epsilon 仍保留保护。T2/T4-low 通过部分融合保留归一化后的低精度舍入，不能直接替换为单个 RmsNorm。T1 全低精度链、T5 统计量提前降精度链不在支持范围内。**

### 场景一：全 FP32 的六条根与归一化路径

以下以 A1（ReduceMean）和二输入 epsilon 加法为例：先计算 `S = ReduceMean(Q(C)) + epsilon`，再按 R1–R6 计算归一化结果，最后乘 gamma。均值、epsilon 和 Cast 的其他写法可与根路径组合，但必须满足相同的精度与结构守卫。

| 路径 | 根计算 | 归一化结果 |
| --- | --- | --- |
| R1 | Rsqrt(S) | Mul(C, Rsqrt(S)) |
| R2 | Sqrt(S) 后接 Reciprocal | Mul(C, Reciprocal(Sqrt(S))) |
| R3 | 以 1 为分子除以 sqrt(S) | Mul(C, Div(1, Sqrt(S))) |
| R4 | Pow(S,-0.5) | Mul(C, Pow(S,-0.5)) |
| R5 | Sqrt(S) | Div(C, Sqrt(S)) |
| R6 | Pow(S,0.5) | Div(C, Pow(S,0.5)) |

不能将 RMS/1 识别为倒数，也不能交换归一化除法的分子与分母。

### 场景二：均值与 epsilon 节点变化

均值还支持以下两种写法，N 是静态归约尾维的元素数：

- A2a：ReduceSum 后乘精确舍入的 1/N。
- A2b：ReduceSum 后除以 N；仅允许 Sum/N，不允许 N/Sum。

epsilon 仅支持 E1 的 Add+常量，两个输入均可作为常量端。实际 IR 仍为 AddV2 或 Adds 时保留原图；如果框架已在此前将节点规范化为 Add，则按实际 Add 检查。均值加 epsilon 后继续执行根计算、归一化和 gamma 乘法。

### 场景三：JD 的两条完整小算子链

两条链采用 JD 源码的 Pow(2)、ReduceMean、Add 和 RealDiv 写法。R3 的归一化 Mul 与 gamma Mul 各可交换输入，形成 4 种端口排列；R5 只有 gamma Mul 可交换，形成 2 种。

- JD-R3：共享输入 Cast，Pow(C,2)，ReduceMean，Add，Sqrt，RealDiv(1,RMS)，Mul(C,RSTD)，Cast，再乘 gamma。
- JD-R5：共享输入 Cast，Pow(C,2)，ReduceMean，Add，Sqrt，RealDiv(C,RMS)，Cast，再乘 gamma。

原始 X、归一化后 Cast 的目标和 gamma 可分别为 FP32、FP16、BF16；三者不要求相同。其他原始 X 类型也可经已有的共享 Cast 转为 FP32；该 Cast 保留在边界外，不将整数或 FP64 直接传给 RmsNorm。共享根 Cast 的输出仍要求 FP32；末尾 Cast 和 gamma 仍限上述三种浮点类型。gamma Mul 按真实 IR 的 dtype 推导规则检查输出契约，不能把 RmsNorm 的输入类型表直接当作原始图的类型组合。

归一化及 gamma 都为 FP32、gamma 满足原生 shape 契约且统计广播位置不变时直接替换。其余布局用 FP32 的全 1 gamma 执行 RmsNorm，再保留原 Cast 和 gamma Mul 的顺序、dtype 及端口：R3 使用 RmsNorm.y；R5 使用 RmsNorm.rstd 经 Reciprocal 恢复 RMS，再执行原 RealDiv(C,RMS)。后者保留除法的舍入行为，仍需通过精度回归验证 rstd 计算差异。单位 gamma 由归约尾维 shape 的 Fill 构造。静态尾维使用常量 shape，便于常量折叠；A1 的动态尾维使用 `Shape(C) → Slice(归约后缀) → Fill(1.0f)`，随实际 X 尺寸生成单位 gamma，原 Cast 和 gamma Mul 仍保留。

归约轴先规范化负索引并去重；空轴仅在 `noop_with_empty_axes=false` 时表示全归约。非尾轴仅当跳过的维度均为静态 1 时可扩展成尾轴，不改变参与统计的元素。

按当前需求，仅支持 `keep_dims=true`。`keep_dims=false` 的直接广播，以及归约后通过 Reshape、Unsqueeze、ExpandDims 恢复维度的 K1 链均不融合，即使原图广播合法也保留原图。JD 源码没有该限制，但不将其扩展到本 Pass 的当前交付范围。源码构造图覆盖不能当作整网验收。

### 场景四：Cast 与 gamma 的位置

以下区分共享/分支 Cast、乘 gamma 前是否降精度、外部输出 Cast。T3/T4-fp32 的低精度输入可为 FP16 或 BF16，gamma 为 FP32；外部输出 Cast 不属于融合候选，原图没有该节点时输出保持 FP32。

| 布局 | 平方与归一化的 FP32 输入 | gamma 乘法 | 当前策略 |
| --- | --- | --- | --- |
| T2 | 共享输入升精度 Cast | 归一化后降到 FP16/BF16，再乘 gamma | 保留中间舍入的部分融合 |
| T3 | 共享输入升精度 Cast | 归一化和 gamma 乘法均为 FP32 | 满足其余守卫时可融合 |
| T4-low | 平方和归一化分别升至 FP32 | 归一化后降到 FP16/BF16，再乘 gamma | 保留中间舍入的部分融合 |
| T4-fp32 | 平方和归一化分别升至 FP32 | 归一化和 gamma 乘法均为 FP32 | 满足其余守卫时可融合 |

T2/T4-low 的中间舍入误差可能被后续 gamma 放大，包括 BF16 次正规数输入与大 gamma 的组合。因此保留原 Cast 和 gamma Mul；R5/R6 还保留原类型的 Div/RealDiv。归一化保持 FP32 而 gamma 为低精度时也保留 gamma Mul。T3/T4-fp32 在 gamma 之后的外部 Cast 保持在融合边界外。部分融合多于一个计算节点，其性能必须单独评估。

### 场景五：gamma 视图适配

例如将 gamma `[1,64]` Reshape 为 `[64]` 后输入 RmsNorm。仅调整 gamma 的视图，不改变元素值；目标 shape 由常量提供。

一般广播或动态 gamma 不输入原生 RmsNorm，而是保留在外部 Mul。例如 x 为 `[2,64]` 时，gamma 可为标量、`[1]`、`[2,1]`、`[2,64]`，或运行时确定的 `[-1]`。gamma 的 rank 须已知；广播后的输出 shape/dtype/format 由替换图推导并与原图逐项核对。RmsNorm 内部的单位 gamma 始终由 X 的归约尾维决定，不随外部 gamma 改变归约轴；动态尾维仅对 A1 开放。

## 使用约束

- x 必须是已知 rank 的 ND 张量，rank 为 1～8；已知维度须为正数，A1 的维度可为 -1（运行时确定）。轴可含重复索引，规范化后须为连续尾轴，或仅跳过大小为 1 的维度；一般非尾轴仍不支持。ReduceMean/ReduceSum 的空轴只有明确 `noop_with_empty_axes=false` 时才按全归约处理；true、缺失或错误类型均不直接当成全归约。
- 原生 gamma 路径要求静态 shape，右对齐后非归约前缀全为 1、归约尾维与 x 一致；必要时 Reshape 为精确后缀。其他合法广播以及动态 gamma 走单位 gamma + 外部 Mul 路径，外部 gamma 不影响归约范围。
- A1 可以接受可证明广播的动态非归约前缀和归约尾维；动态尾维始终走运行时单位 gamma + 外部 Mul 路径，不把未知维度 -1 当作 Fill 的实际大小。A2a/A2b 要求静态 x，按归约尾维计算 N；只接收与 N 或按常量 dtype 舍入后的 1/N 精确一致的常量，不接受动态计算的 N。
- epsilon 必须来自 E1 的常量输入，支持 0 维标量、单元素 Tensor 和所有维均为 1 的可广播常量；数值有限、非负且可按 FP32 精确表示；不能是运行时输入或 Adds 属性。允许 `+0.0` 和 `-0.0`，不再按 FP32/FP16/BF16 输入类型或动态尾维排除零 epsilon；正次正规值仍拒绝。A2a 中 `1/N` 已舍入为 0 的零 epsilon 图仍因均值表达不等价而保留原图。Pow 指数及 R3 分子 1 均精确检查，不以近似值放行。
- 零 epsilon 路径沿用目标 RmsNorm 的数值行为。当前 CANN 9.3 A5 的极小非零均方反例可在原生 kernel 单算子复现：输入交替 `±2^-64` 时，小算子给出有限 y/rstd，RmsNorm 给出 NaN。该已知算子精度问题保留为回归记录，不作为零 epsilon 的融合拒绝条件，也不将该用例记为精度通过。
- keep_dims 必须能读为 bool 且为 true。false 直接广播、K1 维度恢复链、缺失或错误类型的属性均拒绝；不在替换图中添加恢复原统计 shape 的处理。
- 仅 G1 参与融合，归一化后再乘 gamma；G0 无 gamma、乘法重结合的 G2/G3 明确不支持。T1/T5 也不在支持范围内，不提供绕过精度守卫的兼容开关。
- T0、T2、T3、T4 在其他守卫成立时进入相应替换检查。T1、T5 保留原图；FP32 恒等 Cast 在已验证的输入和归一化后位置可以接受，不代表任意位置的 Cast 都能消除。
- 输出侧 beta（Add/AddV2/Adds，包括经过 Cast 的情形）拒绝。输出直接或经过 Cast 链再接残差 Add/AddV2 时也保留原图：已观察到 R3/R5 的统计舍入差在相消后放大，且相对高精度参考变差。残差 shape/dtype、除法归一化及低精度 Cast 的判断仍保留，但这些结构信息不足以证明任意运行时残差下的精度；保护不限定反例的 shape、dtype 或某一根路径。此项是精度保护下的拒绝，不算残差融合已支持或已验收。
- RSTD 可作为第二个图输出：R1–R4 直接使用已证明的倒数平方根；R5/R6 需额外的 Reciprocal 或 1/RMS，且分子必须精确为 1。双输出替换包含原统计链，并将第二个输出连接到 RmsNorm 的 rstd 端口，不保留另一套重复归约。两个输出均检查 shape/dtype/format；rstd 为 FP32。其他统计中间值的图外复用、RSTD 经额外计算再输出，以及将内部统计量作为同一候选的 gamma 输入仍拒绝。
- 作为归一化输入边界的根 Cast 可有其他消费者，原转换和消费边保留，其与其他保留节点之间的控制边及独立 stream label 也保留。候选内部控制边仅在两端均为已证明的非常量节点，且已有同方向的直接数据边时允许：该数据边已经保证执行先后，控制边不增加约束。其他内部控制边及不同执行流标签仍拒绝，不在替换前删边。输出 shape/dtype/format 必须与原图一致。
- 替换图经过 GeUtils::InferShape、输出契约检查和 CheckNodeSupportOnAicore；失败则保留原图。结构检查不能代替精度 2.0 回归；场景说明不构成全组合精度或性能通过声明。
- 精度评价以高精度参考为依据：零 epsilon 按上文明确接受目标算子行为的范围处理；其他场景允许融合后更准确，不允许精度降低。原图/融合图差异用于发现变化，不能单凭差异超限认定融合更差；历史保护须逐例复核后调整，不能仅因融合内部使用 FP32 就认定更准。

## 候选遍历

一次收集 Mul 候选锚点，处理时重新匹配和校验，不缓存 Match 或替换边界。成功替换前记录已覆盖节点和相邻节点；后续跳过已覆盖锚点，仅将依赖发生变化的失败候选重新加入待处理集合。共用不参与内部匹配的 X/gamma 不会触发其他候选重试。该调度避免每融合一次就重新生成整图节点列表，保留多候选、串联和重复执行的检查。

## 支持的型号

仅 A5、MC62（1952）、A6 进入融合检查，使用公共 CheckNpuArch 判断 3510/5102/9201/9202 架构，随后检查目标 RmsNorm 的支持性。已有上板证据来自 A5，MC62/A6 的使能范围不表示已完成设备验收。
