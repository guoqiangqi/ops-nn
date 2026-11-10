# aclnnIndexFill / aclnnInplaceIndexFill 算子方案设计

方案设计规则版本：`V2`

文档状态：A2/A3 类型扩展目标方案。

修订日期：2026-11-10。本文参考 [Recurrent KDA 算子方案设计](../../../../flash-linear-attention-npu/fla/ops/ascendc/kda/recurrent_kda/docs/recurrent-kda-a5-regbase-redesign-20261026.md) 的章节层级、接口表、符号表、Stage 描述、空间布局表、同步依赖表和数据搬运表组织内容。本文规定实现方案、资源预算和验收要求，不记录已有测试结果。

## 1. 目标

### 1.1 算子职责

IndexFill 由 `dim` 指定填充轴，由 `index` 指定该轴上的位置，将相应整条切片的所有元素替换为标量 `value`。本次覆盖以下要求：

- Atlas A2/A3 的 `aclnnIndexFill` 和 `aclnnInplaceIndexFill` 新增 ND `int8`、`uint8`、`double`；`float16` 已有支持，纳入兼容性验收。
- 两个 API 使用相同的类型校验和 A2/A3 底层 IndexFill 实现，分别将结果写入独立 `out` 或原位 `selfRef`。
- 默认支持确定性计算，精度目标为二进制一致；相对原有同位宽实现，设备性能和内存不劣化，满足商用交付及资料同步要求。

```text
ACLNN 校验、double 等宽视图及必要的连续化/轴交换
  → tiling → AIV IndexFill：构造索引标记 → 按切片填充或复制
  → 必要时恢复轴顺序 → ViewCopy 写回 out/selfRef
```

主方案：保留既有 kernel 算法，通过 API 类型列表、A2/A3 注册配置和 tiling 分流接入新增类型。`int8/uint8` 与 bool 共用 FrontQ 的1字节实现，在 API 前后处理中保持原 dtype。`double` 先为输入和输出创建 int64 等宽视图，将 double 填充值的64位模式作为 int64 scalar 传递，使连续化、轴交换、填充和写回统一执行 int64 链。视图只新增内部描述，不复制张量数据，不修改调用者的 dtype。

1字节和8字节类型统一使用 FrontQ/key 0。当填充轴为尾轴时，先交换首尾轴，将内部 dim 设为0，填充完成后交换回来，以适配既有 kernel 支持范围。Regbase 不采用这条轴交换及 double 位视图链；共用代码影响见第1.4节。

### 1.2 设计依据

- 需求：A2/A3、ND、INT8/UINT8/FLOAT16/DOUBLE，ACLNN 调用验收，二进制一致，同位宽性能和内存不劣化。需求背景中的 UINT64 未列入最终数据类型清单，本次不新增该类型。
- 接口基线：[公共接口说明](aclnnIndexFill&aclnnInplaceIndexFill.md)、[ACLNN 声明](../op_api/aclnn_index_fill.h)、[校验及入口](../op_api/aclnn_index_fill.cpp)、[L0 实现](../op_api/index_fill.cpp)。保留参数顺序、两段式调用及原位/非原位语义。
- 实现：[host 注册](../../index_fill/op_host/index_fill_def.cpp)、[arch22 tiling](../../index_fill/op_host/arch22/index_fill_tiling.cpp)、[kernel 入口](../../index_fill/op_kernel/index_fill.cpp)、[FrontQ](../../index_fill/op_kernel/index_fill_front_q.h)、[索引处理与公共搬运](../../index_fill/op_kernel/index_fill_base.h)。
- 配置与资料：[910B 配置](../../index_fill/op_host/config/ascend910b/index_fill_binary.json)、[910_93 配置](../../index_fill/op_host/config/ascend910_93/index_fill_binary.json)、[图算子声明](../../index_fill/op_graph/index_fill_proto.h)。
- 验证入口：[API 单测](../tests/ut/op_api/test_aclnn_inplace_index_fill.cpp)、[tiling 单测](../../index_fill/tests/ut/op_host/test_index_fill_tiling.cpp)、[设备验证程序](../tests/st/test_aclnn_inplace_index_fill_types.cpp)。本文规定验收方法，实际执行结果单独归档。

设计区分公开类型契约、executor 前后处理和 kernel 位宽分支三个层次。底层可以按位宽搬运，不意味着只增加 API 白名单即可完成支持；注册组合、填充轴布局、scalar 生成和整条执行链必须一致。

### 1.3 完整接口语义

两个接口均先查询 workspace，再提交执行。非原位查询入口为 `aclnnIndexFillGetWorkspaceSize(self,dim,index,value,out,workspaceSize,executor)`；原位查询入口为 `aclnnInplaceIndexFillGetWorkspaceSize(selfRef,dim,index,value,workspaceSize,executor)`，内部以 `self=selfRef,out=selfRef` 复用公共实现。第二段入口分别为 `aclnnIndexFill` 和 `aclnnInplaceIndexFill`，参数均为 `(workspace,workspaceSize,executor,stream)`。

| 参数 | shape | dtype | 语义 |
| --- | --- | --- | --- |
| `self` | ND，0～8维 | A2/A3：INT32、FLOAT16、FLOAT、INT64、BOOL、BFLOAT16、INT8、UINT8、DOUBLE | 非原位源输入；独立输出调用保持输入内容不变，支持合法非连续 view |
| `selfRef` | 与 self 相同 | 与 self 相同 | 原位输入输出；执行后同一存储的有效 view 为填充结果 |
| `dim` | scalar attr | int64 | rank 为 d>0 时范围 `[-d,d)`；rank 为0时允许 -1/0；指定填充轴 |
| `index` | 0D 标量张量或1D索引张量 | INT32/INT64 | 指定 dim 轴的具体位置，支持负索引和重复索引；0D shape 为 `[]`，包含一个索引值 |
| `value` | scalar | 可转换为输入 dtype 的 aclScalar | 所有选中切片使用同一个填充值；DOUBLE 路径先取得 double 值，再提取64位模式 |
| `out` | 与 self 同 shape | 与 self 相同 | 非原位结果张量，支持合法非连续 view；独立结果调用由调用方提供独立输出存储 |
| `workspaceSize` | host 输出参数 | uint64，单位 B | 成功返回时写入完整 executor 所需的设备 workspace 大小，包含空 index 路径 |
| `executor` | host 输出参数 | aclOpExecutor* | 保存任务和内部视图，供第二段执行 |
| `workspace` | 按查询值提供的设备内存 | void* | 第二段执行使用，查询值为0时遵循公共执行器约定 |
| `stream` | 执行流 | aclrtStream | 第二段异步提交，读取输出前按调用方流程等待完成 |

约束与组合规则：

1. A2/A3 原有6种 self 类型增加 INT8/UINT8/DOUBLE，共9种；FLOAT16 不属于新增类型。950 既有10种类型为上述9种加 INT16，本次保持。A2/A3 不新增 INT16/UINT64。
2. dim 选择轴，index 选择该轴上的具体位置，其他轴坐标全部遍历。对3×4矩阵，`dim=0,index=[0,2]` 填充第0、2行；`dim=1,index=[0,2]` 填充第0、2列。索引从0开始。
3. 轴长为 N 时，负索引 i 归一化为 i+N；归一化后不在 `[0,N)` 的索引沿用现有接口语义，直接跳过。重复索引只表示同一切片再次被选中，不累加填充值。
4. 0D 是零维标量张量，shape 为 `[]`，包含一个元素；与 shape `[0]` 的空张量不同。非空0D self/index 通过 UnsqueezeNd 按 `[1]` 处理，写回保留调用者原 shape。
5. 非连续 self/index 通过 Contiguous 读取，非连续 out/selfRef 通过 ViewCopy 写回；view 以外的 backing storage 不得修改，调用者的 shape、stride、offset 和 dtype 描述保持不变。
6. self 为空时不安排设备计算，workspace 返回0。index 为空而 self 非空时结果等于输入；非原位调用仍须复制 self 到 out，不能统一将 workspace 设为0。现有空 self 早退的校验顺序不在本次重新定义。
7. 先按原 dtype 校验公开参数，再创建 DOUBLE 位视图；保留 self/out 同 dtype、非空时同 shape 等检查。内部 INT64 view 不扩大公开类型范围。
8. 确定性以最终输出二进制一致为标准。未命中位置保留输入位模式，DOUBLE 不经 FLOAT 中转。索引辅助标记包含 half 原子累加，不能将整个 kernel 描述为完全没有累加，详见第2.3.2节。
9. 本次不修改 aclnnInplaceIndexFillTensor 等其他接口，不改变公开函数签名、属性和输出归属，不新增公开开关。

### 1.4 其他设备兼容性及共用代码影响

A2/A3 使用 arch22 IndexFill；Regbase 使用各自注册和 kernel。共用 API 按实际平台选择 dtype、DOUBLE 视图及执行入口，不以设备测试别名替代产品支持定义。

| 项目 | 共用规则及其他设备影响 |
| --- | --- |
| A2 / ASCEND910B | 两个 API 新增 INT8、UINT8、DOUBLE；1字节类型保持 dtype，DOUBLE 使用 INT64 视图，填充走 arch22 IndexFill |
| A3 / ASCEND910_93 | 与 A2 采用相同扩展规则，使用自身注册及打包配置，独立执行构建和实机验收 |
| 950 / A5_1 测试设备 | 保持既有10种类型；IsRegbase 路径不交换轴、不创建 DOUBLE 位视图；原位调用 L0 InplaceIndexFill，非原位调用 L0 IndexFill |
| ascend350 注册 | 沿用已有 Regbase 配置；API 是否进入该分支由 IsRegbase 平台判定决定，不据注册项额外承诺产品支持 |
| 空 index 共用分支 | 两个 API、各支持平台均补写 executor workspace 大小，修复输出参数漏赋值，不改变空 index 结果语义 |
| Host / kernel | A2/A3 注册和 JSON 扩展类型组合，arch22 对1/8字节类型强制 key 0；950/350 override 和 Regbase kernel 算法不变 |
| 其他平台 | 保持原有公开支持范围，不因增加 arch22 类型而扩大支持 |

`isInplace` 只控制 Regbase 原位调用选择，不区分 A2/A3 类型白名单。两个 API 共用扩展后的 DTYPE_910B_SUPPORT_LIST。原空 index 分支创建复制任务后直接返回成功，未设置 `*workspaceSize`，调用方可能读到旧值并错误分配内存；本次改为返回实际需求，不假设原位别名复制一定需要或一定不需要临时空间。

## 2. Stage 0 完整详设

### 2.1 全局符号和任务域

符号表：

| 符号 | 含义 |
| --- | --- |
| `d/a` | self 的 rank 和归一化轴；d>0 时 `a=dim>=0 ? dim : dim+d`，0D 先按1D处理 |
| `D[k]` | 第 k 维长度；kernel 使用连续化及必要轴交换后的 shape |
| `P` | 填充轴之前各维长度乘积，`product(D[0:a])`，空乘积为1 |
| `N` | 填充轴长度，`D[a]`，决定索引标记长度 |
| `Q` | 填充轴之后各维长度乘积，`product(D[a+1:d])`，空乘积为1 |
| `E` | 总元素数 `P*N*Q`，本章主路径 E>0 |
| `M` | index 元素数，本章主路径 M>0 |
| `C` | tiling 取得的可用 AIV 核数，对应 blockDim/coreNum |
| `b/u` | 数据和 index 的元素字节数；新增类型 b=1或8，u=4或8 |
| `H` | 归一化后有效索引的集合；重复项合并，仅用于数学定义 |
| `mask[n]` | GM half 索引辅助标记，仅用是否大于0表示命中 |
| `A32(z)` | 向上对齐到32 B，即 `ceil(z/32)*32` |
| `Bub` | tiling 从平台取得的 UB 字节数，不硬编码某设备容量 |
| `Lw/Lx/Li` | 既有常量 WS_UB_LENGTH=8192、X_UB_LENGTH=16384、INDICES_UB_LENGTH=2048，均为对应类型元素数 |

非尾轴输入按 `[P,N,Q]` 解释，每个 `(p,n)` 对应连续 Q 元素，命中时全段填充，否则原样复制。新增类型在多维尾轴场景先交换轴，因此到 kernel 时为非尾轴。1D虽 axis=0 也是尾轴，tiling 显式将 xDims==1 纳入 Front 分支，此时 P=Q=1。

索引和数据分别分核。索引阶段在 N<C*32 时按 M 分核（mode 0），否则按 N 分核（mode 1）；任务量按商和余数划分，前部核多处理一个元素。FrontQ 数据阶段按 mask 遍历 `(p,n)`，将 Q 段分给若干核搬运，不沿 index 列表重复写整条切片。沿用 `PCoreNum=max(1,C/P)`、`NCoreNum=max(1,PCoreNum/N)` 和 corePtr 轮转，不新增调度策略。

例如 shape `[2,3,5]`、dim=1，P=2、N=3、Q=5；index=[0,2] 选中每个 p 下的第0、2段，每段5个元素。若 dim=2，则交换第0、2轴，内部 shape=[5,3,2]、dim=0，P=1、N=5、Q=6；index 仍指向原来长度5的轴。

### 2.2 Stage 结果

本次扩展既有 IndexFill 计算 Stage 的接入能力。ACLNN 布局操作仍由各自 L0 任务执行，整个 executor 不是一个融合 kernel。

| Stage | 执行单元 | 功能 | 主要空间 |
| --- | --- | --- | --- |
| `Stage 0：Vector，按索引标记完成 IndexFill` | AIV，Scalar/MTE2/MTE3 配合 | 构造有效索引标记，等待各核索引任务结束，逐段填充或复制 | key 0 用户 workspace 为 A32(2N+C) B，tiling 另加16 MiB system workspace；UB 沿用整块 TBuf 申请和分阶段复用，见第2.4节 |

Stage 前由 ACLNN 创建视图，执行必要的 Contiguous/Unsqueeze/Transpose 和 scalar tensor 创建；Stage 后恢复轴顺序并写回。各任务的临时 GM 空间计入完整 executor 的查询结果，不等于 IndexFill 单 kernel 的 workspace。本次不增加数值计算 Stage，但不能据此宣称整个接口没有中间 GM 张量。

### 2.3 Stage 0：Vector，逐切片 IndexFill 公式

对连续化和必要轴交换后的 `[P,N,Q]`，用 p、n、q 表示坐标。元素转换仅用于生成填充值；张量复制、转置和填充不对数据元素做算术运算。

#### 2.3.1 参数预处理与填充定义

```text
source = selfRef if inplace else self
target = selfRef if inplace else out
fill = 按公开输入dtype转换value
H = 空集合
for i in index:
    n = i + N if i < 0 else i
    if 0 <= n < N:
        H加入n

y[p,n,q] = fill       if n属于H
           x[p,n,q]   otherwise
offset(p,n,q) = (p*N+n)*Q+q
```

以上定义不要求 kernel 物化集合 H。API 检查指针、平台、dtype、shape 和 dim，设备执行时读取 index 构造标记，不新增 index 的 host 拷贝或同步取值。非空0D self/index 在 Contiguous 后 Unsqueeze，按一个元素参与计算。

填充值通过 `ConvertToTensor(value,internal_self_dtype)` 生成。INT8/UINT8 保持自身类型；DOUBLE 先按第2.3.4节替换内部 self/out dtype 和 scalar，再执行转换。该顺序保证输入布局、value tensor 和 IndexFill 参数类型一致。

#### 2.3.2 索引标记生成与确定性

GM 用户 workspace 前部为 N 个 half 标记，后接 C 个每核完成标志。公共初始化清零、执行既有 SyncAll，再按 tiling 选择模式：

```text
mode 0，N < C*32：
    每核取得自己的index区间
    在UB构造长度N的本核0/1标记
    通过half原子加合并本核标记到GM mask
mode 1，N >= C*32：
    每个活跃核取得互不重叠的N轴区间
    清零自己负责的GM mask区间
    扫描index，仅将属于本区间的有效位置写为1
每核写入完成标志SYS_FLAG=133
等待所有核完成标志，再进入FrontQ数据阶段
```

mode 0 每核对重复索引在本地仍只置1，GM 标记为命中该位置的核数；mode 1 为0或1。FrontQ 只判断 mask[n]>0，不把标记计数用于输出数值。重复项和核间提交顺序不改变命中判定，数据按源位模式复制或填充，因此以最终输出二进制一致验收确定性。

保留原 kernel 的初始化、原子操作和完成标志协议，不修改同步算法。设备验收覆盖越界、全部越界、正负索引映射到同一位置和大量重复索引，不能只用普通索引样本推断边界及确定性。

#### 2.3.3 FrontQ 填充与 1 字节类型复用

FrontQ 逐段读取 mask：命中段从 UB 填充值区直接搬出；未命中段从 x 搬入复制区，再搬到 y。每核单次最多搬运 Lx/2=8192 个数据元素，尾段只处理实际有效数量：

```text
for p in [0,P):
    分块读取mask，每块最多Lw个half
    for n in 当前标记块:
        将Q段按既有coreSplit分给NCoreNum个核
        for chunk in 本核Q区间，容量8192个元素:
            if mask[n] > 0:
                UB.fill[0:valid] → y[p,n,q:q+valid]
            else:
                x[p,n,q:q+valid] → UB.copy → y[p,n,q:q+valid]
```

`index_fill_front_q<T,U>` 按 sizeof(T) 选择模板：2字节用 half，4字节用 float，1字节用 uint8_t，8字节用 uint64_t。INT8/UINT8 与原 BOOL 均进入 `IndexFillFrontQ<uint8_t,U>`；U 独立为 int32/int64 索引类型。

INT8/UINT8 的布局操作和 value 生成保持原 dtype，kernel 仅搬运字节。例如 INT8 的 -2 对应0xFE，按 uint8_t 搬运后由 INT8 输出读取仍为 -2；UINT8 的255对应0xFF，也保持不变。共用的是 BOOL 已使用的1字节实现，不将数据转换成 BOOL，也不需要 BOOL 视图。

RepeatValue 先 SetValue 填写前32个元素，复制到128个元素，再以128元素块扩展所需填充值区。保留该方式以兼容更多数据类型，不要求每种原类型均支持同一种向量 Duplicate；kernel 对数据没有求和、乘法或类型转换。

#### 2.3.4 DOUBLE 的完整 INT64 位视图链

NeedInt64View 仅在 A2/A3 且公开输入为 DOUBLE 时成立。executor 通过 CreateView 保留 self/out 的 view shape、storage shape、stride、offset 和存储地址，再仅将内部 view dtype 设为 INT64。两者均占8字节，元素地址和步长含义保持不变。

```text
double self/out
  → CreateView，内部dtype=INT64，数据不搬运
doubleValue = value.ToDouble()
valueBits = memcpy(doubleValue的8字节到int64_t)
internalValue = AllocScalar(valueBits,INT64)
  → INT64 Contiguous / Unsqueeze / scalar tensor
  → 必要的INT64 Transpose
  → IndexFill FrontQ<uint64_t,U>
  → 必要的INT64逆向轴交换 / ViewCopy
  → 调用者按原DOUBLE dtype读取同一输出存储
```

例如 double 1.5 的位模式为0x3FF8000000000000，INT64 scalar 保存这64位，不是数值转换后的整数1。未命中位置保留原位模式；命中位置写入 ToDouble 得到的填充值位模式，不经 FP32 中转。对scalar的承诺以 ToDouble 得到的值为起点，不额外承诺跨不同 aclScalar 源类型的任意 NaN payload 转换。

完整视图链使 DOUBLE 的布局处理与 INT64 基线对齐，便于满足整个 ACLNN 接口的性能和内存目标。仅 kernel 按8字节处理时，Contiguous、Transpose、ViewCopy 仍按 DOUBLE 分流，不能仅由填充 kernel 相同推导端到端性能相同。这是本方案的实现选择，不是 DOUBLE 正确性的数学必要条件，也不能据此断言所有原生 DOUBLE 前后处理都慢。

INT8/UINT8 则保留原类型布局处理，只在 kernel 共用1字节模板。验收直接将完整接口与 BOOL 对照；满足目标就无需增加其他 dtype 视图。两者区别来自执行链选择，不能概括为“8字节必须视图、1字节不需要视图”。

#### 2.3.5 轴交换、tiling 分流与输出恢复

NeedTranspose 是返回 bool 的判断函数，本身不搬运数据。非 Regbase 的 INT64、BOOL、INT8、UINT8、DOUBLE 且归一化 dim 为尾轴时，调用 SwapDim，通过 L0 Transpose 交换第0轴和最后一轴，将内部 dim 设为0。DOUBLE 在此前已成为 INT64 视图，实际命中 INT64 条件。

```text
原shape=[D0,D1,...,Dlast]，dim=last
perm=[last,1,...,last-1,0]
内部shape=[Dlast,D1,...,D0]，dim=0，index保持不变
    → IndexFill
    → 再用同一perm交换首尾轴
    → ViewCopy到原shape/stride的target
```

arch22 的 FrontN/FrontP 与 TailN/TailP 入口仅实现2/4字节模板，FrontQ 具备1/8字节实现。多维尾轴若不交换，tiling 会进入 key 3/4，仅在非尾轴强制 key 0 仍不足以支持新增类型。交换保留原填充轴长度和索引值，整条切片只重排布局；填充后恢复即可保持语义。1D首尾轴相同，交换为恒等排列，tiling 通过1D特例进入 Front 分支。

| 场景 | tiling 选择 | 作用 |
| --- | --- | --- |
| 非尾轴或1D，INT64/BOOL/INT8/UINT8/DOUBLE | 强制 key 0，FrontQ | 覆盖1/8字节；API DOUBLE 实际以 INT64 到达 |
| 非尾轴或1D，其余既有类型，Q>=1024 | key 0，FrontQ | 沿用原分流 |
| 非尾轴或1D，其余既有类型，Q<1024且(N>=64或Q>=64) | key 1，FrontN | 沿用原分流 |
| 非尾轴或1D，其余既有类型，其余情况 | key 2，FrontP | 沿用原分流 |
| 多维尾轴，其余既有类型，N>=C*256 | key 3，TailN | FLOAT16等原有尾轴路径保持 |
| 多维尾轴，其余既有类型，N<C*256 | key 4，TailP | 同上 |

API 轴交换与 host key 0 分流必须配合。A2/A3 host 的 x/value/y 从6种扩为9种，分别与 INT32/INT64 index 组合，共18组；两份 JSON 同步增加6组，图声明同步类型说明。Regbase 保持10种类型、20组组合及独立 kernel 配置。

### 2.4 A2/A3 UB 空间布局

空间规划以既有 FrontQ 和公共索引源码为依据。Bub 取实际平台信息，所有区间为按字节给出的半开区间，1 KiB=1024 B。IndexFillBase 通过 `TPipe::InitBuffer(allUbBuf,Bub)` 申请整块 UB，本次不套用参考方案的 A5 静态 Tensor 分配方式。

索引阶段和数据阶段顺序执行，共用 allUbBuf。前一阶段访问及同步完成后才可重解释下一阶段 LocalTensor；活跃空间峰值取互斥阶段的最大地址，不直接相加。实际申请量 Bub 与下表活跃区域大小分别核对。

#### 2.4.1 1 字节和 8 字节数据布局

FrontQ 数据阶段 b=1 对应 BOOL/INT8/UINT8，b=8 对应 INT64/DOUBLE位视图。value 逻辑占 b 字节，按 DataCopyPad 的32 B写入边界预留32 B。

| UB 区间 | 大小 | 对象 | 生命周期 |
| --- | ---: | --- | --- |
| `[0,16384)` | 16 KiB | wsLocal[8192] half | 每次加载最多8192个轴标记，Scalar消费后复用 |
| `[16384,16384+8192*b)` | 8192*b B | 填充值重复区，xLocal前半区 | 当前核数据阶段复用，命中段从此搬出 |
| `[16384+8192*b,16384+16384*b)` | 8192*b B | 未命中段复制区，xLocal后半区 | MTE2写、MTE3读，旧搬出完成后处理下个chunk |
| `[16384+16384*b,16384+16384*b+32)` | 32 B | valueLocal及搬运对齐区 | 加载scalar并完成RepeatValue后不再作为数据源 |
| `[16384+16384*b+32,Bub)` | Bub-(16384+16384*b+32) B | 数据阶段未使用尾部 | 保留，不据此宣称减少InitBuffer申请量 |

```text
b=1：数据阶段活跃上界 = 16384+16384+32 = 32800 B
b=8：数据阶段活跃上界 = 16384+131072+32 = 147488 B
```

索引阶段按 mode 重解释同一空间，u=4/8 为 INT32/INT64 index 字节数：

| UB 区间 | 大小 | 对象 | 生命周期 |
| --- | ---: | --- | --- |
| mode 0：`[0,A32(2N))` | A32(2N) B | 本核N元素half标记及对齐 | 构造并原子搬出后结束 |
| mode 0：`[A32(2N),A32(2N)+2048*u)` | 2048*u B | indicesLocal | 每块最多2048项，消费后加载下一块 |
| mode 1：`[0,4096)` | 4 KiB | GM标记清零用half缓冲 | 分块清零后复用为indices区，不与其同时存活 |
| mode 1：`[0,2048*u)` | 2048*u B | indicesLocal | 扫描index并筛选本核N区间 |
| mode 1：`[2048*u,2048*u+32)` | 32 B | 常量half 1及搬运对齐区 | 为命中位置写标记，相关搬出结束前保留 |
| 同步时：`[0,A32(C))` | A32(C) B | 完成标志轮询缓冲 | 索引操作收尾后使用，读完再进入数据阶段 |

```text
mode0_active = max(A32(2N)+2048*u,A32(C))
mode1_active = max(4096,2048*u+32,A32(C))
data_active = 16384+16384*b+32
UB_active = max(当前mode_active,data_active)
UB_active <= Bub
```

上述公式用于核对区间和对齐，不引入新分配器。标记、索引和数据的元素数量不得与字节数混用；尾块只访问有效元素。容量、DMA对齐和越界检查随实际目标设备执行，不从单一设备容量推导所有平台均满足预算。

#### 2.4.2 流水同步要求

保留 arch22 HardEvent、PipeBarrier、SyncAll 和 GM完成标志，不套用 A5 Regbase 的 Mutex/VF。索引阶段包含跨核依赖，数据阶段主要依赖 Scalar/MTE 可见性及缓冲复用顺序。

| 资源依赖 | 等待所在流水或既有机制 | 释放条件 |
| --- | --- | --- |
| 初始mask/完成标志清零 | PIPE_MTE3_S、初始化末尾SyncAll | 清零完成，各核才进入索引阶段 |
| indices/mask/scalar搬入供Scalar读取 | PIPE_MTE2_S | 对应MTE2完成才GetValue或解释LocalTensor |
| Scalar写本地标记/填充值供Vector复制 | S→V事件、必要PipeBarrier | Scalar写入可见后执行Vector |
| Vector构造标记/重复填充值供后续使用 | PIPE_V_S及后续提交顺序 | Vector完成后再读取或提交搬出 |
| 索引标记写入与发布完成标志 | PIPE_MTE3_S | 本核标记写出完成后发布SYS_FLAG |
| 索引阶段结束后消费最终mask | GM标志轮询、PIPE_MTE2_S | 各核标志均为133后，才能覆盖索引UB并读取最终标记 |
| 未命中复制区搬入、搬出和覆盖 | PIPE_MTE2_S、PIPE_MTE3_S | 输入到齐后搬出；旧MTE3结束后复用复制区 |
| 数据阶段结束 | FrontQ末尾PIPE_MTE3_S | 当前核输出写出完成后结束Stage |

完成标志不是新增公开元数据。复用1/8字节模板不能删除既有同步，也不能因为命中元素写相同值而放宽复制区和输出缓冲生命周期。

#### 2.4.3 Tensor 空间与 workspace 管理要求

UB 沿用一个 TBuf 及其 LocalTensor 子视图。偏移以 uint8_t 基地址的字节数计算，再 ReinterpretCast 为 half、uint8_t、uint64_t 或索引类型；重解释不搬运数据、不转换数值。第2.4.1节的区间及阶段互斥关系作为空间审查依据，不混入独立静态地址分配。

IndexFill key 0 的 GM workspace 按现有 tiling 计算：

```text
user_workspace = A32(N*sizeof(half)+C*sizeof(uint8_t)) = A32(2N+C)
system_workspace = 16*1024*1024 B
kernel_workspace = system_workspace+user_workspace
```

user区的 `[0,2N)` 为mask、`[2N,2N+C)` 为每核标志，尾部补齐32 B。key 0 不申请其他分支的额外gather/repeat区。完整 ACLNN 还可能需要连续化、转置和输出临时空间，由 GetWorkspaceSize 统一返回，不能将kernel公式直接当作接口返回值。

INT64视图仅增加host描述和scalar位模式对象，不创建DOUBLE→INT64设备转换副本。原存储归调用者持有，内部视图随executor管理。正常和空index成功出口均返回实际workspace，空self成功出口返回0；异常出口沿用公共错误码和资源释放机制。

### 2.5 Stage 0 流程和流水

1. 公共入口检查输出参数指针、self/index/value/out非空指针、平台dtype、self/out类型关系及既有shape/dim约束。原位入口将selfRef同时作为源和目标。
2. 创建executor。空self返回workspace=0；非空A2/A3 DOUBLE创建INT64输入/输出视图，用memcpy保存填充值64位模式。
3. 空index只安排Contiguous(self)和ViewCopy，查询实际workspace后返回，不进入填充Stage。
4. 非空主路径执行self/index连续化、0D Unsqueeze、scalar tensor创建；按NeedTranspose安排轴交换，内部dim改为0。
5. A2/A3调用L0 IndexFill。tiling确定P/N/Q、索引mode、分核字段和key；新增类型进入FrontQ。AIV完成索引标记及核间等待，再按Q段填充或复制。
6. 有轴交换则对结果应用同一排列恢复，ViewCopy按目标stride写回out/selfRef，查询完整workspace并返回executor。
7. 第二段API经CommonOpExecutorRun在stream提交任务。读取输出、释放输入或workspace均遵循异步执行完成条件。

公共执行链如下，source/target只是内部变量，不新增公开参数：

```text
GetWorkspaceSize(source,dim,index,value,target,isInplace):
    CheckParams(source,dim,index,value,target)
    executor = CreateExecutor()
    if source.IsEmpty():
        return workspace=0,executor
    if A2/A3 and source.dtype==DOUBLE:
        source,target = 创建INT64等宽view
        value = DOUBLE位模式对应的INT64 scalar
    if index.IsEmpty():
        ViewCopy(Contiguous(source),target)
        return executor.GetWorkspaceSize(),executor
    x = Contiguous(source)
    i = Contiguous(index)
    x/i为0D时分别Unsqueeze为1D
    v = ConvertToTensor(value,x.dtype)
    transposed = NeedTranspose(x,dim)
    if transposed:
        x = SwapDim(x)
        dim = 0
    if IsRegbase() and isInplace:
        y = l0op::InplaceIndexFill(x,i,v,dim)
    else:
        y = l0op::IndexFill(x,i,v,dim)
    if transposed:
        y = SwapDim(y)
    ViewCopy(y,target)
    return executor.GetWorkspaceSize(),executor
```

A2/A3两个API均使用IndexFill。Regbase原位和非原位选择不同L0入口，不执行A2/A3的位视图和轴交换；本次仅对其共用空index出口补写workspace，不能把Regbase非原位流程误写成InplaceIndexFill。

Stage内先完成索引准备，再消费标记，不让索引和数据阶段并行占用同一UB。填充值区跨命中段复用；未命中复制区按chunk顺序执行MTE2→MTE3及覆盖等待。现有实现不引入新双缓冲或VF融合，不承诺本次扩展带来额外流水重叠。

验收沿完整链开展：两个API分别覆盖4个目标类型、两种index类型、首/中/尾轴及负dim、0D/空self/空index、负/越界/重复索引、连续/非连续输入输出、非对齐尾块和超过8192元素的搬运段。INT8/UINT8覆盖数值边界；DOUBLE覆盖高精度值、正负零、无穷、非规格化数及未命中位置NaN位模式。每次恢复原输入后重复执行，比较结果、view外存储、非原位输入及调用者tensor描述。

精度标杆按第2.3.1节构造，越界遵循本接口“跳过”规则，不能直接套用遇越界报错的标杆。输出逐字节比较；辅助mask计数无需与标杆相同。API/tiling单测验证校验和分流，设备验证实际执行；A3实机不能由A2结果替代。

### 2.6 数据搬运汇总

先统计单个FrontQ的逻辑流量。设 K=|H| 为去重后的有效命中位置数，Ehit=P*K*Q、Emiss=E-Ehit；不含DMA补齐、缓存行为及辅助初始化的重复事务。轴交换不改变E和命中元素数。

| 数据 | GM访问次数与字节 | UB驻留/复用 | 批量搬运与L2策略 |
| --- | --- | --- | --- |
| 原输入x | 未命中元素逻辑读1次，Emiss*b B；命中元素无需读原值 | 8192元素复制区，按chunk复用 | 按有效chunk搬入，保持既有cache策略 |
| 输出y | 所有元素逻辑写1次，E*b B | 命中来自填充值区，未命中来自复制区 | 每核每次最多8192元素，尾段按valid写回 |
| value tensor | 每核加载一个元素，逻辑合计C*b B | RepeatValue生成重复区，Stage内复用 | 小块DataCopyPad，不对每个输出元素重复读GM value |
| index，mode 0 | 核间分片读取，逻辑合计M*u B | 每块最多2048项 | 各核只扫描自己的M区间 |
| index，mode 1 | 每个活跃N区间核扫描全部M项，逻辑合计Cactive*M*u B | 每块最多2048项 | 以N区间筛选，不按全局只读一次估计 |
| GM mask | N个half，包含初始化、合并或写1及分块读取，事务数依mode和核分工而定 | 数据阶段每块最多8192个half | 只消费大于0判定，不将计数参与数据数值计算 |
| 完成标志 | C字节，各核发布并轮询；读次数由等待进度决定 | 复用索引UB阶段空间 | 沿用SyncAll和SYS_FLAG，不假设每标志只读一次 |
| Contiguous结果 | 需物化时读取对应view有效数据并写连续结果；连续输入可复用 | 由对应L0管理 | self/index独立判断，DOUBLE按INT64视图执行 |
| 轴交换及恢复 | 每次需物化的Transpose读写各E*b B，两次合计4*E*b B | 由Transpose L0管理 | 恒等排列等可能优化，任务和workspace由executor确定 |
| ViewCopy写回 | 未作别名优化时，逻辑读E*b并按目标stride写E*b B | 由ViewCopy L0管理 | view外元素保持不变 |
| INT64位视图 | tensor数据搬运0 B | host描述，scalar为8字节位模式 | 不生成DOUBLE→INT64转换kernel，不复制整张量 |
| IndexFill workspace | key 0用户区A32(2N+C) B，system区16 MiB | mask和每核完成标志 | 与executor布局临时空间分开核算 |

性能验收在同一设备、同一shape/dim/index/layout和构建配置下比较INT8/BOOL、UINT8/BOOL、DOUBLE/INT64；FLOAT16与变更前实现回归对照。分别检查原位和非原位，覆盖小张量启动开销、长Q、不同索引密度、尾轴转置、非连续view。设备耗时和host端到端耗时分别记录，不将workspace查询混入kernel计时。

同位宽对照的workspace查询值、UB布局和峰值设备内存分别核验，不能只凭查询值相同断言全部内存目标满足。最慢样本以独立进程重复测量、交替执行对照并设置基线自身对照，判断差异是否持续，不以单轮最小值或孤立长尾代替结论。目标是不劣化，实际结果仅在独立测试报告记录。

### 遗留问题

A3须独立完成构建、实机功能、确定性、性能和内存验收，不能由A2替代。950须覆盖两个API既有10种类型及空index返回值；350按产品可用条件确认共用分支。Regbase DOUBLE布局性能属于其自身路径，不在本次套用A2/A3视图方案。

DOUBLE完整INT64视图链作为选定实现验收，不将未经逐项对照的原生DOUBLE布局性能归因写成已证实结论。INT8/UINT8原类型前后处理若未满足同位宽目标，应先定位具体L0任务，再决定是否独立优化，不预设额外视图或新增kernel。

交付时同步核对以下文件与设计一致：

| 类别 | 文件 | 交付要求 |
| --- | --- | --- |
| ACLNN | index/index_fill_d/op_api/aclnn_index_fill.cpp | 两个API共用9类型；A2/A3 DOUBLE视图；1/8字节轴交换；空index补写workspace |
| Host / tiling | index/index_fill/op_host/index_fill_def.cpp、arch22/index_fill_tiling.cpp | A2/A3的18组注册与key 0一致，Regbase override保持原范围 |
| 编译配置 | index/index_fill/op_host/config/ascend910b/index_fill_binary.json、ascend910_93/index_fill_binary.json | x/value/y与index组合对应，目标构建产物可加载 |
| 图声明与公开资料 | index/index_fill/op_graph/index_fill_proto.h、aclnnIndexFill&aclnnInplaceIndexFill.md | 两个API的设备和dtype说明一致，区分新增类型与已有FLOAT16 |
| 单测及设备程序 | API/tiling单测、test_aclnn_inplace_index_fill_types.cpp | 覆盖分流、位模式、非连续view、空分支和其他设备回归 |

商用交付前按上述接口矩阵完成目标设备验收，并归档精度、确定性、性能、workspace及峰值设备内存记录。本文只维护方案、资源预算和验收方法，不写入执行日期、通过数量、耗时及设备测试结果。
