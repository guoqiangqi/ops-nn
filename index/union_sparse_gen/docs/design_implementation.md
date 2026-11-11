# UnionSparseGen 实现核对附录

> 当前正式交付限定X1/Y128/W8/mask1/layout4/sorted=true/residual0，默认Y128，G字段为totalqUnionNum / totalq_union_num。
> 本文保留的Y4、W16/32、membership、无序及补尾算法说明属于内部完整实现/后续能力，本期正式入口拒绝这些组合。
> 当前接口与可执行示例以[ACLNN](aclnnUnionSparseGen.md)、[Torch](torchapi_union_sparse_gen.md)和[M06验证报告](m06_validation.md)为准。


> 实现基线：`cdc55d88d`，包含2026-11-11 A5大输出调度与membership写回修复；验收状态见测试报告。
> 方案的数据流、算法选择及推导先看 [设计主文](design.md)。本附录保留实现评审所需的公式、
> 精确条件、地址范围、资源预算和同步闭环，按问题查阅即可。

| 要核对的问题 | 位置 |
|---|---|
| 输入长度、并集、mask和容量定义 | [A～C](#symbols) |
| 任务归属和精确key条件 | [D](#tasks)、[E](#keys) |
| A2资源、归并、表/排序、writer | [F～I](#a2-resources) |
| A5 Warp、资源、表/排序和同步 | [J～N](#a5-ordered) |
| 搬运成本、整数安全、入口和验收 | [O～Q](#traffic) |

<a id="symbols"></a>

## A. 符号、长度和物理布局

| 符号 | 定义 |
|---|---|
| H | 稀疏模式 head 数，即 sparseIdx 第0维；不自动等于 attention 的 Q head 数 |
| T | sparseIdx 的 query 存储行数，第1维是各请求存储区间拼接 |
| K | 每行 block ID 存储容量，第2维，必须为正 |
| B | 前缀模式为cuSqlenQ长度减1；固定槽位模式为seqUsedQ长度 |
| Y / W | blockY / unionSize，分别为 KV 块 token 数、query 合并行数 |
| qStart[b] | 前缀模式cuSqlenQ[b]；固定槽位模式b*(T/B)，不是有效长度前缀和 |
| Q[b] / KV[b] | 请求有效 Q/KV 长度，优先 seqUsed，否则前缀差分 |
| G[b] / G | ceil(Q[b]/W) / 所有请求的组数之和 |
| L[b] / Lmax | ceil(KV[b]/Y) / max(1,max_b L[b]) |
| U | 每组输出槽位容量，min(W×(K+residualMode),Lmax) |
| r / q | 组内 query 槽号 / 请求内 query 位置 |
| g / h / j / t | 全局 query 组号、稀疏 head、并集槽号、块内 KV token 位置 |

`cuSqlenQ` 描述存储边界，`seqUsedQ` 描述有效长度；后者不会改变请求存储起点。
`cuSqlenKv` 省略时必须提供 `seqUsedKv`，适用于 PA 接入。
两类 seqUsed 可独立提供；提供对应前缀时，有效长度必须处于存储容量内。
maxQSeqlen/maxKvSeqlen保留默认值-1；有对应长度tensor时完全忽略数值（包括-2、0和小于实际长度的正值），不能替代长度tensor。

所有模式 tensor 均为连续 int32 ND：

```text
sparseIdx[h, qStart[b]+q, k]      offset = (h*T + qStart[b]+q)*K + k
sparseCount[h, qStart[b]+q]       offset = h*T + qStart[b]+q
unionSparseIdx[h,g,j]            offset = (h*G+g)*U+j
unionSparseCount[h,g]            offset = h*G+g
exactMask[h,g,j*Y+t]             offset = ((h*G+g)*U+j)*Y+t
```

上式 offset 单位为 int32 元素，GM 字节地址为 tensorBase+4×offset。
块 ID 是请求内逻辑 KV 块号，不是 PA 物理页号，也不是 token ID。

<a id="semantics"></a>

## B. 唯一数学语义

对请求 b 的局部组 a，定义 q0=aW、R=min(W,Q[b]-q0)，仅处理 r∈[0,R)。
query 的右下对齐 causal 可见长度为：

```text
q = q0+r
V[r] = KV[b]-Q[b]+q+1
n[r] = clamp(sparseCount[h,qStart[b]+q], 0, K)
```

只读取 sparseIdx 的 `[0,n[r])` 有效前缀。负 ID 与 ID≥L[b] 被过滤。
`isInputIdxSorted=true` 承诺该前缀非降序，允许重复；它不是让 kernel 自动检查或修复排序。

对每个 query，先构造选中块集合 S[r]：

```text
residualMode=0:
    S[r] = 有效前缀中满足 0<=id<L[b] 的 ID 集合

residualMode=1:
    complete[r] = floor(V[r]/Y)，仅在 V[r]>0 时有意义
    S[r] = 有效前缀中满足 0<=id<L[b] 且 id<complete[r] 的 ID 集合
    若 V[r]>0 且 V[r]%Y!=0：加入 floor(V[r]/Y)
```

mode1 的额外项是虚拟输入，不改写 sparseIdx，也不挤掉任何已选完整块。
V≤0 时不补块；V 恰好为 Y 的倍数时不强制加入当前完整块。
count=0 仍可因 mode1 得到尾块。

并集与 membership 定义为：

```text
I = sort(unique( union_r S[r] ))
C = |I|
M[id] = OR_{r: id in S[r]} (uint32(1)<<r)
```

输出的第 j 个有效槽为 I[j]。对块内 token t：

```text
p = I[j]*Y+t
exactMask[j*Y+t] = OR_r ((uint32(1)<<r)
    if I[j] in S[r] and p<KV[b] and p<V[r] else 0)
```

等价的 writer 形式为：

```text
causalBase = KV[b]-Q[b]+q0
first = p-causalBase
validRows = 0xffffffff                  if R==32
            (uint32(1)<<R)-1            otherwise
causalMask = 0                         if p>=KV[b] or first>=R
             validRows                 if first<=0
             validRows & (0xffffffff<<first) otherwise
exactMask[j*Y+t] = M[I[j]] & causalMask
```

所有移位在 uint32 域进行，先判断边界，避免移位32。写回 int32 是相同比特模式；
例如 W32 全位有效的 mask 为 -1，而不是数值错误。
mode0 中合法但 causal 后全零的块仍留在 I 中，不能凭 mask=0 再删块。

完整手工例见 [设计主文第2章](design.md#example)。

<a id="capacity"></a>

## C. 自动容量、完整写回和边界证明

每行最多提供 K 个显式条目，mode1最多再提供1个虚拟条目。因所有有效块均在
`[0,L[b])`，每组不同块数满足：

```text
C <= min(R*(K+residualMode), L[b]) <= U
```

因此合法元数据下不需要截断。容量与 overlap 无关，也不读取 index 推断实际去重率。
有效输出之外的所有 j∈[C,U) 都写 idx=-1、对应 Y 个 mask=0；count 只统计有效块。

容量与安全检查的责任分布：

| 位置 | 检查 |
|---|---|
| 公共 Python 入口 | CPU可见前缀或固定槽位、有效长度、容量和输出字节数；max数值忽略 |
| Meta / C++ bridge / ACLNN / GE host | 属性、dtype/shape、几何范围、乘法及输出字节数溢出 |
| Kernel | count钳制、实际请求定位、合法ID过滤、有效query和causal边界 |

正式低层入口的 G/Lmax 来自调用方已有 CPU 元数据，不新增 NPU→CPU 回读。
低层不会扫描 GPU 长度 tensor 重新验证 G/Lmax；调用方必须提供与有效长度一致的提示，
不能通过缩小提示调节容量。上述容量证明以此契约为前提。

G=0 时 ACLNN 提前返回零工作区 executor，不进入 host tiling/kernel；输出对应维为空。
单个空请求只贡献0组，后续请求起点不变。KV=0但Q非空时，Lmax仍至少为1，实际L[b]=0，
结果 count=0、idx=-1、mask=0。负 causal 边界不被额外禁止。

<a id="tasks"></a>

## D. 任务域、分核和地址所有权

逻辑 work 为一个 `(head, queryUnionGroup)`：

```text
Nwork = H*G
h = work/G
g = work%G
```

令 AIV 可用核数为 Ccore，P=max(1,min(Ccore,Nwork))，d=Nwork/P，e=Nwork%P。
一般连续分配：

```text
count[c] = d + (c<e)
start[c] = c*d + min(c,e)
work ∈ [start[c], start[c]+count[c])
```

A2 对 B=1 且 G≥P 使用交错分配 `work=c+iP`，均衡真实 prefill 的 count 梯度；
其余采用连续分配。A5 使用连续分配；membership 在核内逐 work 处理。

定位请求时，在 G[b] 的前缀区间内查找 g，得到 b、局部组 a 和 q0。
A2 缓存最多128个请求的四类长度元数据，跨窗口更新；A5 从设备长度定位并写入共享状态。
空请求直接跳过，不产生跨请求的合并组。

A5 WarpMerge 的一个512线程 VF 包含16个warp。每个warp处理32/W个独立子组：

| W | 每warp子组数 | 每VF初始子组数 |
|---:|---:|---:|
| 8 | 4 | 64 |
| 16 | 2 | 32 |
| 32 | 1 | 16 |

子组 i 处理 start+i，再以该VF子组总数为步长处理后续 work。
每个子组只拥有自己的输出区间。membership 的512线程共同处理一个 work，然后复用核内 UB。

不同核的 work 不重叠，每个 work 独占 U 个 idx、1个 count和U×Y个mask元素。
没有跨核共享中间结果、跨核flag或GM原子归约。局部 membership 原子 OR 只作用于本核UB。

模型规格的任务数和最终执行路径见 [设计主文第7章](design.md#model)。


### D.1 任务与输出规模代入
H=1、Q=KV=16384、Y4、W8、K512、mode1：

```text
G=2048，Lmax=4096，U=min(4104,4096)=4096
Nwork=2048
```

以平台参数 Ccore=40/56 演算：A2 P=40，每核51或52组，前8核多1组；
A5 P=56，每核36或37组，前32核多1组。A5 W8 每VF64个子组足以覆盖此例每核任务。
这些数值是参数代入，实际 P 始终取运行平台查询值，不在代码写死40或56。

输入 idx=32MiB，输出 idx=32MiB、mask=128MiB、count=8KiB。
Q2048/KV262144 同规格时 G=256、Lmax=65536、U=4104，输出总量为21,013,504字节。
这些是静态字节数推导，不是带宽或耗时实测。

<a id="keys"></a>

## E. tilingkey 与编译分发

共同入口先判断 `ordered = isInputIdxSorted && residualMode==0`。
属性约束可用算法，host 再结合资源选择 key；key 不直接编码模型或排序属性。

| A2 key | 编号 | 编译模式 |
|---|---:|---|
| ORDERED_MERGE | 0 | 通用有序资源布局，内部保留单行/Tree/表等选择 |
| ORDERED_VECTOR256 | 8 | W8、256向量宽度资源布局 |
| ORDERED_VECTOR512 | 108 | W8、512向量宽度资源布局 |
| MEMBERSHIP_TABLE | 1 | 只编译表处理入口 |
| MEMBERSHIP_ADAPTIVE | 2 | 实际请求按L选择表或Sort32/MrgSort |

A2 有序 host 条件保持原值：

```text
inputBound = W*min(K,512)
boundedWork = Lmax<=128 && inputBound<=512
batchedVector = ordered && W==8 && inputBound>=512 && !boundedWork
key = ORDERED_MERGE             if !batchedVector
      ORDERED_VECTOR512         if batchedVector && Y==8
      ORDERED_VECTOR256         otherwise
```

扩展语义在 UB 预算完成后计算 SortFits。若不能驻留排序，或 Lmax≤128，选择 TABLE；
其余选择 ADAPTIVE。ADAPTIVE 在请求定位后，仅以实际 L[b]>128 决定排序，否则走表。
这保留一次变长调用中短域和长域使用不同算法的能力。

| A5 key | 编号 | 编译模式 |
|---|---:|---|
| ORDERED_WARP_MERGE_W8 | 0 | W8 WarpMerge |
| ORDERED_WARP_MERGE_W16 | 16 | W16 WarpMerge |
| ORDERED_WARP_MERGE_W32 | 32 | W32 WarpMerge |
| PACKED_MEMBERSHIP | 1 | packed表与presence压紧 |
| RADIX_MEMBERSHIP | 2 | 原生整数排序与分段OR |

A5 有序路径通常按 W 选择前三者；下列条件同时成立时改用现有PACKED_MEMBERSHIP：

```text
sorted && residual == 0
0 < H*G < coreNum
U*Y >= 512*512                 // 每组mask容量至少1MiB
D = align256(Lmax)
M = align8(min(U,512*32))
D*(W+1)/8 + 8*M + 608 + 65536 <= UB
```

该条件只对核数不足的大输出启用整块协作，不引入新key，也不改变有序集合语义。
只有完整逻辑域可驻留才切换，避免让原有有序输入反复扫描分片。
其余扩展路径优先全域驻留表，不能驻留全域且完整排序预算可容纳时
选择 Radix，其余选择分片表。W 改变warp内子组拓扑，故有序路径隔离编译；
Y、K、Q/KV不再进行笛卡尔积 key 编码。

两端 key 名称在 host/kernel 共用头文件。数字是CANN分发编码，A2旧编号保留以控制改动范围。
A5 tiling data 不再携带独立 algorithm 字段；kernel 使用模板/if constexpr分离入口和初始化。
各入口保持同一membership和mask语义。A2复用Flush，A5的packed/Radix共用
WriteExtendedPairs；WarpMerge保留子组writer并共用BuildCausalQueryMask。

<a id="a2-resources"></a>

## F. A2 UB 规划、地址与生命周期

设 U_B 为平台查询的每核UB容量，I为输入窗口元素数，Rin为输入行数，O为单slot mask输出字节数，
Ttile=O/(4Y)，A为algorithmBytes。以下为默认构建配置的host规则：

- 向量布局初始I=512、O=16KiB；W8且Y!=8时I=256。
- W>8时I至多128；W>8、Y128或K≤128时O至少32KiB。
- 非batchedVector布局统一I=128、O=32KiB、Rin=32；向量布局Rin=W。
- 扩展语义将O设为16KiB。以上是资源预算，不修改输入合法范围。
- 预算不足时先减半O到 max(1024,32Y)，再减半I到8；仍放不下则返回失败。

完整固定预算为：

```text
F = 16384 + (4*136*4+128) + Rin*I*4
    + 2*O + 2*(O/(4Y))*8 + (O if Y==4 else 0)
A = floor((U_B-F)/32)*32
```

16KiB为编译器/私有状态预留；2176字节元数据、128字节count、输入、两份pair、两份mask、
Y4偏移表全部计入。扩展路径要求A≥1280，排序还需额外满足附录H的完整预算。

TPipe 决定 TBuf 的物理基址，本文不假定UB绝对物理地址从0连续分配。
下表区间相对各自TBuf基址，均采用32字节对齐分配；slot拆分是明确的内部偏移。

| TBuf / 相对区间 | 大小 | 首次写入、最后消费与复用条件 |
|---|---:|---|
| metaBuf [0,2176) | 4×136×4 | MTE2更新长度窗口，S定位请求；换窗口前旧长度不再使用 |
| countBuf [0,128) | 32×4 | MTE2读取有效行count；归并结束可复用首元素写count输出 |
| inputBuf [0,4RinI) | 4RinI | 有效前缀搬入；读入完成后被归并消费；压紧时可复用为ID/转换scratch |
| pairBuf slot s：[8sTtile,8(s+1)Ttile) | 每slot 8Ttile | 前半idx、后半membership；writer/MTE3结束后复用 |
| outputBuf slot s：[4sTtileY,4(s+1)TtileY) | 每slot O | V/S生成mask，MTE3读完后复用 |
| algorithmBuf [0,A) | A | 当前选中算法独占，表或排序/向量scratch相互排他 |
| broadcastBuf [0,O)，仅Y4 | O | S初始化Gather字节偏移，后续只读，覆盖全部可能索引 |

Y4表压紧最多取 min(Ttile,RinI) 个ID。输入窗口已消费后，inputBuf复用为连续ID，
W8 byte membership在当前tile内转为half再转int32；0～255可精确表示，没有精度损失。
选位bitmap使用 algorithmBuf 内表尾部区域，按当前tile大小使用，不分配全L的第二份数组。

表的分片容量为 floor((A-1024)/sizeof(TableT)/64)×64，W8用uint8，W16/32用uint32。
表长度按64行圆整并额外保留64行guard，所用表、guard、bitmap读取区域全部初始化。
表内有效成员在最后一轮累积后保持不变，逐tile压紧结束才可清零处理下一片。

<a id="a2-ordered"></a>

## G. A2 有序归并

有序输入的主不变量是每行游标只前进，当前候选是该行剩余有效ID的最小值。
根据实际count汇总E和活跃行数，动态选择：

1. 空输入：只写输出padding和count=0。
2. 只有一行活跃：顺序推进并去除相邻重复，membership为该行bit。
3. 多行且表工作量和容量合适：TableFast累积membership，再升序压紧。
4. 满足向量预算和工作量门槛：驻留或流式向量归并。
5. 其余使用Tree维护各行当前最小ID；命中同一ID的所有行同时贡献membership并继续推进。

这些是一个算法族内部的数据相关选择，不各自新增key。
表/Tree的既有工作估计为：

```text
TableWork(E,a,L) = E + (align64(L)+64)/8 + 8a  if L<=128
                  E + ceil(L/8) + 64a         otherwise
PreferTable = false                          if L>128 && E<512
              10*TableWork < 9*(2E)          otherwise
```

向量布局在E≥512、活跃count行数>1时评估驻留/流式计划。驻留预算含两份proposal buffer和
VectorScratchBytes(v)=64v+1024；run数≤128、输出tile和双输入窗口也需满足条件。
工作模型保留输出公共成本、活跃行数、input run数与proposal数量，要求估计收益具有10%余量。
它是经校准的工作量模型，不是单个shape的开关，完整表达式见 `PreferVectorWork`。

流式归并使用每层有界run缓冲；leaf从min(I,v)开始，按
`W*leaf*8*levels+VectorScratchBytes(v)<=A` 递减，leaf<32不启用。
levels在W≤16时为3，其余为4。输入、run输出和层级游标只在相应消费者完成后复用。

<a id="a2-membership"></a>

## H. A2 无序/补尾：表与批量排序

#### 表路径

```text
for base in [0,L[b])，步长为表分片容量:
    初始化当前片表、guard和压紧bitmap
    for 有效query行r:
        按count有效前缀分窗口读取
        过滤ID和mode1完整块边界
        若ID属于当前片：table[ID-base] |= 1<<r
        若虚拟尾块属于当前片：同样OR其query位
    按ID递增压紧当前片，并交给共用writer
写剩余padding，等待两个输出slot结束，写count
```

不同片按base递增输出，故跨片仍升序。一个ID只属于一片，无跨片重复合并。
这条路径适用于单行和所有count为0的组，不进入依赖有序输入的单行/Tree处理。
分片会重复读取有效前缀，是有界资源下的明确代价。

#### Sort32＋MrgSort路径

host与kernel共享 `MembershipSortFits`：

```text
S = align32(K+residualMode)
N = W*S
N<=32*255=8160
16*N+20480<=A
```

20480包含256向量宽度scratch及无序分段扫描的额外偏移表。
实现先检查K和可乘范围，再对齐/乘法，避免大K虽不符合排序条件却先产生整数溢出。

algorithmBuf 的相对字节布局：

| 区间 | 内容 | 生命周期 |
|---|---|---|
| [0,8N) | 原始key/payload分区；之后作为归并交替buffer | 装载完成至最后一轮归并/压紧 |
| [8N,16N) | Sort32 interleaved结果；之后与前区交替 | Sort32完成后成为当前有序run输入 |
| [16N,16N+20480) | Gather、选位、分段OR与扩展shift scratch | 初始化后按当前布局复用 |

ID按位编码为 `keyWord=0x7effffff-ID`，再reinterpret为float作为排序key，payload为query位。
这是整数位模式的一一映射，没有int32到FP32数值转换。合法输入长度与Y≥4使ID位于
`[0,2^29-1]`，编码落在正有限float区间，按float降序等价于ID升序；0是无效sentinel。
因此不会出现ID大于2^24的数值舍入，也不能复制普通score排序的TopK截断。

处理顺序为：

```text
初始化两份key/payload存储及所有被读取的scratch
按有效count装入各行，过滤ID，写虚拟尾块；无效槽key=0,payload=0
批量Sort32生成32条记录的短run
逐层四路MrgSort；两块UB交替，只有一个剩余run时用V管道位精确拷贝
按有序key做分段OR，保留跨tile pendingKey/pendingBits
还原ID，输出升序唯一的(ID,membership)，再写padding/count
```

分段OR采用按距离扩展的同key传播；无序输入的重复段长度不受W限制，需要覆盖整个tile，
不能照搬“每行已去重、最多W个重复”的有序路径假设。跨tile保留最后一个未闭合重复段，
与下一tile首段合并后才输出。只在证明没有更长同key跨度时提前结束传播。

当全部有效query的count≥K、K按8对齐且rows×K可放入inputBuf时，连续搬入完整有效前缀；
其余按count分窗口读取。该优化不读取padding，不增加GM排序结果或每线程K512数组。

#### A2预算代入

以 U_B=196608 字节、Y4/W8/K512/mode1演算：Rin=32、I=128、O=16384、Ttile=1024，
F=100608，A=96000。S=544、N=4352，排序需要90112字节，处于预算内。
所以Lmax>128的调用可选择ADAPTIVE，实际请求L>128走排序。数值是平台参数代入，
运行仍查询 U_B，不把该UB容量作为接口条件。

<a id="a2-writer"></a>

## I. A2 共用 writer、双slot与事件闭环

writer接收升序 `(ID,membership)`。利用升序ID将当前输出tile分为完全可见前缀、causal过渡区、
全零后缀；只有过渡区逐token修正，不对每个输出块进行完整标量扫描。
Y4通过预初始化Gather偏移展开4列；Y8/16/128使用Brcb广播，不能把Y4代入Y/8广播次数。
越过有效KV的token始终写0。padding写入idx=-1、mask=0，完整padding slot可在安全复用后保留其值。

| 同步资源 | 范围与方向 | 初始状态与复用条件 |
|---|---|---|
| EVENT_ID0 | 单核S/MTE2/V/MTE3依赖，按HardEvent方向区分 | 在调用点显式Set/Wait；metadata先发起全部非重叠DMA，再统一等待MTE2→S |
| EVENT_ID1/2 | 输出slot0/1，MTE3→S及MTE3→V | pending初始false；提交DMA后Set，覆盖该slot前Wait |
| EVENT_ID3/4 | 有序向量输入slot0/1，MTE2→V | 仅实际排队读入时通知，对应Pack消费前等待 |
| EVENT_ID5 | membership排序的驻留输入，MTE2→V | DMA后Set；独立初始化排序scratch后、首次消费输入前Wait；即使没有有效块也成对消费 |
| PIPE_V barrier | 同核向量生产者→下一向量消费者 | 防止Gather/Compare/OR等读到未完成结果 |

实际使用编号0～5，没有跨核事件。同一HardEvent方向和编号的事件在Wait消费前不得再次Set。
EVENT_ID5与有序输入的3/4分开，避免驻留输入完成通知与已有预取槽的生命周期混淆。

输出复用伪代码：

```text
pending[0]=pending[1]=false
BeginTile(s):
    if pending[s]: Wait(MTE3_S,s); Wait(MTE3_V,s); pending[s]=false
    绑定该slot的pair和mask视图
Flush(s,n):
    生成有效mask或padding
    Set(S_MTE3,0); Wait(S_MTE3,0)
    Set(V_MTE3,0); Wait(V_MTE3,0)
    DMA idx[n]与mask[n*Y]
    Set(MTE3_S,s); Set(MTE3_V,s); pending[s]=true
    s ^= 1
    BeginTile(s)
组结束：等待两个pending slot；用countBuf写count，等待count写出后再复用
kernel结束：等待两个slot；恢复向量mask状态
```

只有已提交DMA的slot才等待，首组、尾组、空组和slot回绕不需要虚构初始通知。
CopyInput仅发起DMA；调用点分别负责旧buffer的复用保护和新数据首次消费前的等待，
没有封装绑定Set/Wait的通用Fence。普通标量读取保留S→MTE2及MTE2→S依赖，
驻留向量输入另保留V→MTE2复用保护，并用MTE2→V通知数据到达。PIPE_V不能代替数据到达事件。
ReduceVectorPart在调用AppendVectorPairs前完成V→S；Append不重复等待。若其入口触发Flush，
prefix变为0而不会发生标量前缀读取，后续向量写入仍由输出slot的Wait保护。
组末的输出与count等待保留：countBuf下一组会同时作为DMA目的地和标量写入区，不能单独删除等待。

<a id="a5-ordered"></a>

## J. A5 WarpMerge

有序、不补尾时，一条lane对应一行query；每个W-lane子组维护各行当前有效ID。
通过宽度为W的shuffle-min得到最小块号，用warp ballot取所有命中行，并截取本子组位段。
命中行推进并跳过相邻重复，无效ID继续跳过，直到子组所有行均结束。

- W8/16/32为不同编译key，Y4/8/16/128和地址宽度仍为类型化调用选择。
- 当前count钳制到[0,K]，无效query行不读输入。
- Y4/8由对应token lane写列，Y16使用短标量writer；Y128全可见/全零块用uint4写，
  只有causal边界块逐token生成mask。
- 子组独立写count、padding idx和uint4零mask。此路径没有CTA级共享状态和UB scratch。

不活跃子组不参加其它子组的工作，也没有CTA barrier需要所有子组汇合。
每个有效子组内部的lane都按相同归并轮次执行shuffle/ballot。

<a id="a5-resources"></a>

## K. A5 membership资源与共享状态

Packer/Radix每次用512线程处理一个work。host先从平台UB扣除64KiB编译/缓存预留和608字节
共享状态，得到可用scratch A5avail。仅所选算法的scratch由TPipe初始化，并通过
SetDynUBufSize显式预留scratch+608；不能只创建TBuf而不预留SIMT共享空间。

共享状态相对state基址的布局：

| 区间 | 字段 |
|---|---|
| [0,64) | qStart、qLen、kvLen、local、rows、logical、head、outputBase，8个int64 |
| [64,88) | inputCount、recordCount、rank，3个int64 |
| [88,216) | prefix[32]，int32 |
| [216,344) | counts[32]，int32 |
| [344,608) | starts[33]，int64 |

每个work开始协作清零整个state，barrier后由线程0定位请求、钳制count并生成行前缀，
再次barrier后各线程才能读取。共享状态不跨work保留。

host分配compact容量M，初值align8(min(U,512×32))；若8M+2048放不下则递减，最低32。
由剩余空间求256块对齐的表容量：

```text
A5avail = U_B - 65536 - 608
Dmax = floor((A5avail-8M)*8/(W+1)/256)*256
D = min(align256(Lmax), Dmax)
tableScratch = D*(W+1)/8 + 8M
```

Dmax<256则资源失败。完整表的布局为：

| 相对scratch区间 | 内容 |
|---|---|
| [0,DW/8) | packed W-bit membership表 |
| [DW/8,D(W+1)/8) | 每逻辑块1bit的presence |
| [D(W+1)/8,D(W+1)/8+4M) | compactKeys |
| [D(W+1)/8+4M,D(W+1)/8+8M) | compactBits |

Radix的预算为：

```text
Nraw = W*(K+residualMode)
Nr = align8(Nraw)
Tmp = align32(GetSortMaxMinTmpSize(...).maximum)
radixScratch = 16*Nr + Tmp
```

只有下界和完整scratch均放得下时才认为可用。Scratch中前16Nr依次为四份uint32数组：
keys、bits、sortedKeys、sortedBits，各4Nr字节；后面为SDK查询的最大临时区。
state独立分配。排序完成且输出可读后，输入keys/bits区域可改作压紧输出，不能覆盖仍在读取的sorted数组。

以 U_B=253952 字节的资源参数演算，A5avail=187808。Y4/W8/K512/mode1：
Q=KV16384时D=4096、M=4096、tableScratch=37376，含state为37984字节；
Q2048/KV262144时D=65536、M=4104、含state为107168字节。这两例全域表均可驻留，选择PACKED。
更长域超过D时，若Radix完整预算可用则选RADIX，否则保留分片表。
U_B和SDK临时区在实际调用中查询，不将示例资源数当作硬件通用常量。

<a id="a5-table"></a>

## L. A5 PackedMembership

每个uint32存32/W个块的membership。令a=log2(W)、p=32/W、local=id-base：

```text
tableWord = local/p
bitOffset = r + (local%p)*W
table[tableWord] atomic_OR= uint32(1)<<bitOffset
presence[local/32] atomic_OR= uint32(1)<<(local%32)
```

线程协作读取每行有效前缀，过滤mode1完整块边界后累积显式块及虚拟尾块。
每片清表、累积和压紧之间均有CTA barrier，未初始化的表字不能进入压紧。

压紧按presence word的ID顺序进行：每线程popcount当前word，warp shuffle求局部前缀，
各warp尾线程写warp总数；线程0只扫描16个warp总数，形成CTA前缀。
各线程按word低bit到高bit提取ID，利用前缀确定互不冲突的位置。
不是由线程0逐块扫描完整逻辑域。

当M≥U，所有压紧结果可累计保存在compact区，最后统一写回；否则按受M约束的bitmap slab
压紧并写出，每个slab最多产生32×slabWords≤M条记录。rankBase跨slab和分片累积，
base递增、word递增、bit递增共同保证全局升序。

inputCount=0时全CTA一致走只处理虚拟尾块的快捷路径，不扫描完整域。
V随r递增，tail block非降序，线程0最多遍历32行并相邻去重即可，随后协作writer写出。
partial group和空输入的分支条件都是CTA统一条件，不制造barrier分歧。

<a id="a5-sort"></a>

## M. A5 RadixMembership

行前缀starts以 `count[r]+residualMode` 累加，为每行预留有效前缀及可选虚拟槽。
记录总数recordCount≤Nraw≤Nr；输入有效部分均初始化，非法记录使用key=0xffffffff、bits=0。
空闲对齐区同样初始化。排序仅处理recordCount条记录，按ID升序排列有效key。

```text
PrepareRadixMembership：定位、清输出、生成记录
  → PIPE_ALL，V_S通知/等待，标量读取recordCount
  → AscendC::Sort<uint32_t,uint32_t,...>，payload为queryBit
  → PIPE_ALL
  → CompactRadixMembership：相邻key边界、prefix排名、分段atomic OR
  → PIPE_ALL，允许下一个work复用scratch/state
```

inputCount=0时Prepare已输出虚拟尾块或空结果，整个CTA结束该work，标量入口不再执行Sort。

压紧按512记录slab进行。相邻不同key标记为段头，由ExtendedPrefix计算段号；
一个跨slab重复段以读取sortedKeys[i-1]判定，并沿用上一slab最后一个段号。
同一段的bits通过UB atomic OR归并。compactBits在使用前按输出容量清零，段头唯一写compactKeys。
barrier完成后，count=不同key的段数，writer再生成exactMask。

重复出现同一query位时，OR仍幂等；不能用加法替代，否则会发生进位污染。
同ID来自显式输入和其它query的虚拟尾块时也按同样规则合并。

<a id="a5-sync"></a>

## N. A5 同步、writer和输出生命周期

| 同步点 | 生产者 → 消费者 | 保护内容 / 复用条件 |
|---|---|---|
| state清零后barrier | 全CTA → 线程0 | 线程0开始填字段前，旧work状态已清空 |
| state填充后barrier | 线程0 → 全CTA | 请求位置、count、starts及统一分支条件 |
| 表清零/原子累积后barrier | 全CTA → 全CTA | presence和membership对压紧可见 |
| prefix的两次barrier | warp尾 → 线程0 → 全CTA | warp总数及warp基址 |
| compact写入后barrier | 全CTA → writer | ID与membership完整，禁止提前覆盖 |
| Radix间PIPE_ALL与V_S | VF/V → 标量/Sort/VF | count可读、Sort输入完成、排序结果可读 |
| work末尾barrier/PIPE_ALL | 当前work → 下一work | scratch/state和压紧区可安全复用 |

PackedMembership每个slab的压紧后barrier保护共享prefix读完及compact写完；
流式输出时writer末尾barrier保护compact读取完成。之后只有线程私有rankBase更新，
不再叠加一次barrier。retainAll分支使用互不重叠的compact区间，下一slab可直接进入prefix计算；
下一分片清表前，所有旧table读取已经经过压紧后barrier。

A5共用writer先清满输出idx=-1、mask=0，再写有效ID和mask；没有未写padding。
Y是4的倍数，mask块起点字节偏移4×Y×(work×U+rank)为16的倍数，
因此可按uint4清零和写出有效mask。有效区用扁平向量序号i映射：

```text
s = log2(Y)-2
rank = i >> s
token = (i & ((1<<s)-1))*4
```

相邻线程写相邻uint4；idx仍按rank协作写入。令C=KVlen-Qlen+groupLocal，
first=id*Y+token。当first+3<=C且first+3<KVlen时，四列均为membership；
当first>=KVlen或first>=C+rows时，四列均为0；其余四列逐个调用原causal helper。
计算使用现有32/64位地址类型，保持负causal边界和bit31的整数位语义。
count是CTA一致值；count=0不读取compact数据，所有线程仍在同一出口完成一次barrier。
清满再覆盖有效部分意味着membership路径的GM写出可能多于一次最终输出大小，
不能把固定输出字节数直接当作唯一写流量。WarpMerge则写有效区后补padding。

本算法族只用核内barrier和一个V_S方向EVENT_ID0；没有跨核flag、软件全局barrier或workspace计数器。
排序、表和Warp的同步代码按编译key分离，不让空行或某个lane单独跳过CTA barrier。

<a id="traffic"></a>

## O. 空间、搬运、复杂度与整数安全

| 项目 | A2 | A5 |
|---|---|---|
| GM输入 | idx/count/长度，按有效前缀与请求读取 | 同左 |
| GM输出 | idx/count/mask完整写回 | 同左 |
| 用户算法workspace | 0 | 0，无GM bitset或排序记录 |
| SDK系统workspace | 本后端不使用额外库工作区 | host提供GetLibApiWorkSpaceSize，生成入口初始化 |
| UB | 按附录F预算，algorithm区域排他复用 | Warp无scratch；membership按附录K预算 |
| L1/L0/Cube | 不使用 | 不使用 |
| 寄存器/私有状态 | 游标、树/向量状态及标量，预留16KiB预算 | SIMT lane状态及编译预留64KiB预算 |

预留预算不是实测寄存器占用数。本文不据性能变化推断一定发生寄存器溢出或指令缓存问题。

令E为本组钳制后有效前缀条目数，Pchunk为域分片数，C为实际并集长度：

| 路径 | 主要输入/计算成本 | GM输出成本 |
|---|---|---|
| A2 Tree/单行、A5 Warp | 随E推进；小固定W的比较/shuffle与去重 | 4U+4UY+4字节，含padding |
| A2/A5表 | 有效前缀约4E×Pchunk字节；表清零/扫描随域长 | A2完整输出；A5另有有效区覆盖写 |
| A2批量排序 | 有效输入约4E；UB排序随对齐N和归并层数增长 | 完整输出，无GM排序中间结果 |
| A5 Radix | 有效输入约4E；SDK整数排序、线性分段OR | 完整清零加有效区覆盖写 |

count一般每组读R个int32；A2长度窗口可跨组复用，A5每work定位读取请求长度。
有序路径的游标预读、选择后的重复搬运和输入窗口复用以具体实现为准，不承诺所有路径恰好读输入一次。
没有用户可配置L2驻留或cachehint策略，按正常GM访问由硬件缓存处理。

所有地址、长度差、容量和字节预算在host使用int64并先界定乘法范围；A2 GM偏移使用int64。
A5仅在H×T×K、H×G×U×Y、Lmax×Y均适合int32时使用int32偏移，否则实例化int64。
块号/membership使用int32/uint32位模式；因果差值使用有符号整数，不用无符号比较表达负V。
A2float只承载ID位编码，half只承载0～255 membership转换，没有浮点近似集合运算。

<a id="entry"></a>

## P. 公共入口、模型接入和独立标杆

公共Python入口检查CPU可见长度并推导G/Lmax/U，将长度转为同设备连续int32；
正式Torch/ACLNN入口消费设备长度和已有几何提示，不增加形状推导的设备回读。
Meta只做形状/属性推导，不调用JIT。首次NPU调用经CompositeExplicitAutograd懒加载，
模块注册原生PrivateUse1实现，后续torch.ops直接进入C++；没有运行时删除handler的切换窗口。
C++保留输入检查、分配和ACLNN调用，原生分发不省略契约校验。

Step保留调用方已有的当前区域追加，确认有效前缀有序后用sorted=true、mode0。
Qwen将完整块ID部分与准确count传入，Y4、sorted=false、mode1；compact缓冲中的尾部token ID
不能当块ID。两者都用原始请求边界，不能把每个query伪装成独立请求。

CPU标杆位于 `tests/golden.py`：标量参考使用独立集合定义，快速CPU参考用于大规格。
两者分别计算有效集合、尾块、membership与causal，不复制Table/Sort/Warp代码。
同集合不同输入顺序、重复条目和输入/虚拟尾块重合必须得到同一输出。
mode0迁移另与冻结c41标杆比较；冻结快照仅用于迁移审计，不形成产品旧算法分支。

<a id="evidence"></a>

## Q. 验收、已知限制和源码对应

实现基线已在A2/A5各通过486项CPU/Meta/NPU回归、各50个代表规格，三个完整输出及跨设备SHA一致。
A2定向mem/init/sync共54次调用；A5共66次，其中UB initcheck受SDK能力限制，不能标为UB检查通过。
A5固定GBSA版本的9个构造接入场景通过；大规模attention按固定边界采样，未加载模型权重。
测量协议、旧基线差异、单向计时波动及实际绝对耗时见 [validation.md](validation.md)。

确定的性能设计收益是减少外部前处理启动/GM中间结果、按域和资源选择累积算法、
隔离编译分发，以及移除正式入口的重复Python封送。它们不构成全shape最优证明。
当前仍有A5 W8相对整改前约+2.9%、W16相对最初有序基线约+2.5%的有限规格差异；
长KV低重叠的下游完整链路约+35%问题未由本轮解决。A3无实机结论，TorchAir未验收。

| 设计内容 | 实现文件/主要入口 |
|---|---|
| 长度、容量、溢出 | [contract](../op_host/union_sparse_gen_contract.h)、[Python](../torch_extension/union_sparse_gen.py)、[ACLNN](../op_api/aclnn_union_sparse_gen.cpp) |
| A2资源/key | [host tiling](../op_host/arch22/union_sparse_gen_tiling.cpp)、[共享排序预算](../op_kernel/arch22/union_sparse_gen_membership_plan.h) |
| A2归并/表/writer | [SIMD](../op_kernel/arch22/union_sparse_gen_simd.h)：Merge、MergeMembership、Flush |
| A2向量/排序 | [vector](../op_kernel/arch22/union_sparse_gen_vector.h)、[unsorted](../op_kernel/arch22/union_sparse_gen_unsorted.h) |
| A5资源/key | [host tiling](../op_host/arch35/union_sparse_gen_tiling.cpp)、[key](../op_kernel/arch35/union_sparse_gen_tiling_key.h) |
| A5Warp/分发 | [SIMT](../op_kernel/arch35/union_sparse_gen_simt.h)：WarpMergeCore、Init、Process |
| A5packed/Radix | [extended](../op_kernel/arch35/union_sparse_gen_extended.h) |
| A5共享状态 | [tiling data](../op_kernel/arch35/union_sparse_gen_tiling_data.h) |
| 统一kernel入口 | [union_sparse_gen.cpp](../op_kernel/union_sparse_gen.cpp) |
| Torch原生后端 | [C++ bridge](../torch_extension/csrc/union_sparse_gen.cpp) |
| 独立标杆与用例 | [golden](../tests/golden.py)、[NPU tests](../tests/test_union_sparse_gen_npu.py) |

参考设计材料固定于 PR833 所引用的历史设计文件版本
`aa9289eb6e0e72ab9bd0ec2cc98e8f4e86a4c2db` 的
[完整设计示例](https://github.com/flashserve/flash-linear-attention-npu/blob/aa9289eb6e0e72ab9bd0ec2cc98e8f4e86a4c2db/docs/agents/reference/03-solution-design/complete-design-example.md)。
本文公式、资源和同步均依据UnionSparseGen实现独立展开，不借用其GDN计算或资源数值。
