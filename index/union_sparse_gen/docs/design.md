# UnionSparseGen A2/A5设计

UnionSparseGen把8行query的块列表合成一个有序并集，同时保存每个KV token究竟属于哪些query。
实现先得到紧凑的`(blockId, membership)`，最后才展开128列token mask。
合并过程处理的是块，writer处理的是token可见性，两部分共用同一套整数语义。

当前正式接口固定block_shape=[1,128]/W8/mask0/1/layout4、输入有序、显式列表mode0，默认block_shape=[1,128]。
本文描述当前可达路径；代码中保留的其他宽度、无序和排序后端不代表接口已开放。
完整参数与长度校验见[ACLNN](aclnnUnionSparseGen.md)，调用见[Torch](torchapi_union_sparse_gen.md)。

## 两种mask与接口迁移

输入名统一为sparse_block_idx和sparse_block_count；block_shape为ListInt，默认且仅支持[1,128]。
mask_type默认0=非因果，旧causal调用必须显式传1。两种mask不改变所选块并集与count。
非因果按每块membership展开，再清零有效KV之外的token，不是把所有mask置1。
下例块2在非因果时前三列为[5,5,5]，causal时为[5,4,4]；两者其余125列均为0。
residual_block_mode=0另指显式列表、不补块，与mask_type=0含义不同。

A2只在每组定位后归一化writer的可见边界，复用原有前缀/过渡/零后缀写回：

```text
mask_type=0: visibilityBase = effectiveKV - 1
mask_type=1: visibilityBase = effectiveKV - effectiveQ + qLocalStart
```

writer对token p用`shift=p-visibilityBase`确定可见query位，并始终裁剪`p>=effectiveKV`。
非因果时，所有有效p都满足shift≤0，所以保留完整membership；KV之外仍为0。
这没有改写effectiveQ或请求分组，也没有在逐元素循环判断mask_type，不生成两套完整归并kernel。
隐式尾部的内部代码仍用真实causal位置计算选择规则；本期residual=1仍拒绝。
A5在WarpMerge和Packed启动时选择编译期writer模式，保留causal归并热循环。
本次不增加tilingkey，不修改算法门槛、UB配额或同步策略。

这是一次ABI升级：ACLNN/Torch调用方须改参并重编译，与OPP安装包配套。
不保留block_x/block_y或旧输入名别名。G/Lmax提示的契约不变；GE可选属性不表示C实参可省略。

## 输入如何定位，输出如何分组

输入为INT32 `sparseBlockIdx[H,T,K]`和`sparseBlockCount[H,T]`。count指定每行有效前缀，
前缀非降序、允许重复；其余位置不参与计算。组不跨请求，不把8行当作8个独立请求。

|存储模式|请求起点|有效长度|
|---|---|---|
|有cuQ前缀|B=cuQ.shape[0]-1，qBase[b]=cuQ[b]|优先seqUsedQ，否则cuQ差分；KV优先seqUsedKV，否则cuKV差分|
|无cuQ固定槽位|B=seqUsedQ.shape[0]，Sq=T/B，qBase[b]=b×Sq|两侧seqUsed必传，Q在[0,Sq]，KV不受Q槽位限制|

固定模式兼容cuKV时只检查描述符，忽略内容。不用cumsum(seqUsedQ)代替存储起点。
公共Python根据CPU可见元数据推导几何；低层由调用方提供真实G/Lmax，不新增NPU→CPU回读。
max属性不参与长度、地址、容量、causal或算法选择。固定B0要求T=G=0。

```text
G = Σb ceil(effectiveQ[b]/8)
Lmax = max(1, max_b ceil(effectiveKV[b]/128))
U = min(8K, Lmax)
输出：idx[H,G,U]，count[H,G]，mask[H,G,U×128]
```

G是有效query分组数，不是T/8。U是容量，不是实际并集长度；不读取ID或重叠率推导容量。
实际长度由输出count给出，未使用idx填-1，完整对应mask填0。G0校验后返回空执行计划，不启动kernel。

## 一个完整例子

H1、Q3、KV259、K2，输入有效列表为`[0,2]、[0]、[1,2]`，count为`2、1、2`。
三行同属一个组，G1/Lmax3/U3。先合并块并记录选择关系：

|块ID|选择它的query|membership|
|---|---|---:|
|0|0、1|0b011=3|
|1|2|0b100=4|
|2|0、2|0b101=5|

显式mask_type=1时causal右下对齐：`V(q)=effectiveKV-effectiveQ+qLocal+1`，三个query可见长度为257/258/259。
writer对每个块展开128列，同时应用membership、KV尾端和causal：

- 块0：token0～127的mask全为3。
- 块1：token128～255的mask全为4。
- 块2：token256为5，token257/258为4，其余列为0。

输出idx=`[0,1,2]`，count=3，mask按这三块顺序拼接。块2是不完整KV末块，但由显式列表选中，
mode0仍会保留并裁剪；算子不会自行加入未选块。合法选中块即使causal后全零，也保留在并集中。

## 共用中间表示与任务所有权

membership的第i位对应组内query i，不是head、请求或全局query号。重复ID通过OR合并归属，
因此不同算法都向writer提供升序`(blockId,membership)`，不需在归并过程中反复展开128个token。

任务逻辑域为H×G。每个任务拥有一整行idx/count/mask输出，不同任务的地址互不重叠。
A2按host分配的任务区间顺序推进；A5 Warp子组独立处理并集组，Packed由CTA协作处理当前组。
请求定位和组内有效行数来自实际长度；partial group的无效行不读输入，也不能贡献membership位。

## Host如何选择可达tilingkey

key表示主要执行族或必要的编译资源布局；实际count、活跃行数仍由kernel判断。
正式入口先检查完整支持集合，不按模型或200个测试shape选择key。

|平台|命名key|数值|当前选择条件|
|---|---|---:|---|
|A2|ORDERED_MERGE|0|不满足批量向量资源布局条件|
|A2|ORDERED_VECTOR256|8|inputBound≥512且非boundedWork；保持原资源规则|
|A5|ORDERED_WARP_MERGE_W8|0|不满足下述有序cooperative条件|
|A5|PACKED_MEMBERSHIP|1|少工作组、大输出且完整表/compact预算可驻留|

其中A2 `inputBound=8×min(K,512)`，`boundedWork=(Lmax≤128且inputBound≤512)`。
key8允许核内根据实际工作量回到合适的有序处理方式；资源布局的选择不保证实际count满额。
Y8资源key108及无序membership key不属于当前入口可达集合。

A5令P为平台核心数、Threads=512：

```text
0 < H×G < P
U×128 ≥ 512×512
cooperativeBytes ≤ 查询到的UB容量
```

三项成立时使用既有Packed方案，否则WarpMerge。cooperativeBytes包含按256块圆整的完整域表、
按8条圆整的compact区、共享state及64KiB预留。既然完整域可驻留，就不会由该有序分支转入Radix。
例如U1024的mask行虽已较大，仍低于保留的U2048门槛；本设计不因单个测试例重新调门槛。

## A2：有序归并与资源

每行游标只前进，候选是该行剩余有效ID的最小值。根据实际count和活跃行数，内部选择：

1. 空输入只写padding与count0；单行活跃时顺序去相邻重复。
2. 表的工作估计合适时累积membership，再按块ID升序压紧。
3. 向量预算及工作量满足时采用驻留或流式向量归并。
4. 其余由Tree维护各行当前最小ID；相同ID的所有行同时贡献membership并推进。

这些是有序算法族内的数据相关选择，不分别新增key。PreferTable/PreferVectorWork保留原成本模型与收益余量。
表不是按模型shape特化；guard、bitmap和所有可能读取区域须完整初始化。

设I为输入窗口元素数，inputRows为输入行数，O为单slot mask字节数，tile=O/(4×128)，A为算法区字节数。
当前初始布局：key0为I128/inputRows32/O32KiB，key8为I256/inputRows8/O32KiB；预算不足沿用缩小规则。

```text
固定预算 = 16384 + 2176 + 128 + inputRows×I×4 + 2O + 2×tile×8
A = floor((UB容量-固定预算)/32)×32
```

16KiB为编译器/私有状态预留，meta为四个136×INT32窗口，count为32×INT32；pair和mask各双slot。
TPipe决定实际TBuf基址，不假定UB物理地址从0开始。各区的生命周期如下：

|缓冲|用途与复用条件|
|---|---|
|meta/count|MTE2产生、S定位及归并消费；count写出完成后才能供下一组DMA覆盖|
|input|读有效前缀；消费者结束后才可复用为下一窗口或压紧scratch|
|pair slot0/1|存ID与membership；writer和MTE3消费完才覆盖|
|mask slot0/1|V/S生成，MTE3读完才覆盖|
|algorithm|当前表/向量算法独占，复用前保护所有旧读者|

writer利用升序ID划分完全可见前缀、causal过渡区和全零后缀，仅过渡区按token修正。
Y128用Brcb广播，所有越过有效KV的token及padding必须写0。完整padding可在安全复用后保留值，
不能因此跳过首次初始化。

## A5：WarpMerge与Packed

WarpMerge中一个W8 lane子组对应8行query。shuffle-min产生最小块ID，ballot提取命中行，
命中行推进并跳过重复/非法ID。子组独立写count和padding；此路径不依赖CTA共享表。
Y128完全可见或全零区域使用uint4，只有causal边界块逐token修正。

Packed将8位membership与presence保存在有界共享区，线程通过原子OR累积选择关系。
presence被并行压紧，以ballot/prefix得到每个块的升序排名，不由单线程扫描整个域。
当前有序cooperative选择只在完整域及compact可驻留时启用。

令L256=align256(Lmax)，C=align8(min(U,512×32))，共享预算包含：

```text
table = L256×(8+1)/8 字节
compact = C×8 字节
state = 608字节
预留 = 64KiB
```

输入key/member、共享prefix、compact结果及writer的生产/消费交接均明确同步。
Packed先清满idx/mask再覆盖有效输出，因此GM写流量可能多于最终输出大小；Warp则写有效区后补padding。
不能只用H×G×U×128×4估算所有内部写流量。

## 同步和输出生命周期

A2直接在调用点设置和等待事件，CopyInput只发起DMA，不用通用Fence封装绑定Set/Wait。
同一HardEvent方向和编号在Wait消费前不得再次Set；没有跨核事件。

|事件|生产者/消费者与保护内容|
|---|---|
|EVENT_ID0|短生命周期S/MTE2/V/MTE3依赖；metadata批量提交非重叠DMA后统一等待MTE2→S|
|EVENT_ID1/2|输出slot0/1的MTE3→S/V完成；覆盖slot前等待，首次无pending不等待|
|EVENT_ID3/4|向量输入slot0/1的MTE2→V到达，实际Pack消费前等待|
|PIPE_V|同核向量生产/消费；不能代替MTE2数据到达事件|

Flush生成mask后，保证S/V结果可被MTE3读取，再提交idx/mask DMA并设置该slot完成通知。
下一次复用对应slot才等待；组末仍排空两个slot，并等count写出完成，避免下一组覆盖countBuf。
ReduceVectorPart在Append前保证标量可读，不叠加已证明重复的V→S等待；Flush引入的新依赖仍受slot保护。

A5 Packed在state填写、表清零/OR、prefix、compact写入及writer复用处使用CTA barrier。
流式writer结束后仅更新线程私有rankBase时，不额外叠加重复barrier；保留compact被读取完的保护。
空行、count0及partial group不能让部分线程单独跳过CTA barrier。Warp子组内按统一轮次执行shuffle/ballot。
当前路径没有跨核flag、软件全局barrier或workspace计数器。

A5 uint4 writer将相邻线程映射到相邻四token列，同时检查membership、KV长度及causal边界。
Y128块起点天然16字节对齐；32/64位地址类型沿用既有范围选择，不把token坐标和GM字节偏移混用。

## 正确性和验证边界

- 有效行只读取count指定前缀；排序承诺由调用方保证。Device长度内容及显式G/Lmax不在Host同步回读。
- 同一ID的membership采用OR，最终ID严格升序；并集容量不足不得静默截断。
- 所有shape乘积、字节数及地址范围先检查溢出；count和ID保持INT32，不用浮点近似kernel语义。
- 负causal边界不额外收紧旧合法输入，mask可以全零，mode0并集不因此删除块。
- 三个输出及padding逐位比对。CPU集合标杆不复制设备算法，手工边界用例独立断言输出。

当前测试、每可达key的确定性/内存结果及全NPU拼接性能例外见
[ST验证摘要](../tests/st/aclnnUnionSparseGen/validation_report.md)。合成输入不等于模型dump，
前处理验证不等于attention端到端验收；本设计不宣称所有规格都比小算子更快。
