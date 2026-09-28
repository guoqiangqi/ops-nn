# MX A8W4 SWAT tiling

本方案以 v34 kernel 为历史基线，当前说明对应 `swat_windows_v11` 求解器，
主要优化 NZ、转置 weight、无 bias 的 MX A8W4 数据流。
求解顺序是：读取目标平台参数 → 判断主要流水约束并生成基本块 → SWAT 划窗 → 有限的几何与资源搜索。
所有合法候选使用同一个评分；评分用于排序，不是设备耗时预测。外部只构造一次 solver、调用一次 `Solve`，
2/4-buffer 资源选择和失败兜底在内部完成。

## 1. 目标平台和单位

`QuantBatchMatmulV4CompileInfo` 的 `coreFreqGHz`、`vectorFreqGHz` 来自平台 `cube_freq`、`vec_freq`
的 MHz 值除以1000。`hbmBytesPerCycle`、`l2BytesPerCycle` 为整芯片每个 Cube 时钟周期的字节数，
分别由 `SoCInfo.ai_core_cnt × AICoreMemoryRates.ddr_rate/l2_rate` 得到。
不要再把 AIV 的 rate 与整芯片带宽相加，也不要将实际使用核数与芯片总核数混为一谈。

TilingParse 和无 compile info 时的 `InitCompileInfo` 调用同一个读取函数。缺失、非正或非法值显式回退：
核数优先使用已取得的 AIC 数，Cube 频率1.65 GHz，Vector 频率沿用Cube，HBM/L2 rate分别31/100。
`platformModelFallbackMask` 的 bits0..4分别记录核数、Cube频率、Vector频率、HBM rate、L2 rate回退，
初始化日志同时记录实际数值。回退值是通用估计，不能当成目标SKU实测。
L2容量仍在基类 `GetPlatformInfo` 读取并保存，容量未知时不假定输入驻留或启用缓存前缀。

例如 SDK9.2 的 PR_9589 为32核、1.65 GHz、HBM/L2=992/3200 B/Cube-cycle；
DT_9591 为36核、1.8 GHz、2880/3600；DT_9583 为32核、1.65 GHz、2240/3200。
不同DT型号不能统一硬编码为4.0 TB/s。若转换为严格十进制TB/s，使用 `B/cycle × GHz / 1000`；
matmul_v3 helper 使用 `/1024` 的历史返回值不直接作为这里的单位。

## 2. W4 约束与基本块

GM中的B为packed W4，每元素0.5字节；解包后UB/L1/L0中的B为FP8，每元素1字节。
A为FP8；MX scale每K32组一字节。因此忽略padding和重复读取时，每K的A/SA与B/SB工作量分别为
`M × 33/32` 和 `N × 17/32` 字节。两个AIV分担每个AIC对应的B，Vector速率按 `VectorGHz/CubeGHz`
换算到相同周期口径。

`InitDataflowModel` 比较Cube、共享内存与转换工作的估计，得到基本块的主要约束。
`CalcBasicBlock` 在L0A/L0B双缓冲和L0C容量内生成初始块：计算主导时偏向面积均衡，
内存/转换主导时优先容纳更多M以复用B，并利用可行N容量。M/N保持16对齐，baseK按物理K64对齐。
短K问题仍保留原始K值，但L0容量按kernel实际载入的K64块计算，不能用K8/K24等逻辑长度缩小预留。
标准950资源与长K下，这几种约束可能收敛到相同的初始块；并不保证每种bound都生成不同tile。
任务不足一轮时，`AdjustBasicBlock` 按长边分核并增大可行baseK，降低小任务指令开销。

W4的带宽平衡关系为 `(33/32)/baseN + (17/32)/baseM`，与普通对称输入的 `1/M + 1/N` 不同。
这个关系解释复用方向；最终选择仍使用实际SWAT工作量及完整资源评分，不能仅看GM压缩率，
忽略每个M tile重新转换B、N tile重读A/SA以及尾块的计算占用。

## 3. SWAT 调度与有限几何候选

`OptimizeEdgeBasicBlock` 合并并均分边缘块，`CalcTailBasicBlock` 将最后一轮分配给可用核。
`GetGeometryWork` 按实际SWAT次序统计每核最大MAC面积、weight转换量、A搬运量及tile数，
不用 `ceil(tile数/核数) × baseM × baseN` 代替尾块工作量。

当前kernel和host使用4行M tile窗口。32核的完整窗口形成4×8的tile排布；相邻窗口反向遍历N。
最后一个M窗口合入余行后可能有4–7行，不足4行时使用实际行数。窗口宽度属于调度契约，
不能只在host改成8而保持kernel的坐标和尾块解释不变。

`CollectBasicBlocks` 考虑初始baseM、其±16邻居及L0可容纳的最大M。每个M的N候选来自：

1. 初始N与资源允许的最大N。
2. 资源允许的最少完整轮数、初始完整轮数、初始轮数加一，对目标tile数取 `轮数 × 核数`。
3. 由 `baseN = Align16(ceil(N / max(1,floor(目标tile数/M方向块数))))` 反推N，并检查±16邻居。
4. 在 `初始完整轮数 × 核数` 的±4、±8任务边界反推四个N中心，每个中心仅加入一个16对齐值。
5. 按N降序去重，过滤L0不可行和超过轮数预算的候选；初始一轮小任务仍保持一轮预算。

两处容量锚点加三处完整轮数边界各取±16，共至多15个N；再加四个SWAT占用边界中心，
每个M的N去重前至多19个。这四个中心不再展开±16邻居，SWAT自身负责剩余窗口和尾块分配。
M至多4个，几何上界76。列表先保存逻辑网格，重复M搬运和轮数检查通过后，
`CompleteGeometry` 才计算实际SWAT统计，每个需要的候选只完成一次。没有另外的reference扫描或map缓存。
SWAT统计仍与窗口数和核数相关，整个Solve并非常数时间。

更宽N可能要求减小baseK。对此先检查逻辑流水命令数，只有不增加控制工作量的容量邻居才可继续比较score。
对于小于128且低于初始baseK的候选，`GetMinimumPipelineCommandCount` 在完整资源评分前计算偏乐观的命令下界：
使用两buffer的最大可行KL上界，暂不计scale占用，并假定只有一个scale窗口；若这一下界仍大于初始块，
就跳过该几何的所有KL/UB组合。这是有界搜索剪枝，不是另一个平台评分，也不是实际ISA耗时。

## 4. L1 与 UB 独立资源

NZ无bias路径尝试 `(qL1,qUB) = (2,2),(2,4),(4,2),(4,4)` 四种组合，每个L1深度最多8个baseK步长。
qUB控制packed输入和converted输出的UB环；qL1控制A/converted-B的L1阶段环。
scale自身保持双缓冲。ND/bias的自动路径仍使用匹配的L1/UB计数，不直接套用NZ的K分工。

两个AIV的NZ分片为 `kUb=Align64(ceil(min(K,KL1)/2))`，实际尾片仍只转换有效K32块。
资源容量必须分别计算：

- L0：`2*Align16(baseM)*Align64(baseK) <= L0A`，
  `2*Align16(baseN)*Align64(baseK) <= L0B`，`4*Align16(baseM)*Align16(baseN) <= L0C`。
  前向块、搜索候选和兜底都遵守同一物理K64约束。
- 每个固定L1半区：`qL1/2*(baseM+baseN)*Align64(KL1) + (baseM+baseN)*Align64(scaleKL1)/32`，
  bias路径另计bias；不能超过 `min(256KiB,L1-256KiB)`。
- 每个AIV的NZ UB：`qUB*Align16(nUb)*(Align32(kUb)/2 + Align64(kUb)) <= UB`。

`CalcMaxScaleFactor` 从数据buffer占用后的剩余L1空间直接算scaleKL1的最大KL1整数倍，
再受完整K窗口数量限制。较小KL1可能换来全载scale，也可能增加stage和descriptor；同一评分决定取舍。
搜索顺序为L1深度→KL→UB深度。同一个L1/KL的scale窗口、AIV分片和流水主体只计算一次；
UB2/UB4共用这些工作量，只分别检查容量并重算credit除数与最终最大值。
这里依赖NZ的K分片不随UB环深度变化；不能把不同nUb/kUb的两种布局直接视为同一工作量。

历史主例 `M64/K7168/N36864` 的 `64×256×128, KL256, scaleKL7168, qL1=4,qUB=4` 是一个资源示例：
每L1半区160KiB数据加70KiB scale，总230KiB；每AIV UB为192KiB。
这说明该组合可行，不表示本轮单模型必须选择它。

## 5. 统一数据流评分

评分先由实际KL1/kUb恢复两个AIV的K32工作量，包括空尾片，再分别估计：

- Cube计算与逻辑MMAD提交。
- AIC操作数提交和L1→L0供给。
- AIV packed MTE2、VF解包、expanded MTE3及提交开销。
- 整芯片HBM/L2读流量、重复A/B请求，以及一次完整C写回。
- UB输入/输出和L1各自的credit深度。

稳态部分取这些并行约束的最大值，再加tile的首尾、Fixpipe和阶段转场估计。
packed B只按0.5字节计入GM读，expanded B按1字节计入MTE3；不能将两者相加成HBM读。
第一scale窗口只计 `min(K,scaleKL1)`，其余窗口由稳态流量和提交计数覆盖。
评分与输出tiling使用同一个 `GetWeightCachePolicy`。对实际启用的KL对齐缓存前缀，
将 `Align16(N)*cacheK/2` 的packed B读量从HBM转入L2估计；这描述重复调用的热缓存情景，
不表示首次冷读或轮换多份weight时也能命中。不能连同scaleB或输出一起按前缀比例扣除。

UB输入credit跨MTE2→VF，输出credit跨VF→MTE3；L1权重credit跨AIV MTE3→AIC MTE1。
L1在MTE1读完后释放，不直接等待最后一个MMAD完成；L0/Cube反压由操作数供给和Cube约束体现。
缓存驻留、completion latency、每条Scalar及提交周期都是模型估计，平台带宽来自SDK并不使它们变成实测。
C的共享写带宽约束与每核Fixpipe服务约束同时存在，二者取约束的意义不同。
当前L1深度项为 `(MTE3服务量+AIC供给量)/qL1`；qL1≥2时它不会超过已有两项的最大值，
因此不能单靠这个项证明两buffer足够。最后的等分规则可保留更多L1 handoff余量，但仍需设备验证。

候选仅比较一个目标平台score。M/N/K几何变化必须比当前候选的估计score改善超过1%，
以免模型中不足1%的差异推翻已有几何；相同几何内的KL/scale/buffer选择不使用这个margin。
这1%是模型选参保护，不是实测性能保证。内部用float；近似一个ULP量级的相对容差内，
再按逻辑提交数、最大tile数及搬运量确定顺序；这些均相同且两者UB都为4时，优先较深的L1环。
使用float本身不证明host或kernel更快，首求解成本和设备Task分别验收。
几何与字节容量仍使用整数。已移除PR/DT双情景同时不退条件、
9情景矩阵和独立保守reference覆盖，不能再把它们写为当前选择规则。
非驻留B仍不增加M分块/实际重复weight量，也保留已有完整bypass条件。

逻辑指令计数不等于v34实际ISA计数：K256 merge减少MMAD数，Nsplit复用A/SA并合并source锁，
两次MMAD只需六个L0 descriptor。命令保护对满足单M、整除K256/N128及KL256条件的既有路径，
按每tile两条A/SA load、每N128片两条B/SB load加一条MMAD计算；其余情形使用逻辑L0步数。
主score仍含近似供给/启动常量，未引入完整CFG或每stage解释器，不能按descriptor比例推算设备收益。

## 6. ABI 与验证边界

本轮tiling ABI为120字节：原 `weightCachePolicy` 保持offset108，新增 `ubBufferNum` 位于offset112，
0表示沿用L1计数，显式值为2或4；offset116为显式零初始化的 `reserved`，保证整个wire确定。
host、kernel、离线blob工具必须一起更新，不能把历史112B文件
直接传给新入口，或把新host与旧kernel混装。ND/bias、大网格和资源失败仍有合法兜底路径。

host成本测量每次新建solver并执行真实Solve，不能以tiling cache命中或device Task代替。
设备性能用同一输入、已审计包/ELF和正确ABI的真实AUTO输出做交替A/B/A，关闭性能计数器，
同时检查CPU精度和完整输出。资源/调度CPU测试不能代替DT带宽下的性能验收。

## v34 历史基线

上一轮规则简化版在950PR的38例中有36例完整112B与v34一致，包括主三例；D542和G13改为KL256
并全载scale，同输入保守Task降幅分别约2.0%和2.8%。三种平台资源配置的1638项调度/容量校验通过。
这些是历史版本的验证范围，不属于本轮120B、独立UB/L1、单平台模型的性能结论。
本轮结果应独立记录，不能继承历史百分比或据PR外推DT，也不保证所有泛化shape性能不回退。
