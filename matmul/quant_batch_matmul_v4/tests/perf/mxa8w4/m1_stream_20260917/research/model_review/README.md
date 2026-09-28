# MAIN01 跨 N 流水与有界 tiling 搜索审查

只读审查当前 v4 solver/kernel 和 `tests/perf/mxa8w4/m1_study_20260917/REPORT.md`；不修改生产，不运行 NPU。本报告的 cycles 是已有模型的估计，不是实测时间。建议尚未经过正常 API/DT 验证。

## 1. 已由源码确认：跨 N 保留环形流水

Tensor 文件根：`/home/s00940320/ops-tensor/include/blaze/gemm/`。

* `kernel/kernel_matmul_mix_weight_prologue.h:539–552` 对所有分配的 N tile 复用一个 prologue；73–91 的 `l1BufIdx_`、321–323 的 UB `idx_` 不随 N 重置。只有最终析构65–69消耗剩余FREE标记。
* 同文件243–251的FREE wait和READY set属于 **PIPE_MTE3**。后续GM→UB的MTE2和VF受各UB slot锁约束，不存在每N一条全流水barrier。数据写入L1仍必须等FREE。
* AIC在同文件579只构造一次BlockMmad，然后580–595处理所有N tile。
* `block/block_mmad_weight_prologue_mx.h:735–740` 每stage释放转换B、推进L1/scale环；L0 index也持续推进。每N开头仅重置局部scaleWindowIter并建立tensor视图，未重置环。
* 每N确实执行新的scale首载（300–304）、第一次MMAD清零（643–653）、最后一次MMAD更新unitFlag并执行Fixpipe（726–732）。L0C固定槽0（273），所以不能把这些AIC消费/输出依赖当作不存在。跨N异步预取不是无限的；受UB/L1 credit及L0C复用约束。

## 2. 旧/窄N候选的可比工作量

两者均是普通MX矩阵路径，非新增GEMV：

| 项 | N256/BK128/KL256/4-4 | N64/BK512/KL1024/4-4 |
|---|---:|---:|
| 最大核N任务数 | 5 | 18 |
| 最大核KL stage数 | 140 | 126 |
| 单AIV的完整stage slice | N256×K128 | N64×K512 |
| 单slice packed B读 | 16 KiB | 16 KiB |
| 单slice解包及MTE3 payload | 32 KiB | 32 KiB |
| 模型Cube | 24192 | 24192 |
| 模型AIV steady | 64512 | 64512 |
| 模型AIC feed | 59349.8 | 70488.0 |

因此“任务多了就必慢”并不成立：窄N候选每stage的生产payload没有变小、KL交接反而减少10%，尾波更整齐。但更多N scale/copyout、失去Nsplit descriptor共享、更高Scalar/Fixpipe成本是真实风险。已有Level1计数也显示AIC Scalar/Fixpipe变重，不应只依据AIV MTE2下降选择它。

## 3. fillDrain误排序的精确分解

NN文件：`/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35/quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.cpp`。

485–501用 `maxWeightN`（整核跨N累计宽度）乘首stage的kUB作为firstElements，再将所有首转换、首L0与每tile1536加到steady max之外。两候选maxWeightN均1152：

* 现解 firstVector=1152×128×(1/64+1/96+1/128)=4992 cycles。
* 窄N firstVector=1152×512×同系数=19968 cycles。
* 但实际每个候选的 **第一片** payload都32768元素；相同单次首片估计均1109.33cycles。两者+14976cycle差是把所有N启动都完整串行暴露造成，源码无每N完整drain支持此假设。
* N固定成本差 `(18−5)×(1536+2×32)=20800`。
* firstL0差 `2970−635.25=2334.75`。
* 三项相加38110.75，闭合现有fillDrain差 `52026−13915.25`。

这不是证明所有N边界都能完全隐藏，而是明确：当前估计把“总搬运量”和“唯一启动延迟”混为一项，且固定1536是经验常数，不是可验证串行依赖下界。

## 4. 建议模型结构：连续stage流与N边界分开

建议优先对 `M=1 && NZ && !bias` 这一实际独立数据流作专用模型，避免改变M>1。不是MAIN01形状白名单；EX01/02/03等M1也必须验收。

1. 生产者资源总量使用整个core的stage序列：packed MTE2、VF、MTE3、AIV scalar/descriptor；总payload不能扣减。
2. 唯一全局startup只用第一个实际tile的第一个非空AIV slice，不用整核maxWeightN。最后drain用最后stage/最后Fixpipe，不把每tile首B转换都完整外加。
3. N边界消费者工作独立累计：新的scale/A搬运、MMAD init/issue、Fixpipe输出及L0C重用依赖；这些成本进入AIC/输出resource或事件依赖，不自动与全局memory bottleneck串行相加。
4. 最可靠的轻量模型是仅为M1均匀stage建立max-plus流水递推：每stage的GM/VF/MTE3开始受其流水可用时刻和所对应UB/L1 slot release约束；AIC MTE1受B-ready及A/scale-ready约束；MMAD受L0-ready及此前MMAD约束；N末Fixpipe受末MMAD和unitFlag约束；下N第一次MMAD还受L0C reuse约束。这样跨N预取自然发生，不需要拟合“每N1536是否隐藏”的开关。
5. 若暂不引入事件递推，至少输出两个清楚的模型边界：当前按每N重启的悲观值、连续B流只首尾启动的乐观值。仅当新解在正常API关键路径验证中改善时采用，不把乐观边界直接当准确分数。

**不建议**只把N1536从1536调到某个MAIN01恰好选择N64的常数，或把全部N边界成本归零；两者都无法解释已测正常API回退。

## 5. buffer模型需要区分的事实

554–575的独立UB/L1深度方向合理；L1在MTE1读完释放，不应等待完整Cube运算，因此其credit时间不应再加整段Cube。

仍有两处估计局限：

* `stageCount*latency / ubBuffers`以累计平均近似环形credit，仅含理想吞吐+全stage完成延迟，未重建FREE->MTE3、UB input读完->slot复用的时序。跨N仍连续用credit，不能在fillDrain再次隐含清空UB/L1。
* `cached`只有全输入可缓存/不可缓存二选一；MAIN01使用部分K prefix缓存时，memory项已分别计冷热流量，depthBound却给所有stage统一HBM完成延迟/带宽。可按stage是否位于明确cache prefix分组建模；但prefix“必命中”本身尚未经普通API上下文证明，需保留命中率不确定性，不能把cache容量等同命中。

## 6. 搜索边界的最小可解释修法

当前GetBaseNCandidates的L0容量边界已可提出N64，但CollectBasicBlocks 897–898、918–920将它按wave数剔除：初解5wave允许至6，N64需要18wave。这里“wave”是顺序N任务数，不是生产者stage总量，无法对上述140→126stage做出正确判断。

可只对M1 NZ无bias连续流水放开这条wave硬阈值，保留现有有限N容量/整波候选集合、K seed/cap/cap−64和资源检查。N64/BK512来自L0B capacity，不需要任意加shape专用值。随后先用物理payload与乐观issue下界剔除，再用修正后的统一模型选择。勿增加无限N扫描，勿同时撤销已有K64保守guard。M>1仍走v4原路径，保证源码分支层面的范围隔离。

可将“可进入候选”的辅助约束从N任务数改成stage/issue工作，但不宜继续用经验命令阈值假装严格下界；实际要比较的是可隐藏的resource service与串行依赖，而不是指令总数。

## 7. 验证结论不得越界

已有窄N同地址bridge三轮快7.6–9.3%，但普通torch_npu API三轮相对CMCT慢5.167us。tiling及SWAT字段相等只排除选参差异，未解释缓存上下文差异。当前没有证据支持直接选N64作为生产修复，尤其DT带宽高后，AIC Scalar/MTE1/Fixpipe更可能成为新瓶颈。根节点的普通API/bridge同上下文归因是决定能否合入的必要证据。
