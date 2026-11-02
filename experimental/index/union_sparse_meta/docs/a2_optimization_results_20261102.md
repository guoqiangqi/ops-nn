# UnionSparseMeta A2 优化与验证记录（2026-11-02）

## 范围与实现

基线为 `6457722a1`，独立分支为 `perf/union-sparse-meta-a2-vector-20261102`。实现提交：`d963e0eac`（scalar 实验）、`0f46a2ade`（向量组合路径）、`68283569d`（安全修正与冻结回退）、`47fecd205`（启用已标定的 W8 分派）。最终实现为 `fb8223a5f`：撤回未通过性能检查的 `c3227d9ee` 预取分派，生产 kernel/tiling 源码恢复到候选47，同时保留新增的大输出回归。未推送，未修改 A5 PR。

公共接口和三个完整 int32 输出保持不变，包括 effective length、请求内分组、升序去重、causal、bit31 及完整 padding。支持 blockY=8/16/128、unionSize=8/16/32；B/H/K/seqlen 不新增白名单。性能分派的适用范围不等于公共支持范围。

生产路径：

| 条件 | 实现 |
| --- | --- |
| W16/32，或 K<64，或 Y128 且 K<256 | key0，冻结的原始 SIMD table/tree/stream 后端 |
| W8/Y8，其余 K | key108，最多 512 lanes 的精确向量归并；不满足预算/成本模型时保留 scalar 回退 |
| W8/Y16、Y128，其余 K | key8，最多 256 lanes，较小的 scratch 预算 |

key16/32 保留独立 forced-vector 验证能力，但本轮未把未经完整性能验收的宽 group 向量路径设为默认。

新路径包含批量过滤、相邻去重和 GatherMask 压紧、精确位编码键、固定 offset Gather proposal 打包、四路 MrgSort 驻留/暂停续流归并、uint16 半字分段 OR、跨 tile pending 状态及分块 writer。普通 int32→float 数值转换未用于排序键。输入预取交替使用两个独立 slot；完整 UB 预算计入 metadata、输入、proposal、scratch、pair、双输出和 16KiB 私有状态预留。Brcb、causal 分区和完整 padding 写回保留。

冻结回退不仅保留源码逻辑，也恢复原始 32-row/128-ID 输入预留和 32KiB 输出 tile。key0 的 5,158 条机器指令与基线逐条一致，规范化 opcode SHA256 为 `17b38f0aacbdc26f545bc1895c6bcbf9aee74106fee129c8f50d47be853ecef3`。候选47完整检查未见稳定退化；后续实验说明，ISA相同本身不能证明完整调用时延相同，仍须实测。

## 实测：首轮完整 A/B

A2 为 chenlinxin@179.166.1.3 / Ascend910B3，CANN9.2.0，PyTorch2.7.1+cpu / torch_npu2.7.1.post8。性能使用物理卡4，profile 使用3，完整/大输出校验使用5，边界与工具检查使用7。每张卡均映射到逻辑0；保存采样前后占用。未使用0/2上的服务卡。

所有性能规格先逐位比较三个完整输出，再 warmup5、repeat50、3组，执行正反序两个独立窗口。稳定改善要求两个窗口的三组区间均超过5%；稳定退化同理。正式 launcher 使用已在设备的 metadata，计时包含输出分配；Python wrapper wall 单独记录，不能称为纯 kernel 时延。

真实 dump 仅验证 Y8。K513 在同一真实输入上合法追加 current-region ID，未把 dump 转换为 Y16/128 输入。dump SHA256：`c45b24bc2c8ab3d868b63f849c902dbbffd0b326f29f2936c34895df9f3fa7ef`。

| 真实 dump / W8 | 原 A2 正反序 formal event | 候选47 正反序 formal event | 加速 |
| --- | --- | --- | --- |
| K512 | 7.552 / 7.604 ms | 1.101 / 1.098 ms | 6.86 / 6.93 倍 |
| K513 | 7.716 / 7.695 ms | 1.248 / 1.247 ms | 6.18 / 6.17 倍 |

真实6规格：2项稳定改善、0项稳定退化，W16/32回退保持基线水平。309个性能规格：77项稳定改善、0项稳定退化。候选47正序 Python wrapper wall：K512约1.363ms、K513约1.513ms；formal wall约1.106/1.252ms。这些不是 GBSA 端到端 TPS。

每个 W8 真实用例仍写出151,003,136字节；U=2048、G=2048。K512实际 union 数1,555,539、padding62.913%；K513为1,557,587、padding62.864%。没有少写 padding 来获得收益。

最终干净源码 `fb8223a5f` 重新构建安装包和新 wheel，真实6规格再次得到2项稳定改善、0项稳定退化：

| W8 | 原 A2 正反序 formal event | 最终包正反序 formal event | 加速 |
| --- | --- | --- | --- |
| K512 | 7.532 / 7.578 ms | 1.097 / 1.093 ms | 6.87 / 6.93 倍 |
| K513 | 7.711 / 7.722 ms | 1.250 / 1.247 ms | 6.17 / 6.19 倍 |

最终包首次309规格检查为76项稳定改善、2项稳定退化，均为Y8/K513空输入（W8和W32），分别约8%和6–11%。独立空输入正反序专项（W8/16/32、相同shape、完整输出及相同计时参数）未复现稳定退化。随后在物理卡1重新执行完整309规格正反序窗口，得到79项稳定改善、0项稳定退化。

进一步用msprof BasicInfo按正反序各采集50次kernel：空W8基线中位数13.22/13.16us，最终13.80/13.69us，差异+4.39/+4.03%；空W32基线17.920/17.880us，最终17.910/17.970us，差异-0.056/+0.503%。均未达到5%稳定退化阈值。单launch曾测到更大差异，不能据此确定原因；也没有证据把最初完整调用异常精确归因于allocator或host。原始首次失败记录保留，不能改写成所有窗口都零退化；最终可复现主场景收益和最近完整guard通过，小规格时延波动仍应持续观察。

最近完整矩阵按Y/W统计如下。W16/32本轮保留冻结回退，未宣称获得向量路径收益。

| blockY | unionSize | 测量规格数 | 稳定改善 | 稳定退化 |
| --- | --- | --- | --- | --- |
| 8 | 8 | 49 | 45 | 0 |
| 8 | 16 | 40 | 0 | 0 |
| 8 | 32 | 40 | 0 | 0 |
| 16 | 8 | 34 | 25 | 0 |
| 16 | 16 | 28 | 0 | 0 |
| 16 | 32 | 28 | 0 | 0 |
| 128 | 8 | 34 | 9 | 0 |
| 128 | 16 | 28 | 0 | 0 |
| 128 | 32 | 28 | 0 | 0 |

## 实测：profiling 与 simulator

同一物理卡3、1800MHz 的真实 K513 profile：

| 指标 | 原 A2 | 候选47 |
| --- | --- | --- |
| kernel duration | 7.81054ms | 1.25280ms |
| block dim / AIV | 40 | 40 |
| mean scalar ratio | 94.00% | 38.47% |
| mean vector ratio | 见原始 CSV | 58.91% |
| mean MTE2 / MTE3 ratio | 见原始 CSV | 12.44% / 5.51% |
| per-core min/max | 见原始 CSV | 1209.61 / 1251.45us |
| max/min skew | 见原始 CSV | 1.0346 |

各 pipe 指标可能重叠，来自独立 metric launch，不能相加作总耗时。当前证据不支持新增分核算法；重点已从逐 ID table scalar 访问转到向量组合路径及其控制/初始化成本。

release kernel、simulator dump binary 的 SHA256 相同：`01bf6241ce9a5266c2342ad1d3a8755571beeddffb9a67afa2581df7166f37d9`。干净源码重新打包后的 kernel 亦相同；tiling 动态库 SHA 单独记录，不能用重编 launcher 冒充重编 kernel。

最终包再次 profiling：物理4、1800MHz、40AIV，kernel 1.25154ms；scalar38.476%、vector58.876%、MTE2 12.458%、MTE3 5.466%，per-core1208.83–1253.71us、skew1.0371。其msprof导出的实际运行 `.o` 与安装 `.o` 的SHA完全一致。Memory独立采样报告GM读49,053KB、写149,530KB、GM→UB30,900KB、UB→GM153,207.5KB；这些是工具流量指标，不等于公共输出逻辑字节数。现有证据表明逐ID scalar table瓶颈已大幅减轻，向量处理和控制仍有成本；没有证据支持先重做分核或宣称达到HBM带宽上限。

simulator 使用独立 ACLNN native 程序，完整比较输出。Q8单group、Q512多group均有成功结果；Q4096的300秒有界尝试未完成，原始日志及部分 trace 保留。trace 统计为指令事件时长之和，包含重叠及不同core；不是硬件 pipe ratio，更不是 CPU 模拟墙钟对应的 NPU latency。小group的初始化和真实多group稳态不应混为一谈。无源码行映射的 release trace 不用于断言源码级热点；进一步源码定位需要单独的带调试信息构建。

## 实测：正确性、工具与回归

最终干净源码安装包和新 wheel 已通过：

- 原有 pytest：287 passed。
- 泛化精度：384项，全部 Y/W、K16/17/128/129/512/513/1025，完整三输出。
- 独立边界：51项，大 ID、bit31、重复/过滤及窗口/tile尾部。
- 实际大输出：10,821,348,200字节，全量比较2,705,337,050个int32；最高非零 mask 字节偏移8,589,969,916，覆盖超过2^31元素的地址计算。
- 新增向量路径大输出：2,420,703,232字节，全量比较605,175,808个int32，W8/H128/Q1024/K513，覆盖向量分派及head/group跨越的64位输出偏移。
- 正式 ACLNN 示例：`Run test_aclnn_union_sparse_meta success`。
- 冻结生产分派工具检查：76/76严格审计通过，包含 memcheck/synccheck/racecheck/initcheck，每项至少3次实际受检且干净的 launch，并核对完整输出与 vendor/binary 来源。
- forced-vector/stream 的全 Y/W 工具矩阵：候选35的68/68严格审计通过；较早候选28为60/60。
- A5 最终源码独立构建，287 pytest及384完整输出用例通过。A5 wheel桥接复用原接口包，实际kernel来自本轮唯一安装目录；未采集A5性能。
- A3 `ascend910_93` 最终源码目标编译通过；无A3实机结果。

旧候选曾出现错误且均被淘汰：K129比较长度、512-lane bitmap别名、Y128 pair消费越界、未初始化scratch offset、LocalTensor metadata复制及 masked Gather尾部未初始化。mssanitizer曾在报告错误时返回exit0，因此本轮采用原始日志严格审计，未把exit0等同于通过。所有失败日志保留。

生产工具矩阵来自对应最终生产源码的instrumented候选48；候选56的76项和候选62的8项属于已淘汰预取方案，不冒充最终生产分派的检查。A5设备快照的部分`npu-smi`查询超时，已保留日志；这不改变已完成的计算精度结果，也不证明A5占用/性能通过。

## 收敛记录与未验证范围

所有下列“完整”窗口均采用warmup5/repeat50/3组及正反序；精度均384项通过。相对原始基线的收益与相对上一接受版本的新增收益分别记录。

| 候选，相对版本 | 309规格改善/退化 | 真实6改善/退化 | 决定 |
| --- | --- | --- | --- |
| 49 input256，相对47 | 0/0 | 0/0 | 无明确收益，淘汰 |
| 50 input128，相对47 | 1/0 | 0/0 | 唯一改善在未修改的W16冻结路径，无候选收益证据，淘汰 |
| 51全局关闭预取，相对47 | 6/3 | 0/0 | Y8/K513退化，淘汰 |
| 52 Y16/128关闭预取，相对47 | 18/1 | 窗口作废 | Y16/K513 disjoint仍退化，淘汰 |
| 53 input256，相对52 | 14/0 | 0/0 | 改动路径无明确收益；52本身未接受 |
| 54 input128，相对52 | 0/14 | 0/0 | 淘汰 |
| 55 output32KiB，相对52 | 0/63 | 0/2 | 淘汰 |
| 58单独Y128 key，相对47 | 0/5 | 0/0 | 淘汰，已在fb8223a5f撤回 |
| 63 input64，相对47 | 0/43 | 0/2 | 淘汰 |

49/50/51已连续完成三个完整A/B轮次，无可保留新增收益；之后进一步缩小分派、加测64-ID窗口仍未获得合格候选，最终保留47配置。59/60/61仅完成精度，因58未通过guard而未进入完整A/B，不能计入收敛轮次。52中发生过本任务采样重叠、58第一次因锁继承而未启动设备任务；对应窗口隔离并标为无效，完整结果仅取修复后的有效窗口。所有设备Python调用已统一加卡级锁，未触碰其他用户任务。

已验证的公共支持范围不意味着每种任意shape都有性能收益。完整U padding和exactMask物化仍是接口固有成本。dynamic U、packed mask或consumer融合需要独立接口/golden/回归，本轮未实施。GBSA端到端Wall/TPS、A3实机精度与性能尚未验证，不用A2结果替代。

## 复现与证据位置

远端隔离根目录：`/home/chenlinxin/fzy/union_sparse_meta_a2_optimization_20261102`。`release_source`是干净的实现提交；`scripts`保存构建、独立vendor启动、两个窗口比较、工具运行与严格审计、profile和simulator命令；`results`保存每轮源码、编译日志、CMake缓存、SHA256、安装目录、原始CSV/JSON/trace和比较结果。

最终包：`results/release_fb8223a5f/package/`，最终vendor：`results/installs/release_fb8223a5f/vendors/custom_nn_nn`，wheel隔离目录：`results/release_fb8223a5f/torch_install`。完整构建及安装命令见本轮交付的`release.sh`、`program_final.sh`、`validate_retained_release.sh`和`windows_final.sh`，不向共享Python环境安装。

最近完整guard为`release_fb8223a5f_repeat_acceptance_comparison.json`；该tag的安装目录是指向同一不可变最终安装的符号链接，不是新编译候选。首次guard为`release_fb8223a5f_acceptance_comparison.json`。二者分别保存，真实结果为`release_fb8223a5f_real_comparison.json`，空输入专项和硬件采样分别为`final_empty_comparison.json`、`empty_profile50_summary.json`。

| 最终产物 | SHA256 |
| --- | --- |
| ascend910b kernel `.o` | `01bf6241ce9a5266c2342ad1d3a8755571beeddffb9a67afa2581df7166f37d9` |
| tiling `.so` | `266bb85eb6ea54f618801cb5b15b9bcb6a2e04fa2d26a8ff52af87a3a5ea618b` |
| `.run` | `7d2238471129e96fcf34d70e9b342578d2d91be772ffb9a4757a4e8cb5f4a608` |
| `.whl` | `a0e8ea3fa1eedbe9dc253632cf303d94d4754fe649f88470bf7fe658c9d9b0eb` |

关键入口：

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
source /home/chenlinxin/fzy/venv/bin/activate
cd /home/chenlinxin/fzy/union_sparse_meta_a2_optimization_20261102
USM_SOURCE_ROOT="$PWD/release_source" bash scripts/release.sh <新的唯一tag> fb8223a5f
USM_INSTALL_PATH="$PWD/results/installs/<tag>" \
USM_TORCH_INSTALL_PATH="$PWD/results/<tag>/torch_install" \
bash scripts/program_final.sh 5 bench_simd_backends.py \
  --suite precision --kind all --candidate <tag> --out results/<tag>_precision.json
```

使用新的shell与唯一安装目录。脚本将物理卡映射到逻辑0、明确vendor并验证其来源。实验账本记录接受/淘汰原因，原始失败文件不覆盖。

simulator完整原始trace压缩保存在远端根目录`raw_simulator_traces.tgz`，SHA256为`116e91ccd7151640efed187e3f6e387ceab60e856d64305871dc7cb83ed9cd0e`。便携证据包另保存命令、日志、JSON/CSV及排除大trace的清单；不能把便携包视为全部原始trace。最终源码、A2/A3构建、A5回归和工具审计的路径均在索引中列出。

## 理论分析与尚未验证

精确key的整数范围、每行去重后等key段长度不超过W、跨tile pending状态及UB预算属于实现论证，并由上述有限测试覆盖；不把有限测试说成所有动态shape的穷举证明。16KiB私有空间预留是预算策略，不是无动态spill的证明。

A3只完成目标编译；尚需实机工具检查、精度、独立性能标定。GBSA端到端尚未跑通本轮测量，不能给出TPS收益。更宽W的默认向量分派、四级stream调优、源码行级debug simulator关联及全新输出契约均不在本轮已验收收益中。
