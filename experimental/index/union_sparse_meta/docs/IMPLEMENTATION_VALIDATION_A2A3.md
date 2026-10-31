# UnionSparseMeta A2/A3 SIMD 实现与验证

实现分支：`feature/union-sparse-meta-a2a3-simd`（bartonfang/ops-nn fork）。
正式实现提交：`6457722a1f38e444bb3f3e8b3df32c565fd841bf`，最终正式产物为 `release_v4`。原 A5 PR #12461 未修改。

## 结果与证据边界

- **实测：A2 Ascend910B3** 正式后端、私有 wheel、Python wrapper、torch extension、ACLNN 均完成验证。
- **实测：A5 Ascend950PR** 保留 SIMT 后端；原有回归、真实 ID dump 和二进制对照完成验证。
- **仅目标编译：A3 ascend910_93** 完整包可构建；尚无 A3 实机精度、工具或性能结果，A2 参数不代表 A3 标定完成。
- 性能为本环境测量；微基准、正式调用、public wrapper、纯 kernel 分开记录。没有 GBSA attention 或端到端 TPS 改善结论。

## 支持规格与语义

保持原接口和三个完整 int32 输出：unionSparseIdx、unionSparseCount、exactMask。
blockY={8,16,128}（默认8）、unionSize={8,16,32}，blockX=1、causal=true。
B/H/K/seqlen 不新增离散白名单，仍受现有 dtype、int64 地址范围及实际内存约束。

`maxKvBlockNum` 是输入每行容量 K：16/17、128/129、512/513 都是合法容量，
不是实际 union 数，也不是 KV token 数。实际 count 可以小于 K。
有效输入前缀维持现有有序前提；负 ID、超过 request effective KV 的 ID 按原规则过滤。

默认输出容量 U=min(unionSize*K,max(1,max_request ceil(effectiveKV/blockY)))；
显式 maxUnionSparseCount 必须满足既有无损容量下界。输出形状为 idx[H,G,U]、count[H,G]、mask[H,G,U*blockY]。
合成性能记录中 E 是packed存储的声明count总量；E_effective才是有效query范围内、截断到K后的count总量。
D为参考程序计算的逐行有效去重总量；它们不等于最终union数。真实dump的query范围即完整存储，两种E相同。

seqUsedQ/Kv 是 effective length，可以小于 cuSqlen capacity；packed 起点仍由 cuSqlen 决定。
G=sum ceil(effectiveQ/unionSize)，group 不跨 request。因果边界使用 effective Q/KV。
并集升序去重；causal 后全零的合法块仍保留 idx。全部 idx padding=-1、mask padding=0，
bit31 对应的负 int32 位模式合法。不得只比较有效前缀。

Y16/128 的上游必须直接生成该粒度 ID。真实旧 8-token dump 不改粒度冒充真实输入。

## 实现与分派

A2/A3 在 arch22 使用 SIMD，A5 保持 arch35 SIMT，目标编译单元不混入不支持的 SIMT 代码。
通用整数锦标赛树支持逐行128-ID窗口及跨窗口重复。metadata 按128个 request 滑窗，
无需 B 全部驻留 UB。直接消费 packed 输入，不预展开 group，也不新增 metadata kernel。

自动分派只使用设备端实际 request 的 L、count 合计和有效行数：

1. 全空和单有效行单独处理，仍写完整公共输出。
2. table+bitmap 能放入剩余 UB、entries>=512 且保守模型预测收益>10% 时使用整数 membership table。
   按行去重后 OR；整数 CompareScalar EQ/Not 生成 bitmap，GatherMask 同步压紧 exact int32 ID 与 uint32 membership。
3. table 不可驻留、entries>=512 且全部 proposal 双缓冲能驻留时使用精确编码键的 resident MrgSort4。
   key=`0x7effffff-ID` 按位解释为有限 normal FP32，禁止普通 int32->float 转换。
   合法 int32 KV 长度和 Y>=8 保证合法 ID<2^28，排序键保持整数顺序；membership 只按位传递。
4. 其余使用整数树。无测试标签分派，无 NPU 数据回 CPU 决策，不先遍历一次收集 D。

单 request 且 G>=实际使用核数时，核心 c 处理 flat=c+i*usedCore，以平衡真实 prefill 的 count 梯度。
多 request 保持连续区间和顺序 metadata 推进。每个 (head,group) 唯一写者，无 GM atomic、额外 kernel 或全局同步。

writer 使用 causal 分区，真正过渡 token 每组最多31个；Y8/Y16 使用 Brcb，Y128 采用完整算子实测保留的 Brcb。
有效输出与 padding 分段生成，双32KiB输出缓冲 ping-pong。padding pattern 可在已完成 DMA 的槽中复用，
但仍完整写出公共 GM。所有全局偏移/乘积为 int64；SIMD kernel workspace=0，ACLNN框架自身临时空间按调用查询；G0正确返回空输出。

UB 按运行时容量核算，保留16KiB私有余量。输入窗口和输出 tile 在资源不足时缩小；
table 额外预算并初始化64个元素，确保短 tile 的 rounded bitmap read 不进入未初始化 UB。
Scalar/Vector/MTE2/MTE3 依赖及缓冲复用详见 [arch22_backend.md](arch22_backend.md)。

## 环境

| 平台 | 实际环境 |
|---|---|
| A2 | chenlinxin@179.166.1.3；aarch64 Ascend910B3；CANN9.2.0；/home/chenlinxin/fzy/venv；torch2.7.1+cpu、torch_npu2.7.1.post8 |
| A5 | bartonfang@179.223.2.2；x86_64 Ascend950PR V100；物理4；CANN9.2.0-beta.2；GDN/venv Python3.12；torch2.12.0+cpu、torch_npu2.12.0 |
| A3 | A2 host 上编译 ascend910_93；host 产物为 aarch64，其他 host 架构需重新构建 |

A2 批量测试1/3/4/5，边界和工具7，重复调用6。各窗口保存物理/逻辑映射及采样前后占用。
正式包最终验收的安静窗口暂停本任务其他构建、profiling 和性能作业；主机仍与其他用户共享。
配置探索按不同物理卡并行，部分与卡7工具检查重叠；该条件随原始窗口保留，不声称独占整机。
依赖补充与产物全部在任务私有目录，无共享 venv 安装变更。

## 精度与工具

| 验收项目 | 最终结果与原始文件 |
|---|---|
| 原有正式测试 | 287 passed，191.45s；release_v4/pytest_verified.log |
| 独立完整输出矩阵 | 384/384通过；release_v4/precision.json |
| 重复调用 | 72规格×50 public×50 formal=7200次完整比较通过；release_v4/determinism.json |
| 原生ACLNN example | Run test_aclnn_union_sparse_meta success；release_v4/aclnn_example.log |
| mssanitizer默认配置 | 4工具×12输入=48检查，144次实际检查launch全部clean；release_v4/sanitizer_audit.json |
| 16KiB短tile变体 | 4工具×compact_tail=4检查，12次实际检查launch全部clean；release_v4/short_tile_audit.json |
| 实际大输出执行 | H5/Y128/U4194321，10,821,348,200 bytes，2,705,337,050个int32全部比较；release_v4/large_output.json |
| A3目标编译 | exact645完整ascend910_93包构建成功；a3_release_v4/build.log |
| A5回归 | exact645私有wheel原有287 passed（56.55s），真实6配置正反窗口全部精度通过 |

大输出mask含2,684,365,440个元素，最后一个head的非零数据覆盖字节偏移8,589,969,916，
实测覆盖超过2³¹个元素及8GiB后的非零写入。5.440s是分配、调用和完整CPU比较的总时间，不是稳定kernel延迟。
52项工具均为instrumented binary，完整精度、实际启用与156次clean launch均已审计。
这些检查是所列矩阵的实测结果，不是所有动态输入的穷尽证明。

384 独立矩阵覆盖所有 Y/W、K16/17/128/129/512/513/1025、满/半/空/随机有效 count、
全重叠/不重叠、行内及跨窗口重复、负数/越界过滤、partial group、负 causalBase、KV 尾块、
独立 seqUsed、空 request、G0、B4097、大合法 ID、bit31、H2 head wrap、未对齐 idx/count 和隐藏存储 poison。
性能输入同样先比较三个完整输出，再进行计时。

原有测试使用 verify_pytest_vendor.py 显式绑定本轮私有 cann_ops_nn_custom 和 vendor；
防止共享 cann_ops_nn 被原测试优先导入。每次记录包路径和实际加载 kernel/tiling SHA。
CPU golden 独立按 query 位计算，缓存只存参考输出；每次 NPU 输出仍完整检查。

## 性能

固定 warmup5、repeat50、3组，正反顺序两个独立窗口。只有两个窗口的完整3组包络均改善>5%
才判定稳定收益；稳定退化>5%单独保留，不用跨窗口比值拼成直接加速。
formal event 包含正式 launcher 和输出分配，public wrapper event/wall 与 msprof 纯 kernel 单列。
first-call 包含当时缓存状态的 JIT/初始化，不等于稳定算子延迟。

309验收集=87主集合+45邻近K+24 seed/分布保留+81 large-L fallback+72实际count/有效行守卫。
count 守卫覆盖 K512/513 但实际17/129/257、两行有效及重复率变化，避免仅满 count 支持分派。
large-L 输入确实使 table 不可驻留，不限制公共 shape。

正式包309项：**265项稳定收益、0项稳定退化**；真实dump6项：**6项稳定收益、0项稳定退化**。

| W | K | Tree正式调用ms，正/反 | 最终正式调用ms，正/反 | 同窗口加速比，正/反 | 最终public wall ms，正/反 |
|---|---|---|---|---|---|
| 8 | 512 | 24.762/24.578 | 7.574/7.540 | 3.269/3.260 | 7.879/7.835 |
| 8 | 513 | 25.231/25.234 | 7.722/7.726 | 3.268/3.266 | 8.045/8.042 |
| 16 | 512 | 26.678/26.683 | 7.511/7.513 | 3.552/3.552 | 7.827/7.833 |
| 16 | 513 | 26.872/26.875 | 7.675/7.673 | 3.501/3.502 | 7.977/7.987 |
| 32 | 512 | 30.105/30.110 | 7.701/7.702 | 3.909/3.909 | 7.991/7.988 |
| 32 | 513 | 30.309/30.312 | 7.811/7.811 | 3.880/3.881 | 8.210/8.117 |

真实输入E=7,337,984（K512）或7,354,368（K513），U=2048。
W8/16/32对应G=2048/1024/512，输出151,003,136/75,501,568/37,750,784 bytes。
K513的padding比例约62.86%/57.97%/54.04%。逐例完整3组、E/D/union、字节和padding见
canonical_v4_{quiet,real}_comparison.csv及FORMAL_AND_PUBLIC_CALL_TIMES.csv；保留正反窗口，未合并成单次最快值。

真实 dump SHA256=`c45b24bc2c8ab3d868b63f849c902dbbffd0b326f29f2936c34895df9f3fa7ef`，
原始 int32[16384,512] 不改写；只测 Y8，W8/16/32，K512/513。
K513 明确按既有 append-current-region 约定添加当前区域。上述性能不是 GBSA attention/TPS。

所有性能文件报告 E、实际 union、U/G、公共输出字节、padding；有计算 D 的合成输入单独记录 D。
公共理论写量为 4*H*G*[U*(1+Y)+1] bytes。没有通过少写 padding 或改变接口取得收益。

## Profiling 与优化收敛

以下为最终普通release_v4的独立metric捕获；BasicInfo时长、PipeUtilization比例、Memory流量来自各自运行，
不把它们当作同一次launch的联合测量。所有dumped kernel SHA均与交付20f56473640a...一致。

| 输入 | BasicInfo kernel us | block dim / active AIV | 核时长min–max us | max/min | 加权scalar | 加权vector |
|---|---|---|---|---|---|---|
| real | 7813.340 | 40 / 40 | 7605.185–7813.610 | 1.027 | 93.99% | 0.57% |
| gbsa | 324.320 | 40 / 40 | 161.123–321.183 | 1.993 | 92.76% | 0.60% |
| metadata | 598.380 | 40 / 40 | 436.279–596.730 | 1.368 | 94.57% | 0.29% |
| single | 32.880 | 1 / 1 | 32.017–32.017 | 1.000 | 84.99% | 0.80% |

real为原始Y8/W8/K513；gbsa为合成Y8/W8/K513、G64；single为G1；
metadata为B4097（4096个空request前缀，最后一个有效request），相同Y8/W8/K513、G64。
最后一项用于暴露大B定位成本；单次profile只能识别瓶颈，不能建立稳定性能收益结论。

真实输入旧连续分组c9 profile为8722.080us、core skew6.337、scalar93.97%；最终skew1.027。
跨checkpoint profile用于解释负载分配变化，不代替同窗口正式A/B。

Memory原始计数按字段单位跨核心求和（KB沿用工具标识）：

- Memory:read_main_memory_datas(KB): 37,709.000
- Memory:write_main_memory_datas(KB): 148,714.250
- Memory:GM_to_UB_datas(KB): 31,404.000
- Memory:UB_to_GM_datas(KB): 151,723.500

各核GM/UB带宽及MemoryUB的vector/scalar UB读写带宽保存在FINAL_PROFILE_SUMMARY.json和原始CSV。
带宽字段未跨核直接相加，也未由公共输出字节数推断HBM饱和。
scalar/输入去重与membership更新仍有成本；少group有并行度下限，大B有metadata定位成本。
完整U/padding/exactMask物化是公共契约固有开销，进一步改变布局或consumer融合需要新接口和独立验收。

已完整评估整数树、raw/预处理 table、驻留与耗尽暂停 streaming 向量归并、writer/causal、
输入64/128/256、输出16/32KiB、padding槽复用和单请求分核。无条件 resident/stream/preload
存在显著退化，最终仅保留经过分派和 UB 校验的 resident 子路径。

最终645源码重新完成三轮配置A/B，每轮先通过384精度，再对相同309输入运行正反窗口：

| 候选 | 相对同构建类型pad64_base的稳定收益/退化 | 决定 |
|---|---|---|
| 输入窗口64 | 0 / 9 | 淘汰 |
| 输入窗口256 | 0 / 15 | 淘汰 |
| 输出tile16KiB | 0 / 2 | 淘汰 |

比较双方均为kernel-only构建，使用同一私有wheel，避免把--pkg/--opkernel的host库差异当成tile变量。
前述三轮收敛到输入128、输出双32KiB。关键算法、writer、causal及分核候选均已评估，
本轮没有出现符合两个窗口>5%且邻近规格无稳定退化的可保留候选。
这是本环境和已列候选的收益收敛，不是性能最优性证明。

表尾修正经历实际错误复现：旧16KiB/Y128精度通过但 initcheck 报 uninitialized read size120，
进程仍 exit0。工具验收因此检查 active launches、No error detected、错误日志及输出精度，而非只看退出码。
初版 scratch 尾部修正版在有并行活动的309窗口出现5项退化，未将原因归咎于代码生成。
最终 padding 候选对交错分组版本的单独309窗口为1项收益/0退化；对最初树出现2项低count正式调用退化，
纯kernel单次捕获未见同方向变化，未据此推断原因。候选--opkernel与正式--pkg的tiling库整体SHA不同，
因此正式交付以重新完成的正式包独立窗口为依据，没有直接复用候选的正式调用结论。
全部原始失败/淘汰记录保留。

早期 candidate vendor 绝对路径导致误加载基线的窗口已单独标为 INVALID。
旧构建 checkout HEAD 与所叠加的实现 checkpoint 不总相同；以各候选 base_commit.txt、source.diff、
源码快照与二进制 SHA 为准。padding_reuse 的6项9-10%收益用例实际上 padding=0，不能归因于减少 padding 填充。

## 复现与交付

A2源码根目录：`/home/chenlinxin/fzy/union_sparse_meta_a2a3_build`。
正式安装：`/home/chenlinxin/fzy/union_sparse_meta_a2a3_results/installs/release_v4`。
正式wheel：`/home/chenlinxin/fzy/union_sparse_meta_a2a3_results/release_v4/torch_install`。
包、wheel和源码SHA见`release_v4/SHA256SUMS`。从fork独立分支取得源码后，在新checkout和新shell中构建，
不要在正在构建的checkout覆盖源文件，也不要同一shell连续source不同vendor：

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
source /home/chenlinxin/fzy/venv/bin/activate
export PATH=/home/chenlinxin/bin:$PATH
export PYTHONPATH=/home/chenlinxin/fzy/union_sparse_meta_a2a3_results/python_build_deps:$PYTHONPATH
bash build.sh --pkg --experimental --ops=union_sparse_meta \
  --soc=ascend910b --vendor_name=custom_nn -j40
bash build_out/cann-ops-nn-custom_nn_linux-aarch64.run \
  --quiet --nox11 --install-path=/absolute/private/new-install
source /absolute/private/new-install/vendors/custom_nn_nn/bin/set_env.bash
cd torch_extension
TORCH_EXTENSION_OPS=union_sparse_meta TORCH_EXTENSION_VENDOR=custom \
TORCH_EXTENSION_EXPERIMENTAL=TRUE python3 setup.py bdist_wheel
python3 -m pip install --no-deps --target=/absolute/private/new-wheel dist/cann_ops_nn_custom-*.whl
```

A3在独立checkout将soc改为ascend910_93；本次仅编译，不在A2加载A3 binary。
完整公共调用方式和三个输出示例沿用build_install_and_call.md。
原测试机直接复测最终私有安装的独立矩阵和实际大输出：

```bash
R=/home/chenlinxin/fzy/union_sparse_meta_a2a3_results
export USM_INSTALL_PATH="$R/installs/release_v4"
export USM_TORCH_INSTALL_PATH="$R/release_v4/torch_install"
bash "$R/scripts/union_sparse_meta_a2a3_program.sh" 5 bench_simd_backends.py \
  --suite precision --out /absolute/private/new-results/precision.json
bash "$R/scripts/union_sparse_meta_a2a3_program.sh" 7 check_simd_large_output.py \
  --heads 5 --out /absolute/private/new-results/large_output.json
```

完整正式包、wheel及安装vendor保存在证据归档；candidate源码diff/快照、实际build HEAD、全部失败日志、
benchmark原始JSON及profile CSV一并保留。归档排除可重建的cpu_golden和JIT缓存。
`scripts/`保存本轮构建、绑定、双窗口、分析、工具审计和证据检查脚本；原路径脚本移机时需改目录，
基线复制vendor的generated set_env.bash仍包含原路径，必须按runner显式绑定实际vendor。
A5独立归档为a5_final_6457722a1_evidence.tar.gz，SHA256=90abee43cfb9f8f1daff22998015ebe30e89957bca1bca421ab0c110197b0a94。

原始证据根目录 `/home/chenlinxin/fzy/union_sparse_meta_a2a3_results`。
交付的 evidence catalog、每例 CSV/JSON、构建安装脚本、日志及 SHA256 随报告保存。
完整调用接口见 [build_install_and_call.md](build_install_and_call.md)，设计实现详见 [arch22_backend.md](arch22_backend.md)，
候选选择与错误历史见 [EXPERIMENT_LEDGER_A2A3.md](EXPERIMENT_LEDGER_A2A3.md)。

## 尚未验证

- A3 无实机，尚不能宣称 A3 精度或性能通过；必须单独进行完整回归、工具检查和参数标定。
- GBSA 端到端缺 consumer vendor 与完整 attention Q/K/V dump；ID dump 无法给出可比 Wall/TPS p50/p90/p99。
- ATK 安装元数据显示26.9.8，未证实与用户指定26.9.24snapshot相同。重复调用不是官方 ATK DC50 认证。
- mssanitizer 使用26.2.0(ec8b9896...)；error级日志不证明无冗余同步警告，旧冗余set/wait原始日志保留。
- PipeTimeline 在此平台返回不支持，即使退出0也记 unavailable；不从 Event interval 猜 pipe ratio。
- 动态U、packed mask、consumer融合会改变接口，未加入本阶段。当前优化收敛指已评估候选在本环境无可保留收益，
  不宣称全局最优，也不外推到所有动态输入或其他硬件。
