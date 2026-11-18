# UnionSparseGen 精度回归

本测试集验证 [功能 PR !14510](https://gitcode.com/cann/ops-nn/merge_requests/14510) 的泛化、Host InferShape 和补尾语义。
测试 PR 从主线独立建立，仅包含测试文件；应在 !14510 合入后合入。单独检出尚未包含 !14510 的主线时，新增 Host UT 使用的新接口尚不存在，NPU 泛化用例也不能通过；这不属于主线原有功能的回归失败。
合入前联合验证时，先检出 !14510，再合并测试分支。CPU 标杆单测可单独运行。原有 contract UT 的必要接口/断言适配与 !14510 保持相同；新增覆盖放在独立的 generalization UT 文件，避免两条 PR 竞争修改现有 UT。

所有 CPU 精度计算统一导入唯一标杆 `tests/golden.py` 的 fast 实现。`aclnn_union_sparse_gen` 的 16 个输入沿用当前 Torch 精确几何约定（G/L），顺序对应 ACLNN；返回 idx、count、mask 三个 CPU INT32 Tensor。cu 输入为 INT64，seqUsed 输入为 INT32。

## 覆盖范围

- `block_shape=[1,Y]`，Y 为 4/8/16/128；unionSize=8，layoutSparsePattern=4。
- maskType=0/1、residualBlockMode=0/1、有序/无序输入的全部组合。
- 四个长度 Tensor 的全部 16 种传入/None 组合；两个 max 分别取 -1、0、合法正值，并覆盖 INT64_MIN、-2、过小正值和 INT64_MAX 的忽略行为。
- 对齐、非对齐、长度为零、Q 存储 padding、Q 小于/等于/大于有效 KV、跨请求分组边界。
- K=511/512/513/1024/1025，以及 membership/packed/radix 逻辑域边界。
- 空显式列表、重复和越界块、完整输出 padding，特别覆盖非因果补尾块。

Q、KV 独立选择长度来源：seqUsed 优先，其次为 cu 相邻差分；对应 cu、seqUsed 任意一个非空时，max 的任意 int64 值均被忽略。两者均为空时才使用 max 作为每个请求的定长有效长度，要求 max≥0。

| cuX | seqUsedX | 有效长度 | maxX |
|---|---|---|---|
| 传入 | 传入 | seqUsedX[b]，不得超过 cuX 差分容量 | 完全忽略 |
| 传入 | nullptr | cuX[b+1]−cuX[b] | 完全忽略 |
| nullptr | 传入 | seqUsedX[b] | 完全忽略 |
| nullptr | nullptr | Q=min(maxQ,剩余Q行)，KV=maxKV | 定长槽宽/长度，必须非负 |

Q 有 cu 时通过前缀定位。Q 只有 seqUsed 时，B 由其长度确定，要求 T%B=0，slot=T/B，请求 b 从 b×slot 开始，seqUsedQ[b]≤slot。Q 两个长度 Tensor 都为空时，slot=maxQ，B=ceil(T/slot)，请求 b 从 b×slot 开始，有效Q=min(slot,T-b×slot)，允许最后一槽不足 slot。KV 只有 seqUsed 时不受 Q slot 限制。所有已传长度 Tensor 必须具有相同 B；cu 形状为 [B+1]，seqUsed 为 [B]。四个 Tensor 均为空时，正 maxQ 通过 ceil(T/maxQ) 确定 B，最后不足一槽也计为一个 batch；maxQ=0 时必须 T=0，并按空 batch 处理。有 KV 长度 Tensor 时可确定非空 B，允许 maxQ=0、T=0。B=0 时 T=0、实际组数为0；显式提供额外输出组时全部填充为空。定长 KV 要求 ceil(maxKV/Y)≤INT32_MAX；不要求 KV≥Q。默认 max=-1 仅在被忽略时合法。

residual=0 保留合法显式块。residual=1 沿用旧版逐 query 选择规则：显式块仅保留完整位于可见范围内的块（d < floor(max(V,0)/Y)），并在 V>0 且 V%Y!=0 时加入不完整尾块 floor(V/Y)，然后合并去重；尾块同时参与 unionSparseIdx、unionSparseCount 和 exactMask。maskType=1 时 V=KV-Q+query局部位置+1，maskType=0 时 V 为该请求实际有效 KV 长度。完整尾块不自动补入，已选择的尾块不会重复计数。 Q=3、KV=5、Y=4、空显式列表时，非因果 residual=1 输出块 [1]、count=1、有效掩码 [7,0,0,0]；因果 residual=1 输出块 [0,1]、count=2、有效掩码 [1,1,1,0,4,0,0,0]。

## 运行

先按仓库构建说明在 A2/A5 分别安装匹配的算子包和 Torch 扩展。ATK 执行器通过 `USG_VENDOR/op_api/lib/libcust_opapi.so` 调用真实 ACLNN；设置 `ASCEND_CUSTOM_OPP_PATH`、库路径和逻辑设备号。推荐每次使用新的结果目录，避免混入上一次运行的日志。

```bash
cd index/union_sparse_gen/tests
python3 -m unittest test_golden -v
python3 atk/generate_cases.py --output-dir "$RUN/cases"
export PYTHONPATH="$PWD/atk:$PWD:$PYTHONPATH"
export USG_SPECS="$RUN/cases/specs.json"
export USG_TRACE="$RUN/trace_accuracy.jsonl"
python3 -m atk node --name npu_dut --backend npu --devices 0 --output_path "$RUN/out_accuracy" \
    node --name cpu_reference --backend cpu --output_path "$RUN/out_accuracy" \
    task -c "$RUN/cases/accuracy.json" --task accuracy --bm_device cpu \
    -p "$PWD/atk/executor_union_sparse_gen.py" -sp --bind_cpu_type 0
python3 test_binding.py
```

将 accuracy 替换为 smoke 或 interface 可分别运行定向用例和预期拒绝用例，同时使用各自的输出目录与 trace 文件。完整生成集为 19,801 例：16,514 个输出精度用例、3,287 个参数拒绝用例；64 个 smoke 用例是输出精度集的子集。`test_binding.py` 另外验证公共/低层入口共 3,072 次完整输出、1,536 次 Meta shape 和 23 次拒绝行为，包含大于 INT32_MAX 的定长 KV 长度。原生 Host UT 使用 `bash build.sh -u --ophost --ops=union_sparse_gen --soc=<ascend910b或ascend950>`。

## 判定标准

三个输出都是 INT32。ATK `single_bm` 对非空整数输出使用 **BINARY CONSISTENCY（二进制一致）**，每个元素必须完全相同，包括 idx 的 -1 padding 和 mask 的 0 padding；空输出也必须具有正确的 shape/dtype。没有浮点误差阈值或容错比例。

interface 套件只检查预期 ACLNN 返回码，不能计作精度通过。ATK 进程退出码为 0 也不代表精度全部通过，必须同时核对结果报告和实际执行 trace 的用例 ID 覆盖率。

## 新旧二进制、确定性与内存检测

`test_legacy_equivalence.py --mode direct|torch --version baseline|latest --run <结果目录>`
在两个独立进程中加载原始/最新算子包（Torch 模式还需加载对应版本扩展），保存每例输入及三个完整输出的 SHA-256。
比较两份 JSONL 时必须同时检查用例 ID、输入哈希、输出哈希及 CPU 精度结果，不能只比较有效 count 范围。
旧版支持范围是 Y=128、unionSize=8、layout=4、mask=0/1、有序、residual=0，Q/KV 分别为 cu、seqUsed、两者都有，共 9 类长度组合。
每版 ACLNN 检查 1,634 例，覆盖空长度、无效/重复索引、count 截断、K 边界、64 位长度、max 属性和带偏移的非连续输入/输出。
Torch 对其中 1,598 例比较精度，另外 36 例按原有连续性限制检查预期拒绝。
`test_legacy_graph.py` 检查 38 例真实 GE 图；新旧公共输出区域逐元素一致，新增容量只能包含规定的 -1/0 padding。

`test_kernel_quality.py --mode determinism --arch a2|a5 --repeat 100 --output <JSON>`
为每个可达 tiling key 构造一个 case，重复运行并轮换三种输出预填值，要求每次三个完整输出与 CPU 及首次运行均完全一致。
启用 `ASCEND_GLOBAL_LOG_LEVEL=0`、`ASCEND_SLOG_PRINT_TO_STDOUT=1`，核对实际 `A2/A5 plan=... key=...` 日志与 case 中的 expected_key。
A2 可达 key 为 0、8、108、1、2；A5 为 0、1、2。A5 的 16、32 需要 unionSize=16/32，当前入口只支持 8，因此不可达。

内存检查必须单独用 `build.sh --pkg --mssanitizer --ops=union_sparse_gen --soc=<芯片> ...` 构建和安装插桩包，
让 `USG_VENDOR`、`ASCEND_CUSTOM_OPP_PATH` 和动态库路径指向该包，然后运行：

```bash
mssanitizer --tool memcheck --log-file "$RUN/memcheck.log" --log-level info -- \
    python3 test_kernel_quality.py --mode sanitizer --arch a2 --output "$RUN/sanitizer.json"
```

A5 改用 `--arch a5`。每个 key 仅运行一个 case；必须核对每个 UnionSparseGen 内核均有 `Start memcheck` 和 `No error detected`，
不能只依据进程退出码或把辅助 Fill 算子的结果算作目标算子覆盖。插桩包不可用于性能比较。

性能模式 `--mode performance --repeat 30 --warmup 10` 提供 32 个旧版合法场景：覆盖 9 类长度组合、两个 mask、不同 H/Q/K 与逻辑域。
外部使用 msprof 收集每次 UnionSparseGen 的设备耗时，按 manifest 的顺序和次数关联，剔除每例前 10 次预热。
旧/新版使用相同输入及输出形状，在无其他 NPU 测试时交替运行至少 3 轮，报告中位数、P95 及新旧比值。
Python 调用墙钟包含分配、拷贝和校验，不能作为内核耗时；本套件不预设性能退化容忍阈值。

使用 `round0_baseline`、`round0_latest` 等作为 msprof 输出目录，对应 manifest 命名为 `round0_baseline_manifest.json` 等。
`python3 summarize_kernel_performance.py <性能结果目录> --rounds 3` 会核对实际内核数量、输出 shape、输入/输出哈希，
并生成逐场景中位数/P95 的 CSV、汇总 JSON 和原始耗时 JSON。其“增幅超过 10%”计数仅用于描述数据，不是通过阈值。

性能模式可加 `--extended-performance` 扩展到 42 个旧版合法场景，另外覆盖 B=8/129/1024、
超出 UB 表容量的逻辑域，以及必须使用 64 位 token 位置的 KV 长度。用于检查 A5 的运行时规划没有把单 batch
性能收益转化为大量 batch 的扫描开销，或在大逻辑域中反复扫描分块表。

`test_a5_runtime_geometry.py --output <JSON>` 验证 260 例运行时长度边界，包含 Y=4/8/16/128、两个 mask、
cu/seqUsed/两者都有/定长四种 KV 来源、32 位计算边界、seqUsed 覆盖 cu、额外输出组和 -1/0 padding。
`--mode dispatch --repeat 100` 对 12 个用例重复验证，覆盖有序 32/64 位、驻留表、表容量不足时回退到有序
32/64 位，以及 B=129。该模式也可在插桩包下通过 mssanitizer 执行；key=1 内部的回退路径须单独覆盖。
`--mode graph` 在两张已编译的 GE 图上分别切换小 KV、超 32 位 KV、超表容量 KV、再恢复小 KV，共执行 8 次，
检查运行时规划不会错误缓存第一次的长度。所有模式比较三个完整 INT32 输出；标杆仍只引用 `golden.py`。

## GE 与 ACLNN 输出形状验证

图模式的 InferShape 只读取 Host 上的 shape 和属性，不访问长度 Tensor 数据，也不执行 Host/Device 同步。令输入为 `[H,T,K]`（即 `[kvN,totalqBlockNum,maxKvBlockNum]`），输出为 `[H,G,U]`、`[H,G]`、`[H,G,U*Y]`：

- `totalq_union_num>0` 时 `G=totalq_union_num`；否则 `G=(T+7*B)//8`。
- `max_logical_blocks>0` 时 `U=max_logical_blocks`；否则 `U=(K+residual)*union_size`，不再按 KV 逻辑域裁剪容量。
- B 由长度 Tensor 的 shape 推导；定长 Q 使用 `ceil(T/ceil(maxQSeqlen/block_shape[0]))`。当前 blockX=1，允许最后一槽不足 maxQ；maxQ=0 时只允许 T=0，并沿用空 batch/已传 KV 长度 Tensor 的 B 规则。
- 实际有效组数仍为 `sum(ceil(effectiveQ/8))`。额外的输出组填 `idx=-1,count=0,mask=0`。G 必须覆盖实际组数，U 必须覆盖每组实际并集；U 容量不足在设备侧报错，不静默截断。默认 (K+residual)*8 为每个 query 预留一个可选尾块候选；maskType=0 也沿用该安全上界。

ACLNN 直调使用调用方 `unionSparseIdx.shape[1:3]` 作为 G/U，忽略 `totalqUnionNum/maxLogicalBlocks` 这两个形状提示参数，并校验另外两个输出与其一致。这里的 U 是存储容量，不是合法 KV 块编号的上限；块编号始终按该请求的有效 KV 长度裁剪。

Torch 适配层保持原有计算：`G=sum(ceil(effectiveQ/8))`，`L=max(1,max(ceil(effectiveKV/Y)))`，`U=min(8*(K+residual),L)`；它传入 G/L 并预分配该 U 的输出，ACLNN 按这些输出执行。Torch 的低层与 Meta 入口仍要求显式 G/L，尚未切换到上述 GE 自动形状规则。CPU 标杆仍计算精确有效输出；图模式测试只对其结果补齐到 G/U，并检查没有丢弃有效块。

`graph_runner.cpp` 使用真实 GE `BuildGraph -> RunGraph`。
编译时只设置输入描述符、未知输出 shape，不提供输入数据；执行后的三个输出描述符 shape 必须与公式一致。
运行时所有输入（包括长度）均在 Device；测试程序在执行结束后回读输出进行精度比较。
`test_graph_and_aclnn.py --mode graph` 验证图执行；`--mode direct` 故意传入与输出不一致的形状提示，验证 ACLNN 仍按输出执行。
涵盖 512 种属性/长度组合与对齐、非对齐、含零长度三种分布的完整交叉，以及 K=1/513/1025、大编号 KV 块、额外输出组和容量、空 Q、同一编译图更换有效长度。
所有比较均检查三个 INT32 输出的全部元素，包括 padding；无数值容差。
构建桥接库时链接 CANN 的 ge_runner、graph、ascendcl，并设置 `USG_GRAPH_LIB`。
CANN 9.2.1 的 GE 测试进程需先载入 libes_math.so/libes_nn.so 的强符号（可用 LD_PRELOAD），以避免 GE 初始化使用 ES 弱符号占位实现。
每次构建后，GE 回归应使用新建的工作目录和 `ASCEND_CACHE_PATH` 目录，防止显式输出形状相同时复用旧 kernel 编译缓存。先创建缓存目录，再设置环境变量；并行分片使用各自的工作目录和缓存。

`test_residual_masks.py` 验证 1536 对 residual=0/1 输入，覆盖所有长度输入组合、Y、mask、排序标志，以及空并集、已有尾块、缺失尾块、对齐边界和显式并集恰好填满 K*8 容量；分别按 residual 容量分配输出，检查尾块插入和去重后的 idx/count，并独立核对掩码。

`test_tail_alignment.py` 使用独立手算期望值检查 `KV=Y±1、Y、2Y±1、2Y`，覆盖 Y=4/8/16/128、两种 mask 和 Q=3/11（包含第二个 union group）。仅最后三个 query 中的第一个显式选择最后一个 KV 块。`python3 -m unittest test_tail_alignment -v` 验证 CPU 的 96 对 residual=0/1；`python3 test_tail_alignment.py --npu` 再组合四个长度 Tensor 的全部 16 种传入方式和两种排序标志，共验证 3072 对 CPU/NPU 输出，三个输出含 padding 必须与手算结果逐元素相等。

整块对齐时不补位，判断依据是每个 query 的可见长度 V。非因果 V=KV，所以 KV 对齐时 residual=0/1 的 exactMask 完全相同；因果 V=KV-Q+query局部位置+1，总 KV 对齐并不代表每个 query 都对齐。例如 Q=3、KV=8、Y=4，只有 query 0 显式选择块 1：非因果 residual=0/1 的块掩码均为 `[1,1,1,1]`；因果分别为 `[1,1,0,0]` 和 `[3,3,2,0]`。最后一个 query 的 V=8，完整尾块不会补入它的掩码位 4。

CPU 标杆与 Torch 适配层按 U=min(8*(K+residual),L) 预留容量；GE 默认 U=8*(K+residual)，显式 U 按属性使用。精度执行器只调用 golden.py，并对结果补齐存储 padding。图模式额外覆盖 128 个空列表或显式并集占满 8K 的补尾用例，共 1,715 例。

`test_fixed_q_tail.py` 覆盖定长 Q 的部分末槽。`--mode cpu` 用显式 Q 前缀作为对照；`--mode direct` 验证 1312 个 ACLNN 用例；`--mode graph` 验证 256 个真实 GE 用例。覆盖 Y=4/8/16/128、全部 mask/residual/排序组合、KV 的四种长度输入方式、T 小于槽宽、刚好整槽、末槽不足、零 Q、INT64_MAX 槽宽和 K=513/1025。默认图形状和显式图形状均比较全部输出及 padding。例如 T=10、maxQ=8 时，B=2，Q 实际长度为 [8,2]，默认 G=(10+7*2)//8=3；第三组为空。

Torch 公共与 Meta 入口也支持上述定长 Q 部分末槽规则，仍使用精确 G/L/U 分配输出。运行 `python3 test_binding_fixed_q_tail.py` 验证 1696 个长度与属性组合：每例检查公共入口、低层 NPU 入口的三个完整输出以及 Meta shape，并以显式 Q 前缀调用唯一 CPU 标杆作为对照。包含 T=10/maxQ=6、T=33/maxQ=16、maxQ=0 的空 Q、四种 KV 长度来源、全部 Y/mask/residual/排序组合，以及已有大 K、INT64_MAX 槽宽等边界；另检查 14 个预期拒绝。Q 仅 seqUsed 时仍要求 T%B=0。
