# MXA8W4 2400例泛化验证

按用户指定的M范围划分：decode为1～256，prefill为256～1024。M=256在两类中均保留；分类用于报告分组，不断言每个decode形状都是memory bound。

共8组：decode/prefill × weight ND/NZ × 无bias/有bias。每组300例，其中fp16/bf16输出各150例；A为FP8 E4M3FN、W为FP4 E2M1、MX groupK=32。A为ND且不转置，weight转置，bias使用与输出相同的dtype和`(1,N)`形状。每个M/K/N/dtype基础用例在四种layout/bias组合中保持相同的量化输入随机种子。

CANN 9.2下，实际ND格式记录为2，packed NZ记录为50（`FRACTAL_NZ_C0_16`）：16个packed bytes对应32个逻辑FP4元素。NZ构造使用FP4输入dtype和FP8 customize dtype，不能直接使用普通int8的format_cast代替。原始报告保留实际format、shape、stride和bias形状；离线校验同时检查这些元数据。

## 用例生成

```bash
python3 generate_cases.py
```

固定seed=20260918。每组256个分层余数用例，加44个锚点（22个shape × 两种dtype）：

- decode覆盖每个整数M=1～256；prefill选择256个不同M，显式保留257、511/512/513、767/768/769、1023/1024等边界。
- 每组完整覆盖K/N mod128的256种组合；每种dtype分别覆盖K/N mod16、32、64、128、256、512的全部8对齐余数。
- K/N从8覆盖到约65536，包含小任务、长K窄N、短K宽N和大K/N。准确范围、计数和余数直方图见`coverage.json`。
- 随机grid的K/N从512起；更短的8～128轴由锚点覆盖，不声称对整个数值范围均匀抽样。
- 随机grid限制`K*N <= 512Mi`、`M*N <= 32Mi`、`M*K*N <= 2^37`以约束工作集与计算量；保留的网络锚点可超过grid预算，例如EX04。该预算不是算子的合法shape上界，也不表示穷举所有M/K/N组合。
- 原三个网络shape和四个专项shape均作为锚点保留在相应M分组中。fp16/bf16、bias/layout组合均实际调用，不以CPU模型代替设备测试。

`cases2400.json/csv`和`coverage.json`为冻结输入清单；脚本断言组数、dtype计数、唯一性和余数覆盖。

## 三版本串行对照

```bash
python3 run_validation.py \
  --cmct /absolute/path/to/matched_cmct_package \
  --v4 /absolute/path/to/matched_v4_package \
  --candidate /absolute/path/to/matched_current_package \
  --output /absolute/path/to/new_results

python3 summarize.py --results /absolute/path/to/new_results
```

使用`ASCEND_CUSTOM_OPP_PATH`加载完整匹配包，不全局安装；包版本和host指纹见`versions.json`。原始报告中的`metadata.source`是测试脚本所在工作区的HEAD，不是各custom包的源码版本；包身份以`versions.json`和实际加载库SHA256对应关系为准。DT可使用同一脚本，性能须实测，不按PR/DT带宽比换算。默认CANN环境脚本为`/usr/local/Ascend/cann/set_env.sh`，可用`CANN_ENV_SCRIPT`覆盖。

每组6批、每批50例，组间交错推进。每批固定顺序为 **CMCT → v4 → current → v4 → CMCT**。每例30次预热、5组×20次计时：两个参考版本取前后均值，current取中间一次。共240个正常进程、120万个测量Task；预热不进入均值。报告额外记录参考两端漂移，单次差值不自动归因为代码变化。

记录QuantBatchMatmulV4设备Task时延；不把Python/host tiling耗时计为kernel时延，ND/NZ输入构造在计时前完成。所有本批输入常驻，采用热权重重复调用；这不是逐调用冷缓存或真实整网逐层调度测试。

首次CMCT检查所有M行、完整K归约和至多16个采样输出列的CPU参考（小N检查全部列），并保存完整输出；后续四段逐元素对照完整CMCT输出，同时记录精度指标、`torch.equal`数值一致标记和完整FP32输出字节的SHA256。汇总中的bit-exact使用输出SHA256相同判定（比数值一致更严格，可区分正负零）。容差沿用公共`../bench.py`。精度失败仍留在结果中，不能据其时延宣称性能收益。

输出目录中保存每个进程的JSON、日志、原始Task压缩CSV、参考输出和profiler原件。断点恢复使用相同参数加`--resume`，脚本核对冻结用例及runner指纹。设备只允许一个本测试driver运行。运行时失败会记录原尝试，再对同一批次二分重跑全部五段以定位单例；不将不同常驻批次的时延混作夹测，也不跳过失败例。

## 汇总口径

`summary.json`分8组、16个group/dtype子组、M区间及K/N mod64统计current/CMCT、current/v4、v4/CMCT三种比较。平均变化使用时延总和的比值，同时给出逐例比值算术平均及几何平均；另列最差绝对回退、最差相对回退、超过5μs和5%的数量、完整失败清单。`comparison_cases.csv/json`可逐例追查。

如果部分用例发生运行或精度失败，其性能平均值标明有效/排除数量；排除不是验证通过，必须同时查看失败清单。最终报告与原始证据分别保存在`REPORT_950PR.md`和`results_950PR/`；CPU求解结果在`cpu/`。`ANALYSIS_NOTES.md`记录代码路径限制和已测反例，区分观察、推断与尚未验证的优化方向。

## 离线核对和定位

```bash
python3 verify_results.py --results results_950PR --require-complete
python3 cpu_validate.py --output cpu --reuse
python3 join_tiling.py --results results_950PR --cpu cpu --output analysis
```

`verify_results.py`从原始Task CSV重新计算均值，检查用例/runner/公共bench指纹、实际加载host库、预热与测量次数以及完整分组计数。`package_manifest.json`还保存三个完整包的文件指纹；v4与current仅host tiling库及其链接目标不同，kernel文件相同。

`analysis/PR_measurements_with_PR32_tiling.csv`将逐例设备时延与具名tiling字段、调度负载和评分连接，便于筛选回退。`PR_measurements_with_DT32_tiling.csv`中的时延仍是PR实测，只把CPU求解参数换成DT32；不能据此宣称DT性能。

CPU审计不运行设备，检查资源合法性、M/N精确覆盖及AIC/AIV调度一致。PR32使用32核、128MiB L2、HBM 992B/cycle；DT32使用32核、112MiB L2、HBM 2240B/cycle；两者L2均为3200B/cycle，频率均为1.65GHz。这些是固定的CPU模型输入，设备测试则使用实际编译信息。需要重新执行CPU审计时，使用对应版本构建的probe：

```bash
python3 cpu_validate.py --v4-probe /absolute/path/to/v4/probe \
  --candidate-probe /absolute/path/to/current/probe --output /absolute/path/to/new_cpu_results
```

`cpu/probe.cpp`、编译命令和`provenance.json`保存审计程序及源文件指纹；编译命令中的旧绝对路径需要按本机仓库和CANN路径替换。CPU输出中的资源/搬运量是模型量，不是MTE或HBM硬件计数器。

归档保留JSON、Task压缩CSV、进程日志和参考输出元数据；完整`.npy`参考数组和原始profiler目录留在实验目录，不提交多GB中间数据。`results_950PR/archive_manifest.json`记录归档来源、文件SHA256及明确省略项。

## 对异常版本差值复核

正式测试完成后，可按原常驻批次独立复跑，保留输入顺序和五段协议。下例重跑一个批次两轮；源目录必须包含原始执行命令和可用的匹配包路径：

```bash
python3 repeat_brackets.py --source /absolute/path/to/completed_results \
  --output /absolute/path/to/new_recheck --batches decode_nz_bias_batch01 --rounds 2
python3 summarize.py --results /absolute/path/to/new_recheck/round00
python3 verify_results.py --results /absolute/path/to/new_recheck/round00
```

复核结果不并入原2400例均值，不覆盖原始回退记录。应检查跨进程重复是否稳定，不能仅凭两版本tiling相同就删除设备观测差异。

## 原始profiler CSV审计

```bash
python3 audit_source_tasks.py --results results_950PR
```

`raw_profiler/`额外保留未经算子名筛选的原始`kernel_details.csv`压缩副本。审计逐行核对原始Name、Start Time、Duration、Block Num及核类型与提取后的Task CSV相同，并检查没有其它设备kernel被过滤后遗漏。`source_task_audit.json`保存原始CSV的SHA256和调用路径计数。首次从完整实验目录归档时加`--archive-source-csvs`；后续可直接离线验证压缩副本，不依赖原机器的profiler绝对路径。

若在DT环境重新编译匹配版本的custom包，应另存构建提交与新host SHA256记录，并通过`verify_results.py --versions /path/to/rebuilt_versions.json`核对该次构建；不要覆盖本目录的PR版本档案。使用本次原包时保持默认即可。

已完成的两轮复测见[recheck/README.md](recheck/README.md)，与主统计分开。全部归档文件由`SHA256SUMS`固定，可在本目录运行`sha256sum -c SHA256SUMS`检查；`.gitattributes`禁用换行转换以保留证据和runner指纹。
