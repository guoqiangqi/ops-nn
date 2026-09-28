# M=1 非驻留 MXA8W4 优化验证

目标用例：`M=1,K=7168,N=36864,bf16`，weight NZ、转置、无 bias。最终方案只改 host tiling；kernel 与 `update v4` 完全一致。说明和验收结果见 [REPORT_950PR.md](REPORT_950PR.md)。

- ops-nn 基线：`1f85125f5a44a8e389d709327baf1a3bc16a14fa`（update v4）。
- ops-tensor：`849e9301578a01d0d32b06aea4970092472a2198`（update v4），本次不改 kernel。
- `cases583.json/csv`：原576例 + 3个网络例 + 4个专项例；不删失败用例。
- `validation/`：CPU tiling、资源/覆盖检查和源代码/构建记录。
- `results_950pr/`：最终自动求解包的设备结果、原始 Task CSV 压缩文件和校验记录。
- `research/`：未采用的切分、cache、L0C 和模型实验。不得用研究包代替最终候选包。
- `provenance.json`：源码、host库、匹配的kernel版本与指纹。

## PR / DT 复现

需要匹配设备的 CANN 环境、torch 和 torch_npu。`run_python.sh` 通过 `ASCEND_CUSTOM_OPP_PATH` 加载指定包，不执行全局安装。DT使用同一套脚本，host在目标机器读取平台参数。下面的两个包必须各自包含匹配的 NN host 与 tensor kernel，不能只替换 host 到未知版本的 custom 包。

```bash
python3 run_validation.py \
  --cmct /absolute/path/to/packages/cmct \
  --candidate /absolute/path/to/packages/m1_stream \
  --output /absolute/path/to/new_results/focus \
  --suite focus --rounds 3

python3 run_validation.py \
  --cmct /absolute/path/to/packages/cmct \
  --candidate /absolute/path/to/packages/m1_stream \
  --output /absolute/path/to/new_results/full \
  --suite full --rounds 1
```

每轮顺序为 CMCT → candidate → CMCT；通过相邻两次CMCT均值夹测。每例30次预热、300个测量Task，报告不含预热；首次CMCT保存完整输出，后续逐元素比对，同时检查所有M行、完整K归约上的CPU采样列参考。full共13批，默认保留v4的常驻输入和测量顺序。

更换环境脚本可设置 `CANN_ENV_SCRIPT=/path/to/set_env.sh`；设备选择使用 `--device`。输出目录必须是新目录。不要并行运行两个性能任务。

## 缓存初始状态

默认 `--cache-precondition-mib 0` 与v4协议相同。新增可选 `--cache-precondition-mib 512`：每个case预热前复制512MiB无关设备数据，以比较不同缓存历史；复制不计入QuantBatchMatmulV4的Task时间。它不是硬件级cache flush，也不保证每条line都被清除。对照双方必须使用相同设置，分别保存结果，不能混合两种协议的数据。

```bash
python3 run_validation.py \
  --cmct /absolute/path/to/packages/cmct \
  --candidate /absolute/path/to/packages/m1_stream \
  --output /absolute/path/to/new_results/focus_precondition512 \
  --suite focus --rounds 3 --cache-precondition-mib 512
```

原9.3%切分收益对缓存历史敏感，不能仅凭单地址bridge扫描接受候选。最终结论以普通 `torch_npu.npu_quant_matmul`、自动tiling和匹配包为准。

`verify_results.py` 检查归档JSON、原始测量Task数量、均值和SHA256清单。DT结果不能由PR时延按带宽比例换算；本目录的DT检查只验证CPU求解、容量和调度覆盖，不代表DT性能验收。
