# RmsNorm arch35 TTK 用例

`gen_rms_norm_templates_cases.py` 输出 TTK kernel 格式 CSV，字段为
`input_shapes/input_dtypes/output_shapes/output_dtypes` 等。该格式由 TTK 的
`TestcaseOp` 解析，不使用 `dyn_inputs/stc_inputs` 列。

生成形状泛化用例：

```bash
python3 gen_rms_norm_templates_cases.py --count 4096 --output /path/to/cases.csv
```

生成独立数值边界集（78 条，覆盖五种 dtype 组合，以及整行、转置、切 R 路径）：

```bash
python3 gen_rms_norm_templates_cases.py --numerical-boundaries --output /path/to/numeric.csv
```

边界集包含有限最大值、最小正规数、零，以及 BF16/FP32 平方溢出门槛两侧的
`1e19`、`2e19`。使用 FP64 数学 golden；设备端若因 FP32 中间运算溢出而不符合
数学结果，应保留为失败，不能因 NPU/GPU 同时溢出就判为正确。此集是诊断集，
不是已通过的精度验收声明。

在已配置对应算子包的 `ops-test-kit` 工作目录执行，显式指定本算子的 golden：

```bash
python3 -m ttk kernel -i /path/to/cases.csv --validate --pc=1 \
  --plugin /path/to/ops-nn/norm/rms_norm/tests/assets/golden.py
python3 -m ttk kernel -i /path/to/cases.csv -d=false -b=release --pc=1 \
  --plugin /path/to/ops-nn/norm/rms_norm/tests/assets/golden.py
```

其中 `--validate` 仅校验 CSV 格式，不生成 golden，也不上板执行算子。

## 空归约多轮搬出覆盖

`--empty-multiloop` 生成 30 条定向用例，覆盖五种输入 dtype 组合。
输入均为 `x=(A,0)`、`gamma=(0,)`，输出为 `y=(A,0)`、`rstd=(A,1)`。
`rstd` 应全部为 NaN，且输出保护区不得被修改。

该定向集需使用下述命令单独生成并执行；运行现有固定 CSV 或默认生成的泛化集
不会自动包含这些用例。配套的 `EmptyReductionMultiLoopBoundaries` 已接入 Host UT。

先确认待测设备的 AIV 核数 `C`、原始 UB 容量 `U` 和 UB block 大小 `B`。
Host 预留 1024 字节后，每轮可搬出的 FP32 元素数为
`L = floor((U - 1024) / B) * (B / 4)`，每核行数按 `b = B / 4` 对齐。
用例覆盖以下六种情况：

| 场景 | A | 普通核/尾核轮数 |
| --- | --- | --- |
| 单轮上限前 | `C*L-1` | 1 / 1 |
| 单轮上限 | `C*L` | 1 / 1 |
| 首次多轮 | `C*L+1` | 2 / 1 |
| 两轮且尾轮不满 | `C*(L+b)-1` | 2 / 2，最后分别搬出 `b` / `b-1` 个元素 |
| 两个完整轮次 | `2*C*L` | 2 / 2，最后一轮均为 `L` 个元素 |
| 三轮且尾轮不满 | `C*(2*L+b)-1` | 3 / 3，最后分别搬出 `b` / `b-1` 个元素 |

例如设备为 56 核、原始 UB 253952 字节、block 32 字节时，`L=63232`，
首次多轮的 `A=3540993`。64 核且 UB 规格相同时，该值为 `4046849`。
`A=65536` 仅分配 8 核、每核 8192 行，不能覆盖多轮搬出。

```bash
python3 gen_rms_norm_templates_cases.py --empty-multiloop \
  --core-count 56 --ub-size-bytes 253952 --ub-block-size-bytes 32 \
  --output /path/to/empty_multiloop.csv
```

使用上面的 TTK kernel 命令执行生成的 CSV，保持 `--pc=1`、`--plugin` 和
`-d=false -b=release`。验收须确认实际二进制命中 key 6000，并核对 tiling 中的
`rowsPerCore/rowsPerTailCore/rowsPerLoop` 与预期轮数及尾轮长度一致。
不能仅凭空 Tensor 接口调用成功判定内核子分支已覆盖。

与其他版本比较时须使用同一份冻结输入；随机种子本身不能保证不同编译路径下
得到相同数据。实际命中模板及精度结果以 TTK 输出中的 binary/key/precision 字段为准。
