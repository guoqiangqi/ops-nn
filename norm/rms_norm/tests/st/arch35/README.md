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

与其他版本比较时须使用同一份冻结输入；随机种子本身不能保证不同编译路径下
得到相同数据。实际命中模板及精度结果以 TTK 输出中的 binary/key/precision 字段为准。
