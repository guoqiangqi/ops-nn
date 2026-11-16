# UnionSparseGen 精度回归

所有 CPU 精度计算统一导入 `tests/golden.py`。`aclnn_union_sparse_gen` 的 16 个输入与当前 ACLNN 的顺序、含义一致；返回 idx、count、mask 三个 CPU INT32 Tensor。cu 输入为 INT64，seqUsed 输入为 INT32。`golden_slow.py` 仅保留同接口的标量备份，不参与日常精度比较。

## 覆盖范围

- `block_shape=[1,Y]`，Y 为 4/8/16/128；unionSize=8，layoutSparsePattern=4。
- maskType=0/1、residualBlockMode=0/1、有序/无序输入的全部组合。
- 四个长度 Tensor 的全部 16 种传入/None 组合；两个 max 分别取 -1、0、合法正值。
- 对齐、非对齐、长度为零、Q 存储 padding、Q 小于/等于/大于有效 KV、跨请求分组边界。
- K=511/512/513/1024/1025，以及 membership/packed/radix 逻辑域边界。
- 空显式列表、重复和越界块、完整输出 padding，特别覆盖非因果补尾块。

长度语义沿用主线：Q 有 cu 时通过前缀定位，seqUsed 优先给出有效长度；Q 无 cu 时必须提供 seqUsedQ 和正 maxQ，且 T=B×maxQ。KV 独立解析，有 seqUsedKV 时优先使用，否则使用 cuKV 差分；两者均无时拒绝。带前缀的 seqUsed 不得超过前缀容量。maxQ 的正值约束有效 Q；maxKV 只检查不小于 -1，不替代实际 KV 长度。主线不支持仅通过 max 提供 Q/KV 长度。

residual=0 不补块。residual=1 仅保留完整可见显式块，并在可见长度非整块对齐时补一个尾块。maskType=0 的可见长度是每个请求完整的有效 KV 长度；maskType=1 是右下对齐因果长度。Q=3、KV=5、Y=4、空显式列表时，非因果 residual=1 只生成块 1，掩码为 `[7,0,0,0]`。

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

将 accuracy 替换为 smoke 或 interface 可分别运行定向用例和预期拒绝用例，同时使用各自的输出目录与 trace 文件。完整生成集为 15,417 例：7,616 个输出精度用例、7,801 个参数拒绝用例；64 个 smoke 用例是输出精度集的子集。`test_binding.py` 另外验证公共/低层入口共 576 次完整输出、288 次 Meta shape 和 26 次拒绝行为。原生 Host UT 使用 `bash build.sh -u --ophost --ops=union_sparse_gen --soc=<ascend910b或ascend950>`。

## 判定标准

三个输出都是 INT32。ATK `single_bm` 对非空整数输出使用 **BINARY CONSISTENCY（二进制一致）**，每个元素必须完全相同，包括 idx 的 -1 padding 和 mask 的 0 padding；空输出也必须具有正确的 shape/dtype。没有浮点误差阈值或容错比例。

interface 套件只检查预期 ACLNN 返回码，不能计作精度通过。ATK 进程退出码为 0 也不代表精度全部通过，必须同时核对结果报告和实际执行 trace 的用例 ID 覆盖率。
