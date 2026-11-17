# UnionSparseGen 精度回归

所有 CPU 精度计算统一导入唯一标杆 `tests/golden.py` 的 fast 实现。`aclnn_union_sparse_gen` 的 16 个输入与当前 ACLNN 的顺序、含义一致；返回 idx、count、mask 三个 CPU INT32 Tensor。cu 输入为 INT64，seqUsed 输入为 INT32。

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
| nullptr | nullptr | maxX | 定长长度，必须非负 |

Q 有 cu 时通过前缀定位。Q 只有 seqUsed 时，B 由其长度确定，要求 T%B=0，slot=T/B，请求 b 从 b×slot 开始，seqUsedQ[b]≤slot。Q 两个长度 Tensor 都为空时，slot=有效Q=maxQ，要求 T=B×maxQ。KV 只有 seqUsed 时不受 Q slot 限制。所有已传长度 Tensor 必须具有相同 B；cu 形状为 [B+1]，seqUsed 为 [B]。四个 Tensor 均为空时，正 maxQ 通过 T/maxQ 确定 B，要求整除；maxQ=0 时必须 T=0，并按空 batch 处理。有 KV 长度 Tensor 时可确定非空 B，允许 maxQ=0、T=0。B=0 时 T=G=0。定长 KV 要求 ceil(maxKV/Y)≤INT32_MAX；不要求 KV≥Q。默认 max=-1 仅在被忽略时合法。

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

将 accuracy 替换为 smoke 或 interface 可分别运行定向用例和预期拒绝用例，同时使用各自的输出目录与 trace 文件。完整生成集为 19,801 例：16,514 个输出精度用例、3,287 个参数拒绝用例；64 个 smoke 用例是输出精度集的子集。`test_binding.py` 另外验证公共/低层入口共 1,024 次完整输出、512 次 Meta shape 和 23 次拒绝行为，包含大于 INT32_MAX 的定长 KV 长度。原生 Host UT 使用 `bash build.sh -u --ophost --ops=union_sparse_gen --soc=<ascend910b或ascend950>`。

## 判定标准

三个输出都是 INT32。ATK `single_bm` 对非空整数输出使用 **BINARY CONSISTENCY（二进制一致）**，每个元素必须完全相同，包括 idx 的 -1 padding 和 mask 的 0 padding；空输出也必须具有正确的 shape/dtype。没有浮点误差阈值或容错比例。

interface 套件只检查预期 ACLNN 返回码，不能计作精度通过。ATK 进程退出码为 0 也不代表精度全部通过，必须同时核对结果报告和实际执行 trace 的用例 ID 覆盖率。
