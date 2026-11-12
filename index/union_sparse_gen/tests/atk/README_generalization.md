# UnionSparseGen ATK 泛化验证

新增文件：`gen_atk_union_sparse_gen_generalization.py`、`executor_union_sparse_gen_generalization.py`、`gen_atk_union_sparse_gen_maxima.py`、`executor_union_sparse_gen_maxima.py`。

## 覆盖范围

主矩阵为 `5 blockY × 2 isCausal × 2 residualBlockMode × 2 isInputIdxSorted × 16 张量存在性组合 × 4 最大长度设置 × 3 长度档位 = 7680`。固定 blockX=1、unionSize=8、layoutSparsePattern=4、int32/ND。四个张量存在性位依次为 cuSqlenQ、cuSqlenKv、seqUsedQ、seqUsedKV。最大长度存在性位依次为 maxQSeqlen、maxKvSeqlen；不提供映射到默认整数 -1，提供则使用有效长度的最大值。

三种长度档位包括对齐、非对齐、含零长度的混合 batch；seqUsed 小于存储容量，存储 padding 故意填入非空稀疏行，count 之后的无效后缀填入 123456。还包含 Q 长于 KV、空 KV、重复索引、部分 union、部分 KV block 和排序/乱序前缀。

ACLNN 插件用 ctypes 构建 aclTensor，并对缺省张量直接传 C nullptr。它不经过 Python 包装层，因此可以验证必选 cuSqlenQ 为空时的真实 ACLNN 错误码。输入、输出和 workspace 均由 torch_npu 在卡上分配，使用当前 stream 执行并同步。CPU 标杆独立枚举块集合和 token/query bitmask。

`maxQSeqlen/maxKvSeqlen` 是 int64 属性，C ABI 不支持 nullptr。另有 192 个 Python 接口用例，分别覆盖省略、-1、0、精确上界、宽松上界、Q=None、KV=None、两者=None、小于有效长度的上界、-2。包含四种已支持 blockY、两种 residual 和两种排序标志。

## 结果的含义

当前构建不支持用户要求的部分组合，因此生成两个独立套件：

- `accuracy.json`：1152 个可以执行的场景，比较真实的三个算子输出。
- `interface.json`：6528 个接口拒绝场景，比较 ACLNN 返回码，**不是算子精度通过**。`contract_status` 仅记录此版本源码中的参数检查预期，不代表用户要求这些场景必须报错。用户明确要求报错的只有 isCausal=false 且 residualBlockMode=1。

如果实现扩展了支持范围，interface 返回码检查会失败，应将相应场景移入精度套件。不得把接口返回码比较成功计为算子支持该场景。未经成功执行的场景没有精度结论。

三个输出都是 int32，ATK 的 single_bm 对其采用 BINARY CONSISTENCY / torch.equal，要求形状和每个元素完全相等，包括 padding；不能使用浮点 rtol/atol 或 99% 通过率。

## 本次可复现环境

主机 179.178.1.2，容器 usg-atk-20261111，物理卡 2 / 容器逻辑卡 0，Ascend910B2，CANN 9.2.1，ATK 26.9.8，torch 2.7.1+cpu，torch_npu 2.7.1.post5。

源码根目录 `/workspace/usg/ops-nn`，本次构建安装目录 `/workspace/usg/validation_20261111_atk`，新增验证结果 `/workspace/usg/validation_20261111_generalization`。宿主机对应根目录是 `/home/huangjunzhe/ops/UnionSparseGen`。

运行前设置：

```bash
source /usr/local/Ascend/cann/set_env.sh
OLD=/workspace/usg/validation_20261111_atk
RUN=/workspace/usg/validation_20261111_generalization
TEST=/workspace/usg/ops-nn/index/union_sparse_gen/tests/atk
export ASCEND_RT_VISIBLE_DEVICES=0
export USG_VENDOR="$OLD/opp/vendors/custom_nn_nn"
export ASCEND_CUSTOM_OPP_PATH="$USG_VENDOR"
export LD_LIBRARY_PATH="$USG_VENDOR/op_api/lib:$USG_VENDOR/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$LD_LIBRARY_PATH"
export PYTHONPATH="$OLD/python:$TEST:$(dirname "$TEST"):$PYTHONPATH"
export TORCH_EXTENSIONS_DIR="$OLD/jit" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python3 "$TEST/gen_atk_union_sparse_gen_generalization.py" --output-dir "$RUN/cases"
export USG_GENERALIZATION_SPECS="$RUN/cases/specs.json"
```

分别运行 `suite=accuracy` 和 `suite=interface`，输出目录和 trace 文件每次须使用新路径以保留审计的一次性对应关系：

```bash
suite=accuracy
export USG_GENERALIZATION_TRACE="$RUN/${suite}_trace.jsonl"
atk node --name npu_dut --backend npu --devices 0 --output_path "$RUN/out_$suite" \
    node --name cpu_reference --backend cpu --output_path "$RUN/out_$suite" \
    task -c "$RUN/cases/$suite.json" --task accuracy --bm_device cpu \
    -p "$TEST/executor_union_sparse_gen_generalization.py" -sp --bind_cpu_type 0
```

最大长度套件：

```bash
python3 "$TEST/gen_atk_union_sparse_gen_maxima.py" --output-dir "$RUN/cases"
export USG_MAXIMA_SPECS="$RUN/cases/maxima_specs.json"
export USG_MAXIMA_TRACE="$RUN/maxima_trace.jsonl"
atk node --name npu_dut --backend npu --devices 0 --output_path "$RUN/out_maxima" \
    node --name cpu_reference --backend cpu --output_path "$RUN/out_maxima" \
    task -c "$RUN/cases/maxima.json" --task accuracy --bm_device cpu \
    -p "$TEST/executor_union_sparse_gen_maxima.py" -sp --bind_cpu_type 0
```
