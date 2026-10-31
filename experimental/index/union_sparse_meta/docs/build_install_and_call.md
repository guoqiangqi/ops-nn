# UnionSparseMeta 编译、安装与调用

本文原有构建命令面向 Ascend 950/A5（`--soc=ascend950`）。A2/A3 的 SIMD
构建使用 `--soc=ascend910b` / `--soc=ascend910_93`，安装及公共调用接口相同；
完整命令、私有 vendor 绑定和实测范围见
[IMPLEMENTATION_VALIDATION_A2A3.md](IMPLEMENTATION_VALIDATION_A2A3.md)，
架构和资源预算见 [arch22_backend.md](arch22_backend.md)。A3 目标编译通过不代表 A3 实机验收。

算子当前位于：

```text
experimental/index/union_sparse_meta
```

完整链路包含两个独立产物：

1. `--pkg`：生成 ACLNN/OPP custom run 包和 device kernel。
2. `--torch_extension`：生成 Python wheel，通过 `torch.ops` 调用已安装的 ACLNN。

先安装 custom run 包，再安装 torch extension wheel。

## 1. 环境准备

```bash
source /usr/local/Ascend/cann/set_env.sh

export ASCEND_RT_VISIBLE_DEVICES=0
export TMPDIR=<writable-temp-dir>
export CCACHE_DIR=<writable-ccache-dir>
mkdir -p "$TMPDIR" "$CCACHE_DIR"
```

建议使用带 PyTorch、torch_npu 和 ATK 的独立 venv。构建 torch extension 时还需要
`ninja` 和 Python `build` 模块。

## 2. 编译 A5 custom package

在 ops-nn 仓库根目录执行：

```bash
cd <ops-nn-root>

bash build.sh \
  --pkg \
  --experimental \
  --ops=union_sparse_meta \
  --soc=ascend950 \
  --vendor_name=custom_nn \
  -j40
```

成功后的主要产物：

```text
build_out/cann-ops-nn-custom_nn_linux-x86_64.run
```

如果构建最后提示：

```text
No module named build.__main__
```

说明当前 Python 缺少 wheel 构建依赖。在 venv 中安装：

```bash
python3 -m pip install build
```

或者把可用的 `build` 包目录加入 `PYTHONPATH` 后重跑。

## 3. 安装到隔离 OPP

不要把测试包安装到系统默认 OPP。选择独立目录：

```bash
INSTALL=<isolated-opp-root>

bash build_out/cann-ops-nn-custom_nn_linux-x86_64.run \
  --quiet \
  --install-path="$INSTALL"
```

激活 custom operator：

```bash
source "$INSTALL/vendors/custom_nn_nn/bin/set_env.bash"
```

如果没有使用 `set_env.bash`，至少需要设置：

```bash
export ASCEND_CUSTOM_OPP_PATH="$INSTALL/vendors/custom_nn_nn"
export LD_LIBRARY_PATH="$INSTALL/vendors/custom_nn_nn/op_api/lib:$LD_LIBRARY_PATH"
```

检查 ACLNN 符号：

```bash
nm -D --defined-only \
  "$INSTALL/vendors/custom_nn_nn/op_api/lib/libcust_opapi.so" \
  | grep -i UnionSparseMeta
```

应能看到：

```text
aclnnUnionSparseMetaGetWorkspaceSize
aclnnUnionSparseMeta
```

## 4. 运行 C++ ACLNN 样例

样例源码位于：

```text
experimental/index/union_sparse_meta/examples/test_aclnn_union_sparse_meta.cpp
```

通过 ops-nn 的统一入口编译和运行：

```bash
bash build.sh \
  --run_example union_sparse_meta eager cust \
  --experimental \
  --soc=ascend950 \
  --vendor_name=custom_nn
```

成功时输出：

```text
Run test_aclnn_union_sparse_meta success.
```

自行编译时，需要在 include path 中加入：

```text
$INSTALL/vendors/custom_nn_nn/op_api/include
```

并链接：

```text
-lcust_opapi -lascendcl
```

## 5. 编译并安装 torch extension

在 ops-nn 根目录执行：

```bash
bash build.sh \
  --torch_extension \
  --experimental \
  --ops=union_sparse_meta \
  --vendor_name=custom \
  -j40
```

wheel 位于 `build_out/`：

```bash
ls -lh build_out/*.whl
```

安装到当前 Python 环境：

```bash
python3 -m pip install \
  --force-reinstall \
  --no-deps \
  build_out/cann_ops_nn_custom-*.whl
```

安装 wheel 前仍需 source 第 3 节的 custom OPP 环境。wheel 只包含 Python/torch
launcher，device kernel 和 ACLNN 由 custom run 包提供。

## 6. Python 高层调用

高层接口 `union_sparse_meta` 从 CPU 可见的 `cuSqlen`/`seqUsed` 计算输出形状，
再把长度元数据复制到 NPU。

```python
import torch
import torch_npu  # noqa: F401

try:
    import cann_ops_nn as ops
    if not hasattr(ops, "union_sparse_meta"):
        raise ImportError
except ImportError:
    import cann_ops_nn_custom as ops


sparse_idx = torch.tensor(
    [[[0, -1], [0, 1], [1, -1]]],
    dtype=torch.int32,
).npu()
sparse_count = torch.tensor([[1, 2, 1]], dtype=torch.int32).npu()

# 长度元数据保持 CPU tensor；高层 wrapper 会复制到 NPU。
cu_sqlen_q = torch.tensor([0, 3], dtype=torch.int32)
cu_sqlen_kv = torch.tensor([0, 16], dtype=torch.int32)
seq_used_kv = torch.tensor([10], dtype=torch.int32)

union_idx, union_count, exact_mask = ops.union_sparse_meta(
    sparse_idx,
    sparse_count,
    cu_sqlen_q,
    cu_sqlen_kv,
    seq_used_kv=seq_used_kv,
    block_x=1,
    block_y=8,
    union_size=8,
    is_causal=True,
    max_union_sparse_count=16,
)

print(union_idx.shape)
print(union_count)
print(exact_mask.shape)
```

`seq_used_q` 和 `seq_used_kv` 是相互独立的可选输入。提供时：

```text
0 <= seq_used_q[b] <= cuSqlenQ[b+1] - cuSqlenQ[b]
0 <= seq_used_kv[b] <= cuSqlenKv[b+1] - cuSqlenKv[b]
```

有效长度不必等于 storage capacity。

输出形状：

```text
union_idx   : int32[H, G, U]
union_count : int32[H, G]
exact_mask  : int32[H, G, U * blockY]
```

其中：

```text
G = sum_b ceil(effective_q_len[b] / unionSize)
U = max_union_sparse_count
```

`max_union_sparse_count=0` 时自动使用：

```text
U = min(unionSize * K, maxLogicalBlocks)
```

## 7. 直接调用 `torch.ops`

底层入口保留两个由 host metadata 计算的隐藏 scalar：

```text
num_q_union_groups
max_logical_blocks
```

```python
q_offsets = cu_sqlen_q.tolist()
kv_offsets = cu_sqlen_kv.tolist()
q_lengths = [b - a for a, b in zip(q_offsets, q_offsets[1:])]
kv_lengths = [b - a for a, b in zip(kv_offsets, kv_offsets[1:])]
seq_used_q = None
effective_q = q_lengths if seq_used_q is None else seq_used_q.tolist()
effective_kv = kv_lengths if seq_used_kv is None else seq_used_kv.tolist()
num_q_union_groups = sum((length + union_size - 1) // union_size for length in effective_q)
block_y = 8  # 8, 16, or 128; must match the input logical-block IDs
max_logical_blocks = max(1, max((length + block_y - 1) // block_y for length in effective_kv))
safe_capacity = min(union_size * sparse_idx.shape[2], max_logical_blocks)
capacity = safe_capacity if max_union_sparse_count == 0 else max_union_sparse_count

outputs = torch.ops.cann_ops_nn.union_sparse_meta_launch(
    sparse_idx,
    sparse_count,
    cu_sqlen_q.npu(),
    cu_sqlen_kv.npu(),
    None,                 # optional seqUsedQ on NPU
    seq_used_kv.npu(),    # optional seqUsedKv on NPU
    1,                    # blockX
    block_y,              # blockY
    union_size,
    True,                 # isCausal
    capacity,
    num_q_union_groups,
    max_logical_blocks,
)
```

普通业务代码应优先使用第 6 节的高层接口，避免自行计算错 group 数或输出容量。

## 8. ACLNN 两段式调用

头文件：

```text
$INSTALL/vendors/custom_nn_nn/op_api/include/aclnnop/aclnn_union_sparse_meta.h
```

接口：

```cpp
aclnnUnionSparseMetaGetWorkspaceSize(
    sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv,
    seqUsedQ, seqUsedKv,
    blockX, blockY, unionSize, isCausal, maxUnionSparseCount,
    numQUnionGroups, maxLogicalBlocks,
    unionSparseIdx, unionSparseCount, exactMask,
    &workspaceSize, &executor);

aclnnUnionSparseMeta(workspace, workspaceSize, executor, stream);
```

第一段接口只准备工作区和 executor，第二段接口才提交 device kernel。两段都返回
`aclnnStatus`，非 `ACL_SUCCESS` 时应立即处理。

## 9. 测试

### A5 Python 精度和泛化

```bash
python -m pytest -q tests/test_union_sparse_meta_npu.py
python -m pytest -q tests/ut/test_union_sparse_meta_reference.py
```

### benchmark

```bash
python tests/bench_union_sparse_meta.py --case P3 --repeats 50 --groups 3
```

### 真实模型 top-k dump

`bench_real_prefill_dump.py` 接受 GPU 路径直接输出的二维 int32 top-k tensor，并校验
valid entry 位于每行前缀、dump dtype 和 shape。默认 `--layout rank2` 将 `[T,K]`
直接扩为算子需要的 `[1,T,K]`；只有确实带 head 维的旧格式才使用
`--layout token-major` 或 `--layout head-major`。脚本先与排序输入契约下的向量化
CPU golden 逐位比较，再执行 warmup 和分组计时。

```bash
python tests/bench_real_prefill_dump.py \
  --dump /path/to/prefill_indexer_score_topk_ids.pt \
  --layout rank2 \
  --q-length 16384 \
  --heads 1 \
  --kv-length 16384 \
  --union-size 32 \
  --warmup 5 \
  --repeats 50 \
  --groups 3
```

只测性能时可加 `--skip-golden`。输出 JSON 包含 dump SHA256、输入统计、三个输出的
shape/MiB、精度状态、p50 和每组样本。性能采样后不要调用 `.item()`、D2H 或额外
同步。

已验证的 prefill dump 是 `[T=16384,K=512]`，对应 GPU
`raw_topk: [tile_rows, topk]`。有 12288/16384 个非空 query 行，valid count 均值
447.875；count 从 0 单调增长到 512 且没有 request 边界重置，因此 benchmark 以
`B=1` 运行。`KV=16384`、`unionSize=32`、`U=2048` 时，三个输出 shape 分别为
`[1,512,2048]`、`[1,512]`、`[1,512,16384]`。在 Ascend950PR 上 warmup 5、
50 repeats、3 组的中位数为 1.77 ms，三个输出与 CPU golden 逐位一致。

可用完整 kernel 名采集 PipeTimeline。kernel 名以安装目录
`op_impl/ai_core/tbe/kernel/ascend950/union_sparse_meta/*.json` 为准：

```bash
msprof op \
  --aic-metrics=PipeTimeline \
  --kernel-name=<UnionSparseMeta-kernel-name> \
  --warm-up=5 \
  --launch-count=1 \
  --output="$PWD/prof_real_dump" \
  --application="python tests/bench_real_prefill_dump.py \
    --dump /path/to/prefill_indexer_score_topk_ids.pt \
    --q-length 16384 --heads 1 --kv-length 16384 --union-size 32 \
    --skip-golden --warmup 5 --repeats 1 --groups 1"
```

### ATK

```bash
cd tests/atk
python gen_atk_union_sparse_meta.py --output-dir .

atk node --name npu_dut --backend npu --devices 0 --output_path ./out_acc \
  node --name cpu_reference --backend cpu --output_path ./out_acc \
  task -c ./atk_union_sparse_meta.json --task accuracy --bm_device cpu \
  -p ./executor_union_sparse_meta.py -s 0 -e 20 -sp --bind_cpu_type 0

atk node --name npu_dut --backend npu --devices 0 --output_path ./out_det \
  task -c ./atk_union_sparse_meta_mss.json \
  -p ./executor_union_sparse_meta.py \
  --task accuracy_dc --dc_loop_nums 50 -s 0 -e 6 -sp
```

mssanitizer 需要同时给 mssanitizer 指定 `--log-file`，并让 ATK 通过 `-msl` 读取同一路径：

```bash
touch ./mss.log
mssanitizer --tool=memcheck --log-file="$PWD/mss.log" -- \
  atk node --name npu_dut --backend npu --devices 0 --output_path ./out_mss \
  task -c ./atk_union_sparse_meta_mss.json \
  -p ./executor_union_sparse_meta.py \
  --task run --mssanitizer -msl "$PWD/mss.log" \
  -s 0 -e 6 -sp
```

## 10. 常见问题

### `aclnnUnionSparseMeta failed` 或找不到 custom op

确认每个新 shell 都执行过：

```bash
source /usr/local/Ascend/cann/set_env.sh
source "$INSTALL/vendors/custom_nn_nn/bin/set_env.bash"
```

并检查 `ASCEND_CUSTOM_OPP_PATH` 指向本次安装目录，而不是旧的测试安装。

### `ninja is required to JIT compile operator`

把提供 ninja 的 bin 目录加入 `PATH`：

```bash
export PATH=<ninja-bin-dir>:$PATH
which ninja
```

### ATK 出现 `507035`

确认使用 `-sp` 单进程模式。当前 torch_npu/custom op 栈在 ATK fork worker 中可能无法
重新初始化 NPU。

### ATK 报找不到 mss 日志

`-msl` 是 ATK 的读取路径，不是 mssanitizer 的写文件参数。必须再给
mssanitizer 传 `--log-file=<same-path>`。

### 输出 mask 含 `-1`

`exactMask` 的每条 lane 是 int32 query membership bitmask；slot 31 合法时，
整个 int32 值会表现为负数。这是位模式，不是错误值。

