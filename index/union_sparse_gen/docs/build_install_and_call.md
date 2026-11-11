# UnionSparseGen 构建、安装和调用

本文为命令速查；模型输入适配、隔离环境、完整调用示例和验收方法见
[模型接入与编译调用指南](model_integration_and_build.md)。

在 ops-nn 仓库根目录构建。正式目录为 `index/union_sparse_gen`，无需 experimental 开关。
使用与目标设备匹配的 CANN、PyTorch 和 torch_npu，并在可写的独立 venv 中准备 ninja、build。

## 构建与隔离安装

```bash
source /usr/local/Ascend/cann/set_env.sh
# A2 使用 ascend910b；A5 使用 ascend950。
bash build.sh --pkg --ops=union_sparse_gen --soc=ascend910b --vendor_name=custom_nn -j16
bash "build_out/cann-ops-nn-custom_nn_linux-$(uname -m).run" \
  --quiet --nox11 --install-path="$INSTALL"
source "$INSTALL/vendors/custom_nn_nn/bin/set_env.bash"

bash build.sh --torch_extension --ops=union_sparse_gen --vendor_name=custom -j8
python3 -m pip install build_out/cann_ops_nn_custom-*.whl
```

`INSTALL` 应指向本次测试的独立目录。每个基线/候选使用独立安装和 JIT 缓存，
通过 `ASCEND_CUSTOM_OPP_PATH` 绑定实际运行的 vendor，记录 host、kernel 和 wheel 的 SHA。
A3 的 `ascend910_93` 构建不代表 A3 实机验证。

## 调用

选择性构建的 wheel 导出 `cann_ops_nn_custom.union_sparse_gen`；完整安装的模块为
`cann_ops_nn`。六个 tensor 后的正式 Torch/ACLNN 标量顺序为：

```text
blockX, blockY, unionSize, isCausal, maxQSeqlen, maxKvSeqlen,
layoutSparsePattern, isInputIdxSorted, residualBlockMode, G, Lmax
```

公共 Python 入口从 CPU 可见的长度元数据推导 G/Lmax/U，再传递长度 tensor。
正式低层调用方必须自行提供与实际有效长度完全一致的 G/Lmax，输出容量仍自动计算；
不要从 NPU 回读长度来推导输出 shape。详情见 [PyTorch 接口](torchapi_union_sparse_gen.md)。

ACLNN 示例位于 `index/union_sparse_gen/examples/test_aclnn_union_sparse_gen.cpp`：

```bash
bash build.sh --run_example union_sparse_gen eager cust \
  --soc=ascend910b --vendor_name=custom_nn
```

## 正确性与性能

```bash
python3 -m pytest -q index/union_sparse_gen/tests/ut
python3 -m pytest -q index/union_sparse_gen/tests/test_union_sparse_gen_meta.py \
  index/union_sparse_gen/tests/test_union_sparse_gen_npu.py \
  index/union_sparse_gen/tests/test_union_sparse_gen_blocky.py \
  index/union_sparse_gen/tests/test_union_sparse_gen_generalization.py
python3 index/union_sparse_gen/tests/bench_block_y.py --help
python3 index/union_sparse_gen/tests/bench_qwen_pipeline.py \
  --q 16384 --kv 16384 --top-k 512 --pattern random \
  --sort-dtype float32 --out qwen_pipeline_forward.json
```

流水线脚本比较完整的外部过滤/补尾部/排序和融合调用。A2 使用精确 FP32 排序参照，
A5 将 `--sort-dtype` 改为 `int32`。每个规格另跑 `--reverse` 窗口，保持输入 SHA 一致。
两条流水线均逐位比较三个完整输出；计时不包含 CPU 标杆计算。

整数 idx/count/mask 比较三个完整输出，含 padding 和 bit31。
性能比较固定 seed、输入 SHA 和二进制身份，warmup5/repeat50/3组，完整正反窗口；
外部过滤、补尾部、排序等拼接成本均计入，窗口内有外部设备作业时整窗作废。

ATK 交付件包含 YAML、注册 generator、executor 和冻结 JSON：200 个精度规格（166 个 Y128），
每架构每个 tilingkey 各一个确定性/内存用例。精度使用 `equal`，三个完整 int32 输出逐位一致。
完整说明和全 NPU 小算子性能基线见 [ATK 交付说明](../tests/atk/README.md)。

```bash
cd index/union_sparse_gen/tests/atk
python3 gen_atk_union_sparse_gen.py --output-dir .
bash scripts/run_atk.sh a2 0 gen
bash scripts/run_atk.sh a2 0 accuracy
bash scripts/run_atk.sh a2 0 determinism
# 全 NPU 小算子产生三个输出，不调用 Union；与融合算子对比。
bash scripts/run_atk.sh a2 0 performance
# 加载独立 sanitizer 插桩包及其 Torch/JIT 环境后执行。
bash scripts/run_atk.sh a2 0 memory
```

mem/init/sync 使用单独的插桩构建。审计实际 kernel launch、完整精度结果及工具报告，
不能仅凭包装脚本退出码判断通过。Ascend 950PR/DT 的 UB 地址空间不支持 initcheck，
此项必须单独记录为工具不支持，使用源码读写范围审查和受支持的 mem/race/sync 补充。
不要在检验不支持时增加无效清零或屏蔽其他地址空间的真实错误。
