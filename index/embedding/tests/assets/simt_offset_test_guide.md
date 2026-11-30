# Embedding SIMT offset 回归

`generate_simt_offset_cases.py` 生成 676 条 ACLNN 用例，写入
`tests/st/arch35/ttk_aclnn_embedding_simt_offset.csv`。生成 shape 的随机种子固定，
输入数据种子由 TTK 的 `--seed` 控制。

覆盖范围：

- 11 种 weight dtype，分别搭配 int32、int64 indices。
- weight offset 0～7、大于 8 的随机 offset，以及连续输出 offset 1～7。
- 行宽 1、3、7、31、129，SIMT/GatherV2 分流阈值两侧，以及多核尾块。
- 标量、一维、二维、三维 indices；view shape 与 storage shape 不同。
- weight 行间隔、转置、indices 间隔、两个输入同时非连续、非连续输出。
- 索引取值包含首行和末行；与 CPU golden 进行精确比较。

先按仓库构建流程编译、安装当前 Embedding 自定义算子包，再运行 TTK。
`CANN_ROOT` 指向基础包，`VENDOR_ROOT` 指向当前自定义包的 vendor 目录，
`OPS_NN_ROOT`、`TTK_ROOT` 分别指向两个仓库。使用准备好 TTK 依赖的 Python 环境。

```bash
python3 "$OPS_NN_ROOT/index/embedding/tests/assets/generate_simt_offset_cases.py"
source "$CANN_ROOT/set_env.sh"
export ASCEND_CUSTOM_PATH="$CANN_ROOT"
export ASCEND_CUSTOM_OPP_PATH="$VENDOR_ROOT"
export TTK_OP_API_HEADER_PATH="$OPS_NN_ROOT/index/embedding/op_api"
export TTK_OP_API_SO_PATH="$VENDOR_ROOT/op_api/lib/libcust_opapi.so"
cd "$TTK_ROOT"
python3 -m ttk aclnn \
    -i "$OPS_NN_ROOT/index/embedding/tests/st/arch35/ttk_aclnn_embedding_simt_offset.csv" \
    --plugin "$OPS_NN_ROOT/index/embedding/tests/assets/golden.py" \
    --devices=5 --pc=1 --seed=16514 --run=3 --compare=binary \
    --warmup=false --task-prof=false -o embedding_simt_offset_result.csv
```

`--devices` 按实际可用设备调整。`--task-prof=false` 仍执行真实 NPU 算子。
再次使用 `--seed=16204` 可改变输入数据；原有 `ttk_aclnn_embedding_st.csv` 也应回归。

本次上板发现旧基础包的 `CreateView` 未将 ACL view offset 写入 TensorV2，
因此 API 显式同步该字段，保证 tiling 的位宽选择能读取真实 offset。
连续输出若未按 8 字节对齐，则保留内部对齐结果并通过设备内存复制写回，
避免 ViewCopy 在 tiling 后将结果直接映射到非对齐输出地址。
这种输出会增加一次设备内存复制与内部结果缓冲区；性能应按实际业务单独评估。
