# BNTrainingReduce 样例

## 接口范围

- ACLNN：`aclnnBatchNormReduce`，输入 NCHW 4维，输出 ND `[C]`。
- GE/Kernel：NCHW 2～4维、NHWC 4维、NCDHW 5维；保留C轴、归约其余轴。
- C=0 时输出为空；C>0 且归约集合为空时输出C个精确零。

## 构建与运行

先加载目标 CANN 的 `set_env.sh` 并安装同版本 BNTrainingReduce 算子包。
自定义包还需加载其 `vendors/<vendor>/bin/set_env.bash`。在 ops-nn 仓库根目录运行：

```bash
# ACLNN 样例沿用仓库构建入口；已安装的自定义包 vendor 名为 custom。
bash build.sh --run_example bn_training_reduce eager cust --vendor_name=custom --soc=ascend950

# GEIR 样例提供独立 CMake 目标。
cmake -S norm/bn_training_reduce/examples -B build/bn_training_reduce_examples
cmake --build build/bn_training_reduce_examples --parallel
./build/bn_training_reduce_examples/test_geir_bn_training_reduce --test norm/bn_training_reduce/examples/geir_cases.tsv
```

CMake 从 `ASCEND_HOME_PATH` 或 `ASCEND_OPP_PATH` 选择 SDK，也可显式传入
`-DASCEND_PATH=/path/to/cann`。需要完整 SDK 的 GE、ACL、算子原型头文件及
`graph`、`ge_runner`、`graph_base`、`ascendcl`、`c_sec` 库。运行时应使用真实设备库，
不能仅凭链接 stub 成功判断设备执行通过。通用环境说明见
[算子调用指南](../../../docs/zh/invocation/quick_op_invocation.md)。

`--case <id> <manifest>` 只运行指定用例，`--route` 验证最小路由。
任一用例的执行、输出元数据或数值检查失败均返回非零退出码。

## GEIR 清单

`geir_cases.tsv` 使用制表符分隔，以 `#` 开头的行为注释，首个非空、非注释行为以下11列：

`id category mode capabilities dtype input_format graph_shape feed_shapes pattern expectation acceptance`

- `id` 唯一；`dtype` 为 F16、BF16、F32。
- `mode` 为 static、dynamic、unknown-rank 或 partition；动态图用 `-1` 未知维、
  `UNKNOWN_RANK` 未知秩，实际 feed 必须为非负具体 shape。
- `feed_shapes` 用分号分隔多个 feed；同一行的 feeds 复用同一 graph id。
- 正向用例 `expectation=oracle`、`acceptance=accept`；`pattern=finite` 为有限定点输入。
  也支持 zero、alternate、nan、posinf、posneginf、60000、1e20、partition。

清单覆盖三种输入类型、三种布局、NCHW 2/3维、空C、空归约和同图多shape。
它是样例回归集，不替代完整 ST、tilingKey 覆盖、sanitizer 或性能验收。
两个输出均检查 shape/dtype；有限值采用 `atol=rtol=1e-4`，NaN/Inf 逐点检查，
空归约要求精确零。GE 图输出描述符与输入格式一致；RunGraph 返回的一维 Host Tensor
也允许使用 ND 描述符。

## Golden 回归

CPU 环境安装 NumPy、PyTorch 后运行：

```bash
python3 -m unittest discover -s norm/bn_training_reduce/tests/assets -p 'test_bn_training_reduce_golden.py' -v
```

Kernel/GEIR Golden 接收 TTK 的布局元数据；ACLNN/Eager 参考保持 NCHW 4维约束。
这些 CPU 检查验证参考实现和绑定，不能替代 NPU 正确性或性能测试。
