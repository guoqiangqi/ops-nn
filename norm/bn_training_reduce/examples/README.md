# BNTrainingReduce 样例

## 构建与运行

加载目标 CANN 的 `set_env.sh` 并安装对应算子包；自定义包还需加载其
`vendors/<vendor>/bin/set_env.bash`。在 ops-nn 仓库根目录运行：

```bash
# ACLNN 样例；自定义包 vendor 名以实际安装为准。
bash build.sh --run_example bn_training_reduce eager cust --vendor_name=custom --soc=ascend950

# GEIR 样例：构建并运行无参数的最小路由用例。
bash build.sh --run_example bn_training_reduce graph --soc=ascend950

# 使用生成的 GEIR 程序运行用例清单。
./build/test_geir_bn_training_reduce --test norm/bn_training_reduce/examples/geir_cases.tsv
```

`--case <id> <manifest>` 只运行指定用例，`--route` 运行最小路由用例。
执行、输出元数据或数值检查失败时返回非零退出码。

## GEIR 用例清单

`geir_cases.tsv` 包含15条用例，覆盖三种输入类型、NCHW/NHWC/NCDHW、
NCHW 2/3维、空 Tensor，以及同图多次执行时改变 shape/rank。

清单使用制表符分隔，跳过空行和以 `#` 开头的注释行。表头为以下11列：

`id category mode capabilities dtype input_format graph_shape feed_shapes pattern expectation acceptance`

- `dtype`：F16、BF16、F32。
- `graph_shape`：使用 `-1` 表示未知维，`UNKNOWN_RANK` 表示未知秩。
- `feed_shapes`：具体输入 shape，多个 shape 以分号分隔，复用同一 graph id。
- `pattern`：输入构造方式，如 finite、zero、nan、posinf、posneginf。
- 正向用例使用 `expectation=oracle`、`acceptance=accept`。

有限值采用 `atol=rtol=1e-4` 比较；NaN/Inf 检查对应位置。
C=0 时输出为空 Tensor；C>0 且归约集合为空时输出为 shape [C] 的全零 Tensor。
