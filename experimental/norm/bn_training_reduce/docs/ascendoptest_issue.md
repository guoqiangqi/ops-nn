# AscendOpTest 测试问题报告

## 问题现象
在使用 `ascendoptest` 进行 `BnTrainingReduce` 算子端到端精度测试时，算子编译生成的可执行文件能够成功运行并生成数据，但是发现除了在极个别 index 处（如 `index: [1]`）产生有效计算值外，其余大部分输出全是 `0.0`。
实际输出与 Numpy 计算出的 Golden data 不一致，无法通过精度比对。

## 测试环境和执行命令
```bash
python3.11 run_test.py -c /mnt/workspace/gitCode/shishanna/ops-nn/experimental/norm/bn_training_reduce/tests/st/testcase.json -i /mnt/workspace/gitCode/shishanna/ops-nn/experimental/norm/bn_training_reduce/tests/ir_json/BnTrainingReduce.json -a bn_training_reduce_test --build --op-path /home/developer/Ascend/cann-8.5.0/opp/vendors/custom_nn/op_api
```

## 测试用例描述
采用的是 ND shape 为 `[2, 16, 64, 64]`，数据类型 `float32`。
输入数据非全0格式（`np.mean` 约为 `0.5`），期望执行 Reduce `(0,2,3)` 操作。

## 异常数据示例
sum 结果前 10 个数据：
```
index: [0]  real output value: [0.] expected value: [4121.463]
index: [1]  real output value: [32802.344] expected value: [4086.1143]
index: [2]  real output value: [0.] expected value: [4113.508]
index: [3]  real output value: [0.] expected value: [4036.1416]
...
```

squareSum 结果前 10 个数据：
```
index: [0]  real output value: [0.] expected value: [2755.088]
index: [1]  real output value: [21884.809] expected value: [2720.081]
index: [2]  real output value: [0.] expected value: [2748.447]
index: [3]  real output value: [0.] expected value: [2674.9294]
...
```

## 初步排查结论
自动生成的 aclnn C++ 接口 (`aclnn_bn_training_reduce.cpp`) 参数映射正常，无 `loop::` 调用遗漏。调用 `aclnnBnTrainingReduceGetWorkspaceSize` 和 `aclnnBnTrainingReduce` 不会报错。因此推测属于**算子 kernel 层面的实现/Tiling 问题**，导致计算过程中结果未正确写回 global memory，或者只在某几个 core/data block 被正确计算。
需算子开发同学介入排查 `bn_training_reduce` 算子内核与泛型 Tiling 逻辑。

