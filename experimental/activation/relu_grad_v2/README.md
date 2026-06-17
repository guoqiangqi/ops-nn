# ReluGradV2

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A2 训练系列产品</term> | √ |


## 功能说明

- 算子功能：执行 ReLU 反向梯度计算。计算表达式实现的核心数学表达式为 y = gradients * mask（逐元素计算，mask=1 保留 gradients，mask=0 置 0）

- 目录 `experimental/activation/relu_grad_v2` 对外导出 `aclnnReluGradV2` 两段式 ACLNN 接口。


## 调用方式

| 调用方式 | 是否支持 |
| :------- | :------: |
| ACLNN 调用 | 是 |

## ACLNN 接口

### 函数原型

当前 experimental ReluGradV2 提供两段式 ACLNN 接口：

```cpp
aclnnStatus aclnnReluGradV2GetWorkspaceSize(
    const aclTensor *gradients,
    const aclTensor *mask,
    aclTensor *backprops,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnReluGradV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream);
```

详细参数和返回值说明见 [docs/aclnnReluGradV2.md](docs/aclnnReluGradV2.md)。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1393px"><colgroup>
<col style="width: 171px">
<col style="width: 115px">
<col style="width: 260px">
<col style="width: 220px">
<col style="width: 200px">
<col style="width: 104px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>gradients</td>
    <td>输入</td>
    <td>输入张量，为 ReLU 反向传播的上游梯度，是反向梯度计算的原始数据源</td>
    <td>float16/float32/int32/int8/uint8/bfloat16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>mask</td>
    <td>输入</td>
    <td>ReLU 正向计算生成的掩码张量，标记输入元素正向激活时保留（1）/ 置 0（0）的位置</td>
    <td>uint8</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>backprops</td>
    <td>输出</td>
    <td>ReLU 反向传播的最终梯度结果，由 gradients 和 mask 逐元素条件选择计算得到</td>
    <td>float16/float32/int32/int8/uint8/bfloat16</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

## 约束说明

- `gradients`和 `backprops` 的 dtype 必须完全一致。
- `gradients`和 `backprops` 的 shape 必须完全一致。
- 输入仅支持 `FLOAT`、`FLOAT16`、`BFLOAT16`、`INT8`、`UINT8`、`INT32`。


## 目录说明

| 路径 | 说明 |
| :--- | :--- |
| [examples/test_aclnn_relu_grad_v2.cpp](examples/test_aclnn_relu_grad_v2.cpp) | `aclnnReluGradV2` 两段式调用示例。 |
| [examples/run.sh](examples/run.sh) | 编译并运行 example 的脚本。 |
| [docs/aclnnReluGradV2.md](docs/aclnnReluGradV2.md) | `aclnnReluGradV2` 接口文档。 |


## Example 运行

先确保 custom run 包已经安装，并加载 CANN 环境：

```bash
source /usr/local/Ascend/cann/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize_nn/op_api/lib:${LD_LIBRARY_PATH}
cd <ops-nn-repo>/experimental/activation/relu_grad_v2/examples
bash run.sh
```

## Tests 运行

### 1. op_api 单元测试

```bash
source /usr/local/Ascend/cann/set_env.sh
cd <ops-nn-repo>
bash build.sh --experimental --ops=relu_grad_v2 -u --opapi -j8 -O2
```


