# LogSigmoidBackward

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |

## 功能说明

- 算子功能：计算 `aclnnLogSigmoid` 对输入 `self` 的反向梯度 `gradInput`。
- 目录 `experimental/activation/logsigmoid_grad` 对外导出 `aclnnLogSigmoidBackward` 两段式 ACLNN 接口。
- `op_host/op_api/aclnn_log_sigmoid_backward.cpp` 是对外 ACLNN 接口入口。
- `op_host/op_api/logsigmoid_grad.h` 和 `op_host/op_api/logsigmoid_grad.cpp` 提供内部 host 侧辅助封装。

计算公式：

```text
t = exp(-abs(self))
s = 1,           if self < 0
s = t,           if self >= 0
gradInput = gradOutput * s / (1 + t)
```

## 调用方式

| 调用方式 | 是否支持 |
| :------- | :------: |
| ACLNN 调用 | 是 |

## ACLNN 接口

### 函数原型

```cpp
aclnnStatus aclnnLogSigmoidBackwardGetWorkspaceSize(
    const aclTensor *gradOutput,
    const aclTensor *self,
    const aclTensor *buffer,
    aclTensor *gradInput,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnLogSigmoidBackward(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream);
```

详细参数和返回值说明见 [docs/aclnnLogSigmoidBackward.md](docs/aclnnLogSigmoidBackward.md)。

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| :--- | :---: | :--- | :--- | :--- |
| `gradOutput` | 输入 | 上游梯度 | `float16`/`float32`/条件支持 `bfloat16` | `ND` |
| `self` | 输入 | 前向输入 | `float16`/`float32`/条件支持 `bfloat16` | `ND` |
| `buffer` | 输入 | 保留入参，当前仅透传到 kernel | 建议与 `self` 保持一致 | `ND` |
| `gradInput` | 输出 | `self` 的反向梯度 | 与 `gradOutput`/`self` 相同 | `ND` |

## 约束说明

- `gradOutput`、`self`、`gradInput` 的 `dtype` 必须完全一致。
- `gradOutput`、`self`、`gradInput` 的 `shape` 必须完全一致，支持标量、空 Tensor 和 1 到 8 维 Tensor。
- `buffer` 当前在 ACLNN 首段仅要求非空；为了兼容后续实现演进，建议传入与 `self` 同 dtype、同 shape 的 Tensor。
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> 额外支持 `bfloat16`。

## 当前实现要点

- `float16` 与 `bfloat16` 路径在 kernel 内先升精度到 `float32` 计算，再 cast 回输出 dtype。
- 输入 `gradOutput`、`self`、`buffer` 在 host 侧先做 `Contiguous`，输出通过 `ViewCopy` 写回，支持非连续输出。
- host tiling 与 AscendC kernel 保持同一套切核和 UB 分块策略，不改动已验证实现的数学公式和流水。

## 目录说明

| 路径 | 说明 |
| :--- | :--- |
| [examples/test_aclnn_logsigmoid_grad.cpp](examples/test_aclnn_logsigmoid_grad.cpp) | `aclnnLogSigmoidBackward` 两段式调用示例。 |
| [examples/run.sh](examples/run.sh) | 编译并运行 example 的脚本。 |
| [docs/aclnnLogSigmoidBackward.md](docs/aclnnLogSigmoidBackward.md) | `aclnnLogSigmoidBackward` 接口文档。 |
| [tests/ut/op_host/op_api/test_aclnn_log_sigmoid_backward.cpp](tests/ut/op_host/op_api/test_aclnn_log_sigmoid_backward.cpp) | `op_api` 单元测试。 |
| [tests/st/all_aclnnLogSigmoidBackward.json](tests/st/all_aclnnLogSigmoidBackward.json) | 适用于 ATK 的小规模标准化测试集。 |
| [tests/st/executor_aclnnLogSigmoidBackward.py](tests/st/executor_aclnnLogSigmoidBackward.py) | ATK CPU benchmark 执行器。 |

## Example 运行

先确保 custom run 包已经安装，并加载 CANN 环境：

```bash
source ${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/set_env.sh
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/opp/vendors/custom_nn/op_api/lib:${LD_LIBRARY_PATH}
cd <ops-repo>/experimental/activation/logsigmoid_grad/examples
bash run.sh
```

## Tests 运行

### 1. op_api 单元测试

```bash
source ${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/set_env.sh
cd <ops-repo>
bash build.sh --experimental --ops=logsigmoid_grad -u --opapi -j8 -O2 2>&1 | tail -n 20
```

### 2. ATK 小规模标准化测试

```bash
export ATK_BIND_CPU_TYPE=2
source ${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/set_env.sh
source <python-venv>/bin/activate
cd <testcase-repo>
atk node --backend npu --devices <device-id> \
  node --backend cpu task --task accuracy \
  -c <ops-repo>/experimental/activation/logsigmoid_grad/tests/st/all_aclnnLogSigmoidBackward.json \
  -p <ops-repo>/experimental/activation/logsigmoid_grad/tests/st/executor_aclnnLogSigmoidBackward.py
```
