# FusedDenseGelu

## 产品支持情况

<table style="table-layout: fixed; width: 1000px">
  <colgroup>
    <col style="width: 600px">
    <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>产品</th>
      <th>是否支持</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><term>Atlas A2 训练系列产品 / Atlas A2 推理系列产品（Ascend 910B）</term></td>
      <td>√</td>
    </tr>
    <tr>
      <td><term>Atlas A3 训练系列产品 / Atlas A3 推理系列产品</term></td>
      <td>未验证</td>
    </tr>
    <tr>
      <td><term>Ascend 950PR / Ascend 950DT</term></td>
      <td>未验证</td>
    </tr>
  </tbody>
</table>

## 功能说明

- 算子功能：实现 Dense 与 GELU 的组合计算，主要用于 Transformer 类模型中的线性层后接 GELU 激活场景。
- 计算公式：

  $$
  y = GELU(x1 @ x2 + bias)
  $$

- 当前支持的 GELU 模式：
  - `gelu_tanh`
  - `gelu_erf`


## 参数说明

<table style="table-layout: fixed; width: 1550px">
  <colgroup>
    <col style="width: 170px">
    <col style="width: 120px">
    <col style="width: 300px">
    <col style="width: 360px">
    <col style="width: 220px">
    <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>输入</td>
      <td>公式中的左矩阵输入。</td>
      <td>
        <ul>
          <li>形状通常为 <code>[M, K]</code>。</li>
          <li>数据类型需要与 x2 保持一致。</li>
        </ul>
      </td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>公式中的右矩阵输入。</td>
      <td>
        <ul>
          <li>形状通常为 <code>[K, N]</code>。</li>
          <li>数据类型需要与 x1 保持一致。</li>
        </ul>
      </td>
      <td>与 x1 保持一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>输入</td>
      <td>公式中的偏置输入。</td>
      <td>
        <ul>
          <li>可选输入。</li>
          <li>存在 bias 时，形状通常为 <code>[N]</code>。</li>
          <li>无 bias 时可传入空指针。</li>
        </ul>
      </td>
      <td>与输出类型兼容</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x3</td>
      <td>输入</td>
      <td>预留输入。</td>
      <td>
        <ul>
          <li>当前 FusedDenseGelu 实现中不使用。</li>
          <li>调用时可传入空指针。</li>
        </ul>
      </td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fusedOpType</td>
      <td>输入</td>
      <td>GELU 模式。</td>
      <td>
        <ul>
          <li>当前支持 <code>"gelu_tanh"</code> 和 <code>"gelu_erf"</code>。</li>
          <li>传入其他取值会返回参数错误。</li>
        </ul>
      </td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cubeMathType</td>
      <td>输入</td>
      <td>MatMul 计算模式参数。</td>
      <td>
        <ul>
          <li>当前常用取值为 <code>0</code>。</li>
          <li>非法取值会返回参数错误。</li>
        </ul>
      </td>
      <td>INT8</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的输出 y。</td>
      <td>
        <ul>
          <li>形状通常为 <code>[M, N]</code>。</li>
          <li>数据类型与 x1、x2 推导后的结果一致。</li>
        </ul>
      </td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 当前 `fusedOpType` 仅支持 `"gelu_tanh"` 和 `"gelu_erf"`。
- `x1` 与 `x2` 的数据类型需要保持一致。
- 当前主要验证数据类型为 `FLOAT16`。
- 当使用 bias 时，bias 形状需要能与矩阵乘输出 `[M, N]` 正确广播，常见形状为 `[N]`。
- 当前 `x3` 为预留参数，在 FusedDenseGelu 中不参与计算。
- 当前实现为 ACLNN 组合实现，不是单个融合 AICore kernel。

## 调用说明

<table style="table-layout: fixed; width: 1100px">
  <colgroup>
    <col style="width: 200px">
    <col style="width: 360px">
    <col style="width: 540px">
  </colgroup>
  <thead>
    <tr>
      <th>调用方式</th>
      <th>接口</th>
      <th>说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>aclnn 接口</td>
      <td><code>aclnnFusedDenseGelu</code></td>
      <td>通用 FusedDenseGelu 调用入口，支持通过 <code>fusedOpType</code> 指定 <code>gelu_tanh</code> 或 <code>gelu_erf</code>。</td>
    </tr>
    <tr>
      <td>MindSpore 自定义算子入口</td>
      <td><code>aclnnFusedDenseGeluTanh</code></td>
      <td>用于 MindSpore <code>ops.Custom</code> 场景，内部固定 <code>fusedOpType = gelu_tanh</code>、<code>cubeMathType = 0</code>、<code>x3 = nullptr</code>。</td>
    </tr>
  </tbody>
</table>

### aclnnFusedDenseGelu

第一段接口用于计算 workspace 大小并创建 executor：

```cpp
aclnnStatus aclnnFusedDenseGeluGetWorkspaceSize(
    const aclTensor* x1,
    const aclTensor* x2,
    const aclTensor* bias,
    const aclTensor* x3,
    const char* fusedOpType,
    int8_t cubeMathType,
    const aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

第二段接口用于执行计算：

```cpp
aclnnStatus aclnnFusedDenseGelu(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### aclnnFusedDenseGeluTanh

为了适配 MindSpore `ops.Custom` 场景，额外提供固定 `gelu_tanh` 的入口。

第一段接口：

```cpp
aclnnStatus aclnnFusedDenseGeluTanhGetWorkspaceSize(
    const aclTensor* x1,
    const aclTensor* x2,
    const aclTensor* bias,
    const aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

第二段接口：

```cpp
aclnnStatus aclnnFusedDenseGeluTanh(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

该接口内部固定：

```text
fusedOpType = gelu_tanh
cubeMathType = 0
x3 = nullptr
```

## 编译说明

在 `ops-nn` 根目录下执行：

```bash
bash build.sh --pkg --soc=ascend910b --ops=fused_dense_gelu
```

编译成功后，安装包生成在 `build_out` 目录。

## 安装说明

安装自定义算子包：

```bash
chmod +x build_out/cann-ops-nn-custom-linux.aarch64.run
./build_out/cann-ops-nn-custom-linux.aarch64.run --install-path=/path/to/Ascend/cann/opp
```

安装后配置环境变量：

```bash
source /path/to/Ascend/cann/set_env.sh
source /path/to/Ascend/cann/opp/vendors/custom_nn/bin/set_env.bash
```

## UT 测试

在 `ops-nn` 根目录下执行：

```bash
bash build.sh -u --ops=fused_dense_gelu
```

当前 UT 覆盖：

- invalid cubeMathType；
- invalid fusedOpType；
- invalid dtype mismatch；
- invalid output dtype；
- gelu_tanh，无 bias；
- gelu_tanh，有 bias；
- gelu_erf，无 bias；
- gelu_erf，有 bias；
- aclnnFusedDenseGeluTanh MindSpore 专用入口。