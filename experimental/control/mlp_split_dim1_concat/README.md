# MlpSplitDim1Concat

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |    ×    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：将输入张量沿 `dim1` 按 `splitNum` 均分，再把切分出的 `splitNum` 个张量沿 `dim0` 拼接。
  其语义等价于 `torch.cat(torch.split(input, input.shape[1] // splitNum, dim=1), dim=0)`。

- 计算公式：

  记输入 `input` 形状为 $[R, C]$，属性 `splitNum = N`（且 $C \% N = 0$），则：

  1. 沿 dim1 切分：$C_{out} = C / N$，得到 $N$ 个形状为 $[R, C_{out}]$ 的子张量；
  2. 沿 dim0 拼接：输出形状为 $[R \times N, C_{out}]$，且

     $$
     out[j \cdot R + i][k] = input[i][j \cdot C_{out} + k], \quad 0 \le j < N,\ 0 \le i < R,\ 0 \le k < C_{out}
     $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 970px"><colgroup>
  <col style="width: 181px">
  <col style="width: 144px">
  <col style="width: 273px">
  <col style="width: 256px">
  <col style="width: 116px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>input</td>
      <td>输入</td>
      <td>待切分拼接的二维张量，形状 [R, C]。</td>
      <td>BF16、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>切分拼接结果，形状 [R * splitNum, C / splitNum]。</td>
      <td>BF16、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>splitNum</td>
      <td>属性</td>
      <td>沿 dim1 切分的份数，取值必须为 2、4 或 8。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>splitDim</td>
      <td>属性</td>
      <td>切分维度，本算子固定为 1。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- `input` 必须为二维张量，且第二维可被 `splitNum` 整除。
- `splitNum` 仅支持 2、4、8；`splitDim` 必须为 1。
- `input` 的 dtype 仅支持 BF16/FLOAT16，输出 dtype 与输入一致。
- 输出列数 `C / splitNum` 必须对齐到 32 字节（即 2 字节类型下为 16 的整数倍）。
- `input` 的列数不能超过单次 UB 可容纳的上限（180KB / 2B = 92160）。
- `out` 的 shape 需满足输出推导 `[R * splitNum, C / splitNum]`。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_split_dim1_concat.cpp](./examples/test_aclnn_mlp_split_dim1_concat.cpp)

请参考 [kernel UT](./tests/ut/op_kernel/test_mlp_split_dim1_concat.cpp) 与
[infershape UT](./tests/ut/op_host/test_mlp_split_dim1_concat_infershape.cpp) 中的调用方式。

## 编译与部署

```bash
cd /home/bailiang/ops-nn
# 真实 kernel 二进制编译
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_split_dim1_concat -j8
# 完整包编译
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_split_dim1_concat -j8
# kernel 功能 UT（ICPU 仿真）
bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_split_dim1_concat -j8
# host（shape/dtype 推导）UT
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_split_dim1_concat -j8
```

## 贡献说明

本算子由内部仓 `mt_ops_all/training/mlp_split_concat` 迁移而来，迁移细节见 [MIGRATION_REPORT.md](./MIGRATION_REPORT.md)。
欢迎通过 Issue / PR 反馈问题与建议。
