# MlpMatmulBase

## 产品支持情况

| 产品                             | 是否支持 |
| :------------------------------- | :------: |
| Atlas A2 系列产品 (ascend910b)   |    √     |
| Atlas A3 系列产品 (ascend910_93) |    √     |

## 功能说明

基础矩阵乘算子，按 `trans_a` / `trans_b` 决定是否转置输入，输出可选 fp32 累加：

```
y = op(a) @ op(b)
```

其中 `op(x)` 表示按 `trans_*` 决定是否转置。

## 参数说明

<table>
  <thead>
    <tr><th>参数名</th><th>输入/输出/属性</th><th>描述</th><th>数据类型</th><th>数据格式</th></tr>
  </thead>
  <tbody>
    <tr><td>a</td><td>输入</td><td>左矩阵，2D</td><td>FLOAT16 / BF16 / FLOAT</td><td>ND</td></tr>
    <tr><td>b</td><td>输入</td><td>右矩阵，2D，dtype 与 a 一致</td><td>FLOAT16 / BF16 / FLOAT</td><td>ND</td></tr>
    <tr><td>trans_a</td><td>属性</td><td>是否转置 a</td><td>BOOL</td><td>-</td></tr>
    <tr><td>trans_b</td><td>属性</td><td>是否转置 b</td><td>BOOL</td><td>-</td></tr>
    <tr><td>aicore_num</td><td>属性</td><td>可用 cube 核数上限，≤0 表示使用全部</td><td>INT</td><td>-</td></tr>
    <tr><td>y</td><td>输出</td><td><code>[M, N]</code></td><td>FLOAT16 / BF16 / FLOAT</td><td>ND</td></tr>
  </tbody>
</table>

## 约束说明

- `a`、`b` 均须为 2D，且 dtype 一致；`K` 方向一致。
- `K` ≤ 65535（Ascend C Matmul stride 上限）。
- `y` 形状为 `[M, N]`，dtype 与 `a` 一致（fp16/bf16 输入可配 fp32 输出）。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_matmul_base.cpp](./examples/test_aclnn_mlp_matmul_base.cpp)

本算子通过算子 IR / 自定义算子工程方式调用。CPU 仿真功能用例见
[tests/ut/op_kernel/arch22](./tests/ut/op_kernel/arch22)，shape/dtype 推导用例见
[tests/ut/op_host](./tests/ut/op_host)。

## 编译与部署

```bash
cd /home/bailiang/ops-nn
# 真实 kernel 二进制编译
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_matmul_base -j8
# 完整包编译
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_matmul_base -j8
# host(tiling/infershape) UT
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_matmul_base -j8
# kernel 功能 UT（x86 CPU 仿真）
bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_matmul_base -j8
```

## 贡献说明

本算子由内部仓 `mlp_matmul` 集合拆分迁移而来，迁移过程与适配说明见
[MIGRATION_REPORT.md](./MIGRATION_REPORT.md)。
