# MlpMatmulSplitk

## 产品支持情况

| 产品                             | 是否支持 |
| :------------------------------- | :------: |
| Atlas A2 系列产品 (ascend910b)   |    √     |
| Atlas A3 系列产品 (ascend910_93) |    √     |

## 功能说明

fp32 输入按 K 轴切分累加的矩阵乘算子：按 `blockM` 分核，K 方向按 1024 切分逐块原子累加：

```
output = input @ weight
```

其中 `input` / `weight` 按 `isTransA` / `isTransB` 决定是否转置。

## 参数说明

<table>
  <thead>
    <tr><th>参数名</th><th>输入/输出/属性</th><th>描述</th><th>数据类型</th><th>数据格式</th></tr>
  </thead>
  <tbody>
    <tr><td>input</td><td>输入</td><td>左矩阵，2D</td><td>FLOAT</td><td>ND</td></tr>
    <tr><td>weight</td><td>输入</td><td>右矩阵，2D</td><td>FLOAT</td><td>ND</td></tr>
    <tr><td>isTransA</td><td>属性</td><td>是否转置 input</td><td>BOOL</td><td>-</td></tr>
    <tr><td>isTransB</td><td>属性</td><td>是否转置 weight</td><td>BOOL</td><td>-</td></tr>
    <tr><td>aicore_num</td><td>属性</td><td>可用 cube 核数上限，≤0 表示使用全部</td><td>INT</td><td>-</td></tr>
    <tr><td>output</td><td>输出</td><td><code>[M, N]</code></td><td>FLOAT</td><td>ND</td></tr>
  </tbody>
</table>

## 约束说明

- 仅支持 fp32；`input`、`weight` 均须为 2D。
- `K` 为 1024 的整数倍（按 1024 切分 K 轴累加）。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_matmul_splitk.cpp](./examples/test_aclnn_mlp_matmul_splitk.cpp)

本算子通过算子 IR / 自定义算子工程方式调用。CPU 仿真功能用例见
[tests/ut/op_kernel/arch22](./tests/ut/op_kernel/arch22)，shape/dtype 推导用例见
[tests/ut/op_host](./tests/ut/op_host)。

## 编译与部署

```bash
cd /home/bailiang/ops-nn
# 真实 kernel 二进制编译
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_matmul_splitk -j8
# 完整包编译
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_matmul_splitk -j8
# host(tiling/infershape) UT
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_matmul_splitk -j8
# kernel 功能 UT（x86 CPU 仿真）
bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_matmul_splitk -j8
```

## 贡献说明

本算子由内部仓 `mlp_matmul` 集合拆分迁移而来，迁移过程与适配说明见
[MIGRATION_REPORT.md](./MIGRATION_REPORT.md)。
