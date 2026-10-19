# MlpMatmulAddFixpipe

## 产品支持情况

| 产品                             | 是否支持 |
| :------------------------------- | :------: |
| Atlas A2 系列产品 (ascend910b)   |    √     |
| Atlas A3 系列产品 (ascend910_93) |    √     |

## 功能说明

矩阵乘 + 加算子，`add` 融合在 fixpipe 上以原子累加方式写回：

```
y = a @ b + c
```

其中 `a` / `b` 按 `trans_a` / `trans_b` 决定是否转置。

## 参数说明

<table>
  <thead>
    <tr><th>参数名</th><th>输入/输出/属性</th><th>描述</th><th>数据类型</th><th>数据格式</th></tr>
  </thead>
  <tbody>
    <tr><td>a</td><td>输入</td><td>左矩阵，2D</td><td>FLOAT16 / BF16</td><td>ND</td></tr>
    <tr><td>b</td><td>输入</td><td>右矩阵，2D，dtype 与 a 一致</td><td>FLOAT16 / BF16</td><td>ND</td></tr>
    <tr><td>c</td><td>输入</td><td>加数，2D，与 y 同 dtype</td><td>FLOAT</td><td>ND</td></tr>
    <tr><td>trans_a</td><td>属性</td><td>是否转置 a</td><td>BOOL</td><td>-</td></tr>
    <tr><td>trans_b</td><td>属性</td><td>是否转置 b</td><td>BOOL</td><td>-</td></tr>
    <tr><td>aicore_num</td><td>属性</td><td>可用 cube 核数上限，≤0 表示使用全部</td><td>INT</td><td>-</td></tr>
    <tr><td>y</td><td>输出</td><td><code>[M, N]</code></td><td>FLOAT</td><td>ND</td></tr>
  </tbody>
</table>

## 约束说明

- `a`、`b`、`c` 均须为 2D；`c` 形状须与 `[M, N]` 一致。
- `a`、`b` 为 fp16 或 bf16 且 dtype 一致；`c` 的 dtype 仅支持 fp32（FLOAT），`y` 与 `c` 同 dtype。
- fixpipe 通过原子累加把 MM 结果加到 `y` 上，调用前 `y` 需预置为 `c`。
- stride ≤ 65535。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_matmul_add_fixpipe.cpp](./examples/test_aclnn_mlp_matmul_add_fixpipe.cpp)

本算子通过算子 IR / 自定义算子工程方式调用。shape/dtype 推导用例见
[tests/ut/op_host](./tests/ut/op_host)。该算子为 fixpipe 原子累加融合的 MIX 流水，x86 CPU 仿真
无法完整建模，未提供 kernel UT。

## 编译与部署

```bash
cd /home/bailiang/ops-nn
# 真实 kernel 二进制编译
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_matmul_add_fixpipe -j8
# 完整包编译
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_matmul_add_fixpipe -j8
# host(tiling/infershape) UT
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_matmul_add_fixpipe -j8
```

## 贡献说明

本算子由内部仓 `mlp_matmul` 集合拆分迁移而来，迁移过程与适配说明见
[MIGRATION_REPORT.md](./MIGRATION_REPORT.md)。
