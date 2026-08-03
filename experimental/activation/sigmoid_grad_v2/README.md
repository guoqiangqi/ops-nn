# SigmoidGradV2

## 功能说明

`SigmoidGradV2` 根据 Sigmoid 前向输出 `y` 和上游梯度 `dy`，逐元素计算输入梯度：

$$
dx = dy \cdot y \cdot (1-y)
$$

V2 在原 `SigmoidGradCustom` 功能实现基础上按 ops-nn 9.0.0 交付格式拆分 Host、Kernel、TilingData、TilingKey 与 UT，并增加：

- FP32、FP16、BF16 独立 TilingKey 编译分发；
- BF16 输入升格为 FP32 计算后以 RNE 模式写回；
- 基于 UB 容量的 tile 长度计算和多核负载均衡；
- 使用 `DataCopyPad` 搬运尾块，支持元素数非 32 字节对齐的 Tensor；
- Host 侧 shape、dtype 和平台资源校验。

## 参数说明

| 参数 | 输入/输出 | 含义 | 数据类型 | 格式 |
|---|---|---|---|---|
| `y` | 输入 | Sigmoid 前向输出 | FLOAT、FLOAT16、BFLOAT16 | ND |
| `dy` | 输入 | 上游梯度，shape 与 dtype 必须和 `y` 相同 | FLOAT、FLOAT16、BFLOAT16 | ND |
| `dx` | 输出 | 输入梯度，shape 与 dtype 与 `y` 相同 | FLOAT、FLOAT16、BFLOAT16 | ND |

## 工程结构

```text
activation/sigmoid_grad_v2
├── op_host
│   ├── op_api
│   │   ├── aclnn_sigmoid_grad_v2.cpp
│   │   ├── aclnn_sigmoid_grad_v2.h
│   │   ├── sigmoid_grad_v2.cpp
│   │   └── sigmoid_grad_v2.h
│   ├── sigmoid_grad_v2_def.cpp
│   ├── sigmoid_grad_v2_infershape.cpp
│   ├── sigmoid_grad_v2_tiling.cpp
│   └── CMakeLists.txt
├── op_kernel
│   ├── sigmoid_grad_v2.cpp
│   ├── sigmoid_grad_v2.h
│   ├── sigmoid_grad_v2_tiling_data.h
│   └── sigmoid_grad_v2_tiling_key.h
├── CMakeLists.txt
├── README.md
└── tests
    └── ut
        ├── op_host
        └── op_kernel
```

## Tiling 策略

Host 侧先按 dtype 计算 UB 占用。FP32/FP16 路径包含 `y`、`dy`、`dx` 三个双缓冲队列；BF16 路径额外包含三个 FP32 临时缓冲区。tile 长度按 256 字节向下对齐，然后以 32 字节 block 为单位在可用 AIV 核间均衡分配。

`SigmoidGradV2TilingData::totalDataNum` 保存真实元素数。最后一个核将计划长度裁剪为真实长度，Kernel 使用 `DataCopyPad` 对 UB 尾部补零，并只向 GM 写回有效字节。

## ops-nn 9.0.0 接入

新贡献算子应按 SIG 分配路径放入 9.0.0 源码树，通常为：

```text
experimental/activation/sigmoid_grad_v2
```

本交付件已按 9.0.0 接口适配：

- InferShape 使用独立的 `IMPL_OP_INFERSHAPE` 注册；
- TilingData 使用 9.0.0 UT 可直接按 `int64_t` 检查的 64 位字段；
- UT 使用 9.0.0 的 `TilingContextPara` 构造参数和 ICPU Kernel 测试接口；
- Kernel UT 仅使用 9.0.0 自带的 ICPU 测试接口，不依赖仓外数据辅助模块；
- 当前 AI Core 配置目标为 Atlas A2 的 `ascend910b`。

## 测试

Host UT 覆盖 FP32/FP16 TilingKey、TilingData 以及 shape 不一致的失败分支；Kernel UT 覆盖 FP32、FP16、BF16 和非对齐 shape `(5, 11, 149)`。

将目录复制到 ops-nn 9.0.0 的 `experimental/activation` 后执行：

```bash
pip3 install -r tests/requirements.txt
bash build.sh -u --experimental --ophost --ops=sigmoid_grad_v2 --soc=ascend910b
bash build.sh -u --experimental --opkernel --ops=sigmoid_grad_v2 --soc=ascend910b
bash build.sh --pkg --experimental --soc=ascend910b --ops=sigmoid_grad_v2 -j16
```
