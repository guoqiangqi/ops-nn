# MaxPool2dWithMaskBackward

根据配套 MaxPool2dWithMask 前向记录的 argmax，将 gradOutput 累加到 gradInput。
对于每个通道，indices 的有效前缀由连续的小端 INT32 位置组成，位置为 `ih * Wi + iw`；
indices 的张量类型为 INT8。输出按 gradOutput 的行优先顺序使用 FP32 累加，最后转换到输入类型。

## 接口和参数

提供两阶段接口 `aclnnMaxPool2dWithMaskBackwardGetWorkspaceSize` 和
`aclnnMaxPool2dWithMaskBackward`。参数顺序见 [公共头文件](op_host/op_api/aclnn_max_pool2d_with_mask_backward.h)。

- self、gradOutput、gradInput 为四维逻辑 NCHW，支持 FP32、FP16；A2 另支持 BF16。
- gradInput 的 shape 和类型与 self 相同；gradOutput 的空间尺寸必须符合池化参数。
- kernelSize、padding、dilation 支持长度 1 或 2；stride 支持长度 0、1 或 2，空列表表示采用 kernelSize。
- kernelSize、stride 必须为正；dilation 仅支持 1；padding 必须介于 0 和对应 kernelSize 之间。
- indices shape 必须为 `[N, C, Kh*Kw, (ceil(Ho*Wo/16)+1)*32]`，总字节数必须容纳 `4*N*C*Ho*Wo` 个有效索引字节。
- 全 padding 窗口和容量不足的索引容器返回参数错误。K=1 在容量足够时按相同协议处理。
- 非连续输入由接口转换为连续布局，非连续输出通过 ViewCopy 回写。索引内容必须由配套前向按上述协议生成。

实现按输出分块分配到多个核，各核独立累加，并只读取可能贡献梯度的输出行。
索引比较限制在当前输出块内，不以输入数据作为写入地址。固定累加顺序同时适用于确定性开关的两种模式。

## 构建和运行

加载 CANN 9.1.0 环境后，通过仓库标准入口构建：

```bash
bash build.sh --pkg --experimental --ops=max_pool2d_with_mask_backward --soc=ascend910b --vendor_name=maxpool_nn -j8
# 310P 将 soc 改为 ascend310p。
```

将生成的安装包安装到指定目录，再加载该目录下的 `vendors/task52_nn/bin/set_env.bash`。
安装后运行标准示例：

```bash
bash build.sh --run_example max_pool2d_with_mask_backward eager cust --experimental --vendor_name=maxpool_nn --soc=ascend910b
```

示例核对自定义库来源及重叠窗口的正负梯度累加。
当前实现仍处于开发和性能优化阶段，标准示例通过不能替代完整功能及性能验收。
