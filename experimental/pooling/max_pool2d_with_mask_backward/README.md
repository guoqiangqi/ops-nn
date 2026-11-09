# MaxPool2dWithMaskBackward

根据配套 MaxPool2dWithMask 前向记录的 argmax，将 gradOutput 累加到 gradInput。
对于每个通道，indices 的有效前缀由连续的小端 INT32 位置组成，位置为 `ih * Wi + iw`；
indices 的张量类型为 INT8。输出按 gradOutput 的行优先顺序使用 FP32 累加，最后转换到输入类型。

## 接口和参数

提供两阶段接口 `aclnnMaxPool2dWithMaskBackwardGetWorkspaceSize` 和
`aclnnMaxPool2dWithMaskBackward`。参数顺序见 [公共头文件](op_host/op_api/aclnn_max_pool2d_with_mask_backward.h)。

- self、gradOutput、gradInput 为四维逻辑 NCHW，存储格式为 ND，支持非连续 strides 和 storage offset。A2 支持 FP32、FP16、BF16；310P 仅支持 FP32、FP16。输入不支持 NaN、-Inf。
- gradInput 的 shape 和类型与 self 相同；gradOutput 的空间尺寸必须符合池化参数。
- kernelSize、padding、dilation 支持长度 1 或 2；stride 支持长度 0、1 或 2，空列表表示采用 kernelSize。
- kernelSize、stride 必须为正；dilation 仅支持 1；padding 必须介于 0 和对应 kernelSize 之间。
- 有效索引按 `[N,C,Ho,Wo]` 顺序连续保存在整个 indices 的字节前缀中，不按 INT8 容器的通道跨度分隔。每个索引必须来自对应池化窗口的有效输入位置；前缀之后的容器字节不参与计算。
- indices shape 必须为 `[N, C, Kh*Kw, (ceil(Ho*Wo/16)+1)*32]`，总字节数必须容纳 `4*N*C*Ho*Wo` 个有效索引字节。
- 全 padding 窗口和容量不足的索引容器返回参数错误。K=1 在容量足够时按相同协议处理。
- 非连续输入由接口转换为连续布局，非连续输出通过 ViewCopy 回写。索引内容必须由配套前向按上述协议生成。

实现按输出分块分配到多个核，各核独立累加，并只读取可能贡献梯度的输出行。
各核独占输出区域；全局写回范围由形状和分块确定，索引只在检查或已证明有效的窗口范围内构造局部贡献位置。固定累加顺序同时适用于确定性开关的两种模式。

## 构建、安装和运行

以下命令从 ops-nn 仓库根目录执行，使用 CANN 9.1.0 和仓库标准构建入口。
先加载已安装的 CANN 环境，并为本算子选择独立安装目录：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export MAXPOOL_BACKWARD_INSTALL="$PWD/install-maxpool-backward-310p"
bash build.sh --pkg --experimental --ops=max_pool2d_with_mask_backward --soc=ascend310p --vendor_name=maxpool_nn -j8
LD_PRELOAD="$ASCEND_HOME_PATH/lib64/libacl_rt.so${LD_PRELOAD:+:$LD_PRELOAD}" \
  bash build_out/cann-ops-nn-task52_linux-aarch64.run --install-path="$MAXPOOL_BACKWARD_INSTALL"
source "$MAXPOOL_BACKWARD_INSTALL/vendors/task52_nn/bin/set_env.bash"
export LD_LIBRARY_PATH="$MAXPOOL_BACKWARD_INSTALL/vendors/task52_nn/op_api/lib:${LD_LIBRARY_PATH:-}"
bash build.sh --run_example max_pool2d_with_mask_backward eager cust --experimental --vendor_name=maxpool_nn --soc=ascend310p
```

A2 将两处 `--soc=ascend310p` 改为 `--soc=ascend910b`，并选择独立安装目录。
上例安装包名称对应 aarch64；其他主机架构使用 `build_out` 中实际生成的包名。
自定义包与 SDK 提供同名 ACLNN 符号，应用应链接安装目录中的 `libcust_opapi.so`，
并加载同一目录的算子配置。示例打印 `api_library` 并核对自定义库，随后检查重叠窗口的正负梯度累加。

## 测试

[标准测试说明](tests/st/README.md)列出任务附件的 AscendOpTest 入口、310P 适用用例筛选、
逐字节比较和官方性能采集方法。标准示例只覆盖一个 FP32 重叠窗口；完整精度、接口边界和性能结论
以相应固定源码版本的测试材料为准。
