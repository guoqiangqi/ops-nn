# BatchNormGradV3

BatchNormGradV3 计算 BatchNorm 的反向梯度，本次在 A5 上支持 ACLNN 和 GE 图模式的输出 mask。

`output_mask` 是长度为 3 的可选 ListBool 属性，依次控制 `dx`、`dweight`（dgamma）、`dbias`（dbeta），默认值为 `{true, true, true}`。三个输出仍为必选输出，shape 和 dtype 不变；关闭的输出不写入，其内容不表示有效结果。

ACLNN 沿用 `aclnnBatchNormBackward` 和 `aclnnFastBatchNormBackward` 已有的 `outputMask` 参数；本次仅在 A5 的 `aclnnBatchNormBackward` 通路向 BatchNormGradV3 透传该属性。A2/A3 的 Fast ACLNN、tiling、kernel 和二进制配置沿用原实现。GE 图模式可通过 `set_attr_output_mask` 设置。

训练模式计算 `dx` 时仍需要 dgamma、dbeta 对应的归约中间量，所以关闭这两个输出会跳过最终搬出，保留 dx 依赖的归约。三个输出全部关闭时，kernel 直接返回。推理模式下 `dweight`、`dbias` 仍沿用原有的无效输出语义。

mask 回归用例位于 `tests/st/arch35/ttk_kernel_batch_norm_grad_v3_output_mask.csv`，配套 NumPy golden 同时验证启用输出的精度和关闭输出的非零哨兵值。安装当前算子包后，在 ops-test-kit 目录执行：

```bash
python3 -m ttk kernel -i <算子目录>/tests/st/arch35/ttk_kernel_batch_norm_grad_v3_output_mask.csv \
    -b=release --plugin <算子目录>/tests/st/arch35/batch_norm_grad_v3_output_mask_golden.py --no-prof
```
