# RmsNormDynamicMxQuant 测试参考

`golden.py` 是本算子 Kernel/GEIR 和 ACLNN 的统一 CPU TestSpec。
显式注册名为 `rms_norm_dynamic_mx_quant` 与 `aclnnRmsNormDynamicMxQuant`。
执行时通过 TTK 的 `--plugin` 指定此文件，所有测试显式传 `--pc=1`。
基线使用 `--golden-mode Enable`；参考实现拒绝丢失原 x dtype 的 Promote 输入，
防止跳过量化前必须进行的 FP16/BF16 转换。当前参考实现要求保留原始输入 dtype。

FP16/BF16 次正规数参与共享缩放，参考实现保留这些值。
参考实现只依赖 NumPy、ml_dtypes 和 en_dtypes，不导入 TTK 或调用 NPU。

归一化按 FP32 计算；gamma/beta 保留各自输入精度，归一化结果先转换回 x
的 dtype 再进行 32 元素分块 MX 量化。输出顺序为 y、mxscale、rstd；
`output_rstd=false` 时第三项返回 None，不比较未定义输出。
空归约轴的有效 rstd 为 NaN；mxscale 的 shape 为
`x.shape[:-1] + (ceil(x.shape[-1]/64), 2)`。

FP4 和 E8M0 逐字节比较。FP8 与 FP32 使用社区浮点统计相对误差标准：
E4M3FN 为 2^-3，E5M2 为 2^-2，FP32 为 2^-13；同时要求
MERE 小于阈值、MARE 小于阈值的 10 倍。TestSpec 中的容差优先于 CSV；
执行时不要通过命令行覆盖该比较标准。

`third_party` 使用 `rms_norm_dynamic_mx_quant_torch.py` 中独立的 CPU Torch
参考：FP64 计算 RMS/affine，通过格式值表和区间查找实现 MX 舍入与编码，
不调用 NumPy MX 编码器。共同依赖仅用于 dtype 存储序列化。第三方调用同时
接收 native 的 snake_case 与 ACLNN 的 camelCase 属性名。

`torch_golden.py` 显式注册 `torch_npu.npu_rms_norm_dynamic_mx_quant`，将公共
Torch dtype 常量及 FP4 打包、E8M0 uint8 存储和梯度门控 rstd 适配到同一个
NumPy 数学参考。用例的 `requires_grad` 是输入元数据，customize_inputs 设置
x 的真实梯度标志，不作为公共 API 参数传入。对应 ST 含两种输入 dtype、
四种输出格式及梯度开关，共 16 条；通过 `--plugin torch_golden.py` 执行。

仓内用例位于 `../st/`，包含 Kernel、GEIR、ACLNN 和公共 Torch 接口的代表场景。
