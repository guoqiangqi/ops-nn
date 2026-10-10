# RmsNormDynamicMxQuant 测试参考

`golden.py` 是本算子 Kernel/GEIR 和 ACLNN 的统一 CPU TestSpec。
显式注册名为 `rms_norm_dynamic_mx_quant` 与 `aclnnRmsNormDynamicMxQuant`。
执行时通过当前任务 TTK 的 `--plugin` 指定此文件，所有测试显式传 `--pc=1`。
基线使用 `--golden-mode Enable`；参考实现拒绝丢失原 x dtype 的 Promote 输入，
防止跳过量化前必须进行的 FP16/BF16 转换。若以后使用会自动 Promote 的
cross_check，应先打通原始 dtype 元数据，再验证该通路。

来源是用户指定的 `MyTestCase/Rms_norm_dynamicMXQuant/golden/current/`、
`golden/ttk/`，MX 最小指数和次正规数处理还参考了
`golden/historical_0825/golden.py`。保留这些原始资产供追溯。历史参考中对 FP16/BF16
次正规数的统一清零不适用于当前融合算子：原始数据参与共享缩放，参考实现
保留这些值。该修正由固定主线的实际输出定位，旧比较记录单独保留。
参考实现只依赖 NumPy、ml_dtypes 和 en_dtypes，不导入 TTK 或调用 NPU。

归一化按 FP32 计算；gamma/beta 保留各自输入精度，归一化结果先转换回 x
的 dtype 再进行 32 元素分块 MX 量化。输出顺序为 y、mxscale、rstd；
`output_rstd=false` 时第三项返回 None，不比较未定义输出。
空归约轴的有效 rstd 为 NaN；mxscale 的 shape 为
`x.shape[:-1] + (ceil(x.shape[-1]/64), 2)`。

FP4 和 E8M0 逐字节比较。FP8 与 FP32 使用社区浮点统计相对误差标准：
E4M3FN 为 2^-3，E5M2 为 2^-2，FP32 为 2^-13；同时要求
MERE 小于阈值、MARE 小于阈值的 10 倍。判据在首次设备验证前固定，
不使用原 CSV 的宽松容差覆盖 TestSpec。

`third_party` 使用 `rms_norm_dynamic_mx_quant_torch.py` 中独立的 CPU Torch
参考：FP64 计算 RMS/affine，通过格式值表和区间查找实现 MX 舍入与编码，
不调用 NumPy MX 编码器。共同依赖仅用于 dtype 存储序列化。第三方调用同时
接收 native 的 snake_case 与 ACLNN 的 camelCase 属性名。

`torch_golden.py` 显式注册 `torch_npu.npu_rms_norm_dynamic_mx_quant`，将公共
Torch dtype 常量及 FP4 打包、E8M0 uint8 存储和梯度门控 rstd 适配到同一个
NumPy 数学参考。用例的 `requires_grad` 是输入元数据，customize_inputs 设置
x 的真实梯度标志，不作为公共 API 参数传入。对应 ST 含两种输入 dtype、
四种输出格式及梯度开关，共 16 条；通过 `--plugin torch_golden.py` 执行。

原始泛化、代表集与调试用例保留在任务 MyTestCase；仓内 ST 是其代表集副本
和新增公共 Torch 覆盖。具体运行版本、结果、严格差异和资源限制由任务的
验证记录说明，参考源码本身不声明所有用例或所有框架已经验收通过。
