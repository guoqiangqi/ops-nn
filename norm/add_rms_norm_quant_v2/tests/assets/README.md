# TestSpec 测试参考

`golden.py` 是 `add_rms_norm_quant_v2` 的 Kernel/GEIR 和 `aclnnAddRmsNormQuantV2` 的共同维护入口。
还适配实际公共接口 `torch_npu.npu_add_rms_norm_quant` 及 `torch.ops.npu.npu_add_rms_norm_quant`。
文件不依赖 TTK Python 包，通过字面量 `__spec__` 显式注册三个 TestSpec 类；
每个接口使用独立的参数适配器，共享本文件内的 NumPy 数学实现。

RMS 归约覆盖 gamma 对应的完整尾轴，保留 FP32 残差中间结果。
scales2 或 zeroPoints2 任一存在即计算 y2，缺省 scales2 取1；第二路未启用时返回 None。
INT8 使用 quant、FP8/HIFLOAT8 使用 requant，普通浮点输出使用 stat_rel_err。
因此 TTK 版本必须支持 TestSpec tolerance 中的 requant 和 HIFLOAT8 语义距离比较；
不能用全局 --compare requant 替代混合输出的逐 dtype 配置。

第三方参考通过 provider 字典注册 PyTorch FP64 组合实现，其归约不调用 NumPy golden；
最终的量化存储编码共用。HIFLOAT8 保留 NumPy 语义 dtype，因为 PyTorch 没有对应标量类型。
该第三方参考直接组合 CPU PyTorch 运算，独立于被测 torch_npu 算子的执行。
第三方执行还需 TTK XPU DATA 通路及输出 dtype/可选输出元数据；
ACLNN 请求若过滤了纯输出描述，须先核对这些信息是否完整，不能把注册成功当成对照执行成功。

执行时显式传本文件 --plugin 和 --pc=1，Kernel binary 验收使用 -d=false -b=release。
批量对照应使用同一份手工输入/golden回灌；MANUAL_DATA_PREPARED只表示数据准备成功。

E2E 适配器按真实 PyTorch schema 排列 zero_points1、beta、scales2、zero_points2，只返回三个输出。
Ascend 950 上同一公共 API 无 beta 时调用 V1、有 beta 时调用 V2；此共享适配器统一维护在本文件。
dst_type 使用 PyTorch/torch_npu 枚举（INT8=1、HF8=290、FP8=23/24及291/292），不能使用 CANN 的2/34/35/36。
HIFLOAT8 在 torch_npu 返回的 uint8 容器中保存原码，pre_compare 仅恢复语义 dtype，不改变编码。

本任务TTK分支已支持显式请求的ACLNN第三方 output_dtypes / output_shapes 元数据，
并统一snake_case传参；V1 12条、V2 24条实际ACLNN三方回灌已通过。
