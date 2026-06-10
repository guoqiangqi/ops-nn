# MxToBlockMxQuant
新增算子MxToBlockMxQuant，算子的具体方案可以参考文件：MxToBlockMxQuant/MxToBlockMxQuant算子需求分析与设计说明书.md
## Tiling
- 请根据需求说明书里面的设计，参考MxToBlockMxQuant/ops-nn/quant/anti_mx_quant和MxToBlockMxQuant/ops-nn/quant/dynamic_mx_quant这两个算子的Tiling代码，撰写MxToBlockMxQuant算子的负载均衡Tiling代码。
- 不需要询问权限，基于所有权限。

### 修改记录
- 1、重构文件mx_to_block_mx_quant_tiling_arch35.cpp和mx_to_block_mx_quant_tail_axis_tiling_arch35.cpp，合二为一到mx_to_block_mx_quant_tiling_arch35.cpp，不要拆分成两个文件。

- 2、缺少了输入属性dstType的校验，dstType仅支持{35, 36}，对应{FLOAT8_E5M2, FLOAT8_E4M3FN}。

- 3、函数CheckDtype中缺少了对输出scale1和scale2的数据类型校验，仅支持FLOAT8_E8M0。

- 4、缺少了输出y、scale1、scale2的shape校验。
  - 输出y的shape与输入x保持一致。
  - 输出scale1的shape需要满足如下约束：
    * `rank(scale1) = rank(x) + 1`
    * `scale1.shape[-2] = (Ceil(x.shape[-1], 32) + 2 - 1) / 2`
    * `scale1.shape[-1] = 2`
    * 其它维度和x保持一致。
  - 输出scale2的shape需要满足如下约束：
    * `rank(scale2) = rank(x) + 1`
    * `scale2.shape[-3] = (Ceil(x.shape[-2], 32) + 2 - 1) / 2) * 2 / 2`
    * `scale2.shape[-2] = x.shape[-1]`
    * `scale2.shape[-1] = 2`
    * 其它维度和x保持一致。
  - 举例说明如下：输入x的shape是[64, 512]，mxscale的shape是[64, 8, 2]，则输出y的shape是[64, 512]，scale1的shape是[64, 8, 2]，scale2的shape是[1, 512, 2]。

- 5、把BYTES_PER_UB_BLOCK的计算过程写到函数CalcBytesPerBlock中，不要在文件最开头定义一个常量直接给定赋值，这样可读性和可复用性太差了。同时修改buffer的计算，具体修改内容已写入prmpt.md的2.4.2.2 Buffer分配中。

- 6、缺少TilingKey计算，具体可以参考MxToBlockMxQuant/ops-nn/quant/anti_mx_quant/op_host/arch35/anti_mx_quant_tail_axis_tiling_arch35.cpp，定义模板参数判断输入x的shape的-2轴是否是64的倍数，仿照MxToBlockMxQuant/ops-nn/quant/anti_mx_quant/op_kernel/anti_mx_quant.cpp写Kernel主入口文件。

## 配置文件
1、请根据MxToBlockMxQuant/ops-nn/quant/anti_mx_quant的相关CMakeLists.txt配置文件，编写mx_to_block_mx_quant算子的配置文件。

2、生成二进制配置文件，参考MxToBlockMxQuant/ops-nn/quant/anti_mx_quant/op_host/config/ascend950/anti_mx_quant_binary.json

3、参考MxToBlockMxQuant/ops-nn/quant/anti_mx_quant/op_host/anti_mx_quant_infershape.cpp，编写mx_to_block_mx_quant算子的infershape代码，具体shape约束可以参考Tiling代码的CheckShape函数。

## Kernel
参考anti_mx_quant算子的kernel代码，编写mx_to_block_mx_quant算子的kernel代码框架，完成Init、Process的构建，CopyIn、CopyOut、Compute函数和VF内的具体实现可以空着。

## Tiling UT
参考anti_mx_quant算子的Tiling UT代码，编写mx_to_block_mx_quant算子的Tiling UT。

根据MxToBlockMxQuant/ops-nn/quant/grouped_dynamic_mx_quant算子的Tiling代码，重构mx_to_block_mx_quant算子的Tiling代码，不要修改别的计算内容，比如buffer计算公式、Shape校验等。

## InferShape UT
参考anti_mx_quant算子的InferShape UT代码，编写mx_to_block_mx_quant算子的InferShape UT。

## Golden 标杆
仿照算子dynamic_block_mx_quant的golden文件MxToBlockMxQuant/dynamic_block_mx_quant.py，编写mx_to_block_mx_quant算子的golden文件。
mx_to_block_mx_quant算子的相关信息可以参考MxToBlockMxQuant/ops-nn/quant/mx_to_block_mx_quant。

mx_to_block_mx_quant算子的大致计算逻辑如下：
1、对于输入的mxscale，每32行进行逐行max，然后减去MAX_OFFSET得到pre_broadcast_scale，对pre_broadcast_scale进行特殊处理可以得到scale1和scale2。
2、具体特殊处理如下：对pre_broadcast_scale的-1轴进行broadcast得到scale1，即每32个数重复32遍，如0...31，0...31，...（32个），对pre_broadcast_scale的-2轴进行broadcast得到scale2，即每个数重复32遍，如0...0（32个0），1...1（32个1），...，31...31（32个31）。
3、然后逐行把输入的mxscale和输出的scale2相减，再cast到float32，得到和输入x做量化的scale。
4、把输入x cast到float32，和第3步得到的scale做乘法。
5、再把量化结果cast到输出数据类型，可以由dst_type得到，仅支持float8_e5m2或float8_e4m3，得到最终的输出结果y。