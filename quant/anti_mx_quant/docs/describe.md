# Tiling
## 1.0
算子功能：将调用torch_npu.dynamic_mx_quant量化得到的FP4/FP8的Tensor反量化为FP16/BF16/FP32格式。
编写AntiMxQuant的Tiling代码，参考dynamic_mx_quant算子尾轴的Tiling代码，路径如下：dynamic_mx_quant/op_host/arch35/dynamic_mx_quant_tail_axis_tiling_arch35.cpp、dynamic_mx_quant/op_host/arch35/dynamic_mx_quant_tiling_arch35.h。
AntiMxQuant的原型和信息库相关信息可见anti_mx_quant/op_graph/anti_mx_quant_proto.h、anti_mx_quant/op_host/anti_mx_quant_def.cpp。
AntiMxQuant和DynamicMxQuant的Tiling部分差异点如下：
1、sliceSize固定512，没有256的情况；
2、UB可以放下的block（1×512）数量maxUbBlockNum满足如下关系：
splitM = 1, splitN = 512, scaleNum = Ceil(splitM * splitN, 32) = 16
DB_BUFFER * (maxUbBlockNum * splitM * splitN * (sizeof(x) + sizeof(y)) + maxUbBlockNum * scaleNum * sizeof(mxscale))
    + maxUbBlockNum * scaleNum * sizeof(uint32_t) <= ubSize
整理得：maxUbBlockNum = ubSize / (DB_BUFFER * splitM * splitN * (sizeof(x) + sizeof(y)) + 
    DB_BUFFER * scaleNum * sizeof(mxscale) + scaleNum * sizeof(uint32_t))
3、TilingKey的设计采用模板编程，可以参考grouped_dynamic_mx_quant/op_host/arch35/grouped_dynamic_mx_quant_tiling_arch35.cpp、grouped_dynamic_mx_quant/op_kernel/arch35/grouped_dynamic_mx_quant_struct.h。

## 2.0 修改记录
对antimxquant的Tiling代码做如下修改：
1、home/AntiMxQuant/ops-nn/quant/anti_mx_quant/op_kernel/arch35/anti_mx_quant_struct.h文件中，不需要输入和输出类型作为Tilingkey的模板参数，只需要一个参数区分尾轴和非尾轴即可，输入输出类型我们会在kernel代码中用模板参数进行区分。
2、home/AntiMxQuant/ops-nn/quant/anti_mx_quant/op_kernel/arch35/anti_mx_quant_tilingdata.h文件中，不需要参数dstTypeMax，请删除。
3、home/AntiMxQuant/ops-nn/quant/anti_mx_quant/op_host/arch35/anti_mx_quant_tiling_arch35.h文件中，同样删除参数dstTypeMax。
4、home/AntiMxQuant/ops-nn/quant/anti_mx_quant/op_host/arch35/anti_mx_quant_tiling_arch35.cpp文件中，mxscale的shape校验有误，满足如下约束axis_change = axis if axis >=0 else axis + rank(x)，mxscale.shape[axis_change] = (ceil(x.shape[axis] / blocksize) + 2 - 1) / 2，mxscale.shape[-1] = 2，例如x的shape是[1440, 2, 84]，axis=-1，则mxscale的shape是[1440, 2, 2, 2]。
5、home/AntiMxQuant/ops-nn/quant/anti_mx_quant/op_host/arch35/anti_mx_quant_tail_axis_tiling_arch35.cpp文件中，同步更改函数CalcTilingKey，模板参数不需要输入输出类型，同时删掉函数SetTilingParams中的参数dstTypeMax以及函数PrintTilingDataForTailAxis中的参数dstTypeMax的打印。


## 3.0 修改记录
对antimxquant的Tiling代码做如下修改：
1、home/AntiMxQuant/ops-nn/quant/anti_mx_quant/op_kernel/arch35/anti_mx_quant_tilingdata.h文件中，第22-35行的注释写成中文。
2、home/AntiMxQuant/ops-nn/quant/anti_mx_quant/op_host/arch35/anti_mx_quant_tail_axis_tiling_arch35.cpp文件中，修改rowBlockLoopNum的计算表达，tilingParam_.rowBlockLoopNum = Ops::Base::CeilDiv(tilingParam_.colNum, splitM)，其中splitM = 1，tilingParam_.colBlockLoopNum = Ops::Base::CeilDiv(tilingParam_.colNum, splitN)，其中splitN = 512，这样对非尾轴场景更好做泛化。
3、home/AntiMxQuant/ops-nn/quant/anti_mx_quant/op_kernel/arch35/anti_mx_quant_tilingdata.h文件中，删除参数tilingKey，用不上。


## Tiling UT/infershape UT
编写AntiMxQuant的Tiling UT和infershape UT代码，参考dynamic_mx_quant算子的相关代码，路径如下：home/AntiMxQuant/ops-nn/quant/dynamic_mx_quant/tests。
