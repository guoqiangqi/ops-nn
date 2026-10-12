现在要对C:\Users\l00957539\work\ops-nn\matmul\grouped_matmul_situ_quant做以下修改从而解决编译调用问题：
C:\Users\l00957539\work\ops-nn\matmul\grouped_matmul_situ_quant\op_host\grouped_matmul_situ_quant_infershape.cpp：
1.include改为"register/op_impl_registry.h"+"graph//utils/type_utils.h"+log/log.h；2.用using namespace ge; + namespace ops{};3.用OP_CHECK_NULL_WITH_CONTEXT/OP_CHECK_IF(cond,OP_LOGE(...), return ge::GRAPH::FAILED);4.y shape= (totalM, N/2), y_scale shape = (totalM,)
C:\Users\l00957539\work\ops-nn\matmul\grouped_matmul_situ_quant\op_host\op_tiling\grouped_matmul_situ_quant_tiling.h: ge/gert未引入，且与后IMPL_OP_OPTILING冲突，做以下修改1.include graph/ge_error_codes.h + platform/platform_infos_def.h + platform/soc_spec.h;2.删掉2条函数的钱箱生命（函数只在.cpp内用）3.npuArch字段类型改为NpuArch(全局enum class定义在platform/soc_spec.h),默认Npu_Arch::DAV::RESV;
C:\Users\l00957539\work\ops-nn\matmul\grouped_matmul_situ_quant\op_host\op_tiling\grouped_matmul_situ_quant_tiling.cpp:OP_LOGE_IF宏不存在，const ge::Shape& xShapeOrig = 类型不匹配；ascendcPlatform.GetCoreMenSize(pla.. cann9.2不是这种写法；compileInfoPtr->npuArch=。。类型不匹配；修改：1.OP_LOGE_IF都改为OP_CHECK_IF(cond, OP_LOGE(opName, fmt...), return ge::GRAPH_FAILED)2.null检查-》OP_CHECK_NULL_WITH_CONTEXT(context,ptr)3.const ge::Shape& ->const gert::Shape& 4.GetCoreMemSize-》uint64_t ubSize=0;ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);5.npuArch字段类型已经是NpuArch，直接赋值；
C:\Users\l00957539\work\ops-nn\matmul\grouped_matmul_situ_quant\op_kernel\arch35\grouped_matmul_situ_quant.cpp：GetUserWorkspace(workspace)未声明，第45行改为GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
C:\Users\l00957539\work\ops-nn\matmul\grouped_matmul_situ_quant\op_api\aclnn_grouped_matmul_situ_quant.cpp:删除#include "opdev/common_params.h",加#include "aclnn_kernels/contiguous.h"
C:\Users\l00957539\work\ops-nn\matmul\grouped_matmul_situ_quant\examples\arch35\test_aclnn_grouped_matmul_situ_quant.cpp:return ACL_ERROR_GENERIC;这个常量不存在；ACL_MEMtype::ACL_MEMTYPE_DEVICE错误，aclCreateTensor参数顺序/个数错误；修改为：1.ACL_ERROR_GENERIC-》1；2.ACL_MEMtype::ACL_MEMTYPE_DEVICE-》ACL_MEMTYPE_DEVICE；3.aclCreateTensor改为9个参数正确签名aclCreateTensor(shape.data(), shape.size(), dtype, nullptr, 0, ACL_FORMAT_*,
                                   nullptr, 0, devPtr);

融合算子基线:C:\Users\l00957539\work\ops-transformer_5247\gmm\grouped_matmul_swiglu_quant_v2\op_kernel\arch35的 gmm作为框架，其中激活用以下算子替换：C:\Users\l00957539\work\vllm-ascend\csrc\moe\dequant_situ_quant；找到这两个算子对应部分的golden就是融合算子的Golden。现在需要你参考其他算子如C:\Users\l00957539\work\ops-nn\matmul\quant_matmul_activation_quant\torch_extension的验证方式编写python脚本验证精度，且精度标准需要严格与dequant_situ_quant的进行匹配；继续修改算子代码并且继续落盘C:\Users\l00957539\work\ops-nn\Anotes\lanqu\fix_bugs。注意，我们是基于C:\Users\l00957539\work\ops-tensor的，如果有需要也可以修改这个仓库下的文件

A3融合前的基线单算子基线
C:\Users\l00957539\work\ops-transformer_5247\gmm\grouped_matmul、C:\Users\l00957539\work\vllm-ascend\csrc\moe\dequant_situ_quant；

业务shape：
Grouped_matmul: "1024,3584;14,3584,6144;14,6144;14,1,6144;;;;14;1024"  INT8;DT_INT4;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64;FLOAT  ND;FRACTAL_NZ;ND;NCL;ND;ND;ND;ND;ND "1024,6144" DT_BF16 ND
DequantSituQuant:"1024,6144;;;;;;"  DT_BF16;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;  ND;NULL;NULL;NULL;NULL;NULL;NULL    "1024,3072;1024"    INT8;FLOAT ND;ND

Grouped_matmul: "21504,3584;14,3584,6144;14,6144;14,1,6144;;;;14;21504"  INT8;DT_INT4;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64;FLOAT  ND;FRACTAL_NZ;ND;NCL;ND;ND;ND;ND;ND "21504,6144" DT_BF16 ND
DequantSituQuant:"21504,6144;;;;;;"  DT_BF16;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;  ND;NULL;NULL;NULL;NULL;NULL;NULL    "21504,3072;21504"    INT8;FLOAT ND;ND

Grouped_matmul: "25600,3584;14,3584,6144;14,6144;14,1,6144;;;;14;25600"  INT8;DT_INT4;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64;FLOAT  ND;FRACTAL_NZ;ND;NCL;ND;ND;ND;ND;ND "25600,6144" DT_BF16 ND
DequantSituQuant:"25600,6144;;;;;;"  DT_BF16;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;  ND;NULL;NULL;NULL;NULL;NULL;NULL    "25600,3072;25600"    INT8;FLOAT ND;ND

Grouped_matmul: "516096,3584;14,3584,6144;14,6144;14,1,6144;;;;14;516096"  INT8;DT_INT4;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64;FLOAT  ND;FRACTAL_NZ;ND;NCL;ND;ND;ND;ND;ND "516096,6144" DT_BF16 ND
DequantSituQuant:"516096,6144;;;;;;"  DT_BF16;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;  ND;NULL;NULL;NULL;NULL;NULL;NULL    "516096,3072;516096"    INT8;FLOAT ND;ND

Grouped_matmul: "512000,3584;14,3584,6144;14,6144;14,1,6144;;;;14;512000"  INT8;DT_INT4;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64;FLOAT  ND;FRACTAL_NZ;ND;NCL;ND;ND;ND;ND;ND "512000,6144" DT_BF16 ND
DequantSituQuant:"512000,6144;;;;;;"  DT_BF16;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;  ND;NULL;NULL;NULL;NULL;NULL;NULL    "512000,3072;512000"    INT8;FLOAT ND;ND
