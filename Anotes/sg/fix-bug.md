/Users/sukie/Library/CloudStorage/OneDrive-个人/GIT/ops-nn/matmul/grouped_matmul_situ_quant

a5算子基线
/Users/sukie/Library/CloudStorage/OneDrive-个人/GIT/ops-transformer/gmm/grouped_matmul/op_kernel/arch35，/Users/sukie/Library/CloudStorage/OneDrive-个人/GIT/ops-nn/quant/situ_mx_quant；

a5 shape
gmm(aclnnGroupedMatmulWeightNz_GroupedMatmul_GroupedMatmul)："1539,3584;28,112,384,16,32;;;;28,6144,56,2;;28;1539,56,2" DT_FLOAT8_EM3FN;DT_FLOAT4_E2M1;DT_BF16;UINT64;FLOAT;DT_FLOAT8_E8M0;DT_BF16;INT64;DT_FLOAT8_E8M0 ND;FRACTAL_NZ;ND;ND;ND;NCHW;ND;ND;NCL "1539,6144" DT_BF16 ND
situmxquant: "1539,6144" DT_BF16 ND "1539,3072;1539,48,2"

融合算子基线:C:\Users\l00957539\work\ops-transformer_5247\gmm\grouped_matmul_swiglu_quant_v2\op_kernel\arch35的 gmm作为框架，其中激活用以下算子替换：C:\Users\l00957539\work\vllm-ascend\csrc\moe\dequant_situ_quant；找到这两个算子对应部分的golden就是融合算子的Golden。现在需要你参考其他算子如C:\Users\l00957539\work\ops-nn\matmul\quant_matmul_activation_quant\torch_extension的验证方式编写python脚本验证精度，且精度标准需要严格与dequant_situ_quant的进行匹配；继续修改算子代码并且继续落盘C:\Users\l00957539\work\ops-nn\Anotes\lanqu\fix_bugs。注意，我们是基于C:\Users\l00957539\work\ops-tensor的，如果有需要也可以修改这个仓库下的文件

A3融合前的基线单算子基线
/Users/sukie/Library/CloudStorage/OneDrive-个人/GIT/ops-transformer/gmm/grouped_matmul、/Users/sukie/Library/CloudStorage/OneDrive-个人/GIT/vllm-ascend/csrc/moe/dequant_situ_quant；

编译流程
bash build.sh --pkg  --ops=grouped_matmul_situ_quant --soc=ascend950 && ./build_out/xxx.run --install-path=/home/custom && source /home/custom/vendors/custom_nn/bin/set_env.bash && pip install /home/ops-nn/torch_extension --no-deps --force-reintsall && bash build.sh --run_example grouped_matmul_situ_quant --vendor_name=/home/custom --soc=ascend950 && bash build.sh -u --ophost --ops=grouped_matmul_situ_quant --vendor_name=/home/custom --soc=ascend950

现在有个融合算子/Users/sukie/Library/CloudStorage/OneDrive-个人/GIT/ops-nn/matmul/grouped_matmul_situ_quant支持ascend950，其A3融合前的基线单算子基线
/Users/sukie/Library/CloudStorage/OneDrive-个人/GIT/ops-transformer/gmm/grouped_matmul、/Users/sukie/Library/CloudStorage/OneDrive-个人/GIT/vllm-ascend/csrc/moe/dequant_situ_quant；融合算子在m=1024的场景下为2090us，但是在m=20k的场景下为4k；其他更小的case比如512为2001，128及以内的都是1977左右了；在注释v以后，1024为2064，512为1980，其他更小的几乎不变。详细分析原因并且解决这个小shape的性能问题，已知在a3芯片上1024为279us；帮我修改代码从而解决这个问题

a3业务shape：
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
