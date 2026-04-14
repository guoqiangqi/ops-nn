dynamic_mx_quant_with_dual_axis 支持FP8的CuBLAS算法与支持FP4_E2M1的DynamicDtypeRange算法

# md文档生成
## prompt
我现在需要在DynamicMxQuatWithDualAxis算子上新增需求，需求是1.增加sacle_alg=1时，支持量化类型为FP8 的Scale CuBALS计算算法；2.新增scale_alg=2时，支持量化类型为FP4_E2M1的新的scale进位计算方法，在这种方法下还需要获取dst_type_max参数的值。我想要你帮我写一下这个新增需求的aclnn*.md文档。因为现在的DynamicMxQuatWithDualAxis这个算子的接口（后面称为V1接口）已经预留了scale_alg这个参数，只是现在代码还没有实现等于1时的算法，再就是因为没有scale_alg=2时的dst_type_max参数，所以需要新增一个包含dst_type_max的V2接口，V2接口同时支持前面的scale_alg=0/1，以及新增的需求scale_alg=2;首先是修改V1接口，因为V1接口本身就有scale_alg=0的描述了，现在我需要你新增=1的描述，同时还要再创建一个*V2.md文件，上面要有scale_alg=0/1/2的三种算法的描述。这里你可以先参考一下DynamicMxQuant这个算子是如何写这些文档的，相关的算法实现及其描述也在DynamicMxQuant的相关文档里面阐述了，你可以先参考一下，然后再写出我的需要你帮我写的设计MD文件；当然你需要结合DynamicMxQuantWithDualAxis这个算子的实际功能去写，因为DynamicMxQuantWithDualAxis这个算子是支持-1 ，-2轴同时量化，而DynamicMxQuant只支持用户指定的单个轴进行量化。相关文件路径：/home/p00940163/workspace/ops-nn/quant/dynamic_mx_quant/docs /home/p00940163/workspace/ops-nn/quant/dynamic_mx_quant_with_dual_axis 

## 结果
一步一步生成结果，每一步生成合入文件都会确认。
先在aclnnDynamicMxQuantWithDualAxis.md中添加了scale_alg=2的算法实现描述，然后修改了其中因为新增scale_alg=1而需要修改的部分描述内容。
再新增了aclnnDynamicMxQuantWithDualAxisV2.md文件。
两个文件都完成了之后，会自主检查文件内容是否正确，并总结完成的工作。
耗时9m37s.

粗看没什么问题

# 分析算子
## prompt
你现在先详细分析一下DynamicMxQuantWithDualAxis这个算子，分析下代码架构，写个设计文档，放到docs目录下面，我等会需要你帮我编写实际代码实现刚刚提到的两个需求。

## 结果
读取了这个算子的所有文件，同时也自己去读取了一下DynamicMxQuant的scale_alg=1/2的kernel实现，还看了struct.h和def.cpp
生成了分析的文档到指定的位置，并给出了两个阶段去实现两个需求，给出了需要改动的文件。
耗时7m9s.

# Tiling结构体整改（不需要，已完成）
## prompt


# Host侧相关修改（Tiling，TilingData，proto）仅新增参数，添加和修改校验，一步步来
## prompt
现在我需要你帮我完成DynamicMxQuantWithDualAxis这个算子的Host侧的修改，主要修改op_graph和op_host两个目录下的文件。先不用实现其它的因为新需求而引入的其它Tiling计算和Kernel实现，就修改因为新增dst_type_max这个参数以及支持scale_alg=1/2所需要添加和修改的校验，注释，文件配置信息等，可以参考一下DynamicMxQuant这个算子在Host侧针对这方面需求的一些校验操作和注释，文件配置等，当然，你还是得注意，还是得依据DynamicMxQuantWithDualAxis这个算子与DynamicMxQuant算子的异同进行修改，不是全部照搬。


## 结果
一步步，实现每一个校验，对于Tiling模板也可以修改，同时会自主去检查未修改的文件是否有什么该算子特定的修改地方。
耗时9m2s.

# 需求一 量化结果FP8实现scale_alg=1的Nvidia-CuBLAS算法（Tiling、Kernel同时修改）
## prompt
现在我需要你帮我实现量化结果为FP8且scale_alg=1的这个需求，我认为你应该只需要修改Kernel侧的代码（dynamic_mx_quant_with_dual_axis_base.h），并在里面新增一个Nvidia-CuBLAS的求Scale的函数，并根据需求使用条件分支进行判断，什么时候走这个函数，以及添加一些必要的宏定义参数就可以，当然，如果你有别的想法，认为需要改动其它的文件，你可以和我探讨一下。这里的重点是如何实现一个这个算子的Nvidia-CuBLAS的求Scale的函数，你需要实现的是对搬入的数据同时进行-1和-2轴上的scale求值。首先，你可以参考DynamicMxQuant里面dynamic_mx_quant_tail_axis_fp8.h代码里面对-1轴scale计算的函数，分别是ComputeMaxExpcuBLAS求每个blockSize的最大值和ComputeScalecuBLAS将最大值计算为scale的两个函数；再参考dynamic_mx_quant_not_tail_axis_optimize_high_perf_large_tail.h代码里面对-2轴scale的计算函数，既ComputeScaleCuBlas这个函数，当然，你需要分辨这个函数中哪个calcMode是对FP8的scale_alg做计算的，只需要关注相关的代码就行；然后你需要将上面参考的两个-1轴和-2轴求scale的代码进行融合，得到我们这个DynamicMxQuantWithDualAxis算子的scale_alg=1，量化FP8的求scale函数，这里我提醒一下，融合得到的函数，我理解整体框架和现在dynamic_mx_quant_with_dual_axis_base.h里面的ComputeScaleOcp应该是大致一致的，都是循环blockCount次，每次循环都求得-1轴方向上的scale，循环完之后计算得到-2轴的scale，框架应该是一致的，不一致的应该是计算算法，这个算法应该参考我刚刚提到的DynamicMXQuant的几个函数。最后，你可以在修改的代码的必要的地方添加上中文注释，显得方便理解，同时不会过于臃肿。那就帮我实现量化结果为FP8且scale_alg=1的这个需求吧。

## 结果
读取了参考文件中的许多函数，也看了common文件，同时理解了DualAxis这个算子的Init函数。
耗时35m11s.

# 需求二 量化结果FP4实现scale_alg=4的DynamicDtypeRange算法（Tiling、Kernel同时修改）
## prompt
刚实现了量化结果为FP8且scale_alg=1的这个需求，现在我需要你帮我实现量化结果为FP4_E2M1且scale_alg=2的这个需求，同样，我认为你应该只需要修改Kernel侧的代码（dynamic_mx_quant_with_dual_axis_base.h），并在里面新增一个scale_alg=2,实现DynamicDtypeRange算法的求Scale的函数，并根据需求使用条件分支进行判断，什么时候走这个函数，以及添加一些必要的宏定义参数就可以，当然，如果你有别的想法，认为需要改动其它的文件，你可以和我探讨一下。
同样，这里的重点也还是如何实现一个这个算子的DynamicDtypeRange的求scale的函数，你需要实现的是对搬入的数据同时进行-1和-2轴上的scale求值。首先，你可以参考dynamic_mx_quant_not_tail_axis_optimize_high_perf_large_tail.h代码里面对于-2轴的scale的计算函数，分别是ComputeScaleCuBlas和ComputeScaleOcp两个函数，这里你需要分辨当calcMode处于什么情况既dst_type_max不同值时会走哪个函数，并分析出里面对于FP4_E2M1、scale_alg=2的处理逻辑；再参考dynamic_mx_quant_tail_axis.h代码里面对于-1轴scale计算的函数，分别是ComputeMaxExpDynamicDtypeRange、ComputeScaleDynamicDtypeRange、ComputeMaxExpcuBLAS、ComputeScalecuBLASFP4，同样这里你需要分析出代码里面dst_type_max不同值会走哪个函数，然后学习其中的计算算法，得到-1轴的处理量化；理解学习之后，你需要将上面参考的两个-1轴和-2轴求scale的代码进行融合，得到我们这个DynamicMxQuantWithDualAxis算子的scale_alg=2，量化FP4_E2M1的求scale函数，这里我提醒一下，融合得到的函数，我理解整体框架和现在dynamic_mx_quant_with_dual_axis_base.h里面的ComputeScaleOcp应该是大致一致的，都是循环blockCount次，每次循环都求得-1轴方向上的scale，循环完之后计算得到-2轴的scale，框架应该是一致的，不一致的应该是计算算法，这个算法应该参考我刚刚提到的DynamicMXQuant的几个函数，然后得到的函数应该有2个，分别是dst_type_max的值不同的情况走不同的函数。最后，你可以在修改的代码的必要的地方添加上中文注释，显得方便理解，同时不会过于臃肿。那就帮我实现量化结果为FP4_E2M1且scale_alg=2的这个需求吧。

## 结果
耗时35m44s.

实现完成。以下是对 dynamic_mx_quant_with_dual_axis_base.h 所做的全部修改总结：                          
  修改内容 (8步)                  
  1. 新增DynamicDtypeRange常量 (第73-80行)                                                                                                  
  - ADD_VALUE_FOR_BF16_MAN1 (0x003f): dstTypeMax=0.0/6.0时的BF16尾数进位值
  - ADD_VALUE_FOR_BF16_MAN2 (0x001f): dstTypeMax=7.0时的BF16尾数进位值
  - SUB_NUM_FOR_SCALE_6 (0x00c1): -2轴减法常量 (FP4_E2M1_BF16_MAX_EXP - addValueBit)
  - SUB_NUM_FOR_SCALE_7 (0x00e1): dstTypeMax=7.0时的-2轴减法常量
  - DIGIT_ZERO_FLOAT, DIGIT_SIX_FLOAT, DIGIT_SEVEN_FLOAT: 浮点比较常量

  1. 新增CastTrait (第146-148行)
  - castTraitHalf2BF16Rint: 使用 CAST_RINT (四舍五入)，区别于OCP的 CAST_TRUNC (截断)

  1. 新增函数声明 (第108-117行)
  - ComputeScaleDynamicDefault: dstTypeMax=0.0/6.0/7.0时的指数域进位法
  - ComputeScaleDynamicCustom: 自定义dstTypeMax时的FP32精度乘法法

  1. 新增成员变量 (第192-196行)
  - dstTypeMax_, invDstTypeMax_: 从tilingData读取
  - addValueBit_, subNumForScale_: 根据dstTypeMax_运行时计算

  1. 更新InitParams (第259-268行)
  - 读取tilingData中的dstTypeMax和invDstTypeMax
  - 根据dstTypeMax_值设置addValueBit_和subNumForScale_

  1. 更新ComputeAll调度 (第337-352行, 第379-393行)
  - 新增 else if constexpr (scaleAlg == 2) 分支
  - 运行时判断dstTypeMax_选择Default或Custom函数

  1. 实现ComputeScaleDynamicDefault (第961-1200行)
  - -1轴: 取BF16绝对值(half需CAST_RINT) → Max + ReduceMax → addValueBit进位取指数 → sub FP4_E2M1_BF16_MAX_EXP → ShiftRight 7 → E8M0 scale
  - -2轴: 累积BF16绝对值max → sub SUB_NUM_FOR_SCALE → ShiftRight 7 → E8M0 scale。1/scale需额外And提取减法结果中的指数

  1. 实现ComputeScaleDynamicCustom (第1202-1550行)
  - 结构与CuBALS (scaleAlg=1) 相同，差异：
    - 乘法因子为 invDstTypeMax_ (1/dstTypeMax) 而非 invDtypeMax_ (1/AMax(DType))
    - 条件舍入仅处理normal场景 (exp>0 && exp<254 && man>0)，不处理subnormal (去除了p1的MaskOr逻辑)

# 代码优化
## prompt1(削减RegTensor的数量)
我需要你帮我对dynamic_mx_quant_with_dual_axis这个算子的代码进行优化，算子目录在/home/p00940163/workspace/ops-nn/quant/dynamic_mx_quant_with_dual_axis/op_kernel/arch35/dynamic_mx_quant_with_dual_axis_base.h。首先，你需要去理解这个算子代码dynamic_mx_quant_with_dual_axis_base.h的实现，了解ComputeScaleDynamicCustom的作用，了解函数的具体实现，了解数据在寄存器之中的流向；然后你需要仔细分析这个函数的数据依赖关系，分析出那些指令是必须按顺序先后执行的，哪些指令没有数据依赖是可以同步执行的，然后复用RegTensor以减少定义的RegTensor的数量，比如前面定义的RegTensor在前面用完之后后面不再使用了，且不会出现额外的数据依赖的情况下，后面指令可以复用改寄存器；复用的原则是，不要参数数据依赖，以免减低指令执行的并行度。就先帮我修改ComputeScaleDynamicCustom函数就行。

现在我要你重新修改一下函数，之前的方案你用奇数部分的寄存器复用了偶数部分的寄存器，确实减少了寄存器的数量，但是本来奇数和偶数部分的计算中并没有寄存器依赖关系，既并没有数据依赖，你让奇数部分的寄存器复用偶数部分的寄存器，这会导致在实际NPU运行中产生数据依赖导致效率下降。你可以复用的应该是本来就不可以并行计算且没有数据依赖的寄存器，现在请重新修改一下。

我需要你帮我对dynamic_mx_quant_with_dual_axis这个算子的代码进行优化，算子目录在/home/p00940163/workspace/ops-nn/quant/dynamic_mx_quant_with_dual_axis/op_kernel/arch35/dynamic_mx_quant_with_dual_axis_base.h。首先，你需要去理解这个算子代码dynamic_mx_quant_with_dual_axis_base.h的实现，了解ComputeScaleCublas的作用，了解函数的具体实现，了解数据在寄存器之中的流向；然后你需要仔细分析这个函数的数据依赖关系，不要用奇数部分的寄存器复用偶数部分的寄存器，这样确实减少了寄存器的数量，但是本来奇数和偶数部分的计算中并没有寄存器依赖关系，既没有数据依赖，你让奇数部分的寄存器复用偶数部分的寄存器，这会导致在实际NPU运行中产生数据依赖导致效率下降。你可以复用的应该是本来就不可以并行计算且没有数据依赖的寄存器，；复用的原则是，不要参数数据依赖，以免减低指令执行的并行度。就先帮我修改ComputeScaleCublas函数就行。

## prompt2(1/scale的计算并没有按照实际的异常值筛选进行，需要重新修改一手)
我需要你帮我修改DynamicMxQuantWithDualAxis算子的代码，你可以先读取Docs里面的aclnn*.md文件去理解一下算子的实现功能，现在的DynamicMxQuantWithDualAxis的算子代码是更新过的一版，但是我认为kernel的实现还是有些问题；首先，这个算子的scale_alg=1和2的实现在scale的计算函数里面，对于1/scale的计算还有与原始的DynamicMxQuant的实现有一些出入，对于最后1/scale的异常值筛选出现了错误，没有和原始的实现一致，同时对于-1轴的scale计算，当reduce最大值得到8个数并且需要转到float时，现在的代码采用了奇偶两个部分，但是这里可以用更好的办法，那就是将reducemaxwithdatablock之后的结果与0进行交织处理，然后得到的寄存器就可以直接进行cast操作了，不需要分奇偶两个部分；
依据以上的描述，先修改ComputeScaleCublas函数，里面的问题，可以参考DynamicMxQuant里ComputeScalecuBLAS函数对于-1轴量化的计算，然后帮我修改一下现在的代码，具体代码在/home/p00940163/workspace/ops-nn/quant/dynamic_mx_quant_with_dual_axis

## prompt3(FP8量化函数优化)
我想要你参考DynamicMxQuant算子里面/home/p00940163/ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis_fp8.h文件的ComputeData函数的实现逻辑，去帮我优化DynamicMxQuantWithDualAxis算子的/home/p00940163/ops-nn/quant/dynamic_mx_quant_with_dual_axis/op_kernel/arch35/dynamic_mx_quant_with_dual_axis_base.h代码里面对于FP8的量化函数。
然后再结合DynamicMXQuantWithDualAxis算子里面的docs目录下的两个aclnn*.md文件，去帮我补充/home/p00940163/ops-nn/quant/dynamic_mx_quant_with_dual_axis/README.md文件，对于不同接口的参数要区分一下，同时README.md中的表格需要按照DynamicMxQuant算子的md文件的格式进行修改，宽高啥的保持规范。

# UT测试
## prompt
之前改了很多的代码，增加了好几个需求，也修改了TilingData和Kernel的实现，现在我需要你再把UT测试的代码也写一下。需要修改quant/dynamic_mx_quant_with_dual_axis/tests/ut/op_host/test_dynamic_mx_quant_with_dual_axis_tiling.cpp和quant/dynamic_mx_quant_with_dual_axis/tests/ut/op_kernel/test_dynamic_mx_quant_with_dual_axis.cpp两个文件，你要先理解这个两个代码的实现，理解代码是如何做UT测试的然后再按现在的Tiling和Kernel的修改，修改UT测试的代码，并且增加相应的测试用例进行多种方面的测试。

## 结果
1. Tiling UT (test_dynamic_mx_quant_with_dual_axis_tiling.cpp)         
  基础框架修改：
  - 新增 TilingDataToString() 函数，正确处理25个int64_t字段 + 2个float字段（dstTypeMax、invDstTypeMax）的混合布局
  - ExecuteTestCase 添加 float dstTypeMax = 0.0f 参数
  - ExecuteTestCaseFailed 添加 float dstTypeMax = 0.0f 参数
  - 两个函数的 NodeAttrs 都添加了 {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(dstTypeMax)}
  - to_string<int64_t> 替换为 TilingDataToString

  已有用例更新：
  - 所有7个成功用例的 expectTilingData 字符串末尾追加 0.000000 0.166667
  - scaleAlg_failed 重命名为 scaleAlg_out_of_range_failed，scaleAlg=1→3（因为scaleAlg=1+FP8现在合法）

  新增成功用例（8个）：

  ┌────────────────────────────┬──────────┬────────────┬──────────┬────────────┐
  │           用例名           │ scaleAlg │  输出类型  │ 输入类型 │ dstTypeMax │
  ├────────────────────────────┼──────────┼────────────┼──────────┼────────────┤
  │ scaleAlg1_fp8_e5m2         │ 1        │ FP8_E5M2   │ FP16     │ 0.0        │
  ├────────────────────────────┼──────────┼────────────┼──────────┼────────────┤
  │ scaleAlg1_fp8_e4m3fn       │ 1        │ FP8_E4M3FN │ FP16     │ 0.0        │
  ├────────────────────────────┼──────────┼────────────┼──────────┼────────────┤
  │ scaleAlg1_fp8_e5m2_bf16    │ 1        │ FP8_E5M2   │ BF16     │ 0.0        │
  ├────────────────────────────┼──────────┼────────────┼──────────┼────────────┤
  │ scaleAlg2_fp4_e2m1_default │ 2        │ FP4_E2M1   │ FP16     │ 0.0(默认)  │
  ├────────────────────────────┼──────────┼────────────┼──────────┼────────────┤
  │ scaleAlg2_fp4_e2m1_dst6    │ 2        │ FP4_E2M1   │ FP16     │ 6.0        │
  ├────────────────────────────┼──────────┼────────────┼──────────┼────────────┤
  │ scaleAlg2_fp4_e2m1_dst7    │ 2        │ FP4_E2M1   │ FP16     │ 7.0        │
  ├────────────────────────────┼──────────┼────────────┼──────────┼────────────┤
  │ scaleAlg2_fp4_e2m1_custom  │ 2        │ FP4_E2M1   │ FP16     │ 8.5        │
  ├────────────────────────────┼──────────┼────────────┼──────────┼────────────┤
  │ scaleAlg2_fp4_e2m1_bf16    │ 2        │ FP4_E2M1   │ BF16     │ 7.0        │
  └────────────────────────────┴──────────┴────────────┴──────────┴────────────┘

  新增失败用例（7个）：

  ┌─────────────────────────────┬────────────────────────────┐
  │           用例名            │          失败原因          │
  ├─────────────────────────────┼────────────────────────────┤
  │ scaleAlg1_fp4_e2m1_failed   │ scaleAlg=1 不支持 FP4_E2M1 │
  ├─────────────────────────────┼────────────────────────────┤
  │ scaleAlg1_fp4_e1m2_failed   │ scaleAlg=1 不支持 FP4_E1M2 │
  ├─────────────────────────────┼────────────────────────────┤
  │ scaleAlg2_fp8_e5m2_failed   │ scaleAlg=2 不支持 FP8      │
  ├─────────────────────────────┼────────────────────────────┤
  │ scaleAlg2_fp4_e1m2_failed   │ scaleAlg=2 不支持 FP4_E1M2 │
  ├─────────────────────────────┼────────────────────────────┤
  │ dstTypeMax_negative_failed  │ dstTypeMax=-1.0 不合法     │
  ├─────────────────────────────┼────────────────────────────┤
  │ dstTypeMax_too_small_failed │ dstTypeMax=3.0（>0 但 <6） │
  ├─────────────────────────────┼────────────────────────────┤
  │ dstTypeMax_too_large_failed │ dstTypeMax=15.0（>12）     │
  └─────────────────────────────┴────────────────────────────┘

  2. Kernel UT (test_dynamic_mx_quant_with_dual_axis.cpp)

  已有用例更新：
  - test_case_100 添加 dstTypeMax = 0.0f 和 invDstTypeMax = 1.0f / 6.0f

  新增用例（5个）：

  ┌───────────────────────────────┬──────────┬────────────┬──────────┬────────────┬───────────┐
  │            用例名             │ 模板参数 │  dstType   │ scaleAlg │ dstTypeMax │ roundMode │
  ├───────────────────────────────┼──────────┼────────────┼──────────┼────────────┼───────────┤
  │ scaleAlg1_fp8_e5m2            │ <0,4,1>  │ 35(E5M2)   │ 1        │ 0.0        │ RINT(4)   │
  ├───────────────────────────────┼──────────┼────────────┼──────────┼────────────┼───────────┤
  │ scaleAlg1_fp8_e4m3fn          │ <0,4,1>  │ 36(E4M3FN) │ 1        │ 0.0        │ RINT(4)   │
  ├───────────────────────────────┼──────────┼────────────┼──────────┼────────────┼───────────┤
  │ scaleAlg2_fp4_e2m1_default    │ <0,4,2>  │ 40(E2M1)   │ 2        │ 0.0        │ RINT(4)   │
  ├───────────────────────────────┼──────────┼────────────┼──────────┼────────────┼───────────┤
  │ scaleAlg2_fp4_e2m1_custom     │ <0,4,2>  │ 40(E2M1)   │ 2        │ 8.0        │ RINT(4)   │
  ├───────────────────────────────┼──────────┼────────────┼──────────┼────────────┼───────────┤
  │ scaleAlg2_fp4_e2m1_dst7_floor │ <0,1,2>  │ 40(E2M1)   │ 2        │ 7.0        │ FLOOR(1)  │
  └───────────────────────────────┴──────────┴────────────┴──────────┴────────────┴───────────┘

# 代码review
## prompt
帮我代码review一下dynamic_mx_quanr_with_dual_axis这个算子，目录在/home/p00940163/workspace/ops-nn/quant/dynamic_mx_quant_with_dual_axis

## 结果
找出了好几个错误

# 编译测试
## prompt
现在我需要你帮我编译一下dynamic_mx_quant_with_dual_axis这个算子，至少先确保它的编译没有问题，功能实现是否正确另说。编译的前提条件是：
1. 设置环境变量：source /usr/local/Ascend/cann-9.0.0/set_env.sh
下面两个指令得在ops-nn的目录下执行
2. 清除编译缓存；rm -rf build && rm -rf build_out
3. 本地编译特定算子包：bash build.sh --pkg --soc=ascend950 --vendor_name=custome --ops=dynamic_mx_quant_with_dual_axis
4. 本地Tiling UT测试：
   编译：bash build.sh -u --soc=ascend950 --ophost --ops=dynamic_mx_quant_with_dual_axis --noexec
   执行：./build/tests/ut/op_host/nn_op_host_ut
5. 本地Kernel UT测试：
   编译：bash build.sh -u --soc=ascend950 --opkernel --ops=dynamic_mx_quant_with_dual_axis --noexec 
   执行：./build/tests/ut/op_kernel/nn_op_kernel_ut_ascend950pr_9599
我现在只需要你先本地编译算子包，并尝试解决编译问题，其它UT测试后面再说

## 结果
解决了一个Tiling模板参数的编译报错，解决了编译报错；然后执行Tiling和Kernel的UT测试，原始用例和新添加的用例都通过了。
这里在测试KernelUT时，发现一个可执行文件带了soc后缀的问题，也解决了
source /usr/local/Ascend/cann-9.0.0/set_env.sh && ./build/tests/ut/op_kernel/nn_op_kernel_ut_ascend950pr_9599

