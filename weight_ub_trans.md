## ascend960dt（9201）和 ascend960pr（9202）实现Conv2DV2算子weight内置transpose功能

当前已经写了一部分代码了，可以看 git 的最新两次提交和当前修改未提交的代码

### 支持场景

- soc: ascend960dt（9201）、ascend960pr（9202）
- format: fmap、weight、output 都是 NCHW 格式
- dtype: fp16、bf16、fp32、hif8
- groups = 1 && cin > 64 && cout > 64
- 不支持 DMA
- 不支持 C04
- 不支持 ASWT

### 实现逻辑

#### 数据变换过程

fmap 复用原先代码流程，weight 在 UB 转换成 NC1HWC0 后再搬回 GM 供后续使用：
weight_NCHW(GM) --DataCopyPad--> weight_NCHW(UB, ndTensor) --Transdata5HD--> weight_NC1HWC0(UB, nzTensor) --DataCopyPad--> weight_NC1HWC0(GM) --ND2NZ--> L1

#### vec切分逻辑

9201 和 9202 均是 mix_1_1 架构，即 cube 核与 vec 核的数量是 1:1
只对 cout 轴进行分核，每个 vec 核处理 AlignB(cout, aicoreNum)，aicoreNum 表示核数，AlignB(a, b) { return (a + b - 1) / b; }
UB 空间分成两块：ndTensor 和 nzTensor，计算搬入 UB 的 cout 和 cin 大小时需要考虑能否放得下，即：cout切分 * cin切分 * AlignB(kh * kw, k0) * weightDtypeSize <= ubSize / 2
复用 ascend950 weightUbTrans 逻辑，bUbKStep 表示 cin 切分，bUbNStep 表示 cout 切分
计算 cout 和 cin 切分代码在 conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_api_tiling.cpp 的 GetWeight5HDTiling() 函数

#### CV同步

- 需要等所有 vec 核转换完一个 cout * kBL1 的数据量的 weight 并搬回 GM 后通知 cube 核开始搬运 5HD 格式的 weight 到 L1
- 受限于同步的 eventId 的个数（只使用两个 eventId），vec 做完两轮转换后需要等第一轮的 cube 处理完才能继续转换
    第一轮：vec 所有核转换完毕通知 cube，eventId_0；cube 接收到 eventId_0 后开始处理，处理完后通知 vec，eventId_0
    第二轮：vec 所有核转换完毕通知 cube，eventId_1；cube 接收到 eventId_1 后开始处理，处理完后通知 vec，eventId_1
    第三轮：vec 接收到 eventId_0 后开始转换，所有核转换完毕通知 cube，eventId_0；cube 接收到 eventId_0 后开始处理，处理完后通知 vec，eventId_0
    .......
- 当 vec 转换 AlignB(cin, kBL1 / (kh * kw)) 次后就不需要再转换了（此时已经把整个 NCHW 的 weight 转换为 NC1HWC0 并搬到 GM了）
- 同步使用 CrossCoreSetFlag/CrossCoreWaitFlag，vec 全核同步使用 mode 0，CV 之间同步使用 mode 2


### 移除原先aclnn接口插入transpose转换weight相关的代码

- conv/convolution_forward/op_host/op_api 目录下相关代码删除
- conv/conv2d_v2/op_host/config/ascend960dt 和 conv/conv2d_v2/op_host/config/ascend960pr 目录下 conv2d_v2_binary.json 文件中删除 weight NHWC 配置
- conv/conv2d_v2/op_host/conv2d_v2_def.cpp 文件中删除 weight NHWC 配置
- tiling 删除 conv2dv2 算子 weight NHWC 格式校验白名单

### tiling

- 只要 soc 是 9201 和 9202，weight 带宽系数就设置为1
- workspace 额外申请 weight5HD 的空间

### kernel

- 涉及到新增 weightUbTrans 的 tilingkey 模板
- 在 conv/conv2d_v2/op_kernel/arch35/conv2d_v2_weight_5hd_impl.h 文件中实现 weight5HD 的处理，
    要注意循环处理时的尾块的处理，比如 cout 轴，假设 cout=130，核数是64，那么有些核转换的 cout=3，有一个核转换的 cout=2，还有一些核不需要转换，这是核间的尾块处理，
    还有盒内的尾块需要处理，比如一个 vec 核转换的 cout=3 时，若 UB 只能放下 cout=2 的数据量，那么就会存在 cout=1 的尾块，
    cin 轴就只需考虑盒内的尾块了，
    可参考复用 weightUbTrans 相关代码，Weight5HDConvertChunk1() 函数是我新增的，文件中其余的一些代码是其他人写的，有些不具有参考性，你自行判断
- 在 conv/conv2d_v2/op_kernel/arch35/conv2d_v2_instr_base_impl.h 文件中实现 weight5HD 从 GM 到 L1 的搬运，当前已写了 LoadBL1From5HD() 函数，可以分析下是否正确
- GM 到 UB 的 DataCopyPad 可参考：https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html
- TransDataTo5HD 可参考：https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_layout_conversion/TransDataTo5HD.html
- UB 到 GM 的 DataCopyPad 可参考：https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_UBToGM.html
- ND2NZ 可参考：https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/DataCopy_GMToL1_ND2NZ.html

### 注意

当前机器是 ascend910B3，不能运行用例验证
