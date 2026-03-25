/home/developer/Ascend/cann/aarch64-linux/include/exe_graph/runtime/tiling_context.h


1、
QuantBatchMatmulV3BasicTiling

# 问题
Input length 208469 exceeds the maximum length 202752. Request id: 021774312508267f504b82143f6241d8073830594408a04cba26b


# 操作流程
1. 给 _tiling.cpp 函数入口打印出来
^\{
{\nstd::cout << "Function: " << __func__ << std::endl;
map 的取消增加 Function 打印

2. 把用到的函数逐个替换到 _tiling.h 中
编译时遇到下面的错误没事，在 .asc 中是正常的
/usr/bin/ld: /tmp/ccxp1raM.o: in function `platform_ascendc::PlatformAscendCManager::GetInstance()':
demo.cpp:(.text._ZN16platform_ascendc22PlatformAscendCManager11GetInstanceEv[_ZN16platform_ascendc22PlatformAscendCManager11GetInstanceEv]+0x24): undefined reference to `platform_ascendc::PlatformAscendCManager::platformInitMtx'

3、main2 的 a.cpp 没有一起编译就会有 undefined symbol
ImportError: /mnt/workspace/gitCode/cann/ops-nn/examples/pybind/quant_batch_matmul_v3/build/ascendc_ops.cpython-311-aarch64-linux-gnu.so: undefined symbol: _Z5main2v
加到 examples/pybind/quant_batch_matmul_v3/CMakeLists.txt 的 pybind11_add_module 且不能用 *.cpp 要写明实际的路径如 tiling/a.cpp

4、AscendLaunchKernelWithHostArgs
.cpp改为.asc以后这个符号不存在问题消失

5、去掉 log/log.h，去掉 OP、DLOG_DEBUG 相关代码，并替换打印
OP_LOGD\(context_, 
printf(

6、ge相关状态用bool替代
ret != ge::GRAPH_SUCCESS
!ret

ge::GRAPH_SUCCESS
true

ge::graphStatus
bool

ge::GRAPH_PARAM_INVALID
false

GetTensorDebugStr 去掉

7、头文件
#include <memory> 获得 unique_ptr

报错 8、抽象基类（含有纯虚函数 = 0），不能直接实例化对象
/mnt/workspace/gitCode/cann/ops-nn/examples/pybind/quant_batch_matmul_v3/qbmmv3_custom.asc:57:21: error: variable type 'Ops::NN::Optiling::TilingBaseClass' is an abstract class
    TilingBaseClass tilingBaseClass(context);

9、
ge::DT
DT

gert::DataType
DataType

gert::Shape
GeShape

OPS_LOG_D\(.*?, 
printf(

OP_LOGD\(.*?, 
OP_LOGE\(.*?, 

OP_LOGE_IF 手改

10、
    import ascendc_ops
ImportError: /mnt/workspace/gitCode/cann/ops-nn/examples/pybind/quant_batch_matmul_v3/build/ascendc_ops.cpython-311-aarch64-linux-gnu.so: undefined symbol: _ZTVN13matmul_tiling21MultiCoreMatmulTilingE
[ERROR] 2026-03-24-19:32:29 (PID:1650654, Device:-1, RankID:-1) ERR99999 UNKNOWN applicaiton exception

matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_basic_tiling.cpp
这里 MultiCoreMatmulTiling 从 InitTilingData 可以看出基类是 MatmulApiTilingBase。但 MultiCoreMatmulTiling 特有tiling，所以还是不对

_ZN2fe13PlatFormInfos14GetPlatformResERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEES8_RS6_
注释掉相关获取


_ZN2ge9TypeUtils20FormatToSerialStringB5cxx11ENS_6FormatE
去掉

_ZN8optiling25CheckSupportConditionQbmmENS_8QbmmTypeERNS_24QuantBatchMatmulRunParasEmb
把实现抄过来

_ZN8optiling9GenTilingERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKNS_23BatchmatmulCompileParasERNS_19BatchmatmulRunParasERNS_15CacheTilingDataEPN4gert13TilingContextE
取消tbe的tiling

编译一次5分钟，注释掉入口.asc以后编译一次3分钟

_ZN8optiling12PlatformUtil24ParseRuntimePlatformInfoERNS_29QuantBatchMatmulV3CompileInfoEPKcRN2fe13PlatFormInfosE
获取平台信息，注释掉

11、类依赖关系
Ops::NN::Optiling::TilingBaseClass
<-
QuantBatchMatmulV3TilingBase
<-
QuantBatchMatmulV3Tiling
<-
QuantBatchMatmulV3BasicTiling

12、遇到segment fault
cd build
gdb python3
run ../qbmmv3_custom_test.py
