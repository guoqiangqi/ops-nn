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
