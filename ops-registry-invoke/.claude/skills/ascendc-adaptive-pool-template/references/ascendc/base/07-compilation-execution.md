# 编译与执行

## 编译器

使用 **BiSheng 编译器**（通过 `bisheng` 命令行调用），这是一个专用的异构编译器。`.asc` 文件同时包含 Host 和 Device 代码，编译器自动分离并分别编译。

## CMake 集成

```cmake
find_package(ASC)
project(my_op LANGUAGES ASC CXX)
# ...
```

## 关键编译选项

- `--npu-arch=dav-XXXX`：目标 NPU 架构（dav-2201, dav-3510, dav-2002, dav-3002, dav-1001）
- 可生成：可执行文件、动态库（.so）、静态库（.a）或二进制对象（.o）

## 三种运行模式

| 模式 | CMake 配置 | 用途 |
|------|-----------|------|
| **NPU 模式** | `CMAKE_ASC_RUN_MODE=npu` | 在真实硬件上运行 |
| **CPU 调试模式** | `CMAKE_ASC_RUN_MODE=cpu` | 在 CPU 上进行功能/精度调试 |
| **仿真模式** | `CMAKE_ASC_RUN_MODE=sim` | NPU 仿真器，无需硬件即可性能分析 |

## 链接的主要库

- `libascendc_runtime.a`：AscendC 参数组装
- `libruntime.so`：运行时
- `libprofapi.so`：性能数据采集
- `libtiling_api.a`、`libregister.so`、`libgraph_base.so`：高阶 API Tiling
- 仿真模式：`libruntime_camodel.so`、`libnpu_drv_camodel.so`

## 执行流程

```cpp
// 1. 初始化
aclInit(nullptr);
// 2. 资源分配
aclrtSetDevice(deviceId);
aclrtCreateStream(&stream);
// 3. 分配内存
aclrtMallocHost(&hostPtr, size);
aclrtMalloc(&devPtr, size, ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(devPtr, size, hostPtr, size, ACL_MEMCPY_HOST_TO_DEVICE);
// 4. 启动 Kernel（异步）
kernel<<<numBlocks, nullptr, stream>>>(devPtr, ...);
// 5. 拷贝结果
aclrtMemcpy(hostPtr, size, devPtr, size, ACL_MEMCPY_DEVICE_TO_HOST);
// 6. 等待完成
aclrtSynchronizeStream(stream);
// 7. 清理
aclrtDestroyStream(stream);
aclrtResetDevice(deviceId);
aclFinalize();
```

Kernel 启动是**异步的**——控制流立即返回 Host。必须使用 `aclrtSynchronizeStream` 等待完成。
