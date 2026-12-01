# InplaceUpdate 的 ACL 单算子调用

## 接口与参数

使用 Toolkit 的 `acl/acl_op_compiler.h` 声明的 `aclopCompileAndExecute`，算子类型字符串为 `InplaceUpdate`。
输入、输出、属性的顺序、类型与约束见 [算子说明](../README.md#参数说明)。
x 是只读输入，输出写入独立的 y；重复索引采用最后一次更新。

当前交付是 ACL/GE 通路，不声明 `aclnnInplaceUpdateGetWorkspaceSize` 或 `aclnnInplaceUpdate`。
接入 aclnn 需要另行实现、注册并测试对应包装接口，不能用不存在的函数名代替。

## 调用流程与失败行为

1. 加载 CANN 与已安装自定义 OPP 的环境；初始化 ACL、设备及 stream。
2. 按输入顺序创建 `aclTensorDesc` 和 `aclDataBuffer`，分配 Device 输入输出缓冲，拷入输入数据。
3. 按 README 设置属性，调用 `aclopCompileAndExecute`，检查返回的 `aclError`。
4. 执行 `aclrtSynchronizeStream` 并检查返回值，再读回输出。
5. 释放描述符、缓冲、stream 和 ACL 运行时资源。异步错误不能只凭提交调用返回成功判定。

可执行例程与核对逻辑见 `examples/test_aclop_*.cpp`；在本算子目录执行
`bash examples/run.sh --build-only` 构建，`bash examples/run.sh 0` 在设备 0 上执行。
构建、算子调用、同步或结果核对失败均以非零状态退出。
