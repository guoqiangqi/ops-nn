# CTCLoss 主机侧长度校验说明

原生回归筛选：`l2_ctc_loss_lengths_test.*`（六个非法长度用例与两个合法形状对照）。
该目录已由现有 CMakeLists 中的 `add_modules_ut_sources` 注册。

本方案拒绝负的 input/target 长度、超过 T 的 input 长度、超出 int64 的拼接 target 求和，
以及会使 `2*S+1` 或其 8 元素对齐发生溢出的长度。
2D padded targets 只取最大值，其不参与计算的求和不做校验。
长度为 0 保持既有主机侧行为；这不代表所有 0 长度组合在设备侧均受支持。
`targetLength > inputLength` 未被新增拒绝，以保持 infinity/zeroInfinity 语义。

本地验证限于从源码提取的 C++ 辅助函数，配合显式的 metadata/输出形状 double 在 UBSan 下运行，
不属于原生 SDK 或 NPU 执行。
转 ready 前仍需：维护者就错误码与 0 长度契约达成一致、覆盖这八个用例的项目原生 API CI，
以及在受支持设备上的合法 2D/3D 与 zeroInfinity 对照（作者将在后续获授权的运行中使用 910B3）。
A3/950 行为未验证，不作任何性能声明。
