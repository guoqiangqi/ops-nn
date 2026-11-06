# CTCLoss主机侧长度校验说明

原生回归筛选：`l2_ctc_loss_lengths_test.*`（六个非法长度用例与两个合法形状对照）。
该目录已由现有CMakeLists中的`add_modules_ut_sources`注册。

本方案拒绝负的input/target长度、超过T的input长度、超出int64的拼接target求和，
以及会使`2*S+1`或其8元素对齐发生溢出的长度。
2D padded targets只取最大值，其不参与计算的求和不做校验。
长度为0保持既有主机侧行为；这不代表所有0长度组合在设备侧均受支持。
`targetLength > inputLength`未被新增拒绝，以保持infinity/zeroInfinity语义。

本地验证限于从源码提取的C++辅助函数，配合显式的metadata/输出形状double在UBSan下运行，
不属于原生SDK或NPU执行。
转ready前仍需：维护者就错误码与0长度契约达成一致、覆盖这八个用例的项目原生API CI，
以及在受支持设备上的合法2D/3D与zeroInfinity对照（作者将在后续获授权的运行中使用910B3）。
A3/950行为未验证，不作任何性能声明。
