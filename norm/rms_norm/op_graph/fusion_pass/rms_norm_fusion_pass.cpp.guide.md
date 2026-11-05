# rms_norm_fusion_pass.cpp 说明

生产改图逻辑。先证明平方、均值、epsilon、根与 gamma 的完整关系，再检查形状、精度、消费者和执行流。构造替换图后通过 GeUtils 推导及目标 checker，最后调用两参数 Replace。RunGraph 每次只保存栈上候选，没有跨图状态。

复现入口见 `norm/rms_norm/tests/st/fusion_pass/README.md`。
