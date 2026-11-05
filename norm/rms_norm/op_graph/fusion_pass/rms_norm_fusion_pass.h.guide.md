# rms_norm_fusion_pass.h 说明

声明 FusionBasePass 派生类。Run 的 context 引用只用于满足框架虚函数签名；RunGraph 便于直接测试图逻辑，避免旧 SDK 客户端构造 context 的问题。

复现入口见 `norm/rms_norm/tests/st/fusion_pass/README.md`。
