# rms_norm_test_plugin.h 说明

测试进程的插件加载与记录。基线不加载 pass，优化侧在 GE 初始化前加载。记录实际进程映射，拒绝预加载污染；进程退出前不卸载注册器。

复现入口见 `norm/rms_norm/tests/st/fusion_pass/README.md`。
