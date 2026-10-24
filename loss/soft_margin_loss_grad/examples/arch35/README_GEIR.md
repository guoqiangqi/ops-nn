# SoftMarginLossGrad GEIR示例

该示例构造静态FP32图，默认使用设备0。运行目录保存图导出和输入输出文件。cpu-golden、gpu-三方不由本示例执行，示例运行不替代TTK精度验收。

## 编译

在本算子目录（loss/soft_margin_loss_grad）执行，CANN_HOME填写已安装的同版本CANN工具包路径：

```bash
CANN_HOME=/usr/local/Ascend/cann-9.2.0
source "$CANN_HOME/set_env.sh"
mkdir -p build-geir-example
g++ -std=c++17 examples/arch35/test_geir_soft_margin_loss_grad.cpp \
  -I"$CANN_HOME/include" -I"$CANN_HOME/include/graph" \
  -I"$CANN_HOME/include/ge" -I"$CANN_HOME/include/external" \
  -I"$CANN_HOME/opp/built-in/op_graph/inc" \
  -L"$CANN_HOME/lib64" -Wl,-rpath,"$CANN_HOME/lib64" \
  -lge_runner -lge_compiler -lgraph -lgraph_base \
  -o build-geir-example/sm_geir_example
```

源文件按../../op_graph/soft_margin_loss_grad_proto.h引用仓内原型。aclgrphDumpGraph需要libge_compiler，不能只链接ACLNN样例库。

## 运行

将INSTALL_ROOT设置为本算子包的实际安装根目录，并确认设备0可用：

```bash
INSTALL_ROOT=/absolute/path/to/operator-install
export ASCEND_CUSTOM_OPP_PATH="$INSTALL_ROOT/vendors/custom_nn"
source "$ASCEND_CUSTOM_OPP_PATH/bin/set_env.bash"
cd build-geir-example
./sm_geir_example > run.log 2>&1
run_rc=$?
cat run.log
printf 'exit=%s\n' "$run_rc"
```

GE需要与头文件、链接库一致的运行时插件和配置。若初始化失败，可在同一运行目录诊断：

```bash
ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=1 ./sm_geir_example > run-diagnostic.log 2>&1
```

## 验证状态

以上编译和链接命令已在CANN9.2环境验证成功。实际启动在GEInitialize阶段报“ There is no valid so about OpsKernelInfoStore or GraphOptimizer ”，尚未执行到npu算子。须修复GE插件发现/加载环境并重新运行后，才能声明示例执行通过；该初始化错误不作为算子数值失败。
