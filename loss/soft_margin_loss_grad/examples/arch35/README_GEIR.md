# SoftMarginLossGrad GEIR示例

该示例构造静态FP32图，默认使用设备0。运行目录保存图导出和输入输出文件。cpu-golden、gpu-三方不由本示例执行，示例运行不替代TTK精度验收。

## 编译

在本算子目录（loss/soft_margin_loss_grad）执行，CANN_HOME填写已安装的同版本CANN工具包路径：

```bash
CANN_HOME=/usr/local/Ascend/cann-9.2.0
source "$CANN_HOME/set_env.sh"
# 使用已安装CANN依赖的Python环境；以下为本次验证的环境。
PYTHON_ENV=/mnt/docker/common/miniconda3
export PATH="$PYTHON_ENV/bin:$PATH"
export PYTHONPATH="$PYTHON_ENV/lib/python3.11/site-packages:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$PYTHON_ENV/lib:${LD_LIBRARY_PATH:-}"
python3 -c 'import decorator, numpy'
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

以上编译、链接和实际图执行均已在CANN9.2、Ascend950PR环境验证成功：GEInitialize成功，RunGraph成功并返回1个输出，进程退出码0。

首次运行的插件初始化错误源于GE内嵌Python无法导入decorator。使用上文已安装依赖的Conda环境，设置PATH、PYTHONPATH及LD_LIBRARY_PATH后解决。其他环境须按实际Python版本和安装目录调整，不应直接照搬python3.11路径。

本示例不执行cpu-golden或gpu-三方比较；上述结果证明编译、链接与图执行可行，不替代TTK数值验收。
