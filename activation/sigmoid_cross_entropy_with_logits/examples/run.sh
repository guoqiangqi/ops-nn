#!/bin/bash

echo "=== Sigmoid Cross Entropy with Logits Example Runner ==="

# 设置环境变量
export ASCEND_HOME=/usr/local/Ascend/cann-8.5.0-beta.1
# Allow overriding CUSTOM_OP_DIR from environment so local builds can be used
CUSTOM_OP_DIR=${CUSTOM_OP_DIR:-$ASCEND_HOME/opp/vendors/sigmoid_cross_entropy_with_logits_nn/op_api}
export CUSTOM_OP_DIR

# 设置LD_LIBRARY_PATH，确保包含自定义算子库路径
export LD_LIBRARY_PATH=$CUSTOM_OP_DIR/lib:$ASCEND_HOME/lib64:$LD_LIBRARY_PATH

echo "ASCEND_HOME: $ASCEND_HOME"
echo "CUSTOM_OP_DIR: $CUSTOM_OP_DIR"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"

# 检查库文件是否存在
echo -e "\n=== Checking libraries ==="
if [ -f "$CUSTOM_OP_DIR/lib/libcust_opapi.so" ]; then
    echo "✓ Found: $CUSTOM_OP_DIR/lib/libcust_opapi.so"
    # 检查库的依赖
    echo "Library dependencies:"
    ldd "$CUSTOM_OP_DIR/lib/libcust_opapi.so" 2>/dev/null | head -20 || echo "Cannot check dependencies"
else
    echo "✗ Missing: $CUSTOM_OP_DIR/lib/libcust_opapi.so"
    echo "Available libraries in $CUSTOM_OP_DIR/lib/:"
    ls -la "$CUSTOM_OP_DIR/lib/" 2>/dev/null || echo "Directory not accessible"
    exit 1
fi

# 清理并创建build目录
echo -e "\n=== Building example ==="
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

rm -rf build
mkdir -p build
cd build

# 生成构建文件
echo "Generating build files..."
cmake ..

# 编译
echo "Compiling..."
make -j$(nproc)

# 检查可执行文件
echo -e "\n=== Checking executable ==="
if [ -f "bin/test_aclnn_sigmoid_cross_entropy_with_logits" ]; then
    echo "✓ Executable created: bin/test_aclnn_sigmoid_cross_entropy_with_logits"
    
    # 检查可执行文件的库依赖
    echo "Executable dependencies:"
    ldd "bin/test_aclnn_sigmoid_cross_entropy_with_logits" 2>/dev/null | grep -E "(libcust|not found)" || echo "All dependencies found"
    
    # 检查可执行文件的rpath
    echo "Executable RPATH:"
    readelf -d "bin/test_aclnn_sigmoid_cross_entropy_with_logits" 2>/dev/null | grep -i rpath || echo "No RPATH found"
else
    echo "✗ Executable not created!"
    exit 1
fi

# 运行测试
echo -e "\n=== Running test ==="
cd bin
echo "Program output:"
echo "================"
./test_aclnn_sigmoid_cross_entropy_with_logits
RET=$?
echo "================"
echo "Exit code: $RET"