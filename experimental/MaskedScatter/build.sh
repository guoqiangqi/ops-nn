#!/bin/bash

# MaskedScatter 算子编译脚本
# 
# 使用方法：
#   bash build.sh          # 整包编译
#   bash build.sh clean    # 清理
#   bash build.sh debug    # Debug 模式编译
#   bash build.sh tiling   # 仅编译 Tiling

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 项目根目录
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# 构建目录
BUILD_DIR="${PROJECT_ROOT}/build"
INSTALL_DIR="${PROJECT_ROOT}/install"

# CANN 环境检查
check_cann() {
    if [ -z "$ASCEND_TOOLKIT_HOME" ]; then
        if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
            export ASCEND_TOOLKIT_HOME="/usr/local/Ascend/ascend-toolkit/latest"
            echo -e "${GREEN}CANN path auto-detected: $ASCEND_TOOLKIT_HOME${NC}"
        else
            echo -e "${RED}Error: CANN not found. Please install CANN or set ASCEND_TOOLKIT_HOME${NC}"
            exit 1
        fi
    fi
    
    # 检查必要组件
    if [ ! -d "$ASCEND_TOOLKIT_HOME/opp" ]; then
        echo -e "${RED}Error: OPP not found in $ASCEND_TOOLKIT_HOME${NC}"
        exit 1
    fi
    
    echo -e "${GREEN}CANN environment check passed${NC}"
}

# 清理函数
clean() {
    echo -e "${YELLOW}Cleaning build directory...${NC}"
    rm -rf "$BUILD_DIR"
    rm -rf "$INSTALL_DIR"
    rm -rf "*.o"
    rm -rf "*.so"
    echo -e "${GREEN}Clean completed${NC}"
}

# 创建构建目录
setup_build() {
    if [ ! -d "$BUILD_DIR" ]; then
        mkdir -p "$BUILD_DIR"
    fi
    if [ ! -d "$INSTALL_DIR" ]; then
        mkdir -p "$INSTALL_DIR/lib"
    fi
}

# 编译 Tiling
build_tiling() {
    echo -e "${YELLOW}Building Tiling...${NC}"
    
    cd "$BUILD_DIR"
    
    # 编译 Tiling 动态库
    ${CANN_ROOT}/compiler/bin/ai_builder_tiling \
        --kernel_module=libmasked_scattertiling.so \
        --source_file=../masked_scatter_tiling.cpp \
        --output_dir=../tiling \
        --platform=Ascend910 \
        --op_type=MaskedScatter \
        --input_types=int64,bool \
        --output_types=int64 \
        2>&1
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}Tiling build successful${NC}"
    else
        echo -e "${RED}Tiling build failed${NC}"
        exit 1
    fi
}

# 编译核函数
build_kernel() {
    echo -e "${YELLOW}Building Kernel...${NC}"
    
    cd "$BUILD_DIR"
    
    # 使用 TBE 编译核函数
    ${CANN_ROOT}/compiler/bin/ai_cc \
        --kernel=masked_scatter_kernel.mix \
        --source=masked_scatter_kernel.cc \
        --output=libmasked_scatter_kernel.so \
        --load=true \
        --type=cc_object \
        --core_type=Ascend910 \
        2>&1
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}Kernel build successful${NC}"
        cp libmasked_scatter_kernel.so "$INSTALL_DIR/lib/"
    else
        echo -e "${RED}Kernel build failed${NC}"
        exit 1
    fi
}

# 整包编译
build_all() {
    echo -e "${YELLOW}Building all components...${NC}"
    
    check_cann
    setup_build
    
    # 复制源文件到构建目录
    cp *.cc *.cpp *.h *.json "$BUILD_DIR/" 2>/dev/null || true
    
    cd "$BUILD_DIR"
    
    # CMake 配置
    cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
        -DASCEND_TOOLKIT_HOME="$ASCEND_TOOLKIT_HOME" \
        2>&1
    
    # 编译
    make -j$(nproc) 2>&1
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}Build successful${NC}"
        
        # 安装
        make install
        echo -e "${GREEN}Installation completed${NC}"
        echo -e "Output: $INSTALL_DIR"
    else
        echo -e "${RED}Build failed${NC}"
        exit 1
    fi
}

# Debug 模式编译
build_debug() {
    echo -e "${YELLOW}Building in Debug mode...${NC}"
    
    check_cann
    setup_build
    
    cd "$BUILD_DIR"
    
    cmake .. \
        -DCMAKE_BUILD_TYPE=Debug \
        -DASCEND_TOOLKIT_HOME="$ASCEND_TOOLKIT_HOME" \
        2>&1
    
    make -j$(nproc) 2>&1
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}Debug build successful${NC}"
    else
        echo -e "${RED}Debug build failed${NC}"
        exit 1
    fi
}

# 运行测试
run_test() {
    echo -e "${YELLOW}Running tests...${NC}"
    
    if [ ! -f "$INSTALL_DIR/lib/libMaskedScatterOp.so" ]; then
        echo -e "${RED}Library not found. Please build first.${NC}"
        exit 1
    fi
    
    export LD_LIBRARY_PATH="$INSTALL_DIR/lib:$LD_LIBRARY_PATH"
    
    cd "$PROJECT_ROOT"
    
    # 运行单元测试
    ./build/masked_scatter_test_run 2>&1
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}All tests passed${NC}"
    else
        echo -e "${RED}Some tests failed${NC}"
        exit 1
    fi
}

# 主逻辑
case "$1" in
    clean)
        clean
        ;;
    debug)
        build_debug
        ;;
    tiling)
        build_tiling
        ;;
    kernel)
        build_kernel
        ;;
    test)
        run_test
        ;;
    *)
        build_all
        ;;
esac

echo -e "${GREEN}Done!${NC}"
