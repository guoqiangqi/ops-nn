# Makefile for MaskedScatter Operator
# 
# Usage:
#   make           # Build the operator
#   make test      # Build and run tests
#   make clean     # Clean build artifacts
#   make install   # Install to system
#   make package   # Create submission package

.PHONY: all test clean install package

# Environment
ASCEND_TOOLKIT_HOME ?= /usr/local/Ascend/ascend-toolkit/latest
PROJECT_ROOT := $(shell pwd)
BUILD_DIR := $(PROJECT_ROOT)/build
INSTALL_DIR := $(PROJECT_ROOT)/install

# Compiler settings
CC := gcc
CXX := g++
CFLAGS := -fPIC -O3 -march=armv8.2-a+fp16+dotprod -std=c++17
LDFLAGS := -shared

# CANN paths
CANN_INC := $(ASCEND_TOOLKIT_HOME)/acc/inc
CANN_LIB := $(ASCEND_TOOLKIT_HOME)/lib64

# Source files
KERNEL_SOURCES = masked_scatter_kernel.cc masked_scatter_kernel_v2.cc
TILING_SOURCES = masked_scatter_tiling.cpp
OP_SOURCES = masked_scatter_op_impl.cpp
ALL_SOURCES = $(KERNEL_SOURCES) $(TILING_SOURCES) $(OP_SOURCES)

# Object files
OBJS = $(ALL_SOURCES:.cc=.o)

# Library
LIB_NAME = libMaskedScatterOp.so
LIB = $(BUILD_DIR)/$(LIB_NAME)

# Test
TEST_NAME = masked_scatter_test
TEST_BIN = $(BUILD_DIR)/$(TEST_NAME)

# Default target
all: $(BUILD_DIR) $(LIB)

# Create build directory
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)
	mkdir -p $(BUILD_DIR)/tiling
	mkdir -p $(INSTALL_DIR)/lib

# Build the operator library
$(LIB): $(OBJS)
	@echo "Linking $(LIB_NAME)..."
	$(CXX) $(LDFLAGS) -o $@ $^ -L$(CANN_LIB) -lacl -lopapi -lge_generator
	@echo "Build successful!"

# Compile source files
%.o: %.cc
	@echo "Compiling $<..."
	$(CXX) $(CFLAGS) -I$(CANN_INC) -I$(PROJECT_ROOT) -c $< -o $@

# Build and run tests
test: $(TEST_BIN)
	@echo "Running tests..."
	$(TEST_BIN)

$(TEST_BIN): $(LIB) masked_scatter_test.cpp
	@echo "Building test..."
	$(CXX) $(CFLAGS) masked_scatter_test.cpp -o $@ \
		-L$(BUILD_DIR) -lMaskedScatterOp \
		-L$(CANN_LIB) -lacl -lgtest -lpthread

# Clean build artifacts
clean:
	rm -rf $(BUILD_DIR)
	rm -rf $(INSTALL_DIR)
	rm -f *.o
	rm -f *.so
	rm -f $(TEST_BIN)

# Install to system
install: $(LIB)
	@echo "Installing..."
	cp $(LIB) $(INSTALL_DIR)/lib/
	cp *.json $(INSTALL_DIR)/lib/
	@echo "Installed to $(INSTALL_DIR)"

# Create submission package
package: clean
	@echo "Creating submission package..."
	mkdir -p submission
	cp -r impl submission/
	cp -r tiling submission/
	cp -r test submission/
	cp *.json submission/
	cp README.md submission/
	cp SPEC.md submission/
	cp build.sh submission/
	cp CMakeLists.txt submission/
	@echo "Package created in ./submission directory"

# Help
help:
	@echo "MaskedScatter Operator Build System"
	@echo ""
	@echo "Targets:"
	@echo "  all      - Build the operator library (default)"
	@echo "  test     - Build and run tests"
	@echo "  clean    - Remove build artifacts"
	@echo "  install  - Install to system"
	@echo "  package  - Create submission package"
	@echo "  help     - Show this help message"
	@echo ""
	@echo "Environment variables:"
	@echo "  ASCEND_TOOLKIT_HOME - Path to CANN installation"
