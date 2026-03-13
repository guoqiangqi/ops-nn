#!/bin/bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify
# it under the terms of the CANN Open Software License Agreement Version 2.0.

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
BUILD_DIR="${PROJECT_ROOT}/build"
OUTPUT_DIR="${PROJECT_ROOT}/cansim_output"

SOC_VERSION="Ascend950"
VENDOR_NAME="custom"
CLEAN_BUILD=false

print_info() {
    echo -e "\033[32m[INFO] $1\033[0m"
}

print_error() {
    echo -e "\033[31m[ERROR] $1\033[0m"
}

print_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --soc=VERSION        SOC version (default: Ascend950)"
    echo "  --vendor_name=NAME   Vendor name (default: custom)"
    echo "  --clean              Clean build directory before building"
    echo "  --help               Show this help message"
    echo ""
    echo "Example:"
    echo "  $0 --soc=Ascend950 --vendor_name=custom"
}

parse_args() {
    for arg in "$@"; do
        case $arg in
            --soc=*)
                SOC_VERSION="${arg#*=}"
                shift
                ;;
            --vendor_name=*)
                VENDOR_NAME="${arg#*=}"
                shift
                ;;
            --clean)
                CLEAN_BUILD=true
                shift
                ;;
            --help)
                print_usage
                exit 0
                ;;
            *)
                print_error "Unknown option: $arg"
                print_usage
                exit 1
                ;;
        esac
    done
}

clean_build() {
    print_info "Cleaning build directory..."
    rm -rf "${BUILD_DIR}"
    rm -rf "${OUTPUT_DIR}"
}

check_environment() {
    print_info "Checking environment..."
    
    if ! command -v cannsim &> /dev/null; then
        print_error "cannsim not found. Please install CANN toolkit and source set_env.sh"
        exit 1
    fi
    
    if [ -z "${ASCEND_HOME_DIR}" ]; then
        print_error "ASCEND_HOME_DIR not set. Please source CANN set_env.sh"
        exit 1
    fi
    
    print_info "Environment check passed"
}

build_operator() {
    print_info "Building dynamic_mx_quant operator for ${SOC_VERSION}..."
    
    cd "${PROJECT_ROOT}"
    
    bash build.sh --pkg --soc=${SOC_VERSION} --vendor_name=${VENDOR_NAME} --ops=dynamic_mx_quant
    
    print_info "Installing operator package..."
    local pkg_file=$(ls build_out/cann-ops-quant-${VENDOR_NAME}_linux-*.run 2>/dev/null | head -1)
    if [ -f "$pkg_file" ]; then
        chmod +x "$pkg_file"
        "$pkg_file" --install
        print_info "Operator package installed successfully"
    else
        print_error "Operator package not found in build_out/"
        exit 1
    fi
}

build_test() {
    print_info "Building test executable..."
    
    mkdir -p "${BUILD_DIR}"
    cd "${BUILD_DIR}"
    
    g++ -O2 -std=c++17 \
        -I"${ASCEND_HOME_DIR}/include" \
        -I"${PROJECT_ROOT}" \
        "${SCRIPT_DIR}/test_dynamic_mx_quant_tail_axis_fp8.cpp" \
        -L"${ASCEND_HOME_DIR}/lib64" \
        -lascendcl -lacl_op_compiler -lascendalog -lge_runner \
        -o test_dynamic_mx_quant_tail_axis_fp8
    
    print_info "Test executable built: ${BUILD_DIR}/test_dynamic_mx_quant_tail_axis_fp8"
}

run_simulation() {
    print_info "Running cansim simulation..."
    
    mkdir -p "${OUTPUT_DIR}"
    
    cd "${BUILD_DIR}"
    
    cannsim record ./test_dynamic_mx_quant_tail_axis_fp8 \
        -s ${SOC_VERSION} \
        -o "${OUTPUT_DIR}" \
        --gen-report
    
    print_info "Simulation completed. Results in: ${OUTPUT_DIR}"
    print_info "Check cannsim.log for output results"
    print_info "Check report/trace_core0.json for performance analysis"
}

view_results() {
    print_info "Viewing results..."
    
    local sim_dir=$(ls -dt "${OUTPUT_DIR}"/cannsim_* 2>/dev/null | head -1)
    
    if [ -d "${sim_dir}" ]; then
        print_info "Simulation directory: ${sim_dir}"
        
        if [ -f "${sim_dir}/cannsim.log" ]; then
            print_info "=== Simulation Log (last 50 lines) ==="
            tail -50 "${sim_dir}/cannsim.log"
        fi
        
        if [ -d "${sim_dir}/report" ]; then
            print_info "=== Performance Report ==="
            print_info "Open trace file in Chrome: chrome://tracing"
            print_info "Trace file: ${sim_dir}/report/trace_core0.json"
        fi
    else
        print_error "No simulation results found"
    fi
}

main() {
    parse_args "$@"
    
    if [ "$CLEAN_BUILD" = true ]; then
        clean_build
    fi
    
    check_environment
    build_operator
    build_test
    run_simulation
    view_results
    
    print_info "All done!"
}

main "$@"
