#!/bin/bash
# 在 ops-nn-open 仓库根目录下执行此脚本
# 功能：复制正向算子工程并替换名称为反向算子

set -e

SRC="quant/swiglu_mx_quant_with_dual_axis"
DST="quant/swiglu_backward_mx_quant_with_dual_axis"

# 1. 清理并创建目标目录
rm -rf "$DST"
mkdir -p "$DST"

# 2. 完整复制正向算子（保留目录结构，排除 docs 目录）
cp -r "$SRC/CMakeLists.txt" "$DST/"
cp -r "$SRC/op_host" "$DST/"
cp -r "$SRC/op_kernel" "$DST/"
cp -r "$SRC/tests" "$DST/"
[ -f "$SRC/README.md" ] && cp "$SRC/README.md" "$DST/"

# 3. 重命名文件（将文件名中的 swiglu_mx_quant_with_dual_axis 替换为 swiglu_backward_mx_quant_with_dual_axis）
find "$DST" -type f -name "*swiglu_mx_quant*" | while read f; do
    newname=$(echo "$f" | sed 's/swiglu_mx_quant_with_dual_axis/swiglu_backward_mx_quant_with_dual_axis/g')
    mkdir -p "$(dirname "$newname")"
    mv "$f" "$newname"
done

# 4. 替换文件内容中的名称
find "$DST" -type f \( -name "*.cpp" -o -name "*.h" -o -name "*.cmake" -o -name "CMakeLists.txt" -o -name "*.json" -o -name "*.ini" -o -name "*.md" \) | while read f; do
    sed -i 's/SwigluMxQuantWithDualAxis/SwigluBackwardMxQuantWithDualAxis/g' "$f"
    sed -i 's/swiglu_mx_quant_with_dual_axis/swiglu_backward_mx_quant_with_dual_axis/g' "$f"
    sed -i 's/SWIGLU_MX_QUANT_WITH_DUAL_AXIS/SWIGLU_BACKWARD_MX_QUANT_WITH_DUAL_AXIS/g' "$f"
done

echo "=== Done! Backward operator created at: $DST ==="
echo "=== File list: ==="
find "$DST" -type f | sort
