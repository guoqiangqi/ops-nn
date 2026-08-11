#!/bin/bash
# =============================================================================
# ascend_requant/build.sh
# =============================================================================
#
# ROLE: Self-contained standalone build for the AscendRequant vendor operator
#   package. Runs cmake + `make -j binary package`, then installs the
#   generated .run package into $ASCEND_OPP_PATH/vendors/AscendRequant/.
#
# USAGE:
#   cd <this_dir> && ./build.sh
#
# PREREQUISITES:
#   - CANN installation sourced (set_env.sh), so ASCEND_HOME_PATH is set
#   - cmake and make available
#
# This script is the migrated counterpart of the original
# operators/build.sh <package_name> driver. After migration the package is
# self-contained, so no package-name argument is needed: the script builds
# its own directory.
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "==> Cleaning and entering build ..."
cd "$SCRIPT_DIR"
[ -d build ] && rm -rf build
mkdir -p build
cd build

echo "==> Running cmake ..."
cmake ..
echo "==> Building ..."
make -j binary package

RUNFILE=$(find . -maxdepth 1 -name "*.run" -not -name "*.run.json" | head -1)
if [ -z "$RUNFILE" ]; then
    echo "ERROR: no .run package generated"
    exit 1
fi
echo "==> Run package: $(realpath "$RUNFILE")"
echo "==> Installing ..."
"$RUNFILE"
