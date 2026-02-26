# PixelShuffle vendor package environment setup
# Source this file to add the custom op library path to LD_LIBRARY_PATH

if [ -n "$ASCEND_HOME_PATH" ]; then
    ASCEND_PREFIX="$ASCEND_HOME_PATH"
elif [ -n "$ASCEND_INSTALL_PATH" ]; then
    ASCEND_PREFIX="$ASCEND_INSTALL_PATH"
else
    ASCEND_PREFIX="/usr/local/Ascend/cann-8.5.0-beta.1"
fi

export LD_LIBRARY_PATH=${ASCEND_PREFIX}/opp/vendors/pixel_shuffle_nn/op_api/lib/:${LD_LIBRARY_PATH}

# Optional: print helpful message when sourced
if [ "$0" != "$BASH_SOURCE" ]; then
    echo "LD_LIBRARY_PATH updated to include: ${ASCEND_PREFIX}/opp/vendors/pixel_shuffle_nn/op_api/lib/"
fi
