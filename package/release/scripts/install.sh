#!/bin/bash
# Perform install/upgrade/uninstall for package
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

CURPATH=$(dirname $(readlink -f "$0"))

version_info_path="version.info"
if [ -f "$version_info_path" ]; then
    package="$(grep "^package=" "$version_info_path" | cut -d= -f2-)"
fi
if [ "$package" = "" ]; then
    package="unknown"
fi

sh "$CURPATH/common_install.sh" --package="$package" "$@"
