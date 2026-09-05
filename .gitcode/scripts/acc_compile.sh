#!/bin/bash
#hostname -I
#whoami
#env | grep NB
#env | grep XCACHE
#unset NB_NO_HOOK
#unset XCACHE_IN_NEXTBUILD
export NB_NO_HOOK=1
export XCACHE_IN_NEXTBUILD=1
#unset NB_RDECO_TOOL_PATH
#unset NB_UNLOAD_CMD_PATTERN
#export NB_RDECO_TOOL_PATH=/usr1/runner/workers/0.0.4.13.version/worker_dir/cann_test/ops-nn-0819/matmul
unset NB_LOCAL_CMD_PATTERN
export NB_LOCAL_CMD_PATTERN=CMakeScratch/TryCompile
unset NB_RDECO_ENABLE
export NB_CACHE=1
export NB_RECORD_DIS_CMD=1
#export EDEBUG=1
export BOOSTER=NextCache
#export NB_LOG_FILE=/tmp/nextbuild/nextbuild.log
#export NB_GLOBAL_REDIS=192.168.0.139
export NB_GLOBAL_REDIS_PASSWORD="AAAAAgAAAAAAAAAAAAAAAgAAAAcwG2cGQ+r7DVAb5ZF4Ty6v7z4NA6aQDsUuB9BB+4zLeQEAAAEAAAAAAAAAEPx23xGxkIp7pgx97KsKR6s="
#export LD_LIBRARY_PATH=/tmp/codearts/nextbuild/lib64:/tmp/codearts/nextbuild/lib:${LD_LIBRARY_PATH}
#export NB_LIB_PATH=/tmp/codearts/nextbuild/lib64:/tmp/codearts/nextbuild/lib:${NB_LIB_PATH}
#export LD_PRELOAD=libldeco.so:${LD_PRELOAD}
#/tmp/codearts/nextbuild/NextCache "$@"
/tmp/codearts/nextbuild/NextBuild /tmp/codearts/nextbuild/NextCache "$@"
cat /tmp/nextbuild/disRecord.log
#/tmp/codearts/nextbuild/NextBuild "$@"