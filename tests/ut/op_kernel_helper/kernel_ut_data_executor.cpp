/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_ut_data_executor.h"
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <filesystem>

namespace kernel_ut {

bool CheckPython3Available()
{
    int result = system("python3 --version > /dev/null 2>&1");
    if (result != 0) {
        OP_LOGE("KernelUTExecutor", "python3 is not available in the environment");
        return false;
    }
    OP_LOGI("KernelUTExecutor", "python3 is available");
    return true;
}

bool CheckScriptExists(const std::string& scriptPath)
{
    try {
        if (!std::filesystem::exists(scriptPath)) {
            OP_LOGE("KernelUTExecutor", "Script file does not exist: %s", scriptPath.c_str());
            return false;
        }
        OP_LOGI("KernelUTExecutor", "Script exists: %s", scriptPath.c_str());
        return true;
    } catch (const std::filesystem::filesystem_error& e) {
        OP_LOGE("KernelUTExecutor", "Failed to check script existence: %s, error: %s", scriptPath.c_str(), e.what());
        return false;
    }
}

int ExecuteCommand(const std::string& command, const std::string& workDir)
{
    std::string fullCommand;
    if (workDir.empty()) {
        fullCommand = command + " > /dev/null 2>&1";
    } else {
        fullCommand = "cd " + workDir + " && " + command + " > /dev/null 2>&1";
    }

    OP_LOGI("KernelUTExecutor", "Executing command: %s", fullCommand.c_str());

    int exitCode = system(fullCommand.c_str());

    if (exitCode == -1) {
        OP_LOGE("KernelUTExecutor", "Failed to execute command (system() returned -1): %s", fullCommand.c_str());
        return -1;
    } else if (exitCode != 0) {
        OP_LOGE("KernelUTExecutor", "Command failed with exit code %d: %s", exitCode, fullCommand.c_str());
        return -1;
    }

    OP_LOGI("KernelUTExecutor", "Command executed successfully");
    return 0;
}

bool RunGenData(const std::string& dataDir, const std::vector<std::string>& args)
{
    OP_LOGI("KernelUTExecutor", "Running gen_data.py in directory: %s", dataDir.c_str());

    if (!CheckPython3Available()) {
        OP_LOGE("KernelUTExecutor", "Cannot run gen_data.py: python3 not available");
        return false;
    }

    std::string genDataScript = dataDir + "/gen_data.py";
    if (!CheckScriptExists(genDataScript)) {
        OP_LOGE("KernelUTExecutor", "Cannot run gen_data.py: script not found at %s", genDataScript.c_str());
        return false;
    }

    std::ostringstream cmdBuilder;
    cmdBuilder << "python3 gen_data.py";
    for (const auto& arg : args) {
        cmdBuilder << " " << arg;
    }

    int result = ExecuteCommand(cmdBuilder.str(), dataDir);

    if (result == -1) {
        OP_LOGE("KernelUTExecutor", "gen_data.py execution failed");
        return false;
    }

    OP_LOGI("KernelUTExecutor", "gen_data.py completed successfully");
    return true;
}

bool RunCompareData(const std::string& dataDir, const std::vector<std::string>& args)
{
    OP_LOGI("KernelUTExecutor", "Running compare_data.py in directory: %s", dataDir.c_str());

    if (!CheckPython3Available()) {
        OP_LOGE("KernelUTExecutor", "Cannot run compare_data.py: python3 not available");
        return false;
    }

    std::string compareDataScript = dataDir + "/compare_data.py";
    if (!CheckScriptExists(compareDataScript)) {
        OP_LOGE("KernelUTExecutor", "Cannot run compare_data.py: script not found at %s", compareDataScript.c_str());
        return false;
    }

    std::ostringstream cmdBuilder;
    cmdBuilder << "python3 compare_data.py";
    for (const auto& arg : args) {
        cmdBuilder << " " << arg;
    }

    int result = ExecuteCommand(cmdBuilder.str(), dataDir);

    if (result == -1) {
        OP_LOGE("KernelUTExecutor", "compare_data.py execution failed");
        return false;
    }

    OP_LOGI("KernelUTExecutor", "compare_data.py completed successfully");
    return true;
}

} // namespace kernel_ut