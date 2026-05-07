/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_ut_data_helper.h"
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>

namespace kernel_ut {

std::string GetRepoRootDir()
{
    const char* envRoot = std::getenv("OPS_NN_ROOT");
    if (envRoot != nullptr && strlen(envRoot) > 0) {
        return std::string(envRoot);
    }

    std::filesystem::path currentPath = std::filesystem::current_path();
    while (!currentPath.empty()) {
        if (std::filesystem::exists(currentPath / "CMakeLists.txt") &&
            std::filesystem::exists(currentPath / "README.md")) {
            return currentPath.string();
        }
        if (currentPath.has_parent_path()) {
            currentPath = currentPath.parent_path();
        } else {
            break;
        }
    }

    std::filesystem::path exePath = std::filesystem::current_path();
    for (int i = 0; i < 10; ++i) {
        if (std::filesystem::exists(exePath / "CMakeLists.txt")) {
            return exePath.string();
        }
        exePath = exePath.parent_path();
        if (exePath.empty()) {
            break;
        }
    }

    OP_LOGE("KernelUTHelper", "Failed to find repository root directory, using current path");
    return std::filesystem::current_path().string();
}

std::string GetTestWorkDir() { return std::filesystem::current_path().string(); }

bool DirectoryExists(const std::string& dirPath)
{
    try {
        return std::filesystem::exists(dirPath) && std::filesystem::is_directory(dirPath);
    } catch (const std::filesystem::filesystem_error& e) {
        OP_LOGE("KernelUTHelper", "DirectoryExists check failed for %s: %s", dirPath.c_str(), e.what());
        return false;
    }
}

bool CopyDirectory(const std::string& srcDir, const std::string& destDir)
{
    try {
        if (!std::filesystem::exists(srcDir)) {
            OP_LOGE("KernelUTHelper", "Source directory does not exist: %s", srcDir.c_str());
            return false;
        }

        if (std::filesystem::exists(destDir)) {
            std::filesystem::remove_all(destDir);
        }

        std::filesystem::copy(
            srcDir, destDir,
            std::filesystem::copy_options::recursive | std::filesystem::copy_options::overwrite_existing);

        OP_LOGI("KernelUTHelper", "Copied directory: %s -> %s", srcDir.c_str(), destDir.c_str());
        return true;
    } catch (const std::filesystem::filesystem_error& e) {
        OP_LOGE(
            "KernelUTHelper", "CopyDirectory failed: %s -> %s, error: %s", srcDir.c_str(), destDir.c_str(), e.what());
        return false;
    }
}

bool SetDirectoryPermissions(const std::string& dirPath)
{
    try {
        std::filesystem::permissions(
            dirPath, std::filesystem::perms::owner_all | std::filesystem::perms::group_read |
                         std::filesystem::perms::group_exec | std::filesystem::perms::others_read |
                         std::filesystem::perms::others_exec);

        OP_LOGI("KernelUTHelper", "Set permissions for directory: %s", dirPath.c_str());
        return true;
    } catch (const std::filesystem::filesystem_error& e) {
        OP_LOGE("KernelUTHelper", "SetDirectoryPermissions failed for %s: %s", dirPath.c_str(), e.what());
        return false;
    }
}

bool CleanGeneratedBinFiles(const std::string& dirPath)
{
    try {
        if (!std::filesystem::exists(dirPath)) {
            OP_LOGI("KernelUTHelper", "Directory does not exist, skip cleaning: %s", dirPath.c_str());
            return true;
        }

        int cleanedCount = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dirPath)) {
            if (entry.is_regular_file() && entry.path().extension() == ".bin") {
                std::filesystem::remove(entry.path());
                cleanedCount++;
            }
        }

        OP_LOGI("KernelUTHelper", "Cleaned %d .bin files in directory: %s", cleanedCount, dirPath.c_str());
        return true;
    } catch (const std::filesystem::filesystem_error& e) {
        OP_LOGE("KernelUTHelper", "CleanGeneratedBinFiles failed for %s: %s", dirPath.c_str(), e.what());
        return false;
    }
}

std::string BuildLocalDataPath(const std::string& localDirName)
{
    std::filesystem::path workDir = std::filesystem::current_path();
    return (workDir / localDirName).string();
}

bool PrepareTestDataDir(const std::string& dataDirRelPath, const std::string& localName)
{
    std::string repoRoot = GetRepoRootDir();
    std::string srcDir = (std::filesystem::path(repoRoot) / dataDirRelPath).string();

    std::string targetName = localName.empty() ? std::filesystem::path(dataDirRelPath).filename().string() : localName;
    std::string destDir = BuildLocalDataPath(targetName);

    if (!DirectoryExists(srcDir)) {
        OP_LOGE("KernelUTHelper", "Test data directory does not exist: %s", srcDir.c_str());
        return false;
    }

    if (!CopyDirectory(srcDir, destDir)) {
        return false;
    }

    if (!SetDirectoryPermissions(destDir)) {
        return false;
    }

    return true;
}

bool SetupTestEnvironment(const std::string& dataDirRelPath, const std::string& localName)
{
    OP_LOGI("KernelUTHelper", "Setting up test environment for: %s", dataDirRelPath.c_str());

    std::string targetName = localName.empty() ? std::filesystem::path(dataDirRelPath).filename().string() : localName;

    if (!PrepareTestDataDir(dataDirRelPath, targetName)) {
        OP_LOGE("KernelUTHelper", "Failed to prepare test data directory");
        return false;
    }

    std::string localDataDir = BuildLocalDataPath(targetName);
    if (!CleanGeneratedBinFiles(localDataDir)) {
        OP_LOGE("KernelUTHelper", "Failed to clean generated bin files");
        return false;
    }

    OP_LOGI("KernelUTHelper", "Test environment setup complete: %s", localDataDir.c_str());
    return true;
}

} // namespace kernel_ut